#include "ops/candidate_selector/bf16/candidate_selector_path_kernels.h"
#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/generic/generic_gemm.cuh"
#include "ops/kernel/sampling_device.cuh"
#include <cuda_bf16.h>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail {
namespace {
constexpr int kCandidates = 16, kRank = 256;

struct DeviceArgs {
    const std::int32_t* ids;
    const float* unary;
    const __nv_bfloat16* hidden;
    const std::int32_t* anchors;
    const __nv_bfloat16* predecessor;
    const __nv_bfloat16* successor;
    // Generic codebooks (a format other than BF16): read element by element, FP32 dequantized.
    generic::GemmArgs predecessor_args, successor_args;
    generic::WeightCodec predecessor_codec, successor_codec;
    const std::int32_t* positions;
    const SamplingConfig* configs; // null: every row greedy
    std::int32_t* drafts;
    float* q;
    int steps;
    bool noised; // sampled rows choose with the noise of the target's draw, weighed
    float noise_weight;
    float softcap; // 0: none
};

// A candidate's score behind the soft cap; the padding lanes' stays -infinity.
__device__ __forceinline__ float capped(const DeviceArgs& a, float edge) {
    return a.softcap > 0.0F && edge != -CUDART_INF_F ? a.softcap * tanhf(edge / a.softcap) : edge;
}

// BF16 codebooks stage successor rows as stored; generic ones as their FP32 values.
template <bool Generic> struct alignas(16) SelectorShared {
    using Value = std::conditional_t<Generic, float, __nv_bfloat16>;
    Value successors[kCandidates * kRank];
    float product[kRank];
    float edge[kCandidates];
    int predecessor, base_position;
    float temperature;
    unsigned long long seed;
};

__device__ __forceinline__ SamplingConfig row_config(const DeviceArgs& a, int row) {
    return a.configs != nullptr ? a.configs[row] : SamplingConfig{};
}

// A sampled row's score of a candidate with the noise of the target's draw, as a row of temperature
// 0 takes it: the largest is the draft and the softmax the shares.
__device__ __forceinline__ float noised_score(const DeviceArgs& a, float edge, float temperature,
                                              unsigned long long seed, int position, int token) {
    return edge - a.noise_weight * temperature *
                      logf(sampling_noise(seed, position, kSamplePurposeDecode, token));
}

// A candidate's score by what the target will draw with: the request's penalties and bias, from the
// counts as the last round left them, and for a noised row the noise.
__device__ __forceinline__ float weighed_score(const DeviceArgs& a, const SamplingConfig& config,
                                               bool noised, float edge, int position, int token) {
    if (sampling_has_penalties(config)) { edge += draft_adjustment(edge, token, config); }
    return noised ? noised_score(a, edge, config.temperature, config.seed, position, token) : edge;
}

// The probabilities written here are the same FP32 values consumed by the draw; a greedy row,
// which draws nothing, reports those of temperature 1.
template <bool Prepared = false>
__device__ int draw_rank(float edge, float temperature, unsigned long long seed, int position,
                         float* q, float draw = 0.0F) {
    const int lane      = threadIdx.x & 31;
    // Upper lanes are padding. For the prepared walk their only
    // contribution would be -infinity to max and zero to the sum.
    constexpr int width = Prepared ? kCandidates : kWarpSize;
    const float maximum = warp_max<width>(edge);
    if (temperature <= 0.0F) {
        const unsigned winners =
            __ballot_sync(kFullWarpMask, lane < kCandidates && edge == maximum);
        const float weight = lane < kCandidates ? __expf(edge - maximum) : 0.0F;
        const float sum    = warp_sum<width>(weight);
        if (lane < kCandidates) q[lane] = weight / sum;
        return winners == 0 ? 0 : __ffs(winners) - 1;
    }
    const float weight      = lane < kCandidates ? __expf((edge - maximum) / temperature) : 0.0F;
    const float sum         = warp_sum<width>(weight);
    const float probability = Prepared && lane >= kCandidates ? 0.0F : weight / sum;
    if (lane < kCandidates) q[lane] = probability;
    float uniform;
    if constexpr (Prepared) {
        // The prepared call passes a step-local lane index in position.
        uniform = __shfl_sync(kFullWarpMask, draw, position);
    } else {
        uniform =
            lane == 0 ? sampling_uniform(seed, position, kSamplePurposeDFlash2Proposal, 0U) : 0.0F;
        uniform = __shfl_sync(kFullWarpMask, uniform, 0);
    }
    float cumulative = probability;
#pragma unroll
    for (int offset = 1; offset < kCandidates; offset *= 2) {
        const float previous = __shfl_up_sync(kFullWarpMask, cumulative, offset);
        if (lane >= offset) cumulative += previous;
    }
    const unsigned hits = __ballot_sync(kFullWarpMask, lane < kCandidates && uniform < cumulative);
    if (hits) return __ffs(hits) - 1;
    // Rounding left the uniform past the last cumulative sum: take the last rank that has mass,
    // so the draft's q stays the probability it was drawn with (never 0).
    const unsigned massive = __ballot_sync(kFullWarpMask, lane < kCandidates && probability > 0.0F);
    return massive ? 31 - __clz(massive) : 0;
}

__device__ __forceinline__ float as_float(float value) { return value; }
__device__ __forceinline__ float as_float(__nv_bfloat16 value) { return __bfloat162float(value); }

using Codec = generic::WeightCodec;

// A BF16 codebook always has its own native path. In the generic path
// Bf16 is therefore available as a tag for runtime codec selection.
template <Codec Fixed>
__device__ __forceinline__ float read_codebook(const generic::GemmArgs& args, Codec codec,
                                               int token, int feature) {
    return generic::decode_element(args, Fixed == Codec::Bf16 ? codec : Fixed, token, feature);
}

template <bool Generic, Codec Fixed = Codec::Bf16>
__device__ void score_row(const DeviceArgs& a, int column, SelectorShared<Generic>& shared) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int token = lane == 0 ? a.ids[column * kCandidates + warp] : 0;
    token     = __shfl_sync(kFullWarpMask, token, 0);
    if constexpr (Generic) {
        for (int r = lane; r < kRank; r += 32)
            shared.successors[warp * kRank + r] =
                read_codebook<Fixed>(a.successor_args, a.successor_codec, token, r);
    } else {
        cp_async<16, Cache::cg>(&shared.successors[warp * kRank + lane * 8],
                                a.successor + static_cast<std::int64_t>(token) * kRank + lane * 8);
        cp_commit();
    }
    // Publish the preceding draw before reading its token. Successor prefetch is independent.
    __syncthreads();
    if (tid < kRank) {
        float predecessor = 0.0F;
        if constexpr (Generic) {
            predecessor = read_codebook<Fixed>(a.predecessor_args, a.predecessor_codec,
                                               shared.predecessor, tid);
        } else {
            predecessor = __bfloat162float(
                a.predecessor[static_cast<std::int64_t>(shared.predecessor) * kRank + tid]);
        }
        shared.product[tid] =
            predecessor *
            __bfloat162float(a.hidden[static_cast<std::int64_t>(column) * kRank + tid]);
    }
    if constexpr (!Generic) { cp_wait<0>(); }
    __syncthreads();
    {
        const int c = warp;
        float sum   = 0;
#pragma unroll
        for (int r = lane; r < kRank; r += 32)
            sum = fmaf(shared.product[r], as_float(shared.successors[c * kRank + r]), sum);
        sum = warp_reduce_sum(sum);
        if (lane == 0) shared.edge[c] = a.unary[column * kCandidates + c] + sum;
    }
    __syncthreads();
}

template <bool Generic, Codec Fixed = Codec::Bf16>
__global__ __launch_bounds__(512, 1) void selector_walk_kernel(DeviceArgs a) {
    __shared__ SelectorShared<Generic> shared;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, batch = blockIdx.x;
    const auto config = warp == 0 ? row_config(a, batch) : SamplingConfig{};
    if (tid == 0) {
        shared.predecessor   = a.anchors[batch];
        shared.base_position = a.positions[batch];
        shared.temperature   = config.temperature;
        shared.seed          = config.seed;
    }
#pragma unroll 1
    for (int step = 0; step < a.steps; ++step) {
        const int column = batch * a.steps + step;
        score_row<Generic, Fixed>(a, column, shared);
        if (warp == 0) {
            float edge         = capped(a, lane < kCandidates ? shared.edge[lane] : -CUDART_INF_F);
            const int position = shared.base_position + step;
            const bool noised  = a.noised && shared.temperature > 0.0F;
            if (lane < kCandidates) {
                edge = weighed_score(a, config, noised, edge, position,
                                     a.ids[column * kCandidates + lane]);
            }
            const int selected = draw_rank(edge, noised ? 0.0F : shared.temperature, shared.seed,
                                           position, a.q + column * kCandidates);
            if (lane == 0) {
                shared.predecessor = a.ids[column * kCandidates + selected];
                a.drafts[column]   = shared.predecessor;
            }
        }
    }
}

// Read the complete short suffix before following the path. Candidate
// rows and hidden values are independent of previous draws. The chosen
// predecessor is the only codebook row loaded inside the walk.
template <int Steps, generic::WeightCodec Fixed = generic::WeightCodec::Bf16>
__global__ __launch_bounds__(512) void selector_prepared_walk_kernel(DeviceArgs a) {
    __shared__ float product[kRank], edges[kCandidates];
    __shared__ int predecessor;
    const int tid = threadIdx.x, batch = blockIdx.x, lane = tid & 31, warp = tid >> 5;
    const int col0     = batch * Steps;
    const int anchor   = a.anchors[batch];
    const auto config  = warp == 0 ? row_config(a, batch) : SamplingConfig{};
    const int position = warp == 0 ? a.positions[batch] : 0;
    float successor[Steps][8], hidden[Steps], unary[Steps];
    int ids[Steps];
#pragma unroll
    for (int step = 0; step < Steps; step++) {
        const int column = col0 + step;
        const int id     = a.ids[column * kCandidates + warp];
        ids[step]        = warp == 0 && lane < kCandidates ? a.ids[column * kCandidates + lane] : 0;
        unary[step]      = a.unary[column * kCandidates + warp];
#pragma unroll
        for (int r = lane; r < kRank; r += 32) {
            if constexpr (Fixed == Codec::Bf16) {
                const auto idx          = static_cast<std::int64_t>(id) * kRank + r;
                successor[step][r / 32] = __bfloat162float(a.successor[idx]);
            } else {
                successor[step][r / 32] = read_codebook<Fixed>(a.successor_args, Fixed, id, r);
            }
        }
        hidden[step] = tid < kRank ? __bfloat162float(a.hidden[column * kRank + tid]) : 0.0F;
    }
    // Four consecutive counters amortize a warp-parallel RNG setup.
    constexpr bool prepare = Steps == 4;
    const float draw =
        prepare && warp == 0 && config.temperature > 0.0F && lane < Steps
            ? sampling_uniform(config.seed, position + lane, kSamplePurposeDFlash2Proposal, 0U)
            : 0.0F;
#pragma unroll
    for (int step = 0; step < Steps; step++) {
        if (step > 0) __syncthreads();
        if (tid < kRank) {
            const int previous = step == 0 ? anchor : predecessor;
            float factor;
            if constexpr (Fixed == Codec::Bf16)
                factor = __bfloat162float(
                    a.predecessor[static_cast<std::int64_t>(previous) * kRank + tid]);
            else
                factor = read_codebook<Fixed>(a.predecessor_args, Fixed, previous, tid);
            product[tid] = factor * hidden[step];
        }
        __syncthreads();
        float sum = 0;
#pragma unroll
        for (int r = lane; r < kRank; r += 32) sum = fmaf(product[r], successor[step][r / 32], sum);
        sum = warp_reduce_sum(sum);
        if (lane == 0) edges[warp] = unary[step] + sum;
        __syncthreads();
        if (warp == 0) {
            const int column = col0 + step;
            float edge        = capped(a, lane < kCandidates ? edges[lane] : -CUDART_INF_F);
            const bool noised = a.noised && config.temperature > 0.0F;
            if (lane < kCandidates) {
                edge = weighed_score(a, config, noised, edge, position + step, ids[step]);
            }
            int rank = draw_rank<prepare>(edge, noised ? 0.0F : config.temperature, config.seed,
                                          prepare ? step : position + step,
                                          a.q + column * kCandidates, draw);
            const int chosen = __shfl_sync(kFullWarpMask, ids[step], rank);
            if (lane == 0) {
                predecessor      = chosen;
                a.drafts[column] = chosen;
            }
        }
    }
}

__device__ __forceinline__ void write_transition(const DeviceArgs& a, float* edges,
                                                 const float* scores, int batch, int step, int p,
                                                 int column, int lane) {
    const auto config = row_config(a, batch);
    float edge        = capped(a, lane < kCandidates ? scores[lane] : -CUDART_INF_F);
    const bool noised = a.noised && config.temperature > 0.0F;
    if (lane < kCandidates) {
        edge = weighed_score(a, config, noised, edge, a.positions[batch] + step,
                             a.ids[column * kCandidates + lane]);
    }
    // The counter depends on step, not on earlier decisions. Only
    // the realized path will expose this distribution and choice.
    const int selected =
        draw_rank(edge, noised ? 0.0F : config.temperature, config.seed, a.positions[batch] + step,
                  edges + (column * kCandidates + p) * kCandidates);
    // Position zero has one predecessor. Use its fifteen unused
    // probability rows for the at-most-fifteen rows of rank choices.
    if (lane == 0)
        edges[batch * a.steps * kCandidates * kCandidates + (step + 1) * kCandidates + p] =
            static_cast<float>(selected);
}

template <bool Generic, Codec Fixed = Codec::Bf16>
__global__ __launch_bounds__(512, 2) void selector_lattice_kernel(DeviceArgs a, float* edges) {
    // The anchor owns just one state. Subsequent steps have one
    // state per predecessor rank, with contiguous ranks along x.
    const int item = blockIdx.x, batch = blockIdx.y;
    const int step   = (item + kCandidates - 1) / kCandidates;
    const int p      = item == 0 ? 0 : (item - 1) % kCandidates;
    const int column = batch * a.steps + step;
    __shared__ SelectorShared<Generic> shared;
    if (threadIdx.x == 0)
        shared.predecessor = step == 0 ? a.anchors[batch] : a.ids[(column - 1) * kCandidates + p];
    score_row<Generic, Fixed>(a, column, shared);
    if (threadIdx.x < 32)
        write_transition(a, edges, shared.edge, batch, step, p, column, threadIdx.x);
}

// One candidate warp reuses its successor across two predecessor
// products. A separate warp draws each resulting distribution.
template <int Tile, Codec Fixed>
__global__ __launch_bounds__(512, 1) void selector_transition_tile_kernel(DeviceArgs a,
                                                                          float* edges) {
    constexpr int groups = kCandidates / Tile;
    const int item = blockIdx.x, batch = blockIdx.y;
    const int step   = (item + groups - 1) / groups;
    const int first  = item == 0 ? 0 : ((item - 1) % groups) * Tile;
    const int count  = item == 0 ? 1 : Tile;
    const int column = batch * a.steps + step;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int token   = a.ids[column * kCandidates + warp];
    const float unary = a.unary[column * kCandidates + warp];
    float successor[kRank / 32];
#pragma unroll
    for (int r = lane; r < kRank; r += 32) {
        if constexpr (Fixed == Codec::Bf16)
            successor[r / 32] =
                __bfloat162float(a.successor[static_cast<std::int64_t>(token) * kRank + r]);
        else
            successor[r / 32] = read_codebook<Fixed>(a.successor_args, Fixed, token, r);
    }
    __shared__ float product[Tile][kRank], scores[Tile][kCandidates];
#pragma unroll
    for (int i = tid; i < Tile * kRank; i += 512) {
        const int p = i / kRank, r = i % kRank;
        if (p < count) {
            const int prior =
                step == 0 ? a.anchors[batch] : a.ids[(column - 1) * kCandidates + first + p];
            float factor;
            if constexpr (Fixed == Codec::Bf16)
                factor =
                    __bfloat162float(a.predecessor[static_cast<std::int64_t>(prior) * kRank + r]);
            else
                factor = read_codebook<Fixed>(a.predecessor_args, Fixed, prior, r);
            product[p][r] = factor * __bfloat162float(a.hidden[column * kRank + r]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < Tile; ++p) {
        if (p < count) {
            float sum = 0;
#pragma unroll
            for (int r = lane; r < kRank; r += 32)
                sum = fmaf(product[p][r], successor[r / 32], sum);
            sum = warp_reduce_sum(sum);
            if (lane == 0) scores[p][warp] = unary + sum;
        }
    }
    __syncthreads();
    if (warp < count)
        write_transition(a, edges, scores[warp], batch, step, first + warp, column, lane);
}

__global__ __launch_bounds__(32) void selector_lattice_walk_kernel(DeviceArgs a,
                                                                   const float* edges) {
    const int lane = threadIdx.x, batch = blockIdx.x;
    const int col0       = batch * a.steps;
    const float* choices = edges + col0 * kCandidates * kCandidates + kCandidates;
    // Two tables of sixteen choices fill a warp. The first step has
    // just the anchor predecessor, and an odd final step has no partner.
    static_assert(kCandidates * 2 == kWarpSize);
    const int half  = lane / kCandidates;
    const auto load = [&](int base) {
        const int step = base + half;
        return step < a.steps && (step != 0 || lane == 0)
                   ? static_cast<int>(choices[base * kCandidates + lane])
                   : 0;
    };
    int ranks[kCandidates / 2];
#pragma unroll
    for (int base = 0; base < kCandidates; base += 2) ranks[base / 2] = load(base);
    int previous = 0, mine = 0;
#pragma unroll
    for (int base = 0; base < kCandidates; base += 2) {
        if (base >= a.steps) break;
        const int pair  = ranks[base / 2];
        const int left  = __shfl_sync(kFullWarpMask, pair, previous);
        const int right = __shfl_sync(kFullWarpMask, pair, kCandidates + left);
        const int step  = base + half;
        if (step < a.steps) {
            const int column      = col0 + step;
            const int predecessor = half ? left : previous;
            const int id          = lane % kCandidates;
            a.q[column * kCandidates + id] =
                edges[(column * kCandidates + predecessor) * kCandidates + id];
        }
        if (lane == base) mine = left;
        if (lane == base + 1) mine = right;
        previous = right;
    }
    // One lane per step. No id read is on the path through the rank tables.
    if (lane < a.steps) a.drafts[col0 + lane] = a.ids[(col0 + lane) * kCandidates + mine];
}

} // namespace

void candidate_selector_path_launch(SelectorRoute route, const Tensor& candidate_ids,
                                    const Tensor& unary_scores, const Tensor& projected_hidden,
                                    const Tensor& anchors,
                                    const SelectorCodebook& predecessor_codebook,
                                    const SelectorCodebook& successor_codebook,
                                    const Tensor& base_positions, const SamplingConfig* configs,
                                    Tensor& drafts, Tensor& proposal_q,
                                    const SelectorWorkspace& workspace, float softcap,
                                    cudaStream_t stream, std::optional<SelectorNoise> noise) {
    if (predecessor_codebook.generic != successor_codebook.generic) {
        throw std::invalid_argument("candidate_selector_path: codebooks of one kind expected");
    }
    DeviceArgs args{};
    args.ids               = static_cast<const std::int32_t*>(candidate_ids.data);
    args.unary             = static_cast<const float*>(unary_scores.data);
    args.hidden            = static_cast<const __nv_bfloat16*>(projected_hidden.data);
    args.anchors           = static_cast<const std::int32_t*>(anchors.data);
    args.predecessor       = static_cast<const __nv_bfloat16*>(predecessor_codebook.bf16);
    args.successor         = static_cast<const __nv_bfloat16*>(successor_codebook.bf16);
    args.predecessor_args  = predecessor_codebook.args;
    args.successor_args    = successor_codebook.args;
    args.predecessor_codec = predecessor_codebook.codec;
    args.successor_codec   = successor_codebook.codec;
    args.positions         = static_cast<const std::int32_t*>(base_positions.data);
    args.configs           = configs;
    args.drafts            = static_cast<std::int32_t*>(drafts.data);
    args.q                 = static_cast<float*>(proposal_q.data);
    args.steps             = candidate_ids.ne[1];
    args.noised            = noise.has_value();
    args.noise_weight      = noise.value_or(SelectorNoise{}).weight;
    args.softcap           = softcap;
    const int batch        = candidate_ids.ne[2];
    const auto launch      = [&]<bool Generic, Codec Fixed = Codec::Bf16>() {
        if (route == SelectorRoute::Direct) {
            if constexpr (Fixed != Codec::Bf16) {
                if (args.steps >= 2 && args.steps <= 4) {
                    const auto kernel = args.steps == 2   ? selector_prepared_walk_kernel<2, Fixed>
                                        : args.steps == 3 ? selector_prepared_walk_kernel<3, Fixed>
                                                          : selector_prepared_walk_kernel<4, Fixed>;
                    kernel<<<batch, 512, 0, stream>>>(args);
                    return;
                }
            }
            selector_walk_kernel<Generic, Fixed><<<batch, 512, 0, stream>>>(args);
        } else {
            auto* edges          = static_cast<float*>(workspace.edges.data);
            constexpr int tile   = 2;
            constexpr int groups = kCandidates / tile;
            const int pair_tiles = (args.steps - 1) * groups;
            // Static quantized books save a full successor decode per
            // predecessor pair. BF16 benefits from more active blocks
            // when the entire lattice has fewer than 128 pairs.
            const bool paired = Generic ? Fixed != Codec::Bf16 : pair_tiles * batch >= 128;
            if (paired) {
                const dim3 grid(1 + pair_tiles, batch);
                selector_transition_tile_kernel<tile, Fixed><<<grid, 512, 0, stream>>>(args, edges);
            } else {
                const dim3 grid(1 + (args.steps - 1) * kCandidates, batch);
                selector_lattice_kernel<Generic, Fixed><<<grid, 512, 0, stream>>>(args, edges);
            }
            CUDA_CHECK(cudaGetLastError());
            selector_lattice_walk_kernel<<<batch, 32, 0, stream>>>(args, edges);
        }
    };
    // Only fix a codec if both books use it. A mixed pair retains the
    // independent runtime decoders and the original accumulation order.
    if (!predecessor_codebook.generic) {
        // Each successor tile is 8 KiB. Bound outstanding reads to 64 KiB.
        if (route == SelectorRoute::Direct && args.steps >= 2 && args.steps <= 4 &&
            args.steps * batch <= 8) {
            const auto kernel = args.steps == 2   ? selector_prepared_walk_kernel<2>
                                : args.steps == 3 ? selector_prepared_walk_kernel<3>
                                                  : selector_prepared_walk_kernel<4>;
            kernel<<<batch, 512, 0, stream>>>(args);
        } else {
            launch.template operator()<false>();
        }
    } else if (args.predecessor_codec == Codec::GgmlQ40 && args.successor_codec == Codec::GgmlQ40) {
        launch.template operator()<true, Codec::GgmlQ40>();
    } else if (args.predecessor_codec == Codec::Q8 && args.successor_codec == Codec::Q8) {
        launch.template operator()<true, Codec::Q8>();
    } else {
        launch.template operator()<true>();
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninferno::ops::detail
