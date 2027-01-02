#include "ops/gdn_input_proj/gdn_projected_conv.h"
#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_plan.h"

#include "core/device.h"
#include "ops/gdn_input_proj/gdn_conv.cuh"
#include "ops/gdn_input_proj/gdn_conv_output.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops::detail {
namespace {

template <int WarpsPerCta, int TokenTile, class Publish>
__global__ __launch_bounds__(WarpsPerCta * 32) void nvfp4_gdn_conv_post_kernel(
    const __nv_bfloat16* __restrict__ projected, const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* __restrict__ conv_states, const std::int32_t* __restrict__ initial_slot,
    const std::int32_t* __restrict__ valid_columns, __nv_bfloat16* __restrict__ query,
    __nv_bfloat16* __restrict__ key, __nv_bfloat16* __restrict__ value, std::int32_t tokens,
    Publish publish) {
    static_assert((kGdnChannels % 32) == 0);

    struct Shared {
        float initial[3][32];
        float weight[4][32];
    };

    __shared__ Shared shared;

    const int warp                     = static_cast<int>(threadIdx.x) >> 5;
    const int lane                     = static_cast<int>(threadIdx.x) & 31;
    const int row                      = static_cast<int>(blockIdx.x) * 32 + lane;
    constexpr std::int64_t kSlotStride = static_cast<std::int64_t>(kGdnChannels) * 3;
    std::int32_t valid                 = valid_columns == nullptr ? tokens : *valid_columns;
    valid                              = valid < 0 ? 0 : (valid > tokens ? tokens : valid);
    if (warp == 0) {
        const std::int64_t initial_base = static_cast<std::int64_t>(*initial_slot) * kSlotStride;
#pragma unroll
        for (int history = 0; history < 3; ++history) {
            shared.initial[history][lane] = __bfloat162float(
                conv_states[initial_base + static_cast<std::int64_t>(history) * kGdnChannels +
                            row]);
        }
#pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            shared.weight[tap][lane] =
                __bfloat162float(conv_weight[static_cast<std::int64_t>(tap) * kGdnChannels + row]);
        }
    }
    __syncthreads();

    const float w0 = shared.weight[0][lane];
    const float w1 = shared.weight[1][lane];
    const float w2 = shared.weight[2][lane];
    const float w3 = shared.weight[3][lane];

    __nv_bfloat16* output;
    std::int32_t output_rows;
    std::int32_t output_row;
    if (row < kGdnQueryRows) {
        output      = query;
        output_rows = kGdnQueryRows;
        output_row  = row;
    } else if (row < kGdnQueryRows + kGdnKeyRows) {
        output      = key;
        output_rows = kGdnKeyRows;
        output_row  = row - kGdnQueryRows;
    } else {
        output      = value;
        output_rows = kGdnValueRows;
        output_row  = row - kGdnQueryRows - kGdnKeyRows;
    }

    const int token_tiles = (tokens + TokenTile - 1) / TokenTile;
    for (int tile = warp; tile < token_tiles; tile += WarpsPerCta) {
        const int token0        = tile * TokenTile;
        const auto load_history = [&](int token) {
            if (token < 0) { return shared.initial[token + 3][lane]; }
            return __bfloat162float(
                projected[static_cast<std::int64_t>(token) * kGdnChannels + row]);
        };
        float s0 = load_history(token0 - 3);
        float s1 = load_history(token0 - 2);
        float s2 = load_history(token0 - 1);

#pragma unroll
        for (int local_token = 0; local_token < TokenTile; ++local_token) {
            const int token = token0 + local_token;
            if (token < tokens) {
                const std::int64_t projected_base = static_cast<std::int64_t>(token) * kGdnChannels;
                if (token >= valid) {
                    output[static_cast<std::int64_t>(token) * output_rows + output_row] =
                        __float2bfloat16_rn(0.0F);
                    continue;
                }
                const float p = __bfloat162float(projected[projected_base + row]);
                float conv    = fmaf(w0, s0, 0.0F);
                conv          = fmaf(w1, s1, conv);
                conv          = fmaf(w2, s2, conv);
                conv          = fmaf(w3, p, conv);
                output[static_cast<std::int64_t>(token) * output_rows + output_row] =
                    __float2bfloat16_rn(silu(conv));
                publish.publish(token, 0, row, s1, s2, p);
                s0 = s1;
                s1 = s2;
                s2 = p;
            }
        }
    }
}

template <class Publish>
void launch(const Tensor& projected, const Tensor& conv_weight, const Tensor& conv_states,
            const Tensor& valid_columns, const Tensor& initial_slot, Tensor& query, Tensor& key,
            Tensor& value, Publish publish, cudaStream_t stream) {
    constexpr int kWarpsPerCta = 32;
    constexpr int kBlockTokens = 8;
    constexpr int kBlocks      = kGdnChannels / 32;
    nvfp4_gdn_conv_post_kernel<kWarpsPerCta, kBlockTokens>
        <<<kBlocks, kWarpsPerCta * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(projected.data),
            static_cast<const __nv_bfloat16*>(conv_weight.data),
            static_cast<const __nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_slot.data),
            valid_columns.data == nullptr ? nullptr
                                          : static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<__nv_bfloat16*>(query.data), static_cast<__nv_bfloat16*>(key.data),
            static_cast<__nv_bfloat16*>(value.data), projected.ne[1], publish);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void original_launch(const Tensor& projected, const Tensor& conv_weight,
                                    Tensor& conv_states, const Tensor& valid_columns,
                                    const Tensor& initial_slot, const Tensor& snapshot_base_slot,
                                    Tensor& query, Tensor& key, Tensor& value,
                                    cudaStream_t stream) {
    launch(projected, conv_weight, conv_states, valid_columns, initial_slot, query, key, value,
           SnapshotHistoryPublish{static_cast<__nv_bfloat16*>(conv_states.data),
                                  static_cast<const std::int32_t*>(snapshot_base_slot.data),
                                  kGdnChannels},
           stream);
}

void nvfp4_gdn_snapshot_post_launch(const Tensor& projected, const Tensor& conv_weight,
                                    Tensor& conv_states, const Tensor& valid_columns,
                                    const Tensor& initial_slot, const Tensor& snapshot_base_slot,
                                    Tensor& query, Tensor& key, Tensor& value,
                                    cudaStream_t stream) {
    // Each of the 32 warps covers eight tokens. With at most
    // four active warps use the projected channel tiles that
    // already publish the same BF16 history for batched calls.
    if (projected.ne[1] <= 32) {
        gdn_projected_conv_snapshot_launch(projected, conv_weight, conv_states, valid_columns,
                                           initial_slot, snapshot_base_slot, query, key, value,
                                           stream);
        return;
    }
    launch(projected, conv_weight, conv_states, valid_columns, initial_slot, query, key, value,
           SnapshotHistoryPublish{static_cast<__nv_bfloat16*>(conv_states.data),
                                  static_cast<const std::int32_t*>(snapshot_base_slot.data),
                                  kGdnChannels},
           stream);
}

} // namespace ninferno::ops::detail

#include "ops/gdn_input_proj/gdn_projected_conv.h"

#include "core/device.h"
#include "core/device_class.h"
#include "core/pdl.cuh"
#include "ops/gdn_input_proj/gdn_conv.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninferno::ops::detail {
namespace {

// The depthwise causal convolution of the projected q/k/v rows, the channel partition read at run
// time: one thread per channel, the tokens in order. StaticWidth (0: the width argument) unrolls a
// verify-sized call's token loop.
template <int StaticWidth, class Publish, bool FixedRoute = false>
__global__ void gdn_projected_conv_kernel(
    const __nv_bfloat16* __restrict__ projected, const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* __restrict__ state_read, const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ initial_state_slots, __nv_bfloat16* __restrict__ query,
    __nv_bfloat16* __restrict__ key, __nv_bfloat16* __restrict__ value, std::int32_t width,
    std::int32_t query_rows, std::int32_t key_rows, std::int32_t value_rows, Publish publish) {
    // The recurrence that reads q, k and v may launch now: it waits for this kernel before it
    // reads them, and loads its state tile meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const std::int32_t channels = query_rows + key_rows + value_rows;
    const std::int32_t row      = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= channels) { return; }
    const std::int32_t batch = static_cast<std::int32_t>(blockIdx.y);
    if constexpr (StaticWidth != 0) { width = StaticWidth; }

    std::int32_t valid       = valid_columns == nullptr ? width : valid_columns[batch];
    valid                    = valid < 0 ? 0 : (valid > width ? width : valid);
    const std::int64_t slot_stride = static_cast<std::int64_t>(channels) * 3;
    const std::int64_t initial_base =
        static_cast<std::int64_t>(initial_state_slots[batch]) * slot_stride;
    float s0       = __bfloat162float(state_read[initial_base + row]);
    float s1       = __bfloat162float(state_read[initial_base + channels + row]);
    float s2       = __bfloat162float(state_read[initial_base + 2LL * channels + row]);
    const float w0 = __bfloat162float(conv_weight[row]);
    const float w1 = __bfloat162float(conv_weight[channels + row]);
    const float w2 = __bfloat162float(conv_weight[2LL * channels + row]);
    const float w3 = __bfloat162float(conv_weight[3LL * channels + row]);

    // Every token in the call writes this same channel into the same plane.
    const int step = row < query_rows              ? query_rows
                     : row < query_rows + key_rows ? key_rows
                                                   : value_rows;
    auto* out      = row < query_rows              ? query + row
                     : row < query_rows + key_rows ? key + (row - query_rows)
                                                   : value + (row - query_rows - key_rows);
    for (std::int32_t token = 0; token < width; ++token) {
        const std::int64_t column = static_cast<std::int64_t>(batch) * width + token;
        float result              = 0.0F;
        float p                   = 0.0F;
        if (token < valid) {
            p          = __bfloat162float(projected[column * channels + row]);
            float conv = fmaf(w0, s0, 0.0F);
            conv       = fmaf(w1, s1, conv);
            conv       = fmaf(w2, s2, conv);
            conv       = fmaf(w3, p, conv);
            result     = silu(conv);
        }
        const __nv_bfloat16 output = __float2bfloat16_rn(result);
        if constexpr (FixedRoute) {
            out[column * step] = output;
        } else if (row < query_rows) {
            query[column * query_rows + row] = output;
        } else if (row < query_rows + key_rows) {
            key[column * key_rows + row - query_rows] = output;
        } else {
            value[column * value_rows + row - query_rows - key_rows] = output;
        }
        if (token >= valid) { continue; }
        publish.publish(token, batch, row, s1, s2, p);
        s0 = s1;
        s1 = s2;
        s2 = p;
    }
}

// One CTA handles Tile consecutive tokens of one channel group. All but
// the first CTA can reconstruct their incoming window from the projection.
template <int Tile, class Publish>
__global__ void gdn_projected_tiles_kernel(
    const __nv_bfloat16* __restrict__ projected, const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* state_read, const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ initial_state_slots, __nv_bfloat16* __restrict__ query,
    __nv_bfloat16* __restrict__ key, __nv_bfloat16* __restrict__ value, std::int32_t width,
    std::int32_t query_rows, std::int32_t key_rows, std::int32_t value_rows, Publish publish) {
    // The recurrence that reads q, k and v may launch now: it waits for this kernel before it
    // reads them, and loads its state tile meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const std::int32_t channels = query_rows + key_rows + value_rows;
    const std::int32_t row      = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= channels) { return; }
    const std::int32_t batch = static_cast<std::int32_t>(blockIdx.y);

    std::int32_t valid = valid_columns == nullptr ? width : valid_columns[batch];
    valid              = valid < 0 ? 0 : (valid > width ? width : valid);
    static_assert(Tile >= 3);
    const int first   = int(blockIdx.z) * Tile;
    const int initial = initial_state_slots[batch];
    const int delta   = initial - publish.snapshot_base_slots[batch];
    const int end     = first + min(Tile, width - first);
    // After the first tile the three predecessors come from the immutable
    // projection, not from another block's published snapshot.
    const auto* past = first == 0
                           ? state_read + std::int64_t(initial) * 3 * channels
                           : projected + (std::int64_t(batch) * width + first - 3) * channels;
    float s0         = first < valid ? __bfloat162float(past[row]) : 0.0F;
    float s1         = first < valid ? __bfloat162float(past[channels + row]) : 0.0F;
    float s2         = first < valid ? __bfloat162float(past[2LL * channels + row]) : 0.0F;
    const float w0   = __bfloat162float(conv_weight[row]);
    const float w1   = __bfloat162float(conv_weight[channels + row]);
    const float w2   = __bfloat162float(conv_weight[2LL * channels + row]);
    const float w3   = __bfloat162float(conv_weight[3LL * channels + row]);

    // Make all the independent projection loads available before the
    // causal chain. A final short tile must not read the next request.
    float inputs[Tile];
#pragma unroll
    for (int i = 0; i < Tile; ++i) {
        const auto col = std::int64_t(batch) * width + first + i;
        inputs[i] = first + i < valid ? __bfloat162float(projected[col * channels + row]) : 0.0F;
    }
    const int step = row < query_rows              ? query_rows
                     : row < query_rows + key_rows ? key_rows
                                                   : value_rows;
    auto* out      = row < query_rows              ? query + row
                     : row < query_rows + key_rows ? key + (row - query_rows)
                                                   : value + (row - query_rows - key_rows);
#pragma unroll
    for (int i = 0; i < Tile; ++i) {
        const int token = first + i;

        const std::int64_t column = static_cast<std::int64_t>(batch) * width + token;
        float result              = 0.0F;
        float p                   = 0.0F;
        if (token < valid) {
            p          = inputs[i];
            float conv = fmaf(w0, s0, 0.0F);
            conv       = fmaf(w1, s1, conv);
            conv       = fmaf(w2, s2, conv);
            conv       = fmaf(w3, p, conv);
            result     = silu(conv);
        }
        const __nv_bfloat16 output = __float2bfloat16_rn(result);
        if (token < end) out[column * step] = output;
        if (token >= valid) { continue; }
        // Tile zero owns the initial slot. A later tile writing it would
        // race the three initial loads, so let tile zero publish it below.
        if (first == 0 || token != delta) publish.publish(token, batch, row, s1, s2, p);
        s0 = s1;
        s1 = s2;
        s2 = p;
    }
    if (first == 0 && delta >= Tile && delta < valid) {
        const auto* src = projected + (std::int64_t(batch) * width + delta - 2) * channels;
        publish.publish(delta, batch, row, __bfloat162float(src[row]),
                        __bfloat162float(src[channels + row]),
                        __bfloat162float(src[2LL * channels + row]));
    }
}

// Batches supply enough work to pair adjacent channels. A single
// request uses the scalar tile above to keep enough CTAs available.
template <int Tile, class Publish>
__global__ void gdn_projected_pair_kernel(
    const __nv_bfloat16* __restrict__ projected, const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* state_read, const std::int32_t* __restrict__ valid_columns,
    const std::int32_t* __restrict__ initial_state_slots, __nv_bfloat16* __restrict__ query,
    __nv_bfloat16* __restrict__ key, __nv_bfloat16* __restrict__ value, std::int32_t width,
    std::int32_t query_rows, std::int32_t key_rows, std::int32_t value_rows, Publish publish) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const std::int32_t channels = query_rows + key_rows + value_rows;
    const std::int32_t row = 2 * static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= channels) { return; }
    const std::int32_t batch = static_cast<std::int32_t>(blockIdx.y);

    std::int32_t valid = valid_columns == nullptr ? width : valid_columns[batch];
    valid              = valid < 0 ? 0 : (valid > width ? width : valid);
    static_assert(Tile >= 3);
    const int first   = int(blockIdx.z) * Tile;
    const int initial = initial_state_slots[batch];
    const int delta   = initial - publish.snapshot_base_slots[batch];
    const int end     = first + min(Tile, width - first);
    // After the first tile the three predecessors come from the immutable
    // projection, not from another block's published snapshot.
    const auto* past = first == 0
                           ? state_read + std::int64_t(initial) * 3 * channels
                           : projected + (std::int64_t(batch) * width + first - 3) * channels;
    const auto load  = [](const __nv_bfloat16* src) {
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src));
    };
    const auto store = [](__nv_bfloat16* dst, float2 v) {
        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v.x, v.y);
    };
    // The snapshot includes three pairs. Round each value at the same
    // point as SnapshotHistoryPublish.
    const auto save = [&](int token, float2 u, float2 v, float2 x) {
        const auto slot = std::int64_t(publish.snapshot_base_slots[batch]) + token;
        auto* dst       = publish.state_write + slot * 3 * channels + row;
        store(dst, u);
        store(dst + channels, v);
        store(dst + 2LL * channels, x);
    };
    float2 s0       = first < valid ? load(&past[row]) : float2{};
    float2 s1       = first < valid ? load(&past[channels + row]) : float2{};
    float2 s2       = first < valid ? load(&past[2LL * channels + row]) : float2{};
    const float2 w0 = load(&conv_weight[row]);
    const float2 w1 = load(&conv_weight[channels + row]);
    const float2 w2 = load(&conv_weight[2LL * channels + row]);
    const float2 w3 = load(&conv_weight[3LL * channels + row]);

    float2 inputs[Tile];
#pragma unroll
    for (int i = 0; i < Tile; ++i) {
        const auto col = std::int64_t(batch) * width + first + i;
        inputs[i]      = first + i < valid ? load(&projected[col * channels + row]) : float2{};
    }
    const int step = row < query_rows              ? query_rows
                     : row < query_rows + key_rows ? key_rows
                                                   : value_rows;
    auto* out      = row < query_rows              ? query + row
                     : row < query_rows + key_rows ? key + (row - query_rows)
                                                   : value + (row - query_rows - key_rows);
#pragma unroll
    for (int i = 0; i < Tile; ++i) {
        const int token = first + i;

        const std::int64_t column = static_cast<std::int64_t>(batch) * width + token;
        float2 result{};
        const auto p = inputs[i];
        if (token < valid) {
            float x = fmaf(w0.x, s0.x, 0.0F), y = fmaf(w0.y, s0.y, 0.0F);
            x        = fmaf(w1.x, s1.x, x);
            y        = fmaf(w1.y, s1.y, y);
            x        = fmaf(w2.x, s2.x, x);
            y        = fmaf(w2.y, s2.y, y);
            result.x = silu(fmaf(w3.x, p.x, x));
            result.y = silu(fmaf(w3.y, p.y, y));
        }
        if (token < end) store(out + column * step, result);
        if (token >= valid) { continue; }
        // Tile zero owns the initial slot. A later tile writing it would
        // race the three initial loads, so let tile zero publish it below.
        if (first == 0 || token != delta) save(token, s1, s2, p);
        s0 = s1;
        s1 = s2;
        s2 = p;
    }
    if (first == 0 && delta >= Tile && delta < valid) {
        const auto* src = projected + (std::int64_t(batch) * width + delta - 2) * channels;
        save(delta, load(&src[row]), load(&src[channels + row]), load(&src[2LL * channels + row]));
    }
}

// The grid of a call of `channels` rows and `batch` sequences: a grid of 256-thread blocks that
// does not cover the SMs once (one sequence: the channels over 256) takes 64-thread blocks: four
// times the blocks, each thread's work unchanged. The compiled Qwen3.6 35B-A3B instance this
// replaced took them at T = 4 (40 blocks of 256 against 170 SMs, 160 of 64 measured faster); the
// rule extends that to every width and geometry (r64).
struct ConvGrid {
    int threads;
    dim3 grid;

    ConvGrid(std::int32_t channels, std::int64_t batch) {
        constexpr int kThreads       = 256;
        constexpr int kNarrowThreads = 64;
        const std::int64_t wide      = (channels + kThreads - 1) / kThreads * batch;
        threads                      = wide < device_class().sms ? kNarrowThreads : kThreads;
        grid = dim3((channels + threads - 1) / threads, static_cast<unsigned>(batch));
    }
};

template <int StaticWidth, class Publish>
void launch(const Tensor& projected, const Tensor& conv_weight, const Tensor& state_read,
            const Tensor& valid_columns, const Tensor& initial_state_slots, Tensor& query,
            Tensor& key, Tensor& value, Publish publish, cudaStream_t stream) {
    ConvGrid shape(projected.ne[0], projected.ne[2]);
    auto kernel = gdn_projected_conv_kernel<StaticWidth, Publish>;
    if constexpr (StaticWidth == 0) {
        if (projected.ne[1] > 4) kernel = gdn_projected_conv_kernel<0, Publish, true>;
    }
    if constexpr (StaticWidth == 0) {
        constexpr int tile = 4;
        const int width    = projected.ne[1];
        if (projected.ne[2] == 1 && width >= 2 * tile && width <= 65535 * tile) {
            shape.grid.z = (width + tile - 1) / tile;
            kernel       = gdn_projected_tiles_kernel<tile, Publish>;
        }
        // An almost empty final tile on a large ragged batch can cost
        // more than the channel pairing saves.
        const bool short_tail = valid_columns.data && projected.ne[2] > tile && width < 3 * tile;
        if (projected.ne[2] > 1 && width >= 2 * tile && width <= 16 && !short_tail) {
            const auto aligned = [](const void* p) {
                return reinterpret_cast<std::uintptr_t>(p) % alignof(__nv_bfloat162) == 0;
            };
            if ((query.ne[0] | key.ne[0] | value.ne[0]) % 2 == 0 && aligned(projected.data) &&
                aligned(conv_weight.data) && aligned(state_read.data) &&
                aligned(publish.state_write) && aligned(query.data) && aligned(key.data) &&
                aligned(value.data)) {
                shape.threads = 128;
                shape.grid.x  = (projected.ne[0] + 255) / 256;
                shape.grid.z  = (width + tile - 1) / tile;
                kernel        = gdn_projected_pair_kernel<tile, Publish>;
            }
        }
    }
    kernel<<<shape.grid, shape.threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(projected.data),
        static_cast<const __nv_bfloat16*>(conv_weight.data),
        static_cast<const __nv_bfloat16*>(state_read.data),
        valid_columns.data == nullptr ? nullptr
                                      : static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<__nv_bfloat16*>(query.data), static_cast<__nv_bfloat16*>(key.data),
        static_cast<__nv_bfloat16*>(value.data), projected.ne[1], query.ne[0], key.ne[0],
        value.ne[0], publish);
    CUDA_CHECK(cudaGetLastError());
}

template <class Publish>
void dispatch(const Tensor& projected, const Tensor& conv_weight, const Tensor& state_read,
              const Tensor& valid_columns, const Tensor& initial_state_slots, Tensor& query,
              Tensor& key, Tensor& value, Publish publish, cudaStream_t stream) {
    if (query.ne[0] <= 0 || key.ne[0] <= 0 || value.ne[0] <= 0 ||
        projected.ne[0] != query.ne[0] + key.ne[0] + value.ne[0]) {
        throw std::invalid_argument("GDN projected-conv: q/k/v rows must partition the channels");
    }
    if (projected.ne[1] == 4) {
        launch<4>(projected, conv_weight, state_read, valid_columns, initial_state_slots, query,
                  key, value, publish, stream);
    } else {
        launch<0>(projected, conv_weight, state_read, valid_columns, initial_state_slots, query,
                  key, value, publish, stream);
    }
}

} // namespace

void gdn_projected_conv_snapshot_launch(const Tensor& projected, const Tensor& conv_weight,
                                        Tensor& conv_states, const Tensor& valid_columns,
                                        const Tensor& initial_state_slots,
                                        const Tensor& snapshot_base_slots, Tensor& query,
                                        Tensor& key, Tensor& value, cudaStream_t stream) {
    dispatch(projected, conv_weight, conv_states, valid_columns, initial_state_slots, query, key,
             value,
             SnapshotHistoryPublish{static_cast<__nv_bfloat16*>(conv_states.data),
                                    static_cast<const std::int32_t*>(snapshot_base_slots.data),
                                    projected.ne[0]},
             stream);
}

} // namespace ninferno::ops::detail
