#include "bench.h"
#include <math_constants.h>
namespace prompt {
inline constexpr unsigned kFullWarpMask=0xffffffffu;
inline constexpr float kLog2E=1.4426950408889634F;
template<int H>struct Geo{static constexpr int kHeadDim=256,QHeads=H;};
template <class G>
__device__ __forceinline__ std::int64_t causal_q_index(int head, int d, int token = 0) {
    return d + static_cast<std::int64_t>(G::kHeadDim) *
                   (head + static_cast<std::int64_t>(G::QHeads) * token);
}
template <class G>
__device__ __forceinline__ std::int64_t causal_partial_index(int head, int d, int token, int split,
                                                             int tokens) {
    return d + static_cast<std::int64_t>(G::kHeadDim) *
                   (head + static_cast<std::int64_t>(G::QHeads) *
                               (token + static_cast<std::int64_t>(tokens) * split));
}
template <class G>
__device__ __forceinline__ std::int64_t causal_stat_index(int head, int token, int split,
                                                          int tokens) {
    return head + static_cast<std::int64_t>(G::QHeads) *
                      (token + static_cast<std::int64_t>(tokens) * split);
}
template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}
template <int Columns>
__device__ __forceinline__ void hadamard_d32_columns_inplace(float (&values)[Columns], int lane) {
    constexpr unsigned FullMask = 0xffffffffu;

    // (-value) + peer rounds exactly as peer - value, signed zeros included, so the lane's side of
    // the butterfly is a sign rather than a branch: a lane-dependent select around the shuffles
    // made ptxas guard each one with its own divergent branch (a short
    // prompt launch on an RTX 3090 43.7 -> 33.5 us).
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        const float sign = (lane & stride) == 0 ? 1.0f : -1.0f;
#pragma unroll
        for (int column = 0; column < Columns; ++column) {
            const float value = values[column];
            const float peer  = __shfl_xor_sync(FullMask, value, stride);
            values[column]    = __fadd_rn(__fmul_rn(sign, value), peer);
        }
    }
}

// Factorized H256 support for latency-oriented kernels that distribute one D256 row across four
// G64 warps. The H64 fragments are intentionally unnormalized; the final H4 leaf applies 2^-4.
__device__ __forceinline__ void hadamard_d64_fragment_inplace(float (&values)[2], int lane) {
    hadamard_d32_columns_inplace(values, lane);
    const float low  = values[0];
    const float high = values[1];
    values[0]        = __fadd_rn(low, high);
    values[1]        = __fsub_rn(low, high);
}

__device__ __forceinline__ float
normalized_hadamard_d256_group_value_from_h64(float x0, float x1, float x2, float x3, int group) {
    const float y0  = (group & 1) == 0 ? __fadd_rn(x0, x1) : __fsub_rn(x0, x1);
    const float y1  = (group & 1) == 0 ? __fadd_rn(x2, x3) : __fsub_rn(x2, x3);
    const float out = (group & 2) == 0 ? __fadd_rn(y0, y1) : __fsub_rn(y0, y1);
    return __fmul_rn(out, 0x1p-4f);
}

// One full warp owns one D256 row. Lane l carries dimensions l+32*r in values[r]. The fixed
// normalized Sylvester transform is shared by persistent K preparation and transient Q
// preparation; it never materializes an intermediate row outside registers.
__device__ __forceinline__ void normalized_hadamard_d256_inplace(float (&values)[8], int lane) {
    hadamard_d32_columns_inplace(values, lane);

#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int offset = 0; offset < span; ++offset) {
                const float low              = values[base + offset];
                const float high             = values[base + offset + span];
                values[base + offset]        = __fadd_rn(low, high);
                values[base + offset + span] = __fsub_rn(low, high);
            }
        }
    }

#pragma unroll
    for (float& value : values) { value = __fmul_rn(value, 0x1p-4f); }
}

// The same transform of several rows, row r's values at 8 r. Stage by stage over all of them: a
// warp issues the shuffles of the other rows while it waits for those of one.
template <int Values>
__device__ __forceinline__ void normalized_hadamard_d256_rows_inplace(float (&values)[Values],
                                                                      int lane) {
    static_assert(Values % 8 == 0);
    hadamard_d32_columns_inplace(values, lane);
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < Values; base += 2 * span) {
#pragma unroll
            for (int offset = 0; offset < span; ++offset) {
                const float low              = values[base + offset];
                const float high             = values[base + offset + span];
                values[base + offset]        = __fadd_rn(low, high);
                values[base + offset + span] = __fsub_rn(low, high);
            }
        }
    }
#pragma unroll
    for (float& value : values) { value = __fmul_rn(value, 0x1p-4f); }
}

__device__ __forceinline__ float exp2_approx_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float exp_approx_ftz(float x) { return exp2_approx_ftz(x * kLog2E); }

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // NINFERNO-SPECIAL(arch:sm75): cvt.rn.bf16x2.f32 is sm_80; the library's round-to-nearest-even
    // conversion gives the same bits.
    const __nv_bfloat162 packed = __floats2bfloat162_rn(lo, hi);
    return load_vec<std::uint32_t>(&packed);
#else
    std::uint32_t out;
    const std::uint32_t lo_bits = __float_as_uint(lo);
    const std::uint32_t hi_bits = __float_as_uint(hi);
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(hi_bits), "r"(lo_bits));
    return out;
#endif
}

__device__ __forceinline__ std::uint32_t pack_f16x2(float lo, float hi) {
    const __half2 packed = __floats2half2_rn(lo, hi);
    return load_vec<std::uint32_t>(&packed);
}

struct CausalPromptPartials {
    __half* values = nullptr;
    float2* stats  = nullptr;
};

__device__ __forceinline__ float causal_prompt_rescale(float previous, float scaled_maximum,
                                                       float scale) {
    return exp2_approx_ftz(__fmul_rn(previous, scale) - scaled_maximum);
}

// A row's blocks fold in order, the state of those before and the next both rescaled to the larger
// maximum. The values of either are means under the row's probabilities, in units of 2^7: they go
// through memory as FP16 (three bits more than the output's BF16), half the bytes of a sum, and a
// mean of INT8 codes of the largest FP16 scale is finite there.
inline constexpr float kCausalPromptStateUnit = 128.0f;

// What takes a block's sums, in units of 2^shift, to the means that it folds with.
__device__ __forceinline__ float causal_prompt_mean_scale(float block_sum, int shift) {
    return block_sum > 0.0f
               ? __fmul_rn(__frcp_rn(block_sum), ldexpf(1.0f / kCausalPromptStateUnit, shift))
               : 0.0f;
}

struct CausalPromptFold {
    float maximum;
    float sum;
    float state_scale;
    float block_scale;

    // The state's value and the block's, of one dimension: the next state's value.
    __device__ __forceinline__ float operator()(float state, float block) const {
        return __fmaf_rn(state, state_scale, __fmul_rn(block, block_scale));
    }
};

// Values as they stand in memory. The state takes this after every fold, the row's last too: how
// many blocks a launch holds past a row's last key is not in its bytes then.
__device__ __forceinline__ float2 causal_prompt_halves(float2 v) {
    return __half22float2(__float22half2_rn(v));
}

// The first block's state: a maximum of -infinity, a sum and values of zero.
__device__ __forceinline__ CausalPromptFold causal_prompt_fold(float state_maximum, float state_sum,
                                                               float block_maximum, float block_sum,
                                                               float scale) {
    const bool first    = state_maximum == -CUDART_INF_F;
    const float maximum = fmaxf(state_maximum, block_maximum);
    const float scaled  = __fmul_rn(maximum, scale);
    const float kept =
        first ? 0.0f : __fmul_rn(state_sum, causal_prompt_rescale(state_maximum, scaled, scale));
    const float taken =
        first ? block_sum
              : __fmul_rn(block_sum, causal_prompt_rescale(block_maximum, scaled, scale));
    const float sum     = kept + taken;
    const float inverse = sum > 0.0f ? __frcp_rn(sum) : 0.0f;
    return {maximum, sum, __fmul_rn(kept, inverse), first ? 1.0f : __fmul_rn(taken, inverse)};
}

// Where a call finds its keys and which of its tokens a launch takes: `width` of them from
// `first_token` on, whose queries and output the launch's pointers begin at.
struct CausalPromptMetadata {
    const std::int32_t* tables;
    const std::int32_t* valid_columns;
    const std::int32_t* table_rows;
    std::int32_t table_stride;
    std::int32_t first_token = 0;

    __device__ __forceinline__ std::int32_t valid_tokens(std::int32_t width) const {
        return valid_columns ? max(0, min(valid_columns[0] - first_token, width)) : width;
    }

    __device__ __forceinline__ const std::int32_t* block_table() const {
        return tables + (table_rows ? static_cast<std::int64_t>(table_rows[0]) * table_stride : 0);
    }
};

namespace old {
template <class G, bool Scan = false, bool Rotated = false>
__global__ __launch_bounds__(256) void causal_prompt_merge_kernel(
    CausalPromptPartials partial, CausalPromptMetadata metadata, std::int32_t width,
    std::int32_t blocks, std::int32_t state, bool first, bool last, float scale,
    __nv_bfloat16* __restrict__ out) {
    constexpr int kAhead = 4; // blocks whose values are in flight together
    const int lane       = threadIdx.x & 31;
    const int row        = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    const int head       = row % G::QHeads;
    const int token      = row / G::QHeads;
    if (token >= width) { return; }
    const bool valid     = token < metadata.valid_tokens(width);
    const float scale_l2 = scale * kLog2E;
    // A lane has 16 dimensions of its row side by side, as eight pairs.
    const auto pairs_of = [&](int block) {
        return reinterpret_cast<uint4*>(
            &partial.values[causal_partial_index<G>(head, lane * 8, token, block, width)]);
    };
    const auto state_stat = causal_stat_index<G>(head, token, state, width);
    float values[8];
    const auto unpack = [](uint4 v, float (&to)[8]) {
        const float2 a = __half22float2(load_vec<__half2>(&v.x));
        const float2 b = __half22float2(load_vec<__half2>(&v.y));
        const float2 c = __half22float2(load_vec<__half2>(&v.z));
        const float2 d = __half22float2(load_vec<__half2>(&v.w));
        to[0] = a.x, to[1] = a.y, to[2] = b.x, to[3] = b.y;
        to[4] = c.x, to[5] = c.y, to[6] = d.x, to[7] = d.y;
    };
    const auto pack = [&]() {
        return make_uint4(pack_f16x2(values[0], values[1]), pack_f16x2(values[2], values[3]),
                          pack_f16x2(values[4], values[5]), pack_f16x2(values[6], values[7]));
    };
    unpack(first ? make_uint4(0U, 0U, 0U, 0U) : load_vec<uint4>(pairs_of(state)), values);
    const float2 before =
        first ? make_float2(-CUDART_INF_F, 0.0f) : load_vec<float2>(&partial.stats[state_stat]);
    float maximum = before.x;
    float sum     = before.y;
    for (int from = 0; valid && from < blocks; from += 32) {
        const auto stat     = causal_stat_index<G>(head, token, from + lane, width);
        const float2 own    = from + lane < blocks ? load_vec<float2>(&partial.stats[stat])
                                                   : make_float2(-CUDART_INF_F, 0.0f);
        if constexpr (Scan) {
            // A maximum depends on the preceding maxima but not on the running sum.
            // Scan them in the warp and calculate both rescalings before folding the values.
            const unsigned live = __ballot_sync(0xffffffffu, own.x != -CUDART_INF_F);
            const int end       = 32 - __clz(live);
            if (!end) continue;
            float prefix = fmaxf(maximum, own.x);
#pragma unroll
            for (int step = 1; step < 32; step *= 2) {
                const float m = __shfl_up_sync(0xffffffffu, prefix, step);
                if (lane >= step) prefix = fmaxf(m, prefix);
            }
            const float peer   = __shfl_up_sync(0xffffffffu, prefix, 1);
            const float prev   = lane == 0 ? maximum : peer;
            const float scaled = __fmul_rn(prefix, scale_l2);
            const float keep =
                prev == -CUDART_INF_F ? 0.0f : causal_prompt_rescale(prev, scaled, scale_l2);
            const float take =
                prev == -CUDART_INF_F
                    ? own.y
                    : __fmul_rn(own.y, causal_prompt_rescale(own.x, scaled, scale_l2));
            const int initial = maximum == -CUDART_INF_F ? __ffs(live) - 1 : -1;
            maximum           = __shfl_sync(0xffffffffu, prefix, 31);
            for (int i = 0; i < end; i += kAhead) {
                // Keep the full panel free of per-block predicates. The tail may contain holes.
                const auto fold_panel = [&]<bool Full>() {
                    uint4 tiles[kAhead];
#pragma unroll
                    for (int j = 0; j < kAhead; j++)
                        if (Full || i + j < end) tiles[j] = load_vec<uint4>(pairs_of(from + i + j));
#pragma unroll
                    for (int j = 0; j < kAhead; j++) {
                        if (!Full && !(live & (1u << (i + j)))) continue;
                        const float kept    = __fmul_rn(sum, __shfl_sync(0xffffffffu, keep, i + j));
                        const float taken   = __shfl_sync(0xffffffffu, take, i + j);
                        sum                 = kept + taken;
                        const float inverse = sum > 0.0f ? __frcp_rn(sum) : 0.0f;
                        const CausalPromptFold fold{maximum, sum, __fmul_rn(kept, inverse),
                                                    i + j == initial ? 1.0f
                                                                     : __fmul_rn(taken, inverse)};
                        float block[8];
                        unpack(tiles[j], block);
#pragma unroll
                        for (int l = 0; l < 8; l += 2) {
                            const auto v  = causal_prompt_halves(make_float2(
                                fold(values[l], block[l]), fold(values[l + 1], block[l + 1])));
                            values[l]     = v.x;
                            values[l + 1] = v.y;
                        }
                    }
                };
                constexpr unsigned mask = (1u << kAhead) - 1;
                if (((live >> i) & mask) == mask)
                    fold_panel.template operator()<true>();
                else
                    fold_panel.template operator()<false>();
            }
        } else {
            const float lanes_m = own.x;
            const float lanes_l = own.y;
            for (int i = 0; i < 32 && from + i < blocks; i += kAhead) {
                uint4 part[kAhead];
#pragma unroll
                for (int j = 0; j < kAhead; ++j) {
                    part[j] = from + i + j < blocks ? load_vec<uint4>(pairs_of(from + i + j))
                                                    : make_uint4(0U, 0U, 0U, 0U);
                }
#pragma unroll
                for (int j = 0; j < kAhead; ++j) {
                    const float block_maximum = __shfl_sync(0xffffffffu, lanes_m, i + j);
                    const float block_sum     = __shfl_sync(0xffffffffu, lanes_l, i + j);
                    if (block_maximum == -CUDART_INF_F) { continue; } // past the row's last key
                    const auto fold =
                        causal_prompt_fold(maximum, sum, block_maximum, block_sum, scale_l2);
                    maximum = fold.maximum;
                    sum     = fold.sum;
                    float block[8];
                    unpack(part[j], block);
#pragma unroll
                    for (int k = 0; k < 8; ++k) { values[k] = fold(values[k], block[k]); }
                    unpack(pack(), values); // causal_prompt_halves
                }
            }
        }
    }
    if (last) {
        if constexpr (Rotated) normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int k = 0; k < 8; ++k) values[k] *= kCausalPromptStateUnit;
        store_vec(reinterpret_cast<uint4*>(out + causal_q_index<G>(head, lane * 8, token)),
                  make_uint4(pack_bf16x2(values[0], values[1]), pack_bf16x2(values[2], values[3]),
                             pack_bf16x2(values[4], values[5]), pack_bf16x2(values[6], values[7])));
        return;
    }
    store_vec(pairs_of(state), pack());
    if (lane == 0) { store_vec(&partial.stats[state_stat], make_float2(maximum, sum)); }
}

}
// Panel: an entire parallel row fits the four-block lookahead.
// There is no state to resume or spill, and no second group.
template <class G, bool Scan = false, bool Rotated = false, int Panel = 0>
__global__ __launch_bounds__(256) void causal_prompt_merge_kernel(
    CausalPromptPartials partial, CausalPromptMetadata metadata, std::int32_t width,
    std::int32_t blocks, std::int32_t state, bool first, bool last, float scale,
    __nv_bfloat16* __restrict__ out) {
    static_assert(Panel == 0 || (!Scan && Panel >= 2 && Panel <= 4));
    if constexpr (Panel) blocks = Panel;
    constexpr int kAhead = Panel ? Panel : 4; // blocks whose values are in flight together
    const int lane       = threadIdx.x & 31;
    const int row        = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    const int head       = row % G::QHeads;
    const int token      = row / G::QHeads;
    if (token >= width) { return; }
    const bool valid     = token < metadata.valid_tokens(width);
    const float scale_l2 = scale * kLog2E;
    // A lane has 16 dimensions of its row side by side, as eight pairs.
    const auto pairs_of = [&](int block) {
        return reinterpret_cast<uint4*>(
            &partial.values[causal_partial_index<G>(head, lane * 8, token, block, width)]);
    };
    const auto state_stat = causal_stat_index<G>(head, token, state, width);
    float values[8];
    const auto unpack = [](uint4 v, float (&to)[8]) {
        const float2 a = __half22float2(load_vec<__half2>(&v.x));
        const float2 b = __half22float2(load_vec<__half2>(&v.y));
        const float2 c = __half22float2(load_vec<__half2>(&v.z));
        const float2 d = __half22float2(load_vec<__half2>(&v.w));
        to[0] = a.x, to[1] = a.y, to[2] = b.x, to[3] = b.y;
        to[4] = c.x, to[5] = c.y, to[6] = d.x, to[7] = d.y;
    };
    const auto pack = [&]() {
        return make_uint4(pack_f16x2(values[0], values[1]), pack_f16x2(values[2], values[3]),
                          pack_f16x2(values[4], values[5]), pack_f16x2(values[6], values[7]));
    };
    unpack((Panel || first) ? make_uint4(0U, 0U, 0U, 0U) : load_vec<uint4>(pairs_of(state)),
           values);
    const float2 before = (Panel || first) ? make_float2(-CUDART_INF_F, 0.0f)
                                           : load_vec<float2>(&partial.stats[state_stat]);
    float maximum = before.x;
    float sum     = before.y;
    for (int from = 0; valid && from < (Panel ? 1 : blocks); from += 32) {
        const auto stat     = causal_stat_index<G>(head, token, from + lane, width);
        const float2 own    = from + lane < blocks ? load_vec<float2>(&partial.stats[stat])
                                                   : make_float2(-CUDART_INF_F, 0.0f);
        if constexpr (Scan) {
            // A maximum depends on the preceding maxima but not on the running sum.
            // Scan them in the warp and calculate both rescalings before folding the values.
            const unsigned live = __ballot_sync(0xffffffffu, own.x != -CUDART_INF_F);
            const int end       = 32 - __clz(live);
            if (!end) continue;
            float prefix = fmaxf(maximum, own.x);
#pragma unroll
            for (int step = 1; step < 32; step *= 2) {
                const float m = __shfl_up_sync(0xffffffffu, prefix, step);
                if (lane >= step) prefix = fmaxf(m, prefix);
            }
            const float peer   = __shfl_up_sync(0xffffffffu, prefix, 1);
            const float prev   = lane == 0 ? maximum : peer;
            const float scaled = __fmul_rn(prefix, scale_l2);
            const float keep =
                prev == -CUDART_INF_F ? 0.0f : causal_prompt_rescale(prev, scaled, scale_l2);
            const float take =
                prev == -CUDART_INF_F
                    ? own.y
                    : __fmul_rn(own.y, causal_prompt_rescale(own.x, scaled, scale_l2));
            const int initial = maximum == -CUDART_INF_F ? __ffs(live) - 1 : -1;
            maximum           = __shfl_sync(0xffffffffu, prefix, 31);
            for (int i = 0; i < end; i += kAhead) {
                // Keep the full panel free of per-block predicates. The tail may contain holes.
                const auto fold_panel = [&]<bool Full>() {
                    uint4 tiles[kAhead];
#pragma unroll
                    for (int j = 0; j < kAhead; j++)
                        if (Full || i + j < end) tiles[j] = load_vec<uint4>(pairs_of(from + i + j));
#pragma unroll
                    for (int j = 0; j < kAhead; j++) {
                        if (!Full && !(live & (1u << (i + j)))) continue;
                        const float kept    = __fmul_rn(sum, __shfl_sync(0xffffffffu, keep, i + j));
                        const float taken   = __shfl_sync(0xffffffffu, take, i + j);
                        sum                 = kept + taken;
                        const float inverse = sum > 0.0f ? __frcp_rn(sum) : 0.0f;
                        const CausalPromptFold fold{maximum, sum, __fmul_rn(kept, inverse),
                                                    i + j == initial ? 1.0f
                                                                     : __fmul_rn(taken, inverse)};
                        float block[8];
                        unpack(tiles[j], block);
#pragma unroll
                        for (int l = 0; l < 8; l += 2) {
                            const auto v  = causal_prompt_halves(make_float2(
                                fold(values[l], block[l]), fold(values[l + 1], block[l + 1])));
                            values[l]     = v.x;
                            values[l + 1] = v.y;
                        }
                    }
                };
                constexpr unsigned mask = (1u << kAhead) - 1;
                if (((live >> i) & mask) == mask)
                    fold_panel.template operator()<true>();
                else
                    fold_panel.template operator()<false>();
            }
        } else {
            const float lanes_m = own.x;
            const float lanes_l = own.y;
            for (int i = 0; i < (Panel ? kAhead : 32) && from + i < blocks; i += kAhead) {
                uint4 part[kAhead];
#pragma unroll
                for (int j = 0; j < kAhead; ++j) {
                    part[j] = from + i + j < blocks ? load_vec<uint4>(pairs_of(from + i + j))
                                                    : make_uint4(0U, 0U, 0U, 0U);
                }
#pragma unroll
                for (int j = 0; j < kAhead; ++j) {
                    const float block_maximum = __shfl_sync(0xffffffffu, lanes_m, i + j);
                    const float block_sum     = __shfl_sync(0xffffffffu, lanes_l, i + j);
                    if (block_maximum == -CUDART_INF_F) { continue; } // past the row's last key
                    if constexpr (Panel) {
                        if (j == 0) {
                            // The block mean was already rounded to FP16.
                            // The initial fold multiplies it by one and
                            // adds positive zero, including for -0 inputs.
                            maximum = fmaxf(-CUDART_INF_F, block_maximum);
                            sum     = __fadd_rn(0.f, block_sum);
                            unpack(part[j], values);
#pragma unroll
                            for (float& x : values) x = __fadd_rn(0.f, x);
                            continue;
                        }
                    }
                    const auto fold =
                        causal_prompt_fold(maximum, sum, block_maximum, block_sum, scale_l2);
                    maximum = fold.maximum;
                    sum     = fold.sum;
                    float block[8];
                    unpack(part[j], block);
#pragma unroll
                    for (int k = 0; k < 8; ++k) { values[k] = fold(values[k], block[k]); }
                    unpack(pack(), values); // causal_prompt_halves
                }
            }
        }
    }
    if (Panel || last) {
        if constexpr (Rotated) normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int k = 0; k < 8; ++k) values[k] *= kCausalPromptStateUnit;
        store_vec(reinterpret_cast<uint4*>(out + causal_q_index<G>(head, lane * 8, token)),
                  make_uint4(pack_bf16x2(values[0], values[1]), pack_bf16x2(values[2], values[3]),
                             pack_bf16x2(values[4], values[5]), pack_bf16x2(values[6], values[7])));
        return;
    }
    store_vec(pairs_of(state), pack());
    if (lane == 0) { store_vec(&partial.stats[state_stat], make_float2(maximum, sum)); }
}

template<int H,bool R>
void trial(int W,int blocks,bool masked) {
    using G=Geo<H>;
    int nr=W*H,n=nr*256;
    int live=masked?std::max(0,W-3):W;
    Buf<__half> v(n*blocks);
    Buf<float2> stats(nr*blocks);
    Buf<int> valid(1);
    Buf<B> out(n);
    auto x=vals<__half>(v.n,.125f);
    std::vector<float2> a(stats.n);
    constexpr float scale=.6931471805599453f/16.f;
    VALID(scale*kLog2E==.0625f);
    for(int i=0;i<nr*blocks;i++){
        int block=i/nr,row=i%nr;
        bool missing=row==0 || (block==0 && row%19==2) || (block>0 && (row%11==0|| (row+3*block)%7==5));
        if(missing){
            a[i]=make_float2(-INFINITY,0);
            std::fill_n(x.data()+256*i,256,__half(NAN));
        }else{
            float top=row<32 || row%17==0 ? float(int(rng()%9)-4)*16.f:float(int(rng()%255)-127)*.3f;
            a[i]=make_float2(top,1.f+(rng()%55)*.125f);
        }
    }
    x[256+4]=__half(-0.0f);v.up(x);stats.up(a);valid.up({live+64});
    CausalPromptPartials p{v.p,stats.p};
    CausalPromptMetadata md{nullptr,masked?valid.p:nullptr,nullptr,0,64};
    auto launch=[&](bool cand){
        auto fn=cand?(blocks==2?causal_prompt_merge_kernel<G,false,R,2>:
                                blocks==3?causal_prompt_merge_kernel<G,false,R,3>:
                                blocks==4?causal_prompt_merge_kernel<G,false,R,4>:
                                causal_prompt_merge_kernel<G,false,R,false>):
                                old::causal_prompt_merge_kernel<G,false,R>;
        fn<<<(nr+7)/8,256,0,s>>>(p,md,W,blocks,blocks,true,true,scale,out.p);
    };
    std::vector<B> gold;
    check(launch,[&](bool candidate){
        auto y=out.get();
        if(!candidate)gold=y;else compare(y,gold);
        out.reset();
    });
    for(int row=0;row<nr;row++){
        if(row>=32&&row%17&&row/H<live)continue;
        float z[256]={},m=-INFINITY,total=0;
        for(int i=0;i<blocks&&row/H<live;i++){
            int idx=nr*i+row;
            if(a[idx].x==-INFINITY)continue;
            float top=std::max(a[idx].x,m);
            float prev=total*std::exp2((m-top)/16.f);
            float block=a[idx].y*std::exp2((a[idx].x-top)/16.f);
            total=prev+block;
            float inv=1.f/total;
            float keep=prev*inv, take=m==-INFINITY?1.f:block*inv;
            for(int j=0;j<256;j++){
                float b=float(x[256*idx+j])*take;
                z[j]=float(__half(std::fma(z[j],keep,b)));
            }
            m=top;
        }
        if(R)for(int step:{8,16,32,64,128,1,2,4})
            for(int j=0;j<256;j++)if(!(j&step)){
                float lo=z[j],hi=z[j+step];
                z[j]=lo+hi;z[j+step]=lo-hi;
            }
        for(int j=0;j<256;j++) {
            float want=float(B(z[j]*(R?8.f:128.f)));
            VALID(want==float(gold[row*256+j]));
        }
    }
    bench("ac30f",W,1,H,blocks,(R?1:0)+(masked?2:0),nr>=1024?8:40,launch);
}
template<int H> void sweep(){
    for(int W:{1,5,11,16,24,33,57,79,115,144})for(int count:{2,3,4,5})
    for(bool masked:{false,true}){
        trial<H,false>(W,count,masked);
        trial<H,true>(W,count,masked);
    }
}
void run(){sweep<8>();sweep<16>();sweep<24>();}
}


int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");prompt::run();CK(cudaStreamDestroy(s));return 0;}
