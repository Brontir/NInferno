#pragma once

// FOLD (arXiv 2610.20392): a drafter's full-attention layer reads its context as a local window of
// exact positions and a far memory at one shared position, normalized apart and merged by their
// masses. The window: the last W context entries and the query block, the ordinary scores. The far
// memory: the entries before them, each key turned from its own position j to the shared one
// t - W - B (t the block's first position, B its width), so a block row r reads every far entry at
// distance W + B + r; their scores sharpened by alpha, their mass the l_alpha norm of the
// exponentiated scores. Under FOLD the full layer's cache stores its keys unrotated (draft.cpp):
// the far memory reads them as they are with each query turned once from its position p to
// p - shared (= W + B + r); the window turns its staged keys to their own positions.

#include "ops/common/dflash_rope.cuh"
#include "ops/softmax_attention/dense/context/window.cuh"

namespace ninferno::ops {

// Turns rows [0, rows) of a staged D128 tile by (base + row) f_i on pair (i, i + 64): the base angle
// in FP64 (dflash_rope.cuh, a large position), the row's in FP32 (row < 64), combined by the angle
// sum.
template <int Threads>
__device__ __forceinline__ void fold_rotate_tile(__nv_bfloat16* tile, int rows, double base, int tid) {
    constexpr int D    = 128;
    constexpr int Half = D / 2;
    // A second pass covers the other half of the frequencies for odd
    // warp counts. The inner loop visits only rows with the same pair.
    constexpr int Passes = Threads % Half == 0 ? 1 : 2;
#pragma unroll
    for (int pass = 0; pass < Passes; ++pass) {
        const int first = tid + pass * Threads;
        if (first >= rows * Half) continue;
        const int pair = first % Half;
        float s0, c0;
        rope_angle_sincos(base * kDflashRopeInvFrequency[pair], &s0, &c0);
#pragma unroll 4
        for (int row = first / Half; row < rows; row += Threads * Passes / Half) {
            float s1, c1;
            sincosf(static_cast<float>(row * kDflashRopeInvFrequency[pair]), &s1, &c1);
            const float c    = c0 * c1 - s0 * s1; // cos(a + b)
            const float s    = s0 * c1 + c0 * s1; // sin(a + b)
            __nv_bfloat16& x = tile[row * D + context_query_swz(row, pair)];
            __nv_bfloat16& y = tile[row * D + context_query_swz(row, pair + Half)];
            const float xf   = __bfloat162float(x);
            const float yf   = __bfloat162float(y);
            x                = __float2bfloat16(xf * c - yf * s);
            y                = __float2bfloat16(yf * c + xf * s);
        }
    }
}

// FOLD's window: the same last `window` entries, each unrotated key turned to its own position,
// and the query block (rotated as computed).
template <class Geometry>
struct FoldWindowPolicy : ContextWindowPolicy<Geometry> {
    using Geo                           = Geometry;
    static constexpr bool kRerotateKeys = true;

    template <int KeyBlock, int Threads>
    __device__ __forceinline__ bool rerotate(__nv_bfloat16* k_s, int key0, int valid_keys,
                                             int tid) const {
        static_assert(Geo::D == 128, "FOLD turns D128 keys (the DFlash RoPE table)");
        fold_rotate_tile<Threads>(k_s, valid_keys, static_cast<double>(key0), tid);
        return true;
    }
};

// The far memory: the context entries before the window, unrotated, against the turned queries;
// no query keys.
template <class Geometry>
struct FoldFarPolicy : ContextAttentionPolicy<Geometry> {
    using Geo                        = Geometry;
    static constexpr bool kQueryKeys = false;
    int far_end                      = 0; // the first window entry: entries [0, far_end) are far

    template <int KeyBlock>
    __device__ __forceinline__ int visible_tiles() const {
        return far_end / KeyBlock + (far_end % KeyBlock != 0);
    }

    __device__ __forceinline__ bool allow_context(int, int key) const { return key < far_end; }
};

// The far memory's queries: each query row (rotated at its position p) turned by -shared, so it
// reads an unrotated key at distance p - shared. One CTA owns eight heads of one query row.
// The two warps compute one phase per coordinate pair and reuse it across those heads.
template <class Geo, int Tokens>
__global__ void context_fold_query_kernel(const __nv_bfloat16* __restrict__ q,
                                          const std::int32_t* __restrict__ context_length,
                                          const std::int32_t* __restrict__ valid_columns,
                                          int window, __nv_bfloat16* __restrict__ q_far) {
    constexpr int Half = Geo::D / 2;
    const int token    = static_cast<int>(blockIdx.x);
    const int batch    = static_cast<int>(blockIdx.y);
    const std::int64_t base_index =
        (static_cast<std::int64_t>(batch) * Tokens + token) * Geo::Hq * Geo::D;
    const double shared =
        static_cast<double>(context_length[batch] - window - valid_columns[batch]);
    static_assert(Half == 64 && Geo::Hq == 32);
    constexpr int heads      = 8;
    const int pair           = threadIdx.x;
    const int first          = blockIdx.z * heads;
    const std::int64_t start = base_index + first * Geo::D + pair;
    float s, c;
    rope_angle_sincos(-shared * kDflashRopeInvFrequency[pair], &s, &c);
#pragma unroll
    for (int j = 0; j < heads; ++j) {
        const auto at         = start + j * Geo::D;
        const float x         = __bfloat162float(q[at]);
        const float y         = __bfloat162float(q[at + Half]);
        // Match the native multiply-add contraction of the original loop.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        const float rotated = __fmaf_rn(y, c, __fmul_rn(x, s));
#else
        const float rotated = __fmaf_rn(x, s, __fmul_rn(y, c));
#endif
        q_far[at]             = __float2bfloat16(x * c - y * s);
        q_far[at + Half]      = __float2bfloat16(rotated);
    }
}

template <class Geo, int Tokens, int WarpsPerCta, int KeyBlock, bool Far, typename KT = __nv_bfloat16,
          typename VT = __half>
__launch_bounds__(WarpsPerCta * 32, 2) __global__ void context_fold_partial_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ query_k,
    const __nv_bfloat16* __restrict__ query_v, const std::int32_t* __restrict__ context_length,
    const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ table_rows,
    const KT* __restrict__ context_k, const VT* __restrict__ context_v,
    const __half* __restrict__ context_k_scale, const __half* __restrict__ context_v_scale,
    const std::int32_t* __restrict__ block_tables, int physical_pages, int logical_pages,
    int max_context, int split_capacity, float scale, int window,
    __nv_bfloat16* __restrict__ partial_acc, float* __restrict__ partial_m,
    float* __restrict__ partial_l) {
    const int batch  = static_cast<int>(blockIdx.z);
    const int length = context_length[batch];
    const auto base  = [&](auto& policy) {
        policy.block_table    = block_tables + static_cast<std::int64_t>(logical_pages) * table_rows[batch];
        policy.physical_pages = physical_pages;
        policy.logical_pages  = logical_pages;
        policy.k_scale        = context_k_scale;
        policy.v_scale        = context_v_scale;
    };
    if constexpr (Far) {
        FoldFarPolicy<Geo> policy{};
        base(policy);
        policy.far_end = max(length - window, 0);
        context_query_split_partial_body<FoldFarPolicy<Geo>, Tokens, WarpsPerCta, KeyBlock, false>(
            q, query_k, query_v, valid_columns, context_k, context_v, policy, length, max_context,
            split_capacity, scale, partial_acc, partial_m, partial_l,
            static_cast<__nv_bfloat16*>(nullptr));
    } else {
        FoldWindowPolicy<Geo> policy{};
        base(policy);
        policy.window    = window;
        policy.key_block = KeyBlock;
        policy.first     = max(length - window, 0);
        context_query_split_partial_body<FoldWindowPolicy<Geo>, Tokens, WarpsPerCta, KeyBlock, false>(
            q, query_k, query_v, valid_columns, context_k, context_v, policy, length, max_context,
            split_capacity, scale, partial_acc, partial_m, partial_l,
            static_cast<__nv_bfloat16*>(nullptr));
    }
}

// The merge: o = (Z_N o_N + Z_F o_F) / (Z_N + Z_F), log Z_N the window's log-sum-exp, log Z_F the
// far branch's divided by alpha (its scores were alpha times the ordinary ones).
template <class Geo, int Tokens, bool Panel = false>
__launch_bounds__(128) __global__
    void context_fold_reduce_kernel(const __nv_bfloat16* __restrict__ window_acc,
                                    const float* __restrict__ window_m,
                                    const float* __restrict__ window_l, int window_splits,
                                    const __nv_bfloat16* __restrict__ far_acc,
                                    const float* __restrict__ far_m,
                                    const float* __restrict__ far_l, int far_splits,
                                    const std::int32_t* __restrict__ context_length,
                                    const std::int32_t* __restrict__ valid_columns, int max_context,
                                    int window, int window_key_block, int far_key_block,
                                    float alpha, __nv_bfloat16* __restrict__ out) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token  = static_cast<int>(blockIdx.y);
    const int batch  = static_cast<int>(blockIdx.z);
    const int d      = static_cast<int>(threadIdx.x);
    constexpr std::int64_t QueryElements = static_cast<std::int64_t>(Geo::D) * Geo::Hq * Tokens;
    constexpr std::int64_t StatElements  = static_cast<std::int64_t>(Geo::Hq) * Tokens;
    window_acc += QueryElements * window_splits * batch;
    window_m += StatElements * window_splits * batch;
    window_l += StatElements * window_splits * batch;
    far_acc += QueryElements * far_splits * batch;
    far_m += StatElements * far_splits * batch;
    far_l += StatElements * far_splits * batch;
    out += QueryElements * batch;
    if (q_head >= Geo::Hq || token >= Tokens || d >= Geo::D) { return; }
    const int length = context_length[batch];
    // As the plain reduce: a frontier the split bodies refused wrote no partials.
    if (length < 0 || length > max_context || valid_columns[batch] > Tokens ||
        token >= valid_columns[batch]) {
        out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(0.0f);
        return;
    }
    // select_key_block admits only 32 and 64.
    const auto active = [](int count, int key_block, int capacity) {
        const int tiles =
            (static_cast<unsigned>(count) + key_block - 1) >> (key_block == 32 ? 5 : 6);
        return tiles > 0 ? min(tiles, capacity) : 1;
    };
    float window_lse, window_value, far_lse, far_value;
    // The window's tiles start at a multiple of the tile height
    // (ContextWindowPolicy::context_count).
    const int window_begin = max(length - window, 0);
    const int window_count = length - (window_begin & -window_key_block);
    const int nw           = active(window_count, window_key_block, window_splits);
    const int nf           = active(length, far_key_block, far_splits);
    // One panel: process the two probability measures side by
    // side. Two warps per branch, two columns per lane. Exchange
    // normalized FP32 values only after each branch finishes.
    if constexpr (Panel) {
        static_assert(Geo::D == 128);
        const int branch = d / 64, pair = d % 64, lane = d & 31;
        const auto stat = context_query_stat_index<Tokens, Geo>(q_head, token, lane);
        if (length <= window) {
            // FoldFarPolicy accepts neither a context key nor a query
            // key here. Its normalized output and its mass are both zero.
            // Use the entire CTA for the window. Keep the final FP32 merge
            // and its signed-zero behavior even with only one nonempty side.
            const float m    = lane < nw ? window_m[stat] : -CUDART_INF_F;
            const float l    = lane < nw ? window_l[stat] : 0.f;
            const float peak = warp_max(fmaxf(m, -CUDART_INF_F));
            const float w    = peak == -CUDART_INF_F ? 0.f : expf(m - peak);
            float total = 0.f, num = 0.f;
            const auto fold = [&]<int Slots>() {
                __nv_bfloat16 x[Slots];
#pragma unroll
                for (int j = 0; j < Slots; ++j) {
                    if (j < nw)
                        x[j] = window_acc[context_query_partial_index<Tokens, Geo>(q_head, d, token,
                                                                                   j)];
                }
#pragma unroll
                for (int j = 0; j < Slots; ++j) {
                    const float weight = __shfl_sync(kFullWarpMask, w, j);
                    const float count  = __shfl_sync(kFullWarpMask, l, j);
                    if (j < nw) {
                        total += count * weight;
                        num += __bfloat162float(x[j]) * weight;
                    }
                }
            };
            if (nw <= 8)
                fold.template operator()<8>();
            else if (nw <= 16)
                fold.template operator()<16>();
            else if (nw <= 24)
                fold.template operator()<24>();
            else
                fold.template operator()<32>();
            const float ln = total > 0.f ? peak + logf(total) : -CUDART_INF_F;
            float result   = 0.f;
            if (ln > -CUDART_INF_F) {
                const float zw = expf(ln - ln);
                result         = (zw * (num / total) + 0.f) / zw;
            }
            out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(result);
            return;
        }
        const int n        = branch ? nf : nw;
        const float m      = lane < n ? (branch ? far_m : window_m)[stat] : -CUDART_INF_F;
        const float l      = lane < n ? (branch ? far_l : window_l)[stat] : 0.f;
        const auto* acc    = branch ? far_acc : window_acc;
        const float peak   = warp_max(fmaxf(m, -CUDART_INF_F));
        const float weight = peak == -CUDART_INF_F ? 0.f : expf(m - peak);
        float sum = 0.f, lo = 0.f, hi = 0.f;
        const auto combine = [&]<bool Full>() {
            // The producer leaves slots beyond the live count untouched.
            __nv_bfloat162 x[32];
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if (Full || j < n) {
                    const auto idx =
                        context_query_partial_index<Tokens, Geo>(q_head, pair * 2, token, j);
                    x[j] = load_vec<__nv_bfloat162>(acc + idx);
                }
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if (!Full && j >= n) break;
                const float w  = __shfl_sync(kFullWarpMask, weight, j);
                const float2 a = __bfloat1622float2(x[j]);
                sum += __shfl_sync(kFullWarpMask, l, j) * w;
                lo += a.x * w;
                hi += a.y * w;
            }
        };
        if (peak != -CUDART_INF_F) {
            if (n == 32)
                combine.template operator()<true>();
            else
                combine.template operator()<false>();
        }
        __shared__ float2 rows[2][64];
        __shared__ float mass[2];
        if (!pair) mass[branch] = sum > 0.f ? peak + logf(sum) : -CUDART_INF_F;
        rows[branch][pair] = sum > 0.f ? make_float2(lo / sum, hi / sum) : make_float2(0.f, 0.f);
        __syncthreads();
        const float ln = mass[0], lf = mass[1] == -CUDART_INF_F ? mass[1] : mass[1] / alpha;
        const float top = fmaxf(ln, lf);
        float value     = 0.f;
        if (top > -CUDART_INF_F) {
            const float zw = ln == -CUDART_INF_F ? 0.f : expf(ln - top);
            const float zf = lf == -CUDART_INF_F ? 0.f : expf(lf - top);
            const float2 a = rows[0][d / 2], b = rows[1][d / 2];
            const float near_value = (d & 1) ? a.y : a.x, far_pair = (d & 1) ? b.y : b.x;
            value = (zw * near_value + zf * far_pair) / (zw + zf);
        }
        out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(value);
        return;
    }
    // Warp zero stages the window and warp one the far memory. Each lane
    // owns up to two splits. Keep every output's two FMA chains in the
    // original order, including the per-branch normalization.
    __shared__ float weight[2][64];
    __shared__ float normalizer[2][64];
    __shared__ float peaks[2];
    if (d < 64) {
        const int half              = d / 32;
        const int lane              = d & 31;
        const int n                 = half == 0 ? nw : nf;
        const float* pm             = half == 0 ? window_m : far_m;
        const float* pl             = half == 0 ? window_l : far_l;
        const auto lo               = context_query_stat_index<Tokens, Geo>(q_head, token, lane);
        const auto hi               = lo + 32 * Geo::Hq * Tokens;
        const float ml              = lane < n ? pm[lo] : -CUDART_INF_F;
        const float mh              = lane + 32 < n ? pm[hi] : -CUDART_INF_F;
        const float peak            = warp_max(fmaxf(ml, mh));
        const float wl              = peak == -CUDART_INF_F ? 0.f : expf(ml - peak);
        const float wh              = peak == -CUDART_INF_F ? 0.f : expf(mh - peak);
        weight[half][lane]          = wl;
        weight[half][lane + 32]     = wh;
        normalizer[half][lane]      = lane < n ? pl[lo] : 0.f;
        normalizer[half][lane + 32] = lane + 32 < n ? pl[hi] : 0.f;
        if (!lane) peaks[half] = peak;
    }
    __syncthreads();
    const auto finish = [&](int half, int n, const __nv_bfloat16* acc, float& lse, float& value) {
        const float peak = peaks[half];
        if (peak == -CUDART_INF_F) {
            lse   = -CUDART_INF_F;
            value = 0.f;
            return;
        }
        float sum = 0.f, numerator = 0.f;
#pragma unroll 8
        for (int split = 0; split < n; ++split) {
            const auto idx = context_query_partial_index<Tokens, Geo>(q_head, d, token, split);
            const float w  = weight[half][split];
            sum += normalizer[half][split] * w;
            numerator += __bfloat162float(acc[idx]) * w;
        }
        lse   = sum > 0.f ? peak + logf(sum) : -CUDART_INF_F;
        value = sum > 0.f ? numerator / sum : 0.f;
    };
    finish(0, nw, window_acc, window_lse, window_value);
    finish(1, nf, far_acc, far_lse, far_value);
    far_lse = far_lse == -CUDART_INF_F ? far_lse : far_lse / alpha;
    const float top = fmaxf(window_lse, far_lse);
    float value     = 0.0f;
    if (top > -CUDART_INF_F) {
        const float zw = window_lse == -CUDART_INF_F ? 0.0f : expf(window_lse - top);
        const float zf = far_lse == -CUDART_INF_F ? 0.0f : expf(far_lse - top);
        value          = (zw * window_value + zf * far_value) / (zw + zf);
    }
    out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(value);
}

} // namespace ninferno::ops
