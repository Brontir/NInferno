#include "core/weight.h"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_kernels.h"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_norm_gating_simt.cuh"
#include "core/device.h"

#include <cuda_bf16.h>

namespace ninferno::ops::detail {

namespace {

// The 27B projection keeps the reduction tree of gdn_norm_gating_simt_kernel. Adjacent heads
// use the same normalized x and the same sum of squares. A pair halves those loads and their
// reductions. Each CTA still owns complete heads and disjoint vectors of the normalized output.
template <int Tile, int Threads>
__global__ __launch_bounds__(Threads, (Threads == 512 ? 2 : 3)) void gdn_paired_control_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* nw, const __nv_bfloat16* aw,
    const __nv_bfloat16* bw, const float* alog, const float* bias, __nv_bfloat16* h, float* g,
    float* beta, int tokens, float eps) {
    constexpr int D = 5120, H = 48, Warps = Threads / 32;
    static_assert(D % 256 == 0 && D / 256 <= H / 2 && 2 * Tile <= 32);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int head = 2 * blockIdx.x, first = blockIdx.y * Tile;
    if (tid == 0) pdl::trigger_dependents();
    const auto load_x = [&](int t, int k) {
        const int token = min(first + t, tokens - 1);
        return load_vec<int4>(x + std::int64_t(token) * D + k);
    };
    const auto pair = [](const int4& v, int p) {
        return bf16x2_bits_to_float2(reinterpret_cast<const unsigned*>(&v)[p]);
    };
    const float log0 = alog[head], offset0 = bias[head];
    float a0[Tile]{}, b0[Tile]{}, a1[Tile]{}, b1[Tile]{}, ss[Tile]{};
    for (int base = tid * 8; base < D; base += Threads * 8) {
        GdnControlRow8<false> row_a0, row_b0, row_a1, row_b1;
        row_a0.load(aw, nullptr, head, D, base);
        row_b0.load(bw, nullptr, head, D, base);
        row_a1.load(aw, nullptr, head + 1, D, base);
        row_b1.load(bw, nullptr, head + 1, D, base);
        const int4 nv = load_vec<int4>(nw + base);
        int4 xv[Tile];
#pragma unroll
        for (int t = 0; t < Tile; ++t) xv[t] = load_x(t, base);
        float af0[8], bf0[8], af1[8], bf1[8];
        row_a1.decode(af1);
        row_b1.decode(bf1);
        row_a0.decode(af0);
        row_b0.decode(bf0);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 n = pair(nv, p);
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                const float2 v = pair(xv[t], p);
                const float z0 = v.x * (1.0f + n.x), z1 = v.y * (1.0f + n.y);
                a0[t] = fmaf(af0[2 * p + 1], z1, fmaf(af0[2 * p], z0, a0[t]));
                b0[t] = fmaf(bf0[2 * p + 1], z1, fmaf(bf0[2 * p], z0, b0[t]));
                a1[t] = fmaf(af1[2 * p + 1], z1, fmaf(af1[2 * p], z0, a1[t]));
                b1[t] = fmaf(bf1[2 * p + 1], z1, fmaf(bf1[2 * p], z0, b1[t]));
                ss[t] = fmaf(v.y, v.y, fmaf(v.x, v.x, ss[t]));
            }
        }
    }
    const float log1 = alog[head + 1], offset1 = bias[head + 1];
    __shared__ float4 terms[Warps][Tile];
    __shared__ float squares[Warps][Tile];
#pragma unroll
    for (int t = 0; t < Tile; ++t) {
        a0[t] = warp_reduce_sum(a0[t]);
        b0[t] = warp_reduce_sum(b0[t]);
        ss[t] = warp_reduce_sum(ss[t]);
        a1[t] = warp_reduce_sum(a1[t]);
        b1[t] = warp_reduce_sum(b1[t]);
        if (lane == 0) {
            squares[warp][t] = ss[t];
            terms[warp][t]   = {a0[t], b0[t], a1[t], b1[t]};
        }
    }
    __syncthreads();

    // Adjacent lanes emit adjacent heads. Warp zero can finish normalization in parallel.
    if (warp == 1 && lane < 2 * Tile) {
        const int t = lane / 2, other = lane & 1;
        float a = 0, b = 0, s = 0;
#pragma unroll
        for (int w = 0; w < Warps; ++w) {
            const auto ab = terms[w][t];
            a += other ? ab.z : ab.x;
            b += other ? ab.w : ab.y;
            s += squares[w][t];
        }
        const float inv = rsqrtf(s / D + eps);
        if (first + t < tokens) {
            const auto i = std::int64_t(first + t) * H + head + other;
            g[i]    = -expf(other ? log1 : log0) * softplus(a * inv + (other ? offset1 : offset0));
            beta[i] = sigmoid(b * inv);
        }
    }

    // One 256-channel stripe per CTA. The twenty stripes cover the entire hidden dimension.
    if (warp != 0 || blockIdx.x >= D / 256) return;
    float s = 0;
    if (lane < Tile) {
#pragma unroll
        for (int w = 0; w < Warps; ++w) s += squares[w][lane];
        s = rsqrtf(s / D + eps);
    }
    float invs[Tile];
#pragma unroll
    for (int t = 0; t < Tile; ++t) invs[t] = __shfl_sync(0xffffffffu, s, t);
    const int k   = (blockIdx.x * 32 + lane) * 8;
    const int4 nv = load_vec<int4>(nw + k);
    int4 xv[Tile];
#pragma unroll
    for (int t = 0; t < Tile; ++t) xv[t] = load_x(t, k);
#pragma unroll
    for (int t = 0; t < Tile; ++t) {
        if (first + t >= tokens) continue;
        int4 out;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 n = pair(nv, p), f = pair(xv[t], p);
            reinterpret_cast<__nv_bfloat162*>(&out)[p] =
                __floats2bfloat162_rn(f.x * invs[t] * (1 + n.x), f.y * invs[t] * (1 + n.y));
        }
        *reinterpret_cast<int4*>(h + std::int64_t(first + t) * D + k) = out;
    }
}
} // namespace

void bf16_gdn_norm_gating_proj_27_launch(const Tensor& x, const Tensor& norm_weight, float eps,
                                         Tensor& h, const Weight& a_weight, const Weight& b_weight,
                                         const Tensor& alog, const Tensor& bias, Tensor& g,
                                         Tensor& beta, cudaStream_t stream) {
    const auto launch = [&]<int T, int Threads>() {
        gdn_norm_gating_simt_kernel<T, Threads, 5120, 48>
            <<<dim3(48, (x.ne[1] + T - 1) / T), Threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const __nv_bfloat16*>(norm_weight.data),
                static_cast<const __nv_bfloat16*>(a_weight.qdata),
                static_cast<const __nv_bfloat16*>(b_weight.qdata), nullptr, nullptr,
                static_cast<const float*>(alog.data), static_cast<const float*>(bias.data),
                static_cast<__nv_bfloat16*>(h.data), static_cast<float*>(g.data),
                static_cast<float*>(beta.data), x.ne[1], eps, 5120, 48);
    };
    const auto paired = [&]<int T, int Threads>() {
        gdn_paired_control_kernel<T, Threads>
            <<<dim3(24, (x.ne[1] + T - 1) / T), Threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const __nv_bfloat16*>(norm_weight.data),
                static_cast<const __nv_bfloat16*>(a_weight.qdata),
                static_cast<const __nv_bfloat16*>(b_weight.qdata),
                static_cast<const float*>(alog.data), static_cast<const float*>(bias.data),
                static_cast<__nv_bfloat16*>(h.data), static_cast<float*>(g.data),
                static_cast<float*>(beta.data), x.ne[1], eps);
    };
    // Two or fewer tiles leave too few pairs to hide the extra work per CTA. Keep the
    // original thread count at each width, since it sets the FP32 reduction order.
    const int tokens = x.ne[1];
    if (tokens <= 2)
        launch.template operator()<1, 512>();
    else if (tokens <= 4)
        launch.template operator()<2, 512>();
    else if (tokens <= 14)
        paired.template operator()<2, 512>();
    else
        paired.template operator()<4, 256>();
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninferno::ops::detail
