#pragma once

// The GDN input RMSNorm and a/b control projection as one SIMT kernel: one CTA per head and
// token tile computes both control dots and the token's complete sum of squares, applies the RMS
// scale after the dots, and writes the gates; the CTAs of a tile also write disjoint slices of h,
// so no separate norm kernel runs. A token's bytes depend on the geometry and `Threads` only, never
// on `Tile` or on the other tokens of the call.
//
// A step over K asks for the rows, the gains and every token's x before it uses any of them: one
// round trip to memory, where a load beside its use costs one a token.
//
// kD/kH fix the geometry at compile time (the registered 27B form); 0 reads it from d/heads.
// The a/b rows are BF16 (as, bs null), or with kQ8 Q8_G32_FP16 row-split rows: int8 codes at a
// row stride of d and one FP16 scale per 32 values at as/bs (a GGUF model's Q8_0 control), each
// value code * scale in FP32 before the same dots.
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_norm_gating_split_k.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninferno::ops::detail {

// Eight consecutive values of a control row as they lie in memory, and as FP32.
template <bool kQ8>
struct GdnControlRow8 {
    int4 bits; // kQ8: the codes in x and y, their scale in z

    __device__ __forceinline__ void load(const void* w, const unsigned short* scales, int row,
                                         int D, int base) {
        if constexpr (kQ8) {
            const uint2 c = *reinterpret_cast<const uint2*>(static_cast<const signed char*>(w) +
                                                            std::int64_t(row) * D + base);
            bits.x        = static_cast<int>(c.x);
            bits.y        = static_cast<int>(c.y);
            bits.z        = scales[std::int64_t(row) * (D / 32) + base / 32];
        } else {
            bits =
                load_vec<int4>(static_cast<const __nv_bfloat16*>(w) + std::int64_t(row) * D + base);
        }
    }

    __device__ __forceinline__ void decode(float (&out)[8]) const {
        if constexpr (kQ8) {
            const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(bits.z)));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const auto word = static_cast<unsigned>(i < 4 ? bits.x : bits.y);
                out[i] = float(static_cast<signed char>((word >> ((i & 3) * 8)) & 0xffU)) * scale;
            }
        } else {
            const auto* p = reinterpret_cast<const unsigned*>(&bits);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = bf16x2_bits_to_float2(p[i]);
                out[2 * i]     = f.x;
                out[2 * i + 1] = f.y;
            }
        }
    }
};

// The architecture this tree compiles for (one a tree: host and device code agree).
#if defined(NINFERNO_BUILD_ARCH)
inline constexpr int kGdnBuildArch = NINFERNO_BUILD_ARCH;
#else
inline constexpr int kGdnBuildArch = 0;
#endif

// The CTAs an SM must have room for: at a run-time geometry and up to two tokens a CTA those that
// the choice between this form and the split counts on (gdn_control_splits).
template <int Tile, int Threads, bool kRegistered>
inline constexpr int kGdnSimtCtas = kRegistered || Tile > 2
                                        ? 1
                                        : gdn_simt_ctas_an_sm(kGdnBuildArch, Threads, Tile);

template <int Tile, int Threads, int kD = 0, int kH = 0, bool kQ8 = false>
__global__
__launch_bounds__(Threads, (kGdnSimtCtas<Tile, Threads, kD != 0>)) void gdn_norm_gating_simt_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* nw, const void* aw, const void* bw,
    const unsigned short* as, const unsigned short* bs, const float* alog, const float* bias,
    __nv_bfloat16* h, float* g, float* beta, int tokens, float eps, int d, int heads) {
    // A programmatic dependent (the GDN input projection, which reads h) may launch now: it waits
    // for this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr int Warps = Threads / 32;
    const int D = kD != 0 ? kD : d, H = kH != 0 ? kH : heads;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, head = blockIdx.x,
              first = blockIdx.y * Tile;
    // The 16 bytes of token t's x at k; a tile's tokens past the call's last read the last again.
    const auto load_x = [&](int t, int k) {
        const int token = Tile == 1 ? first : min(first + t, tokens - 1);
        return load_vec<int4>(x + std::int64_t(token) * D + k);
    };
    const auto pair = [](const int4& v, int p) {
        return bf16x2_bits_to_float2(reinterpret_cast<const unsigned*>(&v)[p]);
    };
    constexpr bool kWarpTail = kD > 0 && kH > 0 && kD <= 32 * 8 * kH && Threads >= 64 && Tile <= 32;
    float log_scale = 0.f, offset = 0.f;
    if constexpr (kWarpTail) {
        log_scale = alog[head];
        offset    = bias[head];
    }
    float aa[Tile]{}, bb[Tile]{}, ss[Tile]{};
    for (int base = tid * 8; base < D; base += Threads * 8) {
        GdnControlRow8<kQ8> a_row, b_row;
        a_row.load(aw, as, head, D, base);
        b_row.load(bw, bs, head, D, base);
        const int4 nv = load_vec<int4>(nw + base);
        int4 xv[Tile];
#pragma unroll
        for (int t = 0; t < Tile; ++t) xv[t] = load_x(t, base);
        float af[8], bf[8];
        a_row.decode(af);
        b_row.decode(bf);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 n = pair(nv, p);
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                const float2 v = pair(xv[t], p);
                const float z0 = v.x * (1.0f + n.x), z1 = v.y * (1.0f + n.y);
                aa[t] = fmaf(af[2 * p + 1], z1, fmaf(af[2 * p], z0, aa[t]));
                bb[t] = fmaf(bf[2 * p + 1], z1, fmaf(bf[2 * p], z0, bb[t]));
                ss[t] = fmaf(v.y, v.y, fmaf(v.x, v.x, ss[t]));
            }
        }
    }
    float invs[Tile];
    __shared__ float inverse[Tile];
    if constexpr (kWarpTail) {
        // The entire normalized slice fits in warp zero. Warp one emits
        // the gates in parallel, in exactly the original order of sums.
        __shared__ float4 terms[Tile][Warps];
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
            aa[t] = warp_reduce_sum(aa[t]);
            bb[t] = warp_reduce_sum(bb[t]);
            ss[t] = warp_reduce_sum(ss[t]);
            if (lane == 0) { terms[t][warp] = {aa[t], bb[t], ss[t], 0.0F}; }
        }
        __syncthreads();
        if (warp == 1) {
            if (lane >= Tile) return;
            float a = 0, b = 0, s = 0;
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                a += terms[lane][w].x;
                b += terms[lane][w].y;
                s += terms[lane][w].z;
            }
            const float inv = rsqrtf(s / D + eps);

            if (first + lane < tokens) {
                const auto i = std::int64_t(first + lane) * H + head;
                g[i]         = -expf(log_scale) * softplus(a * inv + offset);
                beta[i]      = sigmoid(b * inv);
            }
        }
        if (warp != 0) return;
        float s = 0;
        if (lane < Tile) {
#pragma unroll
            for (int w = 0; w < Warps; ++w) s += terms[lane][w].z;
            s = rsqrtf(s / D + eps);
        }

#pragma unroll
        for (int t = 0; t < Tile; ++t) invs[t] = __shfl_sync(0xffffffffu, s, t);
    } else {
        __shared__ float partial[3][Tile][Warps];
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
            aa[t] = warp_reduce_sum(aa[t]);
            bb[t] = warp_reduce_sum(bb[t]);
            ss[t] = warp_reduce_sum(ss[t]);
            if (lane == 0) {
                partial[0][t][warp] = aa[t];
                partial[1][t][warp] = bb[t];
                partial[2][t][warp] = ss[t];
            }
        }
        __syncthreads();
        if (tid < Tile) {
            float a = 0, b = 0, s = 0;
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                a += partial[0][tid][w];
                b += partial[1][tid][w];
                s += partial[2][tid][w];
            }
            const float inv = rsqrtf(s / D + eps);
            inverse[tid]    = inv;
            if (first + tid < tokens) {
                const auto i = std::int64_t(first + tid) * H + head;
                g[i]         = -expf(alog[head]) * softplus(a * inv + bias[head]);
                beta[i]      = sigmoid(b * inv);
            }
        }
        __syncthreads();
    }
    // Disjoint h slices of 16-byte vectors across the heads avoid a separate norm kernel.
    const int vectors = (D / 8 + H - 1) / H;
    for (int v = tid; v < vectors; v += (kWarpTail ? 32 : Threads)) {
        const int k = 8 * (head * vectors + v);
        if (k >= D) break;
        const int4 nv = load_vec<int4>(nw + k);
        int4 xv[Tile];
#pragma unroll
        for (int t = 0; t < Tile; ++t) xv[t] = load_x(t, k);
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
            if (first + t >= tokens) continue;
            const float inv = kWarpTail ? invs[t] : inverse[t];
            int4 out;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 n = pair(nv, p), f = pair(xv[t], p);
                reinterpret_cast<__nv_bfloat162*>(&out)[p] =
                    __floats2bfloat162_rn(f.x * inv * (1 + n.x), f.y * inv * (1 + n.y));
            }
            *reinterpret_cast<int4*>(h + std::int64_t(first + t) * D + k) = out;
        }
    }
}

} // namespace ninferno::ops::detail
