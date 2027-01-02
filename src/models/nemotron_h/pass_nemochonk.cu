// The NemoChonk forward (Mistral 5, #1608) of models/nemotron_h: the three-stream wide residual,
// the GDP mixer on the GDN Ops, the NoPE MQA attention, the dense relu^2 FFN and the latent
// shortcut MoE. The arithmetic is tools/convert's nano_ref.py's (the CPU oracle), block by block:
//
//   streams X [H, S, T] FP32, X_k = embedding at the start;
//   read(r)(X)        = rmsnorm(sum_k sigmoid(r_k) X_k)          (each port's norm)
//   write(w, g)(X, U) : X_k = (1 - f sigmoid(-g_k)) X_k + 2 sigmoid(w_k) U
//   shortcut block    : routed = MoE(rmsnorm(read(s)(X)))  before the mixer writes;
//                       X = write(mixer(read(X))); X = write(routed + shared(read(X)))
//   head              = final_norm(sum_k sigmoid(readout_k) X_k)
//
// GDP: each token's `householder` delta steps are consecutive GDN steps (ML5 gdp.py
// _expand_householder_updates): the decay on the first step only, q read on the last only; values
// padded from 64 to the GDN Ops' 128 rows (a zero row of v keeps its state row zero).

#include "models/nemotron_h/pass.h"
#include "models/nemotron_h/pass_nemochonk.h"
#include "models/common/expert_cache.h"

#include "ninferno/ops/embedding.h"
#include "ninferno/ops/gated_delta_net.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/linear_add.h"
#include "ninferno/ops/mamba2.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/rmsnorm.h"
#include "ninferno/ops/segmented_projection.h"

#include "ops/common/score_id_order.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <optional>
#include <cmath>
#include <stdexcept>
#include <variant>
#include <type_traits>
#include <vector>

namespace ninferno::models::nemotron_h {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0F / (1.0F + expf(-x)); }

// One block a token, single pass: an optional write X_k = (1 - f sigmoid(-g_k)) X_k + 2
// sigmoid(w_k) U, then one or two reads of the written streams, each RMSNormed with its own weight
// (the decode round's write -> read pairs in one launch). Each thread keeps its PER elements (h <=
// kWideThreads * PER) and issues every global load (streams, U, both norms' weights) before the
// first use: at one token the kernel is one block, its time the loads' round trips (the norm
// weights were read after the reduction, a second trip; RTX 5090: 6.4 us a launch, 100 a token).
constexpr int kWideThreads = 1024;
constexpr int kWideMaxPer  = 8;
constexpr int kWideStreams = 4;

template <int PER, bool Specialize = false, bool Write = true, bool Pair = true>
__global__ void __launch_bounds__(kWideThreads)
    wide_step_kernel(float* __restrict__ x, int h, int s, const float* __restrict__ write,
                     const float* __restrict__ retention, float max_forget,
                     const __nv_bfloat16* __restrict__ u, const float* __restrict__ logit_a,
                     const __nv_bfloat16* __restrict__ w_a, __nv_bfloat16* __restrict__ out_a,
                     const float* __restrict__ logit_b, const __nv_bfloat16* __restrict__ w_b,
                     __nv_bfloat16* __restrict__ out_b, float eps) {
    // With three streams, the absent fourth stream and unused read or write
    // ports are known before launch. Keep the general arithmetic path intact.
    if constexpr (Specialize) {
        s = 3;
        if constexpr (!Write) { u = nullptr; }
        if constexpr (!Pair) { out_b = nullptr; }
    }
    const int t = blockIdx.x;
    float* xt   = x + static_cast<std::size_t>(t) * h * s;
    __shared__ float red[2][kWideThreads / 32];
    float xv[kWideStreams][PER], uv[PER], wa[PER], wb[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = threadIdx.x + j * kWideThreads;
        uv[j] = wa[j] = wb[j] = 0.0F;
#pragma unroll
        for (int k = 0; k < kWideStreams; ++k) { xv[k][j] = 0.0F; }
        if (i < h) {
#pragma unroll
            for (int k = 0; k < kWideStreams; ++k) {
                if (k < s) { xv[k][j] = xt[k * h + i]; }
            }
            if (u != nullptr) { uv[j] = __bfloat162float(u[static_cast<std::size_t>(t) * h + i]); }
            wa[j] = __bfloat162float(w_a[i]);
            if (out_b != nullptr) { wb[j] = __bfloat162float(w_b[i]); }
        }
    }
    float fw[kWideStreams], g[kWideStreams], fa[kWideStreams], fb[kWideStreams];
    if constexpr (Specialize && Write) {
        // Each warp uses the same three coefficients per port. Compute one sigmoid per
        // live lane in groups of four, then broadcast each port's three results. The
        // fourth lane of each group must not read past the three-element tensor.
        const int lane   = threadIdx.x & 31;
        const int k      = lane & 3;
        const float* src = lane < 4 ? write : lane < 8 ? retention : lane < 12 ? logit_a : logit_b;
        const float in   = lane < (Pair ? 16 : 12) && k < 3 ? src[k] : 0.0F;
        const float signal = sigmoidf_(lane >= 4 && lane < 8 ? -in : in);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            fw[j] = 2.0F * __shfl_sync(0xffffffffU, signal, j);
            g[j]  = 1.0F - max_forget * __shfl_sync(0xffffffffU, signal, 4 + j);
            fa[j] = __shfl_sync(0xffffffffU, signal, 8 + j);
            fb[j] = Pair ? __shfl_sync(0xffffffffU, signal, 12 + j) : 0.0F;
        }
    } else {
#pragma unroll
        for (int k = 0; k < kWideStreams; ++k) {
            if (k < s) {
                fw[k] = u != nullptr ? 2.0F * sigmoidf_(write[k]) : 0.0F;
                g[k]  = u != nullptr ? 1.0F - max_forget * sigmoidf_(-retention[k]) : 1.0F;
                fa[k] = sigmoidf_(logit_a[k]);
                fb[k] = out_b != nullptr ? sigmoidf_(logit_b[k]) : 0.0F;
            }
        }
    }
    float ma[PER], mb[PER];
    float sa = 0.0F, sb = 0.0F;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = threadIdx.x + j * kWideThreads;
        ma[j] = mb[j] = 0.0F;
        if (i < h) {
#pragma unroll
            for (int k = 0; k < kWideStreams; ++k) {
                if (k < s) {
                    float v = xv[k][j];
                    if (u != nullptr) {
                        v             = g[k] * v + fw[k] * uv[j];
                        xt[k * h + i] = v;
                    }
                    ma[j] += fa[k] * v;
                    mb[j] += fb[k] * v;
                }
            }
            sa += ma[j] * ma[j];
            sb += mb[j] * mb[j];
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        sa += __shfl_xor_sync(0xffffffffU, sa, o);
        sb += __shfl_xor_sync(0xffffffffU, sb, o);
    }
    if ((threadIdx.x & 31) == 0) {
        red[0][threadIdx.x >> 5] = sa;
        red[1][threadIdx.x >> 5] = sb;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float va = threadIdx.x < blockDim.x / 32 ? red[0][threadIdx.x] : 0.0F;
        float vb = threadIdx.x < blockDim.x / 32 ? red[1][threadIdx.x] : 0.0F;
        for (int o = 16; o > 0; o >>= 1) {
            va += __shfl_xor_sync(0xffffffffU, va, o);
            vb += __shfl_xor_sync(0xffffffffU, vb, o);
        }
        if (threadIdx.x == 0) {
            red[0][0] = va;
            red[1][0] = vb;
        }
    }
    __syncthreads();
    const float ia = rsqrtf(red[0][0] / h + eps);
    const float ib = rsqrtf(red[1][0] / h + eps);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = threadIdx.x + j * kWideThreads;
        if (i < h) {
            const std::size_t o = static_cast<std::size_t>(t) * h + i;
            out_a[o]            = __float2bfloat16(ma[j] * ia * wa[j]);
            if (out_b != nullptr) { out_b[o] = __float2bfloat16(mb[j] * ib * wb[j]); }
        }
    }
}

// One block a token: the k largest sigmoid(logit) + bias, by repeated block argmax (ties to the
// lower id; NaN as -inf), into ids [T][k].
constexpr int kTopkThreads = 1024;

__global__ void __launch_bounds__(kTopkThreads)
    route_topk_kernel(const __nv_bfloat16* __restrict__ logits, int e,
                      const float* __restrict__ bias, int k, int* __restrict__ ids) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sv[kTopkThreads / 32];
    __shared__ int si[kTopkThreads / 32];
    float v[2];
    for (int j = 0; j < 2; ++j) {
        const int i = tid + j * kTopkThreads;
        float x     = -INFINITY;
        if (i < e) {
            x = sigmoidf_(__bfloat162float(logits[static_cast<std::size_t>(t) * e + i])) + bias[i];
            if (isnan(x)) x = -INFINITY;
        }
        v[j] = x;
    }
    for (int r = 0; r < k; ++r) {
        float best = v[0];
        int at     = tid;
        if (v[1] > best) {
            best = v[1];
            at   = tid + kTopkThreads;
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffU, best, o);
            const int oa   = __shfl_xor_sync(0xffffffffU, at, o);
            if (ob > best || (ob == best && oa < at)) {
                best = ob;
                at   = oa;
            }
        }
        if ((tid & 31) == 0) {
            sv[tid >> 5] = best;
            si[tid >> 5] = at;
        }
        __syncthreads();
        if (tid < 32) {
            best = sv[tid];
            at   = si[tid];
            for (int o = 16; o > 0; o >>= 1) {
                const float ob = __shfl_xor_sync(0xffffffffU, best, o);
                const int oa   = __shfl_xor_sync(0xffffffffU, at, o);
                if (ob > best || (ob == best && oa < at)) {
                    best = ob;
                    at   = oa;
                }
            }
            if (tid == 0) {
                si[0]                                    = at;
                ids[static_cast<std::size_t>(t) * k + r] = min(at, e - 1);
            }
        }
        __syncthreads();
        const int won = si[0];
        if (won == tid) v[0] = -INFINITY;
        if (won == tid + kTopkThreads) v[1] = -INFINITY;
        __syncthreads();
    }
}

// Prefetch only needs ids. Score the experts once across the CTA and hand the whole row
// to warp zero, keeping sixteen rank words per lane through all k picks.
constexpr int kPredictionExperts = 512;

__global__ void prediction_topk_kernel(const __nv_bfloat16* __restrict__ logits, int e,
                                       const float* __restrict__ bias, int k,
                                       int* __restrict__ ids) {
    constexpr unsigned mask = 0xffffffffU;
    constexpr int per       = kPredictionExperts / 32;
    const int tid = threadIdx.x, t = blockIdx.x;
    const unsigned missing = ops::ordered_score_bits(-CUDART_INF_F);
    // A lane owns consecutive ids. Padding rotates the bank on
    // the consumer load; ties across lanes reduce by a ballot.
    __shared__ unsigned row[32][per + 1];
    unsigned key = missing;
    if (tid < e) {
        const float v =
            sigmoidf_(__bfloat162float(logits[static_cast<std::size_t>(t) * e + tid])) + bias[tid];
        key = ops::ordered_score_bits(v);
    }
    row[tid / per][tid % per] = key;
    __syncthreads();
    if (tid >= 32) return;
    unsigned value[per];
#pragma unroll
    for (int j = 0; j < per; ++j) value[j] = row[tid][j];
    for (int r = 0; r < k; ++r) {
        unsigned score[per];
        int pos[per];
#pragma unroll
        for (int j = 0; j < per; ++j) {
            score[j] = value[j];
            pos[j]   = j;
        }
#pragma unroll
        for (int span = 1; span < per; span *= 2) {
#pragma unroll
            for (int j = 0; j < per; j += span * 2) {
                if (score[j + span] > score[j]) pos[j] = pos[j + span];
                score[j] = max(score[j], score[j + span]);
            }
        }
        int at               = pos[0];
        unsigned best        = score[0];
        const unsigned local = best;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        best = __reduce_max_sync(mask, best);
#else
        for (int o = 16; o; o >>= 1) best = max(best, __shfl_xor_sync(mask, best, o));
#endif
        const int won = __ffs(__ballot_sync(mask, best == local)) - 1;
        // The left child wins a local tie. If all scores are missing,
        // the first lane still publishes id zero, as before.
        if (tid == won) ids[static_cast<std::size_t>(t) * k + r] = tid * per + at;
#pragma unroll
        for (int j = 0; j < per; ++j)
            if (tid == won && at == j) value[j] = missing;
    }
}
// The embedding into every stream (FP32).
__global__ void wide_init_kernel(const __nv_bfloat16* __restrict__ e, int h, int s, int tokens,
                                 float* __restrict__ x) {
    const std::size_t n = static_cast<std::size_t>(h) * tokens;
    for (std::size_t idx = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; idx < n;
         idx += std::size_t(gridDim.x) * blockDim.x) {
        const std::size_t t = idx / h;
        const int i         = static_cast<int>(idx % h);
        const float v       = __bfloat162float(e[idx]);
        for (int k = 0; k < s; ++k) { x[t * h * s + k * h + i] = v; }
    }
}

// Replicate a whole token across up to four streams without
// a 64-bit division per element. A partial last block stays in its row.

__global__ void wide_init_row(const __nv_bfloat16* __restrict__ e, int h, int s,
                              float* __restrict__ x) {
    const auto t = static_cast<std::size_t>(blockIdx.y);
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<unsigned>(h)) return;
    const auto start = t * h * s + i;
    const float v    = __bfloat162float(e[t * h + i]);
#pragma unroll
    for (int k = 0; k < 4; ++k)
        if (k < s) x[start + static_cast<std::size_t>(k) * h] = v;
}

// x += y (BF16, FP32 sum).
__global__ void add_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                           std::size_t n) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n;
         i += std::size_t(gridDim.x) * blockDim.x) {
        x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(y[i]));
    }
}

// relu(c tanh(u / c))^2 in place (c 0: plain relu^2).
__global__ void relu2_kernel(__nv_bfloat16* __restrict__ x, std::size_t n, float clamp) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n;
         i += std::size_t(gridDim.x) * blockDim.x) {
        float v = __bfloat162float(x[i]);
        if (clamp > 0.0F) { v = clamp * tanhf(v / clamp); }
        v    = fmaxf(v, 0.0F);
        x[i] = __float2bfloat16(v * v);
    }
}

// The plain rectifier consumes two pairs per lane. Its inputs are
// already rounded BF16. The maximum drops NaNs just like fmaxf.
__global__ void relu2_pairs(__nv_bfloat162* x, std::size_t n) {
    struct alignas(8) Block {
        __nv_bfloat162 p[2];
    };

    for (std::size_t i = (blockIdx.x * std::size_t(blockDim.x) + threadIdx.x) * 2; i < n;
         i += std::size_t(gridDim.x) * blockDim.x * 2) {
        auto v = *reinterpret_cast<const Block*>(x + i);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const auto z = __hmax2(v.p[p], __float2bfloat162_rn(0.f));
            v.p[p]       = __hmul2(z, z);
        }
        *reinterpret_cast<Block*>(x + i) = v;
    }
}

// GDP -> GDN steps. Columns (t, j) of the expanded call are t * nh + j. q [128, H, T] (conv out
// rows 0..), k [128, nh, H, T], v [dv, nh, H, T] (rows after q and k), beta [nh, H, T] logits and
// decay [H, T] (rows of the projection after the conv channels); out q_e/k_e/v_e [128, H, T*nh]
// BF16, g_e/beta_e [H, T*nh] FP32.
template <bool Record>
using GdpInput = std::conditional_t<Record, __nv_bfloat16, const __nv_bfloat16>;

template <bool Split, bool Record>
__device__ __forceinline__ void
expand_steps(GdpInput<Record>* __restrict__ conv, std::int64_t conv_ld,
             const __nv_bfloat16* __restrict__ proj, std::int64_t proj_ld, int beta_row,
             int decay_row, int heads, int nh, int dv, int tokens, bool step_major,
             const float* __restrict__ a_log, const float* __restrict__ dt_bias,
             __nv_bfloat16* __restrict__ qe, __nv_bfloat16* __restrict__ ke,
             __nv_bfloat16* __restrict__ ve, float* __restrict__ ge, float* __restrict__ be,
             int item, int step) {
    const int t            = item / heads;
    const int hh           = item % heads;
    auto* c                = conv + static_cast<std::int64_t>(t) * conv_ld;
    const int q_rows       = heads * 128;
    const int k_rows       = heads * nh * 128;
    for (int j = Split ? int(step) : 0; j < nh; j += Split ? nh : 1) {
        const std::int64_t col = step_major ? static_cast<std::int64_t>(j) * tokens + t
                                            : static_cast<std::int64_t>(t) * nh + j;
        for (int d = threadIdx.x; d < 128; d += blockDim.x) {
            const std::int64_t o = (col * heads + hh) * 128 + d;
            qe[o]                = j == nh - 1 ? c[hh * 128 + d] : __float2bfloat16(0.0F);
            if constexpr (Record) {
                // Only this lane reads this q, on the last step. Its slot can
                // then hold a replay logit, without a barrier across blocks.
                const int row = hh * 128 + d;
                if (j == nh - 1 && row < heads * (nh + 1)) {
                    c[row] = proj[static_cast<std::int64_t>(t) * proj_ld + beta_row + row];
                }
            }
            ke[o]                = c[q_rows + (hh * nh + j) * 128 + d];
            ve[o] = d < dv ? c[q_rows + k_rows + (hh * nh + j) * dv + d] : __float2bfloat16(0.0F);
        }
        if (threadIdx.x == 0) {
            const __nv_bfloat16* p = proj + static_cast<std::int64_t>(t) * proj_ld;
            be[col * heads + hh]   = sigmoidf_(__bfloat162float(p[beta_row + hh * nh + j]));
            float g                = 0.0F;
            if (j == 0) {
                const float a  = __bfloat162float(p[decay_row + hh]) + dt_bias[hh];
                const float sp = a > 20.0F ? a : log1pf(expf(a));
                g              = -expf(a_log[hh]) * sp;
            }
            ge[col * heads + hh] = g;
        }
    }
}

// The non-recording long path reads Q only on the last step. A warp
// handles a complete head, and the step coordinate is independent of
// the head group. Each vector stays within one contiguous channel row.
template <int Warps>
__global__ void gdp_warp_kernel(const __nv_bfloat16* __restrict__ conv, std::int64_t conv_ld,
                                const __nv_bfloat16* __restrict__ proj, std::int64_t proj_ld,
                                int beta_row, int decay_row, int heads, int nh, int dv, int tokens,
                                bool step_major, const float* __restrict__ a_log,
                                const float* __restrict__ dt_bias, __nv_bfloat16* __restrict__ qe,
                                __nv_bfloat16* __restrict__ ke, __nv_bfloat16* __restrict__ ve,
                                float* __restrict__ ge, float* __restrict__ be) {
    const int t = blockIdx.z, j = blockIdx.y;
    const int hh = blockIdx.x * Warps + threadIdx.x / 32;
    if (hh >= heads) return;
    const int lane   = threadIdx.x % 32;
    auto* c          = conv + static_cast<std::int64_t>(t) * conv_ld;
    const int q_rows = heads * 128;
    const int k_rows = heads * nh * 128;
    {
        const std::int64_t col = step_major ? static_cast<std::int64_t>(j) * tokens + t
                                            : static_cast<std::int64_t>(t) * nh + j;
        const int d            = 4 * lane;
        const auto o           = (col * heads + hh) * 128 + d;
        const int key          = (hh * nh + j) * 128 + d;
        const int value        = (hh * nh + j) * dv + d;
        const uint2 zero       = {0, 0};
        *reinterpret_cast<uint2*>(qe + o) =
            j == nh - 1 ? *reinterpret_cast<const uint2*>(c + hh * 128 + d) : zero;
        *reinterpret_cast<uint2*>(ke + o) = *reinterpret_cast<const uint2*>(c + q_rows + key);
        *reinterpret_cast<uint2*>(ve + o) =
            d < dv ? *reinterpret_cast<const uint2*>(c + q_rows + k_rows + value) : zero;
        if (lane == 0) {
            const __nv_bfloat16* p = proj + static_cast<std::int64_t>(t) * proj_ld;
            be[col * heads + hh]   = sigmoidf_(__bfloat162float(p[beta_row + hh * nh + j]));
            float g                = 0.0F;
            if (j == 0) {
                const float a  = __bfloat162float(p[decay_row + hh]) + dt_bias[hh];
                const float sp = a > 20.0F ? a : log1pf(expf(a));
                g              = -expf(a_log[hh]) * sp;
            }
            ge[col * heads + hh] = g;
        }
    }
}

// Expose independent steps while the grid is short. Preserve the original
// loop on longer calls where one block per token and head fills the device.
bool gdp_split(int blocks, int nh) { return blocks < 256 && nh > 1 && nh <= 65535; }

template <bool Split, bool Record>
__global__ void gdp_expand_kernel(GdpInput<Record>* __restrict__ conv, std::int64_t conv_ld,
                                  const __nv_bfloat16* __restrict__ proj, std::int64_t proj_ld,
                                  int beta_row, int decay_row, int heads, int nh, int dv,
                                  int tokens, bool step_major, const float* __restrict__ a_log,
                                  const float* __restrict__ dt_bias, __nv_bfloat16* __restrict__ qe,
                                  __nv_bfloat16* __restrict__ ke, __nv_bfloat16* __restrict__ ve,
                                  float* __restrict__ ge, float* __restrict__ be) {
    expand_steps<Split, Record>(conv, conv_ld, proj, proj_ld, beta_row, decay_row, heads, nh, dv,
                                tokens, step_major, a_log, dt_bias, qe, ke, ve, ge, be, blockIdx.x,
                                blockIdx.y);
}

template <bool Record = false>
void gdp_expand(GdpInput<Record>* conv, std::int64_t conv_ld, const __nv_bfloat16* proj,
                std::int64_t proj_ld, int beta_row, int decay_row, int heads, int nh, int dv,
                int tokens, bool step_major, const float* a_log, const float* dt_bias,
                __nv_bfloat16* qe, __nv_bfloat16* ke, __nv_bfloat16* ve, float* ge, float* be,
                cudaStream_t s) {
    const int blocks = tokens * heads;
    if constexpr (!Record) {
        const auto addr =
            reinterpret_cast<std::uintptr_t>(conv) | reinterpret_cast<std::uintptr_t>(qe) |
            reinterpret_cast<std::uintptr_t>(ke) | reinterpret_cast<std::uintptr_t>(ve);
        if (blocks >= 256 && tokens <= 65535 && nh >= 2 && nh <= 4 && dv % 4 == 0 &&
            conv_ld % 4 == 0 && (addr & 7U) == 0) {
            gdp_warp_kernel<4><<<dim3((heads + 3) / 4, nh, tokens), 128, 0, s>>>(
                conv, conv_ld, proj, proj_ld, beta_row, decay_row, heads, nh, dv, tokens,
                step_major, a_log, dt_bias, qe, ke, ve, ge, be);
            return;
        }
    }
    const bool split = gdp_split(blocks, nh);
    const dim3 grid(blocks, split ? nh : 1);
    const auto kernel = split ? gdp_expand_kernel<true, Record> : gdp_expand_kernel<false, Record>;
    kernel<<<grid, 128, 0, s>>>(conv, conv_ld, proj, proj_ld, beta_row, decay_row, heads, nh, dv,
                                tokens, step_major, a_log, dt_bias, qe, ke, ve, ge, be);
}

// The last step's output of each token, its first dv rows: out_e [128, H, T*nh] -> y [dv*H, T].
__global__ void gdp_gather_kernel(const __nv_bfloat16* __restrict__ oe, int heads, int nh, int dv,
                                  int tokens, bool step_major, __nv_bfloat16* __restrict__ y) {
    const int t            = blockIdx.x / heads;
    const int hh           = blockIdx.x % heads;
    const std::int64_t col = step_major ? static_cast<std::int64_t>(nh - 1) * tokens + t
                                        : static_cast<std::int64_t>(t) * nh + nh - 1;
    for (int d = threadIdx.x; d < dv; d += blockDim.x) {
        y[static_cast<std::int64_t>(t) * heads * dv + hh * dv + d] =
            oe[(col * heads + hh) * 128 + d];
    }
}

// The beta and decay logits of every column (projection rows [from, from + n)) into rows [0, n) of
// its value record column (whose q the expansion has read).
__global__ void gdp_logit_record_kernel(const __nv_bfloat16* __restrict__ proj,
                                        std::int64_t proj_ld, int from, int n,
                                        __nv_bfloat16* __restrict__ record,
                                        std::int64_t record_ld) {
    const std::int64_t t = blockIdx.x;
    for (int r = threadIdx.x; r < n; r += blockDim.x) {
        record[t * record_ld + r] = proj[t * proj_ld + from + r];
    }
}

// A row's conv window after `n` accepted inputs: the last 3 of {window[source], u[0..n)}; one
// thread a channel (in place when source is dest). Windows are BF16 [C, 3] a slot.
__device__ __forceinline__ void commit_column(const __nv_bfloat16* source, __nv_bfloat16* dest,
                                              const __nv_bfloat16* __restrict__ inputs,
                                              int channels, int n, int c) {
    if (c >= channels) { return; }
    __nv_bfloat16 out[3];
    for (int i = 0; i < 3; ++i) {
        const int at = n + i; // in {window[0..3), u[0..n)}
        out[i]       = at < 3 ? source[at * channels + c]
                              : inputs[static_cast<std::int64_t>(at - 3) * channels + c];
    }
    for (int i = 0; i < 3; ++i) { dest[i * channels + c] = out[i]; }
}

__global__ void gdp_conv_commit_kernel(const __nv_bfloat16* source, __nv_bfloat16* dest,
                                       const __nv_bfloat16* __restrict__ inputs, int channels,
                                       int n) {
    commit_column(source, dest, inputs, channels, n, blockIdx.x * blockDim.x + threadIdx.x);
}

// The raw column record and the projection replay occupy distinct planes.
// First expand each step as usual. Extra blocks commit the three taps
// independently, without a second launch or a read from another CTA.
__global__ void expand_and_commit(const __nv_bfloat16* source, __nv_bfloat16* dest,
                                  const __nv_bfloat16* inputs, const __nv_bfloat16* outs, int C,
                                  int n, int H, int nh, int dv, const float* a_log,
                                  const float* dt_bias, __nv_bfloat16* qe, __nv_bfloat16* ke,
                                  __nv_bfloat16* ve, float* ge, float* be) {
    const int blocks = H * n * nh;
    if (blockIdx.x >= blocks) {
        const int c = (blockIdx.x - blocks) * blockDim.x + threadIdx.x;
        commit_column(source, dest, inputs, C, n, c);
        return;
    }
    const int j = int(blockIdx.x) / (n * H);
    expand_steps<true, false>(outs, C, outs, C, 0, H * nh, H, nh, dv, n, false, a_log, dt_bias, qe,
                              ke, ve, ge, be, int(blockIdx.x) - j * n * H, j);
}

// One slot's recurrent state to / from a contiguous buffer (the slot read from the device).
__global__ void state_copy_kernel(float* __restrict__ pool, std::int64_t slot_floats,
                                  const int* __restrict__ slots, int row, float* __restrict__ tmp,
                                  bool to_tmp) {
    float* s = pool + static_cast<std::int64_t>(slots[row]) * slot_floats;
    // 128 x 128 FP32 lanes per head. The arena and every slot start aligned.
    auto* slot = reinterpret_cast<float4*>(s);
    auto* buf  = reinterpret_cast<float4*>(tmp);
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < slot_floats / 4;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        if (to_tmp) {
            buf[i] = slot[i];
        } else {
            slot[i] = buf[i];
        }
    }
}

int grid_for(std::size_t n) {
    return static_cast<int>(std::min<std::size_t>((n + kThreads - 1) / kThreads, 4096));
}

__nv_bfloat16* bf(const Tensor& t) { return static_cast<__nv_bfloat16*>(t.data); }

const __nv_bfloat16* cbf(const Tensor& t) { return static_cast<const __nv_bfloat16*>(t.data); }

const float* cf(const Tensor& t) { return static_cast<const float*>(t.data); }

} // namespace

void wide_step(Tensor& streams, const WidePort* port, const Tensor* u, float max_forget,
               const WideRead& a, const WideRead* b, float eps, cudaStream_t s) {
    const int h = static_cast<int>(a.out->ne[0]);
    const int t = static_cast<int>(a.out->ne[1]);
    const int k = static_cast<int>(streams.ne[1]);
    if (h > kWideThreads * kWideMaxPer || k > kWideStreams) {
        throw std::invalid_argument("wide_step: hidden or stream count past the kernel's bounds");
    }
    const auto launch = [&](auto kernel) {
        kernel<<<t, kWideThreads, 0, s>>>(
            static_cast<float*>(streams.data), h, k, port != nullptr ? cf(port->write) : nullptr,
            port != nullptr ? cf(port->retention) : nullptr, max_forget,
            u != nullptr ? cbf(*u) : nullptr, cf(*a.logit), cbf(*a.norm), bf(*a.out),
            b != nullptr ? cf(*b->logit) : nullptr, b != nullptr ? cbf(*b->norm) : nullptr,
            b != nullptr ? bf(*b->out) : nullptr, eps);
    };
    switch ((h + kWideThreads - 1) / kWideThreads) {
    case 1:
        launch(wide_step_kernel<1>);
        break;
    case 2:
        launch(wide_step_kernel<2>);
        break;
    case 3:
        // Mistral 5 Nano's width (3,072) and its three streams: a kernel for the ports in use.
        if (k != 3) {
            launch(wide_step_kernel<3>);
        } else if (u != nullptr) {
            launch(b != nullptr ? wide_step_kernel<3, true, true, true>
                                : wide_step_kernel<3, true, true, false>);
        } else {
            launch(b != nullptr ? wide_step_kernel<3, true, false, true>
                                : wide_step_kernel<3, true, false, false>);
        }
        break;
    case 4:
        launch(wide_step_kernel<4>);
        break;
    default:
        launch(wide_step_kernel<kWideMaxPer>);
        break;
    }
}

void wide_init(const Tensor& embedded, Tensor& streams, cudaStream_t s) {
    const int h = static_cast<int>(embedded.ne[0]);
    const int t = static_cast<int>(embedded.ne[1]);
    if (t <= 65535 && streams.ne[1] <= 4) {
        const dim3 grid(1 + (h - 1) / kThreads, t);
        wide_init_row<<<grid, kThreads, 0, s>>>(cbf(embedded), h, static_cast<int>(streams.ne[1]),
                                                static_cast<float*>(streams.data));
        return;
    }
    wide_init_kernel<<<grid_for(std::size_t(h) * t), kThreads, 0, s>>>(
        cbf(embedded), h, static_cast<int>(streams.ne[1]), t, static_cast<float*>(streams.data));
}

void route_topk(const Tensor& logits, const Tensor& bias, std::int32_t k, int* ids,
                cudaStream_t s) {
    const int e = static_cast<int>(logits.ne[0]);
    const int t = static_cast<int>(logits.ne[1]);
    if (e > 2 * kTopkThreads || k < 1 || k > e) {
        throw std::invalid_argument("route_topk: experts or k past the kernel's bounds");
    }
    if (e <= kPredictionExperts && k <= kPrefetchTopK) {
        prediction_topk_kernel<<<t, kPredictionExperts, 0, s>>>(cbf(logits), e, cf(bias), k, ids);
    } else {
        route_topk_kernel<<<t, kTopkThreads, 0, s>>>(cbf(logits), e, cf(bias), k, ids);
    }
}

void add_inplace(Tensor& x, const Tensor& y, cudaStream_t s) {
    const std::size_t n = static_cast<std::size_t>(x.numel());
    add_kernel<<<grid_for(n), kThreads, 0, s>>>(bf(x), cbf(y), n);
}

void relu2_inplace(Tensor& x, float clamp, cudaStream_t s) {
    const std::size_t n = static_cast<std::size_t>(x.numel());
    // At least 256 complete CTAs after packing. Leave the tanh cap
    // and partial packets to the scalar implementation.
    if constexpr (NINFERNO_BUILD_ARCH >= 80) {
        if (clamp <= 0.f && n >= 4 * kThreads * 256 && n % 4 == 0 &&
            reinterpret_cast<std::uintptr_t>(x.data) % 8 == 0) {
            relu2_pairs<<<grid_for(n / 4), kThreads, 0, s>>>(static_cast<__nv_bfloat162*>(x.data),
                                                             n / 2);
            return;
        }
    }
    relu2_kernel<<<grid_for(n), kThreads, 0, s>>>(bf(x), n, clamp);
}

namespace {

std::size_t nemochonk_call_bytes(const Model& model, std::int32_t tokens) {
    const auto& c        = model.config();
    const std::int64_t t = tokens;
    const auto& g        = c.gdp;
    const std::int64_t h = c.hidden_size;
    std::size_t bytes    = 0;
    const auto add       = [&](std::int64_t elements, int size) {
        bytes += static_cast<std::size_t>(elements) * size + 256;
    };
    add(h * c.wide.streams * t, 4);                  // streams
    add(h * t, 2);                                   // normed input
    add(h * t, 2);                                   // U
    add(h * t, 2);                                   // routed U
    add(h * t, 2);                                   // the shortcut MoE's output
    add(std::int64_t(g.in_rows()) * t, 2);           // packed GDP projection
    add(std::int64_t(g.conv_channels()) * t, 2);     // conv out
    add(3LL * 128 * g.heads * g.householder * t, 2); // q_e, k_e, v_e
    add(128LL * g.heads * g.householder * t, 2);     // out_e
    add(2LL * g.heads * g.householder * t, 4);       // g_e, beta_e
    add(std::int64_t(g.gate_rows()) * 2 * t, 2);     // y, gated
    add(128LL * 128 * g.heads, 4);                   // one slot's state
    add(std::max<std::int64_t>(c.mlp_inter, c.moe.shared_inter) * t, 2);
    add(std::int64_t(c.moe.latent) * 3 * t, 2); // latent in / out / router logits
    std::size_t op = ops::gated_delta_net_workspace_capacity_bytes(
        g.heads, g.heads, 1, std::max<std::int32_t>(g.householder * tokens, 1));
    const auto projection = [&](const Projection& p) {
        op = std::max(op, ops::linear_workspace_capacity_bytes(p, 1, tokens));
    };
    for (const auto& layer : model.weights().layers) {
        if (layer.shortcut) {
            const auto& m = *layer.shortcut;
            op            = std::max(op, ops::moe_workspace_bytes(m.moe, c.moe.op, 1, tokens));
            projection(m.gate);
            projection(m.latent_down);
            projection(m.latent_up);
            projection(m.shared_up);
            op = std::max(op, ops::linear_add_workspace_capacity_bytes(m.shared_down, 1, tokens));
        }
        if (layer.gdp) {
            if (const auto* slices =
                    std::get_if<ops::SegmentedProjectionWeights>(&layer.gdp->in_proj)) {
                op = std::max(
                    op, ops::segmented_projection_workspace_capacity_bytes(*slices, 1, tokens));
            } else {
                projection(std::get<Projection>(layer.gdp->in_proj));
            }
            projection(layer.gdp->out_proj);
        }
        if (layer.attention) { projection(layer.attention->output); }
        if (layer.mlp) {
            projection(layer.mlp->up);
            projection(layer.mlp->down);
        }
    }
    return bytes + op;
}

// The routed half's own arena while the mixer runs (kShortcutOverlapRows and narrower), and the
// prefetch's buffers and scratch.
std::size_t nemochonk_side_bytes(const Model& model, std::int32_t tokens) {
    const Config& c      = model.config();
    const std::int64_t h = c.hidden_size, t = tokens;
    std::size_t side = 0;
    for (const auto& layer : model.weights().layers) {
        if (layer.shortcut) {
            side = std::max(side, shortcut_routed_bytes(c, *layer.shortcut, tokens) + 256);
        }
    }
    side += static_cast<std::size_t>(h * t) * 4 +
            static_cast<std::size_t>(c.moe.experts) * static_cast<std::size_t>(t) * 2 +
            static_cast<std::size_t>(t) * kPrefetchTopK * sizeof(int) +
            nemochonk_prefetch_scratch_bytes(model, tokens) + 4 * 256;
    return side;
}

} // namespace

std::size_t nemochonk_workspace_bytes(const Model& model, std::int32_t tokens) {
    // The widest call with a side branch may take more than a wider one without.
    const std::int32_t overlap = std::min(tokens, kShortcutOverlapRows);
    return std::max(nemochonk_call_bytes(model, tokens),
                    nemochonk_call_bytes(model, overlap) + nemochonk_side_bytes(model, overlap));
}

// The GDP mixer: U [H, T] from the normed input.
void gdp_block(DeviceArena& work, const Config& c, const Layer& layer, const Tensor& input,
               const Bindings& state, Tensor& u, DeviceContext& device) {
    const cudaStream_t s  = device.stream;
    const auto& m         = *layer.gdp;
    const auto& g         = c.gdp;
    const std::int32_t t  = static_cast<std::int32_t>(input.ne[1]);
    const std::int32_t C  = g.conv_channels();
    const std::int32_t nh = g.householder;
    const std::int32_t H  = g.heads;
    auto scope            = work.scope();
    Tensor proj           = work.alloc(DType::BF16, {g.in_rows(), t});
    {
        auto ps = work.scope();
        if (const auto* slices = std::get_if<ops::SegmentedProjectionWeights>(&m.in_proj)) {
            const std::array outputs{ops::ProjectionOutput{&proj, 0, g.in_rows()}};
            ops::segmented_projection(input, *slices, outputs, work, s);
        } else {
            const auto& packed = std::get<Projection>(m.in_proj);
            ops::linear(input, packed.weight, proj, packed.policy, work, s);
        }
    }
    // A speculative verify (records): the conv writes its outputs into the value records and its
    // inputs into the conv records, leaving the windows; the GDN runs on copies of the rows'
    // states. After the expansion has read q, rows [0, beta_rows + heads) of each value record
    // column take the beta and decay logits (q is not needed to commit): gdp_verify_fold reads k, v
    // and those.
    const bool verify = state.records != nullptr;
    Tensor conv_out, input_record;
    if (verify) {
        const GdnReplayRecordLayer rec =
            state.records->layer(static_cast<std::int32_t>(layer.index), state.batch);
        if (static_cast<std::int64_t>(rec.conv.ne[1]) * state.batch != t) {
            throw std::invalid_argument("nemochonk verify: record width * batch != T");
        }
        input_record = rec.conv.view({C, t});
        conv_out     = rec.value.view({C, t});
    } else {
        conv_out = work.alloc(DType::BF16, {C, t});
    }
    const Tensor xqkv = proj.slice(0, 0, C);
    const Tensor no_bias;
    Tensor recurrent;
    if (state.parts.empty()) {
        const LinearAttentionStateLayerView pool = state.mamba->layer_view(layer.index);
        Tensor conv_states                       = pool.conv;
        recurrent                                = pool.recurrent;
        ops::mamba2_conv(xqkv, m.conv_weight, no_bias, conv_states, state.slots, state.batch,
                         conv_out, s, verify ? &input_record : nullptr);
    }
    // The prompts of a joint call, each piece of one from where the piece before it ended.
    const auto each_piece = [&](const auto& run) {
        std::int32_t first = 0;
        for (const PromptPart& part : state.parts) {
            const MambaPiece* before = nullptr;
            for (const MambaPiece& piece : part.pieces) {
                run(piece, before != nullptr ? *before : piece, first);
                first += piece.columns;
                before = &piece;
            }
        }
    };
    each_piece([&](const MambaPiece& piece, const MambaPiece& from, std::int32_t first) {
        if (&piece != &from) {
            const Tensor source      = from.pool->conv_slot(layer.index, from.slot);
            const Tensor destination = piece.pool->conv_slot(layer.index, piece.slot);
            CUDA_CHECK(cudaMemcpyAsync(destination.data, source.data, source.bytes(),
                                       cudaMemcpyDeviceToDevice, s));
        }
        Tensor conv_states = piece.pool->layer_view(layer.index).conv;
        Tensor out         = conv_out.slice(1, first, piece.columns);
        ops::mamba2_conv(xqkv.slice(1, first, piece.columns), m.conv_weight, no_bias, conv_states,
                         piece.slots, 1, out, s);
    });
    const std::int32_t steps      = t * nh;
    Tensor qe                     = work.alloc(DType::BF16, {128, H, steps});
    Tensor ke                     = work.alloc(DType::BF16, {128, H, steps});
    Tensor ve                     = work.alloc(DType::BF16, {128, H, steps});
    Tensor oe                     = work.alloc(DType::BF16, {128, H, steps});
    Tensor ge                     = work.alloc(DType::FP32, {H, steps});
    Tensor be                     = work.alloc(DType::FP32, {H, steps});
    const std::int32_t rows       = state.batch;
    const std::int32_t row_tokens = t / rows;
    // Decode (a token a row, at most 8 rows): step j of every row is one contiguous [128, H, 1, B]
    // plane the batch Op updates in place in the slots; otherwise each row's steps in order.
    const bool step_major = !verify && state.parts.empty() && row_tokens == 1 && rows <= 8;
    const auto expand     = [&]<bool Record>() {
        gdp_expand<Record>(bf(conv_out), C, cbf(proj), g.in_rows(), C, C + g.beta_rows(), H, nh,
                               g.value_dim, t, step_major, cf(m.a_log), cf(m.dt_bias), bf(qe), bf(ke),
                               bf(ve), static_cast<float*>(ge.data), static_cast<float*>(be.data), s);
    };
    const bool record_in_expand = verify && gdp_split(t * H, nh) && nh < 128;
    if (record_in_expand) {
        expand.template operator()<true>();
    } else {
        expand.template operator()<false>();
    }
    const float scale              = 1.0F / std::sqrt(128.0F);
    const std::int64_t slot_floats = 128LL * 128 * H;
    const DeviceExecutionView exec = device.execution_view();
    const bool decoded = step_major && ops::try_gdp_decode({qe, ke, ve, ge, be, scale}, recurrent,
                                                           state.slots, oe, s);
    for (std::int32_t j = 0; step_major && !decoded && j < nh; ++j) {
        const auto plane = [&](const Tensor& e) {
            return e.slice(2, j * rows, rows).view({128, H, 1, rows});
        };
        const auto scalars = [&](const Tensor& e) {
            return e.slice(1, j * rows, rows).view({H, 1, rows});
        };
        const Tensor q = plane(qe), k = plane(ke), v = plane(ve), gg = scalars(ge),
                     bb = scalars(be);
        Tensor o        = plane(oe);
        // Step j > 0 reads the states step j - 1 just wrote: its state loads wait for it (#1608:
        // under PDL they went out under that step's tail, nondeterministic decode).
        ops::gated_delta_net_batch_update(q, k, v, gg, bb, scale, true, recurrent, state.slots,
                                          state.slots, o, s, j == 0);
    }
    // Short rows can advance directly in their slot. The fallback runs
    // on a copy and writes back only for a committing prompt.
    const std::int32_t n = row_tokens * nh;
    const bool verified  = verify && ops::try_gdp_verify({qe, ke, ve, ge, be, scale}, recurrent,
                                                         state.slots, nh, g.value_dim, oe, s);
    const bool copy_rows = state.parts.empty() && !step_major && !verified;
    const bool advanced =
        copy_rows && !verify &&
        ops::try_gdp_prefill({qe, ke, ve, ge, be, scale}, recurrent, state.slots, nh, oe, s);
    for (std::int32_t r = 0; copy_rows && !advanced && r < rows; ++r) {
        auto rs    = work.scope();
        Tensor tmp = work.alloc(DType::FP32, {128, 128, H});
        state_copy_kernel<<<grid_for(slot_floats / 4), kThreads, 0, s>>>(
            static_cast<float*>(recurrent.data), slot_floats,
            static_cast<const int*>(state.slots.data), r, static_cast<float*>(tmp.data), true);
        WorkspaceArena ws(work.alloc_bytes(
            std::max<std::size_t>(ops::gated_delta_net_workspace_capacity_bytes(H, H, n, n), 256)));
        const Tensor q = qe.slice(2, r * n, n), k = ke.slice(2, r * n, n),
                     v = ve.slice(2, r * n, n), gg = ge.slice(1, r * n, n),
                     bb = be.slice(1, r * n, n);
        Tensor o        = oe.slice(2, r * n, n);
        // The state copy just above wrote tmp: the GDN's state loads wait for it.
        DeviceExecutionView after_copy = exec;
        after_copy.state_loads_early   = false;
        ops::gated_delta_net(q, k, v, gg, bb, scale, true, ws, tmp, o, after_copy);
        if (!verify) {
            state_copy_kernel<<<grid_for(slot_floats / 4), kThreads, 0, s>>>(
                static_cast<float*>(recurrent.data), slot_floats,
                static_cast<const int*>(state.slots.data), r, static_cast<float*>(tmp.data), false);
        }
    }
    each_piece([&](const MambaPiece& piece, const MambaPiece& from, std::int32_t first) {
        auto ps                  = work.scope();
        const std::int32_t at    = first * nh;
        const std::int32_t steps = piece.columns * nh;
        WorkspaceArena ws(work.alloc_bytes(std::max<std::size_t>(
            ops::gated_delta_net_workspace_capacity_bytes(H, H, steps, steps), 256)));
        const Tensor source = from.pool->recurrent_slot(layer.index, from.slot).view({128, 128, H});
        Tensor destination =
            piece.pool->recurrent_slot(layer.index, piece.slot).view({128, 128, H});
        Tensor o = oe.slice(2, at, steps);
        // The piece before may have written the source just now: its loads wait.
        DeviceExecutionView after = exec;
        after.state_loads_early   = false;
        ops::gated_delta_net(qe.slice(2, at, steps), ke.slice(2, at, steps), ve.slice(2, at, steps),
                             ge.slice(1, at, steps), be.slice(1, at, steps), scale, true, ws,
                             source, destination, o, after);
    });
    if (verify && !record_in_expand) {
        const int logits = g.beta_rows() + H;
        gdp_logit_record_kernel<<<t, 128, 0, s>>>(cbf(proj), g.in_rows(), C, logits, bf(conv_out),
                                                  C);
    }
    const Tensor z = proj.slice(0, C + g.beta_rows() + H, g.gate_rows());
    Tensor gated   = work.alloc(DType::BF16, {g.gate_rows(), t});
    // The last step of each token is a regular view, even with padding between
    // heads. In token-major order the stride skips the other steps as well.
    Tensor last = oe.slice(0, 0, g.value_dim).slice(2, step_major ? (nh - 1) * t : nh - 1, 1);
    last.ne[2]  = t;
    if (!step_major) last.nb[2] *= nh;
    if (!ops::try_mamba2_gated_norm_grouped(last, z, m.output_norm, c.rms_norm_eps, gated, s)) {
        Tensor y = work.alloc(DType::BF16, {g.gate_rows(), t});
        gdp_gather_kernel<<<t * H, 64, 0, s>>>(cbf(oe), H, nh, g.value_dim, t, step_major, bf(y));
        ops::mamba2_gated_norm(y, z, m.output_norm, g.value_dim, c.rms_norm_eps, gated, s);
    }
    auto os = work.scope();
    ops::linear(gated, m.out_proj.weight, u, m.out_proj.policy, work, s);
}

std::size_t gdp_fold_scratch_bytes(const Config& c, std::int32_t width) {
    const auto& g        = c.gdp;
    const std::int64_t n = std::int64_t(width) * g.householder;
    return static_cast<std::size_t>(4 * 128LL * g.heads * n * 2 + 2LL * g.heads * n * 4) + 6 * 256 +
           std::max<std::size_t>(ops::gated_delta_net_workspace_capacity_bytes(
                                     g.heads, g.heads, 1, static_cast<std::int32_t>(n)),
                                 256);
}

void gdp_verify_fold(const Config& c, const GdpWeights& m, const GdnReplayRecordLayer& rec,
                     std::int32_t width, std::span<const ops::GdnReplayFoldRow> rows,
                     LinearAttentionStatePool& pool, std::uint32_t layer, DeviceSpan scratch,
                     DeviceExecutionView exec) {
    const cudaStream_t s  = exec.stream;
    const auto& g         = c.gdp;
    const std::int32_t C  = g.conv_channels();
    const std::int32_t H  = g.heads;
    const std::int32_t nh = g.householder;
    const float scale     = 1.0F / std::sqrt(128.0F);
    for (std::size_t b = 0; b < rows.size(); ++b) {
        const std::int32_t n   = rows[b].commit_columns;
        const std::int32_t src = rows[b].source_state_slot, dst = rows[b].destination_state_slot;
        if (n <= 0) {
            if (src != dst) { pool.copy_slot(src, dst, s); }
            continue;
        }
        const std::int64_t col0 = std::int64_t(b) * width;
        const auto* inputs      = cbf(rec.conv) + col0 * C;
        const auto* outs        = cbf(rec.value) + col0 * C;
        Tensor source_window    = pool.conv_slot(layer, src);
        Tensor dest_window      = pool.conv_slot(layer, dst);
        const Tensor source = pool.recurrent_slot(layer, src).view({128, 128, H});
        Tensor destination  = pool.recurrent_slot(layer, dst).view({128, 128, H});
        DeviceArena arena(scratch);
        const std::int32_t steps = n * nh;
        Tensor qe                = arena.alloc(DType::BF16, {128, H, steps});
        Tensor ke                = arena.alloc(DType::BF16, {128, H, steps});
        Tensor ve                = arena.alloc(DType::BF16, {128, H, steps});
        Tensor oe                = arena.alloc(DType::BF16, {128, H, steps});
        Tensor ge                = arena.alloc(DType::FP32, {H, steps});
        Tensor be                = arena.alloc(DType::FP32, {H, steps});
        if (nh >= 2 && nh <= 4 && H > 0 && n <= 255 / H && gdp_split(n * H, nh)) {
            const int blocks = n * H * nh + (C + 127) / 128;
            expand_and_commit<<<blocks, 128, 0, s>>>(
                cbf(source_window), bf(dest_window), inputs, outs, C, n, H, nh, g.value_dim,
                cf(m.a_log), cf(m.dt_bias), bf(qe), bf(ke), bf(ve), static_cast<float*>(ge.data),
                static_cast<float*>(be.data));
        } else {
            gdp_conv_commit_kernel<<<(C + kThreads - 1) / kThreads, kThreads, 0, s>>>(
                cbf(source_window), bf(dest_window), inputs, C, n);
            gdp_expand(outs, C, outs, C, 0, g.beta_rows(), H, nh, g.value_dim, n, false,
                       cf(m.a_log), cf(m.dt_bias), bf(qe), bf(ke), bf(ve),
                       static_cast<float*>(ge.data), static_cast<float*>(be.data), s);
        }
        if (ops::try_gdp_commit(ke, ve, ge, be, source, destination, s)) { continue; }
        WorkspaceArena ws(arena.alloc_bytes(std::max<std::size_t>(
            ops::gated_delta_net_workspace_capacity_bytes(H, H, steps, steps), 256)));
        ops::gated_delta_net(qe, ke, ve, ge, be, scale, true, ws, source, destination, oe, exec);
    }
}

// The routed latent MoE and the shared expert of a shortcut block into U: routed reads `routed_in`
// (the norm of the shortcut read, taken before the mixer wrote), shared reads `shared_in`.
void shortcut_routed(DeviceArena& work, const Config& c, const ShortcutMoe& m,
                     const Tensor& routed_in, Tensor& out, cudaStream_t s, bool pdl) {
    const std::int32_t t   = static_cast<std::int32_t>(routed_in.ne[1]);
    const std::int32_t lat = c.moe.latent;
    const std::int32_t e   = c.moe.experts;
    auto scope             = work.scope();
    // The gate already produces the exact BF16 scores selected by the MoE.
    Tensor logits = work.alloc(DType::BF16, {e, t});
    {
        auto ls = work.scope();
        ops::linear(routed_in, m.gate.weight, logits, m.gate.policy, work, s);
    }
    Tensor latent = work.alloc(DType::BF16, {lat, t});
    {
        auto ls = work.scope();
        ops::linear(routed_in, m.latent_down.weight, latent, m.latent_down.policy, work, s);
    }
    Tensor routed = work.alloc(DType::BF16, {lat, t});
    {
        auto ms = work.scope();
        WorkspaceArena scratch(work.alloc_bytes(
            std::max<std::size_t>(ops::moe_workspace_bytes(m.moe, c.moe.op, t, t), 256)));
        ops::MoeConfig op = c.moe.op;
        op.pdl            = pdl;
        op.router_input_logits = true;
        ops::moe(latent, m.moe, op, ops::MoeEpilogue::Store, routed, scratch, s, &logits);
    }
    Tensor routed_n = work.alloc(DType::BF16, {lat, t});
    ops::rmsnorm(routed, m.latent_norm, c.rms_norm_eps, false, routed_n, s);
    auto ls = work.scope();
    ops::linear(routed_n, m.latent_up.weight, out, m.latent_up.policy, work, s);
}

void shortcut_shared_add(DeviceArena& work, const Config& c, const ShortcutMoe& m,
                         const Tensor& shared_in, Tensor& out, cudaStream_t s,
                         const CudaCompletionEvent* join) {
    const std::int32_t t = static_cast<std::int32_t>(shared_in.ne[1]);
    auto scope           = work.scope();
    Tensor mid           = work.alloc(DType::BF16, {c.moe.shared_inter, t});
    {
        auto ls = work.scope();
        ops::linear(shared_in, m.shared_up.weight, mid, m.shared_up.policy, work, s);
    }
    relu2_inplace(mid, c.moe.op.relu2_clamp, s);
    if (join != nullptr) { join->wait(s); }
    auto ls = work.scope();
    ops::linear_add(mid, m.shared_down.weight, out, m.shared_down.policy, work, s);
}

void shortcut_moe(DeviceArena& work, const Config& c, const ShortcutMoe& m, const Tensor& routed_in,
                  const Tensor& shared_in, Tensor& u, cudaStream_t s, bool pdl) {
    shortcut_routed(work, c, m, routed_in, u, s, pdl);
    shortcut_shared_add(work, c, m, shared_in, u, s, nullptr);
}

std::size_t nemochonk_prefetch_scratch_bytes(const Model& model, std::int32_t tokens) {
    std::size_t op = 256;
    for (const auto& layer : model.weights().layers) {
        if (layer.shortcut) {
            op =
                std::max(op, ops::linear_workspace_capacity_bytes(layer.shortcut->gate, 1, tokens));
        }
    }
    return op + 256;
}

std::size_t shortcut_routed_bytes(const Config& c, const ShortcutMoe& m, std::int32_t tokens) {
    const auto t   = static_cast<std::size_t>(tokens);
    const auto lat = static_cast<std::size_t>(c.moe.latent);
    const auto e   = static_cast<std::size_t>(c.moe.experts);
    std::size_t op =
        std::max<std::size_t>(ops::moe_workspace_bytes(m.moe, c.moe.op, tokens, tokens), 256);
    op = std::max(op, ops::linear_workspace_capacity_bytes(m.gate, 1, tokens));
    op = std::max(op, ops::linear_workspace_capacity_bytes(m.latent_down, 1, tokens));
    op = std::max(op, ops::linear_workspace_capacity_bytes(m.latent_up, 1, tokens));
    return (3 * lat + e) * t * 2 + op + 8 * 256;
}

Tensor forward_nemochonk(const Pass& pass, const Model& model, DeviceArena& work, const Tensor& ids,
                         const Tensor& pos, const Bindings& state,
                         ops::Gemma4AttentionEnvelope envelope, DeviceContext& device) {
    const auto& c        = model.config();
    const auto& w        = model.weights();
    const cudaStream_t s = device.stream;
    const std::int32_t t = static_cast<std::int32_t>(ids.ne[0]);
    const std::int32_t h = c.hidden_size;
    Tensor streams       = work.alloc(DType::FP32, {h, c.wide.streams, t});
    {
        auto es    = work.scope();
        Tensor emb = work.alloc(DType::BF16, {h, t});
        ops::embedding(ids, w.token_embedding, emb, s);
        wide_init(emb, streams, s);
    }
    Tensor in = work.alloc(DType::BF16, {h, t});
    Tensor u  = work.alloc(DType::BF16, {h, t});
    // The shortcut MoE's output (its routed half beside the mixer, then its shared half).
    Tensor ur                     = work.alloc(DType::BF16, {h, t});
    Model::SideBranch* const side = model.side_branch();
    const bool overlap            = side != nullptr && t <= kShortcutOverlapRows;
    const Tensor* pending_u       = &u;
    // Expert prefetch (with the cache, beside the overlap): at each layer's start, the next MoE
    // layer's routing predicted from the streams as they are: its read on this stream (into one
    // of two buffers), its router, top-16 and copies on the prefetch stream, joined before its
    // routed half. A buffer is read again only after the router two prefetches back has read it
    // (the prefetch stream never holds this stream back on its copies).
    constexpr std::int32_t prefetch_k = kPrefetchDefaultK;
    // Where every expert is held there is nothing to fetch.
    const bool prefetch =
        overlap && model.expert_cache() != nullptr && model.expert_cache()->missed_bytes() > 0;
    Tensor pf_in[2], pf_logits;
    int* pf_ids = nullptr;
    std::optional<DeviceArena> pf_work;
    if (prefetch) {
        pf_in[0]  = work.alloc(DType::BF16, {h, t});
        pf_in[1]  = work.alloc(DType::BF16, {h, t});
        pf_logits = work.alloc(DType::BF16, {c.moe.experts, t});
        pf_ids    = static_cast<int*>(
            work.alloc_bytes(static_cast<std::size_t>(t) * kPrefetchTopK * sizeof(int)).data);
        pf_work.emplace(work.alloc_bytes(nemochonk_prefetch_scratch_bytes(model, t)).beside());
    }
    std::int32_t issued     = 0;  // prefetches issued (buffer issued % 2)
    std::int32_t prefetched = -1; // the layer whose prefetch the next routed half joins
    // Each block's write runs inside the next read (wide_step): `pending` is the port whose write
    // of `u` the next read applies first.
    const WidePort* pending = nullptr;
    const auto read         = [&](const Tensor& la, const Tensor& na, Tensor& oa, const Tensor* lb,
                          const Tensor* nb, Tensor* ob) {
        const WideRead a{&la, &na, &oa};
        const WideRead b{lb, nb, ob};
        wide_step(streams, pending, pending != nullptr ? pending_u : nullptr, c.wide.max_forget, a,
                  ob != nullptr ? &b : nullptr, c.rms_norm_eps, s);
        pending = nullptr;
    };
    // The next layer that runs after i (Moe entries are the shortcut layers' other halves).
    const auto next_layer = [&](std::int32_t i) {
        for (std::int32_t j = i + 1; j < c.layers; ++j) {
            if (w.layers[j].kind != Block::Moe) return j;
        }
        return c.layers;
    };
    const auto issue_prefetch = [&](std::int32_t i) {
        const std::int32_t j = next_layer(i);
        if (!prefetch || j >= c.layers || !w.layers[j].shortcut) return;
        const ShortcutMoe& sj = *w.layers[j].shortcut;
        const cudaStream_t ps = side->prefetch.get();
        const int b           = issued % 2;
        if (issued >= 2) side->pgate[b].wait(s); // the router two prefetches back has read it
        const WideRead r{&sj.read, &sj.norm, &pf_in[b]};
        wide_step(streams, nullptr, nullptr, c.wide.max_forget, r, nullptr, c.rms_norm_eps, s);
        side->pfork.record(s);
        side->pfork.wait(ps);
        {
            auto ls = pf_work->scope();
            ops::linear(pf_in[b], sj.gate.weight, pf_logits, sj.gate.policy, *pf_work, ps);
        }
        side->pgate[b].record(ps);
        ++issued;
        route_topk(pf_logits, sj.moe.selection_bias, prefetch_k, pf_ids, ps);
        ops::moe_prefetch(sj.moe, c.moe.op, pf_ids, t * prefetch_k, 0, ps);
        side->pjoin.record(ps);
        prefetched = j;
    };
    for (std::int32_t i = 0; i < c.layers; ++i) {
        const auto& layer = w.layers[i];
        if (layer.kind == Block::Moe) { continue; }
        auto scope = work.scope();
        try {
            if (layer.kind == Block::Mlp) {
                read(layer.ffn_port.read, layer.ffn_norm, in, nullptr, nullptr, nullptr);
                issue_prefetch(i);
                Tensor mid = work.alloc(DType::BF16, {c.mlp_inter, t});
                {
                    auto ls = work.scope();
                    ops::linear(in, layer.mlp->up.weight, mid, layer.mlp->up.policy, work, s);
                }
                relu2_inplace(mid, c.moe.op.relu2_clamp, s);
                {
                    auto ls = work.scope();
                    ops::linear(mid, layer.mlp->down.weight, u, layer.mlp->down.policy, work, s);
                }
                pending   = &layer.ffn_port;
                pending_u = &u;
                continue;
            }
            Tensor routed_in;
            if (layer.shortcut) {
                routed_in = work.alloc(DType::BF16, {h, t});
                read(layer.mixer_port.read, layer.norm, in, &layer.shortcut->read,
                     &layer.shortcut->norm, &routed_in);
                // The routed half needs only routed_in: on the side stream beside the mixer, on
                // its own arena (the mixer's scopes reuse `work` while it runs). The arenas share
                // the page's tickets, whose users are MoE and Qwen4 ops: the mixer has none. Its
                // signals, which any linear may take, are the mixer's.
                if (overlap) {
                    DeviceArena side_work(
                        work.alloc_bytes(shortcut_routed_bytes(c, *layer.shortcut, t)).beside());
                    side->fork.record(s);
                    side->fork.wait(side->stream.get());
                    if (prefetched == i) side->pjoin.wait(side->stream.get());
                    shortcut_routed(side_work, c, *layer.shortcut, routed_in, ur,
                                    side->stream.get(), false);
                    side->join.record(side->stream.get());
                } else {
                    shortcut_routed(work, c, *layer.shortcut, routed_in, ur, s,
                                    state.records == nullptr);
                }
                // The next MoE layer's prefetch, after this layer's routed half has joined the
                // previous one (pjoin is re-recorded).
                issue_prefetch(i);
            } else {
                read(layer.mixer_port.read, layer.norm, in, nullptr, nullptr, nullptr);
                issue_prefetch(i);
            }
            if (layer.kind == Block::Gdp) {
                gdp_block(work, c, layer, in, state, u, device);
            } else {
                std::vector<AttentionPart> parts;
                for (const PromptPart& part : state.parts) {
                    parts.push_back(
                        {.kv      = part.attention[layer.index],
                         .index   = part.index.empty() ? nullptr : &part.index[layer.index],
                         .columns = part.columns,
                         .max_visible_keys = part.max_visible_keys});
                }
                const bool joint = !parts.empty();
                attention_block(
                    work, c, *layer.attention, in, pos,
                    joint ? ops::Gemma4KvLayer{} : state.attention[layer.index], state.batch,
                    envelope, u, s, layer.indexer ? &*layer.indexer : nullptr,
                    state.index.empty() ? nullptr : &state.index[layer.index], true, parts);
            }
            pending   = &layer.mixer_port;
            pending_u = &u;
            if (layer.shortcut) {
                read(layer.ffn_port.read, layer.ffn_norm, in, nullptr, nullptr, nullptr);
                shortcut_shared_add(work, c, *layer.shortcut, in, ur, s,
                                    overlap ? &side->join : nullptr);
                pending   = &layer.ffn_port;
                pending_u = &ur;
            }
        } catch (const std::exception& error) {
            throw std::runtime_error("text/layers/" + std::to_string(i) +
                                     " T=" + std::to_string(t) + ": " + error.what());
        }
    }
    (void)pass;
    read(w.readout, w.final_norm, in, nullptr, nullptr, nullptr);
    return in;
}

} // namespace ninferno::models::nemotron_h
