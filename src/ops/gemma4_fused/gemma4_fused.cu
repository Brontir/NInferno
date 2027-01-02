// ninferno::ops - Gemma 4 fused elementwise Ops: Q/K/V preparation, GeGLU, sandwich-norm residual
// and the join of the two feed-forward branches. Contracts in ninferno/ops/gemma4_fused.h.
#include "core/pdl.cuh"
#include "ninferno/ops/gemma4_fused.h"
#include "ninferno/ops/gemma4_ple_gate.h"
#include "ninferno/ops/scatter.h"

#include "core/device.h" // CUDA_CHECK
#include "core/device_class.h"
#include "core/weight_walk.h"
#include "ninferno/ops/linear_swiglu.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/gemma4_fused/vec_input.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/ggml_mmq/ggml_mmq.h"
#include "ops/generic/route_authorities.h"
#include <algorithm>
#include <array>
#include <bit>
#include "ops/common/bf16_vector.cuh"
#include "ops/common/dflash_rope.cuh"
#include "ops/common/qkv_blocks.h"
#include "ops/common/warp.cuh"
#include "core/weight_walk.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/route_authorities.h"
#include "ops/launcher/embed_gather.h"
#include "ops/linear/linear_registry.h"
#include "ops/softmax_attention/gemma4/fp8_row.cuh"
#include "ops/softmax_attention/gemma4/kv_address.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ninferno::ops {
namespace {

struct QkvParams {
    const __nv_bfloat16* q_src;
    const __nv_bfloat16* k_src;
    const __nv_bfloat16* v_src;
    std::int64_t q_stride; // elements between tokens
    std::int64_t k_stride;
    std::int64_t v_stride;
    const __nv_bfloat16* q_weight;
    const __nv_bfloat16* k_weight;
    const std::int32_t* positions;
    const std::int32_t* places; // where each token is rotated: positions, or the call's places
    __nv_bfloat16* q_out;
    __nv_bfloat16* k_out;
    __nv_bfloat16* v_out;
    float eps;
    int q_heads;
    int kv_heads;
    int rotary_pairs;
    bool v_norm; // Gemma normalizes V without a learned scale; a Qwen3-style layer leaves V raw
    // Nonzero: k_out/v_out are a layer's cache planes and token t's rows go where
    // gemma4_kv_append would write them for batch row t / row_tokens (see kv_address.h), or
    // nowhere past the row's stored count.
    // Zero: [D, heads, T].
    std::int64_t kv_capacity;
    detail::Gemma4KvAddress kv;
    int row_tokens;
    // theta^(-2i/D) for the rotary pairs, formed on the host in FP64.
    double inverse_frequency[256];
    // FP8 cache planes (k_scale non-null): codes and FP32 row scales instead of k_out/v_out.
    std::uint8_t* k_codes;
    std::uint8_t* v_codes;
    float* k_scale;
    float* v_scale;
    bool turned; // Q and K in the Walsh-Hadamard basis (gemma4_turn_row)
};

constexpr int kQkvThreads = 256;

// gridDim.y blocks share a token's rows (qkv_blocks_a_token). Lane l of a warp holds the E = D/32
// contiguous features [l*E, (l+1)*E) of one head row, so the RoPE partner of a feature in lane
// l < 16 sits at the same register index in lane l + 16: the rotation needs one xor-16 shuffle per
// register and no shared staging.
// E contiguous BF16 features per lane: 16-byte vectors when E is a multiple of 8, one 8-byte
// vector at E = 4 (D = 128).
template <int E>
__device__ __forceinline__ void load_features(const __nv_bfloat16* src, float (&x)[E]) {
    if constexpr (E % 8 == 0) {
#pragma unroll
        for (int v = 0; v < E / 8; ++v) {
            const uint4 raw = *reinterpret_cast<const uint4*>(src + v * 8);
            const auto* h   = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f       = __bfloat1622float2(h[j]);
                x[v * 8 + 2 * j]     = f.x;
                x[v * 8 + 2 * j + 1] = f.y;
            }
        }
    } else {
        static_assert(E == 4, "a lane holds 4 or a multiple of 8 features");
        const uint2 raw = *reinterpret_cast<const uint2*>(src);
        const auto* h   = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 f = __bfloat1622float2(h[j]);
            x[2 * j]       = f.x;
            x[2 * j + 1]   = f.y;
        }
    }
}

template <int E>
__device__ __forceinline__ void store_features(__nv_bfloat16* out, const float (&x)[E]) {
    if constexpr (E % 8 == 0) {
#pragma unroll
        for (int v = 0; v < E / 8; ++v) {
            uint4 raw;
            auto* h = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h[j] = __floats2bfloat162_rn(x[v * 8 + 2 * j], x[v * 8 + 2 * j + 1]);
            }
            *reinterpret_cast<uint4*>(out + v * 8) = raw;
        }
    } else {
        uint2 raw;
        auto* h = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
        for (int j = 0; j < 2; ++j) { h[j] = __floats2bfloat162_rn(x[2 * j], x[2 * j + 1]); }
        *reinterpret_cast<uint2*>(out) = raw;
    }
}

template <int D, bool Packed = false, bool Short = false, bool Single = false>
__global__ void __launch_bounds__(Short ? D / 2 : kQkvThreads)
    gemma4_qkv_prepare_kernel(QkvParams p) {
    static_assert(!Short || (D == 256 && !Packed));
    constexpr int E        = D / 32;
    constexpr int kThreads = Short ? D / 2 : kQkvThreads;
    __shared__ float cosines[D / 2];
    __shared__ float sines[D / 2];

    // D512 keeps sixteen angles per lane. The original arrays make
    // sixteen different addresses contend for two banks per component.
    // XOR the row into its column on both sides of the barrier. A row is
    // sixteen float2 entries, so each low/high pair shares one address
    // and the sixteen different addresses span all thirty-two banks.
    __shared__ float2 angles[D / 2];
    const int t      = blockIdx.x;
    const double pos = static_cast<double>(p.places[t]);
    // On a short grid each warp owns exactly one row. Fetch its immutable
    // gain while building the angles. Projection outputs still wait for PDL.
    float early[E];
    if constexpr (Short) {
        const int row      = blockIdx.y * (kThreads / 32) + threadIdx.x / 32;
        const auto* weight = row < p.q_heads                ? p.q_weight
                             : row < p.q_heads + p.kv_heads ? p.k_weight
                                                            : nullptr;
        if (weight) load_features<E>(weight + (threadIdx.x & 31) * E, early);
    }
    for (int i = threadIdx.x; i < D / 2; i += kThreads) {
        if constexpr (D == 512) {
            float2 a = make_float2(1.0f, 0.0f);
            if (i < p.rotary_pairs) { rope_angle_sincos(pos * p.inverse_frequency[i], &a.y, &a.x); }
            angles[i ^ (i / E)] = a;
        } else if (i < p.rotary_pairs) {
            rope_angle_sincos(pos * p.inverse_frequency[i], &sines[i], &cosines[i]);
        } else {
            cosines[i] = 1.0f;
            sines[i]   = 0.0f;
        }
    }
    __syncthreads();
    // Under a programmatic launch (join_previous) the table above was built under the projection
    // that writes the sources; every read of them comes after this wait.
    pdl::wait_for_dependencies();

    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int rows  = p.q_heads + 2 * p.kv_heads;
    const bool high = lane >= 16;
    // A single contiguous image has no binding offset, write mask
    // or table lookup. Compute its ring slot once after the projection wait.
    int first_slot = 0;
    if constexpr (Single) first_slot = p.positions[t] % p.kv.capacity;

    // gridDim.y blocks share one token's rows; each rebuilds the small angle table.
    constexpr int kWarps = kThreads / 32;
    // Role -1 keeps the original mixed loop. The contiguous call
    // specializes 0, 1 and 2 for queries, keys and values respectively.
    const auto prepare = [&]<int Role>(int r) {
        const __nv_bfloat16* src;
        const __nv_bfloat16* weight;
        __nv_bfloat16* out  = nullptr;
        std::uint8_t* codes = nullptr; // FP8 cache: the row's codes and scale
        float* scale        = nullptr;
        bool rotate         = true;
        bool store          = true;
        if (Role == 0 || (Role < 0 && r < p.q_heads)) {
            src    = p.q_src + t * p.q_stride + static_cast<std::int64_t>(r) * D;
            weight = p.q_weight;
            out    = p.q_out + (static_cast<std::int64_t>(t) * p.q_heads + r) * D;
        } else {
            const bool key = Role == 1 || (Role < 0 && r < p.q_heads + p.kv_heads);
            const int g    = key ? r - p.q_heads : r - p.q_heads - p.kv_heads;
            src            = (key ? p.k_src + t * p.k_stride : p.v_src + t * p.v_stride) +
                  static_cast<std::int64_t>(g) * D;
            weight = key ? p.k_weight : nullptr;
            rotate = key;
            if (Single || p.kv_capacity > 0) {
                std::int64_t row;
                if constexpr (Single) {
                    row = first_slot + static_cast<std::int64_t>(g) * p.kv_capacity;
                } else {
                    const int batch_row = t / p.row_tokens;
                    store = detail::gemma4_kv_stores(p.kv, batch_row, t - batch_row * p.row_tokens);
                    const int binding = detail::gemma4_kv_binding(p.kv, batch_row);
                    const int slot    = detail::gemma4_kv_slot(p.kv, binding, p.positions[t]);
                    row               = detail::gemma4_kv_plane_offset(p.kv, binding) / D +
                          static_cast<std::int64_t>(g) * p.kv_capacity + slot;
                }
                if (Single || p.k_scale != nullptr) {
                    codes = (key ? p.k_codes : p.v_codes) + row * D;
                    scale = (key ? p.k_scale : p.v_scale) + row;
                } else {
                    out = (key ? p.k_out : p.v_out) + row * D;
                }
            } else {
                out =
                    (key ? p.k_out : p.v_out) + (static_cast<std::int64_t>(t) * p.kv_heads + g) * D;
            }
        }

        float x[E];
        load_features<E>(src + lane * E, x);
        // Warp-uniform: every lane of the warp works on the same row.
        if (rotate || p.v_norm) {
            [[maybe_unused]] float gain[E];
            if constexpr (Packed) {
                if (weight) load_features<E>(weight + lane * E, gain);
            }
            float squares = 0.0f;
#pragma unroll
            for (int j = 0; j < E; ++j) { squares += x[j] * x[j]; }
            squares         = warp_sum(squares);
            const float inv = rsqrtf(squares / D + p.eps);
#pragma unroll
            for (int j = 0; j < E; ++j) {
                x[j] *= inv;
                if (weight != nullptr) {
                    if constexpr (Short)
                        x[j] *= early[j];
                    else
                        x[j] *= Packed ? gain[j] : __bfloat162float(weight[lane * E + j]);
                }
            }
        }
        if (rotate) {
#pragma unroll
            for (int j = 0; j < E; ++j) {
                const float partner = __shfl_xor_sync(kFullWarpMask, x[j], 16);
                const int pair      = (lane & 15) * E + j;
                float c, s;
                if constexpr (D == 512) {
                    const float2 a = angles[pair ^ (lane & 15)];
                    c              = a.x;
                    s              = a.y;
                } else {
                    c = cosines[pair];
                    s = sines[pair];
                }
                x[j] = high ? fmaf(x[j], c, partner * s) : fmaf(x[j], c, -partner * s);
            }
            if (p.turned) { detail::gemma4_turn_row<E>(x, lane); }
        }
        if (store && codes != nullptr) {
            detail::gemma4_fp8_store_row<E>(codes, scale, x, lane);
        } else if (store) {
            store_features<E>(out + lane * E, x);
        }
    };
    if constexpr (Single) {
        // Full sets of warps. Keep each loop to one role so a query
        // does not test its cache format and values never rotate.
        for (int r = warp; r < p.q_heads; r += kWarps) prepare.template operator()<0>(r);
        for (int r = warp; r < p.kv_heads; r += kWarps)
            prepare.template operator()<1>(p.q_heads + r);
        for (int r = warp; r < p.kv_heads; r += kWarps)
            prepare.template operator()<2>(p.q_heads + p.kv_heads + r);
    } else {
        for (int r = blockIdx.y * kWarps + warp; r < rows; r += gridDim.y * kWarps) {
            prepare.template operator()<-1>(r);
            if constexpr (Short) break;
        }
    }
}

// With shared KV the layer receives only Q. There is no dependent
// projection to wait for, no cache destination to compute and no K or V
// role. Fetch the query and its gain while the CTA builds its angles.
template <int D, int Warps, bool Reuse = false>
__global__ void __launch_bounds__(Warps * 32) gemma4_query_kernel(QkvParams p) {
    constexpr int E   = D / 32;
    const int t       = blockIdx.x;
    const double pos  = static_cast<double>(p.places[t]);
    const int row     = blockIdx.y * Warps + threadIdx.x / 32;
    const int lane    = threadIdx.x & 31;
    auto offset       = std::int64_t(row) * D + lane * E;
    float x[E], gain[E];
    load_features<E>(p.q_weight + lane * E, gain);
    load_features<E>(p.q_src + std::int64_t(t) * p.q_stride + offset, x);

    // In a given iteration the 16 different pairs used by a warp
    // span all 32 banks. Lanes 16 apart read the same angle.
    __shared__ float2 angles[D / 2];
    for (int i = threadIdx.x; i < D / 2; i += 32 * Warps) {
        float2 a = make_float2(1.f, 0.f);
        if (i < p.rotary_pairs) rope_angle_sincos(pos * p.inverse_frequency[i], &a.y, &a.x);
        angles[i ^ (i / E)] = a;
    }
    __syncthreads();
    // Long prompt. Reuse the token's angles and this lane's gain for
    // another head. The dispatcher gives each warp the same number of rows.
    for (int h = row;; h += Warps) {
        float squares = 0;
#pragma unroll
        for (int j = 0; j < E; ++j) squares += x[j] * x[j];
        const float inv = rsqrtf(warp_sum(squares) / D + p.eps);
#pragma unroll
        for (int j = 0; j < E; ++j) x[j] = x[j] * inv * gain[j];
#pragma unroll
        for (int j = 0; j < E; ++j) {
            const float partner = __shfl_xor_sync(kFullWarpMask, x[j], 16);
            const int pair      = (lane & 15) * E + j;
            const float2 a      = angles[pair ^ (lane & 15)];
            x[j] = lane >= 16 ? fmaf(x[j], a.x, partner * a.y) : fmaf(x[j], a.x, -partner * a.y);
        }
        if (p.turned) detail::gemma4_turn_row<E>(x, lane);
        store_features<E>(p.q_out + std::int64_t(t) * p.q_heads * D + offset, x);
        if constexpr (!Reuse) break;
        if (h + Warps >= p.q_heads) break;
        offset += Warps * D;
        load_features<E>(p.q_src + std::int64_t(t) * p.q_stride + offset, x);
    }
}

__device__ __forceinline__ float gelu_tanh(float z) {
    constexpr float kAlpha = 0.7978845608028654f; // sqrt(2/pi)
    const float inner      = kAlpha * fmaf(0.044715f * z, z * z, z);
    return 0.5f * z * (1.0f + tanhf(inner));
}

// GeGLU over separate gate and multiplier planes; `up` may be a row slice with a padded token
// stride (a layer's rows of the per-layer inputs). Strides are in elements.
__global__ void gelu_tanh_mul2_kernel(const __nv_bfloat16* __restrict__ gate,
                                      std::int64_t gate_stride,
                                      const __nv_bfloat16* __restrict__ up, std::int64_t up_stride,
                                      __nv_bfloat16* __restrict__ out, int width,
                                      std::int64_t pairs) {
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < pairs; index += stride) {
        const std::int64_t element = 2 * index;
        const std::int64_t column  = element / width;
        const int row              = static_cast<int>(element - column * width);
        const float2 g             = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(gate + column * gate_stride + row));
        const float2 u = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(up + column * up_stride + row));
        *reinterpret_cast<__nv_bfloat162*>(out + element) =
            __floats2bfloat162_rn(gelu_tanh(g.x) * u.x, gelu_tanh(g.y) * u.y);
    }
}

// Stream a thin GeGLU plane across token boundaries. The gate and
// destination are dense. Only the per-layer multiplier has a stride.
__global__ void gelu_tanh_mul_slices_kernel(const Bf16x4Pack* __restrict__ gate,
                                            const Bf16x4Pack* __restrict__ up,
                                            std::int64_t up_stride, Bf16x4Pack* __restrict__ out,
                                            int shift, std::int64_t count) {
    const unsigned mask = (1u << shift) - 1;
    const auto stride   = std::int64_t(blockDim.x) * gridDim.x;
    for (auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const auto g = gate[i];
        const auto u = up[(i >> shift) * up_stride + (static_cast<unsigned>(i) & mask)];
        Bf16x4Pack result;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 a = __bfloat1622float2(g.pair[j]);
            const float2 b = __bfloat1622float2(u.pair[j]);
            result.pair[j] = __floats2bfloat162_rn(gelu_tanh(a.x) * b.x, gelu_tanh(a.y) * b.y);
        }
        out[i] = result;
    }
}

// A block owns a tile of one token column. A pair never straddles a column.
// Strides in paired elements support packed gate/up and the padded PLE multiplier.
template <int Pairs>
__global__ void
gelu_tanh_mul_kernel(const Bf16PairPack<Pairs>* __restrict__ gate, std::int64_t gate_stride,
                     const Bf16PairPack<Pairs>* __restrict__ up, std::int64_t up_stride,
                     Bf16PairPack<Pairs>* __restrict__ out, int width, int columns) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= width) return;
    for (std::int64_t col = blockIdx.y; col < columns; col += gridDim.y) {
        const auto g = gate[col * gate_stride + row];
        const auto u = up[col * up_stride + row];
        Bf16PairPack<Pairs> result;
#pragma unroll
        for (int j = 0; j < Pairs; ++j) {
            const float2 a = __bfloat1622float2(g.pair[j]);
            const float2 b = __bfloat1622float2(u.pair[j]);
            result.pair[j] = __floats2bfloat162_rn(gelu_tanh(a.x) * b.x, gelu_tanh(a.y) * b.y);
        }
        out[col * width + row] = result;
    }
}

void launch_gelu_tanh_mul(const void* gate, std::int64_t gate_stride, const void* up,
                          std::int64_t up_stride, Tensor& out, cudaStream_t stream) {
    const int row_pairs = out.ne[0] / 2;
    const int tokens    = out.ne[1];
    if (tokens == 0) return;
    constexpr int threads = 128;
    const int blocks_y    = tokens < 65535 ? tokens : 65535;
    const auto addresses  = reinterpret_cast<std::uintptr_t>(gate) |
                           reinterpret_cast<std::uintptr_t>(up) |
                           reinterpret_cast<std::uintptr_t>(out.data);
    bool packed = (addresses & 7) == 0 && (row_pairs | up_stride | gate_stride) % 2 == 0 &&
                  row_pairs >= threads * 2;
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH < 75
    // NINFERNO-SPECIAL(arch:sm70): one pair per thread sustains more bandwidth
    // on Volta outside L2. Recheck if the load width or math changes.
    packed = packed && out.numel() < 2 * 1024 * 1024;
#elif defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH < 80
    // NINFERNO-SPECIAL(arch:sm75): Turing benefits from more independent
    // lanes on short grids. Recheck if the load width or math changes.
    packed = packed && out.numel() >= 128 * 1024;
#endif
    if (packed) {
        const dim3 grid((row_pairs / 2 + threads - 1) / threads, blocks_y);
        gelu_tanh_mul_kernel<2><<<grid, threads, 0, stream>>>(
            static_cast<const Bf16x4Pack*>(gate), gate_stride / 2,
            static_cast<const Bf16x4Pack*>(up), up_stride / 2, static_cast<Bf16x4Pack*>(out.data),
            row_pairs / 2, tokens);
    } else {
        const dim3 grid((row_pairs + threads - 1) / threads, blocks_y);
        gelu_tanh_mul_kernel<1><<<grid, threads, 0, stream>>>(
            static_cast<const Bf16PairPack<1>*>(gate), gate_stride,
            static_cast<const Bf16PairPack<1>*>(up), up_stride,
            static_cast<Bf16PairPack<1>*>(out.data), row_pairs, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

__global__ void scale_bf16_kernel(__nv_bfloat162* __restrict__ x, float scale,
                                  std::int64_t pairs) {
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < pairs; index += stride) {
        const float2 v = __bfloat1622float2(x[index]);
        x[index]       = __floats2bfloat162_rn(v.x * scale, v.y * scale);
    }
}

// Per-layer embedding inputs: one warp per (layer slice, token), P features of it.
struct PleParams {
    const __nv_bfloat16* projection; // [L*P, T]
    const __nv_bfloat16* table_rows; // [L*P, T]
    const __nv_bfloat16* weight;     // [P]
    __nv_bfloat16* out;              // [L*P, T], may be `projection`
    int width;                       // P
    int slices;                      // L
    std::int64_t tokens;
    float eps, projection_scale, embedding_scale, input_scale;
};

constexpr int kPleThreads = 256;

__device__ __forceinline__ float bf16_round(float value) {
    return __bfloat162float(__float2bfloat16(value));
}

__global__ void __launch_bounds__(kPleThreads) gemma4_ple_inputs_kernel(PleParams p) {
    const int lane            = threadIdx.x & 31;
    const std::int64_t warp   = static_cast<std::int64_t>(blockIdx.x) * (kPleThreads / 32) +
                              (threadIdx.x >> 5);
    const std::int64_t warps  = p.tokens * p.slices;
    if (warp >= warps) { return; }
    const std::int64_t base = warp * p.width;
    float sum = 0.0f;
    for (int i = 2 * lane; i < p.width; i += 64) {
        const float2 v = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(p.projection + base + i));
        const float a0 = bf16_round(v.x * p.projection_scale);
        const float a1 = bf16_round(v.y * p.projection_scale);
        sum += a0 * a0 + a1 * a1;
    }
    const float inverse = rsqrtf(warp_sum(sum) / p.width + p.eps);
    for (int i = 2 * lane; i < p.width; i += 64) {
        const float2 v = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(p.projection + base + i));
        const float2 e = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(p.table_rows + base + i));
        const float2 w =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.weight + i));
        const float n0 = bf16_round(bf16_round(v.x * p.projection_scale) * inverse * w.x);
        const float n1 = bf16_round(bf16_round(v.y * p.projection_scale) * inverse * w.y);
        const float s0 = bf16_round(n0 + bf16_round(e.x * p.embedding_scale));
        const float s1 = bf16_round(n1 + bf16_round(e.y * p.embedding_scale));
        *reinterpret_cast<__nv_bfloat162*>(p.out + base + i) =
            __floats2bfloat162_rn(s0 * p.input_scale, s1 * p.input_scale);
    }
}

enum class PleLookup { None, Dense, Q8 };

struct PleTable {
    const std::int32_t* ids = nullptr;
    const __half* scales    = nullptr;
};

// A lane keeps the BF16-rounded projection through the reduction. Pair
// order and each scale/round boundary match the variable-width path.
template <int Pairs, PleLookup Lookup = PleLookup::None>
__global__ void ple_register_kernel(PleParams p, PleTable table) {
    const int lane   = threadIdx.x & 31;
    const auto slice = std::int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    auto warp        = slice;
    auto row         = slice;
    if constexpr (Lookup == PleLookup::None) {
        if (warp >= p.tokens * p.slices) return;
    } else {
        if (slice >= p.slices) return;
        warp += std::int64_t(blockIdx.y) * p.slices;
        row += std::int64_t(table.ids[blockIdx.y]) * p.slices;
    }
    const auto base       = warp * Pairs * 32 + lane;
    const auto embed_base = row * Pairs * 32 + lane;
    unsigned words[(Pairs + 1) / 2];
    float q8_scale[Pairs];
    if constexpr (Lookup == PleLookup::Q8) {
        const auto scales = reinterpret_cast<const __half2*>(table.scales);
        const auto values = reinterpret_cast<const unsigned*>(p.table_rows);
#pragma unroll
        for (int j = 0; j < Pairs; ++j) {
            const auto group = row * Pairs + j;
            const auto scale = scales[group];
            q8_scale[j]      = __half2float(lane < 16 ? scale.x : scale.y);
        }
        // Each warp requests a contiguous 128-byte span of codes,
        // then shuffles adjacent pairs back into projection lane order.
        static_assert(Pairs >= 4);
#pragma unroll
        for (int j = 0; j < Pairs / 2; ++j) words[j] = values[row * Pairs * 16 + 32 * j + lane];
    }
    __nv_bfloat162 scaled[Pairs], gain[Pairs], embed[Pairs];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Pairs; ++j) {
        const auto i = base + 32 * j;
        auto v       = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(p.projection)[i]);
        scaled[j]    = __floats2bfloat162_rn(v.x * p.projection_scale, v.y * p.projection_scale);
        const auto a = __bfloat1622float2(scaled[j]);
        sum += a.x * a.x + a.y * a.y;
        const auto k = embed_base + 32 * j;
        if constexpr (Lookup == PleLookup::Q8) {
            const auto word   = __shfl_sync(0xffffffffu, words[j / 2], 16 * (j & 1) + lane / 2);
            const auto pair   = word >> (16 * (lane & 1));
            const int x       = int((pair & 255u) ^ 128u) - 128;
            const int y       = int(((pair >> 8) & 255u) ^ 128u) - 128;
            const float scale = q8_scale[j];
            embed[j]          = __floats2bfloat162_rn(float(x) * scale, float(y) * scale);
        } else {
            embed[j] = reinterpret_cast<const __nv_bfloat162*>(p.table_rows)[k];
        }
        gain[j] = reinterpret_cast<const __nv_bfloat162*>(p.weight)[lane + 32 * j];
    }
    const float inverse = rsqrtf(warp_sum(sum) / (Pairs * 64) + p.eps);
#pragma unroll
    for (int j = 0; j < Pairs; ++j) {
        const auto a   = __bfloat1622float2(scaled[j]);
        const auto e   = __bfloat1622float2(embed[j]);
        const auto w   = __bfloat1622float2(gain[j]);
        const float n0 = bf16_round(a.x * inverse * w.x);
        const float n1 = bf16_round(a.y * inverse * w.y);
        const float s0 = bf16_round(n0 + bf16_round(e.x * p.embedding_scale));
        const float s1 = bf16_round(n1 + bf16_round(e.y * p.embedding_scale));
        reinterpret_cast<__nv_bfloat162*>(p.out)[base + 32 * j] =
            __floats2bfloat162_rn(s0 * p.input_scale, s1 * p.input_scale);
    }
}

struct ResidualNormParams {
    __nv_bfloat16* x;
    const __nv_bfloat16* a;
    const __nv_bfloat16* a_weight; // null: the branch is `a` itself
    const __nv_bfloat16* b;
    const __nv_bfloat16* b_weight;
    const __nv_bfloat16* post_weight;
    const __nv_bfloat16* out_weight1;
    __nv_bfloat16* out1;
    const __nv_bfloat16* out_weight2; // null: one output
    __nv_bfloat16* out2;
    const __nv_bfloat16* out_weight3; // null: no third output
    __nv_bfloat16* out3;
    int width;
    float eps;
    float scale;
};

struct FeatureNormParams : ResidualNormParams {
    uint4* feature;
    std::int64_t feature_stride;
};

constexpr int kResidualThreads  = 512;
constexpr int kResidualMaxWidth = 8192;

// One block per column. The branch, then the updated residual, are staged in shared memory as
// FP32 so each of the up to four reductions reads on-chip data; the residual is staged *after*
// its BF16 rounding, so the output norms see exactly what a later RMSNorm of x would read.
template <bool kTwoBranches>
__global__ void __launch_bounds__(kResidualThreads)
    gemma4_residual_norm_kernel(ResidualNormParams p) {
    extern __shared__ float stage[]; // [width]
    __shared__ float scratch[kResidualThreads / 32];
    const int width         = p.width;
    const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * width;

    float branch_inverse = 0.0f;
    if constexpr (kTwoBranches) {
        float sa = 0.0f, sb = 0.0f;
        for (int i = threadIdx.x; i < width; i += kResidualThreads) {
            const float va = __bfloat162float(p.a[base + i]);
            const float vb = __bfloat162float(p.b[base + i]);
            sa += va * va;
            sb += vb * vb;
        }
        const float ia = rsqrtf(block_sum<kResidualThreads>(sa, scratch) / width + p.eps);
        const float ib = rsqrtf(block_sum<kResidualThreads>(sb, scratch) / width + p.eps);
        float st       = 0.0f;
        for (int i = threadIdx.x; i < width; i += kResidualThreads) {
            const float t = __bfloat162float(p.a[base + i]) * ia * __bfloat162float(p.a_weight[i]) +
                            __bfloat162float(p.b[base + i]) * ib * __bfloat162float(p.b_weight[i]);
            stage[i] = t;
            st += t * t;
        }
        branch_inverse = rsqrtf(block_sum<kResidualThreads>(st, scratch) / width + p.eps);
    } else {
        float st = 0.0f;
        for (int i = threadIdx.x; i < width; i += kResidualThreads) {
            const float t = __bfloat162float(p.a[base + i]);
            stage[i]      = t;
            st += t * t;
        }
        branch_inverse = rsqrtf(block_sum<kResidualThreads>(st, scratch) / width + p.eps);
    }

    float sx = 0.0f;
    for (int i = threadIdx.x; i < width; i += kResidualThreads) {
        const float updated = (__bfloat162float(p.x[base + i]) +
                               stage[i] * branch_inverse * __bfloat162float(p.post_weight[i])) *
                              p.scale;
        const __nv_bfloat16 stored = __float2bfloat16(updated);
        p.x[base + i]              = stored;
        const float rounded        = __bfloat162float(stored);
        stage[i]                   = rounded;
        sx += rounded * rounded;
    }
    if (p.out1 == nullptr) { return; } // update only: nothing reads a normalized x
    const float x_inverse = rsqrtf(block_sum<kResidualThreads>(sx, scratch) / width + p.eps);
    for (int i = threadIdx.x; i < width; i += kResidualThreads) {
        const float normed = stage[i] * x_inverse;
        p.out1[base + i]   = __float2bfloat16(normed * __bfloat162float(p.out_weight1[i]));
        if (p.out_weight2 != nullptr) {
            p.out2[base + i] = __float2bfloat16(normed * __bfloat162float(p.out_weight2[i]));
        }
        if (p.out_weight3 != nullptr) {
            p.out3[base + i] = __float2bfloat16(normed * __bfloat162float(p.out_weight3[i]));
        }
    }
}

// Two partial sums reduced together: one pass of shuffles and one barrier pair for both.
__device__ __forceinline__ float2 block_sum2(float2 value, float2* scratch) {
    constexpr int kWarps = kResidualThreads / 32;
    const int lane       = threadIdx.x & 31;
    const int warp       = threadIdx.x >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value.x += __shfl_xor_sync(kFullWarpMask, value.x, offset);
        value.y += __shfl_xor_sync(kFullWarpMask, value.y, offset);
    }
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float2 total = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        total.x += scratch[w].x;
        total.y += scratch[w].y;
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ void unpack8(const uint4& raw, float* out) {
    const auto* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        out[2 * j]     = f.x;
        out[2 * j + 1] = f.y;
    }
}

struct VecInputParams : ResidualNormParams {
    std::int8_t* codes;
    half2* scales;
};

// Same q8_1 bytes as ggml_mmq::vec_quantize_activation. A lane has
// eight *rounded* input values, so four adjacent lanes own one group.
// Complete 256-value spans ensure all lanes of each active warp participate.
__device__ __forceinline__ void emit_vec_group(const uint4& stored, std::int8_t* codes,
                                               half2* scales, int vector) {
    float x[8];
    unpack8(stored, x);
    unsigned key = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned bits = __float_as_uint(fabsf(x[i]));
        // Match the warp quantizer's fmaxf semantics, including an all-NaN group.
        key = max(key, bits > 0x7f800000U ? 0U : bits + 1U);
    }
    key               = max(key, __shfl_xor_sync(kFullWarpMask, key, 1, 4));
    key               = max(key, __shfl_xor_sync(kFullWarpMask, key, 2, 4));
    const float amax  = __uint_as_float(key - 1U);
    const float inv   = amax > 0.0F ? 127.0F / amax : 0.0F;
    unsigned words[2] = {};
    int sum           = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto q = static_cast<std::int8_t>(roundf(x[i] * inv));
        words[i / 4] |= static_cast<unsigned>(static_cast<std::uint8_t>(q)) << (8 * (i & 3));
        sum += static_cast<int>(q);
    }
    *reinterpret_cast<uint2*>(codes + 8 * vector) = make_uint2(words[0], words[1]);
    sum += __shfl_xor_sync(kFullWarpMask, sum, 1, 4);
    sum += __shfl_xor_sync(kFullWarpMask, sum, 2, 4);
    if ((vector & 3) == 0) {
        constexpr float max_half = 65504.0F;
        const float d            = amax / 127.0F;
        scales[vector / 4]       = make_half2(
            fminf(d, max_half), fminf(fmaxf(d * static_cast<float>(sum), -max_half), max_half));
    }
}

// Widths that are whole 16-byte vectors (every Gemma 4 width). The one-block-per-column schedule
// above spends most of a decode column on dependent round trips to memory: here every input and
// weight vector a thread will need is requested in one burst into registers, the two branch
// norms share one reduction, and the result never visits shared memory. Same formula, same
// single rounding of x; only the reduction order differs.
constexpr int kResidualVectors = kResidualMaxWidth / 8 / kResidualThreads; // per thread, max

// Short, single-branch rows have one scratch array per reduction. No warp
// can overwrite a sum another warp is still reading. Keep the order of the
// nonzero terms and omit only trailing warps with no vectors.
template <int Threads>
__device__ __forceinline__ float residual_vector_sum(float value, float* scratch) {
    if constexpr (Threads == kResidualThreads) return block_sum<Threads>(value, scratch);
    value = warp_sum(value);
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x / 32] = value;
    __syncthreads();
    float total = 0.0F;
#pragma unroll
    for (int w = 0; w < Threads / 32; ++w) total += scratch[w];
    return total;
}

template <bool kTwoBranches, int Vectors = kResidualVectors, int Outputs = -1,
          class Params = ResidualNormParams, int Threads = kResidualThreads>
__global__ void __launch_bounds__(Threads) gemma4_residual_norm_vector_kernel(Params p) {
    static_assert(Threads == kResidualThreads || (!kTwoBranches && Vectors == 1));
    // A programmatic dependent (a decode projection of the output) may launch now: it waits for
    // this kernel before it reads, and streams its weights meanwhile.
    if constexpr (!std::is_same_v<Params, VecInputParams>) {
        if (threadIdx.x == 0) pdl::trigger_dependents();
    }
    __shared__ float2 scratch2[kResidualThreads / 32];
    __shared__ float scratch[Threads / 32];
    __shared__ float final_sums[Threads / 32];
    const int vectors       = p.width / 8;
    const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * p.width;
    const bool second       = Outputs < 0 ? p.out_weight2 != nullptr : Outputs >= 2;
    const bool third        = Outputs < 0 ? p.out_weight3 != nullptr : Outputs >= 3;
    const auto load         = [](const __nv_bfloat16* src, int v) {
        return *reinterpret_cast<const uint4*>(src + static_cast<std::int64_t>(v) * 8);
    };
    uint4 ra[Vectors], rb[Vectors], rx[Vectors];
    uint4 wa[Vectors], wb[Vectors], wp[Vectors];
    uint4 w1[Vectors], w2[Vectors], w3[Vectors];
    // The weights first: under a programmatic launch (gemma4_residual_norm's join_previous) they
    // load under the previous kernel, and x and the branch, its output, after the wait.
#pragma unroll
    for (int c = 0; c < Vectors; ++c) {
        const int v = threadIdx.x + c * kResidualThreads;
        if (v < vectors) {
            wp[c] = load(p.post_weight, v);
            if (Outputs < 0 ? p.out1 != nullptr : Outputs >= 1) { w1[c] = load(p.out_weight1, v); }
            if constexpr (kTwoBranches) {
                wa[c] = load(p.a_weight, v);
                wb[c] = load(p.b_weight, v);
            }
            if (second) { w2[c] = load(p.out_weight2, v); }
            if (third) { w3[c] = load(p.out_weight3, v); }
        }
    }
    pdl::wait_for_dependencies();
#pragma unroll
    for (int c = 0; c < Vectors; ++c) {
        const int v = threadIdx.x + c * kResidualThreads;
        if (v < vectors) {
            ra[c] = load(p.a + base, v);
            rx[c] = load(p.x + base, v);
            if constexpr (kTwoBranches) { rb[c] = load(p.b + base, v); }
        }
    }

    float t[Vectors][8];
    float st = 0.0f;
    if constexpr (kTwoBranches) {
        float2 s = make_float2(0.0f, 0.0f);
        float fb[Vectors][8];
#pragma unroll
        for (int c = 0; c < Vectors; ++c) {
            if (threadIdx.x + c * kResidualThreads < vectors) {
                unpack8(ra[c], t[c]);
                unpack8(rb[c], fb[c]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s.x += t[c][j] * t[c][j];
                    s.y += fb[c][j] * fb[c][j];
                }
            }
        }
        s              = block_sum2(s, scratch2);
        const float ia = rsqrtf(s.x / p.width + p.eps);
        const float ib = rsqrtf(s.y / p.width + p.eps);
#pragma unroll
        for (int c = 0; c < Vectors; ++c) {
            if (threadIdx.x + c * kResidualThreads < vectors) {
                float fa[8], fwb[8];
                unpack8(wa[c], fa);
                unpack8(wb[c], fwb);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    t[c][j] = t[c][j] * ia * fa[j] + fb[c][j] * ib * fwb[j];
                    st += t[c][j] * t[c][j];
                }
            }
        }
    } else {
#pragma unroll
        for (int c = 0; c < Vectors; ++c) {
            if (threadIdx.x + c * kResidualThreads < vectors) {
                unpack8(ra[c], t[c]);
#pragma unroll
                for (int j = 0; j < 8; ++j) { st += t[c][j] * t[c][j]; }
            }
        }
    }
    const float branch_inverse =
        rsqrtf(residual_vector_sum<Threads>(st, scratch) / p.width + p.eps);

    float sx = 0.0f;
#pragma unroll
    for (int c = 0; c < Vectors; ++c) {
        const int v = threadIdx.x + c * kResidualThreads;
        if (v < vectors) {
            float fx[8], fp[8];
            unpack8(rx[c], fx);
            unpack8(wp[c], fp);
            uint4 stored;
            auto* h = reinterpret_cast<__nv_bfloat162*>(&stored);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float u0 = (fx[2 * j] + t[c][2 * j] * branch_inverse * fp[2 * j]) * p.scale;
                const float u1 =
                    (fx[2 * j + 1] + t[c][2 * j + 1] * branch_inverse * fp[2 * j + 1]) * p.scale;
                h[j]            = __floats2bfloat162_rn(u0, u1);
                const float2 r  = __bfloat1622float2(h[j]);
                t[c][2 * j]     = r.x;
                t[c][2 * j + 1] = r.y;
                sx += r.x * r.x + r.y * r.y;
            }
            *reinterpret_cast<uint4*>(p.x + base + static_cast<std::int64_t>(v) * 8) = stored;
            if constexpr (std::is_same_v<Params, FeatureNormParams>) {
                p.feature[blockIdx.x * p.feature_stride + v] = stored;
            }
        }
    }
    if (Outputs < 0 ? p.out1 == nullptr : Outputs == 0) {
        return;
    } // update only: nothing reads a normalized x
    float* sums           = Threads == kResidualThreads ? scratch : final_sums;
    const float x_inverse = rsqrtf(residual_vector_sum<Threads>(sx, sums) / p.width + p.eps);
    // Vec waits before its first weight load. Release it while packing q8_1,
    // keeping its CTAs out of both reductions.
    if constexpr (std::is_same_v<Params, VecInputParams>) {
        if (threadIdx.x == 0) pdl::trigger_dependents();
    }
#pragma unroll
    for (int c = 0; c < Vectors; ++c) {
        const int v = threadIdx.x + c * kResidualThreads;
        if (v < vectors) {
            float f1[8];
            unpack8(w1[c], f1);
            uint4 o1;
            auto* h1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h1[j] = __floats2bfloat162_rn(t[c][2 * j] * x_inverse * f1[2 * j],
                                              t[c][2 * j + 1] * x_inverse * f1[2 * j + 1]);
            }
            *reinterpret_cast<uint4*>(p.out1 + base + static_cast<std::int64_t>(v) * 8) = o1;
            if constexpr (std::is_same_v<Params, VecInputParams>) {
                emit_vec_group(o1, p.codes + base, p.scales + base / 32, v);
            }
            if (second) {
                float f2[8];
                unpack8(w2[c], f2);
                uint4 o2;
                auto* h2 = reinterpret_cast<__nv_bfloat162*>(&o2);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    h2[j] = __floats2bfloat162_rn(t[c][2 * j] * x_inverse * f2[2 * j],
                                                  t[c][2 * j + 1] * x_inverse * f2[2 * j + 1]);
                }
                *reinterpret_cast<uint4*>(p.out2 + base + static_cast<std::int64_t>(v) * 8) = o2;
            }
            if (third) {
                float f3[8];
                unpack8(w3[c], f3);
                uint4 o3;
                auto* h3 = reinterpret_cast<__nv_bfloat162*>(&o3);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    h3[j] = __floats2bfloat162_rn(t[c][2 * j] * x_inverse * f3[2 * j],
                                                  t[c][2 * j + 1] * x_inverse * f3[2 * j + 1]);
                }
                *reinterpret_cast<uint4*>(p.out3 + base + static_cast<std::int64_t>(v) * 8) = o3;
            }
        }
    }
}

// ---- host-side validation ---------------------------------------------------------------------

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::invalid_argument(message); }
}

void require_bf16_vector(const Tensor& t, std::int32_t length, const char* op, const char* name) {
    require(t.dtype == DType::BF16 && t.ne[0] == length && t.ne[1] == 1 && t.ne[2] == 1 &&
                t.ne[3] == 1 && t.is_contiguous() && t.data != nullptr,
            std::string(op) + ": " + name + " must be contiguous BF16 [" + std::to_string(length) +
                "]");
}

void require_bf16_matrix(const Tensor& t, std::int32_t rows, std::int32_t columns, const char* op,
                         const char* name) {
    require(t.dtype == DType::BF16 && t.ne[0] == rows && t.ne[1] == columns && t.ne[2] == 1 &&
                t.ne[3] == 1 && t.is_contiguous() && t.data != nullptr,
            std::string(op) + ": " + name + " must be contiguous BF16 [" + std::to_string(rows) +
                "," + std::to_string(columns) + "]");
}

// A projection-output slice: features contiguous, token stride a multiple of 16 bytes.
std::int64_t source_stride(const Tensor& t, std::int32_t width, std::int32_t tokens,
                           const char* name) {
    require(t.dtype == DType::BF16 && t.ne[0] == width && t.ne[1] == tokens && t.ne[2] == 1 &&
                t.ne[3] == 1 && t.data != nullptr,
            std::string("gemma4_qkv_prepare: ") + name + " must be BF16 [heads*D, T]");
    require(t.nb[0] == 2 && t.nb[1] >= static_cast<std::int64_t>(width) * 2 && t.nb[1] % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(t.data) % 16 == 0,
            std::string("gemma4_qkv_prepare: ") + name +
                " needs contiguous features and a 16-byte-aligned token stride");
    return t.nb[1] / 2;
}

// Whether the strided extents of two [ne0, ne1] views (first byte to one past the last) meet.
bool extents_overlap(const Tensor& a, const Tensor& b) {
    const auto* a0 = static_cast<const char*>(a.data);
    const auto* b0 = static_cast<const char*>(b.data);
    const auto a1  = a0 + (a.ne[1] - 1) * a.nb[1] + a.ne[0] * a.nb[0];
    const auto b1  = b0 + (b.ne[1] - 1) * b.nb[1] + b.ne[0] * b.nb[0];
    return a0 < b1 && b0 < a1;
}

// Whole stripes need only the eight warp partials. Publish once, then let
// each lane finish the same descending addition tree. `sums` is aligned to 16 bytes.
__device__ __forceinline__ float rounded_full_sum(float value, float* sums) {
    constexpr int warps = 8;
    const int lane = threadIdx.x & (kWarpSize - 1);
    value          = warp_reduce_sum(value);
    if (lane == 0) sums[threadIdx.x / kWarpSize] = value;
    __syncthreads();
    float4 low, high;
    memcpy(&low, sums, sizeof(float4));
    memcpy(&high, sums + warps / 2, sizeof(float4));
    const float terms[4] = {low.x + high.x, low.y + high.y, low.z + high.z, low.w + high.w};
    return (terms[0] + terms[2]) + (terms[1] + terms[3]);
}

// Preserve the pair reduction order of plain RMSNorm, including D=2048
// where each lane accumulates four terms in sequence. The scratch is the kernel's: a function's
// static __shared__ gives the object one debug section of shared memory, and with some orders of
// the objects nvlink charged these kernels with 48 KiB they do not use (#2283; token_column_lse in
// kernel/token_distribution.cuh has the same cure).
template <int Block>
inline constexpr int kRoundedScratch = Block / kWarpSize + 1;

template <int Block, int Passes, bool FourTerms, bool Whole = false>
__device__ __forceinline__ float rounded_inverse(const __nv_bfloat162 (&values)[Passes], int d,
                                                 float eps, float* scratch) {
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + Block * j;
        if (Whole || i < d / 2) {
            const auto v = __bfloat1622float2(values[j]);
            if constexpr (FourTerms)
                sum = sum + v.x * v.x + v.y * v.y;
            else
                sum += v.x * v.x + v.y * v.y;
        }
    }
    if constexpr (Whole) {
        static_assert(Block == 8 * kWarpSize);
        const float total = rounded_full_sum(sum, scratch);
        return rsqrtf(total / static_cast<float>(d) + eps);
    }
    float& inv        = scratch[Block / kWarpSize];
    const float total = block_reduce_sum<Block>(sum, scratch);
    if (threadIdx.x == 0) inv = rsqrtf(total / static_cast<float>(d) + eps);
    __syncthreads();
    return inv;
}

template <class Run>
void rounded_dispatch(int d, Run run) {
    if (d == 2048)
        run.template operator()<512, 2, true>();
    else if (d <= 1024)
        run.template operator()<256, 2, false>();
    else if (d <= 1536)
        run.template operator()<256, 3, false>();
    else if (d <= 3072)
        run.template operator()<256, 6, false>();
    else if (d == 5120)
        run.template operator()<256, 10, false>();
    else if (d <= 6144)
        run.template operator()<512, 6, false>();
    else
        run.template operator()<512, 8, false>();
}

bool rounded_operand(const Tensor& a, int d, int t = 1) {
    return d >= 512 && d <= 8192 && d % 2 == 0 && t > 0 && a.ne[0] == d && a.ne[1] == t &&
           a.ne[2] == 1 && a.ne[3] == 1 && a.dtype == DType::BF16 && a.data != nullptr &&
           a.is_contiguous() && (reinterpret_cast<std::uintptr_t>(a.data) & 3U) == 0;
}

template <int Block, int Passes, bool FourTerms, bool Whole = false>
__device__ __forceinline__ void
rounded_output(const __nv_bfloat162 (&values)[Passes], const __nv_bfloat162 (&w)[Passes],
               __nv_bfloat162* out, int d, float eps, float* scratch) {
    const auto base = std::int64_t(blockIdx.x) * (d / 2);
    const float inv = rounded_inverse<Block, Passes, FourTerms, Whole>(values, d, eps, scratch);
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + Block * j;
        if (Whole || i < d / 2) {
            const auto v    = __bfloat1622float2(values[j]);
            const auto gain = __bfloat1622float2(w[j]);
            out[base + i]   = __floats2bfloat162_rn(v.x * inv * gain.x, v.y * inv * gain.y);
        }
    }
}

template <int Block, int Passes, bool FourTerms, bool Quantized, bool Scaled = false>
__global__ void token_norm_kernel(const std::int32_t* __restrict__ ids,
                                  const void* __restrict__ table, const __half* __restrict__ scales,
                                  float scale, const __nv_bfloat162* __restrict__ weight, float eps,
                                  __nv_bfloat162* __restrict__ x, __nv_bfloat162* __restrict__ out,
                                  int input_d) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // rounded_dispatch reserves ten passes for the fixed 5120-wide row.
    const int d    = Passes == 10 ? 5120 : input_d;
    const auto src = std::int64_t(ids[blockIdx.x]) * (d / 2);
    const auto dst = std::int64_t(blockIdx.x) * (d / 2);
    __nv_bfloat162 values[Passes], w[Passes];
    // Fetch every full stripe before decoding. Only the last one
    // can be partial. Separate loads hide the scale-plane latency.
    char2 codes[Passes];
    __half gains[Passes];
#pragma unroll
    for (int j = 0; j < Passes; j++) {
        const int i = threadIdx.x + Block * j;
        if ((j + 1 < Passes || i < d / 2) && Quantized) {
            codes[j] = static_cast<const char2*>(table)[src + i];
            gains[j] = scales[(src + i) / 16];
        }
    }
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + Block * j;
        if (j + 1 < Passes || i < d / 2) {
            w[j] = weight[i];
            if constexpr (Quantized) {
                const auto code = codes[j];
                const float f   = __half2float(gains[j]);
                // Match the BF16 table gather even when a preserved
                // table needs a second rounding for the embedding scale.
                auto pair = __floats2bfloat162_rn(float(code.x) * f, float(code.y) * f);
                if constexpr (Scaled) {
                    const auto v = __bfloat1622float2(pair);
                    pair         = __floats2bfloat162_rn(v.x * scale, v.y * scale);
                }
                values[j] = pair;
            } else {
                values[j] = static_cast<const __nv_bfloat162*>(table)[src + i];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < Passes; j++) {
        const int i = threadIdx.x + Block * j;
        if (j + 1 < Passes || i < d / 2) x[dst + i] = values[j];
    }
    __shared__ __align__(16) float scratch[kRoundedScratch<Block>];
    rounded_output<Block, Passes, FourTerms>(values, w, out, d, eps, scratch);
}

template <int Block, int Passes, bool FourTerms, bool Whole>
__global__ void scale_norm_kernel(__nv_bfloat162* x, float scale, const __nv_bfloat162* weight,
                                  float eps, __nv_bfloat162* out, int input_d) {
    const int d = Whole ? 2 * Block * Passes : input_d;
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const auto base = std::int64_t(blockIdx.x) * (d / 2);
    __nv_bfloat162 values[Passes], w[Passes];
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + Block * j;
        if (Whole || i < d / 2) {
            const auto v = __bfloat1622float2(x[base + i]);
            values[j]    = __floats2bfloat162_rn(v.x * scale, v.y * scale);
            w[j]         = weight[i];
            x[base + i]  = values[j];
        }
    }
    __shared__ __align__(16) float scratch[kRoundedScratch<Block>];
    rounded_output<Block, Passes, FourTerms, Whole>(values, w, out, d, eps, scratch);
}

template <int Block, int Passes, bool FourTerms, bool Normalize>
__global__ void vision_norm_kernel(__nv_bfloat162* x, const __nv_bfloat162* branch,
                                   const __nv_bfloat162* post, const __nv_bfloat162* next,
                                   float eps, __nv_bfloat162* out, int d) {
    const auto base = std::int64_t(blockIdx.x) * (d / 2);
    __nv_bfloat162 v[Passes], w[Passes], residual[Passes], gain[Passes];
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + Block * j;
        if (i < d / 2) {
            v[j]        = branch[base + i];
            w[j]        = post[i];
            residual[j] = x[base + i];
            if constexpr (Normalize) gain[j] = next[i];
        }
    }
    __shared__ __align__(16) float scratch[kRoundedScratch<Block>];
    const float inv = rounded_inverse<Block, Passes, FourTerms>(v, d, eps, scratch);
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + Block * j;
        if (i < d / 2) {
            const auto a = __bfloat1622float2(v[j]);
            const auto b = __bfloat1622float2(w[j]);
            const auto y =
                __bfloat1622float2(__floats2bfloat162_rn(a.x * inv * b.x, a.y * inv * b.y));
            const auto r = __bfloat1622float2(residual[j]);
            residual[j]  = __floats2bfloat162_rn(y.x + r.x, y.y + r.y);
            x[base + i]  = residual[j];
        }
    }
    if constexpr (Normalize)
        rounded_output<Block, Passes, FourTerms>(residual, gain, out, d, eps, scratch);
}

// Two virtual workers per lane, separated by the 128 physical threads. Preserve the
// original eight warp sums and combine warp i with i+4 before publishing the rest.
template <int Steps>
__device__ __forceinline__ float vision_pair_inverse(const __nv_bfloat162 (&v)[Steps], int d,
                                                     float eps, float* sums) {
    float a[2] = {};
#pragma unroll
    for (int j = 0; j < Steps; ++j) {
        if (j + 1 < Steps || threadIdx.x + 128 * j < d / 2) {
            const auto x = __bfloat1622float2(v[j]);
            a[j % 2] += x.x * x.x + x.y * x.y;
        }
    }
    const float lo = warp_reduce_sum(a[0]);
    const float hi = warp_reduce_sum(a[1]);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x / 32] = lo + hi;
    __syncthreads();
    const float total = (sums[0] + sums[2]) + (sums[1] + sums[3]);
    return rsqrtf(total / static_cast<float>(d) + eps);
}

template <int Steps, bool Normalize>
__global__ void vision_pair_kernel(__nv_bfloat162* x, const __nv_bfloat162* branch,
                                   const __nv_bfloat162* post, const __nv_bfloat162* next,
                                   float eps, __nv_bfloat162* out, int d) {
    const auto base = std::int64_t(blockIdx.x) * (d / 2);
    __shared__ float scratch[2][4];
    __nv_bfloat162 v[Steps], w[Steps], residual[Steps], gain[Steps];
#pragma unroll
    for (int j = 0; j < Steps; ++j) {
        const int i = threadIdx.x + 128 * j;
        if (j + 1 < Steps || i < d / 2) {
            v[j]        = branch[base + i];
            w[j]        = post[i];
            residual[j] = x[base + i];
            if constexpr (Normalize) gain[j] = next[i];
        }
    }
    const float inv = vision_pair_inverse(v, d, eps, scratch[0]);
#pragma unroll
    for (int j = 0; j < Steps; ++j) {
        const int i = threadIdx.x + 128 * j;
        if (j + 1 < Steps || i < d / 2) {
            const auto a = __bfloat1622float2(v[j]);
            const auto b = __bfloat1622float2(w[j]);
            const auto y = __floats2bfloat162_rn(a.x * inv * b.x, a.y * inv * b.y);
            residual[j]  = __hadd2_rn(y, residual[j]);
            x[base + i]  = residual[j];
        }
    }
    if constexpr (Normalize) {
        const float factor = vision_pair_inverse(residual, d, eps, scratch[1]);
#pragma unroll
        for (int j = 0; j < Steps; ++j) {
            const int i = threadIdx.x + 128 * j;
            if (j + 1 < Steps || i < d / 2) {
                const auto a  = __bfloat1622float2(residual[j]);
                const auto b  = __bfloat1622float2(gain[j]);
                out[base + i] = __floats2bfloat162_rn(a.x * factor * b.x, a.y * factor * b.y);
            }
        }
    }
}

} // namespace

namespace {

// One prepare call. Absent query rows (q_src == nullptr) or absent key/value rows
// (k_src == nullptr) shrink the kernel's row loop; the rest follows the public contracts.
struct PrepareCall {
    const char* op;
    const Tensor* q_src        = nullptr;
    const Tensor* k_src        = nullptr;
    const Tensor* v_src        = nullptr;
    const Tensor* q_weight     = nullptr;
    const Tensor* k_weight     = nullptr;
    Tensor* q_out              = nullptr;
    Tensor* k_out              = nullptr;
    Tensor* v_out              = nullptr;
    const Gemma4KvLayer* cache = nullptr; // K/V straight into these planes instead of k/v_out
    const Tensor* places       = nullptr; // gemma4_qkv_prepare's places
    std::int32_t head_dim      = 0;
    std::int32_t rotary_pairs  = 0;
    float eps                  = 0;
    float theta                = 0;
    bool v_norm                = true;
    bool join_previous         = false; // gemma4_qkv_prepare's join_previous
    bool turned                = false; // Q and K as gemma4_turn_row leaves them
};

void launch_prepare(const PrepareCall& c, const Tensor& positions, cudaStream_t stream) {
    const std::string op = c.op;
    const auto check     = [&](bool condition, const std::string& what) {
        require(condition, op + ": " + what);
    };
    const std::int32_t d = c.head_dim;
    check(positions.dtype == DType::I32 && positions.ne[1] == 1 && positions.ne[2] == 1 &&
              positions.ne[3] == 1 && positions.is_contiguous() && positions.data != nullptr &&
              positions.ne[0] > 0,
          "positions must be contiguous I32 [T]");
    const std::int32_t tokens = positions.ne[0];
    check(c.q_src != nullptr || c.k_src != nullptr, "nothing to prepare");
    const auto heads_of = [&](const Tensor* t, const char* name) -> std::int32_t {
        if (t == nullptr) { return 0; }
        check(t->ne[0] % d == 0 && t->ne[0] > 0, std::string(name) + " width must be whole heads");
        return t->ne[0] / d;
    };
    const std::int32_t q_heads  = heads_of(c.q_src, "q_src");
    const std::int32_t kv_heads = heads_of(c.k_src, "k_src");
    if (c.k_src != nullptr) {
        check(c.v_src != nullptr && c.v_src->ne[0] == c.k_src->ne[0], "v_src must match k_src");
    }
    check(std::isfinite(c.eps) && c.eps > 0, "eps must be positive");
    check(std::isfinite(c.theta) && c.theta > 0, "theta must be positive");
    check(c.rotary_pairs > 0 && c.rotary_pairs <= d / 2, "rotary_pairs must be in (0, D/2]");
    const auto require_out = [&](const Tensor* t, std::int32_t heads, const char* name) {
        check(t != nullptr && t->dtype == DType::BF16 && t->ne[0] == d && t->ne[1] == heads &&
                  t->ne[2] == tokens && t->ne[3] == 1 && t->is_contiguous() && t->data != nullptr &&
                  reinterpret_cast<std::uintptr_t>(t->data) % 16 == 0,
              std::string(name) + " must be contiguous BF16 [D,heads,T]");
    };
    std::vector<Tensor> inputs, outputs;
    QkvParams p{};
    p.turned = c.turned;
    if (c.q_src != nullptr) {
        p.q_stride = source_stride(*c.q_src, q_heads * d, tokens, "q_src");
        require_bf16_vector(*c.q_weight, d, c.op, "q_weight");
        require_out(c.q_out, q_heads, "q_out");
        p.q_src    = static_cast<const __nv_bfloat16*>(c.q_src->data);
        p.q_weight = static_cast<const __nv_bfloat16*>(c.q_weight->data);
        p.q_out    = static_cast<__nv_bfloat16*>(c.q_out->data);
        inputs.push_back(*c.q_src);
        outputs.push_back(c.q_out->view({d * q_heads, tokens}));
    }
    if (c.k_src != nullptr) {
        p.k_stride = source_stride(*c.k_src, kv_heads * d, tokens, "k_src");
        p.v_stride = source_stride(*c.v_src, kv_heads * d, tokens, "v_src");
        require_bf16_vector(*c.k_weight, d, c.op, "k_weight");
        p.k_src    = static_cast<const __nv_bfloat16*>(c.k_src->data);
        p.v_src    = static_cast<const __nv_bfloat16*>(c.v_src->data);
        p.k_weight = static_cast<const __nv_bfloat16*>(c.k_weight->data);
        inputs.push_back(*c.k_src);
        inputs.push_back(*c.v_src);
        if (c.cache != nullptr) {
            const Tensor& ck = c.cache->k;
            const Tensor& cv = c.cache->v;
            const detail::Gemma4KvBinding binding =
                detail::gemma4_kv_binding(*c.cache, d, kv_heads, c.op);
            for (const Tensor* plane : {&ck, &cv}) {
                check(reinterpret_cast<std::uintptr_t>(plane->data) % 16 == 0,
                      "cache planes must be 16-byte aligned");
            }
            check(tokens % binding.batch == 0, "T must split evenly over the batch rows");
            p.row_tokens = tokens / binding.batch;
            check(p.row_tokens <= binding.address.capacity, "cache capacity must hold T rows");
            p.kv_capacity = binding.address.capacity;
            p.kv          = binding.address;
            if (binding.fp8) {
                p.k_codes = static_cast<std::uint8_t*>(ck.data);
                p.v_codes = static_cast<std::uint8_t*>(cv.data);
                p.k_scale = static_cast<float*>(c.cache->k_scale.data);
                p.v_scale = static_cast<float*>(c.cache->v_scale.data);
            } else {
                p.k_out = static_cast<__nv_bfloat16*>(ck.data);
                p.v_out = static_cast<__nv_bfloat16*>(cv.data);
            }
            const std::int64_t plane_rows =
                static_cast<std::int64_t>(ck.ne[1]) * ck.ne[2] * ck.ne[3];
            check(plane_rows <= std::numeric_limits<std::int32_t>::max(),
                  "cache planes exceed int32 rows");
            outputs.push_back(ck.view({d, static_cast<std::int32_t>(plane_rows)}));
            outputs.push_back(cv.view({d, static_cast<std::int32_t>(plane_rows)}));
            if (binding.fp8) {
                const auto rows = static_cast<std::int32_t>(plane_rows);
                outputs.push_back(c.cache->k_scale.view({1, rows}));
                outputs.push_back(c.cache->v_scale.view({1, rows}));
            }
        } else {
            require_out(c.k_out, kv_heads, "k_out");
            require_out(c.v_out, kv_heads, "v_out");
            p.k_out = static_cast<__nv_bfloat16*>(c.k_out->data);
            p.v_out = static_cast<__nv_bfloat16*>(c.v_out->data);
            outputs.push_back(c.k_out->view({d * kv_heads, tokens}));
            outputs.push_back(c.v_out->view({d * kv_heads, tokens}));
        }
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        for (const auto& in : inputs) {
            check(!extents_overlap(outputs[i], in), "outputs must not overlap inputs");
        }
        for (std::size_t j = i + 1; j < outputs.size(); ++j) {
            check(!extents_overlap(outputs[i], outputs[j]), "outputs must not overlap one another");
        }
    }
    p.positions    = static_cast<const std::int32_t*>(positions.data);
    p.places       = p.positions;
    if (c.places != nullptr) {
        check(c.places->dtype == DType::I32 && c.places->ne[0] == tokens &&
                  c.places->numel() == tokens && c.places->is_contiguous() &&
                  c.places->data != nullptr,
              "places must be contiguous I32 [T]");
        p.places = static_cast<const std::int32_t*>(c.places->data);
    }
    p.eps          = c.eps;
    p.q_heads      = q_heads;
    p.kv_heads     = kv_heads;
    p.rotary_pairs = c.rotary_pairs;
    check(c.rotary_pairs >= 0 && c.rotary_pairs <= d / 2, "rotary_pairs exceeds head_dim / 2");
    {
        const double log_theta = static_cast<double>(std::log(c.theta));
        for (int i = 0; i < c.rotary_pairs; ++i) {
            p.inverse_frequency[i] = std::exp(-(2.0 * i / d) * log_theta);
        }
    }
    p.v_norm       = c.v_norm;
    const auto& device   = device_class();
    const bool dependent = c.join_previous && device.features.pdl;
    const auto address =
        reinterpret_cast<std::uintptr_t>(p.q_weight) | reinterpret_cast<std::uintptr_t>(p.k_weight);
    // Split whole blocks of Q, K and V into two four-warp CTAs. Each thread
    // builds one angle. The extra tables pay only when each CTA can start
    // on a separate SM. Avoid a preload if a gain aliases a projection.
    const auto short_grid = [&] {
        constexpr int kRows = kQkvThreads / 32;
        if (d != 256 || !q_heads || !kv_heads || q_heads % kRows || kv_heads % kRows ||
            (address & 15U) || (q_heads + 2 * kv_heads) / (kRows / 2) > device.sms / tokens)
            return false;
        if (!dependent) return true;
        for (const auto* weight : {c.q_weight, c.k_weight})
            for (const auto* input : {c.q_src, c.k_src, c.v_src})
                if (extents_overlap(*weight, *input)) return false;
        return true;
    }();
    const int threads = short_grid ? kQkvThreads / 2 : kQkvThreads;
    const int groups =
        detail::qkv_blocks_a_token(tokens, q_heads + 2 * kv_heads, threads / 32, device.sms);
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(groups));
    if (!kv_heads && !c.join_previous && (d == 256 || d == 512) && !(address & 15U) &&
        groups == 1 && q_heads >= 16 && q_heads % 8 == 0) {
        if (d == 256)
            gemma4_query_kernel<256, 8, true><<<grid, 256, 0, stream>>>(p);
        else
            gemma4_query_kernel<512, 8, true><<<grid, 256, 0, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // Only whole groups with one query per warp. Sharing a token
    // between twice as many CTAs is useful when each gets its own SM.
    if (!kv_heads && !c.join_previous && (d == 256 || d == 512) && !(address & 15U) &&
        q_heads == groups * 8) {
        const auto prepare = [&]<int D>() {
            if (q_heads / 4 <= device.sms / tokens)
                gemma4_query_kernel<D, 4><<<dim3(tokens, q_heads / 4), 128, 0, stream>>>(p);
            else
                gemma4_query_kernel<D, 8><<<grid, 256, 0, stream>>>(p);
        };
        if (d == 256)
            prepare.template operator()<256>();
        else
            prepare.template operator()<512>();
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto launch = [&](void (*kernel)(QkvParams)) {
        if (dependent) {
            CUDA_CHECK(pdl::launch_dependent({grid, dim3(threads), 0, stream}, kernel, p));
        } else {
            kernel<<<grid, threads, 0, stream>>>(p);
        }
    };
    // Only the one-byte row codec has enough work to justify the
    // separate warp loops. Keep direct BF16 stores on the mixed loop.
    const bool single = groups == 1 && p.row_tokens == tokens && p.k_scale != nullptr &&
                        !p.kv.tables && !p.kv.bindings && !p.kv.stored;
    switch (d) {
    case 128:
        launch(gemma4_qkv_prepare_kernel<128>);
        break;
    case 256:
        if (short_grid)
            launch(gemma4_qkv_prepare_kernel<256, false, true>);
        else if (single && q_heads > 0 && q_heads % 8 == 0 && kv_heads % 8 == 0)
            launch(gemma4_qkv_prepare_kernel<256, false, false, true>);
        else
            launch(gemma4_qkv_prepare_kernel<256>);
        break;
    case 512: {
        // Each lane consumes two aligned 16-byte vectors of learned gain.
        // A sliced weight can start at any BF16 address.
        if ((address & 15U) == 0)
            launch(gemma4_qkv_prepare_kernel<512, true>);
        else
            launch(gemma4_qkv_prepare_kernel<512>);
        break;
    }
    default:
        check(false, "unsupported head_dim");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

// FUSION-SITE: gemma4_qkv_prepare
void gemma4_qkv_prepare(const Tensor& q_src, const Tensor& k_src, const Tensor& v_src,
                        std::int32_t head_dim, const Tensor& q_weight, const Tensor& k_weight,
                        float eps, const Tensor& positions, float theta, std::int32_t rotary_pairs,
                        Tensor& q_out, Tensor& k_out, Tensor& v_out, cudaStream_t stream) {
    require(head_dim == 256 || head_dim == 512, "gemma4_qkv_prepare: head_dim must be 256 or 512");
    PrepareCall c{"gemma4_qkv_prepare"};
    c.q_src        = &q_src;
    c.k_src        = &k_src;
    c.v_src        = &v_src;
    c.q_weight     = &q_weight;
    c.k_weight     = &k_weight;
    c.q_out        = &q_out;
    c.k_out        = &k_out;
    c.v_out        = &v_out;
    c.head_dim     = head_dim;
    c.rotary_pairs = rotary_pairs;
    c.eps          = eps;
    c.theta        = theta;
    launch_prepare(c, positions, stream);
}

void gemma4_qkv_prepare(const Tensor& q_src, const Tensor& k_src, const Tensor& v_src,
                        std::int32_t head_dim, const Tensor& q_weight, const Tensor& k_weight,
                        float eps, const Tensor& positions, float theta, std::int32_t rotary_pairs,
                        Tensor& q_out, const Gemma4KvLayer& cache, cudaStream_t stream,
                        bool join_previous, const Tensor* places) {
    require(head_dim == 256 || head_dim == 512, "gemma4_qkv_prepare: head_dim must be 256 or 512");
    PrepareCall c{"gemma4_qkv_prepare"};
    c.join_previous = join_previous;
    c.places        = places;
    c.q_src        = &q_src;
    c.k_src        = &k_src;
    c.v_src        = &v_src;
    c.q_weight     = &q_weight;
    c.k_weight     = &k_weight;
    c.q_out        = &q_out;
    c.cache        = &cache;
    c.turned        = cache.turned;
    c.head_dim     = head_dim;
    c.rotary_pairs = rotary_pairs;
    c.eps          = eps;
    c.theta        = theta;
    launch_prepare(c, positions, stream);
}

void gemma4_q_prepare(const Tensor& q_src, std::int32_t head_dim, const Tensor& q_weight, float eps,
                      const Tensor& positions, float theta, std::int32_t rotary_pairs,
                      Tensor& q_out, cudaStream_t stream, bool turned) {
    require(head_dim == 256 || head_dim == 512, "gemma4_q_prepare: head_dim must be 256 or 512");
    PrepareCall c{"gemma4_q_prepare"};
    c.turned       = turned;
    c.q_src        = &q_src;
    c.q_weight     = &q_weight;
    c.q_out        = &q_out;
    c.head_dim     = head_dim;
    c.rotary_pairs = rotary_pairs;
    c.eps          = eps;
    c.theta        = theta;
    launch_prepare(c, positions, stream);
}

void gemma4_dflash_qkv_prepare(const Tensor* q_src, const Tensor& k_src, const Tensor& v_src,
                               const Tensor* q_weight, const Tensor& k_weight, float eps,
                               const Tensor& positions, float theta, Tensor* q_out, Tensor& k_out,
                               Tensor& v_out, cudaStream_t stream) {
    require((q_src == nullptr) == (q_weight == nullptr) && (q_src == nullptr) == (q_out == nullptr),
            "gemma4_dflash_qkv_prepare: q_src, q_weight and q_out come together");
    PrepareCall c{"gemma4_dflash_qkv_prepare"};
    c.q_src        = q_src;
    c.k_src        = &k_src;
    c.v_src        = &v_src;
    c.q_weight     = q_weight;
    c.k_weight     = &k_weight;
    c.q_out        = q_out;
    c.k_out        = &k_out;
    c.v_out        = &v_out;
    c.head_dim     = 128;
    c.rotary_pairs = 64;
    c.eps          = eps;
    c.theta        = theta;
    c.v_norm       = false;
    launch_prepare(c, positions, stream);
}

void gemma4_dflash_qkv_prepare(const Tensor* q_src, const Tensor& k_src, const Tensor& v_src,
                               const Tensor* q_weight, const Tensor& k_weight, float eps,
                               const Tensor& positions, float theta, Tensor* q_out,
                               const Gemma4KvLayer& cache, cudaStream_t stream) {
    require((q_src == nullptr) == (q_weight == nullptr) && (q_src == nullptr) == (q_out == nullptr),
            "gemma4_dflash_qkv_prepare: q_src, q_weight and q_out come together");
    PrepareCall c{"gemma4_dflash_qkv_prepare"};
    c.q_src        = q_src;
    c.k_src        = &k_src;
    c.v_src        = &v_src;
    c.q_weight     = q_weight;
    c.k_weight     = &k_weight;
    c.q_out        = q_out;
    c.cache        = &cache;
    c.head_dim     = 128;
    c.rotary_pairs = 64;
    c.eps          = eps;
    c.theta        = theta;
    c.v_norm       = false;
    launch_prepare(c, positions, stream);
}

void gelu_tanh_mul(const Tensor& gate_up, Tensor& out, cudaStream_t stream) {
    constexpr const char* op  = "gelu_tanh_mul";
    const std::int32_t width  = out.ne[0];
    const std::int32_t tokens = out.ne[1];
    require(width > 0 && width % 2 == 0, "gelu_tanh_mul: output width must be positive and even");
    require_bf16_matrix(out, width, tokens, op, "out");
    require_bf16_matrix(gate_up, 2 * width, tokens, op, "gate_up");
    require(!extents_overlap(gate_up, out), "gelu_tanh_mul: out must not overlap gate_up");
    launch_gelu_tanh_mul(gate_up.data, width,
                         static_cast<const __nv_bfloat16*>(gate_up.data) + width, width, out,
                         stream);
}

void gelu_tanh_mul(const Tensor& gate, const Tensor& up, Tensor& out, cudaStream_t stream) {
    constexpr const char* op  = "gelu_tanh_mul";
    const std::int32_t width  = out.ne[0];
    const std::int32_t tokens = out.ne[1];
    require(width > 0 && width % 2 == 0, "gelu_tanh_mul: output width must be positive and even");
    require_bf16_matrix(out, width, tokens, op, "out");
    for (const Tensor* t : {&gate, &up}) {
        require(t->dtype == DType::BF16 && t->ne[0] == width && t->ne[1] == tokens &&
                    t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == 2 && t->nb[1] % 4 == 0 &&
                    t->nb[1] >= static_cast<std::int64_t>(width) * 2 && t->data != nullptr &&
                    reinterpret_cast<std::uintptr_t>(t->data) % 4 == 0,
                "gelu_tanh_mul: gate and up must be BF16 [I,T] with 4-byte aligned columns");
        require(!extents_overlap(*t, out), "gelu_tanh_mul: out must not overlap its inputs");
    }
    // A long thin or partially occupied column benefits from streaming
    // across token boundaries. Short full tiles avoid per-lane division.
    if (width >= 512 || (width % 256 == 0 && tokens <= 64)) {
        launch_gelu_tanh_mul(gate.data, gate.nb[1] / 4, up.data, up.nb[1] / 4, out, stream);
        return;
    }
    if (tokens > 64 && width >= 64 && std::has_single_bit(unsigned(width)) &&
        gate.nb[1] == 2 * width && up.nb[1] % 8 == 0 && aligned_to(gate.data, 8) &&
        aligned_to(up.data, 8) && aligned_to(out.data, 8)) {
        const auto count = std::int64_t(width / 4) * tokens;
        const int blocks = static_cast<int>(std::min<std::int64_t>(4096, (count + 127) / 128));
        gelu_tanh_mul_slices_kernel<<<blocks, 128, 0, stream>>>(
            static_cast<const Bf16x4Pack*>(gate.data), static_cast<const Bf16x4Pack*>(up.data),
            up.nb[1] / 8, static_cast<Bf16x4Pack*>(out.data), std::countr_zero(unsigned(width / 4)),
            count);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int64_t pairs = static_cast<std::int64_t>(width) * tokens / 2;
    const int threads        = 256;
    const std::int64_t want  = (pairs + threads - 1) / threads;
    const int blocks         = static_cast<int>(want < 4096 ? want : 4096);
    if (blocks == 0) { return; }
    gelu_tanh_mul2_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate.data), gate.nb[1] / 2,
        static_cast<const __nv_bfloat16*>(up.data), up.nb[1] / 2,
        static_cast<__nv_bfloat16*>(out.data), width, pairs);
    CUDA_CHECK(cudaGetLastError());
}

void scale_bf16(Tensor& x, float scale, cudaStream_t stream) {
    const std::int64_t elements = x.numel();
    require(x.dtype == DType::BF16 && x.is_contiguous() && elements % 2 == 0 &&
                reinterpret_cast<std::uintptr_t>(x.data) % 4 == 0,
            "scale_bf16: x must be contiguous 4-byte aligned BF16 with an even element count");
    require(std::isfinite(scale), "scale_bf16: scale must be finite");
    const std::int64_t pairs = elements / 2;
    const int threads        = 256;
    const std::int64_t want  = (pairs + threads - 1) / threads;
    const int blocks         = static_cast<int>(want < 4096 ? want : 4096);
    if (blocks == 0) { return; }
    scale_bf16_kernel<<<blocks, threads, 0, stream>>>(static_cast<__nv_bfloat162*>(x.data), scale,
                                                      pairs);
    CUDA_CHECK(cudaGetLastError());
}

void detail::gemma4_ple_lookup_launch(const Tensor& ids, const Weight& table, const Tensor& weight,
                                      float eps, float projection_scale, float embedding_scale,
                                      float input_scale, Tensor& projection, cudaStream_t stream) {
    constexpr const char* op = "gemma4_ple_lookup";
    const auto width         = weight.ne[0];
    const auto rows          = projection.ne[0];
    const auto tokens        = ids.ne[0];
    require_bf16_vector(weight, width, op, "weight");
    require_bf16_matrix(projection, rows, tokens, op, "projection");
    require(!extents_overlap(projection, ids) && !extents_overlap(projection, weight),
            "gemma4_ple_lookup: projection overlaps ids or weight");
    require(std::isfinite(eps) && eps > 0 && std::isfinite(projection_scale) &&
                std::isfinite(embedding_scale) && std::isfinite(input_scale),
            "gemma4_ple_lookup: eps must be positive and the scales finite");
    auto* x = static_cast<__nv_bfloat16*>(projection.data);
    PleParams p{x,
                static_cast<const __nv_bfloat16*>(table.qdata),
                static_cast<const __nv_bfloat16*>(weight.data),
                x,
                width,
                rows / width,
                tokens,
                eps,
                projection_scale,
                embedding_scale,
                input_scale};
    PleTable lookup{static_cast<const std::int32_t*>(ids.data),
                    static_cast<const __half*>(table.scales)};
    const dim3 grid((p.slices + 1) / 2, tokens);
    const auto run = [&]<int Pairs>() {
        if (table.qtype == QType::BF16)
            ple_register_kernel<Pairs, PleLookup::Dense><<<grid, 64, 0, stream>>>(p, lookup);
        else if constexpr (Pairs >= 4)
            ple_register_kernel<Pairs, PleLookup::Q8><<<grid, 64, 0, stream>>>(p, lookup);
    };
    switch (width) {
    case 64:
        run.template operator()<1>();
        break;
    case 128:
        run.template operator()<2>();
        break;
    case 256:
        run.template operator()<4>();
        break;
    case 512:
        run.template operator()<8>();
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void gemma4_ple_inputs(const Tensor& projection, const Tensor& table_rows, const Tensor& weight,
                       float eps, float projection_scale, float embedding_scale,
                       float input_scale, Tensor& out, cudaStream_t stream) {
    constexpr const char* op  = "gemma4_ple_inputs";
    const std::int32_t width  = weight.ne[0];
    const std::int32_t rows   = out.ne[0];
    const std::int32_t tokens = out.ne[1];
    require(width > 0 && width % 2 == 0 && rows % width == 0,
            "gemma4_ple_inputs: rows must be whole slices of an even width");
    require_bf16_vector(weight, width, op, "weight");
    require_bf16_matrix(out, rows, tokens, op, "out");
    require_bf16_matrix(projection, rows, tokens, op, "projection");
    require_bf16_matrix(table_rows, rows, tokens, op, "table_rows");
    require(!extents_overlap(table_rows, out) && !extents_overlap(table_rows, projection) &&
                (out.data == projection.data || !extents_overlap(out, projection)),
            "gemma4_ple_inputs: out may alias projection only, and table_rows nothing");
    require(std::isfinite(eps) && eps > 0 && std::isfinite(projection_scale) &&
                std::isfinite(embedding_scale) && std::isfinite(input_scale),
            "gemma4_ple_inputs: eps must be positive and the scales finite");
    PleParams p{};
    p.projection       = static_cast<const __nv_bfloat16*>(projection.data);
    p.table_rows       = static_cast<const __nv_bfloat16*>(table_rows.data);
    p.weight           = static_cast<const __nv_bfloat16*>(weight.data);
    p.out              = static_cast<__nv_bfloat16*>(out.data);
    p.width            = width;
    p.slices           = rows / width;
    p.tokens           = tokens;
    p.eps              = eps;
    p.projection_scale = projection_scale;
    p.embedding_scale  = embedding_scale;
    p.input_scale      = input_scale;
    const std::int64_t warps = p.tokens * p.slices;
    const std::int64_t blocks = (warps + kPleThreads / 32 - 1) / (kPleThreads / 32);
    if (blocks == 0) { return; }
    const auto run = [&](auto kernel) {
        kernel<<<static_cast<unsigned>(blocks), kPleThreads, 0, stream>>>(p, PleTable{});
    };
    switch (width) {
    case 64:
        run(ple_register_kernel<1>);
        break;
    case 128:
        run(ple_register_kernel<2>);
        break;
    case 256:
        run(ple_register_kernel<4>);
        break;
    case 512:
        run(ple_register_kernel<8>);
        break;
    default:
        gemma4_ple_inputs_kernel<<<static_cast<unsigned>(blocks), kPleThreads, 0, stream>>>(p);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void residual_norm(Tensor& x, const ResidualBranch& branch, const Tensor& post_weight,
                          float eps, float scale, std::span<const ResidualNormOutput> outputs,
                          cudaStream_t stream, bool join_previous, const Tensor* feature,
                          void* activation) {
    constexpr const char* op  = "gemma4_residual_norm";
    const std::int32_t width  = x.ne[0];
    const std::int32_t tokens = x.ne[1];
    require(width > 0 && width <= kResidualMaxWidth,
            "gemma4_residual_norm: width must be in (0, 8192]");
    require(outputs.size() <= 3, "gemma4_residual_norm: at most three outputs");
    require_bf16_matrix(x, width, tokens, op, "x");
    require_bf16_matrix(branch.a, width, tokens, op, "a");
    require_bf16_vector(post_weight, width, op, "post_weight");
    const bool two = branch.b != nullptr;
    require((branch.a_weight != nullptr) == two && (branch.b_weight != nullptr) == two,
            "gemma4_residual_norm: a_weight, b and b_weight are given together or not at all");
    std::vector<const Tensor*> read{&branch.a};
    if (two) {
        require_bf16_matrix(*branch.b, width, tokens, op, "b");
        require_bf16_vector(*branch.a_weight, width, op, "a_weight");
        require_bf16_vector(*branch.b_weight, width, op, "b_weight");
        read.push_back(branch.b);
    }
    std::vector<const Tensor*> written{&x};
    for (const ResidualNormOutput& o : outputs) {
        require_bf16_matrix(o.out, width, tokens, op, "out");
        require_bf16_vector(o.weight, width, op, "out weight");
        written.push_back(&o.out);
    }
    for (std::size_t i = 0; i < written.size(); ++i) {
        for (const Tensor* r : read) {
            require(!extents_overlap(*written[i], *r),
                    "gemma4_residual_norm: outputs overlap inputs");
        }
        for (std::size_t j = i + 1; j < written.size(); ++j) {
            require(!extents_overlap(*written[i], *written[j]),
                    "gemma4_residual_norm: outputs overlap one another");
        }
    }
    require(std::isfinite(eps) && eps > 0 && std::isfinite(scale),
            "gemma4_residual_norm: eps must be positive and scale finite");

    if (feature) {
        require(outputs.size() == 1 && feature->dtype == DType::BF16 && feature->data &&
                    feature->ne[0] == width && feature->ne[1] == tokens && feature->ne[2] == 1 &&
                    feature->ne[3] == 1 && feature->nb[0] == 2 && feature->nb[1] >= 2LL * width &&
                    feature->nb[1] % 2 == 0 &&
                    feature->nb[1] <= std::numeric_limits<std::int64_t>::max() / tokens,
                "gemma4_residual_norm: expected one output and a BF16 feature plane");
        const auto span  = (tokens - 1) * feature->nb[1] + 2LL * width;
        const auto check = [&](const Tensor* other) {
            require(!other || !overlaps(feature->data, span, other->data, other->bytes()),
                    "gemma4_residual_norm: feature overlaps another tensor");
        };
        for (const auto* t : written) check(t);
        for (const auto* t : read) check(t);
        check(&post_weight);
        check(&outputs[0].weight);
        check(branch.a_weight);
        check(branch.b_weight);
    }

    const auto bf16 = [](const Tensor* t) {
        return t != nullptr ? static_cast<__nv_bfloat16*>(t->data) : nullptr;
    };
    const auto output = [&](std::size_t i) { return i < outputs.size() ? &outputs[i] : nullptr; };
    const auto out_weight = [&](std::size_t i) {
        return output(i) != nullptr ? bf16(&output(i)->weight) : nullptr;
    };
    const auto out = [&](std::size_t i) {
        return output(i) != nullptr ? bf16(&output(i)->out) : nullptr;
    };
    ResidualNormParams p{};
    p.x                = bf16(&x);
    p.a                = bf16(&branch.a);
    p.a_weight         = bf16(branch.a_weight);
    p.b                = bf16(branch.b);
    p.b_weight         = bf16(branch.b_weight);
    p.post_weight      = bf16(&post_weight);
    p.out_weight1      = out_weight(0);
    p.out1             = out(0);
    p.out_weight2      = out_weight(1);
    p.out2             = out(1);
    p.out_weight3      = out_weight(2);
    p.out3             = out(2);
    p.width            = width;
    p.eps              = eps;
    p.scale            = scale;
    const auto aligned = [](const void* ptr) {
        return ptr == nullptr || reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0;
    };
    const bool vector_path = width % 8 == 0 && aligned(p.x) && aligned(p.a) &&
                             aligned(p.a_weight) && aligned(p.b) && aligned(p.b_weight) &&
                             aligned(p.post_weight) && aligned(p.out_weight1) && aligned(p.out1) &&
                             aligned(p.out_weight2) && aligned(p.out2) && aligned(p.out_weight3) &&
                             aligned(p.out3);
    if (vector_path) {
        const bool dependent = join_previous && device_class().features.pdl;
        // A PDL grid fitting in one wave can overlap successive grids early.
        // On medium single-wave joins that contention costs more than the
        // smaller register set saves. Keep their previous residency.
        const bool compact = width <= 8 * kResidualThreads &&
                             (!dependent || tokens <= 8 || tokens > device_class().sms);
        const auto launch = [&](auto kernel, auto params, int threads = kResidualThreads) {
            if (dependent) {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(static_cast<unsigned>(tokens)), dim3(threads), 0, stream}, kernel,
                    params));
            } else {
                kernel<<<tokens, threads, 0, stream>>>(params);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if (activation) {
            auto* codes = static_cast<std::int8_t*>(activation);
            auto* scales =
                reinterpret_cast<half2*>(codes + ggml_mmq::vec_scales_offset(width, tokens));
            const auto joined = [&]<int Threads>() {
                launch(gemma4_residual_norm_vector_kernel<false, 1, 1, VecInputParams, Threads>,
                       VecInputParams{p, codes, scales}, Threads);
            };
            if (width <= 8 * 256) return joined.template operator()<256>();
            return joined.template operator()<384>();
        }
        // A short DFlash verification call saves the copy launch. Keep long
        // prefill writes contiguous instead of interleaving three destinations.
        if (feature && tokens <= 32 && aligned(feature->data) && feature->nb[1] % 16 == 0) {
            const auto tapped = [&]<bool Two>() {
                if (compact)
                    return gemma4_residual_norm_vector_kernel<Two, 1, 1, FeatureNormParams>;
                return gemma4_residual_norm_vector_kernel<Two, kResidualVectors, -1,
                                                          FeatureNormParams>;
            };
            auto* kernel =
                two ? tapped.template operator()<true>() : tapped.template operator()<false>();
            launch(kernel,
                   FeatureNormParams{p, static_cast<uint4*>(feature->data), feature->nb[1] / 16});
            return;
        }
        // A 256-thread block covers the shortest rows. At 384 threads an
        // update-only call has no second sum to save, and a third gain increases
        // register pressure. Keep those, two branches and taps on the old path.
        if (compact && !two && !feature && width <= 8 * 384) {
            const auto short_row = [&]<int Threads, int Count>() {
                launch(gemma4_residual_norm_vector_kernel<false, 1, Count, ResidualNormParams,
                                                          Threads>,
                       p, Threads);
            };
            if (width <= 8 * 256) {
                switch (outputs.size()) {
                case 0:
                    return short_row.template operator()<256, 0>();
                case 1:
                    return short_row.template operator()<256, 1>();
                case 2:
                    return short_row.template operator()<256, 2>();
                case 3:
                    return short_row.template operator()<256, 3>();
                }
            }
            if (outputs.size() == 1) return short_row.template operator()<384, 1>();
            if (outputs.size() == 2) return short_row.template operator()<384, 2>();
        }
        const auto variant = [&]<bool Two>() {
            if (compact) {
                switch (outputs.size()) {
                case 0:
                    return gemma4_residual_norm_vector_kernel<Two, 1, 0>;
                case 1:
                    return gemma4_residual_norm_vector_kernel<Two, 1, 1>;
                case 2:
                    return gemma4_residual_norm_vector_kernel<Two, 1, 2>;
                case 3:
                    // Three gains at full occupancy lose more to live values
                    // than they save. Keep this variant to <=3/4 active lanes.
                    if (width <= 6 * kResidualThreads)
                        return gemma4_residual_norm_vector_kernel<Two, 1, 3>;
                    break;
                }
            }
            return gemma4_residual_norm_vector_kernel<Two>;
        };
        auto* kernel =
            two ? variant.template operator()<true>() : variant.template operator()<false>();
        launch(kernel, p);
    } else {
        const std::size_t smem = static_cast<std::size_t>(width) * sizeof(float);
        if (two) {
            gemma4_residual_norm_kernel<true><<<tokens, kResidualThreads, smem, stream>>>(p);
        } else {
            gemma4_residual_norm_kernel<false><<<tokens, kResidualThreads, smem, stream>>>(p);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    if (feature) copy_bf16_rows(x, *feature, stream);
}

void gemma4_residual_norm(Tensor& x, const ResidualBranch& branch, const Tensor& post_weight,
                          float eps, float scale, std::span<const ResidualNormOutput> outputs,
                          cudaStream_t stream, bool join_previous, const Tensor* feature) {
    residual_norm(x, branch, post_weight, eps, scale, outputs, stream, join_previous, feature,
                  nullptr);
}

static bool vec_input_shape(int k, int tokens) {
    return k > 0 && k <= 8 * 384 && k % 256 == 0 && tokens > 0 &&
           tokens <= ggml_mmq::kVecMaxColumns;
}

bool detail::try_gemma4_vec_input(Tensor& x, const Tensor& branch, const Tensor& post_weight,
                                  float eps, const ResidualNormOutput& input, DeviceSpan activation,
                                  cudaStream_t stream, bool join_previous) {
    const int k = x.ne[0], t = x.ne[1];
    if (!vec_input_shape(k, t) || activation.bytes < ggml_mmq::vec_activation_bytes(k, t) ||
        !activation.data || !aligned_to(activation.data, 16))
        return false;
    for (const Tensor* tensor :
         std::array<const Tensor*, 5>{&x, &branch, &post_weight, &input.weight, &input.out}) {
        if (!aligned_to(tensor->data, 16) ||
            overlaps(activation.data, activation.bytes, tensor->data, tensor->bytes()))
            return false;
    }
    residual_norm(x, {branch}, post_weight, eps, 1.0F, std::span(&input, 1), stream, join_previous,
                  nullptr, activation.data);
    return true;
}

bool try_gemma4_residual_geglu(Tensor& x, const Tensor& branch, const Tensor& post_weight,
                               float eps, const ResidualNormOutput& input, const Weight& gate_up,
                               Tensor& product, LinearPolicy policy, WorkspaceArena& workspace,
                               cudaStream_t stream, bool join_previous) {
    namespace g = detail::generic;
    const int k = x.ne[0], t = x.ne[1];
    if (!vec_input_shape(k, t) || !allows_a8(policy) || !g::ggml_vec_format(gate_up.qtype) ||
        gate_up.k_order || gate_up.k != k || gate_up.n <= 0 || gate_up.n % 2 != 0 ||
        !linear_geglu_supports(gate_up) || !aligned_to(input.out.data, 16) || !product.data ||
        product.dtype != DType::BF16 || !product.is_contiguous() ||
        product.ne[0] != gate_up.n / 2 || product.ne[1] != t || product.ne[2] != 1 ||
        product.ne[3] != 1)
        return false;

    for (const Tensor* tensor :
         std::array<const Tensor*, 5>{&x, &branch, &post_weight, &input.weight, &input.out}) {
        if (overlaps(product.data, product.bytes(), tensor->data, tensor->bytes())) return false;
    }
    const auto capacity = std::max<std::size_t>(
        256, linear_geglu_workspace_capacity_bytes(gate_up.qtype, gate_up.n, k, policy, t, t));
    const g::Problem problem{gate_up.qtype, policy, gate_up.n / 2, k, g::Epilogue::SwiGlu};
    // Match the contiguous, aligned single-segment Call below. Do not tune a
    // projection using an activation the residual update has yet to produce.
    const g::CallLayout layout{.ldx            = k,
                               .tokens         = t,
                               .rows           = gate_up.n / 2,
                               .epilogue       = g::Epilogue::SwiGlu,
                               .workspace_free = capacity,
                               .up_offset      = gate_up.n / 2};
    const g::ScopedFollowed followed(WeightWalk::reads_ahead(stream));
    if (g::launch_answer(problem, gate_up, prefill_routes_active(), layout).executed.family !=
        g::Family::GgmlVec)
        return false;

    auto scope = workspace.scope();
    // Never consume the space passed to the selector. The dense layer has
    // no expert branch, whose input plane also bounds this short-lived buffer.
    WorkspaceArena scratch(workspace.alloc_bytes(capacity));
    const auto packed = workspace.alloc_bytes(ggml_mmq::vec_activation_bytes(k, t));
    if (!detail::try_gemma4_vec_input(x, branch, post_weight, eps, input, packed, stream,
                                      join_previous))
        return false;
    const g::PreparedActivation prepared{
        g::PreparedRepresentation::GgmlQ8_1, packed.data, input.out.data, k, k, t};
    auto call      = g::swiglu_call(input.out, gate_up, product);
    call.gelu_gate = true;
    call.prepared  = &prepared;
    // Keep the normal final selection and launch. An override which takes a
    // different route ignores the prepared plane and sees the original BF16.
    g::run(call, policy, &scratch, stream);
    return true;
}

bool detail::embedding_norm_launch(const Tensor& ids, const Weight& table, float scale,
                                   const Tensor& weight, float eps, Tensor& x, Tensor& out,
                                   cudaStream_t stream) {
    const int d = x.ne[0], t = x.ne[1];
    if (!rounded_operand(x, d, t) || !rounded_operand(weight, d) || !rounded_operand(out, d, t) ||
        !std::isfinite(scale) || !std::isfinite(eps) || eps <= 0 || extents_overlap(x, weight) ||
        extents_overlap(out, x) || extents_overlap(out, weight) || extents_overlap(ids, x) ||
        extents_overlap(ids, out))
        return false;
    rounded_dispatch(d, [&]<int Block, int MaxPasses, bool FourTerms>() {
        const auto launch = [&]<int Passes>() {
            const auto run = [&](auto kernel) {
                kernel<<<t, Block, 0, stream>>>(static_cast<const std::int32_t*>(ids.data),
                                                table.qdata,
                                                static_cast<const __half*>(table.scales), scale,
                                                static_cast<const __nv_bfloat162*>(weight.data),
                                                eps, static_cast<__nv_bfloat162*>(x.data),
                                                static_cast<__nv_bfloat162*>(out.data), d);
            };
            if (table.qtype == QType::BF16)
                run(token_norm_kernel<Block, Passes, FourTerms, false>);
            else if (scale == 1.f)
                run(token_norm_kernel<Block, Passes, FourTerms, true>);
            else
                run(token_norm_kernel<Block, Passes, FourTerms, true, true>);
        };
        if constexpr (MaxPasses == 6) {
            if (d <= 8 * Block)
                launch.template operator()<4>();
            else if (d <= 10 * Block)
                launch.template operator()<5>();
            else
                launch.template operator()<6>();
        } else
            launch.template operator()<MaxPasses>();
    });
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool try_gemma4_scale_norm(Tensor& x, float scale, const Tensor& weight, float eps, Tensor& out,
                           cudaStream_t stream) {
    const int d = x.ne[0], t = x.ne[1];
    if (!rounded_operand(x, d, t) || !rounded_operand(weight, d) || !rounded_operand(out, d, t) ||
        !std::isfinite(scale) || !std::isfinite(eps) || eps <= 0 || extents_overlap(x, weight) ||
        extents_overlap(out, x) || extents_overlap(out, weight))
        return false;
    // A scale-only pass can keep one plane hot. Reserve space in L2 for
    // both simultaneous writes and one more plane of intervening traffic.
    const auto cache = device_class().l2_bytes;
    if (cache && x.bytes() > cache / 3) return false;
    rounded_dispatch(d, [&]<int Block, int MaxPasses, bool FourTerms>() {
        const auto run = [&]<int Passes, bool Whole>() {
            scale_norm_kernel<Block, Passes, FourTerms, Whole>
                <<<t, Block, 0, stream>>>(static_cast<__nv_bfloat162*>(x.data), scale,
                                          static_cast<const __nv_bfloat162*>(weight.data), eps,
                                          static_cast<__nv_bfloat162*>(out.data), d);
        };
        // The extra specialization pays on at least three full stripes of a
        // 256-thread block. The 512-thread rows keep the general form: the model
        // widths there (3840 and 5376) end in a partial stripe.
        if constexpr (Block == 256 && MaxPasses >= 3) {
            if constexpr (MaxPasses == 6) {
                if (d == 10 * Block) return run.template operator()<5, true>();
            }
            if (d == 2 * Block * MaxPasses) return run.template operator()<MaxPasses, true>();
        }
        run.template operator()<MaxPasses, false>();
    });
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool try_gemma4_vision_norm(Tensor& x, const Tensor& branch, const Tensor& post, const Tensor* next,
                            float eps, Tensor& out, cudaStream_t stream) {
    const int d = x.ne[0], t = x.ne[1];
    if (!rounded_operand(x, d, t) || !rounded_operand(branch, d, t) || !rounded_operand(post, d) ||
        !std::isfinite(eps) || eps <= 0 || extents_overlap(x, branch) || extents_overlap(x, post))
        return false;
    if (next &&
        (!rounded_operand(*next, d) || !rounded_operand(out, d, t) || extents_overlap(x, *next) ||
         extents_overlap(out, x) || extents_overlap(out, *next) || extents_overlap(out, branch) ||
         extents_overlap(out, post)))
        return false;
    const auto launch = [&](auto kernel, int threads) {
        kernel<<<t, threads, 0, stream>>>(
            static_cast<__nv_bfloat162*>(x.data), static_cast<const __nv_bfloat162*>(branch.data),
            static_cast<const __nv_bfloat162*>(post.data),
            next ? static_cast<const __nv_bfloat162*>(next->data) : nullptr, eps,
            next ? static_cast<__nv_bfloat162*>(out.data) : nullptr, d);
    };
    // Keep at most five pairs per thread and two MiB per plane.
    // A row pitch in whole 128-byte units keeps the same transaction
    // alignment across patches. Large images keep eight warps.
    if (d <= 1280 && d % 64 == 0 && std::int64_t(d) * t <= (1 << 20) &&
        device_class().features.mma_bf16_native) {
        // Each 128-thread stripe handles 256 channels. Predicate just the last one.
        const auto paired = [&]<int Steps>() {
            launch(next ? vision_pair_kernel<Steps, true> : vision_pair_kernel<Steps, false>, 128);
        };
        if (d <= 768)
            paired.template operator()<3>();
        else if (d <= 1024)
            paired.template operator()<4>();
        else
            paired.template operator()<5>();
    } else {
        rounded_dispatch(d, [&]<int Block, int Passes, bool FourTerms>() {
            launch(next ? vision_norm_kernel<Block, Passes, FourTerms, true>
                        : vision_norm_kernel<Block, Passes, FourTerms, false>,
                   Block);
        });
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

namespace {

// The selected BF16 Store schedule splits the reduction across sixteen warps.
// A complete short partition lets each lane request all its weights together.
// Keep the original m16n8k16 mapping, K-step order and ascending warp sum.
template <int Steps, int Tiles>
__global__ void __launch_bounds__(512)
    gemma4_ple_gate_kernel(const std::uint8_t* codes, const __nv_bfloat16* x,
                           const __nv_bfloat16* up, __nv_bfloat16* out, std::int64_t up_stride,
                           int tokens, int rows) {
    namespace g          = detail::generic;
    constexpr int kWarps = 16;
    constexpr int kStep  = 4 * g::Bf16Decoder::kRun;
    constexpr int kWidth = Steps * kWarps * kStep;
    const int lane       = int(threadIdx.x) & 31;
    const int warp       = int(threadIdx.x) / 32;
    const int group      = lane / 4;
    const int quad       = lane & 3;
    const int row        = int(blockIdx.x) * 16 + group;
    const int first      = int(blockIdx.y) * 8 * Tiles;
    const g::GemmArgs a{.k = kWidth, .codes = codes};
    g::Bf16Decoder::Run runs[Steps][1][1][2];
#pragma unroll
    for (int j = 0; j < Steps; ++j) {
        const int at     = (warp + j * kWarps) * kStep + quad * g::Bf16Decoder::kRun;
        runs[j][0][0][0] = g::Bf16Decoder::load(a, row, at);
        runs[j][0][0][1] = g::Bf16Decoder::load(a, row + 8, at);
    }

    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // The layer slice may be cold and its columns far apart. Issue these
    // independent reads as soon as the producer is complete.
    const int start = first + 8 * warp;
    __nv_bfloat16 multiplier[4];
    if (warp < Tiles) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = start + 2 * quad + (i & 1);
            if (t < tokens) multiplier[i] = up[t * up_stride + row + (i >= 2 ? 8 : 0)];
        }
    }
    const __nv_bfloat16* cols[Tiles];
#pragma unroll
    for (int u = 0; u < Tiles; ++u) {
        const int col = first + 8 * u + group;
        cols[u]       = col < tokens ? x + col * kWidth : nullptr;
    }
    float acc[1][1][Tiles][4] = {};
#pragma unroll
    for (int j = 0; j < Steps; ++j) {
        g::mma_step<g::Bf16Decoder, Tiles, 2, 1, 1>(acc, runs[j], cols, (warp + j * kWarps) * kStep,
                                                    quad, kWidth);
    }
    // Give each tile one warp for the ordered sum and activation. With just
    // one tile warp zero already owns the first term, so keep it in registers.
    constexpr int kSkip = Tiles == 1 ? 1 : 0;
    __shared__ float4 partial[Tiles][kWarps - kSkip][32];
    if (warp >= kSkip) {
#pragma unroll
        for (int u = 0; u < Tiles; ++u) {
            const float* term              = acc[0][0][u];
            partial[u][warp - kSkip][lane] = make_float4(term[0], term[1], term[2], term[3]);
        }
    }
    __syncthreads();
    if (warp >= Tiles || start >= tokens) return;
    float* f = acc[0][0][0];
    if constexpr (Tiles > 1) {
        const float4 v = partial[warp][0][lane];
        f[0]           = v.x;
        f[1]           = v.y;
        f[2]           = v.z;
        f[3]           = v.w;
    }
#pragma unroll
    for (int w = 1; w < kWarps; ++w) {
        const float4 v = partial[warp][w - kSkip][lane];
        f[0] += v.x;
        f[1] += v.y;
        f[2] += v.z;
        f[3] += v.w;
    }

    // A materialized gate is rounded to BF16 before the tanh GELU.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = start + 2 * quad + (i & 1);
        if (t < tokens) {
            const float gate = __bfloat162float(__float2bfloat16_rn(f[i]));
            out[t * rows + row + (i >= 2 ? 8 : 0)] =
                __float2bfloat16_rn(gelu_tanh(gate) * __bfloat162float(multiplier[i]));
        }
    }
}

// Merge neighbouring token tiles only when the smaller tile would
// already require more than one 512-thread block per SM.
constexpr int ple_gate_tiles(int rows, int tokens, int sms, int held = 0) {
    const auto blocks = [&](int tiles) {
        return (rows / 16) * ((tokens + 8 * tiles - 1) / (8 * tiles));
    };
    int tiles = 1;
    while (tiles < 4 && blocks(tiles) > sms) tiles *= 2;
    // Keep the original calls if this grid may need to share SMs with
    // the weight-walk companion. Its replay choice follows capture.
    if (held > 0 && blocks(tiles) > sms - held) return 0;
    return tiles;
}

static_assert(ple_gate_tiles(128, 32, 32) == 1);
static_assert(ple_gate_tiles(128, 32, 32, 1) == 0);
static_assert(ple_gate_tiles(128, 32, 24, 8) == 2);
static_assert(ple_gate_tiles(128, 32, 24, 9) == 0);
static_assert(ple_gate_tiles(256, 64, 16) == 4);

} // namespace

bool try_gemma4_ple_gate(const Tensor& x, const Weight& weight, const Tensor& up, Tensor& out,
                         LinearPolicy policy, WorkspaceArena& workspace, cudaStream_t stream) {
    namespace g = detail::generic;
    const int n = weight.n, k = weight.k, t = x.ne[1];
    if (t < 1 || t > 64 || n < 16 || n > 256 || n % 16 || k < 1024 || k > 3072 || k % 512 ||
        weight.qtype != QType::BF16 || weight.layout != QuantLayout::Contiguous ||
        weight.padded_shape[1] != k || !aligned_to(weight.qdata, 16) || weight.k_order ||
        weight.payload_bytes < std::size_t(n) * k * 2 || !device_class().features.mma_tensor)
        return false;
    const auto plane = [&](const Tensor& a, int rows) {
        return a.dtype == DType::BF16 && a.ne[0] == rows && a.ne[1] == t && a.ne[2] == 1 &&
               a.ne[3] == 1 && aligned_to(a.data, 2) && a.nb[0] == 2;
    };
    if (!plane(x, k) || !x.is_contiguous() || !aligned_to(x.data, 16) || !plane(up, n) ||
        up.nb[1] < 2 * n || up.nb[1] % 4 || !aligned_to(up.data, 4) ||
        up.nb[1] > std::numeric_limits<std::int64_t>::max() / t || !plane(out, n) ||
        !out.is_contiguous() || extents_overlap(out, x) || extents_overlap(up, out))
        return false;
    const auto bytes = std::size_t(n) * k * 2;
    if (overlaps(weight.qdata, bytes, out.data, out.bytes()) ||
        overlaps(weight.qdata, bytes, x.data, x.bytes()))
        return false;

    const int tiles = ple_gate_tiles(n, t, device_class().sms, WeightWalk::sms_held(stream));
    if (!tiles) return false;

    // Ask the same question as the standalone linear call. A different warp
    // split can change rounding, even for one token.
    const auto decision = detail::linear_decision(weight, policy, t);
    if (decision.claim == detail::LinearClaim::Owned || !g::supports(weight)) return false;
    const g::ScopedFollowed followed(WeightWalk::reads_ahead(stream));
    const g::Problem problem{weight.qtype, decision.policy, n, k, g::Epilogue::Store};
    const auto call = g::store_call(x, weight, out);
    g::tune_dense(problem, call, stream);
    const auto free = workspace.capacity() - workspace.used();
    const auto at   = reinterpret_cast<std::uintptr_t>(workspace.base()) + workspace.used();
    const auto pad  = (-at) & std::uintptr_t(255);
    const g::CallLayout layout{
        .ldx = k, .tokens = t, .rows = n, .workspace_free = free >= pad ? free - pad : 0};
    const auto selected = g::launch_answer(problem, weight, prefill_routes_active(), layout);
    if (selected.executed.family != g::Family::RegisterMma) return false;
    const auto s = g::rmma_schedule_info(selected.executed.schedule);
    if (s.warps_m != 1 || s.warps_k != 16 || s.m_tiles != 1 || s.n_tiles != 1 || s.cluster != 1)
        return false;

    const auto issue = [&](auto kernel) {
        const auto* w   = static_cast<const std::uint8_t*>(weight.qdata);
        const auto* src = static_cast<const __nv_bfloat16*>(x.data);
        const auto* mul = static_cast<const __nv_bfloat16*>(up.data);
        auto* dst       = static_cast<__nv_bfloat16*>(out.data);
        const dim3 grid(n / 16, (t + 8 * tiles - 1) / (8 * tiles));
        if (pdl::supported() && t <= g::kPdlPrefetchMaxTokens) {
            CUDA_CHECK(pdl::launch_dependent({grid, dim3(512), 0, stream}, kernel, w, src, mul, dst,
                                             up.nb[1] / 2, t, n));
        } else {
            kernel<<<grid, 512, 0, stream>>>(w, src, mul, dst, up.nb[1] / 2, t, n);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    const auto launch = [&]<int Steps>() {
        if (tiles == 1)
            issue(gemma4_ple_gate_kernel<Steps, 1>);
        else if (tiles == 2)
            issue(gemma4_ple_gate_kernel<Steps, 2>);
        else
            issue(gemma4_ple_gate_kernel<Steps, 4>);
    };
    switch (k / 512) {
    case 2:
        launch.template operator()<2>();
        break;
    case 3:
        launch.template operator()<3>();
        break;
    case 4:
        launch.template operator()<4>();
        break;
    case 5:
        launch.template operator()<5>();
        break;
    case 6:
        launch.template operator()<6>();
        break;
    default:
        return false;
    }
    g::stands_for(call, decision.policy, selected, ".ple_gate", stream);
    return true;
}

} // namespace ninferno::ops
