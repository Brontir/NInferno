#include "bench.h"
#include <cuda_fp8.h>
namespace gem {
inline constexpr int kWarpSize          = 32;
inline constexpr unsigned kFullWarpMask = 0xffffffffu;

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_reduce_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize>
__device__ __forceinline__ float warp_max(float x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(mask, x, offset, Width));
    }
    return x;
}

template <int BlockSize>
__device__ __forceinline__ float block_reduce_sum(float x, float* sums) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int Warps = BlockSize / kWarpSize;

    x = warp_reduce_sum(x);
    if constexpr (Warps == 1) { return x; }

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    if (lane == 0) { sums[warp] = x; }
    __syncthreads();

    x = threadIdx.x < Warps ? sums[lane] : 0.0f;
    if (warp == 0) { x = warp_reduce_sum<Warps>(x); }
    return x;
}

__device__ __forceinline__ float warp_max_magnitude(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __uint_as_float(__reduce_max_sync(kFullWarpMask, __float_as_uint(fmaxf(x, 0.0f))));
#else
    return warp_max(x);
#endif
}
__device__ __forceinline__ void rope_angle_sincos(double angle, float* sine, float* cosine) {
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const float reduced        = static_cast<float>(angle - nearbyint(angle * kInvTwoPi) * kTwoPi);
    sincosf(reduced, sine, cosine);
}

namespace pdl {
__device__ __forceinline__ void wait_for_dependencies() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}
}

namespace detail {
inline constexpr int kGemma4PageTokensLog2 = 6; // kPagedKVPageSize = 64

struct Gemma4KvAddress {
    std::int32_t capacity        = 0; // rows of one head plane (a page pool: 64 * pages)
    std::int64_t image_elements  = 0; // slot storage: elements of one image, D * capacity * Hkv
    const std::int32_t* tables   = nullptr; // paged: I32 [pages_per_row, table rows]
    std::int32_t pages_per_row   = 0;
    const std::int32_t* bindings = nullptr; // per batch row: its table row or image; null: 0
    const std::int32_t* stored   = nullptr; // per batch row: tokens that write; null: all
};

#ifdef __CUDACC__
// The table row or image of batch row b.
__device__ __forceinline__ int gemma4_kv_binding(const Gemma4KvAddress& a, int b) {
    return a.bindings != nullptr ? a.bindings[b] : 0;
}

// Whether token j of batch row b writes its keys and values (Gemma4KvLayer::stored).
__device__ __forceinline__ bool gemma4_kv_stores(const Gemma4KvAddress& a, int b, int j) {
    return a.stored == nullptr || j < a.stored[b];
}

// Element offset of a binding's planes from the start of the layer's k (or v) tensor.
__device__ __forceinline__ std::int64_t gemma4_kv_plane_offset(const Gemma4KvAddress& a,
                                                               int binding) {
    return a.tables != nullptr ? 0 : static_cast<std::int64_t>(binding) * a.image_elements;
}

// The table row of a paged binding, or null for slot storage.
__device__ __forceinline__ const std::int32_t* gemma4_kv_table(const Gemma4KvAddress& a,
                                                               int binding) {
    return a.tables != nullptr ? a.tables + static_cast<std::int64_t>(binding) * a.pages_per_row
                               : nullptr;
}

// Pool row of absolute position p through one table row.
__device__ __forceinline__ int gemma4_kv_page_slot(const std::int32_t* table, int p) {
    return (table[p >> kGemma4PageTokensLog2] << kGemma4PageTokensLog2) +
           (p & ((1 << kGemma4PageTokensLog2) - 1));
}

// A row's scale sits at (element offset of the row) / D in the scale plane: the scale planes
// are the code planes without their D axis.

// Row of absolute position p inside one head plane of the binding.
__device__ __forceinline__ int gemma4_kv_slot(const Gemma4KvAddress& a, int binding, int p) {
    const std::int32_t* table = gemma4_kv_table(a, binding);
    return table != nullptr ? gemma4_kv_page_slot(table, p) : p % a.capacity;
}
#endif

inline constexpr int kQkvBlocksAnSm = 3;

// The blocks that share a token's rows (queries, keys and values, a head each): up to a warp a row,
// as long as every SM holds the blocks it gets at once. A warp works through its rows one after the
// other, so fewer blocks take longer; more wait for an SM, and each builds the angle table again.
// Against the best count a call of 30 to 64 tokens loses 1.6 % on the mean, with one block a token
// 38 % (eight boards, RTX 3060 to RTX 5090; the shapes of Gemma 4 and heads of 64 and 128).
[[nodiscard]] constexpr int qkv_blocks_a_token(int tokens, int rows, int warps, int sms) noexcept {
    const int most = (rows + warps - 1) / warps;
    const int held = kQkvBlocksAnSm * sms / tokens;
    return held < 1 ? 1 : held < most ? held : most;
}

// Gemma 4 12B's 24 rows and 31B's 64 in a verify of 36 tokens on an RTX 5070 Ti; a prefill chunk.
static_assert(qkv_blocks_a_token(36, 24, 8, 70) == 3);
static_assert(qkv_blocks_a_token(36, 64, 8, 70) == 5);
static_assert(qkv_blocks_a_token(512, 64, 8, 170) == 1);


#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=750 && __CUDA_ARCH__<890
constexpr bool kGemma4RowInt8=true;
#else
constexpr bool kGemma4RowInt8=false;
#endif
constexpr float kGemma4RowMax=kGemma4RowInt8?127.f:448.f;
// The row scale and its reciprocal from the row's absolute maximum. A row of zeros takes the scale
// of a largest value 1: its codes are zeros whatever it is, and the logarithm of a scale is finite
// (prompt.cuh).
__device__ __forceinline__ void gemma4_fp8_row_scale(float absmax, float& scale, float& inverse) {
    scale   = (absmax > 0.0f ? absmax : 1.0f) / kGemma4RowMax;
    inverse = 1.0f / scale;
}

// One int8 code of x / scale (x * inverse), rounded to nearest and held to +-127.
__device__ __forceinline__ unsigned gemma4_int8_code(float x, float inverse) {
    const int q = max(-127, min(127, __float2int_rn(x * inverse)));
    return static_cast<unsigned>(q) & 0xffu;
}

// Two codes (the build's codec) of a and b, in the low 16 bits.
__device__ __forceinline__ unsigned gemma4_fp8x2(float a, float b, float inverse) {
    if constexpr (kGemma4RowInt8) {
        return gemma4_int8_code(a, inverse) | (gemma4_int8_code(b, inverse) << 8);
    } else {
        return __nv_cvt_float2_to_fp8x2(make_float2(a * inverse, b * inverse), __NV_SATFINITE,
                                        __NV_E4M3);
    }
}

// E contiguous values of a row held by one lane (E = D / 32) as E codes at dst.
template <int E>
__device__ __forceinline__ void gemma4_fp8_store(std::uint8_t* dst, const float (&x)[E],
                                                 float inverse) {
    static_assert(E == 2 || E == 4 || E == 8 || E == 16);
    unsigned w[(E + 3) / 4];
#pragma unroll
    for (int i = 0; i < (E + 3) / 4; ++i) { w[i] = 0; }
#pragma unroll
    for (int j = 0; j < E; j += 2) {
        w[j / 4] |= gemma4_fp8x2(x[j], x[j + 1], inverse) << (8 * (j % 4));
    }
    if constexpr (E == 16) {
        *reinterpret_cast<uint4*>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
    } else if constexpr (E == 8) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(w[0], w[1]);
    } else if constexpr (E == 4) {
        *reinterpret_cast<unsigned*>(dst) = w[0];
    } else {
        *reinterpret_cast<unsigned short*>(dst) = static_cast<unsigned short>(w[0]);
    }
}

// One head row held by a full warp (E contiguous values a lane) in the Walsh-Hadamard basis, over
// sqrt(D): the transform is orthogonal, so every q . k stays as it is. Q's and K's rows hold a few
// values of 5 to 19 times their root mean square (Gemma 4 12B), and one scale a row rounds all the
// others by those; in this basis the largest is some 3 times it, and int8 codes are 2 to 3 times
// closer to the row (DECISIONS 144).
template <int E>
__device__ __forceinline__ void gemma4_turn_row(float (&x)[E], int lane) {
#pragma unroll
    for (int h = 1; h < E; h *= 2) {
#pragma unroll
        for (int j = 0; j < E; ++j) {
            if ((j & h) == 0) {
                const float a = x[j], b = x[j + h];
                x[j]     = a + b;
                x[j + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        const float sign = (lane & h) != 0 ? -1.0f : 1.0f;
#pragma unroll
        for (int j = 0; j < E; ++j) {
            x[j] = __fmaf_rn(x[j], sign, __shfl_xor_sync(0xffffffffu, x[j], h));
        }
    }
    constexpr float kNorm = E == 16  ? 0.044194173824159216f // 1 / sqrt(512)
                            : E == 8 ? 0.0625f               // 1 / sqrt(256)
                            : E == 4 ? 0.08838834764831843f  // 1 / sqrt(128)
                                     : 0.125f;               // 1 / sqrt(64)
#pragma unroll
    for (int j = 0; j < E; ++j) { x[j] = __fmul_rn(x[j], kNorm); }
}

// Quantize one row held by a full warp (E values per lane) into codes at row_codes and its scale
// at *row_scale (written by lane 0).
template <int E>
__device__ __forceinline__ void gemma4_fp8_store_row(std::uint8_t* row_codes, float* row_scale,
                                                     const float (&x)[E], int lane) {
    float absmax = 0.0f;
#pragma unroll
    for (int j = 0; j < E; ++j) { absmax = fmaxf(absmax, fabsf(x[j])); }
    absmax = warp_max(absmax);
    float scale, inverse;
    gemma4_fp8_row_scale(absmax, scale, inverse);
    gemma4_fp8_store<E>(row_codes + lane * E, x, inverse);
    if (lane == 0) { *row_scale = scale; }
}

// Quantize one row held by a full warp (E values per lane) into codes at row_codes and its scale
// at *row_scale (written by lane 0).
template <int E>
__device__ __forceinline__ void fast_store(std::uint8_t* row_codes, float* row_scale,
                                                     const float (&x)[E], int lane) {
    float absmax = 0.0f;
#pragma unroll
    for (int j = 0; j < E; ++j) { absmax = fmaxf(absmax, fabsf(x[j])); }
    absmax = warp_max_magnitude(absmax);
    float scale, inverse;
    gemma4_fp8_row_scale(absmax, scale, inverse);
    gemma4_fp8_store<E>(row_codes + lane * E, x, inverse);
    if (lane == 0) { *row_scale = scale; }
}

}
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

template <int D, bool Packed = false, bool Short = false>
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
    // gridDim.y blocks share one token's rows; each rebuilds the small angle table.
    constexpr int kWarps = kThreads / 32;
    for (int r = blockIdx.y * kWarps + warp; r < rows; r += gridDim.y * kWarps) {
        const __nv_bfloat16* src;
        const __nv_bfloat16* weight;
        __nv_bfloat16* out = nullptr;
        std::uint8_t* codes = nullptr; // FP8 cache: the row's codes and scale
        float* scale        = nullptr;
        bool rotate = true;
        bool store  = true;
        if (r < p.q_heads) {
            src    = p.q_src + t * p.q_stride + static_cast<std::int64_t>(r) * D;
            weight = p.q_weight;
            out    = p.q_out + (static_cast<std::int64_t>(t) * p.q_heads + r) * D;
        } else {
            const bool key = r < p.q_heads + p.kv_heads;
            const int g    = key ? r - p.q_heads : r - p.q_heads - p.kv_heads;
            src            = (key ? p.k_src + t * p.k_stride : p.v_src + t * p.v_stride) +
                  static_cast<std::int64_t>(g) * D;
            weight = key ? p.k_weight : nullptr;
            rotate = key;
            if (p.kv_capacity > 0) {
                const int batch_row = t / p.row_tokens;
                store = detail::gemma4_kv_stores(p.kv, batch_row, t - batch_row * p.row_tokens);
                const int binding = detail::gemma4_kv_binding(p.kv, batch_row);
                const int slot    = detail::gemma4_kv_slot(p.kv, binding, p.positions[t]);
                const std::int64_t row = detail::gemma4_kv_plane_offset(p.kv, binding) / D +
                                         static_cast<std::int64_t>(g) * p.kv_capacity + slot;
                if (p.k_scale != nullptr) {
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
            float gain[E];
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
        if constexpr (Short) break;
    }
}

template <int D, bool Packed = false, bool Short = false>
__global__ void __launch_bounds__(Short ? D / 2 : kQkvThreads)
    scale_kernel(QkvParams p) {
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
    // gridDim.y blocks share one token's rows; each rebuilds the small angle table.
    constexpr int kWarps = kThreads / 32;
    for (int r = blockIdx.y * kWarps + warp; r < rows; r += gridDim.y * kWarps) {
        const __nv_bfloat16* src;
        const __nv_bfloat16* weight;
        __nv_bfloat16* out = nullptr;
        std::uint8_t* codes = nullptr; // FP8 cache: the row's codes and scale
        float* scale        = nullptr;
        bool rotate = true;
        bool store  = true;
        if (r < p.q_heads) {
            src    = p.q_src + t * p.q_stride + static_cast<std::int64_t>(r) * D;
            weight = p.q_weight;
            out    = p.q_out + (static_cast<std::int64_t>(t) * p.q_heads + r) * D;
        } else {
            const bool key = r < p.q_heads + p.kv_heads;
            const int g    = key ? r - p.q_heads : r - p.q_heads - p.kv_heads;
            src            = (key ? p.k_src + t * p.k_stride : p.v_src + t * p.v_stride) +
                  static_cast<std::int64_t>(g) * D;
            weight = key ? p.k_weight : nullptr;
            rotate = key;
            if (p.kv_capacity > 0) {
                const int batch_row = t / p.row_tokens;
                store = detail::gemma4_kv_stores(p.kv, batch_row, t - batch_row * p.row_tokens);
                const int binding = detail::gemma4_kv_binding(p.kv, batch_row);
                const int slot    = detail::gemma4_kv_slot(p.kv, binding, p.positions[t]);
                const std::int64_t row = detail::gemma4_kv_plane_offset(p.kv, binding) / D +
                                         static_cast<std::int64_t>(g) * p.kv_capacity + slot;
                if (p.k_scale != nullptr) {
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
            float gain[E];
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
            detail::fast_store<E>(codes, scale, x, lane);
        } else if (store) {
            store_features<E>(out + lane * E, x);
        }
        if constexpr (Short) break;
    }
}

template <int D, bool Packed = false, bool Short = false, bool Single = false>
__global__ void __launch_bounds__(Short ? D / 2 : kQkvThreads)
    address_kernel(QkvParams p) {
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
    // One sequence, one CTA per token. All its K and V heads use the
    // same metadata. Resolve it once, after the projection wait.
    bool write_slot         = false;
    std::int64_t first_slot = 0;
    if constexpr (Single) {
        write_slot        = detail::gemma4_kv_stores(p.kv, 0, t);
        const int binding = detail::gemma4_kv_binding(p.kv, 0);
        first_slot        = detail::gemma4_kv_plane_offset(p.kv, binding) / D +
                     detail::gemma4_kv_slot(p.kv, binding, p.positions[t]);
    }

    // gridDim.y blocks share one token's rows; each rebuilds the small angle table.
    constexpr int kWarps = kThreads / 32;
    for (int r = blockIdx.y * kWarps + warp; r < rows; r += gridDim.y * kWarps) {
        const __nv_bfloat16* src;
        const __nv_bfloat16* weight;
        __nv_bfloat16* out = nullptr;
        std::uint8_t* codes = nullptr; // FP8 cache: the row's codes and scale
        float* scale        = nullptr;
        bool rotate = true;
        bool store  = true;
        if (r < p.q_heads) {
            src    = p.q_src + t * p.q_stride + static_cast<std::int64_t>(r) * D;
            weight = p.q_weight;
            out    = p.q_out + (static_cast<std::int64_t>(t) * p.q_heads + r) * D;
        } else {
            const bool key = r < p.q_heads + p.kv_heads;
            const int g    = key ? r - p.q_heads : r - p.q_heads - p.kv_heads;
            src            = (key ? p.k_src + t * p.k_stride : p.v_src + t * p.v_stride) +
                  static_cast<std::int64_t>(g) * D;
            weight = key ? p.k_weight : nullptr;
            rotate = key;
            if (Single || p.kv_capacity > 0) {
                std::int64_t row;
                if constexpr (Single) {
                    store = write_slot;
                    row   = first_slot + static_cast<std::int64_t>(g) * p.kv_capacity;
                } else {
                    const int batch_row = t / p.row_tokens;
                    store = detail::gemma4_kv_stores(p.kv, batch_row, t - batch_row * p.row_tokens);
                    const int binding = detail::gemma4_kv_binding(p.kv, batch_row);
                    const int slot    = detail::gemma4_kv_slot(p.kv, binding, p.positions[t]);
                    row               = detail::gemma4_kv_plane_offset(p.kv, binding) / D +
                          static_cast<std::int64_t>(g) * p.kv_capacity + slot;
                }
                if (p.k_scale != nullptr) {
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
            float gain[E];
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
        if constexpr (Short) break;
    }
}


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

template <int D, bool Packed = false, bool Short = false, bool Single = false>
__global__ void __launch_bounds__(Short ? D / 2 : kQkvThreads)
    roles_kernel(QkvParams p) {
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
    // One sequence, one CTA per token. All its K and V heads use the
    // same metadata. Resolve it once, after the projection wait.
    bool write_slot         = false;
    std::int64_t first_slot = 0;
    if constexpr (Single) {
        write_slot        = detail::gemma4_kv_stores(p.kv, 0, t);
        const int binding = detail::gemma4_kv_binding(p.kv, 0);
        first_slot        = detail::gemma4_kv_plane_offset(p.kv, binding) / D +
                     detail::gemma4_kv_slot(p.kv, binding, p.positions[t]);
    }

    // gridDim.y blocks share one token's rows; each rebuilds the small angle table.
    constexpr int kWarps = kThreads / 32;
    const auto prepare   = [&]<int Role>(int r) {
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
                    store = write_slot;
                    row   = first_slot + static_cast<std::int64_t>(g) * p.kv_capacity;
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

template<int D>
void trial(int W,int Q,int H,int batch,bool paged,bool coded,bool turned) {
    const int T=W*batch, P=(W+64+63)/64, cap=(paged?batch:1)*P*64, nr=batch*P*64*H;
    Buf<B> q(T*Q*D),k(T*H*D),v(T*H*D),wq(D),wk(D),oq(q.n), ok(coded?1:nr*D),ov(ok.n);
    Buf<int> pos(T),table(batch*P),bindings(batch),valid(batch);
    Buf<std::uint8_t> ck(coded?nr*D:1),cv(ck.n);
    Buf<float> sk(coded?nr:1),sv(sk.n);
    auto x=vals<B>(q.n),y=vals<B>(k.n),z=vals<B>(v.n);
    Buf<int> angles(T);
    std::vector<int> pages(table.n),bind(batch),placed(T),live(batch),rot(T);
    for(int t=1;t<T;t++)rot[t]=93000+t;
    angles.up(rot);
    for(int i=0;i<batch*P;i++)pages[i]=batch*P-1-i;
    for(int i=0;i<batch;i++){
        bind[i]=batch-1-i;
        live[i]=i?W/2:W-3;
        for(int j=0;j<W;j++)placed[i*W+j]=j+59;
    }
    for(int i=0;i<Q*D;i++)x[i]=B(i%D==0?1.f:0.f);
    for(int i=0;i<H*D;i++){y[i]=B(i%D==0?1.f:0.f);z[i]=B(i%D==i/D?1.f:0.f);}
    if(W>1)for(int i=H*D;i<2*H*D;i++)y[i]=z[i]=B(0.f);
    q.up(x);k.up(y);v.up(z);
    auto g1=vals<B>(D,1.5f),g2=vals<B>(D,1.5f);
    g1[0]=g2[0]=B(1.f);wq.up(g1);wk.up(g2);
    pos.up(placed);table.up(pages);bindings.up(bind);valid.up(live);
    QkvParams p{};
    p.q_src=q.p;p.k_src=k.p;p.v_src=D==512?k.p:v.p;p.q_weight=wq.p;p.k_weight=wk.p;
    p.q_stride=Q*D;p.k_stride=p.v_stride=H*D;p.positions=pos.p;p.places=angles.p;
    p.q_out=oq.p;p.eps=1.e-6f;p.q_heads=Q;p.kv_heads=H;p.rotary_pairs=D==256?128:64;p.v_norm=true;
    p.kv_capacity=cap;p.kv={cap,int64_t(cap)*H*D,paged?table.p:nullptr,paged?P:0,batch>1?bindings.p:nullptr,valid.p};
    p.row_tokens=W;
    for(int i=0;i<p.rotary_pairs;i++)p.inverse_frequency[i]=std::exp(-2.*i/D*std::log(D==256?10000.:1000000.));
    if(coded){
        p.k_codes=ck.p;p.v_codes=cv.p;p.k_scale=sk.p;p.v_scale=sv.p;p.turned=turned;
    }else{p.k_out=ok.p;p.v_out=ov.p;}
    const int rows=Q+2*H;
    const bool small=(D==256 && Q%8==0 && H%8==0 && rows/4<=sms/T);
    const int threads=small?128:256,groups=detail::qkv_blocks_a_token(T,rows,threads/32,sms);
    const bool single=!small && groups==1 && batch==1;
    dim3 grid(T,groups);
    auto choose=[&](int a){
        using Fn=void(*)(QkvParams);
        Fn before=small?gemma4_qkv_prepare_kernel<256,false,true>:gemma4_qkv_prepare_kernel<D,D==512>;
        Fn scale=small?scale_kernel<256,false,true>:scale_kernel<D,D==512>;
        Fn address=single?address_kernel<D,D==512,false,true>:before;
        if(a==24 && D==256){
            if (single && coded && H%8==0)return Fn(roles_kernel<256,false,false,true>);
            if(small)return Fn(roles_kernel<256,false,true>);
            return Fn(roles_kernel<256>);
        }
        return a==0?before:a==19?scale:address;
    };
    auto reset=[&](){oq.reset();ok.reset();ov.reset();ck.reset();cv.reset();sk.reset();sv.reset();};
    auto call=[&](int a){auto fn=choose(a);fn<<<grid,threads,0,s>>>(p);};
    call(0);CK(cudaGetLastError());CK(cudaStreamSynchronize(s));
    auto gq=oq.get(),gk=ok.get(),gv=ov.get();auto c1=ck.get(),c2=cv.get();auto gs=sk.get(),gt=sv.get();
    const float ref=1.f/std::sqrt(1.f/D+p.eps);
    const float ky=p.turned?ref/std::sqrt(float(D)):ref;
    int slot=59+(paged?pages[bind[0]*P]*64:bind[0]*cap*H);
    float high=turned?127.f:448.f;
    for(int i=0;i<Q*D;i++){
        float want=(p.turned||i%D==0)?ky:0.f;
        VALID(std::abs(float(gq[i])-want)<=.004f*want);
    }
    for(int i=0;i<H;i++){
        int r=slot+i*cap;
        if(coded){
            VALID(std::abs(gs[r]-ky/high)<1e-6f);
            VALID(std::abs(gt[r]-ref/high)<1e-6f);
            if(W>1) {
                VALID(std::abs(gs[r+1]-1.f/high)<1e-7f);
                VALID(std::abs(gt[r+1]-1.f/high)<1e-7f);
            }
        }
        for(int j=0;j<D;j++){
            bool key=p.turned||j==0,value=(D==512?0:i)==j;
            int a=r*D+j;
            if(coded){
                VALID((c1[a]&127)==(key?(turned?127:126):0));
                VALID((c2[a]&127)==(value?(turned?127:126):0));
            }else{
                VALID(std::abs(float(gk[a])-(key?ky:0.f))<=.004f*ky);
                VALID(std::abs(float(gv[a])-(value?ref:0.f))<=.004f*ref);
            }
        }
    }
    for(int a:{24}){
        if(a==24 && D!=256)continue;
        if(!coded && a==19)continue;
        reset();
        auto launch=[&](bool cand){call(cand?a:0);};
        launch(true);CK(cudaGetLastError());CK(cudaStreamSynchronize(s));
        compare(gq,oq.get());compare(gk,ok.get());compare(gv,ov.get());
        compare(c1,ck.get());compare(c2,cv.get());compare(gs,sk.get());compare(gt,sv.get());
        bench(a==24?"ac24f":"ac20",W,batch,H,D,(paged?1:0)+(coded?2:0)+(single&&coded&&H%8==0?4:0),W>=192?9:32,launch);
    }
}
void run(){
    cudaDeviceProp d;CK(cudaGetDeviceProperties(&d,0));
    bool turn=10*d.major+d.minor>=75 && 10*d.major+d.minor<89;
    for(int W:{16,60,76,121,147,167,182,193,220,256,309,323,376,453,513,651,718,869}){
       for(bool paged:{false,true})for(bool coded:{false,true}){
            trial<256>(W,16,4,1,paged,coded,turn);
            trial<256>(W,16,8,1,paged,coded,turn);
            trial<256>(W,32,16,1,paged,coded,turn);
            
            
            
       }

    }
}
}
#include <math_constants.h>
namespace fold {
inline constexpr int kWarpSize          = 32;
inline constexpr unsigned kFullWarpMask = 0xffffffffu;

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_reduce_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize>
__device__ __forceinline__ float warp_max(float x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(mask, x, offset, Width));
    }
    return x;
}

template <int BlockSize>
__device__ __forceinline__ float block_reduce_sum(float x, float* sums) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int Warps = BlockSize / kWarpSize;

    x = warp_reduce_sum(x);
    if constexpr (Warps == 1) { return x; }

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    if (lane == 0) { sums[warp] = x; }
    __syncthreads();

    x = threadIdx.x < Warps ? sums[lane] : 0.0f;
    if (warp == 0) { x = warp_reduce_sum<Warps>(x); }
    return x;
}

template <class T>
__host__ __device__ constexpr T div_up(T x, T d) {
    static_assert(std::is_integral_v<T>, "div_up requires an integral type");
    return x / d + static_cast<T>(x % d != 0);
}

template <class T>
__host__ __device__ constexpr T round_up(T x, T multiple) {
    static_assert(std::is_integral_v<T>, "round_up requires an integral type");
    return div_up(x, multiple) * multiple;
}

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }


// One query row's own aligned splits (CausalKvPartition::aligned_row): split j owns the keys
// [j << shift, (j + 1) << shift) and the row runs `splits` of them (0: the row stores none).
struct CausalAlignedRow {
    int shift  = 6;
    int splits = 0;

    // A key tile starting at k0 (past the CTA's first) closes one of the row's splits when the
    // row splits finer than the CTA (2^tile_shift keys) and k0 is on the row's split boundary.
    __host__ __device__ bool closes(int k0, int tile_shift) const {
        return shift < tile_shift && (k0 & ((1 << shift) - 1)) == 0;
    }
    // The row's split holding `key`.
    __host__ __device__ int split_of(int key) const { return key >> shift; }
    __host__ __device__ bool stores(int split) const { return split < splits; }
};

// Capture reserves partials for the largest live row. Producer and merge use
// the same live count; a wider capture never changes a row's work partition.
struct CausalKvPartition {
    static constexpr int kMaxSplits = 256;
    // Aligned splits: a token seeing v keys splits them every 2^aligned_key_shift(v) keys from
    // position 0, at most kAlignedSplits of them, each a power of two of at least 512 keys. The
    // partition follows the token's own position only (never the KV row a session sized from free
    // memory, the call that carries it, nor the card): up to 32768 keys a split holds 512 keys,
    // up to 65536 1024, ..., 256K 4096, 1M 16384.
    static constexpr int kAlignedSplits = 64;
    // 512 keys: a split's fixed traffic, its query tile in (BF16), its FP32 partial out and the
    // merge reading it back (32 rows x 256 dims x 10 bytes = 80 KiB for the grouped CTA), is at
    // most a sixth of the BF16 keys and values it streams (512 x 256 x 4 bytes = 512 KiB). The
    // 64-key minimum this replaced cost the fixed work 1.25x the streamed bytes and launched up to
    // 8x the CTAs and partials of a prefill chunk below 32K keys (A100 exact prefill -6 % against
    // the row-aligned splits of a 32K session, which split every 512 keys there). A decode
    // splits as a prefill does: from 32K keys on it runs the 32..64 splits it had before.
    static constexpr int kAlignedMinKeyShift = 9;
    // The most keys an aligned split is sized for: no call sees more
    // (kCausalAttentionMaximumVisibleKeys: 1M keys under YaRN), so more keys split as these do,
    // every 16384 keys.
    static constexpr int kAlignedMaxVisibleKeys = 1 << 20;
    int capacity                                = 1;
    int target                                  = 1;
    // log2 of the minimum KV keys per split: 64 keys on every geometry and width (the wave target
    // already bounds the split count, and a larger minimum starves short windows). An aligned
    // partition takes its shift from the visible keys instead (aligned_key_shift).
    int key_shift = 6;
    // Aligned (the invariant route profile, prefill_routes.h): split s of a token seeing v keys
    // owns the keys [s << aligned_key_shift(v), (s + 1) << aligned_key_shift(v)), so a token's
    // partial sums and their merge do not depend on the window, width, batch or KV row of the call
    // that carries it. Otherwise the window's key tiles are spread evenly over the active splits.
    // The kernels take the mode as a template argument (Aligned): the aligned_* members serve the
    // aligned instances, active and first_tile the others.
    bool aligned = false;

    // The splits of a window of `visible` keys (not aligned).
    __host__ __device__ int active(int visible) const {
        const int count = (visible + (1 << key_shift) - 1) >> key_shift;
        return count < target ? count : target;
    }

    // The first of `tiles` key tiles of `tile_keys` keys that split `split` of `splits` owns (not
    // aligned: every launch of an aligned partition takes an Aligned instance, which uses
    // aligned_first_tile, and the other instances refuse it on the host); split + 1 gives the end
    // of its range.
    __host__ __device__ int first_tile(int split, int tiles, int splits, int) const {
        return split * tiles / splits;
    }

    // log2 of the keys an aligned split owns for `visible` keys: 9..14, 9 up to 32768 keys, then
    // one more each time the keys double.
    __host__ __device__ static constexpr int aligned_key_shift(int visible) {
        const int keys = visible < kAlignedMaxVisibleKeys ? visible : kAlignedMaxVisibleKeys;
        int shift      = kAlignedMinKeyShift;
        while ((kAlignedSplits << shift) < keys) ++shift;
        return shift;
    }

    // The aligned splits a token seeing `visible` keys runs (at most kAlignedSplits).
    __host__ __device__ static constexpr int aligned_active(int visible) {
        const int shift = aligned_key_shift(visible);
        return (visible + (1 << shift) - 1) >> shift;
    }

    // The first of `tiles` key tiles of `tile_keys` keys that aligned split `split` owns over a
    // window of `window` keys; split + 1 gives the end of its range.
    __host__ __device__ static int aligned_first_tile(int split, int tiles, int tile_keys,
                                                      int window) {
        const int tile = (split << aligned_key_shift(window)) / tile_keys;
        return tile < tiles ? tile : tiles;
    }

    // The aligned splits of the query row at `position` (negative: a row that stores none).
    __host__ __device__ static CausalAlignedRow aligned_row(int position) {
        if (position < 0) return {kAlignedMinKeyShift, 0};
        return {aligned_key_shift(position + 1), aligned_active(position + 1)};
    }

    // The splits a window of `visible` keys runs, in either mode (the host's checks).
    __host__ __device__ int splits(int visible) const {
        return aligned ? aligned_active(visible) : active(visible);
    }

    // The most aligned splits a token seeing up to max_visible_keys keys runs: 64 at 32768 keys
    // and past them (every v > 32768 runs at most 64), fewer below.
    static constexpr int aligned_capacity(int max_visible_keys) {
        const int keys  = (1 << kAlignedMinKeyShift) - 1;
        const int count = (max_visible_keys + keys) >> kAlignedMinKeyShift;
        return count < kAlignedSplits ? count : kAlignedSplits;
    }

    // The launch capacity a partition needs for calls seeing up to max_visible_keys keys.
    int capacity_for(int max_visible_keys) const {
        return aligned ? aligned_capacity(max_visible_keys) : active(max_visible_keys);
    }

    static CausalKvPartition aligned_to_positions(int max_visible_keys) {
        CausalKvPartition partition{1, kMaxSplits, kAlignedMinKeyShift, true};
        partition.capacity = aligned_capacity(max_visible_keys);
        return partition;
    }
};

inline constexpr int causal_partition_target(std::int64_t cta_budget, int independent_tiles) {
    return static_cast<int>(
        std::clamp<std::int64_t>(cta_budget / independent_tiles, 1, CausalKvPartition::kMaxSplits));
}


struct Bf16KvLivePartition {
    int splits;
    int keys_per_split;
};

// Capture fixes capacity; producer and merge derive the same partition from
// the live row length, including ragged batches and Graph replay.
struct Bf16KvPartition {
    int capacity      = 1;
    int normal_target = 1;
    int long_target   = 1;
    int key_rows      = 32;
    // Aligned (the invariant route profile): a token seeing v keys splits them every
    // 2^CausalKvPartition::aligned_key_shift(v) keys from position 0, as
    // CausalKvPartition::aligned_to_positions does (the kernels' Aligned instances, aligned_live).
    // Otherwise the window is spread over the targets (live).
    bool aligned     = false;

    __host__ __device__ Bf16KvLivePartition live(int visible) const {
        const int target  = visible >= 32768 ? long_target : normal_target;
        const int rounded = round_up(div_up(visible, target), key_rows);
        const int keys    = rounded < 64 ? 64 : rounded;
        return {div_up(visible, keys), keys};
    }

    __host__ __device__ static Bf16KvLivePartition aligned_live(int visible) {
        const int keys = 1 << CausalKvPartition::aligned_key_shift(visible);
        return {div_up(visible, keys), keys};
    }

    // Between key-tile rounding points, the split count grows with length. A
    // complete target*chunk boundary reaches target; otherwise high is maximal.
    int interval_capacity(int low, int high, int target) const {
        if (low > high) return 0;
        const int boundary = high / (target * key_rows) * (target * key_rows);
        if (boundary >= low && boundary >= target * 64) return target;
        return live(high).splits;
    }
};


// The natural merges' column chunk (causal_merge.cuh, dense/causal_cache/bf16/merge.cuh). A CTA
// merges DChunk output columns of one query head and token over every split, so the grid is
// query heads x 256 / DChunk x tokens CTAs of 256 threads (kernel-proposals.md, entry O).
//
// The chunk is chosen by the law of entry O, Variant 3: the time of the most loaded SM at each
// chunk, from two of its terms.
// - Issue. Every CTA runs the same fixed work whatever its chunk: the prologue, the two-stage
//   fetch, the head's statistics, a stage's store and the epilogue. The SASS of the W = 1
//   instances counts it at kCausalMergeFixedWarpInstructions a warp, and 8 warps a CTA. Each
//   further stage adds kCausalMergeStageWarpInstructions a warp, and each split
//   kCausalMergeSplitInstructions a warp that owns columns (DChunk / 32 warps). An SM issues at
//   most 4 warp instructions a clock, so its k CTAs take at least k x instructions / 4 clocks.
// - Bytes. Its k CTAs stream k x splits x DChunk x 4 bytes at one SM's fill rate of 32 B/clk
//   (sm_rate_facts.json).
// k = ceil(CTAs / SMs). The narrow chunk divides the bytes and the chain by four, but every narrow
// CTA repeats the fixed work. So it pays only where each narrow CTA has an SM to itself, or where
// the wide chunk's bytes cost more than the fixed work repeated on a shared SM.
//
// The RTX 3060 refuted the bytes-only rule this replaced (#867): at a decode token it ran 64
// narrow CTAs on 28 SMs, three a SM, and was slower than at 256 columns. With the law, a decode
// token of 16 query heads narrows on the boards from 64 SMs up and keeps 256 columns below that.
// The L2 round trip that both chunks share is left out, so a tie within it can fall either way.
// A merge that stores whole rotated rows (whole_rows: the NVFP4 and K8V4 inverse rotation) keeps
// 256 columns. The chunk changes which CTA sums a column, never the order of its sum: the output
// is the same bits either way.
inline constexpr int kCausalMergeNarrowDChunk = 64;
// SASS counts, per warp, of the 256-thread merge. Their source (#867):
// - the instances: causal_natural_merge_kernel<CausalGeometry<256, 16, 4>, D, false, false,
//   false, false> at D = 64 and 256 (the decode-token form; both chunks give the same counts);
// - the commands: `nvcc -std=c++20 -O3 -cubin -arch=sm_XX` (CUDA 13.2) of a file that takes their
//   addresses, then `cuobjdump -sass` (CUDA 13.1);
// - fixed work: the static instructions from the entry to the end of the first stage's refetch
//   (the twelfth LDG.E.128), plus those from the last barrier to the final EXIT. That is
//   sm_75 500, sm_86 497, sm_89 497, sm_120a 391 (CUDA 13.2); CUDA 13.4 (the stands' and the
//   release's nvcc) makes sm_75's 501 (RTX 2080 Ti, ninferno_causal_merge_counts_test); the other
//   three were not recounted under 13.4 (their builds' test checks them against F); CUDA 12.8 (the
//   sm_70 build's nvcc: CUDA 13 compiles no sm_70) makes sm_70's 515, stage 67 (Quadro GV100);
// - a further stage: from the barrier after the first chain to the sixteenth LDG.E.128. That is
//   sm_75 65, sm_86 74, sm_89 74, sm_120a 67, rounded to 70;
// - a split: the chain's x16 body is 60 instructions (weight, test, value, FFMA), 3.75 a split,
//   rounded up to 4.
// One F = 515 serves every architecture, the largest count, so a board is never priced as
// narrowing more cheaply than its SASS says. sm_120a's own 391 is deliberately not used: on the
// RTX 5090 and 5070 Ti it changes no decision at W 1-11 with the wave partition's splits. At
// W = 1 a board's decision moves only for F under 210 (RTX 4070 Ti; 119 on the 4060 Ti, 61 on the
// 3060), far below every count. At large split counts F moves the narrow-versus-wide boundary of
// a call (256 columns on 28 SMs narrow from 148 splits at F 501, from 152 at 515:
// test_causal_merge_order's asserts). ninferno_causal_merge_counts_test checks them on every build
// (tools/kernel_facts/merge_counts.py, #872): it counts the two instances in the build's own
// binary by the rule above and fails where the fixed work exceeds F or a stage lies more than
// 10 % from 70, so a compiler bump or a kernel edit that moves them is seen.
inline constexpr std::int64_t kCausalMergeFixedWarpInstructions = 515;
inline constexpr std::int64_t kCausalMergeStageWarpInstructions = 70;
inline constexpr std::int64_t kCausalMergeSplitInstructions     = 4;
// One stage: CausalMergeColumns::kStageFloats.
inline constexpr std::int64_t kCausalMergeStageFloats = 4096;

// The most loaded SM's clocks at `d_chunk` columns, by the issue and bytes terms above. The CTAs
// are counted at 256 columns (ctas_at_256 = query heads x columns), and `splits` is the
// partition's capacity.
[[nodiscard]] constexpr std::int64_t causal_merge_sm_clocks(int d_chunk, std::int64_t ctas_at_256,
                                                            int splits, int sms) {
    const std::int64_t ctas      = ctas_at_256 * (256 / d_chunk);
    const std::int64_t per_sm    = (ctas + sms - 1) / sms;
    const std::int64_t s         = splits < 1 ? 1 : splits;
    const std::int64_t per_stage = kCausalMergeStageFloats / d_chunk;
    const std::int64_t stages    = (s + per_stage - 1) / per_stage;
    const std::int64_t warp_instructions =
        8 * (kCausalMergeFixedWarpInstructions + kCausalMergeStageWarpInstructions * (stages - 1)) +
        (d_chunk / 32) * kCausalMergeSplitInstructions * s;
    const std::int64_t issue = per_sm * warp_instructions / 4;
    const std::int64_t bytes = per_sm * s * d_chunk * 4 / 32;
    return issue > bytes ? issue : bytes;
}

[[nodiscard]] constexpr int causal_merge_d_chunk(int schedule_d_chunk, bool whole_rows,
                                                 int query_heads, std::int64_t columns, int splits,
                                                 int sms) {
    if (whole_rows || schedule_d_chunk != 256 || sms < 1) return schedule_d_chunk;
    const std::int64_t ctas = static_cast<std::int64_t>(query_heads) * columns;
    return causal_merge_sm_clocks(kCausalMergeNarrowDChunk, ctas, splits, sms) <
                   causal_merge_sm_clocks(256, ctas, splits, sms)
               ? kCausalMergeNarrowDChunk
               : schedule_d_chunk;
}

template <class G>
__device__ __forceinline__ std::int64_t causal_q_index(int head, int d, int token = 0) {
    return d + static_cast<std::int64_t>(G::kHeadDim) *
                   (head + static_cast<std::int64_t>(G::QHeads) * token);
}

template <class G>
__device__ __forceinline__ std::int64_t causal_new_index(int head, int d, int token = 0) {
    return d + static_cast<std::int64_t>(G::kHeadDim) *
                   (head + static_cast<std::int64_t>(G::KVHeads) * token);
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

// The attention result, times sigmoid(*gate) when gate is set, bit-exact with ops::sigmoid_mul
// applied after the Op: that kernel reads the stored BF16 result, so this rounds first, widens
// back, multiplies in FP32 and rounds to nearest. Keeping the FP32 value would be more accurate
// and would move tokens. A masked column's zero is multiplied as well: 0 * sigmoid(g) is zero
// for every finite g, but the standalone multiply propagates a NaN gate.
__device__ __forceinline__ __nv_bfloat16 causal_gated_output(float value,
                                                             const __nv_bfloat16* gate) {
    const __nv_bfloat16 rounded = __float2bfloat16(value);
    if (gate == nullptr) return rounded;
    return __float2bfloat16_rn(__bfloat162float(rounded) * sigmoid(__bfloat162float(*gate)));
}

// The same, with the gate already loaded (the merges load it before their split loop): `gated`
// stands for a set gate pointer, `gate` for the value it holds.
__device__ __forceinline__ __nv_bfloat16 causal_gated_output(float value, bool gated,
                                                             __nv_bfloat16 gate) {
    const __nv_bfloat16 rounded = __float2bfloat16(value);
    if (!gated) return rounded;
    return __float2bfloat16_rn(__bfloat162float(rounded) * sigmoid(__bfloat162float(gate)));
}

struct CausalPartialView {
    float* acc;
    float* maximum;
    float* sum;
};

template <int DChunk, int Threads = 256>
struct Bf16KvMergeSchedule {
    static_assert(Threads == 128 || Threads == 256);
    static_assert(DChunk > 0 && DChunk <= Threads);
    static constexpr int kDChunk  = DChunk;
    static constexpr int kThreads = Threads;
    static constexpr int kWarps   = Threads / 32;
};


// Only warp zero computes the short row's maximum and denominator.
// Its lane-zero sum has the same tree as the block reduction. The
// block's remaining warp totals would be zero. All threads still load
// the column panels, join this barrier and consume the same weights.
template <bool Natural>
__device__ __forceinline__ float causal_merge_one_warp_stats(float stored_m, float stored_l,
                                                             int splits, float* weights,
                                                             float* scalars) {
    const int tid = threadIdx.x;
    if (tid < 32) {
        const float m       = tid < splits ? stored_m : -CUDART_INF_F;
        const float maximum = warp_max(m);
        const float l       = tid < splits ? stored_l : 0.f;
        const float weight  = l > 0.f && maximum > -CUDART_INF_F
                                  ? (Natural ? expf(m - maximum) : exp2_approx(m - maximum))
                                  : 0.f;
        const float denom   = warp_reduce_sum(l * weight);
        const float total   = __shfl_sync(0xffffffffu, denom, 0);
        if (tid == 0) scalars[1] = total;
        if (tid < splits) weights[tid] = total > 0.f ? weight : 0.f;
    }
    __syncthreads();
    return scalars[1];
}

// The split loop of the natural merges (causal_merge.cuh, dense/causal_cache/bf16/merge.cuh). The
// thread that owns output column d sums partial_acc[split][d] x weights[split] over the splits in
// split order and skips a split whose weight is zero, exactly as the per-thread loop this replaced
// did (one FFMA a split into one accumulator), so a column's sum keeps its bits. What changes is
// who reads the partials: every thread of the CTA loads 16-byte vectors of the next two stages of
// splits into registers while the owners sum the current stage out of shared memory. The old loop
// kept four 4-byte loads a thread in flight (sm_120a SASS: the x8 body issues two rounds of four),
// one L2 round trip a fourth of the splits; here a stage is 16 KiB a CTA and two are in flight,
// which is more than one SM's fill rate times its L2 latency on every card in gpu_facts, so the
// loop runs at the SM's fill rate (kernel-proposals.md, entry O).
//
// The loads are not gated by the weights: the first two stages go out before the statistics run,
// so their latency hides behind them. They read every split below `splits`, all inside the
// partials' allocation (the partition's capacity); a split with no keys for this row (its weight
// is zero) may hold another call's values, which the owners skip as before. The merges' statistics
// are read the same way, every split below the capacity before the live count is known. Both
// reads past the live splits are discarded, so compute-sanitizer --tool initcheck flags them where
// the attention kernel left those splits unwritten.
template <class Geometry, int DChunk, int Threads, bool Direct = false>
class CausalMergeColumns {
public:
    static_assert(DChunk % 4 == 0 && Geometry::kHeadDim % DChunk == 0 && DChunk <= Threads);
    static constexpr int kStageFloats = 4096; // 16 KiB of shared memory
    static constexpr int kStageSplits = kStageFloats / DChunk;
    static constexpr int kRowVectors  = DChunk / 4;
    static constexpr int kLoads       = kStageFloats / 4 / Threads;
    static_assert(kLoads >= 1 && kLoads * 4 * Threads == kStageFloats);

    // Issues the loads of the first two stages. `acc` is the token's batch row of the partials,
    // 16-byte aligned; `splits` is the CTA's live split count (uniform over the CTA).
    __device__ __forceinline__ CausalMergeColumns(const float* acc, int q_head, int d_start,
                                                  int token, int tokens, int splits)
        : acc_(acc), q_head_(q_head), d_start_(d_start), token_(token), tokens_(tokens),
          splits_(splits) {
        // Each split reads one contiguous scalar per owner. The 16
        // independent reads go out before the separate statistics warp.
        if constexpr (Direct) {
            static_assert(DChunk == Threads && DChunk == 256);
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                direct_[s] = s < splits_
                                 ? acc_[causal_partial_index<Geometry>(
                                       q_head_, d_start_ + int(threadIdx.x), token_, s, tokens_)]
                                 : 0.f;
            }
        } else {
            fetch(first_, 0);
            fetch(second_, kStageSplits);
        }
    }

    // Column d_start + threadIdx.x's weighted sum (meaningful for threadIdx.x < DChunk). Every
    // thread of the CTA calls it, after the weights are published (a barrier); `stage` holds
    // kStageFloats floats of shared memory.
    __device__ __forceinline__ float numerator(const float* weights, float* stage) {
        float sum = 0.0f;
        if constexpr (Direct) {
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                if (s < splits_ && weights[s] != 0.f) sum += direct_[s] * weights[s];
            }
        } else {
            for (int base = 0; base < splits_; base += 2 * kStageSplits) {
                sum = consume(first_, base, weights, stage, sum);
                if (base + kStageSplits >= splits_) break;
                sum = consume(second_, base + kStageSplits, weights, stage, sum);
            }
        }
        return sum;
    }

private:
    __device__ __forceinline__ void fetch(float4 (&vectors)[kLoads], int base) const {
        const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int vector = tid + j * Threads;
            const int split  = base + vector / kRowVectors;
            const int d      = d_start_ + (vector % kRowVectors) * 4;
            vectors[j] =
                split < splits_
                    ? *reinterpret_cast<const float4*>(
                          acc_ + causal_partial_index<Geometry>(q_head_, d, token_, split, tokens_))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    // Sums the stage at `base` (held in `vectors`) into `sum`, and refills `vectors` with the
    // stage two ahead while the owners sum.
    __device__ __forceinline__ float consume(float4 (&vectors)[kLoads], int base,
                                             const float* weights, float* stage, float sum) {
        const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int j = 0; j < kLoads; ++j)
            reinterpret_cast<float4*>(stage)[tid + j * Threads] = vectors[j];
        __syncthreads();
        fetch(vectors, base + 2 * kStageSplits);
        if (tid < DChunk) {
            const int count = splits_ - base < kStageSplits ? splits_ - base : kStageSplits;
            for (int s = 0; s < count; ++s) {
                const float weight = weights[base + s];
                if (weight != 0.0f) sum += stage[s * DChunk + tid] * weight;
            }
        }
        __syncthreads();
        return sum;
    }

    const float* acc_;
    int q_head_, d_start_, token_, tokens_, splits_;
    float direct_[Direct ? 16 : 1];
    float4 first_[kLoads], second_[kLoads];
};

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

// Merge one query/head's split statistics once per CTA, from this thread's split's stored maximum
// and sum (loaded beside the positions; thread `tid` holds split `tid`). Published scalars are
// separate from the reduction/weight storage, so later writes cannot race another warp's scalar
// read.
template <class Schedule>
__device__ __forceinline__ float bf16_kv_merge_statistics(float stored_m, float stored_l,
                                                          int splits, float* weights,
                                                          float* warp_sums, float* scalars) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float m      = tid < splits ? stored_m : -CUDART_INF_F;
    const float warp_m = warp_max(m);
    if (lane == 0) warp_sums[warp] = warp_m;
    __syncthreads();
    if (warp == 0) {
        const float maximum = warp_max(tid < Schedule::kWarps ? warp_sums[tid] : -CUDART_INF_F);
        if (tid == 0) scalars[0] = maximum;
    }
    __syncthreads();
    const float maximum     = scalars[0];
    const float l           = tid < splits ? stored_l : 0.0f;
    const float weight      = l > 0.0f && maximum > -CUDART_INF_F ? exp2_approx(m - maximum) : 0.0f;
    const float denominator = block_reduce_sum<Schedule::kThreads>(l * weight, warp_sums);
    if (tid == 0) scalars[1] = denominator;
    __syncthreads();
    const float total = scalars[1];
    if (tid < splits) weights[tid] = total > 0.0f ? weight : 0.0f;
    __syncthreads();
    return total;
}

// Four independent warps per row. Each reduces at most four
// base-two split weights and folds a pair of adjacent output columns.
template <class G>
__global__ void bf16_stripe_merge_kernel(CausalPartialView partial, const std::int32_t* positions,
                                         const std::int32_t* valid_columns, int width,
                                         Bf16KvPartition partition, __nv_bfloat16* out,
                                         const __nv_bfloat16* gate) {
    static_assert(G::kHeadDim == 256);
    constexpr int Slots  = 4;
    constexpr int Stripe = 64, Items = 2;
    const int lane    = threadIdx.x;
    const int batch   = blockIdx.z;
    const int token   = blockIdx.y;
    const int head    = blockIdx.x % G::QHeads;
    const int d0      = (blockIdx.x / G::QHeads) * Stripe;
    const int column  = batch * width + token;
    const auto output = causal_q_index<G>(head, d0, column);
    const int live    = valid_columns ? valid_columns[batch] : width;
    if (token >= live) {
#pragma unroll
        for (int i = 0; i < Items; i++) {
            const auto idx = output + lane * Items + i;
            out[idx]       = causal_gated_output(0.0f, gate ? gate + idx : nullptr);
        }
        return;
    }
    const auto dst = output + lane * Items;
    __nv_bfloat16 ga{}, gb{};
    if (gate) {
        ga = gate[dst];
        gb = gate[dst + 1];
    }
    const auto stride = static_cast<std::int64_t>(width) * G::QHeads;
    const auto base   = stride * partition.capacity * batch;
    const auto stat   = base + causal_stat_index<G>(head, token, lane, width);
    const float raw_m = lane < partition.capacity ? partial.maximum[stat] : -CUDART_INF_F;
    const float raw_l = lane < partition.capacity ? partial.sum[stat] : 0.0f;
    using V           = float2;
    // Reserve one register pair for each possible partial. No staging, CTA
    // synchronization or workspace changes. Only live pairs enter the sum.
    const auto start = partial.acc + base * 256 +
                       causal_partial_index<G>(head, d0 + lane * Items, token, 0, width);
    const auto fetch = [&](int s) { return load_vec<V>(start + s * stride * 256); };
    V first[Slots]{};
#pragma unroll
    for (int i = 0; i < Slots; i++)
        if (i < partition.capacity) first[i] = fetch(i);
    const int window   = positions[batch * width + (partition.aligned ? token : live - 1)] + 1;
    const int n        = partition.aligned ? Bf16KvPartition::aligned_live(window).splits
                                           : partition.live(window).splits;
    const float m      = lane < n ? raw_m : -CUDART_INF_F;
    const float l      = lane < n ? raw_l : 0.f;
    const float max_m  = warp_max<Slots>(fmaxf(m, -CUDART_INF_F));
    const float weight = l > 0.f && max_m > -CUDART_INF_F ? exp2_approx(m - max_m) : 0.f;
    // The full reduction adds zeros for higher lanes. Keep the same
    // shuffle-down order for the contributing lanes.
    const float total = __shfl_sync(kFullWarpMask, warp_reduce_sum<Slots>(l * weight), 0);
    float sums[Items]{};
    const auto add = [&](int s, V v) {
        const float w = __shfl_sync(0xffffffffu, weight, s);
        if (w != 0.f) {
            sums[0] += v.x * w;
            sums[1] += v.y * w;
        }
    };
#pragma unroll
    for (int i = 0; i < Slots; i++)
        if (i < n) add(i, first[i]);
#pragma unroll
    for (float& x : sums) x = total > 0.f ? x / total : 0.f;

    const auto a = causal_gated_output(sums[0], gate != nullptr, ga);
    const auto b = causal_gated_output(sums[1], gate != nullptr, gb);
    if ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0) {
        *reinterpret_cast<__nv_bfloat162*>(out + dst) = __halves2bfloat162(a, b);
    } else {
        out[dst]     = a;
        out[dst + 1] = b;
    }
}

// One CTA merges DChunk output columns of one query head and token; the independent loads go out
// together, as causal_natural_merge_kernel's do (common/causal_merge.cuh).
template <typename Geometry, class Schedule, bool MultiBatch, bool Masked, bool Aligned = false,
          bool ShortStats = false, bool DirectColumns = false>
__launch_bounds__(Schedule::kThreads) __global__
    void bf16_kv_merge_kernel(const float* partial_acc, const float* partial_m,
                              const float* partial_l, const std::int32_t* positions,
                              const std::int32_t* valid_columns, std::int32_t tokens,
                              std::int32_t batch_size, Bf16KvPartition partition,
                              __nv_bfloat16* out, const __nv_bfloat16* gate) {
    const int split_count = partition.capacity;
    constexpr int DChunk  = Schedule::kDChunk;
    static_assert(DChunk <= Geometry::kHeadDim);
    using Columns = CausalMergeColumns<Geometry, DChunk, Schedule::kThreads, DirectColumns>;
    static_assert(Columns::kStageFloats == kCausalMergeStageFloats); // the chunk law's stage

    const int q_head      = static_cast<int>(blockIdx.x);
    const int d_start     = static_cast<int>(blockIdx.y) * DChunk;
    const int flat_column = static_cast<int>(blockIdx.z);
    int batch             = 0;
    int token             = flat_column;
    if constexpr (MultiBatch) {
        batch = flat_column / tokens;
        token = flat_column - batch * tokens;
    }
    const int tid = threadIdx.x;
    if (q_head >= Geometry::QHeads || token >= tokens) { return; }
    if constexpr (MultiBatch) {
        if (batch >= batch_size) { return; }
    }

    if constexpr (MultiBatch) {
        positions += batch * tokens;
        const std::int64_t partial_acc_row = static_cast<std::int64_t>(batch) * Geometry::kHeadDim *
                                             Geometry::QHeads * tokens * split_count;
        const std::int64_t partial_stat_row =
            static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
        partial_acc += partial_acc_row;
        partial_m += partial_stat_row;
        partial_l += partial_stat_row;
    }
    // Every split the partials hold (the capacity), before the live count is known.
    const auto stat_index = causal_stat_index<Geometry>(q_head, token, tid, tokens);
    const float stored_m  = tid < split_count ? partial_m[stat_index] : -CUDART_INF_F;
    const float stored_l  = tid < split_count ? partial_l[stat_index] : 0.0f;
    int output_column     = token;
    if constexpr (MultiBatch) { output_column += batch * tokens; }
    const int d      = d_start + tid;
    const bool owner = tid < DChunk && d < Geometry::kHeadDim;
    __nv_bfloat16 gate_value{};
    if (gate && owner) gate_value = gate[causal_q_index<Geometry>(q_head, d, output_column)];
    const int live_columns = Masked ? valid_columns[batch] : tokens;
    if constexpr (Masked) {
        const int absolute_column = token;
        if (absolute_column >= live_columns) {
            if (owner) {
                const auto index = causal_q_index<Geometry>(q_head, d, output_column);
                out[index]       = causal_gated_output(0.0f, gate ? gate + index : nullptr);
            }
            return;
        }
    }

    // Aligned: each column merges the splits its own position runs (Bf16KvPartition::aligned_row),
    // as a decode of that column alone does. Otherwise the call's window sets the partition.
    const int window = Aligned ? positions[token] + 1 : positions[live_columns - 1] + 1;
    const int active_split_count =
        Aligned ? Bf16KvPartition::aligned_live(window).splits : partition.live(window).splits;
    Columns columns(partial_acc, q_head, d_start, token, tokens, active_split_count);

    __shared__ float weights[Schedule::kThreads], warp_sums[Schedule::kWarps], scalars[2];
    __shared__ __align__(16) float stage[Columns::kStageFloats];
    const float head_l =
        ShortStats ? causal_merge_one_warp_stats<false>(stored_m, stored_l, active_split_count,
                                                        weights, scalars)
                   : bf16_kv_merge_statistics<Schedule>(stored_m, stored_l, active_split_count,
                                                        weights, warp_sums, scalars);
    const float numerator = columns.numerator(weights, stage);
    if (!owner) return;

    const float value = (head_l > 0.0f) ? numerator / head_l : 0.0f;
    const auto index  = causal_q_index<Geometry>(q_head, d, output_column);
    out[index]        = causal_gated_output(value, gate != nullptr, gate_value);
}


namespace before {
template <class G, int Slots>
__global__ void causal_short_merge_kernel(CausalPartialView partial, const std::int32_t* positions,
                                          const std::int32_t* valid_columns, int width,
                                          CausalKvPartition partition, __nv_bfloat16* out,
                                          const __nv_bfloat16* gate) {
    constexpr int Stripe = 64, Items = 2;
    const int lane    = threadIdx.x;
    const int batch   = blockIdx.z;
    const int token   = blockIdx.y;
    const int head    = blockIdx.x % G::QHeads;
    const int d0      = (blockIdx.x / G::QHeads) * Stripe;
    const int column  = batch * width + token;
    const auto output = causal_q_index<G>(head, d0, column);
    if (valid_columns && token >= valid_columns[batch]) {
#pragma unroll
        for (int i = 0; i < Items; i++) {
            const auto idx = output + lane * Items + i;
            out[idx]       = causal_gated_output(0.0f, gate ? gate + idx : nullptr);
        }
        return;
    }
    const auto stride = static_cast<std::int64_t>(width) * G::QHeads;
    const auto base   = stride * partition.capacity * batch;
    const auto stat   = base + causal_stat_index<G>(head, token, lane, width);
    const float raw_m = lane < partition.capacity ? partial.maximum[stat] : -CUDART_INF_F;
    const float raw_l = lane < partition.capacity ? partial.sum[stat] : 0.0f;
    using V           = float2;
    // Reserve one register pair for each possible partial. No staging, CTA
    // synchronization or workspace changes. Only live pairs enter the sum.
    const auto start = partial.acc + base * 256 +
                       causal_partial_index<G>(head, d0 + lane * Items, token, 0, width);
    const auto fetch = [&](int s) { return load_vec<V>(start + s * stride * 256); };
    V first[Slots]{};
#pragma unroll
    for (int i = 0; i < Slots; i++)
        if (i < partition.capacity) first[i] = fetch(i);
    const int window = positions[batch * width + (partition.aligned ? token : width - 1)] + 1;
    const int n =
        partition.aligned ? CausalKvPartition::aligned_active(window) : partition.active(window);
    const float m      = lane < n ? raw_m : -CUDART_INF_F;
    const float l      = lane < n ? raw_l : 0.f;
    const float max_m  = warp_max(m);
    const float weight = l > 0.f && max_m > -CUDART_INF_F ? expf(m - max_m) : 0.f;
    const float total  = warp_sum(l * weight);
    float sums[Items]{};
    const auto add = [&](int s, V v) {
        const float w = __shfl_sync(0xffffffffu, weight, s);
        if (w != 0.f) {
            sums[0] += v.x * w;
            sums[1] += v.y * w;
        }
    };
#pragma unroll
    for (int i = 0; i < Slots; i++)
        if (i < n) add(i, first[i]);
#pragma unroll
    for (float& x : sums) x = total > 0.f ? x / total : 0.f;

#pragma unroll
    for (int i = 0; i < Items; i++) {
        const auto idx = output + lane * Items + i;
        out[idx]       = causal_gated_output(sums[i], gate ? gate + idx : nullptr);
    }
}

}
template <class G, int Slots, bool EarlyGate = false>
__global__ void causal_short_merge_kernel(CausalPartialView partial, const std::int32_t* positions,
                                          const std::int32_t* valid_columns, int width,
                                          CausalKvPartition partition, __nv_bfloat16* out,
                                          const __nv_bfloat16* gate) {
    constexpr int Stripe = 64, Items = 2;
    const int lane    = threadIdx.x;
    const int batch   = blockIdx.z;
    const int token   = blockIdx.y;
    const int head    = blockIdx.x % G::QHeads;
    const int d0      = (blockIdx.x / G::QHeads) * Stripe;
    const int column  = batch * width + token;
    const auto output = causal_q_index<G>(head, d0, column);
    if (valid_columns && token >= valid_columns[batch]) {
#pragma unroll
        for (int i = 0; i < Items; i++) {
            const auto idx = output + lane * Items + i;
            out[idx]       = causal_gated_output(0.0f, gate ? gate + idx : nullptr);
        }
        return;
    }
    const auto dst = output + lane * Items;
    __nv_bfloat16 ga{}, gb{};
    if constexpr (EarlyGate) {
        ga = gate[dst];
        gb = gate[dst + 1];
    }
    const auto stride = static_cast<std::int64_t>(width) * G::QHeads;
    const auto base   = stride * partition.capacity * batch;
    const auto stat   = base + causal_stat_index<G>(head, token, lane, width);
    const float raw_m = lane < partition.capacity ? partial.maximum[stat] : -CUDART_INF_F;
    const float raw_l = lane < partition.capacity ? partial.sum[stat] : 0.0f;
    using V           = float2;
    // Reserve one register pair for each possible partial. No staging, CTA
    // synchronization or workspace changes. Only live pairs enter the sum.
    const auto start = partial.acc + base * 256 +
                       causal_partial_index<G>(head, d0 + lane * Items, token, 0, width);
    const auto fetch = [&](int s) { return load_vec<V>(start + s * stride * 256); };
    V first[Slots]{};
#pragma unroll
    for (int i = 0; i < Slots; i++)
        if (i < partition.capacity) first[i] = fetch(i);
    const int window = positions[batch * width + (partition.aligned ? token : width - 1)] + 1;
    const int n =
        partition.aligned ? CausalKvPartition::aligned_active(window) : partition.active(window);
    const float m      = lane < n ? raw_m : -CUDART_INF_F;
    const float l      = lane < n ? raw_l : 0.f;
    // The short register tree first combines each live maximum with
    // -inf in the full warp. The high lanes add only zeros to lane zero.
    const float max_m  = EarlyGate ? warp_max<Slots>(fmaxf(m, -CUDART_INF_F)) : warp_max(m);
    const float weight = l > 0.f && max_m > -CUDART_INF_F ? expf(m - max_m) : 0.f;
    const float total  = EarlyGate ? __shfl_sync(kFullWarpMask, warp_sum<Slots>(l * weight), 0)
                                   : warp_sum(l * weight);
    float sums[Items]{};
    const auto add = [&](int s, V v) {
        const float w = __shfl_sync(0xffffffffu, weight, s);
        if (w != 0.f) {
            sums[0] += v.x * w;
            sums[1] += v.y * w;
        }
    };
#pragma unroll
    for (int i = 0; i < Slots; i++)
        if (i < n) add(i, first[i]);
#pragma unroll
    for (float& x : sums) x = total > 0.f ? x / total : 0.f;

    if constexpr (EarlyGate) {
        const auto a = causal_gated_output(sums[0], true, ga);
        const auto b = causal_gated_output(sums[1], true, gb);
        if ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0) {
            store_vec(out + dst, __halves2bfloat162(a, b));
        } else {
            out[dst]     = a;
            out[dst + 1] = b;
        }
    } else {
#pragma unroll
    for (int i = 0; i < Items; i++) {
        const auto idx = output + lane * Items + i;
        out[idx]       = causal_gated_output(sums[i], gate ? gate + idx : nullptr);
    }
    }
}

template<int H>struct Geo{static constexpr int kHeadDim=256,QHeads=H;};

template<int H>
void run_case(int W,int batch,int cap,bool aligned,bool gated,bool masked,bool natural,int off){
    using G=Geo<H>;
    int nr=W*batch*H,n=nr*256;
    int window_unit=aligned?512:64;
    CausalKvPartition np{cap,cap,6,aligned};
    const int kv=H==24?4:2;
    const int group=H/kv, rows=W*group;
    const int tile=aligned?32:W==1?16:rows<=32?32:64;
    const int blocks=(rows+tile-1)/tile;
    const int target=causal_partition_target(2*sms,batch*kv*blocks);
    if(!natural&&!aligned&&target<cap)return;
    Bf16KvPartition bp{cap,target,target,32,aligned};
    Buf<float> m(nr*cap),l(nr*cap),acc(n*cap);
    Buf<int> pos(W*batch),valid(batch);
    Buf<B> gate(n+off),out(n+off);
    std::vector<int> p(pos.n),live(batch,W);
    for(int b=0;b<batch;b++){
        if(masked)live[b]=b==batch-1&&batch>1?0:std::max(1,W-b-1);
        int last=(b==0?cap:std::max(1,cap-b))*window_unit-24;
        for(int j=0;j<W;j++)p[b*W+j]=last-W+j;
    }
    auto smax=vals<float>(m.n,2.f),sden=vals<float>(l.n),u=vals<float>(acc.n,.5f);
    auto gates=vals<B>(gate.n,2.f);
    for(size_t i=0;i<m.n;i++){
        int h=i%H;
        smax[i]=smax[i]*1.375f;
        sden[i]=1.f+std::abs(sden[i]);
        if(h==0||(i%13)==9){smax[i]=-INFINITY;sden[i]=0;std::fill_n(u.data()+256*i,256,NAN);}
    }
    m.up(smax);l.up(sden);acc.up(u);pos.up(p);valid.up(live);gate.up(gates);
    auto partial=CausalPartialView{acc.p,m.p,l.p};
    auto* g=gated?gate.p+off:nullptr;
    auto* cols=masked?valid.p:nullptr;
    int chunk=causal_merge_d_chunk(256,false,H,W*batch,cap,sms);
    auto launch=[&](bool cand){
        if((cand && cap<=4)||natural){
            dim3 grid(4*H,W,batch);
            auto emit=[&]<int Slots>(){
                if(!natural)bf16_stripe_merge_kernel<G><<<grid,32,0,s>>>(partial,pos.p,cols,W,bp,out.p+off,g);
                else if(cand && g)causal_short_merge_kernel<G,Slots,true><<<grid,32,0,s>>>(partial,pos.p,cols,W,np,out.p+off,g);
                else if(cand)causal_short_merge_kernel<G,Slots><<<grid,32,0,s>>>(partial,pos.p,cols,W,np,out.p+off,g);
                else before::causal_short_merge_kernel<G,Slots><<<grid,32,0,s>>>(partial,pos.p,cols,W,np,out.p+off,g);
            };
            if(cap<=4)emit.template operator()<4>();else emit.template operator()<8>();
        }else{
            dim3 grid(H,256/chunk,W*batch);
            auto choose=[&]<bool M,bool Mask,bool A>(){
                auto fn=chunk==64?bf16_kv_merge_kernel<G,Bf16KvMergeSchedule<64>,M,Mask,A,true>:
                    cap==8?bf16_kv_merge_kernel<G,Bf16KvMergeSchedule<256>,M,Mask,A,true,true>:
                           bf16_kv_merge_kernel<G,Bf16KvMergeSchedule<256>,M,Mask,A,true>;
                fn<<<grid,256,0,s>>>(acc.p,m.p,l.p,pos.p,cols,W,batch,bp,out.p+off,g);
            };
            auto route=[&]<bool M,bool Mask>(){
                if(aligned)choose.template operator()<M,Mask,true>();
                else choose.template operator()<M,Mask,false>();
            };
            if(batch==1){
                if(masked)route.template operator()<false,true>();
                else route.template operator()<false,false>();
            }else{
                if(masked)route.template operator()<true,true>();
                else route.template operator()<true,false>();
            }
        }
    };
    std::vector<B> gold;
    check(launch,[&](bool candidate){
        auto y=out.get();
        if(!candidate)gold=y;else compare(y,gold);
        out.reset();
    });
    for(int b=0;b<batch;b++)for(int t=0;t<W;t++)for(int h=0;h<H;h++){
        const int row=(b*W+t)*H+h;
        int nlive=0;
        if(t<live[b]){
            int end=aligned?t:natural?W-1:live[b]-1;
            nlive=(p[b*W+end]+window_unit)/window_unit;
        }
        VALID(nlive<=cap);
        const int base=((b*cap)*W+t)*H+h;
        double mx=-INFINITY;
        for(int i=0;i<nlive;i++)mx=std::max(mx,double(smax[base+i*W*H]));
        double den=0,num[256]={};
        for(int i=0;i<nlive;i++){
            int idx=base+i*W*H;
            if(!sden[idx])continue;
            double w=natural?std::exp(smax[idx]-mx):std::exp2(smax[idx]-mx);
            den+=w*sden[idx];
            for(int j=0;j<256;j++)num[j]+=w*u[idx*256+j];
        }
        for(int j=0;j<256;j++){
            int idx=off+row*256+j;
            double want=den?num[j]/den:0.;
            if(gated)want=float(B(float(want)))/(1.+std::exp(-double(gates[idx])));
            VALID(std::abs(double(gold[idx])-want)<=.013*std::abs(want)+.000001);
        }
    }
    if(!off)bench(natural?"ac27f":"ac26f",W,batch,H,cap,(gated?1:0)+(masked?2:0)+(aligned?4:0),W*batch>=16?16:56,launch);
}
template<int H>
void sweep(){
    for(int W:{1,2,4,8})for(int batch:{1,3,4,6})for(int cap:{1,2,4,5,7,8})
    for(bool aligned:{false,true})for(bool gated:{false,true})for(bool masked:{false,true}){

        if(!gated||W==1||H*W*batch<2*sms){
            run_case<H>(W,batch,cap,aligned,gated,masked,true,0);
            if(W==1 && cap==7)run_case<H>(W,batch,cap,aligned,gated,masked,true,1);
        }
    }
}
void run(){sweep<8>();sweep<16>();sweep<24>();}

}



int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");gem::run();fold::run();CK(cudaStreamDestroy(s));return 0;}
