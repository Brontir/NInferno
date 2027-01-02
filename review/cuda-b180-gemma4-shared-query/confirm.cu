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
        __nv_bfloat16* out = nullptr;
        std::uint8_t* codes = nullptr; // FP8 cache: the row's codes and scale
        float* scale        = nullptr;
        bool rotate = true;
        bool store  = true;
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
            if (single && H%8==0)return Fn(roles_kernel<256,false,false,true>);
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
        bench(a==24?"ac24":"ac20",W,batch,H,D,(paged?1:0)+(coded?2:0)+(single&&H%8==0?4:0),W>=192?9:32,launch);
    }
}
template<int D>
void query(int W,int Q,bool turned) {
    const int stride=Q*D+64;
    Buf<B> q(W*stride),wq(D),oq(W*Q*D);
    Buf<int> pos(W);
    auto x=vals<B>(q.n),gain=vals<B>(D);
    std::vector<int> placed(W);
    for(int j=0;j<W;j++)placed[j]=j>0?104859+j:0;
    for(int i=0;i<Q*D;i++)x[i]=B(i%D==0?1.f:0.f);
    gain[0]=B(1.f);
    q.up(x);wq.up(gain);pos.up(placed);
    QkvParams p{};
    p.q_src=q.p;p.q_weight=wq.p;p.q_stride=stride;p.positions=p.places=pos.p;
    p.q_out=oq.p;p.eps=1.e-6f;p.q_heads=Q;p.rotary_pairs=D==256?128:64;p.turned=turned;
    for(int i=0;i<p.rotary_pairs;i++)p.inverse_frequency[i]=std::exp(-2.*i/D*std::log(D==256?10000.:1000000.));
    const int groups=detail::qkv_blocks_a_token(W,Q,8,sms);
    const bool active=groups==1 && Q>=16 && Q%8==0;
    dim3 grid(W,groups);
    auto launch=[&](bool cand){
        if(cand&&active)gemma4_query_kernel<D,8,true><<<grid,256,0,s>>>(p);
        else if(Q==groups*8){
            if(Q/4<=sms/W)gemma4_query_kernel<D,4><<<dim3(W,Q/4),128,0,s>>>(p);
            else gemma4_query_kernel<D,8><<<grid,256,0,s>>>(p);
        }else gemma4_qkv_prepare_kernel<D,D==512><<<grid,256,0,s>>>(p);
    };
    std::vector<B> gold;
    float ref=1.f/std::sqrt(1.f/D+p.eps);
    if(turned)ref/=std::sqrt(float(D));
    check(launch,[&](bool cand){
        auto y=oq.get();
        if(!cand)gold=y;else compare(gold,y);
        for(int i=0;i<Q*D;i++){
            float want=(turned||i%D==0)?ref:0.f;
            VALID(std::abs(float(y[i])-want)<=.004f*want);
        }
        oq.reset();
    });
    bench("ac25",W,1,Q,D,int(turned)+(active?4:0),W>=192?9:32,launch);
}
void run(){
    cudaDeviceProp d;CK(cudaGetDeviceProperties(&d,0));
    bool turn=10*d.major+d.minor>=75 && 10*d.major+d.minor<89;
    for(int W:{32,76,101,132,167,210,255,287,323,386,457,514,602,708}){
       for(bool paged:{false,true})for(bool coded:{false,true}){
            trial<256>(W,16,4,1,paged,coded,turn);
            trial<256>(W,16,8,1,paged,coded,turn);
            trial<256>(W,32,16,1,paged,coded,turn);
            
            
            
       }
       for(int Q:{8,16,20,24,32})for(bool rotation:{false,true}){
            query<256>(W,Q,rotation);
            query<512>(W,Q,rotation);
       }
    }
}

}


int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");gem::run();CK(cudaStreamDestroy(s));return 0;}
