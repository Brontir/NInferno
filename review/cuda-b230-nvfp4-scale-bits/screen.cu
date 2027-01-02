#include "bench.h"
#include <cuda_fp8.h>


// NINFERNO_ARCH_FAMILY_SPECIFIC: the value nvcc gives __CUDA_ARCH_FAMILY_SPECIFIC__ (1000 for
// sm_100a/sm_100f, 1200 for sm_120a/sm_120f, 1210 for sm_121a), or 0 on a plain target and in
// host code. nvcc 12.8 does not define __CUDA_ARCH_FAMILY_SPECIFIC__ at all: for an
// architecture-specific target it defines only __CUDA_ARCH_FEAT_SM<nnn>_ALL, so the family macro
// alone would silently select the portable forms for sm_120a there (and leave the NVFP4 MMA
// undeclared). Every gate on the Blackwell instruction families reads this macro instead.
// The 12.9+ spelling is used whenever it exists, so newer toolkits behave exactly as before.
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#    define NINFERNO_ARCH_FAMILY_SPECIFIC __CUDA_ARCH_FAMILY_SPECIFIC__
#elif defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#    define NINFERNO_ARCH_FAMILY_SPECIFIC 1200
#elif defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM100_ALL)
#    define NINFERNO_ARCH_FAMILY_SPECIFIC 1000
#else
// With nvcc 12.8, sm_101a (Thor, renamed sm_110 in 13.0) defines only __CUDA_ARCH_FEAT_SM101_ALL,
// so it takes the portable path: safe, and not a supported target.
#    define NINFERNO_ARCH_FAMILY_SPECIFIC 0
#endif
namespace kv {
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
__device__ __forceinline__ float2 bf16x2_to_float2(__nv_bfloat162 value) {
    return __bfloat1622float2(value);
}

__device__ __forceinline__ float2 bf16x2_bits_to_float2(std::uint32_t bits) {
    return bf16x2_to_float2(load_vec<__nv_bfloat162>(&bits));
}

constexpr int kPagedKVPageSize=64;
inline constexpr int kPagedKVPageShift = 6;
inline constexpr int kPagedKVPageMask  = kPagedKVPageSize - 1;

static_assert(kPagedKVPageSize == (1 << kPagedKVPageShift));

struct PagedKVDirectMetadata {
    const std::int32_t* table;

    __device__ __forceinline__ std::int32_t valid_tokens(std::int32_t width) const { return width; }

    __device__ __forceinline__ const std::int32_t* block_table() const { return table; }
};

template <bool Masked>
struct PagedKVBatchMetadata {
    const std::int32_t* tables;
    const std::int32_t* valid_columns;
    const std::int32_t* table_rows;
    std::int32_t table_stride;

    __device__ __forceinline__ std::int32_t valid_tokens(std::int32_t width) const {
        if constexpr (Masked) {
            const std::int32_t valid = valid_columns[0];
            return valid <= 0 ? 0 : (valid < width ? valid : width);
        }
        return width;
    }

    __device__ __forceinline__ const std::int32_t* block_table() const {
        return tables + static_cast<std::int64_t>(table_rows[0]) * table_stride;
    }
};

__device__ __forceinline__ std::int32_t paged_kv_physical_page(const std::int32_t* block_table,
                                                               std::int32_t position) {
    return block_table[position >> kPagedKVPageShift];
}

template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t paged_kv_page_head_offset(std::int32_t physical_page,
                                                                  std::int32_t head) {
    return static_cast<std::int64_t>(LeadingExtent) * kPagedKVPageSize *
           (static_cast<std::int64_t>(head) +
            static_cast<std::int64_t>(HeadExtent) * physical_page);
}

template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t
paged_kv_element_offset(std::int32_t physical_page, std::int32_t head, std::int32_t page_offset,
                        std::int32_t leading) {
    return paged_kv_page_head_offset<LeadingExtent, HeadExtent>(physical_page, head) +
           static_cast<std::int64_t>(LeadingExtent) * page_offset + leading;
}

template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t
paged_kv_element_offset(const std::int32_t* block_table, std::int32_t head, std::int32_t position,
                        std::int32_t leading) {
    return paged_kv_element_offset<LeadingExtent, HeadExtent>(
        paged_kv_physical_page(block_table, position), head, position & kPagedKVPageMask, leading);
}

inline constexpr int kKVCacheAppendFullHeadDim = 256;

// Both rotated formats use two or four heads, so each two-warp CTA
// covers whole row pairs. Splitting K and V costs one CTA per input row.
// Bound the split grid to one such CTA per SM warp scheduler.
inline constexpr int kKVRotatedSplitWarps = 2;

constexpr bool kv_split_rotated_planes(std::int64_t rows, int sms) { return rows <= 4LL * sms; }

template <int KVHeadsValue>
struct KVCacheAppendFullGeometry {
    static_assert(KVHeadsValue == 4 || KVHeadsValue == 2);
    static_assert(KVHeadsValue % kKVRotatedSplitWarps == 0);
    static constexpr int KVHeads = KVHeadsValue;
};

using KVCacheAppendD256Kv4 = KVCacheAppendFullGeometry<4>;
using KVCacheAppendD256Kv2 = KVCacheAppendFullGeometry<2>;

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


// The largest of the warp's magnitudes, 0 for a lane whose magnitude is NaN. The bits of numbers
// from +0 up order as unsigned integers do, whose maximum over a warp is one instruction from sm_80
// on.
__device__ __forceinline__ float warp_max_magnitude(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __uint_as_float(__reduce_max_sync(kFullWarpMask, __float_as_uint(fmaxf(x, 0.0f))));
#else
    return warp_max(x);
#endif
}


// Apply the five lane dimensions of a Sylvester transform to independent columns. Keeping the
// column loop inside each stage exposes their independent shuffle instructions while preserving
// the butterfly and rounding order of every column.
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


// One lane reads eight adjacent BF16 elements. The public append operation
// accepts a contiguous view starting at any element.
template <bool Aligned = false>
__device__ __forceinline__ void load_cache_packet(const __nv_bfloat16* source, int lane,
                                                  float (&values)[8]) {
    if (Aligned || (reinterpret_cast<std::uintptr_t>(source) & 15u) == 0) {
        const uint4 data        = load_vec<uint4>(source + 8 * lane);
        const unsigned words[4] = {data.x, data.y, data.z, data.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto pair   = bf16x2_bits_to_float2(words[j]);
            values[j * 2]     = pair.x;
            values[j * 2 + 1] = pair.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) values[i] = __bfloat162float(source[8 * lane + i]);
    }
}

// Contiguous lanes each own the eight inputs of a local H8. Their five
// cross-lane butterflies are exactly the remaining axes of the same H256.
template <bool Aligned = false>
__device__ __forceinline__ void load_rotated_packet(const __nv_bfloat16* source, int lane,
                                                    float (&values)[8]) {
    load_cache_packet<Aligned>(source, lane, values);
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int j = 0; j < span; ++j) {
                const float lo = values[base + j], hi = values[base + j + span];
                values[base + j]        = __fadd_rn(lo, hi);
                values[base + j + span] = __fsub_rn(lo, hi);
            }
        }
    }
    hadamard_d32_columns_inplace(values, lane);
#pragma unroll
    for (auto& v : values) v = __fmul_rn(v, 0x1p-4f);
}


__device__ __forceinline__ std::uint8_t float_to_e4m3(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#else
    const unsigned bits      = __float_as_uint(x);
    const unsigned sign      = (bits >> 24) & 0x80u;
    const unsigned magnitude = bits & 0x7fffffffu;
    // Under 2^-6 codes are multiples of 2^-9, the last place of a float at 2^14: the sum rounds,
    // up to the smallest normal (code 8) too.
    const unsigned tiny = __float_as_uint(__fadd_rn(__uint_as_float(magnitude), 0x1p14f)) & 15u;
    // Else 20 bits of the fraction go, ties to even, and the exponent's bias falls from 127 to 7.
    // Infinity saturates with the rest; a NaN has one code, whatever its sign.
    const unsigned rounded = (magnitude + 0x7ffffu + ((magnitude >> 20) & 1u)) >> 20;
    const unsigned code    = magnitude < 0x3c800000u ? tiny : min(rounded - (127u - 7u) * 8u, 126u);
    return static_cast<std::uint8_t>(magnitude > 0x7f800000u ? 0x7fu : sign | code);
#endif
}
inline constexpr int kKVCacheFp8HeadDim        = 256;
inline constexpr int kKVCacheFp8Groups         = 1;
inline constexpr float kKVCacheFp8MaxFinite    = 448.0F;
inline constexpr float kKVCacheFp8ScaleMinimum = 0x1p-24F;
inline constexpr float kKVCacheFp8ScaleMaximum = 65504.0F;

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_fp8_code_index(int physical_page, int kv_head,
                                                                int d, int page_offset) {
    return paged_kv_element_offset<kKVCacheFp8HeadDim, Geometry::KVHeads>(physical_page, kv_head,
                                                                          page_offset, d);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_fp8_scale_index(int physical_page, int kv_head,
                                                                 int page_offset) {
    return paged_kv_element_offset<kKVCacheFp8Groups, Geometry::KVHeads>(physical_page, kv_head,
                                                                         page_offset, 0);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_fp8_src_index(int kv_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kKVCacheFp8HeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(Geometry::KVHeads) * token);
}

struct KVCacheFp8QuantParams {
    __half scale;
    float inverse_scale;
};

__device__ __forceinline__ KVCacheFp8QuantParams kv_cache_fp8_quant_params(float absmax) {
    if (absmax == 0.0F) { return {.scale = __float2half_rn(0.0F), .inverse_scale = 0.0F}; }
    const float raw_scale = absmax / kKVCacheFp8MaxFinite;
    const float bounded = fminf(kKVCacheFp8ScaleMaximum, fmaxf(kKVCacheFp8ScaleMinimum, raw_scale));
    const __half scale  = __float2half_rn(bounded);
    const float represented_scale = __half2float(scale);
    return {.scale = scale, .inverse_scale = 1.0F / represented_scale};
}

__device__ __forceinline__ std::uint8_t kv_cache_fp8_quant_code(float x, float inverse_scale) {
    if (inverse_scale == 0.0F) { return 0; }
    return float_to_e4m3(x * inverse_scale);
}

namespace detail{
using ::kv::float_to_e4m3;
__device__ __forceinline__ float decode_nvfp4_e4m3(std::uint8_t storage) {
    __nv_fp8x2_e4m3 value;
    value.__x = static_cast<std::uint16_t>(storage) | (static_cast<std::uint16_t>(storage) << 8);
    return static_cast<float2>(value).x;
}
#if defined(__CUDA_ARCH__) && NINFERNO_ARCH_FAMILY_SPECIFIC >= 1000
#    define NINFERNO_HAS_E2M1_CVT 1
#else
#define NINFERNO_HAS_E2M1_CVT 0
#endif

__device__ __forceinline__ std::uint8_t round_e2m1_device(float value) {
    // Compare with exact midpoints. A half-way value chooses the even code.
    // Keep the last distance comparison: at very large finite magnitudes
    // both subtractions can round to the same float, as they do for infinity.
    const float m         = fabsf(value);
    const unsigned low    = m >= 0.75F ? 2U : static_cast<unsigned>(m > 0.25F);
    const unsigned middle = m >= 1.75F ? 4U + static_cast<unsigned>(m > 2.5F) : 3U;
    const unsigned high   = 6U + static_cast<unsigned>(fabsf(m - 6.0F) < fabsf(m - 4.0F));
    const unsigned code   = m >= 3.5F ? high : (m > 1.25F ? middle : low);
    return static_cast<std::uint8_t>(code | (value < 0.0F ? 8U : 0U));
}
__device__ __forceinline__ void
pack_nvfp4_e2m1x16(const float2 (&values)[8], std::uint32_t& codes_lo, std::uint32_t& codes_hi) {
#if NINFERNO_HAS_E2M1_CVT
    asm volatile("{\n"
                 ".reg .b8 b0;\n"
                 ".reg .b8 b1;\n"
                 ".reg .b8 b2;\n"
                 ".reg .b8 b3;\n"
                 ".reg .b8 b4;\n"
                 ".reg .b8 b5;\n"
                 ".reg .b8 b6;\n"
                 ".reg .b8 b7;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b0, %3, %2;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b1, %5, %4;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b2, %7, %6;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b3, %9, %8;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b4, %11, %10;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b5, %13, %12;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b6, %15, %14;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b7, %17, %16;\n"
                 "mov.b32 %0, {b0,b1,b2,b3};\n"
                 "mov.b32 %1, {b4,b5,b6,b7};\n"
                 "}\n"
                 : "=r"(codes_lo), "=r"(codes_hi)
                 : "f"(values[0].x), "f"(values[0].y), "f"(values[1].x), "f"(values[1].y),
                   "f"(values[2].x), "f"(values[2].y), "f"(values[3].x), "f"(values[3].y),
                   "f"(values[4].x), "f"(values[4].y), "f"(values[5].x), "f"(values[5].y),
                   "f"(values[6].x), "f"(values[6].y), "f"(values[7].x), "f"(values[7].y));
#else
    codes_lo = 0;
    codes_hi = 0;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        // Byte g of each word is one pair, x in the low nibble: the cvt path's layout.
        codes_lo |= static_cast<std::uint32_t>(round_e2m1_device(values[g].x)) << (8 * g);
        codes_lo |= static_cast<std::uint32_t>(round_e2m1_device(values[g].y)) << (8 * g + 4);
        codes_hi |= static_cast<std::uint32_t>(round_e2m1_device(values[g + 4].x)) << (8 * g);
        codes_hi |= static_cast<std::uint32_t>(round_e2m1_device(values[g + 4].y)) << (8 * g + 4);
    }
#endif
}

// Half a group, packed by one lane. A fused epilogue splits the sixteen values of a group across
// two neighbouring lanes so that every thread of the block takes part.
__device__ __forceinline__ std::uint32_t pack_nvfp4_e2m1x8(const float2 (&values)[4]) {
    std::uint32_t codes = 0;
#if NINFERNO_HAS_E2M1_CVT
    asm volatile("{\n"
                 ".reg .b8 b0;\n"
                 ".reg .b8 b1;\n"
                 ".reg .b8 b2;\n"
                 ".reg .b8 b3;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
                 "mov.b32 %0, {b0,b1,b2,b3};\n"
                 "}\n"
                 : "=r"(codes)
                 : "f"(values[0].x), "f"(values[0].y), "f"(values[1].x), "f"(values[1].y),
                   "f"(values[2].x), "f"(values[2].y), "f"(values[3].x), "f"(values[3].y));
#else
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        codes |= static_cast<std::uint32_t>(round_e2m1_device(values[g].x)) << (8 * g);
        codes |= static_cast<std::uint32_t>(round_e2m1_device(values[g].y)) << (8 * g + 4);
    }
#endif
    return codes;
}

}
namespace master {
inline constexpr int kKVCacheNvfp4HeadDim        = 256;
inline constexpr int kKVCacheNvfp4Group          = 16;
inline constexpr int kKVCacheNvfp4Groups         = 16;
inline constexpr int kKVCacheNvfp4CodeBytes      = 128;
inline constexpr float kKVCacheNvfp4MaxFinite    = 6.0F;
inline constexpr float kKVCacheNvfp4ScaleMinimum = 0x1p-9F;
inline constexpr float kKVCacheNvfp4ScaleMaximum = 448.0F;

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_code_index(int physical_page, int kv_head,
                                                                  int d, int page_offset) {
    return paged_kv_element_offset<kKVCacheNvfp4CodeBytes, Geometry::KVHeads>(
        physical_page, kv_head, page_offset, d >> 1);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_scale_index(int physical_page, int kv_head,
                                                                   int group, int page_offset) {
    return paged_kv_element_offset<kKVCacheNvfp4Groups, Geometry::KVHeads>(physical_page, kv_head,
                                                                           page_offset, group);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_src_index(int kv_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kKVCacheNvfp4HeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(Geometry::KVHeads) * token);
}

struct KVCacheNvfp4QuantizedGroup16 {
    std::uint32_t codes_lo = 0;
    std::uint32_t codes_hi = 0;
    std::uint8_t scale     = 0;
};

__device__ __forceinline__ KVCacheNvfp4QuantizedGroup16
kv_cache_nvfp4_quantize_group16(const float* source) {
    float2 values[8];
    float max_abs = 0.0F;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair] = make_float2(source[2 * pair], source[2 * pair + 1]);
        max_abs      = fmaxf(max_abs, fabsf(values[pair].x));
        max_abs      = fmaxf(max_abs, fabsf(values[pair].y));
    }

    KVCacheNvfp4QuantizedGroup16 result{};
    if (max_abs == 0.0F) return result;

    const float raw_scale = __fdiv_rn(max_abs, kKVCacheNvfp4MaxFinite);
    const float bounded =
        fminf(kKVCacheNvfp4ScaleMaximum, fmaxf(kKVCacheNvfp4ScaleMinimum, raw_scale));
    result.scale                  = __nv_cvt_float_to_fp8(bounded, __NV_SATFINITE, __NV_E4M3);
    const float represented_scale = detail::decode_nvfp4_e4m3(result.scale);
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair].x = __fdiv_rn(values[pair].x, represented_scale);
        values[pair].y = __fdiv_rn(values[pair].y, represented_scale);
    }
    detail::pack_nvfp4_e2m1x16(values, result.codes_lo, result.codes_hi);
    return result;
}

#if NINFERNO_HAS_E2M1_CVT
// A plain reciprocal multiply can turn a halfway case into the next FP4 code.
// Correct the initial quotient with its FMA residual. Near every E2M1 midpoint
// the error after correction is below an FP32 rounding step. For tiny inputs
// the magnitude rounds to FP4 zero regardless, so restore the original sign.
__device__ __forceinline__ float kv_cache_nvfp4_normalize(float x, float scale, float inverse) {
    const float q = __fmul_rn(x, inverse);
    if (!isfinite(q)) return q;
    const float residual = __fmaf_rn(-scale, q, x);
    return copysignf(__fmaf_rn(inverse, residual, q), x);
}
#else
// The scale and every midpoint use at most four significant bits each. Their
// product is exact. Adjacent FP32 inputs differ by more than half an ulp of
// the midpoint after division, so the same comparisons and even ties apply.
__device__ __forceinline__ unsigned kv_cache_nvfp4_round_scaled(float x, float s,
                                                                float negative_zero_limit) {
    const float m       = fabsf(x);
    const unsigned low  = m >= 0.75F * s ? 2U : static_cast<unsigned>(m > 0.25F * s);
    const unsigned mid  = m >= 1.75F * s ? 4U + static_cast<unsigned>(m > 2.5F * s) : 3U;
    const unsigned high = 6U + static_cast<unsigned>(m > 5.0F * s);
    const unsigned code = m >= 3.5F * s ? high : (m > 1.25F * s ? mid : low);
    return code | (x < negative_zero_limit ? 8U : 0U);
}
#endif

__device__ __forceinline__ std::uint32_t
kv_cache_nvfp4_pack_scaled(float2 (&pairs)[4], float represented, [[maybe_unused]] float largest) {
#if NINFERNO_HAS_E2M1_CVT
    const float inverse = __frcp_rn(represented);
#    pragma unroll
    for (auto& pair : pairs) {
        pair.x = kv_cache_nvfp4_normalize(pair.x, represented, inverse);
        pair.y = kv_cache_nvfp4_normalize(pair.y, represented, inverse);
    }
    return detail::pack_nvfp4_e2m1x8(pairs);
#else
    // At very large magnitudes both final distances in the reference may
    // round to the same float, as for infinity. Keep those comparisons.
    if (largest >= 0x1p24F * represented) {
#    pragma unroll
        for (auto& pair : pairs) {
            pair.x = __fdiv_rn(pair.x, represented);
            pair.y = __fdiv_rn(pair.y, represented);
        }
        return detail::pack_nvfp4_e2m1x8(pairs);
    }
    // A quotient rounding to negative zero fails the original x < 0 test.
    // Measure the half-step threshold in units of the smallest subnormal.
    const float negative_zero_limit = -__uint_as_float(static_cast<unsigned>(0.5F * represented));
    std::uint32_t word              = 0;
#    pragma unroll
    for (int j = 0; j < 4; ++j) {
        word |= kv_cache_nvfp4_round_scaled(pairs[j].x, represented, negative_zero_limit)
                << (8 * j);
        word |= kv_cache_nvfp4_round_scaled(pairs[j].y, represented, negative_zero_limit)
                << (8 * j + 4);
    }
    return word;
#endif
}

// One lane holds a consecutive eight-element packet. Its neighbor owns the
// other half of the same G16 scale group.
template <typename Geometry>
__device__ __forceinline__ void
kv_cache_store_packet_nvfp4(float2 (&pairs)[4], float largest, std::uint8_t* codes,
                            std::uint8_t* scales, int physical_page, int kv_head, int page_offset,
                            int lane) {
    largest            = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 1));
    std::uint8_t scale = 0;
    std::uint32_t word = 0;
    if (largest != 0.0F) {
        const float raw = __fdiv_rn(largest, kKVCacheNvfp4MaxFinite);
        const float bounded =
            fminf(kKVCacheNvfp4ScaleMaximum, fmaxf(kKVCacheNvfp4ScaleMinimum, raw));
        scale                   = __nv_cvt_float_to_fp8(bounded, __NV_SATFINITE, __NV_E4M3);
        const float represented = detail::decode_nvfp4_e4m3(scale);
        word                    = kv_cache_nvfp4_pack_scaled(pairs, represented, largest);
    }
    const auto offset =
        kv_cache_nvfp4_code_index<Geometry>(physical_page, kv_head, lane * 8, page_offset);
    store_vec(codes + offset, word);
    if ((lane & 1) == 0) {
        scales[kv_cache_nvfp4_scale_index<Geometry>(physical_page, kv_head, lane / 2,
                                                    page_offset)] = scale;
    }
}

// Consecutive lanes own the two halves of one contiguous G16 group.
// XOR the row into its column so the 32 lanes reading element j of 32
// successive eight-value spans address 32 different shared-memory banks.
template <typename Geometry>
__device__ __forceinline__ void
kv_cache_store_rotated_nvfp4(const float (&values)[8], float* scratch, std::uint8_t* codes,
                             std::uint8_t* scales, int physical_page, int kv_head, int page_offset,
                             int lane) {
#pragma unroll
    for (int r = 0; r < 8; ++r) scratch[32 * r + (lane ^ r)] = values[r];
    __syncwarp();
    float2 pairs[4];
    float largest = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d   = 8 * lane + 2 * j;
        const float x = scratch[d ^ (lane >> 2)];
        const float y = scratch[(d + 1) ^ (lane >> 2)];
        pairs[j]      = make_float2(x, y);
        largest       = fmaxf(largest, fmaxf(fabsf(x), fabsf(y)));
    }
    kv_cache_store_packet_nvfp4<Geometry>(pairs, largest, codes, scales, physical_page, kv_head,
                                          page_offset, lane);
}


template <typename Geometry>
__device__ __forceinline__ void store_rotated_packet(const float (&values)[8], std::uint8_t* codes,
                                                     std::uint8_t* scales, int physical_page,
                                                     int kv_head, int page_offset, int lane) {
    float2 pairs[4];
    float largest = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = values[2 * j], y = values[2 * j + 1];
        pairs[j] = make_float2(x, y);
        largest  = fmaxf(largest, fmaxf(fabsf(x), fabsf(y)));
    }
    kv_cache_store_packet_nvfp4<Geometry>(pairs, largest, codes, scales, physical_page, kv_head,
                                          page_offset, lane);
}

template <typename Geometry, bool Split = false>
__device__ __forceinline__ void kv_cache_append_full_nvfp4_row(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    std::uint8_t* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, int token, int kv_head,
    int physical_page, int page_offset, int lane) {
    if (!Split || blockIdx.y == 0) {
        float values[8];
        load_rotated_packet(k + kv_cache_nvfp4_src_index<Geometry>(kv_head, 0, token), lane,
                            values);
        store_rotated_packet<Geometry>(values, cache_k, scale_k, physical_page, kv_head,
                                       page_offset, lane);
    }
    if (!Split || blockIdx.y == 1) {
        float values[8];
        load_rotated_packet(v + kv_cache_nvfp4_src_index<Geometry>(kv_head, 0, token), lane,
                            values);
        store_rotated_packet<Geometry>(values, cache_v, scale_v, physical_page, kv_head,
                                       page_offset, lane);
    }
}

template <typename Geometry, typename Metadata, bool MultiBatch = false, bool Split = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_nvfp4_kernel(const __nv_bfloat16* __restrict__ k,
                                           const __nv_bfloat16* __restrict__ v,
                                           const std::int32_t* __restrict__ positions,
                                           Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                           std::uint8_t* __restrict__ cache_v,
                                           std::uint8_t* __restrict__ scale_k,
                                           std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * 256 * Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int Warps         = Split ? kKVRotatedSplitWarps : 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int unit              = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units             = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    kv_cache_append_full_nvfp4_row<Geometry, Split>(k, v, cache_k, cache_v, scale_k, scale_v, token,
                                                    kv_head, physical_page,
                                                    position & kPagedKVPageMask, lane);
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__ void kv_cache_append_full_nvfp4_page_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, Metadata metadata,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    std::uint8_t* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int kv_head           = static_cast<int>(blockIdx.y);
    const int base_position     = positions[0];
    const int tile_position =
        (base_position / TokensPerTile + static_cast<int>(blockIdx.x)) * TokensPerTile;
    const int token_begin = max(0, tile_position - base_position);
    const int token_end   = min(tokens, tile_position + TokensPerTile - base_position);
    const int token       = token_begin + warp;
    if (token >= token_end) return;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page  = lane == 0 ? block_table[tile_position >> kPagedKVPageShift] : 0;
    physical_page      = __shfl_sync(FullMask, physical_page, 0);
    const int position = base_position + token;
    kv_cache_append_full_nvfp4_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token,
                                             kv_head, physical_page, position & kPagedKVPageMask,
                                             lane);
}


template <typename Geometry, bool Split = false>
__device__ __forceinline__ void kv_cache_append_full_k8v4_row(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    __half* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, int token, int kv_head,
    int physical_page, int page_offset, int lane, float* scratch, int plane = 0) {
    constexpr unsigned FullMask = 0xffffffffU;
    // The short standalone launch assigns CTA rows, grouped append uses warp pairs.
    if (!Split || plane == 0) {
        float values[8];
        float local_absmax = 0.0F;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            values[r]   = __bfloat162float(k[kv_cache_fp8_src_index<Geometry>(kv_head, d, token)]);
        }
        normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (float value : values) local_absmax = fmaxf(local_absmax, fabsf(value));
        const auto k_quant = kv_cache_fp8_quant_params(warp_max(local_absmax, FullMask));
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            cache_k[kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, d, page_offset)] =
                kv_cache_fp8_quant_code(values[r], k_quant.inverse_scale);
        }
        if (lane == 0) {
            scale_k[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_offset)] =
                k_quant.scale;
        }
    }
    if (!Split || plane == 1) {
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            values[r] = __bfloat162float(v[kv_cache_nvfp4_src_index<Geometry>(kv_head, d, token)]);
        }
        normalized_hadamard_d256_inplace(values, lane);
        kv_cache_store_rotated_nvfp4<Geometry>(values, scratch, cache_v, scale_v, physical_page,
                                               kv_head, page_offset, lane);
    }
}


template <typename Geometry, typename Metadata, bool MultiBatch = false, bool Split = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_k8v4_kernel(const __nv_bfloat16* __restrict__ k,
                                          const __nv_bfloat16* __restrict__ v,
                                          const std::int32_t* __restrict__ positions,
                                          Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                          std::uint8_t* __restrict__ cache_v,
                                          __half* __restrict__ scale_k,
                                          std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * 256 * Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int Warps         = Split ? kKVRotatedSplitWarps : 8;
    constexpr unsigned FullMask = 0xffffffffU;
    __shared__ float scratch[Warps][kKVCacheNvfp4HeadDim];
    const int tokens = metadata.valid_tokens(width);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int unit   = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units  = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    kv_cache_append_full_k8v4_row<Geometry, Split>(
        k, v, cache_k, cache_v, scale_k, scale_v, token, kv_head, physical_page,
        position & kPagedKVPageMask, lane, scratch[warp], static_cast<int>(blockIdx.y));
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__ void kv_cache_append_full_k8v4_page_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, Metadata metadata,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    __half* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    constexpr int Warps         = 8;
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    __shared__ float scratch[Warps][kKVCacheNvfp4HeadDim];
    const int tokens        = metadata.valid_tokens(width);
    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int kv_head       = static_cast<int>(blockIdx.y);
    const int base_position = positions[0];
    const int tile_position =
        (base_position / TokensPerTile + static_cast<int>(blockIdx.x)) * TokensPerTile;
    const int token_begin = max(0, tile_position - base_position);
    const int token_end   = min(tokens, tile_position + TokensPerTile - base_position);
    const int token       = token_begin + warp;
    if (token >= token_end) return;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page  = lane == 0 ? block_table[tile_position >> kPagedKVPageShift] : 0;
    physical_page      = __shfl_sync(FullMask, physical_page, 0);
    const int position = base_position + token;
    kv_cache_append_full_k8v4_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token,
                                            kv_head, physical_page, position & kPagedKVPageMask,
                                            lane, scratch[warp]);
}

}
namespace r21 {
inline constexpr int kKVCacheNvfp4HeadDim        = 256;
inline constexpr int kKVCacheNvfp4Group          = 16;
inline constexpr int kKVCacheNvfp4Groups         = 16;
inline constexpr int kKVCacheNvfp4CodeBytes      = 128;
inline constexpr float kKVCacheNvfp4MaxFinite    = 6.0F;
inline constexpr float kKVCacheNvfp4ScaleMinimum = 0x1p-9F;
inline constexpr float kKVCacheNvfp4ScaleMaximum = 448.0F;

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_code_index(int physical_page, int kv_head,
                                                                  int d, int page_offset) {
    return paged_kv_element_offset<kKVCacheNvfp4CodeBytes, Geometry::KVHeads>(
        physical_page, kv_head, page_offset, d >> 1);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_scale_index(int physical_page, int kv_head,
                                                                   int group, int page_offset) {
    return paged_kv_element_offset<kKVCacheNvfp4Groups, Geometry::KVHeads>(physical_page, kv_head,
                                                                           page_offset, group);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_src_index(int kv_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kKVCacheNvfp4HeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(Geometry::KVHeads) * token);
}

struct KVCacheNvfp4QuantizedGroup16 {
    std::uint32_t codes_lo = 0;
    std::uint32_t codes_hi = 0;
    std::uint8_t scale     = 0;
};

__device__ __forceinline__ KVCacheNvfp4QuantizedGroup16
kv_cache_nvfp4_quantize_group16(const float* source) {
    float2 values[8];
    float max_abs = 0.0F;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair] = make_float2(source[2 * pair], source[2 * pair + 1]);
        max_abs      = fmaxf(max_abs, fabsf(values[pair].x));
        max_abs      = fmaxf(max_abs, fabsf(values[pair].y));
    }

    KVCacheNvfp4QuantizedGroup16 result{};
    if (max_abs == 0.0F) return result;

    const float raw_scale = __fdiv_rn(max_abs, kKVCacheNvfp4MaxFinite);
    const float bounded =
        fminf(kKVCacheNvfp4ScaleMaximum, fmaxf(kKVCacheNvfp4ScaleMinimum, raw_scale));
    result.scale                  = __nv_cvt_float_to_fp8(bounded, __NV_SATFINITE, __NV_E4M3);
    const float represented_scale = detail::decode_nvfp4_e4m3(result.scale);
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair].x = __fdiv_rn(values[pair].x, represented_scale);
        values[pair].y = __fdiv_rn(values[pair].y, represented_scale);
    }
    detail::pack_nvfp4_e2m1x16(values, result.codes_lo, result.codes_hi);
    return result;
}

#if NINFERNO_HAS_E2M1_CVT
// A plain reciprocal multiply can turn a halfway case into the next FP4 code.
// Correct the initial quotient with its FMA residual. Near every E2M1 midpoint
// the error after correction is below an FP32 rounding step. For tiny inputs
// the magnitude rounds to FP4 zero regardless, so restore the original sign.
__device__ __forceinline__ float kv_cache_nvfp4_normalize(float x, float scale, float inverse) {
    const float q = __fmul_rn(x, inverse);
    if (!isfinite(q)) return q;
    const float residual = __fmaf_rn(-scale, q, x);
    return copysignf(__fmaf_rn(inverse, residual, q), x);
}
#else
// The scale and every midpoint use at most four significant bits each. Their
// product is exact. Adjacent FP32 inputs differ by more than half an ulp of
// the midpoint after division, so the same comparisons and even ties apply.
__device__ __forceinline__ unsigned kv_cache_nvfp4_round_scaled(float x, float s,
                                                                float negative_zero_limit) {
    const float m       = fabsf(x);
    const unsigned low  = m >= 0.75F * s ? 2U : static_cast<unsigned>(m > 0.25F * s);
    const unsigned mid  = m >= 1.75F * s ? 4U + static_cast<unsigned>(m > 2.5F * s) : 3U;
    const unsigned high = 6U + static_cast<unsigned>(m > 5.0F * s);
    const unsigned code = m >= 3.5F * s ? high : (m > 1.25F * s ? mid : low);
    return code | (x < negative_zero_limit ? 8U : 0U);
}
#endif

__device__ __forceinline__ std::uint32_t
kv_cache_nvfp4_pack_scaled(float2 (&pairs)[4], float represented, [[maybe_unused]] float largest) {
#if NINFERNO_HAS_E2M1_CVT
    const float inverse = __frcp_rn(represented);
#    pragma unroll
    for (auto& pair : pairs) {
        pair.x = kv_cache_nvfp4_normalize(pair.x, represented, inverse);
        pair.y = kv_cache_nvfp4_normalize(pair.y, represented, inverse);
    }
    return detail::pack_nvfp4_e2m1x8(pairs);
#else
    // At very large magnitudes both final distances in the reference may
    // round to the same float, as for infinity. Keep those comparisons.
    if (largest >= 0x1p24F * represented) {
#    pragma unroll
        for (auto& pair : pairs) {
            pair.x = __fdiv_rn(pair.x, represented);
            pair.y = __fdiv_rn(pair.y, represented);
        }
        return detail::pack_nvfp4_e2m1x8(pairs);
    }
    // A quotient rounding to negative zero fails the original x < 0 test.
    // Measure the half-step threshold in units of the smallest subnormal.
    const float negative_zero_limit = -__uint_as_float(static_cast<unsigned>(0.5F * represented));
    std::uint32_t word              = 0;
#    pragma unroll
    for (int j = 0; j < 4; ++j) {
        word |= kv_cache_nvfp4_round_scaled(pairs[j].x, represented, negative_zero_limit)
                << (8 * j);
        word |= kv_cache_nvfp4_round_scaled(pairs[j].y, represented, negative_zero_limit)
                << (8 * j + 4);
    }
    return word;
#endif
}

// One lane holds a consecutive eight-element packet. Its neighbor owns the
// other half of the same G16 scale group.
template <typename Geometry>
__device__ __forceinline__ void
kv_cache_store_packet_nvfp4(float2 (&pairs)[4], float largest, std::uint8_t* codes,
                            std::uint8_t* scales, int physical_page, int kv_head, int page_offset,
                            int lane) {
    largest            = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 1));
    std::uint8_t scale = 0;
    std::uint32_t word = 0;
    if (largest != 0.0F) {
        const float raw = __fdiv_rn(largest, kKVCacheNvfp4MaxFinite);
        const float bounded =
            fminf(kKVCacheNvfp4ScaleMaximum, fmaxf(kKVCacheNvfp4ScaleMinimum, raw));
        scale                   = __nv_cvt_float_to_fp8(bounded, __NV_SATFINITE, __NV_E4M3);
        const float represented = detail::decode_nvfp4_e4m3(scale);
        word                    = kv_cache_nvfp4_pack_scaled(pairs, represented, largest);
    }
    const auto offset =
        kv_cache_nvfp4_code_index<Geometry>(physical_page, kv_head, lane * 8, page_offset);
    store_vec(codes + offset, word);
    if ((lane & 1) == 0) {
        scales[kv_cache_nvfp4_scale_index<Geometry>(physical_page, kv_head, lane / 2,
                                                    page_offset)] = scale;
    }
}

// Consecutive lanes own the two halves of one contiguous G16 group.
// XOR the row into its column so the 32 lanes reading element j of 32
// successive eight-value spans address 32 different shared-memory banks.
template <typename Geometry>
__device__ __forceinline__ void
kv_cache_store_rotated_nvfp4(const float (&values)[8], float* scratch, std::uint8_t* codes,
                             std::uint8_t* scales, int physical_page, int kv_head, int page_offset,
                             int lane) {
#pragma unroll
    for (int r = 0; r < 8; ++r) scratch[32 * r + (lane ^ r)] = values[r];
    __syncwarp();
    float2 pairs[4];
    float largest = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d   = 8 * lane + 2 * j;
        const float x = scratch[d ^ (lane >> 2)];
        const float y = scratch[(d + 1) ^ (lane >> 2)];
        pairs[j]      = make_float2(x, y);
        largest       = fmaxf(largest, fmaxf(fabsf(x), fabsf(y)));
    }
    kv_cache_store_packet_nvfp4<Geometry>(pairs, largest, codes, scales, physical_page, kv_head,
                                          page_offset, lane);
}


template <typename Geometry>
__device__ __forceinline__ void store_rotated_packet(const float (&values)[8], std::uint8_t* codes,
                                                     std::uint8_t* scales, int physical_page,
                                                     int kv_head, int page_offset, int lane) {
    float2 pairs[4];
    float largest = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = values[2 * j], y = values[2 * j + 1];
        pairs[j] = make_float2(x, y);
        largest  = fmaxf(largest, fmaxf(fabsf(x), fabsf(y)));
    }
    kv_cache_store_packet_nvfp4<Geometry>(pairs, largest, codes, scales, physical_page, kv_head,
                                          page_offset, lane);
}

template <typename Geometry, bool Split = false>
__device__ __forceinline__ void kv_cache_append_full_nvfp4_row(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    std::uint8_t* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, int token, int kv_head,
    int physical_page, int page_offset, int lane) {
    if (!Split || blockIdx.y == 0) {
        float values[8];
        load_rotated_packet(k + kv_cache_nvfp4_src_index<Geometry>(kv_head, 0, token), lane,
                            values);
        store_rotated_packet<Geometry>(values, cache_k, scale_k, physical_page, kv_head,
                                       page_offset, lane);
    }
    if (!Split || blockIdx.y == 1) {
        float values[8];
        load_rotated_packet(v + kv_cache_nvfp4_src_index<Geometry>(kv_head, 0, token), lane,
                            values);
        store_rotated_packet<Geometry>(values, cache_v, scale_v, physical_page, kv_head,
                                       page_offset, lane);
    }
}

template <typename Geometry, typename Metadata, bool MultiBatch = false, bool Split = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_nvfp4_kernel(const __nv_bfloat16* __restrict__ k,
                                           const __nv_bfloat16* __restrict__ v,
                                           const std::int32_t* __restrict__ positions,
                                           Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                           std::uint8_t* __restrict__ cache_v,
                                           std::uint8_t* __restrict__ scale_k,
                                           std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * 256 * Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int Warps         = Split ? kKVRotatedSplitWarps : 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int unit              = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units             = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    kv_cache_append_full_nvfp4_row<Geometry, Split>(k, v, cache_k, cache_v, scale_k, scale_v, token,
                                                    kv_head, physical_page,
                                                    position & kPagedKVPageMask, lane);
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__ void kv_cache_append_full_nvfp4_page_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, Metadata metadata,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    std::uint8_t* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int kv_head           = static_cast<int>(blockIdx.y);
    const int base_position     = positions[0];
    const int tile_position =
        (base_position / TokensPerTile + static_cast<int>(blockIdx.x)) * TokensPerTile;
    const int token_begin = max(0, tile_position - base_position);
    const int token_end   = min(tokens, tile_position + TokensPerTile - base_position);
    const int token       = token_begin + warp;
    if (token >= token_end) return;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page  = lane == 0 ? block_table[tile_position >> kPagedKVPageShift] : 0;
    physical_page      = __shfl_sync(FullMask, physical_page, 0);
    const int position = base_position + token;
    kv_cache_append_full_nvfp4_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token,
                                             kv_head, physical_page, position & kPagedKVPageMask,
                                             lane);
}


// Only standalone append uses this layout. A lane owns eight
// consecutive features, including both halves of a rotated FP4
// scale group together with its neighbor. Keep the grouped route's
// shared-memory contract separate.
template <class Geometry, bool Split = false>
__device__ __forceinline__ void
append_k8v4_packet(const __nv_bfloat16* k, const __nv_bfloat16* v, std::uint8_t* cache_k,
                   std::uint8_t* cache_v, __half* scale_k, std::uint8_t* scale_v, int token,
                   int kv_head, int physical_page, int page_offset, int lane, int plane = 0) {
    if (!Split || plane == 0) {
        float x[8];
        load_rotated_packet(k + kv_cache_fp8_src_index<Geometry>(kv_head, 0, token), lane, x);
        float largest = 0.f;
#pragma unroll
        for (float value : x) largest = fmaxf(largest, fabsf(value));
        const auto params = kv_cache_fp8_quant_params(warp_max(largest));
        auto* codes = cache_k + kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, 8 * lane,
                                                                  page_offset);
        unsigned lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            lo |= static_cast<unsigned>(kv_cache_fp8_quant_code(x[i], params.inverse_scale))
                  << (8 * i);
            hi |= static_cast<unsigned>(kv_cache_fp8_quant_code(x[4 + i], params.inverse_scale))
                  << (8 * i);
        }
        if ((reinterpret_cast<std::uintptr_t>(codes) & 7U) == 0) {
            store_vec(codes, make_uint2(lo, hi));
        } else {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                codes[i]     = static_cast<std::uint8_t>(lo >> (8 * i));
                codes[i + 4] = static_cast<std::uint8_t>(hi >> (8 * i));
            }
        }
        if (!lane)
            scale_k[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_offset)] =
                params.scale;
    }
    if (!Split || plane == 1) {
        float x[8];
        load_rotated_packet(v + kv_cache_nvfp4_src_index<Geometry>(kv_head, 0, token), lane, x);
        store_rotated_packet<Geometry>(x, cache_v, scale_v, physical_page, kv_head, page_offset,
                                       lane);
    }
}

template <typename Geometry, typename Metadata, bool MultiBatch = false, bool Split = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_k8v4_kernel(const __nv_bfloat16* __restrict__ k,
                                          const __nv_bfloat16* __restrict__ v,
                                          const std::int32_t* __restrict__ positions,
                                          Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                          std::uint8_t* __restrict__ cache_v,
                                          __half* __restrict__ scale_k,
                                          std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * 256 * Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int Warps         = Split ? kKVRotatedSplitWarps : 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens = metadata.valid_tokens(width);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int unit   = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units  = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    append_k8v4_packet<Geometry, Split>(k, v, cache_k, cache_v, scale_k, scale_v, token, kv_head,
                                        physical_page, position & kPagedKVPageMask, lane,
                                        static_cast<int>(blockIdx.y));
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__ void kv_cache_append_full_k8v4_page_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, Metadata metadata,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    __half* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens        = metadata.valid_tokens(width);
    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int kv_head       = static_cast<int>(blockIdx.y);
    const int base_position = positions[0];
    const int tile_position =
        (base_position / TokensPerTile + static_cast<int>(blockIdx.x)) * TokensPerTile;
    const int token_begin = max(0, tile_position - base_position);
    const int token_end   = min(tokens, tile_position + TokensPerTile - base_position);
    const int token       = token_begin + warp;
    if (token >= token_end) return;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page  = lane == 0 ? block_table[tile_position >> kPagedKVPageShift] : 0;
    physical_page      = __shfl_sync(FullMask, physical_page, 0);
    const int position = base_position + token;
    append_k8v4_packet<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token, kv_head,
                                 physical_page, position & kPagedKVPageMask, lane);
}

}
namespace r22 {
inline constexpr int kKVCacheNvfp4HeadDim        = 256;
inline constexpr int kKVCacheNvfp4Group          = 16;
inline constexpr int kKVCacheNvfp4Groups         = 16;
inline constexpr int kKVCacheNvfp4CodeBytes      = 128;
inline constexpr float kKVCacheNvfp4MaxFinite    = 6.0F;
inline constexpr float kKVCacheNvfp4ScaleMinimum = 0x1p-9F;
inline constexpr float kKVCacheNvfp4ScaleMaximum = 448.0F;

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_code_index(int physical_page, int kv_head,
                                                                  int d, int page_offset) {
    return paged_kv_element_offset<kKVCacheNvfp4CodeBytes, Geometry::KVHeads>(
        physical_page, kv_head, page_offset, d >> 1);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_scale_index(int physical_page, int kv_head,
                                                                   int group, int page_offset) {
    return paged_kv_element_offset<kKVCacheNvfp4Groups, Geometry::KVHeads>(physical_page, kv_head,
                                                                           page_offset, group);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_src_index(int kv_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kKVCacheNvfp4HeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(Geometry::KVHeads) * token);
}

struct KVCacheNvfp4QuantizedGroup16 {
    std::uint32_t codes_lo = 0;
    std::uint32_t codes_hi = 0;
    std::uint8_t scale     = 0;
};

__device__ __forceinline__ KVCacheNvfp4QuantizedGroup16
kv_cache_nvfp4_quantize_group16(const float* source) {
    float2 values[8];
    float max_abs = 0.0F;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair] = make_float2(source[2 * pair], source[2 * pair + 1]);
        max_abs      = fmaxf(max_abs, fabsf(values[pair].x));
        max_abs      = fmaxf(max_abs, fabsf(values[pair].y));
    }

    KVCacheNvfp4QuantizedGroup16 result{};
    if (max_abs == 0.0F) return result;

    const float raw_scale = __fdiv_rn(max_abs, kKVCacheNvfp4MaxFinite);
    const float bounded =
        fminf(kKVCacheNvfp4ScaleMaximum, fmaxf(kKVCacheNvfp4ScaleMinimum, raw_scale));
    result.scale                  = __nv_cvt_float_to_fp8(bounded, __NV_SATFINITE, __NV_E4M3);
    const float represented_scale = detail::decode_nvfp4_e4m3(result.scale);
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair].x = __fdiv_rn(values[pair].x, represented_scale);
        values[pair].y = __fdiv_rn(values[pair].y, represented_scale);
    }
    detail::pack_nvfp4_e2m1x16(values, result.codes_lo, result.codes_hi);
    return result;
}

#if NINFERNO_HAS_E2M1_CVT
// A plain reciprocal multiply can turn a halfway case into the next FP4 code.
// Correct the initial quotient with its FMA residual. Near every E2M1 midpoint
// the error after correction is below an FP32 rounding step. For tiny inputs
// the magnitude rounds to FP4 zero regardless, so restore the original sign.
__device__ __forceinline__ float kv_cache_nvfp4_normalize(float x, float scale, float inverse) {
    const float q = __fmul_rn(x, inverse);
    if (!isfinite(q)) return q;
    const float residual = __fmaf_rn(-scale, q, x);
    return copysignf(__fmaf_rn(inverse, residual, q), x);
}
#else
// The scale and every midpoint use at most four significant bits each. Their
// product is exact. Adjacent FP32 inputs differ by more than half an ulp of
// the midpoint after division, so the same comparisons and even ties apply.
__device__ __forceinline__ unsigned kv_cache_nvfp4_round_scaled(float x, float s,
                                                                float negative_zero_limit) {
    const float m       = fabsf(x);
    const unsigned low  = m >= 0.75F * s ? 2U : static_cast<unsigned>(m > 0.25F * s);
    const unsigned mid  = m >= 1.75F * s ? 4U + static_cast<unsigned>(m > 2.5F * s) : 3U;
    const unsigned high = 6U + static_cast<unsigned>(m > 5.0F * s);
    const unsigned code = m >= 3.5F * s ? high : (m > 1.25F * s ? mid : low);
    return code | (x < negative_zero_limit ? 8U : 0U);
}
#endif

__device__ __forceinline__ std::uint32_t
kv_cache_nvfp4_pack_scaled(float2 (&pairs)[4], float represented, [[maybe_unused]] float largest) {
#if NINFERNO_HAS_E2M1_CVT
    const float inverse = __frcp_rn(represented);
#    pragma unroll
    for (auto& pair : pairs) {
        pair.x = kv_cache_nvfp4_normalize(pair.x, represented, inverse);
        pair.y = kv_cache_nvfp4_normalize(pair.y, represented, inverse);
    }
    return detail::pack_nvfp4_e2m1x8(pairs);
#else
    // At very large magnitudes both final distances in the reference may
    // round to the same float, as for infinity. Keep those comparisons.
    if (largest >= 0x1p24F * represented) {
#    pragma unroll
        for (auto& pair : pairs) {
            pair.x = __fdiv_rn(pair.x, represented);
            pair.y = __fdiv_rn(pair.y, represented);
        }
        return detail::pack_nvfp4_e2m1x8(pairs);
    }
    // A quotient rounding to negative zero fails the original x < 0 test.
    // Measure the half-step threshold in units of the smallest subnormal.
    const float negative_zero_limit = -__uint_as_float(static_cast<unsigned>(0.5F * represented));
    std::uint32_t word              = 0;
#    pragma unroll
    for (int j = 0; j < 4; ++j) {
        word |= kv_cache_nvfp4_round_scaled(pairs[j].x, represented, negative_zero_limit)
                << (8 * j);
        word |= kv_cache_nvfp4_round_scaled(pairs[j].y, represented, negative_zero_limit)
                << (8 * j + 4);
    }
    return word;
#endif
}

// One lane holds a consecutive eight-element packet. Its neighbor owns the
// other half of the same G16 scale group.
template <typename Geometry>
__device__ __forceinline__ void
kv_cache_store_packet_nvfp4(float2 (&pairs)[4], float largest, std::uint8_t* codes,
                            std::uint8_t* scales, int physical_page, int kv_head, int page_offset,
                            int lane) {
    largest            = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 1));
    std::uint8_t scale = 0;
    std::uint32_t word = 0;
    if (largest != 0.0F) {
        const float raw = __fdiv_rn(largest, kKVCacheNvfp4MaxFinite);
        const float bounded =
            fminf(kKVCacheNvfp4ScaleMaximum, fmaxf(kKVCacheNvfp4ScaleMinimum, raw));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
        // Every scale is nonnegative and finite. Codes below eight
        // are multiples of 2^-9, normal codes need only rebiasing.
        scale = detail::float_to_e4m3(bounded);
        const float represented =
            scale < 8 ? static_cast<float>(scale) * 0x1p-9f
                      : __uint_as_float((static_cast<unsigned>(scale) + ((127U - 7U) << 3)) << 20);
#else
        scale                   = __nv_cvt_float_to_fp8(bounded, __NV_SATFINITE, __NV_E4M3);
        const float represented = detail::decode_nvfp4_e4m3(scale);
#endif
        word                    = kv_cache_nvfp4_pack_scaled(pairs, represented, largest);
    }
    const auto offset =
        kv_cache_nvfp4_code_index<Geometry>(physical_page, kv_head, lane * 8, page_offset);
    store_vec(codes + offset, word);
    if ((lane & 1) == 0) {
        scales[kv_cache_nvfp4_scale_index<Geometry>(physical_page, kv_head, lane / 2,
                                                    page_offset)] = scale;
    }
}

// Consecutive lanes own the two halves of one contiguous G16 group.
// XOR the row into its column so the 32 lanes reading element j of 32
// successive eight-value spans address 32 different shared-memory banks.
template <typename Geometry>
__device__ __forceinline__ void
kv_cache_store_rotated_nvfp4(const float (&values)[8], float* scratch, std::uint8_t* codes,
                             std::uint8_t* scales, int physical_page, int kv_head, int page_offset,
                             int lane) {
#pragma unroll
    for (int r = 0; r < 8; ++r) scratch[32 * r + (lane ^ r)] = values[r];
    __syncwarp();
    float2 pairs[4];
    float largest = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d   = 8 * lane + 2 * j;
        const float x = scratch[d ^ (lane >> 2)];
        const float y = scratch[(d + 1) ^ (lane >> 2)];
        pairs[j]      = make_float2(x, y);
        largest       = fmaxf(largest, fmaxf(fabsf(x), fabsf(y)));
    }
    kv_cache_store_packet_nvfp4<Geometry>(pairs, largest, codes, scales, physical_page, kv_head,
                                          page_offset, lane);
}


template <typename Geometry>
__device__ __forceinline__ void store_rotated_packet(const float (&values)[8], std::uint8_t* codes,
                                                     std::uint8_t* scales, int physical_page,
                                                     int kv_head, int page_offset, int lane) {
    float2 pairs[4];
    float largest = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = values[2 * j], y = values[2 * j + 1];
        pairs[j] = make_float2(x, y);
        largest  = fmaxf(largest, fmaxf(fabsf(x), fabsf(y)));
    }
    kv_cache_store_packet_nvfp4<Geometry>(pairs, largest, codes, scales, physical_page, kv_head,
                                          page_offset, lane);
}

template <typename Geometry, bool Split = false>
__device__ __forceinline__ void kv_cache_append_full_nvfp4_row(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    std::uint8_t* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, int token, int kv_head,
    int physical_page, int page_offset, int lane) {
    if (!Split || blockIdx.y == 0) {
        float values[8];
        load_rotated_packet(k + kv_cache_nvfp4_src_index<Geometry>(kv_head, 0, token), lane,
                            values);
        store_rotated_packet<Geometry>(values, cache_k, scale_k, physical_page, kv_head,
                                       page_offset, lane);
    }
    if (!Split || blockIdx.y == 1) {
        float values[8];
        load_rotated_packet(v + kv_cache_nvfp4_src_index<Geometry>(kv_head, 0, token), lane,
                            values);
        store_rotated_packet<Geometry>(values, cache_v, scale_v, physical_page, kv_head,
                                       page_offset, lane);
    }
}

template <typename Geometry, typename Metadata, bool MultiBatch = false, bool Split = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_nvfp4_kernel(const __nv_bfloat16* __restrict__ k,
                                           const __nv_bfloat16* __restrict__ v,
                                           const std::int32_t* __restrict__ positions,
                                           Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                           std::uint8_t* __restrict__ cache_v,
                                           std::uint8_t* __restrict__ scale_k,
                                           std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * 256 * Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int Warps         = Split ? kKVRotatedSplitWarps : 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int unit              = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units             = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    kv_cache_append_full_nvfp4_row<Geometry, Split>(k, v, cache_k, cache_v, scale_k, scale_v, token,
                                                    kv_head, physical_page,
                                                    position & kPagedKVPageMask, lane);
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__ void kv_cache_append_full_nvfp4_page_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, Metadata metadata,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    std::uint8_t* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int kv_head           = static_cast<int>(blockIdx.y);
    const int base_position     = positions[0];
    const int tile_position =
        (base_position / TokensPerTile + static_cast<int>(blockIdx.x)) * TokensPerTile;
    const int token_begin = max(0, tile_position - base_position);
    const int token_end   = min(tokens, tile_position + TokensPerTile - base_position);
    const int token       = token_begin + warp;
    if (token >= token_end) return;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page  = lane == 0 ? block_table[tile_position >> kPagedKVPageShift] : 0;
    physical_page      = __shfl_sync(FullMask, physical_page, 0);
    const int position = base_position + token;
    kv_cache_append_full_nvfp4_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token,
                                             kv_head, physical_page, position & kPagedKVPageMask,
                                             lane);
}

}
namespace r23 {
inline constexpr int kKVCacheNvfp4HeadDim        = 256;
inline constexpr int kKVCacheNvfp4Group          = 16;
inline constexpr int kKVCacheNvfp4Groups         = 16;
inline constexpr int kKVCacheNvfp4CodeBytes      = 128;
inline constexpr float kKVCacheNvfp4MaxFinite    = 6.0F;
inline constexpr float kKVCacheNvfp4ScaleMinimum = 0x1p-9F;
inline constexpr float kKVCacheNvfp4ScaleMaximum = 448.0F;

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_code_index(int physical_page, int kv_head,
                                                                  int d, int page_offset) {
    return paged_kv_element_offset<kKVCacheNvfp4CodeBytes, Geometry::KVHeads>(
        physical_page, kv_head, page_offset, d >> 1);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_scale_index(int physical_page, int kv_head,
                                                                   int group, int page_offset) {
    return paged_kv_element_offset<kKVCacheNvfp4Groups, Geometry::KVHeads>(physical_page, kv_head,
                                                                           page_offset, group);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_src_index(int kv_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kKVCacheNvfp4HeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(Geometry::KVHeads) * token);
}

struct KVCacheNvfp4QuantizedGroup16 {
    std::uint32_t codes_lo = 0;
    std::uint32_t codes_hi = 0;
    std::uint8_t scale     = 0;
};

__device__ __forceinline__ KVCacheNvfp4QuantizedGroup16
kv_cache_nvfp4_quantize_group16(const float* source) {
    float2 values[8];
    float max_abs = 0.0F;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair] = make_float2(source[2 * pair], source[2 * pair + 1]);
        max_abs      = fmaxf(max_abs, fabsf(values[pair].x));
        max_abs      = fmaxf(max_abs, fabsf(values[pair].y));
    }

    KVCacheNvfp4QuantizedGroup16 result{};
    if (max_abs == 0.0F) return result;

    const float raw_scale = __fdiv_rn(max_abs, kKVCacheNvfp4MaxFinite);
    const float bounded =
        fminf(kKVCacheNvfp4ScaleMaximum, fmaxf(kKVCacheNvfp4ScaleMinimum, raw_scale));
    result.scale                  = __nv_cvt_float_to_fp8(bounded, __NV_SATFINITE, __NV_E4M3);
    const float represented_scale = detail::decode_nvfp4_e4m3(result.scale);
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair].x = __fdiv_rn(values[pair].x, represented_scale);
        values[pair].y = __fdiv_rn(values[pair].y, represented_scale);
    }
    detail::pack_nvfp4_e2m1x16(values, result.codes_lo, result.codes_hi);
    return result;
}

#if NINFERNO_HAS_E2M1_CVT
// A plain reciprocal multiply can turn a halfway case into the next FP4 code.
// Correct the initial quotient with its FMA residual. Near every E2M1 midpoint
// the error after correction is below an FP32 rounding step. For tiny inputs
// the magnitude rounds to FP4 zero regardless, so restore the original sign.
__device__ __forceinline__ float kv_cache_nvfp4_normalize(float x, float scale, float inverse) {
    const float q = __fmul_rn(x, inverse);
    if (!isfinite(q)) return q;
    const float residual = __fmaf_rn(-scale, q, x);
    return copysignf(__fmaf_rn(inverse, residual, q), x);
}
#else
// The scale and every midpoint use at most four significant bits each. Their
// product is exact. Adjacent FP32 inputs differ by more than half an ulp of
// the midpoint after division, so the same comparisons and even ties apply.
__device__ __forceinline__ unsigned kv_cache_nvfp4_round_scaled(float x, float s,
                                                                float negative_zero_limit) {
    const float m       = fabsf(x);
    const unsigned low  = m >= 0.75F * s ? 2U : static_cast<unsigned>(m > 0.25F * s);
    const unsigned mid  = m >= 1.75F * s ? 4U + static_cast<unsigned>(m > 2.5F * s) : 3U;
    const unsigned high = 6U + static_cast<unsigned>(m > 5.0F * s);
    const unsigned code = m >= 3.5F * s ? high : (m > 1.25F * s ? mid : low);
    return code | (x < negative_zero_limit ? 8U : 0U);
}
#endif

__device__ __forceinline__ std::uint32_t
kv_cache_nvfp4_pack_scaled(float2 (&pairs)[4], float represented, [[maybe_unused]] float largest) {
#if NINFERNO_HAS_E2M1_CVT
    const float inverse = __frcp_rn(represented);
#    pragma unroll
    for (auto& pair : pairs) {
        pair.x = kv_cache_nvfp4_normalize(pair.x, represented, inverse);
        pair.y = kv_cache_nvfp4_normalize(pair.y, represented, inverse);
    }
    return detail::pack_nvfp4_e2m1x8(pairs);
#else
    // At very large magnitudes both final distances in the reference may
    // round to the same float, as for infinity. Keep those comparisons.
    if (largest >= 0x1p24F * represented) {
#    pragma unroll
        for (auto& pair : pairs) {
            pair.x = __fdiv_rn(pair.x, represented);
            pair.y = __fdiv_rn(pair.y, represented);
        }
        return detail::pack_nvfp4_e2m1x8(pairs);
    }
    // A quotient rounding to negative zero fails the original x < 0 test.
    // Measure the half-step threshold in units of the smallest subnormal.
    const float negative_zero_limit = -__uint_as_float(static_cast<unsigned>(0.5F * represented));
    std::uint32_t word              = 0;
#    pragma unroll
    for (int j = 0; j < 4; ++j) {
        word |= kv_cache_nvfp4_round_scaled(pairs[j].x, represented, negative_zero_limit)
                << (8 * j);
        word |= kv_cache_nvfp4_round_scaled(pairs[j].y, represented, negative_zero_limit)
                << (8 * j + 4);
    }
    return word;
#endif
}

// One lane holds a consecutive eight-element packet. Its neighbor owns the
// other half of the same G16 scale group.
template <typename Geometry>
__device__ __forceinline__ void
kv_cache_store_packet_nvfp4(float2 (&pairs)[4], float largest, std::uint8_t* codes,
                            std::uint8_t* scales, int physical_page, int kv_head, int page_offset,
                            int lane) {
    largest            = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 1));
    std::uint8_t scale = 0;
    std::uint32_t word = 0;
    if (largest != 0.0F) {
        const float raw = __fdiv_rn(largest, kKVCacheNvfp4MaxFinite);
        const float bounded =
            fminf(kKVCacheNvfp4ScaleMaximum, fmaxf(kKVCacheNvfp4ScaleMinimum, raw));
        scale                   = __nv_cvt_float_to_fp8(bounded, __NV_SATFINITE, __NV_E4M3);
        const float represented = detail::decode_nvfp4_e4m3(scale);
        word                    = kv_cache_nvfp4_pack_scaled(pairs, represented, largest);
    }
    const auto offset =
        kv_cache_nvfp4_code_index<Geometry>(physical_page, kv_head, lane * 8, page_offset);
    store_vec(codes + offset, word);
    if ((lane & 1) == 0) {
        scales[kv_cache_nvfp4_scale_index<Geometry>(physical_page, kv_head, lane / 2,
                                                    page_offset)] = scale;
    }
}

// Consecutive lanes own the two halves of one contiguous G16 group.
// XOR the row into its column so the 32 lanes reading element j of 32
// successive eight-value spans address 32 different shared-memory banks.
template <typename Geometry>
__device__ __forceinline__ void
kv_cache_store_rotated_nvfp4(const float (&values)[8], float* scratch, std::uint8_t* codes,
                             std::uint8_t* scales, int physical_page, int kv_head, int page_offset,
                             int lane) {
#pragma unroll
    for (int r = 0; r < 8; ++r) scratch[32 * r + (lane ^ r)] = values[r];
    __syncwarp();
    float2 pairs[4];
    float largest = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d   = 8 * lane + 2 * j;
        const float x = scratch[d ^ (lane >> 2)];
        const float y = scratch[(d + 1) ^ (lane >> 2)];
        pairs[j]      = make_float2(x, y);
        largest       = fmaxf(largest, fmaxf(fabsf(x), fabsf(y)));
    }
    kv_cache_store_packet_nvfp4<Geometry>(pairs, largest, codes, scales, physical_page, kv_head,
                                          page_offset, lane);
}


template <typename Geometry>
__device__ __forceinline__ void store_rotated_packet(const float (&values)[8], std::uint8_t* codes,
                                                     std::uint8_t* scales, int physical_page,
                                                     int kv_head, int page_offset, int lane) {
    float2 pairs[4];
    float largest = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = values[2 * j], y = values[2 * j + 1];
        pairs[j] = make_float2(x, y);
        largest  = fmaxf(largest, fmaxf(fabsf(x), fabsf(y)));
    }
    kv_cache_store_packet_nvfp4<Geometry>(pairs, largest, codes, scales, physical_page, kv_head,
                                          page_offset, lane);
}

template <typename Geometry, bool Split = false>
__device__ __forceinline__ void kv_cache_append_full_nvfp4_row(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    std::uint8_t* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, int token, int kv_head,
    int physical_page, int page_offset, int lane) {
    if (!Split || blockIdx.y == 0) {
        float values[8];
        load_rotated_packet(k + kv_cache_nvfp4_src_index<Geometry>(kv_head, 0, token), lane,
                            values);
        store_rotated_packet<Geometry>(values, cache_k, scale_k, physical_page, kv_head,
                                       page_offset, lane);
    }
    if (!Split || blockIdx.y == 1) {
        float values[8];
        load_rotated_packet(v + kv_cache_nvfp4_src_index<Geometry>(kv_head, 0, token), lane,
                            values);
        store_rotated_packet<Geometry>(values, cache_v, scale_v, physical_page, kv_head,
                                       page_offset, lane);
    }
}

template <typename Geometry, typename Metadata, bool MultiBatch = false, bool Split = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_nvfp4_kernel(const __nv_bfloat16* __restrict__ k,
                                           const __nv_bfloat16* __restrict__ v,
                                           const std::int32_t* __restrict__ positions,
                                           Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                           std::uint8_t* __restrict__ cache_v,
                                           std::uint8_t* __restrict__ scale_k,
                                           std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * 256 * Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    const int Warps             = Split ? blockDim.x / 32 : 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int unit              = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units             = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    kv_cache_append_full_nvfp4_row<Geometry, Split>(k, v, cache_k, cache_v, scale_k, scale_v, token,
                                                    kv_head, physical_page,
                                                    position & kPagedKVPageMask, lane);
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__ void kv_cache_append_full_nvfp4_page_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, Metadata metadata,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    std::uint8_t* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int kv_head           = static_cast<int>(blockIdx.y);
    const int base_position     = positions[0];
    const int tile_position =
        (base_position / TokensPerTile + static_cast<int>(blockIdx.x)) * TokensPerTile;
    const int token_begin = max(0, tile_position - base_position);
    const int token_end   = min(tokens, tile_position + TokensPerTile - base_position);
    const int token       = token_begin + warp;
    if (token >= token_end) return;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page  = lane == 0 ? block_table[tile_position >> kPagedKVPageShift] : 0;
    physical_page      = __shfl_sync(FullMask, physical_page, 0);
    const int position = base_position + token;
    kv_cache_append_full_nvfp4_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token,
                                             kv_head, physical_page, position & kPagedKVPageMask,
                                             lane);
}

}
using C=std::uint8_t;
bool native;
C fp4(float x){
 const float table[]={0,.5f,1,1.5f,2,3,4,6};
 int best=0;
 for(int i=1;i<8;i++){
   float d=std::abs(std::abs(x)-table[i]),m=std::abs(std::abs(x)-table[best]);
   if(d<m||(d==m&&!(i&1)))best=i;
 }
 return C(best+((native?std::signbit(x):x<0.f)?8:0));
}
template<int H,bool masked>
void trial(int W,int batch,int off){
 using G=KVCacheAppendFullGeometry<H>;using Meta=PagedKVBatchMetadata<masked>;
 int pages=(W+64+batch+63)/64;
 int n=batch*W*H*256,count=batch*pages*64*H;
 Buf<B> k(n+off),v(n+off);Buf<C> ok(count*256+off),ov(count*128),sv(count*16),nk(count*16);
 Buf<__half> sk(count);
 Buf<int> table(batch*pages),rows(batch),valid(batch),pos(W*batch);
 auto x=vals<B>(k.n,4.f),y=vals<B>(v.n,6.f);
 auto gk=blank<C>(ok.n),gn=blank<C>(ok.n),gv=blank<C>(ov.n);
 auto hn=blank<C>(nk.n),hv=blank<C>(sv.n);
 auto hk=blank<__half>(sk.n);
 for(int i=0;i<256;i++){x[i+off]=B(i%2?-0.f:+0.f);y[i+off]=x[i+off];}
 for(int i=256;i<512;i++){x[i+off]=B((i%3-1)*1.e-7f);y[i+off]=B((i%3-1)*2.e-6f);}
 std::vector<int> t(table.n),r(batch),u(batch),p(pos.n);
 for(int i=0;i<batch*pages;i++)t[i]=batch*pages-1-i;
 for(int b=0;b<batch;b++){
   r[b]=(b+1)%batch;u[b]=masked?(b==0?W:b==1?0:W/2):W;
   for(int j=0;j<W;j++){
      int a=62+b+j;p[W*b+j]=a;
      if(j>=u[b])continue;
      int page=t[r[b]*pages+a/64];
      for(int h=0;h<H;h++)for(int key=0;key<2;key++){
        int src=((b*W+j)*H+h)*256+off;
        int dst=((page*H+h)*64+(a%64));
        float val[256];
        for(int i=0;i<256;i++)val[i]=float((key?x:y)[src+i]);
        for(int stride=1;stride<256;stride*=2)for(int i=0;i<256;i++)if(!(i&stride)){
           float l=val[i],r=val[i+stride];val[i]=l+r;val[i+stride]=l-r;
        }
        for(float& a:val)a*=0.0625f;
        if(key){
           float m=0.f;
           for(float f:val)m=std::max(m,std::abs(f));
           hk[dst]=__float2half_rn(m?std::min(65504.f,std::max(0x1p-24f,m/448.f)):0.f);
           float inv=m?1.f/float(hk[dst]):0.f;
           for(int i=0;i<256;i++)gk[dst*256+i+off]=m?__nv_cvt_float_to_fp8(val[i]*inv,__NV_SATFINITE,__NV_E4M3):0;
        }
        for(int g=0;g<16;g++){
           float m=0.f;
           for(int i=g*16;i<(g+1)*16;i++)m=std::max(m,std::abs(val[i]));
           C scale=m?__nv_cvt_float_to_fp8(std::min(448.f,std::max(0x1p-9f,m/6.f)),__NV_SATFINITE,__NV_E4M3):0;
           (key?hn:hv)[dst*16+g]=scale;
           __nv_fp8_e4m3 code;code.__x=scale;float z=float(code);
           for(int i=g*16;i<(g+1)*16;i+=2)(key?gn:gv)[dst*128+i/2]=m?C(fp4(val[i]/z)|(fp4(val[i+1]/z)<<4)):0;
        }
      }
   }
 }
 k.up(x);v.up(y);table.up(t);rows.up(r);valid.up(u);pos.up(p);
 Meta meta{table.p,masked?valid.p:nullptr,rows.p,pages};
 bool split=W*H*batch<=4*sms;
 bool tile=!split&&batch==1&&W>=128&&H==2;
 bool one=W*H*batch<=2*sms;
 for(int variant:{21,22,23}){
   if(variant==23&&!one)continue;
   auto launch=[&](bool cand){
      int warps=split?(variant==23&&cand?1:2):8;
      dim3 grid((W*H+warps-1)/warps,split?2:1,batch);dim3 tiles((W+14)/8,H);
#define KA k.p+off,v.p+off,pos.p,meta,ok.p+off,ov.p,sk.p,sv.p,W
#define NA k.p+off,v.p+off,pos.p,meta,ok.p,ov.p,nk.p,sv.p,W
#define RUN(NS,FT,PARAM) do{ \
 if(tile)NS::kv_cache_append_full_##FT##_page_kernel<G,Meta><<<tiles,256,0,s>>>(PARAM); \
 else if(batch==1){ \
   if(split)NS::kv_cache_append_full_##FT##_kernel<G,Meta,false,true><<<grid,warps*32,0,s>>>(PARAM); \
   else NS::kv_cache_append_full_##FT##_kernel<G,Meta><<<grid,256,0,s>>>(PARAM); \
 }else if(split)NS::kv_cache_append_full_##FT##_kernel<G,Meta,true,true><<<grid,warps*32,0,s>>>(PARAM); \
 else NS::kv_cache_append_full_##FT##_kernel<G,Meta,true><<<grid,256,0,s>>>(PARAM); \
 }while(0)
      if(variant==21){if(cand)RUN(r21,k8v4,KA);else RUN(master,k8v4,KA);}
      else if(cand&&variant==22)RUN(r22,nvfp4,NA);
      else if(cand&&variant==23)RUN(r23,nvfp4,NA);
      else RUN(master,nvfp4,NA);
#undef RUN
#undef KA
#undef NA
   };
   check(launch,[&](bool){
      compare(ok.get(),variant==21?gk:gn);compare(ov.get(),gv);
      if(variant==21)compare(sk.get(),hk);else compare(nk.get(),hn);
      compare(sv.get(),hv);ok.reset();ov.reset();sk.reset();sv.reset();nk.reset();
   });
   auto name="r"+std::to_string(variant);
   bench(name.c_str(),W,batch,H,split?2:tile?0:8,masked+2*off,24,launch);
   ok.reset();ov.reset();sk.reset();sv.reset();nk.reset();
 }
}
template<int H,bool masked>void sweep(){
 for(int W:{1,3,8,16,31,64,127,128,193,256,512,1024})for(int b:{1,3}){
   if(b==1&&masked)continue;
   trial<H,masked>(W,b,0);
   if(W==8||W==128)trial<H,masked>(W,b,1);
 }
}
void run(){
 cudaDeviceProp d;CK(cudaGetDeviceProperties(&d,0));
 native=d.major>=10;
 sweep<2,false>();sweep<2,true>();sweep<4,false>();sweep<4,true>();
}
}


int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");kv::run();CK(cudaStreamDestroy(s));return 0;}
