#include "bench.h"
#include <cuda_pipeline.h>
#include <math_constants.h>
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
namespace ninferno::ops {

// The SIMT linear tiles' partial-tile columns (q*_a16_simt.cuh): on Volta computed on the last live
// column without a per-column branch, elsewhere skipped under the branch.
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH < 75
inline constexpr bool kSimtIdleColumnsOnLastLive = true;
#else
inline constexpr bool kSimtIdleColumnsOnLastLive = false;
#endif

enum class Cache { ca, cg };

// NINFERNO-SPECIAL(arch:sm75): Turing has no cp.async. Its build copies synchronously through
// registers: the copy is complete when it returns, so every commit and wait is empty and a
// pipeline's __syncthreads still orders the copy before the reads. The staging depth a kernel
// chose for latency hiding buys nothing there; correctness is unchanged.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#    define NINFERNO_HAS_CP_ASYNC 0
#else
#    define NINFERNO_HAS_CP_ASYNC 1
#endif

template <int Bytes>
__device__ __forceinline__ void copy_sync(void* smem_dst, const void* gmem_src) {
    if constexpr (Bytes == 16) {
        *static_cast<uint4*>(smem_dst) = *static_cast<const uint4*>(gmem_src);
    } else if constexpr (Bytes == 8) {
        *static_cast<uint2*>(smem_dst) = *static_cast<const uint2*>(gmem_src);
    } else {
        *static_cast<unsigned*>(smem_dst) = *static_cast<const unsigned*>(gmem_src);
    }
}

// The first src_bytes of the chunk from global memory, the rest zero (cp.async's zfill).
template <int Bytes>
__device__ __forceinline__ void copy_sync_zfill(void* smem_dst, const void* gmem_src,
                                                int src_bytes) {
    if (src_bytes >= Bytes) {
        copy_sync<Bytes>(smem_dst, gmem_src);
        return;
    }
    auto* dst       = static_cast<unsigned char*>(smem_dst);
    const auto* src = static_cast<const unsigned char*>(gmem_src);
#pragma unroll
    for (int i = 0; i < Bytes; ++i) dst[i] = i < src_bytes ? src[i] : 0;
}

template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}

template <class V, class T>
__device__ __forceinline__ V load_ldg(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return __ldg(reinterpret_cast<const V*>(ptr));
}

// The 128-byte XOR swizzle of a shared-memory tile of 64 BF16 columns: the eight 16-byte chunks
// of a row are permuted by the row's low three bits, so the rows of an 8x8 fragment fall in
// different banks.
__device__ __forceinline__ int swizzle_128(int row, int column) {
    return (((column >> 3) ^ (row & 7)) << 3) | (column & 7);
}

// Values consecutive BF16 values (a multiple of 8, from a 16-byte aligned address) as BF16x2
// words: one vector load per eight values. ReadOnly loads through the read-only data cache.
template <int Values>
struct Bf16Words {
    static_assert(Values % 8 == 0);
    std::uint32_t words[Values / 2];
};

template <int Values, bool ReadOnly = false, class T>
__device__ __forceinline__ Bf16Words<Values> load_bf16_words(const T* src) {
    static_assert(sizeof(T) == 2);
    Bf16Words<Values> result;
#pragma unroll
    for (int chunk = 0; chunk < Values / 8; ++chunk) {
        const uint4 packed =
            ReadOnly ? load_ldg<uint4>(src + chunk * 8) : load_vec<uint4>(src + chunk * 8);
        result.words[chunk * 4]     = packed.x;
        result.words[chunk * 4 + 1] = packed.y;
        result.words[chunk * 4 + 2] = packed.z;
        result.words[chunk * 4 + 3] = packed.w;
    }
    return result;
}

// The depth of a load ring that keeps about `budget` bytes per lane in flight, `step` bytes per
// step, over `steps` steps: at least one slot, never more slots than steps.
__host__ __device__ constexpr int ring_depth(int budget, int step, int steps) {
    const int depth = budget / step < 1 ? 1 : budget / step;
    return depth > steps ? steps : depth;
}

template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

// A copy past the L1 asks the L2 for the whole 128-byte line (.L2::128B, here and wherever else a
// kernel writes cp.async.cg itself): its neighbours want the rest of it, and the L2 otherwise
// fetches 64 bytes at a time (DECISIONS 278).
template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async(void* smem_dst, const void* gmem_src) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16, "cp_async supports 4, 8, or 16 bytes");
    if constexpr (Policy == Cache::cg)
        static_assert(Bytes == 16, "cp.async.cg requires a 16-byte copy");
#if !NINFERNO_HAS_CP_ASYNC
    copy_sync<Bytes>(smem_dst, gmem_src);
#else
    if constexpr (Policy == Cache::cg) {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "n"(Bytes));
    }
#endif
}

template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async_zfill(void* smem_dst, const void* gmem_src,
                                               int src_bytes) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16,
                  "cp_async_zfill supports 4, 8, or 16 bytes");
    if constexpr (Policy == Cache::cg)
        static_assert(Bytes == 16, "cp.async.cg requires a 16-byte copy");
#if !NINFERNO_HAS_CP_ASYNC
    copy_sync_zfill<Bytes>(smem_dst, gmem_src, src_bytes);
#else
    if constexpr (Policy == Cache::cg) {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "n"(Bytes), "r"(src_bytes));
    }
#endif
}

__device__ __forceinline__ void cp_commit() {
#if NINFERNO_HAS_CP_ASYNC
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    static_assert(Groups >= 0 && Groups <= 7, "cp_wait group count must fit the PTX immediate");
#if NINFERNO_HAS_CP_ASYNC
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups));
#endif
}

template <int Bytes>
__device__ __forceinline__ void pipe_copy(void* smem_dst, const void* gmem_src) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16, "pipe_copy supports 4, 8, or 16 bytes");
    __pipeline_memcpy_async(smem_dst, gmem_src, Bytes);
}

__device__ __forceinline__ void pipe_commit() { __pipeline_commit(); }

template <int Groups>
__device__ __forceinline__ void pipe_wait() {
    static_assert(Groups >= 0 && Groups <= 7, "pipe_wait group count must fit the PTX immediate");
    __pipeline_wait_prior(Groups);
}

} // namespace ninferno::ops
#if defined(__CUDACC__)
#    define NINFERNO_KERNEL_HD __host__ __device__
#else
#    define NINFERNO_KERNEL_HD
#endif

namespace ninferno::ops {

inline constexpr float kLog2E = 1.4426950408889634F;

template <class T>
NINFERNO_KERNEL_HD constexpr T div_up(T x, T d) {
    static_assert(std::is_integral_v<T>, "div_up requires an integral type");
    return x / d + static_cast<T>(x % d != 0);
}

template <class T>
NINFERNO_KERNEL_HD constexpr T round_up(T x, T multiple) {
    static_assert(std::is_integral_v<T>, "round_up requires an integral type");
    return div_up(x, multiple) * multiple;
}

template <auto Alignment, class T>
NINFERNO_KERNEL_HD constexpr T align_up(T x) {
    static_assert(std::is_integral_v<T>, "align_up requires an integral type");
    static_assert(Alignment > 0 && (Alignment & (Alignment - 1)) == 0,
                  "align_up requires a power-of-two alignment");
    constexpr T a = static_cast<T>(Alignment);
    return (x + a - 1) & ~(a - 1);
}

template <int Bits>
NINFERNO_KERNEL_HD constexpr int sign_extend(int x) {
    static_assert(Bits > 0 && Bits < 32, "sign_extend supports bit widths in [1, 31]");
    constexpr int sign = 1 << (Bits - 1);
    return (x ^ sign) - sign;
}

} // namespace ninferno::ops

#undef NINFERNO_KERNEL_HD
namespace ninferno::ops {

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// Fast tanh-based profile; saturation and rounding differ from sigmoid's expf path. tanh.approx is
// sm_75 on: before it (Volta) the fast exponential's form, 1 / (1 + 2^(-x log2 e)), which every
// call of the build takes alike.
__device__ __forceinline__ float sigmoid_approx(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    return __fdividef(1.0F, 1.0F + __expf(-x));
#else
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(0.5F * x));
    return 0.5F * y + 0.5F;
#endif
}

__device__ __forceinline__ float softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// A packed BF16 pair's two values as FP32 bit patterns (a BF16 is the high half of its FP32).
__device__ __forceinline__ void unpack_bf16x2_to_fp32_bits(unsigned packed, unsigned& low,
                                                           unsigned& high) {
    low  = packed << 16;
    high = packed & 0xffff0000U;
}

// Keep flush-to-zero explicit so callers of exp2_approx retain their subnormal behavior.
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

// Finite values saturate to the f16 range (a BF16 V of 65504 or more would round to infinity and
// turn every attention output that reads it into NaN); NaN and infinities pass as they are.
__device__ __forceinline__ std::uint32_t bf16x2_bits_to_f16x2_bits(std::uint32_t bits) {
    const auto in_range = [](float v) { return isfinite(v) ? fminf(fmaxf(v, -65504.0F), 65504.0F) : v; };
    const __half2 converted = __floats2half2_rn(in_range(__uint_as_float(bits << 16)),
                                                in_range(__uint_as_float(bits & 0xffff0000U)));
    return load_vec<std::uint32_t>(&converted);
}

__device__ __forceinline__ int4 bf16x8_bits_to_f16x8_bits(int4 bits) {
    return make_int4(
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.x))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.y))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.z))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.w))));
}

__device__ __forceinline__ float2 bf16x2_to_float2(__nv_bfloat162 value) {
    return __bfloat1622float2(value);
}

__device__ __forceinline__ float2 bf16x2_bits_to_float2(std::uint32_t bits) {
    return bf16x2_to_float2(load_vec<__nv_bfloat162>(&bits));
}

__device__ __forceinline__ void load_bf16x4(float (&values)[4], const __nv_bfloat16* source) {
    // The source must be 8-byte aligned. A built-in vector keeps one 64-bit load;
    // loading a pair-of-pairs struct can scalarize into two 32-bit requests.
    const uint2 packed = load_vec<uint2>(source);
    const float2 low   = bf16x2_bits_to_float2(packed.x);
    const float2 high  = bf16x2_bits_to_float2(packed.y);
    values[0]          = low.x;
    values[1]          = low.y;
    values[2]          = high.x;
    values[3]          = high.y;
}

__device__ __forceinline__ __half2 half2_from_bits(std::uint32_t bits) {
    return load_vec<__half2>(&bits);
}

} // namespace ninferno::ops
namespace ninferno::ops {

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

// Sum over a block of Threads threads (a multiple of 32); `scratch` holds one float per warp. Every
// thread returns the total; the trailing barrier lets the caller reuse `scratch` at once.
template <int Threads>
__device__ __forceinline__ float block_sum(float value, float* scratch) {
    static_assert(Threads % kWarpSize == 0);
    constexpr int kWarps = Threads / kWarpSize;
    const int lane       = threadIdx.x & (kWarpSize - 1);
    const int warp       = threadIdx.x / kWarpSize;
    value                = warp_sum(value);
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) { total += scratch[w]; }
    __syncthreads();
    return total;
}

} // namespace ninferno::ops
namespace ninferno::ops {

// An int32 below 2^22 in magnitude (an int8 dot product of up to 256 terms) as a float, exactly
// what static_cast<float> gives, without the conversion instruction. The W4A8 tile's epilogue
// converted four MMA results per m16n8k32 s8 (a sm_86 build of the superblock codecs: 13878
// I2FP.F32.S32 for 3456 IMMA). A loop of int32 -> float conversions each feeding an FFMA
// (a micro-benchmark) runs 1.25x faster this way on an RTX 3090 (1.53 against 1.91 ms) and the
// same on an RTX 5090. The accumulator starts at kFloatBiasInt, the bits of 1.5 * 2^23, instead of
// 0: the MMA (or dp4a) adds the dot product into its low mantissa bits, and biased_int_to_float
// subtracts 1.5 * 2^23 again, exactly.
inline constexpr int kFloatBiasInt = 0x4B400000;

__device__ __forceinline__ float biased_int_to_float(int biased) {
    return __int_as_float(biased) - 12582912.0F;
}

// Where the biased accumulators pay. Measured against I2FP (prefill A/B, same binary otherwise):
// RTX 4090, 16K tokens: Muse 30B -1 %, Qwen3.8 27B -1.5 %, Gemma 4 31B -8 %; RTX 5080
// (the IADD form) 27B UD-IQ4_XS -2.4 %; RTX 5080 (7K): Qwen3.6 35B-A3B -3.5 %,
// Qwen3.8 -2 %, Gemma 4 31B -1.4 %. The RTX 2080 Ti gains: Qwen3.5 9B Q4_K_M prefill, A B B A in
// one tree, 8K tokens +3.3 %, 2.4K +4.6 %, C = 4 decode even to +6 %. The micro-benchmark's
// x1.25 on the RTX 3090 (an I2FP feeding an FFMA) did not carry over to the kernels on Ada and
// Blackwell, and Ampere has no kernel A/B yet. NINFERNO-SPECIAL(arch:sm75) — list an
// architecture here only with a kernel A/B on it.
// NINFERNO-SPECIAL(arch:sm70): Volta, below sm_80 too, takes it without a kernel A/B of its own.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
inline constexpr bool kBiasedIntAccumulators = true;
#else
inline constexpr bool kBiasedIntAccumulators = false;
#endif

// The value an int8 MMA or dp4a accumulator starts at, and its sum as a float: kFloatBiasInt and
// biased_int_to_float where kBiasedIntAccumulators, else 0 and the plain conversion (I2FP).
__device__ __forceinline__ constexpr int int_accumulator_zero() {
    return kBiasedIntAccumulators ? kFloatBiasInt : 0;
}

__device__ __forceinline__ float int_accumulator_to_float(int c) {
    if constexpr (kBiasedIntAccumulators) {
        return biased_int_to_float(c);
    } else {
        return static_cast<float>(c);
    }
}

// Before sm_75 (Volta) there is no ldmatrix and none of the MMA shapes this header issues (Volta's
// one shape, m8n8k4, splits the warp into quad-pairs with fragments unlike every later shape). The
// sm_70 build keeps the sm_80 fragments and computes them without tensor cores: an ldmatrix is a
// shuffle of the row addresses and a shared load per lane, the f16 / bf16 / tf32 products FP32
// FMAs over warp shuffles of the operands, the s8 products dp4a. Every lane of the warp takes
// part, as in the instruction each replaces; the sums are the MMA's or exacter (FP32 operands and
// accumulation throughout, BF16 at full range).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#    define NINFERNO_FMA_MMA 1
#else
#    define NINFERNO_FMA_MMA 0
#endif

#if NINFERNO_FMA_MMA
__device__ __forceinline__ unsigned shared_load_b32(unsigned addr) {
    unsigned v;
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
    return v;
}

__device__ __forceinline__ unsigned shared_load_b16(unsigned addr) {
    unsigned short v;
    asm volatile("ld.shared.b16 %0, [%1];\n" : "=h"(v) : "r"(addr));
    return v;
}

// Matrix m of an ldmatrix: lanes 8m..8m+7 hold its row addresses; lane (g, t) = (lane / 4,
// lane % 4) receives row g's b16 elements 2t and 2t + 1.
__device__ __forceinline__ unsigned ldmatrix_fma(unsigned addr, int m) {
    const int lane = threadIdx.x & 31;
    return shared_load_b32(__shfl_sync(0xffffffffU, addr, m * 8 + (lane >> 2)) + (lane & 3) * 4);
}

// The transposed form: lane (g, t) receives element g of rows 2t (low half) and 2t + 1.
__device__ __forceinline__ unsigned ldmatrix_t_fma(unsigned addr, int m) {
    const int lane     = threadIdx.x & 31;
    const int row      = m * 8 + 2 * (lane & 3);
    const unsigned col = (lane >> 2) * 2;
    const unsigned r0  = __shfl_sync(0xffffffffU, addr, row);
    const unsigned r1  = __shfl_sync(0xffffffffU, addr, row + 1);
    return shared_load_b16(r0 + col) | (shared_load_b16(r1 + col) << 16);
}
#endif

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
#if NINFERNO_FMA_MMA
    r0 = ldmatrix_fma(addr, 0);
    r1 = ldmatrix_fma(addr, 1);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
#if NINFERNO_FMA_MMA
    r0 = ldmatrix_fma(addr, 0);
    r1 = ldmatrix_fma(addr, 1);
    r2 = ldmatrix_fma(addr, 2);
    r3 = ldmatrix_fma(addr, 3);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x2_t(unsigned& r0, unsigned& r1, unsigned addr) {
#if NINFERNO_FMA_MMA
    r0 = ldmatrix_t_fma(addr, 0);
    r1 = ldmatrix_t_fma(addr, 1);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2,
                                              unsigned& r3, unsigned addr) {
#if NINFERNO_FMA_MMA
    r0 = ldmatrix_t_fma(addr, 0);
    r1 = ldmatrix_t_fma(addr, 1);
    r2 = ldmatrix_t_fma(addr, 2);
    r3 = ldmatrix_t_fma(addr, 3);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#endif
}

// An 8x8 b16 matrix held as an MMA fragment (lane (g, t) = (lane / 4, lane % 4) holds row g's
// elements 2t and 2t + 1, the low half first) transposed in registers: lane (g, t) receives
// elements g of rows 2t (low half) and 2t + 1, the fragment of the transpose. From sm_75 one
// movmatrix; Volta reads the two elements from their lanes.
__device__ __forceinline__ unsigned movmatrix_trans(unsigned value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    const int lane      = threadIdx.x & 31;
    const int source    = 8 * (lane & 3) + ((lane >> 3) & 3); // row 2t, the lane of column g
    const unsigned row0 = __shfl_sync(0xffffffffU, value, source);
    const unsigned row1 = __shfl_sync(0xffffffffU, value, source + 4);
    return __byte_perm(row0, row1, ((lane >> 2) & 1) != 0 ? 0x7632U : 0x5410U);
#else
    unsigned out;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(out) : "r"(value));
    return out;
#endif
}

#if NINFERNO_FMA_MMA
// The m16n8k16 product of 16-bit operands in FP32 FMAs. Lane (g, t) holds A[g][2t..2t+1] (a0),
// A[g + 8][2t..2t+1] (a1), A[g][2t+8..2t+9] (a2), A[g + 8][2t+8..2t+9] (a3), B[2t..2t+1][g] (b0),
// B[2t+8..2t+9][g] (b1), and C[g][2t + j] / C[g + 8][2t + j]; `pair` turns a register into its two
// values (the lower index in the low half).
template <class Pair>
__device__ __forceinline__ void mma_k16_fma(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                            unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                            unsigned b1, Pair pair) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#    pragma unroll
    for (int kp = 0; kp < 8; ++kp) { // k = 2 kp + h, held by lanes of column group kp % 4
        const int src_a  = g * 4 + (kp & 3);
        const float2 lo  = pair(__shfl_sync(0xffffffffU, kp < 4 ? a0 : a2, src_a));
        const float2 hi  = pair(__shfl_sync(0xffffffffU, kp < 4 ? a1 : a3, src_a));
        const float2 bj0 = pair(__shfl_sync(0xffffffffU, kp < 4 ? b0 : b1, (2 * t) * 4 + (kp & 3)));
        const float2 bj1 =
            pair(__shfl_sync(0xffffffffU, kp < 4 ? b0 : b1, (2 * t + 1) * 4 + (kp & 3)));
        c0 = fmaf(lo.y, bj0.y, fmaf(lo.x, bj0.x, c0));
        c1 = fmaf(lo.y, bj1.y, fmaf(lo.x, bj1.x, c1));
        c2 = fmaf(hi.y, bj0.y, fmaf(hi.x, bj0.x, c2));
        c3 = fmaf(hi.y, bj1.y, fmaf(hi.x, bj1.x, c3));
    }
}

__device__ __forceinline__ float2 f16x2_pair(unsigned v) {
    return __half22float2(*reinterpret_cast<const __half2*>(&v));
}

__device__ __forceinline__ float2 bf16x2_pair(unsigned v) {
    return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000U));
}

// The emulated products are called, not inlined: ~100 instructions per MMA unrolled into every
// tile multiplied the sm_70 build's code (ptxas past 3 GB per generic GEMM translation unit). The
// operands travel in registers (float4 / uint4 / uint2 by value); the call costs a few moves.
static __device__ __noinline__ float4 mma_f16_fma_call(float4 c, uint4 a, uint2 b) {
    mma_k16_fma(c.x, c.y, c.z, c.w, a.x, a.y, a.z, a.w, b.x, b.y, f16x2_pair);
    return c;
}

static __device__ __noinline__ float4 mma_bf16_fma_call(float4 c, uint4 a, uint2 b) {
    mma_k16_fma(c.x, c.y, c.z, c.w, a.x, a.y, a.z, a.w, b.x, b.y, bf16x2_pair);
    return c;
}

// The s8 m16n8k32 (kChunks 8) or m16n8k16 (kChunks 4) product in dp4a: lane (g, t) holds
// A[g][4t..4t+3] (a0), A[g + 8][4t..4t+3] (a1), their k + 16 quads in a2 / a3, B[4t..4t+3][g]
// (b0) and B[4t+16..4t+19][g] (b1); C as in the f16 form. Integer and exact, as the MMA.
template <int kChunks>
__device__ __forceinline__ void mma_s8_dp4a(int& c0, int& c1, int& c2, int& c3, unsigned a0,
                                            unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                            unsigned b1) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#    pragma unroll
    for (int q = 0; q < kChunks; ++q) {
        const int src_a = g * 4 + (q & 3);
        const int ag    = static_cast<int>(__shfl_sync(0xffffffffU, q < 4 ? a0 : a2, src_a));
        const int ag8   = static_cast<int>(__shfl_sync(0xffffffffU, q < 4 ? a1 : a3, src_a));
        const int bn0 =
            static_cast<int>(__shfl_sync(0xffffffffU, q < 4 ? b0 : b1, (2 * t) * 4 + (q & 3)));
        const int bn1 =
            static_cast<int>(__shfl_sync(0xffffffffU, q < 4 ? b0 : b1, (2 * t + 1) * 4 + (q & 3)));
        c0 = __dp4a(ag, bn0, c0);
        c1 = __dp4a(ag, bn1, c1);
        c2 = __dp4a(ag8, bn0, c2);
        c3 = __dp4a(ag8, bn1, c3);
    }
}

template <int kChunks>
static __device__ __noinline__ int4 mma_s8_dp4a_call(int4 c, uint4 a, uint2 b) {
    mma_s8_dp4a<kChunks>(c.x, c.y, c.z, c.w, a.x, a.y, a.z, a.w, b.x, b.y);
    return c;
}

__device__ __forceinline__ void mma_fma_store(float& c0, float& c1, float& c2, float& c3,
                                              float4 r) {
    c0 = r.x, c1 = r.y, c2 = r.z, c3 = r.w;
}
#endif

// NINFERNO-SPECIAL(arch:sm75): Turing's tensor cores take f16 at m16n8k8 and s8 at m8n8k16 only.
// Its build composes the sm_80 shapes from those, fragment for fragment: a m16n8k16 A fragment's
// {a0, a1} are the k 0-7 half of a m16n8k8 fragment and {a2, a3} the k 8-15 half (B: b0, b1), so
// two m16n8k8 give the same sums; a s8 m16n8k32 is four m8n8k16 (rows g / g + 8 by k halves),
// integer and exact. BF16 has no Turing MMA: its operands are rounded to f16 (8 mantissa bits fit
// f16's 10; magnitudes saturate at 65504, below 2^-14 they turn subnormal), the form llama.cpp
// computes on Turing. Accumulation stays FP32.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
#    define NINFERNO_SM75_MMA 1
#else
#    define NINFERNO_SM75_MMA 0
#endif

// NINFERNO-SPECIAL(arch:sm70): Volta's tensor cores take one shape, mma.m8n8k4 with f16 operands.
// The warp runs four independent products, one per quad-pair (lanes 4q .. 4q + 3 and
// 16 + 4q .. 16 + 4q + 3): each lane holds one row of its quad-pair's A (row lane % 4, + 4 for the
// high lanes; a0 = k 0, 1 and a1 = k 2, 3) and one column of its B (the same index; b0 = k 0, 1,
// b1 = k 2, 3); the FP32 accumulator c[i] is row (lane & 1) + (i & 2) (+ 4 for the high lanes),
// column (i & 4) + (lane & 2) + (i & 1) (PTX ISA, mma.m8n8k4 fragments). Kernels with their own
// Volta fragment layout issue it (generic_tiled.cuh); the sm_80 fragments above stay on FMAs.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#    define NINFERNO_HMMA884 1
#else
#    define NINFERNO_HMMA884 0
#endif

#if NINFERNO_HMMA884
__device__ __forceinline__ void mma_m8n8k4_f16(float (&c)[8], unsigned a0, unsigned a1, unsigned b0,
                                               unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
                   "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// The same product with B row-major: each lane holds row lane % 4 of its quad-pair's B, columns
// 0..3 (low lanes) or 4..7 (high lanes); b0 = columns 0, 1 and b1 = 2, 3 (PTX ISA, mma.m8n8k4).
__device__ __forceinline__ void mma_m8n8k4_f16_row_b(float (&c)[8], unsigned a0, unsigned a1,
                                                     unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
                   "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

#if NINFERNO_SM75_MMA
__device__ __forceinline__ void mma_f16_k8(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                           unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void mma_s8_m8(int& c0, int& c1, unsigned a, unsigned b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1)
                 : "r"(a), "r"(b));
}
#endif

// A finite bf16 value saturated to the f16 range; NaN and infinities pass as they are, as the
// bf16 MMA would carry them (fmaxf would turn a NaN into the lower bound).
__device__ __forceinline__ float bf16_value_in_f16_range(float v) {
    constexpr float kMax = 65504.0F;
    return isfinite(v) ? fminf(fmaxf(v, -kMax), kMax) : v;
}

// A bf16x2 register as f16x2, finite values saturated to the f16 range.
__device__ __forceinline__ unsigned bf16x2_to_f16x2(unsigned v) {
    const float lo  = bf16_value_in_f16_range(__uint_as_float(v << 16));
    const float hi  = bf16_value_in_f16_range(__uint_as_float(v & 0xffff0000U));
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ void mma_f16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                        unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1) {
#if NINFERNO_FMA_MMA
    mma_fma_store(c0, c1, c2, c3,
                  mma_f16_fma_call(make_float4(c0, c1, c2, c3), make_uint4(a0, a1, a2, a3),
                                   make_uint2(b0, b1)));
#elif NINFERNO_SM75_MMA
    mma_f16_k8(c0, c1, c2, c3, a0, a1, b0);
    mma_f16_k8(c0, c1, c2, c3, a2, a3, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                         unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
#if NINFERNO_FMA_MMA
    mma_fma_store(c0, c1, c2, c3,
                  mma_bf16_fma_call(make_float4(c0, c1, c2, c3), make_uint4(a0, a1, a2, a3),
                                    make_uint2(b0, b1)));
#elif NINFERNO_SM75_MMA
    mma_f16(c0, c1, c2, c3, bf16x2_to_f16x2(a0), bf16x2_to_f16x2(a1), bf16x2_to_f16x2(a2),
            bf16x2_to_f16x2(a3), bf16x2_to_f16x2(b0), bf16x2_to_f16x2(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// mma_bf16 for operands that leave the f16 range. On every build but Turing it is mma_bf16. On
// Turing the f16 conversion flushes magnitudes below 2^-24 to zero and saturates above 65504;
// operands scaled by accumulated decays (a per-channel decay prefix can reach 2^-100) vanish.
// NINFERNO-SPECIAL(arch:sm75): Turing computes the m16n8k16 product in FP32 FMAs over the warp's
// fragments instead. Lane (g, t) = (lane / 4, lane % 4) holds A[g][2t..2t+1] (a0),
// A[g + 8][2t..2t+1] (a1), A[g][2t+8..2t+9] (a2), A[g + 8][2t+8..2t+9] (a3), B[2t..2t+1][g] (b0),
// B[2t+8..2t+9][g] (b1), and C[g][2t + j] / C[g + 8][2t + j]. The low half of a bf16x2 register is
// the lower index. Every lane of the warp takes part, as in the MMA it replaces.
__device__ __forceinline__ void mma_bf16_full_range(float& c0, float& c1, float& c2, float& c3,
                                                    unsigned a0, unsigned a1, unsigned a2,
                                                    unsigned a3, unsigned b0, unsigned b1) {
#if NINFERNO_FMA_MMA
    mma_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
#elif NINFERNO_SM75_MMA
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const auto half = [](unsigned v, int h) {
        return __uint_as_float(h == 0 ? v << 16 : v & 0xffff0000U);
    };
#    pragma unroll
    for (int kp = 0; kp < 8; ++kp) { // k = 2 kp + h, held by lanes of column group kp % 4
        const int src_a    = g * 4 + (kp & 3);
        const unsigned lo  = __shfl_sync(0xffffffffU, kp < 4 ? a0 : a2, src_a);
        const unsigned hi  = __shfl_sync(0xffffffffU, kp < 4 ? a1 : a3, src_a);
        const unsigned bj0 = __shfl_sync(0xffffffffU, kp < 4 ? b0 : b1, (2 * t) * 4 + (kp & 3));
        const unsigned bj1 = __shfl_sync(0xffffffffU, kp < 4 ? b0 : b1, (2 * t + 1) * 4 + (kp & 3));
#    pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float a_lo = half(lo, h), a_hi = half(hi, h);
            c0 = fmaf(a_lo, half(bj0, h), c0);
            c1 = fmaf(a_lo, half(bj1, h), c1);
            c2 = fmaf(a_hi, half(bj0, h), c2);
            c3 = fmaf(a_hi, half(bj1, h), c3);
        }
    }
#else
    mma_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
#endif
}

// An A fragment a warp multiplies by many B fragments (attention's Q and P) converted once:
// mma_a_bf16 is a bf16x2 register as this build's BF16 MMA reads it, and mma_bf16_prepared takes A
// so prepared and B as bf16x2. The sums are those of mma_bf16 on the unconverted A.
// NINFERNO-SPECIAL(arch:sm75): only Turing converts (to f16, as mma_bf16 does on every call; A is
// four of the six registers, so a Q fragment reused over a whole key tile converted per MMA cost
// most of the conversion); every other build passes the register through.
__device__ __forceinline__ unsigned mma_a_bf16(unsigned v) {
#if NINFERNO_SM75_MMA
    return bf16x2_to_f16x2(v);
#else
    return v;
#endif
}

__device__ __forceinline__ void mma_bf16_prepared(float& c0, float& c1, float& c2, float& c3,
                                                  unsigned a0, unsigned a1, unsigned a2,
                                                  unsigned a3, unsigned b0, unsigned b1) {
#if NINFERNO_SM75_MMA
    mma_f16(c0, c1, c2, c3, a0, a1, a2, a3, bf16x2_to_f16x2(b0), bf16x2_to_f16x2(b1));
#else
    mma_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
#endif
}

// mma_bf16_staged takes A prepared (mma_a_bf16) and B from a tile staged once in this build's
// BF16 MMA form, for every MMA that reads it. The sums are those of mma_bf16 on the unconverted
// operands. NINFERNO-SPECIAL(arch:sm75): Turing stages B as f16 (bf16x2_to_f16x2, the conversion
// mma_bf16 makes on every call: a K or V tile read by every warp row and k step was converted per
// MMA, two of its six registers) and runs the f16 MMA on it; every other build stages BF16.
__device__ __forceinline__ void mma_bf16_staged(float& c0, float& c1, float& c2, float& c3,
                                                unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                unsigned b0, unsigned b1) {
#if NINFERNO_SM75_MMA
    mma_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
#else
    mma_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
#endif
}

// Same shape as mma_f16 but with an FP16 accumulator: two result registers
// instead of four, and twice the arithmetic throughput of the f32-accumulate
// form on sm_120a (502.9 vs 253.4 TFLOP/s measured on an RTX 5090). The narrow
// accumulator carries about ten bits of mantissa, so callers must fold it into
// a wider running sum instead of carrying it across a long contraction.
__device__ __forceinline__ void mma_f16_acc16(unsigned& c0, unsigned& c1, unsigned a0, unsigned a1,
                                              unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if NINFERNO_FMA_MMA
    // c0 = C[g][2t..2t+1] and c1 = C[g + 8][2t..2t+1] as f16x2, summed in FP32 and rounded once.
    const float2 top0 = f16x2_pair(c0), bottom0 = f16x2_pair(c1);
    const float4 r   = mma_f16_fma_call(make_float4(top0.x, top0.y, bottom0.x, bottom0.y),
                                        make_uint4(a0, a1, a2, a3), make_uint2(b0, b1));
    const float2 top = make_float2(r.x, r.y), bottom = make_float2(r.z, r.w);
    const __half2 t2 = __floats2half2_rn(top.x, top.y);
    const __half2 b2 = __floats2half2_rn(bottom.x, bottom.y);
    c0               = *reinterpret_cast<const unsigned*>(&t2);
    c1               = *reinterpret_cast<const unsigned*>(&b2);
#elif NINFERNO_SM75_MMA
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
                 : "+r"(c0), "+r"(c1)
                 : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
                 : "+r"(c0), "+r"(c1)
                 : "r"(a2), "r"(a3), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1,
                                       unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if NINFERNO_FMA_MMA
    const int4 r = mma_s8_dp4a_call<8>(make_int4(c0, c1, c2, c3), make_uint4(a0, a1, a2, a3),
                                       make_uint2(b0, b1));
    c0 = r.x, c1 = r.y, c2 = r.z, c3 = r.w;
#elif NINFERNO_SM75_MMA
    mma_s8_m8(c0, c1, a0, b0);
    mma_s8_m8(c0, c1, a2, b1);
    mma_s8_m8(c2, c3, a1, b0);
    mma_s8_m8(c2, c3, a3, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_s8_k16(int& c0, int& c1, int& c2, int& c3, unsigned a0,
                                           unsigned a1, unsigned b0) {
#if NINFERNO_FMA_MMA
    const int4 r = mma_s8_dp4a_call<4>(make_int4(c0, c1, c2, c3), make_uint4(a0, a1, 0U, 0U),
                                       make_uint2(b0, 0U));
    c0 = r.x, c1 = r.y, c2 = r.z, c3 = r.w;
#elif NINFERNO_SM75_MMA
    mma_s8_m8(c0, c1, a0, b0);
    mma_s8_m8(c2, c3, a1, b0);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(b0));
#endif
}

// NVFP4 block-scaled MMA is the one instruction family in this header Blackwell added: sm_89
// (Ada) lacks kind::mxf4nvf4 and kind::f8f6f4. On a non-120a device pass the NVFP4 wrapper is
// not defined at all — nvcc evaluates a function-body static_assert in an uninstantiated
// __forceinline__ device function, so an #else with an assert fires from a TU that merely
// includes the header. TUs that call it ship only in 120a builds (the nvfp4/ source filter);
// an Ada TU referencing it therefore fails at compile with "identifier not found", which names
// the site.
//
// The block-scaled kinds exist only on the architecture- and family-specific targets of consumer
// Blackwell (sm_120a, sm_121a, sm_120f), which nvcc marks with __CUDA_ARCH_FAMILY_SPECIFIC__ (1200
// for sm_120a and sm_120f, 1210 for sm_121a); a plain sm_120 or a later generation's plain
// target compiles the portable forms instead.
#if defined(__CUDA_ARCH__) && NINFERNO_ARCH_FAMILY_SPECIFIC >= 1200 &&                             \
    NINFERNO_ARCH_FAMILY_SPECIFIC < 1300
#    define NINFERNO_SM120_BLOCK_SCALED_MMA 1
#else
#    define NINFERNO_SM120_BLOCK_SCALED_MMA 0
#endif
#if !defined(__CUDA_ARCH__) || NINFERNO_SM120_BLOCK_SCALED_MMA
#    define NINFERNO_HAS_NVFP4_MMA 1
#else
#define NINFERNO_HAS_NVFP4_MMA 0
#endif

// FP8 E4M3 x E4M3 -> FP32. NINFERNO-SPECIAL(arch:sm120): on consumer Blackwell the block-scaled
// form avoids the plain form's half-rate FP32 accumulation; UE8M0 0x7f is exactly 1, so it computes
// the raw E4M3 dot product and callers keep their row scales in FP32 after the MMA. From sm_89 the
// un-prefixed m16n8k32 spelling is the same product (probe-verified on an RTX 4090, CUDA 13.1).
// Before sm_89 there is no E4M3 MMA and the product is emulated below. The FP8 KV storages score
// through it on every card; the FP8-activation linear routes still require
// DeviceFeatures::mma_fp8 (fp8_a8_allowed), where the A16 routes are faster than the emulation.
__device__ __forceinline__ void mma_fp8_e4m3(float& c0, float& c1, float& c2, float& c3,
                                             unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned b0, unsigned b1) {
#if NINFERNO_SM120_BLOCK_SCALED_MMA
    constexpr unsigned kUnitScale8          = 0x7Fu;
    constexpr unsigned short kScaleBlockId  = 0;
    constexpr unsigned short kScaleThreadId = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                 "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kUnitScale8),
                   "h"(kScaleBlockId), "h"(kScaleThreadId), "r"(kUnitScale8), "h"(kScaleBlockId),
                   "h"(kScaleThreadId));
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    // Below sm_89 the same product runs as two FP16 m16n8k16 MMAs (mma_f16 carries the sm_75 and
    // FMA forms). An E4M3 code is exact in FP16: its sign to bit 15 and its seven exponent and
    // mantissa bits one place down give the code's value times 2^-8, normals and subnormals alike,
    // so every product is exact and 2^-16 too small, and the sum is FP32 as on sm_89. Slots
    // (2t, 2t+1) of an FP16 fragment take the real k (4t, 4t+1) of an E4M3 register and slots
    // (2t+8, 2t+9) take (4t+2, 4t+3); A and B are permuted alike, so the dot product is the same.
    const auto low = [](unsigned x) {
        const unsigned h = __byte_perm(x, 0u, 0x1404);
        return (h & 0x80008000u) | ((h >> 1) & 0x3f803f80u);
    };
    const auto high = [](unsigned x) {
        const unsigned h = __byte_perm(x, 0u, 0x3424);
        return (h & 0x80008000u) | ((h >> 1) & 0x3f803f80u);
    };
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mma_f16(d0, d1, d2, d3, low(a0), low(a1), high(a0), high(a1), low(b0), high(b0));
    mma_f16(d0, d1, d2, d3, low(a2), low(a3), high(a2), high(a3), low(b1), high(b1));
    c0 = fmaf(d0, 65536.0f, c0);
    c1 = fmaf(d1, 65536.0f, c1);
    c2 = fmaf(d2, 65536.0f, c2);
    c3 = fmaf(d3, 65536.0f, c3);
#endif
}

__device__ __forceinline__ void mma_tf32_bits(float& c0, float& c1, float& c2, float& c3,
                                              unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned b0, unsigned b1) {
#if NINFERNO_SM75_MMA || NINFERNO_FMA_MMA
    // No TF32 MMA before sm_80: the m16n8k8 product in FP32 FMAs over the warp's fragments.
    // Lane (g, t) = (lane / 4, lane % 4) holds A[g][t] (a0), A[g + 8][t] (a1), A[g][t + 4] (a2),
    // A[g + 8][t + 4] (a3), B[t][g] (b0), B[t + 4][g] (b1), and C[g][2t + j] / C[g + 8][2t + j].
    // The operands keep all FP32 bits (TF32 would drop 13 of them): at least as exact.
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#    pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int src_a  = g * 4 + (k & 3);
        const float a_lo = __uint_as_float(__shfl_sync(0xffffffffU, k < 4 ? a0 : a2, src_a));
        const float a_hi = __uint_as_float(__shfl_sync(0xffffffffU, k < 4 ? a1 : a3, src_a));
#    pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = 2 * t + j;
            const float b =
                __uint_as_float(__shfl_sync(0xffffffffU, k < 4 ? b0 : b1, n * 4 + (k & 3)));
            if (j == 0) {
                c0 = fmaf(a_lo, b, c0);
                c2 = fmaf(a_hi, b, c2);
            } else {
                c1 = fmaf(a_lo, b, c1);
                c3 = fmaf(a_hi, b, c3);
            }
        }
    }
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_tf32(float& c0, float& c1, float& c2, float& c3, float a0,
                                         float a1, float a2, float a3, float b0, float b1) {
    mma_tf32_bits(c0, c1, c2, c3, __float_as_uint(a0), __float_as_uint(a1), __float_as_uint(a2),
                  __float_as_uint(a3), __float_as_uint(b0), __float_as_uint(b1));
}

#if NINFERNO_HAS_NVFP4_MMA
__device__ __forceinline__ void mma_nvfp4_e4m3(float& c0, float& c1, float& c2, float& c3,
                                               unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                               unsigned b0, unsigned b1, unsigned sfa,
                                               unsigned sfb) {
    constexpr unsigned short kScaleBlockId  = 0;
    constexpr unsigned short kScaleThreadId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
                 "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, "
                 "{%4,%5,%6,%7}, "
                 "{%8,%9}, "
                 "{%0,%1,%2,%3}, "
                 "{%10}, "
                 "{%11,%12}, "
                 "{%13}, "
                 "{%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa),
                   "h"(kScaleBlockId), "h"(kScaleThreadId), "r"(sfb), "h"(kScaleBlockId),
                   "h"(kScaleThreadId));
}

// E4M3 (A, row) x E2M1 (B, col; each code in bits 2..5 of its byte) -> FP32 with one UE8M0 scale
// per row of A and per column of B over the k32 step: D += (A * 2^(sfa - 127)) (B * 2^(sfb - 127)).
// Byte `Byte` of sfa / sfb holds the step's scales (so one register carries four steps); lanes
// with lane % 4 == 0 give row g of A and column g of B, lane % 4 == 1 row g + 8 of A (thread-id 0;
// probe-verified on an RTX 5090, CUDA 13.2).
template <int Byte>
__device__ __forceinline__ void
mma_mxf8_e4m3_e2m1(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                   unsigned a2, unsigned a3, unsigned b0, unsigned b1, unsigned sfa, unsigned sfb) {
    static_assert(Byte >= 0 && Byte < 4);
    constexpr unsigned short kByte     = Byte;
    constexpr unsigned short kThreadId = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                 "m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(kByte),
                   "h"(kThreadId), "r"(sfb), "h"(kByte), "h"(kThreadId));
}
#endif

} // namespace ninferno::ops
namespace ninferno::ops::detail {


// Grouped scores already include attention_scale; tiled scores fold it into exp2.
__device__ __forceinline__ float causal_exp_difference(float score, float maximum, float scale) {
    return exp2_approx((score - maximum) * scale);
}

__device__ __forceinline__ float causal_exp_scaled(float score, float scaled_maximum, float scale) {
    return exp2_approx(__fmaf_rn(score, scale, -scaled_maximum));
}

// A running row's rescale when its maximum moves from `previous` to the one `scaled_maximum` is,
// scaled (__fmul_rn(maximum, scale): rounded on its own, never contracted into an FMA): exactly 1
// while the maximum holds (#1324). A row with no key yet: a caller that pins its scaled maximum to
// 0 gets 0 for a `previous` of -inf; one that does not (the packed kernel's padding rows, never
// stored) gets NaN, as the FMA did. An FMA of previous * scale - scaled_maximum returned the
// rounding residual of the product there instead of 0, and every key tile multiplied the row's sum
// and accumulators by that 2^residual, of one sign along the row, so it compounded over a long row.
__device__ __forceinline__ float causal_rescale(float previous, float scaled_maximum, float scale) {
    return exp2_approx(__fmul_rn(previous, scale) - scaled_maximum);
}

} // namespace ninferno::ops::detail
using namespace ninferno::ops;
namespace ring {
inline constexpr int kContextQueryHeadDim  = 128;
inline constexpr int kContextQueryQHeads   = 32;
inline constexpr int kContextQueryKVHeads  = 8;

// The compile-time head geometry of a context-query profile: the head width and the query and
// key/value head counts (the GQA group is their ratio). A CTA holds every query row of one
// key/value head (Tokens x Group rows, 16 to a warp).
template <int HeadDim, int QHeads, int KVHeads>
struct ContextQueryGeometry {
    static constexpr int D     = HeadDim;
    static constexpr int Hq    = QHeads;
    static constexpr int Hkv   = KVHeads;
    static constexpr int Group = QHeads / KVHeads;
    static_assert(HeadDim == 64 || HeadDim == 128);
    static_assert(QHeads % KVHeads == 0);
};
// The DFlash drafters of Qwen, Gemma 4 and Muse Glimmer (D128, 32/8), and gpt-oss's (D64, 64/8).
using ContextQueryD128 =
    ContextQueryGeometry<kContextQueryHeadDim, kContextQueryQHeads, kContextQueryKVHeads>;
using ContextQueryD64 = ContextQueryGeometry<64, 64, 8>;
// Qwen4-35B-A3B's DFlash2 drafter (D128, 16/2: group 8).
using ContextQueryD128G8 = ContextQueryGeometry<128, 16, 2>;

template <class Geo, int Tokens>
inline constexpr int kContextQueryWarps = (Tokens * Geo::Group + 15) / 16;

template <class Geo = ContextQueryD128>
__device__ __forceinline__ std::int64_t context_query_q_index(int q_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(Geo::D) *
               (static_cast<std::int64_t>(q_head) + static_cast<std::int64_t>(Geo::Hq) * token);
}

template <class Geo = ContextQueryD128>
__device__ __forceinline__ std::int64_t context_query_query_kv_index(int kv_head, int d,
                                                                     int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(Geo::D) *
               (static_cast<std::int64_t>(kv_head) + static_cast<std::int64_t>(Geo::Hkv) * token);
}

template <int Tokens, class Geo = ContextQueryD128>
__device__ __forceinline__ std::int64_t context_query_partial_index(int q_head, int d, int token,
                                                                    int split) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(Geo::D) *
               (static_cast<std::int64_t>(q_head) +
                static_cast<std::int64_t>(Geo::Hq) *
                    (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(Tokens) * split));
}

template <int Tokens, class Geo = ContextQueryD128>
__device__ __forceinline__ std::int64_t context_query_stat_index(int q_head, int token, int split) {
    return static_cast<std::int64_t>(q_head) +
           static_cast<std::int64_t>(Geo::Hq) *
               (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(Tokens) * split);
}

inline constexpr std::int32_t kSlidingWindowMaxSplits = 32;

enum class SlidingWindowAttentionRoute {
    Direct,
    SplitKv,
};

// The key tile: 32 rows, or 64 when a CTA's Tokens x group query rows exceed 64 (group 8 above 8
// query columns: D64 64/8 and D128 16/2), staged over the two operand tiles (context_query.cuh:
// Br <= 2 x KeyBlock).
[[nodiscard]] constexpr int sliding_window_key_block(int group, int tokens) {
    return tokens * group > 64 ? 64 : 32;
}

// The route (direct or split) depends on the window, the query width, the batch and the envelope,
// not on the head geometry: the profiles of one window share their graph topology classes. The
// key tile and so the split count follow the geometry.
struct SlidingWindowAttentionPlan {
    SlidingWindowAttentionRoute route;
    std::int32_t tokens;
    std::int32_t key_block;
    std::int32_t reduce_warps;
    std::int32_t split_capacity;
    std::int32_t max_context;
    std::int32_t window;
};

[[nodiscard]] constexpr std::uint32_t sliding_window_direct_context(std::uint32_t window,
                                                                    int tokens, int batch) {
    return window == 2048 && tokens > 8 && batch >= 6 ? 128U : 96U;
}
struct AttentionHeadGeometry {int dim,query_heads,kv_heads;};struct SlidingWindowAttentionExecutionEnvelope{unsigned min_context,max_context;};
SlidingWindowAttentionPlan
sliding_window_attention_resolve_plan(std::uint32_t window, std::int32_t tokens, std::int32_t batch,
                                      SlidingWindowAttentionExecutionEnvelope envelope,
                                      AttentionHeadGeometry geometry) {
    if (window != 2048 && window != 4096) {
        throw std::invalid_argument("sliding_window_attention plan: unsupported window");
    }
    if (tokens < 1 || tokens > 16 || batch < 1 || batch > 8) {
        throw std::invalid_argument(
            "sliding_window_attention plan: T must be 1..16 and B must be 1..8");
    }
    if (envelope.min_context > envelope.max_context) {
        throw std::invalid_argument("sliding_window_attention plan: invalid envelope");
    }
    // Keep enough independent KV-head CTAs for small batches, but limit repeated Q loads,
    // FP32 partial writes and merge traffic as the batch/query block grows.
    const bool direct =
        envelope.max_context <= sliding_window_direct_context(window, tokens, batch);
    const int key_block =
        sliding_window_key_block(geometry.query_heads / geometry.kv_heads, tokens);
    const int reduce_warps           = window == 2048 ? 4 : 1;
    const std::uint32_t context_rows = std::min(envelope.max_context, window - 1u);
    const std::int32_t context_tiles = (context_rows + key_block - 1u) / key_block;
    int split_limit                  = 32;
    if (window == 2048) {
        if (tokens <= 4) {
            split_limit = batch <= 2 ? 32 : batch <= 6 ? 16 : 8;
        } else if (tokens <= 8) {
            split_limit = batch == 1 ? 32 : batch == 2 ? 16 : 8;
            if (batch >= 6) split_limit = std::min(split_limit, std::max(4, context_tiles / 4));
        } else {
            split_limit = batch <= 2 ? 16 : batch <= 5 ? 8 : 4;
            if (batch >= 2) {
                const int tiles_per_split = batch == 2 ? 2 : 4;
                split_limit = std::min(split_limit, std::max(4, context_tiles / tiles_per_split));
            }
        }
    }
    return {
        .route =
            direct ? SlidingWindowAttentionRoute::Direct : SlidingWindowAttentionRoute::SplitKv,
        .tokens         = tokens,
        .key_block      = key_block,
        .reduce_warps   = reduce_warps,
        .split_capacity = direct ? 1 : std::min(split_limit, std::max(1, context_tiles)),
        .max_context    = static_cast<std::int32_t>(envelope.max_context),
        .window         = static_cast<std::int32_t>(window),
    };
}

template <class Geo, int Tokens, int KeyBlock, int WarpsPerBlock, bool Packed = false>
__launch_bounds__(WarpsPerBlock * 32, 2) __global__ void sliding_window_attention_reduce_kernel(
    const float* __restrict__ partial_acc, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ valid_columns, int window_mask, int max_context,
    int split_capacity, __nv_bfloat16* __restrict__ out) {
    static_assert(WarpsPerBlock >= 1 && WarpsPerBlock <= 8);
    constexpr unsigned Mask = 0xffffffffu;
    constexpr int Items     = Geo::D / 32; // a warp's lanes over one output row

    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int batch      = static_cast<int>(blockIdx.z);
    const int output_row = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp;
    const int token      = output_row / Geo::Hq;
    const int q_head     = output_row - token * Geo::Hq;
    if (warp >= WarpsPerBlock || token >= Tokens) return;

    constexpr std::int64_t QueryElements = static_cast<std::int64_t>(Geo::D) * Geo::Hq * Tokens;
    constexpr std::int64_t StatElements  = static_cast<std::int64_t>(Geo::Hq) * Tokens;
    partial_acc += QueryElements * split_capacity * batch;
    partial_m += StatElements * split_capacity * batch;
    partial_l += StatElements * split_capacity * batch;
    positions += static_cast<std::int64_t>(Tokens) * batch;
    out += QueryElements * batch;

    const int length = positions[0];
    if (length < 0 || length > max_context || token >= valid_columns[batch]) {
#pragma unroll
        for (int item = 0; item < Items; ++item) {
            const int d                                       = lane + item * 32;
            out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(0.0f);
        }
        return;
    }
    const int context_count = min(length, window_mask);
    const int context_tiles = (context_count + KeyBlock - 1) / KeyBlock;
    const int active_splits = context_tiles > 0 ? min(context_tiles, split_capacity) : 1;

    if constexpr (Packed) {
        // A split launch caps its workspace at one warp of statistics.
        // Read each live pair once and keep its weight in the owning lane.
        const auto stat      = context_query_stat_index<Tokens, Geo>(q_head, token, lane);
        const float m        = lane < active_splits ? partial_m[stat] : -CUDART_INF_F;
        const float l        = lane < active_splits ? partial_l[stat] : 0.0f;
        const float global_m = warp_max<32>(m, Mask);
        const float weight   = lane < active_splits ? expf(m - global_m) : 0.0f;
        const float global_l = warp_sum<32>(l * weight, Mask);
        static_assert(Items == 2 || Items == 4);
        using Slice = std::conditional_t<Items == 4, float4, float2>;
        float numerator[Items]{};
        // Issue adjacent components together. Each keeps its original ordered FMA chain.
#pragma unroll 8
        for (int split = 0; split < active_splits; ++split) {
            const auto offset =
                context_query_partial_index<Tokens, Geo>(q_head, lane * Items, token, split);
            const auto v  = load_vec<Slice>(partial_acc + offset);
            const float w = __shfl_sync(Mask, weight, split);
            numerator[0] += v.x * w;
            numerator[1] += v.y * w;
            if constexpr (Items == 4) {
                numerator[2] += v.z * w;
                numerator[3] += v.w * w;
            }
        }
        auto* dst = out + context_query_q_index<Geo>(q_head, lane * Items, token);
#pragma unroll
        for (int i = 0; i < Items; i++)
            numerator[i] = global_l > 0.0f ? numerator[i] / global_l : 0.0f;
        if ((reinterpret_cast<std::uintptr_t>(out) & (Items * 2 - 1)) == 0) {
            const unsigned lo = pack_bf16x2(numerator[0], numerator[1]);
            if constexpr (Items == 4)
                store_vec(reinterpret_cast<uint2*>(dst),
                          make_uint2(lo, pack_bf16x2(numerator[2], numerator[3])));
            else
                store_vec(reinterpret_cast<unsigned*>(dst), lo);
        } else {
#pragma unroll
            for (int i = 0; i < Items; i++) dst[i] = __float2bfloat16(numerator[i]);
        }
    } else {
        __shared__ float weights[WarpsPerBlock][32];
        float local_m = -CUDART_INF_F;
        for (int split = lane; split < active_splits; split += 32) {
            local_m = fmaxf(local_m,
                            partial_m[context_query_stat_index<Tokens, Geo>(q_head, token, split)]);
        }
        const float global_m = warp_max<32>(local_m, Mask);

        float local_l = 0.0f;
        for (int split = lane; split < active_splits; split += 32) {
            const auto stat      = context_query_stat_index<Tokens, Geo>(q_head, token, split);
            const float weight   = expf(partial_m[stat] - global_m);
            weights[warp][split] = weight;
            local_l += partial_l[stat] * weight;
        }
        const float global_l = warp_sum<32>(local_l, Mask);
        __syncwarp(Mask);

#pragma unroll
    for (int item = 0; item < Items; ++item) {
        const int d     = lane + item * 32;
        float numerator = 0.0f;
        for (int split = 0; split < active_splits; ++split) {
            numerator +=
                partial_acc[context_query_partial_index<Tokens, Geo>(q_head, d, token, split)] *
                weights[warp][split];
        }
        const float value = global_l > 0.0f ? numerator / global_l : 0.0f;
        out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(value);
    }
    }
}

// Four adjacent output dimensions per lane. At most four partials
// can be live here. For D64 two rows share a warp. Each half computes
// its own tree, skipping only the first add of an empty upper half.
// A full warp always belongs to the same token, even on a masked call.
template <class Geo, int Tokens, int KeyBlock, int Lanes>
__launch_bounds__(128, 2) __global__
    void ring_parallel_fold_kernel(const float* __restrict__ partial_acc,
                                   const float* __restrict__ partial_m,
                                   const float* __restrict__ partial_l,
                                   const std::int32_t* __restrict__ positions,
                                   const std::int32_t* __restrict__ valid_columns, int window_mask,
                                   int max_context, int split_capacity,
                                   __nv_bfloat16* __restrict__ out) {
    constexpr int D = Geo::D;
    static_assert(D == 4 * Lanes && (Lanes == 16 || Lanes == 32));
    constexpr unsigned Mask = 0xffffffffu;
    const int row           = blockIdx.x * (128 / Lanes) + threadIdx.x / Lanes;
    const int lane          = threadIdx.x & (Lanes - 1);
    const int batch = blockIdx.z, token = row / Geo::Hq;
    constexpr int rows = Geo::Hq * Tokens;
    static_assert(Geo::Hq % (128 / Lanes) == 0);
    const int ctx   = positions[batch * Tokens];
    const int stat  = batch * split_capacity * rows + row;
    const int first = stat * D + lane * 4;
    auto* dst       = out + (batch * rows + row) * D + lane * 4;
    if (ctx < 0 || ctx > max_context || token >= valid_columns[batch]) {
        store_vec(dst, make_uint2(0, 0));
        return;
    }
    const int active =
        min(split_capacity, max(1, (min(ctx, window_mask) + KeyBlock - 1) / KeyBlock));
    const float m = lane < active ? partial_m[stat + lane * rows] : -CUDART_INF_F;
    const float l = lane < active ? partial_l[stat + lane * rows] : 0.f;
    float4 x[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        if (r < active) x[r] = load_vec<float4>(partial_acc + first + r * rows * D);
    const float maximum = warp_max<Lanes>(m);
    const float weight  = lane < active ? expf(m - maximum) : 0.f;
    const float sum     = warp_sum<Lanes>(l * weight);
    float4 y{};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r >= active) break;
        const float w = __shfl_sync(Mask, weight, r, Lanes);
        y.x += x[r].x * w;
        y.y += x[r].y * w;
        y.z += x[r].z * w;
        y.w += x[r].w * w;
    }
    uint2 pair{};
    if (sum > 0.f) {
        pair.x = pack_bf16x2(y.x / sum, y.y / sum);
        pair.y = pack_bf16x2(y.z / sum, y.w / sum);
    }
    store_vec(dst, pair);
}

template<class G,int T>
void trial(int Bn,int window,int upper,int mask){
 constexpr int D=G::D,H=G::Hq,R=H*T;
 constexpr int K=sliding_window_key_block(G::Group,T);
 auto plan=sliding_window_attention_resolve_plan(window,T,Bn,{0,unsigned(upper)},{D,H,G::Hkv});
 int cap=plan.split_capacity,total=cap*R*Bn;
 if(cap>16||plan.route==SlidingWindowAttentionRoute::Direct)return;
 Buf<int> pos(T*Bn),live(Bn);
 Buf<float> m(total),l(total),acc(total*D);
 Buf<B> out(R*Bn*D);
 auto a=vals<float>(acc.n),hi=vals<float>(m.n,2.f),sums=vals<float>(m.n,1.f);
 std::vector<int> pp(pos.n),n(Bn,T),active(Bn);
 for(int b=0;b<Bn;++b){
   int length=!mask?upper:mask==1?(b==0?upper:upper/(b+1)):mask==2?std::min(upper,16):upper+1;
   if(mask==1)n[b]=b%3?T-1:b==0?T:0;
   for(int t=0;t<T;t++)pp[b*T+t]=length+t;
   active[b]=std::min(cap,std::max(1,(std::min(length,window-1)+K-1)/K));
   for(int j=0;j<cap*R;++j){
    int r=b*cap*R+j;
    sums[r]=1+std::abs(sums[r]);
    if(j/R>=active[b]){sums[r]=hi[r]=NAN;std::fill_n(a.data()+r*D,D,NAN);}
   }
 }
 live.up(n);pos.up(pp);m.up(hi);l.up(sums);acc.up(a);
 {constexpr int lanes=G::D/4;
  auto launch=[&](bool cand){
   auto invoke=[&](auto fn,int group,int threads){
    fn<<<dim3(R/group,1,Bn),threads,0,s>>>(acc.p,m.p,l.p,pos.p,live.p,window-1,upper,cap,out.p);
   };
   if(!cand||cap>4){
      bool wide=(D==128&&Bn*R<=512);
      if(window==2048){
       auto fn=wide?sliding_window_attention_reduce_kernel<G,T,K,4,true>:sliding_window_attention_reduce_kernel<G,T,K,4>;
       invoke(fn,4,128);
      }else{
       auto fn=wide?sliding_window_attention_reduce_kernel<G,T,K,1,true>:sliding_window_attention_reduce_kernel<G,T,K,1>;
       invoke(fn,1,32);
      }
   }else invoke(ring_parallel_fold_kernel<G,T,K,lanes>,128/lanes,128);
  };
  std::vector<B> gold;
  check(launch,[&](bool cand){auto v=out.get();if(cand)compare(v,gold);else gold=v;out.reset();});
  for(int b=0;b<Bn;++b)for(int r=0;r<R;r+=17){
    int base=b*cap*R+r;
    double mx=-INFINITY,z=0;
    for(int j=0;j<active[b];++j)mx=std::max(mx,double(hi[base+j*R]));
    for(int j=0;j<active[b];++j)z+=sums[base+j*R]*exp(hi[base+j*R]-mx);
    for(int d=0;d<D;d++){
      double v=0;
      for(int j=0;j<active[b];++j)v+=a[(base+j*R)*D+d]*exp(hi[base+j*R]-mx);
      double want=mask==3||r/H>=n[b]?0:v/z;
      VALID(std::abs(want-float(gold[(b*R+r)*D+d]))<.00001+.004*std::abs(want));
    }
  }
  bench("u47g",T,Bn,H,cap,mask+4*int(window==4096)+8*upper,10,launch);
 }
}
template<class G,int T>
void one(){
 for(int b:{1,2,4,5,7,8})for(int w:{2048,4096})for(int high:{101,125,129,193,221,257,517,4097})for(int mask:{0,1}){
    trial<G,T>(b,w,high,mask);
    if(high==221&&b==4)trial<G,T>(b,w,high,mask+2);
 }
}
template<class G>
void run_g(){one<G,3>();one<G,6>();one<G,9>();one<G,11>();one<G,14>();}
void run(){run_g<ContextQueryD128>();run_g<ContextQueryD128G8>();run_g<ContextQueryD64>();}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");ring::run();CK(cudaStreamDestroy(s));return 0;}
