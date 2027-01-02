#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <random>
#include <vector>
#include <string>
#include <span>
#include <array>
#include <functional>
#include <stdexcept>
#define CUDA_CHECK(call) do{auto e_=(call);if(e_!=cudaSuccess){fprintf(stderr,"%s line %d %s\n",#call,__LINE__,cudaGetErrorString(e_));exit(2);}}while(0)
#define EXPECT(expr) do{if(!(expr)){fprintf(stderr,"%s line %d\n",#expr,__LINE__);exit(3);}}while(0)
using fn=std::function<void()>;
cudaStream_t stream{};
std::mt19937 rng;
int pairs=11;
int seed;
void start(){
 seed=getenv("PAIR_SEED")?std::atoi(getenv("PAIR_SEED")):3919;
 pairs=getenv("PAIR_ROUNDS")?std::atoi(getenv("PAIR_ROUNDS")):11;
 EXPECT(pairs>=3);
 rng.seed(seed);
 cudaDeviceProp p{}; CUDA_CHECK(cudaGetDeviceProperties(&p,0));
 fprintf(stderr,"%s, %d SMs, cuda runtime %d, seed %d, rounds %d\n",p.name,p.multiProcessorCount,CUDART_VERSION,seed,pairs);
 CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
 puts("mode,seed,rows,columns,case_id,pair,base_us,new_us,speedup");
}
void finish(){CUDA_CHECK(cudaStreamSynchronize(stream));}
void stop(){finish();CUDA_CHECK(cudaStreamDestroy(stream));}
void run(const char* label,int rows,int columns,int case_id,fn base,fn alt,int iters,bool graph=false){
 fn arms[2]={base,alt};
 cudaGraphExec_t exec[2]{};
 for(int i:{0,1}){
    for(int k=0;k<4;k++)arms[i]();
    finish();
    if(graph){
      cudaGraph_t g{};
      CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));arms[i]();
      CUDA_CHECK(cudaStreamEndCapture(stream,&g));
      CUDA_CHECK(cudaGraphInstantiate(exec+i,g,nullptr,nullptr,0));
      CUDA_CHECK(cudaGraphDestroy(g));
      arms[i]=[&,i]{CUDA_CHECK(cudaGraphLaunch(exec[i],stream));};
    }
 }
 for(int i:{0,1,1,0})for(int j=0;j<4;j++)arms[i]();
 finish();
 auto measure=[&](int i){
   using namespace std::chrono;
   const auto t=steady_clock::now();
   for(int k=0;k<iters;k++)arms[i]();
   finish();
   return duration<double,std::micro>(steady_clock::now()-t).count()/iters;
 };
 for(int k=0;k<pairs;k++){
   double duration[2]{};
   const int a=rng()%2;
   for(int i:{a,1-a,1-a,a})duration[i]+=measure(i)*0.5;
   printf("%s,%d,%d,%d,%d,%d,%.8f,%.8f,%.8f\n",label,seed,rows,columns,case_id,k,duration[0],duration[1],duration[0]/duration[1]);
 }
 if(graph)for(auto x:exec)CUDA_CHECK(cudaGraphExecDestroy(x));
 fflush(stdout);
}
template<typename T>struct Mem{
 T* d{};
 std::vector<T> host;
 Mem(int size):host(size){CUDA_CHECK(cudaMalloc(&d,bytes()));}
 std::size_t bytes()const{return host.size()*sizeof(T);}
 void put(){CUDA_CHECK(cudaMemcpyAsync(d,host.data(),bytes(),cudaMemcpyHostToDevice,stream));finish();}
 auto get(){std::vector<T> x(host.size());CUDA_CHECK(cudaMemcpyAsync(x.data(),d,bytes(),cudaMemcpyDeviceToHost,stream));finish();return x;}
 ~Mem(){CUDA_CHECK(cudaFree(d));}
};

#include <cstring>

#include <cuda_pipeline.h>
#include <cuda_runtime.h>

#include <cstdint>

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

#include <type_traits>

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


#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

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


#include <cuda_fp16.h>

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

#include <cuda_runtime.h>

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
namespace ninferno::ops::detail::gated_delta_net::chunked {
constexpr int kStateDim=128;
enum class DType {FP32,BF16,FP16};
inline constexpr int kChunkSize = 16;
inline constexpr int kMinTokens = 16;
inline constexpr float kNormEps = 1.0e-6F;

struct Arguments {
    const __nv_bfloat16 *q, *k, *v;
    const float *g, *beta;
    // FP32, BF16 or FP16 (GdnStateStorage): the recurrence keeps FP32 registers within a chunk
    // and rounds them to the storage at every chunk end, the state it hands back included.
    const void* state_in;
    void* state_out;
    __nv_bfloat16* out;
    int qk_heads, value_heads, tokens;
    float scale;
    DType state_dtype = DType::FP32;
};

// Q/K are independent of value-head gates. One packet is shared by the entire Q/K group.
struct alignas(256) QkChunk {
    __nv_bfloat16 q[kChunkSize * kStateDim];
    __nv_bfloat16 k[kChunkSize * kStateDim];
};

struct alignas(256) ControlChunk {
    // With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i-G_j) dot(K_i,K_j), j<i:
    // solve = (I+L)^-1 diag(beta), mqk_ij = exp(G_i-G_j) dot(Q_i,K_j), j<=i.
    float solve[kChunkSize * kChunkSize];
    float mqk[kChunkSize * kChunkSize];
    float prefix[kChunkSize]; // exp(G_i)
    float suffix[kChunkSize]; // exp(G_last-G_i)
    std::uint32_t padding[32];
};

static_assert(kChunkSize == 16);
static_assert(sizeof(QkChunk) == 8192);
static_assert(sizeof(ControlChunk) == 2304);

__host__ __device__ inline int chunk_count(int tokens) { return div_up(tokens, kChunkSize); }

__host__ __device__ constexpr int vector_index(int row, int col) {
    return row * kStateDim + (col ^ (row * 8));
}

__host__ __device__ constexpr int square_index(int row, int col) {
    return row * kChunkSize + (col ^ (((row >> 1) & 3) * 4));
}


struct PromptRows {
    Arguments rows[8];
};

#if defined(__CUDACC__)
__device__ __forceinline__ const Arguments& chunk_input(const Arguments& args) { return args; }
__device__ __forceinline__ const Arguments& chunk_input(const PromptRows& batch) {
    return batch.rows[blockIdx.y];
}
#endif

template <bool Normalize>
__device__ __forceinline__ void stage_qk(const Arguments& args, QkChunk& qk, int tid, int start,
                                         int length, int qh) {
    const int row = tid / 16, col = (tid & 15) * 8;
    const auto qo = (static_cast<std::int64_t>(start + row) * args.qk_heads + qh) * kStateDim;

    float q[8]{}, k[8]{};
    if (row < length) {
        const uint4 qp = load_vec<uint4>(args.q + qo + col);
        const uint4 kp = load_vec<uint4>(args.k + qo + col);
        const auto* qb = reinterpret_cast<const __nv_bfloat16*>(&qp);
        const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&kp);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = __bfloat162float(qb[i]);
            k[i] = __bfloat162float(kb[i]);
        }
    }
    if constexpr (Normalize) {
        float qs = 0, ks = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs = fmaf(q[i], q[i], qs);
            ks = fmaf(k[i], k[i], ks);
        }
        qs             = warp_sum<16>(qs);
        ks             = warp_sum<16>(ks);
        const float qi = rsqrtf(qs + kNormEps), ki = rsqrtf(ks + kNormEps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] *= qi;
            k[i] *= ki;
        }
    }
    // A group of eight stays contiguous under vector_index's row XOR.
    alignas(16) __nv_bfloat162 qbits[4], kbits[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        qbits[p] = __floats2bfloat162_rn(q[2 * p], q[2 * p + 1]);
        kbits[p] = __floats2bfloat162_rn(k[2 * p], k[2 * p + 1]);
    }
    const int qk_offset = vector_index(row, col);
    store_vec(qk.q + qk_offset, load_vec<uint4>(qbits));
    store_vec(qk.k + qk_offset, load_vec<uint4>(kbits));
}

template <class Tile>
__device__ __forceinline__ void gate_prefix(const Arguments& args, Tile& sm, ControlChunk& packet,
                                            int tid, int start, int length, int head) {
    const auto off = static_cast<std::int64_t>(start + tid) * args.value_heads + head;
    float g        = tid < length ? args.g[off] : 0.0F;
    sm.beta[tid]   = tid < length ? args.beta[off] : 0.0F;
#pragma unroll
    for (int offset = 1; offset < kChunkSize; offset <<= 1) {
        const float previous = __shfl_up_sync(0xffffU, g, offset, kChunkSize);
        if (tid >= offset) g += previous;
    }
    sm.prefix[tid]     = g;
    packet.prefix[tid] = exp2_approx(g * kLog2E);
    const float last   = __shfl_sync(0xffffU, g, kChunkSize - 1, kChunkSize);
    packet.suffix[tid] = exp2_approx((last - g) * kLog2E);
}

// Both products consume the same represented Q/K that recurrence will load.
template <class Tile>
__device__ __forceinline__ void score_tile(Tile& sm, const QkChunk& qk, ControlChunk& packet,
                                           int lane, bool lower) {
    const auto* a = lower ? qk.k : qk.q;
    float acc[2][4]{};
#pragma unroll
    for (int offset = 0; offset < kStateDim; offset += 16) {
        unsigned af[4];
        ldmatrix_x4(af[0], af[1], af[2], af[3],
                    smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                               offset + (lane >> 4) * 8)));
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            unsigned bf[2];
            ldmatrix_x2(
                bf[0], bf[1],
                smem_addr(qk.k + vector_index(n * 8 + (lane & 7), offset + ((lane >> 3) & 1) * 8)));
            mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], af[0], af[1], af[2], af[3], bf[0],
                     bf[1]);
        }
    }
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = lane / 4 + (i / 2) * 8;
            const int c = n * 8 + (lane & 3) * 2 + (i & 1);
            // Do not evaluate upper-triangle exponentials: g can be strongly negative.
            const float value =
                r >= c ? acc[n][i] * exp2_approx((sm.prefix[r] - sm.prefix[c]) * kLog2E) : 0.0F;
            if (lower)
                sm.lower[r * kChunkSize + c] = r > c ? sm.beta[r] * value : 0.0F;
            else
                packet.mqk[square_index(r, c)] = value;
        }
    }
}

template <class Tile>
__device__ __forceinline__ void solve_column(const Tile& sm, ControlChunk& packet, int c) {
    // Each lane owns its column. Only the unscaled values feed later rows.
    float column[kChunkSize];
#pragma unroll
    for (int r = 0; r < kChunkSize; ++r) {
        float value = r == c ? 1.0F : 0.0F;
#pragma unroll
        for (int j = 0; j < r; ++j) value = fmaf(-sm.lower[r * kChunkSize + j], column[j], value);
        column[r]                        = value;
        packet.solve[square_index(r, c)] = value * sm.beta[c];
    }
}

struct PrepareShared {
    QkChunk qk;
    ControlChunk control;
    float prefix[kChunkSize];
    float beta[kChunkSize];
    float lower[kChunkSize * kChunkSize];
};

template <bool Normalize>
__global__
__launch_bounds__(256, (NINFERNO_FMA_MMA || NINFERNO_SM75_MMA ? 4 : 5)) void baseline_prepare_kernel(
    Arguments args, QkChunk* __restrict__ qk_workspace,
    ControlChunk* __restrict__ control_workspace) {
    __shared__ PrepareShared sm;
    const int tid = threadIdx.x, lane = tid & 31;
    const int head = blockIdx.x % args.value_heads, chunk = blockIdx.x / args.value_heads;
    const int start = chunk * kChunkSize, length = min(kChunkSize, args.tokens - start);
    const int group = args.value_heads / args.qk_heads, qh = head / group;
    stage_qk<Normalize>(args, sm.qk, tid, start, length, qh);
    if (tid < 32) sm.control.padding[tid] = 0;
    if (tid < kChunkSize) gate_prefix(args, sm, sm.control, tid, start, length, head);
    __syncthreads();
    if (tid < 64) score_tile(sm, sm.qk, sm.control, lane, tid < 32);
    __syncthreads();
    const int chunks = chunk_count(args.tokens);
    // Only the first value head in a group publishes Q/K. Other producers never read this
    // workspace; the following kernel supplies the only producer/consumer synchronization.
    if (tid >= 32 && head % group == 0) {
        auto* dst =
            reinterpret_cast<uint4*>(qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
        const auto* data = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
        for (int i = tid - 32; i < sizeof(QkChunk) / 16; i += 224) dst[i] = data[i];
    }
    auto& packet    = control_workspace[static_cast<std::int64_t>(head) * chunks + chunk];
    auto* ctrl      = reinterpret_cast<uint4*>(&packet);
    const auto* src = reinterpret_cast<const uint4*>(&sm.control);
    // The solve occupies the leading vectors. Publish the rest independently.
    constexpr int first = sizeof(ControlChunk::solve) / sizeof(uint4);
    static_assert(offsetof(ControlChunk, solve) == 0);
    if (tid >= first && tid < sizeof(ControlChunk) / sizeof(uint4)) ctrl[tid] = src[tid];
    if (tid < kChunkSize) solve_column(sm, packet, tid);
}

template <bool Normalize, class Inputs = Arguments>
__global__
__launch_bounds__(256, (NINFERNO_FMA_MMA || NINFERNO_SM75_MMA ? 4 : 5)) void prepare_kernel(
    const __grid_constant__ Inputs inputs, QkChunk* __restrict__ qk_workspace,
    ControlChunk* __restrict__ control_workspace) {
    const auto& args = chunk_input(inputs);
    if constexpr (std::is_same_v<Inputs, PromptRows>) {
        qk_workspace += blockIdx.y * args.qk_heads;
        control_workspace += blockIdx.y * args.value_heads;
    }
    __shared__ PrepareShared sm;
    const int tid = threadIdx.x, lane = tid & 31;
    const int head = blockIdx.x % args.value_heads, chunk = blockIdx.x / args.value_heads;
    const int start = chunk * kChunkSize, length = min(kChunkSize, args.tokens - start);
    const int group = args.value_heads / args.qk_heads, qh = head / group;
    stage_qk<Normalize>(args, sm.qk, tid, start, length, qh);
    if (tid < 32) sm.control.padding[tid] = 0;
    if (tid < kChunkSize) gate_prefix(args, sm, sm.control, tid, start, length, head);
    __syncthreads();
    if (tid < 64) score_tile(sm, sm.qk, sm.control, lane, tid < 32);
    __syncthreads();
    const int chunks = chunk_count(args.tokens);
    // Only the first value head in a group publishes Q/K. Other producers never read this
    // workspace; the following kernel supplies the only producer/consumer synchronization.
    if (tid >= 32 && head % group == 0) {
        auto* dst =
            reinterpret_cast<uint4*>(qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
        const auto* data = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
        for (int i = tid - 32; i < sizeof(QkChunk) / 16; i += 224) dst[i] = data[i];
    }
    auto& packet    = control_workspace[static_cast<std::int64_t>(head) * chunks + chunk];
    auto* ctrl      = reinterpret_cast<uint4*>(&packet);
    const auto* src = reinterpret_cast<const uint4*>(&sm.control);
    // The solve occupies the leading vectors. Publish the rest independently.
    constexpr int first = sizeof(ControlChunk::solve) / sizeof(uint4);
    static_assert(offsetof(ControlChunk, solve) == 0);
    if (tid >= first && tid < sizeof(ControlChunk) / sizeof(uint4)) ctrl[tid] = src[tid];
    if (tid < kChunkSize) solve_column(sm, packet, tid);
}

template <int DV, bool Private>
inline constexpr int kThreads = Private || DV < 32 ? 128 : 256;

// A lane owns one key and an adjacent pair of values. The B operand needs the opposite
// mapping. Route one element of each pair through each shuffle, swapping odd keys first.
__device__ __forceinline__ float2 transpose_values(float x, float y, int lane) {
    const int g = lane / 4, t = lane & 3;
    const int odd   = g & 1;
    const int index = t * 8 + g / 2;
    const float a   = __shfl_sync(0xffffffffu, odd ? y : x, index + 4 * odd);
    const float b   = __shfl_sync(0xffffffffu, odd ? x : y, index + 4 * (1 - odd));
    return make_float2(odd ? b : a, odd ? a : b);
}

template <int Width>
__device__ __forceinline__ int value_index(int row, int col) {
    if constexpr (Width == 8) return row * Width + col;
    if constexpr (Width == 16) return row * Width + (col ^ (((row >> 1) & 1) * 8));
    return row * Width + (col ^ ((row & 3) * 8));
}

__device__ __forceinline__ void load_vector_tf32_a(const __nv_bfloat16* p, int k, int lane,
                                                   unsigned (&a)[4]) {
    unsigned low, high;
    ldmatrix_x2(low, high, smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k)));
    unpack_bf16x2_to_fp32_bits(low, a[0], a[2]);
    unpack_bf16x2_to_fp32_bits(high, a[1], a[3]);
}

// Q/K retain their native BF16 coordinates. TF32 A expands adjacent pairs;
// its FP32 B loads follow the corresponding even/odd inner-coordinate order.
__device__ __forceinline__ void load_vector_bf16_a(const __nv_bfloat16* p, int k, int lane,
                                                   unsigned (&a)[4]) {
    ldmatrix_x4(
        a[0], a[1], a[2], a[3],
        smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}

__device__ __forceinline__ void load_transposed_bf16_a(const __nv_bfloat16* p, int key, int lane,
                                                       unsigned (&a)[4]) {
    ldmatrix_x4_t(
        a[0], a[1], a[2], a[3],
        smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}

__device__ __forceinline__ float state_value(const float* state, std::int64_t index) {
    return state[index];
}

__device__ __forceinline__ float state_value(const __nv_bfloat16* state, std::int64_t index) {
    return __bfloat162float(state[index]);
}

__device__ __forceinline__ float state_value(const __half* state, std::int64_t index) {
    return __half2float(state[index]);
}

__device__ __forceinline__ void put_state(float* state, std::int64_t index, float value) {
    state[index] = value;
}

__device__ __forceinline__ void put_state(__nv_bfloat16* state, std::int64_t index, float value) {
    state[index] = __float2bfloat16_rn(value);
}

// FP16 saturates at its largest finite value instead of rounding to infinity: a state entry
// past 65504 (none seen: the decayed state stays within about V/sqrt(1-a^2)) loses its tail,
// not the whole head.
// NaN passes as NaN (fmaxf would turn it into -65504): a poisoned update stays visible to the
// numeric checks instead of becoming a large finite state the sequence carries on.
__device__ __forceinline__ float fp16_saturate(float v) {
    return v != v ? v : fminf(fmaxf(v, -65504.0f), 65504.0f);
}

__device__ __forceinline__ void put_state(__half* state, std::int64_t index, float value) {
    state[index] = __float2half_rn(fp16_saturate(value));
}

// The value a put_state of `value` reads back as.
__device__ __forceinline__ float stored_value(const __nv_bfloat16*, float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

__device__ __forceinline__ float stored_value(const __half*, float value) {
    return __half2float(__float2half_rn(fp16_saturate(value)));
}

// NINFERNO-SPECIAL(arch:sm80): convert two FP32 elements at once, clipping
// overflow and infinities but preserving NaN. PTX packs its first source
// into the high half. The next chunk still sees the widened FP16 values.
template <class StateT>
__device__ __forceinline__ void round_pair(const StateT* state, float& lo, float& hi) {
#if NINFERNO_BUILD_ARCH >= 80
    if constexpr (std::is_same_v<StateT, __half>) {
        unsigned bits;
        asm("cvt.rn.satfinite.f16x2.f32 %0,%1,%2;" : "=r"(bits) : "f"(hi), "f"(lo));
        lo = __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
        hi = __half2float(__ushort_as_half(static_cast<unsigned short>(bits >> 16)));
        return;
    }
#endif
    lo = stored_value(state, lo);
    hi = stored_value(state, hi);
}

template <int DV>
__device__ __forceinline__ void load_bf16_b(const float* p, int k, int n, int lane, unsigned& b0,
                                            unsigned& b1) {
    const int t = lane & 3, col = n * 8 + lane / 4;
    b0 = pack_bf16x2(p[value_index<DV>(k + 2 * t, col)], p[value_index<DV>(k + 2 * t + 1, col)]);
    b1 =
        pack_bf16x2(p[value_index<DV>(k + 2 * t + 8, col)], p[value_index<DV>(k + 2 * t + 9, col)]);
}

template <int DV, bool Private>
struct RecurrenceShared {
    struct alignas(256) Stage {
        QkChunk qk;
        ControlChunk control;
        __nv_bfloat16 value[kChunkSize * DV];
    } stage[2];

    float snapshot[Private ? 4 : kStateDim * DV];
    float delta[Private ? 4 : kChunkSize * DV];
};

template <int DV, bool Private>
__device__ __forceinline__ void load_stage(typename RecurrenceShared<DV, Private>::Stage& stage,
                                           const Arguments& args, const QkChunk* qk_workspace,
                                           const ControlChunk* control_workspace, int head,
                                           int value_start, int chunk, int tid) {
    const int qh       = head / (args.value_heads / args.qk_heads);
    const int chunks   = chunk_count(args.tokens);
    const auto* qk_src = reinterpret_cast<const uint4*>(
        qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
    auto* qk_dst = reinterpret_cast<uint4*>(&stage.qk);
#pragma unroll
    for (int i = tid; i < sizeof(QkChunk) / 16; i += kThreads<DV, Private>)
        cp_async<16, Cache::cg>(qk_dst + i, qk_src + i);
    const auto* ctrl_src = reinterpret_cast<const uint4*>(
        control_workspace + static_cast<std::int64_t>(head) * chunks + chunk);
    auto* ctrl_dst = reinterpret_cast<uint4*>(&stage.control);
#pragma unroll
    for (int i = tid; i < sizeof(ControlChunk) / 16; i += kThreads<DV, Private>)
        cp_async<16, Cache::cg>(ctrl_dst + i, ctrl_src + i);
    constexpr int vectors = kChunkSize * DV / 8;
#pragma unroll
    for (int i = tid; i < vectors; i += kThreads<DV, Private>) {
        const int row = i / (DV / 8), col = i % (DV / 8) * 8;
        const int token       = chunk * kChunkSize + row;
        const int valid_token = token < args.tokens ? token : 0;
        const auto off =
            (static_cast<std::int64_t>(valid_token) * args.value_heads + head) * kStateDim +
            value_start + col;
        cp_async_zfill<16, Cache::cg>(stage.value + row * DV + col, args.v + off,
                                      token < args.tokens ? 16 : 0);
    }
    cp_commit();
}

template <int DV, bool Private = false>
__device__ __forceinline__ void store_residual(float* delta, const __nv_bfloat16* value,
                                               const float (&prediction)[4], const float* prefix,
                                               int n, int lane) {
    const int row = lane / 4, col = n * 8 + (lane & 3) * 2;
    const float2 v0 = __bfloat1622float2(load_vec<__nv_bfloat162>(value + row * DV + col));
    const float2 v1 = __bfloat1622float2(load_vec<__nv_bfloat162>(value + (row + 8) * DV + col));
    if constexpr (Private) {
        delta[0] = v0.x - prefix[row] * prediction[0];
        delta[1] = v0.y - prefix[row] * prediction[1];
        delta[2] = v1.x - prefix[row + 8] * prediction[2];
        delta[3] = v1.y - prefix[row + 8] * prediction[3];
    } else {
        store_vec(
            delta + value_index<DV>(row, col),
            make_float2(v0.x - prefix[row] * prediction[0], v0.y - prefix[row] * prediction[1]));
        store_vec(delta + value_index<DV>(row + 8, col),
                  make_float2(v1.x - prefix[row + 8] * prediction[2],
                              v1.y - prefix[row + 8] * prediction[3]));
    }
}

// As in transpose_values, lane 4*g + t owns row g, columns 2*t and 2*t+1.
// A TF32 B fragment needs rows t and t+4 rather than 2*t and 2*t+1.
// Swap the columns of rows 4 to 7 so each shuffle can carry one of the two.
__device__ __forceinline__ float2 delta_column(float x, float y, int lane) {
    const int row = lane >> 2, t = lane & 3;
    const int first = t * 4 + row / 2;
    const float a   = __shfl_sync(0xffffffffU, lane & 16 ? y : x, first + 16 * (row & 1));
    const float b   = __shfl_sync(0xffffffffU, lane & 16 ? x : y, first + 16 * (1 - (row & 1)));
    return make_float2(row & 1 ? b : a, row & 1 ? a : b);
}

template <int DV, bool Private = false>
__device__ __forceinline__ void matrix_delta(float (&acc)[4], const float* matrix,
                                             const float* delta, int n, int lane) {
    const int g = lane / 4, t = lane & 3;
#pragma unroll
    for (int k = 0; k < kChunkSize; k += 8) {
        unsigned af[4];
        ldmatrix_x4(af[0], af[1], af[2], af[3],
                    smem_addr(matrix + square_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                                    k + (lane >> 4) * 4)));
        if constexpr (Private) {
            const float2 b = delta_column(delta[k / 4], delta[k / 4 + 1], lane);
            mma_tf32_bits(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3],
                          __float_as_uint(b.x), __float_as_uint(b.y));
        } else {
            mma_tf32_bits(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3],
                          __float_as_uint(delta[value_index<DV>(k + t, n * 8 + g)]),
                          __float_as_uint(delta[value_index<DV>(k + t + 4, n * 8 + g)]));
        }
    }
}

__device__ __forceinline__ void store_output(const Arguments& args, float (&acc)[4], int chunk,
                                             int head, int value_start, int n, int lane) {
    const int row = lane / 4, col = value_start + n * 8 + (lane & 3) * 2;
    const int t0  = chunk * kChunkSize + row;
    const auto o0 = (static_cast<std::int64_t>(t0) * args.value_heads + head) * kStateDim + col;
    if (t0 < args.tokens) {
        store_vec(args.out + o0, __floats2bfloat162_rn(acc[0] * args.scale, acc[1] * args.scale));
    }
    if (t0 + 8 < args.tokens) {
        store_vec(args.out + o0 + static_cast<std::int64_t>(8) * args.value_heads * kStateDim,
                  __floats2bfloat162_rn(acc[2] * args.scale, acc[3] * args.scale));
    }
}

template <int DV, class StateT, bool Private>
__global__
__launch_bounds__(kThreads<DV, Private>, (DV >= 32 ? 2 : 4)) void baseline_chunk_recurrence_kernel(
    Arguments args, const QkChunk* __restrict__ qk_workspace,
    const ControlChunk* __restrict__ control_workspace) {
    static_assert(!Private || DV >= 32);
    const auto* state_in = static_cast<const StateT*>(args.state_in);
    auto* state_out      = static_cast<StateT*>(args.state_out);
    constexpr int kWarps = kThreads<DV, Private> / 32;
    constexpr int NT     = DV / 8;
    constexpr int MW     = NT < kWarps ? kWarps / NT : 1;
    constexpr int MPW    = (kStateDim / 16) / MW;
    constexpr int NPW    = NT > kWarps ? NT / kWarps : 1;
    extern __shared__ __align__(256) unsigned char backing[];
    auto& sm      = *reinterpret_cast<RecurrenceShared<DV, Private>*>(backing);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int g = lane / 4, t = lane & 3;
    const int head        = blockIdx.x / (kStateDim / DV);
    const int value_start = blockIdx.x % (kStateDim / DV) * DV;
    const int n_start     = warp % NT;
    const int m_start     = NT < kWarps ? warp / NT : 0;
    const int chunks      = chunk_count(args.tokens);
    const auto state_base = static_cast<std::int64_t>(head) * kStateDim * kStateDim;

    // MMA accumulators describe S^T[key,value]. External state remains [value,key].
    float state[NPW][MPW][4];
#pragma unroll
    for (int ni = 0; ni < NPW; ++ni) {
        const int n = n_start + ni * kWarps;
#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key    = (m_start + mi * MW) * 16 + g;
            const int value  = value_start + n * 8 + t * 2;
            state[ni][mi][0] = state_value(state_in, state_base + value * kStateDim + key);
            state[ni][mi][1] = state_value(state_in, state_base + (value + 1) * kStateDim + key);
            state[ni][mi][2] = state_value(state_in, state_base + value * kStateDim + key + 8);
            state[ni][mi][3] =
                state_value(state_in, state_base + (value + 1) * kStateDim + key + 8);
        }
    }
    load_stage<DV, Private>(sm.stage[0], args, qk_workspace, control_workspace, head, value_start,
                            0, tid);
    if (chunks > 1)
        load_stage<DV, Private>(sm.stage[1], args, qk_workspace, control_workspace, head,
                                value_start, 1, tid);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks)
            cp_wait<1>();
        else
            cp_wait<0>();
        if constexpr (!Private) {
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                const int n = n_start + ni * kWarps;
#pragma unroll
                for (int mi = 0; mi < MPW; ++mi) {
                    const int key = (m_start + mi * MW) * 16 + g;
                    const int col = n * 8 + t * 2;
                    store_vec(sm.snapshot + value_index<DV>(key, col),
                              make_float2(state[ni][mi][0], state[ni][mi][1]));
                    store_vec(sm.snapshot + value_index<DV>(key + 8, col),
                              make_float2(state[ni][mi][2], state[ni][mi][3]));
                }
            }
        }
        __syncthreads();
        const auto& stage     = sm.stage[chunk & 1];
        const ControlChunk& p = stage.control;
        const QkChunk& qk     = stage.qk;
        float history[NPW][4]{};

        // A private warp owns every row of its value tiles. R and Delta can
        // stay in the four-register accumulator layout through the solve.
        float local[NPW][4];
        if constexpr (NT >= kWarps) {
            float prediction[NPW][4]{};
#pragma unroll
            for (int k = 0; k < kStateDim; k += 16) {
                unsigned ka0[4], ka1[4], qa[4];
                load_vector_tf32_a(qk.k, k, lane, ka0);
                load_vector_tf32_a(qk.k, k + 8, lane, ka1);
                load_vector_bf16_a(qk.q, k, lane, qa);
#pragma unroll
                for (int ni = 0; ni < NPW; ++ni) {
                    float b0, b1, b2, b3;
                    if constexpr (Private) {
                        static_assert(MW == 1 && MPW == kStateDim / 16);
                        const auto& frag = state[ni][k / 16];
                        const float2 lo  = transpose_values(frag[0], frag[1], lane);
                        const float2 hi  = transpose_values(frag[2], frag[3], lane);
                        b0               = lo.x;
                        b1               = lo.y;
                        b2               = hi.x;
                        b3               = hi.y;
                    } else {
                        const int n = warp + ni * kWarps;
                        b0          = sm.snapshot[value_index<DV>(k + 2 * t, n * 8 + g)];
                        b1          = sm.snapshot[value_index<DV>(k + 2 * t + 1, n * 8 + g)];
                        b2          = sm.snapshot[value_index<DV>(k + 2 * t + 8, n * 8 + g)];
                        b3          = sm.snapshot[value_index<DV>(k + 2 * t + 9, n * 8 + g)];
                    }
                    mma_tf32_bits(prediction[ni][0], prediction[ni][1], prediction[ni][2],
                                  prediction[ni][3], ka0[0], ka0[1], ka0[2], ka0[3],
                                  __float_as_uint(b0), __float_as_uint(b1));
                    mma_tf32_bits(prediction[ni][0], prediction[ni][1], prediction[ni][2],
                                  prediction[ni][3], ka1[0], ka1[1], ka1[2], ka1[3],
                                  __float_as_uint(b2), __float_as_uint(b3));
                    mma_bf16(history[ni][0], history[ni][1], history[ni][2], history[ni][3], qa[0],
                             qa[1], qa[2], qa[3], pack_bf16x2(b0, b1), pack_bf16x2(b2, b3));
                }
            }
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                store_residual<DV, Private>(Private ? local[ni] : sm.delta, stage.value,
                                            prediction[ni], p.prefix, warp + ni * kWarps, lane);
            }
        } else {
            if (warp < 2 * NT) {
                const bool query = warp >= NT;
                const int n      = warp % NT;
                if (query) {
#pragma unroll
                    for (int k = 0; k < kStateDim; k += 16) {
                        unsigned af[4], b0, b1;
                        load_vector_bf16_a(qk.q, k, lane, af);
                        load_bf16_b<DV>(sm.snapshot, k, n, lane, b0, b1);
                        mma_bf16(history[0][0], history[0][1], history[0][2], history[0][3], af[0],
                                 af[1], af[2], af[3], b0, b1);
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < kStateDim; k += 8) {
                        unsigned af[4];
                        load_vector_tf32_a(qk.k, k, lane, af);
                        mma_tf32_bits(
                            history[0][0], history[0][1], history[0][2], history[0][3], af[0],
                            af[1], af[2], af[3],
                            __float_as_uint(sm.snapshot[value_index<DV>(k + 2 * t, n * 8 + g)]),
                            __float_as_uint(
                                sm.snapshot[value_index<DV>(k + 2 * t + 1, n * 8 + g)]));
                    }
                    store_residual<DV>(sm.delta, stage.value, history[0], p.prefix, n, lane);
                }
            }
        }
        if constexpr (Private) {
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                float delta[4]{};
                auto& frag = local[ni];
                matrix_delta<DV, true>(delta, p.solve, frag, warp + ni * kWarps, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) frag[i] = delta[i];
            }
        } else {
            __syncthreads();
            // Each value tile reads only its own R columns, so R can become Delta in place.
#pragma unroll
            for (int n = warp; n < NT; n += kWarps) {
                float delta[4]{};
                matrix_delta<DV>(delta, p.solve, sm.delta, n, lane);
                const int col = n * 8 + t * 2;
                __syncwarp();
                store_vec(sm.delta + value_index<DV>(g, col), make_float2(delta[0], delta[1]));
                store_vec(sm.delta + value_index<DV>(g + 8, col), make_float2(delta[2], delta[3]));
            }
            __syncthreads();
        }

        if constexpr (NT >= kWarps) {
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                const int n = warp + ni * kWarps;
                history[ni][0] *= p.prefix[g];
                history[ni][1] *= p.prefix[g];
                history[ni][2] *= p.prefix[g + 8];
                history[ni][3] *= p.prefix[g + 8];
                matrix_delta<DV, Private>(history[ni], p.mqk, Private ? local[ni] : sm.delta, n,
                                          lane);
                store_output(args, history[ni], chunk, head, value_start, n, lane);
            }
        } else if (warp >= NT && warp < 2 * NT) {
            const int n = warp - NT;
            history[0][0] *= p.prefix[g];
            history[0][1] *= p.prefix[g];
            history[0][2] *= p.prefix[g + 8];
            history[0][3] *= p.prefix[g + 8];
            matrix_delta<DV>(history[0], p.mqk, sm.delta, n, lane);
            store_output(args, history[0], chunk, head, value_start, n, lane);
        }

        // S^T = gamma S^T + K^T diag(suffix) Delta. The master state stays FP32 within the chunk.
        // Convert Delta only for this MMA and reuse its fragment across all key tiles.
        // The output branch above consumes the original FP32 Delta through TF32 MMA.
        unsigned delta_b[NPW][2];
#pragma unroll
        for (int ni = 0; ni < NPW; ++ni) {
            if constexpr (Private) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float2 x = transpose_values(local[ni][2 * r], local[ni][2 * r + 1], lane);
                    const int at   = 2 * t + 8 * r;
                    delta_b[ni][r] = pack_bf16x2(p.suffix[at] * x.x, p.suffix[at + 1] * x.y);
                }
            } else {
                const int col = (n_start + ni * kWarps) * 8 + g;
                delta_b[ni][0] =
                    pack_bf16x2(p.suffix[2 * t] * sm.delta[value_index<DV>(2 * t, col)],
                                p.suffix[2 * t + 1] * sm.delta[value_index<DV>(2 * t + 1, col)]);
                delta_b[ni][1] =
                    pack_bf16x2(p.suffix[2 * t + 8] * sm.delta[value_index<DV>(2 * t + 8, col)],
                                p.suffix[2 * t + 9] * sm.delta[value_index<DV>(2 * t + 9, col)]);
            }
        }
#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key     = (m_start + mi * MW) * 16 + g;
            const float decay = p.prefix[kChunkSize - 1];
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                state[ni][mi][0] *= decay;
                state[ni][mi][1] *= decay;
                state[ni][mi][2] *= decay;
                state[ni][mi][3] *= decay;
            }
            unsigned af[4];
            load_transposed_bf16_a(qk.k, key - g, lane, af);
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                mma_bf16(state[ni][mi][0], state[ni][mi][1], state[ni][mi][2], state[ni][mi][3],
                         af[0], af[1], af[2], af[3], delta_b[ni][0], delta_b[ni][1]);
            }
        }
        // A BF16 or FP16 state is rounded to its storage at every chunk end, not only at the
        // call's end: a call that ends on the chunk grid then hands on exactly the state a longer
        // call carries past that point, so where a prefill cuts its calls cannot move the bytes.
        if constexpr (!std::is_same_v<StateT, float>) {
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
#pragma unroll
                for (int mi = 0; mi < MPW; ++mi) {
                    auto& frag = state[ni][mi];
                    round_pair(state_out, frag[0], frag[1]);
                    round_pair(state_out, frag[2], frag[3]);
                }
            }
        }
        __syncthreads();
        if (chunk + 2 < chunks) {
            load_stage<DV, Private>(sm.stage[chunk & 1], args, qk_workspace, control_workspace,
                                    head, value_start, chunk + 2, tid);
        }
    }
#pragma unroll
    for (int ni = 0; ni < NPW; ++ni) {
        const int n = n_start + ni * kWarps;
#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key   = (m_start + mi * MW) * 16 + g;
            const int value = value_start + n * 8 + t * 2;
            put_state(state_out, state_base + value * kStateDim + key, state[ni][mi][0]);
            put_state(state_out, state_base + (value + 1) * kStateDim + key, state[ni][mi][1]);
            put_state(state_out, state_base + value * kStateDim + key + 8, state[ni][mi][2]);
            put_state(state_out, state_base + (value + 1) * kStateDim + key + 8, state[ni][mi][3]);
        }
    }
}

template <int DV, class StateT, bool Private, class Inputs = Arguments>
__global__
__launch_bounds__(kThreads<DV, Private>, (DV >= 32 ? 2 : 4)) void chunk_recurrence_kernel(
    const __grid_constant__ Inputs inputs, const QkChunk* __restrict__ qk_workspace,
    const ControlChunk* __restrict__ control_workspace) {
    const auto& args = chunk_input(inputs);
    if constexpr (std::is_same_v<Inputs, PromptRows>) {
        qk_workspace += blockIdx.y * args.qk_heads;
        control_workspace += blockIdx.y * args.value_heads;
    }
    static_assert(!Private || DV >= 32);
    const auto* state_in = static_cast<const StateT*>(args.state_in);
    auto* state_out      = static_cast<StateT*>(args.state_out);
    constexpr int kWarps = kThreads<DV, Private> / 32;
    constexpr int NT     = DV / 8;
    constexpr int MW     = NT < kWarps ? kWarps / NT : 1;
    constexpr int MPW    = (kStateDim / 16) / MW;
    constexpr int NPW    = NT > kWarps ? NT / kWarps : 1;
    extern __shared__ __align__(256) unsigned char backing[];
    auto& sm      = *reinterpret_cast<RecurrenceShared<DV, Private>*>(backing);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int g = lane / 4, t = lane & 3;
    const int head        = blockIdx.x / (kStateDim / DV);
    const int value_start = blockIdx.x % (kStateDim / DV) * DV;
    const int n_start     = warp % NT;
    const int m_start     = NT < kWarps ? warp / NT : 0;
    const int chunks      = chunk_count(args.tokens);
    const auto state_base = static_cast<std::int64_t>(head) * kStateDim * kStateDim;

    // MMA accumulators describe S^T[key,value]. External state remains [value,key].
    float state[NPW][MPW][4];
#pragma unroll
    for (int ni = 0; ni < NPW; ++ni) {
        const int n = n_start + ni * kWarps;
#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key    = (m_start + mi * MW) * 16 + g;
            const int value  = value_start + n * 8 + t * 2;
            state[ni][mi][0] = state_value(state_in, state_base + value * kStateDim + key);
            state[ni][mi][1] = state_value(state_in, state_base + (value + 1) * kStateDim + key);
            state[ni][mi][2] = state_value(state_in, state_base + value * kStateDim + key + 8);
            state[ni][mi][3] =
                state_value(state_in, state_base + (value + 1) * kStateDim + key + 8);
        }
    }
    load_stage<DV, Private>(sm.stage[0], args, qk_workspace, control_workspace, head, value_start,
                            0, tid);
    if (chunks > 1)
        load_stage<DV, Private>(sm.stage[1], args, qk_workspace, control_workspace, head,
                                value_start, 1, tid);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks)
            cp_wait<1>();
        else
            cp_wait<0>();
        if constexpr (!Private) {
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                const int n = n_start + ni * kWarps;
#pragma unroll
                for (int mi = 0; mi < MPW; ++mi) {
                    const int key = (m_start + mi * MW) * 16 + g;
                    const int col = n * 8 + t * 2;
                    store_vec(sm.snapshot + value_index<DV>(key, col),
                              make_float2(state[ni][mi][0], state[ni][mi][1]));
                    store_vec(sm.snapshot + value_index<DV>(key + 8, col),
                              make_float2(state[ni][mi][2], state[ni][mi][3]));
                }
            }
        }
        __syncthreads();
        const auto& stage     = sm.stage[chunk & 1];
        const ControlChunk& p = stage.control;
        const QkChunk& qk     = stage.qk;
        float history[NPW][4]{};

        // A private warp owns every row of its value tiles. R and Delta can
        // stay in the four-register accumulator layout through the solve.
        float local[NPW][4];
        if constexpr (NT >= kWarps) {
            float prediction[NPW][4]{};
#pragma unroll
            for (int k = 0; k < kStateDim; k += 16) {
                unsigned ka0[4], ka1[4], qa[4];
                load_vector_tf32_a(qk.k, k, lane, ka0);
                load_vector_tf32_a(qk.k, k + 8, lane, ka1);
                load_vector_bf16_a(qk.q, k, lane, qa);
#pragma unroll
                for (int ni = 0; ni < NPW; ++ni) {
                    float b0, b1, b2, b3;
                    if constexpr (Private) {
                        static_assert(MW == 1 && MPW == kStateDim / 16);
                        const auto& frag = state[ni][k / 16];
                        const float2 lo  = transpose_values(frag[0], frag[1], lane);
                        const float2 hi  = transpose_values(frag[2], frag[3], lane);
                        b0               = lo.x;
                        b1               = lo.y;
                        b2               = hi.x;
                        b3               = hi.y;
                    } else {
                        const int n = warp + ni * kWarps;
                        b0          = sm.snapshot[value_index<DV>(k + 2 * t, n * 8 + g)];
                        b1          = sm.snapshot[value_index<DV>(k + 2 * t + 1, n * 8 + g)];
                        b2          = sm.snapshot[value_index<DV>(k + 2 * t + 8, n * 8 + g)];
                        b3          = sm.snapshot[value_index<DV>(k + 2 * t + 9, n * 8 + g)];
                    }
                    mma_tf32_bits(prediction[ni][0], prediction[ni][1], prediction[ni][2],
                                  prediction[ni][3], ka0[0], ka0[1], ka0[2], ka0[3],
                                  __float_as_uint(b0), __float_as_uint(b1));
                    mma_tf32_bits(prediction[ni][0], prediction[ni][1], prediction[ni][2],
                                  prediction[ni][3], ka1[0], ka1[1], ka1[2], ka1[3],
                                  __float_as_uint(b2), __float_as_uint(b3));
                    mma_bf16(history[ni][0], history[ni][1], history[ni][2], history[ni][3], qa[0],
                             qa[1], qa[2], qa[3], pack_bf16x2(b0, b1), pack_bf16x2(b2, b3));
                }
            }
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                store_residual<DV, Private>(Private ? local[ni] : sm.delta, stage.value,
                                            prediction[ni], p.prefix, warp + ni * kWarps, lane);
            }
        } else {
            if (warp < 2 * NT) {
                const bool query = warp >= NT;
                const int n      = warp % NT;
                if (query) {
#pragma unroll
                    for (int k = 0; k < kStateDim; k += 16) {
                        unsigned af[4], b0, b1;
                        load_vector_bf16_a(qk.q, k, lane, af);
                        load_bf16_b<DV>(sm.snapshot, k, n, lane, b0, b1);
                        mma_bf16(history[0][0], history[0][1], history[0][2], history[0][3], af[0],
                                 af[1], af[2], af[3], b0, b1);
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < kStateDim; k += 8) {
                        unsigned af[4];
                        load_vector_tf32_a(qk.k, k, lane, af);
                        mma_tf32_bits(
                            history[0][0], history[0][1], history[0][2], history[0][3], af[0],
                            af[1], af[2], af[3],
                            __float_as_uint(sm.snapshot[value_index<DV>(k + 2 * t, n * 8 + g)]),
                            __float_as_uint(
                                sm.snapshot[value_index<DV>(k + 2 * t + 1, n * 8 + g)]));
                    }
                    store_residual<DV>(sm.delta, stage.value, history[0], p.prefix, n, lane);
                }
            }
        }
        if constexpr (Private) {
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                float delta[4]{};
                auto& frag = local[ni];
                matrix_delta<DV, true>(delta, p.solve, frag, warp + ni * kWarps, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) frag[i] = delta[i];
            }
        } else {
            __syncthreads();
            // Each value tile reads only its own R columns, so R can become Delta in place.
#pragma unroll
            for (int n = warp; n < NT; n += kWarps) {
                float delta[4]{};
                matrix_delta<DV>(delta, p.solve, sm.delta, n, lane);
                const int col = n * 8 + t * 2;
                __syncwarp();
                store_vec(sm.delta + value_index<DV>(g, col), make_float2(delta[0], delta[1]));
                store_vec(sm.delta + value_index<DV>(g + 8, col), make_float2(delta[2], delta[3]));
            }
            __syncthreads();
        }

        if constexpr (NT >= kWarps) {
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                const int n = warp + ni * kWarps;
                history[ni][0] *= p.prefix[g];
                history[ni][1] *= p.prefix[g];
                history[ni][2] *= p.prefix[g + 8];
                history[ni][3] *= p.prefix[g + 8];
                matrix_delta<DV, Private>(history[ni], p.mqk, Private ? local[ni] : sm.delta, n,
                                          lane);
                store_output(args, history[ni], chunk, head, value_start, n, lane);
            }
        } else if (warp >= NT && warp < 2 * NT) {
            const int n = warp - NT;
            history[0][0] *= p.prefix[g];
            history[0][1] *= p.prefix[g];
            history[0][2] *= p.prefix[g + 8];
            history[0][3] *= p.prefix[g + 8];
            matrix_delta<DV>(history[0], p.mqk, sm.delta, n, lane);
            store_output(args, history[0], chunk, head, value_start, n, lane);
        }

        // S^T = gamma S^T + K^T diag(suffix) Delta. The master state stays FP32 within the chunk.
        // Convert Delta only for this MMA and reuse its fragment across all key tiles.
        // The output branch above consumes the original FP32 Delta through TF32 MMA.
        unsigned delta_b[NPW][2];
#pragma unroll
        for (int ni = 0; ni < NPW; ++ni) {
            if constexpr (Private) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float2 x = transpose_values(local[ni][2 * r], local[ni][2 * r + 1], lane);
                    const int at   = 2 * t + 8 * r;
                    delta_b[ni][r] = pack_bf16x2(p.suffix[at] * x.x, p.suffix[at + 1] * x.y);
                }
            } else {
                const int col = (n_start + ni * kWarps) * 8 + g;
                delta_b[ni][0] =
                    pack_bf16x2(p.suffix[2 * t] * sm.delta[value_index<DV>(2 * t, col)],
                                p.suffix[2 * t + 1] * sm.delta[value_index<DV>(2 * t + 1, col)]);
                delta_b[ni][1] =
                    pack_bf16x2(p.suffix[2 * t + 8] * sm.delta[value_index<DV>(2 * t + 8, col)],
                                p.suffix[2 * t + 9] * sm.delta[value_index<DV>(2 * t + 9, col)]);
            }
        }
#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key     = (m_start + mi * MW) * 16 + g;
            const float decay = p.prefix[kChunkSize - 1];
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                state[ni][mi][0] *= decay;
                state[ni][mi][1] *= decay;
                state[ni][mi][2] *= decay;
                state[ni][mi][3] *= decay;
            }
            unsigned af[4];
            load_transposed_bf16_a(qk.k, key - g, lane, af);
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                mma_bf16(state[ni][mi][0], state[ni][mi][1], state[ni][mi][2], state[ni][mi][3],
                         af[0], af[1], af[2], af[3], delta_b[ni][0], delta_b[ni][1]);
            }
        }
        // A BF16 or FP16 state is rounded to its storage at every chunk end, not only at the
        // call's end: a call that ends on the chunk grid then hands on exactly the state a longer
        // call carries past that point, so where a prefill cuts its calls cannot move the bytes.
        if constexpr (!std::is_same_v<StateT, float>) {
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
#pragma unroll
                for (int mi = 0; mi < MPW; ++mi) {
                    auto& frag = state[ni][mi];
                    round_pair(state_out, frag[0], frag[1]);
                    round_pair(state_out, frag[2], frag[3]);
                }
            }
        }
        __syncthreads();
        if (chunk + 2 < chunks) {
            load_stage<DV, Private>(sm.stage[chunk & 1], args, qk_workspace, control_workspace,
                                    head, value_start, chunk + 2, tid);
        }
    }
#pragma unroll
    for (int ni = 0; ni < NPW; ++ni) {
        const int n = n_start + ni * kWarps;
#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key   = (m_start + mi * MW) * 16 + g;
            const int value = value_start + n * 8 + t * 2;
            put_state(state_out, state_base + value * kStateDim + key, state[ni][mi][0]);
            put_state(state_out, state_base + (value + 1) * kStateDim + key, state[ni][mi][1]);
            put_state(state_out, state_base + value * kStateDim + key + 8, state[ni][mi][2]);
            put_state(state_out, state_base + (value + 1) * kStateDim + key + 8, state[ni][mi][3]);
        }
    }
}


using BF=__nv_bfloat16;
template<class T> void compare(const std::vector<T>&a,const std::vector<T>&b){
 EXPECT(a.size()==b.size()); EXPECT(!memcmp(a.data(),b.data(),a.size()*sizeof(T)));
}
template<int DV,bool Private,class State>void grouped(const PromptRows&rows,int count,const QkChunk*qk,const ControlChunk*c){
 constexpr int bytes=sizeof(RecurrenceShared<DV,Private>);
 chunk_recurrence_kernel<DV,State,Private,PromptRows>
  <<<dim3(32*128/DV,count),kThreads<DV,Private>,bytes,stream>>>(rows,qk,c);
}
template<class State>
void test(int id){
 constexpr int S=128*128*32,N=8,VP=32*128,QP=16*128,V=VP*16,Q=QP*16;
 Mem<BF>q(N*Q),k(N*Q),v(N*V),o1(N*V),o2(N*V);
 Mem<float>g(N*16*32),b(N*16*32);
 Mem<State>in(N*S),s1(N*S),s2(N*S);
 Mem<QkChunk>qk1(N*16),qk2(N*16);
 Mem<ControlChunk>c1(N*32),c2(N*32);
 auto gen=[](){return std::generate_canonical<float,24>(rng);};
 for(auto*x:{&q,&k,&v}){for(auto&t:x->host)t=BF(gen()*2-1);x->put();}
 for(auto&t:g.host)t=-0.2f*gen();
 for(auto&t:b.host)t=gen();
 for(auto&t:in.host)t=State((gen()-0.5f)*0.1f);
 g.put(); b.put(); in.put();
 constexpr int bytes=sizeof(RecurrenceShared<32,false>);
 auto configure=[](auto func,int size){CUDA_CHECK(cudaFuncSetAttribute(func,cudaFuncAttributeMaxDynamicSharedMemorySize,size));};
 configure(baseline_chunk_recurrence_kernel<32,State,false>,bytes);
 configure(chunk_recurrence_kernel<32,State,false,PromptRows>,bytes);
 configure(chunk_recurrence_kernel<32,State,true,PromptRows>,sizeof(RecurrenceShared<32,true>));
 configure(chunk_recurrence_kernel<64,State,true,PromptRows>,sizeof(RecurrenceShared<64,true>));
 for(int n:{2,4,6,8})for(int t:{1,3,7,12,16,0}){
   PromptRows old{},now{};
   for(int j=0;j<n;++j){
     int r=(j*3+1)%8;
     int l=t?t:1+(7*j+5)%16;
     old.rows[j]={q.d+r*Q,k.d+r*Q,v.d+r*V,g.d+512*r,b.d+512*r,
      in.d+S*r,s1.d+S*r,o1.d+V*r,16,32,l,1/std::sqrt(128.f),DType(id)};
     EXPECT(old.rows[j].tokens==l);auto&a=now.rows[j];a=old.rows[j];a.out=o2.d+V*r; a.state_out=s2.d+S*r;
   }
   auto baseprep=[&](){for(int j=0;j<n;++j)
       baseline_prepare_kernel<true><<<32,256,0,stream>>>(old.rows[j],qk1.d+j*16,c1.d+j*32);};
   auto base=[&](){for(int j=0;j<n;++j){
       baseline_prepare_kernel<true><<<32,256,0,stream>>>(old.rows[j],qk1.d+j*16,c1.d+j*32);
       baseline_chunk_recurrence_kernel<32,State,false><<<128,256,bytes,stream>>>(old.rows[j],qk1.d+j*16,c1.d+j*32);
    }};
   auto prep=[&](){prepare_kernel<true><<<dim3(32,n),256,0,stream>>>(now,qk2.d,c2.d);};
   auto alt=[&](){prep(); grouped<32,false,State>(now,n,qk2.d,c2.d);};
   auto alt32=[&](){prep(); grouped<32,true,State>(now,n,qk2.d,c2.d);};
   auto alt64=[&](){prep(); grouped<64,true,State>(now,n,qk2.d,c2.d);};
   o1.put();s1.put();qk1.put();c1.put();base();finish();
   auto gold_state=s1.get(); auto gold_out=o1.get();
   auto verify=[&](auto impl,const char*variant){
      o2.put();s2.put();qk2.put();c2.put();impl();finish();
      compare(qk1.get(),qk2.get()); compare(c1.get(),c2.get());
      auto output=o2.get();auto state=s2.get();
      bool pass=!memcmp(gold_state.data(),state.data(),s1.bytes())&&!memcmp(gold_out.data(),output.data(),o1.bytes());
      if(!pass)fprintf(stderr,"mismatch %s id=%d rows=%d tokens=%d\n",variant,id,n,t);
      return pass;
   };
   EXPECT(verify(alt,"dv32"));
   bool ok32=verify(alt32,"private32");
   bool ok64=verify(alt64,"private64");
   if(n>=4)run("prepare",n,t,id,baseprep,prep,32);
   run(n>=4?"combined":"two",n,t,id,base,alt,20);
   if(n>=4&&ok32)run("private32",n,t,id,base,alt32,16);
   if(n>=4&&ok64)run("private64",n,t,id,base,alt64,16);
   if(n==8)run("graph",n,t,id,base,alt,20,true);
   for(int j=0;j<n;++j){
     old.rows[j].state_in=old.rows[j].state_out;
     now.rows[j].state_in=now.rows[j].state_out;
   }
   auto restore=[&](auto&m){CUDA_CHECK(cudaMemcpyAsync(m.d,in.d,in.bytes(),cudaMemcpyDeviceToDevice,stream));};
   restore(s1);restore(s2);o1.put();o2.put();base();alt();finish();
   compare(s1.get(),s2.get());compare(o1.get(),o2.get());
 }
}
}
int main(){using namespace ninferno::ops::detail::gated_delta_net::chunked;
 start();test<float>(0);test<BF>(1);test<__half>(2);stop();}
