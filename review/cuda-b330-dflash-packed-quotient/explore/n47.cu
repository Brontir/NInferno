#include "bench.h"
#include <math_constants.h>
namespace proj {
#define NINFERNO_FMA_MMA 0
#define NINFERNO_SM75_MMA 0
#define NINFERNO_HAS_CP_ASYNC 1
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

constexpr int kDim=128;
enum class Cache{ca,cg};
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
template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
__device__ __forceinline__ int swizzle_128(int row, int column) {
    return (((column >> 3) ^ (row & 7)) << 3) | (column & 7);
}
template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}
struct DflashRopeFrequencies {
    double values[64];

    __device__ __forceinline__ double operator[](int pair) const { return values[pair]; }
};

inline constexpr DflashRopeFrequencies kDflashRopeTable{{
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132863e-01,
    4.69758881670649164e-01, 3.65174127254837722e-01, 2.83873596475875456e-01,
    2.20673406908458991e-01, 1.71543789634287902e-01, 1.33352143216332403e-01,
    1.03663292843769794e-01, 8.05842187761481865e-02, 6.26433536656885587e-02,
    4.86967525165863113e-02, 3.78551524925863012e-02, 2.94272717620928173e-02,
    2.28757320031839559e-02, 1.77827941003892293e-02, 1.38237222735789964e-02,
    1.07460782832131743e-02, 8.35362546957826163e-03, 6.49381631576211298e-03,
    5.04806571666747105e-03, 3.92418975848453627e-03, 3.05052789026702539e-03,
    2.37137370566165538e-03, 1.84342299240911056e-03, 1.43301257023696268e-03,
    1.11397385999480246e-03, 8.65964323360065387e-04, 6.73170382414498242e-04,
    5.23299114681494734e-04, 4.06794432108304740e-04, 3.16227766016837939e-04,
    2.45824406892019762e-04, 1.91095297497044048e-04, 1.48550801717277505e-04,
    1.15478198468945822e-04, 8.97687132447314224e-05, 6.97830584859866353e-05,
    5.42469093701132573e-05, 4.21696503428582224e-05, 3.27812115139345850e-05,
    2.54829674797934641e-05, 1.98095677855033870e-05, 1.53992652605949185e-05,
    1.19708503049572999e-05, 9.30572040929699043e-06, 7.23394162736674728e-06,
    5.62341325190349121e-06, 4.37144481261108992e-06, 3.39820832894255927e-06,
    2.64164832038609264e-06, 2.05352502645714607e-06, 1.59633854428794220e-06,
    1.24093776075171953e-06, 9.64661619911199141e-07, 7.49894209332455848e-07,
    5.82941534713607427e-07, 4.53158363760081793e-07, 3.52269465147310129e-07,
    2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318135e-07,
    1.28639694493697462e-07,
}};

static __device__ __constant__ DflashRopeFrequencies kDflashRopeInvFrequency = kDflashRopeTable;

// sin and cos of an FP64 RoPE angle: the reduction to [-pi, pi] in FP64 (a position near 2^18
// times a frequency near 1 leaves an FP32 product a few hundredths of a radian off), the sine and
// cosine of the reduced angle in FP32. Full FP64 sincos costs some sixty FP64 instructions, which
// GeForce parts issue at 1/64 rate; this costs three.
__device__ __forceinline__ void rope_angle_sincos(double angle, float* sine, float* cosine) {
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const float reduced        = static_cast<float>(angle - nearbyint(angle * kInvTwoPi) * kTwoPi);
    sincosf(reduced, sine, cosine);
}

__device__ __forceinline__ void dflash_rope_sincos(const std::int32_t* positions, int token,
                                                   int pair, float* sine, float* cosine) {
    rope_angle_sincos(static_cast<double>(positions[token]) * kDflashRopeInvFrequency[pair], sine,
                      cosine);
}

union Q8Bf16PairBits {
    __nv_bfloat162 pair;
    unsigned bits;
};

__device__ __forceinline__ unsigned q8_bf16_pair_from_s8(unsigned values) {
    Q8Bf16PairBits biased;
    biased.bits          = __byte_perm(values, 0x43004300u, 0x7150) & 0xff7fff7fu;
    const unsigned signs = (values & 0x80u) | ((values & 0x8000u) << 8);
    Q8Bf16PairBits bias;
    bias.bits = 0x43004300u | signs;
    Q8Bf16PairBits result;
    result.pair = __hsub2_rn(biased.pair, bias.pair);
    return result.bits;
}

constexpr int kContextKVMaterializeLayers=5;
constexpr int kLayers  = static_cast<int>(kContextKVMaterializeLayers);
constexpr int kRows    = 1024;
constexpr int kHeadDim = 128;

__device__ __forceinline__ int context_column(int column, int width, int prefix) {
    return width == prefix ? column : column / prefix * width + column % prefix;
}

struct DeviceLayerView {
    const std::uint8_t* key_codes;
    const std::uint8_t* key_scales;
    const std::uint8_t* value_codes;
    const std::uint8_t* value_scales;
    const __nv_bfloat16* key_norm;
    __nv_bfloat16* cache_k;
    __half* cache_v;
    std::int32_t padded_capacity;
};

struct DeviceLayers {
    DeviceLayerView layer[kContextKVMaterializeLayers];
};

template <bool Shared = false>
__device__ __forceinline__ void store_key_head(const float* input, DeviceLayerView layer,
                                               const int* positions, const int* slots, int column,
                                               int width, int head) {
    const int lane = threadIdx.x & 31;
    const int j    = lane * 2;
    float x0 = input[j], x1 = input[j + 1], y0 = input[j + 64], y1 = input[j + 65];
    float sum           = warp_reduce_sum(x0 * x0 + x1 * x1 + y0 * y0 + y1 * y1);
    const float inverse = rsqrtf(__shfl_sync(0xffffffffU, sum, 0) / 128.0f + 1.e-6f);
    x0 *= inverse * __bfloat162float(layer.key_norm[j]);
    x1 *= inverse * __bfloat162float(layer.key_norm[j + 1]);
    y0 *= inverse * __bfloat162float(layer.key_norm[j + 64]);
    y1 *= inverse * __bfloat162float(layer.key_norm[j + 65]);
    float sin0, cos0, sin1, cos1;
    if constexpr (Shared) {
        // All heads in this CTA use the same physical column. Fused projection
        // warps have different columns and retain the independent path below.
        __shared__ float2 phases[64];
        if (threadIdx.x < 64) {
            float2 phase;
            dflash_rope_sincos(positions, column, threadIdx.x, &phase.x, &phase.y);
            phases[threadIdx.x] = phase;
        }
        __syncthreads();
        sin0 = phases[j].x;
        cos0 = phases[j].y;
        sin1 = phases[j + 1].x;
        cos1 = phases[j + 1].y;
    } else {
        dflash_rope_sincos(positions, column, j, &sin0, &cos0);
        dflash_rope_sincos(positions, column, j + 1, &sin1, &cos1);
    }
    const auto dst = 128LL * ((positions[column] & 2047) + (long long)layer.padded_capacity *
                                                               (head + 8 * slots[column / width]));
    auto* out      = reinterpret_cast<__nv_bfloat162*>(layer.cache_k + dst);
    if constexpr (Shared) {
        // Preserve the writer's contractions across the phase load.
        out[lane] =
            __floats2bfloat162_rn(fmaf(x0, cos0, -(y0 * sin0)), fmaf(x1, cos1, -(y1 * sin1)));
        out[lane + 32] =
            __floats2bfloat162_rn(fmaf(y0, cos0, x0 * sin0), fmaf(y1, cos1, x1 * sin1));
        return;
    }
    out[lane]      = __floats2bfloat162_rn(x0 * cos0 - y0 * sin0, x1 * cos1 - y1 * sin1);
    out[lane + 32] = __floats2bfloat162_rn(y0 * cos0 + x0 * sin0, y1 * cos1 + x1 * sin1);
}

union alignas(16) Bf16x8 {
    uint4 raw;
    __nv_bfloat162 pair[4];
};

template <bool Shared>
__global__ __launch_bounds__(256) void context_kv_key_post_kernel(
    const float* __restrict__ key_scratch, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ state_slots,
    DeviceLayers layers, std::int32_t batch_size, std::int32_t width, std::int32_t min_count,
    std::int32_t max_count) {
    const int packed_column   = static_cast<int>(blockIdx.x);
    // Short projections can validate the packed index before mapping a
    // potentially padded request, avoiding a second runtime division.
    const int index = Shared ? packed_column : context_column(packed_column, width, max_count);
    const int span  = Shared ? max_count : width;
    const int batch = index / span;
    const int local = index % span;
    const int count = counts[batch];
    if (count < min_count || count > max_count || local >= count) return;
    const int physical_column = Shared ? batch * width + local : index;
    const int layer_index     = static_cast<int>(blockIdx.y);
    const auto layer   = layers.layer[layer_index];
    const int head     = threadIdx.x >> 5;
    const float* input = key_scratch +
                         kRows * (packed_column + max_count * batch_size * layer_index) +
                         head * kHeadDim;
    store_key_head<Shared>(input, layer, positions, state_slots, physical_column, width, head);
}
constexpr int kStaticSharedBytesPerBlock=48*1024,kMaxSharedBytesPerBlock=99*1024;
template <class V, class T>
__device__ __forceinline__ V load_ldg(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return __ldg(reinterpret_cast<const V*>(ptr));
}
enum class Q8ScaleAccess : std::uint8_t { Direct, Shared };
enum class Q8ActivationStage : std::uint8_t {
    ActiveOnly,    // Stage the compile-time capacity, zero filling inactive tokens.
    PaddedZero,    // Also initialize MMA columns beyond the capacity.
    RuntimeActive, // Stage only live columns; the epilogue discards inactive columns.
};

template <int BlockTokens, int KWarps, int Stages, int MinBlocksPerSm, Q8ScaleAccess ScaleAccess,
          Cache ActivationCache = Cache::ca, Cache WeightCache = Cache::cg,
          Q8ActivationStage ActivationStage = Q8ActivationStage::ActiveOnly, int StaticK = 0,
          int TokenCapacity = BlockTokens, bool ExactTokens = false>
struct Q8A16SlicedKMmaSchedule {
    static_assert(KWarps == 2 || KWarps == 4 || KWarps == 8 || KWarps == 16);
    static_assert(BlockTokens >= 8 && BlockTokens % 8 == 0);
    static_assert(Stages == 1 || Stages == 2);
    static_assert(MinBlocksPerSm > 0);
    static_assert(TokenCapacity > 0 && TokenCapacity <= BlockTokens);
    static_assert(StaticK == 0 || (StaticK > 0 && StaticK % (KWarps * 64) == 0));
    template <int K, int Capacity, bool Exact = false>
    using with_problem =
        Q8A16SlicedKMmaSchedule<BlockTokens, KWarps, Stages, MinBlocksPerSm, ScaleAccess,
                                ActivationCache, WeightCache, ActivationStage, K, Capacity, Exact>;
    static constexpr int kBlockRows         = 16;
    static constexpr int kBlockTokens       = BlockTokens;
    static constexpr int kTokenCapacity     = TokenCapacity;
    static constexpr int kStaticK           = StaticK;
    static constexpr bool kExactTokens      = ExactTokens;
    static constexpr int kKWarps            = KWarps;
    static constexpr int kStages            = Stages;
    static constexpr int kMinBlocksPerSm    = MinBlocksPerSm;
    static constexpr auto kScaleAccess      = ScaleAccess;
    static constexpr auto kActivationCache  = ActivationCache;
    static constexpr auto kWeightCache      = WeightCache;
    static constexpr auto kActivationStage  = ActivationStage;
    static constexpr int kThreads           = KWarps * 32;
    static constexpr int kWarpK             = 64;
    static constexpr int kBlockK            = KWarps * kWarpK;
    static constexpr int kRowsPerLoaderWarp = kBlockRows / KWarps;
    static constexpr int kScaleBytesPerRow  = kBlockK / 16;
    static constexpr int kStagingBytes =
        Stages * (kBlockRows * kBlockK + KWarps * BlockTokens * kWarpK * 2 +
                  kBlockRows * (ScaleAccess == Q8ScaleAccess::Shared ? kScaleBytesPerRow : 1));
    static constexpr int kPartialBytes = KWarps * (BlockTokens / 8) * 32 * 16;
    static constexpr int kSharedBytes =
        kStagingBytes > kPartialBytes ? kStagingBytes : kPartialBytes;
    static constexpr bool kFitsSharedLimit = kSharedBytes <= kMaxSharedBytesPerBlock;
    // The same schedule over fewer token columns (and no more capacity than it holds).
    template <int Tokens>
    using with_block_tokens =
        Q8A16SlicedKMmaSchedule<Tokens, KWarps, Stages, MinBlocksPerSm, ScaleAccess,
                                ActivationCache, WeightCache, ActivationStage, StaticK,
                                (TokenCapacity < Tokens ? TokenCapacity : Tokens), ExactTokens>;
    // The same schedule with another staging depth: the stages only pipeline the loads, so every
    // column's K split and sum order stay the same.
    template <int S>
    using with_stages = Q8A16SlicedKMmaSchedule<BlockTokens, KWarps, S, MinBlocksPerSm, ScaleAccess,
                                                ActivationCache, WeightCache, ActivationStage,
                                                StaticK, TokenCapacity, ExactTokens>;
};

template <int Bytes>
__device__ __forceinline__ unsigned char* q8_shared_storage() {
    // No upper bound here: a tile over the build's shared memory (Turing's 64 KiB) compiles, and
    // its launch is refused on the host (*_prepare_shared). NINFERNO-SPECIAL(arch:sm75)
    if constexpr (Bytes > kStaticSharedBytesPerBlock) {
        extern __shared__ __align__(16) unsigned char dynamic_shared[];
        return dynamic_shared;
    } else {
        __shared__ __align__(16) unsigned char storage[Bytes];
        return storage;
    }
}

struct Q8LinearOperands {
    const __nv_bfloat16* x;
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    std::int32_t rows;
    std::int32_t k;
    std::int32_t tokens;
    std::int32_t padded_k;
};

struct LinearBf16Output {
    __nv_bfloat16* data;
    std::int32_t rows;

    __device__ __forceinline__ __nv_bfloat16* at(int row, int token) const {
        return data + static_cast<std::int64_t>(token) * rows + row;
    }

    __device__ __forceinline__ void store(int row, int token, float value) const {
        *at(row, token) = __float2bfloat16_rn(value);
    }

    __device__ __forceinline__ void store_vector(int row, int token, uint4 values) const {
        store_vec(at(row, token), values);
    }
};
struct Q8SlicedKIdentityRows {
    static constexpr int kOutputRowsPerCta = 16;

    __device__ __forceinline__ int weight_row(int output_row0, int local_row) const {
        return output_row0 + local_row;
    }
};

__device__ __forceinline__ int q8_sliced_k_swizzle_64(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

// The contraction owns the shared layout; tiled launchers use the same type for opt-in capacity.
template <class Schedule>
union alignas(16) Q8SlicedKSharedStorage {
    struct {
        std::uint8_t codes[Schedule::kBlockRows][Schedule::kBlockK];
        __nv_bfloat16 activations[Schedule::kKWarps][Schedule::kBlockTokens * Schedule::kWarpK];
        std::uint8_t scales[Schedule::kBlockRows][Schedule::kScaleAccess == Q8ScaleAccess::Shared
                                                      ? Schedule::kScaleBytesPerRow
                                                      : 1];
    } staging[Schedule::kStages];

    float partial[Schedule::kKWarps * (Schedule::kBlockTokens / 8) * 32 * 4];
};

struct Q8IdentityColumns {
    __device__ __forceinline__ int operator()(int column) const { return column; }
};

template <class Schedule, bool FullWeights, class Output, class Epilogue,
          class RowPolicy = Q8SlicedKIdentityRows, class ColumnPolicy = Q8IdentityColumns>
__device__ __forceinline__ void q8_a16_sliced_k_mma(Q8LinearOperands operands, Output output,
                                                    Epilogue epilogue, RowPolicy row_policy = {},
                                                    int token_begin            = 0,
                                                    ColumnPolicy column_policy = {}) {
    constexpr bool kPrivate = FullWeights && requires { typename Schedule::WarpPrivate; };
    const auto stage_fence  = []() {
        if constexpr (kPrivate)
            __syncwarp();
        else
            __syncthreads();
    };
    constexpr int ActiveCols        = Schedule::kTokenCapacity;
    const auto* __restrict__ x      = operands.x;
    const auto* __restrict__ codes  = operands.codes;
    const auto* __restrict__ scales = operands.scales;
    const int columns               = Schedule::kExactTokens ? ActiveCols : operands.tokens;
    const int column_offset =
        Schedule::kExactTokens ? 0 : token_begin + static_cast<int>(blockIdx.y) * ActiveCols;
    const int live_columns =
        Schedule::kExactTokens ? ActiveCols : min(ActiveCols, columns - column_offset);
    const int kHidden             = Schedule::kStaticK > 0 ? Schedule::kStaticK : operands.k;
    const int padded_k            = Schedule::kStaticK > 0 ? Schedule::kStaticK : operands.padded_k;
    constexpr int kTileK          = Schedule::kWarpK;
    constexpr int kWarps          = Schedule::kKWarps;
    constexpr int kMmaRows        = Schedule::kBlockRows;
    constexpr int kRowsPerCta     = Schedule::kBlockRows;
    constexpr int kGroupK         = Schedule::kBlockK;
    const int kGroups             = (kHidden + kGroupK - 1) / kGroupK;
    constexpr int kTileCols       = Schedule::kBlockTokens;
    constexpr bool kRuntimeActive = Schedule::kActivationStage == Q8ActivationStage::RuntimeActive;
    static_assert(ActiveCols >= 1 && ActiveCols <= kTileCols);
    static_assert(RowPolicy::kOutputRowsPerCta <= kRowsPerCta);
    constexpr int kNt        = kTileCols / 8;
    constexpr unsigned kMask = 0xffffffffu;

    using SharedStorage = Q8SlicedKSharedStorage<Schedule>;

    static_assert(sizeof(SharedStorage) == Schedule::kSharedBytes);
    auto& shared   = *reinterpret_cast<SharedStorage*>(q8_shared_storage<sizeof(SharedStorage)>());
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int k_split = warp;

    const int cta_row0 = static_cast<int>(blockIdx.x) * RowPolicy::kOutputRowsPerCta;

    const auto stage_x = [&](int slot, int group_k0) {
        auto& b_shared              = shared.staging[slot].activations;
        constexpr bool kPaddedStage = Schedule::kActivationStage == Q8ActivationStage::PaddedZero;
        constexpr int kStageCols    = kPaddedStage ? kTileCols : ActiveCols;
        const int stage_columns     = kRuntimeActive ? live_columns : kStageCols;
        const int items_per_split   = stage_columns * (kTileK / 8);
        for (int item = lane; item < items_per_split; item += 32) {
            const int col = item / (kTileK / 8);
            const int k8  = item - col * (kTileK / 8);
            auto* dst     = &b_shared[warp][col * kTileK + q8_sliced_k_swizzle_64(col, k8 * 8)];
            const int kk  = group_k0 + warp * kTileK + k8 * 8;
            if constexpr (FullWeights) {
                if constexpr (!Schedule::kExactTokens && !kRuntimeActive) {
                    const int source_col = col < live_columns ? col : 0;
                    cp_async_zfill<16, Schedule::kActivationCache>(
                        dst,
                        &x[static_cast<std::int64_t>(column_policy(column_offset + source_col)) *
                               kHidden +
                           kk],
                        col < live_columns ? 16 : 0);
                } else if constexpr (kRuntimeActive || !kPaddedStage || ActiveCols == kTileCols) {
                    cp_async<16, Schedule::kActivationCache>(
                        dst,
                        &x[static_cast<std::int64_t>(column_policy(column_offset + col)) * kHidden +
                           kk]);
                } else {
                    const int source_col = col < ActiveCols ? col : 0;
                    cp_async_zfill<16, Schedule::kActivationCache>(
                        dst,
                        &x[static_cast<std::int64_t>(column_policy(column_offset + source_col)) *
                               kHidden +
                           kk],
                        col < ActiveCols ? 16 : 0);
                }
            } else {
                const bool valid     = col < live_columns && kk < kHidden;
                const int source_col = valid ? col : 0;
                cp_async_zfill<16, Schedule::kActivationCache>(
                    dst,
                    &x[static_cast<std::int64_t>(column_policy(column_offset + source_col)) *
                           kHidden +
                       (valid ? kk : 0)],
                    valid ? 16 : 0);
            }
        }
    };

    const auto stage_rows = [&](int slot, int group_k0) {
        auto& code_shared  = shared.staging[slot].codes;
        auto& scale_shared = shared.staging[slot].scales;
#pragma unroll
        for (int row_item = 0; row_item < Schedule::kRowsPerLoaderWarp; ++row_item) {
            const int row        = warp * Schedule::kRowsPerLoaderWarp + row_item;
            const int weight_row = row_policy.weight_row(cta_row0, row);
            for (int chunk = lane; chunk < kGroupK / 16; chunk += 32) {
                const int swizzled_chunk = chunk ^ (row & 7);
                auto* dst                = &code_shared[row][swizzled_chunk * 16];
                if (FullWeights ||
                    (weight_row < operands.rows && group_k0 + chunk * 16 < padded_k)) {
                    cp_async<16, Schedule::kWeightCache>(
                        dst, codes + static_cast<std::int64_t>(weight_row) * padded_k + group_k0 +
                                 chunk * 16);
                } else
                    store_vec(dst, make_uint4(0, 0, 0, 0));
            }
        }
        if constexpr (Schedule::kScaleAccess == Q8ScaleAccess::Shared) {
            constexpr int chunk_bytes = Schedule::kScaleBytesPerRow >= 16 ? 16 : 8;
            constexpr int chunks      = Schedule::kScaleBytesPerRow / chunk_bytes;
            for (int item = tid; item < kMmaRows * chunks; item += kWarps * 32) {
                const int row = item / chunks, chunk = item % chunks;
                const int weight_row = row_policy.weight_row(cta_row0, row);
                auto* dst            = &scale_shared[row][chunk * chunk_bytes];
                const int group      = group_k0 / 32 + chunk * (chunk_bytes / 2);
                if (FullWeights ||
                    (weight_row < operands.rows && group + chunk_bytes / 2 <= padded_k / 32 &&
                     (chunk_bytes == 8 || padded_k % 256 == 0))) {
                    const auto* src = scales +
                                      static_cast<std::int64_t>(weight_row) * (padded_k / 16) +
                                      group * 2;
                    if constexpr (chunk_bytes == 16)
                        cp_async<16, Schedule::kWeightCache>(dst, src);
                    else
                        cp_async<8, Cache::ca>(dst, src);
                } else {
#pragma unroll
                    for (int pair = 0; pair < chunk_bytes / 4; ++pair) {
                        unsigned value = 0;
                        if (weight_row < operands.rows && group + pair * 2 < padded_k / 32)
                            value = load_ldg<unsigned>(
                                scales + static_cast<std::int64_t>(weight_row) * (padded_k / 16) +
                                group * 2 + pair * 4);
                        *reinterpret_cast<unsigned*>(dst + pair * 4) = value;
                    }
                }
            }
        }
    };
    const auto stage_codes = [&](int slot, int group_k0) {
        if constexpr (kPrivate) {
            auto& code_shared = shared.staging[slot].codes;
            // Each warp stages all sixteen rows of its own 64-byte
            // stripe. The row XOR is a bijection even across stripes.
            static_assert(kTileK == 64 && kMmaRows == 16);
#pragma unroll
            for (int item = lane; item < kMmaRows * 4; item += 32) {
                const int row        = item / 4;
                const int chunk      = warp * 4 + (item % 4);
                const int weight_row = row_policy.weight_row(cta_row0, row);
                auto* dst            = &code_shared[row][(chunk ^ (row & 7)) * 16];
                cp_async<16, Schedule::kWeightCache>(
                    dst, codes + static_cast<std::int64_t>(weight_row) * padded_k + group_k0 +
                             chunk * 16);
            }
        } else {
            stage_rows(slot, group_k0);
        }
    };

    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    const int warp_koff = k_split * kTileK;
    float acc[kNt][4];
#pragma unroll
    for (int ni = 0; ni < kNt; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
        acc[ni][2] = 0.0f;
        acc[ni][3] = 0.0f;
    }

    stage_codes(0, 0);
    stage_x(0, 0);
    cp_commit();
    cp_wait<0>();
    stage_fence();

    constexpr int kGroupUnroll =
        Schedule::kStaticK > 0 && Schedule::kStaticK <= 6144 ? Schedule::kStaticK / kGroupK : 12;
#pragma unroll kGroupUnroll
    for (int group_index = 0; group_index < kGroups; ++group_index) {
        const int group_k0 = group_index * kGroupK;
        const int slot     = group_index % Schedule::kStages;
        auto& code_shared  = shared.staging[slot].codes;
        auto& b_shared     = shared.staging[slot].activations;
        auto& scale_shared = shared.staging[slot].scales;
        if constexpr (Schedule::kStages == 2) {
            if (group_index + 1 < kGroups) {
                stage_codes(slot ^ 1, group_k0 + kGroupK);
                stage_x(slot ^ 1, group_k0 + kGroupK);
                cp_commit();
            }
        }

        unsigned top_scale_pair, bot_scale_pair;
        if constexpr (kPrivate) {
            // Broadcast within each group of four lanes directly from
            // the read-only cache, avoiding the CTA-wide scale plane.
            const auto scale_at = [&](int row) {
                const int scale_row = row_policy.weight_row(cta_row0, row);
                return load_ldg<unsigned>(scales +
                                          static_cast<std::int64_t>(scale_row) * (padded_k / 16) +
                                          (group_k0 + warp_koff) / 16);
            };
            top_scale_pair = scale_at(gid);
            bot_scale_pair = scale_at(gid + 8);
        } else {
            unsigned lane_scale_pair = 0;
            if (lid < 2) {
                if constexpr (Schedule::kScaleAccess == Q8ScaleAccess::Shared) {
                    const int scale_row = gid + lid * 8;
                    lane_scale_pair     = *reinterpret_cast<const unsigned*>(
                        &scale_shared[scale_row][warp_koff / 16]);
                } else {
                    const int scale_row = row_policy.weight_row(cta_row0, gid + lid * 8);
                    if (FullWeights ||
                        (scale_row < operands.rows && group_k0 + warp_koff < padded_k))
                        lane_scale_pair = load_ldg<unsigned>(
                            scales + static_cast<std::int64_t>(scale_row) * (padded_k / 16) +
                            (group_k0 + warp_koff) / 16);
                }
            }
            top_scale_pair = __shfl_sync(kMask, lane_scale_pair, lane & ~3);
            bot_scale_pair = __shfl_sync(kMask, lane_scale_pair, (lane & ~3) + 1);
        }
#pragma unroll
        for (int group = 0; group < 2; ++group) {
            float group_acc[kNt][4];
#pragma unroll
            for (int ni = 0; ni < kNt; ++ni) {
                group_acc[ni][0] = 0.0f;
                group_acc[ni][1] = 0.0f;
                group_acc[ni][2] = 0.0f;
                group_acc[ni][3] = 0.0f;
            }
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ks              = group * 2 + ki;
                const int code_col        = ks * 16 + lid * 2;
                const auto load_code_pair = [&](int code_row, int col) {
                    const int chunk  = (warp_koff + col) >> 4;
                    const int offset = (chunk ^ (code_row & 7)) * 16 + (col & 15);
                    return static_cast<unsigned>(
                        *reinterpret_cast<const unsigned short*>(&code_shared[code_row][offset]));
                };
                const unsigned af0 = q8_bf16_pair_from_s8(load_code_pair(gid, code_col));
                const unsigned af1 = q8_bf16_pair_from_s8(load_code_pair(gid + 8, code_col));
                const unsigned af2 = q8_bf16_pair_from_s8(load_code_pair(gid, code_col + 8));
                const unsigned af3 = q8_bf16_pair_from_s8(load_code_pair(gid + 8, code_col + 8));
#pragma unroll
                for (int ni = 0; ni < kNt; ++ni) {
                    unsigned bf0, bf1;
                    const int br = ni * 8 + b_rin;
                    ldmatrix_x2(
                        bf0, bf1,
                        smem_addr(&b_shared[k_split][br * kTileK + q8_sliced_k_swizzle_64(
                                                                       br, ks * 16 + b_koff)]));
                    mma_bf16(group_acc[ni][0], group_acc[ni][1], group_acc[ni][2], group_acc[ni][3],
                             af0, af1, af2, af3, bf0, bf1);
                }
            }
            const unsigned top_bits = group == 0 ? top_scale_pair & 0xffffu : top_scale_pair >> 16;
            const unsigned bot_bits = group == 0 ? bot_scale_pair & 0xffffu : bot_scale_pair >> 16;
            const float top_scale   = (FullWeights || group_k0 + warp_koff + group * 32 < kHidden)
                                          ? __half2float(__ushort_as_half(top_bits))
                                          : 0.0f;
            const float bot_scale   = (FullWeights || group_k0 + warp_koff + group * 32 < kHidden)
                                          ? __half2float(__ushort_as_half(bot_bits))
                                          : 0.0f;
#pragma unroll
            for (int ni = 0; ni < kNt; ++ni) {
                acc[ni][0] = fmaf(group_acc[ni][0], top_scale, acc[ni][0]);
                acc[ni][1] = fmaf(group_acc[ni][1], top_scale, acc[ni][1]);
                acc[ni][2] = fmaf(group_acc[ni][2], bot_scale, acc[ni][2]);
                acc[ni][3] = fmaf(group_acc[ni][3], bot_scale, acc[ni][3]);
            }
        }

        if (group_index + 1 < kGroups) {
            stage_fence();
            if constexpr (Schedule::kStages == 1) {
                stage_codes(0, group_k0 + kGroupK);
                stage_x(0, group_k0 + kGroupK);
                cp_commit();
            }
            cp_wait<0>();
            stage_fence();
        }
    }

    __syncthreads();
    auto* partial = shared.partial;
    if ((k_split & 1) != 0) {
#pragma unroll
        for (int ni = 0; ni < kNt; ++ni) {
            store_vec(partial + ((warp * kNt + ni) * 32 + lane) * 4,
                      make_float4(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]));
        }
    }
    __syncthreads();

    if ((k_split & 1) == 0) {
#pragma unroll
        for (int ni = 0; ni < kNt; ++ni) {
            const float4 partner =
                load_vec<float4>(partial + (((warp + 1) * kNt + ni) * 32 + lane) * 4);
            acc[ni][0] += partner.x;
            acc[ni][1] += partner.y;
            acc[ni][2] += partner.z;
            acc[ni][3] += partner.w;
            if (k_split != 0) {
                store_vec(partial + ((warp * kNt + ni) * 32 + lane) * 4,
                          make_float4(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]));
            }
        }
    }
    __syncthreads();

    if (k_split == 0) {
        float* projected = partial;
#pragma unroll
        for (int ni = 0; ni < kNt; ++ni) {
            float4 sum = make_float4(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
#pragma unroll
            for (int split = 2; split < kWarps; split += 2) {
                const float4 value =
                    load_vec<float4>(partial + ((split * kNt + ni) * 32 + lane) * 4);
                sum.x += value.x;
                sum.y += value.y;
                sum.z += value.z;
                sum.w += value.w;
            }
            const int col0 = ni * 8 + 2 * lid;
            if constexpr (requires {
                              epilogue.store_fragment(output, cta_row0 + gid, column_offset + col0,
                                                      sum, operands.rows,
                                                      column_offset + live_columns);
                          }) {
                epilogue.store_fragment(output, cta_row0 + gid, column_offset + col0, sum,
                                        operands.rows, column_offset + live_columns);
            } else if constexpr (requires {
                                     epilogue.apply_row(
                                         output, cta_row0, column_offset,
                                         *reinterpret_cast<const float(*)[ActiveCols]>(partial),
                                         live_columns);
                                 }) {
                if (col0 < ActiveCols) {
                    projected[gid * kTileCols + col0]       = sum.x;
                    projected[(gid + 8) * kTileCols + col0] = sum.z;
                }
                if (col0 + 1 < ActiveCols) {
                    projected[gid * kTileCols + col0 + 1]       = sum.y;
                    projected[(gid + 8) * kTileCols + col0 + 1] = sum.w;
                }
            } else {
                const auto tile =
                    linear_output_tile<RowPolicy::kOutputRowsPerCta>(output, cta_row0);
                const auto store = [&](int row, int col, float value) {
                    if ((FullWeights || row < operands.rows) && col < live_columns)
                        tile.store(row, column_offset + col,
                                   epilogue.apply(row, column_offset + col, value));
                };
                store(cta_row0 + gid, col0, sum.x);
                store(cta_row0 + gid + 8, col0, sum.z);
                store(cta_row0 + gid, col0 + 1, sum.y);
                store(cta_row0 + gid + 8, col0 + 1, sum.w);
            }
        }
        if constexpr (requires {
                          epilogue.apply_row(output, cta_row0, column_offset,
                                             *reinterpret_cast<const float(*)[ActiveCols]>(partial),
                                             live_columns);
                      }) {
            __syncwarp();
            if (lane < kRowsPerCta && (FullWeights || cta_row0 + lane < operands.rows)) {
                float row_values[ActiveCols];
#pragma unroll
                for (int token = 0; token < ActiveCols; ++token) {
                    row_values[token] = projected[lane * kTileCols + token];
                }
                linear_finish_row(output, epilogue, cta_row0 + lane, column_offset, row_values,
                                  live_columns);
            }
        }
    }
}

namespace arm0 {
struct MaterializeProjectionEpilogue {
    DeviceLayerView layer;
    const int* positions;
    const int* counts;
    const int* slots;
    float* scratch;
    int layer_index, width, batch, min_count, max_count;
    bool value;

    __device__ void store(int row, int packed_column, float result) const {
        if (packed_column >= max_count * batch) return;
        const int column  = context_column(packed_column, width, max_count);
        const int request = column / width, count = counts[request];
        if (count < min_count || count > max_count || column % width >= count) return;
        if (!value)
            scratch[row + 1024LL * (packed_column + max_count * batch * layer_index)] = result;
        else {
            const auto dst     = row % 128 + 128LL * ((positions[column] & 2047) +
                                                  (long long)layer.padded_capacity *
                                                      (row / 128 + 8 * slots[request]));
            layer.cache_v[dst] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(result)));
        }
    }

    template <class Output>
    __device__ void store_fragment(const Output&, int row, int col, float4 sum, int,
                                   int columns) const {
        if (col < columns) {
            store(row, col, sum.x);
            store(row + 8, col, sum.z);
        }
        if (col + 1 < columns) {
            store(row, col + 1, sum.y);
            store(row + 8, col + 1, sum.w);
        }
    }
};

struct ContextPrefixColumns {
    int width, prefix;

    __device__ __forceinline__ int operator()(int column) const {
        return context_column(column, width, prefix);
    }
};

template <int Columns, int KWarps = 8>
using GroupedSchedule =
    Q8A16SlicedKMmaSchedule<Columns, KWarps, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::ActiveOnly, 5120>;

template <int Columns, int KWarps = 8>
__global__ __launch_bounds__(KWarps * 32, 1) void context_kv_grouped_kernel(
    const __nv_bfloat16* x, const int* positions, const int* counts, const int* slots,
    DeviceLayers layers, float* scratch, int width, int batch, int min_count, int max_count) {
    const int l        = blockIdx.z >> 1;
    const bool value   = (blockIdx.z & 1) != 0;
    const auto layer   = layers.layer[l];
    const auto* codes  = value ? layer.value_codes : layer.key_codes;
    const auto* scales = value ? layer.value_scales : layer.key_scales;
    const MaterializeProjectionEpilogue epilogue{layer, positions, counts,    slots,     scratch, l,
                                                 width, batch,     min_count, max_count, value};
    q8_a16_sliced_k_mma<GroupedSchedule<Columns, KWarps>, true>(
        Q8LinearOperands{x, codes, scales, 1024, 5120, max_count * batch, 5120},
        LinearBf16Output{nullptr, 0}, epilogue, Q8SlicedKIdentityRows{}, 0,
        ContextPrefixColumns{width, max_count});
}


}
namespace arm64 {
struct MaterializeProjectionEpilogue {
    DeviceLayerView layer;
    const int* positions;
    const int* counts;
    const int* slots;
    float* scratch;
    int layer_index, width, batch, min_count, max_count;
    bool value;

    __device__ void store(int row, int packed_column, float result) const {
        if (packed_column >= max_count * batch) return;
        const int column  = context_column(packed_column, width, max_count);
        const int request = column / width, count = counts[request];
        if (count < min_count || count > max_count || column % width >= count) return;
        if (!value)
            scratch[row + 1024LL * (packed_column + max_count * batch * layer_index)] = result;
        else {
            const auto dst     = row % 128 + 128LL * ((positions[column] & 2047) +
                                                  (long long)layer.padded_capacity *
                                                      (row / 128 + 8 * slots[request]));
            layer.cache_v[dst] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(result)));
        }
    }

    template <class Output>
    __device__ void store_fragment(const Output&, int row, int col, float4 sum, int,
                                   int columns) const {
        if (col < columns) {
            store(row, col, sum.x);
            store(row + 8, col, sum.z);
        }
        if (col + 1 < columns) {
            store(row, col + 1, sum.y);
            store(row + 8, col + 1, sum.w);
        }
    }
};

struct ContextPrefixColumns {
    int width, prefix,inv;

    __device__ __forceinline__ int operator()(int column) const {
        return column+(column*inv>>10)*(width-prefix);
    }
};

template <int Columns, int KWarps = 8>
using GroupedSchedule =
    Q8A16SlicedKMmaSchedule<Columns, KWarps, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::ActiveOnly, 5120>;

template <int Columns, int KWarps = 8>
__global__ __launch_bounds__(KWarps * 32, 1) void context_kv_grouped_kernel(
    const __nv_bfloat16* x, const int* positions, const int* counts, const int* slots,
    DeviceLayers layers, float* scratch, int width, int batch, int min_count, int max_count) {
    const int inv=(1023+max_count)/max_count;
    const int l        = blockIdx.z >> 1;
    const bool value   = (blockIdx.z & 1) != 0;
    const auto layer   = layers.layer[l];
    const auto* codes  = value ? layer.value_codes : layer.key_codes;
    const auto* scales = value ? layer.value_scales : layer.key_scales;
    const MaterializeProjectionEpilogue epilogue{layer, positions, counts,    slots,     scratch, l,
                                                 width, batch,     min_count, max_count, value};
    q8_a16_sliced_k_mma<GroupedSchedule<Columns, KWarps>, true>(
        Q8LinearOperands{x, codes, scales, 1024, 5120, max_count * batch, 5120},
        LinearBf16Output{nullptr, 0}, epilogue, Q8SlicedKIdentityRows{}, 0,
        ContextPrefixColumns{width, max_count,inv});
}


}
namespace arm65 {
struct MaterializeProjectionEpilogue {
    DeviceLayerView layer;
    const int* positions;
    const int* counts;
    const int* slots;
    float* scratch;
    int layer_index, width, batch, min_count, max_count;
    bool value;
    int inv;

    __device__ void store(int row, int packed_column, float result) const {
        if (packed_column >= max_count * batch) return;
        const int request=packed_column*inv>>10;
        const int local=packed_column-request*max_count;
        const int count=counts[request];
        if(count<min_count || count>max_count || local>=count)return;
        const int column=request*width+local;
        if (!value)
            scratch[row + 1024LL * (packed_column + max_count * batch * layer_index)] = result;
        else {
            const auto dst     = row % 128 + 128LL * ((positions[column] & 2047) +
                                                  (long long)layer.padded_capacity *
                                                      (row / 128 + 8 * slots[request]));
            layer.cache_v[dst] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(result)));
        }
    }

    template <class Output>
    __device__ void store_fragment(const Output&, int row, int col, float4 sum, int,
                                   int columns) const {
        if (col < columns) {
            store(row, col, sum.x);
            store(row + 8, col, sum.z);
        }
        if (col + 1 < columns) {
            store(row, col + 1, sum.y);
            store(row + 8, col + 1, sum.w);
        }
    }
};

struct ContextPrefixColumns {
    int width, prefix,inv;

    __device__ __forceinline__ int operator()(int column) const {
        return column+(column*inv>>10)*(width-prefix);
    }
};

template <int Columns, int KWarps = 8>
using GroupedSchedule =
    Q8A16SlicedKMmaSchedule<Columns, KWarps, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::ActiveOnly, 5120>;

template <int Columns, int KWarps = 8>
__global__ __launch_bounds__(KWarps * 32, 1) void context_kv_grouped_kernel(
    const __nv_bfloat16* x, const int* positions, const int* counts, const int* slots,
    DeviceLayers layers, float* scratch, int width, int batch, int min_count, int max_count) {
    const int inv=(1023+max_count)/max_count;
    const int l        = blockIdx.z >> 1;
    const bool value   = (blockIdx.z & 1) != 0;
    const auto layer   = layers.layer[l];
    const auto* codes  = value ? layer.value_codes : layer.key_codes;
    const auto* scales = value ? layer.value_scales : layer.key_scales;
    const MaterializeProjectionEpilogue epilogue{layer, positions, counts,    slots,     scratch, l,
                                                 width,batch,min_count,max_count,value,inv};
    q8_a16_sliced_k_mma<GroupedSchedule<Columns, KWarps>, true>(
        Q8LinearOperands{x, codes, scales, 1024, 5120, max_count * batch, 5120},
        LinearBf16Output{nullptr, 0}, epilogue, Q8SlicedKIdentityRows{}, 0,
        ContextPrefixColumns{width, max_count,inv});
}


}
namespace arm66 {
struct MaterializeProjectionEpilogue {
    DeviceLayerView layer;
    const int* positions;
    const int* counts;
    const int* slots;
    float* scratch;
    int layer_index, width, batch, min_count, max_count;
    bool value;
    int inv;

    __device__ void store(int row, int packed_column, float result) const {
        if (packed_column >= max_count * batch) return;
        const int request=packed_column*inv>>10;
        const int local=packed_column-request*max_count;
        const int count=counts[request];
        if(count<min_count || count>max_count || local>=count)return;
        const int column=request*width+local;
        if (!value)
            scratch[row + 1024LL * (packed_column + max_count * batch * layer_index)] = result;
        else {
            const auto dst     = row % 128 + 128LL * ((positions[column] & 2047) +
                                                  (long long)layer.padded_capacity *
                                                      (row / 128 + 8 * slots[request]));
            layer.cache_v[dst] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(result)));
        }
    }

    template <class Output>
    __device__ void store_fragment(const Output&, int row, int col, float4 sum, int,
                                   int columns) const {
        if (col < columns) {
            store(row, col, sum.x);
            store(row + 8, col, sum.z);
        }
        if (col + 1 < columns) {
            store(row, col + 1, sum.y);
            store(row + 8, col + 1, sum.w);
        }
    }
};

struct ContextPrefixColumns {
    int width, prefix,inv;

    __device__ __forceinline__ int operator()(int column) const {
        return column+(column*inv>>10)*(width-prefix);
    }
};

template <int Columns, int KWarps = 8>
using GroupedSchedule =
    Q8A16SlicedKMmaSchedule<Columns, KWarps, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::ActiveOnly, 5120>;

template <int Columns, int KWarps = 8>
__global__ __launch_bounds__(KWarps * 32, 1) void context_kv_grouped_kernel(
    const __nv_bfloat16* x, const int* positions, const int* counts, const int* slots,
    DeviceLayers layers, float* scratch, int width, int batch, int min_count, int max_count,int inv) {
    const int l        = blockIdx.z >> 1;
    const bool value   = (blockIdx.z & 1) != 0;
    const auto layer   = layers.layer[l];
    const auto* codes  = value ? layer.value_codes : layer.key_codes;
    const auto* scales = value ? layer.value_scales : layer.key_scales;
    const MaterializeProjectionEpilogue epilogue{layer, positions, counts,    slots,     scratch, l,
                                                 width,batch,min_count,max_count,value,inv};
    q8_a16_sliced_k_mma<GroupedSchedule<Columns, KWarps>, true>(
        Q8LinearOperands{x, codes, scales, 1024, 5120, max_count * batch, 5120},
        LinearBf16Output{nullptr, 0}, epilogue, Q8SlicedKIdentityRows{}, 0,
        ContextPrefixColumns{width, max_count,inv});
}


}
namespace arm67 {
struct MaterializeProjectionEpilogue {
    DeviceLayerView layer;
    const int* positions;
    const int* counts;
    const int* slots;
    float* scratch;
    int layer_index, width, batch, min_count, max_count;
    bool value;
    int inv;

    __device__ void store(int row, int packed_column, float result) const {
        if (packed_column >= max_count * batch) return;
        const int request=packed_column*inv>>10;
        const int local=packed_column-request*max_count;
        const int count=counts[request];
        if(count<min_count || count>max_count || local>=count)return;
        const int column=request*width+local;
        if (!value)
            scratch[row + 1024LL * (packed_column + max_count * batch * layer_index)] = result;
        else {
            const auto dst     = row % 128 + 128LL * ((positions[column] & 2047) +
                                                  (long long)layer.padded_capacity *
                                                      (row / 128 + 8 * slots[request]));
            layer.cache_v[dst] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(result)));
        }
    }

    template <class Output>
    __device__ void store_fragment(const Output&, int row, int col, float4 sum, int,
                                   int columns) const {
        if (col < columns) {
            store(row, col, sum.x);
            store(row + 8, col, sum.z);
        }
        if (col + 1 < columns) {
            store(row, col + 1, sum.y);
            store(row + 8, col + 1, sum.w);
        }
    }
};

struct ContextPrefixColumns {
    int width, prefix,inv;

    __device__ __forceinline__ int operator()(int column) const {
        return column+(column*inv>>10)*(width-prefix);
    }
};

template <int Columns, int KWarps = 8>
using GroupedSchedule =
    Q8A16SlicedKMmaSchedule<Columns, KWarps,(Columns==8 ? 2 : 1),1,Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::ActiveOnly, 5120>;

template <int Columns, int KWarps = 8>
__global__ __launch_bounds__(KWarps * 32, 1) void context_kv_grouped_kernel(
    const __nv_bfloat16* x, const int* positions, const int* counts, const int* slots,
    DeviceLayers layers, float* scratch, int width, int batch, int min_count, int max_count,int inv) {
    const int l        = blockIdx.z >> 1;
    const bool value   = (blockIdx.z & 1) != 0;
    const auto layer   = layers.layer[l];
    const auto* codes  = value ? layer.value_codes : layer.key_codes;
    const auto* scales = value ? layer.value_scales : layer.key_scales;
    const MaterializeProjectionEpilogue epilogue{layer, positions, counts,    slots,     scratch, l,
                                                 width,batch,min_count,max_count,value,inv};
    q8_a16_sliced_k_mma<GroupedSchedule<Columns, KWarps>, true>(
        Q8LinearOperands{x, codes, scales, 1024, 5120, max_count * batch, 5120},
        LinearBf16Output{nullptr, 0}, epilogue, Q8SlicedKIdentityRows{}, 0,
        ContextPrefixColumns{width, max_count,inv});
}


}
namespace arm68 {
struct MaterializeProjectionEpilogue {
    DeviceLayerView layer;
    const int* positions;
    const int* counts;
    const int* slots;
    float* scratch;
    int layer_index, width, batch, min_count, max_count;
    bool value;
    int inv;

    __device__ void store(int row, int packed_column, float result) const {
        if (packed_column >= max_count * batch) return;
        const int request=packed_column*inv>>10;
        const int local=packed_column-request*max_count;
        const int count=counts[request];
        if(count<min_count || count>max_count || local>=count)return;
        const int column=request*width+local;
        if (!value)
            scratch[row + 1024LL * (packed_column + max_count * batch * layer_index)] = result;
        else {
            const auto dst     = row % 128 + 128LL * ((positions[column] & 2047) +
                                                  (long long)layer.padded_capacity *
                                                      (row / 128 + 8 * slots[request]));
            layer.cache_v[dst] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(result)));
        }
    }

    template <class Output>
    __device__ void store_fragment(const Output&, int row, int col, float4 sum, int,
                                   int columns) const {
        if (col < columns) {
            store(row, col, sum.x);
            store(row + 8, col, sum.z);
        }
        if (col + 1 < columns) {
            store(row, col + 1, sum.y);
            store(row + 8, col + 1, sum.w);
        }
    }
};

struct ContextPrefixColumns {
    int width, prefix,inv;

    __device__ __forceinline__ int operator()(int column) const {
        return column+(inv==0?int(column>=prefix):column*inv>>10)*(width-prefix);
    }
};

template <int Columns, int KWarps = 8>
using GroupedSchedule =
    Q8A16SlicedKMmaSchedule<Columns, KWarps, 1, 1, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                            Q8ActivationStage::ActiveOnly, 5120>;

template <int Columns, int KWarps = 8>
__global__ __launch_bounds__(KWarps * 32, 1) void context_kv_grouped_kernel(
    const __nv_bfloat16* x, const int* positions, const int* counts, const int* slots,
    DeviceLayers layers, float* scratch, int width, int batch, int min_count, int max_count) {
    const int inv=(1023+max_count)/max_count;
    const int l        = blockIdx.z >> 1;
    const bool value   = (blockIdx.z & 1) != 0;
    const auto layer   = layers.layer[l];
    const auto* codes  = value ? layer.value_codes : layer.key_codes;
    const auto* scales = value ? layer.value_scales : layer.key_scales;
    const MaterializeProjectionEpilogue epilogue{layer, positions, counts,    slots,     scratch, l,
                                                 width,batch,min_count,max_count,value,inv};
    q8_a16_sliced_k_mma<GroupedSchedule<Columns, KWarps>, true>(
        Q8LinearOperands{x, codes, scales, 1024, 5120, max_count * batch, 5120},
        LinearBf16Output{nullptr, 0}, epilogue, Q8SlicedKIdentityRows{}, 0,
        ContextPrefixColumns{width,max_count,batch<=2?0:inv});
}


}

constexpr int nweights=10*1024*5120;
struct Weights {
 std::vector<uint8_t> codes;
 std::vector<__half> scales;
 std::vector<B> norms;
 Buf<uint8_t> dc;
 Buf<__half> ds;
 Buf<B> dn;
 Weights():codes(nweights),scales(nweights/32),norms(vals<B>(5*128,1.f)),dc(codes.size()),ds(scales.size()),dn(norms.size()){
    for(auto& q:codes)q=rng()%256;
    for(auto& x:scales)x=__float2half((rng()%256+1)/32768.f);
    dc.up(codes);ds.up(scales);dn.up(norms);
 }
 float dot(int l,int r,bool value,const B* x)const{
   int off=((l*2+value)*1024+r)*5120;
   float sums[8]={};
   for(int g=0;g<160;++g){
      int d=0;
      for(int j=0;j<32;++j)d+=int8_t(codes[off+32*g+j])*int(128.f*float(x[32*g+j]));
      auto& sum=sums[(g/2)%8];sum=std::fma(float(d)/128.f,__half2float(scales[off/32+g]),sum);
   }
   float y=sums[0]+sums[1];
   for(int i=2;i<8;i+=2)y+=sums[i]+sums[i+1];
   return y;
 }
};
void trial(Weights& a,int W,int m,int Bn,int kind){
 const int pad=2048+(kind?16:0),N=m*Bn;
 const int stride=pad*1024*Bn;
 Buf<B> K(size_t(stride)*5),hidden(W*Bn*5120);
 Buf<__half> V(K.n);
 Buf<float> scratch(5*N*1024);
 Buf<int> pos(W*Bn),count(Bn),slots(Bn);
 DeviceLayers layers{};
 for(int l=0;l<5;l++){
   auto c=a.dc.p+l*2*1024*5120;
   auto r=reinterpret_cast<uint8_t*>(a.ds.p+l*2*1024*160);
   layers.layer[l]={c,r,c+1024*5120,r+1024*160*2,a.dn.p+128*l,K.p+stride*l,V.p+stride*l,pad};
 }
 std::vector<int> pp(pos.n,-1),live(Bn),ids(Bn);
 std::vector<B> x(hidden.n);
 for(auto& y:x)y=B((int(rng()%257)-128)/128.f);
 for(int b=0;b<Bn;b++){
   live[b]=!kind||!b?m:b%2?m-2:0;
   ids[b]=live[b]>0?Bn-1-b:-1;
   for(int t=0;t<live[b];t++)pp[b*W+t]=262140+2097152*b+t;
 }
 pos.up(pp);count.up(live);slots.up(ids);hidden.up(x);
 auto op=[&]<int C>(int id,bool prepare){
    const dim3 grid(64,(N+C-1)/C,10);
    #define DO_ARM(P) {\
       constexpr int size=P::GroupedSchedule<C>::kSharedBytes;\
       constexpr int bytes=size>48*1024?size:0;\
       auto fn=P::context_kv_grouped_kernel<C>;\
       if(prepare){if(bytes)CK(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));}\
       else fn<<<grid,256,bytes,s>>>(hidden.p,pos.p,count.p,slots.p,layers,scratch.p,W,Bn,0,m);\
    }
    #define DO_EXTRA(P) {\
       constexpr int size=P::GroupedSchedule<C>::kSharedBytes;\
       constexpr int bytes=size>48*1024?size:0;\
       auto fn=P::context_kv_grouped_kernel<C>;\
       if(prepare){if(bytes)CK(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));}\
       else fn<<<grid,256,bytes,s>>>(hidden.p,pos.p,count.p,slots.p,layers,scratch.p,W,Bn,0,m,(1023+m)/m);\
    }
        if(id==0) { DO_ARM(arm0); }
    if(id==64) { DO_ARM(arm64); }
    if(id==65) { DO_ARM(arm65); }
    if(id==66) { DO_EXTRA(arm66); }
    if(id==67) { DO_EXTRA(arm67); }
    if(id==68) { DO_ARM(arm68); }

    #undef DO_ARM
 };
 auto apply=[&](int id,bool prepare){
    if(id==67&&N<=8)op.template operator()<8>(id,prepare);
    else if(N<=16)op.template operator()<16>(id,prepare);
    else if(N<=24)op.template operator()<24>(id,prepare);
    else if(false)op.template operator()<32>(id,prepare);
    else op.template operator()<16>(id,prepare);
    if(!prepare){
        auto post=N>256?context_kv_key_post_kernel<false>:context_kv_key_post_kernel<true>;
        post<<<dim3(N,5),256,0,s>>>(scratch.p,pos.p,count.p,slots.p,layers,Bn,W,0,m);
    }
 };
 apply(0,true);
 for(int config:{64,65,66,67,68}){
   apply(config,true);
   auto launch=[&](bool cand){apply(cand?config:0,false);};
   std::vector<B> k;
   std::vector<__half> v;
   std::vector<float> q;
   K.reset();V.reset();scratch.reset();
   check(launch,[&](bool cand){
      if(cand){compare(k,K.get());compare(v,V.get());compare(q,scratch.get());}
      else{
       k=K.get();v=V.get();q=scratch.get();
       K.reset();V.reset();scratch.reset();
       if(config==64){
        for(int l=0;l<5;l++){
          int b=0,h=(l*5+3)%8,t=l%2?0:m-1;
          int col=b*W+t,base=l*stride+((h+8*ids[b])*pad+(pp[col]&2047))*128;
          float d[128];
          double sq=0;
          for(int r=0;r<128;++r){
            d[r]=a.dot(l,h*128+r,false,x.data()+col*5120);
            sq+=double(d[r])*d[r];
            if(!(N>=97&&N<=256))VALID(d[r]==q[((l*Bn+b)*m+t)*1024+h*128+r]);
            float vv=a.dot(l,h*128+r,true,x.data()+col*5120);
            VALID(float(v[base+r])==float(B(vv)));
          }
          double inv=1/std::sqrt(sq/128.+1.e-6);
          for(int r=0;r<64;++r){
            double angle=double(pp[col])*kDflashRopeTable.values[r];
            double d0=d[r]*inv*float(a.norms[l*128+r]),d1=d[r+64]*inv*float(a.norms[l*128+r+64]);
            double k0=d0*std::cos(angle)-d1*std::sin(angle),k1=d1*std::cos(angle)+d0*std::sin(angle);
            VALID(std::abs(k0-float(k[base+r]))<=.004*std::abs(k0)+.000003);
            VALID(std::abs(k1-float(k[base+r+64]))<=.004*std::abs(k1)+.000003);
          }
        }
       }
      }
   });
   auto label="v"+std::to_string(config);
   bench(label.c_str(),W,Bn,8,m,kind,N>512?1:3,launch);
 }
}
void run(){
 Weights a;
 for(int w:{4,11,16,22,32})trial(a,w,w,1,0);
 trial(a,16,1,1,1);
 trial(a,16,5,1,1);
 trial(a,16,3,2,1);
 trial(a,13,7,2,1);
 trial(a,16,10,2,1);
 trial(a,16,14,2,1);
 trial(a,16,6,3,1);
 trial(a,16,9,3,1);
}
}


int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");proj::run();CK(cudaStreamDestroy(s));return 0;}
