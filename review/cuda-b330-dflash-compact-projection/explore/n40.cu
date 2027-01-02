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
namespace arm0 {
template <int Rows, int Columns, int BlockK>
union alignas(16) MaterializeStorage {
    struct {
        __nv_bfloat16 code_values[Rows][BlockK];
        __nv_bfloat16 activations[Columns][BlockK];
        std::uint8_t codes[Rows][BlockK];
        std::uint16_t scales[Rows][BlockK / 32];
    } mainloop;

    float scores[Columns][Rows];
};

template <int Rows, int Columns, int BlockK, int ColumnWarps>
__global__ __launch_bounds__(Rows / 16 * ColumnWarps * 32, 1) void context_kv_mma_kernel(
    const __nv_bfloat16* hidden, const int* positions, const int* counts, const int* slots,
    DeviceLayers layers, float* key_scratch, int width, int batch, int min_count, int max_count) {
    constexpr int kBlockRows = Rows, kBlockK = BlockK;
    constexpr int kBlockColumns = Columns;
    constexpr int kColumnWarps  = ColumnWarps;
    constexpr int kWarps = Rows / 16 * kColumnWarps, kThreads = kWarps * 32;
    constexpr int kWarpColumns = Columns / kColumnWarps, kTokenMmas = kWarpColumns / 8;
    constexpr int kKTiles = 5120 / kBlockK;
    static_assert((Rows == 64 || Rows == 128) && Columns % (8 * ColumnWarps) == 0);
    static_assert(5120 % kBlockK == 0 && kThreads <= 1024);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_row = warp / kColumnWarps, warp_col = warp % kColumnWarps;
    const int gid = lane >> 2, lid = lane & 3;
    const int a_matrix = lane >> 3, a_rowoff = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_coloff = (a_matrix >> 1) << 3, b_row = lane & 7, b_coloff = ((lane >> 3) & 1) << 3;
    const int column_begin = blockIdx.y * Columns,
              live_columns = min(Columns, max_count * batch - column_begin);
    const int row_begin = blockIdx.x * Rows, layer_index = blockIdx.z >> 1;
    const bool value          = (blockIdx.z & 1) != 0;
    const auto layer          = layers.layer[layer_index];
    const auto* weight_codes  = value ? layer.value_codes : layer.key_codes;
    const auto* weight_scales = value ? layer.value_scales : layer.key_scales;
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& storage  = *reinterpret_cast<MaterializeStorage<Rows, Columns, BlockK>*>(shared_bytes);
    auto& mainloop = storage.mainloop;
    {
        float accumulators[kTokenMmas][4] = {};

        const auto stage_activation = [&](int k_tile) {
            const int k_begin    = k_tile * kBlockK;
            constexpr int kItems = kBlockColumns * (kBlockK / 8);
            for (int item = tid; item < kItems; item += kThreads) {
                const int column  = item / (kBlockK / 8);
                const int k8      = item - column * (kBlockK / 8);
                auto* destination = &mainloop.activations[column][swizzle_128(column, k8 * 8)];
                if (column < live_columns) {
                    cp_async<16, Cache::ca>(destination,
                                            hidden +
                                                static_cast<std::int64_t>(context_column(
                                                    column_begin + column, width, max_count)) *
                                                    5120 +
                                                k_begin + k8 * 8);
                } else {
                    cp_async_zfill<16, Cache::ca>(destination, hidden + k_begin + k8 * 8, 0);
                }
            }
        };

        const auto stage_weight = [&](int k_tile) {
            const int k_begin     = k_tile * kBlockK;
            constexpr int kChunks = kBlockRows * (kBlockK / 16);
            for (int item = tid; item < kChunks; item += kThreads) {
                const int local_row = item / (kBlockK / 16);
                const int chunk     = item - local_row * (kBlockK / 16);
                cp_async<16, Cache::cg>(
                    &mainloop.codes[local_row][chunk * 16],
                    weight_codes + static_cast<std::int64_t>(row_begin + local_row) * 5120 +
                        k_begin + chunk * 16);
            }
            for (int local_row = tid; local_row < kBlockRows; local_row += kThreads) {
                const std::int64_t group =
                    static_cast<std::int64_t>(row_begin + local_row) * (5120 / 32) + k_begin / 32;
                cp_async<kBlockK / 32 * sizeof(std::uint16_t)>(
                    &mainloop.scales[local_row][0], weight_scales + group * sizeof(std::uint16_t));
            }
        };

        // Signed Q8 codes are exactly representable in BF16. Apply the exact stored FP16
        // scale in FP32 after each 32-wide MMA group; never round a scaled weight to BF16.
        const auto decode_signed_codes = [&]() {
            constexpr int kChunksPerRow = kBlockK / 8;
            for (int item = tid; item < kBlockRows * kChunksPerRow; item += kThreads) {
                const int row      = item / kChunksPerRow;
                const int chunk    = item - row * kChunksPerRow;
                const int col      = chunk * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(&mainloop.codes[row][col]);
                Bf16x8 decoded;
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
                    const int q0        = static_cast<int>(static_cast<std::int8_t>(word & 0xffu));
                    const int q1 = static_cast<int>(static_cast<std::int8_t>((word >> 8) & 0xffu));
                    decoded.pair[pair] =
                        __floats2bfloat162_rn(static_cast<float>(q0), static_cast<float>(q1));
                }
                store_vec(&mainloop.code_values[row][swizzle_128(row, col)], decoded.raw);
            }
        };

        stage_activation(0);
        stage_weight(0);
        cp_commit();

#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            cp_wait<0>();
            __syncthreads();
            decode_signed_codes();
            __syncthreads();

            // Capture scales before the next async weight stage reuses their shared plane.
            float top_scales[kBlockK / 32], bottom_scales[kBlockK / 32];
#pragma unroll
            for (int g = 0; g < kBlockK / 32; ++g) {
                top_scales[g] =
                    __half2float(__ushort_as_half(mainloop.scales[warp_row * 16 + gid][g]));
                bottom_scales[g] =
                    __half2float(__ushort_as_half(mainloop.scales[warp_row * 16 + gid + 8][g]));
            }
            __syncthreads();
            const int next = k_tile + 1;
            if (next < kKTiles) {
                stage_weight(next);
                cp_commit();
            }

            const auto load_fragments = [&](int k_step, unsigned(&a)[4],
                                            unsigned(&b)[kTokenMmas][2]) {
                const int weight_row = warp_row * 16 + a_rowoff;
                const int weight_col = k_step * 16 + a_coloff;
                ldmatrix_x4(
                    a[0], a[1], a[2], a[3],
                    smem_addr(
                        &mainloop.code_values[weight_row][swizzle_128(weight_row, weight_col)]));
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const int activation_row = warp_col * kWarpColumns + token_mma * 8 + b_row;
                    const int activation_col = k_step * 16 + b_coloff;
                    ldmatrix_x2(b[token_mma][0], b[token_mma][1],
                                smem_addr(&mainloop.activations[activation_row][swizzle_128(
                                    activation_row, activation_col)]));
                }
            };

            unsigned a_fragments[2][4];
            unsigned b_fragments[2][kTokenMmas][2];
            load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
            for (int group = 0; group < kBlockK / 32; ++group) {
                float group_acc[kTokenMmas][4] = {};
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int k_step = 2 * group + step;
                    if (k_step + 1 < kBlockK / 16)
                        load_fragments(k_step + 1, a_fragments[step ^ 1], b_fragments[step ^ 1]);
#pragma unroll
                    for (int t = 0; t < kTokenMmas; ++t)
                        mma_bf16(group_acc[t][0], group_acc[t][1], group_acc[t][2], group_acc[t][3],
                                 a_fragments[step][0], a_fragments[step][1], a_fragments[step][2],
                                 a_fragments[step][3], b_fragments[step][t][0],
                                 b_fragments[step][t][1]);
                }
#pragma unroll
                for (int t = 0; t < kTokenMmas; ++t) {
                    accumulators[t][0] =
                        fmaf(group_acc[t][0], top_scales[group], accumulators[t][0]);
                    accumulators[t][1] =
                        fmaf(group_acc[t][1], top_scales[group], accumulators[t][1]);
                    accumulators[t][2] =
                        fmaf(group_acc[t][2], bottom_scales[group], accumulators[t][2]);
                    accumulators[t][3] =
                        fmaf(group_acc[t][3], bottom_scales[group], accumulators[t][3]);
                }
            }

            if (next < kKTiles) {
                __syncthreads();
                stage_activation(next);
                cp_commit();
            }
        }

        __syncthreads();
        auto& scores         = storage.scores;
        const int local_row0 = warp_row * 16 + gid;
        const int local_row1 = local_row0 + 8;
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const int column0 = warp_col * kWarpColumns + token_mma * 8 + 2 * lid;
            if (column0 < Columns) {
                scores[column0][local_row0] = accumulators[token_mma][0];
                scores[column0][local_row1] = accumulators[token_mma][2];
            }
            if (column0 + 1 < Columns) {
                scores[column0 + 1][local_row0] = accumulators[token_mma][1];
                scores[column0 + 1][local_row1] = accumulators[token_mma][3];
            }
        }
    }
    __syncthreads();
    for (int local = warp; local < live_columns; local += kWarps) {
        const int packed_column = column_begin + local;
        const int column        = context_column(packed_column, width, max_count);
        const int request       = column / width;
        const int count         = counts[request];
        if (count < min_count || count > max_count || column % width >= count) continue;
        if constexpr (Rows == 128) {
            if (!value) {
                store_key_head(storage.scores[local], layer, positions, slots, column, width,
                               row_begin / 128);
                continue;
            }
        }
        for (int r = lane; r < Rows; r += 32) {
            const int row      = row_begin + r;
            const float result = storage.scores[local][r];
            if (!value) {
                key_scratch[row + 1024LL * (packed_column + max_count * batch * layer_index)] =
                    result;
            } else {
                const auto dst     = row % 128 + 128LL * ((positions[column] & 2047) +
                                                      (long long)layer.padded_capacity *
                                                          (row / 128 + 8 * slots[request]));
                layer.cache_v[dst] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(result)));
            }
        }
    }
}


}
namespace arm45 {
template <int Rows, int Columns, int BlockK>
union alignas(16) MaterializeStorage {
    struct {
        __nv_bfloat16 code_values[Rows][BlockK];
        __nv_bfloat16 activations[Columns][BlockK];
        std::uint8_t codes[Rows][BlockK];
        std::uint16_t scales[Rows][BlockK / 32];
    } mainloop;

    float scores[Columns][Rows];
};

template <int Rows, int Columns, int BlockK, int ColumnWarps>
__global__ __launch_bounds__(Rows / 16 * ColumnWarps * 32, 1) void context_kv_mma_kernel(
    const __nv_bfloat16* hidden, const int* positions, const int* counts, const int* slots,
    DeviceLayers layers, float* key_scratch, int width, int batch, int min_count, int max_count) {
    constexpr int kBlockRows = Rows, kBlockK = BlockK;
    constexpr int kBlockColumns = Columns;
    constexpr int kColumnWarps  = ColumnWarps;
    constexpr int kWarps = Rows / 16 * kColumnWarps, kThreads = kWarps * 32;
    constexpr int kWarpColumns = Columns / kColumnWarps, kTokenMmas = kWarpColumns / 8;
    constexpr int kKTiles = 5120 / kBlockK;
    static_assert((Rows == 64 || Rows == 128) && Columns % (8 * ColumnWarps) == 0);
    static_assert(5120 % kBlockK == 0 && kThreads <= 1024);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_row = warp / kColumnWarps, warp_col = warp % kColumnWarps;
    const int gid = lane >> 2, lid = lane & 3;
    const int a_matrix = lane >> 3, a_rowoff = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_coloff = (a_matrix >> 1) << 3, b_row = lane & 7, b_coloff = ((lane >> 3) & 1) << 3;
    const int column_begin = blockIdx.y * Columns,
              live_columns = min(Columns, max_count * batch - column_begin);
    const int row_begin = blockIdx.x * Rows, layer_index = blockIdx.z >> 1;
    const bool value          = (blockIdx.z & 1) != 0;
    const auto layer          = layers.layer[layer_index];
    const auto* weight_codes  = value ? layer.value_codes : layer.key_codes;
    const auto* weight_scales = value ? layer.value_scales : layer.key_scales;
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& storage  = *reinterpret_cast<MaterializeStorage<Rows, Columns, BlockK>*>(shared_bytes);
    auto& mainloop = storage.mainloop;
    {
        float accumulators[kTokenMmas][4] = {};

        const auto stage_activation = [&](int k_tile) {
            const int k_begin    = k_tile * kBlockK;
            constexpr int kItems = kBlockColumns * (kBlockK / 8);
            for (int item = tid; item < kItems; item += kThreads) {
                const int column  = item / (kBlockK / 8);
                const int k8      = item - column * (kBlockK / 8);
                auto* destination = &mainloop.activations[column][swizzle_128(column, k8 * 8)];
                if (column < live_columns) {
                    cp_async<16, Cache::ca>(destination,
                                            hidden +
                                                static_cast<std::int64_t>(context_column(
                                                    column_begin + column, width, max_count)) *
                                                    5120 +
                                                k_begin + k8 * 8);
                } else {
                    cp_async_zfill<16, Cache::ca>(destination, hidden + k_begin + k8 * 8, 0);
                }
            }
        };

        const auto stage_weight = [&](int k_tile) {
            const int k_begin     = k_tile * kBlockK;
            constexpr int kChunks = kBlockRows * (kBlockK / 16);
            for (int item = tid; item < kChunks; item += kThreads) {
                const int local_row = item / (kBlockK / 16);
                const int chunk     = item - local_row * (kBlockK / 16);
                cp_async<16, Cache::cg>(
                    &mainloop.codes[local_row][chunk * 16],
                    weight_codes + static_cast<std::int64_t>(row_begin + local_row) * 5120 +
                        k_begin + chunk * 16);
            }
            for (int local_row = tid; local_row < kBlockRows; local_row += kThreads) {
                const std::int64_t group =
                    static_cast<std::int64_t>(row_begin + local_row) * (5120 / 32) + k_begin / 32;
                cp_async<kBlockK / 32 * sizeof(std::uint16_t)>(
                    &mainloop.scales[local_row][0], weight_scales + group * sizeof(std::uint16_t));
            }
        };

        // Signed Q8 codes are exactly representable in BF16. Apply the exact stored FP16
        // scale in FP32 after each 32-wide MMA group; never round a scaled weight to BF16.
        const auto decode_signed_codes = [&]() {
            constexpr int kChunksPerRow = kBlockK / 8;
            for (int item = tid; item < kBlockRows * kChunksPerRow; item += kThreads) {
                const int row      = item / kChunksPerRow;
                const int chunk    = item - row * kChunksPerRow;
                const int col      = chunk * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(&mainloop.codes[row][col]);
                Bf16x8 decoded;
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
                    Q8Bf16PairBits x;
                    x.bits             = q8_bf16_pair_from_s8(word);
                    decoded.pair[pair] = x.pair;
                }
                store_vec(&mainloop.code_values[row][swizzle_128(row, col)], decoded.raw);
            }
        };

        stage_activation(0);
        stage_weight(0);
        cp_commit();

#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            cp_wait<0>();
            __syncthreads();
            decode_signed_codes();
            __syncthreads();

            // Capture scales before the next async weight stage reuses their shared plane.
            float top_scales[kBlockK / 32], bottom_scales[kBlockK / 32];
#pragma unroll
            for (int g = 0; g < kBlockK / 32; ++g) {
                top_scales[g] =
                    __half2float(__ushort_as_half(mainloop.scales[warp_row * 16 + gid][g]));
                bottom_scales[g] =
                    __half2float(__ushort_as_half(mainloop.scales[warp_row * 16 + gid + 8][g]));
            }
            __syncthreads();
            const int next = k_tile + 1;
            if (next < kKTiles) {
                stage_weight(next);
                cp_commit();
            }

            const auto load_fragments = [&](int k_step, unsigned(&a)[4],
                                            unsigned(&b)[kTokenMmas][2]) {
                const int weight_row = warp_row * 16 + a_rowoff;
                const int weight_col = k_step * 16 + a_coloff;
                ldmatrix_x4(
                    a[0], a[1], a[2], a[3],
                    smem_addr(
                        &mainloop.code_values[weight_row][swizzle_128(weight_row, weight_col)]));
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const int activation_row = warp_col * kWarpColumns + token_mma * 8 + b_row;
                    const int activation_col = k_step * 16 + b_coloff;
                    ldmatrix_x2(b[token_mma][0], b[token_mma][1],
                                smem_addr(&mainloop.activations[activation_row][swizzle_128(
                                    activation_row, activation_col)]));
                }
            };

            unsigned a_fragments[2][4];
            unsigned b_fragments[2][kTokenMmas][2];
            load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
            for (int group = 0; group < kBlockK / 32; ++group) {
                float group_acc[kTokenMmas][4] = {};
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int k_step = 2 * group + step;
                    if (k_step + 1 < kBlockK / 16)
                        load_fragments(k_step + 1, a_fragments[step ^ 1], b_fragments[step ^ 1]);
#pragma unroll
                    for (int t = 0; t < kTokenMmas; ++t)
                        mma_bf16(group_acc[t][0], group_acc[t][1], group_acc[t][2], group_acc[t][3],
                                 a_fragments[step][0], a_fragments[step][1], a_fragments[step][2],
                                 a_fragments[step][3], b_fragments[step][t][0],
                                 b_fragments[step][t][1]);
                }
#pragma unroll
                for (int t = 0; t < kTokenMmas; ++t) {
                    accumulators[t][0] =
                        fmaf(group_acc[t][0], top_scales[group], accumulators[t][0]);
                    accumulators[t][1] =
                        fmaf(group_acc[t][1], top_scales[group], accumulators[t][1]);
                    accumulators[t][2] =
                        fmaf(group_acc[t][2], bottom_scales[group], accumulators[t][2]);
                    accumulators[t][3] =
                        fmaf(group_acc[t][3], bottom_scales[group], accumulators[t][3]);
                }
            }

            if (next < kKTiles) {
                __syncthreads();
                stage_activation(next);
                cp_commit();
            }
        }

        __syncthreads();
        auto& scores         = storage.scores;
        const int local_row0 = warp_row * 16 + gid;
        const int local_row1 = local_row0 + 8;
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const int column0 = warp_col * kWarpColumns + token_mma * 8 + 2 * lid;
            if (column0 < Columns) {
                scores[column0][local_row0] = accumulators[token_mma][0];
                scores[column0][local_row1] = accumulators[token_mma][2];
            }
            if (column0 + 1 < Columns) {
                scores[column0 + 1][local_row0] = accumulators[token_mma][1];
                scores[column0 + 1][local_row1] = accumulators[token_mma][3];
            }
        }
    }
    __syncthreads();
    for (int local = warp; local < live_columns; local += kWarps) {
        const int packed_column = column_begin + local;
        const int column        = context_column(packed_column, width, max_count);
        const int request       = column / width;
        const int count         = counts[request];
        if (count < min_count || count > max_count || column % width >= count) continue;
        if constexpr (Rows == 128) {
            if (!value) {
                store_key_head(storage.scores[local], layer, positions, slots, column, width,
                               row_begin / 128);
                continue;
            }
        }
        for (int r = lane; r < Rows; r += 32) {
            const int row      = row_begin + r;
            const float result = storage.scores[local][r];
            if (!value) {
                key_scratch[row + 1024LL * (packed_column + max_count * batch * layer_index)] =
                    result;
            } else {
                const auto dst     = row % 128 + 128LL * ((positions[column] & 2047) +
                                                      (long long)layer.padded_capacity *
                                                          (row / 128 + 8 * slots[request]));
                layer.cache_v[dst] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(result)));
            }
        }
    }
}


}
namespace arm46 {
template <int Rows, int Columns, int BlockK>
union alignas(16) MaterializeStorage {
    struct {
        __nv_bfloat16 code_values[Rows][BlockK];

        struct Stage {
            __nv_bfloat16 activations[Columns][BlockK];
            std::uint8_t codes[Rows][BlockK];
            std::uint16_t scales[Rows][BlockK / 32];
        } stage[2];
    } mainloop;

    float scores[Columns][Rows];
};

template <int Rows, int Columns, int BlockK, int ColumnWarps>
__global__ __launch_bounds__(Rows / 16 * ColumnWarps * 32, 1) void context_kv_mma_kernel(
    const __nv_bfloat16* hidden, const int* positions, const int* counts, const int* slots,
    DeviceLayers layers, float* key_scratch, int width, int batch, int min_count, int max_count) {
    constexpr int kBlockRows = Rows, kBlockK = BlockK;
    constexpr int kBlockColumns = Columns;
    constexpr int kColumnWarps  = ColumnWarps;
    constexpr int kWarps = Rows / 16 * kColumnWarps, kThreads = kWarps * 32;
    constexpr int kWarpColumns = Columns / kColumnWarps, kTokenMmas = kWarpColumns / 8;
    constexpr int kKTiles = 5120 / kBlockK;
    static_assert((Rows == 64 || Rows == 128) && Columns % (8 * ColumnWarps) == 0);
    static_assert(5120 % kBlockK == 0 && kThreads <= 1024);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_row = warp / kColumnWarps, warp_col = warp % kColumnWarps;
    const int gid = lane >> 2, lid = lane & 3;
    const int a_matrix = lane >> 3, a_rowoff = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_coloff = (a_matrix >> 1) << 3, b_row = lane & 7, b_coloff = ((lane >> 3) & 1) << 3;
    const int column_begin = blockIdx.y * Columns,
              live_columns = min(Columns, max_count * batch - column_begin);
    const int row_begin = blockIdx.x * Rows, layer_index = blockIdx.z >> 1;
    const bool value          = (blockIdx.z & 1) != 0;
    const auto layer          = layers.layer[layer_index];
    const auto* weight_codes  = value ? layer.value_codes : layer.key_codes;
    const auto* weight_scales = value ? layer.value_scales : layer.key_scales;
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& storage  = *reinterpret_cast<MaterializeStorage<Rows, Columns, BlockK>*>(shared_bytes);
    auto& mainloop = storage.mainloop;
    {
        float accumulators[kTokenMmas][4] = {};

        const auto stage_activation = [&](int k_tile) {
            const int k_begin    = k_tile * kBlockK;
            constexpr int kItems = kBlockColumns * (kBlockK / 8);
            for (int item = tid; item < kItems; item += kThreads) {
                const int column  = item / (kBlockK / 8);
                const int k8      = item - column * (kBlockK / 8);
                auto* destination =
                    &mainloop.stage[k_tile & 1].activations[column][swizzle_128(column, k8 * 8)];
                if (column < live_columns) {
                    cp_async<16, Cache::ca>(destination,
                                            hidden +
                                                static_cast<std::int64_t>(context_column(
                                                    column_begin + column, width, max_count)) *
                                                    5120 +
                                                k_begin + k8 * 8);
                } else {
                    cp_async_zfill<16, Cache::ca>(destination, hidden + k_begin + k8 * 8, 0);
                }
            }
        };

        const auto stage_weight = [&](int k_tile) {
            const int k_begin     = k_tile * kBlockK;
            constexpr int kChunks = kBlockRows * (kBlockK / 16);
            for (int item = tid; item < kChunks; item += kThreads) {
                const int local_row = item / (kBlockK / 16);
                const int chunk     = item - local_row * (kBlockK / 16);
                cp_async<16, Cache::cg>(
                    &mainloop.stage[k_tile & 1].codes[local_row][chunk * 16],
                    weight_codes + static_cast<std::int64_t>(row_begin + local_row) * 5120 +
                        k_begin + chunk * 16);
            }
            for (int local_row = tid; local_row < kBlockRows; local_row += kThreads) {
                const std::int64_t group =
                    static_cast<std::int64_t>(row_begin + local_row) * (5120 / 32) + k_begin / 32;
                cp_async<kBlockK / 32 * sizeof(std::uint16_t)>(
                    &mainloop.stage[k_tile & 1].scales[local_row][0],
                    weight_scales + group * sizeof(std::uint16_t));
            }
        };

        // Signed Q8 codes are exactly representable in BF16. Apply the exact stored FP16
        // scale in FP32 after each 32-wide MMA group; never round a scaled weight to BF16.
        const auto decode_signed_codes = [&](auto& current) {
            constexpr int kChunksPerRow = kBlockK / 8;
            for (int item = tid; item < kBlockRows * kChunksPerRow; item += kThreads) {
                const int row      = item / kChunksPerRow;
                const int chunk    = item - row * kChunksPerRow;
                const int col      = chunk * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(&current.codes[row][col]);
                Bf16x8 decoded;
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
                    Q8Bf16PairBits x;
                    x.bits             = q8_bf16_pair_from_s8(word);
                    decoded.pair[pair] = x.pair;
                }
                store_vec(&mainloop.code_values[row][swizzle_128(row, col)], decoded.raw);
            }
        };

        stage_activation(0);
        stage_weight(0);
        cp_commit();

#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            cp_wait<0>();
            __syncthreads();
            // The common barrier also retires readers of the previous tile.
            const int next = k_tile + 1;
            if (next < kKTiles) {
                stage_weight(next);
                stage_activation(next);
                cp_commit();
            }
            const auto& current = mainloop.stage[k_tile & 1];
            decode_signed_codes(current);
            __syncthreads();

            float top_scales[kBlockK / 32], bottom_scales[kBlockK / 32];
#pragma unroll
            for (int g = 0; g < kBlockK / 32; ++g) {
                top_scales[g] =
                    __half2float(__ushort_as_half(current.scales[warp_row * 16 + gid][g]));
                bottom_scales[g] =
                    __half2float(__ushort_as_half(current.scales[warp_row * 16 + gid + 8][g]));
            }

            const auto load_fragments = [&](int k_step, unsigned(&a)[4],
                                            unsigned(&b)[kTokenMmas][2]) {
                const int weight_row = warp_row * 16 + a_rowoff;
                const int weight_col = k_step * 16 + a_coloff;
                ldmatrix_x4(
                    a[0], a[1], a[2], a[3],
                    smem_addr(
                        &mainloop.code_values[weight_row][swizzle_128(weight_row, weight_col)]));
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const int activation_row = warp_col * kWarpColumns + token_mma * 8 + b_row;
                    const int activation_col = k_step * 16 + b_coloff;
                    ldmatrix_x2(b[token_mma][0], b[token_mma][1],
                                smem_addr(&current.activations[activation_row][swizzle_128(
                                    activation_row, activation_col)]));
                }
            };

            unsigned a_fragments[2][4];
            unsigned b_fragments[2][kTokenMmas][2];
            load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
            for (int group = 0; group < kBlockK / 32; ++group) {
                float group_acc[kTokenMmas][4] = {};
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int k_step = 2 * group + step;
                    if (k_step + 1 < kBlockK / 16)
                        load_fragments(k_step + 1, a_fragments[step ^ 1], b_fragments[step ^ 1]);
#pragma unroll
                    for (int t = 0; t < kTokenMmas; ++t)
                        mma_bf16(group_acc[t][0], group_acc[t][1], group_acc[t][2], group_acc[t][3],
                                 a_fragments[step][0], a_fragments[step][1], a_fragments[step][2],
                                 a_fragments[step][3], b_fragments[step][t][0],
                                 b_fragments[step][t][1]);
                }
#pragma unroll
                for (int t = 0; t < kTokenMmas; ++t) {
                    accumulators[t][0] =
                        fmaf(group_acc[t][0], top_scales[group], accumulators[t][0]);
                    accumulators[t][1] =
                        fmaf(group_acc[t][1], top_scales[group], accumulators[t][1]);
                    accumulators[t][2] =
                        fmaf(group_acc[t][2], bottom_scales[group], accumulators[t][2]);
                    accumulators[t][3] =
                        fmaf(group_acc[t][3], bottom_scales[group], accumulators[t][3]);
                }
            }

        }

        __syncthreads();
        auto& scores         = storage.scores;
        const int local_row0 = warp_row * 16 + gid;
        const int local_row1 = local_row0 + 8;
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const int column0 = warp_col * kWarpColumns + token_mma * 8 + 2 * lid;
            if (column0 < Columns) {
                scores[column0][local_row0] = accumulators[token_mma][0];
                scores[column0][local_row1] = accumulators[token_mma][2];
            }
            if (column0 + 1 < Columns) {
                scores[column0 + 1][local_row0] = accumulators[token_mma][1];
                scores[column0 + 1][local_row1] = accumulators[token_mma][3];
            }
        }
    }
    __syncthreads();
    for (int local = warp; local < live_columns; local += kWarps) {
        const int packed_column = column_begin + local;
        const int column        = context_column(packed_column, width, max_count);
        const int request       = column / width;
        const int count         = counts[request];
        if (count < min_count || count > max_count || column % width >= count) continue;
        if constexpr (Rows == 128) {
            if (!value) {
                store_key_head(storage.scores[local], layer, positions, slots, column, width,
                               row_begin / 128);
                continue;
            }
        }
        for (int r = lane; r < Rows; r += 32) {
            const int row      = row_begin + r;
            const float result = storage.scores[local][r];
            if (!value) {
                key_scratch[row + 1024LL * (packed_column + max_count * batch * layer_index)] =
                    result;
            } else {
                const auto dst     = row % 128 + 128LL * ((positions[column] & 2047) +
                                                      (long long)layer.padded_capacity *
                                                          (row / 128 + 8 * slots[request]));
                layer.cache_v[dst] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(result)));
            }
        }
    }
}


}
namespace arm47 {
template <int Rows, int Columns, int BlockK>
union alignas(16) MaterializeStorage {
    struct {
        struct Stage {
            __nv_bfloat16 activations[Columns][BlockK];
            std::uint8_t codes[Rows][BlockK];
            std::uint16_t scales[Rows][BlockK / 32];
        } stage[2];
    } mainloop;

    float scores[Columns][Rows];
};

template <int Rows, int Columns, int BlockK, int ColumnWarps>
__global__ __launch_bounds__(Rows / 16 * ColumnWarps * 32, 1) void context_kv_mma_kernel(
    const __nv_bfloat16* hidden, const int* positions, const int* counts, const int* slots,
    DeviceLayers layers, float* key_scratch, int width, int batch, int min_count, int max_count) {
    constexpr int kBlockRows = Rows, kBlockK = BlockK;
    constexpr int kBlockColumns = Columns;
    constexpr int kColumnWarps  = ColumnWarps;
    constexpr int kWarps = Rows / 16 * kColumnWarps, kThreads = kWarps * 32;
    constexpr int kWarpColumns = Columns / kColumnWarps, kTokenMmas = kWarpColumns / 8;
    constexpr int kKTiles = 5120 / kBlockK;
    static_assert((Rows == 64 || Rows == 128) && Columns % (8 * ColumnWarps) == 0);
    static_assert(5120 % kBlockK == 0 && kThreads <= 1024);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_row = warp / kColumnWarps, warp_col = warp % kColumnWarps;
    const int gid = lane >> 2, lid = lane & 3;
    const int b_row = lane & 7, b_coloff = ((lane >> 3) & 1) << 3;
    const int column_begin = blockIdx.y * Columns,
              live_columns = min(Columns, max_count * batch - column_begin);
    const int row_begin = blockIdx.x * Rows, layer_index = blockIdx.z >> 1;
    const bool value          = (blockIdx.z & 1) != 0;
    const auto layer          = layers.layer[layer_index];
    const auto* weight_codes  = value ? layer.value_codes : layer.key_codes;
    const auto* weight_scales = value ? layer.value_scales : layer.key_scales;
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& storage  = *reinterpret_cast<MaterializeStorage<Rows, Columns, BlockK>*>(shared_bytes);
    auto& mainloop = storage.mainloop;
    {
        float accumulators[kTokenMmas][4] = {};

        const auto stage_activation = [&](int k_tile) {
            const int k_begin    = k_tile * kBlockK;
            constexpr int kItems = kBlockColumns * (kBlockK / 8);
            for (int item = tid; item < kItems; item += kThreads) {
                const int column  = item / (kBlockK / 8);
                const int k8      = item - column * (kBlockK / 8);
                auto* destination =
                    &mainloop.stage[k_tile & 1].activations[column][swizzle_128(column, k8 * 8)];
                if (column < live_columns) {
                    cp_async<16, Cache::ca>(destination,
                                            hidden +
                                                static_cast<std::int64_t>(context_column(
                                                    column_begin + column, width, max_count)) *
                                                    5120 +
                                                k_begin + k8 * 8);
                } else {
                    cp_async_zfill<16, Cache::ca>(destination, hidden + k_begin + k8 * 8, 0);
                }
            }
        };

        const auto stage_weight = [&](int k_tile) {
            const int k_begin     = k_tile * kBlockK;
            constexpr int kChunks = kBlockRows * (kBlockK / 16);
            for (int item = tid; item < kChunks; item += kThreads) {
                const int local_row = item / (kBlockK / 16);
                const int chunk     = item - local_row * (kBlockK / 16);
                cp_async<16, Cache::cg>(
                    &mainloop.stage[k_tile & 1]
                         .codes[local_row][(chunk ^ (local_row & (kBlockK / 16 - 1))) * 16],
                    weight_codes + static_cast<std::int64_t>(row_begin + local_row) * 5120 +
                        k_begin + chunk * 16);
            }
            for (int local_row = tid; local_row < kBlockRows; local_row += kThreads) {
                const std::int64_t group =
                    static_cast<std::int64_t>(row_begin + local_row) * (5120 / 32) + k_begin / 32;
                cp_async<kBlockK / 32 * sizeof(std::uint16_t)>(
                    &mainloop.stage[k_tile & 1].scales[local_row][0],
                    weight_scales + group * sizeof(std::uint16_t));
            }
        };

        // Signed Q8 codes are exactly representable in BF16. Apply the exact stored FP16
        // scale in FP32 after each 32-wide MMA group; never round a scaled weight to BF16.
        stage_activation(0);
        stage_weight(0);
        cp_commit();

#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            cp_wait<0>();
            __syncthreads();
            // The common barrier also retires readers of the previous tile.
            const int next = k_tile + 1;
            if (next < kKTiles) {
                stage_weight(next);
                stage_activation(next);
                cp_commit();
            }
            const auto& current = mainloop.stage[k_tile & 1];

            float top_scales[kBlockK / 32], bottom_scales[kBlockK / 32];
#pragma unroll
            for (int g = 0; g < kBlockK / 32; ++g) {
                top_scales[g] =
                    __half2float(__ushort_as_half(current.scales[warp_row * 16 + gid][g]));
                bottom_scales[g] =
                    __half2float(__ushort_as_half(current.scales[warp_row * 16 + gid + 8][g]));
            }

            const auto load_fragments = [&](int k_step, unsigned (&a)[4],
                                            unsigned (&b)[kTokenMmas][2]) {
                const int row   = warp_row * 16 + gid;
                const int col   = (k_step ^ (gid & (kBlockK / 16 - 1))) * 16 + lid * 2;
                const auto pair = [&](int r, int c) {
                    return q8_bf16_pair_from_s8(
                        *reinterpret_cast<const unsigned short*>(&current.codes[r][c]));
                };
                a[0] = pair(row, col);
                a[1] = pair(row + 8, col);
                a[2] = pair(row, col + 8);
                a[3] = pair(row + 8, col + 8);
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const int activation_row = warp_col * kWarpColumns + token_mma * 8 + b_row;
                    const int activation_col = k_step * 16 + b_coloff;
                    ldmatrix_x2(b[token_mma][0], b[token_mma][1],
                                smem_addr(&current.activations[activation_row][swizzle_128(
                                    activation_row, activation_col)]));
                }
            };

            unsigned a_fragments[2][4];
            unsigned b_fragments[2][kTokenMmas][2];
            load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
            for (int group = 0; group < kBlockK / 32; ++group) {
                float group_acc[kTokenMmas][4] = {};
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int k_step = 2 * group + step;
                    if (k_step + 1 < kBlockK / 16)
                        load_fragments(k_step + 1, a_fragments[step ^ 1], b_fragments[step ^ 1]);
#pragma unroll
                    for (int t = 0; t < kTokenMmas; ++t)
                        mma_bf16(group_acc[t][0], group_acc[t][1], group_acc[t][2], group_acc[t][3],
                                 a_fragments[step][0], a_fragments[step][1], a_fragments[step][2],
                                 a_fragments[step][3], b_fragments[step][t][0],
                                 b_fragments[step][t][1]);
                }
#pragma unroll
                for (int t = 0; t < kTokenMmas; ++t) {
                    accumulators[t][0] =
                        fmaf(group_acc[t][0], top_scales[group], accumulators[t][0]);
                    accumulators[t][1] =
                        fmaf(group_acc[t][1], top_scales[group], accumulators[t][1]);
                    accumulators[t][2] =
                        fmaf(group_acc[t][2], bottom_scales[group], accumulators[t][2]);
                    accumulators[t][3] =
                        fmaf(group_acc[t][3], bottom_scales[group], accumulators[t][3]);
                }
            }

        }

        __syncthreads();
        auto& scores         = storage.scores;
        const int local_row0 = warp_row * 16 + gid;
        const int local_row1 = local_row0 + 8;
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const int column0 = warp_col * kWarpColumns + token_mma * 8 + 2 * lid;
            if (column0 < Columns) {
                scores[column0][local_row0] = accumulators[token_mma][0];
                scores[column0][local_row1] = accumulators[token_mma][2];
            }
            if (column0 + 1 < Columns) {
                scores[column0 + 1][local_row0] = accumulators[token_mma][1];
                scores[column0 + 1][local_row1] = accumulators[token_mma][3];
            }
        }
    }
    __syncthreads();
    for (int local = warp; local < live_columns; local += kWarps) {
        const int packed_column = column_begin + local;
        const int column        = context_column(packed_column, width, max_count);
        const int request       = column / width;
        const int count         = counts[request];
        if (count < min_count || count > max_count || column % width >= count) continue;
        if constexpr (Rows == 128) {
            if (!value) {
                store_key_head(storage.scores[local], layer, positions, slots, column, width,
                               row_begin / 128);
                continue;
            }
        }
        for (int r = lane; r < Rows; r += 32) {
            const int row      = row_begin + r;
            const float result = storage.scores[local][r];
            if (!value) {
                key_scratch[row + 1024LL * (packed_column + max_count * batch * layer_index)] =
                    result;
            } else {
                const auto dst     = row % 128 + 128LL * ((positions[column] & 2047) +
                                                      (long long)layer.padded_capacity *
                                                          (row / 128 + 8 * slots[request]));
                layer.cache_v[dst] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(result)));
            }
        }
    }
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
   float sum=0;
   for(int g=0;g<160;++g){
      int d=0;
      for(int j=0;j<32;++j)d+=int8_t(codes[off+32*g+j])*int(128.f*float(x[32*g+j]));
      sum=std::fma(float(d)/128.f,__half2float(scales[off/32+g]),sum);
   }
   return sum;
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
 auto op=[&]<int R,int C,int D,int J>(int id,bool prepare){
    const dim3 grid(1024/R,(N+C-1)/C,10);
    constexpr int nt=R/16*J*32;
    #define DO_ARM(P) {\
       constexpr int bytes=sizeof(P::MaterializeStorage<R,C,D>);\
       auto fn=P::context_kv_mma_kernel<R,C,D,J>;\
       if(prepare){if(bytes>48*1024)CK(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));}\
       else fn<<<grid,nt,bytes,s>>>(hidden.p,pos.p,count.p,slots.p,layers,scratch.p,W,Bn,0,m);\
    }
        if(id==0) { DO_ARM(arm0); }
    if(id==45) { DO_ARM(arm45); }
    if(id==46) { DO_ARM(arm46); }
    if(id==47) { DO_ARM(arm47); }

    #undef DO_ARM
 };
 auto apply=[&](int id,bool prepare){
    if(N<=64)op.template operator()<64,32,128,2>(id,prepare);
    else if(N<=80)op.template operator()<64,80,128,5>(id,prepare);
    else if(N<=96)op.template operator()<64,96,128,6>(id,prepare);
    else if(N<=256){op.template operator()<128,64,128,2>(id,prepare);return;}
    else op.template operator()<64,64,64,2>(id,prepare);
    if(!prepare){
        auto post=N>256?context_kv_key_post_kernel<false>:context_kv_key_post_kernel<true>;
        post<<<dim3(N,5),256,0,s>>>(scratch.p,pos.p,count.p,slots.p,layers,Bn,W,0,m);
    }
 };
 apply(0,true);
 for(int config:{45,46,47}){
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
       if(config==45){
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
 for(int w:{33,51,64,71,80,92,96,97,128,173,256,257,391,648,1024,1537})trial(a,w,w,1,0);
 trial(a,16,13,3,1);
}
}


int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");proj::run();CK(cudaStreamDestroy(s));return 0;}
