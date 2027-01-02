#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
namespace ninferno::ops::detail::sparse {
constexpr int kTopK=8,kExperts=256,kHidden=2048,kIntermediate=512;
constexpr int kExpertBM     = 64;
constexpr int kExpertBN     = 64;
constexpr int kExpertBK     = 64;
constexpr int kExpertStages = 2;
// The narrow routed gate/up walks 32 k-tiles per job and stages a 32-column B tile, so six
// stages still fit the 48 KiB static shared limit (49 152 B exactly). The routed down walks
// 8 tiles and the wide plan stages 64 columns; neither has room or reason for more, so both
// keep the two-stage default.
constexpr int kGateUpNarrowStages = 6;
constexpr int kExpertWarps        = 8;
constexpr int kExpertThreads      = 32 * kExpertWarps;

__device__ __forceinline__ void expand_q8_expert_tile(__nv_bfloat16* dest,
                                                      const std::uint8_t* codes,
                                                      const std::uint8_t* scales, int kt) {
    constexpr int groups_per_tile   = kExpertBK / 32;
    constexpr int scale_cache_tiles = 8 / groups_per_tile;
    const int scale_offset          = (kt % scale_cache_tiles) * groups_per_tile * 2;
#pragma unroll
    for (int item = static_cast<int>(threadIdx.x); item < kExpertBM * (kExpertBK / 8);
         item += kExpertThreads) {
        const int row = item / (kExpertBK / 8);
        const int col = (item % (kExpertBK / 8)) * 8;
        const auto scale =
            __half2float(load_vec<__half>(&scales[row * 16 + scale_offset + 2 * (col / 32)]));
        const auto bytes = load_vec<uint2>(&codes[row * kExpertBK + col]);
        unsigned weights[4];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const unsigned code = (pair < 2 ? bytes.x : bytes.y) >> (16 * (pair & 1));
            const int q0        = static_cast<int>(static_cast<std::int8_t>(code));
            const int q1        = static_cast<int>(static_cast<std::int8_t>(code >> 8));
            weights[pair] =
                pack_bf16x2(static_cast<float>(q0) * scale, static_cast<float>(q1) * scale);
        }
        store_vec(&dest[row * kExpertBK + gemm_swz64(row, col)],
                  make_uint4(weights[0], weights[1], weights[2], weights[3]));
    }
}

template <bool Routed, bool Adaptive = false>
__global__ __launch_bounds__(kExpertThreads, 1) void sparse_moe_prefill_q8_down_kernel(
    const __nv_bfloat16* __restrict__ input, const int* __restrict__ expert_offsets,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ grouped_output, const float* __restrict__ routed_sum,
    const float* __restrict__ shared_scale, __nv_bfloat16* __restrict__ destination, int tokens,
    const int* __restrict__ route_job_count) {
    __shared__ __align__(16) __nv_bfloat16 As[kExpertBM * kExpertBK];
    __shared__ __align__(16) __nv_bfloat16 Bs[kExpertStages][kExpertBN * kExpertBK];
    __shared__ __align__(16) std::uint8_t Cr[kExpertBM * kExpertBK];
    __shared__ __align__(16) std::uint8_t Sr[kExpertBM * 16];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    const int expert = Routed ? static_cast<int>(blockIdx.y) : 0;
    const int row0   = static_cast<int>(blockIdx.x) * kExpertBM;
    const int begin  = Routed ? expert_offsets[expert] : static_cast<int>(blockIdx.y) * kExpertBN;
    const int count  = Routed ? expert_offsets[expert + 1] - begin
                              : (tokens - begin < kExpertBN ? tokens - begin : kExpertBN);
    if (count <= 0) { return; }

    const int a_mat              = lane >> 3;
    const int a_rin              = lane & 7;
    const int a_rowoff           = a_rin + ((a_mat & 1) << 3);
    const int a_coloff           = (a_mat >> 1) << 3;
    const int b_rin              = lane & 7;
    const int b_koff             = ((lane >> 3) & 1) << 3;
    const int gid                = lane >> 2;
    const int lid                = lane & 3;
    constexpr int groups_per_row = kIntermediate / 32;

    const int column_iterations = Routed ? (count + kExpertBN - 1) / kExpertBN : 1;
    for (int iteration = 0; iteration < column_iterations; ++iteration) {
        const int column_base = iteration * kExpertBN;
        const int cols        = count - column_base < kExpertBN ? count - column_base : kExpertBN;
        float acc[4][4]       = {};

        auto stage_x = [&](int stage, int kt) {
            const int k0 = kt * kExpertBK;
            for (int item = tid; item < kExpertBN * (kExpertBK / 8); item += kExpertThreads) {
                const int col        = item / (kExpertBK / 8);
                const int k8         = item - col * (kExpertBK / 8);
                const int source_col = begin + column_base + col;
                auto* dst            = &Bs[stage][col * kExpertBK + gemm_swz64(col, k8 * 8)];
                const auto* src =
                    input +
                    static_cast<std::int64_t>(col < cols ? source_col : begin) * kIntermediate +
                    k0 + k8 * 8;
                cp_async_zfill<16, Cache::cg>(dst, src, col < cols ? 16 : 0);
            }
        };

        auto stage_weight = [&](int kt) {
            constexpr int groups_per_tile   = kExpertBK / 32;
            constexpr int scale_cache_tiles = 8 / groups_per_tile;
            const int group0                = kt * groups_per_tile;
            for (int item = tid; item < kExpertBM * (kExpertBK / 16); item += kExpertThreads) {
                const int row        = item / (kExpertBK / 16);
                const int chunk      = item - row * (kExpertBK / 16);
                const int global_row = (Routed ? expert * kHidden : 0) + row0 + row;
                const std::int64_t gi =
                    static_cast<std::int64_t>(global_row) * groups_per_row + group0;
                cp_async<16, Cache::cg>(&Cr[row * kExpertBK + chunk * 16],
                                        &codes[gi * 32 + chunk * 16]);
            }
            if ((kt % scale_cache_tiles) == 0) {
                for (int row = tid; row < kExpertBM; row += kExpertThreads) {
                    const int global_row = (Routed ? expert * kHidden : 0) + row0 + row;
                    const std::int64_t gi =
                        static_cast<std::int64_t>(global_row) * groups_per_row + group0;
                    cp_async<16, Cache::cg>(&Sr[row * 16], &scales[gi * 2]);
                }
            }
        };


        stage_x(0, 0);
        stage_weight(0);
        cp_commit();

#pragma unroll
        for (int kt = 0; kt < kIntermediate / kExpertBK; ++kt) {
            const int stage = kt & 1;
            cp_wait<0>();
            __syncthreads();
            expand_q8_expert_tile(As, Cr, Sr, kt);
            __syncthreads();

            const int next = kt + 1;
            if (next < kIntermediate / kExpertBK) {
                stage_x(next & 1, next);
                stage_weight(next);
                cp_commit();
            }

            if (warp * 8 < cols) {
                unsigned af[2][4][4];
                unsigned bf[2][2];
                auto load_fragments = [&](int slot, int ki) {
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int row = mi * 16 + a_rowoff;
                        const int col = ki * 16 + a_coloff;
                        ldmatrix_x4(af[slot][mi][0], af[slot][mi][1], af[slot][mi][2],
                                    af[slot][mi][3],
                                    smem_addr(&As[row * kExpertBK + gemm_swz64(row, col)]));
                    }
                    const int brow = warp * 8 + b_rin;
                    const int bcol = ki * 16 + b_koff;
                    ldmatrix_x2(bf[slot][0], bf[slot][1],
                                smem_addr(&Bs[stage][brow * kExpertBK + gemm_swz64(brow, bcol)]));
                };
                load_fragments(0, 0);
#pragma unroll
                for (int ki = 0; ki < kExpertBK / 16; ++ki) {
                    const int slot = ki & 1;
                    if (ki + 1 < kExpertBK / 16) { load_fragments(slot ^ 1, ki + 1); }
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        mma_bf16(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3], af[slot][mi][0],
                                 af[slot][mi][1], af[slot][mi][2], af[slot][mi][3], bf[slot][0],
                                 bf[slot][1]);
                    }
                }
            }
        }
        cp_wait<0>();
        __syncthreads();

        if (warp * 8 < cols) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int output_row0 = row0 + mi * 16 + gid;
                const int output_row1 = output_row0 + 8;
                const int col0        = begin + column_base + warp * 8 + 2 * lid;
                const int col1        = col0 + 1;
                const int local_col0  = warp * 8 + 2 * lid;
                const int local_col1  = local_col0 + 1;
                auto store            = [&](int col, int row, float value) {
                    if constexpr (Routed) {
                        grouped_output[static_cast<std::int64_t>(col) * kHidden + row] =
                            __float2bfloat16_rn(value);
                    } else {
                        const float merged =
                            __bfloat162float(
                                destination[static_cast<std::int64_t>(col) * kHidden + row]) +
                            routed_sum[static_cast<std::int64_t>(col) * kHidden + row] +
                            shared_scale[col] * value;
                        destination[static_cast<std::int64_t>(col) * kHidden + row] =
                            __float2bfloat16_rn(merged);
                    }
                };
                if (local_col0 < cols) {
                    store(col0, output_row0, acc[mi][0]);
                    store(col0, output_row1, acc[mi][2]);
                }
                if (local_col1 < cols) {
                    store(col1, output_row0, acc[mi][1]);
                    store(col1, output_row1, acc[mi][3]);
                }
            }
        }
        __syncthreads();
    }
}

union alignas(16) SparseMoeBf16x8 {
    uint4 raw;
    __nv_bfloat162 pair[4];
};

// Arch-neutral: every non-NVFP4 down codec's grouped route ends in this reduction, so it lives
// outside the NVFP4 guard below (its old home was inside, which hid it from the Ada build).
// Four 64-thread strips cover the 2048 output channels without
// sharing partial sums or changing a lane's rank-order accumulation.
constexpr int kReduceStrips  = 4;
constexpr int kReduceThreads = kHidden / (8 * kReduceStrips);
static_assert(kReduceThreads >= kTopK && kReduceThreads * kReduceStrips * 8 == kHidden);

template <bool Adaptive>
__global__ void sparse_moe_prefill_reduce_kernel(const __nv_bfloat16* __restrict__ grouped_output,
                                                 const int* __restrict__ packed_index,
                                                 const float* __restrict__ alpha,
                                                 float* __restrict__ routed_sum,
                                                 const int* __restrict__ route_job_count) {
    if constexpr (Adaptive) {
        if (*route_job_count < 0) { return; }
    }
    // An adaptive call can be empty, so avoid multiplying those CTAs.
    constexpr int strips = Adaptive ? 1 : kReduceStrips;
    __shared__ int columns[kTopK];
    __shared__ float weights[kTopK];
    const int token = static_cast<int>(blockIdx.x) / strips;
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = (static_cast<int>(blockIdx.x) % strips) * kReduceThreads + tid;
    if (tid < kTopK) {
        columns[tid] = packed_index[token * kTopK + tid];
        weights[tid] = alpha[token * kTopK + tid];
    }
    __syncthreads();

    float values[8] = {};
#pragma unroll
    for (int route = 0; route < kTopK; ++route) {
        SparseMoeBf16x8 packed;
        packed.raw = load_vec<uint4>(
            grouped_output + static_cast<std::int64_t>(columns[route]) * kHidden + lane * 8);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const float2 decoded = __bfloat1622float2(packed.pair[pair]);
            values[2 * pair] += weights[route] * decoded.x;
            values[2 * pair + 1] += weights[route] * decoded.y;
        }
    }
    // routed_sum aliases the 256-byte-aligned routed storage.
    auto* dst = routed_sum + static_cast<std::int64_t>(token) * kHidden + lane * 8;
    store_vec(dst, make_float4(values[0], values[1], values[2], values[3]));
    store_vec(dst + 4, make_float4(values[4], values[5], values[6], values[7]));
}

// Compute two groups of 16 adjacent Q8 output rows for eight
// tokens. Each warp has private pipeline stages. The accumulator
// keeps the original K order and the BF16 weight boundary.
template <int K, int Step, int Warps, int Depth>
__device__ __forceinline__ void q8_warp_pair(const __nv_bfloat16* input, int tokens,
                                             const std::uint8_t* codes, const std::uint8_t* scales,
                                             int base, float (&a)[2][4]) {
    static_assert(K % 256 == 0 && Depth >= 2 && Depth <= 8);

    struct alignas(16) Block {
        std::uint8_t w[32][32];
        __nv_bfloat16 x[8][32];
    };

    __shared__ Block tiles[Warps][Depth];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int m = lane >> 2, p = lane & 3;
    const int start = blockIdx.y * 8, end = min(tokens, start + 8);
    constexpr int groups = K / 32;
    const int col        = start;
    auto load            = [&](int slot, int g) {
        auto& t = tiles[warp][slot];
#pragma unroll
        for (int q = 0; q < 2; q++) {
            const int r = base + q * Step + (lane >> 1);
            cp_async<16, Cache::cg>(&t.w[16 * q + (lane >> 1)][(lane & 1) * 16],
                                    codes + r * K + 32 * g + (lane & 1) * 16);
        }
        const int c = col + m < end ? col + m : col;
        cp_async<16, Cache::cg>(&t.x[m][p * 8], input + c * K + 32 * g + p * 8);
    };

#pragma unroll
    for (int i = 0; i < Depth - 1; i++) {
        load(i, i);
        cp_commit();
    }
    uint4 table{};
#pragma unroll 8
    for (int g = 0; g < groups; g++) {
        const int next = g + Depth - 1;
        if (next < groups) load(next % Depth, next);
        cp_commit();
        // One row per lane. Quad shuffles share the scales for
        // both halves of gate and up without repeated half loads.
        if (!(g & 7)) {
            int row = base + (p / 2) * Step + (p & 1) * 8 + m;
            table   = load_vec<uint4>(scales + 2 * (row * groups + g));
        }
        const unsigned z     = ((g & 6) == 0   ? table.x
                                : (g & 6) == 2 ? table.y
                                : (g & 6) == 4 ? table.z
                                               : table.w);
        const unsigned scale = z >> (16 * (g & 1));
        float mul[2][2];
#pragma unroll
        for (int q = 0; q < 2; q++)
            for (int h = 0; h < 2; h++) {
                const unsigned picked = __shfl_sync(0xffffffffu, scale, 4 * m + q * 2 + h);
                mul[q][h] = __half2float(__ushort_as_half(static_cast<unsigned short>(picked)));
            }
        cp_wait<Depth - 1>();
        __syncwarp();
        auto& t = tiles[warp][g % Depth];
#pragma unroll
        for (int z = 0; z < 2; z++) {
            const unsigned x0 = load_vec<unsigned>(&t.x[m][16 * z + p * 2]);
            const unsigned x1 = load_vec<unsigned>(&t.x[m][16 * z + p * 2 + 8]);
#pragma unroll
            for (int q = 0; q < 2; q++) {
                unsigned w[4];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int r = 16 * q + 8 * (i & 1) + m;
                    const auto pair =
                        load_vec<std::uint16_t>(&t.w[r][16 * z + 8 * (i / 2) + 2 * p]);
                    const float scale = mul[q][i & 1];
                    w[i]              = pack_bf16x2(float(static_cast<std::int8_t>(pair)) * scale,
                                                    float(static_cast<std::int8_t>(pair >> 8)) * scale);
                }
                mma_bf16(a[q][0], a[q][1], a[q][2], a[q][3], w[0], w[1], w[2], w[3], x0, x1);
            }
        }
        __syncwarp();
    }
}

// 64 packets of 32 features per token group. Limit the
// redundant reads to four packets per SM and 32 tokens.
bool short_shared_down(int tokens, int sms) {
    return NINFERNO_BUILD_ARCH >= 80 && tokens <= 32 && 16 * ((tokens + 7) / 8) <= sms;
}
__global__ __launch_bounds__(32) void shared_down_fold(
    const __nv_bfloat16* __restrict__ input, int tokens, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const __nv_bfloat16* __restrict__ grouped,
    const int* __restrict__ packed, const float* __restrict__ alpha,
    const float* __restrict__ shared_scale, __nv_bfloat16* __restrict__ out) {
    // Each lane receives eight adjacent channels in shared
    // memory, then follows the original rank-ordered fold.
    const int row0 = blockIdx.x * 32;
    const int m = threadIdx.x / 4, p = threadIdx.x % 4, col = blockIdx.y * 8;
    float a[2][4] = {};
    q8_warp_pair<kIntermediate, 16, 1, 4>(input, tokens, codes, scales, row0, a);
    {
        __shared__ float accum[8][33];
#pragma unroll
        for (int q = 0; q < 2; ++q)
            for (int i = 0; i < 4; ++i) accum[2 * p + (i & 1)][16 * q + m + (i / 2) * 8] = a[q][i];
        __syncwarp();
        const int t = col + m;
        if (t >= tokens) return;
        const int channel = row0 + p * 8;
        float values[8]   = {};
#pragma unroll
        for (int j = 0; j < kTopK; j++) {
            const int pos      = t * kTopK + j;
            const float weight = alpha[pos];
            SparseMoeBf16x8 v;
            v.raw = load_vec<uint4>(grouped + packed[pos] * kHidden + channel);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 pair = __bfloat1622float2(v.pair[i]);
                values[2 * i] += weight * pair.x;
                values[2 * i + 1] += weight * pair.y;
            }
        }
        auto* dst = out + t * kHidden + channel;
        SparseMoeBf16x8 residual;
        residual.raw = load_vec<uint4>(dst);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto v       = __bfloat1622float2(residual.pair[i]);
            const auto* branch = &accum[m][p * 8 + 2 * i];
            residual.pair[i] =
                __floats2bfloat162_rn(v.x + values[2 * i] + shared_scale[t] * branch[0],
                                      v.y + values[2 * i + 1] + shared_scale[t] * branch[1]);
        }
        store_vec(dst, residual.raw);
    }
}
}
