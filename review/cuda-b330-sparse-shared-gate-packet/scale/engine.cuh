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
__global__ __launch_bounds__(kExpertThreads, 1) void sparse_moe_prefill_q8_gate_up_kernel(
    const __nv_bfloat16* __restrict__ input, const int* __restrict__ expert_offsets,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ activation, int tokens, const int* __restrict__ route_job_count) {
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
    const int expert   = Routed ? static_cast<int>(blockIdx.y) : 0;
    const int logical0 = static_cast<int>(blockIdx.x) * (kExpertBM / 2);
    const int begin    = Routed ? expert_offsets[expert] : static_cast<int>(blockIdx.y) * kExpertBN;
    const int count    = Routed ? expert_offsets[expert + 1] - begin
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
    constexpr int groups_per_row = kHidden / 32;

    const int column_iterations = Routed ? (count + kExpertBN - 1) / kExpertBN : 1;
    for (int iteration = 0; iteration < column_iterations; ++iteration) {
        const int column_base = iteration * kExpertBN;
        const int cols        = count - column_base < kExpertBN ? count - column_base : kExpertBN;
        float acc[4][4]       = {};

        auto global_row = [&](int local_row) {
            const int logical = logical0 + (local_row & (kExpertBM / 2 - 1));
            const int row     = logical + (local_row >= kExpertBM / 2 ? kIntermediate : 0);
            return (Routed ? expert * 1024 : 0) + row;
        };

        auto stage_x = [&](int stage, int kt) {
            const int k0 = kt * kExpertBK;
            for (int item = tid; item < kExpertBN * (kExpertBK / 8); item += kExpertThreads) {
                const int col        = item / (kExpertBK / 8);
                const int k8         = item - col * (kExpertBK / 8);
                const int source_col = begin + column_base + col;
                auto* dst            = &Bs[stage][col * kExpertBK + gemm_swz64(col, k8 * 8)];
                const auto* src =
                    input + static_cast<std::int64_t>(col < cols ? source_col : begin) * kHidden +
                    k0 + k8 * 8;
                cp_async_zfill<16, Cache::cg>(dst, src, col < cols ? 16 : 0);
            }
        };

        auto stage_weight = [&](int kt) {
            constexpr int groups_per_tile   = kExpertBK / 32;
            constexpr int scale_cache_tiles = 8 / groups_per_tile;
            const int group0                = kt * groups_per_tile;
            for (int item = tid; item < kExpertBM * (kExpertBK / 16); item += kExpertThreads) {
                const int row   = item / (kExpertBK / 16);
                const int chunk = item - row * (kExpertBK / 16);
                const std::int64_t gi =
                    static_cast<std::int64_t>(global_row(row)) * groups_per_row + group0;
                cp_async<16, Cache::cg>(&Cr[row * kExpertBK + chunk * 16],
                                        &codes[gi * 32 + chunk * 16]);
            }
            if ((kt % scale_cache_tiles) == 0) {
                for (int row = tid; row < kExpertBM; row += kExpertThreads) {
                    const std::int64_t gi =
                        static_cast<std::int64_t>(global_row(row)) * groups_per_row + group0;
                    cp_async<16, Cache::cg>(&Sr[row * 16], &scales[gi * 2]);
                }
            }
        };

        auto decode_weight = [&](int kt) {
            constexpr int groups_per_tile   = kExpertBK / 32;
            constexpr int scale_cache_tiles = 8 / groups_per_tile;
            const int scale_offset          = (kt % scale_cache_tiles) * groups_per_tile * 2;
            const int half                  = lane >> 4;
            const int half_lane             = lane & 15;
            for (int row_pair = warp * 2; row_pair < kExpertBM; row_pair += kExpertWarps * 2) {
                const int row = row_pair + half;
                unsigned scale_pair =
                    half_lane == 0
                        ? *reinterpret_cast<const std::uint32_t*>(&Sr[row * 16 + scale_offset])
                        : 0;
                scale_pair = __shfl_sync(0xffffffffu, scale_pair, half * 16);
#pragma unroll
                for (int group = 0; group < groups_per_tile; ++group) {
                    const float scale = __half2float(__ushort_as_half(
                        static_cast<std::uint16_t>((scale_pair >> (group * 16)) & 0xffffu)));
                    const int col     = group * 32 + half_lane * 2;
                    const std::uint16_t packed =
                        *reinterpret_cast<const std::uint16_t*>(&Cr[row * kExpertBK + col]);
                    const int q0 = static_cast<int>(static_cast<std::int8_t>(packed & 0xffu));
                    const int q1 = static_cast<int>(static_cast<std::int8_t>(packed >> 8));
                    const __nv_bfloat162 value = __floats2bfloat162_rn(
                        static_cast<float>(q0) * scale, static_cast<float>(q1) * scale);
                    store_vec(&As[row * kExpertBK + gemm_swz64(row, col)], value);
                }
            }
        };

        stage_x(0, 0);
        stage_weight(0);
        cp_commit();

#pragma unroll 4
        for (int kt = 0; kt < kHidden / kExpertBK; ++kt) {
            const int stage = kt & 1;
            cp_wait<0>();
            __syncthreads();
            // Keep the routed stream on its pair schedule. With many
            // different experts the larger transactions lost on the long
            // K2048 weight stream, even at the same occupancy.
            if constexpr (Routed) {
                decode_weight(kt);
            } else {
                expand_q8_expert_tile(As, Cr, Sr, kt);
            }
            __syncthreads();

            const int next = kt + 1;
            if (next < kHidden / kExpertBK) {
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
            for (int mi = 0; mi < 2; ++mi) {
                const int row0       = logical0 + mi * 16 + gid;
                const int row1       = row0 + 8;
                const int col0       = begin + column_base + warp * 8 + 2 * lid;
                const int col1       = col0 + 1;
                const int local_col0 = warp * 8 + 2 * lid;
                const int local_col1 = local_col0 + 1;
                if (local_col0 < cols) {
                    activation[static_cast<std::int64_t>(col0) * kIntermediate + row0] =
                        __float2bfloat16_rn(silu(acc[mi][0]) * acc[mi + 2][0]);
                    activation[static_cast<std::int64_t>(col0) * kIntermediate + row1] =
                        __float2bfloat16_rn(silu(acc[mi][2]) * acc[mi + 2][2]);
                }
                if (local_col1 < cols) {
                    activation[static_cast<std::int64_t>(col1) * kIntermediate + row0] =
                        __float2bfloat16_rn(silu(acc[mi][1]) * acc[mi + 2][1]);
                    activation[static_cast<std::int64_t>(col1) * kIntermediate + row1] =
                        __float2bfloat16_rn(silu(acc[mi][3]) * acc[mi + 2][3]);
                }
            }
        }
        __syncthreads();
    }
}

// Warp-local Q8 input. Each warp owns 16 gates and the corresponding
// 16 up rows. Copy one 32-code group into each pipeline stage.
template <int Warps, int Depth>
__global__ __launch_bounds__(32 * Warps) void warp_gate(const __nv_bfloat16* __restrict__ input,
                                                        int tokens,
                                                        const std::uint8_t* __restrict__ codes,
                                                        const std::uint8_t* __restrict__ scales,
                                                        __nv_bfloat16* __restrict__ activation) {
    struct alignas(16) Block {
        std::uint8_t w[32][32];
        __nv_bfloat16 x[8][32];
    };

    __shared__ Block tiles[Warps][Depth];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int m = lane >> 2, p = lane & 3;
    const int expert = 0, start = blockIdx.y * 8, end = min(tokens, start + 8);
    const int row0       = (blockIdx.x * Warps + warp) * 16;
    constexpr int groups = kHidden / 32;
    const int base       = expert * (2 * kIntermediate) + row0;
    {
        const int col = start;
        auto load     = [&](int slot, int g) {
            auto& t = tiles[warp][slot];
#pragma unroll
            for (int q = 0; q < 2; q++) {
                const int r = base + q * kIntermediate + (lane >> 1);
                cp_async<16, Cache::cg>(&t.w[16 * q + (lane >> 1)][(lane & 1) * 16],
                                        codes + r * kHidden + 32 * g + (lane & 1) * 16);
            }
            const int c = col + m < end ? col + m : col;
            cp_async<16, Cache::cg>(&t.x[m][p * 8], input + c * kHidden + 32 * g + p * 8);
        };
        float a[2][4] = {};
#pragma unroll
        for (int i = 0; i < Depth - 1; i++) {
            load(i, i);
            cp_commit();
        }
#pragma unroll 4
        for (int g = 0; g < groups; g++) {
            const int next = g + Depth - 1;
            if (next < groups) load(next % Depth, next);
            cp_commit();
            float mul[2][2];
#pragma unroll
            for (int q = 0; q < 2; q++)
                for (int h = 0; h < 2; h++) {
                    const int row = base + q * kIntermediate + 8 * h + m;
                    mul[q][h]     = __half2float(load_vec<__half>(scales + 2 * (row * groups + g)));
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
                        w[i] = pack_bf16x2(float(static_cast<std::int8_t>(pair)) * scale,
                                           float(static_cast<std::int8_t>(pair >> 8)) * scale);
                    }
                    mma_bf16(a[q][0], a[q][1], a[q][2], a[q][3], w[0], w[1], w[2], w[3], x0, x1);
                }
            }
            __syncwarp();
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int c = col + 2 * p + (i & 1);
            if (c < end)
                activation[c * kIntermediate + row0 + m + (i / 2) * 8] =
                    __float2bfloat16_rn(silu(a[0][i]) * a[1][i]);
        }
    }
}

// Warp-local Q8 input. Each warp owns 16 gates and the corresponding
// 16 up rows. Copy one 32-code group into each pipeline stage.
template <int Warps, int Depth>
__global__ __launch_bounds__(32 * Warps) void scale_gate(const __nv_bfloat16* __restrict__ input,
                                                         int tokens,
                                                         const std::uint8_t* __restrict__ codes,
                                                         const std::uint8_t* __restrict__ scales,
                                                         __nv_bfloat16* __restrict__ activation) {
    struct alignas(16) Block {
        std::uint8_t w[32][32];
        __nv_bfloat16 x[8][32];
    };

    __shared__ Block tiles[Warps][Depth];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int m = lane >> 2, p = lane & 3;
    const int start = blockIdx.y * 8, end = min(tokens, start + 8);
    const int row0       = (blockIdx.x * Warps + warp) * 16;
    constexpr int groups = kHidden / 32;
    const int base       = row0;
    {
        const int col = start;
        auto load     = [&](int slot, int g) {
            auto& t = tiles[warp][slot];
#pragma unroll
            for (int q = 0; q < 2; q++) {
                const int r = base + q * kIntermediate + (lane >> 1);
                cp_async<16, Cache::cg>(&t.w[16 * q + (lane >> 1)][(lane & 1) * 16],
                                        codes + r * kHidden + 32 * g + (lane & 1) * 16);
            }
            const int c = col + m < end ? col + m : col;
            cp_async<16, Cache::cg>(&t.x[m][p * 8], input + c * kHidden + 32 * g + p * 8);
        };
        float a[2][4] = {};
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
                int row = base + (p / 2) * kIntermediate + (p & 1) * 8 + m;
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
                        w[i] = pack_bf16x2(float(static_cast<std::int8_t>(pair)) * scale,
                                           float(static_cast<std::int8_t>(pair >> 8)) * scale);
                    }
                    mma_bf16(a[q][0], a[q][1], a[q][2], a[q][3], w[0], w[1], w[2], w[3], x0, x1);
                }
            }
            __syncwarp();
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int c = col + 2 * p + (i & 1);
            if (c < end)
                activation[c * kIntermediate + row0 + m + (i / 2) * 8] =
                    __float2bfloat16_rn(silu(a[0][i]) * a[1][i]);
        }
    }
}

}
