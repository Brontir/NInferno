#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"
#include "ops/gemma4_moe/gemma4_moe_common.cuh"
namespace ninferno::ops::detail::gemma4 {
struct Jobs {
    const int* __restrict__ experts;
    const int* __restrict__ columns;
    const int* __restrict__ count;

    __device__ __forceinline__ int expert() const { return experts[blockIdx.y]; }

    __device__ __forceinline__ int column_base() const { return columns[blockIdx.y]; }

    __device__ __forceinline__ bool live() const { return static_cast<int>(blockIdx.y) < count[0]; }
};

// ---- A16 grouped GEMM ---------------------------------------------------------------------------
// BF16 activations against NVFP4 weights decoded in shared memory. e2m1 times
// an e4m3 scale has at most five significant bits and stays inside the BF16
// exponent range, so the decoded tile is the stored weight exactly; the divisor
// is applied to the FP32 accumulator.
constexpr int kA16BN      = 128; // weight rows
constexpr int kA16BK      = 64;
constexpr int kA16Stages  = 2;
constexpr int kA16Threads = 256; // eight warps across M and N

enum class A16Mode { GateUp, Down };

template <A16Mode Mode>
struct A16Traits;

template <>
struct A16Traits<A16Mode::GateUp> {
    static constexpr int kK          = kHidden;
    static constexpr int kScaleTiles = kHidden / 64;
    static constexpr int kRowBlocks  = kInter / (kA16BN / 2);
};

template <>
struct A16Traits<A16Mode::Down> {
    static constexpr int kK          = kInter;
    static constexpr int kScaleTiles = kInter / 64;
    static constexpr int kRowBlocks  = kHidden / kA16BN;
};

template <int Columns>
struct A16Shared {
    __nv_bfloat16 activation[kA16Stages][Columns * kA16BK];
    std::uint8_t codes[kA16Stages][kA16BN * kA16BK / 2];
    std::uint8_t scales[kA16Stages][kA16BN * 4];
    __nv_bfloat16 weight[kA16BN * kA16BK];
};

template <A16Mode Mode, int Columns>
__global__ __launch_bounds__(kA16Threads, 2) void stock_projection(
    const __nv_bfloat16* __restrict__ activation, const int* __restrict__ packed_token,
    const int* __restrict__ offsets, Jobs jobs, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const float* __restrict__ divisors,
    __nv_bfloat16* __restrict__ output) {
    static_assert(Columns == 16 || Columns == 32 || Columns == 64);
    // Keep eight warps and the same K16 accumulation order. Each warp
    // computes 16x16, 16x32 or 32x32 according to the live column bound.
    constexpr int kMmaM     = Columns == 64 ? 2 : 1;
    constexpr int kMmaN     = Columns == 16 ? 2 : 4;
    constexpr int kRowWarps = kA16BN / (kMmaN * 8);
    constexpr int kLoads    = Columns == 64 ? 2 : 1;
    using Traits            = A16Traits<Mode>;
    constexpr int kKTiles = Traits::kK / kA16BK;
    __shared__ __align__(16) A16Shared<Columns> shared;
    if (!jobs.live()) { return; }
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int warp_m      = warp >> (kRowWarps == 4 ? 2 : 3);
    const int warp_n      = warp & (kRowWarps - 1);
    const int expert      = jobs.expert();
    const int column_base = jobs.column_base();
    const int begin       = offsets[expert];
    const int active      = min(Columns, offsets[expert + 1] - begin - column_base);
    const int block_row   = static_cast<int>(blockIdx.x);

    // Weight row of a local row of the tile, in the stacked plane.
    auto weight_row = [&](int local) -> std::int64_t {
        if constexpr (Mode == A16Mode::GateUp) {
            const int within = block_row * (kA16BN / 2) + (local & (kA16BN / 2 - 1)) +
                               (local >= kA16BN / 2 ? kInter : 0);
            return static_cast<std::int64_t>(expert) * kGateUpRows + within;
        } else {
            return static_cast<std::int64_t>(expert) * kHidden + block_row * kA16BN + local;
        }
    };

    // Activation rows: up to two sixteen-byte chunks a thread, resolved once for the
    // whole job.
    const __nv_bfloat16* source_row[kLoads];
    int source_bytes[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        const int item   = tid + i * kA16Threads;
        const int column = item >> 3;
        const bool live  = column < active;
        const int packed = begin + column_base + (live ? column : 0);
        if constexpr (Mode == A16Mode::GateUp) {
            source_row[i] = activation + static_cast<std::int64_t>(packed_token[packed]) * kHidden;
        } else {
            source_row[i] = activation + static_cast<std::int64_t>(packed) * kInter;
        }
        source_bytes[i] = live ? 16 : 0;
    }

    auto stage = [&](int slot, int k_tile) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int item   = tid + i * kA16Threads;
            const int column = item >> 3;
            const int chunk  = item & 7;
            if (Columns >= 32 || item < Columns * 8)
                cp_async_zfill<16, Cache::cg>(
                    &shared.activation[slot][column * kA16BK + gemm_swz64(column, chunk * 8)],
                    source_row[i] + k_tile * kA16BK + chunk * 8, source_bytes[i]);
        }
        // Codes: 128 rows x 32 bytes, two 16-byte chunks a row.
        {
            const int row  = tid >> 1;
            const int half = tid & 1;
            cp_async<16, Cache::cg>(&shared.codes[slot][row * 32 + half * 16],
                                    codes + weight_row(row) * (Traits::kK / 2) + k_tile * 32 +
                                        half * 16);
        }
        // Scales: the four block scales of a row in this 64-column tile are four
        // adjacent bytes.
        if (tid < kA16BN) {
            const std::int64_t row = weight_row(tid);
            const std::int64_t at  = ((row >> 7) * Traits::kScaleTiles + k_tile) * 512 +
                                    (row & 31) * 16 + ((row & 127) >> 5) * 4;
            cp_async<4>(&shared.scales[slot][tid * 4], scales + at);
        }
    };

    auto decode = [&](int slot) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int item  = tid + i * kA16Threads;
            const int row   = item >> 3;
            const int chunk = item & 7;
            const std::uint32_t packed =
                *reinterpret_cast<const std::uint32_t*>(&shared.codes[slot][row * 32 + chunk * 4]);
            const float scale = decode_nvfp4_e4m3(shared.scales[slot][row * 4 + (chunk >> 1)]);
            float value[8];
            decode_e2m1x8(packed, value);
            const uint4 bits{pack_bf16x2(value[0] * scale, value[1] * scale),
                             pack_bf16x2(value[2] * scale, value[3] * scale),
                             pack_bf16x2(value[4] * scale, value[5] * scale),
                             pack_bf16x2(value[6] * scale, value[7] * scale)};
            store_vec(&shared.weight[row * kA16BK + gemm_swz64(row, chunk * 8)], bits);
        }
    };

#pragma unroll
    for (int s = 0; s < kA16Stages; ++s) {
        stage(s, s);
        cp_commit();
    }

    float acc[kMmaM][kMmaN][4] = {};
    const int a_row    = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col    = (lane >> 4) << 3;
    const int b_row    = lane & 7;
    const int b_col    = ((lane >> 3) & 1) << 3;

#pragma unroll 1
    for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
        const int slot = k_tile % kA16Stages;
        cp_wait<kA16Stages - 1>();
        __syncthreads();
        decode(slot);
        __syncthreads();
#pragma unroll
        for (int k16 = 0; k16 < kA16BK / 16; ++k16) {
            unsigned a[kMmaM][4];
#pragma unroll
            for (int m = 0; m < kMmaM; ++m) {
                const int row = warp_m * (kMmaM * 16) + m * 16 + a_row;
                ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                            smem_addr(&shared.activation[slot][row * kA16BK +
                                                               gemm_swz64(row, k16 * 16 + a_col)]));
            }
#pragma unroll
            for (int n = 0; n < kMmaN; ++n) {
                const int row = warp_n * (kMmaN * 8) + n * 8 + b_row;
                unsigned b[2];
                ldmatrix_x2(
                    b[0], b[1],
                    smem_addr(&shared.weight[row * kA16BK + gemm_swz64(row, k16 * 16 + b_col)]));
#pragma unroll
                for (int m = 0; m < kMmaM; ++m) {
                    mma_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3], a[m][0],
                             a[m][1], a[m][2], a[m][3], b[0], b[1]);
                }
            }
        }
        __syncthreads();
        if (k_tile + kA16Stages < kKTiles) { stage(slot, k_tile + kA16Stages); }
        cp_commit();
    }
    cp_wait<0>();
    __syncthreads();

    // Epilogue through shared memory: [Columns][128 rows] FP32 after the
    // divisor.
    static_assert(sizeof(A16Shared<Columns>) >= Columns * (kA16BN + 4) * sizeof(float));
    auto* tile          = reinterpret_cast<float*>(&shared);
    constexpr int kPad  = kA16BN + 4;
    const float inverse = 1.0F / divisors[expert];
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
#pragma unroll
    for (int m = 0; m < kMmaM; ++m) {
#pragma unroll
        for (int n = 0; n < kMmaN; ++n) {
            const int column                    = warp_m * (kMmaM * 16) + m * 16 + gid;
            const int row                       = warp_n * (kMmaN * 8) + n * 8 + 2 * lid;
            tile[column * kPad + row]           = acc[m][n][0] * inverse;
            tile[column * kPad + row + 1]       = acc[m][n][1] * inverse;
            tile[(column + 8) * kPad + row]     = acc[m][n][2] * inverse;
            tile[(column + 8) * kPad + row + 1] = acc[m][n][3] * inverse;
        }
    }
    __syncthreads();
    if constexpr (Mode == A16Mode::GateUp) {
        // Columns x 64 products, eight a thread-task.
        for (int task = tid; task < Columns * (kA16BN / 2) / 8; task += kA16Threads) {
            const int column = task >> 3;
            const int j8     = (task & 7) * 8;
            if (column < active) {
                float product[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    product[i] = gelu_tanh(tile[column * kPad + j8 + i]) *
                                 tile[column * kPad + kA16BN / 2 + j8 + i];
                }
                const uint4 bits{
                    pack_bf16x2(product[0], product[1]), pack_bf16x2(product[2], product[3]),
                    pack_bf16x2(product[4], product[5]), pack_bf16x2(product[6], product[7])};
                const std::int64_t packed = begin + column_base + column;
                store_vec(output + packed * kInter + block_row * (kA16BN / 2) + j8, bits);
            }
        }
    } else {
        for (int task = tid; task < Columns * kA16BN / 8; task += kA16Threads) {
            const int column = task >> 4;
            const int r8     = (task & 15) * 8;
            if (column < active) {
                const float* value = tile + column * kPad + r8;
                const uint4 bits{pack_bf16x2(value[0], value[1]), pack_bf16x2(value[2], value[3]),
                                 pack_bf16x2(value[4], value[5]), pack_bf16x2(value[6], value[7])};
                const std::int64_t packed = begin + column_base + column;
                store_vec(output + packed * kHidden + block_row * kA16BN + r8, bits);
            }
        }
    }
}

// ---- reduction ----------------------------------------------------------------------------------
template <int Columns, int Depth>
struct A16Raw {
    __nv_bfloat16 activation[Depth][Columns * kA16BK];
    std::uint8_t codes[Depth][kA16BN * kA16BK / 2];
    std::uint8_t scales[Depth][kA16BN * 4];
};

template <int Columns>
struct A16Expanded : A16Raw<Columns, kA16Stages> {
    __nv_bfloat16 weight[kA16BN * kA16BK];
};

template <A16Mode Mode, int Columns>
__global__ __launch_bounds__(kA16Threads, 2) void a16_grouped_kernel(
    const __nv_bfloat16* __restrict__ activation, const int* __restrict__ packed_token,
    const int* __restrict__ offsets, Jobs jobs, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const float* __restrict__ divisors,
    __nv_bfloat16* __restrict__ output) {
    static_assert(Columns == 16 || Columns == 32 || Columns == 64);
    // The 16-column down tile already has one warp per output
    // group. Keep that and the long gate on the expansion path.
    // With wider down and short gate reuse each register pair
    // across the entire column tile within one warp.
    constexpr bool fragments =
        NINFERNO_BUILD_ARCH >= 80 && (Columns == 32 || (Mode == A16Mode::Down && Columns == 64));
    constexpr int depth     = fragments ? 3 : kA16Stages;
    constexpr int pending   = fragments ? depth - 1 : depth;
    constexpr int kMmaM     = fragments ? Columns / 16 : (Columns == 64 ? 2 : 1);
    constexpr int kMmaN     = fragments || Columns == 16 ? 2 : 4;
    constexpr int kRowWarps = kA16BN / (kMmaN * 8);
    constexpr int kLoads    = Columns == 64 ? 2 : 1;
    using Traits            = A16Traits<Mode>;
    constexpr int kKTiles   = Traits::kK / kA16BK;
    using Storage = std::conditional_t<fragments, A16Raw<Columns, depth>, A16Expanded<Columns>>;
    __shared__ __align__(16) Storage shared;
    if (!jobs.live()) { return; }
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int warp_m      = warp >> (kRowWarps == 4 ? 2 : 3);
    const int warp_n      = warp & (kRowWarps - 1);
    const int expert      = jobs.expert();
    const int column_base = jobs.column_base();
    const int begin       = offsets[expert];
    const int active      = min(Columns, offsets[expert + 1] - begin - column_base);
    const int block_row   = static_cast<int>(blockIdx.x);

    // Weight row of a local row of the tile, in the stacked plane.
    auto weight_row = [&](int local) -> std::int64_t {
        if constexpr (Mode == A16Mode::GateUp) {
            const int within = block_row * (kA16BN / 2) + (local & (kA16BN / 2 - 1)) +
                               (local >= kA16BN / 2 ? kInter : 0);
            return static_cast<std::int64_t>(expert) * kGateUpRows + within;
        } else {
            return static_cast<std::int64_t>(expert) * kHidden + block_row * kA16BN + local;
        }
    };

    // Activation rows: up to two sixteen-byte chunks a thread, resolved once for the
    // whole job.
    const __nv_bfloat16* source_row[kLoads];
    int source_bytes[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        const int item   = tid + i * kA16Threads;
        const int column = item >> 3;
        const bool live  = column < active;
        const int packed = begin + column_base + (live ? column : 0);
        if constexpr (Mode == A16Mode::GateUp) {
            source_row[i] = activation + static_cast<std::int64_t>(packed_token[packed]) * kHidden;
        } else {
            source_row[i] = activation + static_cast<std::int64_t>(packed) * kInter;
        }
        source_bytes[i] = live ? 16 : 0;
    }

    auto stage = [&](int slot, int k_tile) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int item   = tid + i * kA16Threads;
            const int column = item >> 3;
            const int chunk  = item & 7;
            if (Columns >= 32 || item < Columns * 8)
                cp_async_zfill<16, Cache::cg>(
                    &shared.activation[slot][column * kA16BK + gemm_swz64(column, chunk * 8)],
                    source_row[i] + k_tile * kA16BK + chunk * 8, source_bytes[i]);
        }
        // Codes: 128 rows x 32 bytes, two 16-byte chunks a row.
        {
            const int row  = tid >> 1;
            const int half = tid & 1;
            cp_async<16, Cache::cg>(&shared.codes[slot][row * 32 + half * 16],
                                    codes + weight_row(row) * (Traits::kK / 2) + k_tile * 32 +
                                        half * 16);
        }
        // Scales: the four block scales of a row in this 64-column tile are four
        // adjacent bytes.
        if (tid < kA16BN) {
            const std::int64_t row = weight_row(tid);
            const std::int64_t at  = ((row >> 7) * Traits::kScaleTiles + k_tile) * 512 +
                                    (row & 31) * 16 + ((row & 127) >> 5) * 4;
            cp_async<4>(&shared.scales[slot][tid * 4], scales + at);
        }
    };

    auto decode = [&](int slot) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int item  = tid + i * kA16Threads;
            const int row   = item >> 3;
            const int chunk = item & 7;
            const std::uint32_t packed =
                *reinterpret_cast<const std::uint32_t*>(&shared.codes[slot][row * 32 + chunk * 4]);
            const float scale = decode_nvfp4_e4m3(shared.scales[slot][row * 4 + (chunk >> 1)]);
            float value[8];
            decode_e2m1x8(packed, value);
            const uint4 bits{pack_bf16x2(value[0] * scale, value[1] * scale),
                             pack_bf16x2(value[2] * scale, value[3] * scale),
                             pack_bf16x2(value[4] * scale, value[5] * scale),
                             pack_bf16x2(value[6] * scale, value[7] * scale)};
            if constexpr (!fragments)
                store_vec(&shared.weight[row * kA16BK + gemm_swz64(row, chunk * 8)], bits);
        }
    };

#pragma unroll
    for (int s = 0; s < pending; ++s) {
        stage(s, s);
        cp_commit();
    }

    float acc[kMmaM][kMmaN][4] = {};
    const int a_row            = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col            = (lane >> 4) << 3;
    const int b_row            = fragments ? lane / 4 : lane & 7;
    const int b_col            = fragments ? lane % 4 : ((lane >> 3) & 1) << 3;

#pragma unroll 1
    for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
        const int slot = k_tile % depth;
        cp_wait<pending - 1>();
        __syncthreads();
        const int next = k_tile + pending;
        if constexpr (fragments) {
            // Every warp has released the previous slot.
            if (next < kKTiles) stage(next % depth, next);
            cp_commit();
        } else {
            decode(slot);
            __syncthreads();
        }
#pragma unroll
        for (int k16 = 0; k16 < kA16BK / 16; ++k16) {
            unsigned a[kMmaM][4];
#pragma unroll
            for (int m = 0; m < kMmaM; ++m) {
                const int row = warp_m * (kMmaM * 16) + m * 16 + a_row;
                ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                            smem_addr(&shared.activation[slot][row * kA16BK +
                                                               gemm_swz64(row, k16 * 16 + a_col)]));
            }
#pragma unroll
            for (int n = 0; n < kMmaN; ++n) {
                const int row = warp_n * (kMmaN * 8) + n * 8 + b_row;
                unsigned b[2];
                if constexpr (fragments) {
                    const float scale = decode_nvfp4_e4m3(shared.scales[slot][row * 4 + k16]);
                    const auto* bits  = &shared.codes[slot][row * 32 + k16 * 8 + b_col];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float2 pair = decode_nvfp4_e2m1x2(bits[4 * i]);
                        b[i]              = pack_bf16x2(pair.x * scale, pair.y * scale);
                    }
                } else {
                    ldmatrix_x2(
                        b[0], b[1],
                        smem_addr(
                            &shared.weight[row * kA16BK + gemm_swz64(row, k16 * 16 + b_col)]));
                }
#pragma unroll
                for (int m = 0; m < kMmaM; ++m) {
                    mma_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3], a[m][0],
                             a[m][1], a[m][2], a[m][3], b[0], b[1]);
                }
            }
        }
        if constexpr (!fragments) {
            __syncthreads();
            if (next < kKTiles) stage(slot, next);
            cp_commit();
        }
    }
    cp_wait<0>();
    __syncthreads();

    // Epilogue through shared memory: [Columns][128 rows] FP32 after the
    // divisor.
    static_assert(sizeof(Storage) >= Columns * (kA16BN + 4) * sizeof(float));
    auto* tile          = reinterpret_cast<float*>(&shared);
    constexpr int kPad  = kA16BN + 4;
    const float inverse = 1.0F / divisors[expert];
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
#pragma unroll
    for (int m = 0; m < kMmaM; ++m) {
#pragma unroll
        for (int n = 0; n < kMmaN; ++n) {
            const int column                    = warp_m * (kMmaM * 16) + m * 16 + gid;
            const int row                       = warp_n * (kMmaN * 8) + n * 8 + 2 * lid;
            tile[column * kPad + row]           = acc[m][n][0] * inverse;
            tile[column * kPad + row + 1]       = acc[m][n][1] * inverse;
            tile[(column + 8) * kPad + row]     = acc[m][n][2] * inverse;
            tile[(column + 8) * kPad + row + 1] = acc[m][n][3] * inverse;
        }
    }
    __syncthreads();
    if constexpr (Mode == A16Mode::GateUp) {
        // Columns x 64 products, eight a thread-task.
        for (int task = tid; task < Columns * (kA16BN / 2) / 8; task += kA16Threads) {
            const int column = task >> 3;
            const int j8     = (task & 7) * 8;
            if (column < active) {
                float product[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    product[i] = gelu_tanh(tile[column * kPad + j8 + i]) *
                                 tile[column * kPad + kA16BN / 2 + j8 + i];
                }
                const uint4 bits{
                    pack_bf16x2(product[0], product[1]), pack_bf16x2(product[2], product[3]),
                    pack_bf16x2(product[4], product[5]), pack_bf16x2(product[6], product[7])};
                const std::int64_t packed = begin + column_base + column;
                store_vec(output + packed * kInter + block_row * (kA16BN / 2) + j8, bits);
            }
        }
    } else {
        for (int task = tid; task < Columns * kA16BN / 8; task += kA16Threads) {
            const int column = task >> 4;
            const int r8     = (task & 15) * 8;
            if (column < active) {
                const float* value = tile + column * kPad + r8;
                const uint4 bits{pack_bf16x2(value[0], value[1]), pack_bf16x2(value[2], value[3]),
                                 pack_bf16x2(value[4], value[5]), pack_bf16x2(value[6], value[7])};
                const std::int64_t packed = begin + column_base + column;
                store_vec(output + packed * kHidden + block_row * kA16BN + r8, bits);
            }
        }
    }
}

}
