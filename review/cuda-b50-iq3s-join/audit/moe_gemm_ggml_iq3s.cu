// A16 IQ3_S grouped GateUp, Up and Down projections.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {
namespace {

using Tile = generic::RmmaSchedule<4, 1, 1, 1>;
using Base = generic::GgmlIq3SDecoder;

// All grid magnitudes m are odd in [1,15]. For odd m, (64+m) XOR
// 126 equals 64-m. Thus one XOR can apply four signs before the two
// packed subtractions remove the bias. Both FP16 and BF16 are exact
// for those operands. Keep the 512-word grid and the original scales.
template <int Threads>
struct SignedBlock : Base {
    static_assert(kTableWords % Threads == 0);

    __device__ static __forceinline__ void stage() {
        constexpr int N = kTableWords / Threads;
        unsigned grid[N];
#pragma unroll
        for (int i = 0; i < N; ++i)
            grid[i] = generic::ggml_iq::kIq3sGrid[threadIdx.x + i * Threads];
#pragma unroll
        for (int i = 0; i < N; ++i) table()[threadIdx.x + i * Threads] = grid[i] | 0x40404040U;
    }

    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        const unsigned low   = ((j < 4 ? r.idx.x : r.idx.y) >> (8 * (j & 3))) & 255U;
        const unsigned index = low | (((r.qh >> (4 * j)) & 1U) << 8);
        const unsigned nib   = (generic::uint4_word(r.sg, j >> 1) >> (16 * (j & 1))) & 15U;
        const unsigned mask  = ((nib * 0x00204081U) & 0x01010101U) * 126U;
        generic::byte_codes<64, kF16>(table()[index] ^ mask, lo, hi);
    }
};

#if NINFERNO_BUILD_ARCH >= 80 && NINFERNO_BUILD_ARCH < 89
// Join a pair of rows of the four-byte grid at the gather. Each byte of
// the high word supplies index bits for two MMAs. Gather the low bytes
// of MMA 0 and 2, then 1 and 3. Interleave them with those high bytes
// directly, saving the intermediate concatenation of four low bytes.
// Repeat for MMA 4..7. The source planes and their alignment are unchanged.
struct JoinedIq3S : SignedBlock<StepTile<8>::kThreads> {
    struct Run {
        uint4 index; // 9-bit indices in pairs (0,2), (1,3), (4,6), (5,7)
        uint4 sg;
        unsigned dsc;
    };

    __device__ static __forceinline__ Run load(const generic::GemmArgs& a, int row, int k0) {
        const int h            = (k0 >> 7) & 1;
        const unsigned qd      = (k0 >> 5) & 3U;
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (k0 >> 8);
        const auto* cb         = a.codes + 104 * blk;
        const auto* q          = reinterpret_cast<const uint2*>(cb + 32 * h);
        const auto* sg         = reinterpret_cast<const uint2*>(cb + 72 + 16 * h);
        const uint2 s0 = sg[0], s1 = sg[1];
        const unsigned high = *reinterpret_cast<const unsigned*>(cb + 64 + 4 * h) >> qd;
        const unsigned sc   = reinterpret_cast<const unsigned*>(a.high)[blk];
        const unsigned d    = reinterpret_cast<const unsigned short*>(a.scales)[blk];
        const uint2 q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
        const unsigned sel = qd | ((qd + 4U) << 4);
        const auto two     = [&](unsigned x, unsigned y, unsigned bits, unsigned ctl) {
            return __byte_perm(__byte_perm(x, y, sel), bits, ctl) & 0x01ff01ffU;
        };
        Run r;
        r.index = make_uint4(two(q0.x, q1.x, high, 0x5140U), two(q0.y, q1.y, high >> 4, 0x5140U),
                             two(q2.x, q3.x, high, 0x7160U), two(q2.y, q3.y, high >> 4, 0x7160U));
        const int sh = 4 * qd;
        r.sg         = make_uint4(s0.x >> sh, s0.y >> sh, s1.x >> sh, s1.y >> sh);
        r.dsc        = d | ((sc >> (16 * h)) << 16);
        return r;
    }

    __device__ static __forceinline__ float sub_scale(const Run& r, int g) {
        const unsigned n = (r.dsc >> (16 + 4 * g)) & 15U;
        return generic::half_bits(r.dsc) * static_cast<float>(1 + 2 * static_cast<int>(n));
    }

    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        const unsigned two  = generic::uint4_word(r.index, 2 * (j >> 2) + (j & 1));
        const unsigned idx  = j & 2 ? two >> 16 : two & 511U;
        const unsigned nib  = (generic::uint4_word(r.sg, j >> 1) >> (16 * (j & 1))) & 15U;
        const unsigned mask = ((nib * 0x00204081U) & 0x01010101U) * 126U;
        generic::byte_codes<64, kF16>(table()[idx] ^ mask, lo, hi);
    }
};
#endif

using SignedIq3S = SignedBlock<Tile::kThreads>;

struct StepIq3S {
    template <int Threads>
    using At = SignedBlock<Threads>;
};

// A five-CTA register budget helps short loops. At four or more
// full blocks it can cost throughput on every iteration.
constexpr bool short_iq3s_down(std::int64_t k) { return k > 0 && k % 256 == 0 && k / 256 < 4; }

static_assert(short_iq3s_down(256) && short_iq3s_down(512) && short_iq3s_down(768));
static_assert(!short_iq3s_down(0) && !short_iq3s_down(384));
static_assert(!short_iq3s_down(1024) && !short_iq3s_down(2048));

// One block of 256 IQ3_S values is two consecutive register MMA steps.
// Issue both before decoding either, preserving their K order. Whole
// rows and one sub-tile remove tail checks and the runtime job divisor.
// Limit registers to allow five four-warp CTAs per SM. Loading both
// halves together otherwise leaves room for as few as three.
template <bool Relocated>
__global__ __launch_bounds__(Tile::kThreads, 5) void iq3s_down(GemmArgs a) {
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    if (job >= *a.job_total) return;
    const int count = a.job_count[job];
    if (count <= 0) return;
    const int expert            = a.job_expert[job];
    const int col0              = a.job_begin[job];
    const int group             = (threadIdx.x & 31) >> 2;
    const int quad              = threadIdx.x & 3;
    const int local             = blockIdx.x * Tile::kRowsPerCta + (threadIdx.x >> 5) * 16 + group;
    const int row               = local + (Relocated ? 0 : expert * a.expert_rows);
    const auto w                = moe_expert_planes<Relocated>(a, expert);
    const __nv_bfloat16* col[1] = {group < count
                                       ? static_cast<const __nv_bfloat16*>(a.x) +
                                             static_cast<std::int64_t>(col0 + group) * a.ldx
                                       : nullptr};
    SignedIq3S::stage();
    __syncthreads();

    float acc[1][1][1][4]{};
    using Runs      = SignedIq3S::Run[1][1][2];
    const auto load = [&](Runs& runs, int k) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if constexpr (Relocated)
                runs[0][0][h] = SignedIq3S::load(w, row + 8 * h, k + 32 * quad);
            else
                runs[0][0][h] = SignedIq3S::load(a.w, row + 8 * h, k + 32 * quad);
        }
    };
#pragma unroll 1
    for (int k = 0; k < a.w.k; k += 256) {
        Runs first, second;
        load(first, k);
        load(second, k + 128);
        generic::mma_step<SignedIq3S, 1, 8, 1, 1>(acc, first, col, k, quad, a.w.k);
        generic::mma_step<SignedIq3S, 1, 8, 1, 1>(acc, second, col, k + 128, quad, a.w.k);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int c = 2 * quad + (e & 1);
        if (c >= count) continue;
        const int offset  = e >= 2 ? 8 : 0;
        const float value =
            acc[0][0][0][e] + moe_bias(a, moe_bias_row<Relocated>(a, expert, row + offset));
        static_cast<__nv_bfloat16*>(
            a.out_bf16)[static_cast<std::int64_t>(col0 + c) * a.ldo + local + offset] =
            __float2bfloat16_rn(value);
    }
}

} // namespace

void launch_gemm_ggml_iq3s(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                           cudaStream_t stream) {
    // NINFERNO-SPECIAL(arch:sm80..sm88): The joined load trades integer
    // instructions for byte permutes. The gain held on native BF16
    // Ampere for two or three full rounds. Four rounds lost at short T.
#if NINFERNO_BUILD_ARCH >= 80 && NINFERNO_BUILD_ARCH < 89
    constexpr int round = 8 * kStepValues<Base>;
    if (stage == Stage::GateUp && (args.w.k == 2 * round || args.w.k == 3 * round) &&
        build_features().mma_bf16_native &&
        launch_step_tile<StepDecoder<JoinedIq3S>, kStepGateUp>(stage, schedule, args, grid, stream))
        return;
#endif
    if (build_features().mma_bf16_native &&
        launch_step_tile<StepIq3S, kStepGateUp | kStepUp | kStepDown>(stage, schedule, args, grid,
                                                                      stream)) {
        return;
    }
    if (stage == Stage::Down && args.sub_tiles == 1 && args.row_step == 1 &&
        args.rows % Tile::kRowsPerCta == 0 && short_iq3s_down(args.w.k) &&
        build_features().mma_tensor) {
        const auto tile = schedule_info(schedule);
        if (tile.warps_m == Tile::kWarpsM && tile.warps_k == Tile::kWarpsK &&
            tile.m_tiles == Tile::kMTiles && tile.n_tiles == Tile::kNTiles) {
            const bool relocated = args.expert_codes != nullptr;
            CUDA_CHECK(pdl::launch({grid, dim3(Tile::kThreads), 0, stream}, args.pdl != 0, false,
                                   relocated ? iq3s_down<true> : iq3s_down<false>, args));
            return;
        }
    }
    launch_moe<Base>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
