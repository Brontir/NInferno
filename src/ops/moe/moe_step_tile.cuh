#pragma once

// The split-K grouped register MMA for calls of whole K steps and whole row tiles, as one kernel
// for the expert's stages: GateUp, an ungated Up, each Half and Down. No warp checks for
// the end of a row or of the tile, and the epilogue is spread over the warps. K is split and summed
// as in moe_gemm_kernel, so the results are the same bytes.
#include "ops/moe/moe_gemm.cuh"

namespace ninferno::ops::detail::moe {

// W warps share K, eight columns, 16 rows.
template <int W>
using StepTile = generic::RmmaSchedule<1, W, 1, 1>;

// A K step of a warp; the warps take the steps in turn.
template <class Decoder>
inline constexpr int kStepValues = 4 * Decoder::kRun;

// The decoder a CTA of Threads threads uses: the same for all, unless it stages a table by them.
template <class D>
struct StepDecoder {
    template <int Threads>
    using At = D;
};

// Two steps in flight gain 4 to 9 % on an RTX 3090 for the formats that ask for them, nothing on
// an RTX 4090, and lose up to 15 % on an RTX 5090.
inline constexpr bool kStepPairs = NINFERNO_BUILD_ARCH < 89;

// Paired: a warp has two steps' loads in flight, for which every warp needs an even number of
// steps. Without it any number of whole steps will do: a warp with none left leaves the loop. A
// decoder with a group tail reads a part of a step itself.
template <class Decoder, int W, bool Paired>
constexpr bool step_tile_fits(std::int64_t k, int rows) {
    constexpr int unit = generic::GroupTailOf<Decoder>::value
                             ? Decoder::kRun
                             : kStepValues<Decoder> * (Paired ? 2 * W : 1);
    return k > 0 && k % unit == 0 && rows > 0 && rows % StepTile<W>::kRowsPerCta == 0;
}

template <class Decoder, int W, Stage S, bool Relocated, bool Paired, int Helpers = 0>
__global__ __launch_bounds__(StepTile<W>::kThreads + 32 * Helpers,
                             2) void step_tile_kernel(GemmArgs a) {
    static_assert(S == Stage::GateUp || S == Stage::Up || S == Stage::Down || S == Stage::Half);
    constexpr int kSets   = S == Stage::GateUp ? 2 : 1;
    constexpr int kRun    = Decoder::kRun;
    constexpr int kStep   = kStepValues<Decoder>;
    constexpr int kStride = kStep * W;
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    if (job >= *a.job_total) return;
    const int count = a.job_count[job];
    if (count <= 0) return;
    const int expert = a.job_expert[job], col0 = a.job_begin[job];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int quad = lane & 3, group = lane >> 2;
    const int local              = blockIdx.x * StepTile<W>::kRowsPerCta;
    const int row0               = (Relocated ? 0 : expert * a.expert_rows) + local * a.row_step;
    const auto w                 = moe_expert_planes<Relocated>(a, expert);
    const __nv_bfloat16* xcol[1] = {nullptr};
    if (group < count) {
        // The first projection gathers its slots' tokens; Down reads the slots.
        const int src = S == Stage::Down ? col0 + group : a.packed_token[col0 + group];
        xcol[0] = static_cast<const __nv_bfloat16*>(a.x) + static_cast<std::int64_t>(src) * a.ldx;
    }
    if constexpr (generic::TableOf<Decoder>::value) {
        Decoder::stage();
        __syncthreads();
    }

    static_assert(Helpers == 0 || (S == Stage::GateUp && !Paired && Helpers > 0 && Helpers <= W));
    // Pitch 33 maps the four sets of eight rows to distinct shared banks.
    __shared__ float part[W][kSets][4][33];
    const auto accumulate = [&](auto projections, int owner, int side) {
        constexpr int Sets = decltype(projections)::value;
        using Runs         = typename Decoder::Run[Sets][1][2];
        float acc[Sets][1][1][4]{};
        const auto load = [&](Runs& dst, int k) {
#pragma unroll
            for (int s = 0; s < Sets; ++s) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = row0 + (group + 8 * h) * a.row_step + (s + side) * a.up_offset;
                    if constexpr (Relocated)
                        dst[s][0][h] = Decoder::load(w, row, k + kRun * quad);
                    else
                        dst[s][0][h] = Decoder::load(a.w, row, k + kRun * quad);
                }
            }
        };
#pragma unroll 1
        for (int k = kStep * owner; k < a.w.k; k += Paired ? 2 * kStride : kStride) {
            Runs first;
            [[maybe_unused]] Runs second;
            load(first, k);
            if constexpr (Paired) load(second, k + kStride);
            generic::mma_step<Decoder, 1, kRun / 4, Sets, 1>(acc, first, xcol, k, quad, a.w.k);
            if constexpr (Paired) {
                generic::mma_step<Decoder, 1, kRun / 4, Sets, 1>(acc, second, xcol, k + kStride,
                                                                 quad, a.w.k);
            }
        }

#pragma unroll
        for (int s = 0; s < Sets; ++s)
#pragma unroll
            for (int e = 0; e < 4; ++e) part[owner][s + side][e][lane] = acc[s][0][0][e];
    };
    if constexpr (Helpers == 0) {
        accumulate(std::integral_constant<int, kSets>{}, warp, 0);
    } else {
        // The first Helpers K streams are the longest. Their Up projections
        // run on extra warps, keeping the logical partials and reduction order.
        if (warp < Helpers || warp >= W)
            accumulate(std::integral_constant<int, 1>{}, warp % W, warp / W);
        else
            accumulate(std::integral_constant<int, 2>{}, warp, 0);
    }

    // One warp per pair of live columns. The lane now selects a row and
    // column, so read the original MMA lane and element for that cell.
    __syncthreads();
    const int row = lane & 15, c = 2 * warp + (lane >> 4);
    if (c >= count) return;
    const int src = 4 * (row & 7) + warp, e = (row >> 3) * 2 + (c & 1);
    const int first_row = row0 + row * a.row_step;
    // Set s's sum of this cell, with its row's scale and bias: the generic split-K sequence,
    // including the first partial.
    const auto sum = [&](int s) {
        float v = part[0][s][e][src];
#pragma unroll
        for (int i = 1; i < W; i++) v += part[i][s][e][src];
        const int r = first_row + s * a.up_offset;
        float scale;
        if constexpr (Relocated)
            scale = Decoder::row_scale(w, r);
        else
            scale = Decoder::row_scale(a.w, r);
        return v * scale + moe_bias(a, moe_bias_row<Relocated>(a, expert, r));
    };
    // The Gate half rounds its activation to BF16. The Up half multiplies
    // the stored value. Keep that intermediate and the original row order.
    if constexpr (S == Stage::Half) {
        auto* cell = static_cast<__nv_bfloat16*>(a.out_bf16) +
                     static_cast<std::int64_t>(col0 + c) * a.ldo + local + row;
        *cell = moe_half(a, sum(0), cell);
        return;
    }
    float y;
    if constexpr (S == Stage::GateUp)
        y = moe_activation(a, sum(0), sum(1));
    else if constexpr (S == Stage::Up)
        y = moe_up_activation(a, sum(0));
    else
        y = sum(0);
    static_cast<__nv_bfloat16*>(
        a.out_bf16)[static_cast<std::int64_t>(col0 + c) * a.ldo + local + row] =
        __float2bfloat16_rn(y);
}

template <class Decoders, int W, Stage S, bool Paired>
bool launch_step_tile_at(const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    using Decoder = typename Decoders::template At<StepTile<W>::kThreads>;
    if (!step_tile_fits<Decoder, W, Paired>(args.w.k, args.rows)) return false;
    CUDA_CHECK(pdl::launch({grid, dim3(StepTile<W>::kThreads), 0, stream}, args.pdl != 0, false,
                           args.expert_codes ? step_tile_kernel<Decoder, W, S, true, Paired>
                                             : step_tile_kernel<Decoder, W, S, false, Paired>,
                           args));
    return true;
}

// The stages a format takes the kernel for, by its bench (DECISIONS 377).
inline constexpr unsigned kStepGateUp = 1, kStepUp = 2, kStepDown = 4;

// Launches the call where the kernel takes it. Paired asks for GateUp's pairs of steps alone.
template <class Decoders, unsigned Stages, bool Paired = false>
bool launch_step_tile(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                      cudaStream_t stream) {
    static_assert(!Paired || Stages == kStepGateUp);
    if (args.sub_tiles != 1 || !build_features().mma_tensor) return false;
    const auto tile = schedule_info(schedule);
    if (tile.warps_m != 1 || tile.m_tiles != 1 || tile.n_tiles != 1) return false;
    if constexpr ((Stages & kStepGateUp) != 0) {
        if (stage == Stage::GateUp && tile.warps_k == 8)
            return launch_step_tile_at<Decoders, 8, Stage::GateUp, Paired>(args, grid, stream);
    }
    if constexpr ((Stages & kStepUp) != 0) {
        if (stage == Stage::Up && tile.warps_k == 8)
            return launch_step_tile_at<Decoders, 8, Stage::Up, false>(args, grid, stream);
    }
    if constexpr ((Stages & kStepDown) != 0) {
        if (stage == Stage::Down && tile.warps_k == 8)
            return launch_step_tile_at<Decoders, 8, Stage::Down, false>(args, grid, stream);
        if (stage == Stage::Down && tile.warps_k == 4)
            return launch_step_tile_at<Decoders, 4, Stage::Down, false>(args, grid, stream);
    }
    return false;
}

// Mixed banks gather the tokens of the same job in two launches. The
// register tile here has one 128-value step per warp twice over.
template <class Decoder, bool Up, bool Paired>
bool launch_step_half(Stage stage, int schedule, const GemmArgs& a, dim3 grid,
                      cudaStream_t stream) {
    if (stage != Stage::Half || a.sub_tiles != 1 || a.row_step != 1 ||
        ((a.activation & kUpHalf) != 0) != Up || a.w.k != 2 * 8 * kStepValues<Decoder> ||
        !build_features().mma_bf16_native)
        return false;
    const auto t = schedule_info(schedule);
    if (t.warps_m != 1 || t.warps_k != 8 || t.m_tiles != 1 || t.n_tiles != 1) return false;
    return launch_step_tile_at<StepDecoder<Decoder>, 8, Stage::Half, Paired>(a, grid, stream);
}

} // namespace ninferno::ops::detail::moe
