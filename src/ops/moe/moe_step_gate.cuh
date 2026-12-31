#pragma once

// The split-K grouped register MMA of an expert's first projection (GateUp, or the Up of an expert
// without a gate) for calls of whole K steps and whole row tiles. No warp
// checks for the end of a row or of the tile, and the epilogue is spread over the warps. K is
// split and summed as in moe_gemm_kernel, so the results are the same bytes.
#include "ops/moe/moe_gemm.cuh"

namespace ninferno::ops::detail::moe {

using StepGateTile = generic::RmmaSchedule<1, 8, 1, 1>;

// A K step of a warp; the warps take the steps in turn.
template <class Decoder>
inline constexpr int kGateStep = 4 * Decoder::kRun;

// Paired: a warp has two steps' loads in flight, for which every warp needs an even number of
// steps. Without it any number of whole steps will do: a warp with none left leaves the loop.
template <class Decoder, bool Paired>
constexpr bool step_gate_fits(std::int64_t k, int rows) {
    constexpr int unit = kGateStep<Decoder> * (Paired ? 2 * StepGateTile::kWarpsK : 1);
    return k > 0 && k % unit == 0 && rows > 0 && rows % StepGateTile::kRowsPerCta == 0;
}

// Two steps in flight gain 4 to 9 % on an RTX 3090 for the formats that ask for them, nothing on
// an RTX 4090, and lose up to 15 % on an RTX 5090.
inline constexpr bool kStepGatePairs = NINFERNO_BUILD_ARCH < 89;

template <class Decoder, bool Relocated, bool Paired, Stage S>
__global__ __launch_bounds__(StepGateTile::kThreads, 2) void step_gate_up(GemmArgs a) {
    static_assert(S == Stage::GateUp || S == Stage::Up);
    constexpr int kSets   = S == Stage::GateUp ? 2 : 1;
    constexpr int kRun    = Decoder::kRun;
    constexpr int kStep   = kGateStep<Decoder>;
    constexpr int kStride = kStep * StepGateTile::kWarpsK;
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    if (job >= *a.job_total) return;
    const int count = a.job_count[job];
    if (count <= 0) return;
    const int expert = a.job_expert[job], col0 = a.job_begin[job];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int quad = lane & 3, group = lane >> 2;
    const int local              = blockIdx.x * StepGateTile::kRowsPerCta;
    const int row0               = (Relocated ? 0 : expert * a.expert_rows) + local * a.row_step;
    const auto w                 = moe_expert_planes<Relocated>(a, expert);
    const __nv_bfloat16* xcol[1] = {
        group < count ? static_cast<const __nv_bfloat16*>(a.x) +
                            static_cast<std::int64_t>(a.packed_token[col0 + group]) * a.ldx
                      : nullptr};
    if constexpr (generic::TableOf<Decoder>::value) {
        Decoder::stage();
        __syncthreads();
    }

    using Runs = typename Decoder::Run[kSets][1][2];
    float acc[kSets][1][1][4]{};
    const auto load = [&](Runs& dst, int k) {
#pragma unroll
        for (int s = 0; s < kSets; ++s) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = row0 + (group + 8 * h) * a.row_step + s * a.up_offset;
                if constexpr (Relocated)
                    dst[s][0][h] = Decoder::load(w, row, k + kRun * quad);
                else
                    dst[s][0][h] = Decoder::load(a.w, row, k + kRun * quad);
            }
        }
    };
#pragma unroll 1
    for (int k = kStep * warp; k < a.w.k; k += Paired ? 2 * kStride : kStride) {
        Runs first, second;
        load(first, k);
        if constexpr (Paired) load(second, k + kStride);
        generic::mma_step<Decoder, 1, kRun / 4, kSets, 1>(acc, first, xcol, k, quad, a.w.k);
        if constexpr (Paired) {
            generic::mma_step<Decoder, 1, kRun / 4, kSets, 1>(acc, second, xcol, k + kStride, quad,
                                                              a.w.k);
        }
    }

    // One warp per pair of live columns. The lane now selects a row and
    // column, so read the original MMA lane and element for that cell.
    // Pitch 33 maps the four sets of eight rows to distinct shared banks.
    __shared__ float part[8][kSets][4][33];
#pragma unroll
    for (int s = 0; s < kSets; ++s)
#pragma unroll
        for (int e = 0; e < 4; ++e) part[warp][s][e][lane] = acc[s][0][0][e];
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
        for (int i = 1; i < 8; i++) v += part[i][s][e][src];
        const int r = first_row + s * a.up_offset;
        float scale;
        if constexpr (Relocated)
            scale = Decoder::row_scale(w, r);
        else
            scale = Decoder::row_scale(a.w, r);
        return v * scale + moe_bias(a, moe_bias_row<Relocated>(a, expert, r));
    };
    float y;
    if constexpr (S == Stage::GateUp)
        y = moe_activation(a, sum(0), sum(1));
    else
        y = moe_up_activation(a, sum(0));
    static_cast<__nv_bfloat16*>(
        a.out_bf16)[static_cast<std::int64_t>(col0 + c) * a.ldo + local + row] =
        __float2bfloat16_rn(y);
}

template <class Decoder, bool Paired, Stage S>
void launch_step_gate_stage(const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    CUDA_CHECK(pdl::launch({grid, dim3(StepGateTile::kThreads), 0, stream}, args.pdl != 0, false,
                           args.expert_codes ? step_gate_up<Decoder, true, Paired, S>
                                             : step_gate_up<Decoder, false, Paired, S>,
                           args));
}

template <class Decoder, bool Paired = false>
bool launch_step_gate(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                      cudaStream_t stream) {
    // An Up's K is padded to 2,816 (Nemotron), which has no even share of the steps.
    const bool takes = stage == Stage::GateUp || (stage == Stage::Up && !Paired);
    if (!takes || args.sub_tiles != 1 || !step_gate_fits<Decoder, Paired>(args.w.k, args.rows) ||
        !build_features().mma_tensor) {
        return false;
    }
    const auto tile = schedule_info(schedule);
    if (tile.warps_m != StepGateTile::kWarpsM || tile.warps_k != StepGateTile::kWarpsK ||
        tile.m_tiles != StepGateTile::kMTiles || tile.n_tiles != StepGateTile::kNTiles) {
        return false;
    }
    if constexpr (!Paired) {
        if (stage == Stage::Up) {
            launch_step_gate_stage<Decoder, Paired, Stage::Up>(args, grid, stream);
            return true;
        }
    }
    launch_step_gate_stage<Decoder, Paired, Stage::GateUp>(args, grid, stream);
    return true;
}

} // namespace ninferno::ops::detail::moe
