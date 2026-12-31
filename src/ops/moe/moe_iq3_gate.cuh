#pragma once

// The split-K grouped register MMA for complete row tiles of IQ3 GateUp.
#include "ops/moe/moe_gemm.cuh"

namespace ninferno::ops::detail::moe {

using Iq3GateTile = generic::RmmaSchedule<1, 8, 1, 1>;

// Each warp consumes 128 values per step. Each 256-value IQ3 block gives
// two complete steps, even if some warps skip the last iteration.
// IQ3_XXS pairs its loads only if every warp has a second step. IQ3_S
// holds one run at a time to avoid spilling the second.
inline constexpr int kIq3GateWarpStride = 128 * Iq3GateTile::kWarpsK;
inline constexpr int kIq3GateSlab       = 2 * kIq3GateWarpStride;

constexpr bool eligible_iq3_gate(std::int64_t k, int rows) {
    return k >= kIq3GateWarpStride && k % 256 == 0 && rows > 0 &&
           rows % Iq3GateTile::kRowsPerCta == 0;
}

static_assert(eligible_iq3_gate(2048, 16) && eligible_iq3_gate(4096, 48));
static_assert(!eligible_iq3_gate(0, 16) && !eligible_iq3_gate(2048, 17));
static_assert(eligible_iq3_gate(2304, 1152) && eligible_iq3_gate(2816, 704));
static_assert(!eligible_iq3_gate(768, 16) && !eligible_iq3_gate(2688, 16));

template <class Decoder, bool Relocated, bool Paired = true>
__global__ __launch_bounds__(Iq3GateTile::kThreads, 2) void iq3_gate_up(GemmArgs a) {
    static_assert(Decoder::kRun == 32 && Decoder::kTableWords % Iq3GateTile::kThreads == 0);
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    if (job >= *a.job_total) return;
    const int count = a.job_count[job];
    if (count <= 0) return;
    const int expert = a.job_expert[job], col0 = a.job_begin[job];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int quad = lane & 3, group = lane >> 2;
    const int local              = blockIdx.x * Iq3GateTile::kRowsPerCta;
    const int row0               = (Relocated ? 0 : expert * a.expert_rows) + local * a.row_step;
    const auto w                 = moe_expert_planes<Relocated>(a, expert);
    const __nv_bfloat16* xcol[1] = {
        group < count ? static_cast<const __nv_bfloat16*>(a.x) +
                            static_cast<std::int64_t>(a.packed_token[col0 + group]) * a.ldx
                      : nullptr};
    Decoder::stage();
    __syncthreads();

    using Runs = typename Decoder::Run[2][1][2];
    float acc[2][1][1][4]{};
    const auto load = [&](Runs& dst, int k) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = row0 + (group + 8 * h) * a.row_step + s * a.up_offset;
                if constexpr (Relocated)
                    dst[s][0][h] = Decoder::load(w, row, k + 32 * quad);
                else
                    dst[s][0][h] = Decoder::load(a.w, row, k + 32 * quad);
            }
        }
    };
#pragma unroll 1
    for (int k = 128 * warp; k < a.w.k; k += Paired ? kIq3GateSlab : kIq3GateWarpStride) {
        Runs first, second;
        load(first, k);
        if constexpr (Paired) load(second, k + kIq3GateWarpStride);
        generic::mma_step<Decoder, 1, 8, 2, 1>(acc, first, xcol, k, quad, a.w.k);
        if constexpr (Paired) {
            generic::mma_step<Decoder, 1, 8, 2, 1>(acc, second, xcol, k + kIq3GateWarpStride, quad,
                                                   a.w.k);
        }
    }

    // One warp per pair of live columns. The lane now selects a row and
    // column, so read the original MMA lane and element for that cell.
    // Pitch 33 maps the four sets of eight rows to distinct shared banks.
    __shared__ float part[8][2][4][33];
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int e = 0; e < 4; ++e) part[warp][s][e][lane] = acc[s][0][0][e];
    __syncthreads();
    const int row = lane & 15, c = 2 * warp + (lane >> 4);
    if (c >= count) return;
    const int src = 4 * (row & 7) + warp, e = (row >> 3) * 2 + (c & 1);
    // Keep the generic split-K sequence, including the first partial.
    float gate = part[0][0][e][src], up = part[0][1][e][src];
#pragma unroll
    for (int i = 1; i < 8; i++) {
        gate += part[i][0][e][src];
        up += part[i][1][e][src];
    }
    const auto bias_row = moe_bias_row<Relocated>(a, expert, row0 + row * a.row_step);
    const float y =
        moe_activation(a, gate + moe_bias(a, bias_row), up + moe_bias(a, bias_row + a.up_offset));
    static_cast<__nv_bfloat16*>(
        a.out_bf16)[static_cast<std::int64_t>(col0 + c) * a.ldo + local + row] =
        __float2bfloat16_rn(y);
}

template <class Decoder, bool Paired = true>
bool launch_iq3_gate(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                     cudaStream_t stream) {
    if (stage == Stage::GateUp && args.sub_tiles == 1 && eligible_iq3_gate(args.w.k, args.rows) &&
        build_features().mma_tensor) {
        const auto tile = schedule_info(schedule);
        if (tile.warps_m == Iq3GateTile::kWarpsM && tile.warps_k == Iq3GateTile::kWarpsK &&
            tile.m_tiles == Iq3GateTile::kMTiles && tile.n_tiles == Iq3GateTile::kNTiles) {
            const bool complete = args.w.k % kIq3GateSlab == 0;
            if (!complete && !build_features().mma_bf16_native) return false;
            auto kernel = args.expert_codes ? iq3_gate_up<Decoder, true, false>
                                            : iq3_gate_up<Decoder, false, false>;
            if constexpr (Paired) {
                if (complete) {
                    kernel = args.expert_codes ? iq3_gate_up<Decoder, true, true>
                                               : iq3_gate_up<Decoder, false, true>;
                }
            }
            CUDA_CHECK(pdl::launch({grid, dim3(Iq3GateTile::kThreads), 0, stream}, args.pdl != 0,
                                   false, kernel, args));
            return true;
        }
    }
    return false;
}

} // namespace ninferno::ops::detail::moe
