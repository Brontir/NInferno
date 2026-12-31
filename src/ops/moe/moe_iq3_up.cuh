#pragma once
#include "ops/moe/moe_gemm.cuh"

namespace ninferno::ops::detail::moe {

using Iq3UpTile = generic::RmmaSchedule<1, 8, 1, 1>;

// A16 non-gated Up. Every warp handles 128 values per trip in K.
// A 256-aligned bank has no partial warp, even when the last CTA
// iteration has fewer than eight participating warps.
template <class Decoder, bool Relocated>
__global__ __launch_bounds__(Iq3UpTile::kThreads, 2) void iq3_up(GemmArgs a) {
    static_assert(Decoder::kRun == 32 && Decoder::kTableWords == Iq3UpTile::kThreads);
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    if (job >= *a.job_total) return;
    const int count = a.job_count[job];
    if (count <= 0) return;
    const int expert = a.job_expert[job], col0 = a.job_begin[job];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int quad = lane & 3, group = lane >> 2;
    const int local              = blockIdx.x * Iq3UpTile::kRowsPerCta;
    const int row0               = (Relocated ? 0 : expert * a.expert_rows) + local;
    const auto w                 = moe_expert_planes<Relocated>(a, expert);
    const __nv_bfloat16* xcol[1] = {
        group < count ? static_cast<const __nv_bfloat16*>(a.x) +
                            static_cast<std::int64_t>(a.packed_token[col0 + group]) * a.ldx
                      : nullptr};
    Decoder::stage();
    __syncthreads();

    using Runs = typename Decoder::Run[1][1][2];
    float acc[1][1][1][4]{};
    constexpr int stride = 128 * Iq3UpTile::kWarpsK;
#pragma unroll 1
    for (int k = 128 * warp; k < a.w.k; k += stride) {
        Runs runs;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = row0 + group + 8 * h, col = k + 32 * quad;
            if constexpr (Relocated)
                runs[0][0][h] = Decoder::load(w, row, col);
            else
                runs[0][0][h] = Decoder::load(a.w, row, col);
        }
        generic::mma_step<Decoder, 1, 8, 1, 1>(acc, runs, xcol, k, quad, a.w.k);
    }

    // One warp per pair of live columns. Bank pitch 33 keeps different
    // output rows distinct. Add the eight partials in generic order.
    __shared__ float part[8][4][33];
#pragma unroll
    for (int e = 0; e < 4; ++e) part[warp][e][lane] = acc[0][0][0][e];
    __syncthreads();
    const int row = lane & 15, col = 2 * warp + (lane >> 4);
    if (col >= count) return;
    const int src = 4 * (row & 7) + warp, e = (row >> 3) * 2 + (col & 1);
    float v = part[0][e][src];
#pragma unroll
    for (int i = 1; i < 8; ++i) v += part[i][e][src];
    const auto bias_row = moe_bias_row<Relocated>(a, expert, row0 + row);
    const float y       = moe_up_activation(a, v + moe_bias(a, bias_row));
    static_cast<__nv_bfloat16*>(
        a.out_bf16)[static_cast<std::int64_t>(col0 + col) * a.ldo + local + row] =
        __float2bfloat16_rn(y);
}

constexpr bool full_iq3_up(std::int64_t k, int rows) {
    return k >= 1024 && k % 256 == 0 && rows > 0 && rows % Iq3UpTile::kRowsPerCta == 0;
}

static_assert(full_iq3_up(2816, 2048) && full_iq3_up(2048, 512));
static_assert(!full_iq3_up(2688, 2048) && !full_iq3_up(2816, 2047));
static_assert(!full_iq3_up(0, 16) && !full_iq3_up(1024, 0));

template <class Decoder>
bool launch_iq3_up(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                   cudaStream_t stream) {
    if (stage != Stage::Up || args.sub_tiles != 1 || args.row_step != 1 ||
        !full_iq3_up(args.w.k, args.rows) || !build_features().mma_bf16_native)
        return false;
    const auto tile = schedule_info(schedule);
    if (tile.warps_m != Iq3UpTile::kWarpsM || tile.warps_k != Iq3UpTile::kWarpsK ||
        tile.m_tiles != Iq3UpTile::kMTiles || tile.n_tiles != Iq3UpTile::kNTiles)
        return false;
    CUDA_CHECK(pdl::launch({grid, dim3(Iq3UpTile::kThreads), 0, stream}, args.pdl != 0, false,
                           args.expert_codes ? iq3_up<Decoder, true> : iq3_up<Decoder, false>,
                           args));
    return true;
}
} // namespace ninferno::ops::detail::moe
