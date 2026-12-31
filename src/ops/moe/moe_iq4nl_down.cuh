#pragma once
#include "ops/moe/moe_gemm.cuh"

namespace ninferno::ops::detail::moe {

// Two or four 32-value blocks left in a 128-value visit. For a contiguous
// bank the launch checks scale alignment. An even block count per row keeps
// every pair aligned, including the last pair on a short visit.
__device__ __forceinline__ generic::GgmlIq4NlDecoder::Run iq4nl_pairs(const generic::GemmArgs& w,
                                                                      int row, int k, int quad) {
    const int first  = k / 32;
    const auto block = static_cast<std::int64_t>(row) * w.groups_per_row + first;
    const auto* c    = reinterpret_cast<const unsigned*>(w.codes + 16 * block + 4 * quad);
    const auto* d    = reinterpret_cast<const unsigned*>(w.scales + 2 * block);
    const bool full  = first + 2 < w.groups_per_row;
    generic::GgmlIq4NlDecoder::Run r;
    r.qs = make_uint4(c[0], c[4], full ? c[8] : 0U, full ? c[12] : 0U);
    r.qh = make_uint4(0, 0, 0, 0);
    r.dm = make_uint4(d[0], full ? d[1] : 0U, 0, 0);
    return r;
}

// One or two visits per warp. Keep the existing decoder's four ordered
// scale groups and the schedule's assignment of K to warps.
template <int W, bool Relocated>
__global__ __launch_bounds__(32 * W, 2) void iq4nl_down(GemmArgs a) {
    static_assert(W == 4 || W == 8);
    using Decoder = generic::GgmlIq4NlDecoder;
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    if (job >= *a.job_total) return;
    const int count = min(8, a.job_count[job]);
    if (count <= 0) return;
    const int col0 = a.job_begin[job], expert = a.job_expert[job];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group = lane >> 2, quad = lane & 3;
    const int local              = blockIdx.x * 16;
    const int row0               = local + (Relocated ? 0 : expert * a.expert_rows);
    const auto w                 = moe_expert_planes<Relocated>(a, expert);
    const __nv_bfloat16* cols[1] = {group < count
                                        ? static_cast<const __nv_bfloat16*>(a.x) +
                                              static_cast<std::int64_t>(col0 + group) * a.ldx
                                        : nullptr};
    float acc[1][1][1][4]{};
#pragma unroll 1
    for (int k = 128 * warp; k < a.w.k; k += 128 * W) {
        Decoder::Run rows[1][1][2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = row0 + group + 8 * h;
            // Each relocated scale pointer retains its original alignment contract.
            if constexpr (Relocated)
                rows[0][0][h] = Decoder::load(w, row, k + 32 * quad);
            else
                rows[0][0][h] = iq4nl_pairs(a.w, row, k, quad);
        }
        generic::mma_step<Decoder, 1, 8, 1, 1>(acc, rows, cols, k, quad, a.w.k);
    }

    // One warp reads two live columns, a half warp per contiguous store.
    // MMA lane 4 * (row % 8) + col / 2 owns its element. Padding shifts
    // adjacent fragment components onto different shared memory banks.
    __shared__ float part[W][4][33];
#pragma unroll
    for (int e = 0; e < 4; ++e) part[warp][e][lane] = acc[0][0][0][e];
    __syncthreads();
    const int row = lane & 15, col = 2 * warp + (lane >> 4);
    if (col >= count) return;
    const int src = 4 * (row & 7) + warp, e = (row >> 3) * 2 + (col & 1);
    float v = part[0][e][src];
#pragma unroll
    for (int i = 1; i < W; ++i) v += part[i][e][src];
    const auto bias_row = moe_bias_row<Relocated>(a, expert, row0 + row);
    const float y       = v + moe_bias(a, bias_row);
    static_cast<__nv_bfloat16*>(
        a.out_bf16)[static_cast<std::int64_t>(col0 + col) * a.ldo + local + row] =
        __float2bfloat16_rn(y);
}

inline bool launch_iq4nl_down(Stage stage, int schedule, const GemmArgs& a, dim3 grid,
                              cudaStream_t stream) {
    if (stage != Stage::Down || a.sub_tiles != 1 || a.row_step != 1 || a.rows % 16 != 0 ||
        a.w.k < 512 || a.w.k > 2048 || a.w.k % 64 != 0 ||
        (!a.expert_codes && reinterpret_cast<std::uintptr_t>(a.w.scales) % 4 != 0) ||
        !build_features().mma_bf16_native)
        return false;
    const auto tile = schedule_info(schedule);
    const int warps = a.w.k < 1024 ? 4 : 8;
    if (tile.warps_m != 1 || tile.warps_k != warps || tile.m_tiles != 1 || tile.n_tiles != 1)
        return false;
    const auto kernel = warps == 4 ? (a.expert_codes ? iq4nl_down<4, true> : iq4nl_down<4, false>)
                                   : (a.expert_codes ? iq4nl_down<8, true> : iq4nl_down<8, false>);
    CUDA_CHECK(pdl::launch({grid, dim3(32 * warps), 0, stream}, a.pdl != 0, false, kernel, a));
    return true;
}
} // namespace ninferno::ops::detail::moe
