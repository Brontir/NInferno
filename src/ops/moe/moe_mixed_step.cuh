#pragma once

// Two different IQ grids, one gather of eight BF16 columns. Each warp takes the
// same K steps as it does in each of the two eight-warp Stage::Half launches.
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {

// The joined kernel owns its shared memory. Carry the selected table with the
// run so mma_step can use the same decoder without instantiating table().
template <class Decoder>
struct MixedStepDecoder : Decoder {
    struct Run : Decoder::Run {
        const unsigned* lookup;
    };

    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        Decoder::pair_from(r, j, lo, hi, r.lookup);
    }
};

template <class Gate, class Up, bool Relocated>
__global__ __launch_bounds__(256, 2) void mixed_step_kernel(GemmArgs a, GemmArgs b) {
    static_assert(Gate::kRun == 32 && Up::kRun == 32);
    constexpr int kStep = kStepValues<Gate>;
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    if (job >= *a.job_total) return;
    const int count = a.job_count[job];
    if (count <= 0) return;
    const int expert = a.job_expert[job], col0 = a.job_begin[job];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int quad = lane & 3, group = lane >> 2;
    const int local              = blockIdx.x * StepTile<8>::kRowsPerCta;
    const int row0               = local + (Relocated ? 0 : expert * a.expert_rows);
    const auto wa                = moe_expert_planes<Relocated>(a, expert);
    const auto wb                = moe_expert_planes<Relocated>(b, expert);
    const __nv_bfloat16* xcol[1] = {nullptr};
    if (group < count) {
        const int src = a.packed_token[col0 + group];
        xcol[0] = static_cast<const __nv_bfloat16*>(a.x) + static_cast<std::int64_t>(src) * a.ldx;
    }

    // Keep tables and reduction scratch in one kernel-local allocation. With
    // RDC, nvlink can charge separate static decoder tables to every instance.
    struct Storage {
        alignas(8) unsigned gate[Gate::kTableWords];
        alignas(8) unsigned up[Up::kTableWords];
        float part[8][2][4][33];
    };

    static_assert(sizeof(Storage) <= 48 * 1024);
    __shared__ Storage storage;
    Gate::stage_into(storage.gate);
    Up::stage_into(storage.up);
    __syncthreads();

    float gate[1][1][1][4]{}, up[1][1][1][4]{};
#pragma unroll 1
    for (int k = kStep * warp; k < a.w.k; k += kStep * 8) {
        typename MixedStepDecoder<Gate>::Run g[1][1][2];
        typename MixedStepDecoder<Up>::Run u[1][1][2];
        const auto load = [&]<class D>(auto& runs, const auto& src, const unsigned* lookup) {
#pragma unroll
            for (int h = 0; h < 2; ++h)
                runs[0][0][h] = {D::load(src, row0 + group + 8 * h, k + quad * D::kRun), lookup};
        };
        if constexpr (Relocated)
            load.template operator()<Gate>(g, wa, storage.gate);
        else
            load.template operator()<Gate>(g, a.w, storage.gate);
        unsigned act[1][16]{};
        generic::load_act<Gate, 1, 8>(act, xcol, k, quad);
        generic::mma_step<MixedStepDecoder<Gate>, 1, 8, 1, 1, false, true>(gate, g, xcol, k, quad,
                                                                           a.w.k, nullptr, act[0]);
        if constexpr (Relocated)
            load.template operator()<Up>(u, wb, storage.up);
        else
            load.template operator()<Up>(u, b.w, storage.up);
        generic::mma_step<MixedStepDecoder<Up>, 1, 8, 1, 1, false, true>(up, u, xcol, k, quad,
                                                                         b.w.k, nullptr, act[0]);
    }

    // Same pitch, lane map and order as step_tile_kernel, including the first partial.
    auto& part = storage.part;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        part[warp][0][e][lane] = gate[0][0][0][e];
        part[warp][1][e][lane] = up[0][0][0][e];
    }
    __syncthreads();
    const int row = lane & 15, c = 2 * warp + (lane >> 4);
    if (c >= count) return;
    const int src = 4 * (row & 7) + warp, e = (row >> 3) * 2 + (c & 1);
    const auto dot = [&](int side) {
        float v = part[0][side][e][src];
#pragma unroll
        for (int i = 1; i < 8; ++i) v += part[i][side][e][src];
        return v;
    };
    // These IQ decoders have already applied their scales inside the K loop.
    const auto r  = moe_bias_row<Relocated>(a, expert, row0 + row);
    const float g = dot(0) + moe_bias(a, r);
    const float u = dot(1) + moe_bias(b, r);
    // Keep decision 313's BF16 rounding, including clamping the Up separately.
    __nv_bfloat16 rounded{};
    rounded                                      = moe_half(a, g, &rounded);
    const auto dst = static_cast<std::int64_t>(col0 + c) * a.ldo + local + row;
    static_cast<__nv_bfloat16*>(a.out_bf16)[dst] = moe_half(b, u, &rounded);
}

template <class Gate, class Up>
bool launch_mixed_step(int schedule, const GemmArgs& a, const GemmArgs& b, dim3 grid,
                       cudaStream_t stream) {
    if (!build_features().mma_bf16_native || a.sub_tiles != 1 || a.row_step != 1 ||
        a.w.k != 2 * 8 * kStepValues<Gate> || b.w.k != a.w.k || a.expert_rows != a.rows ||
        (a.expert_codes == nullptr) != (b.expert_codes == nullptr) ||
        !step_tile_fits<Gate, 8, false>(a.w.k, a.rows))
        return false;
    const auto s = schedule_info(schedule);
    if (s.warps_m != 1 || s.warps_k != 8 || s.m_tiles != 1 || s.n_tiles != 1) return false;
    CUDA_CHECK(pdl::launch({grid, dim3(256), 0, stream}, a.pdl != 0, false,
                           a.expert_codes ? mixed_step_kernel<Gate, Up, true>
                                          : mixed_step_kernel<Gate, Up, false>,
                           a, b));
    return true;
}

} // namespace ninferno::ops::detail::moe
