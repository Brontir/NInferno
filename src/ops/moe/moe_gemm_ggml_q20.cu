// Generic MoE grouped GEMM, ggml_q2_0 weights: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_gemm.cuh"

namespace ninferno::ops::detail::moe {
namespace {

using Q20Gate        = generic::RmmaSchedule<1, 8, 1, 1>;
using Decoder        = generic::GgmlQ20Decoder;
constexpr int kStep  = 4 * Decoder::kRun;
constexpr int kWarps = Q20Gate::kWarpsK;

// Two complete K waves and at most one more. Keep the 1x8 schedule's MMA order. Its usual
// epilogue reduces all eight columns in warp zero even when the expert has only one slot.
template <bool Relocated>
__global__ __launch_bounds__(Q20Gate::kThreads,
                             Q20Gate::kMinBlocks) void q20_gate_kernel(GemmArgs a) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int quad = lane & 3;
    const int job  = static_cast<int>(blockIdx.y);
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    if (job >= *a.job_total) return;
    const int count = min(8, a.job_count[job]);
    if (count <= 0) return;
    const int expert = a.job_expert[job];
    const int col0   = a.job_begin[job];
    const int local0 = static_cast<int>(blockIdx.x) * Q20Gate::kRowsPerCta;
    const auto w     = [&] {
        if constexpr (Relocated)
            return moe_expert_planes<true>(a, expert);
        else
            return a.w;
    }();
    const auto row = [&](int l, int s) {
        const std::int64_t base = Relocated ? 0 : static_cast<std::int64_t>(expert) * a.expert_rows;
        return static_cast<int>(base + static_cast<std::int64_t>(l) * a.row_step + s * a.up_offset);
    };

    const int group           = lane >> 2;
    const __nv_bfloat16* x[1] = {nullptr};
    if (group < count) {
        const int src = a.packed_token[col0 + group];
        x[0] = static_cast<const __nv_bfloat16*>(a.x) + static_cast<std::int64_t>(src) * a.ldx;
    }
    using Runs = Decoder::Run[2][1][2];
    float acc[2][1][1][4]{};
    const auto load = [&](Runs& r, int step) {
        const int k0 = step * kStep + quad * Decoder::kRun;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                r[s][0][h] = Decoder::load(w, row(local0 + 8 * h + group, s), k0);
            }
        }
    };
    const auto compute = [&](const Runs& r, int step) {
        generic::mma_step<Decoder, 1, Decoder::kRun / 4, 2, 1>(acc, r, x, step * kStep, quad, w.k);
    };
    Runs first, second;
    load(first, warp);
    load(second, warp + kWarps);
    compute(first, warp);
    compute(second, warp + kWarps);
    if ((warp + 2 * kWarps) * kStep < w.k) {
        load(first, warp + 2 * kWarps);
        compute(first, warp + 2 * kWarps);
    }

    // One warp per live pair of columns. A fragment element e chooses a column within the
    // pair and a half of the 16 rows. XOR these bits into the bank index so both the original
    // fragment stores and the transposed column-pair reads cover 32 different banks.
    __shared__ float part[kWarps][2][4][32];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            part[warp][s][e][lane ^ (((e & 1) << 1) | (e >> 1))] = acc[s][0][0][e];
        }
    }
    __syncthreads();
    const int c = warp * 2 + (lane >> 4);
    if (c >= count) return;
    const int l = local0 + (lane & 15);
    const int e = (c & 1) | ((lane >> 2) & 2);
    const int i = ((lane & 7) * 4 + warp) ^ (lane >> 3);
    float gate  = part[0][0][e][i];
    float up    = part[0][1][e][i];
#pragma unroll
    for (int p = 1; p < kWarps; ++p) {
        gate += part[p][0][e][i];
        up += part[p][1][e][i];
    }
    gate += moe_bias(a, moe_bias_row<Relocated>(a, expert, row(l, 0)));
    up += moe_bias(a, moe_bias_row<Relocated>(a, expert, row(l, 1)));
    static_cast<__nv_bfloat16*>(a.out_bf16)[static_cast<std::int64_t>(col0 + c) * a.ldo + l] =
        __float2bfloat16_rn(moe_activation(a, gate, up));
}

bool q20_short_gate(Stage stage, int schedule, const GemmArgs& a) {
    if (stage != Stage::GateUp || a.sub_tiles != 1 || a.rows % Q20Gate::kRowsPerCta ||
        a.w.k % kStep || a.w.k < 2 * kWarps * kStep || a.w.k > 3 * kWarps * kStep) {
        return false;
    }
    const auto s = schedule_info(schedule);
    return s.warps_m == 1 && s.warps_k == kWarps && s.m_tiles == 1 && s.n_tiles == 1;
}

using Q20Down = generic::RmmaSchedule<4, 1, 1, 1>;

// Four rows of warps each traverse four to six whole K steps. Two live weight loads per warp,
// no reduction between warps. Five CTAs bound the register demand of the unrolled prefix.
template <bool Relocated>
__global__ __launch_bounds__(Q20Down::kThreads, 5) void q20_down_kernel(GemmArgs a) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int quad  = lane & 3;
    const int group = lane >> 2;
    const int job   = static_cast<int>(blockIdx.y);
    const int local = static_cast<int>(blockIdx.x) * Q20Down::kRowsPerCta + warp * 16 + group;
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    if (job >= *a.job_total) return;
    const int count = min(8, a.job_count[job]);
    if (count <= 0) return;
    const int col0   = a.job_begin[job];
    const int expert = a.job_expert[job];
    const int steps  = a.w.k / kStep;
    // Unused columns may read the first live input. The MMA columns are independent and the
    // epilogue stores only live ones. This keeps all four activation loads per group unpredicated.
    const std::int64_t slot      = col0 + (group < count ? group : 0);
    const __nv_bfloat16* cols[1] = {static_cast<const __nv_bfloat16*>(a.x) + slot * a.ldx};
    const auto w                 = [&] {
        if constexpr (Relocated)
            return moe_expert_planes<true>(a, expert);
        else
            return a.w;
    }();
    const std::int64_t base = Relocated ? 0 : static_cast<std::int64_t>(expert) * a.expert_rows;
    using Runs              = Decoder::Run[1][1][2];
    float acc[1][1][1][4]{};
    const auto load = [&](Runs& r, int step) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            r[0][0][h] = Decoder::load(w, static_cast<int>(base + local + h * 8),
                                       kStep * step + quad * Decoder::kRun);
        }
    };
    const auto compute = [&](const Runs& r, int step) {
        generic::mma_step<Decoder, 1, Decoder::kRun / 4, 1, 1>(acc, r, cols, kStep * step, quad,
                                                               w.k);
    };
    Runs first, second;
    load(first, 0);
#pragma unroll
    for (int s = 0; s < 4; s += 2) {
        load(second, s + 1);
        compute(first, s);
        if (s == 0) load(first, 2);
        compute(second, s + 1);
    }
    if (steps > 4) {
        load(first, 4);
        if (steps > 5) load(second, 5);
        compute(first, 4);
        if (steps > 5) compute(second, 5);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int c = quad * 2 + (e & 1);
        const int l = local + (e >> 1) * 8;
        if (c < count) {
            static_cast<__nv_bfloat16*>(
                a.out_bf16)[static_cast<std::int64_t>(col0 + c) * a.ldo + l] =
                __float2bfloat16_rn(acc[0][0][0][e] +
                                    moe_bias(a, moe_bias_row<Relocated>(a, expert, base + l)));
        }
    }
}

bool q20_short_down(Stage stage, int schedule, const GemmArgs& a) {
    if (stage != Stage::Down || a.sub_tiles != 1 || a.rows % Q20Down::kRowsPerCta ||
        a.row_step != 1 || a.w.k % kStep || a.w.k < 4 * kStep || a.w.k > 6 * kStep) {
        return false;
    }
    const auto s = schedule_info(schedule);
    return s.warps_m == 4 && s.warps_k == 1 && s.m_tiles == 1 && s.n_tiles == 1;
}

} // namespace

void launch_gemm_ggml_q20(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                          cudaStream_t stream) {
    if (q20_short_gate(stage, schedule, args)) {
        const auto kernel = args.expert_codes ? q20_gate_kernel<true> : q20_gate_kernel<false>;
        CUDA_CHECK(pdl::launch({grid, dim3(Q20Gate::kThreads), 0, stream}, args.pdl != 0, false,
                               kernel, args));
        return;
    }
    if (q20_short_down(stage, schedule, args)) {
        const auto kernel = args.expert_codes ? q20_down_kernel<true> : q20_down_kernel<false>;
        CUDA_CHECK(pdl::launch({grid, dim3(Q20Down::kThreads), 0, stream}, args.pdl != 0, false,
                               kernel, args));
        return;
    }
    launch_moe<generic::GgmlQ20Decoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
