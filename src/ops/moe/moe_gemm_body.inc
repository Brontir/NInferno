// The body of moe_gemm_kernel (kRelocated false: the banks as stored) and relocated_moe_gemm (true:
// expert planes from GemmArgs::expert_codes), also used by the one-subtile IQ2_XS Down CTA.
constexpr int R     = Decoder::kRun;
constexpr int KStep = 4 * R;
constexpr int J     = R / 4;
constexpr int MT    = Schedule::kMTiles;
constexpr int NT    = Schedule::kNTiles;
constexpr int WK    = Schedule::kWarpsK;
// Only a decoder launched on one complete subtile, full K steps and full row tiles
// may skip these checks. All other paths retain their original bounds.
constexpr bool kWhole = [] {
    if constexpr (requires { Decoder::kWholeNvfp4Down; }) return Decoder::kWholeNvfp4Down;
    return false;
}();
static_assert(!kWhole || (S == Stage::Down && MT == 1 && NT == 1 && WK == 2 && R == 16));
constexpr int kSets = S == Stage::GateUp ? 2 : 1;
// The expert's first projection: slots gather their tokens, the epilogue applies the activation.
constexpr bool kFirst = S == Stage::GateUp || S == Stage::Up || S == Stage::Half;
constexpr int kWidth  = NT * 8;
using Run             = typename Decoder::Run;

const int lane   = static_cast<int>(threadIdx.x) & 31;
const int warp   = static_cast<int>(threadIdx.x) >> 5;
const int warp_m = warp / WK;
const int warp_k = warp - warp_m * WK;
const int quad   = lane & 3;
const int group  = lane >> 2;
const int local0 = static_cast<int>(blockIdx.x) * Schedule::kRowsPerCta + warp_m * MT * 16;
// Under GemmArgs::pdl the producer (the previous stage, the router's normed input) may still
// run: every global load comes after the wait. The trigger lets the next stage's CTAs take
// the SMs this grid leaves, to wait there.
pdl::wait_for_dependencies();
if (threadIdx.x == 0) pdl::trigger_dependents();
if constexpr (S == Stage::Router) {
    if (a.xq != nullptr) {
        const std::int64_t tasks = static_cast<std::int64_t>(a.tokens) * (a.xq_ld / 32);
        const std::int64_t cta   = static_cast<std::int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
        const std::int64_t stride =
            static_cast<std::int64_t>(gridDim.x) * gridDim.y * Schedule::kThreads;
        for (std::int64_t task = cta * Schedule::kThreads + threadIdx.x; task < tasks;
             task += stride) {
            quantize_x_task(static_cast<const __nv_bfloat16*>(a.xq), a.xq_ldx, a.xq_k, a.xq_ld,
                            task, a.xq_codes, a.xq_scales, a.xq_sums, a.xq_lanes, a.xq_group);
        }
    }
}

// Columns of this CTA: [col0, col0 + count) of the call (Router) or of the slot order.
int expert = 0;
int col0   = 0;
int count  = 0;
if constexpr (S == Stage::Router) {
    col0  = static_cast<int>(blockIdx.y) * kWidth;
    count = min(kWidth, a.tokens - col0);
} else {
    const int tiles = kSingleSubtile || kWhole ? 1 : a.sub_tiles;
    const int job   = static_cast<int>(blockIdx.y) / tiles;
    const int sub   = static_cast<int>(blockIdx.y) - job * tiles;
    if (job >= *a.job_total) return;
    expert = a.job_expert[job];
    col0   = a.job_begin[job] + sub * kWidth;
    count  = min(kWidth, a.job_begin[job] + a.job_count[job] - col0);
}
if (count <= 0) return;
// Every return above is the whole CTA's, so the barrier after staging is reached by all.
if constexpr (generic::TableOf<Decoder>::value) {
    Decoder::stage();
    __syncthreads();
}
// The expert's weight planes: the bank's, or its relocated rows (GemmArgs::expert_codes).
constexpr bool relocated      = kRelocated && S != Stage::Router;
[[maybe_unused]] const auto w = moe_expert_planes<relocated>(a, expert);
const std::int64_t row_base =
    relocated ? std::int64_t{0} : static_cast<std::int64_t>(expert) * a.expert_rows;

// This lane's activation column per n-tile.
const __nv_bfloat16* xcol[NT];
#pragma unroll
for (int n = 0; n < NT; ++n) {
    const int c = n * 8 + group;
    int src     = 0;
    if (c < count) {
        src = col0 + c;
        if constexpr (kFirst) src = a.packed_token[src];
    }
    xcol[n] = c < count
                  ? static_cast<const __nv_bfloat16*>(a.x) + static_cast<std::int64_t>(src) * a.ldx
                  : nullptr;
}

const int steps = (a.w.k + KStep - 1) / KStep;
float acc[kSets][MT][NT][4];
#pragma unroll
for (int s = 0; s < kSets; ++s)
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
            acc[s][m][n][0] = acc[s][m][n][1] = acc[s][m][n][2] = acc[s][m][n][3] = 0.0F;

const auto weight_row = [&](int l, int s) -> int {
    return static_cast<int>(row_base + static_cast<std::int64_t>(l) * (kWhole ? 1 : a.row_step) +
                            (s == 1 ? a.up_offset : 0));
};

using Runs           = Run[kSets][MT][2];
const auto load_step = [&](Runs& dst, int step) {
    const int k0    = step * KStep + quad * R;
    const bool k_ok = (generic::GroupTailOf<Decoder>::value ? step * KStep : k0) < a.w.k;
#pragma unroll
    for (int s = 0; s < kSets; ++s)
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int l = local0 + m * 16 + h * 8 + group;
                if constexpr (relocated) {
                    dst[s][m][h] = (!kWhole && l >= a.rows) ? Decoder::zero()
                                   : (kWhole || k_ok)
                                       ? Decoder::load(w, weight_row(l, s), k0)
                                       : Decoder::masked(w, weight_row(l, s), step * KStep);
                } else {
                    dst[s][m][h] = (!kWhole && l >= a.rows) ? Decoder::zero()
                                   : (kWhole || k_ok)
                                       ? Decoder::load(a.w, weight_row(l, s), k0)
                                       : Decoder::masked(a.w, weight_row(l, s), step * KStep);
                }
            }
};

const auto compute_step = [&](const Runs& src, int step) {
    const int k0 = (generic::GroupTailOf<Decoder>::value ? 0 : quad * R) + step * KStep;
    const __nv_bfloat16* col[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) col[n] = (kWhole || k0 < a.w.k) ? xcol[n] : nullptr;
    generic::mma_step<Decoder, NT, J, kSets, MT>(acc, src, col, step * KStep, quad, a.w.k);
};

if constexpr (S == Stage::Router) {
    // A warp's steps warp_k, warp_k + WK, ... in order, kRouterBatch loads in flight.
    Run batch[kRouterBatch][kSets][MT][2];
#pragma unroll 1
    for (int base = warp_k; base < steps; base += kRouterBatch * WK) {
#pragma unroll
        for (int d = 0; d < kRouterBatch; ++d) {
            if (base + d * WK < steps) load_step(batch[d], base + d * WK);
        }
#pragma unroll
        for (int d = 0; d < kRouterBatch; ++d) {
            if (base + d * WK < steps) compute_step(batch[d], base + d * WK);
        }
    }
} else {
    Run ring[2][kSets][MT][2];
    if (warp_k < steps) load_step(ring[0], warp_k);
#pragma unroll 1
    for (int step = warp_k; step < steps; step += 2 * WK) {
        if (step + WK < steps) load_step(ring[1], step + WK);
        compute_step(ring[0], step);
        if (step + WK >= steps) break;
        if (step + 2 * WK < steps) load_step(ring[0], step + 2 * WK);
        compute_step(ring[1], step + WK);
    }
}

if constexpr (WK > 1) {
    __shared__ float partial[WK - 1][Schedule::kWarpsM][kSets][MT][NT][4][32];
    if (warp_k > 0) {
#pragma unroll
        for (int s = 0; s < kSets; ++s)
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int n = 0; n < NT; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        partial[warp_k - 1][warp_m][s][m][n][e][lane] = acc[s][m][n][e];
    }
    __syncthreads();
    if (warp_k != 0) return;
#pragma unroll
    for (int w = 0; w < WK - 1; ++w)
#pragma unroll
        for (int s = 0; s < kSets; ++s)
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int n = 0; n < NT; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        acc[s][m][n][e] += partial[w][warp_m][s][m][n][e][lane];
}

[[maybe_unused]] float expert_scale = 1.0F;
if constexpr (kWhole)
    expert_scale = a.w.divisors ? 1.0F / a.w.divisors[expert] : a.w.inverse_divisor;

// C fragment: rows group and group + 8 of each m16 tile, columns 2*quad and 2*quad + 1.
#pragma unroll
for (int m = 0; m < MT; ++m) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int l = local0 + m * 16 + group + (e >= 2 ? 8 : 0);
        if ((!kWhole && l >= a.rows) || warp_k != 0) continue;
        const int row0 = weight_row(l, 0);
        float scale0;
        if constexpr (kWhole) {
            // All rows of this direct, unbiased expert share one divisor.
            static_assert(!relocated);
            scale0 = expert_scale;
        } else if constexpr (relocated) {
            scale0 = Decoder::row_scale(w, row0);
        } else {
            scale0 = Decoder::row_scale(a.w, row0);
        }
        float scale1 = 0.0F;
        int row1     = 0;
        if constexpr (S == Stage::GateUp) {
            row1 = weight_row(l, 1);
            if constexpr (relocated) {
                scale1 = Decoder::row_scale(w, row1);
            } else {
                scale1 = Decoder::row_scale(a.w, row1);
            }
        }
        const float bias0 =
            kWhole ? 0.0F
                   : moe_bias(a, S == Stage::Router ? l : moe_bias_row<relocated>(a, expert, row0));
        const float bias1 =
            S == Stage::GateUp ? moe_bias(a, moe_bias_row<relocated>(a, expert, row1)) : 0.0F;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int c = n * 8 + 2 * quad + (e & 1);
            if (c >= count) continue;
            const float v0 = acc[0][m][n][e] * scale0 + bias0;
            if constexpr (S == Stage::Router) {
                a.out_f32[static_cast<std::int64_t>(col0 + c) * a.rows + l] = v0;
            } else if constexpr (S == Stage::Half) {
                __nv_bfloat16* const cell = static_cast<__nv_bfloat16*>(a.out_bf16) +
                                            static_cast<std::int64_t>(col0 + c) * a.ldo + l;
                *cell = moe_half(a, v0, cell);
            } else {
                float value = v0;
                if constexpr (S == Stage::GateUp) {
                    value = moe_activation(a, v0, acc[kSets - 1][m][n][e] * scale1 + bias1);
                } else if constexpr (S == Stage::Up) {
                    value = moe_up_activation(a, v0);
                }
                static_cast<__nv_bfloat16*>(
                    a.out_bf16)[static_cast<std::int64_t>(col0 + c) * a.ldo + l] =
                    __float2bfloat16_rn(value);
            }
        }
    }
}
