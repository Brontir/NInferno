// The body of moe_r8_kernel (kRelocated false: the banks as stored) and relocated_moe_r8 (true:
// expert planes from GemmArgs::expert_codes), included into both: the plain kernel compiles from
// the same text as before the offload, so its SASS and kernel_facts rows do not move (#1571).
static_assert(St != Stage::Router, "the router runs on the register MMA");
constexpr int kSets    = St == Stage::GateUp ? 2 : 1;
constexpr bool kFirst  = St == Stage::GateUp || St == Stage::Up; // slots gather tokens
constexpr int kRows    = S::kRows;
constexpr bool kHalves = generic::w4a8_halves<C>();
constexpr int kSpan    = generic::w4a8_span<C>();
constexpr int kStride  = generic::w4a8_stride<C>();
constexpr int kGroup   = kSpan * kStride;
static_assert(4 % kGroup == 0, "a 128-value K tile holds whole groups");
using Raw = typename C::Raw;
extern __shared__ __align__(16) unsigned char moe_r8_shared[];

// GemmArgs::pdl: the plan and the activation come from the producer.
pdl::wait_for_dependencies();
if (threadIdx.x == 0) pdl::trigger_dependents();
const int job = static_cast<int>(blockIdx.y);
if (job >= *a.job_total) return;
const int expert = a.job_expert[job];
const int col0   = a.job_begin[job];
// At most NT slots: the launch takes NT >= T, and a job has at most T.
assert(a.job_count[job] <= NT);
const int count = min(NT, a.job_count[job]);

const int tid    = static_cast<int>(threadIdx.x);
const int lane   = tid & 31;
const int warp   = tid >> 5;
const int blocks = a.w.k / 32;
const int groups = blocks / kGroup;
const int lanes  = a.r8_lanes;
const int sl     = lane & (lanes - 1); // lane within its row group
const int local0 = static_cast<int>(blockIdx.x) * S::kRowsPerCta * (32 / lanes) +
                   (warp * (32 / lanes) + lane / lanes) * kRows;
// The expert's weight planes: the bank's, or its relocated rows (GemmArgs::expert_codes).
constexpr bool relocated      = kRelocated;
[[maybe_unused]] const auto w = moe_expert_planes<relocated>(a, expert);
const std::int64_t row_base =
    relocated ? std::int64_t{0} : static_cast<std::int64_t>(expert) * a.expert_rows;
auto* x_lo    = reinterpret_cast<uint4*>(moe_r8_shared);
auto* x_hi    = x_lo + NT * blocks;
auto* x_scale = reinterpret_cast<float*>(x_hi + NT * blocks);
auto* x_sum   = x_scale + NT * blocks; // codecs with a min: scale times the codes' sum

const auto weight_row = [&](int l, int s) -> int {
    return static_cast<int>(row_base + static_cast<std::int64_t>(l) * a.row_step +
                            (s == 1 ? a.up_offset : 0));
};

// One group's loads per lane, not two in flight: the second slot held the most registers of
// the kernel (Q6_K: 20 per load, two loads per group, gate and up: 80 per slot; 254 per
// thread in all, 16 % occupancy and 75 % of DRAM bandwidth at T = 4 on the RTX 4090 against
// the register MMA's 128, 33 % and 84 %). With one slot the SM holds more warps and they hide
// the load latency (Q6_K 179, Q3_K 142, Q5_K 134, Q4_K 118 registers). A lane sums the same
// blocks in the same order: the bytes do not change. Gate/up us at T = 1 / 2 / 3 / 4
// (moe_bench, H 2048, F 512, E 128, k 8, published layout), two slots against one:
//   RTX 5090:    Q6_K 30.7 / 49.2 / 71.7 / 86.0 against 30.7 / 47.1 / 67.6 / 79.9
//   RTX 4090:    Q6_K 52.2 / 86.0 / 122.9 / 154.6 against 52.2 / 84.0 / 118.8 / 147.5;
//                Q3_K 37.9 / 58.4 / 81.9 / 98.3 against 36.9 / 54.3 / 74.8 / 92.2
//   RTX 5070 Ti: Q6_K 46.8 / 79.6 / 116.7 / 143.4 against 43.0 / 77.8 / 110.6 / 137.2;
//                Q3_K 34.8 / 57.3 / 92.2 / 116.7 against 34.8 / 55.3 / 84.0 / 108.2
//   RTX 3060:    Q5_K 89.1 / 154.6 / 233.5 / 301.1 against 86.0 / 148.5 / 214.0 / 276.5
//   RTX 2080 Ti: Q5_K 83.8 / 115.0 / 172.3 / 210.1 against 67.6 / 103.2 / 143.5 / 176.2
//   GV100:       Q5_0 118.8 / 193.5 / 259.1 / 324.6 against 97.3 / 160.8 / 230.3 / 288.7
// and every other format the same or ahead on each of those and the RTX 4060 Ti and 4070 Ti,
// but IQ3_XXS at T = 3 / 4 (1..2 % behind on the RTX 5070 Ti and GV100, within a timer step).
Raw ring[kSets][kRows][kStride];
const auto fetch = [&](int group) {
#pragma unroll
    for (int s = 0; s < kSets; ++s)
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const int l = local0 + r;
            if (l < a.rows) {
#pragma unroll
                for (int q = 0; q < kStride; ++q) {
                    if constexpr (relocated) {
                        ring[s][r][q] = C::load(w, weight_row(l, s), group * kGroup + q);
                    } else {
                        ring[s][r][q] = C::load(a.w, weight_row(l, s), group * kGroup + q);
                    }
                }
            }
        }
};
if (sl < groups) fetch(sl);

// The job's activation columns (GateUp: the slot's token; Down: the slot's intermediate row);
// slots past the job's count hold zeros.
// kPre (GemmArgs::x_codes): the router's CTAs quantized x already; a slot reads its token's
// row of codes.
const auto* x = static_cast<const __nv_bfloat16*>(a.x);
int src_token[NT];
#pragma unroll
for (int n = 0; n < NT; ++n) src_token[n] = kPre && n < count ? a.packed_token[col0 + n] : 0;
for (int task = tid; !kPre && task < NT * blocks; task += S::kThreads) {
    const int n       = task / blocks;
    const int b       = task - n * blocks;
    unsigned words[8] = {};
    float scale       = 0.0F;
    int qsum          = 0;
    if (n < count) {
        int src = col0 + n;
        if constexpr (kFirst) src = a.packed_token[src];
        float v[32];
        generic::w4a8_load_block(x + static_cast<std::int64_t>(src) * a.ldx + b * 32, v);
        generic::w4a8_quantize_block(v, words, scale, qsum);
    }
    x_lo[task]    = make_uint4(words[0], words[1], words[2], words[3]);
    x_hi[task]    = make_uint4(words[4], words[5], words[6], words[7]);
    x_scale[task] = scale;
    if constexpr (C::kMin) x_sum[task] = scale * static_cast<float>(qsum);
}
if constexpr (!kPre) __syncthreads();

float acc[kSets][kRows][NT];
#pragma unroll
for (int s = 0; s < kSets; ++s)
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll
        for (int n = 0; n < NT; ++n) acc[s][r][n] = 0.0F;

// kPre: block kb of a token's row sits at r8_x_slot(kb, x_ld / 32, lanes, x_group), here with
// shifts (lanes and x_group are powers of two).
const int x_blocks = a.x_ld / 32;
const int lg_lanes = __ffs(lanes) - 1;
const int lg_group = __ffs(a.x_group) - 1;
const int x_groups = x_blocks >> lg_group;
const auto x_slot  = [&](int kb) {
    const int g     = kb >> lg_group;
    const int j     = kb - (g << lg_group);
    const int i     = g >> lg_lanes;
    const int sl    = g - (i << lg_lanes);
    const int width = ((i + 1) << lg_lanes) <= x_groups ? lanes : x_groups - (i << lg_lanes);
    return ((i << lg_group) << lg_lanes) + j * width + sl;
};

// Block kb of every slot against block sp of load q of each row (kb = group*kGroup + q +
// kStride*sp): a group's blocks in ascending order, as generic R8 sums them.
const auto compute_block = [&](const auto& raws, int q, int sp, int kb, int slot) {
    uint4 xl[NT], xh[NT];
    float xs[NT], xm[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        // CTA-uniform: a slot past the job's count is never read below (most jobs hold one
        // token at decode widths), so its activation is not loaded either. With one slot the
        // count is one (a job holds at least one token): no test at all (RTX 5090 decode C1,
        // with the test against without: Qwen3.6-35B Q4_K_M 378.9 / 379.3 tok/s, Gemma 4 26B
        // 350.6 / 351.7; one timer step, C2..C8 the same).
        if (NT > 1 && n >= count) break;
        if constexpr (kPre) {
            const std::int64_t at = static_cast<std::int64_t>(src_token[n]) * x_blocks + slot;
            const auto* c         = reinterpret_cast<const uint4*>(a.x_codes + at * 32);
            xl[n]                 = c[0];
            xh[n]                 = c[1];
            xs[n]                 = a.x_scales[at];
            xm[n]                 = C::kMin ? a.x_sums[at] : 0.0F;
        } else {
            xl[n] = x_lo[n * blocks + kb];
            xh[n] = x_hi[n * blocks + kb];
            xs[n] = x_scale[n * blocks + kb];
            xm[n] = C::kMin ? x_sum[n * blocks + kb] : 0.0F;
        }
    }
#pragma unroll
    for (int s = 0; s < kSets; ++s)
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            if (local0 + r >= a.rows) continue;
            uint4 lo, hi;
            float s0 = 0.0F, s1 = 0.0F;
            if constexpr (kSpan == 1) {
                C::decode(raws[s][r][q], lo, hi, s0, s1);
            } else {
                C::decode(raws[s][r][q], sp, lo, hi, s0, s1);
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (NT > 1 && n >= count) break; // CTA-uniform: an empty slot adds nothing
                if constexpr (kHalves) {
                    const int d0 = generic::dp4a_words(lo, xl[n], int_accumulator_zero());
                    const int d1 = generic::dp4a_words(hi, xh[n], int_accumulator_zero());
                    const float w =
                        fmaf(int_accumulator_to_float(d1), s1, int_accumulator_to_float(d0) * s0);
                    acc[s][r][n] = fmaf(w, xs[n], acc[s][r][n]);
                } else {
                    const int d = generic::dp4a_words(
                        hi, xh[n], generic::dp4a_words(lo, xl[n], int_accumulator_zero()));
                    acc[s][r][n] = fmaf(int_accumulator_to_float(d) * s0, xs[n], acc[s][r][n]);
                    if constexpr (C::kMin) acc[s][r][n] = fmaf(s1, xm[n], acc[s][r][n]);
                }
            }
        }
};
// x_group the kernel's own group (every codec but those whose host group differs): a group's
// blocks sit at one base, width apart.
const bool same_group = a.x_group == kGroup;
int group_slot = 0, group_width = 1;
const auto compute = [&](int group) {
    if (kPre && same_group) {
        const int i = group >> lg_lanes;
        group_width = ((i + 1) << lg_lanes) <= x_groups ? lanes : x_groups - (i << lg_lanes);
        group_slot  = ((i << lg_group) << lg_lanes) + (group - (i << lg_lanes));
    }
#pragma unroll
    for (int j = 0; j < kGroup; ++j) {
        const int kb = group * kGroup + j;
        compute_block(ring, j % kStride, j / kStride, kb,
                      !kPre        ? kb
                      : same_group ? group_slot + j * group_width
                                   : x_slot(kb));
    }
};

// The first group's loads were issued before the activation quantize above.
if (sl < groups) compute(sl);
#pragma unroll 1
for (int g = sl + lanes; g < groups; g += lanes) {
    fetch(g);
    compute(g);
}

// Butterfly within each row group: every lane ends with its group's sum (each step adds a pair
// in either order); the job's empty slots take none.
#pragma unroll
for (int s = 0; s < kSets; ++s)
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            if (NT > 1 && n >= count) break; // CTA-uniform
            for (int m = lanes >> 1; m > 0; m >>= 1)
                acc[s][r][n] += __shfl_xor_sync(0xffffffffU, acc[s][r][n], m);
        }

// The epilogue of moe_gemm_kernel (the R8 codecs carry every scale: no row scale).
#pragma unroll
for (int r = 0; r < kRows; ++r) {
    const int l = local0 + r;
    if (l >= a.rows) continue;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        if (n >= count || sl != ((r * NT + n) & (lanes - 1))) continue;
        const int row0 = weight_row(l, 0);
        float value    = acc[0][r][n] + moe_bias(a, row0);
        if constexpr (St == Stage::GateUp) {
            const int row1 = weight_row(l, 1);
            value          = moe_activation(a, value, acc[kSets - 1][r][n] + moe_bias(a, row1));
        } else if constexpr (St == Stage::Up) {
            value = moe_activation(a, value, value);
        }
        static_cast<__nv_bfloat16*>(a.out_bf16)[static_cast<std::int64_t>(col0 + n) * a.ldo + l] =
            __float2bfloat16_rn(value);
    }
}
if constexpr (St == Stage::Down) {
    if (a.combine_tickets != nullptr) {
        const int r0 = static_cast<int>(blockIdx.x) * S::kRowsPerCta * (32 / lanes);
        fused_combine_tail(a, r0, min(a.rows, r0 + S::kRowsPerCta * (32 / lanes)));
    }
}
