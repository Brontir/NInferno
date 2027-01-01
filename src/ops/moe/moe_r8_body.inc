// The body of moe_r8_kernel (kRelocated false: the banks as stored) and relocated_moe_r8 (true:
// expert planes from GemmArgs::expert_codes), included into both (#1571).
static_assert(St != Stage::Router, "the router runs on the register MMA");
constexpr int kSets    = St == Stage::GateUp ? 2 : 1;
// The gate/up stage's slots read the rows of x the router's CTAs quantized (GemmArgs::x_codes); the
// down stage quantizes its slots' rows of the intermediate itself.
constexpr bool kPre    = St != Stage::Down;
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
const int job = static_cast<int>(blockIdx.y);
constexpr bool kDecodeDown = NT == 1 && St == Stage::Down && !kRelocated && kSpan > 1;
if constexpr (!kDecodeDown) {
    if (job >= *a.job_total) return;
} else {
    // At T=1 the top-k choices are distinct. The grid has exactly
    // top_k jobs, and the slot and job prefixes are identical.
    assert(job < *a.job_total && a.job_begin[job] == job && a.job_count[job] == 1);
}
const int expert = a.job_expert[job];
const int col0   = kDecodeDown ? job : a.job_begin[job];
// At most NT slots: the launch takes the least NT that holds the plan's jobs.
assert(a.job_count[job] <= NT);
const int count = kDecodeDown ? 1 : min(NT, a.job_count[job]);

const int tid    = static_cast<int>(threadIdx.x);
const int lane   = tid & 31;
const int warp   = tid >> 5;
constexpr bool kSerial = requires { S::kSerialGateRows; };
const int blocks       = kSerial ? 2 * 32 : a.w.k / 32;
const int groups = blocks / kGroup;
constexpr bool kR8Pair = requires { C::kR8GatePair; };
const int lanes        = kR8Pair ? 32 : a.r8_lanes;
const int sl     = lane & (lanes - 1); // lane within its row group
const int local0 = static_cast<int>(blockIdx.x) * S::kRowsPerCta * (32 / lanes) +
                   (warp * (32 / lanes) + lane / lanes) * kRows;
// The expert's weight planes: the bank's, or its relocated rows (GemmArgs::expert_codes).
constexpr bool relocated      = kRelocated;
[[maybe_unused]] const auto w = moe_expert_planes<relocated>(a, expert);
const std::int64_t row_base =
    relocated ? std::int64_t{0} : static_cast<std::int64_t>(expert) * a.expert_rows;
// The fragment path unrolls all sums into registers. The XS path
// unrolls only its two near rows and puts the other sums in shared
// memory. Both own full row tiles and a full warp per row.
constexpr bool kRegisterGate = requires { S::kIq2GateNear; };
constexpr bool kSharedGate   = requires { S::kIq2XsSharedNear; };
constexpr bool kFullGate     = kRegisterGate || kSharedGate || kSerial;
static_assert(!(kRegisterGate && kSharedGate));
static_assert(!kFullGate || St == Stage::GateUp);
constexpr int kNear = [] {
    if constexpr (requires { S::kIq2GateNear; }) {
        return S::kIq2GateNear;
    } else if constexpr (requires { S::kIq2XsSharedNear; }) {
        return S::kIq2XsSharedNear;
    } else {
        return moe_r8_near_slots(NT, St);
    }
}();
constexpr int kStaged = [] {
    if constexpr (requires { S::kSerialGateRows; }) return S::kSerialGateRows;
    return kNear;
}();
static_assert(!kSerial || (kR8Pair && NT == 8 && kNear == 4 && kGroup == 1));
constexpr int kAccSlots = kRegisterGate ? NT : kNear;
constexpr int kFar      = NT - kAccSlots;
static_assert(!kSharedGate || (kFar == 6 && !kRelocated && std::is_same_v<C, W4a8Iq2XsLevels>));
static_assert(!kRegisterGate || (kFar == 0 && std::is_same_v<C, W4a8Iq2SFrag>));
const int x_blocks  = kSerial ? blocks : (kPre ? a.x_ld : a.w.k) / 32;
auto* x_lo          = reinterpret_cast<uint4*>(moe_r8_shared);
auto* x_hi          = x_lo + kStaged * x_blocks;
auto* x_scale       = reinterpret_cast<float*>(x_hi + kStaged * x_blocks);
auto* x_sum         = x_scale + kStaged * x_blocks; // codecs with a min: scale times the codes' sum
// Below sm_80 a codebook codec's grid is staged in shared memory once per CTA, after the
// activation, as generic R8 stages it (NINFERNO_R8_STAGED_GRID): from the global table a warp's
// look-ups took a line each of an L1 that answers one line a clock.
// The paired row warps also reuse their small grid across both sets.
constexpr int kGridWords = (kR8Pair || NINFERNO_R8_STAGED_GRID) ? generic::r8_grid_words<C>() : 0;
[[maybe_unused]] auto* grid_words =
    reinterpret_cast<std::uint32_t*>(moe_r8_shared + moe_r8_grid_offset<C>(kStaged, x_blocks * 32));
if constexpr (kGridWords > 0) stage_grid<kGridWords, S::kThreads>(grid_words, C::grid(), tid);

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
using Packets = Raw[kSets][kRows][kStride];
Packets ring;
const auto fetch = [&](int group, Packets& dst) {
#pragma unroll
    for (int s = 0; s < kSets; ++s)
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const int l = local0 + r;
            if (kFullGate || l < a.rows) {
#pragma unroll
                for (int q = 0; q < kStride; ++q) {
                    if constexpr (relocated) {
                        dst[s][r][q] = C::load(w, weight_row(l, s), group * kGroup + q);
                    } else {
                        dst[s][r][q] = C::load(a.w, weight_row(l, s), group * kGroup + q);
                    }
                }
            }
        }
};
if (kSerial || sl < groups) fetch(sl, ring);

// The near slots' activation (GateUp: the slot's token; Down: the slot's intermediate row); slots
// past the job's count hold zeros. kPre: a slot's row of codes is copied here once: every row group
// of the CTA reads it, and through L1, between the weights' lines, most of those reads missed (RTX
// 2080 Ti, Q6_K at four slots: 77 %).
if constexpr (kPre) {
    stage_activation<C::kMin, kStaged, S::kThreads>(a, col0, min(count, kStaged), x_blocks, tid,
                                                    x_lo, x_hi, x_scale, x_sum);
} else if constexpr (kShortDown) {
    stage_short_down<C::kMin>(a, col0, count, x_blocks, tid, x_lo, x_hi, x_scale, x_sum);
} else {
    const auto* x = static_cast<const __nv_bfloat16*>(a.x);
    for (int task = tid; task < NT * x_blocks; task += S::kThreads) {
        const int n       = task / x_blocks;
        const int b       = task - n * x_blocks;
        unsigned words[8] = {};
        float scale       = 0.0F;
        int qsum          = 0;
        if (n < count) {
            float v[32];
            generic::w4a8_load_block(x + static_cast<std::int64_t>(col0 + n) * a.ldx + b * 32, v);
            generic::w4a8_quantize_block(v, words, scale, qsum);
        }
        x_lo[task]    = make_uint4(words[0], words[1], words[2], words[3]);
        x_hi[task]    = make_uint4(words[4], words[5], words[6], words[7]);
        x_scale[task] = scale;
        if constexpr (C::kMin) x_sum[task] = scale * static_cast<float>(qsum);
    }
}
__syncthreads();

float acc[kSets][kRows][kAccSlots];
#pragma unroll
for (int s = 0; s < kSets; ++s)
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll
        for (int n = 0; n < kAccSlots; ++n) acc[s][r][n] = 0.0F;
// An ordinary launch indexes the tail in local memory. The shared variant
// lays it out [slot][set][row][tid] after the last staged grid word.
// Adjacent threads access adjacent words and never share a sum.
[[maybe_unused]] float far_acc[kFar > 0 ? kFar : 1][kSets][kRows];
const auto tail_sum = [&](int n, int s, int r) -> float& {
    if constexpr (kSharedGate) {
        auto* slots = reinterpret_cast<float*>(grid_words + kGridWords);
        return slots[(((n - kNear) * kSets + s) * kRows + r) * S::kThreads + tid];
    } else {
        return far_acc[n - kNear][s][r];
    }
};
if constexpr (kFar > 0) {
#pragma unroll 1
    for (int n = kNear; n < count; ++n)
#pragma unroll
        for (int s = 0; s < kSets; ++s)
#pragma unroll
            for (int r = 0; r < kRows; ++r) tail_sum(n, s, r) = 0.0F;
}

using Ready = decltype(moe_r8_ready<C>(a.w, ring[0][0][0]));
// One row's block: its int8 codes, its scale and its min or second half's scale.
struct Block {
    uint4 lo, hi;
    float s0, s1;
};
const auto decode_block = [&](const Ready& raw, int sp) {
    Block b;
    if constexpr (kGridWords > 0) {
        C::decode(raw, b.lo, b.hi, b.s0, b.s1, generic::SharedGrid{grid_words});
    } else if constexpr (kSpan == 1) {
        C::decode(raw, b.lo, b.hi, b.s0, b.s1);
    } else {
        C::decode(raw, sp, b.lo, b.hi, b.s0, b.s1);
    }
    return b;
};
// One slot's block of the staged activation, and where its two halves' integer sums start.
struct Column {
    uint4 lo, hi;
    float scale, sum;
    int start_lo, start_hi;
};
const auto biased = [&](Column x) {
    constexpr int kBias = moe_r8_bias<C>();
    if constexpr (kBias != 0) {
        const uint4 ones = make_uint4(0x01010101U, 0x01010101U, 0x01010101U, 0x01010101U);
        x.start_lo       = -kBias * generic::dp4a_words(ones, x.lo, 0);
        x.start_hi       = -kBias * generic::dp4a_words(ones, x.hi, 0);
    }
    return x;
};
const auto near_column = [&](int at) {
    return biased({x_lo[at], x_hi[at], x_scale[at], C::kMin ? x_sum[at] : 0.0F, 0, 0});
};
const auto far_column = [&](int n, int slot) {
    const std::int64_t at =
        static_cast<std::int64_t>(a.packed_token[col0 + n]) * x_blocks + slot;
    const auto* codes = reinterpret_cast<const uint4*>(a.x_codes + at * 32);
    return biased({codes[0], codes[1], a.x_scales[at], C::kMin ? a.x_sums[at] : 0.0F, 0, 0});
};
const auto add = [&](float& sum, const Block& b, const Column& x) {
    if constexpr (kHalves) {
        const int d0  = generic::dp4a_words(b.lo, x.lo, int_accumulator_zero() + x.start_lo);
        const int d1  = generic::dp4a_words(b.hi, x.hi, int_accumulator_zero() + x.start_hi);
        const float w = fmaf(int_accumulator_to_float(d1), b.s1, int_accumulator_to_float(d0) * b.s0);
        sum           = fmaf(w, x.scale, sum);
    } else {
        const int start = int_accumulator_zero() + x.start_lo + x.start_hi;
        const int d     = generic::dp4a_words(b.hi, x.hi, generic::dp4a_words(b.lo, x.lo, start));
        sum = fmaf(int_accumulator_to_float(d) * b.s0, x.scale, sum);
        if constexpr (C::kMin) sum = fmaf(b.s1, x.sum, sum);
    }
};
// Block kb of every slot, at `slot` of its row of the staged activation, against block sp of load
// q of each row (kb = group*kGroup + q + kStride*sp): a group's blocks in ascending order, as
// generic R8 sums them. One slot's codes are held beside one row's; several slots take turns
// beside every row's (four slots' codes at once were 40 registers a thread).
const auto compute_block = [&](const Ready (&raws)[kSets][kRows][kStride], int q, int sp,
                               int slot) {
    if constexpr (NT == 1) {
        // A job holds at least one token: no test of the count (RTX 5090 decode C1, with the test
        // against without: Qwen3.6-35B Q4_K_M 378.9 / 379.3 tok/s, Gemma 4 26B 350.6 / 351.7).
        const Column x = near_column(slot);
#pragma unroll
        for (int s = 0; s < kSets; ++s)
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                if (kFullGate || local0 + r < a.rows) {
                    add(acc[s][r][0], decode_block(raws[s][r][q], sp), x);
                }
            }
    } else {
        // The first slot's codes are read beside the rows' decode, not after it: a codebook's grid
        // look-ups and the codes are then one round trip to the shared memory, not two.
        Column x = near_column(slot);
        Block rows[kSets][kRows];
#pragma unroll
        for (int s = 0; s < kSets; ++s)
#pragma unroll
            for (int r = 0; r < kRows; ++r) rows[s][r] = decode_block(raws[s][r][q], sp);
#pragma unroll
        for (int n = 0; n < kAccSlots; ++n) {
            // CTA-uniform: a slot past the job's count adds nothing, and its activation is not
            // read (most jobs hold one token at decode widths).
            if (n >= count) break;
            if (n > 0) {
                if constexpr (kRegisterGate || kSerial) {
                    x = n < kStaged ? near_column(n * x_blocks + slot) : far_column(n, slot);
                } else {
                    x = near_column(n * x_blocks + slot);
                }
            }
#pragma unroll
            for (int s = 0; s < kSets; ++s)
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    if (kFullGate || local0 + r < a.rows) add(acc[s][r][n], rows[s][r], x);
                }
        }
        if constexpr (kFar > 0) {
#pragma unroll 1
            for (int n = kNear; n < count; ++n) {
                x = far_column(n, slot);
#pragma unroll
                for (int s = 0; s < kSets; ++s)
#pragma unroll
                    for (int r = 0; r < kRows; ++r) {
                        if (kFullGate || local0 + r < a.rows) {
                            add(tail_sum(n, s, r), rows[s][r], x);
                        }
                    }
            }
        }
    }
};
// The blocks of a lane's group. kPre: they sit where the router's r8_x_slot put them, in the wave
// of `lanes` groups they are loaded with, each block of a group `step` past the one before.
const auto compute = [&](int group, const Packets& src) {
    int slot = group * kGroup, step = 1;
    if constexpr (kPre && !kSerial) {
        const int wave = group & ~(lanes - 1);
        step           = min(lanes, x_blocks / kGroup - wave);
        slot           = wave * kGroup + sl;
    }
    Ready raws[kSets][kRows][kStride];
#pragma unroll
    for (int s = 0; s < kSets; ++s)
#pragma unroll
        for (int r = 0; r < kRows; ++r)
#pragma unroll
            for (int q = 0; q < kStride; ++q) raws[s][r][q] = moe_r8_ready<C>(a.w, src[s][r][q]);
#pragma unroll
    for (int j = 0; j < kGroup; ++j) {
        compute_block(raws, j % kStride, j / kStride, slot + j * step);
    }
};

if constexpr (kSerial) {
    // At kGroup == 1 a router slot and its weight group coincide.
    // Finish each packet before reusing its lane for the next round.
    compute(sl, ring);
    Packets second;
    fetch(sl + 32, second);
    compute(sl + 32, second);
} else {
    // The first load overlaps activation staging. Keep a single loop body elsewhere.
    // Unrolling the first group of Q3_K at eight slots took 64 KB of code and
    // cost 20 to 25 % on an RTX 2080 Ti waiting for instructions.
#pragma unroll 1
    for (int g = sl; g < groups;) {
        compute(g, ring);
        g += lanes;
        if (g >= groups) break;
        fetch(g, ring);
    }
}

// The dependents (GemmArgs::pdl) start behind the K loop: started at the head, their CTAs sat
// resident, waiting, where this grid's later ones could have run.
if (threadIdx.x == 0) pdl::trigger_dependents();

if constexpr (kR8Pair) {
    static_assert(St == Stage::GateUp && kSets == 2 && kRows == 1);
    // All lanes own the same row. The count is uniform across the CTA.
    if (local0 >= a.rows) return;
    // The rows of its two biases.
    const int gate = static_cast<int>(moe_bias_row<relocated>(a, expert, weight_row(local0, 0)));
    const int up   = static_cast<int>(moe_bias_row<relocated>(a, expert, weight_row(local0, 1)));
    if constexpr (NT > 1) {
        if (count == 1) {
            C::template fold<0, 1>(a, lane, local0, gate, up, col0, count, acc, far_acc);
            return;
        }
    }
    C::template fold<0, kNear>(a, lane, local0, gate, up, col0, count, acc, far_acc);
    if constexpr (kFar > 0) {
        if (count > kNear)
            C::template fold<kNear, kFar>(a, lane, local0, gate, up, col0, count, acc, far_acc);
    }
    return;
}

// Slot n's outputs from its lanes' sums: a butterfly within each row group, which leaves every lane
// its group's sum (each step adds a pair in either order), then the epilogue of moe_gemm_kernel (the
// R8 codecs carry every scale: no row scale).
const auto finish = [&](int n, float (&sum)[kSets][kRows]) {
#pragma unroll
    for (int s = 0; s < kSets; ++s)
#pragma unroll
        for (int r = 0; r < kRows; ++r)
            for (int m = (kFullGate ? 32 : lanes) >> 1; m > 0; m >>= 1)
                sum[s][r] += __shfl_xor_sync(0xffffffffU, sum[s][r], m);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const int l = local0 + r;
        if ((!kFullGate && l >= a.rows) || sl != ((r * NT + n) & (lanes - 1))) continue;
        const int row0 = weight_row(l, 0);
        float value    = sum[0][r] + moe_bias(a, moe_bias_row<relocated>(a, expert, row0));
        if constexpr (St == Stage::GateUp) {
            const int row1 = weight_row(l, 1);
            value          = moe_activation(a, value,
                                            sum[kSets - 1][r] +
                                                moe_bias(a, moe_bias_row<relocated>(a, expert, row1)));
        } else if constexpr (St == Stage::Up) {
            value = moe_up_activation(a, value);
        } else if constexpr (St == Stage::Half) {
            __nv_bfloat16* const cell = static_cast<__nv_bfloat16*>(a.out_bf16) +
                                        static_cast<std::int64_t>(col0 + n) * a.ldo + l;
            *cell = moe_half(a, value, cell);
            continue;
        }
        static_cast<__nv_bfloat16*>(a.out_bf16)[static_cast<std::int64_t>(col0 + n) * a.ldo + l] =
            __float2bfloat16_rn(value);
    }
};
#pragma unroll
for (int n = 0; n < kAccSlots; ++n) {
    if (NT > 1 && n >= count) break; // CTA-uniform
    float sum[kSets][kRows];
#pragma unroll
    for (int s = 0; s < kSets; ++s)
#pragma unroll
        for (int r = 0; r < kRows; ++r) sum[s][r] = acc[s][r][n];
    finish(n, sum);
}
if constexpr (kFar > 0) {
#pragma unroll 1
    for (int n = kNear; n < count; ++n) {
        if constexpr (kSharedGate) {
            float sum[kSets][kRows];
#pragma unroll
            for (int s = 0; s < kSets; ++s)
#pragma unroll
                for (int r = 0; r < kRows; ++r) sum[s][r] = tail_sum(n, s, r);
            finish(n, sum);
        } else {
            finish(n, far_acc[n - kNear]);
        }
    }
}
if constexpr (St == Stage::Down) {
    if (a.combine_tickets != nullptr) {
        const int r0 = static_cast<int>(blockIdx.x) * S::kRowsPerCta * (32 / lanes);
        fused_combine_tail(a, r0, min(a.rows, r0 + S::kRowsPerCta * (32 / lanes)));
    }
}
