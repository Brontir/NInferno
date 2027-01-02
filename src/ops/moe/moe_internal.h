#pragma once

// Private pieces of the generic MoE Op (include/ninferno/ops/moe.h): the kernel arguments, the
// compiled schedule list, the routing workspace and the launch entry points.
//
// A layer runs as six stream-ordered launches, none of which asks the host anything:
//   1. router   : logits[t, e] = router . x_t + bias             (grouped-GEMM kernel, Router)
//   2. select   : top-k experts and route weights per token      (one warp per token)
//   3. plan     : expert-major slot order and the job list        (one CTA; a call of at most
//                 kPlanWarps tokens selects in the same CTA, one launch for 2 and 3)
//   4. gate_up  : mid[slot] = act(gate . x, up . x)               (grouped-GEMM kernel, GateUp)
//   5. down     : y[slot] = down . mid[slot] + bias               (grouped-GEMM kernel, Down)
//   6. combine  : out[t] (+)= sum_k w_k y[slot(t, k)] (+ shared)  (one CTA per token)
// The grouped-GEMM kernel is the generic projection path's register-MMA body (the same weight
// decoders, so every format that path computes is an expert format here) with MoE addressing: a
// job is (expert, run of up to kJobColumns slots); its rows come from the expert's span of the
// stacked plane and its columns are gathered through the slot -> token map.

#include "core/arena.h"
#include "core/device_class.h"
#include "core/measured_disposition.h"
#include "core/tensor.h"
#include "ninferno/ops/moe.h"
#include "ops/generic/generic_gemm.h"

#include "core/cuda_stream.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::ops::detail::moe {

// Up: a non-gated (Relu2) expert's first projection, one set of rows whose one sum the activation
// takes; GateUp reads a gate and an up row per output. Half: one of the two rows of a gated expert
// whose gate and up are banks of two formats (MoeWeights::up): the gate's launch writes its part of
// the activation, the up's (kUpHalf) multiplies its own into it (moe_half).
enum class Stage : std::uint8_t { Router, GateUp, Down, Up, Half };

// Added to GemmArgs::activation in the Half stage over the up bank.
inline constexpr int kUpHalf = 16;

// Columns of one job: the slots of one expert, cut into runs of at most this many. A call picks
// its job width (the columns one gate/up CTA covers) up to this.
inline constexpr int kJobColumns = 64;
inline constexpr int kMaxExperts = 1024;
inline constexpr int kMaxTopK    = 32;
// Warps of the single-CTA plan kernel; its shared memory holds kPlanWarps x E counters.
inline constexpr int kPlanWarps = 16;

// Most jobs `assignments` slots can make over E experts: every expert's last run may be partial,
// and a job holds at least one slot.
[[nodiscard]] constexpr std::int32_t max_jobs(std::int32_t assignments, std::int32_t experts,
                                              std::int32_t width) {
    return assignments <= experts ? assignments : (assignments + width - 1) / width + experts;
}

// Arguments of the routing kernels (moe_route.cu).
struct SelectArgs {
    const float* logits         = nullptr; // [T, E]
    const float* selection_bias = nullptr;
    const float* expert_scale   = nullptr;
    int experts                 = 0;
    int top_k                   = 0;
    int tokens                  = 0;
    int sigmoid                 = 0;
    int renormalize             = 1;
    float routed_scale          = 1.0F;
    int* ids                    = nullptr; // [T, k]
    float* weights              = nullptr; // [T, k]
};

struct PlanArgs {
    const int* ids    = nullptr; // [A]
    int assignments   = 0;
    int top_k         = 0;
    int experts       = 0;
    int job_columns   = kJobColumns;
    int* packed_token = nullptr; // [A] slot -> token
    int* slot_of      = nullptr; // [A] assignment -> slot
    int* job_expert   = nullptr; // [max_jobs]
    int* job_begin    = nullptr;
    int* job_count    = nullptr;
    int* job_total    = nullptr; // [1]
    // The call's fused-combine tickets (GemmArgs::combine_tickets), which the plan sets to zero
    // before the down stage counts on them (#882): zero_count ints, none when the call keeps the
    // separate combine.
    int* zero_tickets = nullptr;
    int zero_count    = 0;
};

// The SIMT router (moe_router_simt.cu): the widest call, warps per CTA, and its dynamic shared
// memory: x staged as BF16 (read from global memory when it does not fit). A verify of up to eight
// tokens routes as decode does (with the register-MMA router from T = 5 it did not: other logits,
// other weights), and where both expert stages keep one kernel its tokens' bytes are a decode
// call's.
inline constexpr int kRouterSimtMaxTokens = 8;

// As many warps as tokens at least: a warp of the CTA that routes selects a token's experts.
[[nodiscard]] constexpr int router_simt_warps(int tokens) { return tokens <= 4 ? 4 : 8; }

// The layers a short call routes by counting (moe_route_short.cuh): up to kRouterSimtMaxTokens
// tokens on a CTA of the router's grid, up to kPlanWarps in a launch of their own.
inline constexpr int kShortRouteExperts = 256;
inline constexpr int kShortRouteTopK    = 8;

[[nodiscard]] constexpr bool short_route(int experts, int top_k) {
    return experts <= kShortRouteExperts && top_k <= kShortRouteTopK;
}

[[nodiscard]] constexpr std::size_t router_simt_smem_bytes(int tokens, int k) {
    return static_cast<std::size_t>(tokens) * static_cast<std::size_t>(k) * 2;
}

struct CombineArgs {
    const void* y           = nullptr; // BF16 [A, H] in slot order
    const int* slot_of      = nullptr; // [A]
    const float* weights    = nullptr; // [T, k]
    const void* shared      = nullptr; // optional BF16 [T, H] shared-expert output
    const void* shared_gate = nullptr; // optional BF16 [T] gate logit (sigmoid applied here)
    void* out               = nullptr; // BF16 [T, H]
    int hidden              = 0;
    int top_k               = 0;
    int tokens              = 0;
    int add_residual        = 0;
    int pdl                 = 0; // host only, as GemmArgs::pdl
};

struct GemmArgs {
    generic::GemmArgs w; // the weight planes and K; its token/row/output fields are unused
    const void* x = nullptr;
    int ldx       = 0;
    // Volta's HMMA expert stages (moe_volta_hmma.cu): x as f16 in the staged order, row stride ldxh.
    const void* xh = nullptr;
    int ldxh       = 0;
    int tokens    = 0; // Router: the call's T
    // Grouped stages: the job list the plan kernel wrote.
    const int* job_expert   = nullptr;
    const int* job_begin    = nullptr;
    const int* job_count    = nullptr;
    const int* job_total    = nullptr;
    const int* packed_token = nullptr; // GateUp: slot -> token; Down: none (the slot is the column)
    int sub_tiles           = 1;       // job width / columns of one CTA
    int r8_lanes            = 32;      // an R8 warp's lanes per row: 8, 16 or 32 (moe_r8.cuh)
    // An R8 gate/up stage's activation, quantized once per token by the router's CTAs (codes
    // [T, x_ld], scales and sums [T, x_ld / 32], quantize_x_task's layout: a row's blocks at
    // r8_x_slot(block, x_ld / 32, r8_lanes, x_group)).
    const std::int8_t* x_codes = nullptr;
    const float* x_scales      = nullptr;
    const float* x_sums        = nullptr;
    int x_ld                   = 0;
    int x_group                = 1;
    // Router: its CTAs also quantize xq (T rows at stride xq_ldx, xq_k values) into xq_codes,
    // xq_scales and xq_sums at stride xq_ld, the tasks spread over the grid: the R8 gate/up's
    // x_codes, without a launch of their own.
    const void* xq        = nullptr;
    int xq_ldx            = 0;
    int xq_k              = 0;
    int xq_ld             = 0;
    std::int8_t* xq_codes = nullptr;
    float* xq_scales      = nullptr;
    float* xq_sums        = nullptr;
    int xq_lanes          = 1; // the R8 gate/up's r8_lanes and x_group: the blocks' order
    int xq_group          = 1;
    // Rows: output row l of expert e reads weight row e * expert_rows + l * row_step (+ up_offset
    // for GateUp's up row).
    int rows        = 0;
    int expert_rows = 0;
    int row_step    = 1;
    int up_offset   = 0;
    // Epilogue.
    const void* bias = nullptr; // indexed like the weight row (Router: by expert)
    int bias_bf16    = 0;
    int activation   = 0; // MoeActivation
    float alpha      = 1.0F;
    float limit      = 0.0F;
    float* out_f32   = nullptr; // Router: [T, E]
    void* out_bf16   = nullptr; // GateUp / Down: [slot, ldo]
    int ldo          = 0;
    // Down (R8): the combine in the down stage (moe_r8.cuh). The last CTA of each run of output
    // rows to finish, counted on combine_tickets[blockIdx.x], adds the run's rows of every token's
    // experts into combine.out as combine_kernel does (combine.shared unset: no shared expert),
    // and the separate combine launch is skipped. nullptr: the down stage stores y only. The
    // tickets are the call's own (its workspace, zeroed by its plan), never shared with another
    // call in flight.
    int* combine_tickets = nullptr;
    CombineArgs combine;
    // Host only: launch as a programmatic dependent of the stream's previous kernel (core/pdl.cuh).
    // Every grouped kernel waits for its producer before its first global load.
    int pdl = 0;
    // Relocated experts (optional, device array of 3E pointers, plane-major): expert e's rows live
    // at expert_codes[e] (code plane), expert_codes[E + e] (high plane) and expert_codes[2E + e]
    // (scale plane) instead of the bank, each plane's row l at local row l * row_step (+ up_offset)
    // of its base, with the bank's row bytes per plane; the entries of a plane the bank lacks are
    // not read. table_experts is E. An NVFP4 bank's divisors and the experts' biases stay the
    // bank's (moe_expert_planes, moe_bias_row). Null: every expert in the bank. Last in the struct,
    // so the fields above keep master's parameter offsets and the plain kernels master's code
    // (#1571).
    const std::uint8_t* const* expert_codes = nullptr;
    int table_experts                       = 0;
    // Relu2's soft cap (MoeConfig::relu2_clamp; the Up stage only, moe_up_activation). After the
    // relocation fields for the same reason: on sm_120a a field above moved the down stage's
    // code (#1608).
    float relu2_clamp = 0.0F;
    // Host only: the slots of a W4A8 CTA, which are its job's (moe_w4a8_tile); what the board's
    // memory has for an SM (moe_w4a8_ctas): the clocks in which its share brings a weight of the
    // bank, for every sum a block closes, and the DRAM's banks; and the CTAs an SM is to hold where
    // a sweep asks for them (set_w4a8_ctas).
    int w4a8_columns      = kJobColumns;
    float w4a8_sum_clocks = 0.0F;
    float w4a8_banks      = 0.0F;
    int w4a8_ctas         = -1;
};

// The compiled schedule list: (warps_m, warps_k, m_tiles, n_tiles) of the register MMA.
#define NINFERNO_MOE_SCHEDULES(X)                                                                  \
    X(0, 1, 8, 1, 1)                                                                               \
    X(1, 1, 4, 1, 1)                                                                               \
    X(2, 2, 2, 1, 1)                                                                               \
    X(3, 4, 1, 1, 1)                                                                               \
    X(4, 4, 1, 1, 4)                                                                               \
    X(5, 4, 1, 1, 8)                                                                               \
    X(6, 4, 1, 2, 8)                                                                               \
    X(7, 1, 8, 1, 4)                                                                               \
    X(8, 1, 4, 1, 4)

struct ScheduleInfo {
    int warps_m, warps_k, m_tiles, n_tiles;
    [[nodiscard]] int rows_per_cta() const { return warps_m * m_tiles * 16; }
    [[nodiscard]] int tokens_per_cta() const { return n_tiles * 8; }
};

[[nodiscard]] int schedule_count();
[[nodiscard]] ScheduleInfo schedule_info(int index);

// The grouped R8 kernel's schedules (moe_r8.cuh): (warps, rows per warp) of generic::R8Schedule.
// Four warps of a row each. Two warps, eight, or two rows a warp were compiled beside it, and no
// format ran 3 % faster on one of them on two boards (RTX 3090, 4060 Ti, 4070 Ti SUPER, 5070 Ti and
// 5090, seven formats at T = 1..8; DECISIONS 136).
#define NINFERNO_MOE_R8_SCHEDULES(X) X(0, 4, 1)

struct R8ScheduleInfo {
    int warps, rows;
    [[nodiscard]] int rows_per_cta() const { return warps * rows; }
};

[[nodiscard]] int r8_schedule_count();
[[nodiscard]] R8ScheduleInfo r8_schedule_info(int index);

// The grouped R8 route: the experts of every format its kernel reads (r8_expert_format) under an
// A8 expert policy, on every board: one R8 CTA covers a whole job, at most kR8JobColumns slots,
// whose quantized activation must fit its shared memory (r8_admits). The widest call of the route:
// what bounds its share of a workspace and a route table's bands, not a choice (that goes by an
// expert's slots: gate_up_r8_rule, narrow_mean_slots).
inline constexpr std::int32_t kR8Tokens = 256;
// Up to how many slots an expert, on average over the layer's experts (T x top_k / E), a call wider
// than the SIMT router's runs a heuristic plan's gate/up on R8 (gate_up_r8_rule). A register-MMA
// tile multiplies eight columns for one decode of the weights; R8 decodes them cheaper and pays
// every slot's dot products, so its lead shrinks slot by slot, and it ends the sooner the less the
// register MMA's decode costs: first at Q4_0 (a nibble under one scale), last at the formats of a
// min beside a second plane of codes or of scales (Q4_K, Q5_K, Q5_1: kR8MeanSlotsDear). Measured at
// T = 10..62 with E 32 to 256 on four boards (DECISIONS 136, tools/fits/moe/expert_slots.py).
inline constexpr double kR8MeanSlots      = 2.5;
inline constexpr double kR8MeanSlotsCheap = 1.25;
inline constexpr double kR8MeanSlotsDear  = 4;
// The slots of a job of a plan with an R8 stage, and of the widest R8 kernel: an expert that more
// tokens of a call chose takes two jobs, each of which reads its weights. The kernel of eight holds
// what the kernel of four does (kR8NearSlots, moe_r8_body.inc): with eight slots' sums and
// activation in registers and shared memory it held 176 registers a thread for a Q4_K gate/up
// (sm_86) against 118, two CTAs an SM instead of four, and lost up to 36 % of the stage to jobs of
// four slots at T = 5..8, where most experts hold one or two of a call's tokens (DECISIONS 136).
inline constexpr int kR8JobColumns = 8;
inline constexpr int kR8NearSlots  = 4;
// The formats the R8 kernel reads: the codebook ones (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S),
// the K-quants (Q3_K, Q4_K, Q5_K, Q6_K), the 32-value ggml blocks (Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL,
// IQ4_XS), MXFP4, the groupwise integers and, in a build without the native NVFP4 kernels, NVFP4.
[[nodiscard]] bool r8_expert_format(QType format);
[[nodiscard]] bool r8_expert_supports(const Weight& w);
// Why one bank of experts (weights.gate_up or weights.down) takes a stage's route or not (#311):
// per bank and stage, so a layer whose banks differ says which bank keeps it on the register MMA.
// The first check that fails names it, in the order the functions test them.
enum class BankRefusal {
    None,        // admitted
    Policy,      // the expert policy allows no int8 activations (exact, A16)
    Format,      // no kernel of the stage reads the format
    NativeBuild, // the build runs the format on its native kernels instead (NVFP4 on sm_120a)
    FragCodec,   // fragment order (ggml_frag_v1) without a fragment-order codec for the format
    KOrder,      // a permuted K the stage does not read
    KGroup,      // K not in whole groups of the stage's loads (R8) or 32-value blocks (W4A8; also
                 // a W4A8 gate/up's x width)
    Alignment,   // the bank does not start on a 16-byte boundary
    Nvfp4A4,     // NVFP4 under an A4 policy where the build has the W4A4 kernels
};
[[nodiscard]] const char* bank_refusal_name(BankRefusal why);
// R8 (T <= kR8Tokens): r8_expert_supports is r8_bank_refusal == None; r8_admits adds the width
// and the quantized activation's shared memory.
[[nodiscard]] BankRefusal r8_bank_refusal(const Weight& w);
// The grouped W4A8 prefill: each stage whose own bank is admitted (MoePlan::w4a8_gate_up,
// w4a8_down). `bank` is `weights.gate_up` or `weights.down` (the gate/up is also refused, KGroup,
// where its x, the router's width, is padded and not whole 32-value blocks).
[[nodiscard]] BankRefusal w4a8_bank_refusal(const MoeWeights& weights, const Weight& bank);
// Lanes per row of an R8 warp on this bank (GemmArgs::r8_lanes); an R8 CTA covers
// rows_per_cta() * 32 / r8_lanes rows.
[[nodiscard]] int r8_lanes(const Weight& w);
[[nodiscard]] int r8_x_group(const Weight& w);

// The route of one call: a compiled schedule per stage and the job width (the columns one job
// covers, at most kJobColumns; plan_job_columns). A grouped stage with an R8 schedule (gate_up_r8 /
// down_r8 >= 0) runs the R8 kernel instead of its register-MMA schedule, one CTA a whole job: the
// plan's jobs hold at most kR8JobColumns slots. A register-MMA CTA covers its schedule's columns of
// a job, or a whole narrower job. a16: a route-table band measured on A16 ("|a16" in its name),
// which takes no R8 gate/up on top.
struct MoePlan {
    int router_schedule  = 0;
    int gate_up_schedule = 0;
    int down_schedule    = 0;
    int job_columns      = 8;
    int gate_up_r8       = -1;
    int down_r8          = -1;
    bool a16             = false;
    // A grouped stage on the int8 tier (moe_w4a8.cuh) instead of its register-MMA schedule: a
    // wide prefill call under an A8 expert policy, each stage where its own bank admits it
    // (w4a8_bank_refusal); job_columns is then the slots of the tier's tile (moe_w4a8_tile). A
    // stage on the tier writes or reads the BF16 intermediate as the register MMA does (down
    // quantizes it itself), so the two stages take the tier apart (#311): a codebook bank in
    // fragment order, which the tier does not read, keeps its register MMA beside the other's tier.
    bool w4a8_gate_up = false;
    bool w4a8_down    = false;
    // Both grouped stages on Volta's tensor cores (moe_volta_hmma.cu) instead of the emulated
    // int8 tier and register MMA: a call of T >= 17 without mma.sync, every bank's format
    // admitted (volta_hmma_admitted); job_columns a multiple of kVoltaHmmaSlots.
    bool volta_hmma = false;
    // A grouped stage of a prompt's call on the FP16 tile (moe_wide.cu) instead of its register-MMA
    // schedule: by the bank alone (fp16_bank), so that a token's bytes are the same at every width.
    bool fp16_gate_up = false;
    bool fp16_down    = false;
    [[nodiscard]] bool w4a8() const noexcept { return w4a8_gate_up || w4a8_down; }
};
// `plan` with each grouped stage on the W4A8 tier where `on` and its own bank is admitted, neither
// where an NVFP4 bank is refused for the A4 policy (Nvfp4A4: the layer stays A16).
[[nodiscard]] MoePlan with_w4a8(MoePlan plan, const MoeWeights& weights, bool on);
// Whether every W4A8 stage `plan` asks for is one with_w4a8 would put there (the A4 veto included).
[[nodiscard]] bool w4a8_stages_admitted(const MoePlan& plan, const MoeWeights& weights);
// Whether the W4A8 tier has this layer on its tile of `columns` slots (moe_w4a8_tile): the
// block-scaled MMA and relocated experts have the one of 64 alone.
[[nodiscard]] bool w4a8_tile_admitted(const MoeWeights& weights, int columns);

// The route moe takes for T tokens under the given profile, and moe on an explicit route (the
// tuner, benches and tests); the explicit route's workspace need.
[[nodiscard]] MoePlan select_plan(const MoeWeights& weights, const MoeConfig& config,
                                  std::int32_t tokens, bool prefill);
void moe_with_plan(const Tensor& x, const MoeWeights& weights, const MoeConfig& config,
                   MoeEpilogue epilogue, Tensor& out, WorkspaceArena& workspace,
                   cudaStream_t stream, const MoePlan& plan, const Tensor* router_input = nullptr);
[[nodiscard]] std::size_t plan_workspace_bytes(const MoeWeights& weights, const MoeConfig& config,
                                               std::int32_t tokens, const MoePlan& plan);
// Whether every stage's schedule is compiled for its weight's format (a 2 x 8 register-MMA tile is
// not, for the formats that read 32-value blocks); moe_with_plan refuses a plan that is not.
[[nodiscard]] bool plan_compiled(const MoeWeights& weights, const MoePlan& plan);
// Whether a grouped stage over `bank` (weights.gate_up or weights.down: the bank itself, which
// tells the two apart) may take the R8 kernel at T tokens: an A8 expert policy, a format it reads
// (r8_expert_format) in 16-byte aligned planes, T <= kR8Tokens and a K whose activation of
// kR8JobColumns slots fits a CTA's shared memory at every T (a token's route does not depend on
// it); moe_with_plan refuses an R8 stage that is not.
[[nodiscard]] bool r8_admits(const MoeWeights& weights, const Weight& bank, std::int32_t tokens);
// Whether the bank's format keeps a per-block minimum, so that R8's and W4A8's int8 activation
// carries each block's sum too (40 bytes a 32-value block instead of 36): r8_admits' shared-memory
// bound and the stage price (moe_cost.h) read this one definition.
[[nodiscard]] bool moe_format_has_min(QType qtype);
// Whether a heuristic plan's gate/up takes R8 at T, where the layer admits it: at every width the
// SIMT router takes (a verify token's bytes are then a decode call's), past it while an expert has
// few slots (kR8MeanSlots); on a build without tensor mma.sync (Volta's), against the emulated
// register MMA, at every width.
[[nodiscard]] bool gate_up_r8_rule(const MoeWeights& weights, const MoeConfig& config,
                                   std::int32_t tokens);
// Whether a heuristic plan's down stage takes R8 at T: on a build without tensor mma.sync
// (Volta's register MMA runs on FP32 FMAs) wherever the layer admits it; never elsewhere.
[[nodiscard]] bool down_r8_rule(const MoeWeights& weights, std::int32_t tokens);

// Whether every stage of the plan sums each dot product in one order whatever T is.
[[nodiscard]] bool plan_is_token_invariant(const MoePlan& plan);

// The streaming register-MMA schedule of a stage of K values, and the one schedule every
// prefill-profile stage takes (moe_plan.cpp).
[[nodiscard]] int streaming_schedule(std::int32_t k);
inline constexpr int kPrefillSchedule = 5; // 4 x 1 warps, 64 rows x 64 columns
// The down stage's outside the prefill and invariant profiles, by the steps of the K loop over one
// row (K / generic::rmma_step_values): the fewest warps on a row that leave each at most
// kDownWarpSteps of them, so 4 x 1, 2 x 2, 1 x 4 or 1 x 8 warps of 16 rows. A step is a round trip
// to the memory and the instructions of its decode; where those are many, moe.cpp counts it twice
// (long_step_without_bf16). Over 41 formats and K on eight boards a call of up to eight tokens
// loses 0.7 % on average to the best split by this limit, 1.0 % at eight steps, 2.1 % at twelve and
// 3.3 % by K alone (DECISIONS 136, tools/fits/moe/down_steps.py). Volta, whose register MMA is
// emulated, splits by K.
inline constexpr std::int64_t kDownWarpSteps = 6;
[[nodiscard]] int down_streaming_schedule(std::int64_t steps);

// The job width of a plan of register-MMA and R8 stages: kR8JobColumns where a grouped stage runs
// R8, else the wider register-MMA schedule's columns, at least eight. (The W4A8 tier's and Volta's
// HMMA plans keep the prefill width.)
[[nodiscard]] int plan_job_columns(const MoePlan& plan);

// The plan with R8 schedules gate_up_r8 / down_r8 (-1: the stage's register MMA) and its job width.
[[nodiscard]] MoePlan with_r8(MoePlan p, int gate_up_r8, int down_r8);

// The names of a register-MMA and of an R8 schedule, as a route table and a plan's name spell them.
[[nodiscard]] std::string schedule_name(int index);
[[nodiscard]] std::string r8_schedule_name(int index);

// A plan's stable name in the route table: "<gate/up schedule>|<down schedule>", each schedule
// named as the generic path names its register-MMA routes ("rmma.m1.n1.w1x8") or its R8 routes
// ("r8.w4r1"), and "|a16" after a plan of register-MMA stages marked A16. The router keeps its own
// heuristic schedule and the job width is the wider of the two grouped schedules.
[[nodiscard]] std::string plan_name(const MoePlan& plan);

// What each grouped stage of a plan runs, and why the others do not (#311): the stage routes a
// plan describes, without changing any. kernel: R8 (int8 activations, one CTA a job), W4a8 (the
// int8 tier, stage by stage: MoePlan::w4a8_gate_up, w4a8_down) or RegisterMma (BF16 activations);
// schedule: the R8 or register-MMA schedule (-1 under W4A8; "w4a8.mx8": two plain MXFP4 banks on
// an sm_120a build, the block-scaled MMA with MXFP8 activations); r8 and w4a8: the bank's refusal of
// each (None where the bank is admitted, whether or not the plan took it).
enum class MoeStageKernel { R8, W4a8, RegisterMma, VoltaHmma, Fp16 };
struct MoeStageRoute {
    MoeStageKernel kernel = MoeStageKernel::RegisterMma;
    int schedule          = -1;
    std::string name; // "r8.w..", "rmma.m..", "w4a8", "w4a8.mx8", "fp16", "volta.hmma"
    BankRefusal r8   = BankRefusal::None;
    BankRefusal w4a8 = BankRefusal::None;
};
struct MoeStageRoutes {
    MoeStageRoute gate_up;
    MoeStageRoute down;
};
[[nodiscard]] MoeStageRoutes stage_routes(const MoeWeights& weights, const MoePlan& plan);
[[nodiscard]] std::optional<MoePlan> parse_plan(std::string_view name, std::int32_t hidden);

// The per-GPU-class route table's MoE entries (routes/<class>.json, "moe"): per exact layer
// (expert format, E, top-k, H, F) a plan per token band and one prefill plan, which the loader
// refuses unless it is token-invariant (src/ops/route_table.cpp). A band naming an R8 stage is
// refused unless the stage's format has the kernel (r8_expert_format) and the band ends at
// T <= kR8Tokens. A band of register-MMA stages takes an R8 gate/up on top where the layer admits
// it (r8_admits); a band tuned to stay A16 there says so with "|a16". The key names both expert
// banks' formats: a GGUF mixture keeps gate/up and down in different blocks (Nemotron's q5_1
// gate/up over q5_0 down), and the entry says "down_format" then.
struct MoeRouteKey {
    QType qtype = QType::BF16, down_qtype = QType::BF16;
    std::int32_t experts = 0, top_k = 0, hidden = 0, inter = 0;
};
struct MoeRouteBand {
    std::int32_t t_min = 1, t_max = 1;
    MoePlan plan;
};
struct MoeRouteEntry {
    MoeRouteKey key;
    std::vector<MoeRouteBand> bands;
    std::optional<MoePlan> prefill;
    // Provenance of the entry: the table class that lent it to the table it sits in (empty: the
    // table's own) and that table's distance (table_distance) when it was lent.
    std::string lender;
    double lender_distance = 0;
};

// Where the route-table entry of a layer key comes from (table_origin): the active table's class
// and its distance from this device, own (keyed by a class of the device's chain), and, for an
// entry lent by another table (fill_from), that table's class and distance.
struct MoeTableOrigin {
    std::string table_class;
    double table_distance = 0;
    bool own              = false;
    std::string lender;
    double lender_distance = 0;
};
// The load-time tuner (moe_tune.cpp): decode widths it covers, its plan for the layer at T
// (nullopt: not tuned, or the default stays), and select_plan without it (the route table, else
// the heuristics). table_covers: a route-table band serves the layer at T (the tuner leaves it).
inline constexpr std::int32_t kTuneMaxTokens = 16;
[[nodiscard]] std::optional<MoePlan> tuned_plan(const MoeWeights& w, const MoeConfig& c,
                                                std::int32_t tokens);
[[nodiscard]] MoePlan untuned_plan(const MoeWeights& weights, const MoeConfig& config,
                                   std::int32_t tokens, bool prefill);

// Which authority of select_plan's cascade answered (#616): the plan's reason, for the plan
// goldens (tests/ops/test_moe_plan_golden.cpp) and the manifest.
enum class MoeAuthority {
    Invariant,       // the invariant profile's fixed streaming K split
    Tuner,           // the load-time tuner's plan
    TableAsMeasured, // a route-table band, as measured
    TableW4a8,       // a route-table band, the grouped W4A8 on top of its schedules
    TableR8,         // a route-table band of register-MMA stages, an R8 gate/up on top
    TableR8Refused,  // a route-table band whose R8 stages this layer does not admit
    VoltaHmma,       // T >= 17 on a build without mma.sync
    PrefillFp16,     // a prefill call with a stage on the FP16 tile (moe.cpp fp16_bank)
    PrefillW4a8,     // a prefill call of T >= 17 on the grouped W4A8
    PrefillSchedule, // a prefill call of T >= 17 on the register MMA (moe.cpp rmma_columns)
    SpeedW4a8,       // a wide call outside the prefill profile on the grouped W4A8
    SpeedSchedule,   // the same, the grouped W4A8 refused: plan_for's wide one
    DecodeR8,        // a decode or verify call, an R8 gate/up
    DecodeStreaming, // a decode or verify call, the streaming register-MMA schedule
};
[[nodiscard]] const char* authority_name(MoeAuthority authority);

// What an answer rests on, in the kinds and names of generic::Evidence (route_authorities.h,
// #614): Pin (a maintainer's choice), Measured (timed on this board), Ranker (the cost model, or a
// rule: a derivation from facts or a literal), Carried (a measurement of a board within
// kCarryDistance), Transferred (a farther board's), Borrowed (an entry lent by another table).
// Local to moe until #614 lands; then this becomes that type.
struct Evidence {
    enum class Kind : std::uint8_t {
        Pin,
        Measured,
        Ranker,
        Carried,
        Transferred,
        Borrowed,
        Predicted
    };
    enum class Ranker : std::uint8_t { None, Cost, Rule };
    Kind kind     = Kind::Ranker;
    Ranker ranker = Ranker::Rule; // Kind::Ranker: which ranker; None otherwise
    std::string_view source;      // the authority's name (authority_order())
    std::string donor;            // the board or table class a Carried answer was measured on
    double distance = 0;          // board_distance to the donor (0: this board)
};

[[nodiscard]] const char* evidence_kind_name(Evidence::Kind kind);

struct MoePlanQuery {
    MoePlan plan;
    MoeAuthority authority = MoeAuthority::DecodeStreaming;
    Evidence evidence;
};

// The authorities select_plan asks, in the order it asks them; the first to answer decides.
[[nodiscard]] std::vector<std::string_view> authority_order();

// select_plan with its reason; pure (no kernel runs, no device memory read).
[[nodiscard]] MoePlanQuery moe_plan_query(const MoeWeights& weights, const MoeConfig& config,
                                          std::int32_t tokens, bool prefill);
// Whether a call of `tokens` takes Volta's grouped HMMA stages (MoePlan::volta_hmma): the band edge
// (kMoeVoltaHmmaMinTokens), the build's features, both banks and the geometry. The one predicate
// select_plan and the stage price ask. Validates the layer (throws as the Op does).
[[nodiscard]] bool moe_volta_hmma_admitted(const MoeWeights& weights, const MoeConfig& config,
                                           std::int32_t tokens);
// Whether an R8 down stage of schedule `down_r8` combines in its epilogue (no shared expert, the
// row grid within the ticket array): the production predicate; otherwise the separate combine runs.
// Validates the layer (throws as the Op does).
[[nodiscard]] bool moe_r8_down_fuses_combine(const MoeWeights& weights, const MoeConfig& config,
                                             int down_r8);
// The kernel that computes a call's router logits: the production rule run takes (moe.cpp
// router_kernel). Validates the layer (throws as the Op does).
enum class MoeRouterKernel { Simt, VoltaHmma, RegisterMma };
[[nodiscard]] MoeRouterKernel moe_router_kernel(const MoeWeights& weights, const MoeConfig& config,
                                                const MoePlan& plan, std::int32_t tokens);
// Whether two plain MXFP4 banks take the block-scaled MMA with MXFP8 activations (route name
// "w4a8.mx8") where the plan runs the W4A8 tier.
[[nodiscard]] bool moe_mx8_banks(const MoeWeights& weights);

// Whether the shared expert of a call runs as passes of the exact ring (Family::RingMma), of a
// prompt under the invariant profile: its gate and up as one SwiGLU, or of two formats as a product
// each (segmented_swiglu). It then follows the experts on the call's own stream (moe.cpp run).
[[nodiscard]] bool shared_in_ring_passes(const MoeWeights& weights, std::int32_t tokens);
[[nodiscard]] bool table_covers(const MoeWeights& weights, const MoeConfig& config,
                                std::int32_t tokens);
// Forgets every tuned plan (tests).
void clear_tuned_plans();

[[nodiscard]] std::optional<MoePlan> table_plan(const MoeRouteKey& key, std::int32_t tokens,
                                                bool prefill);
[[nodiscard]] MoeRouteKey route_key(const MoeWeights& weights, const MoeConfig& config);
// The provenance of the active table's entry for `key` (nullopt: none).
[[nodiscard]] std::optional<MoeTableOrigin> table_origin(const MoeRouteKey& key);

// One grouped-GEMM launch of `stage` on a compiled schedule over `grid`; `frag`: the weight is a
// ggml_frag_v1 bank (core/ggml_frag.h), read by the format's fragment-order decoder.
void launch_gemm(generic::WeightCodec codec, bool frag, Stage stage, int schedule,
                 const GemmArgs& args, dim3 grid, cudaStream_t stream);
// One grouped R8 launch (GateUp or Down) of jobs of at most `slots` <= kR8JobColumns slots; grid y
// is the job list's capacity. `frag`: a ggml_frag_v1 bank, read in fragment order.
void launch_r8_gemm(generic::WeightCodec codec, bool frag, Stage stage, int schedule, int slots,
                    const GemmArgs& args, dim3 grid, cudaStream_t stream);
// Per-family entry points (moe_r8_<family>.cu): false for a codec (or a frag bank) of another
// family.
bool launch_r8_gemm_iq2(generic::WeightCodec codec, bool frag, Stage stage, int schedule, int slots,
                        const GemmArgs& args, dim3 grid, cudaStream_t stream);
bool launch_r8_gemm_iq3(generic::WeightCodec codec, bool frag, Stage stage, int schedule, int slots,
                        const GemmArgs& args, dim3 grid, cudaStream_t stream);
bool launch_r8_gemm_kquant(generic::WeightCodec codec, bool frag, Stage stage, int schedule,
                           int slots, const GemmArgs& args, dim3 grid, cudaStream_t stream);
bool launch_r8_gemm_ggml4(generic::WeightCodec codec, bool frag, Stage stage, int schedule,
                          int slots, const GemmArgs& args, dim3 grid, cudaStream_t stream);
bool launch_r8_gemm_native(generic::WeightCodec codec, bool frag, Stage stage, int schedule,
                           int slots, const GemmArgs& args, dim3 grid, cudaStream_t stream);

// Volta's grouped stages on mma.m8n8k4 (moe_volta_hmma.cu): kVoltaHmmaSlots slots a CTA (grid y
// is the job list's capacity times job_columns / kVoltaHmmaSlots), 32 rows a CTA (grid x). The
// formats with an f16 A fragment (generic_volta_hmma.cuh), K a multiple of their k_multiple.
inline constexpr int kVoltaHmmaSlots = 32;
inline constexpr int kVoltaHmmaRows  = 32;
static_assert(kJobColumns % kVoltaHmmaSlots == 0);
[[nodiscard]] bool moe_volta_hmma_codec(generic::WeightCodec codec);
[[nodiscard]] int moe_volta_hmma_k_multiple(generic::WeightCodec codec);
// `frag`: a ggml_frag_v1 bank (Q4_K only).
void launch_moe_volta_hmma(generic::WeightCodec codec, bool frag, Stage stage,
                           const GemmArgs& args, dim3 grid, cudaStream_t stream);
// The gate/up stage's x (BF16 [rows, ldx], `live` values a row) as the f16 rows the expert stages
// stage (dst: rows x k halves, zeros past `live`). The gate/up stage's output is already in that
// form (f16 halves in `mid`).
void launch_volta_x_f16(const void* x, int ldx, int rows, int live, int k, void* dst,
                        cudaStream_t stream);

// The grouped W4A8 (moe_w4a8.cuh): the experts' gate/up (or up) and down stages of a wide prefill
// call on int8 tensor cores, the activation quantized per 32 values (int8 codes, a scale and the
// block's sum) at a row stride of K rounded up to 128 (ld) with a zero tail, so a K of whole
// 32-value blocks (gpt-oss 2880, Nemotron 1856, Gemma 4 704) reads whole 128-value tiles.
//
// Its tiles: 64 slots by 64 weight rows (2 x 2 warps), 32 by 64 (1 x 4) and 16 by 32 (1 x 2), a
// gated stage's rows being half gate and half up. A CTA takes a whole job, so the plan's jobs are
// as wide as the tile. A slot's bytes do not go by it.
[[nodiscard]] constexpr bool moe_w4a8_tile(int columns) {
    return columns == 16 || columns == 32 || columns == 64;
}

[[nodiscard]] constexpr int moe_w4a8_tile_rows(int columns) { return columns == 16 ? 32 : 64; }

// The shared memory of a CTA of the tile: two K tiles of its slots and rows (generic_w4a8.cuh; a
// format with minima per 16 values takes 32 bytes a row more).
[[nodiscard]] constexpr int moe_w4a8_tile_bytes(int columns) {
    return generic::kW4a8MmaFacts.stages * (columns + moe_w4a8_tile_rows(columns)) *
           generic::kW4a8MmaFacts.stage_row_bytes;
}

// Whether an SM of `shared` bytes of shared memory holds two CTAs of the 64-slot tile, each with
// the `reserved` bytes the driver keeps. Turing's 64 KiB hold one, whose four warps leave each of
// the SM's schedulers a single one to wait out every load with; of the 32-slot tile two fit. There
// a call keeps that one past 32 slots an expert too, in twice the jobs: the wide tile took 1.1 to
// 1.6 of its time at 64 slots an expert, 1.0 to 1.5 at 128 and 1.01 at 512 (RTX 2080 Ti, eleven
// formats).
[[nodiscard]] constexpr bool moe_w4a8_wide_pays(std::size_t shared, int reserved) {
    return 2 * static_cast<std::size_t>(moe_w4a8_tile_bytes(kJobColumns) + reserved) <= shared;
}

// Up to how many slots an expert, on average over the layer's experts (T x top_k / E), a call of
// the speed profile (decode, verify) keeps the streaming tiles of eight columns, and past which it
// takes the prefill's, if it has 64 tokens (moe.cpp wide_call). The streaming tiles read an expert
// again for each eight of its slots, (slots + 3.5) / 8 times on average. The tile of 64 reads it
// once and multiplies its 64 columns whatever it has: at 64 tokens, eight requests of eight
// columns, an expert of 256 has two. That takes as long as reading kMoeWideReadBytes a weight; a
// streaming tile takes no less than reading kMoeStreamReadBytes. So a layer in Q4 changes over
// at 8.5 slots and one in Q6_K at 6.7. Weights heavier than kMoeWideReadBytes (Q8) keep both tiles
// waiting for the memory, and the wide one asks less of it: such a layer never streams from 64
// tokens on. The exact profile asks the same law in rounds and prompts (moe.cpp invariant_plan);
// its wide tiles have 32 columns and overtake no sooner (DECISIONS 311). One layer, us, the wide
// tiles > the streaming ones:
//                             tokens  slots    RTX 5090        4090         3090      4060 Ti
//   IQ2_XXS Qwen 35B-A3B        64      2     477 > 193   632 > 262  1266 >  494  2092 >  871
//   IQ3_XXS Qwen 35B-A3B       256      8     770 > 391   961 > 519  2215 >  978  3318 > 1872
//   Q4_K    Qwen 35B-A3B       128      4     546 > 307   768 > 523  1514 >  665  2523 > 1799
//   Q4_K    Gemma 4 26B-A4B    128      8     528 > 356   742 > 553  1366 >  860  2264 > 1928
//   MXFP4   gpt-oss-20b         64      8     453 > 319   809 > 550  1320 >  900  2191 > 1996
// Over 39 layers on six boards no call of 64 tokens or more that keeps the streaming tiles was
// behind that tile (tools/fits/moe/wide_slots.py, DECISIONS 184). The tiles of 16 and 32 slots
// (moe_w4a8_ctas) overtake the streaming ones sooner: Q4_K experts of 256 at 4 to 8 slots, the
// two-bit codebooks at 3 to 6, the RTX 4090 and 5090 the last. The limit stays where no board has a
// call slower for it (DECISIONS 195).
inline constexpr double kMoeWideReadBytes   = 1.05;
inline constexpr double kMoeStreamReadBytes = 0.7;

// `bytes`: what a weight of the layer's experts takes on average (expert_bytes_per_weight).
[[nodiscard]] constexpr double narrow_mean_slots(double bytes) {
    if (bytes > kMoeWideReadBytes) { return 0; }
    return 8 * kMoeWideReadBytes / (bytes > kMoeStreamReadBytes ? bytes : kMoeStreamReadBytes) -
           3.5;
}

[[nodiscard]] double expert_bytes_per_weight(const MoeWeights& weights);
// The W4A8 tile of a wide call by the slots an expert has on average (T x top_k / E): 16 slots up
// to the first, 32 up to the second, 64 past it where an SM holds two such CTAs
// (moe_w4a8_wide_pays; moe.cpp w4a8_columns). The register MMA's prefill plan goes by the same two
// for weights of up to kMoeStreamReadBytes, and keeps its 64 columns for heavier ones (moe.cpp
// rmma_columns, DECISIONS 321).
inline constexpr double kMoeNarrowTileSlots = 12;
inline constexpr double kMoeMiddleTileSlots = 32;

// The FP32 sums that the W4A8 tile closes for a block of 32 weights and that count for how many
// CTAs an SM takes: one, two at a scale per 16 of them, four at a scale and a minimum per 16. Q3_K
// and Q6_K have a scale per 16 too, but a load brings four blocks of theirs, and they count as one:
// as two, a layer with a Q3_K gate/up takes 3 to 6 % more on the RTX 5090, and Q6_K layers lose
// 1.5 % to their best counts on average and 12.3 at most, not 0.2 and 3.6.
[[nodiscard]] constexpr int moe_w4a8_sums(QType format) {
    switch (format) {
    case QType::GGML_Q2_K:
        return 4;
    case QType::NVFP4:
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ2_S:
    case QType::GGML_IQ1_M:
        return 2;
    default:
        return 1;
    }
}

// How many CTAs of a W4A8 tile an SM holds. The 64-slot tile: as many as fit, two (0). A narrower
// one by the clocks in which the SM's share of the memory brings a weight of the stage's bank, for
// every sum a block of them closes (`clocks`, moe_w4a8_sums):
//   - up to kMoeLightReadClocks the weights come faster than the arithmetic takes them, and more
//     CTAs overlap more of it: as many as fit too, six of 16 slots or three of 32;
//   - then as many as fit in half an SM's 128 KiB, four or two: the L1 cache keeps the other half
//     for what they have asked the memory for;
//   - three of 16 slots past kMoeHeavyReadClocks on a board whose DRAM has fewer than kMoeFewBanks
//     banks an SM, each with one of its rows open at a time: four CTAs ask for more rows at once
//     than it has banks. On such banks of weights three take 0.91 of the time of four at 3.0
//     (RTX 4090) and 0.96 at 3.2 (4070 Ti), 1.02 at 3.8 and 3.9 (4060 Ti, 4070 Ti SUPER) and 1.05
//     at 6.0 (5090). No measured board lies nearer; the RTX 4080 (3.4) and 4070 SUPER (3.4) do.
// One layer on the 16-slot tile at four slots an expert, us:
//                          clocks a sum   banks an SM   as many as fit   four   three
//   IQ2_XXS  RTX 5070 Ti           0.05           7.3              532    631     784
//   NVFP4    RTX 5090              0.06           6.0              379    440     530
//   IQ3_S    RTX 5090              0.10           6.0              393    348     408
//   Q4_0     RTX 5090              0.13           6.0              702    630     690
//   Q4_0     RTX 4060 Ti           0.17           3.8             3546   2854    2878
//   MXFP4    RTX 4070 Ti           0.17           3.2             1665   1518    1318
//   Q4_0     RTX 4090              0.18           3.0             1498   1192     930
// tools/fits/moe/w4a8_tiles.py, DECISIONS 195.
inline constexpr double kMoeLightReadClocks = 0.083;
inline constexpr double kMoeHeavyReadClocks = 0.15;
inline constexpr double kMoeFewBanks        = 3.5;

// `banks`: the DRAM's an SM; 0 where the board's facts do not say, as `clocks`.
[[nodiscard]] constexpr int moe_w4a8_ctas(int columns, double clocks, double banks) {
    if (columns == kJobColumns || clocks <= kMoeLightReadClocks) { return 0; }
    if (columns == 32) { return 2; }
    return clocks > kMoeHeavyReadClocks && banks > 0 && banks < kMoeFewBanks ? 3 : 4;
}

// What a CTA asks for so that `ctas` of them, and no more, fit in the 64 KiB (each takes 1 KiB
// beside what it asks for), and at least the tile's `bytes`.
inline constexpr int kMoeHalfSharedBytes = 64 * 1024;

[[nodiscard]] constexpr int moe_w4a8_asked_bytes(int bytes, int ctas) {
    const int part = (kMoeHalfSharedBytes / ctas - 1024) / 256 * 256;
    return part > bytes ? part : bytes;
}

// The decode/prefill band edge: the project-wide width from which a call is in the prefill band
// (docs/maintainer/environment.md, decisions.md). A CHOSEN value, neither a tile size nor a
// measured crossover. The prefill profile's wide plan, the prefill W4A8 and Volta's grouped HMMA
// stages start here.
inline constexpr std::int32_t kMoeBandEdgeTokens = 17;
// The narrowest call Volta's grouped HMMA stages take: the band edge. The token condition is part
// of moe_volta_hmma_admitted, the one predicate both select_plan and the stage price ask.
inline constexpr std::int32_t kMoeVoltaHmmaMinTokens = kMoeBandEdgeTokens;

struct MoeW4a8Activation {
    const std::int8_t* codes = nullptr; // [row][ld]
    const float* scales      = nullptr; // [row][ld / 32]
    const float* sums        = nullptr; // [row][ld / 32]: scale times the codes' integer sum
    int ld                   = 0;
};

struct MoeW4a8Buffers {
    std::int8_t* codes = nullptr;
    float* scales      = nullptr;
    float* sums        = nullptr;
    int ld             = 0;

    [[nodiscard]] MoeW4a8Activation view() const { return {codes, scales, sums, ld}; }
};

[[nodiscard]] inline int moe_w4a8_ld(int k) { return (k + 127) / 128 * 128; }

// Rows of BF16 x ([rows][ldx], K values each) into `out` (moe_w4a8_quantize.cu).
void launch_moe_w4a8_quantize(const void* x, int ldx, int k, int rows, const MoeW4a8Buffers& out,
                              cudaStream_t stream);
// The same rows as MXFP8 for launch_moe_w4a8_mx: E4M3 codes (satfinite) and per 32 values the
// power-of-two scale 2^e, the smallest with amax / 2^e <= 448 (sums untouched).
void launch_moe_mx8_quantize(const void* x, int ldx, int k, int rows, const MoeW4a8Buffers& out,
                             cudaStream_t stream);
// One grouped W4A8 launch of `stage` (GateUp, Up or Down) over `grid` (x: blocks of the tile's
// moe_w4a8_tile_rows, y: jobs) on the tile of GemmArgs::w4a8_columns; false for a codec of another
// family (moe_w4a8_<family>.cu).
bool launch_moe_w4a8_ggml32(generic::WeightCodec codec, Stage stage, const GemmArgs& args,
                            const MoeW4a8Activation& act, dim3 grid, cudaStream_t stream);
// MXFP4 banks on the block-scaled MMA against MXFP8 activations (launch_moe_mx8_quantize's codes):
// sm_120a family builds only; false elsewhere or for another codec.
bool launch_moe_w4a8_mx(generic::WeightCodec codec, Stage stage, const GemmArgs& args,
                        const MoeW4a8Activation& act, dim3 grid, cudaStream_t stream);
// An NVFP4 bank on the FP4 block-scaled MMA, the activation as the sum of two NVFP4 rows
// (moe_a4x2.cu; builds with the native NVFP4 kernels, which alone may call these). The buffers are
// the W4A8 tier's, `ld` = K in whole 128s: both rows' codes, both rows' E4M3 scales in the bytes of
// `scales`, and the row's factor in its first `sums`.
inline constexpr int kMoeA4x2Slots = 128; // of a CTA; any shorter job will do
// MXFP4 banks (gpt-oss), us a layer's experts on tiles of 64 and of 128 slots, decision 433: 128
// slots an expert, RTX 5090 883 and 870, RTX 5070 Ti 1,722 and 1,740; 192, 1,201 and 1,085, 2,379
// and 2,260; 512, 2,847 and 2,372, 5,733 and 5,238.
inline constexpr int kMoeMx8WideSlots = 192;
void launch_moe_a4x2_quantize(const void* x, int ldx, int k, int rows, const MoeW4a8Buffers& out,
                              cudaStream_t stream);
void launch_moe_mx8_wide_quantize(const void* x, int ldx, int k, int rows,
                                  const MoeW4a8Buffers& out, cudaStream_t stream);
// A stage of a prompt's call in FP16, sums too (moe_wide.cu): the copy of `tokens` rows of args.x
// into `values` (rows of K in whole 256s; args.x's own place will do) with a factor a token in
// `scales`, then `jobs` jobs of at most 64 slots. The formats of moe_wide_step, in either layout.
inline constexpr int kMoeWideMostK = 4096; // sixteen superblocks, each of them a sum of its own
void launch_moe_wide(generic::WeightCodec codec, bool frag, Stage stage, const GemmArgs& args,
                     int tokens, int jobs, void* values, float* scales, cudaStream_t stream);
void launch_moe_a4x2(Stage stage, bool mx, const GemmArgs& args, const MoeW4a8Activation& act,
                     int jobs, cudaStream_t stream);
bool launch_moe_w4a8_superblock(generic::WeightCodec codec, Stage stage, const GemmArgs& args,
                                const MoeW4a8Activation& act, dim3 grid, cudaStream_t stream);
bool launch_moe_w4a8_codebook(generic::WeightCodec codec, Stage stage, const GemmArgs& args,
                              const MoeW4a8Activation& act, dim3 grid, cudaStream_t stream);
// Q4/Q5/Q6 G64 and u4 G32/G64/G128 (moe_w4a8_native.cu).
bool launch_moe_w4a8_native(generic::WeightCodec codec, Stage stage, const GemmArgs& args,
                            const MoeW4a8Activation& act, dim3 grid, cudaStream_t stream);
// A ggml_frag_v1 bank (Q4_0, Q4_K, IQ3_XXS, IQ2_S; moe_w4a8_frag.cu).
bool launch_moe_w4a8_frag(generic::WeightCodec codec, Stage stage, const GemmArgs& args,
                          const MoeW4a8Activation& act, dim3 grid, cudaStream_t stream);

// Per-format entry points (moe_gemm_<format>.cu).
#define NINFERNO_MOE_FORMATS(X)                                                                    \
    X(bf16)                                                                                        \
    X(fp8) X(nvfp4) X(mxfp4) X(q4) X(q5) X(q6) X(q8) X(fp8_row_f32) X(fp8_b128) X(u4zp)            \
        X(u4zp_g32) X(u4zp_g64) X(ggml_q4k) X(ggml_q5k) X(ggml_q6k) X(ggml_q3k) X(ggml_q2k)        \
            X(ggml_iq4xs) X(ggml_iq3xxs) X(ggml_iq3s) X(ggml_q40) X(ggml_q41) X(ggml_q50)          \
                X(ggml_q51) X(ggml_iq4nl) X(ggml_iq2xxs) X(ggml_iq2xs) X(ggml_iq2s) X(ggml_iq1s)   \
                    X(ggml_iq1m) X(ggml_tq10) X(ggml_tq20) X(ggml_q10) X(ggml_q20)
#define NINFERNO_MOE_DECLARE(F)                                                                    \
    void launch_gemm_##F(Stage stage, int schedule, const GemmArgs& args, dim3 grid,               \
                         cudaStream_t stream);
NINFERNO_MOE_FORMATS(NINFERNO_MOE_DECLARE)
// The ggml_frag_v1 banks (moe_gemm_<format>_frag.cu).
#define NINFERNO_MOE_FRAG_FORMATS(X)                                                               \
    X(ggml_q40_frag) X(ggml_q4k_frag) X(ggml_iq3xxs_frag) X(ggml_iq2s_frag)
NINFERNO_MOE_FRAG_FORMATS(NINFERNO_MOE_DECLARE)
#undef NINFERNO_MOE_DECLARE

// Routing kernels (moe_route.cu).
// The expert offload's miss staging (moe_stage.cu, MoeWeights::staging).
inline constexpr int kStageMaxExperts        = kMoeStageMaxExperts;
inline constexpr std::size_t kStagePlanBytes = kMoeStagePlanBytes;

struct StageArgs {
    const int* ids                       = nullptr; // [assignments]
    int assignments                      = 0;
    bool admits = false; // the call's misses go into the device cache, where there is one
    int experts                          = 0;
    // gate/up, down and, where the ups are a bank of their own, up: 3E entries each (plane-major)
    const std::uint8_t* const* tables[kExpertPlanes / 3] = {};
    const std::uint8_t** out[kExpertPlanes / 3]          = {}; // the call's tables, same layout
    int planes                                           = 6;  // kExpertPlanes with an up bank
    const std::uint8_t* arena_begin      = nullptr; // an entry inside is held in VRAM
    const std::uint8_t* arena_end        = nullptr;
    std::uint8_t* staging                = nullptr;
    std::size_t slot_bytes               = 0;
    std::size_t at[kExpertPlanes]                        = {}; // each plane's offset in a slot
    std::int64_t chunks[kExpertPlanes]   = {}; // each plane's 16-byte chunks an expert
    std::int64_t chunks_per_expert       = 0;
    // CPU experts (MoeWeights::cpu_mailbox; ops/host_moe): the misses past the PCIe share go to
    // the pool, their table entries to the zero expert.
    void* mailbox            = nullptr; // host_moe::Mailbox, device pointer
    std::size_t x_offset     = 0;
    unsigned* state          = nullptr; // [0] the call counter, [1] this call's sequence or 0
    const std::uint8_t* zero = nullptr;
    int pcie_share256        = 256; // of the misses, by most tokens first
    int cpu_min_misses       = 4; // fewer misses all go over PCIe (the CPU's round trip costs more)
    int layer                = 0;
    int top_k                = 1;
    int tokens               = 0;
    int hidden               = 0;
    const float* weights     = nullptr;  // [assignments]
    const std::uint16_t* x   = nullptr;  // BF16 [tokens][hidden]
    unsigned long long* stats =
        nullptr; // += calls, distinct experts, staged, CPU: admitting calls, then wider (device)
    MoeDeviceCache cache{};              // slots == 0: none
    void* plan        = nullptr; // device scratch of kStagePlanBytes (MoeWeights::stage_plan)
    int staging_slots = 0;       // slots of slot_bytes in staging
    // Prestaged (#1578): a missed expert whose prestage_slot_of entry is a slot is read from that
    // slot of `prestage` (copied there while the previous layer computed); none is copied here.
    std::uint8_t* prestage      = nullptr;
    const int* prestage_slot_of = nullptr;
    // A file-resident layer (#1574; ops/host_moe/expert_fetch.h): its banks are not in memory.
    // Every expert it misses is fetched: the plan hands (expert) per copy index to the readers
    // through `fetch` and reads its planes from that index's slot of `fetch_bounce` (mapped
    // pinned, laid out as a staging slot) once the readers answer; never in place, never the CPU's.
    void* fetch                      = nullptr; // host_moe::FetchBox, device pointer
    const std::uint8_t* fetch_bounce = nullptr;
    unsigned* fetch_state = nullptr; // [0] the call counter, [1] this call's sequence or 0
};

// A prefetch (MoeWeights::prefetch_plan): the plan admits the misses of args.ids into the device
// cache (no staging, no call tables, no CPU, no counters) and the copy kernel, `ctas` CTAs, fills
// the slots.
void launch_prefetch(const StageArgs& args, int ctas, cudaStream_t stream);

// Copies every expert of `args`' layer that its device cache does not hold into args.staging's
// slots (at most args.staging_slots), writing args.prestage_slot_of (expert -> slot or -1, as a
// writable pointer) and the copy plan, on `stream` with `ctas` copy CTAs (a few: the stream runs
// beside the previous layer's kernels).
void launch_prestage(const StageArgs& args, int* slot_of, int ctas, cudaStream_t stream);

// A loan needs the owner map and original bank, not the copy plan
// or an admission policy. The final layer can lend a partial prefix.
struct LoanEntry {
    const int* owner;
    const std::uint8_t** table[kExpertPlanes / 3];
    const std::uint8_t* source[kExpertPlanes];
    std::size_t stride[kExpertPlanes];
    int count, planes, experts;
};

struct LoanBatch {
    LoanEntry layers[kMoeLoanLayers];
};

inline LoanEntry loan_entry(const StageArgs& a, int count) {
    LoanEntry row{};
    row.owner   = a.cache.expert_of;
    row.count   = count;
    row.planes  = a.planes;
    row.experts = a.experts;
    for (int q = 0; q < a.planes; ++q) {
        row.source[q]    = a.chunks[q] ? a.cache.bank[q] : nullptr;
        row.stride[q]    = a.cache.plane[q];
        row.table[q / 3] = const_cast<const std::uint8_t**>(a.tables[q / 3]);
    }
    return row;
}

void launch_loan_batch(const LoanBatch& layers, int count, cudaStream_t stream);

// moe_lend and moe_take_back (ninferno/ops/moe.h), for the slots [first, first + count).
void launch_lend(const StageArgs& args, int first, int count, cudaStream_t stream);
void launch_take_back(const StageArgs& args, int first, int count, int ctas, cudaStream_t stream);

// Waits for the CPU experts of the call the last launch_stage handed over (if any) and adds
// their sums into out (BF16 [tokens][hidden]).
void launch_cpu_merge(void* mailbox, std::size_t y_offset, const unsigned* state,
                      std::uint16_t* out, int tokens, int hidden, cudaStream_t stream);

// BF16 input rows for a gate/up bank with a wider K. Widen each row with zero bits.
void launch_padded_input(const void* x, int live, int k, int rows, void* out, cudaStream_t stream);
void launch_stage(const StageArgs& args, int sms, bool pdl, cudaStream_t stream,
                  const PlanArgs* jobs = nullptr);

void launch_select(const SelectArgs& args, cudaStream_t stream);

void launch_plan(const PlanArgs& args, cudaStream_t stream);
// Both in one launch, for a call of at most kPlanWarps tokens (the same results); pdl: a
// programmatic dependent of the router, where short_route.
void launch_select_plan(const SelectArgs& select, const PlanArgs& plan, cudaStream_t stream,
                        bool pdl = false);

// The same direct projected plan with sibling CTAs packing the R8 input.
[[nodiscard]] bool try_packed_plan(const SelectArgs& select, const PlanArgs& plan,
                                   const GemmArgs& a, cudaStream_t stream, bool pdl);

// A short sigmoid route can widen its BF16 logits during selection. False leaves the
// projection, selection and plan to their existing launches.
[[nodiscard]] bool try_projected_plan(const SelectArgs& select, const PlanArgs& plan,
                                      const void* input, cudaStream_t stream, bool pdl);

void launch_combine(const CombineArgs& args, cudaStream_t stream);
// The most run tickets of the fused combine (GemmArgs::combine_tickets) a down grid takes: one of
// more runs keeps the separate combine. The tickets are in the call's workspace (#882: a device
// global was shared by every engine's MoE on the GPU), its plan zeroes them, and each run's last
// CTA sets its ticket back to zero.
inline constexpr int kCombineTickets = 1024;
static_assert(arena_tickets::kMoeCombine + kCombineTickets <= arena_tickets::kMoeLogits &&
                  arena_tickets::kMoeLogits + kRouterSimtMaxTokens * kShortRouteExperts <=
                      static_cast<int>(kArenaTicketInts),
              "the fused combine's tickets and the router's logits fit the arena's ticket page");
// The BF16 router at 1..kRouterSimtMaxTokens tokens, one warp per expert (GemmArgs of the
// register-MMA router: weights, x, bias, logits and xq). With select and plan (a short_route layer)
// one CTA of the grid also selects and plans: launch_select_plan's results. The logits, select's
// too, are then words that the grid's CTAs leave one another, [T, E] zeros in stream order when it
// starts and when it ends: the arena's ticket page (kMoeLogits) or the call's workspace.
void launch_router_simt(const GemmArgs& args, cudaStream_t stream,
                        const SelectArgs* select = nullptr, const PlanArgs* plan = nullptr);

// The BF16 router of a wide call whose plan sums K in one order (kPrefillSchedule): the register
// MMA's bytes with x staged in shared memory, for the calls that fill a board of `sms` SMs at most
// twice. False: not a call for it, nothing launched.
[[nodiscard]] bool launch_router_staged(const GemmArgs& args, int sms, cudaStream_t stream);

// The caller's BF16 [E, T] logits as FP32 (MoeConfig::router_input_logits), and the R8 activations
// the router quantizes beside its own work where the gate/up needs them.
void launch_projected_router(const GemmArgs& args, cudaStream_t stream);

// Consume projected scores directly in a standalone selection.
// The expert plan remains a separate launch.
[[nodiscard]] bool try_projected_selection(const SelectArgs& s, const GemmArgs& a,
                                           cudaStream_t stream);

// Route choices the test compares with their alternatives, process-wide: the MXFP4 banks'
// block-scaled MMA against MXFP8 activations (sm_120a family builds; the int8 W4A8 otherwise) and
// the R8 down stage's fused combine, and the staged router (launch_router_staged) against the
// register MMA's. All are on by default.
void set_mx8(bool enabled);
// The slots an expert has on average from which MXFP4 banks take the tile of 128
// (kMoeMx8WideSlots); either tile gives the same bytes.
void set_mx8_wide_slots(int slots);
void set_fused_combine(bool enabled);
void set_staged_router(bool enabled);
// The CTAs of a W4A8 tile an SM holds in the launches from here on (moe_bench --ctas), -1:
// moe_w4a8_ctas's.
void set_w4a8_ctas(int ctas);

#ifdef __CUDACC__
// A weight plane taken from the relocation tables (GemmArgs::expert_codes) is a pointer read from
// memory, generic to the compiler: decoders that read it emit generic loads (LD). The relocated
// kernels (relocated_moe_gemm, relocated_moe_r8, relocated_moe_w4a8, relocated_moe_volta) rebase it
// on the bank's plane pointer (a kernel parameter, global) by an offset the compiler cannot fold
// back, so their loads stay LDG; the plain kernels never see a table and are the code the banks
// always ran (#1571).
__device__ __forceinline__ const std::uint8_t* moe_rebase(const std::uint8_t* base,
                                                          const std::uint8_t* plane) {
    auto off = reinterpret_cast<std::uint64_t>(plane) - reinterpret_cast<std::uint64_t>(base);
    asm("" : "+l"(off));
    return base + off;
}

// The plain kernels' planes: none of their own (they read GemmArgs::w as stored).
struct MoeBankPlanes {};

// An expert's weight planes in a relocated kernel: GemmArgs::w with each plane rebased on the
// expert's table entries; MoeBankPlanes in the plain kernels, which never read it.
template <bool kRelocated>
__device__ __forceinline__ auto moe_expert_planes(const GemmArgs& a, int expert) {
    if constexpr (kRelocated) {
        generic::GemmArgs w = a.w;
        w.codes             = moe_rebase(a.w.codes, a.expert_codes[expert]);
        if (w.high != nullptr)
            w.high = moe_rebase(a.w.high, a.expert_codes[a.table_experts + expert]);
        if (w.scales != nullptr)
            w.scales = moe_rebase(a.w.scales, a.expert_codes[2 * a.table_experts + expert]);
        // The divisors stay where they are (NVFP4, one per source matrix): the expert's own first.
        if (w.divisors != nullptr) { w.divisors += expert * a.expert_rows / w.divisor_rows; }
        return w;
    } else {
        return MoeBankPlanes{};
    }
}

// Where the bias of a row stands (GemmArgs::bias): a relocated expert's rows count from 0 of its
// own planes, and the biases stay the bank's.
template <bool kRelocated>
__device__ __forceinline__ std::int64_t moe_bias_row(const GemmArgs& a, int expert,
                                                     std::int64_t row) {
    if constexpr (kRelocated) {
        return static_cast<std::int64_t>(expert) * a.expert_rows + row;
    } else {
        return row;
    }
}
#endif

} // namespace ninferno::ops::detail::moe
