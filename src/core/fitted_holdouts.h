#pragma once

// The holdout records (core/holdout.h) of the fitted constants, in one place: the route cost model
// (ops/generic/route_cost_constants.h), the choice's speed model (product/choice/
// choice_constants.h), the generation row's fitted scales and measured preferences
// (core/generation.h), the speculation round cost (spec/round_cost.h, spec/moe_spread.h),
// the one fitted SM-wave rule (ops/common/sm_wave_rules.h), the generic path's literal rules
// tagged Basis::Fitted or ScaledFromOneBoard (ops/generic/route_rules.h), and the kernels' and
// dispatch's untagged launch constants a sweep of src/ found (kKernelHoldouts: a constexpr literal
// whose comment says measured, tuned, optimum, fastest, swept or fitted; the sweep is not a test,
// and untagged constants it missed have no record). A threshold written as a literal inside a
// function is invisible to the test: the measured ones of the plans swept in #718 are named
// constants with records, and the literals left there are coverage bounds (a compiled tile's width,
// a kernel's range, the prefill class's first width) or carry no stated measurement (the #718 PR
// lists them). A record per constant or per table of one fit: the table's rows are one fit over
// the same data, so one record says what it was fitted on and what, if anything, was left out; the
// per-row card counts stay in the tables (`cards`).
//
// Checked only where a script or a test and data in the repository reproduce the held-out score of
// the shipped value (a held-out score quoted from a fit whose data is not in the repository is a
// None record that quotes it). The test runs a script (`python3 SCRIPT --holdout` from the
// repository root) and compares its last `holdout: ` line with the record's error (#715); a test
// named as the source reads the record itself and holds its own score to it.
//
// The records are a side table keyed by the name of the definition in its file, never a field of
// the constant: values are not touched here, the records say where each value comes from, so that
// a fitted constant without a held-out check is declared so, not forgotten.
// tests/test_fitted_holdouts.cpp says what it checks.
// Sources are the comments at the constants and the DECISIONS (docs/maintainer/decisions.md) they
// name.

#include "core/holdout.h"

#include <string_view>

namespace ninferno::fitted {

struct FittedHoldout {
    std::string_view file;     // the source file, relative to the repository root
    std::string_view constant; // the name in that file (a table, a scalar or a GenerationRow field)
    Holdout holdout;
};

inline constexpr std::string_view kRouteCost     = "src/ops/generic/route_cost_constants.h";
inline constexpr std::string_view kChoice        = "src/product/choice/choice_constants.h";
inline constexpr std::string_view kGeneration    = "src/core/generation.h";
inline constexpr std::string_view kRoundCost     = "src/spec/round_cost.h";
inline constexpr std::string_view kCostConstants = "src/core/cost_constants.h";
inline constexpr std::string_view kMoeSpread     = "src/spec/moe_spread.h";
inline constexpr std::string_view kHeadCopy      = "include/ninferno/ops/head_copy_price.h";
inline constexpr std::string_view kOffloadPrice  = "src/spec/offload_price.h";
inline constexpr std::string_view kWave          = "src/ops/common/sm_wave_rules.h";
inline constexpr std::string_view kWideShape     = "src/ops/generic/generic_wide_shape.h";
inline constexpr std::string_view kRouteRules    = "src/ops/generic/route_rules.h";
// Kernels' and dispatch's own fitted launch constants (no tag in their files; the test checks each
// key is a definition there, it does not audit the files' other definitions).
inline constexpr std::string_view kPromptSchedule =
    "src/ops/softmax_attention/dense/causal_cache/prompt/schedule.h";
inline constexpr std::string_view kGemma4Attention = "src/ops/softmax_attention/gemma4/launch.cu";
inline constexpr std::string_view kQ5LinearAdd     = "src/ops/linear_add/q5/q5_linear_add_plan.cpp";
inline constexpr std::string_view kGdnConv         = "src/ops/gdn_input_proj/gdn_projected_conv.cu";
inline constexpr std::string_view kRmsNormRopeBound = "src/ops/rmsnorm_rope/rmsnorm_rope.cpp";
inline constexpr std::string_view kAttnInputPlan =
    "src/ops/attn_input_proj/bf16/bf16_attn_input_plan.h";
inline constexpr std::string_view kW4a8 = "src/ops/generic/generic_w4a8.cuh";
inline constexpr std::string_view kSparseMoePrefill =
    "src/ops/sparse_moe/prefill/sparse_moe_prefill.h";
inline constexpr std::string_view kQwenDecode   = "src/models/qwen3_5/program/decode.cpp";
inline constexpr std::string_view kGemma4Kernel = "src/ops/softmax_attention/gemma4/kernel.cuh";
inline constexpr std::string_view kBf16Vector   = "src/ops/common/bf16_vector.cuh";
inline constexpr std::string_view kQ8LinearAdd  = "src/ops/linear_add/q8/q8_linear_add_plan.cpp";
inline constexpr std::string_view kMoeInternal = "src/ops/moe/moe_internal.h";
inline constexpr std::string_view kQwen4HcCut  = "src/ops/qwen4_hc/int8_cut.h";
inline constexpr std::string_view kVoltaForm    = "src/ops/generic/volta_hmma_form.cpp";
inline constexpr std::string_view kQ4LinearSwiglu =
    "src/ops/linear_swiglu/q4/q4_linear_swiglu_gemm_mma.cu";
inline constexpr std::string_view kRope    = "src/ops/launcher/rope.cu";
inline constexpr std::string_view kRmsNorm = "src/ops/launcher/rmsnorm.cu";
inline constexpr std::string_view kMoePrefill =
    "src/ops/sparse_moe/prefill/sparse_moe_prefill_kernels.cu";
inline constexpr std::string_view kGdnGating =
    "src/ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_plan.cpp";
inline constexpr std::string_view kRmsNormRope = "src/ops/rmsnorm_rope/launch.h";
// The plans' measured thresholds and per-chip band tables (#718): thresholds written as literals
// inside a function are invisible to the test, so the measured ones are named there.
inline constexpr std::string_view kDynamicConvPrepare =
    "src/ops/dynamic_grouped_conv/bf16/bf16_dynamic_grouped_conv_prepare_plan.cpp";
inline constexpr std::string_view kQ4Q5GdnInput =
    "src/ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_plan.cpp";
inline constexpr std::string_view kQ4Q5AttnInput =
    "src/ops/attn_input_proj/q4_q5/q4_q5_attn_input_plan.cpp";
inline constexpr std::string_view kBf16CausalPlan =
    "src/ops/softmax_attention/dense/causal_cache/bf16/plan.cpp";
inline constexpr std::string_view kInt8CausalPlan =
    "src/ops/softmax_attention/dense/causal_cache/int8/plan.cpp";
inline constexpr std::string_view kBf16CausalSplit =
    "src/ops/softmax_attention/dense/causal_cache/bf16/plan.h";
inline constexpr std::string_view kInt8CausalSplit =
    "src/ops/softmax_attention/dense/causal_cache/int8/plan.h";
inline constexpr std::string_view kNvfp4AttnInput =
    "src/ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.cpp";
inline constexpr std::string_view kNvfp4LinearAdd =
    "src/ops/linear_add/nvfp4/nvfp4_linear_add_plan.cpp";
inline constexpr std::string_view kNvfp4LinearSwiglu =
    "src/ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.cpp";
inline constexpr std::string_view kFp8LinearAdd = "src/ops/linear_add/fp8/fp8_linear_add_plan.cpp";
inline constexpr std::string_view kSparseMoeSmallT =
    "src/ops/sparse_moe/small_t/sparse_moe_small_t_plan.cpp";

// --- route_cost_constants.h: the A16 / A8 refits and the per-generation modelling constants ---
// The A16 tiles: one leave-one-board-out refit of the model's constants.
inline constexpr Holdout h_a16_refit = Holdout::quoted(
    "ninferno_route_tune timings of seven boards (each tile in the engine, L2 flushed; BF16, Q4 "
    "and Q8, T >= 17); the record does not name all seven",
    "a held-out score quoted from the original fit, whose timings and refit are not in the "
    "repository: each board held out in turn, geomean time over the best tile 1.095 of the best "
    "(RTX 4090 1.083, RTX 5090 1.068) against 1.110 for the F-lite rule and 1.137 without the "
    "chain "
    "and reduction terms",
    "generic_cost.cpp price_routes comment",
    "one aggregate for the constants of the A16 model, no per-constant error; measured at 0.1.0 "
    "(54ef5203), before #499 re-priced the K-quant register MMA on sm_86 / sm_120");
// The same refit, for the two constants whose flatness was also scanned: the record of h_a16_refit
// with its own note.
inline constexpr Holdout h_a16_refit_flat = [] {
    Holdout h = h_a16_refit;
    h.note    = "the optimum is flat: this constant at 0.5..1.5x (register-MMA step) or 0.5..2x "
                "(pipeline stage) of its fit costs under 0.2 %; measured at 0.1.0 (54ef5203), "
                "before #499 re-priced the K-quant register MMA on sm_86 / sm_120";
    return h;
}();
// kMinWarpFill is used by the A16 model and by the W4A8 and I8 tiles, so it rests on both refits.
// Like its siblings it is named by neither comment, only covered as one of "the constants".
inline constexpr Holdout h_min_warp_fill = Holdout::quoted(
    "A16: ninferno_route_tune timings of seven boards (BF16, Q4, Q8, T >= 17); A8: --a8 timings of "
    "RTX 4090, RTX 5090, RTX 4060 Ti, L4, A10, A100",
    "held-out scores quoted from the two original fits, whose timings and refits are not in the "
    "repository: each board held out in turn, A16 1.095 of the best (4090 1.083, 5090 1.068), A8 "
    "1.06..1.09 on the consumer boards (A100 1.13 in sample only); no error for this floor alone",
    "generic_cost.cpp price_routes comment; generic_gemm.cpp route_tile comment",
    "the A16 figures were measured at 0.1.0 (54ef5203), before #499 re-priced the K-quant register "
    "MMA on sm_86 / sm_120");
// The A8 tiles (W4A8, I8, ggml MMQ) and their activation quantizer.
inline constexpr Holdout h_a8_refit = Holdout::quoted(
    "ninferno_route_tune --a8 and --a8 --epilogue timings of RTX 4090, RTX 5090, RTX 4060 Ti, L4, "
    "A10, A100 (six formats, n 48..28672, T 17..2048, quantizer in the sample; SwiGLU and "
    "AddResidual on the A100)",
    "a held-out score quoted from the original fit, whose timings and refit are not in the "
    "repository: each board held out in turn, time over the best route of either class 1.06..1.09 "
    "on the consumer boards (the A100, the minor-0 row's one board, 1.13 in sample only)",
    "generic_gemm.cpp route_tile comment",
    "one aggregate for the A8 constants; the record gives no per-constant error. Turing (priced "
    "since #781) carries them from these generations, no Turing board in the fit: on the RTX 2080 "
    "Ti A5 sweep the W4A8 tiles read 0.70..0.74 and ggml MMQ 0.58..0.75 of the measured time "
    "(band geomeans), not refit; OPEN: MMQ's dequantize on 64 CUDA-core lanes a SM on Turing "
    "against 128 on Ampere and Ada");
// The register MMA of the K-quant and codebook decoders (#499, #301).
inline constexpr Holdout h_rmma_heavy_warps = Holdout::none(
    "RTX 3060 + RTX 3090 and RTX 5090 + RTX 5070 Ti, cost-model replica",
    "6 and 8 warps give the same regret on both generations' cards; two warps for each of the four "
    "schedulers is the least that keeps them fed, the step latency that would derive it is not "
    "measured",
    "#499 Constants table");
inline constexpr Holdout h_l2_ga10x = Holdout::none(
    "RTX 3060 + RTX 3090 together (12/16/24/32/48 tried; replica geomean regret 3060 1.068, 3090 "
    "1.098; master 1.165, 1.174)",
    "after the refit on both cards neither is held out; a third GA10x board takes the value as a "
    "transfer",
    "#499 Constants table and gate; core/generation.h rmma_terms_measured",
    "the RTX 3090 was out of sample only for the first version of the terms: production geomean "
    "1.136 -> 1.091 (90 cases, 2 passes x 7 samples, worst 1.83 -> 1.83)");
inline constexpr Holdout h_l1_hit_latency =
    Holdout::none("Turing's published L1 hit latency (32 clk), not a fit to data; an architecture "
                  "with an ISA row prices by its own measured isa_probe l1_latency_w1 (28 / 32 / "
                  "33 / 34 / 38 clk on sm_70 / 75 / 86 / 89 / 120a)",
                  "a transfer to sm_80, sm_90 and sm_100, which have no lab card and no ISA row",
                  "#613 PR-7a review (12.11); kernel_roofline.h calibration_of",
                  "no price reads it while route_cost::kRmmaCountedLaw is off");
inline constexpr Holdout h_l2_gb20x = Holdout::none(
    "RTX 5090 + RTX 5070 Ti together (replica geomean regret 5090 1.047, 5070 Ti 1.041; master "
    "1.135, 1.080; 16 gives 1.048 / 1.043, 32 gives 1.064 / 1.050)",
    "after the refit on both cards neither is held out; the 24 comes from the replica and was not "
    "re-timed on the cards",
    "#499 Constants table and gate; core/generation.h rmma_terms_measured",
    "the RTX 5070 Ti was held out for the first version of the terms only");
inline constexpr Holdout h_spill_accesses = Holdout::none(
    "a modelling assumption (one store and one load of a spilled byte a step), not a fit to data",
    "the spill term as a whole (with or without) moves the regret by under 0.5 % where it applies; "
    "no scan of this value was run",
    "#499 Constants table");

// The decode model's rows (kDramEta, kKernelCost, kRowsEta): fitted on the census and the steps of
// the fixtures. The 200 dense decode steps at 1..8 rows that were predicted before they were
// measured (2026-10-31) are in the fixture now and the rows were refit on them, so nothing is
// left out today: None, with the old prediction kept in the note.
inline constexpr Holdout h_decode_model = Holdout::none(
    "decode_census.json and decode_measured.json: Qwen3.5-9B Q4_K_M and Q8_0, Gemma 4 12B Q4_K_M, "
    "1/2/4/8 streams, seven cards (master f68eca34; the first census 03afc418, 2026-10-28)",
    "the 200 dense decode steps once predicted before they were measured are part of the fitted "
    "fixture now: no step is left out",
    "tests/test_choice.cpp (dense step comment); DECISIONS 60, 72",
    "the prediction as it stood (2026-10-31): 6.0 % rms, 1 row 3.0 %, 8 rows -6 % on average (the "
    "estimate slower), worst the RTX 2080 Ti's Q6_K at 2 and 4 rows (+25, +20 %); one aggregate "
    "for the three tables");

// The graph-node launch time t0 (core/cost_constants.h kLaunchNode, one row; its provenance tag
// route_cost::kLaunchNodeAda): the Ada census's intercept.
inline constexpr Holdout h_launch_node = Holdout::none(
    "the Ada census: Qwen3.5-9B Q4_K_M plain decode on the RTX 4090, 4070 Ti and 4060 Ti, every "
    "kernel within 2 %: t0 1.5 us without PDL",
    "the three cards are the fit; a generation without a row reads 0 (launches then only break a "
    "tie): Ampere and Turing graph gaps were measured (RTX 2080 Ti 0.38 us a kernel, RTX 3060 ~0) "
    "but no intercept was fitted; gb20x's two cards cannot tell 0.5 from 1.5 us",
    "core/cost_constants.h at LaunchNode");

inline constexpr FittedHoldout kRouteCostHoldouts[] = {
    {kRouteCost, "kRmmaStepCycles", h_a16_refit_flat},
    {kRouteCost, "kRmmaSaturatingWarps", h_a16_refit},
    {kRouteCost, "kRmmaHeavySaturatingWarps", h_rmma_heavy_warps},
    {kRouteCost, "kL2BytesPerSmClockGa10x", h_l2_ga10x},
    {kRouteCost, "kL1HitLatencyCycles", h_l1_hit_latency},
    {kRouteCost, "kL2BytesPerSmClockGb20x", h_l2_gb20x},
    {kRouteCost, "kSpillAccessesPerStep", h_spill_accesses},
    {kRouteCost, "kClusterReduceCycles", h_a16_refit},
    {kRouteCost, "kWarpReduceCycles", h_a16_refit},
    {kRouteCost, "kPipelinedStageCycles", h_a16_refit_flat},
    {kRouteCost, "kPipelinedSaturatingWarps", h_a16_refit},
    {kRouteCost, "kStagedTensorFraction", h_a16_refit},
    {kRouteCost, "kTiledTensorFraction", h_a16_refit},
    {kRouteCost, "kMinWarpFill", h_min_warp_fill},
    {kRouteCost, "kLaunchNodeAda", h_launch_node},
    {kRouteCost, "kQuantLaunchSeconds", h_a8_refit},
    {kRouteCost, "kQuantBytesPerValue", h_a8_refit},
    {kRouteCost, "kW4a8Efficiency", h_a8_refit},
    {kRouteCost, "kW4a8StepCycles", h_a8_refit},
    {kRouteCost, "kW4a8ProducerStepCycles", h_a8_refit},
    {kRouteCost, "kI8Efficiency", h_a8_refit},
    {kRouteCost, "kI8StageCycles", h_a8_refit},
    {kRouteCost, "kI8SaturatingWarps", h_a8_refit},
    {kRouteCost, "kMmqEfficiency", h_a8_refit},
    {kRouteCost, "kMmqChainK", h_a8_refit},
    {kRouteCost, "kMmqChainCycles", h_a8_refit},
    {kRouteCost, "kMmqSliceSeconds", h_a8_refit},
};

// The prompt attention's schedule and its price, three codecs of one script: its --holdout line.
inline constexpr std::string_view kPromptAttentionHeldOut =
    "rms bf16 8.1 % and 0.6, fp8 7.7 % and 0.5, int8 7.1 % and 0.2, nvfp4 8.1 % and 0.5, k8v4 8.7 "
    "% and 0.8";
inline constexpr std::string_view kPromptAttentionFit =
    "tools/fits/prefill/fit_prompt_attention.py (DECISIONS 146)";
inline constexpr Holdout h_prompt_schedule = Holdout::checked(
    "one layer's calls of 1 to 4096 tokens after 0 to 24K under forced schedules, BF16, FP8 and "
    "INT8 keys on eight boards, the figure one for all",
    "each board by the fit of the others",
    "the error of a call's time, and what the schedules so chosen take over the fastest measured",
    kPromptAttentionHeldOut, kPromptAttentionFit,
    "it picks one of the schedules that give the same bytes");
// Qwen4's sparse attention in a prompt, the keys of each kernel's rows: its script's --holdout
// line. The 52 % are one call; the other pairs lie within 6.
inline constexpr Holdout h_qwen4_prompt = Holdout::checked(
    "one layer's calls of 1024 and 4096 tokens over BF16, FP8 and INT8 keys after 2K to 61K on "
    "seven boards, the figures one for all",
    "each board by the fit of the others", "the error of a call's time",
    "at most bf16 mask 31 %, bf16 pairs 50 %, fp8 mask 27 %, int8 rows 23 %, union of eight 18 %",
    "tools/fits/prefill/fit_qwen4_prompt.py (DECISIONS 348)");
inline constexpr Holdout h_prompt_half = Holdout::none(
    "`half`: a sweep of CTAs of half the height against one of full ones: 65 % of a CTA's time "
    "over "
    "every format; `few_alone`: a CTA of 64 rows with an SM to itself, 40 to 50 % by the error of "
    "BF16's calls on seven boards: 45",
    "one figure for every board: none left out", "prompt/schedule.h at CausalPromptCtas",
    "it picks one of the schedules that give the same bytes");

inline constexpr Holdout h_qwen4_hc_cut = Holdout::checked(
    "the int8 mix of 9 to 4096 columns in every cut, up in Q8_0 and Q4_K, on eight boards, one set "
    "of costs for all",
    "the RTX 3090",
    "how much slower the cut the law takes is than the call's best one, the mean of the calls",
    "1.9 %", "tools/fits/qwen4_hc/fit_cut.py (DECISIONS 207)",
    "it picks one of the cuts that give the same bytes");

inline constexpr Holdout h_volta_form = Holdout::checked(
    "calls of 1, 4 and 8 columns in every form of the tile on a Quadro GV100: ten formats, "
    "from 2048 rows to a head's 248320",
    "IQ3_S and Q5_K",
    "how much slower the form the law takes is than the call's best one, the mean of the calls",
    "1.4 %", "tools/fits/volta_hmma/fit_form.py (DECISIONS 217)",
    "it picks one of the forms that give the same bytes");

inline constexpr FittedHoldout kChoiceHoldouts[] = {
    {kChoice, "kDramEta", h_decode_model},
    {kChoice, "kDramEtaOf",
     Holdout::none("the Quadro GV100's HBM2 with ECC: 660 of 870 GB/s (PR #168's census, one card)",
                   "one card: no board was left out, and its boards' estimate only is priced by it",
                   "choice_constants.h at DramEta")},
    {kChoice, "kKernelCost", h_decode_model},
    {kChoice, "kRowsEta", h_decode_model},
    {kChoice, "kWeightSmRate",
     Holdout::none(
         "the Quadro GV100's census of one row (Qwen3.5 9B and Gemma 4 12B Q4_K_M, the cool decode "
         "steps less the rows' own bytes and the launches, fit_decode.py): one card",
         "one card, an estimate only (Volta has no kReferenceCards row): nothing left out",
         "DECISIONS 72")},
    {kChoice, "kR8IssueRate",
     Holdout::none(
         "the mean over the formats and cards whose R8 kernel time less the launch exceeds 1.08 x "
         "its DRAM time: RTX 3090 2.97 and 3060 2.77 (ncu counts, route-tune --a8-candidates, "
         "master 75b7209e, 2026-11-06)",
         "the two GA10x cards are the whole sample; Blackwell (1.92, 2.43) and Turing (1.75-2.85) "
         "disagree with it, so the reads there stay at the DRAM rate: not a law yet",
         "choice_constants.h at R8IssueRate")},
    {kChoice, "kMoeRoutedEta",
     Holdout::none(
         "the MoE step rows of speed_measured.json: Ada RTX 4090 (UD-Q4_K_M, UD-Q3_K_S) and RTX "
         "4060 Ti (UD-Q3_K_S); Blackwell RTX 5070 Ti (UD-IQ3_XXS, UD-Q3_K_S) and 5090 (UD-Q3_K_S); "
         "the mean over the generation's cards (tools/fits/speed_model/fit_moe_decode.py); one "
         "kernel pair, R8 gate/up over the register-MMA down (the op's route at 2-8 rows there)",
         "none left out; the check is the same rows: MoE decode 33 points rms 4.5 % worst 13.5 %; "
         "Ada's 8-row point rests on one card; no other kernel pair measured (a step the op runs "
         "on another pair takes these rows, transferred)",
         "DECISIONS 65, 79; tests/test_choice.cpp")},
    {kChoice, "kPrefillEta",
     Holdout::none(
         "tools/fits/prefill/fit_prefill.py on tools/fits/data/prefill/rows.json: 82 points, "
         "Qwen3.5 "
         "9B, Qwen3.8 27B, Gemma 4 12B / 26B-A4B / 31B, Qwen3.6 35B-A3B at ~2K / 7K / 21K-token "
         "prompts on the RTX 2080 Ti, 3060, 4060 Ti, 4070 Ti, 4090, 5070 Ti, 5090, and the 22K "
         "points "
         "of speed_measured.json (2026-10-27); Turing's int8 row: one census (RTX 2080 Ti, "
         "2026-10-29); the Quadro GV100 is left out of the fit",
         "fitted and checked on the same points: from 7K tokens on dense 6.4 % rms (worst 18.7 %), "
         "MoE 8.3 % (18.9 %); at 2K the estimate runs up to 30 % above a measured prompt rate (a "
         "request's fixed time is not modeled); the exact (BF16) rows were fitted before the "
         "attention term and keep that fit's time",
         "choice_constants.h at the file head and at PrefillEta")},
    {kChoice, "kPrefillExactEta",
     Holdout::none(
         "tools/fits/prefill/fit_prefill.py --exact on tools/fits/data/prefill/rows_exact.json: "
         "114 "
         "points at 2K / 9K / 24K-token prompts of 19 files on the RTX 3060, 3090, 4060 Ti, 4070 "
         "Ti, 4070 Ti SUPER, 4090, 5070 Ti and 5090 (2026-12-31)",
         "every card by the rate of its generation's others: dense within 25 %, MoE within 35 %; "
         "the NVFP4 rows and Blackwell's MoE rest on one card each",
         "DECISIONS 406")},
    {kChoice, "kPrefillTilesEta",
     Holdout::none(
         "the census of one ~1.8K-token prompt (nsys; the RTX 4090, 4070 Ti, RTX 3060 and RTX 5070 "
         "Ti "
         "among them; Turing's one card)",
         "no board left out; Ampere takes Ada's int8 row (the K step is about 12 SM-clocks on "
         "every "
         "generation with the int8 MMA: Ada 12.1, 4070 Ti 12.8, RTX 3060 12.5, Blackwell 11.6)",
         "DECISIONS 66")},
    {kChoice, "kLoneTile",
     Holdout::none(
         "the Gated DeltaNet b/a projection of Qwen3.5 9B (16 CTAs, K 4096; the census's 48 calls "
         "a "
         "prompt) on six cards: RTX 4090, 4060 Ti, 4070 Ti, RTX 3060, 5070 Ti, 5090 (1.28-1.35)",
         "the value is the middle of the six cards' ratios; none left out",
         "choice_constants.h at kLoneTile; DECISIONS 66")},
    {kChoice, "kTileCost",
     Holdout::none(
         "the census of one ~1.8K-token prompt (nsys, Qwen3.6-35B-A3B's and gpt-oss-20b's calls): "
         "the RTX 4090 without PDL, the RTX 5070 Ti on a build with pdl::supported() false",
         "one prompt per card; Ampere takes Ada's int8 row; the rows' `cards` count the cards "
         "whose "
         "census reads them (one for most): a one-card row prices only its boards' estimate; the "
         "Fp16 rows: Inkling 2 Mini and Qwen3.6-35B-A3B, UD-Q4_K_M, calls of 1,024 tokens on the "
         "RTX 3090 and on the RTX 4090 and 4070 Ti SUPER, none left out",
         "DECISIONS 66, 447")},
    {kChoice, "kWideTileCost",
     Holdout::none(
         "the clocks: whole prompts of 3, 7 and 22 thousand tokens of Q4_K files on eight boards "
         "(tests/fixtures/choice/prefill_wide_measured.json), against the law's clocks at the "
         "registry's clock rate; the copy: the launch before the tile in 200 calls of its harness "
         "(tools/fits/data/wide_tile/plans.csv), against the DRAM's rate",
         "one row a generation, the mean of its boards: RTX 3060 0.94 and 3090 0.98; RTX 4060 Ti "
         "0.96, 4070 Ti 0.97, 4070 Ti SUPER 1.03 and 4090 1.10; RTX 5070 Ti 0.93 and 5090 1.12. No "
         "board left out; tests/test_choice_prefill_routes.cpp holds the error over all the rows",
         "choice_constants.h at kWideTileCost; docs/maintainer/route-rules.md")},
    {kChoice, "kWideOtherFormat",
     Holdout::none("the same rows: Q5_K_M, Q6_K and Q8_0 files against the Q4_K_M one of the same "
                   "model on the same board, seven pairs on four boards",
                   "one number for every format but the nibbles', from 1.04 to 1.10 by pair; the "
                   "tile alone at 1,024 tokens takes 1.05 to 1.17 of Q4_K's time; none left out",
                   "choice_constants.h at kWideOtherFormat")},
    {kChoice, "kMmqTileCost",
     Holdout::quoted(
         "Qwen3.5 9B's Q3_K_M, Q4_K_M (the MTP file), Q5_K_M and Q6_K 7K-token prompts (nsys, the "
         "calls by format and grid), each generation's cards together: Ada RTX 4060 Ti and 4070 "
         "Ti, Ampere RTX 3060, Turing RTX 2080 Ti, Blackwell RTX 5090",
         "a held-out score quoted from the census, whose per-call kernel times are not in the "
         "repository: Q4_K_S (a format the rows were not read on) predicted against measured "
         "kernel time per call Ada -3 .. +8 %, Ampere 0 %, Turing -2 .. +2 %, Blackwell -5 .. +7 % "
         "(in sample -8 .. +7 %); Q4_1 on Gemma 4 31B's 2013-token prefill at Q4_K's step x0.98 "
         "(RTX 4090) and x1.02 (RTX 3090)",
         "DECISIONS 69; choice_constants.h at MmqTileCost",
         "tests/test_choice.cpp prefills_by_format holds the whole-prompt estimate against "
         "tests/fixtures/choice/prefill_measured.json, Q4_K_S rows included (a different metric); "
         "Q3_K is read as Q6_K where no row of its own exists; the IQ formats have kMmqIqStep")},
    {kChoice, "kMmqIqStep",
     Holdout::none(
         "Qwen3.8 27B's UD-IQ3_XXS and UD-IQ2_XXS 2052-token prefills on the RTX 3090 (nsys, "
         "07.11) "
         "and the RTX 4090's census of the same files, each format against IQ4_XS in the same "
         "calls",
         "no card or model left out: the two files are a repeat of one read on the same card (they "
         "agree within 3 %: IQ2_XXS 37.2 / 37.0 ms a G weight, IQ3_XXS 39.2 / 38.8), not a "
         "holdout",
         "DECISIONS 69 (07.11 census); choice_constants.h at MmqIqStep",
         "the one prediction made beforehand, at Q3_K's step (49.25 +- 15 %, IQ3_XXS) and 45 "
         "(IQ2_XXS), missed: IQ3_XXS's grid-table decode is cheaper than Q3_K's masks; IQ3_S read "
         "in one file only")},
    {kChoice, "kW4a8KquantCost",
     Holdout::none(
         "the RTX 5070 Ti's census of Qwen3.5 9B's Q4_K_M, Q4_K_S, Q5_K_M and Q6_K (and Q3_K_M for "
         "the classic tile) at 7K tokens: one card, the K-4096 and K-12288 calls agree within 2 %, "
         "Q3_K's three grids' rounds within 3 %",
         "one card: an estimate only; no board left out", "choice_constants.h at kW4a8KquantCost")},
    {kChoice, "kSmallKernelCost",
     Holdout::none(
         "the census of Qwen3.5 9B's prefill, the linears, attention and tail calls apart (seven "
         "cards: scan 0.040-0.064 SM-clocks a token and state element on Ada and Blackwell, bytes "
         "26-35 a pass; RTX 3060 0.051 / 61; RTX 2080 Ti 0.196 / 88; the Quadro GV100 0.381 / 56, "
         "DECISIONS 70)",
         "one card a generation for Ampere, Turing and Volta: transferred; Ada and Blackwell's "
         "rows "
         "are means over their cards, none left out",
         "DECISIONS 66, 70")},
    {kChoice, "kVoltaPrefillCost",
     Holdout::none(
         "the Quadro GV100's census of Qwen3.5 9B's Q8_0, Q6_K and Q4_K_M at 7K tokens: tile step "
         "52.4, decodes 0.69 / 0.99 / 1.11 / 0.94 SM-clocks",
         "one card (the GEMM's calls -4 .. 0 %, the decodes -2 .. +1 %): transferred",
         "DECISIONS 70")},
    {kChoice, "kVoltaCopyMinDramBps",
     Holdout::none(
         "ninferno_linear_bench on the V100 (T = 32..240, the Q4_K and Q5_K tile against the "
         "decoded copy): the copy's narrowest margin, 1.13 (24576 x 4096 below 129 tokens), at the "
         "board's 870 GB/s; the bound is that rate over the margin",
         "one board: none left out; a Volta part under the bound (the Titan V's 653 GB/s) keeps "
         "the tile without a measurement of its own",
         "generic_gemm.cpp at kVoltaCopyMinDramGbps (the same bound, the device side)")},
    {kChoice, "kAttentionPromptCost",
     Holdout::checked("one layer's calls of 1 to 4096 tokens after 0 to 24K under forced "
                      "schedules on eight boards; the clocks by the generation",
                      "each board by the fit of the others, its clocks by its generation's",
                      "the error of a call's time, and what the schedules so chosen take over the "
                      "fastest measured",
                      kPromptAttentionHeldOut, kPromptAttentionFit)},
    {kChoice, "kQwen4PromptCost", h_qwen4_prompt},
    {kChoice, "kQwen4UnionKey", h_qwen4_prompt},
    {kChoice, "kQwen4UnionGrowth",
     Holdout::none(
         "the blocks that six neighbouring rows of a text choose between them, 2.3 to 2.8 "
         "times one row's; n rows n to this power",
         "one width: none left out; a served pair on an RTX 3090 (FP8 against INT8 at "
         "31300 tokens) 607 ms, by the price 547",
         "DECISIONS 142, 348")},
    {kChoice, "kQwen4TuringKeyClocks",
     Holdout::none("the RTX 2080 Ti's calls of 1024 and 4096 tokens over BF16 keys without a mask, "
                   "after 0 to 13K",
                   "one board: transferred; the kernels' figures it is multiplied by are of the "
                   "other boards (BF16 +14 .. +34 %, FP8 and INT8 +17 .. +60 %)",
                   "DECISIONS 348")},
    {kChoice, "kGemmaAttentionCost",
     Holdout::none(
         "Gemma 4 12B Q4_K_M's 7K and 21K prompts (nsys, a layer's median a 1024-token chunk): RTX "
         "4060 Ti, RTX 3060, RTX 5070 Ti and 5090, RTX 2080 Ti, Quadro GV100",
         "none left out: the fit's residuals (sliding -3 .. +3 % to -16 .. +3 %, full -13 .. +9 "
         "%); "
         "Ada, Ampere, Turing and Volta rest on one card",
         "DECISIONS 68")},
    {kChoice, "kGemmaPromptCost",
     Holdout::checked(
         "266 calls of Gemma 4's prompt kernels over one-byte rows: 38 sets of layer, tokens and "
         "prefix on the RTX 3060, 3090, 4060 Ti, 4070 Ti SUPER, 4090, 5070 Ti and 5090, a "
         "generation's boards together",
         "each board by the fit of its generation's others (Turing's one board has none)",
         "relative error of a call's time", "6.9 % rms, -16 .. +22 %",
         "tools/fits/prefill/fit_gemma_prompt.py (DECISIONS 144, 170, 360)")},
    {kChoice, "kGemmaPromptLaunchSeconds",
     Holdout::none("the same calls: 0, 3, 5, 7 and 9 us tried, the costs fitted anew with each",
                   "3 and 5 give the smallest error of both generations together; none left out",
                   "choice_constants.h at GemmaPromptCost")},
    {kChoice, "kGemmaPromptDramShare",
     Holdout::none(
         "not fitted: the share a merge's reads reach (kAttentionMergeDramShare)",
         "none left out; 1,164 other calls of 1 to 16 tokens after 1,000 and more on the RTX 4060 "
         "Ti, 4070 Ti SUPER and 5070 Ti are off by 13, 11 and 12 % rms with it, by 29, 17 and 15 % "
         "without",
         "choice_constants.h at GemmaPromptCost (DECISIONS 170)")},
    {kChoice, "kPrefillAttentionEta",
     Holdout::none(
         "fit_prefill.py's points (the same 82 as kPrefillEta); Turing's row the census of the RTX "
         "2080 Ti's prefill (0.167 / 0.143); Volta's the Quadro GV100's census (Gemma 0.097, Qwen "
         "0.139 at 2863 tokens: one share cannot hold both)",
         "fitted and checked on the same points; Turing and Volta one card each",
         "choice_constants.h at GenerationEta")},
    {kChoice, "kExactComputeEta",
     Holdout::none(
         "run_sw.sh, 9B at a 22K prompt: exact decode 61.7 against 85.3 tok/s on the RTX 2080 Ti, "
         "69.9 against 80.6 on the 4070 Ti, 127.9 against 150.2 on the 4090; Ada the mean of the "
         "4070 Ti's 0.0272 and the 4090's 0.0214",
         "two Ada cards averaged, Turing one: none left out", "choice_constants.h at RouteEta")},
    {kChoice, "kKvReadFactor",
     Holdout::none("one token's call of Qwen3.5's attention over 8K to 64K tokens on nine boards "
                   "(tools/fits/kv_read/fit_kv_read.py)",
                   "a row is the mean of its boards, each within 7 % of the others; Turing and "
                   "Volta one board each: none left out",
                   "DECISIONS 140; choice_constants.h at KvReadFactor")},
    {kChoice, "kKvSmRate",
     Holdout::none(
         "Qwen3.5's geometry: one token's call over 8K to 64K tokens on nine boards "
         "(tools/fits/kv_read/fit_kv_read.py); Gemma 4 12B's BF16 full layer and its int8 rows on "
         "the RTX 2080 Ti (g4cen.sh at 8K and 32K); the int8 rows of the 12B, 26B-A4B and 31B on "
         "the RTX 3060 (the attention bench at 8K and 64K; at the DRAM's rate there and on the "
         "RTX 3090); the dense D128 layer's BF16 and int8 rows on the RTX 2080 Ti (dncen.sh at 8K "
         "and 32K, two censuses 1 % apart); Volta: the Quadro GV100's census at 7K and 82K (Gemma "
         "4 12B's BF16 full layer 707 us a call for 153 MB)",
         "one card a Turing or Volta row, two or three another: nothing left out",
         "DECISIONS 140; choice_constants.h at KvSmRate")},
    {kChoice, "kMoeChunkShare",
     Holdout::none(
         "run_chunk.sh at a 22K prompt, 2026-10-23/24: Gemma 4 26B on the RTX 4070 Ti and 4090, "
         "Qwen3.6 35B on the 4090; the table is the mean of the three curves",
         "the three curves lie within 6 % of the mean: no curve was left out of it",
         "choice_constants.h at ChunkShare")},
};

inline constexpr FittedHoldout kGenerationHoldouts[] = {
    {kGeneration, "bf16 (the emulated rows)",
     Holdout::none("Volta's BF16 rate: the fitted aggregate 1536 (the unit route_tune's fit used, "
                   "where the BF16 MMA is emulated in FP32 FMAs); Turing's row holds the spec "
                   "rate 512 since #781",
                   "one aggregate for one generation; no board left out",
                   "core/generation.h at the rate comment")},
    {kGeneration, "w4a8_eff_scale",
     Holdout::none(
         "ninferno_route_tune timings of the RTX 4090, 5090, 4060 Ti, L4, A10 and A100 (18.10): "
         "the ga100 row takes the A100's 0.46; the hopper and gb100 rows, with no board of their "
         "own in the fit, hold none (#618 step 12)",
         "one board for the row that differs from 1.0: nothing left out, and not carried to a lent "
         "row or to Hopper / GB100 (fitted_route_scales: nullopt); Turing's 1.0 is the consumer "
         "rows' value with no "
         "Turing board in the fit (#781: W4A8 at 0.70..0.74 of the RTX 2080 Ti's measured time)",
         "core/generation.h comment (fitted constants)")},
    {kGeneration, "a16_cost_scale",
     Holdout::none(
         "the same route_tune timings: 1.11 on the consumer rows, 1.64 on the A100's, none on the "
         "hopper and gb100 rows (#618 step 12) (with the busy-SM fill it moved 0.89 -> 1.11, "
         "which also prices the K-quant and codebook dequant: 5070 Ti ISTA T 17..32 1.20 -> 1.04)",
         "the A100 is one board; the consumer value is checked on the same cards (and a 5070 Ti "
         "before / after case)",
         "core/generation.h; generic_cost.cpp price_routes comment")},
    {kGeneration, "mmq_tile_fixed",
     Holdout::none(
         "DECISIONS 74's forced-J grids: the grid regret over the widths is least at 0.15-0.25 on "
         "the RTX 3060 and 3090 (0.20 for GA10x), 0.05-0.15 on the RTX 5090 (0.10 for GB20x), Ada "
         "joined by its own grid (RTX 4070 Ti and 4090: 0.20); the default 0.43 where a row has "
         "none (the RTX 4060 Ti's 64-column Q4_K tiles: 0.716)",
         "a measured preference per generation, each over the boards that ran its grid; Turing was "
         "not run over the widths; not carried by a lent row",
         "DECISIONS 74; core/generation.h at mmq_work_tiles")},
    // The measured preferences: a yes or no per row, each set by an A/B on the row's boards.
    {kGeneration, "mmq_candidate",
     Holdout::none(
         "the full-rate rows (ga100, hopper, gb100) off, where ggml's matrix kernel's "
         "microbenchmark win and the 24K prefill A/B (-15 %) disagree; the other rows keep the "
         "kernel a candidate the cost model prices",
         "the A/B that turned it off is its only check, on the full-rate rows' one board (the "
         "A100); none left out; not carried by a lent row (mmq_candidate_measured)",
         "core/generation.h at mmq_candidate")},
    {kGeneration, "attention_chain",
     Holdout::none(
         "gb20x: RTX 5090 (31B, T = 4096, -2.2 %) and RTX 5080 (26B, T = 1024 at 16K keys, +5.5 "
         "%); Ada off: the chained tile 25-35 % slower even in whole waves (RTX 4090, RTX 4080 "
         "SUPER)",
         "the A/Bs that set the values are their only check, none left out; the other "
         "generations are unmeasured and keep the plain launch (attention_chain_measured)",
         "core/generation.h at attention_chain; ops/softmax_attention/gemma4/launch.cu at "
         "chain_pays")},
    {kGeneration, "mmq_work_tiles",
     Holdout::none(
         "DECISIONS 74's forced-J grids and A B A B runs: GA10x (RTX 3060, 3090), Ada (RTX 4070 "
         "Ti, 4090), GB20x (RTX 5090); Turing was not run over the widths and keeps the fewest "
         "tiles",
         "the grids and A/Bs that set the rows are their check; no board left out; not carried "
         "by a lent row (mmq_work_tiles_measured)",
         "DECISIONS 74; core/generation.h at mmq_work_tiles",
         "the RTX 3060's mix was predicted before it was measured (-7.8 %, measured -8.2 %, at f "
         "0.43), the RTX 4070 Ti's (-5.9 %, measured -4.4 %)")},
    {kGeneration, "mmq_launch_law",
     Holdout::none(
         "Turing's law (kTuringMmqLaw): tools/bench/mmq_launch_microbench.cu on one RTX 2080 Ti, "
         "11.11, Q4_K 4096 x 4096 and 4096 x 8192, the medians of two passes; the unit clocks and "
         "the stream-k ratio are measured, launch_seconds the mean of two nsys fixup times "
         "(5.0 and 1.6 us), a fitted summary",
         "one card, carried to the generation as a transfer (DECISIONS 78; no second Turing card "
         "is measured), and to IQ4_XS as a format transfer (DECISIONS 90: its A/B on the RTX 2080 "
         "Ti, -9.0 %, is the check): nothing left out; the other rows have no law (null: the tile "
         "law)",
         "core/generation.h at kTuringMmqLaw")},
};

// The price of a decode step (DECISIONS 193): one law's constants, the same for every board, model
// and drafter, fitted together and scored together.
inline constexpr Holdout h_step = Holdout::checked(
    "the steps of one to eight requests on nine boards of four generations: the registry's tunes "
    "since 2026-12-24, tunes and servers under a steady load (tests/fixtures/round_cost)",
    "each board in turn left out of the fit",
    "measured / priced, rms inside a board's configurations of one model", "2.5 %",
    "tests/test_spec_step_exam.cpp");

// The small kernels beside a step's matrices, off profiles of plain steps.
inline constexpr Holdout h_launches = Holdout::checked(
    "the time no matrix runs in a plain step of one request: fourteen profiles, six models on ten "
    "boards (tests/fixtures/round_cost/beside.json)",
    "each board in turn left out of the median", "that time less its price, of the step, rms",
    "4.3 %", "tests/test_spec_step_exam.cpp");

// The distinct experts a call reads: one law of two constants for every model that routes.
inline constexpr Holdout h_moe_spread = Holdout::checked(
    "the experts that the decode calls of one to eight requests route to on a server under a "
    "steady "
    "load, one to eight rows a request (tests/fixtures/round_cost/expert_spread.json)",
    "each model in turn left out of the fit",
    "distinct experts read / the law's, rms over the calls' means", "9.8 %",
    "tests/test_spec_step_exam.cpp");

// The kernel of an output head's copy: one law for all boards, its constants by the token tiles.
inline constexpr Holdout h_head_copy = Holdout::checked(
    "the copies of heads of 248,320 and 262,144 rows, 2,560 to 4,096 values wide, by calls of 1 to "
    "32 columns on eight boards (tests/fixtures/round_cost/head_copy.json)",
    "each board in turn left out of the fit", "measured / the law's, rms over the calls", "5.1 %",
    "tests/test_spec_step_exam.cpp");

// The experts a side draft reads: a share of a row of its chain, one for every model.
inline constexpr Holdout h_moe_sides = Holdout::checked(
    "the experts that verify calls of one request select, one to six side drafts beside chains of "
    "one and three drafts, Gemma 4 26B and Qwen3.6 35B "
    "(tests/fixtures/round_cost/expert_sides.json)",
    "each model in turn left out of the fit",
    "distinct experts over the chain's alone / the law's, rms over the calls' means", "4.9 %",
    "tests/test_spec_step_exam.cpp");

// The share of a call's experts the offload's cache misses: a power of what it lacks for each model
// type, the rest in common.
inline constexpr Holdout h_offload_misses = Holdout::checked(
    "the decode calls of servers with their experts offloaded, one to eight requests, no draft to "
    "three, 14 to 75 % of the experts held (tests/fixtures/round_cost/expert_misses.json)",
    "each start of a server in turn left out of the fit",
    "the price of a step by the misses counted / by the law's, rms over the starts' cells", "5.9 %",
    "tests/test_spec_step_exam.cpp");

// What the experts of side drafts miss, against a request's first row.
inline constexpr Holdout h_offload_sides = Holdout::checked(
    "verify calls of one request with one and three side drafts beside fixed chains of three, "
    "Gemma 4 26B UD-Q4_K_XL at 22, 36 and 58 % of its experts held "
    "(tests/fixtures/round_cost/expert_side_misses.json)",
    "each cache size in turn left out of the fit",
    "misses of the experts the side drafts add, counted / the law's, rms over the calls' means",
    "35.9 %", "tests/test_spec_step_exam.cpp");

// What a copy round's rows miss of the experts they add: a share and a power for each model type.
inline constexpr Holdout h_offload_copies = Holdout::checked(
    "copy rounds of servers with their experts offloaded, one and two requests, three models at "
    "21 to 72 % of the experts held (tests/fixtures/round_cost/expert_copies.json)",
    "each cache size of a model in turn left out of the fit",
    "misses counted / the law's, rms over the cells, small shares weighed less", "14.8 %",
    "tests/test_spec_step_exam.cpp");

inline constexpr FittedHoldout kSpecHoldouts[] = {
    {kCostConstants, "kLaunchNode", h_launch_node},
    {kRoundCost, "kLaunches", h_launches},
    {kRoundCost, "kRowWork", h_step},
    {kRoundCost, "kExpertRow", h_step},
    {kRoundCost, "kRecurrentRow", h_step},
    {kRoundCost, "kGemma4SmallBytes",
     Holdout::none(
         "32 cells of Gemma 4 26B NVFP4 on an RTX 5090 and an RTX 4090",
         "it binds on one of the two boards: nothing to leave out. It weighs how deep a round "
         "drafts for that one file, never a token",
         "src/spec/round_cost.h at kGemma4SmallBytes; DECISIONS 525")},
    {kHeadCopy, "kHeadCopyOneTile", h_head_copy},
    {kHeadCopy, "kHeadCopyTwoTiles", h_head_copy},
    {kHeadCopy, "kHeadCopyFourTiles", h_head_copy},
    {kHeadCopy, "kLoneHeadRow",
     Holdout::none(
         "the op's own estimate since DECISIONS 507: a kept row among rows left out takes "
         "half as much again as in the whole head",
         "a rounded figure whose timings were not kept: nothing to leave out. It weighs "
         "whether a round gained by its bound and prices sampled Gemma 4 rounds, never a "
         "token",
         "ninferno/ops/head_copy_price.h at kLoneHeadRow; DECISIONS 506")},
    {kMoeSpread, "kMoePopularity", h_moe_spread},
    {kMoeSpread, "kMoeRowPower", h_moe_spread},
    {kMoeSpread, "kMoeSideRow", h_moe_sides},
    {kOffloadPrice, "kOffloadMisses", h_offload_misses},
    {kOffloadPrice, "kOffloadMissAdded", h_offload_misses},
    {kOffloadPrice, "kOffloadMissAddedGrowth", h_offload_misses},
    {kOffloadPrice, "kOffloadMissSide", h_offload_sides},
};

inline constexpr FittedHoldout kWaveHoldouts[] = {
    {kWave, "grid_passes_wave",
     Holdout::quoted(
         "the RTX 5090 (170 SMs): Gemma 4's NVFP4 2048x5376 A4 prefill, where the TMA route's grid "
         "(16 row tiles) stays under one wave and loses to the 128-token MMA tile until T > 1280",
         "a held-out check quoted from the comment, whose timings are not in the repository: the "
         "RTX 5070 Ti (70 SMs, not fitted on), TMA ahead from T = 641, 28 % faster there, equal "
         "from 768; other boards are extrapolated until measured",
         "ops/common/sm_wave_rules.h comment",
         "ninferno_sm_wave_rules_test holds the rule's arithmetic, not the timings")},
};

// --- route_rules.h: the rows tagged Basis::Fitted or Basis::ScaledFromOneBoard, keyed by the
// row's name. The boards are the row's (kSpeedFitBoards: the speed profile's seven-board fit).
// The speed rule's held-out score (one rule for every board, fitted on six boards and scored on the
// seventh), which the rows of kRmmaMidMinTokens and kSpeedFill state: quoted, not reproducible.
inline constexpr Holdout h_speed_rule = Holdout::quoted(
    "BF16 timings of the speed profile's seven boards (RTX 3090, RTX 4090, RTX 5090, RTX 2080 Ti, "
    "A100, A10, L4)",
    "a held-out score quoted from the original fit, whose timings are not in the repository: each "
    "board in turn left out of the fit and scored, geomean time over the best route 1.116 of the "
    "best against 1.219 for the bands it replaced; a rule per board gained 1.1 % at most",
    "route_rules.h at kRmmaMidMinTokens; generic_gemm.h; generic_gemm.cpp");
// The other edges of the same rule: the comment fits the rule as a whole and breaks out no error
// for them.
inline constexpr Holdout h_speed_rule_edge = Holdout::none(
    "inside the speed rule's seven-board fit (RTX 3090, RTX 4090, RTX 5090, RTX 2080 Ti, A100, "
    "A10, "
    "L4)",
    "the record scores the rule as a whole (a quoted 1.116 of the best, board held out: "
    "kRmmaMidMinTokens's record) and does not break out this edge: no held-out error of its own",
    "route_rules.h at the row");
inline constexpr Holdout h_volta_copy_bound = Holdout::none(
    "the V100 (870 GB/s): the decoded copy's narrowest margin, 1.13 (24576 x 4096 below 129 "
    "tokens), scaled to other boards by the DRAM rate (the comment's model, not a timing)",
    "one board measured, no other: the Titan V (653 GB/s) is under the bound without a measurement",
    "route_rules.h at kVoltaCopyMinDramGbps; generic_gemm.cpp",
    "the same bound as choice_constants.h kVoltaCopyMinDramBps (the estimate's copy)");

inline constexpr FittedHoldout kRouteRuleHoldouts[] = {
    {kRouteRules, "kRingVerifyUnits",
     Holdout::quoted(
         "timings of the 16-bit ring tile against the board's other route on an RTX 3060 and an "
         "RTX 3090: fourteen formats on eight shapes and more a board at 6 to 48 tokens, 1480 "
         "calls, and Q8_0 on sixteen at 5 to 48, 960 calls (2026-12-24)",
         "six matrices of 3 to 9 M weights near the border, three a board, seven formats, 432 "
         "calls, the choice written down before the timing: 2.2 % over the faster of the two "
         "routes on the RTX 3060 and 1.0 on the RTX 3090, by the rule before it 11.8 and 9.8; "
         "three more of Q8_0, 198 calls: 1.1 and 0.3. Each board scored with the other's best "
         "numbers, in that order: 1.5 and 0.8 without a table, 1.1 and 1.4 with one, 1.1 and 1.1 "
         "for Q8_0. The second launch's 1.5, held against an RTX 3090's calls, on five shapes of "
         "2.4 to 4.9 units in seven formats at 72 tokens on an RTX 3060: 1.7 % by it, 2.8 without. "
         "The timings are not in the repository",
         "route_rules.h at kRingVerifyUnits; generic_ring_shape.h at ring_verify_pays")},
    {kRouteRules, "kRingSplitWork",
     Holdout::quoted(
         "timings of the int8 ring tile with split rows against pairs of superblocks on an RTX "
         "3060 and an RTX 3090, 24 to 48 columns, 999 calls (2026-12-24)",
         "each board scored with the other's best number: the RTX 3060 with the RTX 3090's 0.3 "
         "% over the faster of the two, the RTX 3090 with the RTX 3060's 0.4. The timings are "
         "not in the repository",
         "route_rules.h at kRingSplitWork; generic_ring_shape.h at ring_splits_rows")},
    {kRouteRules, "kRingVerifyWork",
     Holdout::none(
         "route_tune graphs of the int8 ring tile against the ranking's first other route on an "
         "RTX 3090, an RTX 4090 and an RTX 5070 Ti: 20 matrices of 0.5 to 59 M weights in Q4_K, "
         "Q6_K, Q8_0 and IQ3_XXS at 12 to 48 tokens, 640 cells a board (2026-12-24)",
         "one number for the three boards, fitted and scored on the same cells: no board and no "
         "matrix left out, and the timings are not in the repository. The row has its "
         "sensitivity: over the faster of the two routes 0.6 M leaves 1.5, 2.1 and 1.3 %, the "
         "0.7 M taken 1.2, 1.9 and 1.5 %, 0.8 M 1.2, 1.3 and 2.2 %",
         "route_rules.h at kRingVerifyWork; generic_ring_shape.h at ring_verify_pays")},
    {kRouteRules, "kVoltaCopyMinDramGbps", h_volta_copy_bound},
    {kRouteRules, "volta_copy_pays: the two comparisons", h_volta_copy_bound},
    {kRouteRules, "kRmmaMidMinTokens", h_speed_rule},
    {kRouteRules, "kSpeedFill",
     Holdout::quoted(
         "BF16 timings of the speed profile's seven boards (RTX 3090, RTX 4090, RTX 5090, RTX 2080 "
         "Ti, A100, A10, L4)",
         "the rule's held-out 1.116 of the best is quoted from the original fit, whose timings are "
         "not in the repository; the fill's own figure (1.0..2.0 cost under 0.5 %) is an in-sample "
         "sensitivity, not a held-out error",
         "route_rules.h at kSpeedFill; generic_gemm.h")},
    {kRouteRules, "heuristic_rmma: speed rule token tiles", h_speed_rule_edge},
    {kRouteRules, "heuristic_rmma: sixteen warps from 72 K steps", h_speed_rule_edge},
    {kRouteRules, "heuristic_w4a4: turns of a 256-token tile",
     Holdout::none("103 calls of ten NVFP4 shapes, 64 to 4096 tokens, at both depths on the RTX "
                   "5090 and the RTX 5070 Ti",
                   "both boards are its fit: none left out; the tile it names costs 0.07 % more "
                   "than the better one on average, 4.6 % at most",
                   "docs/maintainer/decisions.md, decision 285")},
    {kRouteRules, "heuristic_fp8_block: turns of a 256-row tile",
     Holdout::none(
         "five FP8 shapes at 32, 64 and 4096 tokens at the tile's three depths on the RTX "
         "4090, RTX 4070 Ti SUPER, RTX 5090 and RTX 5070 Ti",
         "all four boards are its fit: none left out; it names the fastest depth of every "
         "cell within the bench's 2 us clock",
         "docs/maintainer/decisions.md, decision 335")},
    {kRouteRules, "heuristic_fp8_block: a call of up to 32 tokens",
     Holdout::none(
         "four FP8 shapes at 32 tokens, 32 x 128 against 64 x 64, on the same four boards",
         "all four boards are its fit: none left out; the tile it names is within 2 us of "
         "the faster one in all 16 cells",
         "docs/maintainer/decisions.md, decision 335")},
    {kRouteRules, "heuristic_rmma: Q4_K tall tile", h_speed_rule_edge},
    {kRouteRules, "heuristic_rmma: token tile ladder", h_speed_rule_edge},
    {kRouteRules, "heuristic_rmma: stream regime tiles", h_speed_rule_edge},
    {kRouteRules, "tiled_speed_pays: tile",
     Holdout::none(
         "kSpeedFill's fit (the speed profile's seven boards); the one timing of the tile "
         "is below the fill (Q4_K n = 1024 at T 64..128)",
         "no timing places the fill for this tile; the boards are not named: none left "
         "out",
         "route_rules.h at tiled_speed_pays")},
    {kRouteRules, "staged_speed_route: wave thresholds",
     Holdout::none("BF16 timings on seven boards with the register-MMA rule (the comment does not "
                   "name them): 1.116 of the best against 1.15..1.36 and 1.33..1.64 for the older "
                   "gates",
                   "the record does not say a board was held out for these thresholds",
                   "route_rules.h at staged_speed_route")},
};

// --- Kernels' own launch constants, fitted on lab boards.
inline constexpr FittedHoldout kKernelHoldouts[] = {
    {kVoltaForm, "kVoltaAloneSteps", h_volta_form},
    {kVoltaForm, "kVoltaAroundSteps", h_volta_form},
    {kVoltaForm, "kVoltaConvertSteps", h_volta_form},
    {kQwen4HcCut, "kDownStart", h_qwen4_hc_cut},
    {kQwen4HcCut, "kSliceLoad", h_qwen4_hc_cut},
    {kQwen4HcCut, "kUpStart", h_qwen4_hc_cut},
    {kQwen4HcCut, "kRead", h_qwen4_hc_cut},
    {kQwen4HcCut, "kReadAgain", h_qwen4_hc_cut},
    {kQwen4HcCut, "kLateStart",
     Holdout::none("the same calls on the RTX 5070 Ti and 5090: any cost from 0.8 to 1.9 gives the "
                   "same cuts",
                   "only an RTX 50 has the term, both boards are in the fit: none left out",
                   "tools/fits/qwen4_hc/fit_cut.py (DECISIONS 207)")},
    {kPromptSchedule, "kCausalPromptLaunchPercent", h_prompt_schedule},
    {kPromptSchedule, "kCausalPromptParallelPercent", h_prompt_schedule},
    {kPromptSchedule, "kBf16PromptCtas", h_prompt_half},
    {kPromptSchedule, "kFp8PromptCtas", h_prompt_half},
    {kPromptSchedule, "kInt8PromptCtas", h_prompt_half},
    {kPromptSchedule, "kNvfp4PromptCtas", h_prompt_half},
    {kPromptSchedule, "kK8v4PromptCtas", h_prompt_half},
    {kRope, "kLargeBlockMaxTokens",
     Holdout::none("the RTX 5090 (its wave, 170 SMs x six CTAs: 1020) and the RTX 5080 (the "
                   "256-thread block equal or faster through 1020 tokens)",
                   "fitted on both boards: none left out; every board takes the bound",
                   "rope.cu at kLargeBlockMaxTokens")},
    {kRmsNorm, "kRmsPrefetchBlocks",
     Holdout::none("grid-size sweeps of both gated shapes: the crossing between 176 and 192 blocks "
                   "on the RTX 5090; the prefetch 1.5-4.8 % faster from 88 through 168 blocks on "
                   "the RTX 5080",
                   "fitted on both boards: none left out; every board takes the count",
                   "rmsnorm.cu at kRmsPrefetchBlocks")},
    {kMoePrefill, "kPrefillMaxBlocks",
     Holdout::none("the RTX 5090 (32 CTAs an SM: 5440) and the RTX 5080 (32 an SM, 2688, 1.2-1.5 % "
                   "slower on the Q4/Q5 routed prefill at T = 1024-4096, equal on NVFP4)",
                   "fitted on both boards: none left out; every board takes the budget",
                   "sparse_moe_prefill_kernels.cu at kPrefillMaxBlocks")},
    {kGdnGating, "k27Routes",
     Holdout::none("the RTX 5090: the band edges (token counts) hold the grid near 192 CTAs",
                   "one board: none left out; every board takes the edges",
                   "bf16_gdn_gating_proj_plan.cpp at k27Routes")},
    {kGdnGating, "kCanonicalRoutes",
     Holdout::none("the RTX 5090: the same token-count edges hold the grid near 256 CTAs",
                   "one board: none left out; every board takes the edges",
                   "bf16_gdn_gating_proj_plan.cpp at kCanonicalRoutes")},
    {kRmsNormRope, "kTextHeadsPerBlock",
     Holdout::none("one sm_120a board: the optimum at three heads a block, the plateau flat from "
                   "two to nine",
                   "one board: none left out; every board takes the value",
                   "rmsnorm_rope/launch.h at kTextHeadsPerBlock")},
    {kGemma4Attention, "kDecodeMaxWarpRowsD128",
     Holdout::none("Gemma 4 drafter decode at T = 16, 32K keys: four warp rows 2-5 % faster than "
                   "two on the 64-head drafter, equal on the 32-head one, eight no faster",
                   "the comment names no board: none left out; every board takes the count",
                   "gemma4/launch.cu at kDecodeMaxWarpRowsD128")},
    {kGemma4Attention, "kDecodeMinSplitKeysD128",
     Holdout::none("the RTX 5090: the 64-key floor of a D <= 128 decode split",
                   "one board: none left out; every board takes the floor",
                   "gemma4/launch.cu at kDecodeMinSplitKeysD128")},
    {kGemma4Attention, "kDecodeSplitsPerGroupD128",
     Holdout::none("gpt-oss-20b plain decode at 69K keys: RTX 5090 177.6 -> 221.6 tok/s against "
                   "16 splits; +8 % long on the RTX 4090 and 5080",
                   "fitted on the three boards: none left out; every board takes the count",
                   "gemma4/launch.cu at the D<=128 splits comment")},
    // Two kBlock definitions stand in rmsnorm.cu (128 and 512): the key names this one's value.
    {kRmsNorm, "kBlock = 128",
     Holdout::none("the plain per-head D128 path's four rows a CTA (128 threads): the measured "
                   "lower envelope from T = 1 through the 1024-token prefill point",
                   "the comment names no board: none left out; every board takes the block",
                   "rmsnorm.cu at the D128 plain path",
                   "the file's other kBlock (512) is not "
                   "recorded")},
    {kQ5LinearAdd, "kNarrowTailCols",
     Holdout::none("the measured narrow schedules of a short remainder past whole 512-token waves "
                   "of the collective MMA route",
                   "the comment names no board or margin: none left out",
                   "q5_linear_add_plan.cpp at kNarrowTailCols")},
    {kGdnConv, "kNarrowThreads",
     Holdout::none("the compiled Qwen3.6 35B-A3B instance it replaced: at T = 4, 160 blocks of 64 "
                   "threads faster than 40 of 256 on 170 SMs (the RTX 5090)",
                   "one board and one width: the rule (wide_blocks < SMs -> 64 threads) extends "
                   "it to every width and geometry unmeasured",
                   "gdn_projected_conv.cu at launch")},
    // The fused text qk-norm + RoPE's default bound, kept while the law's excess is uncalibrated
    // (route_cost::kPendingFits fused_text_excess_cycles, #617 G).
    {kRmsNormRopeBound, "kFusedTextDefaultMaximumTokens",
     Holdout::none("the RTX 5090: the fused form wins by 22 to 52 % through 256 tokens and loses "
                   "by up to 22 % at 1024; the bound a doubling below the crossover",
                   "one board: this is now the floor for uncalibrated text widths",
                   "rmsnorm_rope/rmsnorm_rope.cpp at kFusedTextDefaultMaximumTokens")},
    {kRmsNormRopeBound, "kTextPairCacheFraction",
     Holdout::none("the paired-head working set on 3090, 4080 SUPER, 5060 Ti and 5080",
                   "a quarter of L2 chosen from warm and cache-evicted rows above 256 tokens",
                   "rmsnorm_rope/rmsnorm_rope.cpp at text_default_width")},
    {kAttnInputPlan, "kBf16AttnInputSmallTMinTokens",
     Holdout::none("the attention epilogue's own measured crossover (with "
                   "kBf16AttnInputSmallTMaxTokens)",
                   "the comment names no board or margin: none left out",
                   "bf16_attn_input_plan.h")},
    {kAttnInputPlan, "kBf16AttnInputSmallTMaxTokens",
     Holdout::none("the attention epilogue's own measured crossover (with "
                   "kBf16AttnInputSmallTMinTokens)",
                   "the comment names no board or margin: none left out",
                   "bf16_attn_input_plan.h")},
    {kGdnGating, "kFusedSimt27SpeedMaxCols",
     Holdout::none("the fused 27B norm + gating SIMT kernel's measured speed frontier (42 columns)",
                   "the comment names no board or margin: none left out",
                   "bf16_gdn_gating_proj_plan.cpp at kFusedSimt27SpeedMaxCols")},
    {kW4a8, "kW4a8Scales4",
     Holdout::none("the W4A8 micro-bench per tile, IQ3_XXS / IQ3_S / Q4_K / Q6_K (+ IQ4_XS, Q4_0, "
                   "Q8) at Qwen3.6-27B and Muse 30B shapes: RTX 5080 and RTX 4090",
                   "the two boards are the A/B: none left out",
                   "generic_w4a8.cuh at the classic kernel's schedule choices",
                   "covers kW4a8DecodeMid, defined on the same line")},
    {kSparseMoePrefill, "kSparseMoePrefillNvfp4Min",
     Holdout::none("a cold sweep of T over [2, 46] through the operator benchmark: small-T ahead "
                   "through T = 8, at most 4.5 % behind to T = 12, the prefill route +9 % at T = "
                   "16",
                   "the comment names no board: none left out",
                   "sparse_moe_prefill.h at kSparseMoePrefillNvfp4Min")},
    {kMoePrefill, "kGateUpDeepJobsNum",
     Holdout::none("server prefill swept over the threshold 1.5, 1.5625, 1.625, 1.75 and 2.0: "
                   "fastest at 7/4 (0.10 to 0.17 points against 2/1 below the wide-plan bound)",
                   "the comment names no board: none left out",
                   "sparse_moe_prefill_kernels.cu at kGateUpDeepJobsNum",
                   "covers kGateUpDeepJobsDen (the ratio's denominator)")},
    {kQwenDecode, "kRideColumns",
     Holdout::none("measured verify costs: Qwen3.8 27B T = 16 at 1.25x a decode step, Qwen3.6 "
                   "35B-A3B T = 4 at 1.46x",
                   "the budget follows from those two costs; riding against latching plain is "
                   "not measured: none left out",
                   "qwen3_5/program/decode.cpp at kRideColumns")},
    {kGemma4Kernel, "kGemma4ChainMinTiles",
     Holdout::none("the RTX 5090, Gemma 4 26B / 31B at T = 1024..2048: 16-tile spans lost 13-16 % "
                   "at base 0 (a span's prologue costs about two tiles)",
                   "one board: none left out; every board takes the floor",
                   "gemma4/kernel.cuh at kGemma4ChainMinTiles")},
    {kBf16Vector, "kBf16x8CacheSizedMaxElements",
     Holdout::none("the RTX 5090: 16-byte packs win while a BF16 activation stays cache-sized; "
                   "AddBias and GELU take the BF16x2 streams above it",
                   "one board: none left out; every board takes the boundary",
                   "ops/common/bf16_vector.cuh at kBf16x8CacheSizedMaxElements")},
    {kQ8LinearAdd, "kK4096DecodeMaxT",
     Holdout::none("Qwen3.6-35B decode: the GEMV at T = 8 (DFlash depth 7, --spec auto C=1) cost "
                   "5 % on an RTX 4090 and 1 % on an RTX 5090, while T <= 4 keeps plain C=4 "
                   "decode's gain",
                   "fitted on the two boards: none left out; every board takes the width",
                   "q8_linear_add_plan.cpp at kK4096DecodeMaxT")},
    {kMoeInternal, "kR8MeanSlots",
     Holdout::checked(
         "moe_bench, a call's gate/up on R8 against the register MMA at T = 10..62, 770 cells of "
         "17 formats, E 32 to 256: RTX 2080 Ti, 3060, 4060 Ti, 5070 Ti",
         "each board in turn: the limit of least mean loss on the other three (3.5 to 4)",
         "a call's time over the better of the two", "a board left out loses 0.0 to 2.3 %",
         "tools/fits/moe/expert_slots.py, DECISIONS 136",
         "2.5 is taken for its worst case: R8 at most 5.0 % behind the register MMA, 10.6 at 3.5")},
    {kMoeInternal, "kR8MeanSlotsCheap",
     Holdout::checked(
         "the same runs, 76 cells of Q4_0",
         "each board in turn: the limit of least mean loss on the other three (1.25 or 1.5)",
         "a call's time over the better of the two", "a board left out loses 0.0 to 2.3 %",
         "tools/fits/moe/expert_slots.py, DECISIONS 136")},
    {kMoeInternal, "kR8MeanSlotsDear",
     Holdout::checked(
         "the same runs, 264 cells of Q4_K, Q5_K and Q5_1",
         "each board in turn: the limit of least mean loss on the other three (4.5 or 5)",
         "a call's time over the better of the two", "a board left out loses 0.0 to 2.3 %",
         "tools/fits/moe/expert_slots.py, DECISIONS 136",
         "4 is taken for its worst case: R8 at most 3.0 % behind the register MMA, 11.2 at 5")},
    {kMoeInternal, "kMoeWideReadBytes",
     Holdout::checked(
         "moe_bench, a call on the streaming tiles against the ones of 64 slots at T = 64..512, "
         "2310 cells of 39 layers in 15 formats, E 32 to 256: RTX 3060, 3090, 4060 Ti, 4090, "
         "5070 Ti, 5090; 1428 of them were predicted first",
         "each board in turn: the pair of least mean loss on the other five that leaves no call "
         "there behind the wide tiles",
         "a call kept on the streaming tiles over the wide ones, at most",
         "a board left out loses 0.0 to 12.6 %", "tools/fits/moe/wide_slots.py, DECISIONS 184",
         "five boards find the shipped pair without themselves; without the RTX 4060 Ti the "
         "streaming tiles run on to 10.5 slots, too far for its gpt-oss")},
    {kMoeInternal, "kMoeStreamReadBytes",
     Holdout::checked("the same cells", "the same pairs",
                      "a call kept on the streaming tiles over the wide ones, at most",
                      "a board left out loses 0.0 to 12.6 %",
                      "tools/fits/moe/wide_slots.py, DECISIONS 184")},
    {kMoeInternal, "kMoeNarrowTileSlots",
     Holdout::checked(
         "moe_bench, 1997 calls on the int8 tiles of 16, 32 and 64 slots at 1 to 64 slots an "
         "expert (RTX 2080 Ti to 256), 18 layers in 15 formats, E 32 to 256: RTX 2080 Ti, 3060, "
         "3090, 4060 Ti, 4070 Ti, 4070 Ti SUPER, 4090, 5070 Ti, 5090; the RTX 4070 Ti, IQ4_NL and "
         "Q5_1 were predicted first",
         "each board in turn: the pair of least mean loss on the other eight (12 and 34)",
         "a call's time over the best of the three tiles; a tile's over its best count",
         "a board left out loses 0.1 to 0.6 % by the tiles, 0.0 to 1.8 % by the counts",
         "tools/fits/moe/w4a8_tiles.py, DECISIONS 195")},
    {kMoeInternal, "kMoeMiddleTileSlots",
     Holdout::checked(
         "the same runs", "the same pairs",
         "a call's time over the best of the three tiles; a tile's over its best count",
         "a board left out loses 0.1 to 0.6 % by the tiles, 0.0 to 1.8 % by the counts",
         "tools/fits/moe/w4a8_tiles.py, DECISIONS 195",
         "for boards whose SM holds two CTAs of the 64-slot tile; an RTX 2080 Ti's holds one and "
         "has no such limit (moe_w4a8_wide_pays)")},
    {kMoeInternal, "kMoeLightReadClocks",
     Holdout::checked(
         "the same runs, the tiles of 16 and 32 slots with 3 or 4 CTAs an SM and as many as fit",
         "each board in turn: the pair of least mean loss on the other eight (0.083 or 0.108, and "
         "0.14)",
         "a call's time over the best of the three tiles; a tile's over its best count",
         "a board left out loses 0.1 to 0.6 % by the tiles, 0.0 to 1.8 % by the counts",
         "tools/fits/moe/w4a8_tiles.py, DECISIONS 195",
         "0.082 loses 0.1 % more on average, 0.084 too (the RTX 3090's Q4, 9 to 13 % by as many as "
         "fit)")},
    {kMoeInternal, "kMoeHeavyReadClocks",
     Holdout::checked(
         "the same runs", "the same pairs",
         "a call's time over the best of the three tiles; a tile's over its best count",
         "a board left out loses 0.1 to 0.6 % by the tiles, 0.0 to 1.8 % by the counts",
         "tools/fits/moe/w4a8_tiles.py, DECISIONS 195")},
    {kMoeInternal, "kMoeFewBanks",
     Holdout::none(
         "the same runs: three CTAs of 16 slots over four where both banks of a layer are heavy, "
         "-8.6 % of the time on the RTX 4090 (3.0 DRAM banks an SM), -4.3 % on the 4070 Ti (3.2), "
         "+1.9 % on the 4060 Ti (3.8), +1.7 % on the 4070 Ti SUPER (3.9), +5.4 % on the 5090 (6.0)",
         "placed between 3.2 and 3.8: no measured board lies there; the RTX 4080 (3.37) and 4070 "
         "SUPER (3.43) do, on the side of three CTAs, where an error costs less: 1.9 % of the "
         "experts' time on average and 4.2 % at most, as on the 4060 Ti; four would cost the 4070 "
         "Ti 4.8 and 13.7 %",
         "moe_internal.h at moe_w4a8_ctas; DECISIONS 195")},
    {kMoeInternal, "kDownWarpSteps",
     Holdout::checked(
         "moe_bench, a call by the down stage's schedule, exact to 0.2 us: 41 formats and K "
         "(512 to 2880) at T = 1..32 on eight boards",
         "each board in turn: the limit of least mean loss on the other seven (6 for each)",
         "a call's time over the best of the four schedules", "a board left out loses 0.2 to 1.3 %",
         "tools/fits/moe/down_steps.py, DECISIONS 136",
         "steps of the float formats count twice below sm_80 (long_step_without_bf16, moe.cpp)")},
    {kQ4LinearSwiglu, "kNarrowTailCols",
     Holdout::none("a remainder of at most 40 columns measured cheaper on the narrow routes than "
                   "a second, almost empty 128-wide tile",
                   "the comment names no board or margin: none left out",
                   "q4_linear_swiglu_gemm_mma.cu at the C128 tail launch")},

    // --- The plans' measured thresholds and per-chip band tables (#718). A band table is the
    // fit of the chip it is keyed to (kMeasured in its file): that chip is its only check.
    {kDynamicConvPrepare, "kR16MaxTokens",
     Holdout::none("complete cold-cache Graph timings: split-8 R16 favoured through 48 columns",
                   "the comment names no board or margin: none left out",
                   "bf16_dynamic_grouped_conv_prepare_plan.cpp at kR16MaxTokens")},
    {kDynamicConvPrepare, "kR32NarrowMaxTokens",
     Holdout::none("the same cold-cache Graph timings: R32's 32-column tile through 96 columns, "
                   "its 64-column tile above",
                   "the comment names no board or margin: none left out",
                   "bf16_dynamic_grouped_conv_prepare_plan.cpp at kR32NarrowMaxTokens")},

    // Q4/Q5 GDN input (Qwen 27B shapes): the sliced-K small-T bands, cold against the column route.
    {kQ4Q5GdnInput, "kGb202Bands",
     Holdout::none("the RTX 5090: R16 W4 S2 from T = 5 (x1.39 / 1.68 / 1.30 at T = 8 / 13 / 24); "
                   "swept again after the K permutation, R16 W8 at 9..16 and R32 W4 S2 at 24 "
                   "and 32; MTP3 at 24K 170.0 -> 178.7 tok/s",
                   "one board: none left out", "q4_q5_gdn_input_plan.cpp at the sliced-K comment")},
    {kQ4Q5GdnInput, "kAd103Bands",
     Holdout::none("the RTX 4070 Ti SUPER (AD103): R16 W8 from T = 5 (x1.11 / 1.25 at 5 / 8), "
                   "R32 W8 at 28..32 (x1.47 / 1.51)",
                   "one board, keyed to the RTX 4080 SUPER (the same AD103): none left out",
                   "q4_q5_gdn_input_plan.cpp at the sliced-K comment")},
    {kQ4Q5GdnInput, "kAd102Bands",
     Holdout::none("the RTX 4090: R16 W8 from T = 9 (T = 8 loses, x0.94); faster cold from T = 5 "
                   "after the K permutation but not in the server, so kept; MTP3 at 24K 107.6 -> "
                   "113.6 tok/s with the verify widths 2..4",
                   "one board: none left out", "q4_q5_gdn_input_plan.cpp at the sliced-K comment")},
    {kQ4Q5GdnInput, "kGa102Bands",
     Holdout::none("the RTX 3090: R16 W8 from T = 2 after the K permutation (87 / 90 / 94 us at "
                   "T = 2 / 5 / 8 against 104 / 164 / 159), the column route from T = 25",
                   "one board: none left out", "q4_q5_gdn_input_plan.cpp at the sliced-K comment")},
    {kQ4Q5GdnInput, "kTu102Bands",
     Holdout::none("the RTX 2080 Ti: R32 W8 for T = 9..16 (x1.69 at 13), R16 W4 S2 to 24 (x1.22), "
                   "then the column route",
                   "one board: none left out", "q4_q5_gdn_input_plan.cpp at the sliced-K comment")},
    {kQ4Q5GdnInput, "kFallbackBands",
     Holdout::none("the bands every measured native-BF16 board gains on (R16 W8 for T = 9..24): "
                   "the RTX 5090, 4090, 4070 Ti SUPER and 3090, not the RTX 2080 Ti (emulated "
                   "BF16 MMA, bands of its own)",
                   "a card of an unmeasured architecture takes them unmeasured: none left out",
                   "q4_q5_gdn_input_plan.cpp at the sliced-K comment")},
    {kQ4Q5GdnInput, "kMmaGb202Bands",
     Holdout::none("ninferno_gdn_input_proj_bench, 27B form, warm graph, on the RTX 5090: the "
                   "sliced-K bands lead the small-T MMA at every width (1.04..1.28x)",
                   "one board: none left out", "q4_q5_gdn_input_plan.cpp at kMmaGb202Bands")},
    {kQ4Q5GdnInput, "kMmaAd102Bands",
     Holdout::none("the same bench on the RTX 4090: small-T MMA leads at T = 2..8 (twice the "
                   "grouped route at 5..8) and from 16, the sliced-K band at 10..12",
                   "one board: none left out", "q4_q5_gdn_input_plan.cpp at kMmaGb202Bands")},
    {kQ4Q5GdnInput, "kMmaGa102Bands",
     Holdout::none("the same bench on the RTX 3090: small-T MMA leads at every width "
                   "(1.14..1.85x)",
                   "one board: none left out", "q4_q5_gdn_input_plan.cpp at kMmaGb202Bands")},
    {kQ4Q5GdnInput, "kMmaFallbackBands",
     Holdout::none("the RTX 4090 and RTX 3090, where small-T MMA leads (the RTX 5090 alone "
                   "prefers the sliced-K bands)",
                   "an unmeasured board takes small-T MMA unmeasured: none left out",
                   "q4_q5_gdn_input_plan.cpp at kMmaGb202Bands")},
    {kQ4Q5GdnInput, "kT1MmaGa102Bands",
     Holdout::none("the RTX 3090 decode census at 19.5K: the fused-convolution GEMVs 59.1 + 24.6 "
                   "us a layer against small-T MMA 55.0 + 17.1 and a 2.6 us convolution",
                   "one board: none left out", "q4_q5_gdn_input_plan.cpp at kT1MmaGa102Bands")},
    {kQ4Q5GdnInput, "kT1MmaAd103Bands",
     Holdout::none("the RTX 4080 SUPER at T = 1: 81.1 against 85.0 us", "one board: none left out",
                   "q4_q5_gdn_input_plan.cpp at kT1MmaAd103Bands")},

    // Q4/Q5 attention input (Qwen 27B shapes): the small-T bands (variants 1..4 sliced-K, 5 the
    // small-T MMA), cold against the column route, and the retuned column routes past them.
    {kQ4Q5AttnInput, "kGb202Bands",
     Holdout::none("the RTX 5090: R16 W4 S2 from T = 5 (x1.30 / 1.75 / 1.31 at T = 8 / 13 / 24); "
                   "after the K permutation from T = 2 (33 against 41..45 us at T = 2..4) and "
                   "R32 W4 S2 at 25..32 (64..66 against 84..86)",
                   "one board: none left out",
                   "q4_q5_attn_input_plan.cpp at the sliced-K comment")},
    {kQ4Q5AttnInput, "kGb203Bands",
     Holdout::none("the RTX 5080: variant 4 53 us at T = 2..8 (the column route 61..78), variant 5 "
                   "59..63 us at 10..16, R16 W4 S2 (variant 2) at 17..24",
                   "one board: none left out",
                   "q4_q5_attn_input_plan.cpp at kGb203Bands and the sliced-K comment",
                   "the table differs from its comment past 24: it runs R32 W8 (variant 4) at "
                   "T = 25..32, where the comment has R16 W4 S2 to 28 (x1.26) and R32 W8 at 32 "
                   "(x1.32); the rows at 25..28 rest on no stated timing")},
    {kQ4Q5AttnInput, "kAd103Bands",
     Holdout::none("the RTX 4080 SUPER: variant 5 69..77 us at T = 2..16 against 75..82 (variant "
                   "1); the RTX 4070 Ti SUPER (AD103): R16 W8 from T = 5 (1.20 / 1.41 / 2.36 / "
                   "1.94 at 5 / 12 / 13 / 24)",
                   "the two AD103 boards are its only check: none left out",
                   "q4_q5_attn_input_plan.cpp at kGb203Bands and the sliced-K comment")},
    {kQ4Q5AttnInput, "kAd102Bands",
     Holdout::none("the RTX 4090: variant 5 53..57 us at T = 2..16 against 58..77 (variant 1) and "
                   "67..74 (variant 4), variant 4 from 20; the DFlash2 round census at 19.5K",
                   "one board: none left out",
                   "q4_q5_attn_input_plan.cpp at the sliced-K comment")},
    {kQ4Q5AttnInput, "kGa102Bands",
     Holdout::none("the RTX 3090: variant 5, a DFlash2 round census at 19.5K, 34.1 + 26.3 us at "
                   "T = 6 against 49.3 + 34.4 for R16 W8",
                   "one board: none left out",
                   "q4_q5_attn_input_plan.cpp at the sliced-K comment")},
    {kQ4Q5AttnInput, "kGa100Bands",
     Holdout::none("the A100 (cold, graph): variant 5 at T = 2..16 (57..88 us against 76..95 for "
                   "variant 1) and 28..32, variant 1 at 20..24 (114 / 120 against 122 / 122)",
                   "one board: none left out", "q4_q5_attn_input_plan.cpp at kGa100Bands")},
    {kQ4Q5AttnInput, "kTu102Bands",
     Holdout::none("the RTX 2080 Ti: R16 W4 S2 for T = 9..24 (1.59 / 1.20)",
                   "one board: none left out",
                   "q4_q5_attn_input_plan.cpp at the sliced-K comment")},
    {kQ4Q5AttnInput, "kFallbackMmaBands",
     Holdout::none("the pattern the A100, RTX 3090, 4060 Ti and 4090 share on the native BF16 MMA "
                   "(variant 5 1.3..2.5x the column route at T = 2..8 on each)",
                   "a chip with no measured row or sibling takes it unmeasured: none left out",
                   "q4_q5_attn_input_plan.cpp at kFallbackMmaBands")},
    {kQ4Q5AttnInput, "kFallbackBands",
     Holdout::none("where the MMA is emulated (Volta, Turing): the column route and variant 1 "
                   "(R16 W8 for T = 9..20), the GDN input plan's fallback narrowed",
                   "the comment names no board for the narrowing: none left out",
                   "q4_q5_attn_input_plan.cpp at kFallbackMmaBands")},
    {kQ4Q5AttnInput, "kPairR32C64S3MaxCols",
     Holdout::none("timings of the commit that retuned the variable-width attention projections "
                   "(the paired R32 C64 S3 route through 104 columns)",
                   "the timings and boards are not in the repository: none left out",
                   "q4_q5_attn_input_plan.cpp at kPairR32C64S3MaxCols")},
    {kQ4Q5AttnInput, "kMixedR64C128ResumeCols",
     Holdout::none("the same retune: the paired R32 C64 S4 route from 129 columns to 192, the "
                   "R64 C128 tile again from 193",
                   "the timings and boards are not in the repository: none left out",
                   "q4_q5_attn_input_plan.cpp at kPairR32C64S3MaxCols")},

    // Q5 LinearAdd: the small-T MMA bands, bench/ops/q5_linear_add_bench (cold L2, graph) against
    // the column routes.
    {kQ5LinearAdd, "kSmallTGa102Bands",
     Holdout::none("the RTX 3090: small-T MMA at every width 2..32",
                   "one board; the comment gives no figures for it: none left out",
                   "q5_linear_add_plan.cpp at the small-T MMA comment")},
    {kQ5LinearAdd, "kSmallTGa100Bands",
     Holdout::none("the A100 (cold, graph): 1.03 against 1.00 at T = 2..4, 0.71..0.94 at 5..24, "
                   "1.01..1.04 at 28..32; the RTX 3090's bands lost 27B MTP3 C4 4 % in the server",
                   "one board: none left out", "q5_linear_add_plan.cpp at kSmallTGa100Bands")},
    {kQ5LinearAdd, "kSmallTAd102Bands",
     Holdout::none("the RTX 4090 (27B down/out): 67.6 against 74.8..90.1 us at T = 2..8 (K = "
                   "17408), equal at 10..16, behind the sliced-K from 20",
                   "one board: none left out", "q5_linear_add_plan.cpp at kSmallTGa100Bands")},
    {kQ5LinearAdd, "kSmallTGb202Bands",
     Holdout::none("the RTX 5090: equal to T = 16, behind from T = 20 (34.8 against 26.6 us at "
                   "K = 6144, 88 against 61 at K = 17408): off",
                   "one board: none left out", "q5_linear_add_plan.cpp at kSmallTGa100Bands")},
    {kQ5LinearAdd, "kSmallTGb203Bands",
     Holdout::none("the RTX 5080: 71.7 against 88..90 us at T = 5..8 (K = 17408), 106 against "
                   "119..127 at 20..24, equal at 28..32",
                   "one board: none left out", "q5_linear_add_plan.cpp at kSmallTGa100Bands")},
    {kQ5LinearAdd, "kSmallTAd103Bands",
     Holdout::none("the RTX 4080 SUPER: 91 against 135..139 us at T = 5..8 and 139 against "
                   "173..178 at 20..24 (K = 17408); behind the row split at T = 2..4",
                   "one board: none left out", "q5_linear_add_plan.cpp at kSmallTGa100Bands")},

    // The BF16 and INT8 causal attention plans.
    {kBf16CausalPlan, "kTiled128MinWidth",
     Holdout::none("the 128-row prefill tiles, measured only for Qwen3.5 group 8 (16 query, 2 KV "
                   "heads)",
                   "the comment names no board or timing: none left out; other geometries keep "
                   "the 64-row tiles",
                   "causal_cache/bf16/plan.cpp at kTiled128MinWidth")},
    {kBf16CausalPlan, "kTiled128MinPastKeys",
     Holdout::none("the same measurement of the 128-row tiles (Qwen3.5 group 8)",
                   "the comment names no board or timing: none left out",
                   "causal_cache/bf16/plan.cpp at kTiled128MinWidth")},
    {kBf16CausalSplit, "kBf16NarrowSplitMaxTurns",
     Holdout::none(
         "four boards of sm_89, four geometries, 3 to 16 tokens, windows of 1 to 28K keys, "
         "one to eight sequences (the causal attention bench)",
         "the RTX 4060 Ti alone needs it, so none left out: 7 % without, 3 % with it; four "
         "boards of sm_86 and sm_120 take no limit",
         "causal_cache/bf16/plan.h at kBf16NarrowSplitMaxTurns")},
    {kBf16CausalPlan, "kLongCtaSmDivisor",
     Holdout::none("upstream's tuning on the RTX 5090: 85 CTAs per tile on 170 SMs",
                   "one board: none left out; every board takes half its SMs",
                   "causal_cache/bf16/plan.cpp at kLongCtaSmDivisor")},
    {kBf16CausalPlan, "kSmallQueryMaxWaves",
     Holdout::none("the plan's cap on small-query partitions: up to six waves",
                   "the comment names no board or timing for the cap: none left out",
                   "causal_cache/bf16/plan.cpp at kLongCtaSmDivisor")},
    {kInt8CausalPlan, "kTwoCtasPerSmMaxWidth",
     Holdout::none("the wave rules, measured on four and two KV heads",
                   "the comment names no board or timing: none left out; other geometries take "
                   "the rules of their KV head count",
                   "causal_cache/int8/plan.cpp at kTwoCtasPerSmMaxWidth")},
    {kInt8CausalPlan, "kOneCtaKeyTiles",
     Holdout::none("the RTX 3090 and RTX 3060, 24/4 heads, 1 to 8 tokens, windows of 512 to 28K "
                   "keys (the causal attention bench)",
                   "both boards of sm_86 at hand fitted it: none left out; the turns they gave are "
                   "beside it",
                   "causal_cache/int8/plan.cpp at kOneCtaKeyTiles")},
    {kInt8CausalSplit, "kInt8NarrowSplitHalfTurns",
     Holdout::none(
         "eight boards of sm_86, sm_89 and sm_120, four geometries, 3 to 16 tokens, "
         "windows of 1 to 28K keys (the causal attention bench)",
         "each board left out in turn gives the same value, but 5 for 4.5 without the RTX "
         "4070 Ti SUPER, one call of which is then 6 % slower than with the other tile; "
         "on the rest 3 % at most (decision 145); the calls are not in the repository",
         "causal_cache/int8/plan.h at kInt8NarrowSplitHalfTurns")},
    {kInt8CausalPlan, "kUnevenWaveKeyTiles",
     Holdout::none("the RTX 5070 Ti, 24/4 heads, eight tokens of 2, 4 and 8 sequences, windows of "
                   "512 to 28K keys each (the causal attention bench)",
                   "the one board at hand whose wave leaves more than a fifteenth of its SMs idle: "
                   "none left out",
                   "causal_cache/int8/plan.cpp at kUnevenWaveKeyTiles")},

    // NVFP4 and FP8 activation routes.
    {kNvfp4AttnInput, "kNvfp4AttnInputFirstA4Tokens",
     Holdout::none("the A16 / A4 selection of the commit that chose the measured NVFP4 activation "
                   "routes",
                   "its timings and boards are not in the repository: none left out",
                   "nvfp4_attn_input_plan.cpp at kNvfp4AttnInputFirstA4Tokens")},
    {kNvfp4LinearAdd, "kNvfp4AddVerifyExactMaxTokens",
     Holdout::none("the RTX 5090, Qwen3.8-27B NVFP4 (nsys census, MTP3 at 24K; serve MTP3 C1 +5 "
                   "%, DFlash 5 C1 +6 %); at T = 16 the exact route lost 5 %",
                   "one board: none left out; every board takes the band",
                   "nvfp4_linear_add_plan.cpp at nvfp4_verify_exact")},
    {kNvfp4LinearAdd, "kNvfp4AddFirstA4TokensK6144",
     Holdout::none("the commit that chose the measured NVFP4 activation routes (0ba16ed) set it "
                   "at 7; the edge moved to 17 in 54ef520 with no stated timing",
                   "no timing or board in the repository: none left out",
                   "nvfp4_linear_add_plan.cpp at kNvfp4AddFirstA4Tokens")},
    {kNvfp4LinearAdd, "kNvfp4AddFirstA4Tokens",
     Holdout::none("the A16 / A4 selection of the commit that chose the measured NVFP4 activation "
                   "routes (K = 17408)",
                   "its timings and boards are not in the repository: none left out",
                   "nvfp4_linear_add_plan.cpp at kNvfp4AddFirstA4Tokens")},
    {kNvfp4LinearSwiglu, "kNvfp4SwiGluVerifyExactMaxTokens",
     Holdout::none("the RTX 5090, Qwen3.8-27B NVFP4: SwiGLU 34816x5120 at T = 4 64.8 us against "
                   "the small-T fused 69.2; at T = 16 the exact route lost 5 %",
                   "one board: none left out; every board takes the band",
                   "nvfp4_linear_swiglu_plan.cpp at nvfp4_verify_exact")},
    {kNvfp4LinearSwiglu, "kNvfp4SwiGluFusedA16MaxTokens",
     Holdout::none("the fused A16 routes kept through T = 4 under AllowA4, A4 above",
                   "the comment names no board or timing: none left out",
                   "nvfp4_linear_swiglu_plan.cpp at kNvfp4SwiGluFusedA16MaxTokens")},
    {kFp8LinearAdd, "kFp8A8FirstTokensK6144",
     Holdout::none("the measured A16 / A8 speed frontier at K = 6144 (T = 17)",
                   "the comment names no board or margin: none left out",
                   "fp8_linear_add_plan.cpp at resolve_route")},
    {kFp8LinearAdd, "kFp8A8FirstTokensK17408",
     Holdout::none("the measured A16 / A8 speed frontier at K = 17408 (T = 20)",
                   "the comment names no board or margin: none left out",
                   "fp8_linear_add_plan.cpp at resolve_route")},

    // The wide tile's plan of a prefill call: one law, fitted by one script.
    {kWideShape, "wide_clocks_of",
     Holdout::checked(
         "every plan of 385 prefill calls on the RTX 3060, 3090, 4060 Ti, 4070 Ti, 4070 Ti SUPER, "
         "4090 and 5070 Ti (tools/fits/data/wide_tile/plans.csv)",
         "the RTX 5090, 55 calls",
         "how much slower the plan the law takes is than the call's best "
         "one, the mean of the calls",
         "0.4 %", "tools/fits/wide_tile/fit_plan.py; docs/maintainer/route-rules.md",
         "each of the eight boards in turn left out of the fit: 0.5 %")},
    {kWideShape, "kWideCollectBytes",
     Holdout::checked("the same plans: those whose parts a second kernel adds up",
                      "the RTX 5090, 55 calls",
                      "how much slower the plan the law takes is than the call's best one, the "
                      "mean of the calls",
                      "0.4 %", "tools/fits/wide_tile/fit_plan.py; docs/maintainer/route-rules.md")},
    {kWideShape, "kWideSpillTenths",
     Holdout::checked(
         "the same plans: those whose parts take more than a quarter of the L2",
         "the RTX 5090, 55 calls",
         "how much slower the plan the law takes is than the call's best one, the "
         "mean of the calls",
         "0.4 %", "tools/fits/wide_tile/fit_plan.py; docs/maintainer/route-rules.md",
         "the share itself (kWideSumsOfL2) was tried at an eighth, a quarter and a half: "
         "0.56, 0.41 and 0.40 %")},
    {kWideShape, "kWideSumsOfL2",
     Holdout::none("the same plans, an eighth, a quarter and a half of the L2 tried",
                   "three values tried on all boards, none left out: a quarter and a half lose the "
                   "same",
                   "tools/fits/wide_tile/fit_plan.py; docs/maintainer/route-rules.md")},

    {kSparseMoeSmallT, "kMtpPaths1MaxTokens",
     Holdout::none("the commit that tuned sparse MoE verification through T = 16 (the Q8 MTP "
                   "profile's D3 schedule)",
                   "no figures for this edge in the repository: none left out",
                   "sparse_moe_small_t_plan.cpp at kMtpPaths1MaxTokens")},
    {kQ8LinearAdd, "kK4096DecodeCtasPerTwoSms",
     Holdout::none("Qwen3.6-35B's K = 4096 decode GEMV (2048 rows): r8 the fastest of r4 / r8 / "
                   "r16 on the RTX 5090 (256 CTAs on 170 SMs), r8 on the RTX 4090, r16 on the RTX "
                   "3090 (128 CTAs on 82 SMs)",
                   "the three boards are its fit: none left out; a new card takes the rule by its "
                   "SM count",
                   "q8_linear_add_plan.cpp at k4096_decode_rows",
                   "the RTX 5090 sits at the edge: 2 x 256 CTAs = 512 against 3 x 170 SMs = 510")},
};

} // namespace ninferno::fitted
