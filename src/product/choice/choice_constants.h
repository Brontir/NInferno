#pragma once

// The constants of the configuration choice (choice.h), each with where it comes from. The one
// place they live: a new measurement changes a row here, nothing else.
//
// Speed. A decode step of C rows at context n takes
//   t0 + (W(C) + C n b_kv k_kv + 2 C s + C min(n, window) b_ring) / (eta_dram BW)
//      + C 2 P / (eta_compute peak_s8) f_route
// and a prefill of n tokens takes n 2 P / (eta_prefill share peak_route) + F_att(n) /
// (eta_attention peak_bf16) seconds (choice.cpp attention_seconds, linear_prefill): W(C) the
// weights C rows read (an MoE's routed experts as concurrent rows, routed independently, add them:
// DECISIONS 65), b_kv the full layers' KV bytes a token, s a lane's recurrent state (read and
// written), b_ring a sliding ring's bytes a token, P the active parameters (plan_facts.cpp: the
// layers a token runs and the output head), BW the board's DRAM rate, peak the generation row's
// tensor rate times SMs times the reference clock (core/generation.h), F_att(n) the attention flops
// of the prompt over itself (full layers over every earlier token, sliding ones over the window),
// share an MoE chunk's share of the saturated rate (kMoeChunkShare; 1 for a dense model). k_kv and
// f_route are what a KV codec's read and the exact route cost on a generation beyond their bytes
// and flops.
//
// Fitted (a one-off fit, 2026-10-23) on 49 decode and 15 prefill points of Qwen3.5-9B
// Q4_K_M, Qwen3.8-27B UD-IQ3_XXS / UD-Q4_K_XL and Qwen3.6-35B-A3B UD-IQ3_XXS / UD-Q4_K_M on the
// RTX 2080 Ti, 4070 Ti, 4090 and 5070 Ti (run_calib.sh, run_sw.sh, docs/performance/runs):
// decode 5.2 % rms (worst 15.5 %). The prefill: refitted 2026-10-27 with its attention term
// (tools/fits/prefill/fit_prefill.py on tools/fits/data/prefill/rows.json: 82 points, Qwen3.5
// 9B, Qwen3.8 27B, Gemma 4 12B / 26B-A4B / 31B, Qwen3.6 35B-A3B at ~2K / 7K / 21K-token prompts on
// the RTX 2080 Ti, 3060, 4060 Ti, 4070 Ti, 4090, 5070 Ti, 5090, and the 22K points of
// tests/fixtures/choice/speed_measured.json): from 7K tokens on, dense 6.4 % rms (worst 18.7 %),
// MoE 8.3 % (18.9 %); a request's fixed time (10-190 ms: HTTP, a decode step) is not modeled, so at
// 2K the estimate runs up to 30 % above a measured prompt rate. The Quadro GV100 (Volta) is left
// out: its Gemma 4 attention (heads of 512) runs 4 times slower than its Qwen one, the two
// disagree.
//
// Accuracy. KLD against the exact reference (--activations exact, BF16 KV, FP32 state) on the
// fixed corpus (ninferno-perplexity --quick, eval/corpora/perplexity-1m), one term per switch;
// the switches' terms combine as the root of the sum of their squares (the product default
// measured 0.0040, the root sum square of its terms 0.0044, their plain sum 0.0067); the
// quantization's own term adds on top (its combination with them is not measured).
//
// The trade. One number, kAccuracyWeight: a configuration's worth is -ln(T) - lambda KLD, T the
// seconds of the request mix (DECISIONS 73): the geometric mean of a short request (kRequestPrompt
// tokens in, kRequestAnswer out) and a long one (the asked context less the answer, up to
// kLongPrompt, in), weighted by the benchmark's request counts (kMixShortRequests,
// kMixLongRequests). Pricing the short request alone put the decode at a depth of 2304 tokens
// whatever context the user asked, and the KV and state codecs, which cost bytes in proportion to
// the depth, lost to BF16 where an asked 32K context made them win (#507). lambda 25 makes 0.001
// KLD worth 2.5 % of the request's time: where two configurations cost about the same, the more
// accurate wins; where one is much faster, it wins. The exact route (0.0040 KLD better than the
// product default on 9B) thus wins only where it costs under about 11 % of a request's time (it
// costs 26 % on the RTX 4070 Ti, 38 % on the 5070 Ti at 2048 + 512 tokens). At lambda 50 the 4070
// Ti's two were within 0.01 of each other: no clear "about the same".

#include "core/cost_constants.h"
#include "ninferno/types.h"
#include "ops/generic/route_cost_constants.h"
#include "ops/qwen4_qsa/prompt_paths.h"
#include "ops/softmax_attention/dense/causal_cache/prompt/schedule.h"

#include <cstdint>
#include <string_view>

namespace ninferno::product::choice {

// The activation route a configuration's linears take (the peak its compute runs at).
enum class Route : std::uint8_t {
    Int8, // --activations fast or int8 on integer weights (every GGUF format: AllowA8)
    Bf16, // --activations exact, or weights with no int8 route
    Fp4,  // --activations fast on NVFP4 weights where FP4 runs natively (W4A4)
};

[[nodiscard]] constexpr std::string_view route_name(Route route) noexcept {
    return route == Route::Int8 ? "int8" : route == Route::Bf16 ? "bf16" : "fp4";
}

// ---- Speed.

// Decode (2026-10-28; an MoE's since 2026-10-30, DECISIONS 65). The fitted share of the int8
// peak a step's flops reached (kDenseDecode) is replaced by measured per-generation efficiencies of
// the kernels a step runs. A step of C rows at context n reads
//   W + C (n b_kv k_kv + 2 s + min(n, window) b_ring)
// bytes (W the weights it reads: every layer and the output head, not the input table a token
// gathers one row of, nor the MTP layers or own drafter plain decode leaves; of an MoE's routed banks,
// the share of its experts the C rows route to) and takes
//   t(C) = W / (eta_rows(C) BW) + C (n b_kv k_kv + 2 s + min(n, window) b_ring) / (eta_dram BW)
//          + N_gemv t_gemv + N_small(C) t_small,
// and no less than its rows' flops at the prefill route's rate (a wide batch is compute-bound).
// N_gemv and N_small(C) are the kernels the family's graph launches a step (kDecodeLaunches, nsys
// counts, facts of the graph); t_gemv and t_small what one costs beyond its bytes (kKernelCost, the
// census's measured residual); eta_rows(C) the share of the DRAM rate C rows' weight reads reach on
// the weight class's routes (kRowsEta, measured). Measured against tests/fixtures/choice/
// decode_measured.json (Qwen3.5-9B Q4_K_M and Q8_0, Gemma 4 12B Q4_K_M, 1/2/4/8 streams, seven cards,
// master f68eca34, 2026-10-31; first master 03afc418, 2026-10-28) and the census
// tests/fixtures/choice/decode_census.json (likewise; the RTX 4070 Ti's rows and the IQ4 rows of 28.10);
// tools/fits/speed_model/fit_decode.py derives every row from the two.
// The share of the DRAM rate a weight read long enough to saturate it reaches: per kernel 0.946-0.952
// on GDDR6, 6X and 7 (nsys census of Qwen3.5-9B decode, 28.10: RTX 4090, 4070 Ti, 4060 Ti, 5070 Ti;
// its R8 GEMVs and the Q6_K output head). Volta's row: the Quadro GV100's HBM2 with ECC tops out at
// 660 of its 870 GB/s (PR #168's census, one card): the share its reads reach.
struct DramEta {
    std::string_view generation;
    double eta;
    int cards;
};
inline constexpr double kDramEta = 0.946;
inline constexpr DramEta kDramEtaOf[] = {{"volta", 660.0 / 870.0, 1}};

// The weight class of a quantization: which decode routes its weights take.
enum class WeightClass : std::uint8_t {
    KQuant, // ggml's K-quant mixes (Q4_K, Q5_K, Q6_K, with Q8_0 and 16-bit tensors: Q4_K_M ... Q6_K,
            // UD-Q4_K_XL, UD-Q5_K_XL): R8 at one row, ggml's vec kernel at 2-4, register MMA / MMQ at 5-8
    Q8,     // Q8_0 (q8_g32_fp16): R8 at every width
    IQ4,    // ggml's IQ4_XS / IQ4_NL mixes (with Q4_K/Q5_K/Q8_0 tensors): R8 at one row, vec / MMQ beyond
    Other,  // a format whose decode routes no census measured (other codebook IQ*, Q4_0/Q4_1, Q2_K,
            // Q3_K, FP4): its speed is transferred (the K-quants' rows) and it decides nothing
};

// The kernels a family's decode graph launches a step, by weight class, at 1, 2-4 and 5-8 rows
// (nsys, master f68eca34, 2026-10-31; another size of the family scales them by its layers): the weight-reading
// ones (R8, register MMA, ggml's vec and MMQ, the output head) and the small ones (norms, the mixers'
// control, convolution and recurrent update, attention, the activations' quantize ahead of a vec or
// MMQ call, sampling). One row: Qwen3.5-9B 145 + 167 = 312 (9.75 a layer), its Q8_0 177 + 191 = 368
// (11.5), Gemma 4 12B 213 + 249 = 462 (9.6), the same on every card. At 2-8 rows Ada's counts (the
// reference generation's routes; the 5-8-row K-quant routes launch 167-215 small kernels by card).
// Once a step, not a layer (the census's positions outside the layers): the output head's GEMV, and
// the input gather, the final norm and the sampling (Qwen 3.5: the scatter, top-k, sample, copy and
// finite check, 7; Gemma 4 also its embedding scale, logit soft-cap and two scalar sets, 9). Another
// size of the family scales only the rest by its layers. The MoE rows (nsys, master 289a63af, RTX 5070
// Ti, 60 decode steps of one row): Qwen3.6-35B-A3B UD-Q3_K_S 311 + 267 = 578 a step (the router,
// select, combine and the routed banks' two calls a layer; the Gated DeltaNet layers' projections
// read weights too), gpt-oss-20b MXFP4 97 + 199 = 296; the graph's count in the lab tunes (spec-tune
// graph_kernels) is the same, 577 and 295; Gemma 4 26B-A4B UD-Q4_K_M (RTX 4090, master 4c5b8165)
// 181 + 219 = 400 (its dense MLP beside the experts in every layer). At 2-8 rows the one-row count
// (not measured). A family or
// class without a row takes the family's K-quant row, else the family's other row, else Qwen 3.5's
// (transferred).
struct DecodeLaunches {
    std::string_view family;
    WeightClass weights;
    double layers;   // the census model's
    double gemv;     // the weight-reading kernels a step (the same at every row count)
    double small[3]; // the small ones at 1, 2-4 and 5-8 rows
    double fixed_gemv;  // of them once a step (the output head)
    double fixed_small; // of the small ones once a step (gather, final norm, sampling)
    bool moe = false;   // an MoE's graph (router, select, combine): its family's every quantization
};

inline constexpr DecodeLaunches kDecodeLaunches[] = {
    {"qwen3_5_text", WeightClass::KQuant, 32, 145, {167, 295, 215}, 1, 7},
    {"qwen3_5_text", WeightClass::Q8, 32, 177, {191, 367, 368}, 1, 7},
    {"gemma4_text", WeightClass::KQuant, 48, 213, {249, 557, 345}, 1, 9},
    {"qwen3_5_moe_text", WeightClass::Other, 40, 311, {267, 267, 267}, 1, 6, true},
    {"moe_decoder", WeightClass::Other, 24, 97, {199, 199, 199}, 1, 6, true},
    {"gemma4_text", WeightClass::Other, 30, 181, {219, 219, 219}, 1, 9, true},
    // Inkling 2 (nsys, master 5fe54a69, RTX 4090, Inkling-2-Mini UD-Q4_K_M, 255 decode steps of one
    // row, then of four and of eight): 785 + 1162 = 1947 a step, 40.6 a visit of its looped
    // schedule. The row's layers are the 48 visits a token makes of its 24 layers
    // (ModelFacts::revisit_share scales a model's layers to its visits). A visit's 13 projections,
    // its router and two bank calls read weights; its depth mixes (two kernels each), four
    // convolutions, norms, the loop's controls, the attention with its join, prepare and append
    // are the small ones. Eight rows add the router's short-route kernel a visit (43). The fused
    // controller norms and message pairs (#2093, #2096, #1900) and the embedding with its norm
    // (#1986) took 313 of the small ones out of the captured step. Joining the static K/V filter
    // and preparation saves one kernel on 40 sliding visits at one and four rows (#2541), and the
    // gate in the join of the split attention one a visit at one, four and eight (#2545). So does
    // writing the cache's rows from the preparation (#2557), and mixing messages and attention
    // together two on each of 24 visits (#2562). Combining routed experts directly into the
    // feed-forward filter removes one more on each of the 48 visits.
    {"inkling2_text", WeightClass::Other, 48, 785, {617, 617, 700}, 1, 10, true},
    {"qwen3_5_text", WeightClass::IQ4, 32, 161, {167, 295, 167}, 1, 7}, // RTX 4060 Ti's census
};

// What a kernel costs a step beyond its bytes, by generation: the census's measured residual, one
// row, the three models (decode_census.json): a weight-reading kernel's time less its weights at
// kDramEta, a small one's less the state and KV bytes it reads, the mean over every kernel of the
// class. Where the census explains it: Ada's plain R8 projections 1.5 us
// (launch_node_seconds("ada"): the same t0 sits in this residual; not yet split) of launch and ramp
// plus the graph's 0.29 us gap (the median 1.9-2.2 us); the SwiGLU and residual epilogues 2.2-6 us
// and the Q8_0 R8 on the 4090 3.5 us raise the mean to 2.35; its norms 1.7-1.9 us (four times their
// bytes), the attention at a short context 6.6. Blackwell's PDL hides the plain projections' launch
// (0.2 us median: their weights are read during the norm) but not the epilogues', and its small
// kernels carry the prefetch. Turing: a weight-reading kernel 7.2-11.2 us beyond its bytes (the
// three models' means), one card. A row of one card prices only its own boards' estimate (marked
// transferred; no decision reads it: the choice prices on a reference card's generation; DECISIONS
// 60); a generation without a row takes Ada's (transferred). Ampere (RTX 3060, one card): a
// weight-reading kernel 3.1-5.8 us, no PDL, no Ada L2. Volta (Quadro GV100, one card): its own row,
// a weight-reading kernel's from Q8_0 alone (its K-quants: kWeightSmRate, DECISIONS 72).
// What the per-kernel residual holds, against the launch facts per architecture (#613 PR-8b,
// core/launch_facts.h; on paper, no value moves: PR-8e prices it from the table): a graph node
// (node_ns, gb20x's with PDL) plus the dispatch ramp of a decode GEMV's grid of about 1024 CTAs
// (floor_ns_1024 - floor_ns_1; measured without PDL, so on gb20x PDL may hide part of it), and the
// rest named, not yet counted: the first loads' DRAM latency per round of resident CTAs, the drain
// and the epilogue. These are the probe's facts; the paragraph above holds the census-fitted t0
// (launch_node_seconds) these replace in PR-8e.
//   ada    2.35 us = node 0.50 + ramp 0.68 + rest 1.17
//   gb20x  1.90 us = node 0.29 (PDL) + ramp 0.39 + rest 1.21 (RTX 5090's probe)
//   ga10x  4.72 us = node 0.57 + ramp 0.66 + rest 3.50
//   turing 8.56 us = node 0.69 + ramp 0.53 + rest 7.34
//   volta  6.37 us = node 0.95 + ramp 1.52 + rest 3.90
// The launch is half the residual on Ada, a third on gb20x, a quarter on GA10x and under a fifth on
// Turing: beyond Ada the rest, not the launch, is the term to count (L0 x rounds + drain, from the
// kernels' facts).
// The launch share is priced from the launch facts of the card's own architecture (#613 PR-8e,
// choice.cpp kernel_cost_seconds): the row's census residual less its census cards' launch share
// (node, and for a weight-reading kernel the dispatch ramp of its ~1024-CTA grid) plus the card's.
// A card of the census cards' architecture (major.minor below), or of one without launch facts,
// takes the row as measured.
struct KernelCost {
    std::string_view generation;
    double gemv;  // seconds a weight-reading kernel beyond its bytes
    double small; // seconds a small kernel beyond its bytes
    int cards;
    int major = 0, minor = 0; // the census cards' architecture
};

inline constexpr KernelCost kKernelCost[] = {
    {"ada", 2.35e-6, 1.94e-6, 3, 8, 9},    // RTX 4060 Ti, 4070 Ti (its census of 28.10), 4090
    {"gb20x", 1.90e-6, 2.29e-6, 2, 12, 0}, // RTX 5070 Ti, 5090
    {"ga10x", 4.72e-6, 2.55e-6, 1, 8, 6},  // RTX 3060
    {"turing", 8.56e-6, 4.30e-6, 1, 7, 5}, // RTX 2080 Ti
    // Quadro GV100 (thchk.sh, a cool board; its census less the node trace's 2.7-3.7 us a kernel):
    // a weight-reading kernel from Q8_0 alone (its K-quants' residual is their SM-bound decode,
    // kWeightSmRate), a small one from the three models.
    {"volta", 6.37e-6, 5.06e-6, 1, 7, 0},
};

// What a kernel costs a step beyond its bytes on a card of compute capability major.minor
// (choice.cpp, #613 PR-8e): `row` as measured on its census cards' architecture, or where either
// architecture has no launch facts; elsewhere the row less its census cards' launch share plus the
// card's own, and `*rebased` (when given) is set true: the price was not measured on this
// architecture, so the caller marks its estimate transferred (#997).
[[nodiscard]] double kernel_cost_seconds(const KernelCost& row, int major, int minor, bool gemv,
                                         bool* rebased = nullptr);

// The share of the DRAM rate C rows' weight reads reach on a weight class's routes (C = 1: kDramEta;
// linear in log2 C between points; beyond the last, the last's): measured, the mean over the class's
// models and the generation's cards, the launches at kDecodeLaunches and kKernelCost. Ada K-quants
// 0.88-0.92 / 0.85-0.89 / 0.74-0.85 at 2 / 4 / 8 rows (Gemma 4's shapes the lowest), Q8 0.92-0.95 /
// 0.90-0.93 / 0.84-0.89; Blackwell K-quants 0.92-0.93 / 0.78-0.81 / 0.71-0.81. Turing: one card;
// Volta: its Q8_0 only (its K-quants: kWeightSmRate), one card. A
// class without rows (WeightClass::Other) takes the K-quants' and is marked transferred.
struct RowsEta {
    std::string_view generation;
    WeightClass weights;
    double rows;
    double eta;
    int cards;
};
inline constexpr RowsEta kRowsEta[] = {
    {"ada", WeightClass::KQuant, 2, 0.906, 3},    {"ada", WeightClass::KQuant, 4, 0.875, 3},
    {"ada", WeightClass::KQuant, 8, 0.797, 3},    {"ada", WeightClass::Q8, 2, 0.936, 3},
    {"ada", WeightClass::Q8, 4, 0.915, 3},        {"ada", WeightClass::Q8, 8, 0.869, 3},
    {"ada", WeightClass::IQ4, 2, 0.925, 2},       {"ada", WeightClass::IQ4, 4, 0.881, 2},
    {"ada", WeightClass::IQ4, 8, 0.824, 2}, // RTX 4060 Ti, 4070 Ti: IQ4_XS, IQ4_NL
    {"gb20x", WeightClass::KQuant, 2, 0.924, 2},  {"gb20x", WeightClass::KQuant, 4, 0.795, 2},
    {"gb20x", WeightClass::KQuant, 8, 0.757, 2},  {"gb20x", WeightClass::Q8, 2, 0.951, 2},
    {"gb20x", WeightClass::Q8, 4, 0.913, 2},      {"gb20x", WeightClass::Q8, 8, 0.869, 2},
    {"ga10x", WeightClass::KQuant, 2, 0.891, 1},  {"ga10x", WeightClass::KQuant, 4, 0.770, 1},
    {"ga10x", WeightClass::KQuant, 8, 0.762, 1},  {"ga10x", WeightClass::Q8, 2, 0.936, 1},
    {"ga10x", WeightClass::Q8, 4, 0.903, 1},      {"ga10x", WeightClass::Q8, 8, 0.790, 1},
    {"turing", WeightClass::KQuant, 2, 0.870, 1}, {"turing", WeightClass::KQuant, 4, 0.721, 1},
    {"turing", WeightClass::KQuant, 8, 0.691, 1}, {"turing", WeightClass::Q8, 2, 0.942, 1},
    {"turing", WeightClass::Q8, 4, 0.881, 1},     {"turing", WeightClass::Q8, 8, 0.678, 1},
    // Quadro GV100's Q8_0 (in kDramEta's units: rows_eta scales them by its HBM2's 660 / 870).
    {"volta", WeightClass::Q8, 2, 0.952, 1},      {"volta", WeightClass::Q8, 4, 0.871, 1},
    {"volta", WeightClass::Q8, 8, 0.730, 1},
};

// A weight class whose decode routes the SMs bound below the DRAM rate (DECISIONS 72): its reads at
// C rows take the longer of their time at the DRAM rate and at SMs x clock x these bytes a SM-clock
// (the reference clock; linear in log2 C between points, the last's beyond). Volta has no int8 MMA:
// its K-quants decode on the SMs at every width (R8's dp4a at one row, ggml's vector kernel at 2-4,
// the HMMA tiles from five), while its Q8_0 reads hold 92 % of the HBM2's 660 GB/s (kRowsEta). The
// Quadro GV100's census of one row (80 SMs, 1627 MHz reference): Qwen3.5 9B Q4_K_M's weight-reading
// kernels 527 GB/s (4.05 B a SM-clock), Gemma 4 12B's 523, its Q8_0's 607; per kernel R8's Q4_K
// 86 % of the 660, its Q6_K 69 % (more decode a byte). The rows: the cool decode steps less the
// rows' own bytes and the launches (fit_decode.py), Qwen3.5 9B and Gemma 4 12B Q4_K_M, one card
// (an estimate only: Volta has no kReferenceCards row). A class without its own row on a generation
// with a K-quant row takes it (transferred), unless kRowsEta prices the class there.
struct WeightSmRate {
    std::string_view generation;
    WeightClass weights;
    double rows;
    double bytes_per_sm_clock;
    int cards;
};
inline constexpr WeightSmRate kWeightSmRate[] = {
    {"volta", WeightClass::KQuant, 1, 4.41, 1}, {"volta", WeightClass::KQuant, 2, 3.90, 1},
    {"volta", WeightClass::KQuant, 4, 3.15, 1}, {"volta", WeightClass::KQuant, 8, 2.45, 1},
};

// A named linear of one row on R8 (its tuned T = 1 schedule) issues more warp instructions a byte the
// fewer bits a weight its format keeps (a codebook lookup and sign or grid unpack for 32 values of 1.5-3.4
// bits): its read takes the longer of its time at the DRAM rate and its instructions at SMs x reference
// clock x the generation's issue rate (kR8IssueRate; the launch apart: kKernelCost). The counts:
// ncu smsp__inst_executed.sum of each card's fastest T = 1 schedule on a 16384 x 5120 store (route-tune
// --a8-candidates, master 75b7209e, 2026-11-06), the mean of the generation's cards. Ada's R8 holds the
// DRAM rate in every format once the launch is apart (RTX 4060 Ti, 4070 Ti, 4090; IQ1_S at most 1.08 x
// its DRAM time): no row. IQ1_M (no R8 instance timed), IQ4 and the 4- to 8-bit formats (at the DRAM rate
// on every card but the RTX 5090's IQ4_XS): none.
struct R8DecodeIssue {
    std::string_view generation;
    std::string_view format;
    double bits;              // bits a weight of the format
    double warp_inst_per_kib; // warp instructions a KiB of weights
};
inline constexpr R8DecodeIssue kR8DecodeIssue[] = {
    {"ga10x", "ggml_iq1_s", 1.5625, 815},   {"ga10x", "ggml_iq2_xxs", 2.0625, 657},
    {"ga10x", "ggml_iq2_xs", 2.3125, 705},  {"ga10x", "ggml_iq2_s", 2.5625, 682},
    {"ga10x", "ggml_iq3_xxs", 3.0625, 542}, {"ga10x", "ggml_iq3_s", 3.4375, 555},
    {"ga10x", "ggml_q2_k", 2.625, 498},     {"ga10x", "ggml_q3_k", 3.4375, 584},
};
// Warp instructions a SM-clock (reference clock) where kR8DecodeIssue's instructions bound the read:
// the mean over the formats and cards whose kernel time less the launch exceeds 1.08 x its DRAM time,
// RTX 3090 2.97 and 3060 2.77 (a format 2.45-3.44; IQ2_XXS's kernel +4 % and +1 %). Not a law yet where
// the boards disagree: Blackwell's RTX 5090 1.92 and 5070 Ti 2.43 (with the mean, the 5070 Ti's IQ2_XXS
// +42 %), Turing's one card a format 1.75-2.85 (its IQ2_XXS +17 %); there the reads stay at the DRAM
// rate (the RTX 5090's IQ1_S and IQ2 1.4-1.9 x their DRAM time, the 2080 Ti's 1.6-1.9 x: open).
struct R8IssueRate {
    std::string_view generation;
    double warp_inst_per_sm_clock;
    int cards; // < 2: an estimate (transferred)
};
inline constexpr R8IssueRate kR8IssueRate[] = {
    {"ga10x", 2.87, 2},
};

// The kernel a routed layer's grouped stage runs at a decode width (ops/moe MoeStageKernel, as the
// op's route query answers it: runtime::PlanExpertKernel). Unknown: not asked, or no answer.
enum class ExpertKernel : std::uint8_t { Unknown, R8, RegisterMma, W4a8, VoltaHmma };

// An MoE's routed banks at C concurrent rows (DECISIONS 65): the experts any of the rows routes to,
// each for a row or two, many small reads apart from the dense GEMVs kRowsEta measures. Their share
// of the DRAM rate (C = 1: kDramEta; linear in log2 C between points; beyond the last, the last's):
// the MoE step rows of speed_measured.json (the server's windows of exactly C rows, eight different
// tasks) less every other term of the step, the mean over the generation's cards and quantizations
// (tools/fits/speed_model/fit_moe_decode.py). A generation without rows takes Ada's (transferred).
//
// Each row is keyed by the kernels the measured steps' routed stages ran (#616 step 7): what the
// MoE op's route query answers for those layers at 2-8 rows on those boards (ops/moe
// moe_route_query; the plan goldens tests/ops/moe_plan_golden: decode-r8, R8 on the gate/up bank,
// the register MMA on the down bank, for the Q4_K, Q3_K and IQ3_XXS gate/up banks over Q6_K, Q4_K
// and IQ4_XS downs on the RTX 4090, 4060 Ti, 5070 Ti and 5090; the 5070 Ti's IQ2_S layers of
// UD-IQ3_XXS take the gb206 table's R8 gate/up over the register-MMA down from T = 2). One kernel
// pair only, so the rows do not tell the pairs apart: within it the share still falls with the
// rows (the rows key stays), and a step whose layers the op runs on another pair (both stages on
// the register MMA above the R8 limit, an FP4-element bank from five rows, --activations exact;
// both on R8 in a route-table band; W4A8; Volta's HMMA) takes its generation's measured pair,
// transferred: no step of that pair was measured, and no share is derived for it here.
struct MoeRoutedEta {
    std::string_view generation;
    ExpertKernel gate_up; // the kernels the measured steps' routed stages ran
    ExpertKernel down;
    double rows;
    double eta;
    int cards;
};

inline constexpr MoeRoutedEta kMoeRoutedEta[] = {
    // Ada: RTX 4090 (UD-Q4_K_M, UD-Q3_K_S), 4060 Ti (UD-Q3_K_S, 7 rows its most: no 8-row point).
    {"ada", ExpertKernel::R8, ExpertKernel::RegisterMma, 2, 0.926, 2},
    {"ada", ExpertKernel::R8, ExpertKernel::RegisterMma, 4, 0.909, 2},
    {"ada", ExpertKernel::R8, ExpertKernel::RegisterMma, 8, 0.803, 1},
    // Blackwell: RTX 5070 Ti (UD-IQ3_XXS, UD-Q3_K_S), 5090 (UD-Q3_K_S).
    {"gb20x", ExpertKernel::R8, ExpertKernel::RegisterMma, 2, 0.918, 2},
    {"gb20x", ExpertKernel::R8, ExpertKernel::RegisterMma, 4, 0.740, 2},
    {"gb20x", ExpertKernel::R8, ExpertKernel::RegisterMma, 8, 0.634, 2},
};

// The model's measured error on a generation's dense decode estimate: the rms of ln(predicted /
// measured) over decode_measured.json's rows of the generation's cards under the rows above
// (derived, not tuned: ninferno_choice_test recomputes it). Two quantizations whose worths (-ln T -
// lambda KLD) differ by less are a tie: the lower KLD wins (DECISIONS 60). `cards`: the lab cards
// whose rows it is the rms over; a decision's resolution decides only on two or more
// (resolution_of), the rule every lab constant that decides follows (AGENTS.md).
struct PredictionError {
    std::string_view generation;
    double rms;
    int cards;
    std::string_view card_names;
};

inline constexpr PredictionError kDecodePredictionError[] = {
    {"ada", 0.0226, 3, "RTX 4060 Ti, RTX 4070 Ti, RTX 4090"},
    {"gb20x", 0.0170, 2, "RTX 5070 Ti, RTX 5090"}};

// The resolution of a decision on a generation with no kDecodePredictionError row (#618 step 3),
// by the direction of the carry: lender kTransferGeneration, target the board's generation. Derived
// from decode_measured.json: the rms of ln(predicted / measured) over every short-context row (not
// marked long) of the target's cards, priced as if the card were of kTransferGeneration (its rows,
// the board's own bytes rate, SMs and clock). Volta's row also carries Ada's route and ISA pricing
// (no int8 MMA, HBM2), which is part of its error. ninferno_choice_test recomputes each row
// (transferred_resolution); they are never pooled into one mean.
//
// The measurement: plain decode per stream, the server's timings, 1/2/4/8 streams decoding 256
// tokens each from short prompts (--spec none --no-prefix-reuse), Qwen3.5-9B Q4_K_M and Q8_0 and
// Gemma 4 12B Q4_K_M, master f68eca34 (2026-10-31; the Quadro GV100's points cool, DECISIONS 72):
// 12 points of ONE lab card per target (`cards`, `card`). Its basis is that of a
// route_rules.h Basis::ScaledFromOneBoard rule: one board's measured residual stands for its
// generation's other boards, no second board was measured. So no row here decides: a one-card
// resolution only widens the band (resolution_of takes it no narrower than the Own band its
// estimates are carried from) and never widens a decision: a comparison that rests on it is
// resolved at that Own floor only (Resolution::decides and floor, resolve_within_resolution).
// Widening alone would not be conservative: a wider band lets a slower, more accurate candidate
// displace the best worth. Nor would falling back to the best worth: the estimates are
// indistinguishable at least within the Own floor, and a pick below it would rest on a one-card
// point estimate. A row decides once it rests on two cards of the target.
struct TransferredError {
    std::string_view target;
    double rms;
    int cards;
    std::string_view card;
};

inline constexpr TransferredError kTransferredDecodeError[] = {
    {"ga10x", 0.0786, 1, "RTX 3060"},
    {"turing", 0.2151, 1, "RTX 2080 Ti"},
    {"volta", 0.5447, 1, "Quadro GV100"}};

// The largest of the measured carries above.
constexpr double largest_transferred_decode_error() noexcept {
    double largest = 0;
    for (const TransferredError& e : kTransferredDecodeError) {
        largest = e.rms > largest ? e.rms : largest;
    }
    return largest;
}

// An assumed worst case: the largest measured carry (all of them Ada onto older generations). No
// measured row bounds a carry onto a newer architecture or below Volta (Pascal); it is a label, not
// a bound. A board whose compute capability has no generation row (rows lent forward, and the lent
// rows of Hopper and GB100) takes it, and so do the known generations with no row of their own
// (ga100, thor), and a
// generation with its own error whose compared estimates are Transferred (a weight class or a row
// measured on fewer than two of its cards: no carry onto those was measured). Basis: an assumption
// over one-card rows; it never decides (resolution_of).
inline constexpr double kUnmeasuredCarryDecodeError = largest_transferred_decode_error();

// A row per generation (core/generation.h's names) and kind; a generation without its own row
// takes kTransferGeneration's, marked as a transfer (its prefill: a generation's with the same BF16
// tensor rate per SM where one has rows, choice.cpp prefill_stand_in).
inline constexpr std::string_view kTransferGeneration = "ada";

struct PrefillEta {
    bool moe;
    std::string_view generation;
    Route route;
    double eta;
    int cards; // lab cards it rests on: one card prices its own boards' estimate, marked transferred
};

// The linears' share of the route's peak (fit_prefill.py). The exact rows (BF16) were fitted on 9B
// at a 22K prompt without the attention term; they keep that fit's time with attention now apart.
// Turing's BF16 row kept that time against the attention's former 0.069 (of the fitted 1536): with
// the census's attention row below it prices an exact prefill too fast at long prompts until a 22K
// point refits it. Turing's BF16 rows (this one and its attention row) are written against the
// generation row's spec 512 since #781: the fitted-1536 figures times 3, the same times.
inline constexpr PrefillEta kPrefillEta[] = {
    // Turing's int8 row: the nsys census of one Qwen3.5-9B Q4_K_M prefill on the RTX 2080 Ti
    // (2026-10-29, master 03afc418, 2K and 8K prompts: the step less its attention kernel, 0.182 /
    // 0.187; one card). The facts behind it against the RTX 4070 Ti's 0.29 (the same census there;
    // Ada's row is 0.306): ggml's MMQ runs the same launch on both (256 threads, 255 registers,
    // 57.8 KB shared: one block, 8 warps a SM) yet takes 1.9x the SM-clocks per operation on
    // Turing: its dequantize and scale
    // math run on the CUDA cores, 64 FP32/INT32 lanes a SM on Turing against 128 on Ampere and Ada
    // (x0.5), and the 2080 Ti sustains ~1.9 GHz against its 1.545 GHz boost while Ada's run ~4 %
    // above theirs (x1.21): 0.175 from the facts, 0.185 measured. The former 0.241 (fitted at 22K
    // with attention apart) put a 2K prefill 27 % fast (the user kit, #210).
    {false, "turing", Route::Int8, 0.185, 1},
    {false, "turing", Route::Bf16, 0.219, 1}, // RTX 2080 Ti, 9B exact (stale: see above; 0.073
                                              // of the fitted 1536 before #781)
    // Volta's int8 route is not Turing's: without an int8 MMA its prefill linears dequantize each
    // chunk's weights to FP16 (decode_rows_kernel) and multiply them on the HMMA tiles (CUTLASS
    // sm70, the m8n8k4 FP16 MMA: 1024 operations a SM-clock at FP32 accumulation, the row below
    // relative to Volta's 1536 in the generation row), where the Turing row it took before (MMQ on
    // the int8 MMA) put the Quadro GV100's 2048-token prefill 22 .. 28 % slow (user kits, master
    // 59933708). The census of the GV100's prefill (nsys of the server, 962 / 1912 / 2862-token
    // prompts twice, master 59933708; kernel time without the attention kernels and the tail
    // calls, against Volta's 1536 at the board's 1627 MHz boost): Qwen3.5-9B Q4_K_M 0.235, Gemma 4
    // 12B Q4_K_M 0.261 (the CUTLASS kernel alone at 0.70 of the HMMA rate at the 1.28 GHz the
    // board holds at its power limit). One card: transferred.
    // Its exact route has no row: the int8 row times Turing's exact-to-int8 ratio (unmeasured; the
    // BF16 row carried in Volta's BF16 unit, choice.cpp carried_eta).
    {false, "volta", Route::Int8, 0.248, 1},
    {false, "ada", Route::Int8, 0.306, 3},   // RTX 4060 Ti, 4070 Ti, 4090: 9B, 27B, Gemma 12B, 31B
    {false, "ada", Route::Bf16, 0.317, 1},   // RTX 4070 Ti, 9B exact
    {false, "gb20x", Route::Int8, 0.324, 2}, // RTX 5070 Ti, 5090: 9B, 27B, Gemma 12B
    {false, "ga10x", Route::Int8, 0.363, 1}, // RTX 3060: 9B, Gemma 12B (one card)
    {true, "ada", Route::Int8, 0.210, 2},    // RTX 4060 Ti, 4090: Gemma 26B-A4B, 35B-A3B
    {true, "gb20x", Route::Int8, 0.205, 2},  // RTX 5070 Ti, 5090: Gemma 26B-A4B, 35B-A3B
};

// The linears' share of the BF16 peak of a prompt under exact activations where the 16-bit ring
// takes them (sm_80 and later, DECISIONS 399): fit_prefill.py --exact on rows_exact.json, prompts
// of 2K to 24K tokens, 114 points on eight cards, attention priced by kPrefillAttentionEta.
// kPrefillEta's BF16 rows are the register tiles', which took twice the time, and still price what
// `fast` leaves in 16 bits. An MoE's is the saturated rate, as there. The models of a row lie 7 to
// 17 % apart (rms; DECISIONS 406), and Q8 files and an NVFP4 MoE were not measured: they keep
// kPrefillEta's.
enum class ExactPrefill : std::uint8_t { Dense, Nvfp4, Moe };

struct PrefillExactEta {
    std::string_view generation;
    ExactPrefill kind;
    double eta;
    int cards; // as PrefillEta::cards
};

inline constexpr PrefillExactEta kPrefillExactEta[] = {
    {"ada", ExactPrefill::Dense, 0.713, 4},   // RTX 4060 Ti, 4070 Ti, 4070 Ti SUPER, 4090
    {"ada", ExactPrefill::Moe, 0.460, 4},     // the same
    {"ada", ExactPrefill::Nvfp4, 0.476, 1},   // RTX 4070 Ti SUPER: Gemma 4 12B
    {"ga10x", ExactPrefill::Dense, 0.822, 2}, // RTX 3060, 3090
    {"ga10x", ExactPrefill::Moe, 0.566, 2},   // the same
    {"ga10x", ExactPrefill::Nvfp4, 0.513, 1}, // RTX 3060: Qwen3.5 9B
    {"gb20x", ExactPrefill::Dense, 0.757, 2}, // RTX 5070 Ti, 5090
    {"gb20x", ExactPrefill::Moe, 0.532, 1},   // RTX 5070 Ti
};

// The prefill estimate's measured error on a generation, for a caller to show beside it (#618 step
// 11), never a decision's: the rms and the worst of predicted / measured - 1 of the dense model's
// prefill on the fast (int8) route over tests/fixtures/choice/prefill_measured.json's rows of the
// generation's cards at prompts of kPrefillErrorFromPrompt .. kPrefillErrorToPrompt tokens (Qwen3.5
// 9B, Gemma 4 12B, Qwen3.5 4B; derived, not tuned: ninferno_choice_test recomputes each row in
// prefills_by_format, as kDecodePredictionError's), over the rows whose estimate is Own. Only a
// generation with such rows on two or more lab cards has a row: Ada today. Blackwell's estimates
// there are Transferred (a prefill row of one card), ga10x and Turing rest on one card each,
// Volta's rows have their own guard. An MoE's prefill, the exact route, an estimate that is not
// Own, a shorter prompt (a request's fixed time is not modeled: up to 30 % above a measured rate at
// 2K) or a longer one: no error stated.
struct PrefillPredictionError {
    std::string_view generation;
    double rms;
    double worst;
    int cards;
};

inline constexpr PrefillPredictionError kPrefillPredictionError[] = {
    {"ada", 0.0495, 0.158, 3}, // RTX 4060 Ti, 4070 Ti, 4090: 70 points
};
// The shortest and the longest prompt of the fixture's rows the error is over (its 41K and 82K
// rows have their own guard).
inline constexpr std::uint32_t kPrefillErrorFromPrompt = 3122;
inline constexpr std::uint32_t kPrefillErrorToPrompt   = 21928;

// A dense model's int8 route on Q8 weights prefills on the generic int8 tiles (the W4A8 kernel's
// Q8 codec, ops/generic q8_prefill_a8), not ggml's MMQ that kPrefillEta's int8 rows measured. Since
// the 64-token tiles run token-major (PR #249) a tile no longer streams its weights from DRAM once
// per 64 tokens and the call is bound by the tile's own work (DECISIONS 67): a 64 x 64 tile takes
// c0 + K c1 SM-clocks, c1 about 12 clocks a K step on every generation with an int8 MMA (decoding
// the weights on the CUDA cores, a third of the tensor peak), c0 the tile's start. A linear of hidden
// width K then reaches 2 x 64 x 64 / ((c0 / K + c1) x the s8 rate) of the int8 peak (choice.cpp
// tiles_eta, at the model's own hidden width): Ada c0 3352, c1 12.15 clocks (the RTX 4090's nsys
// census), Blackwell 1226, 11.62 (the RTX 5070 Ti's), Ampere its RTX 3060's c1 12.5 with Ada's c0
// (one card, transferred). At K 4096 that is 0.308 / 0.336 / 0.300; measured (sm_bench.py prefill,
// master f8d4399d, Qwen3.5-9B Q8_0 at 3K-14K prompts, attention apart): RTX 4060 Ti 0.325, 4070 Ti
// 0.317, 4090 0.301, 5070 Ti 0.357.
// Turing's int8 tile is another kernel without a clock count: its row keeps the share fitted on the
// master 03afc418 points (one card, transferred; within 4 % of the RTX 2080 Ti's points after
// PR #249, which rose 1.11x), and a generation without an int8 MMA keeps its int8 row (Volta).
struct TilesEta {
    std::string_view generation;
    double c0, c1; // the tile's start and K step, SM-clocks (0: no clock count, `eta` stands)
    double eta;    // the measured share where there is no clock count
    int cards;
};
inline constexpr TilesEta kPrefillTilesEta[] = {{"ada", 3352, 12.15, 0, 3},
                                                {"gb20x", 1226, 11.62, 0, 2},
                                                {"ga10x", 3352, 12.5, 0, 1},
                                                {"turing", 0, 0, 0.147, 1}};

// A prefill linear's tile (DECISIONS 66): a CTA of 64 tokens (an MoE expert's: a job of up to 64 of
// its slots) x 64 output rows, the whole K deep, takes c0 + K c1 SM-clocks (the card's reference
// clock gives the seconds); a call runs in rounds of them (TileCost::resident). From the census of one
// ~1.8K-token prompt (nsys, the RTX 4090 without PDL at 2520 MHz, the RTX 5070 Ti at 2452 MHz on a
// lab build with pdl::supported() false): Qwen3.6-35B-A3B's and gpt-oss-20b's calls. The int8
// tile's K step is about 12 SM-clocks on every generation that has the int8 MMA (Ada 12.1, the RTX
// 4070 Ti 12.8, Ampere's RTX 3060 12.5, Blackwell 11.6: decoding the weights on the CUDA cores
// bounds it, a third of the tensor peak), so Ampere takes Ada's int8 row.
enum class TileKernel : std::uint8_t {
    Int8, // the int8 tiles: w4a8_kernel, moe_w4a8_kernel (Q4_K, Q8_0, MXFP4 converted on Ada)
    A16,  // the 16-bit register MMA of an MoE's IQ3 banks in fragment layout
    Mx,   // the block-scaled kind::mxf8f6f4 MMA of MXFP4 banks (sm_120a)
    Fp16, // the FP16 tile of Q4_K, Q5_K and NVFP4 experts on sm_86 and sm_89 (moe_wide.cu)
};
// A SM holds `resident` of a kernel's CTAs at once (its registers and shared memory against the SM's:
// the int8 tiles' 128 threads at 177-255 registers and 40 KB on Ampere, Ada and Blackwell, and Ada's
// 16-bit register MMA's at 255 registers and 1-2 KB, two;
// Turing's 64 KB of shared memory, one), so a grid runs in rounds of SMs x resident CTAs, each round
// `resident` tiles' time: the RTX 5090's N 4096 calls at a 1024-token chunk (1024 CTAs) take 4 rounds
// of 340, 8 tiles' time, not 6.02 waves of 170 (DECISIONS 66): the last round's 4 CTAs, one a SM, took
// a whole round, a tile alone on a SM no faster than two sharing it. A row without a read keeps one.
// A grid of no more CTAs than SMs runs one a SM, alone: it takes kLoneTile tiles' time, between the
// one a tile's c0 + K c1 gives (read on two CTAs sharing a SM, each at half its rate) and the round's
// two. Read on Qwen3.5 9B's Gated DeltaNet b/a projection (16 CTAs, K 4096; the census's 48 calls a
// prompt) against its tile's time: RTX 4090 27.5 / 21.1 us, 4060 Ti 28.4 / 21.0, 4070 Ti 26.1 /
// 20.4, RTX 3060 39.3 / 30.7, 5070 Ti 25.5 / 19.9, 5090 27.1 / 20.3: 1.28-1.35 on three generations.
inline constexpr double kLoneTile = 1.3;

// The FP16 tile of 256 rows (DECISIONS 447): calls of 1,024 tokens at four depths, Inkling 2 Mini's
// and Qwen3.6-35B-A3B's UD-Q4_K_M, in whole prompts and a bench (RTX 3090; RTX 4090 and 4070 Ti
// SUPER): -17 .. +12 %, Ada's less 3 % for what whole prompts took on an RTX 4090. The real jobs
// are emptier than the bound it is priced by.
struct TileCost {
    std::string_view generation;
    TileKernel kernel;
    double c0, c1; // SM-clocks a tile, and a K step
    int cards;     // the cards whose census reads it (one: its boards' estimate only)
    int resident;  // CTAs a SM holds at once
    int rows = 64; // output rows of a tile
};

inline constexpr TileCost kTileCost[] = {
    {"ada", TileKernel::Int8, 3352, 12.15, 3, 2},
    {"ga10x", TileKernel::Int8, 3352, 12.5, 1, 2},
    {"gb20x", TileKernel::Int8, 1226, 11.62, 1, 2},
    {"ada", TileKernel::A16, 2344, 17.9, 1, 2},
    {"gb20x", TileKernel::A16, 785, 14.96, 1, 1},
    {"gb20x", TileKernel::Mx, 1226, 8.34, 1, 1},
    {"ada", TileKernel::Fp16, 1900, 36.7, 2, 1, 256},
    {"ga10x", TileKernel::Fp16, 2076, 34.1, 1, 1, 256},
    {"gb20x", TileKernel::Fp16, 1900, 38.0, 1, 1, 256},
};

// The wide tile of the prefill calls (ops/generic/generic_wide.cuh; DECISIONS 135): `clocks` of
// what the grid's own law gives (wide_clocks), and the launch before it copies the activation at
// `copy` of the DRAM's rate. `copy` is from the calls of 256 to 1,024 tokens of the law's own data
// (tools/fits/data/wide_tile/plans.csv), a row the mean of its generation's boards. Those calls
// ask for 0.87, 0.94 and 0.92 of the clocks, whole prompts for more (prefill_wide_measured.json's
// Q4_K files, the mean of the boards again): one after another the FP16 products meet a board's
// power limit, and an RTX 4090 runs a prompt at 2,430 MHz that ggml's kernel ran at 2,730.
struct WideTileCost {
    std::string_view generation;
    double clocks, copy;
    int cards;
};

inline constexpr WideTileCost kWideTileCost[] = {
    {"ga10x", 0.97, 0.65, 2}, {"ada", 1.02, 1.0, 4}, {"gb20x", 1.01, 1.1, 2}};
// The clocks of a format whose codes are not nibbles, of Q4_K's: more to load and to decode. The
// same prompts, Q5_K, Q6_K and Q8_0 against Q4_K of one model on one board.
inline constexpr double kWideOtherFormat = 1.06;

// clang-format off
// ggml's matrix kernel (MMQ, mul_mat_q) on a dense model's K-quant linears where it takes their
// prefill (measured::mmq_prefill_pays; DECISIONS 69): a call runs kMmqSliceTokens tokens at a time;
// a tile is 128 weight rows x 128 tokens over the whole K (one CTA a SM, 256 threads at 254
// registers), a slice's grid ceil(N / 128) x ceil(t / 128) tiles. A grid that fills its last wave to
// 90 % runs a tile a CTA in rounds of SMs; else stream-k: the SMs share the tiles' K steps evenly and
// a fixup kernel adds the split tiles (ggml mmq.cuh). A tile takes c0 + K c1 SM-clocks, c1 by the
// weights' format (its block's decode: Q3_K's high-bit mask and 6-bit scales cost as much as Q6_K's
// six bits): read on Qwen3.5 9B's Q3_K_M, Q4_K_M (the MTP file), Q5_K_M and Q6_K 7K-token prompts
// (nsys, the calls by format and grid against the GGUF's tensor types), each generation's cards
// together; checked on its Q4_K_S, which they were not read on:
//   Ada (RTX 4060 Ti, the 4070 Ti)  c0 2000, Q4_K 42.75, Q5_K 45.25, Q6_K 50.75: -5 .. +3 %, Q4_K_S -3 .. +8 %
//   Ampere (RTX 3060)               c0 4000, 41.5, 43.5, 48.75: -1 .. +1 %, Q4_K_S 0 %
//   Turing (RTX 2080 Ti)            c0 0, 71.75, 74.5, 77.75: -8 .. +4 %, Q4_K_S -2 .. +2 %
//   Blackwell (RTX 5090, stream-k)  c0 3000, 45.5, 49.5, 59: -7 .. +7 %, Q4_K_S -5 .. +7 %
// (Q3_K read as Q6_K: Ada 51.5, Ampere 49.25, Turing 91.75, Blackwell 60.5; its mixes are not a
// K-quant class here, DECISIONS 69.) A mix's tiles take its label's format (Q4_K_M: Q4_K), its bits
// a weight past that format's moving them toward Q6_K's (the mixes raise ffn_down, attn_v and the
// like to Q5_K / Q6_K; the bits are the whole file's, its token table and head among them). A slice
// of t tokens takes the column tile the kernel's table does (core/mmq_columns.h): 16, 32, 64 or 128
// with the fewest tiles; where the generation row says mmq_work_tiles (GA10x: RTX 3060 and 3090,
// Ada: RTX 4070 Ti and 4090, GB20x: RTX 5090) 16, 32, 64, 80, 96 or 128 with the least work. A J-column tile's K step is
// mmq_columns::step_share(J, mmq_tile_fixed) = f + (1 - f) J / 128 of a 128-column one: f = 0.43
// (the RTX 4060 Ti's 64-column Q4_K tiles: 0.716) where the row has none of its own, 0.20 on GA10x
// and Ada, 0.10 on GB20x (DECISIONS 74). On Turing (the RTX 2080 Ti's grid, DECISIONS 78) the
// same widths take the launch they run: the longest CTA's units at the 128-column K step x the
// law's unit share (mmq_columns::unit_share), and where the launch splits tiles the fixup's bytes
// and its launch (the c1 above stay the census's).
// clang-format on
struct MmqTileCost {
    std::string_view generation;
    double c0;
    double q4, q5, q6; // SM-clocks a K step of a 128-column tile, by format
    double q3;         // Q3_K's (a Q3_K mix's calls in the census; 0: not read). The W4A8 row's: a
                       // round of two 64 x 64 tiles a SM (kW4a8Q3kTile), not a 128-column tile
    double iq4xs;      // IQ4_XS's (an IQ4_XS file's calls in the census; 0: not read)
    int cards;
    // Q4_1's (32-value blocks, an f16 scale and min; 0: not read) and the cards it was read on:
    // Gemma 4 31B Q4_1's 2013-token prefill (nsys, 06.11), predicted beforehand within 10 % of
    // Q4_K's (its block decodes as Q4_K's without the 6-bit scale unpacking): RTX 4090 41.5
    // (Q4_K 42.75; at Q4_K's step the law x0.98 of the census), RTX 3090 42.3 (41.5; x1.02).
    double q41    = 0;
    int q41_cards = 0;
};
inline constexpr MmqTileCost kMmqTileCost[] = {{"ada", 2000, 42.75, 45.25, 50.75, 51.5, 38.3, 2, 41.5, 1},
                                               {"ga10x", 4000, 41.5, 43.5, 48.75, 49.25, 36.6, 1, 42.3, 1},
                                               {"turing", 0, 71.75, 74.5, 77.75, 91.75, 59.6, 1},
                                               {"gb20x", 3000, 45.5, 49.5, 59, 60.5, 42.9, 1}};
// The codebook IQ formats' K steps on the same tile (a linear the GGUF names in one of them; else
// not read: the share), by generation. Read on Qwen3.8 27B's UD-IQ3_XXS and UD-IQ2_XXS 2052-token
// prefills on the RTX 3090 (nsys, 07.11, mul_mat_q by its ggml type against the GGUF's tensor types), each format's
// time a weight against IQ4_XS's (36.6) in the same calls' shapes; the two files agree within 3 %
// (IQ2_XXS 37.2 / 37.0 ms a G weight, IQ1_S 42.8 / 41.8, IQ2_S 48.8 / 48.0, IQ2_XS 49.0 / 48.9,
// IQ3_XXS 39.2 / 38.8; IQ3_S 39.5, read in the IQ3_XXS file only), Q3_K's at 48.6 against its 49.25. Predicted beforehand at Q3_K's (49.25 +-
// 15 %, IQ3_XXS) and 45 (IQ2_XXS): IQ3_XXS's grid-table decode is cheaper than Q3_K's masks, a miss.
struct MmqIqStep {
    std::string_view generation;
    std::string_view format; // the GGUF tensor format (LinearShape::format)
    double step;
    int cards;
};

inline constexpr MmqIqStep kMmqIqStep[] = {
    {"ga10x", "ggml_iq3_xxs", 40.7, 1},
    {"ga10x", "ggml_iq3_s", 41.2, 1},
    {"ga10x", "ggml_iq2_xxs", 38.7, 1},
    {"ga10x", "ggml_iq2_xs", 51.1, 1},
    {"ga10x", "ggml_iq2_s", 50.5, 1},
    {"ga10x", "ggml_iq1_s", 44.1, 1},
    // The RTX 4090's census of the same files (stream-k: its fixups counted with their calls),
    // IQ4_XS at 38.3 (15.69 ms a G weight): IQ2_XXS 16.43 / 16.21, IQ1_S 18.1 / 18.27, IQ2_S 21.57
    // / 21.36, IQ2_XS 21.18 / 21.9, IQ3_XXS 17.29 / 17.4, IQ3_S 18.08 (one file); Q3_K's 51.0
    // against its 51.5.
    {"ada", "ggml_iq3_xxs", 42.3, 1},
    {"ada", "ggml_iq3_s", 44.1, 1},
    {"ada", "ggml_iq2_xxs", 39.8, 1},
    {"ada", "ggml_iq2_xs", 52.6, 1},
    {"ada", "ggml_iq2_s", 52.4, 1},
    {"ada", "ggml_iq1_s", 44.4, 1},
};
// Where MMQ does not pay (measured::kMmqPrefillPays: the RTX 5070 Ti as the 5060 Ti) a dense
// K-quant prefills on the W4A8 tiles (generic_select.cpp: Q4_K and Q6_K the producer-warp 128 x 64
// tile on Blackwell, w4a8_ws_wins; Q5_K the classic 128 x 64): a tile is 128 tokens x 64 weight
// rows (a gated pair's 32 gate and 32 up rows) over the whole K, one CTA a SM (86-92 KiB, 61 KiB
// with 256 threads), a call's grid ceil(N / 64) x ceil(t / 128) tiles in rounds of SMs, the
// activations' quantization and the epilogue the small kernels'. Read on the RTX 5070 Ti's census
// of Qwen3.5 9B's Q4_K_M, Q4_K_S, Q5_K_M and Q6_K at 7K tokens (the calls by format and grid, as
// MMQ's), c0 within a few K step: Q4_K 23, Q5_K 28, Q6_K 29.5 SM-clocks a K step (the K-4096 and
// K-12288 calls agree within 2 %) — a 128 x 128 MMQ tile's on the RTX 5090 per element (45.5 = 2
// x 22.75 for Q4_K).
inline constexpr MmqTileCost kW4a8KquantCost[] = {{"gb20x", 0, 23, 28, 29.5, 37.4, 20.2, 1}};
inline constexpr double kW4a8KquantTokens = 128;
inline constexpr double kW4a8KquantRows   = 64;
// Q3_K there runs the classic tile (W4a8Q3K, W4a8Schedule<64, 64, 2, 2>): 64 tokens x 64 weight rows,
// 128 threads at 185 registers and 40 KiB, two CTAs a SM; a grid of ceil(N / 64) x ceil(t / 64)
// tiles in rounds of 2 x SMs, a round 37.4 SM-clocks a K step (`q3` above: the RTX 5070 Ti's census
// of Qwen3.5 9B's Q3_K_M at 7K, its three grids' rounds within 3 %: 62.2 .. 64.3 us at K 4096).
inline constexpr double kW4a8Q3kTile     = 64;
inline constexpr double kW4a8Q3kResident = 2;
inline constexpr double kMmqSliceTokens = 512; // generic_ggml_internal.h kMmqPrefillSlice
inline constexpr double kMmqMinTokens =
    17; // the prefill band's first token (generic_select.cpp: MMQ from the band; not the op's own
        // kMmqMinTokens, 5, the verify-width floor in generic_gemm.h)
inline constexpr double kMmqTile        = 128;
// Beside the tiles, every grid quantizes its input to q8_1 (a 16-bit element read, 1.125 bytes
// written: a gated pair's two grids each, the census's quantize calls one a grid) and the epilogue
// turns the FP32 output into 16 bits (4 bytes read, 2 written; a gated pair's SwiGLU writes one row
// of the two), at the DRAM rate (the census: RTX 3060, 2080 Ti and 5090 within 8 %; Ada's L2 holds
// part of them). The small kernels' passes (kSmallKernelCost, read on the int8 route) also count
// that route's one quantization an input, which MMQ does not run: not taken out. A stream-k call's
// fixup reads and writes a tile's FP32 partial a SM. Counted, not fitted (#613 PR-8c): the input's
// bytes are the selector's own count of ggml's quantizer (route_cost::kQuantMmqBytesPerValue: 2 B
// of BF16 read and one 144-byte block_q8_1_mmq written a 128 values, ggml_mmq.cu static_asserts
// it), the output's the tiles' FP32 element read and the call's 16-bit element written. The FP32
// plane the tiles write is inside the kernel's residual (kKernelCost) until the shared MMQ term
// prices it (#613 PR-5).
inline constexpr double kMmqInputBytes =
    ops::detail::generic::route_cost::kQuantMmqBytesPerValue.value(); // an input element, a grid
inline constexpr double kMmqOutputBytes  = sizeof(float);             // read, an output element
inline constexpr double kMmqWrittenBytes = 2; // written, a 16-bit element of the call's output
static_assert(kMmqInputBytes == 3.125, "PR-8c re-tags the count: the value stays");

// A prefill's small kernels (DECISIONS 66, the census of Qwen3.5 9B Q8_0's 1819-token prompt outside
// its linears, attention and tail calls, seven cards). The Gated DeltaNet's chunked scan is a count
// of SM-clocks a token and state element (12.6 M elements over its 24 layers): RTX 4060 Ti 0.049,
// 4070 Ti 0.064, 4090 0.062; RTX 5070 Ti 0.040, 5090 0.057; RTX 3060 0.051; Turing's scan has no
// tensor path, the RTX 2080 Ti 0.196. The rest (the norms, the activations' quantization, the
// convolution, the gates) is bytes a token, layer and element of the hidden width over the DRAM
// rate: some 15 passes over a 16-bit row, 30 bytes (RTX 4060 Ti 27, 4070 Ti 26, 4090 30, 5070 Ti 33,
// 5090 35), where a chunk's row of activations (1024 x 8 KB) stays in the L2 of 24-96 MB; Ampere's
// 3-6 MB L2 writes it out and reads it back, twice the bytes (the RTX 3060's 61); Turing's kernels
// besides (the RTX 2080 Ti's 88). One card a generation: transferred.
struct SmallKernelCost {
    std::string_view generation;
    double scan_clocks;  // SM-clocks a token and recurrent state element
    double pass_bytes;   // bytes a token, layer and element of the hidden width
    int cards;
};
inline constexpr SmallKernelCost kSmallKernelCost[] = {
    {"ada", 0.058, 30, 3}, {"gb20x", 0.048, 30, 2}, {"ga10x", 0.051, 60, 1}, {"turing", 0.196, 88, 1},
    // The Quadro GV100's census of Qwen3.5 9B Q8_0 at 7K tokens (DECISIONS 70): the scan's chunk
    // recurrence and its preparation 267 ms, the rest (the convolution, norms, gates, the a / b
    // projections on R8, conversions) 80 ms.
    {"volta", 0.381, 56, 1}};

// Volta's dense prefill (generic_volta_cutlass.cu, DECISIONS 70): a call casts its activation to FP16,
// decodes its weight rows to FP16 in chunks of kVoltaChunkBytes (gate and up rows together), multiplies
// each chunk on CUTLASS's sm_70 GEMM (128 x 128 x 32 tiles of tokens x weight rows, two CTAs a SM,
// rounds of SMs x 2 each two tiles' time) and stores through its epilogue (FP32 in, 16 bits out; a
// gated pair's SwiGLU reads both halves, a single plain projection of the hidden width is stored by
// the GEMM itself). Read on the Quadro GV100's census of Qwen3.5 9B's Q8_0, Q6_K and Q4_K_M (the MTP
// file) at 7K tokens: a tile's K step 52.4 SM-clocks (the GEMM's calls -4 .. 0 %, format-blind: one
// GEMM for every format); a weight element's decode Q8_0 0.69, Q4_K 0.99, Q5_K 1.11, Q6_K 0.94
// SM-clocks (-2 .. +1 %: the K-quants' decode is compute, Q8_0's near its bytes); the cast (4 bytes an
// input element) and the epilogue (6, a SwiGLU pair 10 an output) at the DRAM rate (they ran at 0.75
// of it: -21 .. -27 % on a tenth of the time). One card: transferred.
struct VoltaPrefillCost {
    double tile_step;              // SM-clocks a K step of a 128 x 128 tile
    double q8, q4k, q5k, q6k;      // SM-clocks a weight element's decode
    int cards;
};
inline constexpr VoltaPrefillCost kVoltaPrefillCost{52.4, 0.69, 0.99, 1.11, 0.94, 1};
inline constexpr double kVoltaChunkBytes =
    4096.0 * 17408 * 2; // generic_volta_cutlass_sizes.cpp kChunkWeightBytes
// A tiled format's call (Q8_0, Q4_K, Q5_K: their own tile beside the copy) takes the copy from this
// many tokens, or at any width on a board of this much DRAM (generic_select.cpp volta_copy_pays); a
// shorter call on a slower board runs the tile, not read: the share prices it.
inline constexpr double kVoltaCutlassMinTokens = 17; // volta_cutlass_takes: the prefill band
inline constexpr double kVoltaCopyMinTokens   = 256;   // kVoltaTileMaxTokens
inline constexpr double kVoltaCopyMinDramBps  = 870e9 / 1.13; // kVoltaCopyMinDramGbps

// An MoE's expert grid: the host launches the bound on the jobs (ops/moe max_jobs: a job is an
// expert's run of up to kExpertJobSlots of the chunk's slots, token x pick; at most one partial job
// an expert), ceil(slots / 64) + min(slots, experts) rows of tiles, before the routing is known.
// These are the jobs and the tile of a chunk that gives an expert more than 32 slots, on a board
// but Turing's: narrower tiles run a shorter one (moe.cpp w4a8_columns, DECISIONS 195) in 0.6 to
// 0.97 of the time this prices.
inline constexpr double kExpertJobSlots = 64; // ops/moe kJobColumns

// The prompt kernel of Qwen 3.5's full layers (ops/softmax_attention
// causal_cache/prompt/kernel.cuh, sm_80 on, a head width of 256, every KV format): a call costs
// what the schedule that the kernel itself runs it by says (prompt/schedule.h
// causal_prompt_schedule), in the time of a sweep's CTA over 2048 keys, 128 query rows: `cta`
// SM-clocks (tools/fits/prefill/fit_prompt_attention.py fits them with the schedule and prints a
// board's errors; DECISIONS 146, 375, 378, 379).
struct AttentionPromptCost {
    std::string_view generation;
    KvCacheStorage kv;
    double cta; // SM-clocks
    int cards;
};

inline constexpr AttentionPromptCost kAttentionPromptCost[] = {
    {"ada", KvCacheStorage::BFloat16, 378000, 4},
    {"ga10x", KvCacheStorage::BFloat16, 376000, 2},
    {"gb20x", KvCacheStorage::BFloat16, 334000, 2},
    {"ada", KvCacheStorage::Int8Group64, 343000, 4},
    {"ga10x", KvCacheStorage::Int8Group64, 334000, 2},
    {"gb20x", KvCacheStorage::Int8Group64, 318000, 2},
    {"ada", KvCacheStorage::Fp8E4M3Row256, 312000, 4},
    {"ga10x", KvCacheStorage::Fp8E4M3Row256, 450000, 2},
    {"gb20x", KvCacheStorage::Fp8E4M3Row256, 292000, 2},
    {"ada", KvCacheStorage::Nvfp4Group16, 440000, 4},
    {"ga10x", KvCacheStorage::Nvfp4Group16, 452000, 2},
    {"gb20x", KvCacheStorage::Nvfp4Group16, 364000, 2},
    {"ada", KvCacheStorage::Fp8KeyNvfp4Value, 335000, 4},
    {"ga10x", KvCacheStorage::Fp8KeyNvfp4Value, 481000, 2},
    {"gb20x", KvCacheStorage::Fp8KeyNvfp4Value, 282000, 2}};
inline constexpr double kAttentionPromptHeadDim = 256;
inline constexpr int kAttentionPromptKvHeads    = 4; // of a model whose KV heads are not known

// Qwen4's sparse attention past the keys that a row selects whole (ops/qwen4_qsa/prompt_paths.h:
// the kernel of a call and the keys that a row of it goes through; DECISIONS 348), in keys of the
// prompt kernel above: a key that a row sees costs `seen` of them, one it chose `chosen`, the same
// on every board and generation (tools/fits/prefill/fit_qwen4_prompt.py). `mask`: the prompt kernel
// behind the selection's mask; `own`: a kernel that reads chosen keys alone, INT8's a row's own,
// BF16's those of two rows. FP8's of eight rows multiplies in BF16 (kQwen4UnionKey of BF16's keys).
struct Qwen4PromptCost {
    KvCacheStorage kv;
    double seen, chosen; // behind the mask
    double own;
};

inline constexpr Qwen4PromptCost kQwen4PromptCost[] = {
    {KvCacheStorage::BFloat16, 1.73, 0.92, 6.68},
    {KvCacheStorage::Int8Group64, 0, 0, 3.49},
    {KvCacheStorage::Fp8E4M3Row256, 1.25, 1.25, 0}};
inline constexpr double kQwen4UnionKey = 2.90;
// Six neighbouring rows of a text choose 2.3 to 2.8 times the keys of one (DECISIONS 142): n rows
// n to this power, where rows that choose far apart, as the fit's do, share next to none.
inline constexpr double kQwen4UnionGrowth = 0.52;
// Turing has neither the prompt kernel nor INT8's row kernel: BF16 rows go through every key behind
// the mask, INT8's and FP8's through those of eight rows. Its BF16 kernel's own SM-clocks a query
// row and key without a mask (RTX 2080 Ti, the same bench), which the figures above then multiply.
inline constexpr double kQwen4TuringKeyClocks = 4.0;
inline constexpr int kQwen4PromptHeads = 16; // Qwen3.8-Flash-Next's 24 run other kernels, not read

// Gemma 4's attention kernel (ops/softmax_attention/gemma4, BF16 or FP8 planes; DECISIONS 68). A CTA
// is a row block of one KV head: 32 packed rows, 32 / group tokens (block_rows / G), the grid one
// block more than the rows need, issued longest first within a head. The sliding layers' D=256
// tile holds two CTAs a SM (40 KiB; Volta 44 with its scratch), over at most the window's keys; the full layers' D=512 tile
// (group 16: the 12B; a group-8 model's full layers from 1024 tokens take the wide tile, not read)
// one (80 KiB), over every key before its rows; where the generation chains (GenerationRow::
// attention_chain) a full layer's grid that fills its last wave under 90 % runs persistent, its work
// spread over the SMs. A CTA takes `sliding` / `full` SM-clocks a key, sharing its SM as it runs.
// Read on Gemma 4 12B Q4_K_M's 7K and 21K prompts (nsys, a layer's median a 1024-token chunk; the
// RTX 5090 on a lab build without PDL): RTX 4060 Ti 186 / 250 (sliding -3 .. +3 %, full -6 .. +8 %),
// RTX 3060 180 / 255 (-2 .. 0 %, -8 .. +7 %), RTX 5070 Ti and 5090 157 / 222 (-8 .. +7 %, -13 .. +9
// %); RTX 2080 Ti 430 / 575 (sliding -9 .. +4 %: its first chunk the -9 %, two CTAs a SM as on the
// others; full -2 .. +5 %; one card); Quadro GV100 615 / 805 (sliding -16 .. +3 %: its first chunk the
// -16 %, two CTAs a SM by registers and shared memory; full -1 .. +1 %; one card). A short last chunk whose last round holds one CTA a SM runs
// faster than this deals it (+14 .. +80 % there: the lone CTA of kLoneTile, not modelled here).
struct GemmaAttentionCost {
    std::string_view generation;
    double sliding, full; // SM-clocks a key of a CTA
    int cards;
};
inline constexpr double kGemmaChainMinTokens = 16; // gemma4/launch.h kGemma4DecodeMaxTokens: no chain
inline constexpr GemmaAttentionCost kGemmaAttentionCost[] = {
    {"ada", 186, 250, 1}, {"ga10x", 180, 255, 1}, {"gb20x", 157, 222, 2}, {"turing", 430, 575, 1},
    {"volta", 615, 805, 1}};

// Gemma 4's prompt kernels over one-byte rows under fast activations (gemma4/prompt.cuh from sm_89
// on, DECISIONS 139, 155 and 170; gemma4/prompt_int8.cuh on RTX 20 and 30, DECISIONS 144 and 360),
// their CTAs dealt as the launch deals them (gemma4/prompt_cut.h). An SM of full work gives each of
// its CTAs `start` SM-clocks and `key` a key, for the heads of 256 (sliding) and of 512 (full). A
// CTA of the first fills half of an SM and takes `lone` times that with nothing beside it. Of the
// second a sweep takes `turn` more for every key block after its first. A CTA of 16 rows has an SM
// to itself and takes `narrow` times the clocks of one of 64; `pairs`: two of the sliding layer's
// share an SM as the wide ones do (Turing's hold one tile). No call is shorter than the reads of
// its keys and values, once each at kGemmaPromptDramShare of the DRAM's rate: a few tokens over
// many KV heads are. fit_gemma_prompt.py.
struct GemmaPromptCost {
    std::string_view generation;
    double sliding_start, sliding_key, sliding_lone, sliding_narrow;
    double full_start, full_key, full_turn, full_narrow;
    int cards;
    bool pairs = false;
};

inline constexpr double kGemmaPromptLaunchSeconds   = 5e-6;
inline constexpr double kGemmaPromptDramShare       = 0.9;
inline constexpr GemmaPromptCost kGemmaPromptCost[] = {
    {"turing", 21110, 79.8, 1.446, 0.601, 33540, 157.8, 47070, 0.697, 1, true},
    {"ga10x", 8360, 56.0, 1.32, 0.484, 18390, 102.8, 24320, 0.428, 2},
    {"ada", 13350, 75.8, 1.25, 0.354, 19930, 153.3, 31470, 0.355, 3},
    {"gb20x", 14860, 57.9, 1.34, 0.410, 16490, 126.0, 41880, 0.411, 2}};

// The attention a prefill runs over its prompt (choice.cpp attention_seconds: the full layers over
// every earlier token, the sliding ones over the window) reaches this share of the BF16 tensor peak
// (fit_prefill.py, the same points; Volta's BF16 rate is the fitted aggregate, Turing's the spec
// rate of its f16 MMA with FP32 accumulation, core/generation.h).
struct GenerationEta {
    std::string_view generation;
    double eta;
    int cards; // as PrefillEta::cards
};

// Turing's row: the census of the RTX 2080 Ti's prefill (int8_kv_tiled_mma_kernel: 111 ms of a 6.8K
// prompt, 11.5 ms of a 2K one: 0.167 / 0.143 of the fitted 1536, 0.50 / 0.43 of the spec 512 the
// generation row holds since #781; one card; the row: 0.160 then, times 3); the former 0.069 was
// fitted together with the int8 row at 22K and priced the attention 2.4x slow while the linears
// ran fast.
// Volta's row: the same census (Quadro GV100), against the BF16 rate above: Gemma 4 12B's attention
// (gemma4_attention_kernel on the m8n8k4 FP16 MMA, 256- and 512-wide heads) 0.097 at 2863 tokens,
// Qwen3.5-9B's (sm70_d256 split kernels) 0.139. One share cannot hold both; the row takes Gemma's,
// where the attention is the larger part of a prefill (8 % against 2 %: Qwen's 2048-token prefill
// priced 0.6 % slow by it).
inline constexpr GenerationEta kPrefillAttentionEta[] = {{"ada", 0.742, 3},
                                                         {"gb20x", 0.740, 2},
                                                         {"turing", 0.480, 1},
                                                         {"ga10x", 0.497, 1},
                                                         {"volta", 0.100, 1}};

// What the exact route's compute adds to a decode step beyond the fast route's: its rows' flops
// (C 2 P) at this share of the int8 tensor peak, its FP32 state's bytes apart (run_sw.sh, 9B at a
// 22K prompt, against the fast route at the same KV: exact decode 61.7 against 85.3 tok/s on the
// RTX 2080 Ti, 69.9 against 80.6 on the 4070 Ti, 127.9 against 150.2 on the 4090: 4.41, 1.79 and
// 1.11 ms a step, the FP32 state's extra bytes at the old 0.90 DRAM share; at kDramEta the three
// move by under 0.3 %). Ada: the mean of the 4070 Ti's 0.0272 and the 4090's 0.0214.
struct RouteEta {
    std::string_view generation;
    double eta;
};

inline constexpr RouteEta kExactComputeEta[] = {{"turing", 0.0165}, {"ada", 0.0243}};

// What reading a KV codec costs over its bytes where the DRAM bounds it: its read rate against
// INT8's on the same card (the reference codec, priced at kDramEta), the codec's bytes those of
// plan_kv_bytes_per_token. `cards`: the lab cards the row rests on; a codec the worth decides on a
// generation rests on two (kv_decides; a row of one only prices the estimate).
// The rows are fitted on one token's call of Qwen3.5's geometry (16 heads over 4) over 8K to 64K
// tokens: what a further token takes (tools/fits/kv_read/fit_kv_read.py prints them a board;
// DECISIONS 140). Every codec reads at 89 .. 96 % of the DRAM's rate on every Ampere, Ada and
// Blackwell board, but Ampere's FP8 and K8V4, which the SMs bound, as Turing's bind every codec: a
// codec with a row in kKvSmRate is priced by its row here at the geometries that have none there.
// Two boards more than 6 % apart (the two-card tolerance) count as one.
// kv_decides reads any kKvSmRate row of the generation and codec as "SM-bound there": a family
// whose read of the codec is DRAM-bound on the generation needs a row of its own before its factor
// can decide.
struct KvReadFactor {
    std::string_view generation;
    KvCacheStorage kv;
    double factor;
    int cards;
};

inline constexpr KvReadFactor kKvReadFactor[] = {
    {"volta", KvCacheStorage::BFloat16, 1.065, 1},
    {"turing", KvCacheStorage::BFloat16, 1.34, 1},
    {"turing", KvCacheStorage::Fp8E4M3Row256, 2.37, 1},
    {"turing", KvCacheStorage::Fp8KeyNvfp4Value, 3.03, 1},
    {"turing", KvCacheStorage::Nvfp4Group16, 4.06, 1},
    {"ga10x", KvCacheStorage::BFloat16, 0.991, 2},
    {"ga10x", KvCacheStorage::Fp8E4M3Row256, 1.29, 2},
    {"ga10x", KvCacheStorage::Fp8KeyNvfp4Value, 1.69, 1},
    {"ga10x", KvCacheStorage::Nvfp4Group16, 1.003, 2},
    {"ada", KvCacheStorage::BFloat16, 0.995, 3},
    {"ada", KvCacheStorage::Fp8E4M3Row256, 0.998, 3},
    {"ada", KvCacheStorage::Fp8KeyNvfp4Value, 0.999, 3},
    {"ada", KvCacheStorage::Nvfp4Group16, 0.999, 3},
    {"gb20x", KvCacheStorage::BFloat16, 0.958, 2},
    {"gb20x", KvCacheStorage::Fp8E4M3Row256, 1.000, 2},
    {"gb20x", KvCacheStorage::Fp8KeyNvfp4Value, 1.005, 2},
    {"gb20x", KvCacheStorage::Nvfp4Group16, 0.965, 1}, // its two boards 6.4 % apart
};

// A decode attention kernel whose KV read the SMs bound below the DRAM rate: the bytes it reads a
// SM-clock (at the board's reference clock), the family's kernel on the generation. A row's KV
// takes the longer of its time at the DRAM rate and at SMs x clock x this, in place of
// kKvReadFactor's codec factor (read on another family's kernel). The rate is per reference clock:
// a board holding another share of its reference clock than the cards it was read on (a
// power-capped one) moves off it. A row of one card feeds the estimate a board shows (transferred),
// never a decision. A row holds for the geometry it was read on (a full layer's head width, query
// and KV heads: the grouped kernels' rows and tiles follow the group); another geometry keeps the
// codec's factor.
//
// Qwen3.5's geometry: one token's call over 8K to 64K tokens, what a further token takes
// (tools/fits/kv_read/fit_kv_read.py; DECISIONS 140). Ampere's K8V4 row counts as one card's: its
// two boards read 7 % apart. NVFP4 reads at the DRAM's rate there, and has rows for the geometry's
// sake: at 16 heads over 2 (Qwen3.5's MoE) the RTX 3090 and 4090 read it at 70 and 83 % of the
// DRAM's rate, so its factor decides at no other. No board showed the bound of its SMs: the rate is
// the fastest seen, the RTX 3060's.
//
// Gemma 4 12B on Turing, from the nsys census of one stream's decode at 7K and 82K (mdcen.sh,
// 2026-10-31, the RTX 2080 Ti: 68 SMs, 1545 MHz reference, 1770 held): its BF16 full layer
// (gemma4_attention_kernel, 512-wide heads) 545 us a call for the 153 MB the 75K tokens between
// add: 281 GB/s, 46 % of the card's 616.
// Gemma 4 12B's 8-bit rows on the RTX 2080 Ti (the int8 row kernel, #619 steps 9-10; g4cen.sh, the
// nsys census of one stream's decode at 8K and 32K, the full layer's per-call time between them
// over the 24576 tokens' rows, 2 x (512 + 2) = 1028 B a token (the planner's vector bytes, as the
// row is priced; the FP32 scale makes it 1032 in memory), 2026-11-18): 256.1 us for 25.3 MB, 98.7
// GB/s (16 % of 616), 0.94 a reference SM-clock, which `--activations exact` keeps; since DECISIONS
// 360 the codes are multiplied as they lie, 509 GB/s and 4.84 between the same two
// (ninferno_gemma4_attention_bench, 2026-12-31). Its BF16 full layer in the same census 185.8 us
// for 50.3 MB, 271 GB/s (2.58, 3.4 % under the 2.67 row above).
//
// Those of RTX 30 at the family's three geometries: a decode call multiplies the codes as they lie
// (DECISIONS 144) and reads at the DRAM's rate, what a further token takes from 8K to 64K tokens
// (ninferno_gemma4_attention_bench, 2026-12-24): RTX 3060 338 to 340 GB/s (94 % of 360), RTX 3090
// 837 to 876 (89 to 94 % of 936). As with NVFP4 above, no board showed the bound of its SMs and the
// rate is the fastest seen, the RTX 3060's. The rows count as one card's on purpose: two would let
// the choice decide the KV codec on ga10x (kv_decides) before Gemma 4 has accuracy terms (#1700).
// What the rows cost a prompt is in kGemmaPromptCost. Under --activations exact the rows are read
// by the kernel that widens every code first (`exact`): the RTX 3090 (the census above at 8K and
// 32K) 615 GB/s, 4.43 a reference SM-clock; the RTX 3060 4.33.
struct KvSmRate {
    std::string_view generation;
    std::string_view family;
    KvCacheStorage kv;
    double head_dim, heads, kv_heads; // a full layer's
    double bytes_per_sm_clock;
    int cards;
    double exact = 0; // under --activations exact, where another kernel reads the rows; 0: the same
};

inline constexpr KvSmRate kKvSmRate[] = {
    // Volta decodes these to FP16 in software, at a tenth to a twenty-fifth of INT8's rate.
    {"volta", "qwen3_5_text", KvCacheStorage::Fp8E4M3Row256, 256, 16, 4, 0.540, 1},
    {"volta", "qwen3_5_text", KvCacheStorage::Fp8KeyNvfp4Value, 256, 16, 4, 0.425, 1},
    {"volta", "qwen3_5_text", KvCacheStorage::Nvfp4Group16, 256, 16, 4, 0.247, 1},
    {"turing", "qwen3_5_text", KvCacheStorage::Int8Group64, 256, 16, 4, 3.98, 1},
    {"turing", "qwen3_5_text", KvCacheStorage::BFloat16, 256, 16, 4, 4.14, 1},
    {"turing", "qwen3_5_text", KvCacheStorage::Fp8E4M3Row256, 256, 16, 4, 2.34, 1},
    {"turing", "qwen3_5_text", KvCacheStorage::Fp8KeyNvfp4Value, 256, 16, 4, 1.83, 1},
    {"turing", "qwen3_5_text", KvCacheStorage::Nvfp4Group16, 256, 16, 4, 1.365, 1},
    {"turing", "gemma4_text", KvCacheStorage::BFloat16, 512, 16, 1, 2.67, 1}, // Gemma 4 12B
    {"turing", "gemma4_text", KvCacheStorage::Fp8E4M3Row256, 512, 16, 1, 4.84, 1,
     0.94}, // its int8 rows
    // The dense family's D128 full layer (16 heads, 4 KV heads; SmolLM3-3B), RTX 2080 Ti (#991
    // item 3): nsys of ninferno-dense bench at 8K and 32K, master d6bb01198, the decode kernel
    // gemma4_volta_decode_tiled_kernel<128, 4> between them over the 24576 tokens' rows. BF16
    // 141.76 us for 50.33 MB (2 x 4 x 128 x 2 B a token), 355 GB/s (58 % of 616: SM-bound); its
    // int8 rows 160.57 us for 25.56 MB (2 x 4 x (128 + 2), the planner's vector bytes), 159 GB/s.
    // The census at e99ce56a3 read 3.41 / 1.53 (1 % apart). One card: the estimate, never a
    // decision.
    {"turing", "dense_decoder", KvCacheStorage::BFloat16, 128, 16, 4, 3.38, 1},
    {"turing", "dense_decoder", KvCacheStorage::Fp8E4M3Row256, 128, 16, 4, 1.515, 1},
    // The Quadro GV100 (80 SMs, 1627 MHz reference; mdcenv.sh, the census at 7K and 82K): Gemma 4
    // 12B's BF16 full layer 707 us a call for 153 MB, 216 GB/s, 25 % of its 870 (Qwen3.5's int8
    // kernel, int8_kv_key_major_kt, reaches 643 GB/s, 97 % of the 660 its HBM2 holds: no row).
    {"volta", "gemma4_text", KvCacheStorage::BFloat16, 512, 16, 1, 1.66, 1},
    {"ga10x", "qwen3_5_text", KvCacheStorage::Fp8E4M3Row256, 256, 16, 4, 5.12, 2},
    {"ga10x", "qwen3_5_text", KvCacheStorage::Fp8KeyNvfp4Value, 256, 16, 4, 3.93, 1},
    {"ga10x", "qwen3_5_text", KvCacheStorage::Nvfp4Group16, 256, 16, 4, 6.93, 2},
    {"ada", "qwen3_5_text", KvCacheStorage::Nvfp4Group16, 256, 16, 4, 6.93, 3},
    {"gb20x", "qwen3_5_text", KvCacheStorage::Nvfp4Group16, 256, 16, 4, 6.93, 1},
    {"ga10x", "gemma4_text", KvCacheStorage::Fp8E4M3Row256, 512, 16, 1, 6.81, 1,
     4.43}, // Gemma 4 12B
    {"ga10x", "gemma4_text", KvCacheStorage::Fp8E4M3Row256, 512, 16, 2, 6.80, 1,
     4.43}, // the 26B-A4B
    {"ga10x", "gemma4_text", KvCacheStorage::Fp8E4M3Row256, 512, 32, 4, 6.84, 1, 4.43}, // the 31B
};

// The prefill chunk. An MoE's prefill grows with the tokens each expert takes from a chunk (chunk x
// experts per token / experts), one curve across models and cards: its share of the saturated rate
// (run_chunk.sh at a 22K prompt, 2026-10-23/24; decode unchanged at every chunk):
//   tokens per expert       8      16     32     64     128
//   Gemma 4 26B, 4070 Ti    -      0.617  0.788  0.939  0.999   (4314 ... 6994 tok/s)
//   Gemma 4 26B, 4090       -      0.664  0.848  0.984  1.0     (8645 ... 13026)
//   Qwen3.6 35B, 4090       0.409  0.625  0.802  0.932  1.0     (6287 ... 15389)
// The mean below; the three within 6 % of it. kPrefillEta's MoE rows are the rate at 128. Past it,
// with the tiles of 128 slots (DECISIONS 421, 439), a 24K prompt over its rate at 128:
//   tokens per expert             96      128     192     256     512
//   Inkling 2 Mini, 5090          -       1.0     -       1.066   1.090   (14655 ... 15983)
//   Inkling 2 Mini, 4090          -       1.0     -       1.055   1.068   (8607 ... 9195)
//   Nemotron 3.5 30B, 5090        1.0     -       1.049   -       -       (19778 ... 20752)
// A dense model's prefill moves under 5 % from 512 tokens on (Gemma 4 12B, Qwen3.8 27B): its chunk
// stays the default.
struct ChunkShare {
    double tokens_per_expert;
    double share;
};

inline constexpr ChunkShare kMoeChunkShare[] = {{8, 0.409}, {16, 0.635},  {32, 0.813}, {64, 0.952},
                                                {128, 1.0}, {256, 1.055}, {512, 1.08}};
// The shares decide an MoE's chunk on the generation they were measured on
// (kMoeChunkCurveGeneration, two cards: RTX 4070 Ti and 4090), on its reference card, by speed
// alone (a chunk has no accuracy term, so the accuracy terms' cards do not hold it). Another
// generation whose own MoE prefill rate rests on two lab cards (kPrefillEta) carries the curve's
// slope unchanged to estimate its best chunk (Choice::chunk_estimate); a generation's rows estimate
// for another, they do not decide (#300), so its pick stays the default until a sweep on its own
// cards verifies the estimate (kMoeChunkVerified below: then it decides).
inline constexpr bool kMoeChunkTwoCards                    = true;
inline constexpr std::string_view kMoeChunkCurveGeneration = "ada";

// The generations whose carried curve a sweep on two of their own cards verified
// (ChunkBasis::VerifiedCurve: it decides, by speed alone). gb20x: #618 step 2 on the RTX 5070 Ti
// and 5090, Qwen3.6-35B-A3B UD-IQ3_XXS and UD-Q3_K_S at ~1.8K and ~21K prompts and
// gemma-4-26B-A4B UD-Q4_K_M at ~1.8K and ~7.8K (the 5090 alone), chunks 1024/2048/4096. The pick
// was the fastest measured, or tied with it, for four of the five model/card pairs; the 5070 Ti's
// Q3_K_S pick (2048) is 9.6 % slower than 4096 at 21K, a miss of the model (#926). 1024 was the
// slowest everywhere (DECISIONS 88).
struct VerifiedChunkCurve {
    std::string_view generation;
    int cards; // the generation's cards the sweep ran on
};

inline constexpr VerifiedChunkCurve kMoeChunkVerified[] = {{"gb20x", 2}};
inline constexpr std::uint32_t kDefaultChunk = 1024;
inline constexpr std::uint32_t kMoeChunks[] = {1024, 2048, 4096};
// Narrower than the default, for the room the smaller working memory gives back: to a drafter that
// has none at the default (DECISIONS 197), to a request's context (216). Down to the narrowest the
// engine prefills in (runtime::kNarrowestAutomaticPrefillChunk).
inline constexpr std::uint32_t kNarrowChunks[] = {512, 256, 128};
// An MoE's narrowest for a longer context: its prompts lose the most, an expert's tokens being
// fewer (Gemma 4 26B on an RTX 3060: 2,600 tok/s at 1024, 1,742 at 256, 1,125 at 128). Below it
// only a drafter without room otherwise takes one, where it still answers the usual request sooner
// than plain decode.
inline constexpr std::uint32_t kMoeNarrowestChunk = 256;

// ---- Accuracy.

enum class Axis : std::uint8_t { Quant, Kv, Ring, State, Activations, Chunk, Drafter };

[[nodiscard]] constexpr std::string_view axis_name(Axis axis) noexcept {
    switch (axis) {
    case Axis::Quant: return "quant";
    case Axis::Kv: return "kv";
    case Axis::Ring: return "ring";
    case Axis::State: return "state";
    case Axis::Activations: return "activations";
    case Axis::Chunk: return "chunk";
    case Axis::Drafter: return "drafter";
    }
    return "?";
}

// One measured switch: its KLD and top-1 agreement against the exact reference
// (ninferno-perplexity --quick: every call a prefill of 17 tokens or more), on `generation` ("": a
// model constant, the same on each generation it was measured on), and the lab cards behind it. A
// term on an axis the worth decides (KV, activations) decides only on two cards (principle 4);
// the coupled storages' terms (state, ring) only price the candidates they follow.
struct KldTerm {
    std::string_view family; // the model_type it was measured on
    Axis axis;
    std::string_view value; // the flag's spelling (--kv-dtype int8, --state-dtype f16, ...)
    std::string_view generation;
    double kld;
    double top1;
    int cards;
    std::string_view source;
};

// The family a model without terms of its own borrows them from, for the estimates shown only (the
// worth never decides on borrowed terms: each family's switches move it differently, Qwen 3.5 MoE's
// INT8 KV costs 3.4 times dense's).
inline constexpr std::string_view kKldDefaultFamily = "qwen3_5_text";
// The family the quantization curve was measured on: the worth weighs the quantizations for it;
// another family the switches decide for keeps the quant rule's largest.
inline constexpr std::string_view kQuantKldFamily = "qwen3_5_text";

inline constexpr KldTerm kKldTerms[] = {
    // Qwen 3.5 dense (Qwen3.5-9B Q4_K_M). The KV codecs: a model constant. RTX 5070 Ti (2026-10-23)
    // and RTX 4070 Ti (2026-10-24), the mean: int8 0.00099 / 0.00092, fp8 0.00300 / 0.00260, k8v4
    // 0.00532 / 0.00535, nvfp4 0.00981 / 0.00983 (within 13 %, the order the same).
    {"qwen3_5_text", Axis::Kv, "int8", "", 0.00095, 0.9914, 2, "Qwen3.5-9B Q4_K_M, RTX 5070 Ti and RTX 4070 Ti"},
    {"qwen3_5_text", Axis::Kv, "fp8", "", 0.00280, 0.9861, 2, "Qwen3.5-9B Q4_K_M, RTX 5070 Ti and RTX 4070 Ti"},
    {"qwen3_5_text", Axis::Kv, "k8v4", "", 0.00534, 0.9777, 2, "Qwen3.5-9B Q4_K_M, RTX 5070 Ti and RTX 4070 Ti"},
    {"qwen3_5_text", Axis::Kv, "nvfp4", "", 0.00982, 0.9710, 2, "Qwen3.5-9B Q4_K_M, RTX 5070 Ti and RTX 4070 Ti"},
    // The int8 activations (fast = int8 on these weights): a model constant once ggml's MMQ
    // prefill sums its q8_1 blocks from the codes (ops/generic/ggml_mmq/ggml_mmq.cu). Before that
    // fix the boards that prefill on MMQ (RTX 4090, 4070 Ti, 2080 Ti) lost 7.6 times as much on
    // the min-term formats (Q4_K_M 0.0302 / 0.0294 / 0.0297, top-1 95.8 %); with it the RTX 4090
    // 0.00400 (98.44 %), the RTX 5070 Ti (W4A8 tiles) 0.00388 (98.51 %); Q6_K 0.00394 on the 4090,
    // Q8_0 0.0051 / 0.0049 on the 4090 / 5070 Ti.
    {"qwen3_5_text", Axis::Activations, "int8", "", 0.00394, 0.9848, 2, "Qwen3.5-9B Q4_K_M, RTX 5070 Ti and RTX 4090 (code-sum MMQ), 2026-10-24"},
    // The state's own share under fast: the root of (fast with the state)^2 - (fast with FP32)^2,
    // 0.003981 and 0.004220 against 0.00388 (top-1 98.49 % and 98.47 %). On Ada under its 0.0294
    // fast term the share is within the run's noise (f16 0.0015, bf16 below zero).
    {"qwen3_5_text", Axis::State, "f16", "", 0.00089, 0.9849, 1, "Qwen3.5-9B Q4_K_M under fast, RTX 5070 Ti, 2026-10-23"},
    {"qwen3_5_text", Axis::State, "bf16", "", 0.00166, 0.9847, 1, "Qwen3.5-9B Q4_K_M under fast, RTX 5070 Ti, 2026-10-23"},
    // Qwen 3.5 MoE (Qwen3.6-35B-A3B UD-IQ3_XXS, with the MMQ fix), RTX 4090 and RTX 5070 Ti
    // (2026-10-24), the mean: int8 0.00320 / 0.00338, fp8 0.00427 / 0.00426, k8v4 0.00695 / 0.00701,
    // nvfp4 0.00923 / 0.00936, fast 0.00496 / 0.00484 (within 6 %); the state's share under fast
    // 0.00117 / 0.00135.
    {"qwen3_5_moe_text", Axis::Kv, "int8", "", 0.00329, 0.9786, 2, "Qwen3.6-35B-A3B UD-IQ3_XXS, RTX 4090 and RTX 5070 Ti"},
    {"qwen3_5_moe_text", Axis::Kv, "fp8", "", 0.00426, 0.9751, 2, "Qwen3.6-35B-A3B UD-IQ3_XXS, RTX 4090 and RTX 5070 Ti"},
    {"qwen3_5_moe_text", Axis::Kv, "k8v4", "", 0.00698, 0.9665, 2, "Qwen3.6-35B-A3B UD-IQ3_XXS, RTX 4090 and RTX 5070 Ti"},
    {"qwen3_5_moe_text", Axis::Kv, "nvfp4", "", 0.00930, 0.9608, 2, "Qwen3.6-35B-A3B UD-IQ3_XXS, RTX 4090 and RTX 5070 Ti"},
    {"qwen3_5_moe_text", Axis::Activations, "int8", "", 0.00490, 0.9735, 2, "Qwen3.6-35B-A3B UD-IQ3_XXS, RTX 4090 and RTX 5070 Ti (code-sum MMQ)"},
    {"qwen3_5_moe_text", Axis::State, "f16", "", 0.00126, 0.9737, 2, "Qwen3.6-35B-A3B UD-IQ3_XXS under fast, RTX 4090 and RTX 5070 Ti"},
    // Dense decoders (Qwen3-8B Q4_K_M, causal scoring of the dense family, det/score-all-families),
    // two Ada cards, RTX 4070 Ti and RTX 4090, and the RTX 5070 Ti (2026-10-24/25): FP8 KV 0.004947
    // on both Ada cards (the exact route's bytes), 0.004945 on Blackwell (top-1 97.54 / 97.58 %);
    // fast 0.001254 / 0.001236 on Ada, 0.001215 on Blackwell (98.58 / 98.61 %): model constants
    // (within 3 %), on two cards of the generation that decides (Ada). Together 0.00546 /
    // 0.00540 against the root sum square 0.0051: the switches combine as the Qwen terms do. No
    // sliding window here: FP8 rings of a windowed dense model (gpt-oss) are not covered by these.
    {"dense_decoder", Axis::Kv, "fp8", "", 0.00495, 0.9756, 2, "Qwen3-8B Q4_K_M, RTX 4070 Ti and RTX 4090 (and RTX 5070 Ti), 2026-10-25"},
    {"dense_decoder", Axis::Activations, "int8", "", 0.00124, 0.9860, 2, "Qwen3-8B Q4_K_M, RTX 4070 Ti and RTX 4090 (and RTX 5070 Ti), 2026-10-25"},
};

// The quantization's own term: KLD against Q8_0 under the exact reference route
// (ninferno-perplexity
// --quick, the same corpus), by bits per weight. Another quantization or model takes the
// interpolation in log KLD over bits per weight between the two nearest points (below them, the
// lowest pair's slope; above Q6_K, a straight line to 0 at Q8_0's bits), marked as not measured; at
// or above Q8_0's bits, and any model's Q8_0, it is the reference (0).
// The default curve's model: Qwen3.5-9B (ModelFacts::params as the plan counts them).
inline constexpr double kQuantKldDefaultParams = 8815378432.0;

struct QuantKldPoint {
    double bits_per_weight;
    double kld;
    std::string_view label;
    int cards; // lab cards the point is measured on; below kQuantKldCards it informs, never decides
    // The file measured: its SHA-256 (the hub's LFS digest, spec::weights_identity of one file).
    // Only those bytes are the point's measurement; another file of the label is a proxy (#299).
    std::string_view file;
    // The model measured: its weights (ModelFacts::params, the plan's count from its geometry).
    // A model's points are its own curve (kQuantKldModels); a model without one reads the
    // default's, the 9B's. The key is the size: a fine-tune or another quantizer's files of the
    // same base share it, and their labels take this curve's points as proxies (as the family's
    // label rule did), never as their measurements (those are the files' own, `file`).
    double params = kQuantKldDefaultParams;
};

// A model whose curve kQuantKld holds (#618 step 9): its weights (the key), and its Q8_0
// reference's checksum: the mean NLL per token the reference scored on the curve's corpus and
// windows. KLD is a model constant (Qwen3.5-4B against its Q8_0 on the RTX 4070 Ti and RTX 3060,
// FP8 KV: within 0.1 % at every point, the reference's NLL within 1.2e-4), so one card measures a
// model's curve where its reference is recorded. A run on another card checks its reference's NLL
// against it (ninferno-perplexity --reference-model, kQuantKldReferenceNllTolerance, #915; the
// Q8_0 forward alone: the quantized points' kernels differ by arch). Two cards stay the rule of a
// point whose model records none (kQuantKldCards).
struct QuantKldModel {
    double params;
    double reference_nll; // nats per token, ninferno-perplexity --quick 4096/2048, exact, BF16 KV
    std::string_view name;
    std::string_view source;
};

inline constexpr std::string_view kQuantKldSource =
    "unsloth/Qwen3.5-9B-GGUF (revision 3885219b) against its Q8_0, RTX 5070 Ti (2026-10-23) and RTX 4070 Ti (2026-10-24), the mean; "
    "UD-Q5_K_XL, Q5_K_S, UD-Q4_K_XL, Q4_K_S and IQ4_NL on the RTX 4060 Ti and RTX 4070 Ti (2026-10-29)";
inline constexpr int kQuantKldCards = 2;
// Bits per weight as the plan counts them: the weight bytes over the GGUF tensor table's
// elements (8 953 803 264 for Qwen3.5-9B); the two cards'
// KLD (within 2 % at every point, the same file's identical to six digits on the RTX 4060 Ti and
// 4070 Ti against each card's own reference: the exact route's bytes do not depend on the card;
// unsloth's MTP repository quantizes UD-Q4_K_XL / IQ4_NL differently, 0.0178 / 0.0259), perplexity
// and top-1 agreement beside (perplexity alone misorders: Q3_K_M 5.029 below IQ4_XS 5.073, KLD
// 0.068 above 0.028).
inline constexpr QuantKldPoint kQuantKld[] = {
    {8.516, 0.00000, "Q8_0", 2, // ppl 4.9651, the reference
     "809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4"},
    {6.665, 0.00629, "Q6_K", 2, // 0.00623 / 0.00635, ppl 4.9714, top-1 0.9765
     "91898433cf5ce0a8f45516a4cc3e9343b6e01d052d01f684309098c66a326c59"},
    {6.016, 0.00940, "UD-Q5_K_XL",
     2, // 0.009399 on both (29.10); the curve gives 0.00985 at its bits
     "96cf42ddb97f9572410a72b9ed6f2299b1e887ee08da4c2a6c01e897cfa9f673"},
    {5.878, 0.01061, "Q5_K_M", 2, // 0.01058 / 0.01063, ppl 4.9665, top-1 0.9686
     "dc2a39aef291f91a9116ad214058da0d86eb648743a124bd8c333787c4b9c91c"},
    {5.674, 0.01103, "Q5_K_S", 2, // 0.011029 on both (29.10), top-1 0.9670
     "be88613a50ba792bd5a2bc07b74bcd97c9ed9dbac028d27a44c6888e712323c3"},
    {5.321, 0.01828, "UD-Q4_K_XL", 2, // 0.018277 on both (29.10), top-1 0.9559
     "6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293"},
    {5.080, 0.01925, "Q4_K_M",
     2, // 0.01930 / 0.01920 (0.019188 on both, 29.10), ppl 4.9997, top-1 0.9512
     "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"},
    {4.810, 0.02248, "Q4_K_S", 2, // 0.022480 on both (29.10), top-1 0.9462
     "023713a5240bf58a84d2890a30deb2e0485abb5b9b9c33ba67596e9248b35f80"},
    {4.789, 0.02867, "IQ4_NL", 2, // 0.028670 on both (29.10), top-1 0.9408
     "12fd6b43e298ae4c8d374e64e8c2406c252d109ead47dffb46e75be3566ed0e5"},
    {4.617, 0.02845, "IQ4_XS", 2, // 0.02831 / 0.02859, ppl 5.0727, top-1 0.9407
     "7e918aeca06c52bcb528ea6b04b4ec957e75ee8c0a73138854c0dfcf371ea429"},
    {4.174, 0.06812, "Q3_K_M", 2, // 0.06796 / 0.06827, ppl 5.0292, top-1 0.9040
     "8fed90306e4f019e2bf35f3766470b7bc59ea1a9dae00f5ceb20b43cb5514393"},
    {3.584, 0.10710, "UD-IQ3_XXS", 2, // 0.10682 / 0.10737, ppl 5.2870, top-1 0.8733
     "40d0f32cd3030b04f0784139a589fb63e876cfbf8667d56311b79783c74fd149"},
    {3.259, 0.16145, "UD-IQ2_M", 2, // 0.16138 / 0.16153, ppl 5.5968, top-1 0.8420
     "a31b6b4c603ddd66b5496ee065c9dd13b2b6de77dce9e5d59609aef8d39868e7"},
    {2.855, 0.33460, "UD-IQ2_XXS", 2, // 0.33445 / 0.33475, ppl 6.4693, top-1 0.7684
     "570ce2bbc92545cffbcb01df43cba59d86093dadc34c25da9f554d256bc70b91"},
    // Qwen3.5-0.8B (752 393 024 tensor elements; ModelFacts::params 739 016 704), RTX 4070 Ti, one
    // card:
    {8.516, 0.00000, "Q8_0", 1, "0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c",
     739016704.0},
    {6.678, 0.00364, "Q6_K", 1, // top-1 96.47 %
     "8408c5c222111cec253682b49eece2a02ed641ded68490001ec4ee160e71098e", 739016704.0},
    {6.333, 0.00738, "UD-Q5_K_XL", 1, // top-1 95.06 %
     "299824f81e5a1d84bf49db6b603b1c002a4e910c6e9f242a504ddc51e758ee0e", 739016704.0},
    {6.157, 0.00848, "Q5_K_M", 1, // top-1 94.60 %
     "c3ef5827b322c4be08a3a26ce424460d8b37daf593356c2cc1f4e40a7ab0581b", 739016704.0},
    {5.932, 0.01024, "Q5_K_S", 1, // top-1 94.19 %
     "a201a5899049a7f7845f910ad803574787b4474c3daffc0d33e8688f9114880f", 739016704.0},
    {5.825, 0.01845, "UD-Q4_K_XL", 1, // top-1 92.45 %
     "3177ebd67afe4438374da19e690bc1b98756f7e0fea9240e1be404336156a7b5", 739016704.0},
    {5.546, 0.02630, "Q4_K_M", 1, // top-1 91.09 %
     "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517", 739016704.0},
    {5.286, 0.03308, "Q4_K_S", 1, // top-1 90.17 %
     "5f7ccfa6e9df0d9ebbaff9ee095b18202bec1e0ac313ca688d2c57c9c80a6bc9", 739016704.0},
    {5.273, 0.03767, "IQ4_NL", 1, // top-1 89.50 %
     "de9f7f28a4155c1678cbdae54c61ae63aa6326f7fffd2cdacfb765cfeab21670", 739016704.0},
    {5.121, 0.03961, "IQ4_XS", 1, // top-1 89.06 %
     "619917ae92f61eb6515a7070e944a0a7c2b198a2cf6536386f475485188a36ff", 739016704.0},
    {4.883, 0.09829, "Q3_K_M", 1, // top-1 83.50 %
     "c49ad509cd0a3f8584c4eff50d84202336bf9475b8a724c89f4061687c1fb510", 739016704.0},
    {4.118, 0.21086, "UD-IQ3_XXS", 1, // top-1 77.23 %
     "3dc1f2217751ca270d41f6fc3084160c386465fe09bf4596576dccd7a4565b8a", 739016704.0},
    {3.838, 0.36182, "UD-IQ2_M", 1, // top-1 71.08 %
     "e31519c0ffb8e5bec09f34d7783731c39f9eaee13c0ec5a0f14b191761bb5134", 739016704.0},
    // Qwen3.5-2B (1 881 825 088 tensor elements; ModelFacts::params 1 855 520 768), RTX 4060, one
    // card:
    {8.507, 0.00000, "Q8_0", 1, "1b04acba824817554f4ce23639bc8495ff70453b8fcb047900c731521021f2c1",
     1855520768.0},
    {6.649, 0.00279, "Q6_K", 1, // top-1 96.95 %
     "fc90339420b4298887aafb307a4291c55440b730133bbffe6ba9630503dcb548", 1855520768.0},
    {6.189, 0.00551, "UD-Q5_K_XL", 1, // top-1 95.88 %
     "67bff9774bc55e44af2eee3c448dc054478b45c0607858fc6df5b336b55f36f4", 1855520768.0},
    {6.055, 0.00558, "Q5_K_M", 1, // top-1 95.88 %
     "1885b3a9195f8cc09da9a7a7a75afdc1e8d5cbf9fc4a499c3961dddea37098ac", 1855520768.0},
    {5.839, 0.00660, "Q5_K_S", 1, // top-1 95.57 %
     "5503c57f038bd201e0583d64d50d4aebba2f628004834cb4d32abb141eb1bfda", 1855520768.0},
    {5.649, 0.01226, "UD-Q4_K_XL", 1, // top-1 94.14 %
     "0af96165ea615bea39a04118d63f0b6d35908aea850ee4a51aa6151d851b8b35", 1855520768.0},
    {5.398, 0.01652, "Q4_K_M", 1, // top-1 93.20 %
     "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223", 1855520768.0},
    {5.130, 0.02030, "Q4_K_S", 1, // top-1 92.57 %
     "56eee7b85a2023ba393c5f9a5a5e372e3645e7925a13adb4d13723fc5bc14124", 1855520768.0},
    {5.111, 0.02473, "IQ4_NL", 1, // top-1 91.87 %
     "e430d87ebc5abbb269c2e2461f1a49b9c5dc79847c13c786dc3615d0b116c4ba", 1855520768.0},
    {4.940, 0.02553, "IQ4_XS", 1, // top-1 91.73 %
     "3639f34b5ca22aa1c51f3616566eae8c355111554f6924ad97ee2652ed11c1cd", 1855520768.0},
    {4.660, 0.06306, "Q3_K_M", 1, // top-1 87.45 %
     "8b049f98461020b7e15797e13413fc63b9b500ffa883c74618b618ecbc2bfccf", 1855520768.0},
    {3.915, 0.12919, "UD-IQ3_XXS", 1, // top-1 82.58 %
     "36347f47f9eab7d433c7c37be1f87ac2253378c3d530da3cb25fb5f71f8f1a58", 1855520768.0},
    {3.609, 0.22448, "UD-IQ2_M", 1, // top-1 77.97 %
     "7df5673b6c1a8efb3b5f5988a506d991ab936b3e00ad29f94e0f75cfbf8599da", 1855520768.0},
    // Qwen3.5-4B (4 205 751 296 tensor elements; ModelFacts::params 4 118 937 600), RTX 3060, one
    // card:
    {8.505, 0.00000, "Q8_0", 1, "10cc391b403021dd11c614679d2fd92f611c3681d29e29651b717316965d61e1",
     4118937600.0},
    {6.686, 0.00612, "Q6_K", 1, // top-1 97.39 %
     "fdedd781c9ce676ab66b018ca247ff78e8a33c98098a822c1e2d5075e7718f66", 4118937600.0},
    {6.163, 0.00913, "UD-Q5_K_XL", 1, // top-1 96.52 %
     "b4c36a8e14a80c21bcab5a067ce342b2e70e28f60b4aa95ad12203fa17b87426", 4118937600.0},
    {5.959, 0.00999, "Q5_K_M", 1, // top-1 96.43 %
     "8814232b85594dcd46c50e5b8b29324a7efe9e746edbe8a3d1df3d3fce7aad39", 4118937600.0},
    {5.733, 0.01211, "Q5_K_S", 1, // top-1 96.12 %
     "161be121617c45ea247eae0fd4477d26f287a368b52702e3fc99c9bc52f23061", 4118937600.0},
    {5.518, 0.01916, "UD-Q4_K_XL", 1, // top-1 94.77 %
     "b252c5610a42ca82d20fe2a12813e9d069eed89292907e26c783eeb0bc961bc7", 4118937600.0},
    {5.193, 0.02506, "Q4_K_M", 1, // top-1 93.98 %
     "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4", 4118937600.0},
    {4.907, 0.03037, "Q4_K_S", 1, // top-1 93.31 %
     "27caeb0e4b999d92ce0a9fdbdd1a7ba5112908d9de125645883732274be2ea77", 4118937600.0},
    {4.887, 0.03680, "IQ4_NL", 1, // top-1 92.85 %
     "ff5c3e9740a5aa53f04fdf3b0b8cc75da556bf8948cdb19d61c512d3a43465d9", 4118937600.0},
    {4.691, 0.03700, "IQ4_XS", 1, // top-1 92.79 %
     "658a9e7e406deb06d0179755e3c14f6a82915a4be4962a2f92a64d948d2e572f", 4118937600.0},
    {4.342, 0.07170, "Q3_K_M", 1, // top-1 89.21 %
     "d6981ab4d77ba712b48ef69d69042d75b5e39b9dce5fb5a5b054fd08e06afb95", 4118937600.0},
    {3.687, 0.13360, "UD-IQ3_XXS", 1, // top-1 84.98 %
     "00aab66a2359a9afc52f0ab757e61f9be1656e6fcaba8468bd95579a8b2cbc40", 4118937600.0},
    {3.327, 0.20917, "UD-IQ2_M", 1, // top-1 81.20 %
     "cb4c45ca42c0d7777667e94e3963f8e59e939b3665098328ce601feb5be129c1", 4118937600.0},
    // Qwen3.5-27B (26 895 998 464 tensor elements; ModelFacts::params 26 378 240 000), RTX 5090,
    // one card:
    {8.502, 0.00000, "Q8_0", 1, "6b0a101b0a86697fe11eabcc1a7db72699a9f3d4b18b6a1ac75ea3fb2c26c450",
     26378240000.0},
    {6.675, 0.00745, "Q6_K", 1, // top-1 98.08 %
     "69e0f8527e0d937097cbcd486b51e2effaed963f49ef7962c9ef3eab45164ff8", 26378240000.0},
    {5.997, 0.01110, "UD-Q5_K_XL", 1, // top-1 97.66 %
     "423ebe4779f784a2921da340a0fab0c372fbafb4b9eb502ae3768218de01597a", 26378240000.0},
    {5.829, 0.01149, "Q5_K_M", 1, // top-1 97.53 %
     "e41a488a3f013dbfb323563d7250105b1e708daf084942f9011344ad1525996f", 26378240000.0},
    {5.615, 0.01162, "Q5_K_S", 1, // top-1 97.46 %
     "f4d4f26d54c36608a559f21df730ad55ff90943fb41ef9406c2733972644a9e8", 26378240000.0},
    {5.238, 0.01861, "UD-Q4_K_XL", 1, // top-1 96.60 %
     "13cb6228344898afa50d963c02ae0d991ae25094eea8837db8d0e452e91c5888", 26378240000.0},
    {4.976, 0.02100, "Q4_K_M", 1, // top-1 96.16 %
     "84b5f7f112156d63836a01a69dc3f11a6ba63b10a23b8ca7a7efaf52d5a2d806", 26378240000.0},
    {4.687, 0.02383, "Q4_K_S", 1, // top-1 95.84 %
     "223f8c0a94be9e94c36e3c4abf742067a0eea452f31b6b264824c030957508ee", 26378240000.0},
    {4.663, 0.02530, "IQ4_NL", 1, // top-1 95.69 %
     "2329e260f3b6d1aef7f7813bc47c16e2efc01cd7c032577549c4971235d6a96c", 26378240000.0},
    {4.452, 0.02543, "IQ4_XS", 1, // top-1 95.60 %
     "fb829c84491b30cda875b7366e29ce3e4cede19b40daf5b824003936bfc4dbbb", 26378240000.0},
    {4.014, 0.04941, "Q3_K_M", 1, // top-1 93.22 %
     "f08ce37ebe8a7130db0c198262336773976b1e374f2444f898c41117710f0bb3", 26378240000.0},
    {3.419, 0.07791, "UD-IQ3_XXS", 1, // top-1 90.84 %
     "b694e54fe124e299e1342a9f0b81f1a51e3c8bbccf11c0bd94394b28cc8ae2f9", 26378240000.0},
    {3.027, 0.10807, "UD-IQ2_M", 1, // top-1 88.59 %
     "3c05eb29a4eacbe0caf80990c14f5857d0581af0b162934a42357960a99fb4ba", 26378240000.0},
};

inline constexpr QuantKldModel kQuantKldModels[] = {
    {739016704.0, 2.188232, "Qwen3.5-0.8B",
     "unsloth/Qwen3.5-0.8B-GGUF against its Q8_0, RTX 4070 Ti (2026-11-14), ninferno-perplexity "
     "--quick --context 4096 --stride 2048 --activations exact --kv-dtype bf16"},
    {1855520768.0, 1.912534, "Qwen3.5-2B",
     "unsloth/Qwen3.5-2B-GGUF against its Q8_0, RTX 4060 (2026-11-14), ninferno-perplexity --quick "
     "--context 4096 --stride 2048 --activations exact --kv-dtype bf16"},
    {4118937600.0, 1.739273, "Qwen3.5-4B",
     "unsloth/Qwen3.5-4B-GGUF against its Q8_0, RTX 3060 (2026-11-14), ninferno-perplexity --quick "
     "--context 4096 --stride 2048 --activations exact --kv-dtype bf16"},
    {8815378432.0, 1.602471, "Qwen3.5-9B",
     kQuantKldSource}, // its NLL: the RTX 4070 Ti rerun (2026-11-14), the curve within 1.7 %
    {26378240000.0, 1.465996, "Qwen3.5-27B",
     "unsloth/Qwen3.5-27B-GGUF against its Q8_0, RTX 5090 (2026-11-14), ninferno-perplexity "
     "--quick --context 4096 --stride 2048 --activations exact --kv-dtype bf16"},
};

// The protocol every kQuantKldModels reference NLL was scored under (ninferno-perplexity --corpus
// eval/corpora/perplexity-1m/manifest.json --quick --context 4096 --stride 2048 --activations
// exact --kv-dtype bf16): a run checks its reference against a row only under it
// (ninferno-perplexity --reference-model, #915).
inline constexpr std::string_view kQuantKldCorpus = "ninferno-ppl-1m-v1";
inline constexpr std::uint32_t kQuantKldContext   = 4096;
inline constexpr std::uint32_t kQuantKldStride    = 2048;
// How far a run's Q8_0 reference NLL (nats per token) may lie from its row's: the one card-to-card
// pair of the exact route's reference measured, Qwen3.5-4B's Q8_0 on the RTX 4070 Ti and the RTX
// 3060 (Ada and GA10x) under FP8 KV, recorded as within 1.2e-4 (so no margin above that pair). It
// is declared from that pair, not from the rows it checks. That it bounds the protocol's BF16 runs
// on other arches (BF16 KV removes the KV format's rounding; Turing runs the exact route without
// BF16 tensor cores) was a prediction, checked before use (15.11): Qwen3.5-0.8B's reference on the
// RTX 3060 (GA10x) against its row (RTX 4070 Ti) +4.6e-7, Qwen3.5-2B's on the RTX 2080 Ti
// (Turing) against its row (RTX 4060) -5.3e-5. For GB20x and Volta the prediction failed (#921:
// the 4B on the RTX 5090 and the RTX 5070 Ti +1.8e-4 against its GA10x row, the 9B on a V100
// -1.5e-4). GB20x's is not a code path of ours: the layer dump of the 4B's first window departs
// first at the residual after layer 0's Q8_0 output projection (linear_add, an rmma tensor-core
// product; its input is equal), and the sm_89 PTX, JIT-compiled on the RTX 5090, gives the RTX
// 5090 build's bits, while the sm_86, sm_80 and sm_89 builds give one another's on GA102, AD102
// and AD104 (the card's tensor cores or its compiler's sm_120 lowering of the same PTX). Volta's
// is not traced. The tolerance is not widened to cover them: the GB20x runs exited 3 against the
// 4B's GA10x row and the V100 run against the 9B's Ada row (each row has one card's forward).
// Beyond it the run is another forward (another file, tokenizer, corpus or a kernel that differs),
// and its points do not stand for the row's. The check covers the Q8_0 forward alone: a quantized
// point's decode is its format's kernel on the measuring card's arch, so a model's one-card points
// (the 0.8B's and 2B's on Ada, the 4B's on GA10x, the 27B's on GB20x) are that arch's until another
// arch's card re-measures them.
inline constexpr double kQuantKldReferenceNllTolerance = 1.2e-4;

// The row of a model by its name (QuantKldModel::name), nullptr for none.
[[nodiscard]] constexpr const QuantKldModel* quant_kld_model_named(std::string_view name) noexcept {
    for (const QuantKldModel& m : kQuantKldModels) {
        if (m.name == name) { return &m; }
    }
    return nullptr;
}

// ---- The trade.

inline constexpr double kAccuracyWeight      = 25.0; // lambda: 0.001 KLD = 2.5 % of a request's time
inline constexpr std::uint32_t kRequestPrompt = 2048; // the short request: a chat
inline constexpr std::uint32_t kRequestAnswer = 512;  // the answer of either request

// What a KLD means in answers, where it was calibrated (#618 step 11: shown, never a decision's):
// MMLU-Pro points lost per unit of KLD against Q8_0 (docs/maintainer/configuration-choice.md, "What
// lambda means in answers": Qwen3.5-9B GGUF, 2026-10-25, full MMLU-Pro at temperature 0, two runs a
// quantization on the RTX 4090 and 5070 Ti; Q4_K_M 0.73 points for 0.0172 KLD, UD-IQ2_M 4.48 for
// 0.114: about 0.04 points per 0.001; a run's mean reproduces within 0.2 points). One model, two
// quantizations: the scale applies to the quantization's KLD against Q8_0 (the calibration's
// quantity), and only on the calibrated model's own measured files (kQuantKld's:
// Evidence::Measured, its Q8_0 file included), not on another model of its family (the 27B shares
// the family key, its Q8_0 too: Evidence::Reference is the curve's zero, not the model's identity)
// nor on the switches' terms. Another family's KLD is not on the same scale (Gemma 4's terms are
// two orders larger for the same switches): not calibrated.
struct AnswerScale {
    std::string_view family;
    std::string_view model; // the one model calibrated
    std::string_view benchmark;
    double points_per_kld;
    int quantizations;   // the calibration's points against Q8_0
    double noise_points; // a run's mean reproduces within it
};

// `model` is the QuantKldModel::name whose curve the scale was calibrated on: a term answers on
// the scale only where it is that model's own measured file (Term::curve_model); another measured
// model's files (#618 step 9) are not calibrated.
inline constexpr AnswerScale kAnswerScales[] = {
    {"qwen3_5_text", "Qwen3.5-9B", "mmlu_pro", 40.0, 2, 0.2}};
// The request mix (DECISIONS 73; a convention from the published benchmark, not Fitted): the worth
// weighs the short request's ln(T) by the number of short chats the benchmark sends (20 prompts,
// docs/performance/methodology.md) and the long request's by its long prompts (6, of about 24K
// tokens: tools/bench/perf_matrix.py). The long request is a prompt of the context asked less the
// answer, up to the benchmark's 24K (kLongPrompt); none where the ask is no longer than the short
// one.
inline constexpr double kMixShortRequests  = 20;
inline constexpr double kMixLongRequests   = 6;
inline constexpr std::uint32_t kLongPrompt = 24576;
// No fixed time per request: a mixed workload (8 sampled example tasks, 96-512 answer tokens) left
// 0.135 s a request unexplained on the RTX 4090's host and none on the 4070 Ti's (with it the 4070
// Ti's estimates went from +3 % to +8 %): it is the host's (launch and HTTP latency), which no GPU
// fact predicts. Measured against that workload, one stream: the 4070 Ti within 5 % (Gemma 4 12B,
// a family the fit never saw, +5 %); the 4090 2-7 % fast on the larger models and 15 % fast on the
// fastest (Qwen3.5-4B, Qwen3.6-35B-A3B: 240-250 tok/s). Turing decodes the IQ2 codebook formats
// 19 % slower than estimated (Qwen3.8-27B UD-IQ2_XXS on the RTX 2080 Ti; the same file on the 4070
// Ti within 3 %): the estimate shown there is optimistic, and Turing does not decide.
// Several streams: the compute of a step of C rows depends on the weight format beyond its bytes
// (a codebook format's decode is cheaper per row than its bits suggest): at 4-8 streams the fit
// leaves Qwen3.8-27B UD-IQ3_XXS on the RTX 5070 Ti 14-15 % slow and UD-Q4_K_XL on the 4090 3-10 %
// fast; Qwen3.5-9B Q4_K_M stays within 4 % at 2-4 streams. Not the format alone: Qwen3.5-9B in
// eight formats (Q8_0 ... UD-IQ2_XXS, RTX 5070 Ti, 1-8 streams, run_fmt 2026-10-24) stays within
// 10 % at every stream count (UD-IQ3_XXS 0.93 at 8), so no per-format factor.

// ---- What a decision may read (docs/maintainer/deterministic-decisions.md).
//
// The KV codec and the activation precision change the output bytes (tier B1): they read only
// discrete facts, the artifact and the options, never a board's clock or bandwidth. So the choice
// prices its candidates on the generation's reference card below, never on the board it runs on:
// every board of a generation decides the same, and a board's own facts only feed the estimates it
// shows (speed_of on CardFacts). A reference card is the mean of the generation's lab cards (SMs,
// reference clock, DRAM bytes per SM and clock). Its constants decide only where they rest on two
// lab cards of the generation (principle 4): the KV read factors and the exact-route factor each
// name whether they do. A generation without such a row, or whose factors rest on one card, keeps
// the family's defaults (the engine's automatic KV codec, --activations fast). The two sets decide
// apart: a generation whose KV factors rest on two cards decides the KV codec (each codec where its
// own read cost does: kv_decides), and the activations only where the exact-route factor does too.
struct ReferenceCard {
    std::string_view generation;
    int sms;
    double clock_hz;
    double dram_bytes_per_s;
    bool kv_two_cards;    // kKvReadFactor's and kKvSmRate's rows of the generation on two lab cards
    bool exact_two_cards; // kExactComputeEta's row likewise
    std::string_view cards;
    // The compute capability's minor the lab cards share (#863). A generation row spans minors no
    // lab card has (gb20x: 12.0-12.9, the GB10 12.1); a board of another minor runs and estimates
    // on the row, and the reference card decides nothing for it, as a selector rule measured on one
    // capability keeps that capability (generation.h). The minor is a discrete device fact, so the
    // byte class (B1, deterministic-decisions.md) still reads nothing continuous.
    int minor;
};

inline constexpr ReferenceCard kReferenceCards[] = {
    // RTX 4070 Ti (60 SMs, 2610 MHz, 504 GB/s: 3.22 B a SM-clock) and RTX 4090 (128, 2520,
    // 1008: 3.13); the KV and exact factors measured on both (2026-10-23; the KV factors again on
    // 2026-12-24, DECISIONS 140).
    {"ada", 94, 2.565e9, 3.17 * 94 * 2.565e9, true, true, "RTX 4070 Ti, RTX 4090", 9},
    // RTX 5070 Ti (70 SMs, 2452 MHz, 896 GB/s: 5.22 B a SM-clock) and RTX 5090 (170, 2407, 1792:
    // 4.38); the KV factors measured on both (NVFP4's not: 6.4 % apart). The exact route's extra is
    // about 1.3 ms a step on both cards while their int8 tensor peaks differ 2.4x (#851): not the
    // flops law kExactComputeEta prices, so no row, and the activations keep the default.
    {"gb20x", 120, 2.4295e9, 4.80 * 120 * 2.4295e9, true, false, "RTX 5070 Ti, RTX 5090", 0},
};

// Two configurations whose worth differs by less than this are a tie (then: the longer own context,
// then the fewer bytes of weights, then the smaller quantization label, then the listing's order).
// Between quantizations the band is wider: kDecodePredictionError (the lower KLD wins inside it).
inline constexpr double kWorthTie = 1e-9;

// With the quantization curve, a generation that decides weighs the quantizations by worth too; one
// that does not keeps the quant rule's pick (runtime/engine/quant_rule.h: the largest that fits, not
// below its floor bits unless none does).

} // namespace ninferno::product::choice
