#pragma once

// Helpers of the generic path's route selection (generic_select.cpp) that its other files share.

#include "core/device_class.h"
#include "core/measured_boards.h"
#include "ops/generic/generic_gemm.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>

namespace ninferno::ops::detail::generic {

// What workspace_capacity_bytes answers, laid out anew: that one keeps an interval's answers.
[[nodiscard]] std::size_t laid_out_capacity_bytes(const Problem& problem, const Weight* weight,
                                                  std::int32_t min_tokens, std::int32_t max_tokens);

// The token-major grid of the W4A8 tiles (W4a8Activation::token_major), first the 128-token
// ones on the RTX 4090 (sm_89), where the row-major grid streams a large matrix from DRAM once per
// token tile: Muse 30B
// Q4_K_M shapes (a W4A8 micro-bench, T = 1024 / 512 / 200, time against the row-major grid):
// classic 128x64 Q4_K SwiGLU 19968x6656 0.94 / 0.96 / 0.99, Store 6656x19968 0.97 / 0.97 / 0.98,
// the producer-warp tile Q6_K Store and AddResidual 6656x19968 0.92-0.96; no shape slower (Q5_K
// 6656x4096, 4096x6656 and 256x6656 within 0.5 %). Gemma 4 31B UD-IQ3_XXS (IQ3_XXS and IQ2_S on
// the producer-warp tile, the classic tile's formats besides) prefill 1865 -> 1891 t/s
// at 22.6-31.4k tokens (A B B A, every slice ahead), though per call (the micro-bench at its
// shapes) IQ2_S and IQ4_XS SwiGLU run 1.02-1.05 and IQ3_S down 1.04 against 0.93 for IQ3_XXS and
// IQ3_S SwiGLU: the product decides, every format keeps it. The order of the CTAs changes no bit.
// Every GPU, then: the RTX 5090 (gb202: Gemma 4 31B UD-Q4_K_XL prefill of a 16K prompt 2508 /
// 2484 -> 2595 / 2587 t/s, D TM TM D) gains as the 4090 did. The row-major order stays in the
// kernel for the micro-bench's comparison.
// The 64-token tiles take it too (the classic Q8 tile of q8_prefill_a8 among them): a matrix larger
// than L2 streams from DRAM once per 64 tokens in row-major order, the call DRAM-bound where the
// tile's compute is faster than those bytes. Qwen3.5 9B Q8_0, one 1819-token prompt (nsys, two
// runs each, the same master): RTX 4060 Ti 0.908 -> 0.551 s, 4070 Ti 0.460 -> 0.315, 4090 0.222 ->
// 0.164, 5070 Ti 0.299 -> 0.257, RTX 3060 0.927 -> 0.901 (its tile compute-bound at that rate);
// greedy answers byte-identical (4060 Ti, 4070 Ti, 3060).
inline constexpr bool kW4a8TokenMajor = true;

// The K multiple the register MMA takes: whole steps, except the ggml 32-value blocks, whose
// decoder reads a step's missing blocks as zero and whose groups mma_step stops at K
// (kGroupTail): whole blocks.
int k_multiple(WeightCodec codec);

// The code bits of an I8 weight.
int i8_bits(QType q);

// The current device's features; when no device answers (a host-only caller), every feature, so
// the build's own gates decide as before.
DeviceFeatures current_features();

// The formats the tiled kernel has no tile for (BF16, FP8, NVFP4, MXFP4, Q6_K, Q3_K, the IQ
// formats, ...). On Volta a call of kVoltaCutlassMinTokens or more of one takes the tiled route all
// the same: generic_volta_cutlass decodes any codec's rows to FP16 for CUTLASS (decode_element),
// where their W4A8 tiles ran on dp4a over warp shuffles (V100, Gemma 4 31B Q4_K_XL prefill: the
// Q6_K calls 14.3 ms each, 31 % of it) and BF16 on the staged or register MMA over FP32 FMAs.
// Narrower calls keep their routes.
bool volta_cutlass_only(WeightCodec codec);

// Whether a TiledMma call of `tokens` runs on the decoded copy (and so needs its workspace): a
// CUTLASS-only format's (`only`: it has no tile of its own) from the prefill band's 17 tokens, a
// tiled format's where the copy pays.
// (Reads the current device class, like volta_cutlass_only: not a device argument.)
bool volta_cutlass_runs(bool only, std::int32_t tokens);

// A TiledMma call that runs CUTLASS over the decoded copy: the band takes it, the build has the
// kernel and `workspace_free` holds a chunk. run_route and the route description both ask it.
bool volta_cutlass_call_runs(WeightCodec codec, std::int32_t n, std::int32_t k, std::int32_t tokens,
                             bool swiglu, std::optional<std::size_t> workspace_free);

// A TiledMma call of a CUTLASS-only format that volta_cutlass_call_runs refuses: resolve_route
// demotes it (Demotion::VoltaCopy) to the A16 register MMA, the scalar kernel only where that
// cannot take the call either.
bool volta_tiled_refused(WeightCodec codec, std::int32_t n, std::int32_t k, std::int32_t tokens,
                         bool swiglu, std::optional<std::size_t> workspace_free);

// GemmArgs::add_sums: outside the invariant and prefill profiles, whose calls keep one summation
// order at every T (a call there may change width from one chunk or round to the next), a tensor-core
// register-MMA tile of four or more token tiles adds a min-term format's group sums in FP32 where
// the MMA takes BF16 operands: a BF16 pair widens to FP32 by a shift and a mask, while Turing's f16
// operands (F16Of) each take a conversion. ABBA route sweeps, n4/n8 tiles at T 17..32 against the
// MMA with ones: RTX 3060 0.70-1.25x, 4060 Ti 0.73-1.40x, 5070 Ti 0.60-1.29x (the fastest route
// -3..-16 % on wide heads), RTX 2080 Ti 1.01-1.42x everywhere.
bool rmma_add_sums();

int spread_smem(Route route, WeightCodec codec, Epilogue epilogue, const GemmArgs& args);

// Whether the current device launches with programmatic dependent launch (pdl_prefetch).
bool pdl_device();

// The formats the producer-warp W4A8 tile is compiled for (NINFERNO_W4A8_WS_CODECS,
// compiled_codecs.h; the list w4a8_ws_compiled reads, generic_w4a8.cuh).
bool w4a8_ws_supports(QType q);

int heuristic_rmma(const Problem& problem, std::int32_t tokens, bool prefill_band);

int heuristic_w4a8(const Problem& problem, const Weight& weight, std::int32_t tokens);

// The R8 schedule of a call: at one token this board's own decode table entry (tuned_r8,
// r8_hit_here), else the R8 schedule law where it answers (law_r8_before), else an entry carried
// from a nearby board, else the R8 rules (r8_rules_route).
int heuristic_r8(const Problem& p, std::int32_t tokens);

// The R8 decode schedule law's choice at one token (ops/generic/r8_law.h, #613 PR-10): the
// schedule of least rank among those the device's kernel-facts snapshot holds, from the chip's
// facts and each instance's counted SASS, no measurement. nullopt where it does not answer: a
// generation or a format it is not taken on (r8_law_generation, r8_law_format), no snapshot or no
// row for the call, or a term it cannot price.
std::optional<int> law_r8(const Problem& p);
// The law's choice where it outranks an entry carried from another board: nullopt where the law
// does not answer, or where `carried` names a schedule the law could not price (a spilling
// instance it skips: Q6_K SwiGLU w4r2 and w8r2 on sm_89), which then stands. Without a carried
// entry, law_r8.
std::optional<int> law_r8_before(const Problem& p, std::optional<int> carried);

// Where the law decides at one token: Ada (sm_89), Volta (sm_70) and Turing (sm_75), the
// generations whose unread holdout grids it beat the rules on (#613, predictions frozen at
// 9bdd25031). GA10x keeps the rules (its issue term overcounts the FMA pipe's work, #960), GB20x
// has no SM-rate row (its transfer is refuted, the law abstains).
[[nodiscard]] bool r8_law_generation(const DeviceClass& d) noexcept;
// The formats the law decides at one token: those whose T = 1 holdout calls (24 a board, five
// boards) it beat the rules on, on most of the boards: IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS,
// Q3_K and Q6_K. Q4_K keeps the tables and the rules (the law beat them on two boards of five:
// it takes eight warps where four are as fast or faster, #966), and a format the holdout did not
// hold (Q2_K, Q5_K, the 32-value codecs, IQ4) is one no grid verified.
[[nodiscard]] bool r8_law_format(QType q) noexcept;

// The R8 decode table's entry for the exact problem (r8_decode_table.h), from the table of the
// nearest measured board within kR8CarryDistance: the schedule, the board's distance to this
// device (0: the device's own) and the table's board id ("gb202:170sm"); nullopt where no table
// is near enough or none holds the problem.
struct R8TableHit {
    int schedule;
    double distance;
    std::string_view gpu;
};

std::optional<R8TableHit> tuned_r8(const Problem& p);

// Whether a decode-table hit was measured on this board's own class (the table's GPU class id is
// the device's, or the boards' facts are equal): measured here, which ranks before the law; any
// other hit is carried from a nearby board and ranks after it (#622).
[[nodiscard]] bool r8_hit_here(const R8TableHit& hit);

// The route selection's rules and fixed routes, which route_authorities.cpp asks in order
// (generic_select.cpp holds the bodies and their measurements).
// Whether a call of T tokens takes R8 (decode, T <= kR8DecodeTokens, and the activation fits; the
// verify widths by the call's own rows; r8_call_refusal, generic_gemm.h, names why not).
bool r8_call(const Problem& problem, const Weight& w, std::int32_t tokens);
// The verify widths the vector kernel takes by rule: 2..4 tokens with tensor mma.sync (2..3 on
// GA10x and consumer Blackwell for the K-quants), every width it reads without.
bool vec_rule(const Weight& w, LinearPolicy policy, std::int32_t tokens);
// ggml's matrix kernel for the verify band: 9..16 tokens of the codebook formats in a round of
// several sequences (`lanes`: ops::round_lanes(), which the four-argument form reads itself); on
// an emulated BF16 MMA every mmq format from 9 tokens and IQ4_XS / IQ4_NL from 5
// (format_rules.h mmq_verify_turing_low).
bool mmq_verify_rule(const Weight& w, LinearPolicy policy, std::int32_t rows, std::int32_t tokens);
bool mmq_verify_rule(const Weight& w, LinearPolicy policy, std::int32_t rows, std::int32_t tokens,
                     int lanes);
// The ring schedule of a call: the int8 one (heuristic_ring) where the policy has int8
// activations, else the 16-bit one. The int4 weights with zero points keep 16 bits to
// kRingU4ZpExactTokens tokens under either.
int ring_call_schedule(const Problem& problem, std::int32_t tokens);
// The ring tile's schedule where a verify's width lies in the band of its format, of
// ring_verify_min_tokens to a pass of the tile, whatever the call's work.
std::optional<int> ring_verify_band(const Problem& problem, std::int32_t tokens);
// Whether it does, and the tile reads the weight.
bool ring_verify_reads(const Problem& problem, const Weight& weight, std::int32_t tokens);
// The ring tile's schedule for a verify it takes whole, a call of its band with the work for it
// (ring_verify_takes): the int8 one (heuristic_ring) where the policy has int8 activations, the
// 16-bit one under an A16 policy. No ranking there: one kernel for every int8 call is within 0.1 %
// of the best pick among all of them (RTX 3060, 4070 Ti SUPER, 4090, 5070 Ti). nullopt: the call is
// ranked. Of the problem alone: whether the tile reads the weight is route_admits'.
//   `followed`: a companion of the graph reads the weight ahead of the call where the tile takes it
// (Ask::followed). Past kRingContestedTokens the int8 tile takes such a call whatever its work.
std::optional<int> ring_verify_schedule(const Problem& problem, std::int32_t tokens, bool followed);
// Whether the tile's two reads of a SwiGLU call wait for each other, on the chip and at the
// distance where they do. Neither the ranking nor the tile's rule knows it, so a duel decides
// (duel_menu).
bool ring_halves_collide(const Problem& problem, const Weight& weight, std::int32_t tokens);
// Its route, where the tile reads the weight.
std::optional<Route> ring_verify_route(const Problem& problem, const Weight& weight,
                                       std::int32_t tokens, bool followed);
// Its route for a call of the prefill profile that one pass of it holds, where the policy has int8
// activations: such a call waits for the weights, and the tile reads them in the longest runs. A
// wider one is the wide tile's (generic_wide.h).
std::optional<Route> ring_prefill_route(const Problem& problem, const Weight& weight,
                                        std::int32_t tokens);
// Whether the exact profile, which needs one kernel's sums at every width, takes the tile's 16-bit
// schedule for a format on `board`. Not for NVFP4, whose long prompts the register MMA reads whole
// and not in passes of 48 tokens. For the int4 weights with zero points on RTX 30 and 50: summed
// over a model's matrices it takes -8 to +2 % of the register MMA's time at 1 to 8 tokens there and
// -41 to -59 % at 9 to 32. RTX 40 would win 18 to 37 % too, but an RTX 4090 loses 6 to 21 % on
// narrow calls (#2685), and the boards of one architecture give the same bytes (DECISIONS 497).
bool ring_exact_profile(const DeviceClass& board, QType qtype);
// Whether the dispatch can give a call of the width to the schedule, on a device that has the
// tile's instructions: under the invariant profile
// the 16-bit one at every width; in a prefill the one of ring_prefill_route; else the one of
// ring_verify_schedule where the tile takes the verify whole, on a board whose rounds may have a
// companion as beside it, and any of them on the tile's eight columns, where it is a candidate of
// the ranking. A plan reserves the tile's workspace for these widths alone (ring_capacity_bytes).
bool ring_dispatched(int schedule, const Problem& problem, std::int32_t tokens);
// Its int8 schedule for a call no fit ranks: kRingSplit on GA10x where its tiles fill the SMs,
// else kRingA8.
int heuristic_ring(const Problem& problem, std::int32_t tokens);
// Whether a tiled-codec call outside the prefill profile takes the tiled route: from
// kTiledSpeedMinTokens on a native BF16 MMA where its 128x128 tiles fill the SMs (kSpeedFill).
bool tiled_speed_pays(std::int32_t n, std::int32_t tokens);
// Outside the prefill profile the staged MMA tile of a BF16 weight from kRmmaMidMinTokens, the
// largest whose grid still fills the SMs; nullopt where none does or none admits the weight.
std::optional<Route> staged_speed_route(const Problem& problem, const Weight& weight,
                                        std::int32_t tokens);
// A BF16 weight's calls of the prefill band (few_rows_rule, staged_rule): of up to kFewRows rows,
// two of the staged tile's, they split K among a CTA's warps; over a K under kStagedMinK, where the
// split ends (invariant_rmma), they take the register MMA's tiles, not the staged ones.
inline constexpr std::int32_t kFewRows    = 256;
inline constexpr std::int32_t kStagedMinK = 512;
// The register MMA with K split among a CTA's warps, for a BF16 weight of few rows in a prefill's
// call; nullopt for any other weight.
std::optional<Route> few_rows_route(const Problem& problem, const Weight& weight,
                                    std::int32_t tokens);
// The invariant profile's register MMA: the decode split of K for every T.
int invariant_rmma(std::int32_t k, std::int32_t tokens);
// The W4A4 tile's schedule.
int heuristic_w4a4(const Problem& problem, std::int32_t tokens);
// The FP8 tile's schedule.
int heuristic_fp8_block(const Problem& problem, std::int32_t tokens);
// Index of the register-MMA schedule with this shape (generic_gemm_launch.cuh's list); 0 where
// none has it. A cluster split asks for the C == 1 schedule on a build without them.
int rmma_index(int warps_m, int warps_k, int m_tiles, int n_tiles, int cluster = 1);
// Whether the device's BF16 MMA is native (sm_80 and up); a device that cannot be queried counts
// as native.
bool bf16_mma_native();
// The NVFP4 tiled route in the order of the register MMA with WarpsK = `classes`, for calls of two
// token tiles or more whose tiles give every SM at least one CTA; nullopt otherwise.
std::optional<Route> nvfp4_tiled_route(const Problem& problem, const Weight& weight, int classes,
                                       std::int32_t tokens);
// Volta's HMMA route of the verify widths (1..volta_hmma_max_tokens(speed) tokens of a format of
// volta_hmma_codec without tensor mma.sync, outside the vector kernel's and R8's widths); nullopt
// elsewhere. `speed`: the call's profile.
std::optional<Route> volta_hmma_route(const Problem& problem, const Weight& weight,
                                      std::int32_t tokens, bool speed = volta_speed_profile());
// Volta's register-MMA route of a BF16 verify of 17..kVoltaBf16MaxTokens tokens, where it is ahead
// of the tiled one; nullopt elsewhere.
std::optional<Route> volta_bf16_route(const Problem& problem, const Weight& weight,
                                      std::int32_t tokens, bool speed);
// The maintainer's route pin for the call's band (ops/route_pins.h), where its family can compute
// the call; notes the pin ledger. nullopt: no pin, or the band's pin cannot compute it.
std::optional<Route> pinned_route(const Problem& problem, const Weight& weight, std::int32_t tokens,
                                  bool prefill);
// The automatic selection after the profiles, the probe and Volta's fixed routes
// (route_authorities.cpp): the route tables, the dense tuner and the rules.
Route auto_route(const Problem& problem, const Weight& weight, std::int32_t tokens, bool prefill);
// The MMQ prefill gate's answer for the current device (core/measured_boards.h
// mmq_prefill_gate), with its donor and disposition; the unmeasured default where no device
// answers.
measured::GateAnswer mmq_prefill_device_gate();

// The codecs the tiled route takes on this GPU: tiled_supports, and Q8 where tensor mma.sync is
// missing (Volta): elsewhere Q8 has its own kernels, on Volta those tiles run on FMAs.
bool tiled_takes(WeightCodec codec);

// The I8 tile of a call: the one with the fewest tile-waves weighted by its tile's work over its
// share of the int8 peak (kI8Eff), of those that fit the build: the largest tile while its grid
// fills the SMs, a smaller one where it would leave them idle. Every schedule gives the same
// bytes, so the choice may vary with T. -1 where none fits.
int i8_pick(const Problem& problem, QType qtype, std::int32_t tokens);

// The quantized activation's planes a route reads from the caller's workspace, in bytes, in the
// order run_route allocates them (generic_workspace.cpp; W4A4 has no sums plane: 0). Shared so
// that run_route (generic_gemm.cpp) allocates by the description the workspace query sizes.
struct ActivationPlanes {
    std::size_t codes = 0, scales = 0, sums = 0;
};

ActivationPlanes activation_planes(Route route, std::int32_t k, std::int32_t tokens);

// Shared by the selection and the workspace queries (generic_select.cpp).
std::int32_t vec_max_tokens();
bool volta_tiled_qtype(QType qtype);
bool volta_cutlass_qtype(QType qtype);
bool volta_cutlass_only_qtype(QType qtype);

// The route cost model (generic_cost.cpp). price_routes hands `take` every admitted route it
// prices with its time (the A16 scale applied); false where the facts have no roofline (nothing
// priced). cost_route: the cheapest of them.
using PricedRoute = std::function<void(Route, double)>;
// The column tile ggml's matrix kernel runs a call of `tokens` columns with on `d`, as the price
// takes it (a8_candidates, #789): the kernel's own work table where the generation and the format
// take it (core/mmq_columns.h, a launch law's pick on Turing), else 8-column steps up to a tile;
// never wider than the tile the board's shared memory holds for the format. One slice's width:
// tokens past kMmqPrefillSlice run as slices.
[[nodiscard]] int mmq_column_width(const DeviceClass& d, const Problem& problem,
                                   std::int32_t tokens);
bool price_routes(const Problem& problem, const Weight& weight, std::int32_t tokens,
                  const PricedRoute& take);
std::optional<Route> cost_route(const Problem& problem, const Weight& weight, std::int32_t tokens);

// The bytes a weight value of the call's matrix takes, as price_routes, a8_candidates and
// route_traffic read them (#640, #704): the weight's bytes over the rows it holds (Weight::n),
// never fewer than the call reads (call_weight_rows), so a slice of a fused parent
// (segmented_projection: the whole parent with the call's rows in Problem::n) reads its rows'
// share of the payload. A row view (native_weight of part of a parent: its own rows in n, its
// parent's payload) is priced by Weight::priced_bytes, the bytes a standalone weight of its shape
// takes with its planes' padding: what the decision manifest's replay of the shape prices
// (route_query). Under SwiGLU each output row reads its gate and its up row: the value holds both
// (x2). A whole weight keeps payload_bytes / (n K), to the bit. A slice's share is proportional
// to rows: exact where the layout stores rows whole up to the planes' padding, within a 128-row
// scale tile for NVFP4 and the FP8 128x128 scales.
double bytes_per_weight(const Weight& weight, const Problem& problem);

// The weight-side admission of the A8 and A4 tiles and of R8 (generic_select.cpp, generic_gemm.cpp;
// their refusals name the reason).
bool allows_w4a8(const Weight& w, LinearPolicy policy);
bool allows_i8(const Weight& w, LinearPolicy policy);
bool allows_w4a4(const Weight& w, LinearPolicy policy);
bool allows_r8(const Weight& w, LinearPolicy policy);

} // namespace ninferno::ops::detail::generic
