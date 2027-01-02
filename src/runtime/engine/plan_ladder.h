#pragma once

// The plan ladder (docs/maintainer/deterministic-decisions.md, Plan levels): the startup memory
// plan is one rung of a declared ladder. The rungs come from the artifact (the model's own
// context), the options and the device's discrete facts only; the free Device memory, the one
// observation startup makes, picks the first rung that fits and sizes nothing itself. The rung's
// index and its sizes enter the decision fingerprint's plan section.
//
// The ladder, N the context ceiling (the model's own, under an automatic context's cap and an
// explicit --kv-capacity), C the concurrency, g = 2^(-1/16) (every step keeps about 95.7 % of the
// rung above it, less the rounding to whole pages), F = min(N, kPlanContextFloor). The floor
// quality is the poorest plan admitted with the class reserve kept: the context F (or the pinned
// one), a chunk of kPlanFloorQualityChunk (the configured one when narrower or pinned), and a
// cached Device state per lane without a Host tier, none with one. From the top:
//
//   top       N tokens for every request, a pool of C whole contexts, the default cached Device
//             states (two per lane), the widest automatic prefill chunk (kPlanWidestAutomaticChunk;
//             the configured one when pinned or wider);
//   wide      an automatic chunk halves down to the configured one (#1483: the width is speed
//             alone, the first thing given back);
//   extra     the second cached state of each lane gives way, one at a time, down to one per lane
//             (min(C, default));
//   pool      the pool steps down by g from C contexts to one;
//   states    with a Host tier (the fewest states 0: the Host keeps the StateImages) the cached
//             Device states step down to none; without one, one per lane stays. Before the pool
//             where N is asked for each request (a pinned context, an automatic one's cap), not
//             the model's own (DECISIONS 216);
//   rings     the pages a request has in the sliding layers' ring pool (EngineOptions::ring_pages)
//             step from a whole ring's down to kPlanRingPages, one at a time, where the context
//             would go below kPlanUsefulContext beside a drafter, below kPlanSteppedContext
//             without one: an answer of a thousand tokens has a whole ring, and one that outgrows
//             its share leaves its lane, which only a drafter or a start at all makes up for.
//             Before the context goes below kPlanUsefulContext a dense model's automatic chunk
//             goes to kPlanEqualChunk, which reads prompts as fast.
//             Under a KV lease alone, which lets a request grow past its share;
//   context   the context steps down by g from N to F, the pool one context; at F the rings step on
//             to kPlanFewestRingPages;
//   chunk     a configured chunk wider than the floor quality's halves down to it, at F;
//   survival  below the floor quality, admitted without the class reserve (Soft): with a class
//             reserve first the floor quality itself (the same content for less memory), then the
//             chunk halves down to 128, the remaining cached states go (down to 1 without a Host
//             tier), and with an automatic context the context steps on by g below F down to
//             min(N, kPlanSurvivalContext) and no shorter: an automatic context holds at least
//             1024 tokens, with or without speculation (#1442). A survival rung is served with a
//             warning.
//
// Where the configuration choice narrowed the chunk, for a drafter without room (DECISIONS 197) or
// for a longer request where nothing holds the asked context (DECISIONS 216), the top's context and
// pool are tried at the wider chunks first, the usual one, its half and so on, each with fewer and
// fewer cached states. The choice reads an estimate of an idle card, the
// selection the memory measured beside the weights, some 0.4 GiB more on one: an explicit pool
// leaves it to the chunk. An automatic one takes it for its context, at the narrowed chunk.
//
// Every step lowers one axis and keeps the others, so the content (context, KV tokens, cached
// states, chunk) never grows down the ladder, but for the cached states a narrower chunk gets back
// there: with the selection's first fit, more free memory never selects less (the warm-up may move
// the rung by what it kept, and never refuses what less free memory served while the probe's
// lasting graph memory does not grow with the probed rung's context; when it does, a refusal band
// of a few MiB can appear at the very bottom of the ladder, a refusal and never an out-of-memory).
// An explicit option pins its axis: --max-context the context (also an explicit --kv-capacity,
// which bounds one request), --kv-capacity the pool, --device-state-slots the states,
// --prefill-chunk the chunk; the ladder then steps only the others (no context steps with the
// context pinned). Equal consecutive rungs are listed once.
//
// Everything here is pure: no CUDA, no clocks, no files. The Engine passes the costs in.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno {
struct DeviceClass;
} // namespace ninferno

namespace ninferno::runtime {

// The shortest context the context steps reach before the survival rungs (the model's own when
// shorter): kAutomaticContextFloor.
inline constexpr std::uint32_t kPlanContextFloor = 8192;
// The shortest survival context the steps reach (master's automatic minimum, 1024 tokens): no
// automatic context is shorter (#1442).
inline constexpr std::uint32_t kPlanSurvivalContext = 1024;
// The floor quality's prefill chunk: narrower chunks are survival rungs (the class reserve given
// up first). The configured chunk when it is narrower.
inline constexpr std::uint32_t kPlanFloorQualityChunk = 1024;
// The ring pages a request keeps while the context is above its floor, and the fewest: 768 tokens,
// a short question with its answer, and 320. A request past them takes what others leave.
inline constexpr std::uint32_t kPlanRingPages       = 12;
inline constexpr std::uint32_t kPlanFewestRingPages = 5;
// The narrowest chunk that reads a dense model's prompts as fast as the floor quality's (within 1
// %, kPlanWidestAutomaticChunk's measurement). Its workspace is 11 ring pages less on Gemma 4 12B,
// of the 136 that eight whole rings take.
inline constexpr std::uint32_t kPlanEqualChunk = 512;
// The widest automatic prefill chunk (#1483): the top rungs prefill plan_widest_chunk tokens per
// call and give the width back, halving down to the configured chunk, before anything the asked
// context, the pool, the cached states or the drafter hold. An MoE's prefill grows with the tokens
// each routed expert takes from a chunk; past kPlanSaturatedTokensPerExpert twice the chunk, and
// its workspace, buys 2 to 3 % more (the choice's kMoeChunkShare, DECISIONS 439); a dense model's
// prefill does not grow past the floor quality's chunk (RTX 3060, Qwen3.5-9B and Gemma 4 12B: 512
// to 4096 within 1 % at 512, 4K and 32K tokens), so it keeps that chunk.
inline constexpr std::uint32_t kPlanSaturatedTokensPerExpert = 256;
inline constexpr std::uint32_t kPlanWidestAutomaticChunk     = 4096;
// Under expert offload a call copies the experts its layer lacks once whatever its width, beside
// the attention and the recurrence of the next layer. At 32768 tokens those hide the copies (RTX
// 5070 Ti, Qwen3.6 35B: 0.5 s of copies in 3.0 s of a 30K prompt; DECISIONS 339): a wider call has
// nothing left to save.
inline constexpr std::uint32_t kPlanWidestOffloadChunk = 32768;

// The widest automatic chunk of a model. A mixture of experts: the narrowest power of two from the
// floor quality's chunk at which every routed expert takes kPlanSaturatedTokensPerExpert tokens on
// average, at most kPlanWidestAutomaticChunk. A dense model (experts 0): none (0), its configured
// chunk stays the top; on Volta kPlanWidestAutomaticChunk, for there each call first decodes its
// matrix to FP16, whatever its width: 1.2 s of the 7.9 s a GV100 reads 23,500 tokens in at 1024 a
// call (Qwen3.5 9B Q4_K_M; decision 494).
[[nodiscard]] std::uint32_t plan_widest_chunk(std::uint32_t experts,
                                              std::uint32_t experts_per_token,
                                              int compute_capability = 0) noexcept;

// The families (family_registry.cpp model types; a test holds each to that table, so a rename fails
// it instead of widening again) whose MoE keeps its configured chunk: no real start at the wide
// chunk has been checked yet.
inline constexpr std::array<std::string_view, 1> kPlanUnwidenedFamilies{"nemochonk"};

// Whether a family's MoE takes the widest automatic chunk: every family but
// kPlanUnwidenedFamilies.
[[nodiscard]] bool plan_family_widens(std::string_view model_type) noexcept;

// What the kernel warm-up takes for good after the selection's measurement besides the planned
// graphs. Declared by the card, not measured, so --plan and a start's selection say the same; the
// start selects again once it is measured.
//   The stack: the driver keeps the largest frame of the kernels' for every thread the card can
//   hold (SMs x threads an SM x frame, measured on ten cards to its steps of 2 MiB).
//   The kernels' code: 58 MiB at most, beside the probe's graphs (Qwen3.8 27B on an RTX 4090; 18
//   on an RTX 5090, 6 to 36 for smaller models).
inline constexpr std::uint64_t kPlanKernelCodeBytes = std::uint64_t{64} << 20;

// The largest frame of a plan's kernels, over the families, formats and KV codecs of decision
// 185's table: 400 to 496 bytes; on Turing 48 to 128, and up to 336 with routed experts (tiles of
// the IQ formats, the attention of two KV heads). tools/audit/plan_frames.sh reads it for any
// artifact; ninferno_engine_warm_up_real_test fails where a plan's kernel asks for more.
[[nodiscard]] constexpr std::uint64_t plan_frame_bytes(int compute_capability,
                                                       bool experts) noexcept {
    if (compute_capability != 75) { return 512; }
    return experts ? 336 : 128;
}

[[nodiscard]] std::uint64_t plan_warm_up_allowance(const DeviceClass& card, bool experts) noexcept;
// The VRAM class: the device's total memory rounded down to this grain, so the same chip with a
// few MiB more reserved by its firmware keeps one class.
inline constexpr std::uint64_t kPlanVramClassGrainBytes = std::uint64_t{256} << 20;

// The axis a rung stepped from the one above it.
enum class PlanStep : std::uint8_t {
    Top,
    ExtraStates,
    Pool,
    States, // with a Host tier after the pool, else (the rest) in the survival range
    Rings,
    Context,
    Chunk,
    Survival,
};

[[nodiscard]] std::string_view plan_step_name(PlanStep step) noexcept;

struct PlanRung {
    std::uint32_t max_context   = 0;
    std::uint32_t kv_pages      = 0; // Main KV pages of the pool (64 tokens each)
    std::uint32_t cached_states = 0; // cached Device StateImages beside the active ones
    std::uint32_t prefill_chunk = 0;
    std::uint32_t ring_pages    = 0; // EngineOptions::ring_pages (0: whole rings, or none)
    PlanStep step               = PlanStep::Top;
    // Below the floor quality (a survival rung keeps the axis it stepped: "survival chunk"),
    // admitted without the class reserve: served with a warning.
    bool survival = false;

    friend bool operator==(const PlanRung&, const PlanRung&) = default;
};

struct PlanLadderInputs {
    std::uint32_t context_ceiling = 0; // N
    bool context_pinned           = false;
    bool context_capped           = false; // N is an automatic context's cap, not the model's own
    std::uint32_t concurrency     = 1; // C
    std::optional<std::uint32_t> kv_tokens_pinned;
    std::optional<std::uint32_t> states_pinned;
    std::uint32_t states_default = 0; // the automatic count at the top (two per lane)
    std::uint32_t states_minimum = 1; // 0 with a Host tier
    std::uint32_t prefill_chunk  = 1024;
    bool chunk_pinned            = false;
    // An automatic chunk's widest (kPlanWidestAutomaticChunk): the top rung takes it, and it halves
    // down to prefill_chunk before any other axis steps. 0 or not wider: prefill_chunk is the top.
    std::uint32_t widest_chunk = 0;
    // The usual chunk, where the choice narrowed an automatic prefill_chunk from it (0: it did
    // not).
    std::uint32_t narrowed_from = 0;
    // The pages of a whole sliding ring where the plan may give a request fewer; 0: it may not.
    std::uint32_t whole_ring_pages  = 0;
    std::uint32_t ring_pages_pinned = 0;     // EngineOptions::ring_pages as asked (0: not)
    bool dense                      = false; // no routed experts: kPlanEqualChunk applies
    bool drafts = false; // a drafter is served: kPlanUsefulContext for the rings
    // A class reserve applies beside the pool (plan_class_reserve above the base margin: WDDM, a
    // GPU sharing the host's memory). The survival range then starts with the floor quality
    // without it; without one that rung would repeat the one above.
    bool class_reserve = false;

    friend bool operator==(const PlanLadderInputs&, const PlanLadderInputs&) = default;
};

// The pages one request's context takes, and the pool bounds of C of them.
[[nodiscard]] std::uint32_t plan_context_pages(std::uint32_t max_context);

// x * 2^(-step/16), rounded down, in exact integer arithmetic (the same on every host).
[[nodiscard]] std::uint32_t plan_scaled(std::uint32_t x, std::uint32_t step) noexcept;

// The ladder's candidates, top first. Pure: they depend only on `inputs`.
[[nodiscard]] std::vector<PlanRung> plan_ladder(const PlanLadderInputs& inputs);

// The first rung at the configured chunk `chunk` (0 when the top is): the rungs above it differ
// from it in their wider automatic chunk alone (#1483), so the warnings and advice that weigh what
// a lower rung gave up count from it.
[[nodiscard]] std::size_t plan_first_configured_rung(const std::vector<PlanRung>& rungs,
                                                     std::uint32_t chunk) noexcept;

// The ladder: the candidates that take fewer bytes than every rung kept above them (a narrower
// chunk's longer context only where it is cheaper than the floor at the wider chunk; an axis step
// that saves nothing, as cached states of a model without recurrent state, is dropped), so the
// bytes fall strictly down the ladder. The survival range is pruned on its own: its rungs need
// less beside their bytes (no class reserve), so its first rung is kept whatever it costs against
// the rungs above, and the bytes fall strictly within it. The top rung is always kept; a candidate
// the family cannot plan (nullopt) is dropped. Pure: `bytes(i)` is candidate i's Program
// reservation (with the graph allowance), from the artifact, the options and the device's facts.
[[nodiscard]] std::vector<PlanRung>
prune_plan_ladder(const std::vector<PlanRung>& candidates,
                  const std::function<std::optional<std::uint64_t>(std::size_t)>& bytes);

// What a rung costs on the device beside the weights. `bytes`: its Program reservation with the
// CUDA graph allowance (KV, cached states, workspace, graphs); `held_bytes`: the same without the
// allowance, once a warm-up probe has built the graphs and the driver holds their memory (only a
// WarmUp admission reads it, which takes the last rung only: the Engine plans it for that rung
// alone and leaves it 0 elsewhere); `pin`: the page tables pinning the rung's Host tier takes
// (2 MiB per pinned GiB).
struct PlanRungCost {
    std::uint64_t bytes      = 0;
    std::uint64_t held_bytes = 0;
    std::uint64_t pin_bytes  = 0;
};

// nullopt: the rung cannot be planned (the family refuses its shape).
using PlanRungCostFn = std::function<std::optional<PlanRungCost>(std::size_t rung)>;

// What the selection keeps beside a rung. `base`: the driver's own allocations (the automatic KV
// headroom, --kv-auto-headroom-mib; 0 with an explicit --kv-capacity, as before); `reserve`: the
// class reserve of a GPU Windows shares (WDDM, WSL 2) or one sharing the host's memory, which
// includes `base`; `allowance`: what the warm-up takes after the measurement (0 without one).
struct PlanMargins {
    std::uint64_t base      = 0;
    std::uint64_t reserve   = 0;
    std::uint64_t allowance = 0;
};

// The class reserve: under WDDM an 8th of the VRAM class, at most 4 GiB, on a card driving the
// display, a 32nd, at most 1 GiB, on a headless one; on a GPU sharing the host's memory an 8th, at
// least 4 GiB; else 0. The driver model, the display and the integrated flag are discrete facts.
[[nodiscard]] std::uint64_t plan_class_reserve(std::uint64_t total_bytes, bool paravirtual,
                                               bool drives_display, bool integrated) noexcept;

// How a rung was admitted:
//   Kept      with every margin: the class reserve and the warm-up allowance;
//   Soft      a survival rung (at or below the floor quality) without the class reserve (a
//             warning when the reserve is not 0);
//   WarmUp    the last rung without the allowance and the graph allowance, when nothing fits with
//             them: the warm-up measures the graphs and keeps the rung only if it then fits (an
//             asked plan master served on the measured graphs).
enum class PlanReserve : std::uint8_t { Kept, Soft, WarmUp };

[[nodiscard]] std::string_view plan_reserve_name(PlanReserve reserve) noexcept;

struct PlanSelection {
    std::size_t rung    = 0;
    PlanReserve reserve = PlanReserve::Kept;

    friend bool operator==(const PlanSelection&, const PlanSelection&) = default;
};

// The bytes a rung needs from the free memory under an admission (Kept: every margin; Soft:
// without the class reserve; WarmUp: the held bytes beside the base margin only).
[[nodiscard]] std::uint64_t plan_needed_bytes(const PlanRungCost& cost, const PlanMargins& margins,
                                              PlanReserve reserve) noexcept;

// The first rung at or below `from` whose need fits `free_bytes`: one pass, each rung needing its
// bytes, the allowance and (outside the survival range) the class reserve, so more free memory
// never picks a lower rung, and as the content never grows down the ladder, never selects less;
// when none does, the last rung if it fits on the warm-up's measurement (WarmUp). nullopt: none
// fits.
[[nodiscard]] std::optional<PlanSelection>
select_plan_rung(const std::vector<PlanRung>& ladder, const PlanRungCostFn& cost,
                 std::uint64_t free_bytes, const PlanMargins& margins, std::size_t from = 0);

// Whether a plan gives `bytes` of its free memory to what makes a round faster and serves nothing
// by itself (the verify head's bound, models/common/verify_head.h). `without` and `with`: the rungs
// selected before and after, null where none fits with its allowance. The rung stays; or it gives
// up half of its spare states at most and nothing else, as every chat then keeps one, and another
// comes back from Host memory; or it steps down for a sixteenth of the memory at most. An option
// the user set is pinned in every rung.
[[nodiscard]] bool plan_gives(std::uint64_t bytes, std::uint64_t free_bytes,
                              const PlanRung* without, const PlanRung* with) noexcept;

// After the warm-up: the first rung from the chosen one down that fits the measured free memory
// (the allowance taken: what it was for is now measured). The chosen rung keeps the tier it was
// admitted at: a WarmUp rung (the last) needs its held bytes beside the base margin, no class
// reserve, and stays or is refused; a Kept or Soft one, and each rung below it, needs what the
// selection asked less the allowance.
[[nodiscard]] std::optional<PlanSelection>
verify_plan_rung(const std::vector<PlanRung>& ladder, const PlanRungCostFn& cost,
                 std::uint64_t free_bytes, const PlanMargins& margins, PlanSelection chosen);

// Whether the warm-up's checks plan the rung with the graphs held (no graph allowance): once a
// probe has built the rung's graphs, and from the first pass on for a WarmUp admission, which was
// made on the held bytes (the probe then measures the graphs; master held them before the
// warm-up as well).
[[nodiscard]] constexpr bool plan_graphs_held(PlanSelection chosen, bool probed) noexcept {
    return probed || chosen.reserve == PlanReserve::WarmUp;
}

// What a check of the warm-up loop found.
struct PlanCheck {
    std::optional<PlanSelection> kept; // nullopt: the measurement refuses the plan
    std::uint64_t measured = 0;        // the free memory it went by
};

// The highest rung a start may still move to from `chosen` once everything is measured: that of
// the same prefill chunk, whose widths the warm-up covered.
[[nodiscard]] std::size_t plan_highest_measured_rung(const std::vector<PlanRung>& ladder,
                                                     std::size_t chosen);

// One check of the warm-up loop: the first rung that fits the free memory, from `top` down, at the
// tier of `chosen`. `free_now` is less by `left`, what the widths' kernels left on the card. Until
// a probe has made the rung's graphs (`held`, plan_graphs_held) the rest of the allowance is still
// kept, with the planner's bound for the graphs: from then on all the warm-up takes is measured,
// and nothing is. `taken`: what was taken beside it (graph memory a WDDM driver gave back, a
// probe's shortfall). `cost` plans with the graphs held when `held`.
[[nodiscard]] PlanCheck plan_warm_up_check(const std::vector<PlanRung>& ladder,
                                           const PlanRungCostFn& cost, std::uint64_t free_now,
                                           std::uint64_t left, std::uint64_t taken,
                                           const PlanMargins& margins, PlanSelection chosen,
                                           bool held, std::size_t top);

// "262,144 tokens x 4 contexts, 8 cached states, chunk 1024" for a rung of C lanes.
[[nodiscard]] std::string describe_plan_rung(const PlanRung& rung, std::uint32_t concurrency);

// What the requests of a pool hold of it at once, for people: "162,752 tokens for 8 requests:
// 32,768 each for up to 4 at once, 20,344 each for all" (`useful`: the context a request is
// promised, or the longest one it may take where that is less).
[[nodiscard]] std::string describe_pool_share(std::uint64_t kv_tokens, std::uint32_t concurrency,
                                              std::uint32_t useful);

// The same of the sliding rings where the requests share them (PlanRung::ring_pages of
// `whole_pages`), with the cached states' pages: "6,144 tokens for 8 requests: 1,088 each for up to
// 5 at once, 768 each for all, ...".
[[nodiscard]] std::string describe_ring_share(std::uint32_t ring_pages, std::uint32_t whole_pages,
                                              std::uint32_t concurrency,
                                              std::uint32_t cached_states);

} // namespace ninferno::runtime
