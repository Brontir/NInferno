#pragma once

// The generic path's route selection as an ordered list of named authorities (#614, step A1).
//
// An authority is a function of the Ask (the profile, the width and the round's lanes, resolved
// once at entry), the Problem and the Weight. It answers with a route and the evidence the route
// rests on, or abstains. select_route, auto_route and heuristic_route (generic_gemm.h) walk the
// three lists below in the order of the old cascades, and the first answer wins: the routes are
// the ones those cascades gave (ninferno_selector_golden_test holds them byte for byte); what is
// new is that every answer names its authority and its evidence.
//
// The precedence over evidence (#614 F1, the Ask's RoutePolicy: --route-policy, ops/route_pins.h).
// Legacy is the order alone: the first answer wins, as above. Evidence demotes, in the auto list
// (auto_answer), an answer whose evidence is Borrowed or Transferred (a route-table entry measured
// on another board: lent by a farther table, or the nearest table past kCarryDistance) below the
// ranker: the walk goes on past it (the dense tuner's entry, measured here, may still answer), then
// the ranker answers (the cost model where it prices the call, else the rules) and the dense
// tuner's prefill band may refine that answer as usual. Where the ranker has no candidate (its
// answer is the scalar route of scalar-fallback, which only stands where no rule names a route the
// build admits) the demoted answer stands, its evidence unchanged. Never demoted: Pin, Measured
// (this board's own table, the dense tuner), Carried (a board within kCarryDistance, every quantity
// compared), Predicted and Ranker. The select list (the profiles, the probe, the pins, Volta's
// fixed routes) and the rules list are walked as under Legacy: the rules' one answer that can be
// Transferred (mmq-prefill-gate) comes after the cost model already, and answers where the cost
// model abstains (the prefill band, no clocks, NVFP4). Relative, the release's policy, and
// Shortlist ask a list of their own first (relative_selector.h, shortlist.h) and walk as Evidence
// does where it abstains.
//
// Evidence kinds. Pin: a maintainer's choice (a route pin, a route probe). Measured: timed on this
// board (a route table measured here, the dense tuner's entry of this class and build, the R8
// decode table of this board). Ranker: the cost model where it prices the call, else a rule (a
// derivation from the card's facts, or a literal of one or more measured cards, fitted there and
// applied to every board). The printed kind does not tell these apart and names no donor; the cost
// model and a rule differ in Evidence::ranker, which is not printed. Carried: a
// measurement of a board within kCarryDistance (core/measured_boards.h), every quantity compared.
// Transferred: a measurement of a farther board, carried by the authority's own rule. Borrowed: an
// exact-key entry taken from a farther table because the nearest lacked it (route_table.cpp
// fill_from). Predicted: the engine analyzer's answer at T 1-8, and T 9-16 on kVerifyChips
// (below), priced from this board's facts and the build's kernel facts, nothing measured on any
// card. The analyzer's T 9-32 bands (routes/pick) are read nowhere since #1229: past the
// analyzer's widths the tables, the tuner and the ranker answer.
//
// The analyzer at T 1-8, and T 9-16 on kVerifyChips (the switch to one decision source, #1227 and
// #1291). Its ranked lists (route_analyzer.cpp device_routes) answer every decode and verify call
// of those widths outside the prefill profile, priced at the call from this board's facts, at any
// distance from a table: the select list's last authority ("analyzer", after the pins and Volta's
// fixed routes) takes the first route of the call's list that its policy, profile and build admit,
// as Predicted. The route tables, the dense tuner and the rules answer those widths only where the
// analyzer prices no list (a held chip or a held format at T 1-8, sm_80, Volta, an A4 call), or no
// route of the list is admitted.
//
// Past the analyzer's widths (a verify round of several sequences, a decode batch): a table's
// bands answer at the call's width through T = 64, the verify widths of one to eight sequences;
// past it one class, 65 up, read at T = 128 (else the band reaching widest into 65-128;
// route_table.h width_class_top). A claiming entry keeps its exact widths, and the prefill
// profile's calls of T
// >= 17 keep their own bands.

#include "ninferno/option_enums.h"
#include "ops/generic/generic_gemm.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace ninferno::ops::detail::generic {

// The route profile of a call (ninferno/ops/prefill_routes.h): Speed (decode, verify and the
// speed bands by T), Prefill (one route per problem from 17 tokens, whatever the width) and
// Invariant (the register MMA's decode split at every width).
enum class Profile : std::uint8_t { Speed, Prefill, Invariant };

[[nodiscard]] constexpr const char* profile_name(Profile p) noexcept {
    switch (p) {
    case Profile::Speed:
        return "speed";
    case Profile::Prefill:
        return "prefill";
    case Profile::Invariant:
        return "invariant";
    }
    return "speed";
}

// What is asked of the authorities, resolved once per call.
struct Ask {
    Profile profile;
    std::int32_t tokens;
    int lanes; // the round's sequences (ops::round_lanes()): the MMQ verify rule reads it
    // The precedence over evidence (ops::route_policy() at resolve_ask / ask_below_profiles).
    RoutePolicy policy = RoutePolicy::Legacy;
    // Whether a companion of the graph under capture reads the call's weight ahead of it where the
    // ring tile takes it (calls_followed): the tile's verify rule reads it.
    bool followed = false;

    // The prefill band, 17 tokens or more: every call of the prefill profile, for a narrower one
    // asks for the band's first width (ops::prefill_route_tokens).
    [[nodiscard]] bool prefill_band() const noexcept {
        return profile == Profile::Prefill && tokens >= kPrefillBandMinTokens;
    }

    [[nodiscard]] bool prefill() const noexcept { return profile == Profile::Prefill; }
};

// An NVFP4 call of 17 tokens or more that is no round's: it keeps a prefill's one summation order,
// so neither the ring tile nor the ranking takes it from its shape's own kernel.
[[nodiscard]] bool wide_outside_round(const Ask& ask, QType qtype);

// The ring tile where its verify rule has the call (ring_verify_route), a round's or a narrow one.
[[nodiscard]] std::optional<Route> ring_verify_ruled(const Ask& ask, const Problem& problem,
                                                     const Weight& weight);
// The same where the ranking leaves the call to the rule (ranking_answers_ring).
[[nodiscard]] std::optional<Route> ring_verify_answer(const Ask& ask, const Problem& problem,
                                                      const Weight& weight);

// Whether the dense calls launched on this thread now are of a graph whose companion reads their
// weights ahead of them (core/weight_walk.h WeightWalk::reads_ahead). run() and run_registered()
// say it of their call's stream while they last.
[[nodiscard]] bool calls_followed() noexcept;

class ScopedFollowed {
public:
    explicit ScopedFollowed(bool followed) noexcept;
    ~ScopedFollowed();
    ScopedFollowed(const ScopedFollowed&)            = delete;
    ScopedFollowed& operator=(const ScopedFollowed&) = delete;

private:
    bool previous_;
};

// The Ask of a call entering select_route: Invariant while the invariant profile is active, else
// Prefill or Speed by `prefill`, the round's lanes as they stand.
[[nodiscard]] Ask resolve_ask(std::int32_t tokens, bool prefill);
// The Ask of a call below the profiles (auto_route, heuristic_route: the pins' A16 answer, the
// tuner's baseline): Prefill or Speed by `prefill` whatever profile is active.
[[nodiscard]] Ask ask_below_profiles(std::int32_t tokens, bool prefill);

// The profile filter (#614, step A2): whether the Ask's profile lets `route` answer. It is the one
// place the profiles' contracts are stated; the authorities (route_authorities.cpp) and the route
// table's loader (route_table.cpp) both ask it. What a route can compute at all (the format, the
// policy, the build, the device's features) is route_admits' half, not this one.
//
// The prefill band (Ask::prefill_band): a pin's, a table's or the tuner's route is one per problem,
// so it must sum in the order every width shares (route_is_token_invariant). The rules of the ring
// tile, the wide one and ggml's matrix kernel answer beside it: they pick by the call's width
// (prefill_routes.h). With a weight, a format with a tiled codec keeps its tiled route there (the
// tiled and register-MMA families sum in different orders); the loader has no weight and does not
// ask that half. Under the speed and invariant profiles every route passes.
[[nodiscard]] bool profile_admits(Route route, const Ask& ask, const Weight* weight = nullptr);

// Under the prefill profile a route that stands in for `reference` (a table's prefill route, the
// rules' choice) must sum as it does, so a prefill token's bytes do not depend on which of the two
// its call's width took (same_summation). Other profiles: every route passes.
[[nodiscard]] bool profile_admits_as(Route route, const Ask& ask, Route reference);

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
    std::string_view source;      // the authority's name (an authority list's entry)
    // The board or table class the answer was measured on, for a Carried, Transferred or Borrowed
    // answer (a route table's class, an R8 decode table's board id, a gate's donor board); empty
    // where the answer is this board's own, a pin's or a ranker's.
    std::string donor;
    double distance = 0; // board_distance to the donor (0: this board)
    // The policy the walk ran under, and under RoutePolicy::Evidence the first answer it demoted
    // (its authority and kind; empty `demoted_source`: none), which Legacy would have taken.
    RoutePolicy policy = RoutePolicy::Legacy;
    std::string_view demoted_source;
    Kind demoted_kind = Kind::Ranker;
};

// Whether `policy` demotes an answer of `kind` below the ranker (see the header's comment):
// Borrowed and Transferred under RoutePolicy::Evidence, nothing under Legacy.
[[nodiscard]] constexpr bool policy_demotes(RoutePolicy policy, Evidence::Kind kind) noexcept {
    return policy != RoutePolicy::Legacy &&
           (kind == Evidence::Kind::Borrowed || kind == Evidence::Kind::Transferred);
}

// Whether a demoted table answer keeps the call over the ranker's anyway (#614 F2): ggml's matrix
// kernel against the register MMA at 9 to 16 tokens, the one boundary the cost model does not price
// (the per-SM DRAM law of #785). F1's A/B on four boards (evidence over legacy, 190 cells each)
// lost only there: q4k a8 swiglu 12288x4096 at T 12 / 16, ggml_mmq -> rmma.m1.n2.w1x4, RTX 5070 Ti
// +45..+75 %, RTX 3060 +35 %, RTX 4060 Ti +4 %; every other moved cell was within 1.1 % or gained.
// Dispatch (auto_answer) and the dense tuner's skip (route_table.h table_route_kept, #808) read it.
[[nodiscard]] constexpr bool keeps_mmq_boundary(Route demoted, Route ranked,
                                                std::int32_t tokens) noexcept {
    return demoted.family == Family::GgmlMmq && ranked.family == Family::RegisterMma &&
           tokens >= 9 && tokens <= 16;
}

// The evidence kind of a route-table answer (route_table.h TableAnswer): Borrowed where a farther
// table lent the entry (`lent`), else Measured at distance 0, Carried within kCarryDistance and
// Transferred past it. The one classification route_table_entry prints and table_claims gates
// its claim by (#614 F1: under RoutePolicy::Evidence a claim of a Borrowed or Transferred entry
// does not move a call off its shape's own kernel).
[[nodiscard]] Evidence::Kind table_evidence_kind(bool lent, double distance) noexcept;

[[nodiscard]] constexpr const char* evidence_kind_name(Evidence::Kind k) noexcept {
    switch (k) {
    case Evidence::Kind::Pin:
        return "pin";
    case Evidence::Kind::Measured:
        return "measured";
    case Evidence::Kind::Ranker:
        return "ranker";
    case Evidence::Kind::Carried:
        return "carried";
    case Evidence::Kind::Transferred:
        return "transferred";
    case Evidence::Kind::Borrowed:
        return "borrowed";
    case Evidence::Kind::Predicted:
        return "predicted";
    }
    return "ranker";
}

[[nodiscard]] constexpr const char* evidence_ranker_name(Evidence::Ranker r) noexcept {
    switch (r) {
    case Evidence::Ranker::None:
        return "none";
    case Evidence::Ranker::Cost:
        return "cost";
    case Evidence::Ranker::Rule:
        return "rule";
    }
    return "none";
}

struct RouteAnswer {
    Route route;
    Evidence evidence;
};

// The evidence as the places a person or a tool reads a decision print it (#614, A3): "authority=
// <source> evidence=<kind>", and for an answer that names a donor " donor=<board or class>
// d=<distance>" (three decimals, locale independent); under RoutePolicy::Evidence then
// " policy=evidence", and where the walk demoted an answer " demoted=<source>:<kind>" (Legacy
// prints neither, so its lines are as before F1). One function for the description line
// (describe_text), the decision manifest's route_evidence section and the route tuner's CSV.
[[nodiscard]] std::string evidence_text(const Evidence& evidence);
// The two columns the route tuner's --selected-out ends its rows with: "<source>,<kind>" (the
// policy is the run's own, --route-policy, and is not a column).
[[nodiscard]] std::string evidence_columns(const Evidence& evidence);

// An authority: the first of a list to answer decides the call. nullopt: it abstains (its scope
// does not hold the call, or nothing it names is admitted).
using Authority = std::optional<RouteAnswer> (*)(const Ask&, const Problem&, const Weight&);

struct NamedAuthority {
    std::string_view name; // Evidence::source of its answers
    Authority answer;
};

// The three lists, in the order they are asked.
// select: the invariant profile, a route probe, Volta's tiled route, the maintainer's route pins,
// Volta's HMMA verify route; then auto.
[[nodiscard]] std::span<const NamedAuthority> select_authorities() noexcept;
// auto: the NVFP4 half-L2 rule, the route table (outside the int8 calls), the dense tuner's entry
// (outside the wide int8 calls); then the rules, whose answer the dense tuner's prefill band may
// replace (dense_tune_prefill_band: the one authority that refines an answer rather than precedes
// it, since the band is keyed by the rules' route).
[[nodiscard]] std::span<const NamedAuthority> auto_authorities() noexcept;
// rules: W4A4, the vector kernel, the cost model, R8 (its decode table, else its rules), the MMQ
// prefill gate, I8, W4A8, the MMQ verify rule, the tiled route, the staged MMA, the register MMA,
// its narrow fallbacks, the staged fallback and the scalar route, which always answers.
[[nodiscard]] std::span<const NamedAuthority> rule_authorities() noexcept;

// The analyzer authority's walk over a call's ranked list (route_analyzer::device_routes): the
// first route the call's policy, profile and build admit. An R8 route of a decode call whose
// activation does not fit one CTA (r8_call_refusal DecodeFit; the analyzer refuses it too, r8_fits)
// is passed over, so the list's next route answers rather than the resolver demoting R8 to
// heuristic_rmma (#1214). A guard: device_routes already drops an R8 route that cannot fit at
// T 1 (route_analyzer.cpp), so with its lists the skip fires only where the two fit tests differ.
[[nodiscard]] std::optional<Route> analyzer_walk(std::span<const Route> ranked, const Ask& ask,
                                                 const Problem& problem, const Weight& weight);

// The Ask the authorities after the half-L2 rule see, and the ranking with them: an NVFP4 A16
// call of 17 tokens or more outside a round as the prefill profile's. Such a call takes one
// summation order at every width (route_authorities.cpp nvfp4_half_l2), which no speed ranking may
// reorder.
[[nodiscard]] Ask nvfp4_promoted(const Ask& ask, const Problem& problem, const Weight& weight);

// The summation order such a call keeps, for the ranking: nullopt for any other call; the K
// warps of the register MMA the half-L2 rule gives it (a token's order of summation depends
// on the K split alone, generic_select.cpp invariant_rmma), so every register-MMA schedule
// of that split writes the same bytes at every width and the ranking may order them; 0 where
// the rule leaves the call to the prefill profile's route, which nothing reorders. Reads
// the device's L2.
[[nodiscard]] std::optional<int> nvfp4_wide_k_warps(const Ask& ask, const Problem& problem,
                                                    const Weight& weight);

// Whether the dense tuner (--dense-tune, generic_tune.cpp) timed this call's width and its entry
// answers the evidence walk: a timing made on this board, in this start or its tune cache, at
// the maintainer's request. The ranking, fitted to races of other boards' kernels alone,
// leaves such a call to it (RelativeAbstain::Tuned).
[[nodiscard]] bool dense_tuned_here(const Ask& ask, const Problem& problem, const Weight& weight);

// The evidence walk's route for an ask of any policy: what the call takes where the relative
// ranking or a shortlist does not overrule it. The ranking measures its own first candidate
// against this one (relative_selector.h, RelativeAbstain::Margin). Under --dense-tune the walk
// reads the tuner's entry (dense-tune, off by default and a tainted start), so the walk's
// route and the margin's outcome with it follow what the tuner has timed.
[[nodiscard]] Route evidence_route(const Ask& ask, const Problem& problem, const Weight& weight);

// select_route, auto_route and heuristic_route with the evidence of the answer.
[[nodiscard]] RouteAnswer select_answer(const Problem& problem, const Weight& weight,
                                        std::int32_t tokens, bool prefill);
// Decline a ranked or shortlisted pick if the actual call would run a different route or
// preparation, and take the evidence walk's answer.
// The workspace-only adapter describes an aligned, contiguous, single-segment call.
[[nodiscard]] RouteAnswer select_launch_answer(const Problem& problem, const Weight& weight,
                                               bool prefill, const CallLayout& call);
[[nodiscard]] RouteAnswer select_launch_answer(const Problem& problem, const Weight& weight,
                                               std::int32_t tokens, bool prefill,
                                               std::optional<std::size_t> workspace_free);

// What run() launches a call on, and why.
struct Launch {
    RouteAnswer answer;
    Route executed; // past the launch's own demotions (resolve_route)
};

[[nodiscard]] Launch launch_answer(const Problem& problem, const Weight& weight, bool prefill,
                                   const CallLayout& call);
// The launches of a gate's and an up weight's calls on one x, each a Store alone, laid out as
// `call` says but for its first row and with the workspace such a call is given, where the two run
// as a pair on ggml's kernel `family`; nullopt where they run apart. A pair saves a quantization of
// x and the kernel that multiplies the two planes, and the timing of a half alone sees neither:
// with the quickest kernel of each half two calls and silu_mul take 1 % less to 3 % more than the
// pair on the vector kernel (the means of four to six pairs of formats at one to four tokens, four
// boards of three generations). So a half that the ranking, a duel or a measured table sends to
// another kernel does not part the pair: the evidence walk's answer keeps it. The tile beside a
// companion does, for a start gave it to the half by the time of whole rounds, pairs and all.
[[nodiscard]] std::optional<std::array<Launch, 2>>
gated_pair_launches(Family family, const PairHalf& gate, const PairHalf& up, bool prefill,
                    CallLayout call);
[[nodiscard]] RouteAnswer auto_answer(const Ask& ask, const Problem& problem, const Weight& weight);
// workspace_free_route (generic_gemm.h) with the evidence of the walk that gave the route it hands
// on: the selection's own where the call keeps its route.
[[nodiscard]] RouteAnswer workspace_free_answer(const RouteAnswer& selected, const Problem& problem,
                                                const Weight& weight, std::int32_t tokens,
                                                bool prefill, bool workspace);
// The invariant profile's route of a call its ring does not take: the register MMA in one summation
// order at every width, the scalar route (one lane order an element) for what that cannot read.
[[nodiscard]] RouteAnswer invariant_a16_answer(const Problem& problem, const Weight& weight,
                                               std::int32_t tokens);
[[nodiscard]] RouteAnswer heuristic_answer(const Ask& ask, const Problem& problem,
                                           const Weight& weight);
// Whether auto_answer answers a call of `tokens` before the dense tuner's entry could (#1018): the
// NVFP4 half-L2 rule, or the route table's answer as the route-table authority gives it (after the
// NVFP4 promotion; none for the int8 calls the tables stand aside for, or a route that
// route_admits or profile_admits refuses) and the route policy keeps (not demoted; or demoted where
// the ranker's route `ranked` is the scalar fallback, or at the MMQ boundary, keeps_mmq_boundary).
// Two kept cases are not answered before the entry; the tuner leaves them untimed so that the
// dispatch's measured answer stands: a demoted table answer the policy keeps (the dispatch reads
// the entry first there; table_route_kept's rule), and, with a native BF16 MMA, a width the MMQ
// verify rule holds for a round of several sequences (measured end to end; the entry has no lanes
// key).
// The dense tuner leaves such a width or band untimed; elsewhere the dispatch reads the tuner's
// entry, so it is timed (#808). It reads no tuner entry (the tuner asks it under its own lock).
[[nodiscard]] bool answered_before_tuner(const Problem& problem, const Weight& weight,
                                         std::int32_t tokens, bool prefill, Route ranked);
// The ranker's answer: what auto_answer gives where neither the route table nor the dense tuner
// answers (the NVFP4 half-L2 rule, then the rules), under the Ask the call's rules see (an NVFP4
// A16 call of 17 tokens or more as the prefill profile's, nvfp4_promoted). The route a measured
// override would hand the call back to: tools/bench/route_table_prune.py compares the two.
[[nodiscard]] RouteAnswer ranker_answer(const Ask& ask, const Problem& problem,
                                        const Weight& weight);

} // namespace ninferno::ops::detail::generic
