#pragma once

#include "ninferno/option_enums.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninferno {

using TokenId = std::int32_t;

inline constexpr std::uint32_t kMaximumConcurrency               = 8;
inline constexpr std::size_t kMaximumContextCacheSessionKeyBytes = 256;
inline constexpr std::size_t kMaximumExplicitPromptCacheMarkers  = 4;
// Explicit markers plus the engine's automatic tool/leading-instruction/full-prompt candidates;
// one request's shared-prefix opportunities never exceed this (the frontend reserves this many).
inline constexpr std::size_t kMaximumPreparedPromptCacheCandidatesPerRequest = 7;
// Aggregate encoded image/video payload retained by one prompt, independent of item count.
inline constexpr std::size_t kMaximumPromptMediaBytes    = 256ULL << 20;
inline constexpr std::size_t kDefaultMediaCacheBytes     = 1ULL << 30;
inline constexpr std::size_t kDefaultMediaLiveBytes      = 2ULL << 30;
inline constexpr std::uint32_t kDefaultHostStateSlots    = 8;
inline constexpr std::size_t kDefaultHostKvCapacityBytes = 8ULL << 30;

// How the linear-attention layers keep their recurrent state between calls (--state-dtype).
// - FP32: --activations exact, and the families without an automatic choice.
// - BF16: half the bytes of every state slot and cached state image (Qwen 3.5 GDN layers). The
//   recurrence still runs in FP32 registers and rounds the state to the storage when it stores it
//   and at every 16-token chunk end of a prefill call, so the rounding feeds back, which is why it
//   is opt-in. On the chunk grid a prefill cut stays neutral: the call before it stores the state
//   one call carries past that point.
// - FP16: the same bytes as BF16 with an 11-bit significand instead of 8:
//   eight times finer rounding where the state stays inside FP16's range,
//   which the decayed GDN state does (stores saturate at 65504). The automatic choice of the
//   Qwen 3.5 families under --activations fast (EngineOptions::recurrent_state_automatic): over
//   a long stepwise decode it stays closer to FP32 prefill logits than BF16 does, and speeds up
//   batched decode by a few percent.
enum class RecurrentStateStorage : std::uint8_t {
    FP32,
    BF16,
    FP16,
};

[[nodiscard]] constexpr std::string_view
recurrent_state_storage_name(RecurrentStateStorage storage) noexcept {
    switch (storage) {
    case RecurrentStateStorage::BF16:
        return "bf16";
    case RecurrentStateStorage::FP16:
        return "f16";
    case RecurrentStateStorage::FP32:
        break;
    }
    return "f32";
}

// The storage a --state-dtype spelling names; nullopt for any other text.
[[nodiscard]] constexpr std::optional<RecurrentStateStorage>
parse_recurrent_state_storage(std::string_view text) noexcept {
    if (text == "f32") { return RecurrentStateStorage::FP32; }
    if (text == "bf16") { return RecurrentStateStorage::BF16; }
    if (text == "f16") { return RecurrentStateStorage::FP16; }
    return std::nullopt;
}

// The storage a --kv-dtype spelling names; nullopt for any other text.
[[nodiscard]] constexpr std::optional<KvCacheStorage>
parse_kv_cache_storage(std::string_view text) noexcept {
    for (const KvCacheStorage storage :
         {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value}) {
        if (text == kv_cache_storage_name(storage)) { return storage; }
    }
    return std::nullopt;
}

// How quantized linears treat their activations (--activations exact|fast|int8): the user's
// choice of 16, automatic (down to 4) or 8 bits.
// - Exact: 16-bit activations on every quantized linear at every width, BF16 or the ring kernel's
//   integers with a scale per 256 values (docs/cli.md). A request's tokens do not depend on its
//   batch neighbours, where its prompt is cut, the prefix cache or speculation (greedy agrees up
//   to BF16 logit ties). A model whose kernels have no 16-bit route refuses to load under Exact
//   rather than run another one.
// - Fast: each weight's recorded policy with the width-dependent routes: wide calls may encode
//   activations in four (NVFP4) or eight bits, so the answer can depend on the load. A dense
//   model's prompts take eight bits on attention matrices recorded for sixteen where that was
//   measured to pay (models/common/prompt_activations.h).
enum class ActivationMode : std::uint8_t {
    Fast,
    Exact,
    // Eight bits: every quantized linear is allowed int8 activations where its route has them
    // and none takes four, whatever the artifact recorded (a head or embedding recorded A16Only
    // keeps BF16). A W4A16 NVFP4 checkpoint thus runs W4A8 where Fast runs W4A4. May move
    // quality, so never the default.
    Int8,
};

// The one place the default is chosen.
inline constexpr ActivationMode kDefaultActivationMode = ActivationMode::Fast;

enum class EnginePurpose : std::uint8_t {
    Generation,
    CausalScoring,
};

enum class KvCapacityMode : std::uint8_t {
    Explicit,
    Automatic,
};

[[nodiscard]] constexpr std::string_view kv_capacity_mode_name(KvCapacityMode mode) noexcept {
    return mode == KvCapacityMode::Automatic ? "auto" : "explicit";
}

// What an automatic KV capacity leaves unplanned: the CUDA driver's own Device allocations that
// no plan models (streams, events, the code of kernels loaded on first launch, graph executables
// beyond their allowance). Everything else the runtime takes is in the Program's reservation (KV,
// cached StateImages, workspace, CUDA graph allowance) or was loaded before the free memory was
// measured (weights, a drafter). Measured with the reservation exact (explicit capacity, no
// headroom), the driver took up to about 20 MiB beyond the reservation while starting, and
// nothing more while serving (long prefills, decode, speculation, prefix reuse).
inline constexpr std::size_t kDefaultKvCapacityHeadroomBytes = 32ULL * 1024ULL * 1024ULL;

struct KvCapacityPolicy {
    KvCapacityMode mode                  = KvCapacityMode::Explicit;
    std::uint32_t explicit_tokens        = 2048;
    // What an automatic pool leaves the driver's own allocations (the plan ladder's base margin;
    // a GPU Windows shares keeps its class reserve beside it, runtime/engine/plan_ladder.h).
    std::size_t automatic_headroom_bytes = 0;

    [[nodiscard]] static constexpr KvCapacityPolicy
    explicit_capacity(std::uint32_t tokens) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Explicit, tokens, 0};
    }

    [[nodiscard]] static constexpr KvCapacityPolicy
    automatic(std::size_t headroom_bytes = kDefaultKvCapacityHeadroomBytes) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Automatic, 0, headroom_bytes};
    }
};

enum class ProposalHead : std::uint8_t {
    Full,
    Optimized,
};

// How many columns of its block a DFlash drafter computes in a round of the serving Engine
// (SpeculativeOptions and SpeculationLoad draft_width; ninferno-dense's and ninferno-gemma4's
// Sessions always draft the whole block). The drafts are the same K either way, but the block
// attention is bidirectional, so the width changes what the drafter proposes: its acceptance, and
// with it a sampled request's tokens, as any other drafter change would; a greedy request's tokens
// are plain decode's at every width.
enum class DFlashDraftWidth : std::uint8_t {
    // The engine's choice: Block for a launch of one row, Drafts for a launch of two rows or more
    // (a family that drafts only its K + 1 columns keeps Drafts at every width).
    Default,
    // Every column of the block the drafter was trained on (its block_size).
    Block,
    // The anchor and the round's K drafts only (K + 1 columns).
    Drafts,
};

enum class SpeculativeBackend : std::uint8_t {
    None,
    Mtp,
    DFlash,
    DFlash2,
};

// A shallower depth a request moves to when its acceptance watchdog trips at the depth above it,
// with that depth's own floor (a profile's break-even point for it).
struct SpeculationStep {
    std::uint32_t draft_tokens = 0;
    double acceptance_floor    = 0.0;
};

// A bound on speculation under decode load: a decode step of at least `lanes` rows verifies at
// most `draft_tokens` drafts per row, and at 0 its rows decode plainly (SpeculativeOptions::load).
// A DFlash round whose launch holds at least `lanes` rows drafts at `draft_width` (Default: the
// engine's choice for them) unless SpeculativeOptions::draft_width names one for every round. The
// width follows the launch's rows (its captured batch: one graph, one width), where the depth
// follows the step's; they differ when rows of the step decode plainly beside the launch.
// (draft_width made the struct 12 bytes, from 8.)
struct SpeculationLoad {
    std::uint32_t lanes          = 0;
    std::uint32_t draft_tokens   = 0;
    DFlashDraftWidth draft_width = DFlashDraftWidth::Default;
};

// Whether a round of `backend` can verify side drafts (SpeculativeOptions::side_draft_tokens): its
// drafter weighs several tokens for each place (an MTP step's best tokens, DFlash2's candidates;
// the first DFlash drafts one).
[[nodiscard]] constexpr bool drafts_beside_chains(SpeculativeBackend backend) noexcept {
    return backend == SpeculativeBackend::Mtp || backend == SpeculativeBackend::DFlash2;
}

// How many side drafts a row of a launch gets (SpeculativeOptions::side_drafts): `columns` past its
// chain in a launch of `rows` rows whose chains are `draft_tokens` deep.
struct SideDrafts {
    std::uint32_t draft_tokens = 0;
    std::uint32_t rows         = 0;
    std::uint32_t columns      = 0;

    friend bool operator==(const SideDrafts&, const SideDrafts&) = default;
};

// What a copy must promise (SpeculativeOptions::copy_costs): a launch of `rows` rows whose chains
// are `draft_tokens` deep gives way to the copy window where the copies of its rows promise
// `tokens` more than it can verify of them.
struct CopyCosts {
    std::uint32_t draft_tokens = 0;
    std::uint32_t rows         = 0;
    float tokens               = 0.0F;

    friend bool operator==(const CopyCosts&, const CopyCosts&) = default;
};

// How far the chains of a launch go (SpeculativeOptions::sure_chains): in a launch of `rows` rows a
// chain drafts on, to `most` drafts, while the chance that it holds so far is at least `floor`. One
// that ended after k drafts verifies sides[k - 1] side drafts beside them where their number is
// automatic (SpeculativeOptions::side_draft_tokens).
struct SureChains {
    std::uint32_t rows = 0;
    std::uint32_t most = 0;
    float floor        = 0.0F;
    std::array<std::uint8_t, 15> sides{};

    friend bool operator==(const SureChains&, const SureChains&) = default;
};

struct SpeculativeOptions {
    SpeculativeBackend backend = SpeculativeBackend::None;
    // The default K of a request: MTP 1..5; DFlash and DFlash2 1..15 (query width K+1).
    std::uint32_t draft_tokens = 0;
    // Further depths a request may choose (ExecutionOptions::speculation), in the same range.
    // The engine captures its speculative CUDA graphs for draft_tokens and each of these at
    // start; its window is the largest. A decode step verifies its speculating rows in one launch
    // at the smallest captured depth that covers the deepest of them; every row drafts at that
    // launch's width.
    std::vector<std::uint32_t> request_draft_tokens;
    // Copies (0: off; kCopyWindowAuto, the default: up to 63 where rounds verify them, else off):
    // the tokens that followed the most recent longest occurrence of a request's last
    // ngram_min_match or more tokens earlier in its context (prompt and output) are a second
    // drafter beside the engine's own. A row verifies the likeliest places of both
    // (models::qwen3_5::detail::choose_draft_columns), by what the request's copies did so far.
    // Where copies promise tokens past the drafts of the launch, one of up to four rows runs in a
    // window of its own, up to 15 drafts a row (deeper than every draft depth); where one request
    // decodes and its copy promises many more, the round verifies the copy alone, up to
    // ngram_draft_tokens (at most 63) of it, and runs no drafter. The verify is the ordinary one:
    // greedy output is unchanged under --activations exact, and in the default mode but where a
    // round of another width settles a near tie otherwise. A round whose chain holds copied drafts
    // feeds no watchdog. MTP rounds of Qwen 3.5/3.6/3.8, Qwen4 and Gemma 4 verify them, and DFlash2
    // rounds of those and the dense decoders with side drafts (the dense decoders' without them, a
    // copy alone). An explicit nonzero value is refused elsewhere. They pay most where the output
    // repeats its context (edits of a given text, summaries).
    static constexpr std::uint32_t kCopyWindowAuto = 0xffffffffU;
    std::uint32_t ngram_draft_tokens = kCopyWindowAuto;
    std::uint32_t ngram_min_match                  = 3;
    // The tokens that pay for the window of up to 15 drafts, by the launch it replaces (the
    // products fill them from the round's price; nothing said of a launch: a fixed rule).
    std::vector<CopyCosts> copy_costs;
    // Side drafts (MTP and DFlash2, on a family whose verify runs them: Qwen 3.5/3.6/3.8, Gemma 4
    // and the dense decoders): columns of a verify past a row's chain that hold the drafter's next
    // best tokens for places of that chain. Where the chain breaks at such a place and the target's
    // token is the side draft, the round goes on from it and yields one more token. Verified as
    // every draft is: greedy output is unchanged but for near ties. side_draft_tokens columns a
    // row, as many of them as fit beside its chain in 15 drafts; 0: none. kSideDraftsAuto: what
    // `side_drafts` says of the launch's depth and rows, or sure_chains of a chain that stopped
    // itself (the products fill both from the round's price; nothing said: none), and none where
    // the family runs none or under --activations exact. In an engine with side drafts any column a
    // row's chain leaves free in a launch holds one. A row with a token mask or a depth of its own
    // (ExecutionOptions::speculation) has none.
    static constexpr std::uint32_t kSideDraftsAuto = 0xffffffffU;
    std::uint32_t side_draft_tokens                = kSideDraftsAuto;
    std::vector<SideDrafts> side_drafts;
    // Chains that stop themselves (MTP of Qwen 3.5/3.6/3.8, Qwen4 and Gemma 4). Another draft takes
    // a step of the drafter and a column of the next verify, and is worth them only where the chain
    // before it probably holds. How probably, the drafter says itself: the product of the
    // probabilities it gave its drafts. In a launch of as many rows as an entry of sure_chains
    // names, the device drafts on while that product, on the mean over the rows, is at least the
    // entry's floor, and the next round verifies what was drafted in the narrowest window that
    // holds it: plain text gets short chains and a repeated or formal one long ones, past
    // draft_tokens to the entry's most. The window of every depth to there is captured. Answers
    // do not depend on it but for near ties, as on any depth. Without an entry, or with stop_chains
    // off, every chain is as deep as its launch. A row whose request names its depth
    // (ExecutionOptions::speculation) keeps to it.
    bool stop_chains = true;
    std::vector<SureChains> sure_chains;
    // Each request's result keeps its rounds of chains that stopped themselves
    // (SpeculativeStats::chains): for the tune, which replays them at other floors.
    bool keep_chains           = false;
    ProposalHead proposal_head = ProposalHead::Full;
    // The DFlash drafter's width in every round (Block or Drafts), or Default: per round, the width
    // of the load bound that applies to its launch's rows (SpeculationLoad::draft_width), else the
    // engine's choice for them. A DFlash family that drafts only K + 1 columns refuses Block.
    DFlashDraftWidth draft_width = DFlashDraftWidth::Default;
    // The drafter artifact of a family whose drafter ships separately from the target (Gemma 4's
    // MTP assistant). Empty: the drafter the target artifact carries.
    std::filesystem::path drafter;
    // Acceptance watchdog: a request whose tokens emitted per round over its last
    // watchdog_window rounds fall below the trip point stops drafting for the
    // rest of the request, while the other requests of its batches keep speculating. While another
    // row of a step drafts, it verifies without drafts in that step's speculative launch (fallback
    // steps: one launch, not a second, ordinary one beside it) while the step's stopped rows
    // verify at most 16 columns in all (their count times the launch's width); beyond that, or
    // from the first step where no row drafts, it decodes plainly, through the plain decode
    // graphs a speculative engine also captures (plain steps). Its SpeculativeStats report the
    // trip (watchdog_tripped). The floor is the configuration's break-even point (a profile's
    // floor, see spec-tune); the trip point sits halfway between one token a round and it,
    // 1 + (acceptance_floor - 1) / 2, so a request trips only well below the break-even. 1 or
    // less: off.
    double acceptance_floor           = 0.0;
    // Before decoding plainly, a tripped request steps down through these shallower depths, deepest
    // first, each judged against its own floor from the round it starts (SpeculativeStats
    // step_downs); plain decode follows a trip at the last one. Each depth is below the one before
    // it (the first below draft_tokens); a launch covers it with the smallest captured window that
    // does. Empty: plain at once.
    std::vector<SpeculationStep> step_down;
    // The load bound (a tuned profile's "load" table), by ascending lanes from 2. A decode step of
    // n rows applies the entry with the largest lanes <= n (below the first entry: no bound). A
    // bound K caps every speculating row of the step at K drafts: the step verifies at most K + 1
    // columns per row, whatever the rows' own depths. A bound of 0 turns the step's speculating
    // rows to plain decode for the rest of their requests (their drafter state does not follow
    // plain steps, as after a watchdog trip). Rounds verified below a request's own depth do not
    // feed its watchdog, whose floor is that depth's. Each nonzero bound is at most the engine's
    // window and is a captured launch window of its own, from its lanes on; no nonzero bound
    // follows a 0, and from a 0's lanes on no speculative graph or round workspace is planned.
    // Empty: a step verifies at the depth of its deepest row.
    std::vector<SpeculationLoad> load;
    // The context bound (a tuned profile's "context_limit"): a request whose prompt holds more
    // tokens decodes plainly. A round's drafter and verify read the whole context while plain
    // decode pays for it once per token, so past some length the rounds cost more than their
    // tokens save. 0: none.
    std::uint32_t context_limit = 0;
    std::uint32_t watchdog_window     = 32;
    std::uint32_t watchdog_min_rounds = 16;
    // The acceptance floor is a break-even against plain decode of one request. A request whose
    // watchdog trips while another row of its step keeps drafting (the step's speculative launch
    // runs anyway; stopped, it would verify its columns there without drafts, for one token a round
    // and no less time) keeps drafting as long as it emits at least this many tokens per round,
    // judged again after each round (SpeculativeStats::shared_trip_deferrals). Every round emits
    // one, so by default it drafts until each row of its steps would stop, and then all of them do.
    // Below 1: it stops at its floor.
    double shared_trip_floor = 1.0;
    // Where the product's speculation choices above came from, for the decision fingerprint
    // (runtime/engine/decision_fingerprint.h, section "sources"): "speculation.profile" and
    // "drafter_registry", each "<kind> sha256:<hex>", and "spec_fit_fallback" when a capacity
    // refusal made --spec auto fall back (src/serve/generation_service.cpp). The Engine reads no
    // profile itself; the product code that resolved one (src/product/speculation) fills this.
    // Never read by a decision.
    std::map<std::string, std::string> decision_sources;
};

enum class StartupPhase : std::uint8_t {
    EngineStartup,
    CudaInitialize,
    ArtifactInspect,
    TargetPlan,
    WeightsMaterialize,
    WeightsStagingPin,
    TargetFinalize,
    FrontendInitialize,
    ProgramInitialize,
    HostStatePin,
    HostKvPin,
    CudaGraphPrepare,
    KernelWarmUp,
    EngineFinalize,
};

enum class StartupStatus : std::uint8_t {
    Begin,
    Progress,
    Complete,
    Failed,
    // The caller's EngineOptions::plan_gate declined the plan: the phases left open end here, the
    // construction stopped before its kernel warm-up (not a refusal).
    Declined,
};

enum class StartupProgressUnit : std::uint8_t {
    None,
    Bytes,
};

struct StartupEvent {
    StartupPhase phase                = StartupPhase::EngineStartup;
    StartupStatus status              = StartupStatus::Begin;
    StartupProgressUnit progress_unit = StartupProgressUnit::None;
    std::uint64_t current             = 0;
    std::uint64_t total               = 0;
    std::uint64_t elapsed_ns          = 0;
};

struct StartupObserver {
    // Startup diagnostics never participate in Engine control flow. Callback exceptions are
    // ignored by the publishing boundary so a logging failure cannot invalidate model startup.
    // Called for one event at a time, but the weights' come from a thread of their own, between
    // those of other phases.
    std::function<void(const StartupEvent& event)> callback;
};

struct ContextCacheOptions {
    // Engine resolves every optional once at construction. With C=max_concurrency, the enabled
    // defaults are H=2C (or fewer, see below), R=8, Host KV=8 GiB, P=max(2C, C+8),
    // S=max(C, 7, min(H+R, 256)) (every cached StateImage a shared prefix can hold, before the
    // Host fit scales R) and L=2; Engine::options() returns those effective values.
    bool enabled = true;
    // Extra Device checkpoint StateImage slots H. Total Device StateImage capacity is C + H.
    // Unset: two cached states per active lane (H = 2C), or as many of them as fit in the free
    // Device memory beside the KV capacity policy; none at all when the Host tier holds the
    // StateImages instead.
    std::optional<std::uint32_t> device_state_slots;
    // Host StateImages and Host KV bytes are independently configured pinned-memory capacities.
    std::uint32_t host_state_slots     = kDefaultHostStateSlots;
    std::size_t host_kv_capacity_bytes = kDefaultHostKvCapacityBytes;
    // false: the two are kept, and construction refuses with the numbers when the host cannot pin
    // them. true: they are defaults the Engine scales down together, when the host cannot pin them
    // (a share of MemAvailable minus the headroom kept for the rest of the host, see
    // core/host_memory.h), and Engine::options() / MemorySummary report what it chose.
    bool host_tier_automatic = false;
    // Bounded private/shared logical catalogs and per-continuation long-anchor count.
    std::optional<std::uint32_t> max_private_continuations;
    std::optional<std::uint32_t> max_shared_prefixes;
    std::optional<std::uint32_t> max_long_anchors_per_continuation;
    // The context tokens the kept sessions (CacheRetentionHint::Kept) may hold together, at their
    // endpoints: past it the oldest kept falls to the private weight. 0: none is kept.
    std::uint32_t kept_tokens = 0;

    // No cross-request context: nothing is retained and no Host memory is pinned for it (a
    // product that runs one request, or ninferno-serve --no-prefix-reuse).
    void disable() noexcept {
        enabled                = false;
        host_state_slots       = 0;
        host_kv_capacity_bytes = 0;
    }
};

struct ContextCostOptions {
    // Empty selects generic defaults plus any matching values compiled into the binary. A
    // nonempty runtime preset independently overrides its matching machine transfer and
    // artifact-prefill components; absent entries retain the preceding numerical layer.
    std::filesystem::path preset_path;
};

// How decode rounds use the host (models/qwen3_5/program/round_pacing.h). It changes when tokens
// are published and how the host waits, never which tokens.
struct DecodePacingOptions {
    // --decode-steps: 0 (auto) adapts; N in [1, 32] runs N steps in every round that can (1: no
    // run-ahead). An engine that cannot run ahead says so once and runs one step per round.
    std::uint32_t steps        = 0;
    DecodeWait wait            = DecodeWait::Auto;
    CudaSyncSchedule cuda_sync = CudaSyncSchedule::Spin;

    bool operator==(const DecodePacingOptions&) const = default;
};

// Maintainer options: lab tools and debug aids. Each changes a decision only when set
// explicitly, and the engine reports what it applied (docs/maintainer/environment.md). The
// defaults are what a user's engine runs: the release's route tables, no debug aid, and no timing
// but the route duel's.
// The route table, tuners and poison are process-wide: the engine applies them at construction.
struct MaintainerOptions {
    // --route-table FILE: this route table alone, instead of the GPU class's own. A table for
    // another GPU class, or a malformed one, is refused.
    std::filesystem::path route_table;
    // --route-dir DIR: the directory of per-GPU-class route tables. Empty: routes/ beside the
    // binary, then share/ninferno/routes/ above it, then the tree it was built from.
    std::filesystem::path route_dir;
    TuneMode dense_tune = TuneMode::Off; // --dense-tune
    TuneMode moe_tune   = TuneMode::Off; // --moe-tune
    // --start-timing: a start times the routes the relative ranking puts first for the model's
    // decode and verify calls (the route duel), for a few seconds, and serves the winners; later
    // starts read them. Off for the same kernels on every board of a class: a start then times
    // nothing, its rounds neither (--round-tiles).
    TuneMode start_timing = TuneMode::On;
    // --tune-cache DIR: where the tuners keep dense_tune.json, moe_tune.json, route_duel.json and
    // round_tiles.json, read only while one of them is on. Empty: NInferno's cache directory.
    std::filesystem::path tune_cache;
    // --debug-prefill-cuts p1,p2,...: Qwen 3.5 ends a prefill call at each of these absolute
    // positions, the way a restored or continued context meets the cache off the chunk grid.
    std::vector<std::uint64_t> debug_prefill_cuts;
    // --debug-poison BYTE: pooled device memory is overwritten with this byte when released
    // (0xFF: NaN in every float format, -1 in indices), so a reader that skips initialization
    // sees poison rather than the previous owner's data.
    std::optional<std::uint8_t> debug_poison;
    // --debug-poison-skip SITE,...: sites left unpoisoned (kv, ingress, state, weights).
    std::vector<std::string> debug_poison_skip;
    // --prefill-route, --decode-route, --moe-path: a test pin of the kernel family the projections
    // of prefill width, of decode width, or the routed experts take (option_enums.h). Auto is the
    // release's selection; a pin that this card, build, model or --activations cannot run is
    // refused at startup, naming what can (docs/maintainer/environment.md, Route pins).
    PrefillRoute prefill_route = PrefillRoute::Auto;
    DecodeRoute decode_route   = DecodeRoute::Auto;
    MoePath moe_path           = MoePath::Auto;
    // --route-policy relative|evidence|legacy|shortlist: the generic selector's policy
    // (option_enums.h RoutePolicy, #614). Relative is the release's selection: the fitted ranking
    // of decode and verify kernels, and the evidence walk for every call it abstains on. Evidence
    // (deprecated) is that walk alone: it demotes the route-table entries measured on another
    // board below the cost model; Legacy keeps them, for an A/B. Shortlist reads exact,
    // premeasured picks under the selected route directory.
    RoutePolicy route_policy = kReleaseRoutePolicy;
    // --weight-walk auto|on|off: the companion that reads weights ahead of a decode graph
    // (option_enums.h WeightWalkMode). It changes no byte of an answer itself, but the kernels of
    // the rounds beside it are chosen for it (--round-tiles, and the duel of --start-timing counts
    // it), so they can differ with it and without it.
    WeightWalkMode weight_walk = WeightWalkMode::Auto;
    // --round-tiles auto|on|off: whether a round beside the companion gives the int8 ring tile
    // every call that can take it (option_enums.h RoundTiles). Auto: a start times each kind of
    // round both ways, for a second at most, and later starts read the verdicts. Off for the same
    // kernels on every board of a class.
    RoundTiles round_tiles = RoundTiles::Auto;
    // --artifact-io auto|direct|buffered: how the weights are read at load (O_DIRECT or the page
    // cache). An I/O mode, not a decision: the bytes read are the same.
    ArtifactIo artifact_io = ArtifactIo::Auto;
    // --expert-file-layers N: under expert offload, the last N routed layers stay in the
    // artifact's file whatever the host could pin (a test pin of the file path against the
    // pinned one on a host with RAM for both, #1574). Unset: the plan's count.
    std::optional<std::uint32_t> expert_file_layers;

    bool operator==(const MaintainerOptions&) const = default;
};

// Where a model's host table (Qwen4's engram: 160M rows, 11-22 GB) lives. Auto: the plan decides
// (ninferno-serve: product::plan_host_table, the dry run's host_table_placement; a bare Engine:
// Host); Device: in Device memory; Host: in pinned host memory mapped into the Device; Disk: in
// the artifact's file, the rows a call needs read before it through a RAM row cache
// (models/qwen3_5/execution/qwen4_engram.h; MTP or plain decode only).
enum class HostTablePlacement : std::uint8_t { Auto, Device, Host, Disk };

// --expert-offload off|auto|MIB (Qwen4 MoE, models/qwen3_5/execution/expert_cache.h): Off keeps
// the routed experts in Device memory. Otherwise they live in pinned host memory mapped into the
// Device, a Device cache holds the experts the routing asks for most, and a missed expert is
// copied over PCIe before its call (or computed by the CPU under expert_cpu). Auto: the plan sizes
// the cache from the free memory beside the other weights and a KV reserve (ninferno-serve:
// product::plan_expert_cache, the dry run's expert_cache_mib; a bare Engine: no cache, every
// call's experts copied); Fixed: expert_cache_mib.
enum class ExpertOffload : std::uint8_t { Off, Auto, Fixed };

struct PlanSummary;

// Called once the free memory picked the plan's rung, before the kernel warm-up (and the Program):
// true builds on; false stops the construction there with PlanDeclined, which leaves nothing
// allocated behind (as a CapacityError does). A caller that weighs several options against each
// other (ninferno-serve's --spec auto: a drafter's pool against plain decode's) reads each plan
// this way and builds once, warming up only the one it serves (#1480).
using PlanGate = std::function<bool(const PlanSummary& plan)>;

struct EngineOptions {
    std::filesystem::path artifact_path;
    std::filesystem::path chat_template_path;
    EnginePurpose purpose              = EnginePurpose::Generation;
    // CUDA device ordinal, taken as given; -1: the visible GPU first in PCI bus order, so the
    // same cards run the same model whatever CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER enumerate
    // first. Engine::options() and MemorySummary report the ordinal chosen.
    int device                         = -1;
    std::uint32_t max_context          = 2048; // Logical ceiling of one request or score window.
    // true: the Engine chooses max_context (then a cap when nonzero): the model's own position
    // capacity when a plan with it fits the free Device memory, else the longest whole number of
    // KV pages (64 tokens) below it, from 1024 up, that fits (runtime/engine/kv_capacity.h),
    // from the free memory measured once at construction. Engine::options() and MemorySummary
    // report the choice.
    bool max_context_automatic         = false;
    KvCapacityPolicy kv_capacity       = KvCapacityPolicy::explicit_capacity(2048);
    std::uint32_t max_concurrency      = 1;
    // Requests allowed to wait behind the running ones (submit refuses past it), and the
    // longest a request waits for admission, counted from submit. The long default suits agent
    // clients that queue long prompts.
    std::uint32_t max_pending_requests = 16;
    std::uint32_t pending_timeout_ms   = 600000;
    // Admit waiting requests while others prefill; the prefilling requests take chunks in turn.
    bool concurrent_prefill = false;
    // The share of the GPU, in percent (0 to 90), that decoding requests keep while a longer prompt
    // is read. 0: one round a chunk, and the chunk at its full width.
    std::uint32_t answer_share         = 20;
    std::uint32_t prefill_chunk        = 1024;
    // true: prefill_chunk is the widest chunk, and an automatic max_context that stays below its
    // floor (runtime/engine/kv_capacity.h: 8192 tokens, or the model's own when smaller) with it
    // is sized again with half the chunk, then a quarter (not below 256): a narrower chunk takes
    // less workspace and, on a model with sliding-window layers, less StateImage per state. The
    // first chunk that reaches the floor is kept, else the one with the longest context. At
    // max_concurrency 1 the plan ladder's top rungs take an MoE's wider chunk first, up to 4096
    // tokens (runtime/engine/plan_ladder.h plan_widest_chunk), where the memory has room.
    // Engine::options() reports the chunk chosen.
    bool prefill_chunk_automatic       = false;
    // What the plan expects a prompt to be read at with every weight in Device memory, tokens a
    // second (0: not priced). Under expert_offload it says how long a call hides the copies of the
    // experts it misses, and so whether a wider one is worth its memory (DECISIONS 340).
    double prompt_rate = 0;
    // false: an automatic prefill_chunk is already the widest the plan may take (the configuration
    // choice's chunk, ninferno-serve), so the top rungs start at it and never at the MoE's wider
    // one; it may still narrow as above.
    bool prefill_chunk_widens = true;
    // Where the configuration choice narrowed an automatic prefill_chunk for a drafter without
    // room at the usual one, or for a longer request on a tight card: that usual one (0: it did
    // not). The choice reads an estimate of an
    // idle card. The memory plan, on the memory measured beside the weights, goes back as far as
    // this one where it costs no context and no KV pool.
    std::uint32_t prefill_chunk_narrowed_from = 0;
    // Output tokens of KV a request reserves past its prompt at admission (0: its whole output
    // budget). A request then extends its reservation as it decodes, releasing idle cached
    // context when the pool is short; when that frees no page, the request admitted last leaves
    // its lane and resumes from its text later (docs/reference/serving.md, --kv-lease-window). A
    // client asking for far more output than it uses (an agent's max_tokens 32000) then no longer
    // holds a whole context out of the pool while it answers in a few hundred tokens.
    // ninferno-serve passes 4096.
    std::uint32_t kv_lease_window      = 0;
    // The rings of a model's sliding-window layers (Gemma 4 without shared keys), in pages of 64
    // tokens for each request and each cached state (0: as many as the window takes, 17 for
    // 1,024 tokens; an automatic plan gives fewer rather than a context below 32,768). One pool
    // holds them: a request takes pages as its text grows, at most a whole ring, and the pool is
    // never smaller than one. Where it is short, cached states go to the Host and the request
    // admitted last leaves its lane, as with kv_lease_window. Engine::options() reports the plan's.
    std::uint32_t ring_pages           = 0;
    KvCacheStorage kv_cache            = KvCacheStorage::BFloat16;
    // true: kv_cache is ignored and the family of the artifact chooses it (FamilyEntry::kv_cache):
    // Int8Group64 for Qwen 3.5, FP8 rows (Fp8E4M3Row256) for Gemma 4 and the dense and MoE
    // decoders (BFloat16 below sm_89), BFloat16 for Nemotron-H. Engine::options() reports the
    // choice. Narrower keys and values cut the KV traffic of decode (faster the longer the
    // context), and held BF16's accuracy on long-context retrieval and reasoning evaluations.
    bool kv_cache_automatic = false;
    // --state-dtype f32|bf16|f16 (RecurrentStateStorage): the Qwen 3.5 GDN layers' recurrent state.
    // The other families keep FP32 and refuse BF16.
    RecurrentStateStorage recurrent_state = RecurrentStateStorage::FP32;
    // true: recurrent_state is ignored; FP32 under --activations exact, else the family's choice
    // (FamilyEntry::recurrent_state: FP16 for Qwen 3.5). Engine::options() reports the choice.
    bool recurrent_state_automatic = false;
    // The sliding-window layers' rings (a sequence's StateImage): BFloat16, or Fp8E4M3Row256 (one-
    // byte codes with an FP32 scale per row, about half the bytes: E4M3, or int8 on sm_75..88
    // builds, row_codec.h; Gemma 4 and dense decoders with
    // sliding-window layers, refused elsewhere). BFloat16 for a bare Engine; ninferno-serve and
    // ninferno choose FP8 rings for Gemma 4 and dense decoders whenever their KV is FP8
    // (choice::coupled_storages). Gemma 4 26B/31B next-token NLL moves by less than its standard
    // error with every layer in FP8 (docs/reference/serving.md, FP8 keys and values).
    KvCacheStorage sliding_kv_cache    = KvCacheStorage::BFloat16;
    ActivationMode activations         = kDefaultActivationMode;
    // --rope-yarn-factor F: Qwen 3.5/3.6 rotate with YaRN (transformers' "yarn" rope over the
    // checkpoint's own context as original_max_position_embeddings) and admit F times that
    // context. 1, the default: the checkpoint's RoPE. Other families refuse any other value.
    float rope_yarn_factor = 1.0F;
    HostTablePlacement host_table = HostTablePlacement::Auto; // --host-table
    // --host-table-cache P: under HostTablePlacement::Disk, the share of the table's rows (percent,
    // 1-100) a RAM row cache keeps (Qwen4's 160M rows: 0.35 GB a 3 %).
    std::uint32_t host_table_cache_percent = 3;
    ExpertOffload expert_offload           = ExpertOffload::Off; // --expert-offload
    std::uint32_t expert_cache_mib         = 0; // ExpertOffload::Fixed: the Device cache, MiB
    // Of the routed layers, the last this many stay in the artifact's file, their misses read from
    // it a call at a time (the host cannot pin them; the plan's DryRunPlan::expert_file_layers,
    // product::plan_expert_file_layers; #1574). 0: every layer pinned.
    std::uint32_t expert_file_layers = 0;
    // --expert-cpu on: under expert offload, the CPU computes a share of a call's missed experts
    // (ggml dots on quantized activations). Its arithmetic differs from the GPU's in the last bits
    // and the misses follow the cache's history, so outputs are not reproducible run to run.
    bool expert_cpu = false;
    SpeculativeOptions speculative;
    std::size_t media_cache_bytes = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes  = kDefaultMediaLiveBytes;
    // Zero selects a bounded worker count from the detected host concurrency.
    std::uint32_t media_preprocess_threads = 0;
    bool enable_vision                     = false; // load the vision tower (image and video input)
    bool use_cuda_graph                    = true;  // decode through captured CUDA graphs
    ContextCacheOptions context_cache;
    ContextCostOptions context_cost;
    DecodePacingOptions pacing;
    MaintainerOptions maintainer;
    StartupObserver startup_observer;
    // Empty: every plan the free memory picks is built. For the construction only: the Engine
    // drops it (Engine::options() reports it empty).
    PlanGate plan_gate;
};

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

// Immutable model-owned values used when a request does not override a sampling field. Seed is
// deliberately excluded: it is an execution choice rather than a model recommendation.
struct SamplingPreset {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;
    // Where the presets come from, for the server to state: "generation_config.json" (what the
    // checkpoint recommends), "transformers defaults" (a generation config that names no sampling),
    // or the family's own documented presets.
    std::string source;
    // What the checkpoint recommends that is not applied, and why (e.g. a repetition_penalty).
    std::vector<std::string> notes;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// OpenAI's logit_bias: an offset in [-100, 100] added to one token's logit before sampling
// (100 forces it in practice); -100 bans the token (it loses to every token not banned, whatever
// its logit or the penalties; only where a constraint allows nothing else is one picked). Token
// ids are the model's.
struct LogitBias {
    std::int32_t token = 0;
    float bias         = 0.0F;
};
inline constexpr float kLogitBiasLimit = 100.0F;

// Public request-side overrides. std::nullopt means "use the registered model/mode default";
// explicit zero remains a real override (including temperature=0 for exact argmax).
struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    // vLLM's: a token the prompt or the output holds has its logit divided by the penalty when
    // positive, multiplied when negative. 1 is neutral; no model preset sets it.
    std::optional<float> repetition_penalty;
    std::optional<std::uint64_t> seed;
    // Each token at most once (a later entry for the same token replaces it).
    std::vector<LogitBias> logit_bias;
    // Report each generated token's log probability and this many most likely alternatives, in
    // [0, kMaximumLogprobAlternatives] (GenerationResult::logprobs, OutputSink::logprobs). A request
    // that asks runs plain decode: one sampled token a step, no speculation.
    std::optional<std::uint32_t> logprobs;
};

// OpenAI's top_logprobs bound.
inline constexpr std::uint32_t kMaximumLogprobAlternatives = 20;

// The sampler keeps at most this many candidates; a request's top_k is in [0, kMaximumTopK] (0:
// no limit of its own, so kMaximumTopK) and a resolved one in [1, kMaximumTopK].
inline constexpr std::int32_t kMaximumTopK = 64;

// The closed range a sampling field accepts (OpenAI's; the Anthropic dialect narrows temperature
// to [0,1]). The request parsers, the sampling flags and Engine resolution share them.
struct SamplingRange {
    float low  = 0.0F;
    float high = 0.0F;

    [[nodiscard]] constexpr bool contains(double value) const noexcept {
        return value >= static_cast<double>(low) && value <= static_cast<double>(high);
    }
};

inline constexpr SamplingRange kTemperatureRange{0.0F, 2.0F};
inline constexpr SamplingRange kProbabilityRange{0.0F, 1.0F}; // top_p and min_p
inline constexpr SamplingRange kPenaltyRange{-2.0F, 2.0F};    // presence and frequency penalties
// repetition_penalty: (0, 2], zero excluded (OpenRouter's range; vLLM requires it positive).
inline constexpr SamplingRange kRepetitionPenaltyRange{0.0F, 2.0F};
[[nodiscard]] constexpr bool repetition_penalty_valid(double value) noexcept {
    return value > 0.0 && kRepetitionPenaltyRange.contains(value);
}

// Complete parameters after Engine resolution. Target runtimes consume only this type.
struct ResolvedSamplingParameters {
    float temperature       = 0.0F;
    std::int32_t top_k      = 20;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty  = 0.0F;
    float repetition_penalty = 1.0F;
    std::uint64_t seed       = 0;
    std::vector<LogitBias> logit_bias;
    std::int32_t logprobs = -1; // -1: none; else the alternatives, [0, kMaximumLogprobAlternatives]
};

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

// StopPolicy::repetition_window: a loop is one period of at most kRepetitionMaximumPeriod tokens
// repeated at least kRepetitionMinimumRepeats times; a window is 0 (off) or in
// [kRepetitionMinimumWindow, kRepetitionMaximumWindow].
inline constexpr std::uint32_t kRepetitionMaximumPeriod  = 64;
inline constexpr std::uint32_t kRepetitionMinimumRepeats = 4;
inline constexpr std::uint32_t kRepetitionMinimumWindow  = 16;
inline constexpr std::uint32_t kRepetitionMaximumWindow  = 65536;

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    // Also stop at the checkpoint's own end tokens (its end of sequence and end of turn). A
    // constrained output keeps them whatever this says: its grammar ends there.
    bool include_model_defaults = true;
    // The text of the stop token that ended the output stays in it (raw output); off, held back.
    bool publish_stop_token     = false;
    // Ends the output (FinishReason::Repetition) once its last `repetition_window` tokens repeat
    // one period of at most kRepetitionMaximumPeriod tokens at least kRepetitionMinimumRepeats
    // times: a model caught in a loop. 0: off.
    std::uint32_t repetition_window = 0;
    // A loop found while the thinking phase is still open closes the thinking instead (the same
    // canonical control suffix a thinking budget injects, once) and the answer follows; a loop in
    // the answer, or where the template has no control suffix or the output limit leaves no room
    // for it, still ends the output. Needs repetition_window.
    bool repetition_concludes_thinking = false;
};

struct ThinkingControlOptions {
    // Positive maximum accepted model-origin tokens while the Qwen thinking phase remains open.
    // Omitted means unlimited. Injected target-control tokens consume the total output budget but
    // not this model-origin budget.
    std::optional<std::uint32_t> budget;
    // Without a budget, where the chat template can end thinking: the thinking is closed early
    // enough that a quarter of the output limit (requested_output_tokens, or less where the
    // context leaves less) stays for the answer, else a long thinking can spend the whole limit
    // and leave no answer. A limit too small for the control suffix and an answer takes none.
    // The engine leaves it true only where it set the budget.
    bool answer_room = false;
};

// The share of the output limit answer_room keeps for the answer: 1 / kAnswerRoomShare.
inline constexpr std::uint32_t kAnswerRoomShare = 4;

// A request's speculation in a speculative engine: its draft depth, from 1 up to the engine's
// window (SpeculativeOptions: the largest of draft_tokens and request_draft_tokens), or 0 for
// plain decode; and its acceptance watchdog floor in tokens per round (1 or less: off).
struct RequestSpeculation {
    std::uint32_t draft_tokens = 0;
    double acceptance_floor    = 0.0;
    std::vector<SpeculationStep> step_down; // as SpeculativeOptions::step_down, below draft_tokens
    // The depth caps the request's drafts in every round (the server's ninferno.draft_tokens, a
    // depth the client named): in a launch wider than it (a batch with a deeper request, or a
    // depth the engine captured no window of its own for) it still drafts at most its depth (after
    // a step-down, that step's), so the depth it reports is the depth that ran. False (a depth the
    // server chose for it): such a round drafts at the launch's width, whose columns are verified
    // anyway (SpeculativeStats::wide_rounds). Such a request verifies no copies either (up to
    // ngram_draft_tokens tokens). Not a load bound (SpeculationLoad), which caps the launch's depth
    // for every row of a busy step (SpeculativeStats::capped_rounds).
    bool caps_drafts = false;
};

struct ExecutionOptions {
    SamplingOverrides sampling;
    // The output budget in tokens. 0 generates nothing: the request finishes at once with
    // FinishReason::OutputLimit.
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    ThinkingControlOptions thinking;
    // Absent: the engine's draft_tokens and acceptance_floor.
    std::optional<RequestSpeculation> speculation;
};

struct OutputOptions {
    bool raw                     = false;
    bool preserve_special_tokens = false;
    // Presentation constraint supplied by the protocol adapter. It bounds only Qwen's emitted
    // function-name grammar; it does not require the name to match a currently declared tool.
    std::uint32_t tool_name_max_length = 128;
};

// ---- Constrained decoding (structured output) -------------------------------------------------

enum class OutputConstraintKind : std::uint8_t {
    JsonObject,    // any JSON object
    JsonSchema,    // definition: JSON Schema document (the supported subset is enforced exactly)
    Regex,         // definition: regular expression the whole constrained text must match
    Choice,        // choices: the constrained text equals one of these strings
    Grammar,       // definition: EBNF grammar (GBNF-compatible) with root rule "root"
    StructuralTag, // definition: XGrammar structural-tag JSON (model markup such as tool calls)
    ToolCalls,     // tools: the model's tool-call markup; the Engine renders it for its model
};

enum class ToolCallRequirement : std::uint8_t {
    Optional, // text and/or any number of calls
    Required, // at least one call
    Named,    // exactly the call to named_tool, nothing else
};

struct ToolCallConstraintTool {
    std::string name;
    // JSON Schema of the arguments. Enforced when strict; otherwise the arguments are free text in
    // the model's markup.
    std::string parameters_json;
    bool strict = false;
};

// Styles of a structural tag's json_schema format for a strict tool's arguments in call syntaxes
// XGrammar has no style for (Gemma 4, Pythonic, ATEM). The constraint compiler turns such a
// format into the grammar of that syntax's arguments held to the schema.
inline constexpr std::string_view kGemma4ArgumentStyle   = "ninferno_gemma4";
inline constexpr std::string_view kPythonicArgumentStyle = "ninferno_pythonic";
inline constexpr std::string_view kAtemArgumentStyle     = "ninferno_atem";

struct OutputConstraintSpec {
    OutputConstraintKind kind = OutputConstraintKind::JsonObject;
    std::string definition;
    std::vector<std::string> choices;
    // ToolCalls only.
    std::vector<ToolCallConstraintTool> tools;
    ToolCallRequirement tool_requirement = ToolCallRequirement::Optional;
    std::string named_tool;
    bool parallel_tool_calls = true;
    // ToolCalls and StructuralTag: a JSON Schema the answer may match instead of the markup
    // (response_format beside tools). The output is then either the calls or that JSON, nothing
    // else; empty means no such alternative.
    std::string answer_schema;
    // StructuralTag only: the Engine rendered it from a ToolCalls spec, so an EBNF format inside is
    // the model's own argument syntax, not a client's free grammar. compile_output_constraint sets
    // it, and clears it on every spec it did not render.
    bool engine_rendered = false;
    // JSON kinds only: forbid insignificant whitespace. Otherwise a bounded whitespace run is
    // admitted between JSON tokens.
    bool compact_json = false;
    // The constrained text starts after a reasoning section. A short leading whitespace run, which
    // the output presentation strips from content, is admitted before it.
    bool follows_reasoning = false;
    // Special tokens are visible in the output (OutputOptions::preserve_special_tokens or raw), so
    // their bytes take part in matching. Otherwise the constraint never admits a special token.
    bool special_tokens_visible = false;
    // StructuralTag: the grammar spells the output's markup itself from the first token, the
    // answer header (GrammarVocabulary::content_open) and the reasoning open marker included.
    // The request's matcher then keeps the header (it does not drop it, as it does for a grammar
    // of the answer's text) and keeps its place across a reasoning section the model opens: the
    // reasoning's text and its terminator are not the grammar's, what follows them is (the
    // tool_choice none steer of PromptSummary::refusal_tag). A presented output only: under
    // OutputOptions::raw the request's gate is the grammar's from the first token, so the
    // grammar reads the reasoning too, and the harmony refusal tag then refuses any analysis
    // text (an embedder that asks for raw output should not install the steer; the serve layer
    // never sets raw). The output presentation is unchanged.
    bool reads_answer_header = false;
};

// A compiled constraint: immutable, shareable across requests, and bound to one Engine's
// tokenizer.
class OutputConstraint;

// Raised by Engine::compile_output_constraint. code() is a stable machine-readable reason such as
// "invalid_schema", "unsupported_schema", "invalid_regex", "invalid_grammar", "invalid_choice",
// "invalid_structural_tag", "constraint_too_large", "constraint_compile_timeout" or
// "constraint_compiler_busy".
class OutputConstraintError final : public std::invalid_argument {
public:
    OutputConstraintError(std::string code, std::string message)
        : std::invalid_argument(std::move(message)), code_(std::move(code)) {}

    [[nodiscard]] const std::string& code() const noexcept { return code_; }

private:
    std::string code_;
};

struct OutputConstraintOptions {
    // Null means unconstrained. The constraint applies to the content after the reasoning section
    // when the prompt starts in reasoning, and from the first generated token otherwise.
    std::shared_ptr<const OutputConstraint> compiled;
};

struct OutputConstraintStats {
    bool active = false;
    // The committed content is a complete sentence of the constraint.
    bool complete = false;
    // The output cannot be presented as conforming: a committed token was rejected, the device
    // could not apply a mask, or the matcher failed. violation names the cause.
    bool violated = false;
    std::string violation;
    // Violated because its masks took too long: the constraint's own doing, so another try ends
    // the same way.
    bool too_slow                  = false;
    std::uint64_t masked_positions = 0;
    double mask_host_seconds       = 0.0;
    // The last tokens of the output that no decode computed: the constraint left no other.
    std::uint32_t dictated_tokens = 0;
};

struct RequestOptions {
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
    OutputConstraintOptions constraint;
};

enum class MediaKind : std::uint8_t {
    Image,
    Video,
};

enum class ImageResizePolicy : std::uint8_t {
    Downsize,
    RejectOversized,
};

struct OwnedMedia {
    MediaKind kind = MediaKind::Image;
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
    ImageResizePolicy image_resize_policy = ImageResizePolicy::Downsize;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Model-origin structured output. Protocol adapters own any wire-level call identifier.
struct GeneratedToolCall {
    std::string name;
    std::string arguments_json;
};

// A part of the output's first tool call while the model still writes it: the next bytes of its
// arguments_json, and its name with the first of them. GenerationResult::tool_calls alone says
// whether it became a call: the output may be cut short, or turn out to be text.
struct ToolCallDelta {
    std::string name;
    std::string arguments;
};

// Terminal interpretation of model-origin tool-call markup. Parameter schemas guide JSON
// normalization but do not validate the call; only a structure/identity failure can return a
// complete marker region to ordinary content.
enum class ToolCallParseFallbackReason : std::uint8_t {
    None,
    MalformedStructure,
    DuplicateParameter,
    InvalidToolName,
    UndeclaredTool, // Llama 3's JSON form only; elsewhere an undeclared name is a call
    TrailingContent,
};

[[nodiscard]] inline constexpr const char*
tool_call_parse_fallback_reason_name(ToolCallParseFallbackReason reason) noexcept {
    switch (reason) {
    case ToolCallParseFallbackReason::None:
        return "none";
    case ToolCallParseFallbackReason::MalformedStructure:
        return "malformed_structure";
    case ToolCallParseFallbackReason::DuplicateParameter:
        return "duplicate_parameter";
    case ToolCallParseFallbackReason::InvalidToolName:
        return "invalid_tool_name";
    case ToolCallParseFallbackReason::UndeclaredTool:
        return "undeclared_tool";
    case ToolCallParseFallbackReason::TrailingContent:
        return "trailing_content";
    }
    return "malformed_structure";
}

struct ToolCallParseDiagnostics {
    bool marker_seen                            = false;
    std::uint32_t structured_call_count         = 0;
    std::uint32_t empty_arguments_omitted       = 0;
    std::uint32_t schema_mismatch_arguments     = 0;
    std::uint32_t repeated_parameters           = 0; // a repeated parameter kept its last value
    ToolCallParseFallbackReason fallback_reason = ToolCallParseFallbackReason::None;
    // The calls came from a thinking span the model ended with its stop token without closing
    // it: the content channel carried none.
    bool recovered_from_reasoning = false;
    // The model ended the turn with its stop token inside a thinking span it never closed and no
    // call came from it: the reply has reasoning and no content.
    bool ended_inside_reasoning = false;
    // The output limit cut the last call off; the complete calls before it were kept and the
    // unfinished call's markup dropped.
    std::uint32_t cut_calls_dropped = 0;
    // Calls published with a name the request did not declare; the client answers them.
    std::uint32_t undeclared_calls = 0;
    // Bytes of text the model wrote after or between its complete calls, returned as content.
    std::uint32_t trailing_content_bytes = 0;
    // Qwen XML calls written as bare <function=NAME> blocks without <tool_call>, taken because
    // every name is declared.
    std::uint32_t unwrapped_calls = 0;
    // Calls that lacked closing tags where what follows (the next tag, the end of the turn) makes
    // their place certain, closed there.
    std::uint32_t closed_calls = 0;

    [[nodiscard]] friend constexpr bool
    operator==(const ToolCallParseDiagnostics&, const ToolCallParseDiagnostics&) noexcept = default;
};

// Wire-independent conversation authority. Protocol adapters preserve these roles and their
// ordering; a target frontend owns any model-specific role lowering.
enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

enum class MessagePartKind : std::uint8_t {
    Text,
    Media,
};

struct MessagePart {
    MessagePartKind kind = MessagePartKind::Text;
    std::string text;
    OwnedMedia media;
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<MessagePart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

enum class ReasoningEffort : std::uint8_t {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
};

[[nodiscard]] constexpr std::string_view reasoning_effort_name(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::None:
        return "none";
    case ReasoningEffort::Minimal:
        return "minimal";
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::Medium:
        return "medium";
    case ReasoningEffort::High:
        return "high";
    case ReasoningEffort::XHigh:
        return "xhigh";
    case ReasoningEffort::Max:
        return "max";
    }
    return {};
}

[[nodiscard]] constexpr std::optional<ReasoningEffort>
parse_reasoning_effort(std::string_view value) noexcept {
    for (const ReasoningEffort effort :
         {ReasoningEffort::None, ReasoningEffort::Minimal, ReasoningEffort::Low,
          ReasoningEffort::Medium, ReasoningEffort::High, ReasoningEffort::XHigh,
          ReasoningEffort::Max}) {
        if (value == reasoning_effort_name(effort)) { return effort; }
    }
    return std::nullopt;
}

enum class PromptContinuationMode : std::uint8_t {
    NewAssistantTurn,
    ContinueFinalAssistant,
};

struct PromptOptions {
    PromptContinuationMode continuation = PromptContinuationMode::NewAssistantTurn;
    std::optional<bool> enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    // JSON object of template parameters. Unset typed fields leave template defaults intact.
    std::string chat_template_kwargs_json;
    bool add_vision_id = false;
    std::vector<std::string> tool_jsons;
    // False (tool_choice none) keeps the declarations in the prompt, so the conversation's cached
    // prefix stays the same, but no output is read back as a call.
    bool tool_calls_enabled = true;
    // With tool_calls_enabled false and declarations present: a complete call the model writes
    // anyway is still read out of the text, so its markup never reaches the answer, and dropped
    // (the serve layer does not return it). Nothing else of the text changes.
    bool tool_calls_discarded = false;
    // With tool_calls_discarded: a call written without its opener (a JSON object naming a
    // declared tool, Gemma 4's call:NAME{) that begins the answer is cut too. Off under an output
    // constraint, whose object may legitimately look like a call; the constraint then owns the
    // output whole: no call or tool-result token is banned and no structural token ends it.
    bool cut_bare_calls = true;
    // With tool_calls_discarded and no tool_jsons: the declarations the request refused and the
    // prompt omits. They only shape how a call written anyway is read and cut.
    std::vector<std::string> refused_tool_jsons;
    // tool_choice required or named: the answer is the calls alone. A call that a caller's stop
    // string cuts off is dropped (counted in the parse diagnostics), never returned as text.
    bool tool_calls_forced = false;
};

enum class CacheRetentionHint : std::uint8_t {
    Default,
    LiveSession,
    Disposable,
    // A trusted router's keep (x-ninferno-cache-hint retain=keep, #338): LiveSession while the
    // kept sessions together hold no more than ContextCacheOptions::kept_tokens, and until
    // Engine::release_kept_session. Requires a session_key.
    Kept,
};

// What Engine::release_kept_session did: the session's kept entry fell to the private weight; a
// turn of the session is still running under its keep (its entry is published when it ends, so
// the release is to be asked again); or the session holds nothing kept.
enum class KeptSessionRelease : std::uint8_t { Released, InFlight, None };

enum class PromptCacheMarkerKind : std::uint8_t {
    SharedStablePrefix,
    PrivateLongAnchor,
};

enum class SharedCandidateEvidence : std::uint8_t {
    None               = 0,
    ExplicitBoundary   = 1U << 0U,
    RequestedAutomatic = 1U << 1U,
    DefaultAutomatic   = 1U << 2U,
    EngineStructural   = 1U << 3U,
    EngineObserved     = 1U << 4U,
};

[[nodiscard]] constexpr SharedCandidateEvidence operator|(SharedCandidateEvidence left,
                                                          SharedCandidateEvidence right) noexcept {
    return static_cast<SharedCandidateEvidence>(static_cast<std::uint8_t>(left) |
                                                static_cast<std::uint8_t>(right));
}

constexpr SharedCandidateEvidence& operator|=(SharedCandidateEvidence& left,
                                              SharedCandidateEvidence right) noexcept {
    left = left | right;
    return left;
}

[[nodiscard]] constexpr bool has_shared_candidate_evidence(SharedCandidateEvidence value,
                                                           SharedCandidateEvidence evidence) {
    return (static_cast<std::uint8_t>(value) & static_cast<std::uint8_t>(evidence)) != 0;
}

enum class PromptCacheMarkerLocation : std::uint8_t {
    MessageBoundary,
    MessagePartBoundary,
    LeadingInstructionBoundary,
    ToolBoundary,
};

struct PromptCacheMarker {
    std::uint32_t after_message_count  = 0;
    PromptCacheMarkerKind kind         = PromptCacheMarkerKind::SharedStablePrefix;
    SharedCandidateEvidence evidence   = SharedCandidateEvidence::ExplicitBoundary;
    PromptCacheMarkerLocation location = PromptCacheMarkerLocation::MessageBoundary;
    // Byte count within the untrimmed leading System/Developer message.
    std::uint32_t leading_instruction_bytes = 0;
    std::uint32_t after_tool_count          = 0;
    // For MessagePartBoundary, after_message_count identifies the containing message using a
    // one-based count and this value identifies the number of serialized parts within it.
    std::uint32_t after_message_part_count = 0;

    [[nodiscard]] friend constexpr bool operator==(PromptCacheMarker,
                                                   PromptCacheMarker) noexcept = default;
};

struct ContextCacheHints {
    std::optional<std::string> session_key;
    CacheRetentionHint retention = CacheRetentionHint::Default;
    std::vector<PromptCacheMarker> markers;
    // Protocols with their own automatic/explicit write policy disable the Engine's structural
    // candidates. Exact reads from already-published shared prefixes remain enabled.
    bool allow_engine_automatic_shared_prefixes = true;
    // Advance the named session lineage when session_key is present. This does not require an
    // anonymous content-matched source to be retained.
    bool update_session_index = true;
};

// Engine::prepare_tokens' `parts_at`, beside a place in the prompt.
inline constexpr std::uint32_t kPartsNowhere = 0;
inline constexpr std::uint32_t kPartsAtGap   = std::numeric_limits<std::uint32_t>::max();

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
    ContextCacheHints context_cache;
};

enum class RequestErrorKind : std::uint8_t {
    ContextLengthExceeded,
    ThinkingBudgetCapacityInsufficient,
    MediaBudgetExceeded,
    InvalidMedia,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
    // The model computed a NaN or an infinity for the request (its final hidden state); the
    // request fails alone and the server keeps serving the others.
    NumericalFailure,
};

// The free Device memory cannot hold what the EngineOptions ask for: the KV capacity of the
// requested max_context with the model, its drafter and the cached Device states. what() carries
// the refusal's numbers. An Engine construction that throws it left nothing allocated behind, so a
// caller may construct again with options that need less (a smaller context, another drafter).
class CapacityError final : public std::invalid_argument {
public:
    explicit CapacityError(const std::string& message) : std::invalid_argument(message) {}
};

// EngineOptions::plan_gate declined the plan the free memory picked: the construction stopped
// before its kernel warm-up and left nothing allocated behind.
class PlanDeclined final : public std::runtime_error {
public:
    explicit PlanDeclined(const std::string& message) : std::runtime_error(message) {}
};

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message)
        : std::invalid_argument(std::move(message)), kind_(kind) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

private:
    RequestErrorKind kind_;
};

struct PromptSummary {
    bool starts_in_reasoning    = false;
    // The model may open a reasoning section itself (its prompt does not already hold one).
    bool reasoning_open_allowed = false;
    std::uint32_t prompt_tokens = 0;
    bool has_media              = false;
    // The chat template defines a thinking-budget control (text that ends reasoning early), so a
    // thinking budget can be enforced; gpt-oss's harmony template defines none.
    bool thinking_budget_control = false;
    // The effort the prompt was written with where the chat template refused the requested one
    // (Qwen 3.8 takes no max: xhigh). Unset where it took it, or none was requested.
    std::optional<ReasoningEffort> effort_taken;
    // Tokens this prompt's request must not sample (tool_choice none with tools declared: the
    // template's tool-call opener, so the model answers in text). The serve layer
    // (generation_service) adds each as a logit_bias of -100 that replaces the request's own entry
    // for it; an embedder of the Engine applies them the same way.
    std::vector<TokenId> banned_tokens;
    // A structural tag (OutputConstraintKind::StructuralTag, compiled for the request's own
    // special-token visibility; its header tokens are structural, so it reads them either way) the
    // serve layer compiles as the request's header steer when it carries no constraint of its own:
    // tool_choice none on a format whose call is a message of its own (harmony), where a header
    // constraint is the only way to keep the model from writing it. It spells every header the
    // output may write, so it is compiled with OutputConstraintSpec::reads_answer_header, for a
    // presented (not raw) output. Set only where the model may open its reasoning at the first
    // token (reasoning_open_allowed, not starts_in_reasoning). Empty: none.
    std::string refusal_tag;

    // The request thinks: its prompt starts the reasoning (Qwen), or leaves the model to open it
    // (Gemma 4 with thinking on, gpt-oss). It selects the thinking sampler preset and speculation.
    [[nodiscard]] constexpr bool thinking() const noexcept {
        return starts_in_reasoning || reasoning_open_allowed;
    }
};

struct PromptPreparationStats {
    double seconds                       = 0.0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
    double tokenize_seconds              = 0.0;
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
};

struct MediaCacheSummary {
    std::size_t capacity_bytes       = 0;
    std::size_t live_capacity_bytes  = 0;
    std::size_t retained_bytes       = 0;
    std::size_t live_bytes           = 0;
    std::size_t entries              = 0;
    std::size_t inflight             = 0;
    std::size_t queued_tasks         = 0;
    std::size_t active_tasks         = 0;
    std::uint32_t preprocess_threads = 0;
    std::uint64_t hits               = 0;
    std::uint64_t misses             = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions          = 0;
    std::uint64_t oversize_bypasses  = 0;
};

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
    // The output repeated one short period (StopPolicy::repetition_window).
    Repetition,
    // The device had no page of KV left for it, only running requests held them, and none of those
    // could resume later (EngineOptions::kv_lease_window). Not a limit the request asked for.
    DeviceMemory,
};

// The request log's spelling of each reason; the operational log and the CLI print it with spaces
// or dashes in place of the underscores.
[[nodiscard]] constexpr std::string_view finish_reason_name(FinishReason reason) noexcept {
    switch (reason) {
    case FinishReason::None:
        return "none";
    case FinishReason::OutputLimit:
        return "output_limit";
    case FinishReason::ContextCapacity:
        return "context_capacity";
    case FinishReason::StopToken:
        return "stop_token";
    case FinishReason::StopString:
        return "stop_string";
    case FinishReason::Cancelled:
        return "cancelled";
    case FinishReason::Repetition:
        return "repetition";
    case FinishReason::DeviceMemory:
        return "device_memory";
    }
    return "unknown";
}

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
};

// A generated token's log probability (natural log) from the model's raw logits: a log_softmax
// over the vocabulary before logit_bias, the penalties, temperature, the filters and a constraint
// mask (vLLM's raw logprobs). `top` holds the most likely tokens, logit descending, lower id first
// among equals. A token the engine injected rather than sampled (the thinking budget's close) has
// logprob 0 and no alternatives.
struct TokenLogprob {
    TokenId token  = 0;
    float logprob  = 0.0F;
};
struct GeneratedLogprob {
    TokenId token = 0;
    float logprob = 0.0F;
    std::vector<TokenLogprob> top;
};

// Exact prompt accounting selected at admission. Streaming consumers receive this once before any
// OutputDelta, after the prefix choice and materialization reservation are committed and before
// transfer/prefill execution.
struct GenerationStart {
    PromptSummary prompt;
    std::uint32_t reused_prompt_tokens = 0;
};

// Cumulative prompt frontier published only after the corresponding Program work has completed.
// The Engine owns the request-relative clock and accounting; protocol adapters choose names and
// units for the wire representation.
struct PromptProgress {
    std::uint32_t total_prompt_tokens     = 0;
    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t processed_prompt_tokens = 0;
    std::uint64_t elapsed_ns              = 0;
};

// Cumulative timing snapshot at one stable output-commit boundary. Generated tokens count model
// and Engine-injected tokens accepted into the sequence, independently of whether the Frontend has
// enough visible bytes to publish an OutputDelta for that boundary. The injected ones
// (ThinkingBudgetStats::injected_tokens and OutputConstraintStats::dictated_tokens) were not
// decoded: a rate leaves them out.
struct GenerationTimingObservation {
    std::uint32_t generated_tokens      = 0;
    std::uint32_t injected_tokens       = 0; // of generated_tokens
    std::uint64_t prompt_elapsed_ns     = 0;
    std::uint64_t generation_elapsed_ns = 0;
};

class OutputSink {
public:
    virtual ~OutputSink()                                   = default;
    virtual void start(GenerationStart start)               = 0;
    virtual void progress(PromptProgress progress)          = 0;
    virtual void timing(GenerationTimingObservation timing) = 0;
    virtual void publish(OutputDelta delta)                 = 0;
    // The log probabilities of the tokens generated since the last call, in order, for a request
    // that asked for them (SamplingOverrides::logprobs). They come before the text those tokens
    // produce, which a stop string or a tool call may hold back or drop.
    virtual void logprobs(std::vector<GeneratedLogprob> /*entries*/) {}

    // Sent for a call that is long in the writing, in a syntax that can tell (Qwen's).
    virtual void tool_call(ToolCallDelta /*delta*/) {}
};

enum class OutputConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

// Observation affects only request publication. It never changes model execution, output
// semantics, scheduling, or cache selection. Live observations require a Streaming consumer;
// phase timings may also be retained for an Aggregate terminal response.
struct GenerationObservationOptions {
    bool phase_timings   = false;
    bool live_timings    = false;
    bool prompt_progress = false;
};

class CancellationView {
public:
    CancellationView() = default;
    explicit CancellationView(std::function<bool()> requested);

    [[nodiscard]] bool requested() const;

private:
    std::function<bool()> requested_;
};

// Deadline and cancellation apply to all host-side prompt preparation work. Empty values mean
// unbounded preparation.
struct PreparationControl {
    std::chrono::steady_clock::time_point deadline;
    CancellationView cancellation;
};

// Request-stage wall timings retained for end-to-end latency/rate reporting. Prefill/decode are
// Program execution elapsed time and include Device completion waits; total also includes queueing
// and other request lifetime. They are not Host-work phases. GenerationEngineTiming below is the
// direct, mutually-exclusive Host observation contract.
struct GenerationTimings {
    double prepare_seconds     = 0.0;
    double first_token_seconds = 0.0;
    double vision_seconds      = 0.0;
    double prefill_seconds     = 0.0;
    double decode_seconds      = 0.0;
    // Request wall phases at committed model-state boundaries. Prompt begins when admission and
    // its exact reuse choice are published and ends at the first accepted output token. Generation
    // spans the first through last accepted output token and therefore has N-1 token intervals.
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    double total_seconds           = 0.0;
};

// Wall elapsed time directly observed in Engine-owned regions. "Exposed" values are latency
// exposure: every active request delayed by one compact-batch unit observes that unit's full
// elapsed time, so values from concurrent requests must not be summed. Device wait is reported
// separately from Host-active work.
struct GenerationEngineTiming {
    double queue_wait_seconds                   = 0.0;
    double engine_boundary_exposed_seconds      = 0.0;
    double program_submit_exposed_seconds       = 0.0;
    double program_post_exposed_seconds         = 0.0;
    double engine_commit_output_exposed_seconds = 0.0;
    double engine_maintenance_exposed_seconds   = 0.0;
    double device_wait_exposed_seconds          = 0.0;
    double decode_host_exposed_seconds          = 0.0;
    double decode_device_wait_exposed_seconds   = 0.0;
    std::uint64_t prefill_units                 = 0;
    std::uint64_t decode_rounds                 = 0;
    std::uint64_t control_units                 = 0;
};

// A round whose chain stopped itself, as SpeculativeOptions::keep_chains keeps it.
struct ChainRound {
    std::uint32_t accepted = 0;
    std::vector<float> chances; // what the drafter gave each draft of the chain, in order
};

struct SpeculativeStats {
    SpeculativeBackend backend    = SpeculativeBackend::None;
    bool enabled                  = false;
    std::uint32_t draft_window    = 0; // the request's draft depth
    // Rounds this request verified in a launch wider than its depth (a batch with a deeper
    // request, or a depth the engine captured no window of its own for). The row then drafts at
    // the launch's width (its columns are verified anyway), so accepted_per_position may grow past
    // draft_window; a request whose depth caps its drafts (RequestSpeculation::caps_drafts) drafts
    // at most its depth.
    std::uint64_t wide_rounds     = 0;
    // Rounds whose DFlash drafter computed only the anchor and its drafts, not its whole block
    // (DFlashDraftWidth::Drafts, SpeculativeOptions::draft_width).
    std::uint64_t narrow_rounds   = 0;
    std::uint64_t rounds          = 0;
    std::uint64_t drafted_tokens  = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t fallback_steps  = 0;
    // Of fallback_steps, the DFlash rounds this constrained request verified without the drafts
    // it could have verified: its step filled its masks before the launch, because the host time
    // the step's constraints declare for them is too long to overlap the kernels (a client's EBNF
    // grammar past its reasoning in the step). Declared, never measured.
    std::uint64_t constraint_fallback_steps = 0;
    std::vector<std::uint64_t> accepted_per_position;
    // Rounds this request verified below its depth because the step's load bound capped it
    // (SpeculativeOptions::load); they do not feed its watchdog. A request's own named depth
    // (RequestSpeculation::caps_drafts) caps its drafts at that depth instead and counts no
    // capped round: its rounds are at its depth.
    std::uint64_t capped_rounds = 0;
    // Rounds whose chain held copied drafts (SpeculativeOptions::ngram_draft_tokens), and the
    // drafts they accepted; both are also counted in rounds and accepted_tokens.
    std::uint64_t copy_rounds          = 0;
    std::uint64_t copy_accepted_tokens = 0;
    // Side drafts this request verified (SpeculativeOptions::side_draft_tokens), beside the chains
    // drafted_tokens counts, and the rounds that went on from one: its token is the last of the
    // round's accepted_tokens.
    std::uint64_t side_drafted_tokens = 0;
    std::uint64_t mended_rounds       = 0;
    // Tokens this request decoded plainly in a speculative engine, one per step (after its
    // watchdog tripped and no row of a step drafted, or after a load bound of 0 turned it plain:
    // load_plain). A request that
    // ran to its limit generated 1 + rounds + accepted_tokens + fallback_steps + plain_steps
    // tokens.
    std::uint64_t plain_steps = 0;
    bool load_plain           = false;
    // Its prompt held more tokens than the context bound (SpeculativeOptions::context_limit):
    // a request that would have drafted decoded plainly from its first token.
    bool context_plain = false;
    // The acceptance watchdog's verdict (SpeculativeOptions::acceptance_floor): the round it
    // tripped at and the rolling tokens per round it saw. From then on the request drafts no
    // more (fallback_steps beside drafting rows, else plain_steps).
    bool watchdog_tripped            = false;
    std::uint64_t watchdog_round     = 0;
    double watchdog_tokens_per_round = 0.0;
    // Verdicts below the floor that kept the request drafting because another row of its step
    // kept drafting (the step's speculative launch runs anyway) while it still emitted at least
    // 1.4 tokens per round; the watchdog judged again after the next round.
    std::uint64_t shared_trip_deferrals = 0;
    // Trips that moved the request to a shallower depth (SpeculativeOptions::step_down) instead of
    // plain decode, and the depth it speculated at last (draft_window when it never stepped).
    std::uint32_t step_downs        = 0;
    std::uint32_t final_draft_window = 0;
    std::vector<ChainRound> chains; // SpeculativeOptions::keep_chains
};

struct ThinkingBudgetStats {
    std::optional<std::uint32_t> configured_budget;
    // The budget is the engine's answer room (ThinkingControlOptions::answer_room), not one the
    // request or the server named.
    bool answer_room = false;
    // Model-origin tokens accepted while thinking remained open, including the token that closes
    // it; counted for every response that starts in thinking, with or without a budget.
    std::uint32_t model_thinking_tokens = 0;
    // Complete tokenizer-derived target-control suffix committed by Engine.
    std::uint32_t injected_tokens = 0;
    bool applied                  = false;
    // The suffix was injected because the thinking repeated itself
    // (StopPolicy::repetition_concludes_thinking), not because the budget ran out.
    bool loop_concluded = false;
};

enum class PrefixReusePath : std::uint8_t {
    Root,
    PrivateEndpoint,
    PrivateTurnClosure,
    PrivateResponseReplay,
    PrivateLongAnchor,
    SharedStablePrefix,
    // A resident endpoint of an attention-only model, cut back to a neutral frontier below the
    // common prefix of its ledger and the prompt (#485).
    PrivateTruncatedEndpoint,
};

// Why bounded pressure planning stopped for the materialization decision committed to one request.
enum class MaterializationStopReason : std::uint8_t {
    NoPressure,
    QueueExhausted,
    TargetBudget,
    ExpansionCapacity,
    PlanningBudget,
    InsufficientExpectedGain,
    WorkBudget,
};

[[nodiscard]] inline constexpr const char*
materialization_stop_reason_name(MaterializationStopReason reason) noexcept {
    switch (reason) {
    case MaterializationStopReason::NoPressure:
        return "no_pressure";
    case MaterializationStopReason::QueueExhausted:
        return "queue_exhausted";
    case MaterializationStopReason::TargetBudget:
        return "target_budget";
    case MaterializationStopReason::ExpansionCapacity:
        return "expansion_capacity";
    case MaterializationStopReason::PlanningBudget:
        return "planning_budget";
    case MaterializationStopReason::InsufficientExpectedGain:
        return "insufficient_expected_gain";
    case MaterializationStopReason::WorkBudget:
        return "work_budget";
    }
    return "no_pressure";
}

enum class MaterializationSearchPhase : std::uint8_t {
    None,
    Setup,
    Construction,
    Assessment,
    Expansion,
    Refinement,
};

[[nodiscard]] inline constexpr const char*
materialization_search_phase_name(MaterializationSearchPhase phase) noexcept {
    switch (phase) {
    case MaterializationSearchPhase::None:
        return "none";
    case MaterializationSearchPhase::Setup:
        return "setup";
    case MaterializationSearchPhase::Construction:
        return "construction";
    case MaterializationSearchPhase::Assessment:
        return "assessment";
    case MaterializationSearchPhase::Expansion:
        return "expansion";
    case MaterializationSearchPhase::Refinement:
        return "refinement";
    }
    return "none";
}

struct MaterializationDiagnostics {
    std::uint64_t predicted_now_ns           = 0;
    std::uint64_t predicted_future_loss_ns   = 0;
    std::uint64_t predicted_total_ns         = 0;
    std::uint32_t targets_evaluated          = 0;
    std::uint64_t projection_work            = 0;
    std::uint64_t planning_elapsed_ns        = 0;
    std::uint64_t search_elapsed_ns          = 0;
    MaterializationStopReason stop_reason    = MaterializationStopReason::NoPressure;
    bool budget_exhausted                    = false;
    std::uint32_t selected_degradation_units = 0;
    bool selected_maximal_fallback           = false;

    std::uint64_t initial_predicted_total_ns = 0;
    std::optional<std::uint64_t> first_improvement_ns;
    std::uint32_t incumbent_improvements         = 0;
    std::uint64_t search_work                    = 0;
    std::uint64_t search_granted_units           = 0;
    // Work units this planning call, and its optional search, charged to the boundary
    // (materialization_budget.h): what planning_elapsed_ns and search_elapsed_ns calibrate.
    std::uint64_t planning_units                 = 0;
    std::uint64_t search_units                   = 0;
    std::uint32_t search_renewals                = 0;
    bool search_discovery_used                   = false;
    MaterializationSearchPhase search_stop_phase = MaterializationSearchPhase::None;
    bool search_boundary_limited                 = false;

    [[nodiscard]] friend constexpr bool
    operator==(const MaterializationDiagnostics&,
               const MaterializationDiagnostics&) noexcept = default;
};

struct GenerationResult {
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    // One entry per generated_token_ids entry when the request asked (SamplingOverrides::logprobs).
    std::vector<GeneratedLogprob> logprobs;
    std::string content;
    std::string reasoning;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    std::uint32_t reasoning_tokens = 0;
    // The leading generated tokens that are the reasoning, its markers included: an empty thought
    // has none of reasoning_tokens but its two markers here.
    std::uint32_t reasoning_span_tokens = 0;
    FinishReason finish_reason     = FinishReason::None;
    std::optional<std::string> matched_stop_string;
    std::uint32_t reused_prompt_tokens = 0;
    PrefixReusePath prefix_reuse_path  = PrefixReusePath::Root;
    // Times the request left its lane for want of KV pages and resumed from its text
    // (EngineOptions::kv_lease_window).
    std::uint32_t preemptions = 0;
    MaterializationDiagnostics materialization;
    GenerationTimings timings;
    GenerationEngineTiming engine_timing;
    SpeculativeStats speculative;
    ThinkingBudgetStats thinking;
    OutputConstraintStats constraint;
};

struct ArenaMemorySummary {
    std::size_t capacity_bytes  = 0;
    std::size_t used_bytes      = 0;
    std::size_t peak_used_bytes = 0;
};

// Logical regions within the one physical workspace allocation. These byte values describe
// layout and live extents and must not be added to workspace.capacity_bytes.
struct VisionWorkspaceMemorySummary {
    std::uint32_t aggregate_prompt_tokens = 0;
    std::uint32_t max_item_tokens         = 0;
    std::size_t general_capacity_bytes    = 0;
    std::size_t encode_peak_bytes         = 0;
    std::size_t handoff_offset_bytes      = 0;
    std::size_t handoff_capacity_bytes    = 0;
    std::size_t handoff_active_bytes      = 0;
    std::size_t handoff_peak_bytes        = 0;
};

// The longest automatic context a lower max_concurrency would fit (MemorySummary::
// lower_concurrency_fits): what an operator can trade concurrency for when the asked one fits
// only a context below the automatic floor.
struct ConcurrencyFit {
    std::uint32_t max_concurrency = 0;
    std::uint32_t max_context     = 0;
};

// One region of the chosen rung's text prefill arena (#615 W5, #940): the op that takes it, its
// offset and bytes in the arena, and whether it is an op's raw scratch rather than a tensor.
struct PlanWorkspaceRegion {
    std::string op;
    std::uint64_t offset = 0;
    std::uint64_t bytes  = 0;
    bool scratch         = false;
};

// One rung of the startup plan ladder (src/runtime/engine/plan_ladder.h): a complete memory plan
// derived from the artifact, the options and the device's discrete facts.
struct PlanRungSummary {
    std::uint32_t max_context          = 0;
    std::uint32_t kv_tokens            = 0; // the pool, every lane's
    std::uint32_t cached_device_states = 0;
    std::uint32_t prefill_chunk        = 0;
    // The sliding rings' tokens for each request (EngineOptions::ring_pages; 0: whole rings, or
    // none), and those of a whole ring.
    std::uint32_t ring_tokens       = 0;
    std::uint32_t whole_ring_tokens = 0;
    std::string step;      // the axis it stepped: top, pool, states, context, chunk, survival, ...
    bool survival = false; // below the context floor: served with a warning
    // Its Program reservation with the CUDA graph allowance, and what the selection needs free
    // after the weights for it: every margin, a survival rung without the class reserve (0 for
    // both: the family cannot plan this shape).
    std::uint64_t bytes        = 0;
    std::uint64_t needed_bytes = 0;
};

// The plan ladder as startup used it: the rung the free memory picked (1 is the top) and why.
struct PlanSummary {
    std::uint32_t rung  = 0; // 1-based; 0: no ladder (the causal-scoring Engine)
    std::uint32_t rungs = 0;
    // The rung picked before the kernel warm-up, with allowances for what that takes; `rung` is
    // picked once it is measured, higher or lower.
    std::uint32_t selected_rung = 0;
    // 1-based: the first rung at the configured prefill chunk. The rungs above it only widen an
    // MoE's automatic chunk (#1483), so a rung between them gives up no asked context, pool, state
    // or drafter (0: no ladder).
    std::uint32_t configured_rung = 0;
    // How the rung was admitted: "kept" (every margin), "soft" (without the class reserve of a GPU
    // Windows shares), "warm_up" (on the warm-up's measured graphs).
    std::string reserve;
    PlanRungSummary chosen;
    std::uint64_t device_total_bytes = 0;
    std::uint64_t weight_bytes       = 0; // the target's and a separate drafter's
    std::uint64_t free_bytes         = 0; // free after the weights, as the selection read it
    std::uint64_t base_margin_bytes  = 0;
    std::uint64_t reserve_bytes      = 0; // the class reserve (includes the base margin)
    std::uint64_t allowance_bytes    = 0; // the kernel warm-up's (0: none runs)
    // How much more free memory the top rung, and the rung above the chosen one, would need (0:
    // the chosen rung is the top).
    std::uint64_t top_shortfall_bytes  = 0;
    std::uint64_t next_shortfall_bytes = 0;
    // When the rung above the chosen one fits without the class reserve: the longest context, and
    // its pool, of the rungs above that do (the reserve, not the memory, limits the plan; an
    // explicit --max-context at one lane, or --kv-capacity, gives the reserve up). 0: none.
    std::uint32_t reserve_limited_context   = 0;
    std::uint32_t reserve_limited_kv_tokens = 0;
    // What the ladder's planners and the selection took, for the log only (no decision reads it).
    std::uint32_t planning_milliseconds = 0;
    // What would get more, one sentence each ("--max-concurrency 2 fits 98,304 tokens").
    std::vector<std::string> advice;
    // What this model's rounds said at an earlier start of the tile that the weight walk's
    // companion reads ahead for (--round-tiles), one sentence each with both times.
    std::vector<std::string> route_verdicts;
    // Where the kernel ranking's races timed other kernels than this build's; empty otherwise.
    std::string kernel_ranking;
    // Every rung, top first: filled by the dry run (ninferno-serve --plan) only.
    std::vector<PlanRungSummary> ladder;
    // The chosen rung's text prefill arena region by region, in the order a chunk takes them, as
    // its planner lays them out (the started Program's workspace plan): the dry run only.
    std::vector<PlanWorkspaceRegion> workspace_regions;
};

struct MemorySummary {
    int device                                = 0;
    std::uint32_t max_context                 = 0;
    // An automatic max_context (EngineOptions::max_context_automatic) and the model's own position
    // capacity it started from: max_context below it is what the free memory allowed (or the cap).
    bool max_context_automatic                = false;
    std::uint32_t max_context_native          = 0;
    // The prefill chunk the Program runs (EngineOptions::prefill_chunk_automatic may narrow it).
    std::uint32_t prefill_chunk               = 0;
    // The call a prompt as long as max_context is read at in memory that the expert offload's cache
    // lends (DECISIONS 340); 0: no wider than prefill_chunk.
    std::uint32_t lent_prompt_tokens = 0;
    // With max_concurrency above 1 and an automatic context below its floor (8192, or the model's
    // own when smaller): for each lower concurrency that fits more, the longest context it fits.
    std::vector<ConcurrencyFit> lower_concurrency_fits;
    KvCapacityMode kv_capacity_mode           = KvCapacityMode::Explicit;
    std::uint32_t kv_capacity                 = 0; // Resolved page-aligned Main KV capacity.
    std::uint32_t kv_capacity_page_groups     = 0;
    std::uint32_t kv_capacity_max_page_groups = 0;
    KvCacheStorage kv_cache                   = KvCacheStorage::BFloat16;
    // The one-byte rows (Fp8E4M3Row256, also the sliding rings') hold int8 codes, not E4M3: the
    // Gemma 4 / dense rows of an sm_75..88 build (kv_cache_storage_layout, #991).
    bool kv_rows_int8 = false;
    ArenaMemorySummary weights;
    ArenaMemorySummary sequence;
    ArenaMemorySummary workspace;
    std::optional<VisionWorkspaceMemorySummary> vision_workspace;
    std::size_t minimum_runtime_reservation_bytes = 0;
    std::size_t kv_capacity_increment_bytes       = 0;
    std::size_t runtime_reservation_bytes         = 0;
    std::size_t available_after_weights_bytes     = 0;
    std::size_t available_after_startup_bytes     = 0;
    std::size_t kv_capacity_headroom_bytes        = 0;
    std::size_t planned_slack_bytes               = 0;
    std::size_t workspace_logical_peak_bytes      = 0;
    std::size_t cuda_graph_allowance_bytes        = 0;
    // The executables of the captured graphs, one for each shape of a batch's round, and how many
    // of them the allowance is for (docs/reference/serving.md, "Graphs and workspace").
    std::size_t cuda_graphs         = 0;
    std::size_t cuda_graphs_planned = 0;
    // The speculative graphs each launch window takes of that allowance: its draft depth and the
    // speculative batches it is captured for (a depth only a load bound asks runs from the bound's
    // lanes; no window runs from a bound of 0's lanes on).
    struct SpeculativeGraphWindow {
        std::uint32_t draft_tokens    = 0;
        std::uint32_t first_batch     = 0;
        std::uint32_t last_batch      = 0;
        std::size_t allowance_bytes   = 0;
    };
    std::vector<SpeculativeGraphWindow> speculative_graph_windows;
    // The side drafts a launch of those windows gives each of its rows
    // (SpeculativeOptions::side_drafts), by draft depth and rows. None where the model's round
    // verifies no columns beside its chain.
    std::vector<SideDrafts> side_drafts;
    // The launches whose chains stop themselves (SpeculativeOptions::sure_chains).
    std::vector<SureChains> sure_chains;
    std::size_t kv_payload_bytes                  = 0;
    // Cached Device StateImages of the context cache beyond the active ones; automatic when the
    // count was not configured (then chosen from [1, default] by the free memory).
    std::uint32_t cached_device_states            = 0;
    std::uint32_t cached_device_states_default    = 0;
    bool cached_device_states_automatic           = false;
    std::uint32_t host_state_capacity_slots       = 0;
    std::uint32_t host_state_occupied_slots       = 0;
    std::size_t host_kv_capacity_bytes            = 0;
    // An automatic Host tier (ContextCacheOptions::host_tier_automatic): the defaults it started
    // from, the pinning budget it was fitted to, and whether it had to be scaled down.
    bool host_tier_automatic                      = false;
    bool host_tier_reduced                        = false;
    std::uint32_t host_state_slots_default        = 0;
    std::size_t host_kv_capacity_default_bytes    = 0;
    std::size_t host_tier_budget_bytes            = 0;
    // The host's GPUs that budget is a share of (automatic_host_tier_budget).
    int host_tier_share_gpus = 1;
    // Pins of the automatic tier the driver refused at startup (another process pinned first),
    // each halving the tier before it was pinned again.
    std::uint32_t host_tier_pin_refusals = 0;
    // The Host tier was pinned without the host-wide lock that serializes servers started together.
    bool host_tier_pin_unserialized               = false;
    std::size_t host_kv_occupied_bytes            = 0;
    // The kernel warm-up construction ran before it measured the free memory for an automatic fit
    // (the plan's kernels load their code and grow the per-thread local memory for good): the
    // prefill widths it covers (1..N), the probe Programs that captured every decode graph class,
    // its time, the free Device memory it took for good, and the CUDA stack limit
    // (cudaLimitStackSize, per resident thread) before and after it, with the warm-up step that
    // last raised it (empty when none did).
    bool kernel_warm_up                           = false;
    std::uint32_t kernel_warm_up_prefill_widths   = 0;
    // The widths whose kernels it asked for (one per width class of 1..prefill_widths), ascending.
    std::vector<std::uint32_t> kernel_warm_up_widths_run;
    std::uint32_t kernel_warm_up_graph_passes     = 0;
    double kernel_warm_up_seconds                 = 0.0;
    std::size_t kernel_warm_up_lasting_bytes      = 0;
    std::size_t kernel_warm_up_planned_bytes      = 0; // of them, by the selected plan
    // What the kernels' code and per-thread stack may take. A start with every sizing option given
    // runs no warm-up and keeps nothing for it: the kernels take it from what that plan leaves.
    std::size_t kernel_memory_allowance_bytes     = 0;
    std::size_t stack_limit_before_bytes          = 0;
    std::size_t stack_limit_bytes                 = 0;
    std::size_t stack_limit_planned_bytes         = 0; // the frame the plan keeps memory for
    std::string stack_limit_source;
    // Device memory pinning the context cache's Host tier takes (the driver's page tables for the
    // pinned bytes), measured by the warm-up and reserved in the fit.
    std::size_t host_pin_device_bytes             = 0;
    // The host's memory the process keeps page-locked for the GPU, and what of it lies in pages of
    // 2 MiB, which the GPU reads faster than those of 4 KiB.
    std::size_t pinned_host_bytes                 = 0;
    std::size_t pinned_host_large_bytes           = 0;
    std::size_t graph_returned_bytes              = 0;
    // The plan ladder's rung the free memory picked (context, pool, cached states and chunk above
    // are its sizes).
    PlanSummary plan;
};

// Worker-owned monotonic nanosecond counters. Top-level Host phases are mutually exclusive;
// device_wait_ns is blocked wall time and is intentionally excluded from their sum. Detail values
// are subsets of a top-level phase and must not be added to Host-active time again.
struct RuntimeHostWorkStats {
    std::uint64_t engine_boundary_ns      = 0;
    std::uint64_t program_submit_ns       = 0;
    std::uint64_t program_post_ns         = 0;
    std::uint64_t engine_commit_output_ns = 0;
    std::uint64_t engine_maintenance_ns   = 0;
    std::uint64_t device_wait_ns          = 0;

    std::uint64_t decode_host_ns         = 0;
    std::uint64_t decode_device_wait_ns  = 0;
    std::uint64_t prefill_host_ns        = 0;
    std::uint64_t prefill_device_wait_ns = 0;
    std::uint64_t control_host_ns        = 0;
    std::uint64_t control_device_wait_ns = 0;
    std::uint64_t prefill_units          = 0;
    std::uint64_t control_units          = 0;

    std::uint64_t admission_policy_ns           = 0;
    std::uint64_t context_progress_ns           = 0;
    std::uint64_t stats_publication_ns          = 0;
    std::uint64_t admission_policy_invocations  = 0;
    std::uint64_t context_progress_invocations  = 0;
    std::uint64_t stats_publication_invocations = 0;
};

// Monotonic execution counters, boundary-consistent current gauges, and explicitly named last
// decision observations. Consumers derive interval counters by subtracting two snapshots.
struct RuntimeStats {
    RuntimeHostWorkStats host_work;
    // Actual prompt tokens evaluated by prefill; reused checkpoint-prefix tokens are excluded.
    std::uint64_t computed_prefill_tokens = 0;
    // Tokens committed by decode rounds; the first token emitted by prefill is excluded.
    std::uint64_t committed_decode_tokens = 0;
    // Decode batch executions and the sum of their batch sizes.
    std::uint64_t decode_rounds             = 0;
    std::uint64_t decode_row_rounds         = 0;
    std::uint32_t running_requests          = 0;
    std::uint32_t prefilling_requests       = 0;
    std::uint32_t decode_ready_requests     = 0;
    std::uint32_t waiting_requests          = 0;
    std::uint32_t materializing_requests    = 0;
    std::uint32_t capture_pending_requests  = 0;
    std::uint32_t terminal_pending_requests = 0;
    std::uint64_t active_captures_completed = 0;
    std::uint64_t active_captures_aborted   = 0;
    // Failures inside the Engine that it went on from: the requests in flight were answered
    // Unavailable and the context cache was emptied. Each is a defect, or a CUDA error the device
    // survived.
    std::uint64_t engine_resets = 0;
    // Capture decisions that assessed a target, the targets they assessed, their host time and
    // the longest one (since start): what the work units of a search are held against
    // (materialization_budget.h).
    std::uint64_t capture_searches         = 0;
    std::uint64_t capture_targets_assessed = 0;
    std::uint64_t capture_search_ns        = 0;
    std::uint64_t capture_search_max_ns    = 0;
    // The expert offload's cache (--expert-offload; zero without it), as its last snapshot (every
    // 64 decode rounds) counted since start: its Device slots, the MoE calls it staged, the
    // experts those calls routed (each distinct expert of a call once) and of those the ones read
    // over PCIe (copied or prestaged) and the ones the CPU computed. Held = the rest. The calls the
    // cache admits from (a decode's, and a prompt's of ops::MoeDeviceCache::admit_assignments
    // routed rows at most) apart from the wider ones of a prompt (prefill_*), whose misses it does
    // not admit.
    bool expert_cache                       = false; // offload on (its cache may have 0 slots)
    std::uint64_t expert_cache_slots        = 0;
    std::uint64_t expert_cache_staged_calls = 0;
    std::uint64_t expert_cache_call_experts = 0;
    std::uint64_t expert_cache_pcie_experts = 0;
    std::uint64_t expert_cache_cpu_experts  = 0;
    std::uint64_t expert_cache_prefill_staged_calls = 0;
    std::uint64_t expert_cache_prefill_call_experts = 0;
    std::uint64_t expert_cache_prefill_pcie_experts = 0;
    std::uint64_t expert_cache_prefill_cpu_experts  = 0;
    // Of the decode calls above, those of a drafter's own layer (an MTP block's).
    std::uint64_t expert_cache_drafter_staged_calls = 0;
    std::uint64_t expert_cache_drafter_call_experts = 0;
    std::uint64_t expert_cache_drafter_pcie_experts = 0;

    // The companions of decode graphs (core/weight_walk.h) that gave up, 70 to 100 ms after they
    // began: the replays they ran beside, which took that long or waited for them, and the graphs
    // of those.
    std::uint64_t weight_walk_gave_up        = 0;
    std::uint64_t weight_walk_gave_up_graphs = 0;

    std::uint64_t root_selections                    = 0;
    std::uint64_t private_endpoint_selections        = 0;
    std::uint64_t private_turn_closure_selections    = 0;
    std::uint64_t private_response_replay_selections = 0;
    std::uint64_t private_long_anchor_selections     = 0;
    std::uint64_t shared_stable_prefix_selections    = 0;
    std::uint64_t private_truncated_endpoint_selections = 0;
    std::uint64_t reused_prompt_tokens               = 0;
    std::uint32_t last_selected_frontier_tokens      = 0;

    std::uint64_t state_moves     = 0;
    std::uint64_t state_forks     = 0;
    std::uint64_t state_restores  = 0;
    std::uint64_t state_d2h_count = 0;
    std::uint64_t state_h2d_count = 0;
    std::uint64_t state_d2d_count = 0;
    std::uint64_t state_d2h_bytes = 0;
    std::uint64_t state_h2d_bytes = 0;
    std::uint64_t state_d2d_bytes = 0;
    double state_d2h_seconds      = 0.0;
    double state_h2d_seconds      = 0.0;
    double state_d2d_seconds      = 0.0;
    // Of state_d2h_count, the moves to Host whose copy was made ahead of the request that needed
    // the place on Device: for each of the others a request waited. The bytes and seconds out hold
    // those copies too, also one that no move took.
    std::uint64_t state_d2h_ahead_count = 0;

    std::uint64_t main_kv_d2h_pages    = 0;
    std::uint64_t main_kv_h2d_pages    = 0;
    std::uint64_t main_kv_d2d_pages    = 0;
    std::uint64_t main_kv_d2h_bytes    = 0;
    std::uint64_t main_kv_h2d_bytes    = 0;
    std::uint64_t main_kv_d2d_bytes    = 0;
    double main_kv_d2h_seconds         = 0.0;
    double main_kv_h2d_seconds         = 0.0;
    double main_kv_d2d_seconds         = 0.0;
    std::uint64_t backend_kv_d2h_pages = 0;
    std::uint64_t backend_kv_h2d_pages = 0;
    std::uint64_t backend_kv_d2d_pages = 0;
    std::uint64_t backend_kv_d2h_bytes = 0;
    std::uint64_t backend_kv_h2d_bytes = 0;
    std::uint64_t backend_kv_d2d_bytes = 0;
    double backend_kv_d2h_seconds      = 0.0;
    double backend_kv_h2d_seconds      = 0.0;
    double backend_kv_d2d_seconds      = 0.0;

    std::uint64_t pressure_spill_pages                 = 0;
    std::uint64_t partial_tail_cow_pages               = 0;
    std::uint32_t device_state_occupied_slots          = 0;
    std::uint32_t host_state_occupied_slots            = 0;
    std::uint32_t device_main_kv_occupied_pages        = 0;
    std::uint32_t device_backend_kv_occupied_pages     = 0;
    std::size_t host_kv_occupied_bytes                 = 0;
    std::uint64_t pressure_private_owners_degraded     = 0;
    std::uint64_t pressure_private_owners_evicted      = 0;
    std::uint64_t pressure_shared_owners_degraded      = 0;
    std::uint64_t pressure_shared_owners_evicted       = 0;
    std::uint64_t pressure_checkpoints_dropped         = 0;
    std::uint64_t pressure_searches                    = 0;
    std::uint64_t pressure_search_budget_exhaustions   = 0;
    std::uint64_t pressure_maximal_fallback_selections = 0;
    std::uint32_t shared_active_references             = 0;
    std::uint64_t historical_fork_hits                 = 0;
    // Truncated-endpoint materializations aborted after their source was prepared (a diagnostic
    // for the tests: the source must then be whole).
    std::uint64_t truncated_source_aborts              = 0;
    double actual_context_transfer_seconds             = 0.0;
};

enum class ContextCostPresetSource : std::uint8_t {
    GenericDefault,
    CompiledDefault,
    External,
    // The compiled machine of the nearest measured board within the carry distance, as measured
    // (ContextCostSummary::machine names it).
    CarriedMachine,
};

[[nodiscard]] inline constexpr const char*
context_cost_preset_source_name(ContextCostPresetSource source) noexcept {
    switch (source) {
    case ContextCostPresetSource::GenericDefault:
        return "generic-default";
    case ContextCostPresetSource::CompiledDefault:
        return "compiled-default";
    case ContextCostPresetSource::External:
        return "external";
    case ContextCostPresetSource::CarriedMachine:
        return "carried-machine";
    }
    return "unknown";
}

struct ContextCostSummary {
    ContextCostPresetSource transfer_source = ContextCostPresetSource::GenericDefault;
    ContextCostPresetSource prefill_source  = ContextCostPresetSource::GenericDefault;
    // The device's class id ("gb202:170sm"): presets are found along its class chain.
    std::string gpu_class;
    // The compiled machine the device's class resolved to: "own <key>" (a key of its class chain),
    // "carried from <key> at <board distance>" (the nearest measured board), or "generic". The
    // distance is for the logs; the decision fingerprint records the key alone.
    std::string machine;
    std::string prefill_signature;
    std::filesystem::path preset_path;
};

// Static facts about the loaded model, independent of the current request context and memory
// layout. The Engine derives the model identity (model_id) and the dimension facts
// (vocab_size, embedding_size, native_context) from the loaded model, and measures the
// parameters, weight bytes, and weights profile from the artifact's tensor inventory. Serving
// renders these into the OpenAI-compatible /v1/models model object and its llama.cpp-compatible
// `meta` field.
struct ModelMetadata {
    std::string model_id;             // Artifact model name (directory metadata "name").
    std::string weights_id;           // Encoded formats of the artifact tensors (meta ftype).
    std::uint64_t vocab_size     = 0; // Tokenizer token domain (meta n_vocab).
    std::uint64_t embedding_size = 0; // Model embedding width (meta n_embd).
    std::uint64_t native_context = 0; // Model native/training context (meta n_ctx_train).
    std::uint64_t parameters     = 0; // Total logical weight elements (meta n_params).
    std::uint64_t weight_bytes   = 0; // Encoded weight payload bytes (meta size).
    // The activation widths the checkpoint's publisher validated its kept matrices with (bits ->
    // matrices, 0: named nowhere; empty: not said) and how many the fast mode runs below that width.
    std::map<int, std::uint64_t> published_activations;
    std::uint64_t below_published_activations      = 0; // under --activations fast
    std::uint64_t below_published_activations_int8 = 0; // under --activations int8
    // The decision fingerprint (LoadSummary::decision_fingerprint) and its plan manifest.
    std::string decision_fingerprint;
    std::string decision_manifest;
    // The plan ladder's rung the free memory picked at startup (MemorySummary::plan, without the
    // ladder), for /v1/models meta.plan_level and meta.plan.
    PlanSummary plan;
    // The board the engine runs on, printed beside the fingerprint and never hashed into it (two
    // boards of one chip type share a fingerprint): its PCI bus id ("0000:01:00.0") and UUID
    // ("GPU-..."); empty when CUDA could not say.
    std::string device_pci_bus_id;
    std::string device_uuid;
};

struct LoadSummary {
    std::string architecture;
    std::string model_name;
    std::string cuda_sync_mode;
    std::vector<std::string> weight_formats;
    std::string prefill_signature;
    // The served chat template as the decision fingerprint names it: "artifact", or the
    // --chat-template file by the bytes the served Frontend compiled.
    std::string chat_template_source;
    std::string gpu_class;   // the device class the route data is keyed by, e.g. "gb202:170sm"
    std::string route_table; // what the per-GPU-class route table is: loaded, absent, or refused
    // The device facts guessed or unreported, with the conservative choice taken (device_fact_notes).
    std::vector<std::string> device_facts;
    // The load-time route tuners: one line per tuned MoE layer shape (ops::tune_moe), per dense
    // problem the generic path's tuner timed during the warm-up, and for a start's route duels.
    std::vector<std::string> moe_tune;
    // The route pins given (--prefill-route, --decode-route, --moe-path): one line per pin, with
    // what the startup's calls in its band took (ops/route_pins.h), and a line for a
    // --route-policy other than the release's or a ranking fit that is stale or due. Empty
    // without either.
    std::vector<std::string> route_pins;
    // What of the routes only the debug log says: an aged ranking whose change was reviewed.
    std::vector<std::string> route_notes;
    // A speculative drafter's load notes (the dense decoder's DFlash feature projection: split by
    // tap, or whole and why); empty without one.
    std::string drafter;
    // What a prompt's calls do with the attention matrices the publisher marked for 16-bit
    // activations, and by which measurement (models/common/prompt_activations.h); empty without
    // such matrices and under --activations exact.
    std::string prompt_activations;
    // Steps an ordinary decode round runs, and the machine fact that default follows: the
    // process's CPU bandwidth quota (0: none). Both enter the decision fingerprint.
    std::uint32_t decode_steps_per_round = 1;
    // Every layer keeps per-token state only (attention, no sliding window) and nothing drafts: a
    // prompt which diverges inside a cached endpoint reuses its KV up to the divergence
    // (PrefixReusePath::PrivateTruncatedEndpoint).
    bool truncated_prefix_reuse          = false;
    std::uint64_t cpu_quota_us           = 0;
    std::uint64_t cpu_quota_period_us    = 0;
    // What the bound beside the output head takes, which spares a speculative round most of the
    // head's rows (ops/pruned_head.h). 0: none.
    std::uint64_t head_bound_bytes     = 0;
    double load_seconds                = 0.0;
    double upload_seconds              = 0.0;
    std::uint64_t artifact_bytes_read  = 0;
    std::uint64_t host_to_device_bytes = 0;
    std::uint64_t peak_staging_bytes   = 0;
    std::size_t device_object_count    = 0;
    std::size_t host_object_count      = 0;
    ContextCostSummary context_cost;
    ModelMetadata metadata;
    // The decision fingerprint (docs/maintainer/deterministic-decisions.md, Fingerprint):
    // "nf1-" + 16 hex digits of SHA-256 over decision_canonical, the canonical text of every input
    // the engine's decisions read (device facts, build, requested options, source files, decision
    // environment variables, the resolved plan, taint); decision_manifest, "nm1-" + 16 hex digits,
    // covers the resolved plan, the route lines (decision_routes) and the observed sizes
    // (decision_observed). decision_taint lists
    // the pillar violations present ("<what>=<detail>"), each also in the canonical text. Both are
    // "unreadable" when an input could not be read; the start goes on.
    std::string decision_fingerprint;
    std::string decision_manifest;
    std::string decision_canonical;
    std::vector<std::string> decision_taint;
    // The sizes startup took from the free memory (the "observed" section): in the manifest, not in
    // the fingerprint, until plan levels exist.
    std::string decision_observed;
    // The route the generic projection path selects for each problem the start ran, at the decode
    // and verify widths and the prefill chunk (the "routes" section, manifest only): replayable from
    // its own lines and the board's class (src/runtime/engine/decision_routes.h).
    std::string decision_routes;
    // The same lines with the authority and the evidence of each answer (the "route_evidence"
    // section, #614): text only, in neither the fingerprint nor the manifest's hash.
    std::string decision_route_evidence;
    // The artifact's id (16 bytes, lowercase hex), as the load read it: drawn at random per
    // conversion, so it names the file (observed), not what it computes.
    std::string artifact_id;
    // The artifact's source identity (artifact/source_identity.h, 64 lowercase hex digits: what it
    // was converted from and how), the key decisions and constants use; "none:<artifact id>" for
    // an artifact without one (converted before the converter recorded its inputs and digests),
    // so two such artifacts still fingerprint apart while every constant reads unknown for them.
    std::string source_identity;
};

} // namespace ninferno
