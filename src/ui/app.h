#pragma once

// ninferno-ui's HTTP side: the page, the JSON API it calls, and the chat proxy to a running model.
//
//   GET  /                 the page (compiled in; no external scripts, fonts or images)
//   GET  /api/state        GPUs (NVML), running processes, UI settings: polled by the page
//   GET  /api/catalog?gpu  recommended models with fit, speed and context for that GPU
//   GET  /api/quants?repo&gpu   a hub repository's quantizations with sizes and fit (one listing)
//   GET  /api/plan?repo&gpu&quant&ctx&par&kv&spec&act  the plan without the weights of one or every
//                          quantization and the largest that fits (ninferno-dry-plan/1); &fast=1:
//                          this process's own plan at once ("preliminary": true), without
//                          ninferno-serve's run (its workspace and MoE routes estimated)
//   GET  /api/local        models already converted (hub cache, --models-dir): architecture,
//                          size, quantization, what they take, the original kept beside them
//   GET  /api/search?q     the catalog's models and Hugging Face's search for q
//   POST /api/delete       {artifact}: a converted model (and its original when nothing else
//                          of that repository is left)
//   POST /api/delete_original {repo}: a converted hub model's downloaded original
//   GET  /api/log?id&n     the last lines of a process's output
//   POST /api/launch       {model, quant?, gpu, max_context?, spec?, precision?, activations?,
//                          spec_profile?}
//                          -> ninferno-serve (spec_profile: the tune beside the model, by request)
//   POST /api/tune         {artifact, gpu}: spec-tune on that GPU writes a tune beside the model
//                          (its progress: /api/state's process of kind "tune"; POST /api/stop ends
//                          it, leaving the tune before it in place)
//   POST /api/prepare      {model, quant?} -> download and convert only (--prepare-only)
//   POST /api/stop         {id}
//   POST /api/update       {action: install | restart}: install the newest release (the updater
//                          runs as a process); restart into it (the models stop)
//   /chat/<id>/...         the chat window (llama-ui's bundle) of a running model; its ./props is
//                          answered here, its ./v1/chat/completions forwarded to the model with
//                          the served model id filled in (streams; chat_ui.h)
//
// Every request passes access.h's Host check; every POST its Origin check and must be JSON (a
// form post from another site cannot be, without a CORS preflight that is never granted).

#include "ui/access.h"
#include "ui/catalog.h"
#include "ui/gpu_stats.h"
#include "ui/processes.h"
#include "product/plan/plan_quants.h"
#include "product/update/update_check.h"

#include <chrono>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace httplib {
class Server;
}

namespace ninferno::ui {

// The first model id of an OpenAI /v1/models body ("" when it names none).
[[nodiscard]] std::string first_model_id(const std::string& models_body);
// A chat request with "model" set to `served` when it has none (the page sends none; ninferno-serve
// requires the id it serves). Throws std::invalid_argument when the body is not a JSON object.
[[nodiscard]] std::string with_model(const std::string& chat_body, const std::string& served);

struct UiOptions {
    AccessPolicy access;
    std::filesystem::path serve_binary;            // ninferno-serve
    std::filesystem::path hub_cache;               // empty: convert::default_hub_cache()
    std::vector<std::filesystem::path> model_dirs; // more places holding .ninferno artifacts
    bool offline = false;                          // no hub listings (tests, air-gapped machines)
    // llama-ui's bundle for the chat window (chat_ui.h); empty: the page has no chat window.
    std::filesystem::path chat_ui;
    // Keep a hub model's downloaded original after its conversion (default: removed once the
    // converted model loaded, as nothing reads it again; ninferno-ui starts the converted file).
    bool keep_originals = false;
    // The catalog's feed: an http(s) URL of a catalog.json (src/ui/data/catalog.json's schema),
    // read at start and every 6 hours and kept in <hub cache>/ninferno-ui/catalog.json, which serves
    // until a read succeeds; empty: the built-in catalog only.
    std::string catalog_url;
    // This build's version: a release version is checked against the release manifest
    // (product/update/update_check.h) and a newer release offered on the page.
    std::string version;
    // The command that installs the newest release (ninferno-update beside ninferno-ui; on
    // Windows NInferno-Setup.exe --update); "--yes" is appended. Empty: the page only says that
    // a release is out.
    std::vector<std::string> updater;
};

// The launch command for a model: what /api/launch runs. Exposed for the tests.
struct LaunchRequest {
    std::string model; // hub id, hub id:QUANT, or a local path
    std::string quant; // overrides a :QUANT suffix
    int gpu          = 0;
    int port         = 0;
    long max_context = 0;  // 0: automatic
    long max_context_cap = 0;  // with an automatic context: its ceiling (--max-context-cap)
    int max_concurrency = 0;  // requests at once; 0: ninferno-serve's default
    std::string spec;      // "" or auto | none | mtp | dflash | dflash2
    // A drafter the registry does not pin for the model (ninferno-serve --drafter
    // REPO[@REV][:FILE]): a hub id only; "" none. /api/drafter-check checks it first.
    std::string drafter;
    std::string precision; // "" or exact | balanced | compact (exact: --activations exact, BF16 KV)
    std::string activations; // "" (the choice's) or exact | fast | int8 (--activations)
    std::string kv_dtype;  // "" or bf16 | int8 | fp8 | nvfp4 | k8v4 (serve's --kv-dtype)
    std::string hub;       // "" (Hugging Face) or modelscope: where a hub id is fetched
    // Name the tune beside the artifact (<artifact>.spec_profile.json, /api/tune's) for this start
    // (--spec-profile). Never by itself: a measurement of this machine runs only when asked for,
    // and asked for, one that would not serve on the request's GPU refuses the start.
    bool spec_profile = false;
    // The page's starts: name that tune when it is there and serves on the request's GPU, else
    // start without it and say why in the log (a calibration the user asked for is used by the
    // next start; one that does not serve here never refuses it). spec_profile wins.
    bool use_tune     = false;
    bool prepare_only = false;
    // A prepare of a hub model whose branch moved after its conversion: download the new commit,
    // convert it and remove the old conversion (ninferno-serve --refetch).
    bool refetch = false;
    // The conversion recipe (ninferno-serve --recipe; "": the official one): a refetch keeps the
    // replaced artifact's.
    std::string recipe;
    // With refetch: the replaced conversion stays for the caller to remove once nothing serves it
    // (ninferno-serve --keep-replaced): ninferno-ui's update of a running model.
    bool keep_replaced = false;
    // The conversion takes the model's Vision encoder (ninferno-serve --vision): a refetch keeps
    // the replaced artifact's.
    bool vision = false;
};

// A refused launch again as it was (its context, streams, KV, speculation, a prepare's refetch and
// recipe), with ninferno-serve --round-tiny-scales added: the converter keeps a matrix whose only
// inexact scales lie below binary16's normal range, with them rounded. A serve listens on `port`.
[[nodiscard]] LaunchSpec with_tiny_scales_rounded(LaunchSpec spec, int port);

// Throws std::invalid_argument on a value outside the allowed set, and when spec_profile is set but
// the model is not started by its .ninferno path or the tune beside it does not serve on `gpu`
// (tune_refusal_on). `gpu`: what NVML says of the GPU the request runs on (nullptr: unknown);
// its UUID binds the process to that board (CUDA_VISIBLE_DEVICES=<uuid>), else GPU `request.gpu`
// in PCI bus order.
[[nodiscard]] LaunchSpec make_launch(const UiOptions& options, const LaunchRequest& request,
                                     const GpuStat* gpu = nullptr);

// Whether NVML says enough of `gpu` to name the class a tune is keyed by (its compute capability
// and SM count; a MIG slice or a GPU unknown here does not). A page start (use_tune) on a GPU
// whose class is not known here leaves the tune out: the server would refuse one of another class.
[[nodiscard]] bool gpu_class_known(const GpuStat* gpu);

// Why the tune at `tune` (of the artifact `artifact_id`) would not serve on `gpu`; empty: nothing
// here refuses it. The GPU class the server keys a tune by ("gb202:170sm", spec::gpu_identity) from
// the PCI id, the compute capability and the SM count. On an unknown GPU, or one without an SM
// count (boards of one chip differ in it; a MIG slice reports none), only the tune itself is
// checked: ninferno-serve names its GPU's class from CUDA and refuses to start with a named tune
// of another.
[[nodiscard]] std::string tune_refusal_on(const std::filesystem::path& tune,
                                          const std::string& artifact_id, const GpuStat* gpu);

// The GPU a launch on `gpu` runs on (CUDA_VISIBLE_DEVICES in PCI order: NVML's index); none named
// (gpu < 0): the only GPU there is, else none (nullptr: unknown).
[[nodiscard]] const GpuStat* launch_gpu(const std::vector<GpuStat>& stats, int gpu);

// Speculation calibration of a converted model on one GPU (spec-tune --quick): the Qwen/dense
// engines through `ninferno spec-tune`, Gemma 4 through `ninferno-gemma4 ... spec-tune`.
struct TuneRequest {
    std::string artifact;
    std::string engine; // convert::describe_artifact's: gemma4 | qwen3_5 | ""
    int gpu = 0;
};

// Throws std::invalid_argument when `artifact` is not an existing .ninferno file. `gpu` binds the
// process to its board as make_launch does.
[[nodiscard]] LaunchSpec make_tune(const UiOptions& options, const TuneRequest& request,
                                   const GpuStat* gpu = nullptr);

// "org/name:Q4_K_M" -> ("org/name", "Q4_K_M"); a path or a name without a tag is returned whole.
[[nodiscard]] std::pair<std::string, std::string> split_model_tag(const std::string& model);

// What an artifact's header says of it (cached per path and modification time).
struct ArtifactFacts {
    bool readable = false;
    bool drafter  = false; // an MTP sidecar, a DFlash block, an assistant: attached, not run alone
    bool vision   = false; // a vision component: takes images
    bool mtp      = false; // carries its MTP layers
    std::string architecture;
};

[[nodiscard]] ArtifactFacts read_artifact_facts(const std::filesystem::path& artifact);

// A converted file's name parts: "Qwen3.6-35B-A3B-UD-Q4_K_M.qwen3_5_gguf.ninferno" ->
// stem "Qwen3.6-35B-A3B-UD-Q4_K_M", recipe "qwen3_5_gguf"; quant "UD-Q4_K_M" (the GGUF label,
// else NVFP4/MXFP4/FP8/Q8/BF16 named in it); params "35B-A3B" from `name`.
struct ArtifactName {
    std::string stem, recipe, quant;
};

[[nodiscard]] ArtifactName artifact_name(const std::string& file_name);
[[nodiscard]] std::string params_label(const std::string& name);
// "Qwen3_5ForCausalLM" -> "qwen3_5"; "Gemma4ForConditionalGeneration" -> "gemma4".
[[nodiscard]] std::string short_architecture(const std::string& architecture);

// The options a conversion with options of its own was made with ("--vocab q8, --name x"), from
// <artifact>.options; "" for the default conversion (and for a drafter's record).
[[nodiscard]] std::string conversion_options(const std::filesystem::path& artifact);

// Whether `artifact` is a default conversion: not one made with options of its own, which the
// converter keeps in <commit>/options-<hash>/. A plain launch of a repository serves only
// default conversions; the others are chosen by their path.
[[nodiscard]] bool is_default_conversion(const std::filesystem::path& artifact);

// Whether a plain launch of a hub repository may serve its default conversion `artifact` (in
// <repo>/<conversion tree>/<commit>/) by its path: one served at its revision
// (convert::cache_serves), or one whose download is gone (kept as it is). Otherwise the launch
// goes through the repository, whose start converts it again (into the epoch's tree where
// convert::kCacheEpoch says so) instead of serving an artifact older rules would convert again.
[[nodiscard]] bool launchable_conversion(const std::filesystem::path& artifact);

// Whether `path` may be deleted through the UI: a .ninferno file under the hub cache's
// models--*/ninferno/ or under one of `model_dirs`.
[[nodiscard]] bool deletable_artifact(const std::filesystem::path& path,
                                      const std::filesystem::path& hub_root,
                                      const std::vector<std::filesystem::path>& model_dirs);

// The card as a ninferno-serve document planned its `now` (#1147): NVML's free memory (the bytes
// passed as --plan-free-now) and the class of its hold (GpuStat::hold_class: what refusal_now
// reads, not the holder's pid). A kept `now` answers while both hold: the page asks again when
// either moves (page.html NOW_STEP, nowHoldOf, the same class).
struct NowPoint {
    std::uint64_t free = 0;
    std::string hold;
};

// A ninferno-serve plan run's answer as the asks that joined it read it: its document and the point
// its `now` was planned at (none: NVML said nothing, or the run kept no `now`).
struct ServeRun {
    nlohmann::json doc;
    std::optional<NowPoint> free_at;
};

class App {
public:
    App(UiOptions options, std::unique_ptr<GpuSource> gpus);
    ~App();

    // Binds and serves until stop(); false when the address cannot be bound.
    bool run();
    void stop();
    // stop() for SIGINT / SIGTERM: what has not ended kSignalGrace later (a handler in a hub read
    // without a deadline, a plan under way, #1377) is cut short: the started servers are stopped
    // and the process exits. A restart's stop() waits as long as it takes.
    void stop_from_signal();
    // The routes, for tests that drive the server on an ephemeral port.
    void install(httplib::Server& server);

    // Hub listing cache: fills sizes for the catalog's sources in the background.
    void prefetch_listings();
    [[nodiscard]] SizeTable sizes() const;
    // Reads the catalog's feed now (UiOptions::catalog_url); true when it was read and is in use.
    bool refresh_catalog();
    // The catalog in use: the feed's, its cached copy, or the built-in one.
    [[nodiscard]] std::shared_ptr<const Catalog> catalog() const;
    // Set by a restart request (/api/update {action: restart}): run() returned so that the
    // installed version starts in place of this one.
    [[nodiscard]] bool restart_requested() const { return restart_requested_; }

private:
    // The release on offer and the update under way, for /api/state.
    nlohmann::json update_json();
    // Starts the updater (once at a time); its process id.
    std::uint64_t install_update();
    void restart();
    nlohmann::json state_json();
    nlohmann::json catalog_json(int gpu, const product::LaunchAsk& launch = {});
    // The catalog for GPU `gpu` at the page's first ask (auto context, one request): the one
    // planned in this session, else the copy kept on disk from an earlier one (same GPU and
    // first_catalog_stamp's key: engine version, catalog, token or none; "from_disk": its time)
    // while the prefetch plans it again, else planned now.
    nlohmann::json first_catalog_json(int gpu);

    // What a first catalog is planned under: forget_first_catalogs' generation, and the disk
    // copy's key (the engine version, the catalog's digest, whether a hub token is set).
    struct FirstCatalogStamp {
        std::uint64_t generation = 0;
        std::string key;
    };

    [[nodiscard]] FirstCatalogStamp first_catalog_stamp() const;
    // Keeps `doc`, planned under `stamp`, in memory and on disk; dropped when the catalogs were
    // forgotten since (another catalog or token).
    void keep_first_catalog(int gpu, const nlohmann::json& doc, const FirstCatalogStamp& stamp);
    // Drops the first catalogs, in memory and on disk (another catalog or token), and has the
    // catalog thread plan them again.
    void forget_first_catalogs();
    void replan_first_catalogs();
    [[nodiscard]] std::filesystem::path first_catalog_path(int gpu) const;
    nlohmann::json quants_json(const std::string& repo, int gpu,
                               const std::string& hub           = "huggingface",
                               const product::LaunchAsk& launch = {});
    // The plan of a model converted here (My models), as its start plans it: ninferno-serve
    // <artifact> --plan --no-load --plan-idle --json on that GPU, whose workspace is the start's
    // own planner's (the Ops' queries this binary does not link, #843); product::plan_artifact
    // here only when no such binary is beside the UI, marked so ("planner").
    nlohmann::json artifact_plan_json(const std::filesystem::path& artifact, int gpu,
                                      const product::LaunchAsk& launch);
    // ninferno-serve's plan of `model` (an artifact's path, or a hub repository as repo@commit, at
    // `quant` when one is named) on GPU `gpu`; nullopt only when there is no binary or it cannot be
    // started. A serve that ran without a "ninferno-dry-plan/1" document (a refusal, a hang past
    // 45 s, garbled output) throws std::runtime_error with its last line: its refusal is the
    // start's, never answered by the formula.
    // `given`, when given: the point the document's `now` was planned at, the free memory (NVML
    // bytes) passed as --plan-free-now and the card's refusal then (nullopt when none was passed).
    std::optional<nlohmann::json> serve_plan_json(const std::string& model,
                                                  const std::string& quant, int gpu,
                                                  const product::LaunchAsk& launch,
                                                  std::optional<NowPoint>* given = nullptr);
    // The plan without the weights of a repository's quantization (all of them when `quant` is
    // empty, with the largest that fits) on GPU `gpu` for what a launch asks: the
    // "ninferno-dry-plan/1" document (product/plan/plan_quants.h), as ninferno-serve <repo> --plan
    // --no-load --json would print it for an idle card of that GPU. With a ninferno-serve beside
    // the UI and the hub online, a GGUF repository's idle plan is serve's own document (#766, one
    // run a plan key, kept): the repository at the commit the listing here was read at, so its
    // workspace (runtime::set_plan_workspace_query) and an MoE step's routes
    // (set_plan_moe_route_query) are the start's; `now` is replayed here. Otherwise (offline,
    // another hub, no serve, serve failing, a native or mixed repository) the plan here answers
    // without those queries (this program does not link the Ops; DECISIONS 79: the step keeps the
    // measured pair's share, and its estimate is Transferred past one row with speed_why "MoE
    // route not queried") and says why ("planner"). Throws when the repository's shape cannot be
    // read.
    nlohmann::json plan_json(const std::string& repo, const std::string& hub, int gpu,
                             const std::string& quant, const product::LaunchAsk& launch);
    // Why the idle plan of a hub row is not serve's (#766): "" where serve plans it as the plan
    // here would (online, Hugging Face, a GPU, a GGUF repository's table or one of its GGUF rows).
    std::string serve_hub_plan_refusal(const std::string& repo, const std::string& hub, int gpu,
                                       const std::string& quant);
    // NVML's word that GPU `gpu` takes no new process (GpuStat::refusal_now, #891), a holder that
    // is one of this UI's children named as such; empty when it takes one or NVML does not say.
    [[nodiscard]] std::string refusal_now_of(const std::vector<GpuStat>& stats, int gpu) const;
    // read_tables: the chosen GGUF row's own tensor table is read when not known (a user's plan);
    // the catalog's plans (no network) price the tables known. `now_out`: the "now" context of
    // this plan (also when it is not cached).
    struct PlanNowContext;
    nlohmann::json plan_json_idle(const std::string& repo, const std::string& hub, int gpu,
                                  const std::string& quant, const product::LaunchAsk& launch,
                                  bool read_tables = false,
                                  std::shared_ptr<const PlanNowContext>* now_out = nullptr);
    [[nodiscard]] std::string plan_key(const std::string& repo, const std::string& hub, int gpu,
                                       const std::string& quant,
                                       const product::LaunchAsk& launch) const;
    // The facts of a repository's model (kv_json reads them from the same header); nullopt
    // offline or unreadable.
    std::optional<product::PlanSourceFacts>
    plan_facts(const std::string& repo, const nlohmann::json& listing, const std::string& hub);
    // The architecture the repository's main weights name, read from them (the head of its
    // smallest GGUF model, else config.json), with how far the engine runs it.
    nlohmann::json arch_json(const std::string& repo, const std::string& hub);
    nlohmann::json listing_of(const std::string& repo, const std::string& hub);
    // /api/drafter-check: a drafter named for a hub model (convert::check_named_drafter: its
    // config and tokenizer against the model's facts, never its weights): kind, where it runs,
    // whether it fits and the plain reason when not.
    nlohmann::json drafter_check_json(const std::string& repo, const std::string& hub,
                                      const std::string& drafter);
    nlohmann::json local_json();
    // The converted hub models whose branch the hub now names at another commit (their download
    // removed or not): what each start of them would warn about (ninferno-serve keeps the
    // converted weights unless asked). One listing request per repository and branch, at most
    // hourly; none with --offline. With the updates the user asked for and how far each is.
    nlohmann::json moved_json();
    // The user's answer for one such conversion: "accept" keeps it as valid now and later
    // (convert::accept_converted), "refetch" starts its update (ModelUpdate). Nothing else
    // starts one: the GUI only offers it.
    nlohmann::json answer_moved(const std::string& repo, const std::string& ref,
                                const std::string& commit, const std::string& action);
    // One update of a moved hub model (repo@ref), asked for once, advanced by watch_health:
    // a prepare per converted quantization downloads the new commit and converts it beside the
    // old conversion (--keep-replaced); then each model serving an old conversion is restarted
    // once on the new one, when it has no request in flight; then the old conversions go. Nothing
    // is retried: a failed download keeps the old conversion; a model whose new conversion does
    // not come up starts once more on the old one, and the update ends there (failed).
    struct ModelUpdate {
        struct Part {
            std::filesystem::path old_artifact, new_artifact;
            std::uint64_t prepare = 0;
        };
        struct Switch {
            std::uint64_t old_serve = 0;
            LaunchSpec back, next; // the start on the old conversion, and on the new one
            std::uint64_t serve = 0; // the restart (0: not yet)
            bool stopping = false, reverted = false, done = false;
        };
        std::string repo, ref, old_commit, hub_commit;
        std::vector<Part> parts;
        std::vector<Switch> switches;
        std::string state; // downloading | switching | done | failed
        std::string error;
    };
    void advance_updates();
    nlohmann::json search_json(const std::string& query, const std::string& sort = "downloads",
                               const std::string& hub = "huggingface");
    nlohmann::json kv_json(const std::string& repo, const nlohmann::json& listing,
                           const std::string& hub = "huggingface");
    // Whether GGUF quantization `quant` of `repo` at `commit` carries MTP layers
    // (convert::gguf_carries_mtp), read once; nullopt when it cannot be read.
    std::optional<bool> gguf_mtp(const std::string& repo, const std::string& hub,
                                 const std::string& commit, const std::string& quant);
    // A GGUF quantization's own tensor table (its header read by HTTP ranges; nullopt: not read,
    // a split part, metadata past 128 MiB), kept by hub key, commit and quantization. A read that
    // failed (the network) is not kept and sets `failed`; one kept sets `stored`.
    struct TableRead {
        bool failed = false;
        bool stored = false;
    };
    std::optional<product::GgufTensorTable> gguf_table(const std::string& repo,
                                                       const std::string& hub,
                                                       const std::string& commit,
                                                       const std::string& quant,
                                                       TableRead* read = nullptr);
    // The same for each of `quants` not read yet, read together.
    void gguf_mtps(const std::string& repo, const std::string& hub, const std::string& commit,
                   const std::vector<std::string>& quants);
    // Bytes freed; throws std::invalid_argument for what may not be deleted.
    std::uint64_t delete_artifact(const std::filesystem::path& artifact);
    std::uint64_t delete_original(const std::string& repo);
    [[nodiscard]] std::filesystem::path hub_root() const;
    [[nodiscard]] ArtifactFacts facts(const std::filesystem::path& artifact);
    // A converted model of `repo` (and `quant`, when named) already here, or empty.
    [[nodiscard]] std::filesystem::path local_artifact(const std::string& repo,
                                                       const std::string& quant);
    void remove_converted_originals();
    void watch_health();
    void install_chat(httplib::Server& server);

    UiOptions options_;
    std::unique_ptr<GpuSource> gpus_;
    ProcessPool processes_;
    // ninferno-serve --plan runs (artifact_plan_json): not the page's processes, every line of
    // the JSON document kept.
    ProcessPool planner_{std::size_t{1} << 20};
    std::unique_ptr<httplib::Server> server_;
    mutable std::mutex sizes_mutex_;
    // Which Hugging Face token the caches below hold answers for (under sizes_mutex_): a new one
    // counts up, and a request started before it keeps nothing.
    std::uint64_t hub_generation_ = 0;
    [[nodiscard]] std::uint64_t hub_generation() const {
        std::lock_guard lock(sizes_mutex_);
        return hub_generation_;
    }
    SizeTable sizes_;
    std::map<std::string, nlohmann::json> listings_; // repo -> quant list
    // Artifact path -> (modification time, what its header says).
    std::mutex kinds_mutex_;
    std::map<std::string, std::pair<std::filesystem::file_time_type, ArtifactFacts>> kinds_;
    std::map<std::string, nlohmann::json> kv_; // repo -> kv_summary
    // Whether a GGUF quantization's file carries MTP layers (gguf_mtp), by hub key, commit and
    // quantization.
    std::map<std::string, std::optional<bool>> mtp_;
    // gguf_table's reads (nullopt: read, no whole table; a read that failed is tried again), and
    // their generation: one step per table kept (a plan begun before it is not cached).
    std::map<std::string, std::optional<product::GgufTensorTable>> gguf_tables_;
    std::map<std::string, std::uint64_t> tables_generation_; // by hub key
    // A table read that failed (the network): not tried again for a minute.
    std::map<std::string, std::chrono::steady_clock::time_point> gguf_failed_;
    // The bytes a quantization's header read needed (its metadata and tensor table), by hub key:
    // the repository's next quantizations are read at that size first (their metadata is the
    // same tokenizer and tensor names), not 8 MiB then 32 MiB (Qwen4's is 10.5 MiB).
    std::map<std::string, std::uint64_t> gguf_head_bytes_;
    // hub_key -> the plan facts kv_json read with it (product/plan/plan_facts.h)
    std::map<std::string, product::PlanSourceFacts> plan_facts_;
    // plan_json's documents by their inputs (the listing and the GPU's facts do not change;
    // bounded: plan_json clears it beyond kMaxKeptPlans)
    std::map<std::string, nlohmann::json> plans_;
    // The point a kept ninferno-serve document planned its `now` at, by plan_json's key (#1147):
    // its `now` answers while the free memory stays within kNowStepBytes and the refusal is the
    // same.
    std::map<std::string, NowPoint> serve_free_at_;

    // A re-plan of a kept serve document (a move past kNowStepBytes) that failed, by key: when, and
    // the card state serve was given (this ask's, where none was captured: NVML reported nothing
    // as the child started). The kept document answers without another serve run for
    // kFailureKeptSeconds while the card stays there (#1156 review); a move from it plans again.
    struct ReplanFailure {
        std::int64_t at = 0;
        std::optional<NowPoint> point;
    };

    std::map<std::string, ReplanFailure> serve_replan_failed_at_;
    // What plan_json's "now" (product::plan_now) re-plans per request at the GPU's free memory: the
    // shown quantization's facts, inputs (their subjects kept alive here), choice and pins.
    std::map<std::string, std::shared_ptr<const PlanNowContext>> plan_now_;
    // plan_json's ninferno-serve runs in flight by key: an ask that finds its key running shares
    // that run's document, never starts a second child (#766).
    std::map<std::string, std::shared_future<ServeRun>> serve_plans_running_;
    // One plan_json serve child a card (under sizes_mutex_ to find or make; held while it runs).
    std::map<int, std::unique_ptr<std::mutex>> serve_card_mutexes_;
    std::mutex serve_unlisted_card_mutex_; // an index the GPU source does not list
    // hub_key -> the config.json kv_json read (a checkpoint's converted size reads it)
    std::map<std::string, nlohmann::json> configs_;
    // hub_key -> when a header or config read last failed (tried again after a minute)
    std::map<std::string, std::chrono::steady_clock::time_point> kv_failed_;
    std::map<std::string, nlohmann::json> archs_;    // arch_json, by hub_key
    std::map<std::string, std::pair<std::int64_t, nlohmann::json>> searches_; // q -> (time, hits)
    std::set<std::uint64_t> originals_done_; // processes already handled
    std::mutex moved_mutex_;
    // repo@ref -> (when asked, the commit the hub names; "" when it could not be asked)
    std::map<std::string, std::pair<std::int64_t, std::string>> hub_commits_;
    std::map<std::string, ModelUpdate> updates_; // repo@ref -> its update (moved_mutex_)
    // first_catalog_json's documents planned in this session, by GPU index (catalog_mutex_).
    std::map<int, nlohmann::json> first_catalogs_;
    std::uint64_t first_catalog_generation_ = 0;    // forget_first_catalogs' count (catalog_mutex_)
    std::atomic<bool> first_catalog_replan_{false}; // forgotten: the catalog thread plans again
    mutable std::mutex catalog_mutex_;
    std::shared_ptr<const Catalog> catalog_;
    std::string catalog_source_; // "built in", or the feed and when it was read
    std::string catalog_digest_; // "built in", or the SHA-256 of the feed's text (catalog_mutex_)
    std::atomic<bool> stopping_{false};
    std::atomic<bool> catalog_wake_{false}; // a new token: the catalog thread reads the feed again
    std::atomic<bool> restart_requested_{false};
    std::mutex update_mutex_;
    std::optional<update::Release> release_; // the manifest's answer, once read
    std::uint64_t update_job_ = 0;            // the updater's process (0: none started)
    std::thread health_thread_, prefetch_thread_, catalog_thread_, update_thread_;
    // stop_from_signal's deadline (run() starts it; ~App ends it, last).
    std::atomic<bool> signalled_{false};
    std::atomic<bool> finished_{false};
    std::thread watchdog_thread_;
    // The stops of old servers an update restarts (advance_updates, on the health thread).
    std::vector<std::thread> update_stoppers_;
};

} // namespace ninferno::ui
