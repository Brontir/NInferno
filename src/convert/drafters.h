#pragma once

// Attaching speculative drafters to a converted model. The drafter comes with the model:
//
//   1. builtin      MTP layers inside the checkpoint (config keys, mtp.* tensors): kept as the
//                   artifact's "mtp" component;
//   2. bundle       the checkpoint declares its drafters and speculation profiles itself, in
//                   ninferno_speculation.json (a registry "model" object without "match");
//   3. registry     otherwise the official registry (spec/registry.h) names them for the model's
//                   repository id, or for a base model the checkpoint's own model card declares;
//   4. none         no drafter: the engines fall back to model-free prompt lookup.
//
// Nothing is searched for and nothing is ranked on the user's machine: the plan is a pure
// function of the checkpoint and the registry. Each declared drafter is still checked against
// the target before it is used (architecture and kind, whether the target's engine runs it,
// vocabulary fingerprint or size, hidden size, target-layer taps, window, block size): a registry
// or bundle error must fail loudly, not run silently with near-zero acceptance.
//
// attach_drafters() fetches and converts each separately packaged drafter (Gemma 4 assistant,
// DFlash) into the hub cache's ninferno/<commit>/ directory, records companions (Qwen DFlash /
// DFlash2) as embedded when the target carries their component, and writes
// <target>.speculation.json (spec/manifest.h) with the drafters and the published profiles.

#include "artifact/schema.h"
#include "convert/convert.h"
#include "convert/fetch.h"
#include "core/hub_revision.h"
#include "ninferno/types.h"
#include "spec/fingerprint.h"
#include "spec/registry.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::convert {

struct DrafterTarget {
    std::string repo;                 // hub id ("" for a local model without one)
    std::vector<std::string> lineage; // base models the checkpoint's model card declares
    std::string engine;               // gemma4 | qwen3_5 | "" (no engine family)
    std::string architecture;
    spec::Geometry geometry;
    // The passes of a layer a token makes (num_target_layers of a drafter of a looped model,
    // Inkling 2's, counts them), and the places such a drafter may tap: each pass's input and the
    // final norm's output. 0: the layers.
    std::uint64_t layer_visits   = 0;
    std::uint64_t sliding_window = 0;
    std::string fingerprint;             // vocabulary fingerprint ("" when no tokenizer.json)
    // The ids whose token the model's publisher took back (spec::VocabFingerprint::pruned): a
    // drafter is compared as if they were taken back in it too, and the registry's fingerprints,
    // which may be older, do not tell this model from another.
    std::vector<std::uint64_t> pruned_tokens;
    bool builtin_mtp = false;            // the checkpoint carries MTP layers
    std::vector<std::string> components; // an artifact's components (text, mtp, dflash, ...)
    std::optional<nlohmann::json> declaration; // ninferno_speculation.json of the bundle
    std::filesystem::path checkpoint;   // local checkpoint directory, if any
    std::filesystem::path artifact;     // local artifact, if any
    // An artifact converted from a GGUF model, and the GGUF mapping's version it records
    // (provenance.gguf_mapper; "" when the mapping predates the versions).
    bool gguf_source = false;
    std::string gguf_mapper;
};

struct PlannedDrafter {
    spec::DrafterDecl decl;
    bool supported  = false; // the target's engine runs this kind
    bool compatible = false; // every static check passed
    std::vector<std::string> checks; // "ok ..." / "FAIL ..." / "note ..."
    std::string reason;              // why it is not usable ("" when usable)
    std::string status;   // embedded, converted, cached, attached, incompatible, failed: ...
    bool fetch_failed =
        false;            // status is "failed" and the fetch was what failed (not a conversion)
    bool fetch_transport = false; // that fetch failed for want of the hub (a HubTransportError)
    // Where its conversion was writing when it failed ("" when it failed before converting): the
    // warning names the file and how to clear it.
    std::string conversion_output;
    // The drafter planned could not be had, and the one an earlier start attached serves in its
    // place: decl, status and artifact are that one's, `waiting` is the declaration planned and
    // waiting_status what became of it ("failed: ...", "incompatible: ...", kSkippedDownload).
    std::optional<spec::DrafterDecl> waiting;
    std::string waiting_status;
    std::string artifact; // the converted drafter
    std::string artifact_id;
    std::string commit;
    // The registry entry's geometry (zero when it records none): a drafter published for it
    // that records no num_target_layers (a GGUF drafter) is checked against its layer count.
    spec::Geometry entry_geometry;
    // The target's engine runs this kind, but not for this model: the dense family drafts for the
    // models it was validated on (a registry entry for the dense engine whose geometry the
    // target has). A drafter given by the user (--drafter-artifact) runs anyway.
    bool unvalidated = false;
    // Its num_target_layers may be unrecorded, its taps alone checked against the target's
    // layers: a drafter the user gave (--drafter-artifact) or a bundle declares, which no
    // registry entry's geometry vouches for (a converted GGUF drafter records none).
    bool taps_only = false;
    // DrafterPlan::stale_target, carried by each drafter for check_drafter.
    std::string stale_target;
    // Named by the user (--drafter REPO[@REV] or a local checkpoint: NamedDrafter), not by the
    // registry or a bundle: no lab pair measured it with this target (its acceptance is its
    // kind's group prior until a calibration measures it).
    bool named = false;
    // A start fails without it: the drafter the user named (--drafter), or the registry's own it
    // turned out to be. Every other drafter keeps the start's mode (Drafters).
    bool required = false;
    // A named drafter that is a declared one (registry_equivalent): that drafter's name. The plan
    // then keeps the declared drafter (its pin, its measurements) in place of a new one.
    std::string same_as;
};

struct DrafterPlan {
    DrafterTarget target;
    std::string source;     // bundle | registry | builtin | none
    std::string entry;      // registry model id
    std::string matched_by; // declaration | repo | lineage | similar | "" (Registry::nearest)
    // The registry model's repository the target is a fine-tune of: a target the entry does not
    // list, matched through a base model it declares (a GGUF that names the entry's model itself is
    // a quantization of it, not a fine-tune) or by its shape and vocabulary. Its drafters were
    // measured on that model, not on this one: their acceptance here is not measured. "" for the
    // model itself, a quantization of it, or no entry.
    std::string base_model;
    // The drafter the user named that the plan took (NamedDrafter::source; "" none).
    std::string named_drafter;
    std::vector<PlannedDrafter> drafters;
    nlohmann::json profiles = nlohmann::json::array();
    std::vector<std::string> notes;
    // Why no drafter runs for this target whatever it is (not even one the user gives, nor its
    // built-in MTP layers): the target was converted wrong and must be converted again. A
    // Nemotron-H GGUF converted before nemotron_h_moe/2 (which records no gguf_mapper) at a depth
    // no nemotron_h model of the registry has counted the GGUF's MTP block as a trunk layer; a
    // target of a listed repository with another layer count than the entry's model is such a
    // target, or not that model. "" otherwise.
    std::string stale_target;

    [[nodiscard]] nlohmann::json to_json() const;
};

// Whether a checkpoint's tensor is one of its own MTP layers' (mtp.*).
[[nodiscard]] bool mtp_tensor(const std::string& name);
// Whether a safetensors index (model.safetensors.index.json) lists MTP layers (mtp.*): the
// weights, not config.json's declaration, say whether a checkpoint has them (a fine-tune saved
// without them keeps mtp_num_hidden_layers).
[[nodiscard]] bool index_lists_mtp(const nlohmann::json& index);

// Whether a sharded checkpoint has built-in MTP layers: the mtp.* tensors its index lists, or the
// NextN layers its config.json declares (numbered past the decoder's, they keep their
// declaration).
[[nodiscard]] bool sharded_checkpoint_mtp(const nlohmann::json& config,
                                          const nlohmann::json& index);

// Whether the checkpoint directory `dir` (its config.json `config`) has built-in MTP layers: what
// its weights hold where their listing is there (a model_mtp.safetensors part, the index, or the
// one weight file's header), else the declaration; NextN layers keep their declaration.
[[nodiscard]] bool checkpoint_mtp(const std::filesystem::path& dir, const nlohmann::json& config);

// The target as the converter sees it: a checkpoint directory (its README's base_model lineage
// and its ninferno_speculation.json are read from disk) or a .ninferno artifact.
[[nodiscard]] DrafterTarget describe_checkpoint(const std::filesystem::path& dir, std::string repo);
[[nodiscard]] DrafterTarget describe_artifact(const std::filesystem::path& artifact,
                                              std::string repo);
// An artifact converted from a GGUF model (which carries no checkpoint to plan from): the
// artifact, with the base model the GGUF names (general.base_model) as its lineage.
[[nodiscard]] DrafterTarget describe_gguf_artifact(const std::filesystem::path& artifact,
                                                   std::string repo,
                                                   const std::filesystem::path& gguf);

// The deterministic plan: builtin MTP, then the bundle's declaration, else the registry entry
// for the repository or a declared base model.
[[nodiscard]] DrafterPlan plan_drafters(DrafterTarget target,
                                        const spec::Registry& registry = spec::Registry::builtin());

// Checks one drafter checkpoint config (and its tokenizer fingerprint, if any) against the target.
void check_drafter(const DrafterTarget& target, const nlohmann::json& config,
                   const std::string& drafter_fingerprint, PlannedDrafter& drafter,
                   const spec::Registry& registry = spec::Registry::builtin());

// A drafter the user names that is not the registry's (ninferno-serve / ninferno-convert
// --drafter): a hub repository "org/name[@revision][:FILE]" (FILE: a GGUF drafter's file selector,
// for a repository that publishes it only as a GGUF beside other files, as --quant takes it) or a
// local checkpoint directory (config.json beside safetensors weights) or GGUF file. A converted
// drafter (DRAFTER.ninferno) is not one: --drafter keeps running that file under an explicit
// --spec.
struct NamedDrafter {
    std::string given;    // as the user wrote it
    std::string repo;     // hub id ("" for a local one)
    std::string revision; // "" = the hub's default
    std::string gguf;     // GGUF file selector ("" = config.json)
    std::filesystem::path local;
    // The registry drafter it is (registry_equivalent: the same repository, or byte-identical
    // weights), once a caller found it: the conversion is then the default one (no content option),
    // its drafter the registry's. "" unknown or another drafter.
    std::string registry_drafter;
    // That drafter's repo@revision: an artifact another one was built into (an earlier registry's)
    // is converted again for it. "" with registry_drafter "".
    std::string registry_source;
    // The commit it was checked at before the conversion (ninferno-serve's check before the
    // download, ninferno-convert's listing): it keys the conversion and is the commit fetched when
    // no revision was named. "" unknown.
    std::string commit;

    [[nodiscard]] bool is_local() const noexcept { return !local.empty(); }

    // repo@revision, or the local path: the manifest's "repo" of the drafter.
    [[nodiscard]] std::string source() const;
};

// Why a drafter the user named (--drafter) cannot be had: it does not fit, or it is not what was
// checked before the download. A start fails with it whatever its mode for the model's other
// drafters.
class NamedDrafterError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct AttachOptions {
    FetchOptions fetch;
    std::filesystem::path repository; // source tree (shortlist rankings)
    // Already converted drafters by declared name (maintainers, offline machines): used instead
    // of fetching; checked against the target like any other. A name the model does not declare
    // adds that drafter (its kind from its architecture).
    std::map<std::string, std::filesystem::path> drafter_artifacts;
    // The run's conversion settings, the base of each separate drafter's conversion: its
    // --drafter-quant (else the registry's "quant"), --threads, --max-file-bytes,
    // --round-tiny-scales and --maintainer-quantize.
    ConvertOptions conversion;
    // A drafter the user named (--drafter REPO[@REV]): checked before its weights are fetched and
    // attached in place of the declared drafter of its kind (place_named_drafter); one that does
    // not fit the target throws with the plain reason.
    std::optional<NamedDrafter> named;
    // With `named`: only it (or the registry's own it is) and the built-in MTP layers are planned;
    // the model's other separate drafters are not asked for (the start's mode would not attach
    // them).
    bool named_only = false;
    // False (ninferno-serve --drafter-download off): no drafter is downloaded from its own
    // repository; each one that would be is recorded as kSkippedDownload (a given file, a drafter
    // whose checkpoint is in the cache and the target's own MTP layers still attach).
    bool download = true;
    std::function<void(const std::string&)> log;
};

// What a companion drafter (a component of the target) is converted from: its GGUF file (a hub
// drafter's selected file, or a local GGUF named with --drafter), else its checkpoint folder.
[[nodiscard]] std::filesystem::path companion_source(const PlannedDrafter& d,
                                                     const FetchResult& fetched);

// The status of a drafter not downloaded because downloads were off (AttachOptions::download).
inline constexpr std::string_view kSkippedDownload =
    "skipped: not downloaded (--drafter-download off)";

// Companion drafters (Qwen DFlash/DFlash2) of the plan, fetched and checked so the target's
// conversion can include them: (component, snapshot directory).
std::vector<std::pair<std::string, std::filesystem::path>>
fetch_companions(DrafterPlan& plan, const AttachOptions& options);

// Fetches, checks and converts the separate drafters, records builtin and companion ones, and
// writes <target_artifact>.speculation.json, a drafter that failed (an unreachable hub, an
// offline cache without its file) listed as failed: the others serve meanwhile, and in its own
// place the drafter an earlier start attached under that name (PlannedDrafter::waiting), so that
// an update of the registry never costs a start its speculation. Returns the updated plan.
// Puts the failures of an earlier step (fetch_companions, then a conversion that failed) into a
// plan made again from the converted artifact, by drafter name: attach_drafters keeps a status it
// is given for a component the artifact lacks, so the manifest records the failure and
// drafters_incomplete() has the next run retry it, instead of the artifact merely lacking it.
void carry_failures(DrafterPlan& plan, const std::vector<PlannedDrafter>& failed);

// The hub commit an artifact's component was converted from, by its provenance's "sources" (the
// path of the snapshot read); empty for a component the target's own files hold, or a local source.
[[nodiscard]] HubRevision built_from(const artifact::Json& provenance,
                                     const std::string& component);

DrafterPlan attach_drafters(DrafterPlan plan, const std::filesystem::path& target_artifact,
                            const AttachOptions& options);

// What an artifact's speculation manifest (<artifact>.speculation.json) says about its drafters,
// read once for every decision that follows from it.
struct ManifestState {
    bool exists = false; // the file is there
    bool parsed = false; // and is JSON with a drafters list
    // Planned from this build's drafter registry (an update may name a new drafter), and by a
    // build whose GPUs take each drafter in this one's quantization, or served in it all the same
    // (spec::served_drafter: a cache two GPU generations share); and none of them converted with
    // its full output head for want of a ranking this start finds.
    bool registry_current = false;
    // A drafter attached from a file that is gone, unreadable or written again since (its id is no
    // longer the recorded one); a file the user gave (status "attached") does not count, as no
    // plan restores it.
    bool changed = false;
    // A published drafter listed as failed, also where an earlier one serves in its place: a
    // variant ("<name>.<variant>", its own quantization) is optional and does not count.
    bool failed = false;
    // A companion the artifact lacks ("not in the artifact"): a checkpoint's is converted in again
    // while its download is there, a GGUF's never holds one.
    bool missing_companion = false;
    bool gguf_source       = false; // the target was converted from a GGUF model
    // The plan is the checkpoint's own declaration (ninferno_speculation.json), which cannot be
    // made again without that download.
    bool bundle_planned = false;
    // A drafter recorded as kSkippedDownload: a start that may download plans it again.
    bool download_skipped = false;
    // bundle_planned and a drafter of it failed, or its file changed since attach (the refresh
    // keeps a file that no longer passes the checks out)
    bool bundle_failed = false;
    // A drafter is attached (embedded, converted, cached, or given), or the manifest says an
    // earlier start drafted ("drafting", kept through a failed refresh): a start drafted here.
    bool attached = false;
    std::vector<std::string> lineage; // the target's base models the plan matched by
};

[[nodiscard]] ManifestState read_manifest_state(const std::filesystem::path& artifact);

// The warnings of a start that serves drafters converted with their full output head because their
// ranking was not found, where it does not find it either (one that does attaches them anew:
// ManifestState::registry_current). `repository` as resolve_ranking takes it.
[[nodiscard]] std::vector<std::string>
full_head_warnings(const std::filesystem::path& target_artifact,
                   const std::filesystem::path& repository);

// Whether attaching is still to do: no manifest, an unreadable one, one planned from another
// drafter registry than this build's (an update may name a new drafter), or one listing a published
// drafter as failed (its own quantizations do not count).
[[nodiscard]] bool drafters_incomplete(const ManifestState& state);

// The same for `target_artifact`, read from disk.
[[nodiscard]] bool drafters_incomplete(const std::filesystem::path& target_artifact);

// A kept artifact (its download removed) described for planning again: what the artifact says,
// with what its manifest recorded of the model it cannot be read from any more: the base models of
// the model card (describe_artifact reads none), so that a fine-tune keeps the drafter its lineage
// matched, and that it was converted from a GGUF (a directory of GGUF shards leaves no .gguf path
// in the artifact), as a start with the download present knows it.
[[nodiscard]] DrafterTarget reused_target(DrafterTarget described, const ManifestState& manifest);

// The manifest's drafters the user gave (--drafter-artifact) whose file is gone, unreadable or no
// longer the one recorded (one the refresh did not take): no plan restores them, and a start
// serves without them.
[[nodiscard]] std::vector<std::string>
given_drafters_changed(const std::filesystem::path& target_artifact);

// Whether a manifest entry's drafter file passes the checks an attach runs on it.
using DrafterCheck =
    std::function<bool(const nlohmann::json& entry, const std::filesystem::path& drafter)>;

// The options a separately converted drafter was made with that its file name does not carry
// (#553). drafter_options_key: --round-tiny-scales, --maintainer-quantize and --max-file-bytes;
// "" when all are default: the drafter then lives where earlier versions put it, in <commit>/, else
// in <commit>/options-<key>/. The recipe, quantization and proposal rows are in the name.
// drafter_content_identity: those and the resources copied from the target, by content (a custom
// template), as lines; the conversion records it beside the drafter (<file>.options), and a cached
// drafter whose record differs is converted again. A drafter without a record (converted before)
// is kept.
[[nodiscard]] std::string drafter_options_key(const ConvertOptions& options,
                                              std::string* described = nullptr);
[[nodiscard]] std::string drafter_content_identity(const ConvertOptions& options);

// The manifest's drafters attached from a file here that was written again since (another
// conversion of the same drafter at the same path: its id is no longer the recorded one) take the
// file's new id, as attach_drafters takes a cached one, once the file passes `check` (empty: the
// checks an attach runs, check_drafter against the target and the drafter's declaration). A file
// that does not pass is left as it is, and looked at again by the next start. Nothing is fetched or
// converted and the other entries are kept as they are. Every start reuses an artifact through
// this, whatever it asks of drafters: the choice reads the manifest, and a drafter dropped as
// changed would keep it plain for good. Returns the names refreshed.
std::vector<std::string> refresh_changed_drafters(const std::filesystem::path& target_artifact,
                                                  const DrafterCheck& check = {});

// A shortlist ranking by file name: tools/spec/rankings (and tools/freq_corpus/fixtures/ranking) of
// `repository`, then the rankings installed beside this binary, then the tree it was built from.
[[nodiscard]] std::optional<std::filesystem::path>
resolve_ranking(const std::string& name, const std::filesystem::path& repository);
// Its answer "none", for a warning: "the token ranking NAME is not found (looked in DIR, DIR,
// ...)".
[[nodiscard]] std::string ranking_not_found(const std::string& name,
                                            const std::filesystem::path& repository);
// Tests: the directories looked in after `repository`'s, in place of the installed one and of the
// tree this binary was built from (nullopt: those again).
void ranking_dirs_for_test(std::optional<std::vector<std::filesystem::path>> dirs);

// How a converted drafter's provenance names a registry ranking: "<name> sha256:<hex>", the same
// wherever the file lay.
[[nodiscard]] std::string ranking_label(const std::string& name, const std::filesystem::path& path);

// The bytes a companion drafter (converted into the target's artifact, DrafterDecl::component)
// takes there, from its published BF16 checkpoint's `published_bytes`, as the converter stores it:
// - a declared quantization (`declared_quant`, the registry drafter's "quant": convert.cpp
//   quantize_drafter) replaces every plain projection: q8 Q8_G32_FP16 (8.5 bits per weight), q4
//   Q4_G64_FP16 (4.25), nvfp4 (4.5 with its FP8 scales). `tables` of the bytes, those a draft
//   gathers rows of, stay BF16 (dflash2_codebook_bytes);
// - else a Qwen 3.5 / 3.6 target's DFlash and DFlash2 projections take Q8 in every recipe
//   (qwen3_5.cpp companion_drafter_q8), DFlash2's dynamic-convolution kernel projections and
//   candidate selector keeping BF16 (10.1 % of z-lab/Qwen3.8-27B-DFlash2's bytes: 0.362 of 3.584
//   GiB, its safetensors header);
// - any other: as published.
[[nodiscard]] std::uint64_t companion_drafter_bytes(std::string_view target_model_type,
                                                    std::string_view kind,
                                                    std::string_view declared_quant,
                                                    std::uint64_t published_bytes,
                                                    std::uint64_t tables = 0) noexcept;

// The bytes of the two codebooks [vocabulary, rank] of a DFlash2 checkpoint's candidate selector
// (BF16), from its config.json; 0 for another drafter or a config without their sizes.
[[nodiscard]] std::uint64_t dflash2_codebook_bytes(const nlohmann::json& config);

// The formats quantize_drafter (convert.cpp) may store a plain drafter projection in under a
// declared quantization `mode`: q8 Q8_G32_FP16; q4 Q4_G64_FP16; nvfp4 NVFP4, or Q8_G32_FP16 for a
// unit whose shapes miss its tiles. Empty for another mode. A projection it does not quantize (an
// encoded source, an alias, a DFlash feature projection) keeps its published format.
[[nodiscard]] std::vector<QType> drafter_quant_formats(std::string_view mode);

// nullopt for a converted drafter file (*.ninferno: the explicit --drafter FILE). Throws
// std::invalid_argument for text that is neither an existing path nor a hub id.
[[nodiscard]] std::optional<NamedDrafter> parse_named_drafter(const std::string& text);
// Where a local named drafter's conversion goes: under the hub cache (FetchOptions::cache, else
// default_hub_cache()), ninferno-local-drafters/<name>-<hash of its absolute path and content>:
// never into the user's folder, and another directory once it is rewritten in place.
[[nodiscard]] std::filesystem::path local_drafter_home(const std::filesystem::path& local,
                                                       const FetchOptions& fetch);

// The same for a hub id alone, from its text (no file system is looked at: a page's request never
// learns whether a path exists). Throws std::invalid_argument for anything else.
[[nodiscard]] NamedDrafter parse_hub_drafter(const std::string& text);

// The checkpoint config that llama.cpp converted a GGUF drafter from, by the file's header (`path`:
// its name, for messages). Throws where the header is no drafter's, or the mapping needs bytes of a
// tensor.
[[nodiscard]] nlohmann::json gguf_drafter_config(const GgufFile& header, const std::string& path);

// The drafter kind (mtp, gemma4_assistant, dflash, dflash2, nemotron_h_mtp, ...) of a drafter
// checkpoint's config.json (or a GGUF drafter's metadata mapped to one) by its architecture; ""
// when the architecture is no drafter the registry knows.
[[nodiscard]] std::string
named_drafter_kind(const nlohmann::json& config,
                   const spec::Registry& registry = spec::Registry::builtin());

// Checks a named drafter's config (and its tokenizer fingerprint, "" when it has no tokenizer.json)
// against the target as check_drafter does, then places it: its kind, the name the profiles of
// that kind draft with ("dflash", "dflash2", "assistant", "mtp"), a component of the target where
// its engine runs that kind only inside the artifact (a Qwen 3.5 / Qwen4 DFlash / DFlash2
// companion), else a separate drafter with its kind's recipe (block-mask DFlash: dflash_published).
// `d.reason` is the plain reason it does not fit (named_drafter_refusal), the checks keep the
// detail. No network.
void check_named_drafter_config(const DrafterTarget& target, const nlohmann::json& config,
                                const std::string& fingerprint, PlannedDrafter& d,
                                const spec::Registry& registry = spec::Registry::builtin());

// The plain reason a checked drafter does not fit, from its checks, for a user who named it:
// "its tokenizer differs from the model's: speculation would never accept", "it is not a drafter
// NInferno knows (...)", "the qwen3_5 engine runs no eagle3 drafter", "it was made for a model of
// another width (...)", ... "" for a compatible drafter.
[[nodiscard]] std::string named_drafter_refusal(const PlannedDrafter& d,
                                                const DrafterTarget& target);

// Reads a named drafter's config.json and tokenizer.json (a hub repository's two small files, a
// GGUF drafter's header: never its weights) and checks it (check_named_drafter_config). Throws
// when the files cannot be had (offline without them, no config.json and no GGUF file named).
[[nodiscard]] PlannedDrafter
check_named_drafter(const DrafterTarget& target, const NamedDrafter& named,
                    const FetchOptions& fetch,
                    const spec::Registry& registry = spec::Registry::builtin());

// The identity of a hub drafter's weight files (spec::weights_identity of their LFS digests: the
// safetensors weights, or the GGUF file `gguf` selects), from one listing; "" when it cannot be
// read or a file has no digest.
[[nodiscard]] std::string drafter_weights_identity(const std::string& repo,
                                                   const std::string& revision,
                                                   const std::string& gguf,
                                                   const FetchOptions& fetch);

// The declared drafter of `plan` a checked named drafter is (its name; "" for another drafter):
// one of its kind from the same repository (at the pinned revision when the user named one), or,
// with `fetch`, one whose weight files are byte-identical to it (drafter_weights_identity: the same
// LFS digests, a re-upload under another name). A local drafter is never one.
[[nodiscard]] std::string registry_equivalent(const DrafterPlan& plan, const PlannedDrafter& named,
                                              const FetchOptions* fetch = nullptr);

// The vocabulary fingerprint (spec::vocab_fingerprint) of a hub model before its weights are
// downloaded, as its conversion will carry it: a checkpoint's tokenizer.json; a GGUF model's its
// first base model's (`base_models`: what the conversion takes, AcquireOptions::
// base_tokenizer_files), else the one rebuilt from quantization `quant`'s header. Its value is ""
// unreadable.
[[nodiscard]] spec::VocabFingerprint
hub_vocab_fingerprint(const std::string& spec, const std::string& quant, bool gguf,
                      const std::vector<std::string>& base_models, const FetchOptions& fetch);

// Puts a checked named drafter into the plan: the declared drafter it is (named.same_as, else
// registry_equivalent by repository) is kept as declared, required and noted; otherwise every
// declared drafter of its kind (or of its name) is replaced by it, pinned at the commit it was
// checked at. A drafter that does not fit is not added: a note says why. No network.
void add_named_drafter(DrafterPlan& plan, PlannedDrafter named);

// The base_model entries of a README's YAML front matter (a string or a "- item" list): a
// checkpoint's lineage, as describe_checkpoint reads it.
[[nodiscard]] std::vector<std::string> readme_base_models(const std::filesystem::path& readme);

} // namespace ninferno::convert
