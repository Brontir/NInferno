#pragma once

// A model named by its hub id, made ready to load: fetched into the hub cache, converted with the
// official recipe for its architecture into <cache>/models--org--name/ninferno/<commit>/, with the
// drafters the checkpoint or the official registry declares attached. ninferno-convert --fetch and
// ninferno-serve <org/name> share it.
//
//   preflight  before the weights are downloaded, config.json alone says whether the architecture
//              is supported and which recipe converts it (an unsupported model is refused before
//              gigabytes move), and the free space of the cache is checked against the download;
//              the caller may refuse too (before_download), e.g. weights larger than its device;
//   reuse      with `reuse`, an artifact converted by an earlier run for the same commit and
//              recipe (and its drafter manifest) is loaded as is: nothing is converted twice, and
//              with the hub unreachable the cached snapshot's artifact still serves;
//   locking    one process converts a commit at a time (a lock file beside the artifacts); the
//              next one finds the artifact;
//   kept       with `reuse`, an artifact whose download was removed after it was converted
//              (ninferno-ui removes the original once the model loaded: blobs/ and snapshots/ go,
//              refs/ and ninferno/ stay) is loaded at the commit the cache's ref names. Taken when
//              exactly one complete artifact there matches the quantization asked for (any, a
//              label, or a width: "4bit"). The hub is asked (one listing request) whether the ref
//              still names that commit; where it moved, `moved_ref` decides (a download is many
//              gigabytes, so the converted weights stay unless the user asks otherwise), and a
//              hub that cannot be reached leaves them, said.
//
// Nothing is searched for on the machine: only the hub cache entry of the named repository.

#include "convert/convert.h"
#include "convert/drafters.h"
#include "convert/fetch.h"

#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>

namespace ninferno::convert {

// What a start does with a kept artifact whose ref the hub now names at another commit (the
// branch moved after the model was converted and its download removed).
enum class MovedRef {
    Notice,  // keep the converted weights for this start, after a notice (on_moved_ref)
    Accept,  // keep them now and later: recorded beside them (accept_converted), no more notice
             // until the ref moves again
    Refetch, // download the commit the ref names now, convert it, then remove the old conversion
};

// What a start does with a model's separate drafters. One setting, so "attach them" and "fail
// without them" cannot disagree.
enum class Drafters {
    Default, // a checkpoint's are attached, a GGUF model's are not
    Attach,  // attached because the automatic choice drafts: one that cannot be fetched, converted
             // or attached is a warning, and the model is served without it
    Require, // --with-drafters: every drafter is required, or the start fails
    Off,     // --no-drafters
};

// Whether a start attaches a model's separate drafters: by default a checkpoint's, not a GGUF's.
[[nodiscard]] bool drafters_enabled(Drafters mode, bool gguf);

// What acquire_model does about the drafters of an artifact it reuses.
enum class DrafterActionKind {
    Nothing,              // serve the artifact as it is
    Attach,               // download gone: plan from the artifact and attach; download present (a
                          // GGUF's): attach to it without converting companions in
    CompanionsThenAttach, // a GGUF's: convert the companions in again, then attach the others
    Reconvert,            // a checkpoint's artifact converted without its drafters: convert again
    ReplanFromCheckpoint, // plan again from the download; a companion it adds converts again
    Warn,                 // serve without a drafter that failed (message), after a warning
    Fail,                 // a drafter that failed fails the start (message)
};

struct DrafterAction {
    DrafterActionKind kind = DrafterActionKind::Nothing;
    std::string message; // Warn and Fail: why
};

// The decision for a complete artifact, a pure function of the start's `mode`, whether the model
// is a GGUF (with the download gone: what the manifest records, else what the artifact says),
// whether its download is still there, the manifest, and whether the caller named the components.
// `state` as a start that may download drafters (`drafter_downloads`) reads it: a drafter skipped
// with --drafter-download off counts as failed (a bundle's as a failed bundle drafter); a start
// that may not keeps it as it is.
[[nodiscard]] ManifestState with_download_policy(ManifestState state, bool drafter_downloads);

[[nodiscard]] DrafterAction decide_drafters(Drafters mode, bool gguf, bool download_present,
                                            const ManifestState& manifest, bool components_given);

struct AcquireOptions {
    FetchOptions fetch;
    // The conversion: recipe ("" for the official one), out ("" for
    // <cache>/.../ninferno/<commit>/<stem>.<recipe>.ninferno), components, resources, sources, ...
    // model is filled in here.
    ConvertOptions convert;
    bool components_given = false;    // convert.components was named by the caller
    // A chat template the caller applies itself when it runs the model (ninferno-serve
    // --chat-template). A model that ships a template is converted as it is, to the default
    // conversion: a template baked into the artifact would stay in the cache for every later
    // run without it. Only a model that ships none (a base model) is converted with this one as
    // its chat_template.jinja resource, since a conversion needs one; that is a content option.
    std::filesystem::path chat_template;
    Drafters drafters     = Drafters::Default;
    // False (ninferno-serve --drafter-download off): no separate drafter is downloaded
    // (AttachOptions::download); the target's own MTP layers are kept as without it.
    bool drafter_downloads = true;
    // Under Drafters::Require, what required them: "--with-drafters" (empty means that) or the
    // backend the user selected ("--spec dflash"). The error names it.
    std::string required_by;
    std::string model_id;             // the registry's id of the model (default: the repository)
    std::map<std::string, std::filesystem::path> drafter_artifacts;
    // A drafter the user named (--drafter REPO[@REV]): attached in place of the registry's of its
    // kind (AttachOptions::named). A content option: the conversion and its manifest are kept
    // apart from the default one (a Qwen companion is converted into the target).
    std::optional<NamedDrafter> named_drafter;
    // With named_drafter: only it is attached (AttachOptions::named_only); the model's other
    // separate drafters are left as `drafters` would leave them without it.
    bool named_drafter_only = false;
    std::filesystem::path repository; // source tree for shortlist rankings
    bool base_tokenizer_files = true; // a GGUF without tokenizer files takes its base model's
    bool fetch_only           = false;
    // A checkpoint that publishes a Vision encoder the converter keeps (Qwen3.5 / 3.6 / 3.8) is
    // converted with it, into its own artifact (<stem>.vision.<recipe>.ninferno): ninferno-serve
    // --vision. A GGUF model takes its projector (mmproj-*.gguf, BF16 first) from beside it or
    // from its repository. Other models are converted as without it (the Engine then says why).
    bool vision               = false;
    bool reuse                = false; // load an earlier run's artifact for the same commit
    MovedRef moved_ref        = MovedRef::Notice;
    // MovedRef::Refetch leaves the replaced conversion in place for the caller to remove once the
    // new one serves (ninferno-ui switches a running model over first): --keep-replaced.
    bool keep_replaced        = false;
    // Called with the notice of MovedRef::Notice once it is logged; a console counts down here
    // before the start goes on with the converted weights.
    std::function<void(const std::string& notice)> on_moved_ref;
    // Called before the weights are downloaded, with the recipe chosen from config.json ("" for a
    // GGUF or a URL, whose recipe is known only once fetched); throwing stops the acquisition.
    std::function<void(const FetchPlan&, const std::string& recipe)> before_download;
    std::function<void(const std::string&)> log;
};

struct AcquiredModel {
    FetchResult fetched;
    std::filesystem::path artifact; // empty with fetch_only
    std::string recipe;
    bool reused = false;     // an earlier run's artifact
    std::optional<ConvertResult> conversion;
    std::optional<DrafterPlan> drafters; // the attached drafters (unset: none asked for)
};

// The "kept" case above: the artifact under `cache` (the hub cache root) for `repo` at the commit
// its ref `revision` ("" for main) names, when that commit's snapshot is gone and exactly one
// complete artifact there matches `quant` (and `recipe` when given); nullopt otherwise. `key` (a
// content_options_key, "" for the default conversion) names the conversion looked for: the
// commit's directory itself, or its options-<key>/ for one made with options of its own; the
// newest epoch's directory of the commit first (commit_conversion).
[[nodiscard]] std::optional<std::filesystem::path>
kept_artifact(const std::filesystem::path& cache, const std::string& repo,
              const std::string& revision, const std::string& quant, const std::string& recipe,
              const std::string& key = {});

// The one complete conversion in `commit_dir` (<cache>/models--org--name/ninferno/<commit>, or
// ninferno-r<epoch>/<commit>: hub_conversion_roots) that matches `quant` (any, a label, or a
// width: "4bit") and `recipe` (any when empty); nullopt when none or several do.
[[nodiscard]] std::optional<std::filesystem::path>
converted_artifact(const std::filesystem::path& commit_dir, const std::string& quant,
                   const std::string& recipe);

// Whether the conversion of `repo`'s GGUF quantization `quant` at the commit `revision` names (a
// commit, or a ref: "" for main) under `cache` carries drafters: a component from a repository of
// its own (a Qwen DFlash companion), or a speculation manifest of this artifact beside it with a
// drafter still usable (not failed, its artifact there), as an earlier --with-drafters wrote them.
// A start reuses that conversion, flag or not, and serves them: a plan of these weights counts them
// (product::PlannedTarget::with_drafters). The conversion is the one the start takes: of `recipe`
// (any when empty), a --vision one with `vision` (the text one when none is: a GGUF model without
// a projector converts without it); several left (two recipes, none named) answer what all of them
// carry. That conversion (the first by path when several recipes all carry them), for a plan to
// resolve as the start does; nullopt where none carries them.
[[nodiscard]] std::optional<std::filesystem::path>
cached_conversion_with_drafters(const std::filesystem::path& cache, const std::string& repo,
                                const std::string& revision, const std::string& quant,
                                const std::string& recipe = {}, bool vision = false);
// Whether cached_conversion_with_drafters finds one.
[[nodiscard]] bool cached_conversion_has_drafters(const std::filesystem::path& cache,
                                                  const std::string& repo,
                                                  const std::string& revision,
                                                  const std::string& quant,
                                                  const std::string& recipe = {},
                                                  bool vision                = false);
// A stamp of everything under `cache` that cached_conversion_with_drafters reads for `repo`: its
// refs, which commits' downloads are there, its conversions (names, sizes, times) and the separate
// drafters their manifests attach (another repository's, removed or replaced apart from them): a
// plan that depends on what a conversion carries is kept until the stamp changes.
[[nodiscard]] std::string conversions_stamp(const std::filesystem::path& cache,
                                            const std::string& repo);

// A conversion's file name in a commit's directory, <gguf stem>[.vision].<recipe>.ninferno:
// the GGUF's stem, whether it is a --vision conversion, its recipe, and the GGUF's quantization
// label (gguf_quant_label); nullopt for another name.
struct ConvertedName {
    std::string stem;
    bool vision = false;
    std::string recipe;
    std::string label;
};
[[nodiscard]] std::optional<ConvertedName> converted_name(const std::filesystem::path& artifact);

// The record that the user keeps the conversion in `commit_dir` (<cache>/models--org--name/
// ninferno/<commit>) for the ref `ref` while the hub names `hub_commit` (accepted.json there), and
// whether it is there: a start then serves it without a notice, until the ref moves again. The
// commit's record, in its legacy directory whichever epoch's directory holds the conversion.
void accept_converted(const std::filesystem::path& commit_dir, const std::string& ref,
                      const std::string& hub_commit);
[[nodiscard]] bool converted_accepted(const std::filesystem::path& commit_dir,
                                      const std::string& ref, const std::string& hub_commit);

// `spec` is org/name[@revision] on the options' hub, or an http(s) URL of one file. Throws naming
// what failed and what to do about it.
// What acquire_model does with the drafters of `plan` after attaching them: under
// Drafters::Require a drafter that failed, is incompatible or is not in the artifact throws;
// under Drafters::Attach each is a warning line (options.log, marked "warning: ") that says how to
// get it and what the start costs; otherwise nothing.
void check_attached_drafters(const DrafterPlan& plan, const AcquireOptions& options);

// The options of a conversion that change what is written, as the kept artifact must know them
// (#553): vocabulary, drafter quantization, name, resources (by the SHA-256 of their bytes),
// sources (by content: see content_identity), extra sources, components, proposal settings,
// ranking, file size, layout, the maintainer and scale flags, no drafters, drafter artifacts, a
// model id, no base tokenizer files, --include. "" when every one is at its default: that
// conversion is the model's official one, kept at <commit>/<stem>.<recipe>.ninferno as before.
// Otherwise a short hash of those options, and `described` (when given) their list, one "name
// value" per line, for the user. What the key is judged against: `repo` (a --model-id equal to it
// is no option), `snapshot` (a
// --resource identical to the snapshot's own file is none either; known once fetched).
struct OptionsKeyContext {
    std::string repo;
    std::filesystem::path snapshot;
};

[[nodiscard]] std::string content_options_key(const AcquireOptions& options,
                                              std::string* described           = nullptr,
                                              const OptionsKeyContext& context = {},
                                              std::string* identity            = nullptr);
// The --resource files of `options` that are the snapshot's own (content_options_key leaves them
// out), as sorted "role identity" lines; none without a snapshot. A conversion records them in
// <artifact>.snapshot-resources, so a start whose snapshot is gone still finds it.
[[nodiscard]] std::string snapshot_resources(const ConvertOptions& options,
                                             const std::filesystem::path& snapshot);
// kept_artifact for a request: the conversion made with `options`; else one made without some of
// its --resource files, where it recorded them as the snapshot's own (snapshot_resources: with the
// snapshot gone they cannot be compared); else, for a request with a chat_template, the one made
// with it as the chat_template.jinja resource (a model that ships no template: the key is known
// only after the fetch, which is what a removed download cannot do).
[[nodiscard]] std::optional<std::filesystem::path>
kept_for_options(const std::filesystem::path& cache, const std::string& repo,
                 const std::string& revision, const AcquireOptions& options,
                 const OptionsKeyContext& context = {});
// Where the kept conversions of a commit with the options `key` live: `commit_dir` itself for the
// default (key ""), else its subdirectory options-<key>, so a conversion with other options never
// takes the place of the default one (and a default run never serves it).
[[nodiscard]] std::filesystem::path conversion_directory(const std::filesystem::path& commit_dir,
                                                         const std::string& key);
// The directory a start writes its conversion of `fetched` in, before its options
// (conversion_directory): the hub repository's <repo>/ninferno/<commit>, or
// <repo>/ninferno-r<epoch>/<commit> for a model an older release would misread (conversion_epoch,
// kCacheEpoch); a URL's beside its file (its r<epoch>/ for such a model).
[[nodiscard]] std::filesystem::path conversion_home(const FetchResult& fetched);
// converted_artifact of the conversions of `commit` of the hub repository at `repo_dir` with the
// options `key` (conversion_directory), in each of its conversion directories in turn
// (hub_conversion_roots: the newest epoch's first, the legacy one last): the first directory with
// a match decides (several matches there: none, as converted_artifact).
[[nodiscard]] std::optional<std::filesystem::path>
commit_conversion(const std::filesystem::path& repo_dir, const std::string& commit,
                  const std::string& key, const std::string& quant, const std::string& recipe);

[[nodiscard]] AcquiredModel acquire_model(const std::string& spec, AcquireOptions options);

// Of a repository's file names, the Vision projector a start takes under --vision (mmproj-*.gguf):
// BF16 first, then F32, then F16, then any; ties to the first name. Every part of it (one file, or
// a split projector's parts), first part first: the start fetches them and the plan without the
// weights charges them. Empty when there is none.
[[nodiscard]] std::vector<std::string> best_projector(const std::vector<std::string>& files);

// The Vision projector beside a GGUF model file (mmproj-*.gguf in its directory): BF16 first,
// then F32, then F16; nullopt when there is none.
[[nodiscard]] std::optional<std::filesystem::path>
gguf_projector_beside(const std::filesystem::path& gguf);

// Whether a recipe's model family converts a Vision encoder (Qwen3.5 / 3.6 / 3.8, Gemma 4 31B and
// 26B-A4B; a checkpoint without one, or a tower the converter refuses, says so when converted).
[[nodiscard]] bool recipe_has_vision(const std::string& recipe);

// The drafters of a local checkpoint (plan_drafters), with what they add to its conversion: the
// built-in MTP layers (unless the caller named the components) and the companion drafters,
// fetched, as components and sources of `convert_options`.
[[nodiscard]] DrafterPlan plan_checkpoint_drafters(const std::filesystem::path& checkpoint,
                                                   const std::string& repo, bool components_given,
                                                   ConvertOptions& convert_options,
                                                   const AttachOptions& attach);

// Whether `text` names a hub repository (org/name[@revision]) rather than a path or a URL.
[[nodiscard]] bool is_repository_spec(const std::string& text);

// Refuses a download (fetch_model's before_download) the hub cache's file system cannot hold.
void check_free_space(const FetchPlan& plan);

} // namespace ninferno::convert
