#pragma once

// Engine auto-conversion: a Hugging Face checkpoint directory stands in for an artifact path.

#include <filesystem>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninferno::convert {

// Whether `path` is a checkpoint directory (config.json beside safetensors weights, or beside the
// cache of a checkpoint consumed by an earlier conversion) rather than an artifact.
[[nodiscard]] bool is_checkpoint_directory(const std::filesystem::path& path);

// A checkpoint directory, a GGUF file, or a directory holding one GGUF model.
[[nodiscard]] bool is_convertible(const std::filesystem::path& path);

// Whether a checkpoint directory's config.json describes a Vision encoder: a vision_config
// object (null or absent: none; an unreadable file: none).
[[nodiscard]] bool checkpoint_has_vision(const std::filesystem::path& checkpoint);

// The revision of the engine's cached conversions. Raise it when a converter change must reach
// models converted before it (a recipe's quantization table, a layout, a tokenizer fix): a cached
// artifact of an older revision is converted again where its source is still there, once, and
// kept where it is not (a download removed, a checkpoint consumed by --consume-source).
// 2: a GGUF hub model keeps its MTP layers and takes its companion drafters.
// 3: a gpt-oss (or other dense-converter) checkpoint plans its drafters for the dense engine.
// 4: qwen3_5_published gives a DFlash drafter's projections Q8 (its fused QKV load refused the
//    BF16 ones); only artifacts with such a drafter are converted again (cache_current).
// 5: every recipe does (qwen3_5_bf16, the dense Qwen3.5 GGUF default, left the companion BF16);
//    again only artifacts with such a drafter are converted again.
// 6: a Qwen target with a DFlash companion takes a proposal head by default (its draft head over
//    the ranked rows default_proposal chooses); only Qwen artifacts with such a companion and no
//    proposal head are converted again, where the default ranking is found.
// 7: the default head serves MTP too (its rows the most any of MTP and DFlash asks for): Qwen
//    artifacts with MTP layers and no head, or with revision 6's DFlash-only head, are converted
//    again.
// 8: a head serving MTP and DFlash leads with MTP's own rows (proposal.drafter_rows), which MTP
//    reads alone: Qwen artifacts whose head serves both without them are converted again.
// 9: a GGUF's tokenizer.json and tokenizer_config.json come from one source (the base model's
//    snapshot with both, else both rebuilt from the GGUF, #1218): every artifact converted from a
//    GGUF is converted again, since its report does not record where each file came from.
// 10: a Qwen4 GGUF's rebuilt tokenizer.json declares no normalizer (it declared NFC; the
//    reference and llama.cpp encode the text as given): only artifacts converted from a qwen4exp
//    GGUF are converted again.
// 11: the proposal head of a GGUF target is stored Q4 where its blocks are Q5_K or wider, and a
//    DFlash2 companion drafts over it too: only Qwen artifacts with such blocks in that head, or
//    with such a companion it does not serve, are converted again.
// 12: a conversion that finds no token ranking says so and is stamped so (stamp_revision). Before,
//    it left a Qwen artifact its full head, and every later start served that as current: only Qwen
//    artifacts that draft without a proposal head are converted again, where the ranking is found,
//    once.
// 13: qwen4_published stores the MTP block a checkpoint left in BF16 in Q8: only Qwen4 artifacts
//    with such a block are converted again.
// 14: a <name>.scale beside another encoding than NVFP4 multiplies the values (it was left out, and
//    unsloth's IQ2 and IQ3 files of Inkling 2 answered nonsense): only Inkling 2 artifacts from a
//    GGUF whose first experts are not NVFP4 are converted again.
// 15: experts whose gates and ups have two formats are stored as two banks (a matrix each before,
//    which no start could read): only artifacts from a GGUF with such a layer are converted again.
// 16: generation_config.json keeps a GGUF's suppress_tokens: only artifacts of Gemma 4 12B, the one
//    model whose files have the key, from a GGUF are converted again.
// 17: a Gemma 4 text model with a BF16 embedding keeps it once for the output head too: only
//    artifacts that hold the two apart are converted again.
inline constexpr int kCacheRevision = 17;

// The epoch of the cached conversions: the newest revision whose artifacts an older release would
// misread. An older release serves an artifact stamped at or above its own revision as it is, so
// one it would misread is written where it never looks: a hub model's in
// <repo>/ninferno-r<epoch>/<commit>/[options-<key>/], beside the legacy <repo>/ninferno/<commit>/;
// a local model's in epochs/r<epoch>/ inside its cache directory (.ninferno-cache, or the own
// cache: local_conversion_dir). The legacy artifact is never converted in place nor removed for
// it, so ninferno-update --rollback still serves the older release its own. Every lookup walks the
// trees of the epochs up to this one, newest first, then the legacy one (hub_conversion_roots,
// local_conversion_dirs).
// One path is not covered: v0.1.0-beta.2's ninferno-ui, deleting the last legacy conversion of a
// hub repository, removes <repo>/ whole, the epoch's tree with it (the next update downloads and
// converts it again). Keeping the tree outside models--org--name would put a directory the hub's
// own tools do not know into the hub cache's root (huggingface_hub's cache scan warns on it): not
// worth it for that rare path.
// Raise it, with kCacheRevision, only for a change older releases would misread rather than
// convert again or refuse (a tokenizer or a layout they read otherwise), give conversion_epoch the
// sources that change covers, and keep the earlier epochs' (a source goes to the newest epoch that
// takes it). Every other revision converts in place, as before.
// 10: artifacts converted from a qwen4exp GGUF (revision 10's tokenizer.json without a normalizer,
//     which v0.1.0-beta.2 refuses).
inline constexpr int kCacheEpoch = 10;

// The epoch a conversion of `source` (a GGUF file, a directory holding one GGUF model, a
// checkpoint directory) is written at: kCacheEpoch where an older release would misread it (a
// qwen4exp GGUF, the predicate revision 10's cache_current uses), else 0, the legacy tree. Reads
// the first GGUF file's leading metadata only; anything unreadable is 0.
[[nodiscard]] int conversion_epoch(const std::filesystem::path& source);

// A hub repository's (<cache>/models--org--name) directory of the conversions of `epoch`:
// <repo>/ninferno for 0, <repo>/ninferno-r<epoch> otherwise.
[[nodiscard]] std::filesystem::path hub_conversion_root(const std::filesystem::path& repo_dir,
                                                        int epoch);
// A hub repository's directories of conversions in the order every lookup takes them: each
// epoch's up to kCacheEpoch that exists, newest first, then the legacy <repo>/ninferno (there or
// not). A newer release's epoch above kCacheEpoch is never looked in.
[[nodiscard]] std::vector<std::filesystem::path>
hub_conversion_roots(const std::filesystem::path& repo_dir);
// The same of a local cache directory (ArtifactCacheDirs::beside or ::own): <cache>/epochs/
// r<epoch> for an epoch, <cache> itself for 0; and the directories a lookup takes, newest first.
// Two levels down, so no older release lists or serves an epoch's artifact: v0.1.0-beta.2 serves
// only <cache>/<name> by its exact name (cached_artifact), plans only a .ninferno whose parent is
// .ninferno-cache (product::cached_quants), and its ninferno-ui lists a --models-dir to depth 2
// (the directory's entries are depth 0, and no directory at depth 2 is entered): a model in the
// models directory itself has its .ninferno-cache at depth 0, an epoch's artifact at depth 3; one
// level further down, depth 4. Hidden directories are walked like any other.
[[nodiscard]] std::filesystem::path local_conversion_dir(const std::filesystem::path& cache,
                                                         int epoch);
[[nodiscard]] std::vector<std::filesystem::path>
local_conversion_dirs(const std::filesystem::path& cache);
// The cache directory an artifact's directory `dir` is in: the cache of an epoch's directory
// (<cache>/epochs/r<N>, N up to kCacheEpoch), else `dir` itself.
[[nodiscard]] std::filesystem::path local_cache_of(const std::filesystem::path& dir);

// Whether an artifact carries the defect revisions 4 and 5 fixed: its report binds a DFlash /
// DFlash2 companion drafter's attention query unquantized (bf16, fp16, fp32).
[[nodiscard]] bool unquantized_drafter_attention(const std::filesystem::path& artifact);
// Whether a cached artifact is served as it is: revision kCacheRevision, or an older one from 3 on
// that nothing a later revision changed is in (a text-only artifact, a drafter already in Q4 that
// its proposal head serves): a conversion of many minutes is not repeated for a change that did not
// touch it. Such an older artifact is stamped kCacheRevision (stamp_revision), so its report is
// read once. One whose drafters read the full output head for want of the token ranking, of any
// revision, is converted again where the ranking is found (its stamp says so) and served elsewhere.
[[nodiscard]] bool cache_current(const std::filesystem::path& artifact);
// cache_current's answer, read only: it never stamps (a plan's, which only reads the cache).
[[nodiscard]] bool cache_serves(const std::filesystem::path& artifact);
// Why a start converts an artifact cache_current refuses again, for its log: "its cached artifact
// is conversion revision 8, this NInferno makes revision 12", or what its drafters lack.
[[nodiscard]] std::string outdated_text(const std::filesystem::path& artifact);
// The warning of a start that serves an artifact stamped as converted without the token ranking:
// what that costs, and what mends it. Empty for any other artifact.
[[nodiscard]] std::string full_head_warning(const std::filesystem::path& artifact);

// The revision recorded beside `artifact` (<artifact>.revision); 1 where none is: converted before
// revisions were kept.
[[nodiscard]] int cached_revision(const std::filesystem::path& artifact);
// Records kCacheRevision beside a conversion just made; `ranking_missing`
// (ConvertResult::ranking_missing): and behind it that its drafters read the full output head
// because the token ranking was not found. In this small file and not in the report, which every
// start would then read (8 MB for a mixture of experts); an older release reads the number alone.
void stamp_revision(const std::filesystem::path& artifact, bool ranking_missing = false);
// What a conversion read from its source, cheaply: each file's name (from `root`, the model's
// directory; a file outside it by its full path), size and modification time, one line each in
// name order (a file that is not there has none). A checkpoint replaced at the same path (a newer
// revision copied over it, a re-download) changes it; another spelling of the path does not.
[[nodiscard]] std::string source_stamp(const std::filesystem::path& root,
                                       std::vector<std::filesystem::path> files);
// Records `stamp` beside a conversion just made (<artifact>.source).
void stamp_source(const std::filesystem::path& artifact, const std::string& stamp);
// Whether `stamp` names a file the one recorded beside `artifact` does not, or one of another size
// or time, or lacks a recorded file other than weights (weights that are gone are no change:
// --consume-source removed them). An artifact converted before stamps were kept has none: it is
// stamped `stamp` now (a read-only cache stays unstamped) and is not changed.
[[nodiscard]] bool source_changed(const std::filesystem::path& artifact, const std::string& stamp);
// Removes an artifact and its sidecars (<artifact>.conversion.json, .speculation.json, ...).
void remove_artifact(const std::filesystem::path& artifact);
// The sidecars a conversion leaves beside <artifact> (its report, the records of its options,
// revision and source, its speculation manifest and profile, the parts of a split file) once the
// artifact itself is gone: a disk clean-up or a user that removed `*.ninferno` leaves them, and
// the next conversion to that path, refused over them, would never run (#1433). Removes exactly
// those files of that one output, nothing else in the directory, and returns their names; none
// while the artifact exists, a source-consuming conversion's journal or a named partial file may
// resume it, or a live writer holds a temporary of it.
std::vector<std::string> remove_orphan_sidecars(const std::filesystem::path& artifact);
// Whether a conversion may be running (or resumable) anywhere under `directory`: a
// `.convert.lock` another process holds (try-lock), a hidden `.<file>.XXXXXX.tmp` its writer holds
// locked or written within the last hour (a writer without locks), or a `<file>.partial`. A
// directory whose only content is such a conversion has no .ninferno file yet, and must not be
// taken for empty: removing it would delete the snapshot being read and the file being written.
[[nodiscard]] bool conversion_in_progress(const std::filesystem::path& directory);

// The drafter files `artifact`'s speculation manifest names (<artifact>.speculation.json), as
// canonical paths: the drafters converted for it, which go with it. Compared by path, never by
// file name: a conversion with options of its own beside it has the same name in its own
// options-<hash>/ directory and is no drafter of it. Empty without a manifest.
[[nodiscard]] std::set<std::filesystem::path>
manifest_drafter_files(const std::filesystem::path& artifact);

// Where the converted artifacts of the models in `dir` (a checkpoint directory, or the directory of
// a GGUF file) are kept: `beside`, <dir>/.ninferno-cache, where that directory can be written, else
// `own`, NInferno's cache (sys::cache_dir()/converted/<16 hex digits of the FNV-1a of dir's
// canonical path, the current directory for "">), so a model on a read-only disk or share still
// converts once (#691). `own` is
// empty where no cache directory is known. An artifact already in either place is served from it,
// `beside` first.
struct ArtifactCacheDirs {
    std::filesystem::path beside;
    std::filesystem::path own;
};

[[nodiscard]] ArtifactCacheDirs artifact_cache_dirs(const std::filesystem::path& dir);

struct CachedArtifact {
    std::filesystem::path path; // the artifact to load
    std::string recipe;         // empty for an artifact path
    bool converted = false;     // converted by this call
    double seconds = 0.0;       // conversion wall time when converted
};

// An artifact path is returned unchanged. A checkpoint directory maps to
// <dir>/.ninferno-cache/<recipe>.ninferno (a GGUF file to <its
// dir>/.ninferno-cache/<stem>.<recipe>.ninferno; NInferno's own cache in place of
// <dir>/.ninferno-cache where that cannot be written, artifact_cache_dirs; its epochs/r<epoch>/
// for a model conversion_epoch moves) under the official recipe for its architecture
// (choose_recipe), converted in-process first when missing; one converter at a time holds the cache
// directory's lock and the next one finds the artifact. `resources` supplies frontend files the
// checkpoint lacks (a drafter's tokenizer comes from its target); a file present in the checkpoint
// wins. `consume_source` converts with --consume-source (destroying the checkpoint's weights); only
// a caller the user explicitly asked for that may pass it. `vision` keeps a Qwen3.5 / 3.6 / 3.8
// model's Vision encoder (a checkpoint's own, or the mmproj-*.gguf beside a GGUF file) in its own
// artifact (<...>.vision.<recipe>.ninferno); a model without one converts as without it. A cached
// artifact whose source files changed since it was converted (source_stamp) is converted again
// while the source is there; one whose source is gone is served as it is. `round_tiny_scales`
// converts with --round-tiny-scales (ConvertOptions::round_tiny_scales).
[[nodiscard]] CachedArtifact
cached_artifact(const std::filesystem::path& path,
                const std::vector<std::pair<std::string, std::filesystem::path>>& resources = {},
                const std::function<void(const std::string&)>& log                          = {},
                bool consume_source = false, bool vision = false, bool round_tiny_scales = false);

} // namespace ninferno::convert
