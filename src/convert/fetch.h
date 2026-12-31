#pragma once

// Model fetching: a repository on a hub (Hugging Face, ModelScope) or one file URL, downloaded
// into a Hugging Face-layout cache and handed to the converter.
//
//   hub cache  <root>/models--<org>--<name>/{blobs/<digest>, snapshots/<commit>/<path> -> blob,
//              refs/<revision>}, the layout huggingface_hub writes, so either tool reuses the
//              other's files (root: default_hub_cache() below);
//   files      only what a conversion reads: config, safetensors shards and index, the frontend
//              resources; or one GGUF model (a chosen quantization and its split parts);
//   transfer   HTTP range requests over N parallel streams per file (fixed, or adapted by
//              measuring throughput while ramping 1, 2, 4, ... streams), each stream aborted and
//              resumed when its speed stays under a floor (a stalled connection), the partial
//              file resumed from the bytes already written (a progress record per chunk, or the
//              prefix another downloader left), the Hugging Face 302's X-Linked-Etag (the
//              LFS sha256; the CDN's own ETag is not it) verified before an atomic rename;
//   auth       $HF_TOKEN (or $HUGGING_FACE_HUB_TOKEN) / $MODELSCOPE_API_TOKEN, sent to the hub
//              only, never to the CDN a download redirects to, never logged;
//   offline    under $HF_HUB_OFFLINE, the snapshot the revision resolved to before, as it lies in
//              the cache; a listing that fails falls back to it only for a commit (a branch or a
//              tag may have moved: the error says so).

#include "convert/gguf.h"
#include "core/hub_revision.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <set>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace ninferno::convert {

// A hub read that failed for want of the hub: no answer, a cut connection, a timeout, a rate limit
// or a server error (curl's own failure, or HTTP 408 / 429 / 5xx), where a later try may pass. Any
// other HTTP status is the hub's answer (a gated repository, a revision without the file) and stays
// a plain runtime_error. ninferno-serve exits kHubTransportExit on one (apps/serve/main.cpp), and
// ninferno-ui reads that code, not the message's words (#1147).
class HubTransportError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

inline constexpr int kHubTransportExit = 75; // EX_TEMPFAIL

// Throws `text` as `cause`'s kind: a HubTransportError when the cause is one, else a plain
// runtime_error. A failure that carries a hub read's failure on keeps whether a later try may pass.
[[noreturn]] inline void throw_as(const std::exception& cause, const std::string& text) {
    if (dynamic_cast<const HubTransportError*>(&cause) != nullptr) {
        throw HubTransportError(text);
    }
    throw std::runtime_error(text);
}

// The files a fetch is about to download, reported before the first byte is transferred.
struct FetchPlan {
    std::string repo, commit;
    std::filesystem::path root;      // the hub cache root the files go to
    std::uint64_t total_bytes   = 0; // every chosen file
    std::uint64_t missing_bytes = 0; // the chosen files not yet in the snapshot
    std::vector<std::string> files;  // repository paths
};

// The hubs FetchOptions::hub names ("hf" and "ms" are their short names).
[[nodiscard]] inline bool is_hugging_face_hub(std::string_view hub) noexcept {
    return hub == "huggingface" || hub == "hf";
}

[[nodiscard]] inline bool is_modelscope_hub(std::string_view hub) noexcept {
    return hub == "modelscope" || hub == "ms";
}

struct FetchOptions {
    std::string hub = "huggingface"; // "huggingface" or "modelscope"
    std::string endpoint;            // default: $HF_ENDPOINT / $MODELSCOPE_ENDPOINT or the hub's
    std::string revision;            // default: "main" (Hugging Face), "master" (ModelScope)
    std::vector<std::string> include; // file globs; empty: what the converter needs
    std::string quant;                // GGUF: case-insensitive part of the file name, e.g. Q4_K_M
    std::filesystem::path cache;      // hub cache root (see above)
    unsigned streams      = 0;        // parallel ranges per file; 0: adapt
    unsigned max_streams  = 8;
    std::uint64_t chunk_bytes   = 32ULL << 20;
    std::uint64_t min_speed     = 64ULL << 10; // bytes per second a stream must keep ...
    unsigned stall_seconds      = 20;          // ... over this many seconds
    unsigned retries            = 10;          // per chunk
    bool verify                 = true;        // digest check before publishing a file
    bool cache_only             = false;       // the commit's cached snapshot, the hub not asked
    std::function<void(const std::string&)> log;
    // Called once the files are chosen, before any download; throwing stops the fetch (a caller
    // that knows the files cannot be used, or cannot be stored, says so before the transfer).
    std::function<void(const FetchPlan&)> before_download;
};

struct FetchedFile {
    std::string path;      // repository path
    std::uint64_t bytes   = 0;
    double seconds        = 0.0; // transfer time (0 when cached)
    unsigned streams      = 0;   // streams the transfer settled on
    bool cached           = false;
    bool verified         = false;
};

struct FetchResult {
    std::filesystem::path snapshot; // directory holding the chosen files
    std::filesystem::path model;    // what to convert: the snapshot, or its GGUF file
    std::string repo, commit;
    std::vector<FetchedFile> files;
    // `model` is a GGUF file taken only by its name (not GgufModel::offered), as the repository's
    // listing says: another file is the one its label means.
    bool by_name = false;
    // The hub was not asked (unreachable, or $HF_HUB_OFFLINE): the snapshot is what the cache
    // held for the revision, complete or not.
    bool offline = false;
    // Offline because the hub did not answer (a HubTransportError), not by $HF_HUB_OFFLINE or the
    // hub's own refusal: a later try may pass.
    bool offline_transport = false;
};

// The hub cache root: $HF_HUB_CACHE, $HF_HOME/hub, $XDG_CACHE_HOME/huggingface/hub or
// ~/.cache/huggingface/hub.
[[nodiscard]] std::filesystem::path default_hub_cache();

// A branch or tag named on Hugging Face (main, a tag) is looked up through the hub's API to learn
// its commit and files. The answer is kept under the hub cache (revision_cache_dir) and reused
// for kRevisionTtlSeconds ($NINFERNO_HUB_REVISION_TTL seconds; 0 keeps none) without asking
// again; an older one is asked again with a quick wait (kRevisionTimeoutSeconds to connect and
// to start answering), and the kept answer stands (one log line, then no wait for
// kRevisionRetrySeconds) when the hub does not answer in time or cannot be reached. A commit's
// listing never changes: kept for good once read. current_commit(..., fresh) asks the hub past
// a kept answer (--refetch, the local page's moved-branch check). HF_HUB_OFFLINE=1 asks nothing.
inline constexpr std::int64_t kRevisionTtlSeconds   = 24 * 3600;
inline constexpr long kRevisionTimeoutSeconds       = 3;
inline constexpr std::int64_t kRevisionRetrySeconds = 3600;
inline constexpr const char* kRevisionSchema        = "ninferno-hub-revision/1";

[[nodiscard]] inline std::filesystem::path revision_cache_dir(const std::filesystem::path& root) {
    return root / ".ninferno-revisions";
}

// The Hugging Face token the hub is asked with, as huggingface_hub finds it: $HF_TOKEN (or
// $HUGGING_FACE_HUB_TOKEN), else the file `hf auth login` writes (hub_token_path()). `source`
// names where it came from ("" with no token).
struct HubToken {
    std::string value;
    std::string source;
};
[[nodiscard]] HubToken hub_token();
// $HF_TOKEN_PATH, else $HF_HOME/token, else ~/.cache/huggingface/token.
[[nodiscard]] std::filesystem::path hub_token_path();
// Writes the token where `hf auth login` keeps it (read by its owner only); "" removes it.
void save_hub_token(const std::string& token);
// The account a Hugging Face token belongs to (/api/whoami-v2); throws naming why the hub refused
// it (an invalid token: HTTP 401).
[[nodiscard]] std::string hub_account(const std::string& token, const FetchOptions& options);

// The commit `revision` ("" for main) names in a hub cache's repository directory `repo_dir`
// (<cache>/models--org--name): a commit id itself, else the commit its ref file (refs/<revision>)
// records; nullopt when none is recorded or what is recorded is no commit id.
[[nodiscard]] std::optional<std::string> local_commit(const std::filesystem::path& repo_dir,
                                                      const std::string& revision);

// org/name[@revision] -> (org/name, revision); without @, the options' revision ("": the hub's
// default branch). Throws for anything that is not one org and one name.
[[nodiscard]] std::pair<std::string, std::string> split_spec(const std::string& spec,
                                                             const FetchOptions& options);

// `spec` is "org/name" or "org/name@revision" on the options' hub, or an http(s) URL of one file
// (cached under <root>/urls/). Throws naming what failed; a failed download leaves its partial
// file to resume.
[[nodiscard]] FetchResult fetch_model(const std::string& spec, const FetchOptions& options);

// Whether the cached `snapshot` holds the whole model fetch_model() would choose for `options`
// (options.quant's GGUF model, else the weights; every shard a safetensors index names): what a
// start may serve from it without the hub. With `projector` (--vision), a GGUF model's Vision
// projector (mmproj-*.gguf, every part) too, and a checkpoint's Vision encoder (vision_config).
[[nodiscard]] bool snapshot_holds_model(const std::filesystem::path& snapshot,
                                        const FetchOptions& options, const std::string& repo,
                                        bool projector = false);

// The quantization label of the GGUF model fetch_model() would choose from the cached `snapshot`
// for `options` ("" for safetensors weights or none): which of several conversions of a commit is
// that model's.
[[nodiscard]] std::string snapshot_quant_label(const std::filesystem::path& snapshot,
                                               const FetchOptions& options, const std::string& repo);

// The model fetch_model() serves from the cached `snapshot` for `options`: the GGUF file it
// would choose, else the snapshot directory itself; none where that choice fails (an ambiguous
// label, a file it names missing).
[[nodiscard]] std::optional<std::filesystem::path>
snapshot_model(const std::filesystem::path& snapshot, const FetchOptions& options,
               const std::string& repo);

// The first bytes of the GGUF model fetch_model() would choose for `spec` (options.revision,
// options.quant), to read its metadata before the whole file is downloaded: `bytes` of it by an
// HTTP range request (all of it when smaller), or the cached file's. A revision pinned to a commit
// must resolve to it. Offline, the cached snapshot's file for options.quant, as fetch_model().
struct GgufHead {
    std::string repo, commit;
    std::string path;       // the file's repository path
    std::uint64_t size = 0; // the whole file's bytes
    std::string bytes;      // its first bytes
    bool cached  = false;   // read from the hub cache
    bool offline = false;   // the hub was not asked
    // The model's parts (a split GGUF's -0000N-of-0000M files, in their order): this is `part`
    // of them. Offline, the cached first part only (1).
    std::size_t parts = 1;
    // The MTP sidecar a fetch takes beside a file without the MTP block, by its repository path
    // (MTP/mtp-*.gguf, #1588); "" where the repository publishes none.
    std::string mtp_sidecar;
};

// `begin`: the bytes from there instead of the file's first (a window of its header).
// A read from the file's start ends with the header, if that comes first, and what is read of a
// commit's headers is kept (convert/gguf_headers.h): no byte is asked of the hub twice, and of a
// quantization beside one read whole only what the two do not share.
[[nodiscard]] GgufHead fetch_gguf_head(const std::string& spec, const FetchOptions& options,
                                       std::uint64_t bytes, std::size_t part = 0,
                                       std::uint64_t begin = 0);

// The whole header of that file (`part` of a split model), parsed. Throws as fetch_gguf_head and
// parse_gguf_head; GgufTruncated where it is longer than kMostHeaderBytes.
inline constexpr std::uint64_t kMostHeaderBytes = std::uint64_t{128} << 20;

struct GgufHeader {
    GgufFile file;
    std::uint64_t file_bytes = 0;
    std::string path; // in the repository
    std::string commit;
    std::size_t parts = 1;   // of the split model
    std::string mtp_sidecar; // GgufHead's
};

[[nodiscard]] GgufHeader fetch_gguf_header(const std::string& spec, const FetchOptions& options,
                                           std::size_t part  = 0,
                                           GgufArrays arrays = GgufArrays::All);

// The same of the whole model: a split one's parts as one (join_gguf_parts), `file_bytes` all of
// theirs.
[[nodiscard]] GgufHeader fetch_gguf_model_header(const std::string& spec,
                                                 const FetchOptions& options,
                                                 GgufArrays arrays = GgufArrays::All);

// The header of the model as its conversion reads it: fetch_gguf_model_header, with the MTP block
// of the sidecar a fetch takes beside a file that holds none (join_mtp_sidecar), where the
// conversion makes the block a component (converts_mtp_block).
[[nodiscard]] GgufHeader fetch_model_header(const std::string& spec, const FetchOptions& options,
                                            GgufArrays arrays = GgufArrays::All);

// Reads the headers of `quants`' files (FetchOptions::quant each) ahead, several at a time, for
// the reads of them that follow. One that cannot be read is skipped. Worth it where all are asked
// for, once one of them was read.
void read_gguf_headers(const std::string& spec, const FetchOptions& options,
                       const std::vector<std::string>& quants);

// Calls `visit` with the name, the dtype ("BF16", "F8_E4M3", "U8", ...) and the bytes of every
// tensor in the safetensors files of `plan`, from their headers: read from the cache where a file
// is there, else by HTTP range requests (a header is a few hundred KiB), several at a time and once
// a commit. Throws std::runtime_error when a header cannot be read.
void visit_safetensors(
    const FetchPlan& plan, const FetchOptions& options,
    const std::function<void(const std::string&, const std::string&, std::uint64_t)>& visit);
// The bytes each dtype takes there. `keep`, when given: only the tensors it accepts by name.
[[nodiscard]] std::map<std::string, std::uint64_t>
safetensors_dtype_bytes(const FetchPlan& plan, const FetchOptions& options,
                        const std::function<bool(const std::string&)>& keep = {});

// Each of `quants`' output head bytes (output.weight of shape [hidden, vocab]; token_embd.weight
// for a model that ties its head, `tied`), from a 1 MiB window of its header around `table_end`
// (where another quantization's tensor table ends: a repository's quantizations share their
// metadata but for a few keys), else, for a split model, the first 1 MiB of each later part (each
// part's header lists its own tensors); read several at a time; 0 where not found. A split model
// whose parts were all read and name no output.weight ties its head (the parsed part's table alone
// cannot say): its token_embd.weight's bytes, the quantization listed in `tied_found` (as is every
// one read with `tied`, whose head is its embedding). Kept per commit beside its conversions
// (<cache>/models--org--name/ninferno/<commit>/gguf_heads.v4.json, the tie with the bytes):
// a second plan reads none.
[[nodiscard]] std::map<std::string, std::uint64_t>
gguf_quants_head_bytes(const std::string& spec, const FetchOptions& options,
                       const std::vector<std::string>& quants, std::uint64_t table_end,
                       std::uint64_t hidden, std::uint64_t vocab, bool tied = false,
                       std::set<std::string>* tied_found = nullptr);

// The Hugging Face repository a GGUF file names as its base model
// (gguf_metadata_base_repository of its metadata), if any.
[[nodiscard]] std::optional<std::string> gguf_base_repository(const std::filesystem::path& gguf);

// Whether the GGUF model a fetch takes for `options.quant` carries MTP (NextN) layers, by its
// metadata (gguf_metadata_carries_mtp of the first MiB of its file, then of 8 MiB where that ended
// first): a repository's quantizations differ (unsloth drops them from its smallest). nullopt when
// it cannot be read. `with_sidecar`: a file without the block that the repository's MTP sidecar
// completes counts as carrying it (the drafter plan's question); false asks of the file alone (the
// fetch's: whether to take the sidecar; nullopt too for an architecture whose sidecar is not read).
[[nodiscard]] std::optional<bool>
gguf_carries_mtp(const std::string& spec, const FetchOptions& options, bool with_sidecar = true);
// The same for each of `quants` (FetchOptions::quant each), read together (a few at a time): a
// repository's table plans every one.
[[nodiscard]] std::map<std::string, std::optional<bool>>
gguf_quants_carry_mtp(const std::string& spec, const FetchOptions& options,
                      const std::vector<std::string>& quants);

// One file: `url` (resolved through redirects) into `target`, `size` bytes (0: unknown),
// checked against `sha256` (lowercase hex) or `git_sha1` when given. Exposed for tests.
struct DownloadRequest {
    std::string label; // name for logs and errors (default: the target's file name)
    std::string url;
    std::filesystem::path target;
    std::uint64_t size = 0;
    std::string sha256;
    std::string git_sha1;
    std::vector<std::string> headers; // e.g. Authorization, sent to `url` itself only
    // Re-resolves an expired signed URL (403/410 from the CDN); empty: retry the same URL.
    std::function<std::string()> refresh;
};

[[nodiscard]] FetchedFile download_file(const DownloadRequest& request, const FetchOptions& options);

// The SHA-256 (lowercase hex) of a file's bytes, read in 16 MiB blocks. Throws when it cannot
// be read.
[[nodiscard]] std::string file_sha256(const std::filesystem::path& path);

// The seconds a rate-limited answer (HTTP 429) asks a client to wait, by its headers (lowercase
// names): the largest t= of RateLimit's exhausted quotas (the hub's, after the IETF draft:
// "api";r=0;t=89, the seconds until its window resets), else Retry-After in seconds; nullopt when
// neither says.
[[nodiscard]] std::optional<int>
rate_limit_reset_seconds(const std::map<std::string, std::string>& headers);

// The quantization label a GGUF file name ends with, as --quant takes it:
// "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" -> "UD-Q4_K_M", "m-Q6_K-00001-of-00002.gguf" -> "Q6_K";
// "" when the name ends with none.
[[nodiscard]] std::string gguf_quant_label(const std::string& file_name);

// Whether a fetch takes the repository file `path` by its --include globs (none: what the
// converter needs, so true).
[[nodiscard]] bool include_selects(const FetchOptions& options, const std::string& path);

// A file of a hub repository, as its listing shows it.
struct RemoteFile {
    std::string path;
    std::uint64_t size = 0;
    std::string sha256;   // LFS files
    std::string git_sha1; // small files kept in git
    std::string stored;   // where the repository keeps it, "" for `path` (share_ngram_table)
};

// A Qwen4 repository may keep the n-gram table of all its builds once (ISTA-DASLab's in ngram/):
// each build is a split without its last part, and the model card has the user link the table under
// that part's name. Gives every such build of a listing its last part, `stored` in the table's
// place; of several tables the smallest (Q8_0 beside BF16).
void share_ngram_table(std::vector<RemoteFile>& files);

// One model a repository offers, as a listing shows it: a GGUF quantization (its split parts
// together), a safetensors checkpoint (quant ""), an artifact in the engine's own format (.ninferno,
// run as published), or a sidecar (MTP/DFlash/EAGLE drafter, vision
// projector) that is not a model by itself.
struct RepoQuant {
    std::string quant;  // as --quant takes it: "UD-Q4_K_M", "MXFP4"; "" for safetensors weights
    std::string format; // gguf | safetensors | ninferno
    std::uint64_t bytes = 0;
    int bits            = 0; // from the label (Q4_K_M -> 4, BF16 -> 16); 0 when it says none
    bool drafter        = false;
    // A GGUF model that is taken only by its name (`quant`, its group's: GgufModel::offered).
    bool by_name = false;
    std::vector<RemoteFile> files;
    // Of `bytes`, the safetensors weights' own part for the MTP layers (model_mtp.safetensors):
    // fetched with the model, loaded only under MTP (PlanModelFacts::mtp_bytes).
    std::uint64_t mtp_bytes = 0;

    [[nodiscard]] std::vector<std::string> paths() const;
    // Each file's LFS digest, as files lists them ("": a file kept in git).
    [[nodiscard]] std::vector<std::string> digests() const;
};

// A GGUF model of a repository: a split's parts, or one file.
struct GgufModel {
    std::string group; // "UD-Q6_K/m-UD-Q6_K" for a split, "m-Q4_K_M.gguf" for a file
    std::string label; // gguf_quant_label of its name; "" when that ends with none
    std::uint64_t bytes = 0;
    std::vector<RemoteFile> files; // in the listing's order
    // Whether a start that names no file chooses among it (gguf_models).
    bool offered = false;
};

// The GGUF models among a repository's files, in the listing's order; a file beside a model
// (gguf_auxiliary_file) is none. A repository holds more than one model's quantizations: older
// versions in a folder, a LoRA, patches, the same weights with MTP layers and without. Offered to a
// start that names none are
// - the models whose every part is there,
// - of them those whose name ends with a quantization label, where one does,
// - and are as large as the label says beside the others (a LoRA in F16 is not),
// - and of several under one label the one the label names (gguf_group_for_quant).
// Any other is taken by its name.
[[nodiscard]] std::vector<GgufModel> gguf_models(const std::vector<RemoteFile>& files,
                                                 const std::string& repo);

// A repository's models at one commit (list_quants).
struct RepoListing {
    std::string commit; // the commit the listing was read at ("" unknown)
    std::vector<RepoQuant> quants;
};

// The commit `spec`'s revision names on the hub; nullopt under $HF_HUB_OFFLINE. A branch's kept
// answer (kRevisionTtlSeconds) is reused unless `fresh`, which asks the hub now (one listing
// request) and keeps its answer. Throws when the hub cannot be reached and nothing stands in.
[[nodiscard]] std::optional<std::string>
current_commit(const std::string& spec, const FetchOptions& options, bool fresh = false);

// The GGUF model `quant` names among `groups` (each model's split stem and its bytes), as the
// fetch picks it: a width ("4bit") the largest model of that width; else the models whose stem
// holds the label, "Q4_K_M" matching "UD-Q4_K_M", an exact label when several do. Several with that
// very label: the one nearest the top of the repository, then the one with MTP layers of its own
// (a start drafts with them), then the one whose name adds the fewest words to the repository's.
// Among several, those of `offered` (GgufModel::offered) first. A file's whole name, with its
// folder or without, is that file alone. Throws naming the models when none matches, or several and
// none exactly.
[[nodiscard]] std::string gguf_group_for_quant(const std::map<std::string, std::uint64_t>& groups,
                                               const std::string& quant, const std::string& repo,
                                               const std::set<std::string>& offered = {});
// A GGUF model's whole name as --quant takes it, from the path of one of its files: the folder
// with it, without a split's numbering and ".gguf".
[[nodiscard]] std::string gguf_model_name(const std::string& path);
// The listing's GGUF quantization the fetch takes for --quant `quant` (gguf_group_for_quant over
// list_quants' models): the plan without weights plans the files the start downloads. A split
// model the listing gives a part at a time (no quantization label in its names) is one entry of
// all its parts, named by its group.
[[nodiscard]] RepoQuant listed_quant_for(const std::vector<RepoQuant>& quants,
                                         const std::string& quant, const std::string& repo);

// The models of `spec` (org/name[@revision]) with their sizes, from one listing request: nothing
// is downloaded. GGUF quantizations in the listing's order, then the safetensors weights.
[[nodiscard]] RepoListing list_quants(const std::string& spec, const FetchOptions& options);

// A model the hub's search found: its id and what the hub says of it.
struct HubModel {
    std::string id; // org/name
    std::uint64_t downloads = 0;
    std::uint64_t likes     = 0;
    std::string updated;  // ISO time of the last commit
    std::string pipeline; // text-generation, image-text-to-text, ...
    bool gguf = false;    // tagged gguf
    // What the hub read of the weights: a GGUF repository's general.architecture ("qwen35moe")
    // and context length, else config.json's architectures[0] ("Gemma4ForConditionalGeneration")
    // or model_type; "" and 0 when it says none.
    std::string architecture;
    std::int64_t context = 0;
    std::string library; // the weights' library: transformers, gguf, mlx, ... ("" unsaid)
    // The search's answer for the model as the hub gave it (Hugging Face; null on ModelScope): the
    // facts convert::search_support_facts reads.
    nlohmann::json card;
};

// The hub's model search, at most `limit` (1 to 100), largest first by `sort`: downloads, likes,
// lastModified, createdAt or trendingScore. Hugging Face (/api/models?search=) orders it itself
// and an empty query lists the GGUF repositories; ModelScope (openapi/v1/models) answers in its
// relevance order (its own orders mix in unrelated models), sorted here, its trending as
// downloads and the architecture its model_type tag names. Throws naming what failed (an unknown
// order too).
[[nodiscard]] std::vector<HubModel> search_models(const std::string& query,
                                                  const FetchOptions& options, int limit,
                                                  const std::string& sort = "downloads");

// The body of an http(s) `url` (redirects followed; HF_TOKEN goes to the Hugging Face
// host only, for a private repository), at most `max_bytes`.
// Throws naming what failed.
[[nodiscard]] std::string fetch_text(const std::string& url, std::size_t max_bytes);

// The repository's config.json (org/name[@revision]), parsed; one small request. Throws naming
// what failed (absent, not JSON); ModelScope is not read.
[[nodiscard]] nlohmann::json fetch_config(const std::string& spec, const FetchOptions& options);

// What Hugging Face says of a repository before any file is downloaded: its model card fields
// (/api/models/<repo>/revision/<rev>): pipeline_tag, library_name, gated, the part of config.json
// the hub reads (architectures, model_type, quantization_config, tokenizer_config), gguf (the
// architecture and chat template of a GGUF model), safetensors (parameters by dtype) and
// siblings. nullopt on another hub or under $HF_HUB_OFFLINE. Throws when the hub cannot answer.
[[nodiscard]] std::optional<nlohmann::json> fetch_model_card(const std::string& spec,
                                                             const FetchOptions& options);

// The base models a model card (fetch_model_card's answer) names, in its order
// (cardData.base_model: its README's YAML front matter, what the converter's drafter plan reads
// from the downloaded README; a merge names several), none when it names none. The plan of a
// checkpoint not downloaded yet matches the registry by them as the converter will (a fine-tune
// finds its base's entry).
[[nodiscard]] std::vector<std::string> card_base_models(const nlohmann::json& card);
// card_base_models of `spec`'s model card: none offline or when the hub does not answer.
[[nodiscard]] std::vector<std::string> hub_base_models(const std::string& spec,
                                                       const FetchOptions& options);

// The quantization a config.json declares when the converter has no reader for it (formats.cpp:
// quant_config and the matrix sources it picks): "bitsandbytes", "hqq", compressed-tensors with
// transforms or sparse packings; "" when it reads it (unquantized, FP8, AWQ, GPTQ,
// compressed-tensors, ModelOpt, AutoRound, MXFP4).
[[nodiscard]] std::string unread_quantization(const nlohmann::json& config);

// Another small JSON file of the repository the same way (a native repository's
// artifact-manifest.json).
[[nodiscard]] nlohmann::json fetch_repo_json(const std::string& spec, const FetchOptions& options,
                                             const std::string& file);

// A width tag in place of a quantization name: "4bit", "4-bit", "8bits" -> 4, 4, 8 (1 to 16); 0
// when `quant` is a name. --quant 4bit takes the largest GGUF model of that width.
[[nodiscard]] int quant_width_tag(const std::string& quant);

} // namespace ninferno::convert
