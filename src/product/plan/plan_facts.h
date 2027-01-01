#pragma once

// The facts the plan without the weights reads (runtime/engine/plan_dry_run.h), from what a model
// says about itself before it is loaded or downloaded, and from what a device or a named board is:
//
//   a GGUF header       general.architecture and its keys (block_count, context_length, attention
//                       head counts and widths, the sliding window and pattern, the recurrent
//                       ssm.* sizes, feed-forward and expert widths), and its tensor table: the
//                       weight bytes when the table is the whole model's (one file), else the
//                       listed file sizes (WeightBasis::FileSize, "estimated from file size");
//   a config.json       a Hugging Face checkpoint's (its text_config when it has one), with the
//                       weights' listed sizes;
//   an artifact         a .ninferno file's text component config (the converter's own spelling of
//                       the same keys) and its tensors' bytes;
//   a device            the CUDA device's total memory, compute capability, driver model (WDDM)
//                       and display, or a named board of core/data/gpu_facts.json (a what-if: its
//                       marketed VRAM through plan_board_total_bytes).
//
// The family (PlanModelFacts::model_type) is the model_type the converted artifact would declare
// (qwen3_5_text, qwen3_5_moe_text, gemma4_text, dense_decoder, moe_decoder, nemotron_h), from the
// GGUF architecture or the checkpoint's architectures[0]; "" when no family serves it.
//
// The state the family's planner lays out (PlanModelFacts::state, offline_bytes) is read from the
// same keys: the full layers' KV heads and widths (one geometry; a model whose full layers differ
// is approximate), the sliding layers' (a ring decoder keeps the full layers' geometry in its
// rings), the recurrent mixers' (GatedDeltaNet: ssm.time_step_rank value heads of
// ssm.inner_size / heads, ssm.group_count key heads of ssm.state_size; Mamba2: heads, head width,
// groups, state), the residual width and the vocabulary (the ids a request may carry are taken as
// the vocabulary: the planner sizes its token counts by the tokenizer's, at most the vocabulary).
// An artifact's DFlash component names its drafter (state.drafter); a separate drafter's config is
// plan_drafter_state_of_config's.
// Pure but for plan_device_of_cuda (the CUDA runtime) and plan_facts_of_artifact (the file).

#include "runtime/engine/plan_dry_run.h"
#include "runtime/engine/prompt_shape.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::convert {
struct GgufFile;
}

namespace ninferno::artifact {
struct Directory;
}

namespace ninferno::spec {
struct RoundFacts;
}

namespace ninferno::product {

// What the configuration choice and the drafter plan read of the target beside the plan facts:
// its layers, experts, weight formats and whether it carries MTP layers of its own.
struct PlanTargetShape {
    std::uint64_t hidden_size = 0, num_hidden_layers = 0, vocab_size = 0;
    int experts = 0, experts_per_token = 0;
    double active_params        = 0;
    double routed_expert_params = 0;
    // A looped schedule (Inkling 2: its core's layers several times a token): the layer visits a
    // token makes beyond one a layer, over the layers. Inkling-2-Mini's 24 layers with 12 of them
    // three times: 1.0. A token then runs its layers' kernels, reads their weights and computes
    // over them that much more than once a layer; the output head once. 0: every layer once.
    double revisit_share = 0;
    // What a prompt's tokens run, all but the last, where the layers at the end read an earlier
    // layer's keys and values (Gemma 4 E2B and E4B): the layers with their own, and the output head
    // as in active_params. A token that nobody reads has nothing left to do behind them
    // (models/gemma4/target.cu last_owner). 0: active_params.
    double prompt_params = 0;
    // A token's attention over the context: heads x (key + value) summed over the full layers
    // (they attend over every earlier token) and over the sliding ones (over at most the window).
    double full_attention_width = 0, sliding_attention_width = 0;
    bool builtin_mtp = false; // MTP / NextN layers in the model (GGUF nextn_predict_layers)
    bool tied_embeddings = false; // the output head shares the input table (no separate rows to read)
    // The untied input table's bytes as stored (a GGUF's token_embd, an artifact's
    // text/token_embedding the output head does not share): a decode step gathers one row of it, so
    // the speed estimate leaves it out of the weights a step reads. 0: unknown or tied.
    std::uint64_t input_table_bytes = 0;
    // A family that runs on another family's decode graph and adds ops of its own to it (Qwen4's
    // text model runs on the Qwen 3.5 executor, models/qwen3_5 config_.qwen4): that family's
    // model_type, whose launch census (choice_constants.h kDecodeLaunches) the step's kernels
    // extend, and the kernels its own ops add a step, counted from its geometry. "": its own.
    std::string decode_graph;
    double added_weight_kernels = 0; // weight-reading kernels a step adds (its own linears)
    double added_small_kernels  = 0; // small kernels a step adds (its own gathers, prepares)
    // The whole-model calls a prefill runs after a prompt's own chunks (the generation prompt's
    // execution boundaries, read from the artifact's frontend: set_prompt_shape_source); each
    // costs a decode step. 0 where no frontend read it (a GGUF or checkpoint not yet converted) and
    // for a family whose calls run over those boundaries (models::family_joins_prefill).
    std::uint32_t prompt_tail_calls = 0;
    // Whether a chat that does not say so thinks (runtime::PromptShape::thinks); true where no
    // frontend read it.
    bool thinks = true;
    // The quantized weight formats, as artifact::format_name spells them where known
    // ("ggml_q4_k", "mxfp4", "nvfp4", "bf16"); empty when unknown.
    std::vector<std::string> weight_formats;
    // The same of the layers' tensors alone (not the input table or the output head, which a
    // vocabulary option may store apart: --vocab q8 on BF16 layers): the routes a step's
    // projections take (choice::weight_class_of).
    std::vector<std::string> layer_formats;
    // Of them, an MoE's linears outside its routed banks (attention, the shared expert, the
    // router): the routes its prefill's dense part takes (product/choice linear_prefill).
    std::vector<std::string> rest_layer_formats;
    // The lineage the registry matches by, in order: a GGUF's general.base_model.0.repo_url
    // org/name, a checkpoint's model card / README base_model entries; empty when none is named.
    std::vector<std::string> base_models;
    // The quantization the weights came from ("Q4_K_M", "UD-Q5_K_XL"): a hub listing's label, an
    // artifact's provenance "quant" (the GGUF file name's, as the converter records it); "" when
    // unknown. The configuration choice prices a quantization by it (its measured accuracy term).
    std::string quant_label;
    // The files those weights are (spec::weights_identity of their SHA-256 digests: a hub
    // listing's, an artifact's recorded base inputs); "" when unknown. A quantization's accuracy
    // term is measured only on the very files the lab measured (#299); a label alone is a proxy.
    std::string weights;
};

struct PlanSourceFacts {
    runtime::PlanModelFacts model;
    PlanTargetShape shape;
    // What a decode round of the file reads (spec/round_cost.h): a whole GGUF's layers, output head
    // and NextN layers by its tensor table, as spec::artifact_round_facts reads its conversion.
    // Null for a part of a split file, a checkpoint and an artifact (a start reads its own).
    std::shared_ptr<const spec::RoundFacts> round_facts;
};

// The family a GGUF architecture converts to ("" when none): qwen35 -> qwen3_5_text, qwen35moe ->
// qwen3_5_moe_text, gemma4 -> gemma4_text, gpt-oss -> moe_decoder, nemotron_h_moe -> nemotron_h,
// the dense architectures (llama, qwen2, qwen3, ...) -> dense_decoder, or moe_decoder when the
// metadata names experts.
[[nodiscard]] std::string plan_model_type_of_gguf(const nlohmann::json& metadata);
// The same for a config.json (architectures[0], else model_type), or an artifact's text config
// (its own model_type).
[[nodiscard]] std::string plan_model_type_of_config(const nlohmann::json& config);

// From a GGUF header (convert::parse_gguf_head). `file_bytes`: every file of the model together
// (the split parts as listed, or the file's size); the weights are the tensor table's bytes when
// the header is the whole model's (no split.count above 1), else `file_bytes` (FileSize).
// PlanTargetShape::prompt_tail_calls is counted from the tokenizer, so only from a header parsed
// with every array.
[[nodiscard]] PlanSourceFacts plan_facts_of_gguf(const convert::GgufFile& head,
                                                 std::uint64_t file_bytes);
// The same from the metadata alone (ninferno-ui keeps it as JSON): weights `file_bytes`, FileSize.
[[nodiscard]] PlanSourceFacts plan_facts_of_gguf_metadata(const nlohmann::json& metadata,
                                                          std::uint64_t file_bytes);
// From a config.json and the weights' bytes (WeightBasis as the caller knows them).
[[nodiscard]] PlanSourceFacts plan_facts_of_config(const nlohmann::json& config,
                                                   std::uint64_t weight_bytes,
                                                   runtime::WeightBasis basis);

// A checkpoint's bytes by what its conversion does with them, from the names its files' headers
// list. The files' size counted all three for the text model (#2385).
struct CheckpointBytes {
    std::uint64_t text   = 0;
    std::uint64_t head   = 0; // the output head: a copy of the embedding where the two are tied
    std::uint64_t mtp    = 0; // its own MTP layers
    std::uint64_t towers = 0; // the vision and audio encoders: converted under --vision alone

    void add(const std::string& name, std::uint64_t bytes);
};

[[nodiscard]] PlanSourceFacts plan_facts_of_config(const nlohmann::json& config,
                                                   const CheckpointBytes& bytes);
// From a .ninferno artifact: its text config and its tensors (Artifact). Throws
// std::runtime_error when the file is no artifact.
[[nodiscard]] PlanSourceFacts plan_facts_of_artifact(const std::filesystem::path& artifact);

// A subset of the facts an offline plan stands on, as JSON and back: the fields of the plan's
// "source_facts" (ninferno-dry-plan/1) and of tests/fixtures/plan/bench_models.json, which
// tools/plan/bench_models.py writes from it. The model's memory facts and the shape the
// speculation and the configuration choice read (base_model: the first of base_models);
// host_table_bytes only when there is a host table. Not written: the family's state shape and the
// speculation, vision and workspace-query shares, so a plan from these facts sizes its rungs by the
// approximate estimate where serve's own plan of the same recipe uses the family planner. The other
// shape fields stay unset when read.
[[nodiscard]] nlohmann::json plan_facts_json(const PlanSourceFacts& facts);
[[nodiscard]] PlanSourceFacts plan_facts_of_json(const nlohmann::json& j);

// Where a start places the artifact's host table (Qwen4's engram;
// PlanModelFacts::host_table_bytes): options.host_table when given; under Auto, the dry run's
// choice (runtime::dry_run_plan, DryRunPlan::host_table_placement) for options.artifact_path on
// options.device at its free memory now. Auto stays where the artifact has no host table or the
// card cannot be read (the loader then maps the table into pinned host memory).
[[nodiscard]] HostTablePlacement plan_host_table(const EngineOptions& options);
// The Device expert cache a start under expert offload builds, MiB: options.expert_cache_mib under
// ExpertOffload::Fixed; under Auto, the dry run's (DryRunPlan::expert_cache_mib) for
// options.artifact_path on options.device at its free memory now, with options.host_table as
// placed. Throws std::runtime_error where Auto cannot be sized (no artifact, no card facts).
[[nodiscard]] std::uint32_t plan_expert_cache(const EngineOptions& options);
// Under expert offload with a cache of a given size (ExpertOffload::Fixed, as Auto is once it is
// sized), the prefill chunk a start of one request reads prompts at (DECISIONS 339): each prefill
// call copies the experts the cache lacks once, whatever its width. options.prefill_chunk, or the
// widest doubling of it, to kPlanWidestOffloadChunk or the whole context in one call, that costs
// the start nothing else (runtime::plan_width_holds). An explicit chunk stays, and so does that of
// a server for several requests, whose decode a wider call would hold up (#1483).
[[nodiscard]] std::uint32_t plan_expert_chunk(const EngineOptions& options);
// Under expert offload, the routed layers the host cannot pin (DryRunPlan::expert_file_layers,
// #1574): 0 without offload, without the artifact's facts or where every bank pins.
[[nodiscard]] std::uint32_t plan_expert_file_layers(const EngineOptions& options);
// The same from an artifact's directory as read (no file, no prompt tail calls: those are the
// frontend's, plan_facts_of_artifact asks them); `where` names it in an error. Throws
// std::runtime_error when it has no text component.
[[nodiscard]] PlanSourceFacts plan_facts_of_directory(const artifact::Directory& dir,
                                                      const std::string& where);

// Where plan_facts_of_artifact reads an artifact's prompt tail calls (PlanTargetShape): the
// model's frontend lives above this library, so a program that links it registers its reader
// (runtime::prompt_shape) once at start; unset, the count stays 0 and a chat thinks.
using PromptShapeSource =
    std::function<std::optional<runtime::PromptShape>(const std::filesystem::path&)>;
void set_prompt_shape_source(PromptShapeSource source);
// Whether a chat thinks at a start of `artifact`: the server's switch (--no-thinking) where it is
// given, else the artifact's own template (true where nothing reads it). spec::GpuKey::thinks.
[[nodiscard]] bool chats_think(const std::filesystem::path& artifact,
                               std::optional<bool> enable_thinking);

// The same for a GGUF, which plan_facts_of_gguf reads before any conversion: its frontend's files
// rebuilt from the GGUF's metadata (convert::gguf_frontend_resources, what the conversion writes),
// counted by the registered reader (runtime::prompt_shape_of_files); unset, the count stays 0.
struct PromptFrontendFiles {
    std::string tokenizer_json, tokenizer_config_json, chat_template_jinja, generation_config_json;
};

using PromptShapeFilesSource =
    std::function<std::optional<runtime::PromptShape>(const PromptFrontendFiles&)>;
void set_prompt_shape_files_source(PromptShapeFilesSource source);

// A DFlash drafter's state from its config.json (a Qwen artifact's dflash / dflash2 component, or a
// separate drafter's: z-lab's DFlash and DFlash2 checkpoints, a converted gemma4_dflash / dflash
// artifact): its full and sliding layers, window, KV heads and width, and the target features one
// column holds (`target_hidden` x its taps; a drafter whose feature projection is split by tap
// holds the hidden width a prefill column, which its config does not say: the unsplit rows, the
// larger). nullopt: the config names no DFlash drafter.
[[nodiscard]] std::optional<models::DrafterStateShape>
plan_drafter_state_of_config(const nlohmann::json& config, std::uint32_t target_hidden);

// The same model at another quantization of `bytes` (a hub listing's row): the shape kept, the
// weights replaced (basis as given), the bits-per-weight of the rule from the parameter count.
[[nodiscard]] PlanSourceFacts with_weights(PlanSourceFacts facts, std::uint64_t bytes,
                                           runtime::WeightBasis basis);

// Whether the model keeps a table a start places in host memory (PlanModelFacts::
// host_table_bytes): Qwen4's engram, the per-layer token table of Gemma 4 E2B and E4B.
[[nodiscard]] bool has_host_table(const runtime::PlanModelFacts& model);

// Whether this host shares its GPUs through WDDM (native Windows; WSL 2, /dev/dxg).
[[nodiscard]] bool host_paravirtual();

// A named board: a gpu_facts.json row by its name (case and the "NVIDIA "/"GeForce " prefixes
// ignored; "4090" finds "GeForce RTX 4090", the shortest name containing it wins) or PCI id
// ("0x2684"), then optional comma-separated facts: "headless" | "display", "linux" | "wddm". The
// defaults: this host's driver model, and a display under WDDM (the conservative side), none on
// Linux. nullopt with `error` set when nothing matches (the error lists close names).
[[nodiscard]] std::optional<runtime::PlanDeviceFacts> plan_device_of_board(std::string_view spec,
                                                                           std::string* error);

// A CUDA call of plan_device_of_cuda that failed: its message, and whether the card refused for
// want of memory (cudaErrorMemoryAllocation: a busy card with no room for a context), so a caller
// reads the cause from the error code, not from the text (#891).
struct PlanDeviceError : std::runtime_error {
    PlanDeviceError(const std::string& what, bool memory)
        : std::runtime_error(what), out_of_memory(memory) {}

    bool out_of_memory = false;
};

// The CUDA device `device`: its name, total memory, compute capability, WDDM (as the Engine reads
// it), display (the kernel watchdog) and integrated flag; with `measure_free` the free memory now
// (cudaMemGetInfo). Throws PlanDeviceError when a CUDA call fails (std::runtime_error otherwise
// where the device cannot be read).
// `stack_reset`: read the free memory with the CUDA stack limit at 0, as a start does when its
// plan has an automatic axis (runtime::plan_automatic_fit).
[[nodiscard]] runtime::PlanDeviceFacts plan_device_of_cuda(int device, bool measure_free,
                                                           bool stack_reset = true);

// Gives back what reading the CUDA device `device` holds on the card (its context, a tenth of a GiB
// and more), for a process that goes on without it. Nothing of this process may be on the device.
void release_plan_device(int device) noexcept;

// The device from what NVML says (ninferno-ui): total bytes, name, compute capability; the driver
// model this host's; `display` as NVML reports it (nullopt: unknown, taken as driving one under
// WDDM); the PCI product id and the multiprocessors when the caller read them (0: unknown).
[[nodiscard]] runtime::PlanDeviceFacts
plan_device_of_stats(const std::string& name, std::uint64_t total_bytes, int cc_major, int cc_minor,
                     std::optional<bool> display, std::uint32_t pci_device_id = 0, int sms = 0);

} // namespace ninferno::product
