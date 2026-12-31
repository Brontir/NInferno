#include "serve/operational_log.h"
#include "serve/plan_report.h"
#include "serve/request_log.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <unistd.h>

namespace {

using namespace ninferno::serve;
using Json = nlohmann::json;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;

    bool protected_artifact_rejected = false;
    try {
        JsonlRequestLog unsafe("same-path.ninferno", "same-path.ninferno");
    } catch (const std::invalid_argument&) { protected_artifact_rejected = true; }
    failures += check(protected_artifact_rejected,
                      "request log accepted the model artifact as its output path");

    ServeOptions options;
    options.artifact_path                  = "/models/qwen3_6_27b.ninferno";
    options.host                           = "127.0.0.1";
    options.port                           = 8123;
    options.api_key                        = "must-not-appear";
    options.model_id_override              = "deployment-alias";
    options.request_log_jsonl              = "requests.jsonl";
    options.max_context                    = 262144;
    options.kv_capacity                    = ninferno::KvCapacityPolicy::explicit_capacity(524288);
    options.prefill_chunk                  = 1024;
    options.log_stats_interval_ms          = 2500;
    options.kv_cache                       = ninferno::KvCacheStorage::Fp8E4M3Row256;
    options.speculative.backend            = ninferno::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens       = 3;
    options.speculative.proposal_head      = ninferno::ProposalHead::Optimized;
    options.enable_vision                  = false;
    options.allow_prefix_reuse             = true;
    options.preserve_thinking              = true;
    options.default_thinking_budget        = 512;
    options.sampling_overrides.temperature = 0.6F;
    options.startup_argv = {"ninferno-serve", options.artifact_path, "--api-key", "<redacted>"};

    ninferno::EngineOptions engine_options;
    engine_options.artifact_path                                   = options.artifact_path;
    engine_options.device                                          = options.device;
    engine_options.max_context                                     = options.max_context;
    engine_options.max_concurrency                                 = 2;
    engine_options.max_pending_requests                            = options.max_pending_requests;
    engine_options.pending_timeout_ms                              = options.pending_timeout_ms;
    engine_options.prefill_chunk                                   = options.prefill_chunk;
    engine_options.kv_cache                                        = *options.kv_cache;
    engine_options.speculative                                     = options.speculative;
    engine_options.enable_vision                                   = options.enable_vision;
    engine_options.use_cuda_graph                                  = options.use_cuda_graph;
    engine_options.context_cache.device_state_slots                = 2;
    engine_options.context_cache.host_state_slots                  = 3;
    engine_options.context_cache.host_kv_capacity_bytes            = 64ULL << 20;
    engine_options.context_cache.max_private_continuations         = 4;
    engine_options.context_cache.max_shared_prefixes               = 2;
    engine_options.context_cache.max_long_anchors_per_continuation = 2;

    const ninferno::ModelSamplingDefaults sampling_defaults{
        .thinking     = {.temperature = 1.0F, .top_k = 20, .top_p = 0.95F},
        .non_thinking = {.temperature = 0.7F, .top_k = 20, .top_p = 0.8F, .presence_penalty = 1.5F},
    };

    ninferno::LoadSummary load;
    load.architecture         = "Qwen3_5ForCausalLM";
    load.model_name           = "qwen3.6-27b";
    load.weight_formats       = {"q4_g64_fp16", "q8_g32_fp16"};
    load.load_seconds         = 1.234567890123;
    load.upload_seconds       = 0.345678901234;
    load.artifact_bytes_read  = 1000;
    load.host_to_device_bytes = 900;
    load.peak_staging_bytes   = 128;
    load.device_object_count  = 42;
    load.host_object_count    = 6;
    load.context_cost         = {
                .transfer_source   = ninferno::ContextCostPresetSource::External,
                .prefill_source    = ninferno::ContextCostPresetSource::CompiledDefault,
                .gpu_class         = "gb202:170sm",
                .machine           = "own gb202:170sm",
                .prefill_signature = "example-prefill-signature",
                .preset_path       = "local-costs.json",
    };

    ninferno::MemorySummary memory;
    memory.max_context                 = 262144;
    memory.kv_capacity_mode            = ninferno::KvCapacityMode::Explicit;
    memory.kv_capacity                 = 524288;
    memory.kv_capacity_page_groups     = 8192;
    memory.kv_capacity_max_page_groups = 16384;
    memory.kv_cache                    = ninferno::KvCacheStorage::Fp8E4M3Row256;
    memory.weights.capacity_bytes      = 100;
    memory.sequence.capacity_bytes     = 200;
    memory.workspace.capacity_bytes    = 500;
    memory.vision_workspace            = ninferno::VisionWorkspaceMemorySummary{
                   .aggregate_prompt_tokens = 32768,
                   .max_item_tokens         = 16384,
                   .general_capacity_bytes  = 300,
                   .encode_peak_bytes       = 400,
                   .handoff_offset_bytes    = 300,
                   .handoff_capacity_bytes  = 200,
                   .handoff_active_bytes    = 0,
                   .handoff_peak_bytes      = 150,
    };
    memory.minimum_runtime_reservation_bytes = 1300;
    memory.kv_capacity_increment_bytes       = 100;
    memory.runtime_reservation_bytes         = 1600;
    memory.available_after_weights_bytes     = 1700;
    memory.available_after_startup_bytes     = 180;
    memory.planned_slack_bytes               = 100;
    memory.cuda_graph_allowance_bytes        = 600;
    memory.kv_payload_bytes                  = 400;
    memory.host_state_capacity_slots         = 3;
    memory.host_state_occupied_slots         = 1;
    memory.host_kv_capacity_bytes            = 64ULL << 20;
    memory.host_kv_occupied_bytes            = 8ULL << 20;
    memory.pinned_host_bytes                 = 9ULL << 20;
    memory.pinned_host_large_bytes           = 6ULL << 20;
    memory.kernel_warm_up                    = true;
    memory.kernel_warm_up_prefill_widths     = 1024;
    memory.kernel_warm_up_widths_run         = {1, 2, 48, 49, 1024};
    memory.kernel_warm_up_graph_passes       = 1;
    memory.kernel_warm_up_lasting_bytes      = 24ULL << 20;
    memory.stack_limit_before_bytes          = 1024;
    memory.stack_limit_bytes                 = 2048;
    memory.stack_limit_source                = "a prefill of 17 tokens";

    ServerLogEnvironment environment;
    environment.device                    = 0;
    environment.gpu_name                  = "NVIDIA GeForce RTX 5090";
    environment.gpu_pci_bus_id            = "0000:01:00.0";
    environment.gpu_uuid                  = "GPU-00000000-0000-0000-0000-000000000000";
    environment.total_device_memory_bytes = 32000000000ULL;
    environment.compute_capability_major  = 12;
    environment.compute_capability_minor  = 0;
    environment.cuda_compile_version      = "13.1";
    environment.cuda_runtime_version      = "13.1";
    environment.cuda_driver_version       = "13.1";

    const Json server = Json::parse(format_server_start_json(
        "serve-test", 1000, options, engine_options, sampling_defaults, "deployment-alias", load,
        memory, environment, std::uint64_t{123456}));
    failures += check(server.at("artifact_type") == kRequestLogArtifactType,
                      "server record artifact type mismatch");
    failures += check(server.at("schema_version") == kRequestLogSchemaVersion,
                      "server record schema mismatch");
    // Schema 33: environment.gpu_pci_bus_id beside gpu_uuid.
    failures += check(kRequestLogSchemaVersion >= 33 &&
                          server.at("environment").at("gpu_pci_bus_id") == "0000:01:00.0",
                      "schema 33: the GPU's PCI bus id missing");
    // Schema 34: decision.route_evidence beside decision.routes.
    failures +=
        check(kRequestLogSchemaVersion >= 34 && server.at("decision").contains("route_evidence"),
              "schema 34: decision.route_evidence missing");
    // Schema 35: plan.configured_rung, the first rung at the configured prefill chunk (#1483).
    failures +=
        check(kRequestLogSchemaVersion >= 35 && server.at("plan").contains("configured_rung"),
              "schema 35: plan.configured_rung missing");
    failures += check(server.at("event") == "server_start", "server event mismatch");
    failures += check(server.at("server").at("public_model_id") == "deployment-alias",
                      "resolved public model id missing");
    failures += check(server.at("artifact").at("architecture") == "Qwen3_5ForCausalLM",
                      "server target missing");
    failures +=
        check(server.at("artifact").at("formats") == Json::array({"q4_g64_fp16", "q8_g32_fp16"}),
              "server weights id missing");
    failures += check(server.at("artifact").at("size_bytes") == 123456, "artifact size missing");
    failures += check(server.at("engine").at("max_context") == 262144, "max context missing");
    // Schema 30: the plan ladder's rung, as plan_summary_json writes it, in server_start and
    // plan_level in request_start.
    {
        ninferno::MemorySummary laddered      = memory;
        laddered.plan.rung                    = 3;
        laddered.plan.rungs                   = 40;
        laddered.plan.selected_rung           = 2;
        laddered.plan.reserve                 = "kept";
        laddered.plan.chosen.max_context      = 196608;
        laddered.plan.chosen.step             = "context";
        laddered.plan.reserve_limited_context = 262144;
        const Json planned                    = Json::parse(format_server_start_json(
            "serve-test", 1000, options, engine_options, sampling_defaults, "deployment-alias",
            load, laddered, environment, std::uint64_t{123456}));
        const Json& plan                      = planned.at("plan");
        failures += check(kRequestLogSchemaVersion >= 30 && plan.at("rung") == 3 &&
                              plan.at("rungs") == 40 && plan.at("selected_rung") == 2 &&
                              plan.at("reserve") == "kept" &&
                              plan.at("chosen").at("max_context") == 196608 &&
                              plan.at("chosen").at("step") == "context" &&
                              plan.at("reserve_limited_context") == 262144 &&
                              plan.contains("next_shortfall_bytes") &&
                              plan.contains("allowance_bytes") && !plan.contains("ladder"),
                          "schema 30: the server_start plan summary");
    }
    // Schema 28: the decode pacing and maintainer options the server was started with.
    failures += check(kRequestLogSchemaVersion >= 28 &&
                          server.at("engine").at("decode_pacing").at("steps") == "auto" &&
                          server.at("engine").at("decode_pacing").at("wait") == "auto" &&
                          server.at("engine").at("decode_pacing").at("cuda_sync") == "spin" &&
                          server.at("engine").at("maintainer").at("dense_tune") == "off" &&
                          server.at("engine").at("maintainer").at("debug_poison").is_null() &&
                          server.at("engine").at("maintainer").at("drafter_registry") == "",
                      "schema 28: decode pacing or maintainer options missing");
    failures += check(server.at("engine").at("kv_capacity") == 524288, "KV capacity missing");
    failures += check(server.at("engine").at("kv_capacity_mode") == "explicit" &&
                          server.at("engine").at("kv_capacity_page_groups") == 8192 &&
                          server.at("engine").at("kv_capacity_max_page_groups") == 16384,
                      "KV capacity resolution metadata missing");
    failures +=
        check(server.at("engine").at("log_stats_interval_ms") == 2500, "stats interval missing");
    failures += check(server.at("server").at("request_log_jsonl") == "requests.jsonl",
                      "request log path missing");
    failures += check(server.at("server").at("default_thinking_budget") == 512,
                      "server thinking budget missing");
    failures += check(server.at("server").at("answer_room").is_boolean(),
                      "schema 32: server answer_room missing");
    failures += check(server.at("engine").at("kv_cache") == "fp8-e4m3-row256", "KV type missing");
    // The Gemma 4 / dense rows of an sm_75..88 build hold int8 codes in the same layout (#991).
    memory.kv_rows_int8             = true;
    engine_options.sliding_kv_cache = ninferno::KvCacheStorage::Fp8E4M3Row256;
    const Json int8_rows_server     = Json::parse(format_server_start_json(
        "serve-test", 1000, options, engine_options, sampling_defaults, "deployment-alias", load,
        memory, environment, std::uint64_t{123456}));
    failures += check(int8_rows_server.at("engine").at("kv_cache") == "int8-row256",
                      "int8 one-byte rows not named");
    failures += check(int8_rows_server.at("engine").at("sliding_kv_cache") == "int8-row256",
                      "the sliding rings' int8 one-byte rows not named");
    memory.kv_rows_int8             = false;
    engine_options.sliding_kv_cache = ninferno::KvCacheStorage::BFloat16;
    options.kv_cache        = ninferno::KvCacheStorage::Nvfp4Group16;
    engine_options.kv_cache = *options.kv_cache;
    memory.kv_cache         = *options.kv_cache;
    const Json nvfp4_server = Json::parse(format_server_start_json(
        "serve-test", 1000, options, engine_options, sampling_defaults, "deployment-alias", load,
        memory, environment, std::uint64_t{123456}));
    failures +=
        check(nvfp4_server.at("engine").at("kv_cache") == "nvfp4", "NVFP4 KV report name missing");
    options.kv_cache        = ninferno::KvCacheStorage::Fp8KeyNvfp4Value;
    engine_options.kv_cache = *options.kv_cache;
    memory.kv_cache         = *options.kv_cache;
    const Json k8v4_server  = Json::parse(format_server_start_json(
        "serve-test", 1000, options, engine_options, sampling_defaults, "deployment-alias", load,
        memory, environment, std::uint64_t{123456}));
    failures +=
        check(k8v4_server.at("engine").at("kv_cache") == "k8v4", "K8V4 KV report name missing");
    failures += check(server.at("engine").at("vision") == false, "Vision state missing");
    failures += check(server.at("engine").at("speculative_backend") == "mtp",
                      "speculative backend missing");
    failures +=
        check(server.at("engine").at("proposal_head") == "optimized", "proposal head missing");
    failures += check(
        server.at("engine").at("context_cost").at("transfer_source") == "external" &&
            server.at("engine").at("context_cost").at("prefill_source") == "compiled-default" &&
            server.at("engine").at("context_cost").at("gpu_class") == "gb202:170sm" &&
            server.at("engine").at("context_cost").at("machine") == "own gb202:170sm" &&
            server.at("engine").at("context_cost").at("preset_path") == "local-costs.json",
        "resolved context-cost layers missing");
    failures += check(server.at("engine").at("prefix_reuse") == true, "prefix-reuse state missing");
    failures += check(server.at("engine").at("activations") == "fast" ||
                          server.at("engine").at("activations") == "exact",
                      "activation mode missing");
    failures += check(
        server.at("engine").at("context_cache").at("device_state_slots") == 2 &&
            server.at("engine").at("context_cache").at("total_device_state_slots") == 4 &&
            server.at("engine").at("context_cache").at("host_state_slots") == 3 &&
            server.at("engine").at("context_cache").at("host_kv_capacity_bytes") == (64ULL << 20) &&
            server.at("engine").at("context_cache").at("max_private_continuations") == 4 &&
            server.at("engine").at("context_cache").at("max_shared_prefixes") == 2,
        "resolved context-cache configuration missing");
    failures += check(server.at("server").at("default_preserve_thinking") == true,
                      "server preserve-thinking default missing");
    failures +=
        check(server.at("sampling_defaults").at("thinking").at("temperature") == 1.0 &&
                  server.at("sampling_defaults").at("non_thinking").at("presence_penalty") == 1.5,
              "registered mode-specific sampling defaults missing");
    failures += check(
        server.at("sampling_defaults").at("server_overrides").at("temperature").get<float>() ==
                0.6F &&
            server.at("sampling_defaults").at("server_overrides").at("top_p").is_null(),
        "server sampling overrides lost omission state");
    failures += check(server.at("environment").at("gpu_name") == "NVIDIA GeForce RTX 5090",
                      "GPU name missing");
    failures += check(server.at("environment").at("gpu_pci_bus_id") == "0000:01:00.0",
                      "GPU PCI bus id missing");
    failures +=
        check(server.at("memory").at("workspace").at("capacity_bytes") == 500 &&
                  server.at("memory").at("vision_workspace").at("general_capacity_bytes") == 300 &&
                  server.at("memory").at("vision_workspace").at("handoff_capacity_bytes") == 200 &&
                  server.at("memory").at("vision_workspace").at("handoff_peak_bytes") == 150,
              "Vision workspace layout missing");
    failures += check(server.at("memory").at("cuda_graph_allowance_bytes") == 600,
                      "CUDA Graph allowance missing");
    failures += check(server.at("memory").at("kernel_warm_up").at("ran") == true &&
                          server.at("memory").at("kernel_warm_up").at("prefill_widths") == 1024 &&
                          server.at("memory").at("kernel_warm_up").at("widths_run") ==
                              Json::array({1, 2, 48, 49, 1024}) &&
                          server.at("memory").at("kernel_warm_up").at("graph_passes") == 1 &&
                          server.at("memory").at("kernel_warm_up").at("lasting_bytes") ==
                              (24ULL << 20) &&
                          server.at("memory").at("kernel_warm_up").at("stack_limit_bytes") ==
                              2048 &&
                          server.at("memory").at("kernel_warm_up").at("stack_limit_source") ==
                              "a prefill of 17 tokens",
                      "kernel warm-up missing");
    failures += check(server.at("memory").at("runtime_reservation_bytes") == 1600 &&
                          server.at("memory").at("available_after_weights_bytes") == 1700 &&
                          server.at("memory").at("available_after_startup_bytes") == 180 &&
                          server.at("memory").at("kv_capacity_headroom_bytes") == 0 &&
                          server.at("memory").at("planned_slack_bytes") == 100,
                      "adaptive KV memory ledger missing");
    failures += check(server.at("memory").at("host_state_capacity_slots") == 3 &&
                          server.at("memory").at("host_state_occupied_slots") == 1 &&
                          server.at("memory").at("host_kv_capacity_bytes") == (64ULL << 20) &&
                          server.at("memory").at("host_kv_occupied_bytes") == (8ULL << 20),
                      "Host context-cache memory ledger missing");
    failures += check(server.at("memory").at("pinned_host_bytes") == (9ULL << 20) &&
                          server.at("memory").at("pinned_host_large_bytes") == (6ULL << 20),
                      "page-locked host memory missing");
    failures += check(server.dump().find("must-not-appear") == std::string::npos,
                      "server JSON leaked the API key");
    failures += check(server.at("argv").at(3) == "<redacted>",
                      "server argv did not retain the redaction marker");

    GenerationRequest request;
    request.max_tokens = 4096;
    request.messages.resize(2);
    request.messages.front().content.push_back(ContentPart{.kind = ContentKind::Image});

    PreparedRequest prepared;
    prepared.enable_thinking                           = true;
    prepared.thinking_budget                           = 256;
    prepared.reasoning_effort                          = ninferno::ReasoningEffort::XHigh;
    prepared.preserve_thinking                         = true;
    prepared.sampling.temperature                      = 0.6F;
    prepared.sampling.top_p                            = 0.95F;
    prepared.sampling.top_k                            = 20;
    prepared.sampling.min_p                            = 0.0F;
    prepared.sampling.presence_penalty                 = 1.0F;
    prepared.sampling.logit_bias = {ninferno::LogitBias{.token = 12, .bias = -100.0F}};
    prepared.sampling.frequency_penalty                = 0.0F;
    prepared.sampling.seed                             = 7632647173703958409ULL;
    prepared.acquisition_seconds                       = 0.004;
    prepared.preparation.seconds                       = 0.12;
    prepared.preparation.media_preprocess_seconds      = 0.08;
    prepared.preparation.media_preprocess_work_seconds = 0.31;
    prepared.preparation.tokenize_seconds              = 0.02;
    prepared.preparation.media_items                   = 1;
    prepared.preparation.media_cache_misses            = 1;
    prepared.preparation.built_patch_bytes             = 49152;

    const RequestLogMetadata metadata{
        .model                             = "qwen3.6-27b",
        .stream                            = false,
        .output_tokens_explicit            = true,
        .preserve_thinking_semantic_change = true,
    };
    const RequestLogContext context =
        make_request_log_context(7, "openai_chat_completions", request, metadata, prepared);
    const OperationalRecord pretty_start = render_request_start(context);
    failures += check(
        pretty_start.message ==
            "req#7 started | openai-chat non-stream | 2 messages | max output 4,096 | thinking "
            "xhigh, budget 256 | media 1, prepared 120 ms | preserve thinking",
        "pretty request-start record mismatch");
    RequestLogContext with_http_id = context;
    with_http_id.http_request_id   = "req-client-1";
    failures += check(render_request_start(with_http_id)
                          .message.starts_with("req#7 started | openai-chat non-stream | request "),
                      "the request-start record names the response's request id");
    RequestLogContext default_thinking = context;
    default_thinking.requested_reasoning_effort.reset();
    default_thinking.thinking_budget.reset();
    const std::string default_thinking_start = render_request_start(default_thinking).message;
    failures +=
        check(default_thinking_start.find("thinking template default") != std::string::npos &&
                  default_thinking_start.find("unresolved") == std::string::npos,
              "default thinking state leaks an internal resolution detail");
    // An effort the chat template refused: the level the prompt was written with, no warning.
    RequestLogContext moved             = context;
    moved.requested_reasoning_effort    = ninferno::ReasoningEffort::Max;
    moved.effort_taken                  = ninferno::ReasoningEffort::XHigh;
    const OperationalRecord moved_start = render_request_start(moved);
    const Json moved_json = Json::parse(format_request_start_json("serve-test", 2000, moved));
    failures += check(moved_start.message.find("| thinking max (runs as xhigh), budget 256 |") !=
                              std::string::npos &&
                          moved_start.severity == OperationalSeverity::Info &&
                          moved_json.at("request").at("requested_reasoning_effort") == "max" &&
                          moved_json.at("request").at("effort_taken") == "xhigh" &&
                          Json::parse(format_request_start_json("serve-test", 2000, context))
                              .at("request")
                              .at("effort_taken")
                              .is_null(),
                      "the level a refused effort ran at is missing from the request's records");
    RequestLogContext noted = context;
    noted.notes             = {"reasoning Item rs_1 without reasoning_text left out of the prompt"};
    const OperationalRecord noted_start = render_request_start(noted);
    const Json noted_json = Json::parse(format_request_start_json("serve-test", 2000, noted));
    failures += check(noted_start.severity == OperationalSeverity::Warning &&
                          noted_start.message.ends_with(
                              " | reasoning Item rs_1 without reasoning_text left out of the "
                              "prompt") &&
                          noted_json.at("request").at("notes") == Json::array({noted.notes[0]}) &&
                          pretty_start.severity == OperationalSeverity::Info,
                      "request notes are not a warning on the start line and in the record");
    const Json started = Json::parse(format_request_start_json("serve-test", 2000, context));
    failures +=
        check(started.at("request").at("request_id") == 7, "request id missing from start record");
    {
        RequestLogContext laddered = context;
        laddered.plan_level        = 12;
        failures += check(Json::parse(format_request_start_json("serve-test", 2000, laddered))
                                  .at("request")
                                  .at("plan_level") == 12,
                          "the plan ladder's rung is missing from the request record");
    }
    failures += check(started.at("request").at("requested_output_tokens") == 4096,
                      "request output budget missing");
    failures += check(started.at("request").at("enable_thinking") == true,
                      "resolved thinking mode missing");
    failures += check(started.at("request").at("thinking_budget") == 256,
                      "resolved thinking budget missing");
    failures += check(started.at("request").at("requested_reasoning_effort") == "xhigh" &&
                          !started.at("request").contains("resolved_reasoning_effort"),
                      "requested and resolved reasoning effort are not distinguished");
    failures += check(started.at("request").at("preserve_thinking") == true &&
                          started.at("request").at("preserve_thinking_semantic_change") == true,
                      "resolved preserve-thinking metadata missing");
    failures += check(started.at("request").at("sampling").at("seed") == 7632647173703958409ULL,
                      "resolved seed missing");
    failures += check(started.at("request").at("sampling").at("logit_bias") ==
                          Json{{"12", -100.0}},
                      "the request's logit_bias is missing from its record");
    failures += check(started.at("request").at("media_item_count") == 1 &&
                          started.at("preparation_seconds").at("acquisition") == 0.004 &&
                          started.at("preparation_seconds").at("media_preprocess_work") == 0.31 &&
                          started.at("preparation_seconds").at("tokenize") == 0.02 &&
                          started.at("preparation_seconds").at("cache_misses") == 1,
                      "request-scoped media preparation diagnostics missing");

    ApiError preparation_error;
    preparation_error.status                          = 400;
    preparation_error.type                            = "invalid_request_error";
    preparation_error.param                           = "messages";
    preparation_error.code                            = "context_length_exceeded";
    preparation_error.message                         = "sentinel-client-value\nsecond-record";
    GenerationRequest rejected_request                = request;
    rejected_request.reasoning_effort                 = ninferno::ReasoningEffort::High;
    const RequestRejectionLogContext rejected_context = make_request_rejection_log_context(
        8, "anthropic_messages", rejected_request, metadata, preparation_error);
    const Json rejected =
        Json::parse(format_request_rejected_json("serve-test", 2500, rejected_context));
    failures +=
        check(rejected.at("event") == "request_rejected" && rejected.at("phase") == "prepare",
              "preparation rejection event or phase mismatch");
    failures += check(rejected.at("request").at("request_id") == 8 &&
                          rejected.at("request").at("media_item_count") == 1 &&
                          rejected.at("request").at("message_count") == 2,
                      "preparation rejection request shape missing");
    failures += check(rejected.at("request").at("requested_reasoning_effort") == "high" &&
                          !rejected.at("request").contains("resolved_reasoning_effort"),
                      "rejection log fabricated a resolved reasoning effort");
    failures += check(rejected.at("error").at("status") == 400 &&
                          rejected.at("error").at("code") == "context_length_exceeded" &&
                          rejected.at("error").at("param") == "messages" &&
                          rejected.at("error").at("message") == preparation_error.message,
                      "preparation rejection API error missing");
    const OperationalRecord client_rejection = render_request_rejected(rejected_context);
    failures += check(
        client_rejection.severity == OperationalSeverity::Info &&
            client_rejection.message.find("req#8 rejected during prepare") != std::string::npos &&
            client_rejection.message.find("context length exceeded") != std::string::npos &&
            client_rejection.message.find("sentinel-client-value") == std::string::npos &&
            client_rejection.message.find('\n') == std::string::npos,
        "operational rejection severity or client-data policy mismatch");
    RequestRejectionLogContext overload_context = rejected_context;
    overload_context.error.status               = 429;
    overload_context.error.code                 = "server_overloaded";
    failures +=
        check(render_request_rejected(overload_context).severity == OperationalSeverity::Warning,
              "operational overload rejection is not warning severity");

    GenerationOutcome outcome;
    outcome.prompt_tokens                   = 401;
    outcome.completion_tokens               = 1024;
    outcome.finish_reason                   = ninferno::FinishReason::OutputLimit;
    outcome.metrics.prepare_seconds         = 0.1234567890123;
    outcome.metrics.ttft_seconds            = 0.3580246791357;
    outcome.metrics.vision_seconds          = 0.0;
    outcome.metrics.prefill_seconds         = 0.2345678901234;
    outcome.metrics.decode_seconds          = 5.3456789012345;
    outcome.metrics.total_seconds           = 5.7037035803702;
    outcome.metrics.prefix_cache_hit_tokens = 101;
    outcome.metrics.prefix_reuse_path       = ninferno::PrefixReusePath::PrivateTurnClosure;
    outcome.metrics.engine_timing           = {
                  .queue_wait_seconds                   = 0.001,
                  .engine_boundary_exposed_seconds      = 0.001,
                  .program_submit_exposed_seconds       = 0.002,
                  .program_post_exposed_seconds         = 0.003,
                  .engine_commit_output_exposed_seconds = 0.004,
                  .engine_maintenance_exposed_seconds   = 0.005,
                  .device_wait_exposed_seconds          = 0.3,
                  .decode_host_exposed_seconds          = 0.01,
                  .decode_device_wait_exposed_seconds   = 0.2,
                  .prefill_units                        = 4,
                  .decode_rounds                        = 2,
                  .control_units                        = 1,
    };
    outcome.metrics.speculative_backend               = ninferno::SpeculativeBackend::Mtp;
    outcome.metrics.speculative_draft_window          = 3;
    outcome.metrics.speculative_rounds                = 300;
    outcome.metrics.speculative_draft_tokens          = 900;
    outcome.metrics.speculative_accepted_tokens       = 720;
    outcome.metrics.speculative_fallback_steps        = 2;
    outcome.metrics.speculative_accepted_per_position = {290, 240, 190};
    outcome.metrics.materialization                   = {
                          .predicted_now_ns           = 200000,
                          .predicted_future_loss_ns   = 50000,
                          .predicted_total_ns         = 250000,
                          .targets_evaluated          = 7,
                          .projection_work            = 31,
                          .planning_elapsed_ns        = 9000,
                          .search_elapsed_ns          = 6000,
                          .stop_reason                = ninferno::MaterializationStopReason::QueueExhausted,
                          .budget_exhausted           = false,
                          .selected_degradation_units = 2,
                          .selected_maximal_fallback  = false,
                          .initial_predicted_total_ns = 500000,
                          .first_improvement_ns       = 2000,
                          .incumbent_improvements     = 2,
                          .search_work                = 42,
                          .search_granted_units       = 8000,
                          .planning_units             = 9100,
                          .search_units               = 7600,
                          .search_renewals            = 1,
                          .search_discovery_used      = true,
    };
    outcome.thinking = ninferno::ThinkingBudgetStats{.configured_budget     = 256,
                                                   .model_thinking_tokens = 256,
                                                   .injected_tokens       = 19,
                                                   .applied               = true};

    // One DFlash round its step's declared mask time ran without drafts. Only DFlash rounds count
    // it; the record serializes it whatever this fixture's backend (MTP).
    outcome.metrics.speculative_constraint_fallback_steps = 1;

    const Json done = Json::parse(format_request_done_json("serve-test", 3000, context, outcome));
    failures += check(done.at("materialization").at("initial_predicted_total_ns") == 500000 &&
                          done.at("materialization").at("first_improvement_ns") == 2000 &&
                          done.at("materialization").at("search_granted_units") == 8000 &&
                          done.at("materialization").at("search_renewals") == 1 &&
                          done.at("materialization").at("search_discovery_used") == true,
                      "materialization search quality or cumulative budget diagnostics missing");
    // Since schema 26 the planning budgets are counted in work units, not nanoseconds.
    failures +=
        check(kRequestLogSchemaVersion >= 26 &&
                  std::string_view(ninferno::materialization_stop_reason_name(
                      ninferno::MaterializationStopReason::PlanningBudget)) == "planning_budget" &&
                  done.at("materialization").at("planning_units") == 9100 &&
                  done.at("materialization").at("search_units") == 7600 &&
                  !done.at("materialization").contains("search_granted_ns") &&
                  !done.at("materialization").contains("search_overshoot_ns"),
              "schema 26: search_granted_units and planning_budget replace the "
              "nanosecond budget keys");
    failures +=
        check(done.at("result").at("finish_reason") == "output_limit", "finish reason missing");
    failures += check(done.at("result").at("prompt_tokens") == 401, "prompt tokens missing");
    failures += check(done.at("result").at("computed_prefill_tokens") == 300,
                      "computed prefill tokens missing");
    failures += check(done.at("result").at("prefix_reuse_path") == "private_turn_closure",
                      "prefix reuse path missing");
    failures += check(done.at("result").at("thinking_budget") == 256 &&
                          done.at("result").at("model_thinking_tokens") == 256 &&
                          done.at("result").at("thinking_control_tokens") == 19 &&
                          done.at("result").at("thinking_control_applied") == true,
                      "thinking-control result accounting missing");
    // Schema 32: whether the thinking budget was the answer room (thinking closes at 3/4 of the
    // request's output limit) rather than the request's or the server's own budget.
    failures += check(kRequestLogSchemaVersion >= 32 &&
                          done.at("result").at("thinking_budget_answer_room").is_boolean(),
                      "schema 32: thinking_budget_answer_room missing");
    failures +=
        check(done.at("result").at("tool_call_parse").at("marker_seen") == false &&
                  done.at("result").at("tool_call_parse").at("structured_call_count") == 0 &&
                  done.at("result").at("tool_call_parse").at("empty_arguments_omitted") == 0 &&
                  done.at("result").at("tool_call_parse").at("schema_mismatch_arguments") == 0 &&
                  done.at("result").at("tool_call_parse").at("repeated_parameters") == 0 &&
                  done.at("result").at("tool_call_parse").at("recovered_from_reasoning") == false &&
                  done.at("result").at("tool_call_parse").at("cut_calls_dropped") == 0 &&
                  done.at("result").at("tool_call_parse").at("fallback_reason") == "none",
              "default tool-call parse diagnostics missing");
    outcome.metrics.prefix_reuse_path = ninferno::PrefixReusePath::PrivateResponseReplay;
    const Json response_restore =
        Json::parse(format_request_done_json("serve-test", 3001, context, outcome));
    failures +=
        check(response_restore.at("result").at("prefix_reuse_path") == "private_response_replay",
              "response checkpoint reuse path missing");
    failures += check(done.at("timings_seconds").at("decode").get<double>() ==
                          outcome.metrics.decode_seconds,
                      "decode time lost precision");
    failures +=
        check(done.at("timings_seconds").at("ttft").get<double>() == outcome.metrics.ttft_seconds,
              "TTFT missing or lost precision");
    failures += check(done.at("speculative").at("backend") == "mtp", "speculative backend missing");
    failures +=
        check(done.at("speculative").at("draft_window") == 3, "speculative draft window missing");
    failures += check(done.at("speculative").at("fallback_steps") == 2,
                      "speculative fallback count missing");
    // Schema 31: the rounds a constrained request verified without drafts because its step's
    // declared mask time filled the masks before the launch.
    failures += check(kRequestLogSchemaVersion >= 31 &&
                          done.at("speculative").at("constraint_fallback_steps") == 1,
                      "schema 31: constraint_fallback_steps missing");
    failures +=
        check(done.at("speculative").at("accepted_per_position") == Json::array({290, 240, 190}),
              "speculative position counts missing");
    failures += check(done.at("speculative").at("fallback") == "none" &&
                          done.at("speculative").at("context_plain") == false &&
                          !done.at("speculative").contains("config"),
                      "a request without a speculation fallback must log fallback none");
    {
        // The 19 tokens that closed the thinking were not decoded (#2329).
        GenerationOutcome closed      = outcome;
        closed.completion_tokens      = 120;
        closed.metrics.decode_seconds = 1.0;
        const std::string line        = render_request_done(context, closed).message;
        failures +=
            check(line.find(" | decode 100") != std::string::npos,
                  ("the operational line's rate must count decoded tokens: " + line).c_str());
    }
    {
        GenerationOutcome plain                 = outcome;
        plain.metrics.speculative_config        = "plain";
        plain.metrics.speculative_selection     = "fixed";
        plain.metrics.speculative_reason        = "--spec-select fixed";
        plain.metrics.speculative_context_plain = true;
        plain.metrics.speculative_fallback = speculation_fallback(plain.metrics, "fit_fallback");
        const Json logged =
            Json::parse(format_request_done_json("serve-test", 3002, context, plain));
        failures += check(logged.at("speculative").at("fallback") == "context_plain" &&
                              logged.at("speculative").at("context_plain") == true &&
                              logged.at("speculative").at("selection") == "fixed",
                          "a context-bound plain request must log fallback context_plain");
        failures += check(
            render_request_done(context, plain)
                    .message.find(" | plain (fixed) | mtp accepted 720/900 (80.0%) | fallback "
                                  "context_plain") != std::string::npos,
            "the operational line must name the speculation fallback");
    }
    {
        // The first fallback that applies, else the server's own since startup.
        GenerationMetrics m;
        failures += check(speculation_fallback(m, "") == "none" &&
                              speculation_fallback(m, "none") == "none" &&
                              speculation_fallback(m, "startup_plain") == "startup_plain",
                          "no request fallback: the startup one");
        m.speculative_step_downs = 1;
        failures += check(speculation_fallback(m, "fit_fallback") == "step_down",
                          "a step-down outranks the startup fallback");
        m.speculative_watchdog_tripped = true;
        failures += check(speculation_fallback(m, "none") == "watchdog_plain",
                          "a watchdog trip to plain outranks its step-downs");
        m.speculative_load_plain = true;
        failures += check(speculation_fallback(m, "none") == "load_plain",
                          "a load bound of 0 outranks the watchdog");
        m.speculative_context_plain = true;
        failures += check(speculation_fallback(m, "none") == "context_plain",
                          "the context bound outranks every other fallback");
    }
    failures += check(done.at("materialization").at("predicted_total_ns") == 250000 &&
                          done.at("materialization").at("targets_evaluated") == 7 &&
                          done.at("materialization").at("stop_reason") == "queue_exhausted" &&
                          !done.at("materialization").contains("model_optimal") &&
                          !done.at("materialization").contains("absolute_bound_gap_ns"),
                      "request-owned materialization diagnostics missing");
    failures += check(
        done.at("engine_timing").at("queue_wait_seconds") == 0.001 &&
            std::abs(done.at("engine_timing").at("host_exposed_seconds").at("total").get<double>() -
                     0.015) < 1.0e-15 &&
            done.at("engine_timing").at("decode").at("rounds") == 2 &&
            done.at("engine_timing").at("units").at("prefill") == 4,
        "request Engine timing exposure is incomplete");

    const OperationalRecord pretty_done = render_request_done(context, outcome);
    failures += check(
        pretty_done.message ==
            "req#7 done | openai-chat | output limit | prompt 401 | output 1,024 | cache 101 "
            "(25.2%, response replay) | TTFT 358 ms | total 5.7s | prefill 1.28k tok/s | "
            "decode 191.4 tok/s | mtp accepted 720/900 (80.0%) | thinking 256/256, control 19",
        "pretty request-done record mismatch");

    GenerationOutcome normalized_tool_outcome = outcome;
    normalized_tool_outcome.tool_calls.push_back(
        ninferno::GeneratedToolCall{.name = "Edit", .arguments_json = R"({"file_path":"x"})"});
    normalized_tool_outcome.tool_call_parse = {
        .marker_seen               = true,
        .structured_call_count     = 1,
        .empty_arguments_omitted   = 1,
        .schema_mismatch_arguments = 2,
        .repeated_parameters       = 1,
        .fallback_reason           = ninferno::ToolCallParseFallbackReason::None,
        .recovered_from_reasoning  = true,
    };
    failures += check(render_request_done(context, normalized_tool_outcome)
                          .message.starts_with("req#7 done | openai-chat | tool calls 1, output "
                                               "limit | prompt 401"),
                      "a turn the output limit cut shows the cut beside its tool calls");
    GenerationOutcome finished_tool_outcome = normalized_tool_outcome;
    finished_tool_outcome.finish_reason     = ninferno::FinishReason::StopToken;
    failures += check(render_request_done(context, finished_tool_outcome)
                          .message.starts_with("req#7 done | openai-chat | tool calls 1 | prompt"),
                      "a finished turn shows its tool calls alone");
    const Json normalized_tool_done =
        Json::parse(format_request_done_json("serve-test", 3002, context, normalized_tool_outcome));
    failures += check(
        normalized_tool_done.at("result").at("tool_call_count") == 1 &&
            normalized_tool_done.at("result").at("tool_call_parse").at("structured_call_count") ==
                1 &&
            normalized_tool_done.at("result").at("tool_call_parse").at("empty_arguments_omitted") ==
                1 &&
            normalized_tool_done.at("result")
                    .at("tool_call_parse")
                    .at("schema_mismatch_arguments") == 2 &&
            normalized_tool_done.at("result").at("tool_call_parse").at("repeated_parameters") ==
                1 &&
            normalized_tool_done.at("result")
                    .at("tool_call_parse")
                    .at("recovered_from_reasoning") == true &&
            normalized_tool_done.at("result").at("tool_call_parse").at("fallback_reason") ==
                "none" &&
            !render_tool_call_fallback(context, normalized_tool_outcome),
        "successful tool-call normalization diagnostics are incomplete or noisy");

    GenerationOutcome fallback_outcome = outcome;
    fallback_outcome.tool_call_parse   = {
          .marker_seen               = true,
          .structured_call_count     = 0,
          .empty_arguments_omitted   = 0,
          .schema_mismatch_arguments = 0,
          .fallback_reason           = ninferno::ToolCallParseFallbackReason::DuplicateParameter,
    };
    const Json fallback_done =
        Json::parse(format_request_done_json("serve-test", 3003, context, fallback_outcome));
    failures += check(fallback_done.at("result").at("tool_call_parse").at("marker_seen") &&
                          fallback_done.at("result").at("tool_call_parse").at("fallback_reason") ==
                              "duplicate_parameter",
                      "tool-call text fallback diagnostics missing from JSONL");
    const std::optional<OperationalRecord> fallback_warning =
        render_tool_call_fallback(context, fallback_outcome);
    failures += check(
        fallback_warning && fallback_warning->severity == OperationalSeverity::Warning &&
            fallback_warning->message == "req#7 tool markup returned as text | duplicate parameter",
        "tool-call text fallback warning is absent or exposes raw content");

    const Json error =
        Json::parse(format_request_error_json("serve-test", 4000, context, "generation failed"));
    failures += check(error.at("event") == "request_error", "request error event mismatch");
    failures += check(error.at("error").at("message") == "generation failed",
                      "request error message missing");

    const OperationalRecord internal_failure = render_request_failure(
        context,
        make_internal_request_failure(RequestFailurePhase::Generation, "sentinel-internal-detail"));
    failures +=
        check(internal_failure.severity == OperationalSeverity::Error &&
                  internal_failure.message.find("sentinel-internal-detail") == std::string::npos,
              "operational internal failure severity or data policy mismatch");
    const OperationalRecord disconnected = render_request_failure(
        context, make_client_disconnected_failure(RequestFailurePhase::Transport));
    failures += check(disconnected.severity == OperationalSeverity::Info &&
                          disconnected.message.find("req#7 cancelled during transport") !=
                              std::string::npos,
                      "client disconnect is not an informational cancellation");

    ThroughputReport throughput;
    throughput.interval_seconds                         = 2.0;
    throughput.computed_prefill_tokens                  = 100;
    throughput.committed_decode_tokens                  = 40;
    throughput.decode_rounds                            = 10;
    throughput.decode_row_rounds                        = 18;
    throughput.previous.root_selections                 = 2;
    throughput.previous.state_h2d_bytes                 = 100;
    throughput.current.running_requests                 = 2;
    throughput.current.prefilling_requests              = 1;
    throughput.current.decode_ready_requests            = 1;
    throughput.current.waiting_requests                 = 3;
    throughput.current.materializing_requests           = 1;
    throughput.current.capture_pending_requests         = 1;
    throughput.current.terminal_pending_requests        = 1;
    throughput.current.root_selections                  = 3;
    throughput.current.state_h2d_count                  = 1;
    throughput.current.state_h2d_bytes                  = 132;
    throughput.current.state_h2d_seconds                = 0.25;
    throughput.current.device_state_occupied_slots      = 3;
    throughput.current.host_state_occupied_slots        = 1;
    throughput.current.last_selected_frontier_tokens    = 64;
    throughput.current.pressure_spill_pages             = 4;
    throughput.current.pressure_private_owners_degraded = 1;
    throughput.current.pressure_checkpoints_dropped     = 1;
    throughput.current.pressure_searches                = 1;
    throughput.previous.capture_targets_assessed        = 10;
    throughput.current.capture_searches                 = 2;
    throughput.current.capture_targets_assessed         = 40;
    throughput.current.capture_search_ns                = 600000;
    throughput.current.capture_search_max_ns            = 450000;
    throughput.current.host_work                        = {
                               .engine_boundary_ns            = 1000000,
                               .program_submit_ns             = 2000000,
                               .program_post_ns               = 3000000,
                               .engine_commit_output_ns       = 4000000,
                               .engine_maintenance_ns         = 5000000,
                               .device_wait_ns                = 300000000,
                               .decode_host_ns                = 10000000,
                               .decode_device_wait_ns         = 200000000,
                               .prefill_host_ns               = 3000000,
                               .prefill_device_wait_ns        = 50000000,
                               .control_host_ns               = 2000000,
                               .control_device_wait_ns        = 50000000,
                               .prefill_units                 = 4,
                               .control_units                 = 1,
                               .admission_policy_ns           = 1000000,
                               .context_progress_ns           = 2000000,
                               .stats_publication_ns          = 250000,
                               .admission_policy_invocations  = 2,
                               .context_progress_invocations  = 4,
                               .stats_publication_invocations = 5,
    };
    const std::string pretty_throughput = render_throughput(throughput).message;
    failures +=
        check(pretty_throughput ==
                  "throughput | 2.0s | prefill 50.0 tok/s (100 tok) | decode 20.0 tok/s (40 tok) | "
                  "running 2 (prefill 1, decode-ready 1) | waiting 3 | materializing 1 | "
                  "capture-pending 1 | terminal-pending 1 | batch 1.80 | host 0.8% (15.0 ms)",
              "pretty throughput record mismatch");
    ThroughputReport single_decode;
    single_decode.interval_seconds                     = 5.000168;
    single_decode.committed_decode_tokens              = 1025;
    single_decode.decode_rounds                        = 1025;
    single_decode.decode_row_rounds                    = 1025;
    single_decode.current.running_requests             = 1;
    single_decode.current.decode_ready_requests        = 1;
    single_decode.current.host_work.engine_boundary_ns = 69'241'000;
    const std::string single_decode_pretty             = render_throughput(single_decode).message;
    failures += check(
        single_decode_pretty ==
                "throughput | 5.0s | decode 205.0 tok/s (1,025 tok) | running 1 (decode-ready 1) | "
                "batch 1.00 | host 1.4% (69.2 ms)" &&
            single_decode_pretty.find("prefill") == std::string::npos &&
            single_decode_pretty.find("waiting") == std::string::npos,
        "single-request pretty throughput is noisy or incomplete");
    // One line for the interval in which a graph's companion gives up for the first time.
    failures += check(!render_companions_gave_up(throughput), "no companion gave up");
    ThroughputReport given_up                    = throughput;
    given_up.previous.weight_walk_gave_up        = 1;
    given_up.previous.weight_walk_gave_up_graphs = 1;
    given_up.current.weight_walk_gave_up         = 3;
    given_up.current.weight_walk_gave_up_graphs  = 2;
    const auto gave_up                           = render_companions_gave_up(given_up);
    failures += check(gave_up && gave_up->message ==
                                     "weight walk | the companion of a decode graph gave up: a "
                                     "round took 70 ms or waited for it (2 graph(s), 3 round(s) so "
                                     "far)",
                      "a companion that gave up must be told of");
    given_up.previous.weight_walk_gave_up_graphs = 2;
    failures += check(!render_companions_gave_up(given_up), "and once a graph");
    const Json throughput_json =
        Json::parse(format_throughput_json("serve-test", 5000, throughput));
    failures += check(throughput_json.at("event") == "throughput", "throughput event mismatch");
    const Json& capture_search = throughput_json.at("context_cache").at("capture_search");
    failures += check(capture_search.at("decisions") == 2 && capture_search.at("targets") == 30 &&
                          capture_search.at("elapsed_ns") == 600000 &&
                          capture_search.at("max_decision_ns_since_start") == 450000,
                      "capture search calibration counters missing");
    failures += check(throughput_json.at("tokens").at("computed_prefill") == 100 &&
                          throughput_json.at("tokens").at("committed_decode") == 40,
                      "throughput token deltas mismatch");
    failures += check(throughput_json.at("decode_batch").at("average_size") == 1.8,
                      "throughput batch average mismatch");
    failures += check(throughput_json.at("scheduler").at("materializing") == 1 &&
                          throughput_json.at("scheduler").at("capture_pending") == 1 &&
                          throughput_json.at("scheduler").at("terminal_pending") == 1,
                      "context scheduler gauges missing");
    failures += check(
        std::abs(throughput_json.at("host_work").at("elapsed_seconds").at("total").get<double>() -
                 0.015) < 1.0e-15 &&
            std::abs(throughput_json.at("host_work").at("device_wait_seconds").get<double>() -
                     0.3) < 1.0e-15 &&
            std::abs(throughput_json.at("host_work")
                         .at("decode_host_microseconds_per_round")
                         .get<double>() -
                     1000.0) < 1.0e-12 &&
            std::abs(throughput_json.at("host_work")
                         .at("decode_device_wait_microseconds_per_round")
                         .get<double>() -
                     20000.0) < 1.0e-12 &&
            std::abs(throughput_json.at("host_work")
                         .at("detail_microseconds_per_invocation")
                         .at("stats_publication")
                         .get<double>() -
                     50.0) < 1.0e-12,
        "throughput Host work deltas or normalization are incorrect");

    ThroughputReport zero_rounds;
    const Json zero_rounds_json =
        Json::parse(format_throughput_json("serve-test", 5001, zero_rounds));
    failures += check(
        zero_rounds_json.at("decode_batch").at("average_size").is_null() &&
            zero_rounds_json.at("host_work").at("decode_host_microseconds_per_round").is_null() &&
            zero_rounds_json.at("host_work")
                .at("detail_microseconds_per_invocation")
                .at("admission_policy")
                .is_null(),
        "zero Host-work denominators must serialize as null");
    failures += check(
        throughput_json.at("context_cache").at("selections").at("root") == 1 &&
            throughput_json.at("context_cache").at("state_transfers").at("h2d").at("bytes") == 32 &&
            throughput_json.at("context_cache").at("occupancy").at("device_state_slots") == 3 &&
            throughput_json.at("context_cache").at("pressure").at("spill_pages") == 4 &&
            throughput_json.at("context_cache").at("pressure").at("private_owners_degraded") == 1 &&
            !throughput_json.at("context_cache").contains("last_materialization"),
        "context-cache throughput statistics missing or not interval-scoped");

    const std::filesystem::path log_path =
        std::filesystem::temp_directory_path() /
        ("ninferno-request-log-test-" + std::to_string(static_cast<long long>(::getpid())) +
         ".jsonl");
    std::filesystem::remove(log_path);
    {
        JsonlRequestLog writer(log_path.string());
        writer.write_request_start(context);
    }
    {
        JsonlRequestLog writer(log_path.string());
        writer.write_request_rejected(rejected_context);
        writer.write_request_error(context, "generation failed");
    }
    std::ifstream input(log_path);
    std::string first_line;
    std::string second_line;
    std::string third_line;
    std::string extra_line;
    std::getline(input, first_line);
    std::getline(input, second_line);
    std::getline(input, third_line);
    std::getline(input, extra_line);
    failures += check(!first_line.empty() && !second_line.empty() && !third_line.empty() &&
                          extra_line.empty(),
                      "JSONL writer did not append exactly one flushed line per event");
    if (!first_line.empty() && !second_line.empty() && !third_line.empty()) {
        failures += check(Json::parse(first_line).at("event") == "request_start",
                          "first appended event mismatch");
        failures += check(Json::parse(second_line).at("event") == "request_rejected",
                          "second appended event mismatch");
        failures += check(Json::parse(third_line).at("event") == "request_error",
                          "third appended event mismatch");
    }
    input.close();
    std::filesystem::remove(log_path);

    // The start line of an automatic KV pool short of every slot's full context (an explicit
    // --max-context, several slots): its tokens of the whole-page pool it aimed for, which is
    // more than C x ctx when the context is not a whole number of 64-token pages.
    {
        ninferno::MemorySummary pool;
        pool.kv_capacity_mode              = ninferno::KvCapacityMode::Automatic;
        pool.max_context                   = 2048;
        pool.kv_capacity_page_groups       = 100;
        pool.kv_capacity_max_page_groups   = 128;
        pool.kv_capacity                   = 100 * 64;
        pool.available_after_weights_bytes = 1ULL << 30;
        const auto aligned                 = render_kv_shortfall(pool, 4);
        failures += check(aligned && aligned->severity == OperationalSeverity::Info &&
                              aligned->message.starts_with(
                                  "capacity | KV 6,400 of 8,192 tokens (auto: --max-concurrency 4 "
                                  "x --max-context 2,048 does not fit the ") &&
                              aligned->message.ends_with("a request waits while the pool is full"),
                          "KV shortfall line of an aligned context");
        // 2,049 tokens take 33 pages (2,112 tokens); 8 slots 264 pages. A pool of 260 pages holds
        // 16,640 tokens, more than 8 x 2,049 = 16,392, but not every slot's pages.
        pool.max_context                 = 2049;
        pool.kv_capacity_page_groups     = 260;
        pool.kv_capacity_max_page_groups = 264;
        pool.kv_capacity                 = 260 * 64;
        const auto rounded               = render_kv_shortfall(pool, 8);
        failures += check(rounded && rounded->message.starts_with(
                                         "capacity | KV 16,640 of 16,896 tokens (auto: "
                                         "--max-concurrency 8 x --max-context 2,049 in whole "
                                         "pages of 64 does not fit the "),
                          "KV shortfall line in whole pages");
        ninferno::MemorySummary full              = pool;
        full.kv_capacity_page_groups            = full.kv_capacity_max_page_groups;
        ninferno::MemorySummary automatic_context = pool;
        automatic_context.max_context_automatic = true;
        ninferno::MemorySummary explicit_pool     = pool;
        explicit_pool.kv_capacity_mode          = ninferno::KvCapacityMode::Explicit;
        failures += check(!render_kv_shortfall(full, 8) &&
                              !render_kv_shortfall(automatic_context, 8) &&
                              !render_kv_shortfall(explicit_pool, 8),
                          "a KV shortfall line for a full pool, an automatic context or an "
                          "explicit --kv-capacity");
    }

    // The host memory that the GPU reads: how much of it lies in large pages, and what small ones
    // cost where they are many. Nothing for the small buffers that every start has.
    {
        ninferno::MemorySummary memory;
        memory.pinned_host_bytes       = std::size_t{22} << 30;
        memory.pinned_host_large_bytes = std::size_t{21} << 30;
        const auto large               = render_host_memory(memory);
        memory.pinned_host_large_bytes = std::size_t{2} << 30;
        const auto small               = render_host_memory(memory);
        memory.pinned_host_bytes       = std::size_t{5} << 20;
        memory.pinned_host_large_bytes = 0;
        failures += check(large && large->message == "host memory | 22.0 GiB page-locked for the "
                                                     "GPU, 21.0 GiB of it in pages of 2 MiB",
                          "host memory line");
        failures += check(small && small->message.ends_with("2.00 GiB of it in pages of 2 MiB; the "
                                                            "GPU may read the rest, in pages of 4 "
                                                            "KiB, more slowly"),
                          "host memory line with small pages");
        failures += check(!render_host_memory(memory), "a host memory line for small buffers");
    }

    // The plan lines: the rung on INFO, a warning only below what the options ask for.
    {
        ninferno::MemorySummary memory;
        ninferno::PlanSummary& plan = memory.plan;
        plan.rung                   = 17;
        plan.rungs                  = 158;
        plan.selected_rung          = 17;
        plan.reserve                = "kept";
        plan.chosen.max_context     = 142912;
        plan.chosen.kv_tokens       = 142912;
        plan.chosen.prefill_chunk   = 1024;
        plan.chosen.step            = "context";
        plan.free_bytes             = 5ULL << 30;
        plan.weight_bytes           = 10ULL << 30;
        plan.next_shortfall_bytes   = 100ULL << 20;
        plan.top_shortfall_bytes    = 4ULL << 30;
        plan.advice                 = {"0.10 GiB more free memory would serve rung 16"};
        const auto automatic        = render_plan(memory, false, 1);
        failures +=
            check(automatic.size() == 1 && automatic[0].severity == OperationalSeverity::Info &&
                      automatic[0].message.starts_with(
                          "plan | rung 17 of 158: 142,912 tokens x 1 context (142,912 KV "
                          "tokens), 0 cached states, chunk 1024 for 1 lane (step "
                          "context, reserve kept) | free 5.00 GiB after 10.00 GiB of "
                          "weights | 0.10 GiB more would serve rung 16, 4.00 GiB the top"),
                  "the plan line of an automatic rung");
        // An asked context below its top rung, a survival rung, the reserve not kept, a rung the
        // warm-up moved: a warning with the advice.
        const auto asked = render_plan(memory, true, 1);
        failures +=
            check(asked.size() == 2 && asked[1].severity == OperationalSeverity::Warning &&
                      asked[1].message.find("0.10 GiB more free memory") != std::string::npos,
                  "an asked context below its top rung does not warn");
        ninferno::MemorySummary moved = memory;
        moved.plan.selected_rung      = 16;
        moved.plan.chosen.survival    = true;
        moved.plan.reserve            = "soft";
        moved.plan.reserve_bytes      = 4ULL << 30;
        const auto warned             = render_plan(moved, false, 1);
        failures +=
            check(warned.size() == 2 && warned[1].severity == OperationalSeverity::Warning &&
                      warned[1].message.find("survival rung") != std::string::npos &&
                      warned[1].message.find("class reserve is not kept") != std::string::npos &&
                      warned[1].message.find("from rung 16 down to rung 17") != std::string::npos,
                  "a survival rung, a soft reserve or a warm-up move does not warn");
        // A warm-up move alone: the declared ladder at work, named on INFO, not a warning.
        ninferno::MemorySummary warm = memory;
        warm.plan.selected_rung      = 16;
        const auto informed          = render_plan(warm, false, 1);
        failures +=
            check(informed.size() == 2 && informed[1].severity == OperationalSeverity::Info &&
                      informed[1].message.find("from rung 16 down to rung 17") != std::string::npos,
                  "a warm-up move alone is not one INFO line");
        warm.plan.selected_rung = 19;
        const auto raised       = render_plan(warm, false, 1);
        failures +=
            check(raised.size() == 2 && raised[1].severity == OperationalSeverity::Info &&
                      raised[1].message.find("took less than") != std::string::npos &&
                      raised[1].message.find("from rung 19 up to rung 17") != std::string::npos,
                  "a move up is not one INFO line");
        // The rung above fits without the desktop reserve: the INFO line says so instead of a
        // shortfall, and a warning names the reserve and the override.
        ninferno::MemorySummary limited      = memory;
        limited.plan.reserve_bytes           = 1ULL << 30;
        limited.plan.base_margin_bytes       = 32ULL << 20;
        limited.plan.reserve_limited_context = 196608;
        limited.plan.advice = {"the 1.00 GiB kept for the Windows desktop limits the context to "
                               "142,912; --max-context 196,608 (or --kv-capacity 196,608) gives it "
                               "up, and the desktop may stall when Windows pages the card out"};
        const auto reserve_lines = render_plan(limited, false, 1);
        failures += check(
            reserve_lines.size() == 2 &&
                reserve_lines[0].message.find("rung 16 fits but for the 1.00 GiB class reserve") !=
                    std::string::npos &&
                reserve_lines[0].message.find("more would serve") == std::string::npos &&
                reserve_lines[1].severity == OperationalSeverity::Warning &&
                reserve_lines[1].message.find("class reserve limits the plan; 196,608 tokens fit "
                                              "without it") != std::string::npos &&
                reserve_lines[1].message.find("--max-context 196,608") != std::string::npos,
            "a plan the class reserve limits does not name the reserve and the override");
        // #1483: rungs 1-2 only widen an MoE's automatic chunk (4096, 2048), rung 3 is the first
        // at the configured 1024. An asked context served at rung 3 gave nothing asked up: no
        // warning; at rung 4 it did.
        ninferno::MemorySummary wide = memory;
        wide.plan.rung               = 3;
        wide.plan.selected_rung      = 3;
        wide.plan.configured_rung    = 3;
        wide.plan.advice             = {};
        const auto at_configured     = render_plan(wide, true, 1);
        failures += check(
            at_configured.size() == 1 && at_configured[0].severity == OperationalSeverity::Info,
            "an asked context at the first rung of the configured chunk does not warn");
        wide.plan.rung          = 4;
        wide.plan.selected_rung = 4;
        const auto below        = render_plan(wide, true, 1);
        failures += check(below.size() == 2 && below[1].severity == OperationalSeverity::Warning &&
                              below[1].message.find("below the top rung") != std::string::npos,
                          "an asked context below the configured chunk's first rung warns");
        failures += check(render_plan(ninferno::MemorySummary{}, false, 1).empty(),
                          "a plan line without a ladder");
        ninferno::PlanSummary regions = plan;
        regions.workspace_regions     = {
            {.op = "L00.gdn.output", .offset = 0, .bytes = 4096},
            {.op = "output_head", .offset = 4096, .bytes = 512, .scratch = true}};
        const Json summary = plan_summary_json(regions, false);
        failures +=
            check(summary.at("rung") == 17 && summary.at("chosen").at("step") == "context" &&
                      !summary.contains("ladder") && !summary.contains("workspace_regions"),
                  "the plan summary JSON (no ladder, no regions: the server_start record keeps "
                  "its schema)");
        // The loaded --plan --json (#940): the chosen rung's prefill regions beside the ladder.
        const Json dry = plan_summary_json(regions, true);
        const Json& r  = dry.at("workspace_regions");
        failures += check(r.is_array() && r.size() == 2 && r[0].at("op") == "L00.gdn.output" &&
                              r[0].at("bytes") == 4096 && r[0].at("scratch") == false &&
                              r[1].at("offset") == 4096 && r[1].at("scratch") == true,
                          "the loaded plan JSON prints the prefill regions");
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
