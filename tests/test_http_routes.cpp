#include "serve/http_server.h"
#include "serve/openai_common.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <regex>
#include <string>

namespace {

using Json = nlohmann::json;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;
    using ninferno::serve::api_route_pattern;
    using ninferno::serve::canonical_api_path;

    // An Anthropic SDK given a base URL ending in /v1 adds one more /v1; only that one is removed.
    failures += check(canonical_api_path("/v1/v1/messages") == "/v1/messages" &&
                          canonical_api_path("/v1/v1/models/qwen") == "/v1/models/qwen",
                      "a doubled /v1 prefix must name the /v1 endpoint");
    failures += check(canonical_api_path("/v1/messages") == "/v1/messages" &&
                          canonical_api_path("/v1/v1/v1/messages") == "/v1/v1/messages" &&
                          canonical_api_path("/v1/v1") == "/v1/v1" &&
                          canonical_api_path("/health") == "/health",
                      "only a single doubled /v1 prefix may be removed");

    // Route patterns match under either prefix, keep the endpoint's own captures and match
    // nothing else.
    const std::regex cancel(api_route_pattern(R"(/responses/([^/]+)/cancel)"));
    std::smatch match;
    const std::string doubled = "/v1/v1/responses/resp_1/cancel";
    const std::string single  = "/v1/responses/resp_2/cancel";
    failures +=
        check(std::regex_match(doubled, match, cancel) && match.size() == 2 && match[1] == "resp_1",
              "a doubled route must keep its capture group");
    failures += check(std::regex_match(single, match, cancel) && match[1] == "resp_2",
                      "the single-prefix route must still match");
    const std::regex messages(api_route_pattern("/messages"));
    failures += check(!std::regex_match(std::string("/v1/v1/v1/messages"), messages) &&
                          !std::regex_match(std::string("/v2/messages"), messages),
                      "a route must not match other prefixes");
    failures += check(std::regex_match(std::string("/messages"), messages) &&
                          ninferno::serve::api_endpoint("/chat/completions") == "/chat/completions" &&
                          ninferno::serve::api_endpoint("/v1/v1/chat/completions") ==
                              "/chat/completions",
                      "the endpoints also answer without /v1 (llama.cpp-style base URLs)");
    {
        httplib::Request unknown;
        unknown.method = "GET";
        unknown.path   = "/v1/nothing";
        httplib::Response unknown_response;
        unknown_response.status = 404;
        const auto handled = ninferno::serve::handle_unrendered_http_error(
            ninferno::serve::ServeOptions{}, unknown, unknown_response);
        failures += check(handled == httplib::Server::HandlerResponse::Handled &&
                              Json::parse(unknown_response.body).at("error").at("code") ==
                                  "not_found",
                          "an unknown path answers a JSON 404");
    }

    {
        httplib::Request slow;
        slow.method = "POST";
        slow.path   = "/v1/chat/completions";
        slow.set_header("Content-Length", "100");
        httplib::Response slow_response;
        slow_response.status = 408;
        const auto handled   = ninferno::serve::handle_unrendered_http_error(
            ninferno::serve::ServeOptions{}, slow, slow_response);
        failures += check(handled == httplib::Server::HandlerResponse::Handled &&
                              !slow_response.keep_alive_after_error &&
                              Json::parse(slow_response.body).at("error").at("code") ==
                                  "request_body_too_slow",
                          "a request body cut off for arriving too slowly answers a JSON 408");
    }

    // Errors on a doubled path keep the envelope and request-id header of the endpoint it names.
    ninferno::serve::ServeOptions options;
    httplib::Request missing_messages;
    missing_messages.path = "/v1/v1/messages/missing";
    httplib::Response missing_response;
    missing_response.status = 404;
    const auto missing_result =
        ninferno::serve::handle_unrendered_http_error(options, missing_messages, missing_response);
    failures += check(missing_result == httplib::Server::HandlerResponse::Handled &&
                          !missing_response.body.empty() &&
                          Json::parse(missing_response.body).at("type") == "error" &&
                          missing_response.has_header("request-id") &&
                          !missing_response.has_header("x-request-id"),
                      "a doubled Anthropic path must keep the Anthropic error envelope");
    httplib::Request oversized_responses;
    oversized_responses.path = "/v1/v1/responses";
    httplib::Response oversized_response;
    oversized_response.status   = 413;
    const auto oversized_result = ninferno::serve::handle_unrendered_http_error(
        options, oversized_responses, oversized_response);
    failures += check(oversized_result == httplib::Server::HandlerResponse::Handled &&
                          Json::parse(oversized_response.body).at("error").at("code") ==
                              "request_too_large" &&
                          oversized_response.has_header("x-request-id"),
                      "a doubled OpenAI path must keep the OpenAI error envelope");

    // /metrics speaks Prometheus text under llama.cpp's names; /props carries context and slots.
    ninferno::RuntimeStats stats;
    stats.computed_prefill_tokens = 7;
    stats.committed_decode_tokens = 11;
    stats.decode_rounds           = 4;
    stats.decode_row_rounds       = 6;
    stats.waiting_requests        = 2;
    stats.materializing_requests  = 5;
    ninferno::ModelMetadata fingerprinted;
    fingerprinted.decision_fingerprint = "nf1-0123456789abcdef";
    fingerprinted.decision_manifest    = "nm1-fedcba9876543210";
    fingerprinted.device_pci_bus_id    = "0000:01:00.0";
    fingerprinted.device_uuid          = "GPU-00112233-4455-6677-8899-aabbccddeeff";
    const std::string metrics = ninferno::serve::make_prometheus_metrics(stats, 3, fingerprinted);
    failures += check(
        metrics.find("# TYPE ninferno_decision_fingerprint_info gauge\n"
                     "ninferno_decision_fingerprint_info{fingerprint=\"nf1-0123456789abcdef\","
                     "manifest=\"nm1-fedcba9876543210\",schema=\"ninferno-fingerprint/1\"} 1\n") !=
                std::string::npos &&
            ninferno::serve::make_prometheus_metrics(stats, 3, ninferno::ModelMetadata{})
                    .find("ninferno_decision_fingerprint_info") == std::string::npos,
        "/metrics must carry the decision fingerprint as an info gauge when there is one");
    const std::string identified = ninferno::serve::make_prometheus_metrics(
        stats, 3, ninferno::ModelMetadata{}, 0.0,
        ninferno::serve::ServerProcess{"serve-4242-1762190000500000", 1762190000500000});
    failures += check(
        identified.find("# TYPE ninferno_server_info gauge\n"
                        "ninferno_server_info{server_instance_id=\"serve-4242-1762190000500000\"} "
                        "1\n") != std::string::npos &&
            identified.find("# TYPE process_start_time_seconds gauge\n"
                            "process_start_time_seconds 1762190000.5\n") != std::string::npos &&
            metrics.find("ninferno_server_info") == std::string::npos,
        "/metrics must name the server process and its start time when given");
    ninferno::RuntimeStats troubled;
    troubled.engine_resets = 2;
    const std::string trouble =
        ninferno::serve::make_prometheus_metrics(troubled, 1, ninferno::ModelMetadata{}, 7.25);
    failures += check(trouble.find("# TYPE ninferno_engine_resets_total counter\n"
                                   "ninferno_engine_resets_total 2\n") != std::string::npos &&
                          trouble.find("ninferno_engine_seconds_without_progress 7.25\n") !=
                              std::string::npos &&
                          metrics.find("ninferno_engine_resets_total 0\n") != std::string::npos,
                      "/metrics must count the engine's resets and tell how long it has hung");
    const Json models = Json::parse(ninferno::serve::make_models_list("m", 0, 4096, fingerprinted));
    failures += check(
        models.at("data").at(0).at("meta").at("decision_fingerprint") == "nf1-0123456789abcdef" &&
            models.at("data").at(0).at("meta").at("decision_manifest") == "nm1-fedcba9876543210",
        "/v1/models meta must carry the decision fingerprint and manifest");
    // The plan ladder's rung: meta.plan_level and meta.plan, absent without a ladder.
    ninferno::ModelMetadata planned = fingerprinted;
    planned.plan.rung               = 17;
    planned.plan.rungs              = 158;
    planned.plan.selected_rung      = 17;
    planned.plan.reserve            = "kept";
    planned.plan.chosen.max_context = 142912;
    planned.plan.chosen.kv_tokens   = 142912;
    planned.plan.chosen.step        = "context";
    planned.plan.free_bytes         = 5ULL << 30;
    planned.plan.advice             = {"0.10 GiB more free memory would serve rung 16"};
    const Json planned_models =
        Json::parse(ninferno::serve::make_models_list("m", 0, 142912, planned));
    const Json& plan_meta = planned_models.at("data").at(0).at("meta");
    failures += check(plan_meta.at("plan_level") == 17 && plan_meta.at("plan").at("rungs") == 158 &&
                          plan_meta.at("plan").at("max_context") == 142912 &&
                          plan_meta.at("plan").at("reserve") == "kept" &&
                          plan_meta.at("plan").at("free_bytes") == (5ULL << 30) &&
                          plan_meta.at("plan").at("advice").size() == 1 &&
                          !models.at("data").at(0).at("meta").contains("plan_level"),
                      "/v1/models meta must carry the plan rung (and only with a ladder)");
    failures +=
        check(models.at("data").at(0).at("meta").at("device_pci_bus_id") == "0000:01:00.0" &&
                  models.at("data").at(0).at("meta").at("device_uuid") ==
                      "GPU-00112233-4455-6677-8899-aabbccddeeff",
              "/v1/models meta must name the board beside the fingerprint");
    failures +=
        check(metrics.find("# TYPE llamacpp:prompt_tokens_total counter\n"
                           "llamacpp:prompt_tokens_total 7\n") != std::string::npos &&
                  metrics.find("\nllamacpp:tokens_predicted_total 11\n") != std::string::npos &&
                  metrics.find("\nllamacpp:n_busy_slots_per_decode 1.5\n") != std::string::npos &&
                  metrics.find("\nllamacpp:requests_deferred 2\n") != std::string::npos &&
                  metrics.find("\nninferno_http_active_requests 3\n") != std::string::npos &&
                  metrics.find("\nninferno_requests_materializing 5\n") != std::string::npos,
              "/metrics must expose the llama.cpp counters in Prometheus text");
    // The expert offload cache's series only with a cache.
    failures += check(metrics.find("ninferno_expert_cache") == std::string::npos,
                      "/metrics must not carry expert cache series without --expert-offload");
    ninferno::RuntimeStats offloaded    = stats;
    offloaded.expert_cache              = true;
    offloaded.expert_cache_slots        = 1200;
    offloaded.expert_cache_staged_calls = 40;
    offloaded.expert_cache_call_experts = 400;
    offloaded.expert_cache_pcie_experts = 60;
    offloaded.expert_cache_cpu_experts  = 8;
    offloaded.expert_cache_prefill_pcie_experts = 900;
    offloaded.expert_cache_drafter_staged_calls = 10;
    offloaded.expert_cache_drafter_call_experts = 80;
    offloaded.expert_cache_drafter_pcie_experts = 24;
    offloaded.weight_walk_gave_up               = 3;
    const std::string offload_metrics =
        ninferno::serve::make_prometheus_metrics(offloaded, 0, ninferno::ModelMetadata{});
    failures +=
        check(offload_metrics.find("# TYPE ninferno_expert_cache_slots gauge\n"
                                   "ninferno_expert_cache_slots 1200\n") != std::string::npos &&
                  offload_metrics.find(
                      "\nninferno_expert_cache_staged_calls_total{phase=\"decode\"} 40\n") !=
                      std::string::npos &&
                  offload_metrics.find(
                      "\nninferno_expert_cache_call_experts_total{phase=\"decode\"} 400\n") !=
                      std::string::npos &&
                  offload_metrics.find(
                      "\nninferno_expert_cache_pcie_experts_total{phase=\"decode\"} 60\n") !=
                      std::string::npos &&
                  offload_metrics.find(
                      "\nninferno_expert_cache_cpu_experts_total{phase=\"decode\"} 8\n") !=
                      std::string::npos &&
                  offload_metrics.find("\nninferno_expert_cache_drafter_calls_total 10\n") !=
                      std::string::npos &&
                  offload_metrics.find("\nninferno_expert_cache_drafter_call_experts_total 80\n") !=
                      std::string::npos &&
                  offload_metrics.find("\nninferno_expert_cache_drafter_pcie_experts_total 24\n") !=
                      std::string::npos,
              "/metrics must carry the expert cache's slots and counters with --expert-offload");
    failures += check(
        metrics.find("\nninferno_weight_walk_gave_up_total 0\n") != std::string::npos &&
            offload_metrics.find("\nninferno_weight_walk_gave_up_total 3\n") != std::string::npos,
        "/metrics must count the companions that gave up");
    failures += check(offload_metrics.find(
                          "\nninferno_expert_cache_pcie_experts_total{phase=\"prefill\"} 900\n") !=
                          std::string::npos,
                      "/metrics must carry the prefill calls' counters apart from decode's");
    // A cache the plan gave no slots still stages every call: its series stay.
    ninferno::RuntimeStats no_slots = offloaded;
    no_slots.expert_cache_slots     = 0;
    failures +=
        check(ninferno::serve::make_prometheus_metrics(no_slots, 0, ninferno::ModelMetadata{})
                      .find("\nninferno_expert_cache_slots 0\n") != std::string::npos,
              "/metrics must carry a zero-slot expert cache's series");
    const Json props =
        Json::parse(ninferno::serve::make_props("m", 4096, 2, ninferno::ModelMetadata{}));
    failures += check(props.at("default_generation_settings").at("n_ctx") == 4096 &&
                          props.at("total_slots") == 2,
                      "/props must carry n_ctx and total_slots");

    if (failures == 0) { std::cout << "http routes: ok\n"; }
    return failures == 0 ? 0 : 1;
}
