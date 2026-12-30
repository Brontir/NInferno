#include "core/loopback.h"
#include "product/speculative_options.h"
#include "serve/cache_hint.h"
#include "serve/generation_service.h"
#include "serve/model_source.h"
#include "serve/serve_options.h"
#include "serve/translate.h"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace {

using namespace ninferno::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

ServeOptions parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

} // namespace

int main() {
    int failures = 0;

    // #526: the minimum request-body rate has a default and can be changed or turned off.
    failures +=
        check(parse({"ninferno-serve", "m.ninferno"}).request_body_min_kib_per_sec == 16 &&
                  parse({"ninferno-serve", "m.ninferno", "--request-body-min-kib-per-sec", "64"})
                          .request_body_min_kib_per_sec == 64 &&
                  parse({"ninferno-serve", "m.ninferno", "--request-body-min-kib-per-sec", "0"})
                          .request_body_min_kib_per_sec == 0,
              "--request-body-min-kib-per-sec: default 16, overridable, 0 off");
    // #527: the limit on the values of a request body's JSON has a default and can be changed.
    failures +=
        check(parse({"ninferno-serve", "m.ninferno"}).max_request_json_values ==
                      kDefaultMaxRequestJsonValues &&
                  parse({"ninferno-serve", "m.ninferno", "--max-request-json-values", "5000"})
                          .max_request_json_values == 5000,
              "--max-request-json-values: default, overridable");
    bool zero_values_refused = false;
    try {
        (void)parse({"ninferno-serve", "m.ninferno", "--max-request-json-values", "0"});
    } catch (const std::invalid_argument&) { zero_values_refused = true; }
    failures += check(zero_values_refused, "--max-request-json-values 0 was accepted");

    // #338: a trusted router's cache hint. Off by default; a malformed hint is none.
    failures += check(!parse({"ninferno-serve", "m.ninferno"}).trust_cache_hints &&
                          parse({"ninferno-serve", "m.ninferno", "--trust-cache-hints"}).trust_cache_hints,
                      "--trust-cache-hints: off unless given");
    {
        const auto full = parse_cache_hint(
            "session=0a1b2c; retain=keep; ttl-ms=120000; next=0.93; turns=12.4; gap-ms=8000; "
            "gap-p90-ms=32000; later-field=x");
        failures += check(full && full->session == "0a1b2c" && full->retain == CacheHintRetain::Keep &&
                              full->ttl_ms == 120000 && full->next == 0.93 && full->gap_p90_ms == 32000,
                          "a full hint parses; an unknown field is ignored");
        failures += check(parse_cache_hint("session=6f1c2a3e-7b9d-4e1f-a2b3-c4d5e6f70812; retain=drop") &&
                              parse_cache_hint("session=6f1c2a3e-7b9d-4e1f-a2b3-c4d5e6f70812; retain=drop")->retain ==
                                  CacheHintRetain::Drop,
                          "a UUID session name is a name");
        for (const char* bad : {"", "retain=forever", "session=a b", "session=x/y", "next=1.5", "ttl-ms=-1",
                                "retain", "turns=12abc", "gap-ms=nan", "=drop", "retain=drop; retain=keep"}) {
            failures += check(!parse_cache_hint(bad), "a malformed hint is none");
        }
        const std::string drop = "retain=drop", keep = "session=ab; retain=keep", junk = "retain=x";
        ninferno::ContextCacheHints h;
        failures += check(apply_cache_hint(&drop, false, h) == "none" &&
                              h.retention == ninferno::CacheRetentionHint::Default,
                          "untrusted: nothing granted");
        failures += check(apply_cache_hint(nullptr, true, h) == "none", "no header: none");
        failures += check(apply_cache_hint(&junk, true, h) == "none" &&
                              h.retention == ninferno::CacheRetentionHint::Default,
                          "malformed: none, nothing changes");
        failures += check(apply_cache_hint(&keep, true, h) == "normal" && !h.session_key &&
                              h.retention == ninferno::CacheRetentionHint::Default,
                          "keep without a --cache-keep-tokens budget: normal, no session key");
        // With a budget: keep needs a session and a ttl; the grant names the cache's key.
        const std::string kept = "session=ab; retain=keep; ttl-ms=1500.5";
        std::optional<KeptGrant> grant;
        ninferno::ContextCacheHints k;
        failures += check(apply_cache_hint(&keep, true, 4096, k, &grant) == "normal" && !grant &&
                              !k.session_key,
                          "keep without ttl-ms: normal");
        failures += check(apply_cache_hint(&kept, true, 4096, k, &grant) == "keep" && grant &&
                              grant->session_key == "router:ab" &&
                              grant->ttl == std::chrono::milliseconds(1501) &&
                              k.session_key == "router:ab" &&
                              k.retention == ninferno::CacheRetentionHint::Kept,
                          "keep with a session, a ttl and a budget: kept under the router's key");
        ninferno::ContextCacheHints stored;
        stored.session_key = "resp_1";
        grant.reset();
        failures += check(apply_cache_hint(&kept, true, 4096, stored, &grant) == "normal" && !grant &&
                              stored.session_key == "resp_1" &&
                              stored.retention == ninferno::CacheRetentionHint::Default,
                          "keep on a request with its own session (a stored Response): normal");
        ninferno::ContextCacheHints unstored;
        unstored.update_session_index = false;
        failures += check(apply_cache_hint(&kept, true, 4096, unstored, &grant) == "normal" && !grant &&
                              !unstored.session_key,
                          "keep on a request that does not advance its thread: normal");
        ninferno::ContextCacheHints disposable;
        disposable.retention = ninferno::CacheRetentionHint::Disposable;
        failures += check(apply_cache_hint(&kept, true, 4096, disposable, &grant) == "normal" && !grant &&
                              disposable.retention == ninferno::CacheRetentionHint::Disposable,
                          "keep on a disposable request: normal");
        ninferno::ContextCacheHints untrusted;
        grant.reset();
        failures += check(apply_cache_hint(&kept, false, 4096, untrusted, &grant) == "none" &&
                              !grant && !untrusted.session_key,
                          "untrusted keep: none");
        failures += check(parse({"ninferno-serve", "m.ninferno", "--cache-keep-tokens", "8192"})
                                  .context_cache.kept_tokens == 8192 &&
                              parse({"ninferno-serve", "m.ninferno"}).context_cache.kept_tokens == 0,
                          "--cache-keep-tokens: the kept budget, 0 unless given");
        // The router's report of a turn: a stream's last comment frame, a rendered answer's headers.
        const RouterReport report{"serve-7-1", "private_endpoint", 35279, 17, 0.011, 0.0664};
        failures += check(router_report_frame(report) ==
                              ": ninfer {\"placement\":{\"instance\":\"serve-7-1\",\"reuse_path\":"
                              "\"private_endpoint\",\"reused_prompt_tokens\":35279,"
                              "\"computed_prompt_tokens\":17,\"queue_wait_seconds\":0.011,"
                              "\"prefill_seconds\":0.0664}}\n\n",
                          ("the report frame: " + router_report_frame(report)).c_str());
        const auto headers = router_report_headers(report);
        failures += check(headers.size() == 6 && headers[0].second == "serve-7-1" &&
                              headers[2] == std::pair<std::string, std::string>{"x-ninfer-reused-tokens", "35279"} &&
                              headers[4].second == "11" && headers[5].second == "66",
                          "the report headers");
        KeptSessions sessions;
        const auto t0 = KeptSessions::Clock::time_point{};
        sessions.keep({"a", std::chrono::milliseconds(100)}, t0);
        sessions.keep({"b", std::chrono::milliseconds(300)}, t0);
        sessions.keep({"a", std::chrono::milliseconds(100)}, t0 + std::chrono::milliseconds(150));
        failures += check(sessions.expired(t0 + std::chrono::milliseconds(200)).empty(),
                          "a new turn moves its session's deadline");
        const auto due = sessions.expired(t0 + std::chrono::milliseconds(300));
        failures += check(due.size() == 2 && due[0].session_key == "a" && due[1].session_key == "b" &&
                              due[1].ttl == std::chrono::milliseconds(300) &&
                              sessions.expired(t0 + std::chrono::milliseconds(900)).empty(),
                          "each expired session is handed back once, with its ttl");
        {
            // A turn not yet seen by the cache (preparing, queued, materializing): its thread's
            // deadline moves on while it runs, and its ttl runs from the turn's end.
            auto turn = sessions.begin_turn({"c", std::chrono::milliseconds(100)}, t0);
            failures += check(sessions.expired(t0 + std::chrono::milliseconds(500)).empty(),
                              "a deadline passing while its thread's turn runs moves on");
            turn.reset();
            const auto end = KeptSessions::Clock::now();
            const auto later = sessions.expired(end + std::chrono::milliseconds(200));
            failures += check(sessions.expired(end - std::chrono::milliseconds(1)).empty() &&
                                  later.size() == 1 && later[0].session_key == "c",
                              "a kept thread's ttl runs from the end of its turn");
        }
        {
            // The releaser (#408): a release that hangs (a round that never ends) never stops the
            // caller; a session is queued once; one granted again while it waited is not
            // released; an InFlight one is kept another ttl.
            KeptSessions kept;
            std::mutex m;
            std::condition_variable cv;
            bool hang = true;
            std::vector<std::string> asked;
            KeptReleaser releaser(kept, [&](const std::string& s) {
                std::unique_lock lock(m);
                asked.push_back(s);
                cv.wait(lock, [&] { return !hang; });
                return s == "run" ? ninferno::KeptSessionRelease::InFlight
                                  : ninferno::KeptSessionRelease::Released;
            });
            const auto ms = [](int n) { return std::chrono::milliseconds(n); };
            const auto started = std::chrono::steady_clock::now();
            releaser.submit({{"first", ms(100)}});
            releaser.submit({{"renew", ms(100)}, {"run", ms(100)}, {"renew", ms(100)}});
            failures += check(std::chrono::steady_clock::now() - started < std::chrono::seconds(1),
                              "submit returns while a release hangs");
            kept.keep({"renew", ms(100)}, KeptSessions::Clock::now()); // granted again meanwhile
            {
                std::lock_guard lock(m);
                hang = false;
            }
            cv.notify_all();
            releaser.wait_idle();
            failures += check(asked == std::vector<std::string>{"first", "run"},
                              "queued once each; the session granted again is not released");
            const auto again = kept.expired(KeptSessions::Clock::now() + ms(200));
            failures += check(again.size() == 2 && again[0].session_key == "renew" &&
                                  again[1].session_key == "run",
                              "the in-flight keep holds another ttl, the renewed its own");
        }
        failures += check(apply_cache_hint(&drop, true, h) == "drop" &&
                              h.retention == ninferno::CacheRetentionHint::Disposable,
                          "drop: disposable");
    }

    const ServeOptions version = parse({"ninferno-serve", "--version"});
    failures += check(version.version_requested && !version.help_requested &&
                          version.model_source.empty(),
                      "--version alone is not a version request");
    failures += check(parse({"ninferno-serve", "model.ninferno", "--help"}).help_requested &&
                          parse({"ninferno-serve", "--device", "0", "-h"}).help_requested,
                      "--help or -h after other arguments is not a help request");

    // --plan prints the plan ladder and exits; --json needs it, --prepare-only excludes it.
    {
        const ServeOptions plan = parse({"ninferno-serve", "model.ninferno", "--plan", "--json"});
        const ServeOptions text = parse({"ninferno-serve", "model.ninferno", "--plan"});
        failures += check(plan.plan_only && plan.plan_json && text.plan_only && !text.plan_json &&
                              !parse({"ninferno-serve", "model.ninferno"}).plan_only,
                          "--plan [--json] is not parsed");
        const auto refused = [&](std::vector<std::string> arguments) {
            try {
                (void)parse(std::move(arguments));
            } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        failures +=
            check(refused({"ninferno-serve", "model.ninferno", "--json"}) &&
                      refused({"ninferno-serve", "model.ninferno", "--plan", "--prepare-only"}),
                  "--json without --plan or --plan with --prepare-only is accepted");
        // --plan-idle needs --plan --no-load; --plan-free-now needs --plan-idle and a real card
        // (#891).
        const ServeOptions idle = parse({"ninferno-serve", "model.ninferno", "--plan", "--no-load",
                                         "--plan-idle", "--plan-free-now", "3221225472"});
        failures += check(idle.plan_idle && idle.plan_free_now == 3221225472ULL &&
                              !parse({"ninferno-serve", "model.ninferno"}).plan_free_now,
                          "--plan-idle --plan-free-now is not parsed");
        failures += check(
            refused({"ninferno-serve", "model.ninferno", "--plan", "--plan-idle"}) &&
                refused({"ninferno-serve", "model.ninferno", "--plan", "--no-load",
                         "--plan-free-now", "1024"}) &&
                refused({"ninferno-serve", "model.ninferno", "--plan", "--no-load", "--plan-idle",
                         "--plan-device", "RTX 4090", "--plan-free-now", "1024"}) &&
                refused({"ninferno-serve", "model.ninferno", "--plan", "--no-load", "--plan-idle",
                         "--plan-free-now", "lots"}),
            "--plan-idle without --no-load, or --plan-free-now without --plan-idle, on a named "
            "board or not a number, is accepted");
    }

    // --device: N counts GPUs in PCI bus order; a PCI address or a UUID names one board.
    {
        using Kind = ninferno::DeviceSelector::Kind;
        failures +=
            check(parse({"ninferno-serve", "model.ninferno"}).device_selector.kind == Kind::Default,
                  "--device absent is the default GPU");
        const auto index = parse({"ninferno-serve", "model.ninferno", "--device", "1"});
        failures +=
            check(index.device_selector.kind == Kind::Index && index.device_selector.index == 1,
                  "--device 1 is the second GPU in PCI order");
        const auto pci =
            parse({"ninferno-serve", "model.ninferno", "--device", "pci:0000:41:00.0"});
        failures += check(pci.device_selector.kind == Kind::Pci &&
                              pci.device_selector.address.pci_bus == 0x41,
                          "--device pci:0000:41:00.0 names a PCI address");
        const auto uuid = parse({"ninferno-serve", "model.ninferno", "--device",
                                 "GPU-00112233-4455-6677-8899-AABBCCDDEEFF"});
        failures += check(uuid.device_selector.kind == Kind::Uuid &&
                              uuid.device_selector.address.uuid[15] == 0xFF,
                          "--device GPU-<uuid> names a UUID in either case");
        for (const char* bad : {"-1", "x", "pci:1", "GPU-0011", "1.5", ""}) {
            bool refused = false;
            try {
                (void)parse({"ninferno-serve", "model.ninferno", "--device", bad});
            } catch (const std::invalid_argument&) { refused = true; }
            failures += check(refused, "a malformed --device is refused");
        }
    }

    const ServeOptions defaults = parse({"ninferno-serve", "model.ninferno"});
    failures += check(defaults.allow_prefix_reuse, "prefix reuse is not enabled by default");
    failures +=
        check(!defaults.preserve_thinking, "thinking history is unexpectedly preserved by default");
    failures += check(!defaults.enable_vision, "Vision is not disabled by default");
    failures += check(defaults.request_log_jsonl.empty(),
                      "request JSONL logging is not disabled by default");
    failures += check(defaults.context_cost_presets.empty(),
                      "external context-cost presets are unexpectedly configured by default");
    failures += check(defaults.log_stats_interval_ms == 5000,
                      "periodic throughput interval default mismatch");
    failures += check(defaults.drain_timeout_ms == 60000 && defaults.health_stall_ms == 60000,
                      "drain timeout or health stall threshold default mismatch");
    failures += check(defaults.media_cache_bytes == ninferno::kDefaultMediaCacheBytes &&
                          defaults.media_live_bytes == ninferno::kDefaultMediaLiveBytes &&
                          defaults.media_preprocess_threads == 0,
                      "media preparation resource defaults mismatch");
    failures += check(defaults.max_context == 0 &&
                          defaults.kv_capacity.mode == ninferno::KvCapacityMode::Automatic &&
                          defaults.kv_capacity.explicit_tokens == 0,
                      "default context and KV capacity are not automatic");
    failures += check(defaults.context_cache.host_state_slots == ninferno::kDefaultHostStateSlots &&
                          defaults.context_cache.host_kv_capacity_bytes ==
                              ninferno::kDefaultHostKvCapacityBytes,
                      "Host context-cache defaults mismatch");
    failures += check(defaults.speculative.backend == ninferno::SpeculativeBackend::None,
                      "speculative decoding is not disabled by default");
    // No timing, no alternative route table and no debug aid unless an option asks.
    failures += check(defaults.pacing == ninferno::DecodePacingOptions{} &&
                          defaults.maintainer == ninferno::MaintainerOptions{} &&
                          defaults.drafter_registry.empty(),
                      "pacing or maintainer options are not the defaults");
    {
        const ServeOptions lab = parse({"ninferno-serve",       "model.ninferno",
                                        "--decode-steps",       "8",
                                        "--decode-wait",        "block",
                                        "--cuda-sync",          "yield",
                                        "--route-table",        "t.json",
                                        "--route-dir",          "r",
                                        "--debug-prefill-cuts", "700,64",
                                        "--debug-poison",       "nan",
                                        "--debug-poison-skip",  "kv,state",
                                        "--artifact-io",        "direct",
                                        "--weight-walk",        "off",
                                        "--round-tiles",        "off",
                                        "--start-timing",       "off",
                                        "--drafter-registry",   "reg.json"});
        failures += check(lab.pacing.steps == 8 && lab.pacing.wait == ninferno::DecodeWait::Block &&
                              lab.pacing.cuda_sync == ninferno::CudaSyncSchedule::Yield,
                          "the pacing flags are not read");
        const ninferno::MaintainerOptions& m = lab.maintainer;
        failures += check(m.route_table == "t.json" && m.route_dir == "r" &&
                              m.dense_tune == ninferno::TuneMode::Off &&
                              m.moe_tune == ninferno::TuneMode::Off && m.tune_cache.empty() &&
                              m.debug_prefill_cuts == std::vector<std::uint64_t>{700, 64} &&
                              m.debug_poison == std::uint8_t{0xFF} &&
                              m.debug_poison_skip == std::vector<std::string>{"kv", "state"} &&
                              m.artifact_io == ninferno::ArtifactIo::Direct &&
                              m.weight_walk == ninferno::WeightWalkMode::Off &&
                              m.round_tiles == ninferno::RoundTiles::Off &&
                              m.start_timing == ninferno::TuneMode::Off &&
                              lab.drafter_registry == "reg.json",
                          "the maintainer flags are not read");
        for (const char* bad : {"--decode-steps", "--decode-wait", "--dense-tune", "--debug-poison",
                                "--round-tiles", "--start-timing"}) {
            bool refused = false;
            try {
                (void)parse({"ninferno-serve", "model.ninferno", bad, "x"});
            } catch (const std::invalid_argument&) { refused = true; }
            failures += check(refused, "an invalid pacing or maintainer value is accepted");
        }
        // The lab tuners time kernels on the machine: the server refuses them.
        for (const char* flag : {"--dense-tune", "--moe-tune", "--tune-cache"}) {
            bool refused = false;
            try {
                (void)parse({"ninferno-serve", "model.ninferno", flag, "on"});
            } catch (const std::invalid_argument& error) {
                refused =
                    std::string(error.what()).find("is a lab tuner's option") != std::string::npos;
            }
            failures += check(refused, (std::string("the server accepted ") + flag).c_str());
        }
    }
    failures += check(defaults.response_store_max_records == kDefaultResponseStoreRecords &&
                          defaults.response_store_max_bytes == kDefaultResponseStoreBytes,
                      "Responses store defaults mismatch");
    failures += check(!defaults.model_id_override.has_value(),
                      "model id override is unexpectedly configured by default");
    failures += check(!defaults.default_thinking_budget,
                      "thinking budget is unexpectedly limited by default");
    failures += check(
        !defaults.sampling_overrides.temperature && !defaults.sampling_overrides.top_p &&
            !defaults.sampling_overrides.top_k && !defaults.sampling_overrides.presence_penalty &&
            !defaults.sampling_overrides.frequency_penalty,
        "server defaults unexpectedly override registered model sampling");
    failures += check(resolve_public_model_id(defaults, "artifact-model") == "artifact-model",
                      "artifact model id was not selected by default");

    failures += check(defaults.activations == ninferno::kDefaultActivationMode,
                      "serve activations default is not the product default");
    failures += check(
        parse({"ninferno-serve", "model.ninferno", "--activations", "exact"}).activations ==
                ninferno::ActivationMode::Exact &&
            parse({"ninferno-serve", "model.ninferno", "--activations", "fast"}).activations ==
                ninferno::ActivationMode::Fast,
        "--activations exact|fast");
    bool unknown_activations_rejected = false;
    try {
        (void)parse({"ninferno-serve", "model.ninferno", "--activations", "a4"});
    } catch (const std::invalid_argument&) { unknown_activations_rejected = true; }
    failures += check(unknown_activations_rejected, "--activations accepted an unknown mode");
    failures += check(
        !defaults.sort_tools &&
            parse({"ninferno-serve", "model.ninferno", "--tool-order", "sorted"}).sort_tools &&
            !parse({"ninferno-serve", "model.ninferno", "--tool-order", "request"}).sort_tools,
        "--tool-order request|sorted, request by default");
    failures +=
        check(!defaults.drop_tools_under_none &&
                  parse({"ninferno-serve", "model.ninferno", "--tool-choice-none", "drop-tools"})
                      .drop_tools_under_none &&
                  !parse({"ninferno-serve", "model.ninferno", "--tool-choice-none", "steer"})
                       .drop_tools_under_none,
              "--tool-choice-none steer|drop-tools, steer by default");
    bool unknown_tool_choice_none_rejected = false;
    try {
        (void)parse({"ninferno-serve", "model.ninferno", "--tool-choice-none", "ignore"});
    } catch (const std::invalid_argument&) { unknown_tool_choice_none_rejected = true; }
    failures += check(unknown_tool_choice_none_rejected, "--tool-choice-none accepted a bad mode");
    bool unknown_tool_order_rejected = false;
    try {
        (void)parse({"ninferno-serve", "model.ninferno", "--tool-order", "first-seen"});
    } catch (const std::invalid_argument&) { unknown_tool_order_rejected = true; }
    failures += check(unknown_tool_order_rejected, "--tool-order accepted an unknown order");
    failures += check(serve_usage_text("ninferno-serve").find("--activations exact|fast") !=
                          std::string::npos,
                      "serve help omits --activations");

    const ServeOptions fp8 = parse({"ninferno-serve", "model.ninferno", "--kv-dtype", "fp8"});
    failures += check(fp8.kv_cache == ninferno::KvCacheStorage::Fp8E4M3Row256,
                      "--kv-dtype fp8 did not select row-scaled E4M3 KV");
    const ServeOptions nvfp4 = parse({"ninferno-serve", "model.ninferno", "--kv-dtype", "nvfp4"});
    failures += check(nvfp4.kv_cache == ninferno::KvCacheStorage::Nvfp4Group16,
                      "--kv-dtype nvfp4 did not select group-16 NVFP4 KV");
    const ServeOptions k8v4 = parse({"ninferno-serve", "model.ninferno", "--kv-dtype", "k8v4"});
    failures += check(k8v4.kv_cache == ninferno::KvCacheStorage::Fp8KeyNvfp4Value,
                      "--kv-dtype k8v4 did not select asymmetric K8V4 KV");
    failures += check(k8v4.sliding_kv_cache == ninferno::KvCacheStorage::BFloat16,
                      "the sliding rings are not BF16 by default");
    const ServeOptions rings =
        parse({"ninferno-serve", "model.ninferno", "--sliding-kv-dtype", "fp8"});
    failures += check(rings.sliding_kv_cache == ninferno::KvCacheStorage::Fp8E4M3Row256 &&
                          !rings.kv_cache.has_value(),
                      "--sliding-kv-dtype fp8 did not select FP8 rings alone");
    // Without --kv-dtype, or with auto, the model family chooses the KV storage.
    failures += check(
        !parse({"ninferno-serve", "model.ninferno"}).kv_cache.has_value() &&
            !parse({"ninferno-serve", "model.ninferno", "--kv-dtype", "auto"}).kv_cache.has_value(),
        "the KV storage is not the family's by default and with --kv-dtype auto");
    const ServeOptions bf16 = parse({"ninferno-serve", "model.ninferno", "--kv-dtype", "bf16"});
    failures += check(bf16.kv_cache == ninferno::KvCacheStorage::BFloat16,
                      "--kv-dtype bf16 did not select BF16 KV");
    bool rings_nvfp4_rejected = false;
    try {
        (void)parse({"ninferno-serve", "model.ninferno", "--sliding-kv-dtype", "nvfp4"});
    } catch (const std::invalid_argument&) { rings_nvfp4_rejected = true; }
    failures += check(rings_nvfp4_rejected, "--sliding-kv-dtype accepted nvfp4");
    const std::string kv_help = serve_usage_text("ninferno-serve");
    failures += check(kv_help.find("nvfp4") != std::string::npos &&
                          kv_help.find("k8v4") != std::string::npos,
                      "serve help omits a production KV storage mode");

    const ServeOptions model_alias =
        parse({"ninferno-serve", "model.ninferno", "--model-id", "deployment-alias"});
    failures +=
        check(model_alias.model_id_override == "deployment-alias" &&
                  resolve_public_model_id(model_alias, "artifact-model") == "deployment-alias",
              "explicit model id did not override the artifact identity");

    const ServeOptions context_cost =
        parse({"ninferno-serve", "model.ninferno", "--context-cost-presets", "local-costs.json"});
    failures += check(context_cost.context_cost_presets == "local-costs.json",
                      "--context-cost-presets did not preserve its path");

    const ServeOptions thinking_budget =
        parse({"ninferno-serve", "model.ninferno", "--default-thinking-budget", "37"});
    failures += check(thinking_budget.default_thinking_budget == 37,
                      "--default-thinking-budget did not preserve its positive value");
    bool zero_thinking_budget_rejected = false;
    try {
        (void)parse({"ninferno-serve", "model.ninferno", "--default-thinking-budget", "0"});
    } catch (const std::invalid_argument&) { zero_thinking_budget_rejected = true; }
    failures += check(zero_thinking_budget_rejected, "zero --default-thinking-budget was accepted");

    bool empty_model_id_rejected = false;
    try {
        (void)parse({"ninferno-serve", "model.ninferno", "--model-id", ""});
    } catch (const std::invalid_argument&) { empty_model_id_rejected = true; }
    failures += check(empty_model_id_rejected, "empty --model-id was accepted");

    bool empty_api_key_rejected = false;
    try {
        (void)parse({"ninferno-serve", "model.ninferno", "--api-key", ""});
    } catch (const std::invalid_argument&) { empty_api_key_rejected = true; }
    failures += check(empty_api_key_rejected, "empty --api-key was accepted (no authentication)");

    // The key from a file (its trailing line break dropped) or from NINFERNO_API_KEY, never both a
    // flag and a file; the environment yields to a flag.
    const std::string key_file = "/tmp/ninferno_test_api_key_" + std::to_string(::getpid());
    std::ofstream(key_file) << "s3cret-key\n";
    failures +=
        check(parse({"ninferno-serve", "model.ninferno", "--api-key-file", key_file}).api_key ==
                  "s3cret-key",
              "--api-key-file did not read the key without its line break");
    bool twice_rejected = false;
    try {
        (void)parse(
            {"ninferno-serve", "model.ninferno", "--api-key", "a", "--api-key-file", key_file});
    } catch (const std::invalid_argument&) { twice_rejected = true; }
    failures += check(twice_rejected, "--api-key with --api-key-file was accepted");
    std::ofstream(key_file) << "\n";
    bool empty_file_rejected = false;
    try {
        (void)parse({"ninferno-serve", "model.ninferno", "--api-key-file", key_file});
    } catch (const std::invalid_argument&) { empty_file_rejected = true; }
    failures += check(empty_file_rejected, "an empty --api-key-file was accepted");
    std::remove(key_file.c_str());
    ::setenv("NINFERNO_API_KEY", "env-key", 1);
    failures += check(parse({"ninferno-serve", "model.ninferno"}).api_key == "env-key",
                      "NINFERNO_API_KEY was not read");
    failures +=
        check(parse({"ninferno-serve", "model.ninferno", "--api-key", "flag"}).api_key == "flag",
              "NINFERNO_API_KEY overrode --api-key");
    ::setenv("NINFERNO_API_KEY", "", 1);
    bool empty_env_rejected = false;
    try {
        (void)parse({"ninferno-serve", "model.ninferno"});
    } catch (const std::invalid_argument&) { empty_env_rejected = true; }
    failures += check(empty_env_rejected, "an empty NINFERNO_API_KEY was accepted");
    ::unsetenv("NINFERNO_API_KEY");

    const ServeOptions dflash = parse({"ninferno-serve", "model.ninferno", "--spec", "dflash",
                                       "--draft-tokens", "15", "--lm-head-draft"});
    failures += check(dflash.speculative.backend == ninferno::SpeculativeBackend::DFlash,
                      "--spec dflash did not select DFlash");
    failures += check(dflash.speculative.draft_tokens == 15,
                      "--draft-tokens did not preserve the DFlash window");
    failures += check(dflash.speculative.proposal_head == ninferno::ProposalHead::Optimized,
                      "--lm-head-draft did not select the optimized proposal head");

    for (const auto k : {1U, 2U, 7U, 15U}) {
        const auto options = parse({"ninferno-serve", "model.ninferno", "--spec", "dflash2",
                                    "--draft-tokens", std::to_string(k), "--lm-head-draft"});
        failures +=
            check(options.speculative.backend == ninferno::SpeculativeBackend::DFlash2 &&
                      options.speculative.draft_tokens == k &&
                      options.speculative.proposal_head == ninferno::ProposalHead::Optimized,
                  "serve options did not preserve DFlash2 configuration");
    }

    // An explicit --spec without --draft-tokens takes its depth from the model at startup; a depth
    // out of range, or one without --spec, is still refused.
    for (const char* backend : {"mtp", "dflash", "dflash2"}) {
        const auto options = parse({"ninferno-serve", "model.ninferno", "--spec", backend});
        failures += check(options.draft_tokens_from_model && !options.speculation_from_profile &&
                              options.speculative.draft_tokens == 0,
                          "an explicit --spec without --draft-tokens was not left to the model");
    }
    failures +=
        check(!parse({"ninferno-serve", "model.ninferno", "--spec", "mtp", "--draft-tokens", "3"})
                   .draft_tokens_from_model,
              "an explicit --draft-tokens was left to the model");
    for (const auto& flags : std::vector<std::vector<std::string>>{
             {"--spec", "dflash2", "--draft-tokens", "16"}, {"--draft-tokens", "3"}}) {
        std::vector<std::string> args{"ninferno-serve", "model.ninferno"};
        args.insert(args.end(), flags.begin(), flags.end());
        bool refused = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, "an invalid --draft-tokens was accepted");
    }
    failures += check(
        ninferno::product::default_draft_tokens(ninferno::SpeculativeBackend::Mtp) == 3 &&
            ninferno::product::default_draft_tokens(ninferno::SpeculativeBackend::DFlash2) == 7,
        "the default draft depths changed");

    for (const char* plain : {"none", "off"}) {
        const ServeOptions options = parse({"ninferno-serve", "model.ninferno", "--spec", plain});
        failures += check(!options.speculation_from_profile &&
                              options.speculative.backend == ninferno::SpeculativeBackend::None,
                          "--spec none and --spec off run plain, as in the CLI");
    }

    // No --spec: the profile, as --spec auto; anything configuring an explicit speculation, or
    // --spec none, keeps it off.
    const ServeOptions by_default = parse({"ninferno-serve", "model.ninferno"});
    failures += check(by_default.speculation_from_profile && by_default.speculation_by_default &&
                          !by_default.per_request_speculation &&
                          by_default.speculative.backend == ninferno::SpeculativeBackend::None,
                      "serve takes the model's speculation profile by default");
    for (const auto& flags :
         std::vector<std::vector<std::string>>{{"--spec", "none"},
                                               {"--spec", "mtp", "--draft-tokens", "3"},
                                               {"--spec", "dflash", "--drafter", "d.ninferno"}}) {
        std::vector<std::string> args{"ninferno-serve", "model.ninferno"};
        args.insert(args.end(), flags.begin(), flags.end());
        const ServeOptions options = parse(args);
        failures += check(!options.speculation_from_profile && !options.speculation_by_default,
                          "an explicit speculation flag keeps the profile off");
    }
    // A drafter with no backend would run nothing: refused, as --draft-tokens alone is.
    bool lone_drafter_refused = false;
    try {
        (void)parse({"ninferno-serve", "model.ninferno", "--drafter", "d.ninferno"});
    } catch (const std::invalid_argument&) { lone_drafter_refused = true; }
    failures += check(lone_drafter_refused, "--drafter without --spec was accepted");
    // --drafter REPO names a drafter to check, fetch and attach: --spec auto prices it.
    const ServeOptions named = parse(
        {"ninferno-serve", "unsloth/Qwen3.5-9B-GGUF", "--drafter", "z-lab/Qwen3.5-9B-DFlash"});
    failures += check(named.named_drafter == "z-lab/Qwen3.5-9B-DFlash" &&
                          named.speculative.drafter.empty() && named.speculation_from_profile,
                      "--drafter REPO did not name a drafter under --spec auto");
    bool named_none_refused = false;
    try {
        (void)parse({"ninferno-serve", "org/m", "--spec", "none", "--drafter", "org/d"});
    } catch (const std::invalid_argument&) { named_none_refused = true; }
    failures += check(named_none_refused, "--drafter REPO with --spec none was accepted");
    const ServeOptions profiled = parse({"ninferno-serve", "model.ninferno", "--spec", "auto"});
    failures += check(profiled.speculation_from_profile && !profiled.per_request_speculation &&
                          profiled.speculative.backend == ninferno::SpeculativeBackend::None,
                      "--spec auto did not select the profile at its default");
    const ServeOptions fixed =
        parse({"ninferno-serve", "model.ninferno", "--spec", "auto", "--spec-select", "thinking"});
    failures += check(fixed.speculation_from_profile && fixed.per_request_speculation,
                      "--spec-select thinking was not kept");
    failures += check(!profiled.speculation_load, "--spec auto keeps the profile's load table");
    const ServeOptions loaded =
        parse({"ninferno-serve", "model.ninferno", "--spec", "auto", "--spec-load", "2:5,4:0"});
    failures += check(loaded.speculation_load && loaded.speculation_load->size() == 2 &&
                          (*loaded.speculation_load)[1].lanes == 4 &&
                          (*loaded.speculation_load)[1].depth == 0,
                      "--spec-load was not parsed");
    const ServeOptions unbounded =
        parse({"ninferno-serve", "model.ninferno", "--spec", "auto", "--spec-load", "none"});
    failures += check(unbounded.speculation_load && unbounded.speculation_load->empty(),
                      "--spec-load none did not replace the profile's table with no bound");
    const ServeOptions widths = parse(
        {"ninferno-serve", "model.ninferno", "--spec", "auto", "--spec-load", "2:5:drafts,4:0"});
    failures += check(widths.speculation_load && widths.speculation_load->size() == 2 &&
                          (*widths.speculation_load)[0].width == ninferno::spec::DraftWidth::Drafts,
                      "--spec-load did not read a bound's draft width");
    failures += check(profiled.speculative.shared_trip_floor == 1.4 &&
                          parse({"ninferno-serve", "model.ninferno", "--spec", "auto",
                                 "--spec-shared-floor", "0"})
                                  .speculative.shared_trip_floor == 0.0,
                      "--spec-shared-floor was not parsed (default 1.4)");
    failures += check(
        profiled.speculative.draft_width == ninferno::DFlashDraftWidth::Default &&
            parse({"ninferno-serve", "model.ninferno", "--spec", "dflash", "--draft-tokens", "3",
                   "--draft-width", "drafts"})
                    .speculative.draft_width == ninferno::DFlashDraftWidth::Drafts &&
            parse({"ninferno-serve", "model.ninferno", "--spec", "auto", "--draft-width", "block"})
                    .speculative.draft_width == ninferno::DFlashDraftWidth::Block,
        "--draft-width was not parsed (default: the engine's choice)");
    const auto side_drafts = [](const std::string& value) {
        return parse({"ninferno-serve", "model.ninferno", "--side-drafts", value})
            .speculative.side_draft_tokens;
    };
    using ninferno::SpeculativeOptions;
    failures +=
        check(profiled.speculative.side_draft_tokens == SpeculativeOptions::kSideDraftsAuto &&
                  side_drafts("auto") == SpeculativeOptions::kSideDraftsAuto &&
                  side_drafts("off") == 0 && side_drafts("0") == 0 && side_drafts("14") == 14,
              "--side-drafts was not parsed (default: by the round's price)");
    failures += check(profiled.speculative.stop_chains &&
                          parse({"ninferno-serve", "model.ninferno", "--stop-chains", "auto"})
                              .speculative.stop_chains &&
                          !parse({"ninferno-serve", "model.ninferno", "--stop-chains", "off"})
                               .speculative.stop_chains,
                      "--stop-chains was not parsed (default: auto)");
    for (const std::vector<std::string>& bad :
         {std::vector<std::string>{"ninferno-serve", "model.ninferno", "--stop-chains", "on"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--spec", "auto",
                                   "--draft-tokens", "3"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--spec", "dflash",
                                   "--draft-tokens", "3", "--draft-width", "half"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--spec", "dflash",
                                   "--draft-tokens", "3", "--draft-width", "Block"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--spec", "mtp",
                                   "--draft-tokens", "3", "--draft-width", "drafts"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--spec", "auto",
                                   "--spec-load", "4:3,2:5"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--spec", "auto",
                                   "--spec-load", "1:3"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--spec", "auto",
                                   "--spec-load", "2:0,4:3"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--spec-select",
                                   "sometimes"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--spec", "auto",
                                   "--drafter", "d.ninferno"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--side-drafts", "15"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--side-drafts", "2x"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--side-drafts", "-1"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--ngram-min-match", "0"}}) {
        bool rejected = false;
        try {
            (void)parse(bad);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an invalid --spec auto combination was accepted");
    }

    // Without --spec the profile is on, so its bounds and widths apply as under --spec auto.
    const ServeOptions default_bounds =
        parse({"ninferno-serve", "model.ninferno", "--spec-load", "2:3", "--draft-width", "block"});
    failures += check(default_bounds.speculation_from_profile &&
                          default_bounds.speculation_load.has_value(),
                      "--spec-load and --draft-width bound the default profile");

    const ServeOptions dflash_vision = parse({"ninferno-serve", "model.ninferno", "--spec",
                                              "dflash", "--draft-tokens", "15", "--vision"});
    failures +=
        check(dflash_vision.enable_vision &&
                  dflash_vision.speculative.backend == ninferno::SpeculativeBackend::DFlash &&
                  dflash_vision.speculative.draft_tokens == 15,
              "serve options did not preserve combined DFlash and Vision features");

    bool implicit_backend_rejected = false;
    try {
        (void)parse({"ninferno-serve", "model.ninferno", "--draft-tokens", "3"});
    } catch (const std::invalid_argument&) { implicit_backend_rejected = true; }
    failures += check(implicit_backend_rejected, "--draft-tokens selected a backend implicitly");

    const ServeOptions configured = parse({"ninferno-serve",
                                           "model.ninferno",
                                           "--no-prefix-reuse",
                                           "--vision",
                                           "--usage-chunk-choice",
                                           "--max-concurrency",
                                           "4",
                                           "--max-pending-requests",
                                           "12",
                                           "--pending-timeout-ms",
                                           "2500",
                                           "--max-context",
                                           "4096",
                                           "--kv-capacity",
                                           "8192",
                                           "--log-stats-interval-ms",
                                           "0",
                                           "--drain-timeout-ms",
                                           "1500",
                                           "--health-stall-ms",
                                           "0",
                                           "--preserve-thinking",
                                           "--media-cache-mib",
                                           "256",
                                           "--media-live-mib",
                                           "512",
                                           "--media-preprocess-threads",
                                           "6"});
    failures += check(!configured.allow_prefix_reuse,
                      "--no-prefix-reuse did not disable server prefix reuse");
    failures += check(configured.context_cache.host_state_slots == 0 &&
                          configured.context_cache.host_kv_capacity_bytes == 0,
                      "root-only server mode retained default Host capacities");
    failures += check(configured.enable_vision, "--vision did not enable Vision");
    failures +=
        check(configured.usage_chunk_choice, "--usage-chunk-choice did not reach serving options");
    failures += check(configured.preserve_thinking == true,
                      "--preserve-thinking did not reach serving options");
    failures +=
        check(configured.max_concurrency == 4, "--max-concurrency did not reach serving options");
    failures += check(configured.max_context == 4096 &&
                          configured.kv_capacity.mode == ninferno::KvCapacityMode::Explicit &&
                          configured.kv_capacity.explicit_tokens == 8192,
                      "context and KV capacity options were not kept distinct");
    failures += check(configured.max_pending_requests == 12,
                      "--max-pending-requests did not reach serving options");
    failures += check(configured.pending_timeout_ms == 2500,
                      "--pending-timeout-ms did not reach serving options");
    failures += check(configured.log_stats_interval_ms == 0,
                      "--log-stats-interval-ms did not disable periodic reporting");
    failures += check(configured.drain_timeout_ms == 1500 && configured.health_stall_ms == 0,
                      "--drain-timeout-ms or --health-stall-ms did not reach serving options");
    failures += check(configured.media_cache_bytes == (256ULL << 20) &&
                          configured.media_live_bytes == (512ULL << 20) &&
                          configured.media_preprocess_threads == 6,
                      "media preparation limits did not reach serving options");

    const ServeOptions logging =
        parse({"ninferno-serve", "model.ninferno", "--log-level", "debug"});
    failures += check(logging.log_level == ninferno::product::LogLevel::Debug,
                      "log level did not reach serving options");

    const ServeOptions context_cache =
        parse({"ninferno-serve", "model.ninferno", "--device-state-slots", "3",
               "--host-state-slots", "5", "--host-kv-mib", "64", "--max-private-continuations", "9",
               "--max-shared-prefixes", "4", "--max-long-anchors-per-continuation", "2"});
    failures += check(context_cache.context_cache.enabled &&
                          context_cache.context_cache.device_state_slots == 3 &&
                          context_cache.context_cache.host_state_slots == 5 &&
                          context_cache.context_cache.host_kv_capacity_bytes == (64ULL << 20) &&
                          context_cache.context_cache.max_private_continuations == 9 &&
                          context_cache.context_cache.max_shared_prefixes == 4 &&
                          context_cache.context_cache.max_long_anchors_per_continuation == 2,
                      "context-cache capacities did not reach serving options");
    bool disabled_cache_capacity_rejected = false;
    try {
        (void)parse(
            {"ninferno-serve", "model.ninferno", "--no-prefix-reuse", "--host-kv-mib", "64"});
    } catch (const std::invalid_argument&) { disabled_cache_capacity_rejected = true; }
    failures += check(disabled_cache_capacity_rejected,
                      "root-only server mode accepted context-cache capacity options");

    const ServeOptions response_store =
        parse({"ninferno-serve", "model.ninferno", "--response-store-max-records", "42",
               "--response-store-max-mib", "8"});
    failures += check(response_store.response_store_max_records == 42 &&
                          response_store.response_store_max_bytes == (8ULL << 20),
                      "Responses store limits did not reach serving options");

    const ServeOptions sampling =
        parse({"ninferno-serve", "model.ninferno", "--temperature", "0", "--top-p", "0.9",
               "--top-k", "20", "--min-p", "0.1", "--presence-penalty", "1.25",
               "--frequency-penalty", "-0.5", "--seed", "0"});
    failures += check(sampling.sampling_overrides.temperature == 0.0F &&
                          sampling.sampling_overrides.top_p == 0.9F &&
                          sampling.sampling_overrides.top_k == 20 &&
                          sampling.sampling_overrides.min_p == 0.1F &&
                          sampling.sampling_overrides.presence_penalty == 1.25F &&
                          sampling.sampling_overrides.frequency_penalty == -0.5F &&
                          sampling.sampling_overrides.seed == 0,
                      "server sampling flags did not preserve explicit values and zeros");
    bool oversized_top_k_rejected = false;
    try {
        (void)parse({"ninferno-serve", "model.ninferno", "--top-k", "65"});
    } catch (const std::invalid_argument&) { oversized_top_k_rejected = true; }
    failures += check(oversized_top_k_rejected,
                      "server accepted top_k beyond the executable candidate domain");

    GenerationRequest request;
    request.max_tokens   = 1;
    const auto semantics = resolve_prompt_semantics(request, defaults);
    failures += check(!semantics.reasoning_effort && !semantics.enable_thinking &&
                          !semantics.reasoning_effort,
                      "omitted reasoning effort did not resolve to the template default");
    failures +=
        check(to_request_options(request, defaults, semantics, true).execution.allow_prefix_reuse,
              "resolved read-write cache policy did not reach Engine options");
    failures +=
        check(!to_request_options(request, defaults, semantics, false).execution.allow_prefix_reuse,
              "resolved disabled cache policy inherited external enablement");
    const ninferno::RequestOptions inherited_sampling =
        to_request_options(request, sampling, semantics, sampling.allow_prefix_reuse);
    failures += check(inherited_sampling.execution.sampling.temperature == 0.0F &&
                          inherited_sampling.execution.sampling.top_p == 0.9F &&
                          inherited_sampling.execution.sampling.seed == 0,
                      "server sampling overrides did not reach Engine options");
    request.sampling.temperature = 1.1;
    failures += check(to_request_options(request, sampling, semantics, sampling.allow_prefix_reuse)
                              .execution.sampling.temperature == 1.1F,
                      "request sampling override did not win over the server override");
    failures += check(
        to_request_options(request, thinking_budget, semantics, thinking_budget.allow_prefix_reuse)
                .execution.thinking.budget == 37,
        "thinking-enabled request did not inherit the server budget");
    request.enable_thinking = false;
    const auto non_thinking = resolve_prompt_semantics(request, thinking_budget);
    failures += check(!non_thinking.reasoning_effort,
                      "disabled thinking retained an effective reasoning effort");
    // A template without a switch thinks all the same: the prompt decides, once it is written
    // (GenerationService drops the budget where it does not think).
    const auto undecided = to_request_options(request, thinking_budget, non_thinking,
                                              thinking_budget.allow_prefix_reuse);
    failures += check(undecided.execution.thinking.budget == 37 &&
                          undecided.execution.thinking.answer_room == thinking_budget.answer_room,
                      "a request without thinking lost the budget before its prompt was written");
    request.enable_thinking.reset();
    request.reasoning_effort   = ninferno::ReasoningEffort::Low;
    const auto explicit_effort = resolve_prompt_semantics(request, defaults);
    failures += check(explicit_effort.reasoning_effort == ninferno::ReasoningEffort::Low &&
                          explicit_effort.enable_thinking == true,
                      "explicit reasoning effort did not remain the effective effort");
    request.reasoning_effort.reset();
    failures += check(resolve_prompt_semantics(request, configured).preserve_thinking == true,
                      "server preserve-thinking default was not resolved");
    request.preserve_thinking = false;
    failures += check(resolve_prompt_semantics(request, configured).preserve_thinking == false,
                      "request preserve-thinking override did not win");
    {
        // Thinking off with preservation unset and no reasoning in the history: the prompt renders
        // preserved, so a new user message re-renders no earlier assistant turn (#463), while the
        // stored and logged value stays unset (a Responses child that thinks inherits nothing).
        // Reasoning in the history, thinking left to the template, an explicit false or
        // --no-preserve-thinking: the template's own default.
        const auto preserved = [](const GenerationRequest& r, const ServeOptions& s) {
            const ResolvedPromptSemantics semantics = resolve_prompt_semantics(r, s);
            return semantics.preserve_for_reuse || semantics.preserve_thinking == true;
        };
        GenerationRequest off = request;
        off.preserve_thinking.reset();
        off.enable_thinking = false;
        ChatTurn assistant;
        assistant.role = ninferno::ChatRole::Assistant;
        off.messages.push_back(assistant);
        const ResolvedPromptSemantics off_semantics = resolve_prompt_semantics(off, defaults);
        failures += check(off_semantics.preserve_for_reuse && !off_semantics.preserve_thinking,
                          "thinking off without history reasoning was not preserved for the prompt "
                          "alone");
        GenerationRequest server_off = off;
        server_off.enable_thinking.reset();
        failures += check(preserved(server_off, parse({"ninferno-serve", "model.ninferno", "--no-thinking"})),
                          "--no-thinking without history reasoning was not preserved");
        GenerationRequest effort_none = server_off;
        effort_none.reasoning_effort = ninferno::ReasoningEffort::None;
        failures += check(preserved(effort_none, defaults),
                          "reasoning effort none without history reasoning was not preserved");
        GenerationRequest reasoned = off;
        reasoned.messages.back().reasoning_content = "earlier thoughts";
        failures += check(!preserved(reasoned, defaults),
                          "history reasoning was preserved without being asked for");
        GenerationRequest inline_think = off;
        ContentPart think;
        think.kind = ContentKind::Text;
        think.text = "<think>\nearlier thoughts\n</think>\n\nanswer";
        inline_think.messages.back().content.push_back(think);
        failures += check(!preserved(inline_think, defaults),
                          "a think block in an assistant turn's text was preserved");
        failures += check(!preserved(server_off, defaults),
                          "the template's thinking default was preserved");
        GenerationRequest explicit_off = off;
        explicit_off.preserve_thinking = false;
        failures += check(!preserved(explicit_off, defaults),
                          "an explicit preserve_thinking false was overridden");
        failures += check(!preserved(off, parse({"ninferno-serve", "model.ninferno", "--no-preserve-thinking"})),
                          "--no-preserve-thinking did not keep the template's default");
    }

    {
        // Every option the help describes (a line opening with it) is in the synopsis too.
        const std::string help     = serve_usage_text("ninferno-serve");
        const std::string synopsis = help.substr(0, help.find("\n       serves"));
        const std::string lead     = "\n       --";
        for (std::size_t at = help.find(lead); at != std::string::npos;
             at             = help.find(lead, at + 1)) {
            const std::size_t begin = at + lead.size() - 2;
            const std::string option =
                help.substr(begin, help.find_first_of(" ,:;", begin) - begin);
            failures += check(synopsis.find(option) != std::string::npos,
                              ("serve synopsis omits " + option).c_str());
        }
    }
    failures +=
        check(serve_usage_text("ninferno-serve").find("--no-prefix-reuse") != std::string::npos,
              "serve help omits --no-prefix-reuse");
    failures += check(serve_usage_text("ninferno-serve").find("--host-kv-mib") != std::string::npos,
                      "serve help omits context-cache capacities");
    // The converter's --round-tiny-scales, for a model whose refusal names it (off by default).
    failures += check(!parse({"ninferno-serve", "org/model"}).round_tiny_scales &&
                          parse({"ninferno-serve", "org/model", "--round-tiny-scales"})
                              .round_tiny_scales &&
                          serve_usage_text("ninferno-serve").find("--round-tiny-scales") !=
                              std::string::npos,
                      "serve takes the converter's --round-tiny-scales");
    failures += check(serve_usage_text("ninferno-serve").find("device-state=2x max-concurrency") !=
                          std::string::npos,
                      "serve help omits context-cache defaults");
    failures +=
        check(serve_usage_text("ninferno-serve").find("--preserve-thinking") != std::string::npos,
              "serve help omits --preserve-thinking");
    failures += check(serve_usage_text("ninferno-serve").find("--default-thinking-budget") !=
                          std::string::npos,
                      "serve help omits --default-thinking-budget");
    failures += check(serve_usage_text("ninferno-serve").find("--vision") != std::string::npos,
                      "serve help omits --vision");
    failures +=
        check(serve_usage_text("ninferno-serve").find("--usage-chunk-choice") != std::string::npos,
              "serve help omits --usage-chunk-choice");
    failures += check(serve_usage_text("ninferno-serve").find("--log-stats-interval-ms") !=
                          std::string::npos,
                      "serve help omits --log-stats-interval-ms");
    failures += check(serve_usage_text("ninferno-serve").find("--log-level") != std::string::npos,
                      "serve help omits the log-level control");
    failures += check(serve_usage_text("ninferno-serve").find("--media-preprocess-threads") !=
                          std::string::npos,
                      "serve help omits media preparation controls");
    failures += check(serve_usage_text("ninferno-serve").find("--kv-capacity") != std::string::npos,
                      "serve help omits --kv-capacity");
    // The automatic pool's driver reserve: any MiB value with an automatic
    // capacity, refused with an explicit one.
    failures += check(parse({"ninferno-serve", "model.ninferno", "--kv-auto-headroom-mib", "256"})
                                  .kv_capacity.automatic_headroom_bytes == (256ULL << 20) &&
                          parse({"ninferno-serve", "model.ninferno", "--kv-capacity", "auto",
                                 "--kv-auto-headroom-mib", "0"})
                                  .kv_capacity.automatic_headroom_bytes == 0,
                      "--kv-auto-headroom-mib does not set the automatic headroom");
    for (const std::vector<std::string>& refused :
         {std::vector<std::string>{"ninferno-serve", "model.ninferno", "--kv-capacity", "8192",
                                   "--kv-auto-headroom-mib", "256"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--max-context", "4096",
                                   "--kv-auto-headroom-mib", "256"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--kv-auto-headroom-mib",
                                   "-1"},
          std::vector<std::string>{"ninferno-serve", "model.ninferno", "--kv-auto-headroom-mib",
                                   "1.5"}}) {
        bool rejected = false;
        try {
            (void)parse(refused);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--kv-auto-headroom-mib accepted an explicit capacity or a "
                                    "malformed value");
    }
    failures += check(serve_usage_text("ninferno-serve").find("--response-store-max-mib") !=
                          std::string::npos,
                      "serve help omits Responses store limits");
    failures += check(serve_usage_text("ninferno-serve").find("--context-cost-presets") !=
                          std::string::npos,
                      "serve help omits external context-cost presets");
    failures += check(serve_usage_text("ninferno-serve").find("metadata.name") != std::string::npos,
                      "serve help omits the artifact-derived model id default");

    // --max-context-cap: an automatic context with a ceiling (the free memory still picks the
    // rung, so a busy card steps down), not with --max-context.
    {
        const ServeOptions capped = parse({"ninferno-serve", "model.ninferno", "--max-context-cap",
                                           "49152", "--max-concurrency", "4"});
        const ninferno::EngineOptions engine = ninferno::serve::engine_options_of(capped);
        failures += check(capped.max_context == 0 && capped.max_context_cap == 49152 &&
                              engine.max_context_automatic && engine.max_context == 49152 &&
                              capped.kv_capacity.mode == ninferno::KvCapacityMode::Automatic,
                          "--max-context-cap is not an automatic context's ceiling");
        bool both = false;
        try {
            (void)parse({"ninferno-serve", "model.ninferno", "--max-context", "4096",
                         "--max-context-cap", "8192"});
        } catch (const std::invalid_argument&) { both = true; }
        failures += check(both, "--max-context with --max-context-cap is accepted");
    }

    const ServeOptions inherited =
        parse({"ninferno-serve", "model.ninferno", "--max-context", "16384"});
    failures += check(inherited.kv_capacity.mode == ninferno::KvCapacityMode::Explicit &&
                          inherited.kv_capacity.explicit_tokens == 16384,
                      "omitted --kv-capacity did not follow --max-context");
    // More slots: every slot's full context when it fits (an automatic capacity, bounded by one
    // context below and --max-concurrency x --max-context above).
    const ServeOptions per_slot = parse(
        {"ninferno-serve", "model.ninferno", "--max-context", "4096", "--max-concurrency", "8"});
    failures += check(per_slot.kv_capacity.mode == ninferno::KvCapacityMode::Automatic &&
                          per_slot.kv_capacity.explicit_tokens == 0 &&
                          per_slot.kv_capacity.automatic_headroom_bytes ==
                              ninferno::kDefaultKvCapacityHeadroomBytes,
                      "omitted --kv-capacity with several slots did not size for every slot");
    const ServeOptions per_slot_kv = parse({"ninferno-serve", "model.ninferno", "--max-concurrency",
                                            "8", "--max-context", "4096", "--kv-capacity", "8192"});
    failures += check(per_slot_kv.kv_capacity.mode == ninferno::KvCapacityMode::Explicit &&
                          per_slot_kv.kv_capacity.explicit_tokens == 8192,
                      "explicit --kv-capacity with several slots did not stay explicit");

    const ServeOptions kv_bounded =
        parse({"ninferno-serve", "model.ninferno", "--kv-capacity", "32768"});
    failures += check(kv_bounded.max_context == 0 &&
                          kv_bounded.kv_capacity.mode == ninferno::KvCapacityMode::Explicit &&
                          kv_bounded.kv_capacity.explicit_tokens == 32768,
                      "--kv-capacity alone did not leave the context automatic");
    bool zero_context_refused = false;
    try {
        (void)parse({"ninferno-serve", "model.ninferno", "--max-context", "0"});
    } catch (const std::invalid_argument&) { zero_context_refused = true; }
    failures += check(zero_context_refused, "--max-context 0 was accepted");

    // MoE expert offload was removed: each of its options is refused by name, with or without a
    // value, and the help no longer offers it.
    const std::vector<std::pair<std::vector<std::string>, std::string>> removed = {
        {{"ninferno-serve", "model.ninferno", "--moe-offload", "auto"}, "--moe-offload"},
        {{"ninferno-serve", "model.ninferno", "--moe-offload", "off"}, "--moe-offload"},
        {{"ninferno-serve", "model.ninferno", "--moe-offload=4"}, "--moe-offload"},
        {{"ninferno-serve", "model.ninferno", "--moe-offload-compute", "cpu"},
         "--moe-offload-compute"},
        {{"ninferno-serve", "model.ninferno", "--moe-offload-threads", "4"},
         "--moe-offload-threads"},
    };
    for (const auto& [args, name] : removed) {
        std::string message;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument& error) { message = error.what(); }
        failures += check(message == name + " was removed (MoE expert offload is not supported "
                                            "in this version)",
                          (name + " was not refused as removed: " + message).c_str());
    }
    failures += check(serve_usage_text("ninferno-serve").find("moe-offload") == std::string::npos,
                      "serve help still offers MoE expert offload");

    const ServeOptions automatic =
        parse({"ninferno-serve", "model.ninferno", "--kv-capacity", "auto"});
    failures += check(automatic.kv_capacity.mode == ninferno::KvCapacityMode::Automatic &&
                          automatic.kv_capacity.explicit_tokens == 0 &&
                          automatic.kv_capacity.automatic_headroom_bytes ==
                              ninferno::kDefaultKvCapacityHeadroomBytes,
                      "--kv-capacity auto did not select automatic sizing");

    const ServeOptions chunk_default = parse({"ninferno-serve", "model.ninferno"});
    const ServeOptions chunk_given =
        parse({"ninferno-serve", "model.ninferno", "--prefill-chunk", "1024"});
    failures += check(chunk_default.prefill_chunk == 1024 && !chunk_default.prefill_chunk_explicit &&
                          chunk_given.prefill_chunk == 1024 && chunk_given.prefill_chunk_explicit,
                      "--prefill-chunk did not mark an explicit chunk, or its absence did");
    const ServeOptions unleased =
        parse({"ninferno-serve", "model.ninferno", "--kv-lease-window", "0"});
    failures += check(chunk_default.kv_lease_window == 4096 && unleased.kv_lease_window == 0,
                      "--kv-lease-window did not reach serving options, or its default is not 4096");
    failures +=
        check(chunk_default.ring_pages == 0 &&
                  parse({"ninferno-serve", "model.ninferno", "--ring-pages", "5"}).ring_pages == 5,
              "--ring-pages did not reach serving options, or its default is not the plan's");

    const ServeOptions logged = parse({"ninferno-serve", "model.ninferno", "--request-log-jsonl",
                                       "requests.jsonl", "--api-key", "do-not-log"});
    failures += check(logged.request_log_jsonl == "requests.jsonl",
                      "--request-log-jsonl did not preserve its path");
    failures +=
        check(serve_usage_text("ninferno-serve").find("--request-log-jsonl") != std::string::npos,
              "serve help omits --request-log-jsonl");
    bool secret_present    = false;
    bool redaction_present = false;
    for (const std::string& argument : logged.startup_argv) {
        secret_present    = secret_present || argument == "do-not-log";
        redaction_present = redaction_present || argument == "<redacted>";
    }
    failures += check(!secret_present, "startup argv retained the API key");
    failures += check(redaction_present, "startup argv omitted the API-key redaction marker");

    // What --spec auto says when its choice does not fit and it decodes plainly, and when plain
    // decode does not fit either.
    failures += check(ninferno::serve::auto_plain_reason("dflash:7", "out of memory", false) ==
                          "--spec auto (dflash:7) does not fit on this device, so the server "
                          "decodes plainly (out of memory)",
                      "the plain-after-auto reason");
    failures += check(ninferno::serve::auto_plain_reason("dflash:7", "out of memory", true) ==
                          "--spec auto (dflash:7) does not fit on this device, so the server "
                          "decodes plainly (out of memory); with --prefill-chunk left automatic "
                          "the server also narrows the chunk before it decodes plainly",
                      "the plain-after-auto reason with an explicit --prefill-chunk");
    failures += check(ninferno::serve::auto_then_plain_refusal("mtp:3", "short by 2 GiB") ==
                          "--spec auto (mtp:3) does not fit on this device, and plain decode "
                          "does not fit either: short by 2 GiB",
                      "the refusal when plain decode does not fit after --spec auto");

    // A server reachable from the network without a key says so at startup; a loopback bind or a
    // key keeps quiet.
    using ninferno::is_loopback_host;
    using ninferno::serve::open_bind_warning;
    for (const char* host :
         {"127.0.0.1", "127.1.2.3", "127.255.255.255", "localhost", "LocalHost", "::1", "[::1]",
          "0:0:0:0:0:0:0:1", "[0:0:0:0:0:0:0:1]", "0::1", "::0:1", "::0.0.0.1", "::ffff:127.0.0.1",
          "::FFFF:127.1.2.3"}) {
        failures += check(is_loopback_host(host), "a loopback host read as open");
    }
    for (const char* host :
         {"0.0.0.0", "192.168.1.10", "::", "127.0.0.1.example.com", "127.x.0.1", "127..0.1",
          "127.0.0.0001", "127.999.999.999", "127.0.0.256", "my-host", "", "::2", "1::1",
          "fe80::1", "fe80::1%eth0", "::1::", ":::1", "::1:", "0:0:0:0:0:0:0:0:1", "::ffff:10.0.0.1",
          "::ffff:128.0.0.1", "::ffff:127.0.0", "[::1"}) {
        failures += check(!is_loopback_host(host), "an open host read as loopback");
    }
    failures += check(open_bind_warning("127.0.0.1", 8080, false).empty(),
                      "a loopback bind without a key warned");
    failures += check(open_bind_warning("0.0.0.0", 8080, true).empty(),
                      "an open bind with a key warned");
    failures += check(open_bind_warning("0.0.0.0", 8080, false).starts_with("no API key on 0.0.0.0:8080"),
                      "an open bind without a key did not warn");

    // A hub start's separate drafters: required when the user named them, attached when only the
    // automatic choice drafts (a missing one is then a warning), the default otherwise.
    {
        using ninferno::convert::Drafters;
        const auto plain = parse({"ninferno-serve", "org/m-GGUF"});
        failures += check(hub_drafters(plain, false) == Drafters::Default &&
                              hub_drafters(plain, true) == Drafters::Attach,
                          "no flag: the choice's drafter is attached, not required");
        failures += check(hub_drafters(parse({"ninferno-serve", "org/m-GGUF", "--with-drafters"}),
                                       false) == Drafters::Require,
                          "--with-drafters requires the drafters");
        for (const char* backend : {"dflash", "dflash2"}) {
            failures +=
                check(hub_drafters(parse({"ninferno-serve", "org/m-GGUF", "--spec", backend}),
                                   true) == Drafters::Require,
                      "--spec naming a separate drafter's backend requires it");
        }
        failures +=
            check(hub_drafters(parse({"ninferno-serve", "org/m-GGUF", "--spec", "auto"}), true) ==
                          Drafters::Attach &&
                      hub_drafters(parse({"ninferno-serve", "org/m-GGUF", "--spec", "none"}),
                                   false) == Drafters::Default,
                  "--spec auto / none name no drafter");
    }

    // --remote-media: auto fetches media URLs only while the server listens on loopback; on and
    // off decide whatever the bind. The start line and the refusal say which and how to change it.
    {
        const auto at = [](const char* host, const char* mode) {
            std::vector<std::string> args{"ninferno-serve", "m.ninferno", "--host", host};
            if (mode != nullptr) {
                args.emplace_back("--remote-media");
                args.emplace_back(mode);
            }
            return parse(args);
        };
        failures += check(at("127.0.0.1", nullptr).remote_media == RemoteMedia::Auto,
                          "--remote-media defaults to auto");
        failures += check(remote_media_enabled(at("127.0.0.1", nullptr)) &&
                              remote_media_enabled(at("::1", nullptr)) &&
                              remote_media_enabled(at("localhost", "auto")),
                          "auto on loopback fetches media URLs");
        failures += check(!remote_media_enabled(at("0.0.0.0", nullptr)) &&
                              !remote_media_enabled(at("192.168.1.10", "auto")),
                          "auto beyond loopback fetched media URLs");
        failures += check(remote_media_enabled(at("0.0.0.0", "on")) &&
                              !remote_media_enabled(at("127.0.0.1", "off")),
                          "--remote-media on / off ignored");
        const std::string open_notice = remote_media_notice(at("0.0.0.0", nullptr));
        failures +=
            check(open_notice.starts_with("remote media | media URLs in requests are not "
                                          "fetched") &&
                      open_notice.find("listens beyond loopback (0.0.0.0)") != std::string::npos &&
                      open_notice.find("--remote-media on fetches them") != std::string::npos,
                  "the start line beyond loopback does not say why or how");
        failures +=
            check(remote_media_notice(at("127.0.0.1", nullptr)).find("are fetched") !=
                          std::string::npos &&
                      remote_media_notice(at("0.0.0.0", "on")).ends_with("--remote-media on"),
                  "the start line on loopback / with on is wrong");
        const std::string refusal = remote_media_disabled_message(at("0.0.0.0", nullptr));
        failures += check(refusal.find("data: URI") != std::string::npos &&
                              refusal.find("--remote-media on") != std::string::npos,
                          "a refused media URL does not say how to send or enable it");
        failures += check(
            remote_media_disabled_message(at("0.0.0.0", "off")).find("(--remote-media off)") !=
                std::string::npos,
            "a refusal under off does not name the flag");
        bool refused = false;
        try {
            (void)at("127.0.0.1", "maybe");
        } catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, "--remote-media maybe accepted");
    }

    // --drafter-download off: no separate drafter is downloaded; refused beside a flag that needs
    // one.
    {
        failures += check(parse({"ninferno-serve", "org/m-GGUF"}).drafter_download ==
                                  DrafterDownload::Auto &&
                              parse({"ninferno-serve", "org/m-GGUF", "--drafter-download", "off"})
                                      .drafter_download == DrafterDownload::Off,
                          "--drafter-download auto / off not parsed");
        const auto refused = [&](std::vector<std::string> args) {
            try {
                (void)parse(std::move(args));
            } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        failures += check(refused({"ninferno-serve", "org/m-GGUF", "--drafter-download", "off",
                                   "--with-drafters"}),
                          "--drafter-download off with --with-drafters accepted");
        failures += check(refused({"ninferno-serve", "org/m-GGUF", "--drafter-download", "off",
                                   "--spec", "dflash2"}),
                          "--drafter-download off with --spec dflash2 accepted");
        failures += check(!refused({"ninferno-serve", "org/m-GGUF", "--drafter-download", "off",
                                    "--spec", "dflash", "--drafter", "d.ninferno"}) &&
                              !refused({"ninferno-serve", "org/m-GGUF", "--drafter-download", "off",
                                        "--spec", "mtp"}),
                          "--drafter-download off refused a drafter it needs no download for");
        failures += check(refused({"ninferno-serve", "org/m-GGUF", "--drafter-download", "on"}),
                          "--drafter-download on accepted");
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
