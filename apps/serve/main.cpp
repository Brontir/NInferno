#include "spec/analyzer_price.h"
#include "convert/fetch.h"
#include "core/removed_environment.h"
#include "core/device_class.h"
#include "core/sys.h"
#include "ops/generic/build_manifest.h"
#include "ops/generic/price_tool.h"
#include "ops/generic/route_analyzer_tool.h"
#include "replay_routes.h"
#include "ops/generic/route_tune_tool.h"
#include "ops/generic/selector_facts.h"
#include "../cli/spec_tune.h"
#include "runtime/engine/decision_fingerprint.h"
#include "product/logging/logging.h"
#include "product/logging/startup_log.h"
#include "product/plan/plan_choice.h"
#include "product/plan/plan_facts.h"
#include "runtime/engine/plan_moe_routes.h"
#include "runtime/engine/plan_prefill_routes.h"
#include "runtime/engine/plan_workspace.h"
#include "runtime/engine/prompt_tail.h"
#include "product/update/update_check.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/model_source.h"
#include "serve/plan_offline.h"
#include "serve/plan_report.h"
#include "serve/serve_options.h"
#include "spec/artifact_round_facts.h"
#include "spec/manifest.h"
#include "spec/pairs.h"
#include "spec/registry.h"
#include "artifact/reader.h"

#include <cuda_runtime_api.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <timeapi.h>
#endif
#include <spdlog/logger.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <typeinfo>
#include <utility>

namespace {

std::atomic<ninferno::serve::HttpServer*> g_server{nullptr};
std::atomic<spdlog::logger*> g_logger{nullptr};

// The first SIGTERM/SIGINT drains (in-flight requests finish, /health and new requests get 503);
// a second one stops at once. request_drain() only stores atomics.
void handle_signal(int) {
    ninferno::serve::HttpServer* server = g_server.load();
    if (server != nullptr) { server->request_drain(); }
}

#ifdef _WIN32
// Ctrl+Break drains as SIGTERM does (the C runtime turns only Ctrl+C into SIGINT). Closing the
// console window, logoff and shutdown end the process once the handler returns, and Windows
// waits about five seconds for it: those stop at once (as a second signal does) and the handler
// waits for the server to return from listen().
BOOL WINAPI handle_console_event(DWORD event) {
    if (event == CTRL_C_EVENT) { return FALSE; }
    handle_signal(SIGTERM);
    if (event != CTRL_BREAK_EVENT) {
        handle_signal(SIGTERM);
        for (int waited = 0; g_server.load() != nullptr && waited < 4500; waited += 50) {
            Sleep(50);
        }
    }
    return TRUE;
}
#endif

// An exception that escapes a request boundary ends the process through std::terminate, and the
// default handler writes which one only to stderr. In a container the server is pid 1: the kernel
// drops the SIGABRT abort() raises against it, glibc falls through to its abort instruction, and
// the kernel reports a bare protection fault in libc. So the exception is named in the server's
// own log first.
[[noreturn]] void log_terminate() {
    std::string detail = "terminate called with no active exception";
    if (std::current_exception() != nullptr) {
        try {
            std::rethrow_exception(std::current_exception());
        } catch (const std::exception& error) {
            detail = std::string("terminate called after throwing ") + typeid(error).name() + ": " +
                     error.what();
        } catch (...) { detail = "terminate called after throwing a non-std exception"; }
    }
    if (spdlog::logger* logger = g_logger.load(); logger != nullptr) {
        logger->critical("{}", detail);
        logger->flush();
    }
    std::cerr << "ninferno-serve: " << detail << std::endl;
    std::abort();
}

// Names the server's log to log_terminate for as long as the logger lives.
class TerminateLog {
public:
    explicit TerminateLog(spdlog::logger& logger) noexcept { g_logger.store(&logger); }

    ~TerminateLog() { g_logger.store(nullptr); }

    TerminateLog(const TerminateLog&)            = delete;
    TerminateLog& operator=(const TerminateLog&) = delete;
};

// --build-manifest: what this binary holds of the generic GEMM families (#307), with its build
// identity (decision fingerprint's build section) and compilers, read without a GPU.
int print_build_manifest() {
    namespace generic = ninferno::ops::detail::generic;
    std::cout << generic::build_manifest_json(generic::build_manifest(),
                                              ninferno::runtime::build_of())
              << '\n';
    return 0;
}

// --version: what this executable was built for, and whether the machine's driver and GPUs run
// it. The installer calls it to check a download before saying it works.
int print_version() {
    const auto cuda = [](int v) { return std::to_string(v / 1000) + '.' + std::to_string(v % 1000 / 10); };
    int runtime = 0;
    int driver  = 0;
    (void)cudaRuntimeGetVersion(&runtime);
    (void)cudaDriverGetVersion(&driver);
    std::cout << "NInferno " << NINFERNO_VERSION_STRING << " (built for sm_" << NINFERNO_BUILD_ARCH
              << ", CUDA " << cuda(runtime) << ")\n";
    if (driver == 0) {
        std::cout << "no NVIDIA driver found\n";
        return 1;
    }
    std::cout << "driver: CUDA " << cuda(driver) << '\n';
    int count                = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) {
        std::cout << "CUDA cannot start: " << cudaGetErrorString(status) << '\n';
        return 1;
    }
    // Numbered as --device counts them: in PCI bus order.
    const std::vector<ninferno::DeviceIdentity> identities = ninferno::visible_device_identities();
    const std::vector<int> order = ninferno::canonical_device_order(identities);
    for (std::size_t n = 0; n < order.size(); ++n) {
        const int device = order[n];
        cudaDeviceProp props{};
        if (cudaGetDeviceProperties(&props, device) != cudaSuccess) { continue; }
        // SASS for sm_XY runs on the same major version from minor Y up; an architecture-specific
        // build (120a) only on its own.
        const int sm = props.major * 10 + props.minor;
#ifdef NINFERNO_BUILD_ARCH_SPECIFIC
        const bool runs = sm == NINFERNO_BUILD_ARCH;
#else
        const bool runs = sm / 10 == NINFERNO_BUILD_ARCH / 10 && sm >= NINFERNO_BUILD_ARCH;
#endif
        std::cout << "GPU " << n << " ("
                  << ninferno::identity_text(identities[static_cast<std::size_t>(device)])
                  << "): " << props.name << ", sm_" << sm << ", " << (props.totalGlobalMem >> 20)
                  << " MiB" << (runs ? "" : " (this build cannot run on it)") << '\n';
    }
    return count > 0 ? 0 : 1;
}

// The whole program: main ends the process with the code this returns.
int run(int argc, char** argv) {
    std::set_terminate(log_terminate);
    // The measurement tools a release ships in this program, so the dispatcher runs them on the
    // GPU's own engine (tools/kit/measure.py): the route tuner and the speculation tune.
    if (argc >= 2 && std::string_view(argv[1]) == "route-tune") {
        return ninferno::tools::route_tune_main(argc - 1, argv + 1);
    }
    // The release checks that its kernels are the ones the selector goldens were made for
    // (tools/release/package.sh, #556).
    if (argc >= 2 && std::string_view(argv[1]) == "selector-facts") {
        return ninferno::tools::selector_facts_main(argc - 1, argv + 1);
    }
    if (argc >= 2 && std::string_view(argv[1]) == "spec-load-exam") {
        // The registry's measured load tables beside price_load's for the same lab board (#1315).
        try {
            for (const auto& r : ninferno::spec::load_exam(ninferno::spec::Registry::builtin())) {
                std::printf("%s | %s | %.2f bits | %s gain %.2f | measured %s | priced %s%s%s\n",
                            r.target_repo.c_str(), r.gpu.c_str(), r.target_bits, r.config.c_str(),
                            r.gain, ninferno::spec::load_label(r.measured).c_str(),
                            ninferno::spec::load_label(r.priced).c_str(),
                            r.skipped.empty() ? "" : " | skipped: ", r.skipped.c_str());
            }
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "spec-load-exam: %s\n", e.what());
            return 1;
        }
    }
    // A converted artifact's speculation round facts as the round cost reads them (#1315:
    // spec/artifact_round_facts.h), in the registry's "round_facts" form; no GPU.
    if (argc >= 2 && std::string_view(argv[1]) == "spec-round-facts") {
        // --board <PCI device id> --config <label>: the joint verify's R1 / RC there instead.
        std::vector<std::string> paths;
        std::uint32_t board = 0;
        std::string config;
        for (int i = 2; i < argc; ++i) {
            const std::string_view a(argv[i]);
            if (a == "--board" && i + 1 < argc) {
                try {
                    board = static_cast<std::uint32_t>(std::stoul(argv[++i], nullptr, 0));
                } catch (const std::exception&) {
                    std::fprintf(stderr, "spec-round-facts: --board takes a PCI device id\n");
                    return 2;
                }
            } else if (a == "--config" && i + 1 < argc) {
                config = argv[++i];
            } else {
                paths.emplace_back(a);
            }
        }
        if (paths.empty()) {
            std::fprintf(stderr, "usage: ninferno-serve spec-round-facts <artifact.ninferno> "
                                 "[<drafter.ninferno> ...] [--board 0x2b85 --config mtp:4]\n");
            return 2;
        }
        try {
            const ninferno::artifact::Reader reader(paths[0]);
            std::vector<ninferno::artifact::Reader> drafters;
            std::vector<const ninferno::artifact::Directory*> separate;
            for (std::size_t i = 1; i < paths.size(); ++i) { drafters.emplace_back(paths[i]); }
            for (const auto& d : drafters) { separate.push_back(&d.directory()); }
            const auto facts = ninferno::spec::artifact_round_facts(reader.directory(), separate);
            if (!facts) {
                std::fprintf(stderr,
                             "no round facts: no target matrices or no drafter component\n");
                return 1;
            }
            if (board == 0 || config.empty()) {
                std::printf("%s\n", ninferno::spec::round_facts_json(*facts).dump(1).c_str());
                return 0;
            }
            const auto rates = ninferno::spec::card_rates_of_board(board);
            if (!rates.known()) {
                std::fprintf(stderr, "board 0x%x: not in the facts table\n", board);
                return 1;
            }
            ninferno::spec::Profile p;
            p.overall.config = ninferno::spec::SpecConfig::parse(config);
            p.overall.tok_s  = 1.0;
            p.thinking = p.non_thinking = p.overall;
            const auto rows = ninferno::spec::artifact_proposal_rows(reader.directory());
            ninferno::spec::price_load(p, *facts, rates, &rows);
            const ninferno::spec::StepPrices steps(*facts, rates);
            std::printf("plain %.3f ms, a round %.3f ms\n", steps.plain().value_or(0) * 1e3,
                        steps.round(p.overall.config, rows).value_or(0) * 1e3);
            for (const auto& [label, scales] : p.joint_scale) {
                std::printf("%s", label.c_str());
                for (const auto& [streams, scale] : scales) {
                    std::printf(" %d:%.3f", streams, scale);
                }
                std::printf("\n");
            }
            // The plain step's price by streams, in one-request plain steps (what the pool rule
            // weighs a pool's turns by).
            std::printf("plain_step");
            for (const auto& [streams, scale] : p.plain_step_scale) {
                std::printf(" %d:%.3f", streams, scale);
            }
            std::printf("\n");
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "spec-round-facts: %s\n", e.what());
            return 1;
        }
    }
    // The cost model's CPU replica (#613): the kernel roofline's terms for a board of the facts
    // table, no GPU.
    if (argc >= 2 && std::string_view(argv[1]) == "price") {
        return ninferno::tools::price_main(argc - 1, argv + 1);
    }
    // The route analyzer of T 1-8 on a CPU for boards of the facts table: its priced routes of
    // each cell, cheapest first (route_analyzer_tool.h).
    if (argc >= 2 && std::string_view(argv[1]) == "route-analyzer") {
        return ninferno::tools::route_analyzer_main(argc - 1, argv + 1);
    }
    // A start's route lines asked again on a CPU against a board of the facts table (#612 step 10).
    if (argc >= 2 && std::string_view(argv[1]) == "replay-routes") {
        return ninferno::tools::replay_routes_main(argc - 1, argv + 1);
    }
    if (argc >= 2 && (std::string_view(argv[1]) == "spec-tune" ||
                      std::string_view(argv[1]) == "spec-reselect")) {
        const bool tune = std::string_view(argv[1]) == "spec-tune";
        ninferno::warn_removed_environment(tune ? "ninferno-serve spec-tune"
                                                : "ninferno-serve spec-reselect");
        // As `ninferno spec-tune` sets them (apps/cli/main.cpp): the artifact's own frontend and
        // the plan's workspace queries.
        ninferno::product::set_prompt_shape_source([](const std::filesystem::path& artifact) {
            return ninferno::runtime::prompt_shape_or_warn(artifact, {}, false);
        });
        ninferno::product::set_prompt_shape_files_source(
            [](const ninferno::product::PromptFrontendFiles& f) {
                return ninferno::runtime::prompt_shape_of_files_or_warn(
                    {f.tokenizer_json, f.tokenizer_config_json, f.chat_template_jinja,
                     f.generation_config_json},
                    "the GGUF's frontend", {}, false);
            });
        ninferno::runtime::register_plan_workspace_queries();
        ninferno::runtime::register_plan_moe_route_query();
        ninferno::runtime::register_plan_prefill_route_query();
        // The joint verify past 8 rows at the route analyzer\'s price of its linears (#1526).
        ninferno::spec::register_analyzer_linear_price();
        try {
            return tune ? ninferno::cli::run_spec_tune(argc, argv)
                        : ninferno::cli::run_spec_reselect(argc, argv);
        } catch (const std::exception& error) {
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
    }
#ifdef _WIN32
    // Waits of a millisecond (the scheduler's polls) last the 15.6 ms system tick otherwise.
    timeBeginPeriod(1);
#endif
    ninferno::serve::ServeOptions options;
    try {
        options = ninferno::serve::parse_serve_options(argc, argv);
    } catch (const std::invalid_argument& exception) {
        std::cerr << "ninferno-serve: " << exception.what() << '\n';
        std::cerr << ninferno::serve::serve_usage_text(argv[0]);
        return 1;
    } catch (const std::exception& exception) {
        std::cerr << "ninferno-serve: " << exception.what() << '\n';
        return 1;
    }
    if (options.help_requested) {
        std::cout << ninferno::serve::serve_usage_text(argv[0]);
        return 0;
    }
    if (options.version_requested) { return print_version(); }
    if (options.build_manifest_requested) { return print_build_manifest(); }
    // The plan without the weights sizes a family's workspace as a start does (#302), and its MoE
    // step reads the op's own route (#616 step 7), its prefill the selector's (#613 PR-9).
    ninferno::runtime::register_plan_workspace_queries();
    ninferno::runtime::register_plan_moe_route_query();
    ninferno::runtime::register_plan_prefill_route_query();
    // The joint verify past 8 rows at the route analyzer\'s price of its linears (#1526).
    ninferno::spec::register_analyzer_linear_price();
    // The prefill's tail calls come from the served frontend (DECISIONS 62).
    ninferno::product::set_prompt_shape_source(
        [chat_template = options.chat_template_path,
         prefix_reuse  = options.allow_prefix_reuse](const std::filesystem::path& artifact) {
            return ninferno::runtime::prompt_shape_or_warn(artifact, chat_template, prefix_reuse);
        });
    ninferno::product::set_prompt_shape_files_source(
        [chat_template = options.chat_template_path, prefix_reuse = options.allow_prefix_reuse](
            const ninferno::product::PromptFrontendFiles& f) {
            return ninferno::runtime::prompt_shape_of_files_or_warn(
                {f.tokenizer_json, f.tokenizer_config_json, f.chat_template_jinja,
                 f.generation_config_json},
                "the GGUF's frontend", chat_template, prefix_reuse);
        });
    // A removed NINFERNO_* decision variable changes nothing: say so once.
    ninferno::warn_removed_environment("ninferno-serve");
    if (!options.drafter_registry.empty()) {
        ninferno::spec::Registry::use_file(options.drafter_registry);
    }
    // The GPU --device names, counted in PCI bus order whatever order CUDA enumerates them in;
    // the model's fit check, the request log and the Engine all see its ordinal.
    try {
        options.device = ninferno::select_device(options.device_selector);
    } catch (const std::invalid_argument& error) {
        std::cerr << "ninferno-serve: " << error.what() << '\n';
        return 1;
    }

    ninferno::product::LoggingRuntime logging(
        {.logger_name  = "ninferno-serve",
         .level        = options.log_level,
         .presentation = ninferno::product::LogPresentation::Service});
    const std::shared_ptr<spdlog::logger> logger = logging.logger();
    const TerminateLog terminate_log(*logger);
    ninferno::product::StartupLogRenderer startup_log(logging);
    ninferno::serve::OperationalLog operational_log(logger);
    if (const std::string note =
            ninferno::visible_devices_note(options.device, options.device_selector);
        !note.empty()) {
        logger->info("device | {}", note);
    }
    bool serving = false;

    try {
        // --plan --no-load: the plan from the model's header or config and the device's facts,
        // on stdout; no weights are loaded or downloaded and no GPU is needed.
        if (options.plan_only && options.plan_no_load) {
            const ninferno::serve::OfflinePlan plan = ninferno::serve::plan_without_load(options);
            std::cout << (options.plan_json ? plan.json.dump(1) + '\n' : plan.text);
            std::cout.flush();
            return plan.fits ? 0 : 2;
        }
        // The driver takes a fifth of a second to open the card: beside the reading that comes
        // before the first question about it.
        const auto beside = [](auto work) {
            return std::async(std::launch::async, [work = std::move(work)] {
                try {
                    work();
                } catch (const std::exception&) {} // whoever asks next says why
            });
        };
        std::future<void> card, tokenizer;
        // Every step up to the engine reads the artifact's directory: parsed once.
        std::optional<ninferno::artifact::ScopedDirectories> directories(std::in_place);
        if (!options.prepare_only) { // (which may need none)
            card = beside([device = options.device] {
                (void)ninferno::product::plan_device_of_cuda(device, true);
            });
        }
        // The model named on the command line, as an artifact: fetched and converted first when
        // it is a hub id or a checkpoint (serve/model_source.h).
        const ninferno::serve::ModelSource source =
            ninferno::serve::resolve_model_source(options, [&](const std::string& line) {
                // A line the acquisition marks "warning: " (a drafter left out) is a WARN line.
                constexpr std::string_view kWarning = "warning: ";
                if (line.starts_with(kWarning)) {
                    logger->warn("model | {}", line.substr(kWarning.size()));
                } else {
                    logger->info("model | {}", line);
                }
            });
        options.artifact_path = source.artifact_path;
        // The quantization was chosen for each stream's own context: the start keeps it as the
        // ceiling of its automatic context (a busy card still steps down a rung).
        if (source.planned_context != 0 && options.max_context == 0 &&
            options.max_context_cap == 0) {
            options.max_context_cap = source.planned_context;
        }
        if (source.kind == ninferno::serve::ModelSource::Kind::Hub &&
            !options.model_id_override.has_value()) {
            options.model_id_override = source.repo; // served under its hub id
        }
        if (options.prepare_only) {
            logger->info("model | prepared {}", options.artifact_path);
            return 0;
        }
        if (!options.plan_only) { // the load's, built beside the choice
            tokenizer = beside(
                [path = options.artifact_path] { ninferno::runtime::build_start_tokenizer(path); });
        }
        // --activations given that the model's family does not run: refused before any weight
        // loads, with the plan's words (product::activation_refusal), not run at another mode.
        if (options.activations_given) {
            ninferno::product::refuse_unrun_activations_at_start(options.artifact_path,
                                                                 options.activations);
        }
        // --kv-dtype given that the model does not take (its family's codecs, its head width):
        // refused the same way (product::kv_refusal).
        if (options.kv_cache) {
            ninferno::product::refuse_unrun_kv_at_start(options.artifact_path, *options.kv_cache);
        }
        // An explicit --spec the model does not run (its family's backends and depths, the
        // proposal head --lm-head-draft names): refused the same way (product::spec_refusal).
        if (!options.speculation_from_profile &&
            options.speculative.backend != ninferno::SpeculativeBackend::None) {
            ninferno::product::refuse_unrun_spec_at_start(options.artifact_path,
                                                          options.speculative);
        }
        // What a refusal for the card's memory adds: the same request with the experts in system
        // RAM, its axes chosen for that.
        const auto offload_advice = [&options, asked = options] {
            if (options.expert_offload != ninferno::ExpertOffload::Off) { return std::string(); }
            ninferno::serve::ServeOptions of_artifact = asked;
            of_artifact.model_source                  = asked.artifact_path;
            return ninferno::serve::offload_advice(std::move(of_artifact));
        };
        const auto advised = [&](const ninferno::CapacityError& refused) {
            const std::string advice = offload_advice();
            return ninferno::CapacityError(refused.what() +
                                           (advice.empty() ? advice : " " + advice + "."));
        };
        // The axes the user left to the engine (--kv-dtype auto, no --activations, no
        // --state-dtype): the configuration choice for this artifact on this GPU
        // (product/choice/choice.h through serve/plan_offline.h).
        const auto choose_axes = [&] {
            if (const auto axes = ninferno::serve::choose_served_axes(
                    options, [&](const std::string& line) { logger->info("choice | {}", line); })) {
                if (!axes->offload_why.empty()) {
                    options.expert_offload = ninferno::ExpertOffload::Auto;
                }
                if (axes->kv) { options.kv_cache = axes->kv; }
                if (axes->activations) { options.activations = *axes->activations; }
                if (axes->state) { options.recurrent_state = axes->state; }
                if (axes->ring) { options.sliding_kv_cache = *axes->ring; }
                if (axes->chunk) { // the widest; not explicit (product::apply_start_axes)
                    options.prefill_chunk = *axes->chunk;
                    // Decided by the choice: no wider automatic rung (#1483).
                    options.prefill_chunk_by_choice     = axes->chunk_by_speed;
                    options.prefill_chunk_narrowed_from = axes->chunk_narrowed_from;
                }
                // The drafter the choice weighed for --spec auto: plain decode, or the profile
                // chosen again for its mode.
                if (axes->drafter && options.speculation_from_profile) {
                    if (*axes->drafter == ninferno::spec::Mode::None) {
                        options.speculation_from_profile    = false;
                        options.speculation_plain_by_choice = true;
                        logger->info(
                            "choice | speculation: plain decode, the configuration choice's");
                    } else {
                        options.speculation_mode = axes->drafter;
                        options.plain_axes       = axes->plain;
                    }
                }
            }
        };
        ninferno::serve::ServeOptions asked = options;
        asked.model_source                  = asked.artifact_path; // what offload_advice reads
        choose_axes();
        // After the engine refused the whole model (serve::offload_instead).
        const auto take_offload_instead = [&] {
            if (options.expert_offload != ninferno::ExpertOffload::Off) { return false; }
            const std::string holds = ninferno::serve::offload_instead(asked);
            if (holds.empty()) { return false; }
            logger->info("choice | the whole model does not fit: {} (--expert-offload off refuses "
                         "instead)",
                         holds);
            options = asked;
            choose_axes();
            return true;
        };
        // --plan: the plan ladder and the rung the free memory picks now, on stdout; nothing is
        // bound or served.
        if (options.plan_only) {
            ninferno::serve::ServePlan plan;
            const auto planned = [&] {
                plan = ninferno::serve::GenerationService::plan(options);
                return plan.plan.rung != 0 || (plan.plain && plan.plain->rung != 0);
            };
            bool fits = false;
            try {
                fits = planned() || (take_offload_instead() && planned());
            } catch (const ninferno::CapacityError& refused) {
                if (!take_offload_instead()) { throw advised(refused); }
                fits = planned();
            }
            if (!fits) {
                if (std::string advice = offload_advice(); !advice.empty()) {
                    plan.plan.advice.push_back(std::move(advice));
                }
            }
            std::cout << (options.plan_json
                              ? ninferno::serve::render_plan_json(plan) + '\n'
                              : ninferno::serve::render_plan_text(plan, options.max_concurrency));
            std::cout.flush();
            return fits ? 0 : 2;
        }

        ninferno::serve::HttpServer server(options, logger);
        if (!server.bind()) {
            operational_log.bind_failure(options.host, options.port);
            return 1;
        }

        std::optional<ninferno::serve::GenerationService> started;
        try {
            started.emplace(options, startup_log.observer());
        } catch (const ninferno::CapacityError& refused) {
            if (!take_offload_instead()) { throw advised(refused); }
            started.emplace(options, startup_log.observer());
        }
        ninferno::serve::GenerationService& service = *started;
        directories.reset();
        startup_log.engine_ready(service.load_summary());
        operational_log.engine_capacity(service);

        using Clock                            = std::chrono::steady_clock;
        const Clock::time_point warmup_started = Clock::now();
        operational_log.warmup_started();
        try {
            service.warmup();
        } catch (const std::exception& exception) {
            const double seconds =
                std::chrono::duration<double>(Clock::now() - warmup_started).count();
            operational_log.warmup_failure(seconds, exception.what());
            return 1;
        }
        operational_log.warmup_complete(
            std::chrono::duration<double>(Clock::now() - warmup_started).count());
        server.attach(service);

        g_server.store(&server);
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);
#ifdef _WIN32
        SetConsoleCtrlHandler(handle_console_event, TRUE); // handle_console_event's rules
#endif

        serving = true;
        operational_log.server_ready(options.host, options.port, server.public_model_id(),
                                     !options.api_key.empty());
        if (const auto warning = ninferno::serve::open_bind_warning(
                options.host, options.port, !options.api_key.empty());
            !warning.empty()) {
            logger->warn("{}", warning);
        }
        logger->info("{}", ninferno::serve::remote_media_notice(options));
        // A newer release, said once in the log; off the serving path (a dead network costs
        // nothing but this thread's few seconds).
        std::thread([logger] {
            try {
                const auto release =
                    ninferno::update::check({.current = NINFERNO_VERSION_STRING,
                                             .refused = [&logger](const std::string& why) {
                                                 logger->warn("update | {}", why);
                                             }});
                if (!release) { return; }
                if (const auto line = ninferno::update::notice(*release); !line.empty()) {
                    logger->warn("update | {}", line);
                }
            } catch (const std::exception& exception) {
                // Only a notice: a damaged update cache must not end the server.
                logger->debug("update | check failed: {}", exception.what());
            }
        }).detach();

        const bool ok = server.listen();
        g_server.store(nullptr);
        // Teardown: a signal now ends the process, as before serving.
        std::signal(SIGINT, SIG_DFL);
        std::signal(SIGTERM, SIG_DFL);
#ifdef _WIN32
        SetConsoleCtrlHandler(handle_console_event, FALSE);
#endif
        if (!ok) {
            operational_log.listen_failure(options.host, options.port);
            return 1;
        }
        operational_log.server_stopped();
        if (server.engine_failed()) {
            // The Engine ended, usually on a failed device: unwinding would free Device memory
            // through a context with a sticky error, which can block or abort before the exit
            // code reaches the supervisor. The driver reclaims a process that just ends.
            logger->flush();
            ninferno::sys::leave(1);
        }
        return 0;
    } catch (const ninferno::convert::HubTransportError& exception) {
        // The hub did not answer (or answered 408 / 429 / 5xx): a later try may pass, which the
        // exit code says to a caller (ninferno-ui's plan, #1147) without reading the words.
        g_server.store(nullptr);
        operational_log.server_failure(serving, exception.what());
        return ninferno::convert::kHubTransportExit;
    } catch (const std::exception& exception) {
        g_server.store(nullptr);
        operational_log.server_failure(serving, exception.what());
        return 1;
    }
}

} // namespace

// Not by exit(): the check for a newer release may be in the middle of its request and a grammar
// still compiling, on threads nobody waits for (#1715).
int main(int argc, char** argv) { ninferno::sys::leave(run(argc, argv)); }
