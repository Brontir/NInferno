#include "options.h"

#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

ninferno::cli::Options parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return ninferno::cli::parse_options(static_cast<int>(argv.size()), argv.data());
}

bool rejects(const std::function<void()>& operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;
    const ninferno::cli::Options configured =
        parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--thinking-budget", "37"});
    failures += check(configured.thinking_budget == 37,
                      "--thinking-budget did not preserve its positive value");
    failures +=
        check(parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "-h"}).help_requested,
              "-h after other arguments is not a help request");
    failures += check(
        parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--ngram-draft-tokens", "0"})
                .speculative.ngram_draft_tokens == 0,
        "--ngram-draft-tokens 0 (no copy rounds) was not accepted");
    const auto side_drafts = [](const std::string& value) {
        return parse(
                   {"ninferno-cli", "model.ninferno", "--prompt", "hello", "--side-drafts", value})
            .speculative.side_draft_tokens;
    };
    failures += check(configured.speculative.side_draft_tokens ==
                              ninferno::SpeculativeOptions::kSideDraftsAuto &&
                          side_drafts("off") == 0 && side_drafts("14") == 14 &&
                          rejects([&] { (void)side_drafts("15"); }),
                      "--side-drafts was not parsed (default: by the round's price)");
    failures += check(
        configured.speculative.stop_chains &&
            !parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--stop-chains", "off"})
                 .speculative.stop_chains,
        "--stop-chains was not parsed (default: auto)");
    failures += check(ninferno::cli::usage_text("ninferno-cli").find("--thinking-budget") !=
                          std::string::npos,
                      "CLI help omits --thinking-budget");
    failures += check(rejects([] {
                          (void)parse({"ninferno-cli", "model.ninferno", "--prompt", "hello",
                                       "--thinking-budget", "0"});
                      }),
                      "zero --thinking-budget was accepted");
    failures += check(rejects([] {
                          (void)parse({"ninferno-cli", "model.ninferno", "--prompt", "hello",
                                       "--thinking-budget", "8", "--no-thinking"});
                      }),
                      "--thinking-budget was accepted with --no-thinking");
    const ninferno::cli::Options with_effort =
        parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--thinking-budget", "8",
               "--reasoning-effort", "medium"});
    failures += check(with_effort.thinking_budget == 8 && with_effort.reasoning_effort,
                      "thinking budget did not coexist with reasoning effort");
    const ninferno::cli::Options dflash_vision =
        parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--vision", "--spec",
               "dflash", "--draft-tokens", "7"});
    failures +=
        check(dflash_vision.enable_vision &&
                  dflash_vision.speculative.backend == ninferno::SpeculativeBackend::DFlash &&
                  dflash_vision.speculative.draft_tokens == 7,
              "CLI did not preserve the combined DFlash and Vision startup features");
    for (const auto k : {1U, 2U, 7U, 15U}) {
        const auto dflash2 = parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--spec",
                                    "dflash2", "--draft-tokens", std::to_string(k)});
        failures += check(dflash2.speculative.backend == ninferno::SpeculativeBackend::DFlash2 &&
                              dflash2.speculative.draft_tokens == k,
                          "CLI did not preserve the DFlash2 draft count");
    }
    for (const auto k : {0U, 16U}) {
        failures +=
            check(rejects([&] {
                      (void)parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--spec",
                                   "dflash2", "--draft-tokens", std::to_string(k)});
                  }),
                  "CLI accepted an unsupported DFlash2 draft count");
    }
    const auto plain_default = parse({"ninferno-cli", "model.ninferno", "--prompt", "hello"});
    failures += check(!plain_default.spec_explicit && !plain_default.acceptance_floor,
                      "without --spec the model's profile decides");
    const auto none =
        parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--spec", "none"});
    failures += check(none.spec_explicit &&
                          none.speculative.backend == ninferno::SpeculativeBackend::None,
                      "--spec none turns speculation off explicitly");
    const auto automatic = parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--spec",
                                  "auto", "--acceptance-floor", "1.5"});
    failures += check(!automatic.spec_explicit && automatic.acceptance_floor &&
                          *automatic.acceptance_floor == 1.5F,
                      "--spec auto and --acceptance-floor");
    failures += check(
        parse({"ninferno-cli", "model.ninferno", "--prompt", "hello"}).activations ==
                ninferno::kDefaultActivationMode &&
            parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--activations", "exact"})
                    .activations == ninferno::ActivationMode::Exact &&
            parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--activations", "fast"})
                    .activations == ninferno::ActivationMode::Fast,
        "--activations exact|fast");
    failures += check(rejects([] {
                          (void)parse({"ninferno-cli", "model.ninferno", "--prompt", "hello",
                                       "--activations", "a16"});
                      }),
                      "--activations accepted an unknown mode");
    const ninferno::cli::Options nvfp4 =
        parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--kv-dtype", "nvfp4"});
    failures += check(nvfp4.kv_cache == ninferno::KvCacheStorage::Nvfp4Group16,
                      "--kv-dtype nvfp4 did not select group-16 NVFP4 KV");
    const ninferno::cli::Options k8v4 =
        parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--kv-dtype", "k8v4"});
    failures += check(k8v4.kv_cache == ninferno::KvCacheStorage::Fp8KeyNvfp4Value,
                      "--kv-dtype k8v4 did not select asymmetric K8V4 KV");
    // Without --kv-dtype, or with auto, the model family chooses the KV storage.
    failures += check(
        !parse({"ninferno-cli", "model.ninferno", "--prompt", "hello"}).kv_cache.has_value() &&
            !parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--kv-dtype", "auto"})
                 .kv_cache.has_value(),
        "the KV storage is not the family's by default and with --kv-dtype auto");
    const std::string help = ninferno::cli::usage_text("ninferno-cli");
    failures +=
        check(help.find("nvfp4") != std::string::npos && help.find("k8v4") != std::string::npos,
              "CLI help omits a production KV storage mode");
    const ninferno::cli::Options logging =
        parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--log-level", "debug"});
    failures += check(logging.log_level == ninferno::product::LogLevel::Debug,
                      "CLI log level was not parsed");
    failures += check(help.find("--log-level") != std::string::npos,
                      "CLI help omits the log-level control");
    failures += check(rejects([] {
                          (void)parse({"ninferno-cli", "model.ninferno", "--prompt", "hello",
                                       "--log-level", "verbose"});
                      }),
                      "CLI accepted an unknown log level");
    failures += check(
        rejects([] {
            (void)parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--top-k", "65"});
        }),
        "CLI accepted top_k beyond the executable candidate domain");
    // The decode pacing, maintainer and drafter-registry options (docs/maintainer/environment.md).
    const ninferno::cli::Options lab = parse({"ninferno-cli",
                                              "model.ninferno",
                                              "--prompt",
                                              "hello",
                                              "--decode-steps",
                                              "4",
                                              "--decode-wait",
                                              "block",
                                              "--cuda-sync",
                                              "blocking",
                                              "--route-table",
                                              "t.json",
                                              "--route-dir",
                                              "routes",
                                              "--debug-prefill-cuts",
                                              "700,900",
                                              "--debug-poison",
                                              "nan",
                                              "--debug-poison-skip",
                                              "kv,state",
                                              "--artifact-io",
                                              "buffered",
                                              "--drafter-registry",
                                              "registry.json",
                                              "--prefill-route",
                                              "w4a8",
                                              "--decode-route",
                                              "r8",
                                              "--moe-path",
                                              "fused",
                                              "--weight-walk",
                                              "off",
                                              "--round-tiles",
                                              "on",
                                              "--start-timing",
                                              "retune"});
    failures += check(lab.pacing.steps == 4 && lab.pacing.wait == ninferno::DecodeWait::Block &&
                          lab.pacing.cuda_sync == ninferno::CudaSyncSchedule::Blocking,
                      "decode pacing options were not parsed");
    failures +=
        check(lab.maintainer.route_table == "t.json" && lab.maintainer.route_dir == "routes" &&
                  lab.maintainer.debug_prefill_cuts == std::vector<std::uint64_t>{700, 900} &&
                  lab.maintainer.debug_poison == std::uint8_t{0xFF} &&
                  lab.maintainer.debug_poison_skip == std::vector<std::string>{"kv", "state"} &&
                  lab.maintainer.artifact_io == ninferno::ArtifactIo::Buffered &&
                  lab.drafter_registry == "registry.json" &&
                  lab.maintainer.prefill_route == ninferno::PrefillRoute::W4a8 &&
                  lab.maintainer.decode_route == ninferno::DecodeRoute::R8 &&
                  lab.maintainer.moe_path == ninferno::MoePath::Fused &&
                  lab.maintainer.weight_walk == ninferno::WeightWalkMode::Off &&
                  lab.maintainer.round_tiles == ninferno::RoundTiles::On &&
                  lab.maintainer.start_timing == ninferno::TuneMode::Retune,
              "maintainer options were not parsed");
    // A start times its calls and its rounds unless told otherwise.
    failures += check(
        ninferno::MaintainerOptions{}.start_timing == ninferno::TuneMode::On &&
            ninferno::MaintainerOptions{}.round_tiles == ninferno::RoundTiles::Auto &&
            parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--start-timing", "off",
                   "--round-tiles", "off"})
                    .maintainer.start_timing == ninferno::TuneMode::Off,
        "--start-timing is not on and --round-tiles not auto by default, or off was not read");
    failures += check(
        parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", "--decode-steps", "auto"})
                .pacing.steps == 0,
        "--decode-steps auto is not the default");
    for (const std::vector<std::string>& bad : {std::vector<std::string>{"--decode-steps", "33"},
                                                {"--decode-steps", "0"},
                                                {"--decode-wait", "sleep"},
                                                {"--cuda-sync", "busy"},
                                                {"--dense-tune", "yes"},
                                                {"--debug-poison", "300"},
                                                {"--prefill-route", "fp8"},
                                                {"--decode-route", "rmma"},
                                                {"--moe-path", "sparse"},
                                                {"--weight-walk", "always"},
                                                {"--round-tiles", "always"},
                                                {"--start-timing", "auto"},
                                                {"--route-policy", "auto"}}) {
        std::vector<std::string> arguments{"ninferno-cli", "model.ninferno", "--prompt", "hello"};
        arguments.insert(arguments.end(), bad.begin(), bad.end());
        failures += check(rejects([&] { (void)parse(arguments); }),
                          ("CLI accepted " + bad[0] + " " + bad[1]).c_str());
    }
    for (const char* flag :
         {"--decode-steps", "--decode-wait", "--cuda-sync", "--route-table", "--route-dir",
          "--debug-prefill-cuts", "--debug-poison", "--drafter-registry", "--prefill-route",
          "--decode-route", "--moe-path", "--route-policy", "--weight-walk", "--round-tiles",
          "--start-timing"}) {
        failures += check(help.find(flag) != std::string::npos,
                          (std::string("CLI help omits ") + flag).c_str());
    }
    // The lab tuners time kernels on the machine: ninferno refuses them, and its help names none.
    for (const char* flag : {"--dense-tune", "--moe-tune", "--tune-cache"}) {
        failures += check(help.find(flag) == std::string::npos,
                          (std::string("CLI help names the tuner flag ") + flag).c_str());
        bool refused = false;
        try {
            (void)parse({"ninferno-cli", "model.ninferno", "--prompt", "hello", flag, "on"});
        } catch (const std::invalid_argument& error) {
            refused =
                std::string(error.what()).find("is a lab tuner's option") != std::string::npos;
        }
        failures += check(refused, (std::string("CLI accepted the tuner flag ") + flag).c_str());
    }
    return failures == 0 ? 0 : 1;
}
