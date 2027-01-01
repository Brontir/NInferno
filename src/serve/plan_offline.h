#pragma once

// ninferno-serve's plan without the weights (--plan --no-load) and the quantization a GGUF hub
// repository is fetched at without --quant: the model's facts from what it says about itself
// (a hub listing and one GGUF header, a config.json, a local GGUF, checkpoint or artifact), never
// a download of its weights, planned by product/plan/plan_quants.h with the Engine options the
// server builds (engine_options_of) and the speculation it would resolve.

#include "product/plan/plan_choice.h"
#include "product/plan/plan_speculation.h"
#include "serve/serve_options.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

namespace ninferno::serve {

// What a request holds with the routed experts in system RAM and a cache of them on the card.
struct OffloadedFit {
    std::string quant; // the quantization it was planned at, where the request names none
    runtime::PlanRung rung;
    std::uint32_t concurrency = 0;
    std::uint32_t cache_mib   = 0;
    std::uint64_t host_bytes  = 0; // of the experts
};

struct OfflinePlan {
    std::string text;    // the terminal report
    nlohmann::json json; // "ninferno-dry-plan/1"
    bool fits = false;   // the chosen plan fits (exit code 0, else 2)
    std::string reason;  // why it does not ("" when it fits)
    // The model has routed experts its family runs under --expert-offload (the options a refusal
    // names).
    bool expert_offload = false;
    // Under --expert-offload, what the plan that fits holds; without it, where no plan fits, what
    // the same request would hold under --expert-offload auto. None where the host cannot pin
    // every expert.
    std::optional<OffloadedFit> offloaded;
    // Of the chosen rung, for the comparison of two starts (offload_choice): the tokens its pool
    // holds, the chunk, and the seconds of the request mix (product::start_seconds).
    std::uint64_t kv_tokens = 0;
    std::uint32_t chunk     = 0;
    std::optional<double> seconds;
    std::uint64_t cached_expert_bytes = 0; // under the offload: what its cache holds
    std::uint64_t expert_bytes        = 0; // the model's routed experts
};

// "--expert-offload auto holds 32,768 tokens x 4 contexts (...)", for a refusal and a plan.
[[nodiscard]] std::string describe(const OffloadedFit& fit);
// The same for a start the card's memory refused, planned at the free memory now: "" where the
// offload is not on offer, or the model or the card cannot be read.
[[nodiscard]] std::string offload_advice(ServeOptions options);

// Whether a start without --expert-offload keeps the experts in system RAM by itself
// (DECISIONS 457): where the start that holds the whole model on the card does not fit, holds fewer
// tokens than the requests ask for, or is priced slower for them, and the host can pin every
// expert. `why` says so in words; "" where the model stays whole. `asks_nothing`: an automatic
// context asks for kExpertOffloadContext tokens a request, as the cache's size does.
struct OffloadChoice {
    bool offload = false;
    std::string why;
};

[[nodiscard]] OffloadChoice offload_choice(ServeOptions options);
// The rule itself, of the two plans.
[[nodiscard]] OffloadChoice offload_choice(const OfflinePlan& whole, const OfflinePlan& offloaded,
                                           std::uint64_t asked_tokens);

// --plan --no-load. Throws std::runtime_error when the model cannot be read (no listing offline,
// no header) or the device cannot be (no GPU and no --plan-device). `weight_bytes`: a safetensors
// model's weights planned at these bytes instead of its files' (what a conversion writes at least).
[[nodiscard]] OfflinePlan plan_without_load(const ServeOptions& options,
                                            std::optional<std::uint64_t> weight_bytes = std::nullopt);

// Before a GGUF hub repository is downloaded without --quant: the largest quantization that fits
// the asked context x --max-concurrency on an idle card of this GPU's class (the rule logs its
// line through `log`). nullopt when the rule does not apply (not a GGUF repository, the listing or
// the GPU unreadable): the fetch then takes its own default. Throws std::runtime_error when no
// quantization fits, before anything is downloaded.
//
// `launch_context`: under an automatic context with several streams, the own context per stream
// the quantization was chosen for: the start pins --max-context to it (ninferno-ui's launch does
// the same), so the streams never share one pool silently. 0 otherwise.
struct HubQuantChoice {
    std::string quant;
    std::uint32_t launch_context = 0;
    // The choice at it drafts with a separate drafter of the model (DECISIONS 45): the
    // start attaches the GGUF model's drafters (a separate download), as --with-drafters does.
    bool drafters = false;
    // With `drafters`: the speculation that rests on the drafter and what it was measured to gain
    // on this card ("dflash2:7, 1.31x plain decode as measured"), for the start's log line.
    std::string drafter_note;
};

[[nodiscard]] std::optional<HubQuantChoice>
largest_fitting_hub_quant(const ServeOptions& options,
                          const std::function<void(const std::string&)>& log);

// Whether a start of a GGUF hub model with --quant attaches its separate drafters: with
// --with-drafters; else when the choice at that quantization drafts with one (the plan without
// weights on this GPU, as largest_fitting_hub_quant's HubQuantChoice::drafters). False when it
// cannot be planned (logged).
[[nodiscard]] bool hub_start_attaches_drafters(const ServeOptions& options,
                                               const std::function<void(const std::string&)>& log,
                                               std::string* note = nullptr);

// What a start that attaches a separate drafter says it is worth: the served speculation's label
// and the gain over plain decode its profile measured for this card (SpeculationReport::gains,
// else the thinking variant of that label), or that none was measured here.
[[nodiscard]] std::string drafter_gain_note(const product::SpeculationReport& with);

// --drafter REPO (ServeOptions::named_drafter) before anything is downloaded: the drafter's
// config and tokenizer checked against the hub model's facts and tokenizer (read as the plan reads
// them). Throws std::runtime_error with the plain reason when it does not fit ("its tokenizer
// differs from the model's: speculation would never accept"); logs its kind when it does. Says
// which registry drafter it is (the same repository at its pinned commit, or byte-identical
// weights and config: convert::registry_equivalent; "" another) and the commit it was checked at.
// Empty without one.
struct NamedDrafterCheck {
    std::string registry_drafter;
    std::string registry_source; // that one's repo@revision
    std::string commit;
};

NamedDrafterCheck
check_named_drafter_before_download(const ServeOptions& options,
                                    const std::function<void(const std::string&)>& log);

// The axes a start leaves to the engine (--kv-dtype auto, no --activations, no --state-dtype, no
// --sliding-kv-dtype), chosen for the artifact at `options.artifact_path` on this GPU by the
// configuration choice (product/plan/plan_choice.h). Its line goes to `log`. nullopt: every axis
// pinned, no GPU facts, the shape unknown, or nothing fits (the start then plans as before and
// says why).
[[nodiscard]] std::optional<product::StartAxes>
choose_served_axes(const ServeOptions& options, const std::function<void(const std::string&)>& log);

} // namespace ninferno::serve
