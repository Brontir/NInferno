// The plan without the weights (src/runtime/engine/plan_dry_run.h, src/product/plan/): the seams a
// start shares with it give the same ladder, the dry run is total and monotone over many models,
// cards, contexts, streams and codecs, the quant rule picks the largest that fits, the
// family table agrees with the Engine's, ninferno-ui's launch options are ninferno-serve's, and
// the speculation report follows the start's order. CPU, no network, no GPU.

#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "convert/cache.h"
#include "convert/drafters.h"
#include "convert/ggml_quants.h"
#include "convert_native/gguf_writer.h"
#include "core/device_class.h"
#include "core/weight_view.h"
#include "product/choice/choice_constants.h"
#include "product/plan/plan_cached.h"
#include "product/plan/plan_choice.h"
#include "product/plan/plan_facts.h"
#include "product/plan/plan_quants.h"
#include "product/plan/plan_speculation.h"
#include "runtime/engine/family_registry.h"
#include "runtime/engine/kv_capacity.h"
#include "models/qwen3_5/program/planning/sequence_bytes.h"
#include "runtime/engine/plan_dry_run.h"
#include "runtime/engine/plan_moe_routes.h"
#include "runtime/engine/quant_rule.h"
#include "runtime/engine/plan_ladder.h"
#include "serve/generation_service.h"
#include "serve/serve_options.h"
#include "spec/engine_support.h"
#include "spec/registry.h"

#include <algorithm>
#include <map>
#include <random>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace rt = ninferno::runtime;
namespace pr = ninferno::product;
using ninferno::EngineOptions;
using ninferno::KvCacheStorage;
using ninferno::KvCapacityPolicy;

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

// The state the family planner lays out (plan_facts.cpp reads it from a header or a config).
ninferno::models::StateShape state(ninferno::models::StateFamily family, std::uint32_t full,
                                   std::int32_t kv, std::int32_t dim, std::uint32_t sliding,
                                   std::int32_t sliding_kv, std::int32_t sliding_dim,
                                   std::uint32_t window, std::uint32_t recurrent,
                                   std::int32_t value_heads, std::int32_t value_dim,
                                   std::int32_t key_heads, std::int32_t key_dim, std::int32_t conv,
                                   std::int32_t hidden, std::int32_t vocab) {
    return {.family           = family,
            .full_layers      = full,
            .kv_heads         = kv,
            .head_dim         = dim,
            .sliding_layers   = sliding,
            .sliding_kv_heads = sliding_kv,
            .sliding_head_dim = sliding_dim,
            .window           = window,
            .recurrent_layers = recurrent,
            .value_heads      = value_heads,
            .value_dim        = value_dim,
            .key_heads        = key_heads,
            .key_dim          = key_dim,
            .conv_kernel      = conv,
            .hidden           = hidden,
            .output_rows      = vocab,
            .public_tokens    = vocab};
}

using ninferno::models::StateFamily;

// Synthetic shapes (the arithmetic of the lab's models, rounded).
rt::PlanModelFacts qwen27b(std::uint64_t weights) {
    rt::PlanModelFacts m;
    m.model_type               = "qwen3_5_text";
    m.architecture             = "qwen35";
    m.native_context           = 262144;
    m.full_layers              = 16;
    m.full_kv_heads_total      = 16 * 4;
    m.full_key_dim             = 256;
    m.full_value_dim           = 256;
    m.recurrent_layers         = 48;
    m.recurrent_state_elements = 48ULL * 48 * 128 * 128;
    m.recurrent_conv_bytes     = 48ULL * 3 * (6144 + 2 * 16 * 128) * 2;
    m.hidden                   = 5120;
    m.ffn_active               = 17408;
    m.vocab                    = 248320;
    m.params                   = 27e9;
    m.weight_bytes             = weights;
    m.weight_basis             = rt::WeightBasis::FileSize;
    m.state =
        state(StateFamily::Qwen35, 16, 4, 256, 0, 0, 0, 0, 48, 48, 128, 16, 128, 4, 5120, 248320);
    m.offline_bytes = true;
    return m;
}

rt::PlanModelFacts moe35b(std::uint64_t weights) {
    rt::PlanModelFacts m       = qwen27b(weights);
    m.model_type               = "qwen3_5_moe_text";
    m.full_layers              = 10;
    m.full_kv_heads_total      = 10 * 2;
    m.recurrent_layers         = 30;
    m.recurrent_state_elements = 30ULL * 32 * 128 * 128;
    m.recurrent_conv_bytes     = 30ULL * 3 * (4096 + 2 * 16 * 128) * 2;
    m.hidden                   = 2048;
    m.ffn_active               = 8 * 512 + 512;
    m.params                   = 35e9;
    m.state =
        state(StateFamily::Qwen35, 10, 2, 256, 0, 0, 0, 0, 30, 32, 128, 16, 128, 4, 2048, 248320);
    return m;
}

rt::PlanModelFacts gemma31b(std::uint64_t weights) {
    rt::PlanModelFacts m;
    m.model_type             = "gemma4_text";
    m.architecture           = "gemma4";
    m.native_context         = 262144;
    m.full_layers            = 10;
    m.full_kv_heads_total    = 10 * 4;
    m.full_key_dim           = 512;
    m.full_value_dim         = 512;
    m.sliding_layers         = 50;
    m.sliding_kv_heads_total = 50 * 16;
    m.sliding_key_dim        = 256;
    m.sliding_value_dim      = 256;
    m.window                 = 1024;
    m.hidden                 = 5376;
    m.ffn_active             = 21504;
    m.vocab                  = 262144;
    m.params                 = 31e9;
    m.weight_bytes           = weights;
    m.state =
        state(StateFamily::Gemma4, 10, 4, 512, 50, 16, 256, 1024, 0, 0, 0, 0, 0, 0, 5376, 262144);
    m.offline_bytes = true;
    return m;
}

rt::PlanModelFacts gptoss20b(std::uint64_t weights) {
    rt::PlanModelFacts m;
    m.model_type             = "moe_decoder";
    m.architecture           = "gpt-oss";
    m.native_context         = 131072;
    m.full_layers            = 12;
    m.full_kv_heads_total    = 12 * 8;
    m.full_key_dim           = 64;
    m.full_value_dim         = 64;
    m.sliding_layers         = 12;
    m.sliding_kv_heads_total = 12 * 8;
    m.sliding_key_dim        = 64;
    m.sliding_value_dim      = 64;
    m.window                 = 128;
    m.hidden                 = 2880;
    m.ffn_active             = 4 * 2880;
    m.vocab                  = 201088;
    m.params                 = 21e9;
    m.weight_bytes           = weights;
    m.state =
        state(StateFamily::DenseDecoder, 12, 8, 64, 12, 8, 64, 128, 0, 0, 0, 0, 0, 0, 2880, 201088);
    m.offline_bytes = true;
    return m;
}

rt::PlanModelFacts nemotron30b(std::uint64_t weights) {
    rt::PlanModelFacts m;
    m.model_type               = "nemotron_h";
    m.architecture             = "nemotron_h_moe";
    m.native_context           = 262144;
    m.full_layers              = 6;
    m.full_kv_heads_total      = 6 * 2;
    m.full_key_dim             = 128;
    m.full_value_dim           = 128;
    m.recurrent_layers         = 23;
    m.recurrent_state_elements = 23ULL * 64 * 64 * 128;
    m.recurrent_conv_bytes     = 23ULL * 3 * (4096 + 2 * 8 * 128) * 2;
    m.hidden                   = 2688;
    m.ffn_active               = 6 * 1856 + 3712;
    m.vocab                    = 131072;
    m.params                   = 31.6e9;
    m.weight_bytes             = weights;
    m.state =
        state(StateFamily::NemotronH, 6, 2, 128, 0, 0, 0, 0, 23, 64, 64, 8, 128, 0, 2688, 131072);
    m.offline_bytes = true;
    return m;
}

rt::PlanDeviceFacts card(double vram_gib, int cc, bool wddm = false, bool display = false) {
    rt::PlanDeviceFacts d;
    d.name               = "synthetic " + std::to_string(static_cast<int>(vram_gib)) + " GiB";
    d.source             = "test";
    d.total_bytes        = rt::plan_board_total_bytes(vram_gib);
    d.compute_capability = cc;
    d.paravirtual        = wddm;
    d.drives_display     = display;
    return d;
}

// ninferno-serve's options for a context (0: automatic) and streams, as its parser defaults them.
EngineOptions serve_like(std::uint32_t context, std::uint32_t streams) {
    return pr::launch_options({.max_context = context, .max_concurrency = streams}).options;
}

std::string text_of(const rt::DryRunRung& r, std::uint32_t concurrency) {
    const rt::PlanRungBytes& b = r.bytes;
    std::string out =
        rt::describe_plan_rung(r.rung, concurrency) + " needs " + std::to_string(r.needed) + ":";
    for (const std::uint64_t part :
         {b.kv, b.states, b.rings, b.workspace, b.graphs, b.fixed, b.host_state_image}) {
        out += ' ' + std::to_string(part);
    }
    return out + ' ' + b.workspace_basis;
}

// What a dry run says of the rung it serves, as text.
std::string served_text(const rt::DryRunPlan& p) {
    std::ostringstream out;
    out << p.planned << p.fits << ' ' << int(p.reserve) << ' ' << p.weight_bytes << ' '
        << p.free_after_weights << ' ' << p.estimate_basis << " | ";
    if (const rt::DryRunRung* r = p.chosen()) { out << text_of(*r, p.axes.concurrency); }
    return out.str();
}

// Everything it says.
std::string text_of(const rt::DryRunPlan& p) {
    std::ostringstream out;
    out << served_text(p) << " | " << p.rung << ' ' << p.reason << " |";
    for (const ninferno::ConcurrencyFit& f : p.fits_instead) {
        out << ' ' << f.max_concurrency << 'x' << f.max_context;
    }
    for (const rt::DryRunRung& r : p.ladder) { out << '\n' << text_of(r, p.axes.concurrency); }
    return out.str();
}

// A probe (rt::ScopedPlanProbe) serves the rung the whole plan serves, and says no more.
void check_probe(const std::string& name, const rt::PlanModelFacts& model,
                 const rt::PlanDeviceFacts& device, const EngineOptions& options,
                 const rt::DryRunPlan& whole) {
    const rt::ScopedPlanProbe probe;
    const rt::DryRunPlan alone = rt::dry_run_plan(model, device, options);
    check(served_text(alone) == served_text(whole), name + ": a probe serves the plan's rung");
    check(alone.ladder.empty() && alone.fits_instead.empty(), name + ": and lays out no other");
}

// A planning scope's memos (rt::ScopedPlanWorkspaceMemo) answer each plan as one laid out afresh
// says, whatever was planned before it in the scope: other weights, cards, streams, contexts,
// codecs, activations and drafters of the same model.
void test_scope_answers_as_afresh() {
    struct Ask {
        std::string name;
        rt::PlanModelFacts model;
        rt::PlanDeviceFacts device;
        EngineOptions options;
    };

    const std::vector<std::pair<std::string, rt::PlanModelFacts>> models = {
        {"27B", qwen27b(11 * kGiB)},       {"27B, more weights", qwen27b(15 * kGiB)},
        {"35B-A3B", moe35b(13 * kGiB)},    {"Gemma 31B", gemma31b(13 * kGiB)},
        {"gpt-oss", gptoss20b(12 * kGiB)}, {"Nemotron", nemotron30b(14 * kGiB)}};
    std::vector<Ask> asks;
    std::size_t refused = 0;
    for (const auto& [name, model] : models) {
        for (const auto& [gib, cc] :
             std::vector<std::pair<double, int>>{{16, 89}, {16, 120}, {24, 86}}) {
            for (const std::uint32_t streams : {1U, 4U}) {
                for (const std::uint32_t context : {0U, 32768U}) {
                    EngineOptions plain          = serve_like(context, streams);
                    plain.speculative            = {};
                    EngineOptions mtp            = plain;
                    mtp.speculative.backend      = ninferno::SpeculativeBackend::Mtp;
                    mtp.speculative.draft_tokens = 3;
                    EngineOptions exact          = plain;
                    exact.activations            = ninferno::ActivationMode::Exact;
                    EngineOptions wide           = plain;
                    wide.kv_cache                = ninferno::KvCacheStorage::BFloat16;
                    for (const EngineOptions& options : {plain, mtp, exact, wide}) {
                        asks.push_back({name + " on " + std::to_string(int(gib)) + " GiB sm_" +
                                            std::to_string(cc) + ", " + std::to_string(streams) +
                                            " streams, context " + std::to_string(context) +
                                            ", ask " + std::to_string(asks.size()),
                                        model, card(gib, cc), options});
                    }
                }
            }
        }
    }
    std::vector<std::string> afresh;
    for (const Ask& a : asks) {
        const rt::DryRunPlan plan = rt::dry_run_plan(a.model, a.device, a.options);
        refused += !plan.fits && !plan.fits_instead.empty();
        afresh.push_back(text_of(plan));
        check_probe(a.name, a.model, a.device, a.options, plan);
    }
    check(refused != 0 && refused != asks.size(), "some of the plans do not fit");
    // Where the rung changes with the free memory: every 64 MiB beside the weights.
    std::set<std::string> served;
    const rt::ScopedPlanWorkspaceMemo scope;
    for (const auto& [name, model] : models) {
        rt::PlanDeviceFacts device = card(24, 89, true);
        for (const std::uint32_t streams : {1U, 4U}) {
            const EngineOptions options = serve_like(0, streams);
            for (std::uint64_t beside = 0; beside <= 6 * kGiB; beside += kGiB / 16) {
                device.free_bytes         = model.weight_bytes + beside;
                const rt::DryRunPlan plan = rt::dry_run_plan(model, device, options);
                const std::string what    = name + ", " + std::to_string(streams) + " streams, " +
                                         std::to_string(beside >> 20) + " MiB beside the weights";
                check_probe(what, model, device, options, plan);
                if (plan.fits) {
                    served.insert(name + rt::describe_plan_rung(plan.chosen()->rung, streams));
                }
            }
        }
    }
    check(served.size() > 100,
          "the free memory steps over many rungs: " + std::to_string(served.size()));
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t i = 0; i < asks.size(); ++i) {
            const Ask& a = asks[pass == 0 ? i : asks.size() - 1 - i];
            check(text_of(rt::dry_run_plan(a.model, a.device, a.options)) ==
                      afresh[&a - asks.data()],
                  a.name + ": the scope's plan is the one laid out afresh, pass " +
                      std::to_string(pass));
        }
    }
}

// ---- 1. The seams: the dry run's ladder is the one a start builds from the same functions.

// The Host tier's one resolution (resolve_host_tier_spec), shared by the start and the dry run:
// over concurrency x integrated x off / explicit / automatic, with and without an explicit
// private-continuation count, and the same answer before and after normalization.
void test_host_tier_spec() {
    for (std::uint32_t concurrency = 1; concurrency <= 8; ++concurrency) {
        for (const bool integrated : {false, true}) {
            const std::string where = "concurrency " + std::to_string(concurrency) +
                                      (integrated ? " integrated" : " discrete") + ": ";
            const std::uint32_t default_private = std::max(2U * concurrency, concurrency + 8U);
            check(rt::default_private_continuations(concurrency) == default_private,
                  where + "default private continuations");

            ninferno::ContextCacheOptions off;
            off.enabled = false;
            const rt::HostTierSpec disabled =
                rt::resolve_host_tier_spec(off, concurrency, integrated);
            check(disabled.sizing == rt::HostTierSizing::Off && disabled.slots == 0 &&
                      disabled.kv_bytes == 0,
                  where + "a disabled cache has no Host tier");
            off.host_tier_automatic = true;
            check(rt::resolve_host_tier_spec(off, concurrency, integrated).sizing ==
                      rt::HostTierSizing::Off,
                  where + "a disabled cache is off whichever way the tier is sized");

            // Explicit: the options' numbers, kept, on any card.
            for (const std::uint32_t slots : {0U, 3U, 40U}) {
                ninferno::ContextCacheOptions cache;
                cache.host_tier_automatic    = false;
                cache.host_state_slots       = slots;
                cache.host_kv_capacity_bytes = slots * (1ULL << 20);
                const rt::HostTierSpec spec =
                    rt::resolve_host_tier_spec(cache, concurrency, integrated);
                check(spec.sizing == rt::HostTierSizing::Explicit && spec.slots == slots &&
                          spec.kv_bytes == slots * (1ULL << 20),
                      where + "an explicit tier is kept");
            }

            // Automatic: twice the private continuations at least; none on an integrated GPU.
            for (const std::optional<std::uint32_t> privates :
                 {std::optional<std::uint32_t>(), std::optional<std::uint32_t>(concurrency),
                  std::optional<std::uint32_t>(40U)}) {
                for (const std::uint32_t slots : {0U, ninferno::kDefaultHostStateSlots, 100U}) {
                    ninferno::ContextCacheOptions cache;
                    cache.host_tier_automatic       = true;
                    cache.host_state_slots          = slots;
                    cache.max_private_continuations = privates;
                    const rt::HostTierSpec spec =
                        rt::resolve_host_tier_spec(cache, concurrency, integrated);
                    check(spec.sizing == rt::HostTierSizing::Automatic,
                          where + "an automatic tier stays automatic");
                    if (integrated) {
                        check(spec.slots == 0 && spec.kv_bytes == 0,
                              where + "an automatic tier is sized to nothing on an integrated GPU");
                        continue;
                    }
                    const std::uint32_t want =
                        std::max(slots, 2U * privates.value_or(default_private));
                    check(spec.slots == want, where + "an automatic tier keeps two states a "
                                                      "conversation at least");
                    check(spec.kv_bytes == cache.host_kv_capacity_bytes,
                          where + "an automatic tier keeps the KV default");
                    cache.host_state_slots = spec.slots; // normalization writes it back
                    check(rt::resolve_host_tier_spec(cache, concurrency, false).slots == spec.slots,
                          where + "the resolution is the same after normalization");
                }
            }
        }
    }
}

// Every stream holds a context of its own on a non-survival rung (the rule's own fit).
bool own_fit(const rt::DryRunPlan& plan) {
    const rt::DryRunRung* chosen = plan.chosen();
    return chosen != nullptr && !chosen->rung.survival && plan.private_contexts();
}

void test_seams() {
    const rt::PlanModelFacts model   = qwen27b(15 * kGiB);
    const rt::PlanDeviceFacts device = card(24, 89);
    for (const std::uint32_t context : {0U, 8192U, 32768U, 131072U}) {
        for (const std::uint32_t streams : {1U, 2U, 4U, 8U}) {
            EngineOptions options    = serve_like(context, streams);
            const rt::DryRunPlan dry = rt::dry_run_plan(model, device, options);
            check(dry.planned, "planned");
            // What construct_or_plan does with the same options (its seams: plan_axes,
            // plan_ladder_inputs, plan_margins, plan_ladder, prune_plan_ladder, select_plan_rung)
            // over the same per-rung bytes.
            options.kv_cache                       = KvCacheStorage::Int8Group64;
            options.kv_cache_automatic             = false;
            options.recurrent_state                = ninferno::RecurrentStateStorage::FP16;
            options.recurrent_state_automatic      = false;
            options.context_cache.host_state_slots = std::max(
                options.context_cache.host_state_slots, 2U * std::max(2U * streams, streams + 8U));
            const bool host_states =
                rt::resolve_host_tier_spec(options.context_cache, streams, false).slots != 0;
            const ninferno::DeviceClass board = rt::plan_device_class(device);
            const rt::PlanAxes axes =
                rt::plan_axes(options, model.native_context, host_states,
                              rt::plan_class_reserve(device.total_bytes, false, false, false),
                              rt::plan_warm_up_allowance(board, model.experts != 0));
            check(axes.context_ceiling == dry.axes.context_ceiling &&
                      axes.states_minimum == dry.axes.states_minimum &&
                      axes.states_pinned == dry.axes.states_pinned &&
                      axes.kv_automatic == dry.axes.kv_automatic,
                  "the dry run's axes are a start's");
            const auto candidates =
                rt::plan_ladder(rt::plan_ladder_inputs(axes, streams, true, !axes.chunk_automatic));
            const auto bytes = [&](const rt::PlanRung& rung) {
                return rt::plan_rung_bytes(model, rung, options, streams, !axes.kv_automatic);
            };
            const auto ladder = rt::prune_plan_ladder(candidates, [&](std::size_t i) {
                return std::optional<std::uint64_t>(bytes(candidates[i]).total());
            });
            check(ladder.size() == dry.ladder.size(), "the same ladder length");
            bool same = ladder.size() == dry.ladder.size();
            for (std::size_t i = 0; same && i < ladder.size(); ++i) {
                same = ladder[i] == dry.ladder[i].rung;
            }
            check(same, "the same rungs, context " + std::to_string(context) + " x " +
                            std::to_string(streams));
        }
    }
    // The automatic fit (a start resets the stack limit and measures the warm-up under it).
    {
        EngineOptions pinned           = serve_like(32768, 1);
        pinned.prefill_chunk_automatic = false;
        pinned.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(32768);
        pinned.context_cache.device_state_slots = 2;
        check(rt::plan_automatic_fit(serve_like(0, 1)) && !rt::plan_automatic_fit(pinned),
              "plan_automatic_fit: automatic axes, and none");
    }
    // MTP with an explicit copy window deeper than the draft (a start's validation requires a
    // nonzero one deeper than every depth): the axes' round is the draft window + 1, the
    // definition a start checks its axes against (plan_round_tokens), and the dry run plans.
    for (const auto make : {qwen27b, gemma31b}) {
        EngineOptions o                  = serve_like(32768, 2);
        o.speculative.backend            = ninferno::SpeculativeBackend::Mtp;
        o.speculative.draft_tokens       = 3;
        o.speculative.ngram_draft_tokens = 8;
        const rt::PlanAxes a             = rt::plan_axes(o, 262144, true, 0, 0);
        check(a.round_tokens == 4 && a.round_tokens == rt::plan_round_tokens(o.speculative),
              "an explicit copy window leaves the axes' round at the draft window + 1");
        const rt::DryRunPlan d = rt::dry_run_plan(make(15 * kGiB), device, o);
        check(d.planned && d.axes.round_tokens == 4, "MTP with an explicit copy window plans");
    }
    // A start resolves an automatic context to the model's own before it plans: no cap, and the
    // pool shrinks before the cached states go. A shorter one is each request's.
    {
        EngineOptions o         = serve_like(262144, 8);
        o.max_context_automatic = true;
        const bool own          = rt::plan_axes(o, 262144, true, 0, 0).context_capped;
        o.max_context           = 32768;
        check(!own && rt::plan_axes(o, 262144, true, 0, 0).context_capped,
              "an automatic context's cap is one below the model's own");
    }
    // #2229: the sliding rings are an axis under a KV lease and where the family can share them;
    // --ring-pages pins it there alone, and the rung's rings are the pool the layout makes.
    {
        rt::PlanModelFacts gemma = gemma31b(15 * kGiB);
        gemma.state.ring_call    = ninferno::models::kGemma4RingCallTokens;
        const std::uint32_t whole =
            ninferno::models::qwen3_5::detail::shared_ring_pages(gemma.state);
        EngineOptions o = serve_like(32768, 8);
        const auto axes = [&](std::uint32_t lease, std::uint32_t pinned, std::uint32_t pages) {
            o.kv_lease_window    = lease;
            o.ring_pages         = pinned;
            const rt::PlanAxes a = rt::plan_axes(o, 262144, true, 0, 0, 0, 0, {}, pages);
            return std::pair(a.whole_ring_pages, a.ring_pages_pinned);
        };
        check(whole == 17 && axes(4096, 0, whole) == std::pair(17U, 0U) &&
                  axes(0, 0, whole) == std::pair(0U, 0U) &&
                  axes(0, 5, whole) == std::pair(0U, 5U) && axes(4096, 5, 0) == std::pair(0U, 0U),
              "the rings are an axis under a lease, of a family that shares them");
        const auto rings = [&](std::uint32_t pages, std::uint32_t lanes) {
            const rt::PlanRung rung{.max_context   = 8192,
                                    .kv_pages      = 128,
                                    .cached_states = 0,
                                    .prefill_chunk = 1024,
                                    .ring_pages    = pages};
            return rt::plan_rung_estimate(gemma, rung, o, lanes).rings;
        };
        const std::uint64_t page = rings(0, 2) - rings(16, 2); // of two lanes'
        check(rings(0, 8) - rings(5, 8) == 48 * page && rings(1, 8) == rings(2, 8) &&
                  rings(17, 8) == rings(0, 8),
              "eight requests share a page count each, and one whole ring at least");
    }
    // #1483: an MoE at one stream starts at its widest automatic chunk (each of 256 experts takes
    // 128 tokens of 4096 at 8 a token) and serves it where the memory has room after the context;
    // at two streams, with --prefill-chunk, or a dense model off Volta, the top keeps the
    // configured 1024.
    {
        rt::PlanModelFacts moe = moe35b(10 * kGiB);
        moe.experts            = 256;
        moe.experts_used       = 8;
        const auto top_chunk   = [&](const rt::PlanModelFacts& m, const EngineOptions& o) {
            const rt::DryRunPlan d = rt::dry_run_plan(m, device, o);
            check(d.planned && !d.ladder.empty(), "the widest-chunk cases plan");
            return d.ladder.empty() ? 0U : d.ladder.front().rung.prefill_chunk;
        };
        const rt::DryRunPlan wide = rt::dry_run_plan(moe, device, serve_like(32768, 1));
        check(wide.planned && wide.axes.widest_chunk == 4096 && !wide.ladder.empty() &&
                  wide.ladder.front().rung.prefill_chunk == 4096,
              "an MoE at one stream starts at 4096");
        check(wide.fits && wide.ladder[wide.rung].rung.prefill_chunk == 4096 &&
                  wide.ladder[wide.rung].rung.max_context == 32768,
              "a 24 GB card serves the asked context at 4096");
        check(top_chunk(moe, serve_like(32768, 2)) == 1024, "two streams keep 1024");
        EngineOptions pinned           = serve_like(32768, 1);
        pinned.prefill_chunk_automatic = false;
        check(top_chunk(moe, pinned) == 1024, "an explicit chunk is kept");
        check(top_chunk(qwen27b(15 * kGiB), serve_like(32768, 1)) == 1024,
              "a dense model keeps 1024");
        // But on Volta, where each call decodes its matrix first (decision 494).
        rt::PlanDeviceFacts volta = card(32, 70, false, false);
        volta.sms                 = 80;
        const rt::DryRunPlan dense_on_volta =
            rt::dry_run_plan(qwen27b(15 * kGiB), volta, serve_like(32768, 1));
        check(dense_on_volta.fits && !dense_on_volta.ladder.empty() &&
                  dense_on_volta.ladder[dense_on_volta.rung].rung.prefill_chunk == 4096 &&
                  dense_on_volta.ladder[dense_on_volta.rung].rung.max_context == 32768,
              "a dense model on a GV100 reads 4096 a call beside the asked context");
        // Nemotron-H (128 experts, 6 a token) takes the widest like Qwen's; NemoChonk has not been
        // started wide yet: its configured chunk stays the top (plan_family_widens).
        rt::PlanModelFacts nemotron = nemotron30b(10 * kGiB);
        nemotron.experts            = 128;
        nemotron.experts_used       = 6;
        check(rt::plan_widest_chunk(128, 6) == 4096 &&
                  top_chunk(nemotron, serve_like(32768, 1)) == 4096 &&
                  rt::plan_family_widens("inkling2_text") &&
                  rt::plan_family_widens("moe_decoder") && !rt::plan_family_widens("nemochonk") &&
                  rt::plan_family_widens("qwen3_5_moe_text") &&
                  rt::plan_family_widens("gemma4_text"),
              "an MoE widens, but a family not started wide yet keeps its configured chunk");
        // A dense model's configured 512 is not widened to 1024.
        EngineOptions narrow = serve_like(32768, 1);
        narrow.prefill_chunk = 512;
        check(top_chunk(qwen27b(15 * kGiB), narrow) == 512, "a dense model keeps a 512 chunk");
    }
}

// #1483: the configuration choice's chunk through the dry run of the choice (plan_at_choice, as
// ninferno-serve --plan, the hub's and the UI's plans read it). Where the choice decided the chunk
// (chunk_by_speed: an MoE on Ada, the generation its shares were measured on) the top rung is that
// chunk, never the ladder's wider automatic one; where the default chunk stood (Ampere) the top
// still widens to the MoE's 4096.
void test_choice_chunk() {
    struct Board {
        const char* name;
        std::uint32_t pci;
        int cc, sms;
        bool decides;
    };

    for (const Board& board :
         {Board{"RTX 4090", 0x2684, 89, 128, true}, Board{"RTX 3090", 0x2204, 86, 82, false}}) {
        rt::PlanDeviceFacts device = card(24, board.cc);
        device.pci_device_id       = board.pci;
        device.sms                 = board.sms;
        pr::PlanSourceFacts facts;
        facts.model                      = moe35b(9 * kGiB);
        facts.model.experts              = 256;
        facts.model.experts_used         = 8;
        facts.shape.experts              = 256;
        facts.shape.experts_per_token    = 8;
        facts.shape.routed_expert_params = 32e9;
        const pr::LaunchPlanOptions o    = pr::launch_options(
            {.max_context = 32768, .max_concurrency = 1, .spec = "none", .activations = "exact"});
        pr::DryRunInputs inputs;
        inputs.device           = device;
        inputs.gpu              = pr::gpu_key_of(device);
        inputs.options          = o.options;
        inputs.ask              = o.ask;
        inputs.pins.activations = true;
        const std::string what  = std::string(board.name) + ": ";
        const auto served       = pr::choose_at_weights(facts, inputs, inputs.pins);
        check(served && served->choice.chosen, what + "the MoE is chosen for");
        if (!served || !served->choice.chosen) { continue; }
        const pr::StartAxes axes = pr::start_axes(*served, inputs.pins);
        check(axes.chunk.has_value() && axes.chunk_by_speed == served->choice.chunk_by_speed &&
                  served->choice.chunk_by_speed == board.decides,
              what + "the choice decides the chunk only where its shares were measured");
        const pr::PlannedSpeculation planned =
            pr::plan_at_choice(facts, inputs, *served, inputs.pins, pr::plan_model(facts, inputs));
        const rt::DryRunPlan& plan = planned.plan;
        check(plan.planned && !plan.ladder.empty(), what + "the choice's dry run plans");
        if (!plan.planned || plan.ladder.empty()) { continue; }
        const std::uint32_t top = plan.ladder.front().rung.prefill_chunk;
        if (board.decides) {
            check(top == *axes.chunk && plan.axes.widest_chunk == 0,
                  what + "the choice's chunk " + std::to_string(*axes.chunk) +
                      " is the top, not widened (top " + std::to_string(top) + ")");
        } else {
            check(top == 4096 && plan.axes.widest_chunk == 4096,
                  what + "a default chunk that stood still widens to 4096 (top " +
                      std::to_string(top) + ")");
        }
        // The start's options are the dry run's: apply_start_axes sets the same flag.
        EngineOptions start = inputs.options;
        pr::apply_start_axes(start, axes);
        check(start.prefill_chunk == *axes.chunk && start.prefill_chunk_widens == !board.decides,
              what + "a start widens exactly where the dry run does");
    }
}

// Every family the Engine serves (family_registry.cpp) has its storages in the one table the dry
// run reads, and FP8 rows stand where the chip has E4M3 instructions (sm_89 on), Gemma 4's from
// sm_75 on but in the exact mode.
void test_family_table() {
    for (const auto& family : rt::families()) {
        for (const int cc : {0, 70, 72, 75, 80, 86, 87, 89, 90, 100, 110, 120, 121, 130}) {
            constexpr auto kFast = ninferno::ActivationMode::Fast;
            const auto storage   = rt::plan_family_storage(family.model_type, cc, kFast);
            check(storage.has_value(), std::string(family.model_type) + " has storage");
            if (!storage) { continue; }
            const auto own = rt::family_storage(family.model_type);
            if (!own) { continue; }
            const bool fp8 = own->kv == KvCacheStorage::Fp8E4M3Row256;
            const int from = family.model_type == "gemma4_text" ? 75 : 89;
            check(storage->kv == (fp8 && cc < from ? KvCacheStorage::BFloat16 : own->kv),
                  std::string(family.model_type) + " FP8 rows from sm_" + std::to_string(from) +
                      " at cc " + std::to_string(cc));
            const auto exact =
                rt::plan_family_storage(family.model_type, cc, ninferno::ActivationMode::Exact);
            check(exact->kv == (fp8 && cc < 89 ? KvCacheStorage::BFloat16 : own->kv),
                  std::string(family.model_type) + " exact, FP8 rows from sm_89 at cc " +
                      std::to_string(cc));
            check(storage->kv == rt::automatic_kv_cache(family.model_type, cc, kFast),
                  std::string(family.model_type) + " KV codec at cc " + std::to_string(cc));
            check(storage->recurrent == rt::automatic_recurrent_state(family.model_type),
                  std::string(family.model_type) + " state");
        }
    }
    check(!rt::plan_family_storage("llama", 89, ninferno::ActivationMode::Fast).has_value(),
          "no family for llama");
    // The families kept at their configured chunk (#1483) are named as the registry names them: a
    // renamed family would otherwise widen again unchecked.
    for (const std::string_view name : rt::kPlanUnwidenedFamilies) {
        const auto all = rt::families();
        check(std::any_of(all.begin(), all.end(),
                          [&](const rt::FamilyEntry& f) { return f.model_type == name; }) &&
                  !rt::plan_family_widens(name),
              std::string(name) + " is a registered family kept at its configured chunk");
    }
}

// ninferno-ui's launch options are ninferno-serve's for the same flags.
ninferno::serve::ServeOptions parse(std::vector<std::string> args) {
    args.insert(args.begin(), {"ninferno-serve", "model.ninferno"});
    std::vector<char*> argv;
    for (std::string& a : args) { argv.push_back(a.data()); }
    return ninferno::serve::parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

void test_launch_options_match_serve() {
    struct Case {
        pr::LaunchAsk ask;
        std::vector<std::string> args;
    };

    const std::vector<Case> cases = {
        {{}, {"--spec", "auto"}},
        {{.max_context = 32768}, {"--max-context", "32768", "--spec", "auto"}},
        {{.max_context = 32768, .max_concurrency = 4},
         {"--max-concurrency", "4", "--max-context", "32768", "--spec", "auto"}},
        {{.max_concurrency = 8}, {"--max-concurrency", "8", "--spec", "auto"}},
        {{.kv_dtype = "fp8"}, {"--kv-dtype", "fp8", "--spec", "auto"}},
        {{.spec = "none"}, {"--spec", "none"}},
        {{.spec = "mtp"}, {"--spec", "mtp"}},
        {{.exact = true}, {"--kv-dtype", "bf16", "--activations", "exact", "--spec", "auto"}},
        {{.activations = "int8"}, {"--activations", "int8", "--spec", "auto"}},
        {{.activations = "exact"}, {"--activations", "exact", "--spec", "auto"}},
    };
    for (const Case& c : cases) {
        const pr::LaunchPlanOptions ours          = pr::launch_options(c.ask);
        const ninferno::serve::ServeOptions serve = parse(c.args);
        const EngineOptions theirs                = ninferno::serve::engine_options_of(serve);
        const EngineOptions& o                    = ours.options;
        std::string label;
        for (const auto& a : c.args) { label += a + " "; }
        check(o.max_context == theirs.max_context &&
                  o.max_context_automatic == theirs.max_context_automatic,
              label + ": context");
        check(o.max_concurrency == theirs.max_concurrency, label + ": concurrency");
        check(o.kv_capacity.mode == theirs.kv_capacity.mode &&
                  o.kv_capacity.explicit_tokens == theirs.kv_capacity.explicit_tokens &&
                  o.kv_capacity.automatic_headroom_bytes ==
                      theirs.kv_capacity.automatic_headroom_bytes,
              label + ": KV capacity");
        check(o.kv_cache_automatic == theirs.kv_cache_automatic &&
                  (o.kv_cache_automatic || o.kv_cache == theirs.kv_cache),
              label + ": KV codec");
        check(o.recurrent_state_automatic == theirs.recurrent_state_automatic,
              label + ": state codec");
        check(o.activations == theirs.activations, label + ": activations");
        check(c.ask.activations_pinned() == serve.activations_given, label + ": activations pinned");
        check(o.prefill_chunk == theirs.prefill_chunk &&
                  o.prefill_chunk_automatic == theirs.prefill_chunk_automatic,
              label + ": chunk");
        check(o.context_cache.enabled == theirs.context_cache.enabled &&
                  o.context_cache.host_tier_automatic == theirs.context_cache.host_tier_automatic &&
                  o.context_cache.host_state_slots == theirs.context_cache.host_state_slots &&
                  o.context_cache.host_kv_capacity_bytes ==
                      theirs.context_cache.host_kv_capacity_bytes &&
                  o.context_cache.device_state_slots == theirs.context_cache.device_state_slots,
              label + ": context cache");
        check(o.use_cuda_graph == theirs.use_cuda_graph, label + ": graphs");
        check(ours.ask.automatic == serve.speculation_from_profile, label + ": spec auto");
        check(ours.ask.given.backend == serve.speculative.backend, label + ": spec backend");
        check(ours.ask.depth_from_profile == serve.draft_tokens_from_model, label + ": depth");
    }
}

// ---- 2. Total and monotone over models x cards x contexts x streams x codecs.

struct Model {
    std::string name;
    rt::PlanModelFacts (*make)(std::uint64_t);
    std::vector<std::uint64_t> quants; // weight bytes, ascending
};

// Two plans alike in everything the plan level decides: the ladder (each rung, its bytes part by
// part and what it needs), the rung selected and its reserve, the storages, the free memory read,
// the estimate (its basis and why), the axes and margins, the reason and what fits instead.
bool same_plan(const rt::DryRunPlan& a, const rt::DryRunPlan& b) {
    if (a.planned != b.planned || a.fits != b.fits || a.rung != b.rung ||
        a.reserve != b.reserve || a.kv_cache != b.kv_cache || a.recurrent != b.recurrent ||
        a.free_bytes != b.free_bytes || a.weight_bytes != b.weight_bytes ||
        a.estimate_basis != b.estimate_basis || a.reason != b.reason ||
        a.refused_code != b.refused_code || a.ladder.size() != b.ladder.size() ||
        a.fits_instead.size() != b.fits_instead.size() || a.total_bytes != b.total_bytes ||
        a.free_measured != b.free_measured || a.free_after_weights != b.free_after_weights ||
        a.estimate_reason != b.estimate_reason) {
        return false;
    }
    // The axes and margins the ladder was built and selected from.
    const auto axes = [](const rt::PlanAxes& x) {
        return std::tie(x.context_ceiling, x.context_automatic, x.concurrency, x.kv_automatic,
                        x.kv_explicit_tokens, x.headroom_bytes, x.states_pinned, x.states_minimum,
                        x.prefill_chunk, x.chunk_automatic, x.class_reserve, x.round_tokens);
    };
    if (axes(a.axes) != axes(b.axes) || a.margins.base != b.margins.base ||
        a.margins.reserve != b.margins.reserve || a.margins.allowance != b.margins.allowance) {
        return false;
    }
    for (std::size_t i = 0; i < a.ladder.size(); ++i) {
        const rt::PlanRungBytes& x = a.ladder[i].bytes;
        const rt::PlanRungBytes& y = b.ladder[i].bytes;
        if (!(a.ladder[i].rung == b.ladder[i].rung) || a.ladder[i].needed != b.ladder[i].needed ||
            x.kv != y.kv || x.states != y.states || x.rings != y.rings ||
            x.workspace != y.workspace || x.workspace_basis != y.workspace_basis ||
            x.graphs != y.graphs || x.fixed != y.fixed ||
            x.host_state_image != y.host_state_image) {
            return false;
        }
    }
    for (std::size_t i = 0; i < a.fits_instead.size(); ++i) {
        if (a.fits_instead[i].max_concurrency != b.fits_instead[i].max_concurrency ||
            a.fits_instead[i].max_context != b.fits_instead[i].max_context) {
            return false;
        }
    }
    return true;
}

void test_properties() {
    const std::vector<Model> models = {
        {"qwen27b", qwen27b, {9 * kGiB, 12 * kGiB, 15 * kGiB, 18 * kGiB, 22 * kGiB, 29 * kGiB}},
        {"moe35b", moe35b, {11 * kGiB, 16 * kGiB, 20 * kGiB, 24 * kGiB, 36 * kGiB}},
        {"gemma31b", gemma31b, {11 * kGiB, 17 * kGiB, 21 * kGiB, 33 * kGiB}},
        {"gptoss20b", gptoss20b, {12 * kGiB, 13 * kGiB}},
        {"nemotron30b", nemotron30b, {13 * kGiB, 18 * kGiB, 24 * kGiB, 33 * kGiB}},
    };
    const std::vector<std::pair<double, int>> cards = {{8, 89},   {11, 75}, {12, 86}, {16, 89},
                                                       {16, 120}, {24, 89}, {32, 70}, {32, 120},
                                                       {40, 80},  {80, 90}};
    const std::vector<std::uint32_t> contexts       = {0, 8192, 32768, 131072, 262144};
    std::size_t plans                               = 0;
    for (const Model& model : models) {
        for (const auto& [vram, cc] : cards) {
            for (const bool wddm : {false, true}) {
                const rt::PlanDeviceFacts device = card(vram, cc, wddm, wddm);
                const rt::PlanDeviceFacts bigger = card(vram * 2, cc, wddm, wddm);
                for (const std::uint32_t context : contexts) {
                    if (context > model.make(0).native_context) { continue; }
                    for (const std::uint32_t streams : {1U, 2U, 4U, 8U}) {
                        for (std::size_t q = model.quants.size(); q-- > 0;) {
                            const rt::PlanModelFacts facts = model.make(model.quants[q]);
                            const EngineOptions options    = serve_like(context, streams);
                            const rt::DryRunPlan plan = rt::dry_run_plan(facts, device, options);
                            ++plans;
                            const std::string what =
                                model.name + " " + std::to_string(model.quants[q] / kGiB) +
                                " GiB on " + device.name + " cc" + std::to_string(cc) +
                                (wddm ? " wddm" : "") + " ctx " + std::to_string(context) + " x " +
                                std::to_string(streams);
                            // #304: the plan level (B1) reads the memory, the compute capability,
                            // the discrete facts and, for the stack its kernels take, the SMs.
                            // Another board of the same memory, generation and SMs (a PCI id and a
                            // name of its own) plans alike, on an idle card's free memory and on a
                            // measured one; one of other SMs does with their stack's difference
                            // more or less free.
                            if (streams == 1 || streams == 4) {
                                rt::PlanDeviceFacts measured = device;
                                measured.free_bytes          = device.total_bytes / 10 * 9;
                                const rt::DryRunPlan live =
                                    rt::dry_run_plan(facts, measured, options);
                                rt::PlanDeviceFacts other;
                                for (const rt::PlanDeviceFacts* base :
                                     {&device,
                                      static_cast<const rt::PlanDeviceFacts*>(&measured)}) {
                                    other               = *base;
                                    other.pci_device_id = 0x2B85U;
                                    other.name          = "another board";
                                    other.source        = "named board";
                                    check(same_plan(base == &device ? plan : live,
                                                    rt::dry_run_plan(facts, other, options)),
                                          what + (base == &device ? "" : " (measured free)") +
                                              ": another board's id plans alike");
                                }
                                other.sms = 170;
                                other.free_bytes =
                                    *measured.free_bytes +
                                    rt::dry_run_plan(facts, other, options).margins.allowance -
                                    live.margins.allowance;
                                const rt::DryRunPlan wider =
                                    rt::dry_run_plan(facts, other, options);
                                // A rung taken on its held bytes keeps no stack.
                                check(live.reserve == rt::PlanReserve::WarmUp ||
                                          wider.reserve == rt::PlanReserve::WarmUp ||
                                          (wider.fits == live.fits && wider.rung == live.rung &&
                                           wider.reserve == live.reserve &&
                                           wider.weight_bytes == live.weight_bytes),
                                      what + ": another board's SMs move the stack alone (rung " +
                                          std::to_string(live.rung) + " and " +
                                          std::to_string(wider.rung) + ", " +
                                          std::to_string(live.margins.allowance >> 20) + " and " +
                                          std::to_string(wider.margins.allowance >> 20) +
                                          " MiB for the warm-up)");
                            }
                            // Total: a rung, or a refusal with a reason.
                            check(plan.planned && !plan.ladder.empty(), what + ": planned");
                            check(plan.fits || !plan.reason.empty(), what + ": a reason");
                            if (plan.fits && context != 0) {
                                check(plan.chosen()->rung.max_context == context,
                                      what + ": a pinned context is kept");
                            }
                            // Bytes never grow down the ladder (within each range).
                            for (std::size_t i = 1; i < plan.ladder.size(); ++i) {
                                if (plan.ladder[i].rung.survival !=
                                    plan.ladder[i - 1].rung.survival) {
                                    continue;
                                }
                                check(plan.ladder[i].bytes.total() <
                                          plan.ladder[i - 1].bytes.total(),
                                      what + ": bytes fall down the ladder");
                            }
                            // More VRAM never serves less.
                            const rt::DryRunPlan more = rt::dry_run_plan(facts, bigger, options);
                            if (plan.fits) {
                                check(more.fits, what + ": fits on twice the memory");
                                if (more.fits) {
                                    check(more.chosen()->rung.max_context >=
                                                  plan.chosen()->rung.max_context &&
                                              more.chosen()->rung.kv_pages >=
                                                  plan.chosen()->rung.kv_pages,
                                          what + ": more memory never less context or pool");
                                }
                            }
                        }
                        // Monotone in the quantization: if quant i fits privately, every smaller
                        // one does too.
                        bool larger_fits = false;
                        for (std::size_t q = model.quants.size(); q-- > 0;) {
                            const rt::DryRunPlan plan = rt::dry_run_plan(
                                model.make(model.quants[q]), device, serve_like(context, streams));
                            const bool fits = own_fit(plan);
                            check(!larger_fits || fits,
                                  model.name + ": a smaller quantization fits where a larger does");
                            larger_fits = larger_fits || fits;
                        }
                    }
                }
                // A shorter asked context fits whenever a longer one does.
                for (const std::uint32_t streams : {1U, 4U}) {
                    bool longer_fits = false;
                    for (auto it = contexts.rbegin(); it != contexts.rend(); ++it) {
                        if (*it == 0 || *it > model.make(0).native_context) { continue; }
                        const rt::DryRunPlan plan = rt::dry_run_plan(
                            model.make(model.quants.front()), device, serve_like(*it, streams));
                        const bool fits = own_fit(plan);
                        check(!longer_fits || fits, model.name + ": a shorter context fits");
                        longer_fits = longer_fits || fits;
                    }
                }
                // A narrower KV codec never serves less context.
                const rt::PlanModelFacts facts = model.make(model.quants.front());
                std::uint32_t wider            = 0;
                for (const char* kv : {"bf16", "fp8", "nvfp4"}) {
                    const auto o = pr::launch_options({.max_context = 0, .kv_dtype = kv}).options;
                    const rt::DryRunPlan plan = rt::dry_run_plan(facts, device, o);
                    // A codec the family does not lay out is refused, with its words.
                    if (!plan.planned) {
                        check(!plan.reason.empty(), model.name + ": a refused codec says why");
                        continue;
                    }
                    const std::uint32_t got   = plan.fits ? plan.chosen()->rung.max_context : 0;
                    check(got >= wider, model.name + ": a narrower KV codec never less context");
                    wider = std::max(wider, got);
                }
            }
        }
    }
    check(plans > 1000, "many plans");
    std::cout << "plans checked: " << plans << '\n';
}

// ---- 3. The quant rule.

void test_rule() {
    using rt::QuantCandidate;
    using rt::QuantFit;
    using rt::QuantFitState;
    using rt::QuantPickTier;
    // The targets.
    check(rt::quant_own_targets({.automatic = true, .native = 262144}) ==
              std::vector<std::uint32_t>{32768, 16384, 8192},
          "auto targets 32K, 16K, 8K");
    check(rt::quant_own_targets({.automatic = true, .native = 20000}) ==
              std::vector<std::uint32_t>{20000, 16384, 8192},
          "auto targets under a short native context");
    check(rt::quant_own_targets({.automatic = true, .native = 4096}) ==
              std::vector<std::uint32_t>{4096},
          "auto target: the model's own when shorter than 8K");
    check(rt::quant_own_targets({.automatic = false, .context = 131072}) ==
              std::vector<std::uint32_t>{131072},
          "a pinned context is the one target");

    const std::vector<QuantCandidate> c = {
        {.label = "UD-IQ2_M", .bytes = 10 * kGiB, .label_bits = 2, .bits_per_weight = 2.7},
        {.label = "IQ3_XXS", .bytes = 12 * kGiB, .label_bits = 3, .bits_per_weight = 3.1},
        {.label = "Q3_K_M", .bytes = 15 * kGiB, .label_bits = 3, .bits_per_weight = 3.9},
        {.label = "Q4_K_M", .bytes = 18 * kGiB, .label_bits = 4, .bits_per_weight = 4.8},
        {.label = "Q6_K", .bytes = 24 * kGiB, .label_bits = 6, .bits_per_weight = 6.6},
        {.label           = "BF16",
         .bytes           = 54 * kGiB,
         .label_bits      = 16,
         .bits_per_weight = 16,
         .supported       = false},
    };
    const rt::QuantAsk auto4{.automatic = true, .concurrency = 4, .native = 262144};
    const auto fit = [](QuantFitState state, std::uint32_t own = 0, std::uint32_t context = 0) {
        return QuantFit{.state = state, .context = context, .own_context = own};
    };
    std::vector<QuantFit> fits = {
        fit(QuantFitState::Own, 98304),      fit(QuantFitState::Own, 65536),
        fit(QuantFitState::Own, 65536),      fit(QuantFitState::Own, 49152),
        fit(QuantFitState::Shared, 0, 9000), fit(QuantFitState::Own, 1 << 20)};
    auto pick = rt::largest_fitting_quant(c, fits, auto4);
    check(pick && c[pick->index].label == "Q4_K_M" && pick->tier == QuantPickTier::Own &&
              pick->target_context == 32768,
          "auto x 4: the largest whose streams hold 32K each, not the shared Q6_K");
    fits[3] = fit(QuantFitState::Own, 20000);
    fits[2] = fit(QuantFitState::Own, 20000);
    fits[1] = fit(QuantFitState::Own, 65536);
    pick    = rt::largest_fitting_quant(c, fits, auto4);
    check(pick && c[pick->index].label == "Q4_K_M" && pick->tier == QuantPickTier::OwnStepped &&
              pick->target_context == 16384,
          "no floor quant reaches 32K each: the context steps down before a lower quant");
    fits[3] = fit(QuantFitState::Shared, 0, 12000);
    fits[2] = fit(QuantFitState::Shared, 0, 15000);
    pick    = rt::largest_fitting_quant(c, fits, auto4);
    check(pick && c[pick->index].label == "Q6_K" && pick->tier == QuantPickTier::Shared &&
              !pick->below_floor && pick->target_context == 8192,
          "nothing at the floor holds 8K each: the shared pool of the largest, not 3 bits own");
    // The pool's longest request has the steps of an own context: a larger file whose pool is
    // shorter waits for the next one.
    fits[2] = fit(QuantFitState::Shared, 0, 40000);
    pick    = rt::largest_fitting_quant(c, fits, auto4);
    check(pick && c[pick->index].label == "Q3_K_M" && pick->tier == QuantPickTier::Shared &&
              pick->target_context == 32768,
          "shared: 32K for one request before a larger file with 9,000");
    fits[2] = fit(QuantFitState::Shared, 0, 30000);
    fits[3] = fit(QuantFitState::Shared, 0, 17000);
    pick    = rt::largest_fitting_quant(c, fits, auto4);
    check(pick && c[pick->index].label == "Q4_K_M" && pick->target_context == 16384,
          "shared: then the largest that holds 16K for one");
    for (const QuantFitState state : {QuantFitState::Shared, QuantFitState::Desktop}) {
        fits = {fit(QuantFitState::No), fit(QuantFitState::No), fit(state, 0, 7808),
                fit(state, 0, 5504),    fit(state, 0, 1024),    fit(QuantFitState::No)};
        pick = rt::largest_fitting_quant(c, fits, auto4);
        check(pick && c[pick->index].label == "Q4_K_M" && pick->target_context == 4096,
              "below 8K the steps go on by halves, the desktop's reserve given up too");
    }
    fits[0] = fit(QuantFitState::Own, 98304);
    fits[1] = fit(QuantFitState::Own, 65536);
    for (std::size_t i = 2; i < 5; ++i) { fits[i] = fit(QuantFitState::No); }
    pick = rt::largest_fitting_quant(c, fits, auto4);
    check(pick && c[pick->index].label == "IQ3_XXS" && pick->tier == QuantPickTier::OwnBelowFloor &&
              pick->below_floor && !pick->low_quality,
          "below the floor only when nothing at it fits");
    fits[1] = fit(QuantFitState::No);
    pick    = rt::largest_fitting_quant(c, fits, auto4);
    check(pick && c[pick->index].label == "UD-IQ2_M" && pick->low_quality,
          "under 3 bits the pick is low quality");
    fits[0] = fit(QuantFitState::No);
    fits[3] = fit(QuantFitState::Desktop, 0, 8192);
    pick    = rt::largest_fitting_quant(c, fits, auto4);
    check(pick && c[pick->index].label == "Q4_K_M" && pick->tier == QuantPickTier::Desktop,
          "last: what fits only without the desktop's reserve");
    fits[3] = fit(QuantFitState::Unknown);
    check(!rt::largest_fitting_quant(c, fits, auto4), "none fits (the unsupported never wins)");
    // A pinned context: own at it, then shared, then below the floor.
    const rt::QuantAsk pinned3{.automatic = false, .context = 131072, .concurrency = 3};
    fits = {fit(QuantFitState::Own, 131072),
            fit(QuantFitState::No),
            fit(QuantFitState::No),
            fit(QuantFitState::Shared, 0, 131072),
            fit(QuantFitState::Shared, 0, 131072),
            fit(QuantFitState::No)};
    pick = rt::largest_fitting_quant(c, fits, pinned3);
    check(pick && c[pick->index].label == "Q6_K" && pick->tier == QuantPickTier::Shared,
          "128K x 3: the shared Q6_K before a 2-bit file with three own contexts");
    // One stream: its context is its own whatever its length.
    const rt::QuantAsk auto1{.automatic = true, .concurrency = 1, .native = 262144};
    fits = {fit(QuantFitState::No), fit(QuantFitState::No),
            fit(QuantFitState::No), fit(QuantFitState::Own, 6144, 6144),
            fit(QuantFitState::No), fit(QuantFitState::No)};
    pick = rt::largest_fitting_quant(c, fits, auto1);
    check(pick && c[pick->index].label == "Q4_K_M" && pick->tier == QuantPickTier::OwnStepped,
          "one stream with a short context: an own pick, never called shared");
    // Speculation is the default: for a file whose start has no room for its drafter a smaller one
    // stands in that keeps its own beside 8K or more and half of the longest request, whatever the
    // floor says, at most one bit down by the label and not from 3 bits a weight to less.
    using rt::QuantDrafter;
    std::vector<QuantCandidate> near = {
        {.label = "UD-IQ3_XXS", .bytes = 12 * kGiB, .label_bits = 3, .bits_per_weight = 3.1},
        {.label = "Q3_K_M", .bytes = 15 * kGiB, .label_bits = 3, .bits_per_weight = 3.9},
        {.label = "Q4_K_M", .bytes = 18 * kGiB, .label_bits = 4, .bits_per_weight = 4.8}};
    const auto own = [&](std::uint32_t tokens, QuantDrafter drafter) {
        return QuantFit{.state       = QuantFitState::Own,
                        .context     = tokens,
                        .own_context = tokens,
                        .drafter     = drafter};
    };
    const QuantFit none = fit(QuantFitState::No);
    // The stand-in for candidate `first`, "none" where none does.
    const auto stands_in = [&](std::size_t first, const QuantFit& iq3, const QuantFit& q3,
                               const QuantFit& q4) {
        const auto p = rt::drafting_stand_in(near, {iq3, q3, q4}, first, auto1);
        return p ? near[p->index].label : std::string("none");
    };
    const QuantFit large = own(60096, QuantDrafter::NoRoom);
    const QuantFit kept  = own(65536, QuantDrafter::Kept);
    check(stands_in(2, none, own(32768, QuantDrafter::Kept), large) == "Q3_K_M",
          "a drafter at 32K before a larger file at 60K without one");
    check(stands_in(1, kept, own(18624, QuantDrafter::NoRoom), none) == "UD-IQ3_XXS",
          "below the quality floor too");
    check(stands_in(2, kept, none, large) == "UD-IQ3_XXS",
          "one bit down by the label, however many a weight");
    check(stands_in(1, none, large, own(32768, QuantDrafter::Kept)) == "Q4_K_M",
          "a larger one that shares a shorter pool beside its drafter");
    // Half in whole pages, as the ladder's rungs are: 62,720 tokens are the half of 125,504
    // (#2324).
    check(stands_in(2, none, own(62720, QuantDrafter::Kept), own(125504, QuantDrafter::NoRoom)) ==
                  "Q3_K_M" &&
              stands_in(2, none, own(60096, QuantDrafter::Kept),
                        own(125504, QuantDrafter::NoRoom)) == "none",
          "the rung that halves the longest request keeps half of it, the next shorter does not");
    near[0] = {.label = "Q2_K_L", .bytes = 12 * kGiB, .label_bits = 2, .bits_per_weight = 3.1};
    check(stands_in(2, kept, none, large) == "none" && stands_in(1, kept, large, none) == "Q2_K_L",
          "from Q3 to Q2, not from Q4");
    near[0].bits_per_weight = 2.9;
    check(stands_in(1, kept, large, none) == "none", "not from 3 bits a weight to less");
    near[1].bits_per_weight = 2.95;
    check(stands_in(1, kept, large, none) == "Q2_K_L", "below 3 bits already");
    near[0] = {.label = "UD-IQ3_XXS", .bytes = 12 * kGiB, .label_bits = 3, .bits_per_weight = 3.1};
    near[1].bits_per_weight                 = 3.9;
    const std::vector<QuantCandidate> eight = {
        {.label = "Q5_K_M", .bytes = 6 * kGiB, .label_bits = 5, .bits_per_weight = 5.9},
        {.label = "Q6_K", .bytes = 7 * kGiB, .label_bits = 6, .bits_per_weight = 6.7},
        {.label = "Q8_0", .bytes = 9 * kGiB, .label_bits = 8, .bits_per_weight = 8.5}};
    check(rt::within_drafting_step(eight[2], eight[1]) &&
              !rt::within_drafting_step(eight[2], eight[0]) &&
              rt::within_drafting_step(eight[1], eight[0]),
          "there is no Q7: Q8 steps down to Q6, not to Q5");
    // One that keeps its drafter itself, beside a shorter step for each: whichever of them holds
    // the longer step, itself where none does.
    check(stands_in(2, none, kept, own(16384, QuantDrafter::Kept)) == "Q3_K_M" &&
              stands_in(2, none, own(20480, QuantDrafter::Kept), own(16384, QuantDrafter::Kept)) ==
                  "Q4_K_M",
          "a longer step beside the drafter, or none");
    check(stands_in(2, kept, kept, own(262144, QuantDrafter::NoRoom)) == "Q3_K_M",
          "64K beside the drafter is enough, however long a request is without one");
    check(stands_in(2, none, own(18624, QuantDrafter::Kept), large) == "none",
          "not for a request less than half as long");
    check(stands_in(2, none, own(7936, QuantDrafter::Kept), own(8192, QuantDrafter::NoRoom)) ==
              "none",
          "nor for less than 8K");
    QuantFit desktop = own(40960, QuantDrafter::Kept);
    desktop.state    = QuantFitState::Desktop;
    check(stands_in(2, none, desktop, large) == "none", "nor by giving up the desktop's reserve");
    check(stands_in(2, none, own(65536, QuantDrafter::None), large) == "none" &&
              stands_in(2, none, own(65536, QuantDrafter::NoRoom), large) == "none",
          "nor one that decodes plainly itself");
    // The tiers alone, whatever becomes of the drafters; but what a larger file holds only over a
    // rougher KV codec is no gain over a smaller one there over a finer one that is as exact in all
    // (Qwen3.6 35B-A3B, two requests on a Quadro GV100: UD-Q6_K_XL over K8V4, 0.0126, against
    // UD-Q6_K over INT8, 0.0120; Qwen3.5 9B, four on an RTX 4070 Ti SUPER: UD-Q8_K_XL over NVFP4,
    // 0.0106, against Q8_0 over INT8, 0.0042).
    const auto picked = [&](const QuantFit& iq3, const QuantFit& q3, const QuantFit& q4) {
        const auto p = rt::largest_fitting_quant(near, {iq3, q3, q4}, auto1);
        return p ? near[p->index].label : std::string("none");
    };
    check(picked(kept, kept, large) == "Q4_K_M" &&
              picked(none, kept, own(8192, QuantDrafter::Kept)) == "Q3_K_M" &&
              picked(none, kept, own(40960, QuantDrafter::Kept)) == "Q4_K_M",
          "the tiers alone");
    // `storages` of `kld` is the KV cache's: 0.004 over INT8, 0.010 over NVFP4.
    const auto stored = [&](std::uint32_t tokens, double kld, double storages,
                            bool for_room = false) {
        QuantFit out     = own(tokens, QuantDrafter::None);
        out.for_room     = for_room;
        out.kld          = kld;
        out.storages_kld = storages;
        return out;
    };
    check(picked(none, stored(131072, 0.0120, 0.004), stored(32768, 0.0126, 0.010)) == "Q3_K_M",
          "the smaller file over a finer KV cache is no less exact");
    check(picked(none, stored(131072, 0.0140, 0.004), stored(32768, 0.0126, 0.010)) == "Q4_K_M" &&
              picked(none, stored(131072, 0.0120, 0.010), stored(32768, 0.0126, 0.010)) ==
                  "Q4_K_M" &&
              picked(none, stored(131072, 0, 0), stored(32768, 0.0126, 0.010)) == "Q4_K_M" &&
              picked(none, stored(16384, 0.0120, 0.004), stored(32768, 0.0126, 0.010)) == "Q4_K_M",
          "less exact, over the same cache, its error unknown, or with a shorter step: the larger");
    const auto down = rt::largest_fitting_quant(
        eight,
        {stored(32768, 0.0100, 0.004), stored(32768, 0.0110, 0.006), stored(32768, 0.0126, 0.010)},
        auto1);
    check(down && eight[down->index].label == "Q5_K_M", "and so on down");
    // At the same error the smaller file, whatever its bits (DECISIONS 364: Gemma 4 E4B, four on an
    // RTX 2080 Ti: UD-Q8_K_XL, 0.0039, 11 % slower than Q8_0, 0.0039); an unknown error is none.
    const auto same = [&](double q6, double q8, bool exact = false) {
        auto ask     = auto1;
        ask.exact    = exact;
        const auto p = rt::largest_fitting_quant(
            eight, {none, stored(65536, q6, 0.0039), stored(65536, q8, 0.0039)}, ask);
        return p ? eight[p->index].label : std::string("none");
    };
    check(same(0.0039, 0.0039) == "Q6_K" && same(0.0040, 0.0039) == "Q8_0" &&
              same(0, 0) == "Q8_0" && same(0.0039, 0) == "Q8_0",
          "of two with the same known error the smaller file");
    check(same(0.0039, 0.0039, true) == "Q8_0", "under exact the one with more bits");
    // Nor does one there by a narrower prompt chunk or a KV codec the choice does not weigh outrank
    // for the floor's sake at a shorter step: Qwen3.8 27B on an RTX 3060, UD-IQ3_S with 9,280
    // tokens over NVFP4 at a chunk of 128 against UD-IQ3_XXS with 34,176 over INT8.
    check(picked(stored(34176, 0.0978, 0.004), stored(9280, 0.0826, 0.010, true), none) ==
                  "UD-IQ3_XXS" &&
              picked(stored(34176, 0.0978, 0.004), stored(9280, 0.0826, 0.010), none) == "Q3_K_M" &&
              picked(stored(16384, 0.0978, 0.004), stored(9280, 0.0826, 0.010, true), none) ==
                  "Q3_K_M" &&
              picked(stored(34176, 0.0978, 0.004, true), stored(9280, 0.0826, 0.010, true), none) ==
                  "Q3_K_M",
          "below the floor with the first step, before one above it lifted to a shorter one");
    // A strict weak order.
    for (const QuantCandidate& a : c) {
        check(!rt::quant_ranks_above(a, a), "irreflexive: " + a.label);
        for (const QuantCandidate& b : c) {
            check(!(rt::quant_ranks_above(a, b) && rt::quant_ranks_above(b, a)),
                  "asymmetric: " + a.label + " " + b.label);
            for (const QuantCandidate& d : c) {
                if (rt::quant_ranks_above(a, b) && rt::quant_ranks_above(b, d)) {
                    check(rt::quant_ranks_above(a, d), "transitive");
                }
            }
        }
    }

    // The table: the rule's pick fits and no larger quantization fits at the pick's tier.
    const rt::PlanDeviceFacts device = card(24, 89);
    pr::PlanSourceFacts shape;
    shape.model = qwen27b(9 * kGiB);
    std::vector<pr::QuantListing> listing;
    for (const auto& [label, gib, bits] :
         std::vector<std::tuple<std::string, double, int>>{{"IQ2_XXS", 8.5, 2},
                                                           {"IQ3_XXS", 10.5, 3},
                                                           {"Q4_K_M", 15.4, 4},
                                                           {"Q5_K_M", 18.0, 5},
                                                           {"Q6_K", 21.0, 6},
                                                           {"Q8_0", 27.0, 8},
                                                           {"BF16", 50.0, 16}}) {
        listing.push_back({.quant  = label,
                           .format = "gguf",
                           .bytes  = static_cast<std::uint64_t>(gib * kGiB),
                           .bits   = bits});
    }
    listing.push_back({.quant = "mmproj-F16", .format = "gguf", .bytes = kGiB, .drafter = true});
    listing.push_back({.quant = "NVFP4", .format = "gguf", .bytes = 15 * kGiB, .bits = 4});
    for (const std::uint32_t context : {0U, 32768U, 131072U}) {
        for (const std::uint32_t streams : {1U, 4U}) {
            pr::DryRunInputs inputs;
            inputs.device                 = device;
            const pr::LaunchPlanOptions o = pr::launch_options(
                {.max_context = context, .max_concurrency = streams, .spec = "none"});
            inputs.options           = o.options;
            inputs.ask               = o.ask;
            const pr::QuantPlan plan = pr::plan_quants(shape, listing, inputs);
            const std::string what =
                "ctx " + std::to_string(context) + " x " + std::to_string(streams);
            check(plan.rows.size() == listing.size() - 1, "drafters left out of the table");
            check(!plan.rule.empty() && !plan.rule_code.empty(), "a rule line and its code");
            const auto row = [&](const std::string& label) -> const pr::QuantRow& {
                return *std::find_if(
                    plan.rows.begin(), plan.rows.end(),
                    [&](const pr::QuantRow& r) { return r.listing.quant == label; });
            };
            check(row("BF16").fit.state == QuantFitState::Unsupported &&
                      row("BF16").unsupported_code == "above_8_bits",
                  "BF16 GGUF is not served");
            check(row("NVFP4").unsupported_code == "nvfp4_card", "NVFP4 needs an FP4 card");
            if (!plan.pick) { continue; }
            const pr::QuantRow& chosen = plan.rows[plan.pick->index];
            check(chosen.largest && plan.chosen == plan.pick->index, "the pick is marked");
            check(chosen.fit.state == QuantFitState::Own ||
                      chosen.fit.state == QuantFitState::Shared ||
                      chosen.fit.state == QuantFitState::Desktop,
                  what + ": the pick fits");
            const bool own_tier = plan.pick->tier == QuantPickTier::Own ||
                                  plan.pick->tier == QuantPickTier::OwnStepped;
            for (const pr::QuantRow& r : plan.rows) {
                if (!r.candidate.supported ||
                    !rt::quant_ranks_above(r.candidate, chosen.candidate)) {
                    continue;
                }
                if (own_tier) {
                    check(!(r.fit.state == QuantFitState::Own &&
                            r.fit.own_context >= plan.pick->target_context),
                          what + ": no larger quantization holds the target each: " +
                              r.listing.quant + " over " + chosen.listing.quant);
                } else {
                    check(!(r.fit.state == chosen.fit.state &&
                            r.fit.context >= plan.pick->target_context),
                          what + ": no larger quantization holds the pick's step for one: " +
                              r.listing.quant + " over " + chosen.listing.quant);
                }
            }
            // Auto with several streams: the launch pins the own context the pick was made for,
            // and a plan pinned there keeps every stream's own.
            if (context == 0 && streams > 1 && chosen.launch_context != 0) {
                check(chosen.launch_context == chosen.fit.own_context, what + ": launch context");
                pr::DryRunInputs pinned = inputs;
                const pr::LaunchPlanOptions p =
                    pr::launch_options({.max_context     = chosen.launch_context,
                                        .max_concurrency = streams,
                                        .spec            = "none"});
                pinned.options                  = p.options;
                const pr::PlannedSpeculation at = pr::plan_model(
                    pr::with_weights(shape, chosen.weight_bytes, chosen.basis), pinned);
                check(own_fit(at.plan), what + ": the pinned launch keeps each stream's own");
            }
            if (context != 0) {
                check(chosen.launch_context == context, what + ": a pinned launch keeps it");
            }
            // The JSON document carries the schema's fields.
            const nlohmann::json doc =
                pr::dry_plan_document(shape, "test/repo", "hub", inputs, chosen.planned, &plan);
            check(doc["schema"] == "ninferno-dry-plan/1", "schema");
            check(doc["chosen"] == chosen.listing.quant, "chosen in the document");
            check(doc["pick"].is_object() && doc["pick"]["quant"] == chosen.listing.quant &&
                      doc["pick"]["card_gb"] == 24,
                  "the pick in the document");
            check(doc["rule_code"] == "largest_fits" &&
                      doc["rule_params"]["quant"] == chosen.listing.quant,
                  "the rule as data");
            check(doc["device"]["card_gb"] == 24, "the card as sold");
            check(doc["plan"].contains("ladder") && doc["plan"].contains("speculation"),
                  "plan with ladder and speculation");
            check(doc["quants"].size() == plan.rows.size(), "every row");
            for (const auto& q : doc["quants"]) {
                for (const char* key : {"state", "own_context", "launch_context", "below_floor",
                                        "low_quality", "drafter_bytes", "unsupported_code",
                                        "weights_basis", "fits", "fits_shared"}) {
                    check(q.contains(key), std::string("quants[].") + key);
                }
            }
            for (const char* key : {"fits", "rung", "rungs", "reserve", "context", "pool_contexts",
                                    "private_contexts", "kv_dtype", "state_dtype", "reason",
                                    "reason_code", "reason_params", "fits_instead"}) {
                check(doc["plan"].contains(key), std::string("plan.") + key);
            }
            for (const char* key : {"ask", "served", "fallbacks", "load", "basis"}) {
                check(doc["plan"]["speculation"].contains(key), std::string("speculation.") + key);
            }
            check(!doc["plan"]["speculation"].contains("classes") &&
                      !doc["plan"]["speculation"].contains("modeled_load"),
                  "no context classes or modeled load: the round-cost model is gone");
        }
    }
    // The quantization by worth (plan_quants: within the rule's tier, each row at its own choice):
    // where the generation decides (Ada: its reference card's factors and Qwen 3.5 dense's curve
    // rest on two cards); the rule's largest elsewhere (Turing: no reference card), and wherever a
    // row's bits are unknown (it has no place on the curve and would look exact).
    {
        // Unknown bits: the model's parameters unknown, so no row's bits per weight (the labels'
        // bits rank the rule's rows, but the choice's accuracy term reads bits per weight).
        pr::PlanSourceFacts no_params = shape;
        no_params.model.params        = 0;
        const auto planned = [&](int cc, std::uint32_t context, bool unknown_bits) {
            pr::DryRunInputs inputs;
            inputs.device                 = card(24, cc);
            inputs.gpu.compute_capability = cc;
            const pr::LaunchPlanOptions o =
                pr::launch_options({.max_context = context, .max_concurrency = 1, .spec = "none"});
            inputs.options = o.options;
            inputs.ask     = o.ask;
            return pr::plan_quants(unknown_bits ? no_params : shape, listing, inputs);
        };
        int weighed = 0;
        for (const std::uint32_t context : {0U, 32768U, 131072U}) {
            const std::string what = "ctx " + std::to_string(context);
            const pr::QuantPlan ada = planned(89, context, false);
            check(ada.pick.has_value(), what + ": Ada picks");
            // The listing's files carry no identity (#368): every row's accuracy is the curve's
            // estimate, so none decides and the rule's largest stands, said.
            check(ada.pick && !ada.by_worth && ada.quality_withheld &&
                      !ada.quality_estimates.empty() &&
                      ada.rule_params.value("quality_withheld", false) &&
                      ada.rule.find("not measured on these files") != std::string::npos,
                  what + ": estimated accuracy trades no speed: " + ada.rule);
            if (ada.pick && ada.by_worth) {
                ++weighed;
                const pr::QuantRow& pick    = ada.rows[ada.pick->index];
                const pr::QuantRow& largest = ada.rows[ada.largest_index.value_or(ada.pick->index)];
                check(ada.largest_index && *ada.largest_index != ada.pick->index &&
                          ada.rule_code == "best_worth",
                      what + ": the worth's pick is said beside the rule's largest");
                check(rt::below_quality_floor(pick.candidate) == rt::below_quality_floor(largest.candidate),
                      what + ": the worth weighs within the rule's side of the floor");
                check(pick.fit.own_context >= ada.pick->target_context,
                      what + ": the worth's pick holds the target each");
                check(ada.trade && ada.trade->time_ratio > 1 && ada.trade->kld_delta < 0 &&
                          ada.rule.find("lambda 25: 0.001 KLD is worth 2.5 % of a request's time") !=
                              std::string::npos,
                      what + ": the trade said (the largest slower and more accurate): " + ada.rule);
            }
            std::cout << "  Ada 27B " << what << ": "
                      << (ada.pick ? ada.rows[ada.pick->index].listing.quant : std::string("-"))
                      << (ada.by_worth ? " (by worth)" : " (the rule's largest)") << "\n";
            const pr::QuantPlan turing = planned(75, context, false);
            check(turing.pick && !turing.by_worth && turing.rule_code != "best_worth",
                  what + ": Turing keeps the rule's largest");
            const pr::QuantPlan unknown = planned(89, context, true);
            check(!unknown.by_worth, what + ": unknown bits per weight keep the rule's largest");
        }
        std::cout << "  Ada 27B: " << weighed << " of 3 contexts decided by worth\n";
    }
    // Mixed evidence (#368): rows whose files are the curve's measured files at their bits (the
    // digests and bits of choice_constants.h kQuantKld) are direct; rows without an identity are
    // estimates. The trade weighs the direct rows alone, and only where the rule's pick is direct.
    {
        struct Row {
            const char* label;
            double bits;
            const char* digest; // "" none
        };
        const auto listing_of = [](const std::vector<Row>& rows) {
            std::vector<pr::QuantListing> out;
            for (const Row& r : rows) {
                pr::QuantListing l{.quant  = r.label,
                                   .format = "gguf",
                                   .bytes  = static_cast<std::uint64_t>(r.bits * 27e9 / 8),
                                   .bits   = static_cast<int>(r.bits)};
                l.weights = r.digest;
                out.push_back(l);
            }
            return out;
        };
        const char* q6 = "91898433cf5ce0a8f45516a4cc3e9343b6e01d052d01f684309098c66a326c59";
        const char* q5 = "dc2a39aef291f91a9116ad214058da0d86eb648743a124bd8c333787c4b9c91c";
        const char* q4 = "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8";
        const std::vector<Row> mixed = {{"Q8_0", 8.516, ""},     {"Q6_K", 6.665, q6},
                                        {"Q5_K_M", 5.878, q5},   {"Q4_K_M", 5.080, q4},
                                        {"Q4_K_S", 4.810, ""},   {"IQ4_XS", 4.617, ""}};
        std::vector<Row> estimated_top = mixed;
        estimated_top[1].digest        = ""; // the Q6_K row's files unknown
        const auto planned = [&](const std::vector<Row>& rows, std::uint32_t context) {
            pr::PlanSourceFacts facts = shape;
            pr::DryRunInputs inputs;
            inputs.device                 = card(24, 89);
            inputs.gpu.compute_capability = 89;
            const pr::LaunchPlanOptions o =
                pr::launch_options({.max_context = context, .max_concurrency = 1, .spec = "none"});
            inputs.options = o.options;
            inputs.ask     = o.ask;
            return pr::plan_quants(facts, listing_of(rows), inputs);
        };
        const auto has = [](const std::vector<std::string>& v, const std::string& s) {
            return std::find(v.begin(), v.end(), s) != v.end();
        };
        int traded = 0;
        for (const std::uint32_t context : {0U, 32768U, 131072U}) {
            const std::string what = "mixed ctx " + std::to_string(context);
            const pr::QuantPlan p  = planned(mixed, context);
            if (!p.pick) {
                check(false, what + ": a pick");
                continue;
            }
            const std::string pick    = p.rows[p.pick->index].listing.quant;
            const std::string largest = p.rows[p.largest_index.value_or(p.pick->index)].listing.quant;
            const bool direct_largest = largest == "Q6_K" || largest == "Q5_K_M" || largest == "Q4_K_M";
            if (!p.by_worth && !p.quality_withheld && p.quality_estimates.empty()) {
                continue; // the worth does not weigh this tier
            }
            check(!has(p.quality_estimates, "Q6_K") && !has(p.quality_estimates, "Q5_K_M") &&
                      !has(p.quality_estimates, "Q4_K_M") && has(p.quality_estimates, "Q4_K_S") &&
                      has(p.quality_estimates, "IQ4_XS"),
                  what + ": the rows without measured files are the estimates");
            check(p.quality_withheld == !direct_largest,
                  what + ": withheld exactly where the rule's pick (" + largest + ") is an estimate");
            check(!p.by_worth || pick == "Q6_K" || pick == "Q5_K_M" || pick == "Q4_K_M",
                  what + ": the worth picks only among the measured rows (" + pick + ")");
            traded += p.by_worth ? 1 : 0;
            std::cout << "  mixed 27B " << what << ": " << pick
                      << (p.by_worth ? " (by worth over " + largest + ")" : " (the rule's largest)")
                      << "\n";
            // The same listing with the rule's pick's files unknown: no trade at all.
            if (largest == "Q6_K") {
                const pr::QuantPlan e = planned(estimated_top, context);
                check(e.pick && !e.by_worth && e.quality_withheld &&
                          e.rows[e.pick->index].listing.quant == "Q6_K",
                      what + ": an estimated pick keeps the rule's largest");
            }
        }
        // The listing's order does not decide (#618 step 8; the quant rows are ranked here, not
        // sorted by choose()): the same rows reversed, rotated and shuffled pick the same quant by
        // the same rule.
        for (const std::uint32_t context : {0U, 32768U, 131072U}) {
            const pr::QuantPlan base = planned(mixed, context);
            if (!base.pick) { continue; }
            const std::string want = base.rows[base.pick->index].listing.quant;
            std::vector<std::vector<Row>> orders;
            orders.emplace_back(mixed.rbegin(), mixed.rend());
            orders.emplace_back(mixed.begin() + 2, mixed.end());
            orders.back().insert(orders.back().end(), mixed.begin(), mixed.begin() + 2);
            for (unsigned seed = 1; seed <= 3; ++seed) {
                std::vector<Row> shuffled = mixed;
                std::mt19937 rng(seed);
                std::shuffle(shuffled.begin(), shuffled.end(), rng);
                orders.push_back(std::move(shuffled));
            }
            for (const std::vector<Row>& order : orders) {
                const pr::QuantPlan q = planned(order, context);
                check(q.pick && q.rows[q.pick->index].listing.quant == want &&
                          q.by_worth == base.by_worth,
                      "mixed ctx " + std::to_string(context) +
                          ": the listing's order does not decide the quant (" + want + ")");
            }
        }
        std::cout << "  mixed 27B: " << traded << " of 3 contexts traded among measured rows\n";
    }
    // A safetensors checkpoint: planned at its converted size, or not planned (never refused).
    {
        const nlohmann::json dense = {{"model_type", "qwen3_5_text"}};
        check(pr::checkpoint_converted_bytes(dense, 54 * kGiB) == 54 * kGiB,
              "a BF16 dense checkpoint runs at its own size");
        const nlohmann::json moe = {{"text_config",
                                     {{"model_type", "qwen3_5_moe_text"},
                                      {"num_experts", 256},
                                      {"num_hidden_layers", 40},
                                      {"hidden_size", 2048},
                                      {"moe_intermediate_size", 512}}}};
        const auto bytes         = pr::checkpoint_converted_bytes(moe, 67 * kGiB);
        check(bytes && *bytes > 17 * kGiB && *bytes < 25 * kGiB,
              "a 35B-A3B BF16 checkpoint converts to about 20 GiB");
        std::vector<pr::QuantListing> one = {
            {.quant = "", .format = "safetensors", .bytes = 54 * kGiB, .bits = 16}};
        pr::DryRunInputs inputs;
        inputs.device                 = device;
        const pr::LaunchPlanOptions o = pr::launch_options({.spec = "none"});
        inputs.options                = o.options;
        inputs.ask                    = o.ask;
        check(pr::plan_quants(shape, one, inputs).rows[0].fit.state == QuantFitState::Unknown,
              "a checkpoint of unknown converted size is not planned, not refused");
        one[0].converted_bytes      = 54 * kGiB;
        const pr::QuantPlan planned = pr::plan_quants(shape, one, inputs);
        check(planned.rows[0].converted && planned.rows[0].weight_bytes == 54 * kGiB &&
                  planned.rows[0].fit.state == QuantFitState::No,
              "planned at its converted size");
    }
    // An unreadable shape: every row unknown, nothing picked (the caller falls back).
    {
        pr::PlanSourceFacts blank;
        pr::DryRunInputs inputs;
        inputs.device                 = device;
        const pr::LaunchPlanOptions o = pr::launch_options({.spec = "none"});
        inputs.options                = o.options;
        inputs.ask                    = o.ask;
        const pr::QuantPlan plan      = pr::plan_quants(blank, listing, inputs);
        check(!plan.pick, "nothing picked without a shape");
        check(plan.rows[2].fit.state == QuantFitState::Unknown &&
                  pr::plan_reason_code(plan.rows[2].planned.plan).code == "shape_unknown",
              "unknown, with its code");
    }
    // One stream under an automatic context on a WDDM card driving the display (a class reserve):
    // a row is own only where the start's own automatic plan keeps every stream's context, never
    // where a pinned probe without the reserve would (the start serves those on a survival rung).
    {
        const rt::PlanDeviceFacts desktop = card(24, 89, true, true);
        pr::DryRunInputs inputs;
        inputs.device                 = desktop;
        const pr::LaunchPlanOptions o = pr::launch_options({.spec = "none"});
        inputs.options                = o.options;
        inputs.ask                    = o.ask;
        const pr::QuantPlan plan      = pr::plan_quants(shape, listing, inputs);
        for (const pr::QuantRow& r : plan.rows) {
            if (r.fit.state != QuantFitState::Own) { continue; }
            const rt::DryRunRung* chosen = r.planned.plan.chosen();
            check(chosen != nullptr && !chosen->rung.survival,
                  r.listing.quant + ": own at one stream only on the start's own plan");
        }
    }
    // Several streams under an automatic context: a row launched at its own context per stream
    // shows the launch's plan (--max-context-cap at that context: still automatic, the step-down
    // rungs kept), not the uncapped pool the streams would share.
    {
        pr::DryRunInputs inputs;
        inputs.device                 = device;
        const pr::LaunchPlanOptions o = pr::launch_options({.max_concurrency = 4, .spec = "none"});
        inputs.options                = o.options;
        inputs.ask                    = o.ask;
        const pr::QuantPlan plan      = pr::plan_quants(shape, listing, inputs);
        for (const pr::QuantRow& r : plan.rows) {
            if (r.launch_context == 0) { continue; }
            const rt::DryRunRung* chosen = r.planned.plan.chosen();
            check(chosen != nullptr && chosen->rung.max_context <= r.launch_context &&
                      r.planned.plan.axes.context_automatic &&
                      r.planned.plan.axes.context_ceiling == r.launch_context,
                  r.listing.quant + ": the plan shown is the launch's, capped at its context");
        }
    }
    // On a 24 GB card at 32K x 1 a 27B fits at Q6_K, not at Q8_0 (the lab's 4090).
    {
        pr::DryRunInputs inputs;
        inputs.device                 = device;
        const pr::LaunchPlanOptions o = pr::launch_options({.max_context = 32768, .spec = "none"});
        inputs.options                = o.options;
        inputs.ask                    = o.ask;
        const pr::QuantPlan plan      = pr::plan_quants(shape, listing, inputs);
        check(plan.chosen && plan.rows[*plan.chosen].listing.quant == "Q6_K",
              "27B at 32K x 1 on 24 GB: Q6_K (" + plan.rule + ")");
    }
}

// ---- 4. Speculation: the start's order, one step served.

// Qwen4 (#1386): the plan names the start's engine family (spec::engine_family_of), so a hub
// GGUF's subject finds the registry's qwen4 entry and its MTP block, as the start's
// engine_for_architecture does; before, the plan knew no family and took the built-in mtp:3.
void test_qwen4_speculation_subject() {
    check(ninferno::spec::engine_family_of("qwen4_moe_text") == "qwen4" &&
              ninferno::spec::engine_family_of("qwen3_5_moe_text") == "qwen3_5" &&
              ninferno::spec::engine_family_of("llama").empty(),
          "the model types' engine families");
    pr::PlanSourceFacts facts;
    facts.model                          = moe35b(15 * kGiB);
    facts.model.model_type               = "qwen4_moe_text";
    facts.shape.hidden_size              = 2048;
    facts.shape.num_hidden_layers        = 40;
    facts.shape.vocab_size               = 248320;
    facts.shape.builtin_mtp              = true;
    facts.shape.active_params            = 3e9;
    const ninferno::spec::GpuKey gpu     = pr::gpu_key_of(card(24, 89));
    const pr::SpeculationSubject subject = pr::planned_subject(
        pr::PlannedTarget{.repo = "unsloth/Qwen4-35B-A3B-GGUF", .facts = facts, .gguf = true}, gpu);
    check(subject.components.contains("mtp"), "Qwen4's MTP block is a component");
    check(subject.resolved && subject.resolved->source.find("qwen4") != std::string::npos,
          "a Qwen4 GGUF's subject finds the registry's qwen4 entry: " +
              (subject.resolved ? subject.resolved->source : std::string("none")));
    // Its ranked proposal head is planned (priced per quantization), as for Qwen 3.5; not for a
    // family whose Engine drafts without one.
    check(
        pr::attached_drafter_memory(subject, {}, "qwen4_moe_text", 2048, nullptr).proposal_planned,
        "Qwen4 plans the proposal head");
    check(!pr::attached_drafter_memory(subject, {}, "gemma4_text", 2048, nullptr).proposal_planned,
          "Gemma 4 plans none");
}

// A fresh start of a GGUF hub model attaches its separate drafters where its card's measured row
// is reached only with them (#1462): the plan counts them attached (PlannedSubjects), the server
// resolves that row once they are, and without them it reads the registry entry by the shape over
// the built-in drafters. Qwen3.8-27B on an RTX 5070 Ti: the gb203:70sm row (mtp:3+head, tuned on
// the artifact with DFlash2) requires DFlash2, so the start without it fell to the "*" row; its
// served choice drafts with the built-in MTP, so the choice alone never asked for the drafter.
void test_start_attaches_drafters() {
    const auto plan_on = [](const pr::PlanSourceFacts& facts, const rt::PlanDeviceFacts& device,
                            const pr::SpeculationSubject* subject) {
        pr::DryRunInputs inputs;
        inputs.device                 = device;
        inputs.gpu                    = pr::gpu_key_of(device);
        const pr::LaunchPlanOptions o = pr::launch_options({});
        inputs.options                = o.options;
        inputs.ask                    = o.ask;
        inputs.subject                = subject;
        return pr::plan_model(facts, inputs).speculation;
    };
    std::string error;
    const auto ti = pr::plan_device_of_board("RTX 5070 Ti", &error);
    check(ti.has_value(), "the RTX 5070 Ti board: " + error);
    if (!ti) { return; }
    const ninferno::spec::GpuKey gpu = pr::gpu_key_of(*ti);
    check(!gpu.chain.empty() && gpu.chain.front() == "gb203:70sm", "the 5070 Ti's own class");
    pr::PlanSourceFacts facts;
    facts.model                   = qwen27b(11 * kGiB);
    facts.shape.hidden_size       = 5120;
    facts.shape.num_hidden_layers = 64;
    facts.shape.vocab_size        = 248320;
    facts.shape.builtin_mtp       = true;
    facts.shape.active_params     = 27e9;
    pr::PlannedSubjects subjects(
        pr::PlannedTarget{.repo = "unsloth/Qwen3.8-27B-GGUF", .facts = facts, .gguf = true}, gpu,
        {});
    const pr::SpeculationSubject& with  = subjects.of("UD-IQ3_XXS", "");
    const pr::SpeculationSubject* alone = subjects.alone("UD-IQ3_XXS", "");
    check(!with.attached_drafters.empty() && alone != nullptr && alone->attached_drafters.empty(),
          "the start without the drafters is another subject, none attached");
    if (alone == nullptr) { return; }
    const pr::SpeculationReport measured = plan_on(facts, *ti, &with);
    const pr::SpeculationReport fresh    = plan_on(facts, *ti, alone);
    // mtp:3+head where the conversion plans the proposal head (not planned here: mtp:3).
    check(measured.label.rfind("mtp:3", 0) == 0 && measured.basis == "own",
          "with the drafters: the card's measured row: " + measured.label + " " + measured.basis);
    check(fresh.label != measured.label || fresh.load != measured.load,
          "without them another row: " + fresh.label + " " + fresh.basis);
    check(!pr::uses_attached_drafter(with, measured),
          "the measured row drafts with the built-in MTP: the choice alone attaches nothing");
    check(pr::start_attaches_drafters(with, measured, &fresh),
          "the start attaches them: the measured row is reached only with them");
    check(!pr::start_attaches_drafters(with, measured, nullptr),
          "a start with no other subject (a conversion with them here): nothing more");
    // Never for plain decode: attaching a drafter for a row that decodes plainly would give up
    // the speculation a start without it serves.
    pr::SpeculationReport plain;
    check(!pr::start_attaches_drafters(with, plain, &fresh), "a plain row attaches nothing");

    // Control: Qwen4-35B-A3B on an RTX 4090, whose profiles there need only its MTP block (the
    // ad102 row, the lab's MTP pairs): with or without the DFlash2 drafter the same speculation,
    // so nothing is attached.
    const auto big = pr::plan_device_of_board("RTX 4090", &error);
    check(big.has_value(), "the RTX 4090 board: " + error);
    if (!big) { return; }
    pr::PlanSourceFacts moe;
    moe.model                   = moe35b(15 * kGiB);
    moe.model.model_type        = "qwen4_moe_text";
    moe.shape.hidden_size       = 2048;
    moe.shape.num_hidden_layers = 40;
    moe.shape.vocab_size        = 248320;
    moe.shape.builtin_mtp       = true;
    moe.shape.active_params     = 3e9;
    pr::PlannedSubjects moes(
        pr::PlannedTarget{.repo = "unsloth/Qwen4-35B-A3B-GGUF", .facts = moe, .gguf = true},
        pr::gpu_key_of(*big), {});
    const pr::SpeculationSubject& moe_with  = moes.of("UD-Q4_K_XL", "");
    const pr::SpeculationSubject* moe_alone = moes.alone("UD-Q4_K_XL", "");
    check(moe_alone != nullptr, "Qwen4 has a separate drafter: another subject");
    if (moe_alone == nullptr) { return; }
    const pr::SpeculationReport moe_measured = plan_on(moe, *big, &moe_with);
    const pr::SpeculationReport moe_fresh    = plan_on(moe, *big, moe_alone);
    check(moe_measured.label == moe_fresh.label && moe_measured.load == moe_fresh.load &&
              moe_measured.engine.backend == ninferno::SpeculativeBackend::Mtp,
          "the same row either way: " + moe_measured.label + " / " + moe_fresh.label);
    check(!pr::start_attaches_drafters(moe_with, moe_measured, &moe_fresh),
          "no row needs the separate drafter: nothing attached");
    // A local GGUF (no hub id) plans none attached: no other subject.
    pr::PlannedSubjects local(pr::PlannedTarget{.facts = facts, .gguf = true}, gpu, {});
    check(local.alone("UD-IQ3_XXS", "") == nullptr, "a local GGUF: no other subject");
}

// A start attaches no drafter it would not run (#1508), and still attaches one a flag's choice is
// reached only with (#1462). Real plans of Qwen3.8-27B GGUF at one stream, the drafters attached
// (`with`) and not (`alone`):
// - RTX 5070 Ti, UD-IQ4_XS: the gb203 profile measured on these weights drafts with DFlash2, which
//   does not fit 16 GB at the automatic context; the plan serves its measured fit fallback (the
//   built-in MTP) either way, under the same bounds, so nothing is attached;
// - RTX 4070 Ti SUPER (ad103), UD-IQ3_XXS, thinking off: the profile's non-thinking choice drafts
//   with the built-in MTP (mtp:3+head) but is reached only with DFlash2 attached (its thinking
//   choice drafts with it), so the drafter is attached.
void test_start_attaches_only_drafters_it_runs() {
    const std::string kQwen27bCommit      = "4ca720788d1e01f1bff70c033e0d0028fd02e502";
    constexpr std::uint64_t kDFlash2Bytes = 3850000000ULL;
    // The separate drafter's weights a start with it plans beside the target (z-lab's DFlash2
    // file for Qwen3.8-27B), none without it.
    const auto plan_on = [](const pr::PlanSourceFacts& facts, const rt::PlanDeviceFacts& device,
                            const pr::SpeculationSubject* subject, bool thinking,
                            std::uint32_t streams, std::uint64_t drafter_bytes) {
        pr::DryRunInputs inputs;
        inputs.drafter_bytes          = drafter_bytes;
        inputs.device                 = device;
        inputs.gpu                    = pr::gpu_key_of(device);
        inputs.gpu.streams            = streams;
        const pr::LaunchPlanOptions o = pr::launch_options({});
        inputs.options                = o.options;
        inputs.ask                    = o.ask;
        inputs.ask.thinking           = thinking;
        inputs.subject                = subject;
        return pr::plan_model(facts, inputs).speculation;
    };
    const auto facts_of = [](std::uint64_t weights) {
        pr::PlanSourceFacts facts;
        facts.model                   = qwen27b(weights);
        facts.shape.hidden_size       = 5120;
        facts.shape.num_hidden_layers = 64;
        facts.shape.vocab_size        = 248320;
        facts.shape.builtin_mtp       = true;
        facts.shape.active_params     = 27e9;
        return facts;
    };

    struct Case {
        const char* board;
        const char* quant;
        std::uint64_t weights; // the GGUF's file size
        bool thinking;
        bool attaches;
    };

    // The RTX 4070 Ti SUPER's UD-IQ3_XXS profile drafts mtp:3 with DFlash2 attached; without it
    // the class's profile measured with MTP alone (#1512) serves the same mtp:3, so the start no
    // longer attaches the drafter.
    for (const Case& c : {Case{"RTX 5070 Ti", "UD-IQ4_XS", 14252845984ULL, true, false},
                          Case{"RTX 4070 Ti SUPER", "UD-IQ3_XXS", 10934860704ULL, false, false}}) {
        std::string error;
        const auto device = pr::plan_device_of_board(c.board, &error);
        check(device.has_value(), std::string(c.board) + ": " + error);
        if (!device) { continue; }
        const std::string what           = std::string(c.board) + " " + c.quant;
        const pr::PlanSourceFacts facts  = facts_of(c.weights);
        const ninferno::spec::GpuKey gpu = pr::gpu_key_of(*device);
        pr::PlannedSubjects subjects(pr::PlannedTarget{.repo   = "unsloth/Qwen3.8-27B-GGUF",
                                                       .facts  = facts,
                                                       .gguf   = true,
                                                       .quant  = c.quant,
                                                       .commit = kQwen27bCommit},
                                     gpu, {});
        const pr::SpeculationSubject& with  = subjects.of(c.quant, "");
        const pr::SpeculationSubject* alone = subjects.alone(c.quant, "");
        check(alone != nullptr, what + ": the start without the drafters is another subject");
        if (alone == nullptr) { continue; }
        const pr::SpeculationReport served =
            plan_on(facts, *device, &with, c.thinking, 1, kDFlash2Bytes);
        const pr::SpeculationReport fresh = plan_on(facts, *device, alone, c.thinking, 1, 0);
        std::cout << what << (c.thinking ? "" : " thinking off") << ": with " << served.label
                  << " (" << served.basis << ", " << served.source << "), alone " << fresh.label
                  << " (" << fresh.basis << ", " << fresh.source << ")\n";
        check(!pr::uses_attached_drafter(with, served),
              what + ": the served " + served.label + " drafts with the built-in MTP");
        check(pr::start_attaches_drafters(with, served, &fresh, 1) == c.attaches,
              what +
                  (c.attaches ? ": attached, its row is reached only with it ("
                              : ": not attached, the same configuration without it (") +
                  served.label + " / " + fresh.label + ")");
        if (!c.attaches) {
            check(served.label == fresh.label,
                  what + ": without the drafter the same fit fallback serves");
            // Here the bounds agree too (the fit fallback's own, the profile's table cleared on
            // both), so several streams (#1462's comparison alone) leave it out as well; where
            // they differ, test_plan_drafter_kinds checks the one-stream rule.
            // The RTX 4070 Ti SUPER's two profiles bound load differently (UD-IQ3_XXS with
            // DFlash2, the MTP-alone one measured on UD-IQ2_XXS): from two streams the start may
            // attach, which test_plan_drafter_kinds checks.
            if (std::string_view(c.board) == "RTX 5070 Ti") {
                check(!pr::start_attaches_drafters(with, served, &fresh, 8),
                      what + ": the same configuration and bounds: not attached at any streams");
            }
        }
    }
}

// What an automatic start serves beside a drafter (DECISIONS 188), on real plans of Qwen3.8-27B
// GGUF. One request on a 16 GB board: at the usual prefill chunk MTP leaves a third of plain
// decode's context, at a narrower one more than half, and the start is given that chunk. A pool
// pinned beside an automatic context: whatever its size, the start comes up where one with a named
// KV codec does.
void test_automatic_start_keeps_the_drafter() {
    const auto start_of = [](const char* board, const char* quant, std::uint64_t weights,
                             std::uint32_t streams, std::optional<std::uint32_t> pool) {
        struct Start {
            std::optional<pr::ServedChoice> served;
            pr::PlannedSpeculation planned;
            pr::StartAxes axes;
            // Whether plain decode over a KV codec the user names fits beside the pool.
            bool comes_up_named = false;
        } out;
        std::string error;
        const auto device = pr::plan_device_of_board(board, &error);
        check(device.has_value(), std::string(board) + ": " + error);
        if (!device) { return out; }
        pr::PlanSourceFacts facts;
        facts.model                          = qwen27b(weights);
        facts.shape.hidden_size              = 5120;
        facts.shape.num_hidden_layers        = 64;
        facts.shape.vocab_size               = 248320;
        facts.shape.builtin_mtp              = true;
        facts.shape.active_params            = 27e9;
        ninferno::spec::GpuKey gpu           = pr::gpu_key_of(*device);
        gpu.streams                          = streams;
        const pr::SpeculationSubject subject = pr::planned_subject(
            pr::PlannedTarget{.repo   = "unsloth/Qwen3.8-27B-GGUF",
                              .facts  = facts,
                              .gguf   = true,
                              .quant  = quant,
                              .commit = "4ca720788d1e01f1bff70c033e0d0028fd02e502"},
            gpu);
        pr::DryRunInputs inputs;
        inputs.device           = *device;
        inputs.gpu              = gpu;
        pr::LaunchPlanOptions o = pr::launch_options({.max_concurrency = streams});
        if (pool) { o.options.kv_capacity = ninferno::KvCapacityPolicy::explicit_capacity(*pool); }
        inputs.options = o.options;
        inputs.ask     = o.ask;
        inputs.subject = &subject;
        out.served     = pr::choose_at_weights(facts, inputs, inputs.pins, quant);
        for (const char* kv : {"int8", "k8v4", "nvfp4"}) {
            if (!pool || out.comes_up_named) { break; }
            pr::DryRunInputs named = inputs;
            const pr::LaunchPlanOptions by_name =
                pr::launch_options({.max_concurrency = streams, .kv_dtype = kv, .spec = "none"});
            named.options             = by_name.options;
            named.options.kv_capacity = o.options.kv_capacity;
            named.ask                 = by_name.ask;
            named.pins.kv             = true;
            out.comes_up_named        = pr::plan_model(facts, named).plan.fits;
        }
        check(out.served.has_value(), std::string(board) + ": a choice");
        if (!out.served) { return out; }
        out.axes                  = pr::start_axes(*out.served, inputs.pins);
        const pr::DryRunInputs at = pr::inputs_at_choice(inputs, *out.served, inputs.pins);
        out.planned =
            pr::plan_at_choice(facts, at, *out.served, inputs.pins, pr::plan_model(facts, at));
        return out;
    };
    const auto drafts = [](const pr::PlannedSpeculation& planned) {
        return planned.speculation.engine.backend != ninferno::SpeculativeBackend::None;
    };
    // One request beside weights that leave MTP its context and beside ones that hardly do: it
    // holds 32K or half of what plain decode does, at the widest prefill chunk that leaves it so.
    bool wide = false, narrow = false;
    for (const double gib : {12.3, 13.8, 14.4, 14.5}) {
        const auto start       = start_of("RTX 4070 Ti SUPER", "UD-IQ4_XS",
                                          static_cast<std::uint64_t>(gib * kGiB), 1, std::nullopt);
        const std::string what = "one request beside " + std::to_string(gib) + " GiB: ";
        if (!start.served || !start.served->choice.chosen) {
            check(false, what + "a chosen candidate");
            continue;
        }
        const auto& choice         = start.served->choice;
        const rt::DryRunRung* rung = start.planned.plan.chosen();
        std::uint32_t plain        = 0;
        for (const auto& s : choice.scored) {
            if (s.candidate.drafter == 0 && s.candidate.kv == KvCacheStorage::Int8Group64) {
                plain = std::max(plain, s.own_context);
            }
        }
        const std::uint32_t room = std::min(32768U, plain / 2);
        std::cout << what << (drafts(start.planned) ? "mtp" : "plain") << " at "
                  << (rung != nullptr ? rung->rung.max_context : 0) << " of " << plain << ", chunk "
                  << (rung != nullptr ? rung->rung.prefill_chunk : 0) << '\n';
        check(drafts(start.planned), what + "a drafter");
        (*start.axes.chunk < 1024 ? narrow : wide) = true;
        check(plain != 0 && rung != nullptr && !rung->rung.survival &&
                  rung->rung.max_context >= room && rung->rung.prefill_chunk == *start.axes.chunk,
              what + "the drafter with its room, at the chunk the start is given");
    }
    check(wide && narrow, "a drafter at the usual chunk and at a narrower one");
    bool drafted = false, plain = false, refused = false;
    for (const std::uint32_t streams : {4U, 8U}) {
        for (const std::uint32_t pool : {65536U, 155648U, 204800U, 221184U, 237568U, 262144U}) {
            const auto start = start_of("RTX 5070 Ti", "UD-IQ3_XXS", 10934860704ULL, streams, pool);
            if (!start.served) { continue; }
            const std::string what = "a pool of " + std::to_string(pool) + " for " +
                                     std::to_string(streams) + " requests: ";
            check(!start.comes_up_named || (start.served->choice.chosen && start.planned.plan.fits),
                  what + "the automatic start comes up where one with a named KV codec does");
            if (start.planned.plan.fits) {
                (drafts(start.planned) ? drafted : plain) = true;
            } else {
                refused = true;
            }
        }
    }
    check(drafted && refused, "pools beside a drafter and pools too large for any candidate");
    std::cout << "pinned pools: drafted " << drafted << ", plain " << plain << '\n';
}

// The choice may take another activation mode than its options came with. A start then resolves its
// drafter in that mode, whose rounds are priced by other kernels, and the plan of the choice reads
// the same subject.
void test_choice_activations() {
    using Mode = ninferno::ActivationMode;
    int others = 0;
    for (const char* board : {"RTX 3090", "RTX 4090", "RTX 5090"}) {
        std::string error;
        const auto device = pr::plan_device_of_board(board, &error);
        check(device.has_value(), std::string(board) + ": " + error);
        if (!device) { continue; }
        for (const Mode asked : {Mode::Fast, Mode::Exact}) {
            const std::string what =
                std::string(board) + (asked == Mode::Fast ? " asked fast: " : " asked exact: ");
            pr::PlanSourceFacts facts;
            facts.model                   = qwen27b(14252845984ULL);
            facts.shape.hidden_size       = 5120;
            facts.shape.num_hidden_layers = 64;
            facts.shape.vocab_size        = 248320;
            facts.shape.builtin_mtp       = true;
            facts.shape.active_params     = 27e9;
            const pr::PlannedTarget target{.repo   = "unsloth/Qwen3.8-27B-GGUF",
                                           .facts  = facts,
                                           .gguf   = true,
                                           .quant  = "UD-IQ4_XS",
                                           .commit = "4ca720788d1e01f1bff70c033e0d0028fd02e502"};
            const auto in = [&](Mode mode) {
                ninferno::spec::GpuKey gpu = pr::gpu_key_of(*device);
                gpu.activations            = mode;
                return pr::planned_subject(target, gpu);
            };
            pr::SpeculationSubject subject = in(asked);
            std::vector<Mode> resolved;
            subject.at_key = [&](const auto& change) {
                ninferno::spec::GpuKey key;
                change(key);
                resolved.push_back(key.activations);
                return in(key.activations);
            };
            const pr::LaunchPlanOptions o =
                pr::launch_options({.max_context = 32768, .max_concurrency = 1});
            pr::DryRunInputs inputs;
            inputs.device              = *device;
            inputs.gpu                 = pr::gpu_key_of(*device);
            inputs.gpu.activations     = asked;
            inputs.options             = o.options;
            inputs.options.activations = asked;
            inputs.ask                 = o.ask;
            inputs.subject             = &subject;
            const auto served = pr::choose_at_weights(facts, inputs, inputs.pins, "UD-IQ4_XS");
            check(served && served->choice.chosen, what + "a choice");
            if (!served || !served->choice.chosen) { continue; }
            const pr::StartAxes axes = pr::start_axes(*served, inputs.pins);
            check(resolved.empty() && axes.activations.has_value(), what + "it takes a mode");
            if (!axes.activations) { continue; }
            (void)pr::plan_at_choice(facts, inputs, *served, inputs.pins,
                                     pr::plan_model(facts, inputs));
            const bool moved = *axes.activations != asked;
            check(resolved == (moved ? std::vector<Mode>{*axes.activations} : std::vector<Mode>{}),
                  what + "the plan resolves the drafter in the mode the choice took");
            others += moved ? 1 : 0;
        }
    }
    check(others > 0, "a choice took another mode than was asked");
}

// One plan asks for the same few subjects a hundred times, and a resolution takes 56 ms: each key's
// is made once, the one changed back included (DECISIONS 506).
void test_subjects_once() {
    using ninferno::spec::GpuKey;
    std::vector<GpuKey> made;
    pr::SpeculationSubject subject;
    subject.at_key = pr::at_key_once(GpuKey{.streams = 4}, [&](const GpuKey& key) {
        made.push_back(key);
        pr::SpeculationSubject out;
        out.components = {std::to_string(key.streams)};
        return out;
    });
    ninferno::spec::ModeSet plain;
    plain.add(ninferno::spec::Mode::None);
    for (int i = 0; i < 3; ++i) {
        check(pr::subject_of_heads(subject, plain).components.contains("4"), "the key is kept");
        (void)pr::subject_at(subject, ninferno::ActivationMode::Exact);
        const pr::SpeculationSubject copy = subject;
        (void)pr::subject_of_heads(copy, plain);
    }
    check(made.size() == 2 && made[0].whole_heads == plain &&
              made[1].activations == ninferno::ActivationMode::Exact,
          "a subject a key: " + std::to_string(made.size()));
}

// The ceiling a launch of several requests takes under an automatic context (DECISIONS 187), over
// the free memory of a card. It keeps the 32,768 tokens each request is promised; below that there
// is one only where the pool holds less for all of them at once than the plan under it, or leaves
// no room for the drafter. So up to the promise more free memory never makes the longest request
// of a plain start shorter.
void test_launch_ceiling() {
    struct Model {
        const char* name;
        rt::PlanModelFacts facts;
        const char* kv;
        bool drafts;
        // Ada, or Ampere, which has no reference card: a choice there weighs no plain decode.
        int minor;
        int first, last, stride; // tenths of a GiB beside the weights
    };

    int pooled = 0, promised = 0, drafted = 0, beside = 0;
    for (const Model& m :
         {Model{"gpt-oss", gptoss20b(12 * kGiB), "fp8", false, 89, 10, 110, 4},
          Model{"27B", qwen27b(12 * kGiB), "int8", false, 89, 10, 110, 4},
          Model{"27B behind its drafter", qwen27b(12 * kGiB), "int8", true, 89, 10, 110, 20},
          Model{"27B behind its drafter on Ampere", qwen27b(12 * kGiB), "int8", true, 86, 50, 74,
                4}}) {
        pr::PlanSourceFacts shape;
        shape.model                   = m.facts;
        shape.shape.hidden_size       = 5120;
        shape.shape.num_hidden_layers = 64;
        shape.shape.vocab_size        = 248320;
        shape.shape.builtin_mtp       = m.drafts;
        shape.shape.active_params     = 27e9;
        const std::vector<pr::QuantListing> listing{
            {.quant = "UD-IQ4_XS", .format = "gguf", .bytes = m.facts.weight_bytes, .bits = 4}};
        for (const std::uint32_t streams : {2U, 4U, 8U}) {
            if (m.drafts && streams != 4) { continue; } // a plan with drafters is a second's work
            std::uint32_t longest = 0;
            for (int step = m.first; step <= m.last; step += m.stride) {
                pr::DryRunInputs inputs;
                inputs.device            = card(24, m.minor);
                inputs.device.free_bytes = static_cast<std::uint64_t>((12 + step * 0.1) * kGiB);
                inputs.gpu               = pr::gpu_key_of(inputs.device);
                inputs.gpu.streams       = streams;
                const pr::LaunchPlanOptions o =
                    pr::launch_options({.max_concurrency = streams,
                                        .kv_dtype        = m.kv,
                                        .spec            = m.drafts ? "auto" : "none"});
                inputs.options = o.options;
                inputs.ask     = o.ask;
                inputs.pins.kv = true;
                std::optional<pr::SpeculationSubject> subject;
                if (m.drafts) {
                    subject = pr::planned_subject(
                        pr::PlannedTarget{.repo   = "unsloth/Qwen3.8-27B-GGUF",
                                          .facts  = shape,
                                          .gguf   = true,
                                          .quant  = "UD-IQ4_XS",
                                          .commit = "4ca720788d1e01f1bff70c033e0d0028fd02e502"},
                        inputs.gpu);
                    inputs.subject = &*subject;
                }
                const pr::QuantPlan plan = pr::plan_quants(shape, listing, inputs);
                const pr::QuantRow& row  = plan.rows.front();
                const auto* chosen       = row.planned.plan.chosen();
                if (chosen == nullptr || chosen->rung.survival) { continue; }
                const std::string at = std::string(m.name) + " for " + std::to_string(streams) +
                                       ", " + std::to_string(step) + " tenths of a GiB";
                const bool own    = row.fit.state == rt::QuantFitState::Own;
                const auto drafts = [](const pr::PlannedSpeculation& p) {
                    return p.speculation.engine.backend != ninferno::SpeculativeBackend::None;
                };
                if (own && row.launch_context != 0 && row.launch_context < 32768) {
                    const pr::PlannedSpeculation pool = pr::plan_model(shape, inputs);
                    const auto* shared                = pool.plan.chosen();
                    check(shared == nullptr || shared->rung.survival ||
                              shared->rung.kv_pages < chosen->rung.kv_pages ||
                              (drafts(row.planned) && !drafts(pool)),
                          at + ": a ceiling that only refuses a longer request");
                }
                check(row.launch_context == 0 || own_fit(row.planned.plan),
                      at + ": a ceiling promises each what the pool holds for all (" + plan.rule +
                          ")");
                if (own && row.fit.own_context >= 32768) {
                    ++promised;
                    // Beside the drafter a start may keep less for each than plain decode would.
                    const bool less = row.drafter_context != 0;
                    beside += less ? 1 : 0;
                    check(less ? row.drafter_context < row.fit.own_context &&
                                     chosen->rung.kv_pages >=
                                         std::uint64_t{streams} *
                                             rt::plan_context_pages(row.drafter_context)
                               : row.launch_context >= 32768 || own_fit(row.planned.plan),
                          at + ": each keeps what it is told (" + plan.rule + ")");
                    continue;
                }
                if (!m.drafts) {
                    check(chosen->rung.max_context >= longest, at + ": a shorter longest request");
                    longest = chosen->rung.max_context;
                }
                if (!own || own_fit(row.planned.plan) || row.launch_context != 0) { continue; }
                ++(m.drafts ? drafted : pooled);
                check(m.drafts ||
                          chosen->rung.kv_pages >=
                              std::uint64_t{streams} * rt::plan_context_pages(row.fit.own_context),
                      at + ": without a ceiling the pool holds as much for all");
                check(chosen->rung.max_context > row.fit.own_context,
                      at + ": without a ceiling one may be longer");
                check(plan.rule.find("for each stream at once") != std::string::npos &&
                          plan.rule_params.value("longest_context", 0U) == chosen->rung.max_context,
                      at + ": the rule's line says both (" + plan.rule + ")");
                const nlohmann::json doc =
                    pr::dry_plan_document(shape, "test/repo", "hub", inputs, row.planned, &plan);
                check(doc["pick"]["context"] == chosen->rung.max_context &&
                          doc["pick"]["target_context"].get<std::uint32_t>() <= row.fit.own_context,
                      at + ": the pick's context is what the launch gets");
            }
        }
    }
    check(pooled > 0 && promised > 0 && drafted > 0,
          "starts without a ceiling, plain and behind a drafter, and starts at the promise");
    std::cout << "ceilings: " << pooled << " pools without one, " << drafted
              << " behind a drafter, " << promised << " promised, " << beside
              << " of them less beside the drafter\n";
}

// Its rule by itself: four requests that hold 16,384 tokens each of their own.
void test_launch_takes_ceiling() {
    const rt::QuantAsk ask{.concurrency = 4, .native = 262144};
    const auto plan = [](std::uint32_t kv_tokens, bool drafts, bool survival = false) {
        pr::PlannedSpeculation out;
        out.plan.fits   = true;
        out.plan.probed = rt::DryRunRung{
            .rung = {.max_context = kv_tokens, .kv_pages = kv_tokens / 64, .survival = survival}};
        out.speculation.engine.backend =
            drafts ? ninferno::SpeculativeBackend::Mtp : ninferno::SpeculativeBackend::None;
        return out;
    };
    const auto takes = [&](const pr::PlannedSpeculation& pool, const pr::PlannedSpeculation& capped,
                           std::uint32_t context = 16384) {
        return pr::launch_takes_ceiling(pool, capped, context, ask);
    };
    check(!takes(plan(65536, false), plan(65536, false)), "a pool that holds as much has none");
    check(!takes(plan(65536, true), plan(65536, true)), "nor one beside a drafter");
    check(takes(plan(131072, true), plan(131072, true), 32768), "the promise keeps its ceiling");
    check(takes(plan(65472, false), plan(65536, false)), "a pool that holds less keeps it");
    check(!takes(plan(40960, true), plan(40960, true)),
          "less than the plan under it, not than all");
    check(takes(plan(65536, false), plan(65536, true)), "a pool without the drafter keeps it");
    check(!takes(plan(65536, true), plan(65536, false)), "one that has it alone does not");
    check(takes(plan(65536, false, true), plan(65536, false)),
          "a pool on a survival rung keeps it");
    check(takes({}, plan(65536, false)), "as does one that does not fit");
}

// The rule's line names a larger quantization where it was passed over for a longer pool, not one
// that holds the step too and decodes plainly.
void test_rule_line_names_longer_pools() {
    const auto line = [](std::uint32_t larger_context) {
        pr::QuantPlan plan;
        for (const std::uint32_t context : {larger_context, 40960U}) {
            pr::QuantRow row;
            row.listing.quant             = plan.rows.empty() ? "Q6_K" : "Q5_K_M";
            row.candidate.label           = row.listing.quant;
            row.candidate.bits_per_weight = plan.rows.empty() ? 6.6 : 5.8;
            row.fit = {.state = rt::QuantFitState::Shared, .context = context};
            plan.rows.push_back(row);
        }
        plan.ask = {.concurrency = 8, .native = 262144};
        plan.pick =
            rt::QuantPick{.index = 1, .tier = rt::QuantPickTier::Shared, .target_context = 32768};
        plan.plain_largest_index = 0;
        pr::DryRunInputs inputs;
        inputs.device                 = card(24, 89);
        const pr::LaunchPlanOptions o = pr::launch_options({.max_concurrency = 8});
        inputs.options                = o.options;
        inputs.ask                    = o.ask;
        const std::string text        = pr::quant_rule_line(plan, inputs);
        return std::pair{text, plan.rule_params.value("larger", std::string())};
    };
    const auto [shorter, named] = line(10240);
    check(named == "Q6_K" && shorter.find("the larger Q6_K would hold 10,240") != std::string::npos,
          "a pool too short is named: " + shorter);
    const auto [as_long, none] = line(36864);
    check(none.empty() && as_long.find("the larger") == std::string::npos,
          "one that holds the step too is not: " + as_long);
}

// DECISIONS 197. The choice plans an idle card by an estimate and the start on the memory it
// measured: here an RTX 5070 Ti that has 15.44 GiB where the plan sees 15.06. Where the choice
// narrowed the chunk for the drafter, the start has the context and the pool it had at the narrowed
// chunk, whatever the memory: a pinned pool the usual chunk on what was measured, an automatic one
// the longer context. An automatic start is tried with heavier and heavier weights, to the lightest
// for which the choice narrows it.
void test_start_widens_a_narrowed_chunk() {
    struct Start {
        std::uint64_t weights;
        std::uint32_t lanes, pool; // 0: automatic
    };

    constexpr std::uint64_t kIq4 = 14252845984ULL, kStep = 125000000ULL, kMost = 15875000000ULL;
    const std::uint64_t measured = 16575889408ULL;
    std::string error;
    const auto device = pr::plan_device_of_board("RTX 5070 Ti", &error);
    check(device.has_value(), "RTX 5070 Ti: " + error);
    if (!device) { return; }
    std::vector<Start> starts = {{kIq4, 1, 43008}, {kIq4, 1, 44544}, {kIq4, 1, 46080}};
    for (const std::uint32_t lanes : {4U, 2U, 1U}) { starts.push_back({13000000000ULL, lanes, 0}); }
    for (std::size_t i = 0; i < starts.size(); ++i) {
        const Start s          = starts[i];
        const std::string what = std::to_string(s.weights / 1000000) + " MB of weights, " +
                                 std::to_string(s.lanes) + " lanes, a pool of " +
                                 std::to_string(s.pool) + ": ";
        pr::PlanSourceFacts facts;
        facts.model                   = qwen27b(s.weights);
        facts.shape.hidden_size       = 5120;
        facts.shape.num_hidden_layers = 64;
        facts.shape.vocab_size        = 248320;
        facts.shape.builtin_mtp       = true;
        facts.shape.active_params     = 27e9;
        pr::DryRunInputs inputs;
        inputs.device                        = *device;
        inputs.device.total_bytes = 16707092480ULL - 335 * kMiB; // the card's, less what it hides
        inputs.gpu                           = pr::gpu_key_of(*device);
        inputs.gpu.streams                   = s.lanes;
        const pr::SpeculationSubject subject = pr::planned_subject(
            pr::PlannedTarget{.repo   = "unsloth/Qwen3.8-27B-GGUF",
                              .facts  = facts,
                              .gguf   = true,
                              .quant  = "UD-IQ4_XS",
                              .commit = "4ca720788d1e01f1bff70c033e0d0028fd02e502"},
            inputs.gpu);
        inputs.subject                = &subject;
        const pr::LaunchPlanOptions o = pr::launch_options({.max_concurrency = s.lanes});
        inputs.options                = o.options;
        inputs.ask                    = o.ask;
        if (s.pool != 0) {
            inputs.options.kv_capacity = ninferno::KvCapacityPolicy::explicit_capacity(s.pool);
        }
        const auto served = pr::choose_at_weights(facts, inputs, inputs.pins, "UD-IQ4_XS");
        check(served && served->choice.chosen, what + "a choice");
        if (!served || !served->choice.chosen) { continue; }
        const auto& c = served->choice.scored[*served->choice.chosen].candidate;
        if (s.pool == 0 && c.chunk == 1024 && s.weights + kStep <= kMost) {
            starts.push_back({s.weights + kStep, s.lanes, 0});
            continue;
        }
        check(c.drafter != 0 && c.chunk < 1024, what + "the choice narrows the chunk");
        // The same start with the chunk named, as the choice left it: the explicit one stays.
        pr::DryRunInputs named                = inputs;
        named.options.prefill_chunk           = c.chunk;
        named.options.prefill_chunk_automatic = false;
        named.pins.chunk                      = true;
        std::uint32_t last                    = 0;
        for (std::uint64_t free = rt::plan_idle_free_bytes(inputs.device);;
             free               = std::min<std::uint64_t>(free + (32ULL << 20), measured)) {
            const auto at           = pr::plan_now(facts, inputs, &*served, inputs.pins, free);
            const auto before       = pr::plan_now(facts, named, &*served, named.pins, free);
            const rt::DryRunRung* a = at.plan.chosen();
            const rt::DryRunRung* b = before.plan.chosen();
            check(a != nullptr && b != nullptr, what + "both start");
            if (a == nullptr || b == nullptr) { break; }
            check(a->rung.max_context == b->rung.max_context &&
                      a->rung.kv_pages == b->rung.kv_pages && !a->rung.survival &&
                      at.plan.kv_cache == before.plan.kv_cache &&
                      at.speculation.engine.backend == before.speculation.engine.backend,
                  what + "the context, the pool, the codec and the drafter stay");
            check(a->rung.prefill_chunk >= c.chunk && b->rung.prefill_chunk == c.chunk,
                  what + "a chunk no narrower than the choice's, a named one as it is");
            last = a->rung.prefill_chunk;
            if (free == measured) { break; }
        }
        std::cout << what << "chunk " << c.chunk << " by the choice, " << last << " at the start\n";
        check(last == (s.pool != 0 ? 1024 : c.chunk), what + "the chunk on the memory measured");
    }
}

// What a user keeps free (--kv-auto-headroom-mib) is kept free of every row of the table: a file
// whose start has no room beside it is no pick (#2343: UD-IQ2_M of Qwen3.6-35B-A3B on an RTX 4070
// Ti with 1,280 MiB kept free, "32,768 tokens for each" and refused at the start).
void test_rows_count_kept_memory() {
    pr::PlanSourceFacts facts;
    facts.model                      = qwen27b(15 * kGiB);
    const rt::PlanDeviceFacts device = card(24, 89);
    std::vector<pr::QuantListing> listing;
    for (int i = 0; i < 24; ++i) {
        listing.push_back({.quant  = "F" + std::to_string(i),
                           .format = "gguf",
                           .bytes  = static_cast<std::uint64_t>((11.5 + 0.5 * i) * kGiB),
                           .bits   = 5});
    }
    std::uint64_t first_pick = 0, last_pick = 0;
    for (const std::uint64_t kept : {0ULL, 1ULL, 2ULL, 3ULL}) {
        pr::DryRunInputs inputs;
        inputs.device                 = device;
        inputs.gpu                    = pr::gpu_key_of(device);
        const pr::LaunchPlanOptions o = pr::launch_options({.max_concurrency = 2, .spec = "none"});
        inputs.options                = o.options;
        inputs.ask                    = o.ask;
        if (kept != 0) {
            inputs.options.kv_capacity = ninferno::KvCapacityPolicy::automatic(kept * kGiB);
        }
        const pr::QuantPlan plan = pr::plan_quants(facts, listing, inputs);
        const std::string at     = " with " + std::to_string(kept) + " GiB kept free";
        for (const pr::QuantRow& row : plan.rows) {
            check(row.fit.state != rt::QuantFitState::Own || row.planned.plan.fits,
                  row.listing.quant + at + ": a context for each and no start");
        }
        check(plan.pick.has_value(), "a pick" + at);
        if (!plan.pick) { continue; }
        const pr::QuantRow& pick = plan.rows[plan.pick->index];
        check(pick.planned.plan.fits, "the pick starts" + at);
        // A rougher KV format can make up for one step.
        check(last_pick == 0 || pick.weight_bytes <= last_pick, "no larger file" + at);
        last_pick = pick.weight_bytes;
        if (kept == 0) { first_pick = last_pick; }
    }
    check(last_pick < first_pick, "a smaller file with 3 GiB kept free than with none");
}

// Under --max-context-cap the floor is the cap: a drafter that cuts the context below it gives way
// where plain decode holds it, as below 8,192 tokens elsewhere (decision 353).
void test_capped_context_before_drafter() {
    pr::PlanSourceFacts facts;
    facts.model                   = qwen27b(15 * kGiB);
    facts.shape.hidden_size       = 5120;
    facts.shape.num_hidden_layers = 64;
    facts.shape.vocab_size        = 248320;
    facts.shape.builtin_mtp       = true;
    facts.shape.active_params     = 27e9;
    int drafted = 0, gave_way = 0;
    for (int step = 0; step < 120; ++step) {
        pr::DryRunInputs inputs;
        inputs.device            = card(24, 89);
        inputs.device.free_bytes = 15 * kGiB + static_cast<std::uint64_t>(step) * 32 * (1U << 20);
        inputs.gpu               = pr::gpu_key_of(inputs.device);
        inputs.gpu.streams       = 2;
        const pr::SpeculationSubject subject = pr::planned_subject(
            pr::PlannedTarget{.repo = "unsloth/Qwen3.8-27B-GGUF", .facts = facts, .gguf = true},
            inputs.gpu);
        const auto plan = [&](const std::string& spec) {
            pr::DryRunInputs at = inputs;
            const pr::LaunchPlanOptions o =
                pr::launch_options({.max_concurrency = 2, .spec = spec});
            at.options = o.options;
            at.ask     = o.ask;
            at.subject = &subject;
            return pr::plan_model(facts, pr::under_context_cap(at, 4096));
        };
        const pr::PlannedSpeculation bare = plan("none"), served = plan("auto");
        const auto* without = bare.plan.chosen();
        const auto* with    = served.plan.chosen();
        if (without == nullptr || without->rung.survival) { continue; }
        check(with != nullptr && !with->rung.survival,
              "a drafter cut a capped context, step " + std::to_string(step));
        const bool drafts = served.speculation.engine.backend != ninferno::SpeculativeBackend::None;
        ++(drafts ? drafted : gave_way);
    }
    std::cout << "capped at 4,096: " << drafted << " draft, " << gave_way << " gave way\n";
    check(drafted > 0 && gave_way > 0, "both sides of the edge");
}

// The subject under a placeholder bound, plain from one request on, and without the gains its
// profile publishes: with them the bounds are priced (DECISIONS 523).
pr::SpeculationSubject by_placeholder(pr::SpeculationSubject subject) {
    ninferno::spec::Profile& profile = subject.resolved->profile;
    profile.load                     = {{.lanes = 1, .depth = 0}};
    profile.load_basis               = "none";
    for (ninferno::spec::Choice* choice :
         {&profile.overall, &profile.thinking, &profile.non_thinking}) {
        choice->tok_s = choice->plain_tok_s = 0;
    }
    return subject;
}

// Speculation by default in the quantization pick (#1437): under --spec auto, where the rule's
// largest decodes plainly at the asked streams while a quantization of its tier drafts there, the
// pick is the largest that drafts, and the rule says so; where none drafts, the largest stands.
void test_auto_quant_keeps_speculation() {
    pr::PlanSourceFacts facts;
    facts.model                       = qwen27b(15 * kGiB);
    facts.shape.hidden_size           = 5120;
    facts.shape.num_hidden_layers     = 64;
    facts.shape.vocab_size            = 248320;
    facts.shape.builtin_mtp           = true;
    facts.shape.active_params         = 27e9;
    const rt::PlanDeviceFacts device  = card(24, 89);
    const ninferno::spec::GpuKey gpu  = pr::gpu_key_of(device);
    // The subject from the "*" profile alone (a GPU nobody measured): its speculation unmeasured,
    // so a placeholder bound leaves it unknown. The card's own chain now reaches a class profile
    // measured with MTP alone standing in (#1512), which the configuration choice weighs.
    ninferno::spec::GpuKey unmeasured = gpu;
    unmeasured.chain                  = {"*"};
    unmeasured.own_keys               = 0;
    const pr::SpeculationSubject subj = pr::planned_subject(
        pr::PlannedTarget{.repo = "unsloth/Qwen3.8-27B-GGUF", .facts = facts, .gguf = true},
        unmeasured);
    std::vector<pr::QuantListing> listing;
    for (const auto& [label, gib, bits] :
         std::vector<std::tuple<std::string, double, int>>{{"IQ3_XXS", 10.5, 3},
                                                           {"Q4_K_M", 15.4, 4},
                                                           {"Q5_K_M", 18.0, 5},
                                                           {"Q6_K", 21.0, 6},
                                                           {"Q8_0", 27.0, 8}}) {
        listing.push_back({.quant  = label,
                           .format = "gguf",
                           .bytes  = static_cast<std::uint64_t>(gib * kGiB),
                           .bits   = bits});
    }
    const auto drafts = [](const pr::QuantRow& row) {
        return row.planned.speculation.engine.backend != ninferno::SpeculativeBackend::None &&
               row.planned.speculation.depth_at_concurrency > 0;
    };
    const auto plan_at =
        [&](std::uint32_t streams, const std::string& spec,
            std::function<const pr::SpeculationSubject*(const pr::QuantListing&)> subject_of) {
            pr::DryRunInputs inputs;
            inputs.device = device;
            inputs.gpu    = gpu;
            const pr::LaunchPlanOptions o =
                pr::launch_options({.max_concurrency = streams, .spec = spec});
            inputs.options    = o.options;
            inputs.ask        = o.ask;
            inputs.subject_of = std::move(subject_of);
            return pr::plan_quants(facts, listing, inputs);
        };
    bool moved_once   = false;
    bool capped_once  = false;
    bool unknown_once = false;
    bool known_once   = false;
    for (const std::uint32_t streams : {1U, 4U}) {
        const std::string at = " at C" + std::to_string(streams);
        // Every quantization drafts: the rule's largest, unchanged.
        const pr::QuantPlan all =
            plan_at(streams, "auto", [&](const pr::QuantListing&) { return &subj; });
        check(all.pick.has_value(), "a pick" + at);
        if (!all.pick) { continue; }
        const pr::QuantRow& largest = all.rows[all.pick->index];
        if (!drafts(largest)) { continue; }
        check(!all.plain_largest_index, "the largest drafts: no move" + at);
        // The largest and everything above it decode plainly (no subject: no head); the ones
        // below keep theirs. The pick moves to the largest that drafts, of the same tier.
        const auto below = [&](const pr::QuantListing& l) -> const pr::SpeculationSubject* {
            for (const pr::QuantRow& r : all.rows) {
                if (r.listing.quant == l.quant) {
                    return rt::quant_ranks_above(largest.candidate, r.candidate) ? &subj : nullptr;
                }
            }
            return nullptr;
        };
        pr::QuantPlan moved = plan_at(streams, "auto", below);
        check(moved.pick.has_value(), "a pick after the move" + at);
        if (!moved.pick) { continue; }
        const pr::QuantRow& plain = moved.rows[all.pick->index];
        check(!drafts(plain), "the largest decodes plainly without a subject" + at);
        if (!moved.plain_largest_index) { continue; }
        moved_once                 = true;
        const pr::QuantRow& chosen = moved.rows[moved.pick->index];
        check(*moved.plain_largest_index == all.pick->index, "the plain largest is named" + at);
        check(drafts(chosen), "the moved pick drafts" + at);
        check(moved.pick->tier <= all.pick->tier, "no tier given up for a drafter" + at);
        check(rt::quant_ranks_above(largest.candidate, chosen.candidate), "a smaller one" + at);
        check(largest.candidate.bits_per_weight - chosen.candidate.bits_per_weight <=
                  rt::kPlanDraftingBitsDrop,
              "at most a bit per weight given up for a drafter" + at);
        pr::DryRunInputs inputs;
        inputs.device                 = device;
        const pr::LaunchPlanOptions o = pr::launch_options({.max_concurrency = streams});
        inputs.options                = o.options;
        inputs.ask                    = o.ask;
        const std::string line        = pr::quant_rule_line(moved, inputs);
        check(moved.rule_code == "largest_drafting" &&
                  moved.rule_params["plain_largest"] == plain.listing.quant &&
                  moved.rule_params["quant"] == chosen.listing.quant,
              "the rule as data" + at + ": " + moved.rule_code);
        check(line.find("would decode plainly") != std::string::npos, "the rule line: " + line);
        // A start with cached files (product::cached_quant_to_keep): with the plain largest and
        // the drafting pick both cached it keeps the pick; with only the plain largest cached it
        // keeps that one (no silent download); without a move the largest cached one.
        {
            const std::string pick_q  = chosen.listing.quant;
            const std::string plain_q = plain.listing.quant;
            const pr::QuantRow* both  = pr::cached_quant_to_keep(
                moved, [&](const std::string& q) { return q == pick_q || q == plain_q; });
            check(both && both->listing.quant == pick_q,
                  "cached: the drafting pick before the plain largest" + at);
            const pr::QuantRow* only =
                pr::cached_quant_to_keep(moved, [&](const std::string& q) { return q == plain_q; });
            check(only && only->listing.quant == plain_q, "cached: the plain largest alone" + at);
            const pr::QuantRow* unmoved = pr::cached_quant_to_keep(
                all, [&](const std::string& q) { return q == pick_q || q == plain_q; });
            check(unmoved && unmoved->listing.quant == plain_q,
                  "cached without a move: the largest cached" + at);
        }
        // The rows above the pick plain only by a placeholder bound (load basis none, plain from
        // one stream): their speculation is unknown, not off, and the pick stays the largest
        // (#1437).
        if (subj.resolved) {
            const pr::SpeculationSubject placeholder = by_placeholder(subj);
            const auto unknown_above =
                [&](const pr::QuantListing& l) -> const pr::SpeculationSubject* {
                const pr::SpeculationSubject* own = below(l);
                return own != nullptr ? own : &placeholder;
            };
            const pr::QuantPlan held = plan_at(streams, "auto", unknown_above);
            if (held.pick) {
                check(pr::quant_row_plain_unknown(held.rows[all.pick->index]),
                      "a placeholder 1:0 row is plain-unknown" + at);
                check(!held.plain_largest_index && held.rule_code != "largest_drafting",
                      "an unknown largest is not passed over" + at);
                unknown_once = true;
            }
            // The same table measured: the rows above are off at this load, and the pick moves.
            pr::SpeculationSubject off       = placeholder;
            off.resolved->profile.load_basis = "measured";
            const auto off_above = [&](const pr::QuantListing& l) -> const pr::SpeculationSubject* {
                const pr::SpeculationSubject* own = below(l);
                return own != nullptr ? own : &off;
            };
            const pr::QuantPlan known = plan_at(streams, "auto", off_above);
            if (known.pick && !pr::quant_row_plain_unknown(known.rows[all.pick->index])) {
                check(known.plain_largest_index.has_value(),
                      "a measured 1:0 largest is passed over" + at);
                known_once = true;
            }
            // Speculation off at this load for every quantization: no forced drop.
            const pr::QuantPlan everyone =
                plan_at(streams, "auto", [&](const pr::QuantListing&) { return &off; });
            if (everyone.pick) {
                check(!everyone.plain_largest_index && everyone.rule_code != "largest_drafting",
                      "off at this load everywhere: the largest stands" + at);
            }
        }
        // Only quantizations more than kPlanDraftingBitsDrop bits per weight below the largest
        // draft: the largest plain one stands (DECISIONS 113), the rule says it fits.
        const auto far = [&](const pr::QuantListing& l) -> const pr::SpeculationSubject* {
            for (const pr::QuantRow& r : all.rows) {
                if (r.listing.quant == l.quant) {
                    return r.candidate.bits_per_weight > 0 &&
                                   largest.candidate.bits_per_weight - r.candidate.bits_per_weight >
                                       rt::kPlanDraftingBitsDrop
                               ? &subj
                               : nullptr;
                }
            }
            return nullptr;
        };
        const pr::QuantPlan capped = plan_at(streams, "auto", far);
        const bool far_drafts      = std::any_of(capped.rows.begin(), capped.rows.end(), drafts);
        if (far_drafts) {
            capped_once = true;
            check(capped.pick && capped.pick->index == all.pick->index &&
                      !capped.plain_largest_index && capped.rule_code != "largest_drafting",
                  "more than a bit per weight below: the largest plain one stands" + at);
        }
        // None drafts: the largest plain one stands.
        const pr::QuantPlan none =
            plan_at(streams, "auto", [](const pr::QuantListing&) { return nullptr; });
        check(none.pick && none.pick->index == all.pick->index && !none.plain_largest_index,
              "none drafts: the largest stands" + at);
        // An explicit --spec none: the largest, plainly, as asked.
        const pr::QuantPlan asked = plan_at(streams, "none", below);
        check(asked.pick && asked.pick->index == all.pick->index && !asked.plain_largest_index,
              "an explicit --spec none keeps the largest" + at);
    }
    check(moved_once, "the pick moved at least once");
    check(capped_once, "the bits cap held the largest at least once");
    check(unknown_once, "an unknown largest held at least once");
    check(known_once, "a measured plain largest passed over at least once");
    // The worth's verdict stands (a 24 GB Ada card weighs the 27B's measured rows): where it
    // weighed, the drafting step does not run, whichever row it kept.
    {
        const char* q6 = "91898433cf5ce0a8f45516a4cc3e9343b6e01d052d01f684309098c66a326c59";
        const char* q5 = "dc2a39aef291f91a9116ad214058da0d86eb648743a124bd8c333787c4b9c91c";
        const char* q4 = "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8";
        std::vector<pr::QuantListing> mixed;
        for (const auto& [label, bits, digest] :
             std::vector<std::tuple<std::string, double, std::string>>{
                 {"Q6_K", 6.665, q6}, {"Q5_K_M", 5.878, q5}, {"Q4_K_M", 5.080, q4}}) {
            pr::QuantListing l{.quant  = label,
                               .format = "gguf",
                               .bytes  = static_cast<std::uint64_t>(bits * 27e9 / 8),
                               .bits   = static_cast<int>(bits)};
            l.weights = digest;
            mixed.push_back(l);
        }
        int weighed = 0;
        for (const std::uint32_t context : {0U, 32768U}) {
            pr::DryRunInputs inputs;
            inputs.device = device;
            inputs.gpu    = gpu;
            const pr::LaunchPlanOptions o =
                pr::launch_options({.max_context = context, .max_concurrency = 1});
            inputs.options    = o.options;
            inputs.ask        = o.ask;
            inputs.subject_of = [&](const pr::QuantListing& l) -> const pr::SpeculationSubject* {
                return l.quant == "Q6_K" ? nullptr : &subj;
            };
            const pr::QuantPlan p = pr::plan_quants(facts, mixed, inputs);
            if (!p.worth_weighed) { continue; }
            ++weighed;
            check(!p.plain_largest_index && p.rule_code != "largest_drafting",
                  "the worth weighed: no drafting step at ctx " + std::to_string(context));
        }
        check(weighed > 0, "the worth weighed at least once");
    }
}

// The drafting step (#1437) on finer listings: a row between the plain largest and the drafting
// one that is plain only by an unmeasured bound holds the pick (its speculation is unknown); a
// worth that weighed and kept the largest is not overridden.
void test_auto_quant_unknown_and_worth() {
    pr::PlanSourceFacts facts;
    facts.model                       = qwen27b(15 * kGiB);
    facts.shape.hidden_size           = 5120;
    facts.shape.num_hidden_layers     = 64;
    facts.shape.vocab_size            = 248320;
    facts.shape.builtin_mtp           = true;
    facts.shape.active_params         = 27e9;
    const rt::PlanDeviceFacts device  = card(24, 89);
    ninferno::spec::GpuKey gpu        = pr::gpu_key_of(device);
    // The "*" profile alone: an unmeasured subject (see test_auto_quant_keeps_speculation).
    gpu.chain                         = {"*"};
    gpu.own_keys                      = 0;
    const pr::SpeculationSubject subj = pr::planned_subject(
        pr::PlannedTarget{.repo = "unsloth/Qwen3.8-27B-GGUF", .facts = facts, .gguf = true}, gpu);
    check(subj.resolved.has_value(), "the subject resolves");
    if (!subj.resolved) { return; }
    const pr::SpeculationSubject placeholder = by_placeholder(subj);
    using Row = std::tuple<std::string, double, std::string>; // label, bits per weight, digest
    const auto listing_of = [](const std::vector<Row>& rows, double params = 27e9) {
        std::vector<pr::QuantListing> out;
        for (const auto& [label, bits, digest] : rows) {
            pr::QuantListing l{.quant  = label,
                               .format = "gguf",
                               .bytes  = static_cast<std::uint64_t>(bits * params / 8),
                               .bits   = label[label.find('Q') + 1] - '0'};
            l.weights = digest;
            out.push_back(l);
        }
        return out;
    };
    const auto plan_of = [&](const std::vector<pr::QuantListing>& listing, std::uint32_t context,
                             std::map<std::string, const pr::SpeculationSubject*> subjects,
                             const pr::PlanSourceFacts* at = nullptr) {
        pr::DryRunInputs inputs;
        inputs.device = device;
        inputs.gpu    = gpu;
        const pr::LaunchPlanOptions o =
            pr::launch_options({.max_context = context, .max_concurrency = 1});
        inputs.options    = o.options;
        inputs.ask        = o.ask;
        inputs.subject_of = [subjects](const pr::QuantListing& l) -> const pr::SpeculationSubject* {
            const auto it = subjects.find(l.quant);
            return it == subjects.end() ? nullptr : it->second;
        };
        return pr::plan_quants(at != nullptr ? *at : facts, listing, inputs);
    };
    // Bits above Q8_0's count as Q8_0's in the drop (kPlanDraftingBitsSaturation): a 9B-sized
    // listing (the geometry the 27B's, the weights 9e9). UD-Q8_K_XL at 11.58 bits per weight
    // (16-bit tensors kept) plain, Q8_0 at 8.50 drafting: the pick moves. Q8_0 plain, Q4_K_M
    // at 4.90 drafting: 3.6 bits down, still capped.
    {
        pr::PlanSourceFacts nine   = facts;
        nine.model.params          = 9e9;
        nine.model.weight_elements = 0;
        const auto saturated = listing_of({{"UD-Q8_K_XL", 11.58, ""}, {"Q8_0", 8.50, ""}}, 9e9);
        const pr::QuantPlan moved_q8 = plan_of(saturated, 0, {{"Q8_0", &subj}}, &nine);
        // With the gains of its profile Q8_0 has its error too, and is the largest at that error.
        check(moved_q8.pick && moved_q8.rows[moved_q8.pick->index].listing.quant == "Q8_0",
              "UD-Q8_K_XL 11.58 -> Q8_0 8.50 moves (bits above 8.5 count as 8.5): " +
                  moved_q8.rule_code);
        const auto low              = listing_of({{"Q8_0", 8.50, ""}, {"Q4_K_M", 4.90, ""}}, 9e9);
        const pr::QuantPlan held_q8 = plan_of(low, 0, {{"Q4_K_M", &subj}}, &nine);
        check(held_q8.pick && !held_q8.plain_largest_index &&
                  held_q8.rows[held_q8.pick->index].listing.quant == "Q8_0",
              "Q8_0 -> Q4_K_M stays capped at a bit: " + held_q8.rule_code);
        // From above 8.5 bits the cap still holds on the saturated side: UD-Q8_K_XL 11.58 ->
        // Q6_K 6.56 is 1.94 bits down (8.5 - 6.56), held; the boundary at 7.5 bits: 7.55 drafting
        // moves (0.95 down), 7.45 drafting is held (1.05 down).
        const auto high = listing_of({{"UD-Q8_K_XL", 11.58, ""}, {"Q6_K", 6.56, ""}}, 9e9);
        const pr::QuantPlan held_xl = plan_of(high, 0, {{"Q6_K", &subj}}, &nine);
        check(held_xl.pick && !held_xl.plain_largest_index &&
                  held_xl.rows[held_xl.pick->index].listing.quant == "UD-Q8_K_XL",
              "UD-Q8_K_XL 11.58 -> Q6_K 6.56 stays capped: " + held_xl.rule_code);
        for (const auto& [bits, moves] :
             std::vector<std::pair<double, bool>>{{7.55, true}, {7.45, false}}) {
            const auto edge =
                listing_of({{"UD-Q8_K_XL", 11.58, ""}, {"UD-Q6_K_XL", bits, ""}}, 9e9);
            const pr::QuantPlan p = plan_of(edge, 0, {{"UD-Q6_K_XL", &subj}}, &nine);
            check(p.pick && p.plain_largest_index.has_value() == moves &&
                      p.rows[p.pick->index].listing.quant == (moves ? "UD-Q6_K_XL" : "UD-Q8_K_XL"),
                  "UD-Q8_K_XL 11.58 -> " + std::to_string(bits) +
                      (moves ? " moves: " : " is held: ") + p.rule_code);
        }
    }
    // An unknown row between: Q6_K plain (no subject), Q5_K_L plain only by a placeholder bound,
    // Q5_K_M drafting 0.76 bits below Q6_K. Control: Q5_K_L plain too, and the pick moves.
    const auto fine = listing_of({{"Q6_K", 6.68, ""}, {"Q5_K_L", 6.30, ""}, {"Q5_K_M", 5.92, ""}});
    const pr::QuantPlan control =
        plan_of(fine, 0, {{"Q6_K", nullptr}, {"Q5_K_L", nullptr}, {"Q5_K_M", &subj}});
    check(control.pick && control.plain_largest_index &&
              control.rows[control.pick->index].listing.quant == "Q5_K_M",
          "control: a plain largest passed over for the drafting Q5_K_M: " + control.rule_code);
    const pr::QuantPlan between =
        plan_of(fine, 0, {{"Q6_K", nullptr}, {"Q5_K_L", &placeholder}, {"Q5_K_M", &subj}});
    check(between.pick && pr::quant_row_plain_unknown(between.rows[1]),
          "the placeholder row is plain-unknown");
    check(between.pick && !between.plain_largest_index && between.rule_code != "largest_drafting",
          "an unknown row between holds the pick: " + between.rule_code);
    // The worth weighs Q6_K against Q4_K_M (both measured files, both plain); Q5_K_L drafts within
    // a bit but its files are an estimate, never the worth's pick. Where the worth weighed and kept
    // the largest, the drafting step does not override it.
    const char* q6 = "91898433cf5ce0a8f45516a4cc3e9343b6e01d052d01f684309098c66a326c59";
    const char* q4 = "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8";
    const auto mixed =
        listing_of({{"Q6_K", 6.665, q6}, {"Q5_K_L", 5.70, ""}, {"Q4_K_M", 5.080, q4}});
    int kept = 0;
    for (const std::uint32_t context : {0U, 32768U, 131072U}) {
        const pr::QuantPlan p =
            plan_of(mixed, context, {{"Q6_K", nullptr}, {"Q5_K_L", &subj}, {"Q4_K_M", nullptr}});
        if (!p.pick || !p.worth_weighed || p.by_worth) { continue; }
        const bool drafting_within =
            std::any_of(p.rows.begin(), p.rows.end(), [&](const pr::QuantRow& r) {
                return pr::quant_row_drafts(r) && p.rows[p.pick->index].candidate.bits_per_weight -
                                                          r.candidate.bits_per_weight <=
                                                      rt::kPlanDraftingBitsDrop;
            });
        if (!drafting_within) { continue; }
        ++kept;
        check(!p.plain_largest_index && p.rule_code != "largest_drafting",
              "the worth kept the largest: no drafting step at ctx " + std::to_string(context));
    }
    check(kept > 0, "the worth kept a plain largest beside a drafting row at least once");
}

void test_speculation_order() {
    pr::PlanSourceFacts facts;
    facts.model                          = qwen27b(15 * kGiB);
    facts.shape.hidden_size              = 5120;
    facts.shape.num_hidden_layers        = 64;
    facts.shape.vocab_size               = 248320;
    facts.shape.builtin_mtp              = true;
    facts.shape.active_params            = 27e9;
    const rt::PlanDeviceFacts device     = card(24, 89);
    const ninferno::spec::GpuKey gpu     = pr::gpu_key_of(device);
    const pr::SpeculationSubject subject = pr::planned_subject(
        pr::PlannedTarget{.repo = "unsloth/Qwen3.8-27B-GGUF", .facts = facts, .gguf = true}, gpu);
    check(subject.components.contains("mtp"), "the MTP layers are a component");
    // A checkpoint fine-tune no registry entry names, its model card naming Qwen3.6-27B as its
    // base: the plan matches the base's entry, as the converter's drafter plan will by the README
    // (not the nearest by shape, Qwen3.8-27B: the same engine, geometry and vocabulary). A GGUF
    // without its drafters has no manifest: the start and the plan both take the entry by shape.
    {
        pr::PlanSourceFacts tuned = facts;
        tuned.shape.base_models   = {"Qwen/Qwen3.6-27B"};
        const pr::SpeculationSubject descendant = pr::planned_subject(
            pr::PlannedTarget{.repo = "someone/Qwen3.6-27B-finetune", .facts = tuned, .gguf = false}, gpu);
        check(descendant.resolved && descendant.resolved->source.find("qwen3.6-27b") != std::string::npos,
              "a checkpoint's model-card lineage finds its base's entry: " +
                  (descendant.resolved ? descendant.resolved->source : std::string("none")));
        // A merge naming a parent no entry knows first: a later parent still matches, as the
        // converter checks every README base model in order.
        tuned.shape.base_models = {"someone/unregistered-27B", "Qwen/Qwen3.6-27B"};
        const pr::SpeculationSubject merge = pr::planned_subject(
            pr::PlannedTarget{.repo = "someone/Qwen3.6-27B-merge", .facts = tuned, .gguf = false}, gpu);
        check(merge.resolved && merge.resolved->source.find("qwen3.6-27b") != std::string::npos,
              "a later base model of a merge finds its entry: " +
                  (merge.resolved ? merge.resolved->source : std::string("none")));
    }
    for (const std::uint32_t context : {0U, 32768U, 262144U}) {
        for (const std::uint32_t streams : {1U, 4U, 8U}) {
            const pr::LaunchPlanOptions o =
                pr::launch_options({.max_context = context, .max_concurrency = streams});
            const pr::PlannedSpeculation planned =
                pr::plan_with_speculation(facts, device, o.options, &subject, o.ask);
            const pr::SpeculationReport& r = planned.speculation;
            check(r.ask == "auto", "auto asked");
            check(!r.fallbacks.empty(), "a fallback step");
            const auto served = std::count_if(r.fallbacks.begin(), r.fallbacks.end(),
                                              [](const auto& s) { return s.served; });
            check(served == 1, "exactly one step served at " + std::to_string(context) + " x " +
                                   std::to_string(streams));
            for (const auto& s : r.fallbacks) {
                if (s.served) { check(s.fits == planned.plan.fits, "the served step's plan"); }
            }
            check(r.label == (r.engine.backend == ninferno::SpeculativeBackend::None
                                  ? std::string("plain")
                                  : r.label),
                  "label");
        }
    }
    // The served profile's load basis reaches the plan's (facts, none, measured), where its
    // table is the one in force.
    check(subject.resolved.has_value(), "the subject carries a resolved profile");
    if (subject.resolved) {
        for (const char* basis : {"facts", "none", "measured"}) {
            pr::SpeculationSubject labelled       = subject;
            labelled.resolved->profile.load_basis = basis;
            labelled.resolved->profile.load       = {{.lanes = 2, .depth = 3}};
            const pr::LaunchPlanOptions o         = pr::launch_options({.max_concurrency = 4});
            const pr::PlannedSpeculation planned =
                pr::plan_with_speculation(facts, device, o.options, &labelled, o.ask);
            const pr::SpeculationReport& r = planned.speculation;
            check(std::any_of(r.fallbacks.begin(), r.fallbacks.end(),
                              [](const auto& s) { return s.served && s.step == "profile"; }),
                  "the profile is served");
            check(!r.load.empty(), "the profile's load table is in force");
            check(r.load_basis == basis, std::string("the profile's load basis ") + basis +
                                             " reaches the plan: " + r.load_basis);
            // Which table it is, of the step served last (#1350): an MTP default keeps the
            // profile's own (DECISIONS 109, this release), and the JSON says so beside a facts
            // table only.
            const auto json = pr::to_json(r);
            check(r.load_rule == "per_choice" &&
                      json.at("load_rule") == (std::string(basis) == "facts"
                                                   ? nlohmann::json("per_choice")
                                                   : nlohmann::json(nullptr)) &&
                      json.at("section_gains").empty(),
                  std::string("load_rule per_choice for the ") + basis + " table: " + r.load_rule);
        }
        // A load table measured with the default's drafter is not known for another kind: one
        // request speculates, two or more decode plainly, unpriced (basis none).
        pr::SpeculationSubject other = subject;
        auto& profile                = other.resolved->profile;
        profile.measurements.clear();
        profile.overall = profile.thinking = profile.non_thinking = {};
        profile.overall.config = ninferno::spec::SpecConfig::parse("mtp:3");
        profile.thinking = profile.non_thinking = profile.overall;
        profile.fit_fallback                    = ninferno::spec::Choice{};
        profile.fit_fallback->config            = ninferno::spec::SpecConfig::parse("dflash:7");
        profile.load                            = {{.lanes = 2, .depth = 3}};
        profile.load_basis                      = "measured";
        const pr::SpeculationSubject again =
            pr::subject_of_mode(other, ninferno::spec::Mode::DFlash);
        check(again.resolved && ninferno::spec::load_label(again.resolved->profile.load) == "2:0" &&
                  again.resolved->profile.load_basis == "none",
              "another drafter kind: the flat plain-from-2 table, basis none");
    }
    // An explicit --spec none is plain, one step.
    const pr::LaunchPlanOptions none = pr::launch_options({.spec = "none"});
    const pr::PlannedSpeculation plain =
        pr::plan_with_speculation(facts, device, none.options, &subject, none.ask);
    check(plain.speculation.label == "plain" && plain.speculation.fallbacks.size() == 1,
          "--spec none is plain");

    // Each quantization's own MTP layers (PlannedSubjects::MtpOf): the facts are one file's, and
    // unsloth's smallest quantizations drop the layers its larger ones carry.
    {
        auto one_file              = facts;
        one_file.shape.builtin_mtp = false;
        pr::PlannedSubjects subjects(
            pr::PlannedTarget{.repo = "unsloth/Qwen3.8-27B-GGUF", .facts = one_file, .gguf = true},
            gpu, {}, {}, [](const std::string& quant) -> std::optional<bool> {
                if (quant == "UD-Q4_K_M") { return true; }
                return std::nullopt;
            });
        check(subjects.of("UD-Q4_K_M", "").components.contains("mtp") &&
                  !subjects.of("UD-IQ1_S", "").components.contains("mtp"),
              "a quantization's own MTP layers, else the facts'");
    }

    // The start's order itself (product::fit_fallbacks), one code for the server, the CLI and this
    // plan: shallower drafts with the same drafter (deepest first, then depth 1), then the model's
    // own MTP head; the candidate returned is the one accepted last.
    const pr::SpeculationSubject drafted = pr::planned_subject(
        pr::PlannedTarget{.repo          = "unsloth/Qwen3.8-27B-GGUF",
                          .facts         = facts,
                          .gguf          = true,
                          .with_drafters = true},
        gpu);
    const auto choice = pr::served_speculation(drafted, true, false);
    check(choice && choice->menu.mode != ninferno::spec::Mode::None &&
              choice->menu.mode != ninferno::spec::Mode::Mtp,
          "the 27B's profile drafts with a separate drafter");
    if (choice) {
        std::vector<std::string> steps;
        const auto only_head = [&](const pr::ServedSpeculation& candidate, pr::FallbackStep at) {
            steps.push_back(std::string(pr::fallback_step_name(at)) + " " +
                            candidate.menu.primary.config.label());
            return at == pr::FallbackStep::Head;
        };
        const auto head = pr::fit_fallbacks(drafted, *choice, false, only_head);
        const std::int32_t k = choice->menu.primary.config.k;
        check(head && head->menu.mode == ninferno::spec::Mode::Mtp && !steps.empty() &&
                  steps.back().rfind("head mtp:", 0) == 0,
              "nothing shallower fits: the MTP head, last");
        // A fit fallback, when the profile has one, comes first (and shallower drafts start
        // from it).
        const std::size_t first = !steps.empty() && steps[0].rfind("fit_fallback ", 0) == 0;
        const auto at_depth = [](const std::string& step, std::int32_t depth) {
            const std::string label = step.substr(step.find(' ') + 1);
            return label.substr(label.find(':') + 1, label.find_first_not_of("0123456789",
                                                                     label.find(':') + 1) -
                                                         label.find(':') - 1) ==
                   std::to_string(depth);
        };
        check(first == 1 || k <= 2 ||
                  (steps.size() >= 3 && steps[0].rfind("shallower ", 0) == 0 &&
                   at_depth(steps[0], k - 1) && at_depth(steps[1], 1)),
              "one draft shallower first, then depth 1");
        steps.clear();
        const auto none = pr::fit_fallbacks(
            drafted, *choice, false,
            [&](const pr::ServedSpeculation&, pr::FallbackStep at) {
                steps.push_back(pr::fallback_step_name(at));
                return false;
            });
        check(!none && !steps.empty() && steps.back() == "head", "nothing fits: plain, after the head");
    }
    // The pool rule (product::pool_rule): plain decode asked only inside the rule's range, the head
    // only when plain decode holds more. The 27B's profile prices nothing of the head (a published
    // profile: no measurements, no joint verify, no step prices; the head's built-in mtp:3 under
    // 8:2; this test's registry has no lab pairs), so the rule before #777 decides (#777's
    // unpriced branch): the head where it holds four fifths of plain decode's whole contexts, or
    // of every one served. The pools are whole contexts of one chat each (2048 + 512 tokens).
    {
        int plain_asked = 0, head_asked = 0;
        const std::uint32_t chat = pr::choice::kRequestPrompt + pr::choice::kRequestAnswer;
        const auto rule          = [&](std::uint32_t with_drafter, std::uint32_t streams,
                              std::uint32_t plain, std::optional<std::uint32_t> head) {
            return pr::pool_rule(
                drafted, false, with_drafter, streams,
                [&] {
                    ++plain_asked;
                    return pr::PoolSize{.contexts = plain, .tokens = plain * chat, .context = chat};
                },
                [&](const pr::ServedSpeculation&) -> std::optional<pr::PoolSize> {
                    ++head_asked;
                    if (!head) { return std::nullopt; }
                    return pr::PoolSize{.contexts = *head, .tokens = *head * chat, .context = chat};
                });
        };
        check(rule(4, 4, 8, 8).keep == pr::PoolKeep::Drafter && plain_asked == 0,
              "every context held: the drafter, nothing else planned");
        check(rule(0, 4, 8, 8).keep == pr::PoolKeep::Drafter && plain_asked == 0,
              "no automatic pool: the drafter");
        check(rule(3, 4, 3, 4).keep == pr::PoolKeep::Drafter && plain_asked == 1 && head_asked == 0,
              "plain decode holds no more: the drafter");
        const auto kept = rule(3, 4, 5, 4);
        check(kept.keep == pr::PoolKeep::Head && kept.head && kept.plain == 5 && head_asked == 1 &&
                  !kept.head_price,
              "the head at 4 of plain's 5 (4 streams): kept, unpriced");
        check(rule(3, 4, 5, 3).keep == pr::PoolKeep::Plain, "the head at 3 of 4: plain decode");
        check(rule(3, 8, 5, 4).keep == pr::PoolKeep::Head,
              "the head at 4 of plain's 5 (8 streams): four fifths, kept unpriced");
        check(rule(3, 4, 5, std::nullopt).keep == pr::PoolKeep::Plain,
              "the head does not fit: plain decode");
    }
    // The drafters a start attaches beside the target (product::attached_drafter_memory, the
    // server's plan and ninferno-ui's): a GGUF drafter file by its size in the target's listing;
    // a drafter repository read only with a fetch (none here: offline).
    {
        pr::SpeculationSubject attached;
        ninferno::spec::DrafterDecl assistant;
        assistant.name = "assistant";
        assistant.kind = "gemma4_assistant";
        assistant.gguf = "Assistant";
        ninferno::spec::DrafterDecl dflash;
        dflash.name = "dflash";
        dflash.kind = "dflash";
        dflash.repo = "z-lab/Qwen3.5-9B-DFlash";
        attached.attached_drafters = {assistant, dflash};
        const std::vector<pr::QuantListing> listing{
            {.quant = "Q4_K_M", .format = "gguf", .bytes = 5ULL << 30},
            {.quant = "assistant-Q8_0", .format = "gguf", .bytes = 600ULL << 20, .drafter = true},
            {.quant = "mmproj-F16", .format = "gguf", .bytes = 900ULL << 20, .drafter = true}};
        const auto memory = pr::attached_drafter_memory(attached, listing, "qwen3_5_text", 5120, nullptr);
        check(memory.bytes == 600ULL << 20 && !memory.state,
              "the GGUF drafter file's size; the repository's not read offline");
        // A GGUF drafter of another repository: its state by the file's header, not estimated.
        {
            namespace gg = ninferno::convert::ggml;
            ninferno::convert::testing::GgufWriter w;
            w.kv_str("general.architecture", "dflash");
            for (const auto& [key, value] : std::initializer_list<std::pair<const char*, unsigned>>{
                     {"embedding_length", 8},
                     {"block_count", 2},
                     {"attention.head_count", 2},
                     {"attention.head_count_kv", 1},
                     {"attention.key_length", 4},
                     {"feed_forward_length", 8},
                     {"context_length", 4096},
                     {"attention.sliding_window", 512},
                     {"block_size", 8}}) {
                w.kv_u32(std::string("dflash.") + key, value);
            }
            w.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6F);
            w.kv_arr_bool("dflash.attention.sliding_window_pattern", {true, false});
            w.kv_arr_i32("dflash.target_layers", {1, 3, 5});
            w.kv_u32("tokenizer.ggml.mask_token_id", 3);
            w.kv_arr_str("tokenizer.ggml.tokens", {"a", "b", "c", "d"});
            const auto tensor = [&](const std::string& name, std::uint64_t columns,
                                    std::uint64_t rows) {
                w.tensor(name + ".weight",
                         rows == 1 ? std::vector<std::uint64_t>{columns}
                                   : std::vector<std::uint64_t>{columns, rows},
                         gg::F32, std::vector<std::uint8_t>(columns * rows * 4, 0));
            };
            tensor("fc", 24, 8);
            tensor("enc.output_norm", 8, 1);
            tensor("output_norm", 8, 1);
            for (const std::string layer : {"blk.0.", "blk.1."}) {
                for (const char* norm : {"attn_norm", "ffn_norm"}) { tensor(layer + norm, 8, 1); }
                for (const char* norm : {"attn_q_norm", "attn_k_norm"}) {
                    tensor(layer + norm, 4, 1);
                }
                for (const char* matrix :
                     {"attn_q", "attn_output", "ffn_gate", "ffn_up", "ffn_down"}) {
                    tensor(layer + matrix, 8, 8);
                }
                for (const char* matrix : {"attn_k", "attn_v"}) { tensor(layer + matrix, 8, 4); }
            }
            const auto bytes = w.finish();
            const auto cache =
                std::filesystem::temp_directory_path() / "ninferno_plan_gguf_drafter";
            const auto commit = std::string(40, 'a');
            const auto files  = cache / "models--maker--Drafts-GGUF" / "snapshots" / commit;
            std::filesystem::remove_all(cache);
            std::filesystem::create_directories(files);
            std::ofstream(files / "dflash-Model-Q4_K.gguf", std::ios::binary)
                .write(reinterpret_cast<const char*>(bytes.data()),
                       static_cast<std::streamsize>(bytes.size()));
            pr::SpeculationSubject apart;
            ninferno::spec::DrafterDecl file;
            file.name               = "dflash";
            file.kind               = "dflash";
            file.repo               = "maker/Drafts-GGUF";
            file.revision           = commit;
            file.gguf               = "dflash-Model-Q4_K";
            apart.attached_drafters = {file};
            ninferno::convert::FetchOptions fetch;
            fetch.cache      = cache;
            fetch.cache_only = true;
            const auto state =
                pr::attached_drafter_memory(apart, {}, "dense_decoder", 8, &fetch).state;
            check(state && state->local_layers == 1 && state->full_layers == 1 &&
                      state->window == 512 && state->kv_heads == 1 && state->head_dim == 4 &&
                      state->feature_rows == 24 && !state->dflash2,
                  "a GGUF drafter's state is read from its header");
            std::filesystem::remove_all(cache);
        }
        // Converted here: counted from the file the subject's speculation names (its three
        // tensors), whatever the registry declares.
        const ninferno::test::artifact_fixture::Fixture converted;
        converted.write();
        auto here = attached;
        here.resolved.emplace();
        here.resolved->drafters["assistant"] = converted.entry.string();
        check(pr::attached_drafter_memory(here, listing, "qwen3_5_text", 5120, nullptr).bytes ==
                  528 + 8 + 64,
              "a drafter converted here is counted from its file");
        // Whether a start attaches them (DECISIONS 45): the speculation served drafts with
        // one, by its backend or, each request its own, either thinking flag's.
        pr::SpeculationReport report;
        report.engine.backend = ninferno::SpeculativeBackend::None;
        check(!pr::uses_attached_drafter(attached, report), "plain decode: none attached");
        report.engine.backend = ninferno::SpeculativeBackend::DFlash;
        check(pr::uses_attached_drafter(attached, report), "DFlash with a separate DFlash drafter");
        pr::SpeculationSubject mtp_only;
        mtp_only.attached_drafters = {dflash};
        report.engine.backend      = ninferno::SpeculativeBackend::Mtp;
        check(!pr::uses_attached_drafter(mtp_only, report),
              "the model's own MTP layers: the DFlash drafter not attached");
        report.per_request      = true;
        report.with_thinking    = pr::SpeculationReport::ThinkingVariant{.label = "mtp:5"};
        report.without_thinking = pr::SpeculationReport::ThinkingVariant{.label = "dflash:7"};
        check(pr::uses_attached_drafter(mtp_only, report),
              "each request its own: one flag's DFlash attaches it");
        report.per_request = false;
        check(!pr::uses_attached_drafter(mtp_only, report),
              "one speculation for every request: only the served one counts");
        report.engine.backend = ninferno::SpeculativeBackend::DFlash;
        report.engine.drafter = "local.ninferno";
        check(!pr::uses_attached_drafter(mtp_only, report),
              "a drafter file given (--drafter) drafts in place of the model's own");
        check(pr::backend_of_drafter_kind("gemma4_assistant") == ninferno::SpeculativeBackend::Mtp &&
                  pr::backend_of_drafter_kind("dflash2") == ninferno::SpeculativeBackend::DFlash2 &&
                  pr::backend_of_drafter_kind("eagle") == ninferno::SpeculativeBackend::None,
              "a drafter kind's backend");
        // A Qwen DFlash companion is stored with its projections at Q8 (the recipe's
        // companion_drafter_q8): z-lab/Qwen3.5-9B-DFlash's 2.41 GiB of BF16 take 1.28 GiB; a
        // Gemma drafter stays as published.
        const std::uint64_t published = 2583816465ULL;
        const std::uint64_t stored    = ninferno::convert::companion_drafter_bytes("qwen3_5_text", "dflash", "", published);
        check(stored > 1.27 * (1ULL << 30) && stored < 1.29 * (1ULL << 30),
              "a Qwen DFlash companion at Q8: " + std::to_string(stored));
        check(ninferno::convert::companion_drafter_bytes("gemma4_text", "dflash", "", published) == published,
              "another family's drafter as published");
        // A declared quantization (the 27B's DFlash2 declares q4) replaces every projection, the
        // kernel projections and the selector's too, and leaves its codebooks BF16: as converted,
        // its Q8 and Q4 files are 954,654,720 bytes apart.
        const std::uint64_t dflash2 = 3848744960ULL; // z-lab/Qwen3.8-27B-DFlash2, 3.584 GiB
        check(ninferno::convert::companion_drafter_bytes("qwen3_5_text", "dflash2", "q8", dflash2) ==
                      static_cast<std::uint64_t>(static_cast<double>(dflash2) * 8.5 / 16.0) &&
                  ninferno::convert::companion_drafter_bytes("qwen3_5_text", "dflash2", "", dflash2) >
                      ninferno::convert::companion_drafter_bytes("qwen3_5_text", "dflash2", "q8", dflash2),
              "a declared q8 quantizes the whole drafter; the recipe keeps DFlash2's kernels BF16");
        const auto config = nlohmann::json::parse(
            R"({"vocab_size": 248320, "dflash_config": {"selector_rank": 256}})");
        const std::uint64_t tables = ninferno::convert::dflash2_codebook_bytes(config);
        const auto at              = [&](const char* quant) {
            return ninferno::convert::companion_drafter_bytes("qwen3_5_text", "dflash2", quant,
                                                                           dflash2, tables);
        };
        const std::uint64_t apart = at("q8") - at("q4");
        check(tables == 254279680ULL && apart > 954'000'000 && apart < 955'000'000,
              "the codebooks stay as published: " + std::to_string(apart));
        check(ninferno::convert::dflash2_codebook_bytes(nlohmann::json::object()) == 0,
              "a config without them has none");
    }
}

// ---- 5. Facts the device side declares.

void test_device_facts() {
    rt::PlanDeviceFacts d = card(32, 120, true, true);
    check(rt::plan_idle_free_bytes(d) == d.total_bytes - 512 * kMiB - 1536 * kMiB,
          "idle WDDM desktop card");
    d.drives_display = false;
    check(rt::plan_idle_free_bytes(d) == d.total_bytes - 512 * kMiB, "idle headless WDDM card");

    // A headless Linux card: the least and the usual a start had free with its weights, driver
    // 615.71 (Volta 580.178), against the plan of its idle class, by its own total and by the
    // marketed one: never more than any start had, and a little less than the usual one.
    struct Measured {
        const char* board;
        double vram_gib;
        int cc, sms;
        std::uint64_t total_mib, least_mib, usual_mib;
    };

    for (const Measured& m :
         std::initializer_list<Measured>{{"RTX 2080 Ti", 11, 75, 68, 10835, 10711, 10742},
                                         {"RTX 3060", 12, 86, 28, 11962, 11837, 11889},
                                         {"RTX 4070 Ti", 12, 89, 60, 11956, 11796, 11837},
                                         {"RTX 4060 Ti", 16, 89, 34, 16030, 15933, 15954},
                                         {"RTX 4070 Ti SUPER", 16, 89, 66, 16026, 15892, 15903},
                                         {"RTX 5070 Ti", 16, 120, 70, 15933, 15790, 15800},
                                         {"RTX 3090", 24, 86, 82, 24176, 23992, 24013},
                                         {"RTX 4090", 24, 89, 128, 24163, 23931, 23941},
                                         {"RTX 5090", 32, 120, 170, 32202, 31908, 31928},
                                         {"Quadro GV100", 32, 70, 80, 32491, 32328, 32338}}) {
        rt::PlanDeviceFacts own   = card(m.vram_gib, m.cc, false, false);
        own.sms                   = m.sms;
        const std::uint64_t named = rt::plan_idle_free_bytes(own) / kMiB;
        own.total_bytes           = m.total_mib * kMiB;
        const std::uint64_t idle  = rt::plan_idle_free_bytes(own) / kMiB;
        check(idle <= m.least_mib && idle + 48 <= m.usual_mib && idle + 98 >= m.usual_mib,
              std::string(m.board) + ": the idle card's plan and a start: " + std::to_string(idle) +
                  " and " + std::to_string(m.usual_mib));
        check(named <= m.least_mib && named + 420 >= m.usual_mib,
              std::string(m.board) + " by name: " + std::to_string(named));
    }
    // Where no card was measured the plan takes what it did: another architecture, an unknown SM
    // count, a GPU that shares the host's memory.
    rt::PlanDeviceFacts other = card(80, 90, false, false);
    other.sms                 = 132;
    check(rt::plan_idle_context_bytes(other) == 512 * kMiB, "an architecture none of them has");
    other     = card(16, 120, false, false);
    other.sms = 0;
    check(rt::plan_idle_context_bytes(other) == 512 * kMiB, "an unknown SM count");
    other.sms        = 48;
    other.integrated = true;
    check(rt::plan_idle_context_bytes(other) == 512 * kMiB, "a GPU sharing the host's memory");
    rt::PlanModelFacts m = qwen27b(0);
    check(rt::plan_kv_bytes_per_token(m, KvCacheStorage::Int8Group64) == 64ULL * 528,
          "int8 KV per token (D256: 528 per head)");
    check(rt::plan_kv_bytes_per_token(m, KvCacheStorage::BFloat16) == 64ULL * 1024, "bf16");
    check(rt::plan_kv_bytes_per_token(m, KvCacheStorage::Fp8E4M3Row256) == 64ULL * 516, "fp8");
    check(rt::plan_kv_bytes_per_token(m, KvCacheStorage::Nvfp4Group16) == 64ULL * 288, "nvfp4");
    check(rt::plan_kv_bytes_per_token(m, KvCacheStorage::Fp8KeyNvfp4Value) == 64ULL * 402, "k8v4");
    // An unknown shape is not planned, with a reason.
    rt::PlanModelFacts unknown;
    const rt::DryRunPlan plan = rt::dry_run_plan(unknown, card(24, 89), serve_like(0, 1));
    check(!plan.planned && !plan.reason.empty(), "an unknown shape says why");
}

} // namespace

// A row's plan and estimate are of the storages a start of it runs (product::start_axes over the
// row's choice), whatever activation mode is pinned; a mode the family does not run is refused.
void test_rows_at_choice() {
    const rt::PlanDeviceFacts device = card(16, 89);
    struct Family {
        const char* name;
        rt::PlanModelFacts (*make)(std::uint64_t);
        bool int8;
    };
    for (const Family& family : {Family{"qwen27b", qwen27b, true}, Family{"gemma31b", gemma31b, false}}) {
        pr::PlanSourceFacts shape;
        shape.model = family.make(9 * kGiB);
        const std::vector<pr::QuantListing> listing = {
            {.quant = "Q4_K_M", .format = "gguf", .bytes = 9 * kGiB, .bits = 4}};
        for (const char* act : {"", "exact", "fast", "int8"}) {
            for (const std::uint32_t context : {8192U, 65536U}) {
                const std::string what = std::string(family.name) + " act '" + act + "' ctx " +
                                         std::to_string(context);
                pr::DryRunInputs inputs;
                inputs.device = device;
                inputs.gpu    = pr::gpu_key_of(device);
                const pr::LaunchAsk launch{.max_context = context, .spec = "none", .activations = act};
                const pr::LaunchPlanOptions o = pr::launch_options(launch);
                inputs.options                = o.options;
                inputs.ask                    = o.ask;
                inputs.pins.activations       = launch.activations_pinned();
                const pr::QuantPlan plan      = pr::plan_quants(shape, listing, inputs);
                const pr::QuantRow& row       = plan.rows.front();
                const std::string refusal = pr::activation_refusal(
                    pr::with_weights(shape, row.weight_bytes, row.basis), o.options.activations);
                check(refusal.empty() == !(std::string(act) == "int8" && !family.int8),
                      what + ": the shared check refuses only a mode the family does not run");
                if (std::string(act) == "int8" && !family.int8) {
                    check(!row.candidate.supported && row.unsupported_code == "activations_not_run" &&
                              row.why_unsupported == refusal,
                          what + ": refused");
                    // The row's plan keeps the verdict: planned, not fitting, its code and words
                    // (a named quantization's plan shows this row, never a fit at a mode never run).
                    check(row.planned.plan.planned && !row.planned.plan.fits &&
                              row.planned.plan.refused_code == "activations_not_run" &&
                              row.planned.plan.reason == refusal && !row.estimate,
                          what + ": the row's plan is refused");
                    const nlohmann::json doc = pr::dry_plan_document(
                        shape, "test/repo:Q4_K_M", "hub", inputs, row.planned, &plan);
                    check(doc["plan"]["fits"] == false &&
                              doc["plan"]["reason_code"] == "activations_not_run" &&
                              doc["quants"][0]["unsupported_code"] == "activations_not_run",
                          what + ": the document says fits false with the code");
                    // A plan of the same inputs made elsewhere (a CLI's, a fallback) is refused too.
                    pr::PlannedSpeculation fallback = pr::plan_model(
                        pr::with_weights(shape, row.weight_bytes, row.basis), inputs);
                    pr::refuse_unrun_pins(pr::with_weights(shape, row.weight_bytes, row.basis),
                                                 inputs, fallback);
                    check(!fallback.plan.fits && fallback.plan.refused_code == "activations_not_run",
                          what + ": a fallback plan is refused");
                    continue;
                }
                const auto served = pr::choose_at_weights(
                    pr::with_weights(shape, row.weight_bytes, row.basis),
                    pr::inputs_for(inputs, row.listing), inputs.pins, row.listing.quant);
                check(served && served->choice.chosen && row.planned.plan.planned, what + ": chosen");
                if (!served || !served->choice.chosen || !row.planned.plan.planned) { continue; }
                const pr::StartAxes axes = pr::start_axes(*served, inputs.pins);
                check(!axes.kv || *axes.kv == row.planned.plan.kv_cache,
                      what + ": the row's KV codec is the start's");
                check(!axes.state || *axes.state == row.planned.plan.recurrent,
                      what + ": the row's state is the start's");
                check(row.estimate && std::abs(row.estimate->decode_per_stream - served->decode_at_depth) < 1e-6,
                      what + ": the row's decode is the choice's");
                if (!std::string(act).empty()) {
                    const auto& c = served->choice.scored[*served->choice.chosen].candidate;
                    check(c.activations == o.options.activations, what + ": the pin is kept");
                }
            }
        }
    }
}

// B1 under `exact` reads no continuous fact (docs/maintainer/deterministic-decisions.md, principle
// 2; roadmap #620 step 6, property P8). With --activations exact pinned, the clock, the DRAM
// bandwidth and the L2 of the card's profile key (the facts the configuration choice prices its
// estimates on) moved to twice, half and none leave the choice's KV codec, ring, recurrent state,
// activations, chunk and drafter as they were. The signature also holds what the decision priced:
// the choice's resolution and, for every scored candidate, its decision seconds and worth at full
// precision. Those are priced on the generation's reference card, so they must be bit-identical
// under every move; the winner alone would not show a price that follows the board's clock or
// bandwidth (every candidate's price scales alike and the winner stays inside the tie band).
// Over every plan fixture of this file on five generations, at two contexts and one and four
// streams. Known limits, stated so the counts below are read right: the resolution step
// (resolve_within_resolution) is not exercised by these baselines (test_resolution_step covers it);
// only a card that has a
// reference card (the RTX 4090) has a decision price at all, so only its baselines can move; no L2
// reader is reached by these fixtures today (the matrix-kernel gate that reads it asks about a
// dense K-quant layer format, which the fixtures do not carry), so the L2 moves are a guard for a
// future reader; the dry run's half of the signature (plan_model) does not read the GPU key today
// and is a constant of the test; the key's SM count and the quantization pick (plan_quants reads
// the key through choice_card_of) are not among the moves. (The summation class is a function of
// the activation mode and the route set, not an output of the choice or the dry run: it has no
// field to compare here.)
int b1_fits_without_choice = 0, b1_choices = 0, b1_by_worth = 0, b1_chunk_by_speed = 0;
int b1_drafter_axis = 0, b1_drafter_chosen = 0, b1_drafter_by_worth = 0;
int b1_with_reference = 0, b1_several_candidates = 0;

std::string b1_signature(const pr::PlanSourceFacts& facts, const pr::DryRunInputs& inputs,
                         bool count = false) {
    std::ostringstream out;
    const pr::PlannedSpeculation planned = pr::plan_model(facts, inputs);
    const rt::DryRunPlan& plan           = planned.plan;
    out << "planned " << plan.planned << " fits " << plan.fits << " kv "
        << ninferno::kv_cache_storage_name(plan.kv_cache) << " state "
        << ninferno::recurrent_state_storage_name(plan.recurrent) << " ladder "
        << plan.ladder.size();
    if (const rt::DryRunRung* r = plan.chosen()) {
        out << " rung " << plan.rung << " ctx " << r->rung.max_context << " pages "
            << r->rung.kv_pages << " states " << r->rung.cached_states << " chunk "
            << r->rung.prefill_chunk;
    }
    const auto served = pr::choose_at_weights(facts, inputs, inputs.pins);
    out << " | choice ";
    if (count) {
        // A plan that fits with no choice (no candidate holds every stream's own context) is a
        // baseline of "none"; those cases are counted and reported, not hidden.
        if (plan.fits && !(served && served->choice.chosen)) { ++b1_fits_without_choice; }
        if (served && served->choice.chosen) {
            ++b1_choices;
            b1_by_worth += served->choice.by_worth ? 1 : 0;
            b1_chunk_by_speed += served->choice.chunk_by_speed ? 1 : 0;
            const auto& chosen = served->choice.scored[*served->choice.chosen].candidate;
            b1_drafter_chosen += chosen.drafter != 0 ? 1 : 0;
            b1_drafter_by_worth += served->choice.drafter_by_worth ? 1 : 0;
            b1_with_reference += served->choice.resolution > 0 ? 1 : 0;
            int eligible = 0;
            for (const auto& s : served->choice.scored) { eligible += !s.variant && s.fits; }
            b1_several_candidates += eligible > 1 ? 1 : 0;
        }
        if (inputs.subject != nullptr &&
            !pr::drafter_axis(*inputs.subject, inputs.ask).options.empty()) {
            ++b1_drafter_axis;
        }
    }
    if (served && served->choice.chosen) {
        const auto& c = served->choice.scored[*served->choice.chosen].candidate;
        out << "kv " << ninferno::kv_cache_storage_name(c.kv) << " ring "
            << ninferno::kv_cache_storage_name(c.ring) << " state "
            << ninferno::recurrent_state_storage_name(c.state) << " act "
            << static_cast<int>(c.activations) << " chunk " << c.chunk << " drafter " << c.drafter;
        // Which gate decided each axis: a fact reaching a gate shows here even where the default
        // equals the worth or speed winner.
        out << " by_worth " << served->choice.by_worth << " chunk_by_speed "
            << served->choice.chunk_by_speed << " drafter_by_worth "
            << served->choice.drafter_by_worth;
        // What the decision priced, bit for bit (hex floats): on the reference card, not the board.
        out << std::hexfloat << " resolution " << served->choice.resolution;
        for (const auto& s : served->choice.scored) {
            out << " [" << s.decision_seconds << ' ' << s.worth << ']';
        }
        out << std::defaultfloat;
    } else {
        out << "none";
    }
    return out.str();
}

void test_exact_reads_no_continuous_fact() {
    struct Board {
        const char* name;
        std::uint32_t pci;
        int cc, sms;
        double vram;
    };

    // The experts a family's shape carries: the choice sees an MoE only through the shape (experts,
    // routed expert weights), and its chunk is the fastest of the MoE widths only then.
    struct Family {
        const char* name;
        rt::PlanModelFacts (*make)(std::uint64_t);
        int experts           = 0;
        int experts_per_token = 0;
        double routed_params  = 0;
    };

    int compared = 0;
    for (const Board& board :
         {Board{"RTX 5090", 0x2B85, 120, 170, 32}, Board{"RTX 4090", 0x2684, 89, 128, 24},
          Board{"RTX 3090", 0x2204, 86, 82, 24}, Board{"RTX 2080 Ti", 0x1E07, 75, 68, 11},
          Board{"V100", 0x1DB5, 70, 80, 32}}) {
        rt::PlanDeviceFacts device         = card(board.vram, board.cc);
        device.pci_device_id               = board.pci;
        device.sms                         = board.sms;
        const ninferno::spec::GpuKey stock = pr::gpu_key_of(device);
        check(stock.sm_clock_khz > 0 && stock.dram_gbps > 0 && stock.l2_bytes > 0,
              std::string(board.name) + ": the key carries the continuous facts to move");
        for (const Family& family :
             {Family{"qwen27b", qwen27b}, Family{"moe35b", moe35b, 256, 8, 32e9},
              Family{"gemma31b", gemma31b}, Family{"gptoss20b", gptoss20b, 32, 4, 19e9},
              Family{"nemotron30b", nemotron30b, 128, 6, 28e9}}) {
            pr::PlanSourceFacts facts;
            facts.model                      = family.make(9 * kGiB);
            facts.shape.experts              = family.experts;
            facts.shape.experts_per_token    = family.experts_per_token;
            facts.shape.routed_expert_params = family.routed_params;
            // The Qwen 27B also runs with its drafters on offer (an automatic speculation over a
            // subject that carries them): the drafter is an axis of the choice only then, and a
            // fact that leaked into it would move the drafter column of the signature.
            const bool with_drafters = std::string(family.name) == "qwen27b";
            // The subject is built once, from the stock key, and shared by every move: this test
            // pins that the choice among the drafters OFFERED does not move with the key's
            // continuous facts. It does not claim the speculation profile is independent of the
            // key: this registry carries no measured pairs, so the profile never reads the key
            // here, and with measured pairs it may follow the key's clock and bandwidth (a
            // byte-neutral choice, tier S of deterministic-decisions.md).
            pr::PlanSourceFacts target     = facts;
            target.shape.hidden_size       = 5120;
            target.shape.num_hidden_layers = 64;
            target.shape.vocab_size        = 248320;
            target.shape.builtin_mtp       = true;
            target.shape.active_params     = 27e9;
            const auto subject_for         = [&](const ninferno::spec::GpuKey& gpu) {
                return pr::planned_subject(pr::PlannedTarget{.repo  = "unsloth/Qwen3.8-27B-GGUF",
                                                                     .facts = target,
                                                                     .gguf  = true,
                                                                     .with_drafters = true},
                                                   gpu);
            };
            std::optional<pr::SpeculationSubject> subject;
            if (with_drafters) { subject = subject_for(stock); }
            for (const bool drafted : {false, true}) {
                if (drafted && !with_drafters) { continue; }
                for (const std::uint32_t context : {8192U, 65536U}) {
                    for (const std::uint32_t streams : {1U, 4U}) {
                        pr::LaunchAsk launch{.max_context     = context,
                                             .max_concurrency = streams,
                                             .spec            = "none",
                                             .activations     = "exact"};
                        if (drafted) { launch.spec = "auto"; }
                        const pr::LaunchPlanOptions o = pr::launch_options(launch);
                        pr::DryRunInputs inputs;
                        inputs.device           = device;
                        inputs.gpu              = stock;
                        inputs.options          = o.options;
                        inputs.ask              = o.ask;
                        inputs.pins.activations = launch.activations_pinned();
                        if (drafted) { inputs.subject = &*subject; }
                        const std::string base = b1_signature(facts, inputs, true);

                        struct Move {
                            const char* what;
                            double clock, bandwidth, l2;
                        };

                        // The all-x2 and all-x0.5 moves keep every ratio of the facts, so a price
                        // that reads only ratios would pass them by construction; the single-fact
                        // moves and the unknown ones do not.
                        for (const Move& m :
                             {Move{"all x2", 2, 2, 2}, Move{"all x0.5", .5, .5, .5},
                              Move{"clock x2", 2, 1, 1}, Move{"bandwidth x2", 1, 2, 1},
                              Move{"l2 x2", 1, 1, 2}, Move{"clock x0.5", .5, 1, 1},
                              Move{"bandwidth x0.5", 1, .5, 1}, Move{"l2 x0.5", 1, 1, .5},
                              Move{"clock unknown", 0, 1, 1}, Move{"bandwidth unknown", 1, 0, 1},
                              Move{"l2 unknown", 1, 1, 0}, Move{"all unknown", 0, 0, 0}}) {
                            pr::DryRunInputs moved = inputs;
                            moved.gpu.sm_clock_khz = static_cast<int>(stock.sm_clock_khz * m.clock);
                            moved.gpu.dram_gbps    = stock.dram_gbps * m.bandwidth;
                            moved.gpu.l2_bytes     = stock.l2_bytes * m.l2;
                            ++compared;
                            const std::string got = b1_signature(facts, moved);
                            check(got == base,
                                  std::string("B1 under exact moves with the continuous facts (") +
                                      board.name + " " + family.name + " ctx " +
                                      std::to_string(context) + " x" + std::to_string(streams) +
                                      (drafted ? " drafters on offer" : "") + ", " + m.what +
                                      "): '" + base + "' -> '" + got + "'");
                        }
                    }
                }
            }
        }
    }
    check(b1_choices > 0 && b1_by_worth > 0,
          "B1 under exact: the baselines include choices decided by worth");
    // The two decisions the properties claim are only claimed where a baseline reaches them: a
    // drafter axis with options (spec automatic, a subject that carries drafters) and an MoE's
    // chunk picked by speed on the generation's reference card (an MoE shape on Ada).
    check(b1_drafter_axis > 0, "B1 under exact: some baselines offer the choice a drafter axis");
    check(b1_drafter_by_worth > 0, "B1 under exact: some baselines decide the drafter by worth");
    check(b1_with_reference > 0 && b1_several_candidates > 0,
          "B1 under exact: some baselines price several candidates on a reference card");
    check(b1_chunk_by_speed > 0, "B1 under exact: some baselines pick an MoE's chunk by speed");
    std::cout << "B1 under exact: " << compared << " perturbed plans compared against "
              << b1_choices << " choices (" << b1_by_worth << " by worth, " << b1_chunk_by_speed
              << " chunk by speed, " << b1_drafter_axis << " with a drafter axis, "
              << b1_drafter_by_worth << " of them decided by worth, " << b1_drafter_chosen
              << " drafting, " << b1_with_reference << " priced on a reference card, "
              << b1_several_candidates << " with more than one eligible candidate; "
              << b1_fits_without_choice << " plans fit with no choice)\n";
}

// The resolution step of the choice (resolve_within_resolution, choice.h) on crafted candidates.
// The B1 baselines above never reach it: of their 23 with a resolution none picks a candidate
// inside the band, and the board's seconds and the decision's never disagree about it. Here they
// do. The band is a decision (principle 2): it must be read from the seconds priced on the
// reference card (decision_seconds), never from the board's own (seconds, an estimate to show). A
// step that compared the board's seconds fails the first three checks below. Each other check was
// seen to fail in a scratch build under the mutation it guards: the resolution-0 guard dropped, the
// first or the last winner taken instead of the most accurate, the band edge excluded, the guard
// for an unpriced anchor dropped, an unpriced candidate made eligible.
void test_resolution_step() {
    namespace ch         = pr::choice;
    const auto candidate = [](double kld, double seconds, double decision_seconds) {
        ch::Scored s;
        s.accuracy.kld     = kld;
        s.seconds          = seconds;
        s.decision_seconds = decision_seconds;
        return s;
    };
    constexpr double kBand = 0.05; // the resolution, in worth units (ln of a time ratio)
    // [0] the anchor; [1] more accurate, inside the band by the decision, far outside by the board;
    // [2] more accurate still, outside the band by the decision, inside by the board; [3] both more
    // accurate and faster than the anchor; [4] and [5] inside the band by both, [4] the most
    // accurate of the three in-band candidates [1] [4] [5], and not the first nor the last of them;
    // [5] is the fastest of them by the board's seconds, so the accuracy rule is what decides.
    const std::vector<ch::Scored> scored = {
        candidate(0.10, 1.0, 1.0),
        candidate(0.05, std::exp(0.50), std::exp(0.01)),
        candidate(0.01, std::exp(0.01), std::exp(0.50)),
        candidate(0.04, std::exp(-0.20), std::exp(-0.20)),
        candidate(0.03, std::exp(0.02), std::exp(0.02)),
        candidate(0.06, std::exp(0.015), std::exp(0.015)),
    };
    check(
        ch::resolve_within_resolution(scored, {0, 1}, 0, kBand) == 1,
        "resolution step: a candidate inside the band by the decision's seconds wins although the "
        "board's seconds put it outside");
    check(ch::resolve_within_resolution(scored, {0, 2}, 0, kBand) == 0,
          "resolution step: a candidate outside the band by the decision's seconds loses although "
          "the board's seconds put it inside");
    check(ch::resolve_within_resolution(scored, {0, 1, 2, 4, 5}, 0, kBand) == 4,
          "resolution step: among the candidates inside the band the winner is the one with the "
          "lowest KLD (not the first, not the last), and the outside one never is");
    check(ch::resolve_within_resolution(scored, {0, 1, 2, 3}, 0, 0.0) == 0,
          "resolution step: a resolution of 0 returns the anchor although a candidate is both more "
          "accurate and faster");
    std::vector<ch::Scored> unpriced = scored;
    unpriced[1].decision_seconds     = 0;
    check(ch::resolve_within_resolution(unpriced, {0, 1}, 0, kBand) == 0,
          "resolution step: a candidate without a decision price is not eligible");
    // A candidate exactly at the edge of the band is inside it: the edge is the logarithm of the
    // time ratio, kWorthTie above the resolution (the rule's own slack), built to the last bit.
    const double edge = std::log(2.0);
    double band_edge  = edge - ch::kWorthTie;
    for (int i = 0; i < 8 && band_edge + ch::kWorthTie < edge; ++i) {
        band_edge = std::nextafter(band_edge, 1.0);
    }
    for (int i = 0; i < 8 && band_edge + ch::kWorthTie > edge; ++i) {
        band_edge = std::nextafter(band_edge, 0.0);
    }
    check(band_edge + ch::kWorthTie == edge, "resolution step: the band edge was built exactly");
    const std::vector<ch::Scored> at_edge = {
        candidate(0.10, 1.0, 1.0), candidate(0.05, 2.0, 2.0), // exactly at the edge
        candidate(0.05, 2.0 * (1 + 1e-6), 2.0 * (1 + 1e-6)),  // a hair beyond it
    };
    check(ch::resolve_within_resolution(at_edge, {0, 1}, 0, band_edge) == 1,
          "resolution step: a candidate exactly at the band edge is inside the band");
    check(ch::resolve_within_resolution(at_edge, {0, 2}, 0, band_edge) == 0,
          "resolution step: a candidate a hair beyond the band edge is outside it");
    // An anchor without a decision price (0 or not a number) has no band: it stays the pick.
    for (const double no_price : {0.0, std::nan("")}) {
        std::vector<ch::Scored> no_anchor = scored;
        no_anchor[0].decision_seconds     = no_price;
        check(ch::resolve_within_resolution(no_anchor, {0, 1, 3, 4}, 0, kBand) == 0,
              "resolution step: an anchor without a decision price stays the pick");
    }
}

// One price for a quantization whichever facts carry it (product::quant_option_of): a hub row's
// GGUF header and a start's artifact (its own drafter bundled, its source label in the
// provenance) give the same bits and decode bytes, the label from either.
void test_quant_option_one_rule() {
    pr::PlanSourceFacts gguf;
    gguf.model                 = qwen27b(16 * kGiB);
    gguf.model.weight_elements = 27e9;
    gguf.model.mtp_bytes       = kGiB / 2;
    pr::PlanSourceFacts artifact = gguf;
    artifact.model.weight_bytes += 2 * kGiB; // the own DFlash drafter, bundled
    artifact.model.own_drafter_bytes = 2 * kGiB;
    artifact.shape.quant_label       = "Q4_K_M";
    const ninferno::product::choice::QuantOption a = pr::quant_option_of(gguf, "Q4_K_M");
    const ninferno::product::choice::QuantOption b = pr::quant_option_of(artifact);
    check(a.label == "Q4_K_M" && b.label == "Q4_K_M", "the artifact's recorded label prices it");
    check(std::abs(a.bits_per_weight - b.bits_per_weight) < 1e-9 &&
              std::abs(a.bits_per_weight - 16.0 * kGiB * 8 / 27e9) < 1e-9,
          "the same bits: the drafter left out, over the same elements");
    check(a.weight_bytes == b.weight_bytes && a.weight_bytes == static_cast<double>(16 * kGiB - kGiB / 2),
          "the same decode bytes: the trunk without the MTP layers or the drafter");
    check(a.int8_route == b.int8_route && a.nvfp4 == b.nvfp4, "the same routes");
    // A default proposal head (proposal/*, the drafters' in place of the full head): left out as
    // the drafter is (Codex on #170: it added ~484 MB to the 9B's bits and decode bytes).
    pr::PlanSourceFacts with_head = artifact;
    with_head.model.weight_bytes += kGiB / 4;
    with_head.model.proposal_bytes = kGiB / 4;
    const ninferno::product::choice::QuantOption h = pr::quant_option_of(with_head);
    check(std::abs(h.bits_per_weight - b.bits_per_weight) < 1e-9 && h.weight_bytes == b.weight_bytes,
          "the proposal head: neither bits nor decode bytes");
    // An artifact's routes are its stored encodings', whatever its source label says.
    pr::PlanSourceFacts nvfp4 = artifact;
    nvfp4.shape.weight_formats = {"nvfp4", "bf16"};
    check(pr::quant_option_of(nvfp4).nvfp4 && pr::quant_option_of(nvfp4).label == "Q4_K_M",
          "the artifact's NVFP4 encodings price its route, the source label its accuracy");
    artifact.shape.quant_label.clear();
    check(pr::quant_option_of(artifact).label == "the model's weights", "no label: said so");
    // #615 F7: the class and routes from the formats' facts, the label's (label_formats) only where
    // the facts name none. UD-Q4_K_XL by its tensors (iq4_xs among its K-quants) is IQ4; a hub
    // row's ternary label keeps BF16 activations, an FP8 file takes 8-bit ones, a GGUF type the
    // table does not name makes the file Other.
    namespace ch            = ninferno::product::choice;
    pr::PlanSourceFacts xl  = gguf;
    xl.shape.layer_formats  = {"bf16", "ggml_iq4_xs", "ggml_q4_k", "ggml_q6_k", "q8_g32_fp16"};
    xl.shape.weight_formats = xl.shape.layer_formats;
    const ch::QuantOption xl_option = pr::quant_option_of(xl, "UD-Q4_K_XL");
    check(xl_option.weights == ch::WeightClass::IQ4 && xl_option.int8_route && !xl_option.nvfp4,
          "UD-Q4_K_XL's iq4_xs tensors make it IQ4");
    check(pr::quant_option_of(gguf, "UD-Q4_K_XL").weights == ch::WeightClass::KQuant &&
              pr::quant_option_of(gguf, "Q8_0").weights == ch::WeightClass::Q8 &&
              pr::quant_option_of(gguf, "Q3_K_M").weights == ch::WeightClass::Other,
          "a hub row without its formats: its label's class");
    check(!pr::quant_option_of(gguf, "TQ1_0").int8_route &&
              !pr::quant_option_of(gguf, "Q2_0").int8_route &&
              pr::quant_option_of(gguf, "Q4_K_M").int8_route &&
              pr::quant_option_of(gguf, "the model's weights").int8_route &&
              pr::quant_option_of(gguf, "NVFP4").nvfp4 && !pr::quant_option_of(gguf, "MXFP4").nvfp4,
          "a hub row's routes from the formats its label names");
    pr::PlanSourceFacts ternary = gguf, fp8 = gguf, unknown = gguf;
    ternary.shape.weight_formats = {"bf16", "fp32", "ggml_tq1_0"};
    fp8.shape.weight_formats     = {"bf16", "fp8_e4m3fn_row_bf16"};
    unknown.shape.layer_formats  = {"ggml_q4_k", "ggml_q8_k"};
    check(!pr::quant_option_of(ternary).int8_route && pr::quant_option_of(fp8).int8_route &&
              pr::quant_option_of(unknown).weights == ch::WeightClass::Other,
          "a file's routes and class from its formats");
}

// The KV codecs a start takes, from the engine's rules (product::kv_options): the family's codecs,
// the Qwen paged pool's head width, FP8 in software below sm_89 (allowed, slow); a pinned codec the
// model does not take is refused by the plan with kv_not_run, never replaced.
void test_kv_options() {
    const auto find = [](const std::vector<pr::KvOption>& list, KvCacheStorage kv) {
        return *std::find_if(list.begin(), list.end(),
                             [&](const pr::KvOption& o) { return o.codec == kv; });
    };
    pr::PlanSourceFacts qwen;
    qwen.model = qwen27b(9 * kGiB);
    pr::PlanSourceFacts gemma;
    gemma.model = gemma31b(9 * kGiB);
    for (const int cc : {75, 86, 89, 120}) {
        const auto q = pr::kv_options(qwen, cc);
        check(q.size() == 5, "every codec listed");
        for (const pr::KvOption& o : q) {
            check(o.allowed, "Qwen 256-wide heads take every codec at cc " + std::to_string(cc));
        }
        const bool slow = cc < 89;
        check(find(q, KvCacheStorage::Fp8E4M3Row256).slow_on_card == slow &&
                  find(q, KvCacheStorage::Fp8KeyNvfp4Value).slow_on_card == slow &&
                  !find(q, KvCacheStorage::Int8Group64).slow_on_card,
              "FP8 codes are slow, not refused, below sm_89");
        const auto g = pr::kv_options(gemma, cc);
        check(find(g, KvCacheStorage::BFloat16).allowed && find(g, KvCacheStorage::Fp8E4M3Row256).allowed,
              "Gemma 4 takes BF16 and FP8");
        // Gemma 4's rows hold int8 codes on sm_75 to sm_88 (gemma4_rows_int8_on): not slow there,
        // unlike the Qwen paged pool's software E4M3 (#619 steps 9-10).
        check(!find(g, KvCacheStorage::Fp8E4M3Row256).slow_on_card,
              "Gemma 4's one-byte rows are slow at cc " + std::to_string(cc));
        for (const KvCacheStorage kv : {KvCacheStorage::Int8Group64, KvCacheStorage::Nvfp4Group16,
                                        KvCacheStorage::Fp8KeyNvfp4Value}) {
            const pr::KvOption o = find(g, kv);
            check(!o.allowed && o.why_code == "family_codec" && !o.why.empty(),
                  "Gemma 4 refuses " + std::string(kv_cache_storage_name(kv)));
        }
    }
    // Volta keeps E4M3 rows (row_codec.h), widened in software: slow there.
    check(pr::kv_options(gemma, 70).size() > 0 &&
              find(pr::kv_options(gemma, 70), KvCacheStorage::Fp8E4M3Row256).slow_on_card,
          "Gemma 4's one-byte rows are slow on Volta (software E4M3)");
    // A Qwen pool of 128-wide heads: the target's append and attention are 256-wide only, so no
    // compact codec (the layout's 128-wide INT8 is the DFlash drafter pool's).
    pr::PlanSourceFacts narrow = qwen;
    narrow.model.full_key_dim = narrow.model.full_value_dim = 128;
    const auto n = pr::kv_options(narrow, 89);
    check(find(n, KvCacheStorage::BFloat16).allowed, "BF16 takes any head width");
    for (const KvCacheStorage kv : {KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                    KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value}) {
        check(!find(n, kv).allowed && find(n, kv).why_code == "head_width",
              "128-wide Qwen heads refuse " + std::string(kv_cache_storage_name(kv)));
    }
    pr::PlanSourceFacts unknown;
    const auto u = pr::kv_options(unknown, 89);
    check(find(u, KvCacheStorage::BFloat16).allowed && !find(u, KvCacheStorage::Fp8E4M3Row256).allowed &&
              find(u, KvCacheStorage::Fp8E4M3Row256).why_code == "shape_unknown",
          "an unread shape: BF16 only, said so");
    // A pinned codec the model does not take: the plan refuses it (kv_not_run), the row too.
    pr::DryRunInputs inputs;
    inputs.device = card(16, 89);
    inputs.gpu    = pr::gpu_key_of(inputs.device);
    const pr::LaunchPlanOptions o =
        pr::launch_options({.max_context = 32768, .kv_dtype = "int8", .spec = "none"});
    inputs.options  = o.options;
    inputs.ask      = o.ask;
    inputs.pins.kv  = true;
    const std::vector<pr::QuantListing> listing = {
        {.quant = "Q4_K_M", .format = "gguf", .bytes = 9 * kGiB, .bits = 4}};
    const pr::QuantPlan plan = pr::plan_quants(gemma, listing, inputs);
    const pr::QuantRow& row  = plan.rows.front();
    check(!row.candidate.supported && row.unsupported_code == "kv_not_run" &&
              row.planned.plan.refused_code == "kv_not_run" && !row.planned.plan.fits,
          "a pinned INT8 on Gemma 4: refused, never planned as fitting");
    check(pr::kv_refusal(gemma, KvCacheStorage::Int8Group64) == row.why_unsupported,
          "one refusal text for the plan, the launch and the start");
    // The choice is not made at a refused pin (no configuration the engine refuses is shown).
    pr::DryRunInputs pinned = pr::inputs_for(inputs, listing.front());
    const auto refused_choice = pr::choose_at_weights(
        pr::with_weights(gemma, 9 * kGiB, rt::WeightBasis::GgufTensors), pinned, inputs.pins, "Q4_K_M");
    check(refused_choice && !refused_choice->choice.chosen &&
              refused_choice->choice.why == pr::kv_refusal(gemma, KvCacheStorage::Int8Group64),
          "no choice at a refused KV pin, its words instead");
    const pr::QuantPlan ok_plan = pr::plan_quants(qwen, listing, inputs);
    check(ok_plan.rows.front().candidate.supported, "a pinned INT8 on Qwen plans");
}

// An explicit --spec the model's Engine family does not run (spec::engine_support, which every
// family's validate_options is held to): the plan refuses it as the start does (spec_not_run),
// never shows it served. Inkling 2 runs a DFlash2 drafter alone.
void test_spec_not_run() {
    using ninferno::SpeculativeBackend;
    const auto ask = [](SpeculativeBackend backend, std::uint32_t k) {
        pr::SpeculationAsk a;
        a.automatic          = false;
        a.given.backend      = backend;
        a.given.draft_tokens = k;
        return a;
    };
    pr::PlanSourceFacts inkling;
    inkling.model            = moe35b(16 * kGiB);
    inkling.model.model_type = "inkling2_text";
    check(!pr::spec_refusal(inkling, ask(SpeculativeBackend::Mtp, 3)).empty(),
          "Inkling 2 refuses --spec mtp");
    check(pr::spec_refusal(inkling, ask(SpeculativeBackend::DFlash2, 7)).empty(),
          "Inkling 2 runs --spec dflash2");
    check(pr::spec_refusal(inkling, ask(SpeculativeBackend::None, 0)).empty() &&
              pr::spec_refusal(inkling, pr::SpeculationAsk{}).empty(),
          "--spec none and auto are not refused");
    pr::PlanSourceFacts qwen;
    qwen.model = qwen27b(9 * kGiB);
    check(pr::spec_refusal(qwen, ask(SpeculativeBackend::Mtp, 5)).empty() &&
              !pr::spec_refusal(qwen, ask(SpeculativeBackend::Mtp, 6)).empty() &&
              pr::spec_refusal(qwen, ask(SpeculativeBackend::DFlash2, 15)).empty() &&
              pr::spec_refusal(qwen, ask(SpeculativeBackend::Mtp, 0)).empty(),
          "Qwen: MTP up to 5, DFlash2 up to 15; the profile's depth (0) is not judged");
    pr::PlanSourceFacts gemma;
    gemma.model = gemma31b(18 * kGiB);
    check(pr::spec_refusal(gemma, ask(SpeculativeBackend::Mtp, 9)).empty() &&
              !pr::spec_refusal(gemma, ask(SpeculativeBackend::DFlash, 3)).empty(),
          "Gemma 4 runs its MTP assistant, not DFlash");
    pr::PlanSourceFacts gptoss;
    gptoss.model = gptoss20b(12 * kGiB);
    // gpt-oss's MoE decoder runs the dense family's round: DFlash, and DFlash2 since #1617 (Muse
    // Glimmer 1.5's), never MTP.
    check(pr::spec_refusal(gptoss, ask(SpeculativeBackend::DFlash, 7)).empty() &&
              !pr::spec_refusal(gptoss, ask(SpeculativeBackend::Mtp, 3)).empty() &&
              pr::spec_refusal(gptoss, ask(SpeculativeBackend::DFlash2, 3)).empty(),
          "gpt-oss runs DFlash and DFlash2, not MTP");
    // --lm-head-draft (the optimized proposal head): Qwen runs it, Gemma 4 and gpt-oss refuse it.
    const auto with_head = [&](SpeculativeBackend backend, std::uint32_t k) {
        pr::SpeculationAsk a  = ask(backend, k);
        a.given.proposal_head = ninferno::ProposalHead::Optimized;
        return a;
    };
    check(pr::spec_refusal(qwen, with_head(SpeculativeBackend::Mtp, 3)).empty() &&
              !pr::spec_refusal(gemma, with_head(SpeculativeBackend::Mtp, 3)).empty() &&
              !pr::spec_refusal(gptoss, with_head(SpeculativeBackend::DFlash, 7)).empty(),
          "the proposal head is judged as the start judges it");
    // An artifact whose proposal head serves MTP and DFlash only (the converter's default head;
    // #1473): --spec dflash2 --lm-head-draft is refused naming what the head serves, never left
    // to the load's missing Use; MTP with the head still runs, DFlash2 without it too. A head not
    // read (no proposal bytes: a hub plan before its conversion) is not judged.
    pr::PlanSourceFacts headed       = qwen;
    headed.model.proposal_bytes      = 64ULL << 20;
    headed.model.proposal_serves_mtp = headed.model.proposal_serves_dflash = true;
    const std::string dflash2_head =
        pr::spec_refusal(headed, with_head(SpeculativeBackend::DFlash2, 3));
    check(
        dflash2_head.find("--lm-head-draft is not available with --spec dflash2") !=
                std::string::npos &&
            dflash2_head.find("serves mtp, dflash") != std::string::npos &&
            pr::spec_refusal(headed, with_head(SpeculativeBackend::Mtp, 3)).empty() &&
            pr::spec_refusal(headed, ask(SpeculativeBackend::DFlash2, 3)).empty() &&
            pr::spec_refusal(qwen, with_head(SpeculativeBackend::DFlash2, 3)).empty(),
        "--lm-head-draft with a drafter the artifact's proposal head does not serve is refused (" +
            dflash2_head + ")");
    headed.model.proposal_serves_dflash2 = true;
    check(pr::spec_refusal(headed, with_head(SpeculativeBackend::DFlash2, 3)).empty(),
          "a proposal head that serves DFlash2 runs it with --lm-head-draft");
    pr::SpeculationAsk deeper         = ask(SpeculativeBackend::Mtp, 3);
    deeper.given.request_draft_tokens = {7};
    check(!pr::spec_refusal(qwen, deeper).empty(), "a per-request depth is judged too");

    // The plan: refused (fits false, refused_code spec_not_run), the row too, and no choice
    // (MTP 9 on Qwen: deeper than its Engine's 5).
    pr::DryRunInputs inputs;
    inputs.device                      = card(24, 89);
    inputs.gpu                         = pr::gpu_key_of(inputs.device);
    pr::LaunchPlanOptions o            = pr::launch_options({.max_context = 32768, .spec = "mtp"});
    o.ask.given.draft_tokens           = 9;
    o.ask.depth_from_profile           = false;
    o.options.speculative.draft_tokens = 9;
    inputs.options                     = o.options;
    inputs.ask                         = o.ask;
    const std::vector<pr::QuantListing> listing = {
        {.quant = "Q4_K_M", .format = "gguf", .bytes = 9 * kGiB, .bits = 4}};
    const pr::QuantPlan plan = pr::plan_quants(qwen, listing, inputs);
    const pr::QuantRow& row  = plan.rows.front();
    check(!row.candidate.supported && row.unsupported_code == "spec_not_run" &&
              row.planned.plan.refused_code == "spec_not_run" && !row.planned.plan.fits,
          "--spec mtp --draft-tokens 9 on Qwen: refused, never planned as fitting");
    check(pr::spec_refusal(qwen, inputs.ask) == row.why_unsupported,
          "one refusal text for the plan and the row");
    const auto refused_choice =
        pr::choose_at_weights(pr::with_weights(qwen, 9 * kGiB, rt::WeightBasis::GgufTensors),
                              pr::inputs_for(inputs, listing.front()), inputs.pins, "Q4_K_M");
    check(refused_choice && !refused_choice->choice.chosen &&
              refused_choice->choice.why_code == "spec_not_run",
          "no choice at a refused --spec, its code instead");
    inputs.ask.given.draft_tokens           = 3;
    inputs.options.speculative.draft_tokens = 3;
    const pr::QuantPlan ok_plan             = pr::plan_quants(qwen, listing, inputs);
    check(ok_plan.rows.front().unsupported_code != "spec_not_run" &&
              ok_plan.rows.front().planned.plan.refused_code != "spec_not_run",
          "--spec mtp --draft-tokens 3 on Qwen plans");
}

// --expert-offload over every family the Engine serves: the plan refuses it where a start does,
// with a refusal that names the families of the one list both decide by, and every family of the
// list is served. The plan of a Qwen 3.6 MoE placed its experts in host memory, and the start
// refused it after the download.
void test_expert_offload_not_run() {
    pr::DryRunInputs inputs;
    inputs.options.expert_offload = ninferno::ExpertOffload::Auto;
    std::size_t offloaded         = 0;
    for (const rt::FamilyEntry& family : rt::families()) {
        const std::string type(family.model_type);
        pr::PlanSourceFacts facts;
        facts.model                  = moe35b(16 * kGiB);
        facts.model.model_type       = type;
        facts.model.experts          = 256;
        const pr::PinRefusal refusal = pr::pin_refusal(facts, inputs);
        if (rt::expert_offload_family(type)) {
            ++offloaded;
            check(refusal.code.empty(), type + " offloads its experts, and the plan refuses it");
            continue;
        }
        bool named = refusal.why.find("(" + type + ")") != std::string::npos;
        for (const rt::ExpertOffloadFamily& listed : rt::kExpertOffloadFamilies) {
            named = named && refusal.why.find(listed.name) != std::string::npos;
        }
        check(refusal.code == "expert_offload_not_run" && named,
              type + " keeps its experts on the GPU: refused, the families named (" + refusal.why +
                  ")");
    }
    check(offloaded == rt::kExpertOffloadFamilies.size(),
          "a family of the expert offload list is not served");
    pr::PlanSourceFacts dense;
    dense.model            = moe35b(16 * kGiB);
    dense.model.model_type = "gemma4_text";
    check(pr::pin_refusal(dense, inputs).why == rt::kNoRoutedExperts,
          "a Gemma 4 without experts is refused in the loader's words");
    check(pr::pin_refusal(dense, {}).code.empty(), "without --expert-offload nothing is refused");
    pr::PlanSourceFacts halves;
    halves.model.model_type = "qwen4_moe_text";
    halves.model.experts    = 256;
    rt::PlanExpertLayers two;
    two.gate_up_format = two.down_format = "ggml_iq2_xxs";
    two.up_format                        = "ggml_iq2_xs";
    halves.model.expert_layers           = {two};
    check(pr::pin_refusal(halves, inputs).code.empty(),
          "experts whose gates and ups have two formats are offloaded as others are");
}

// A row's bytes are its own tensor table where its header was read (product::plan_quants_read):
// the chosen GGUF row's table is read when unknown and the table planned again with it, so the
// bytes it shows are the ones its start uploads; a row with no table keeps its file size.
void test_row_tensor_tables() {
    pr::PlanSourceFacts qwen;
    qwen.model = qwen27b(9 * kGiB);
    pr::DryRunInputs inputs;
    inputs.device                 = card(24, 89);
    inputs.gpu                    = pr::gpu_key_of(inputs.device);
    const pr::LaunchPlanOptions o = pr::launch_options({.max_context = 32768, .spec = "none"});
    inputs.options                = o.options;
    inputs.ask                    = o.ask;
    std::vector<pr::QuantListing> listing = {
        {.quant = "Q4_K_M", .format = "gguf", .bytes = 16 * kGiB, .bits = 4},
        {.quant = "Q6_K", .format = "gguf", .bytes = 21 * kGiB, .bits = 6}};
    int reads = 0;
    std::string read_quant;
    const pr::GgufTensorTable table{.tensor_bytes = 21 * kGiB - 9 * (1ULL << 20),
                                    .mtp_bytes    = 600 * (1ULL << 20)};
    const pr::QuantPlan plan =
        pr::plan_quants_read(qwen, listing, inputs, [&](const std::string& quant) {
            ++reads;
            read_quant = quant;
            return std::optional<pr::GgufTensorTable>(table);
        });
    check(plan.chosen.has_value(), "a row is chosen (" + plan.rule + ")");
    const pr::QuantRow& chosen = plan.rows[*plan.chosen];
    check(reads == 1 && read_quant == chosen.listing.quant, "the chosen row's table read once");
    check(chosen.weight_bytes == table.tensor_bytes && chosen.basis == rt::WeightBasis::GgufTensors &&
              chosen.mtp_bytes == table.mtp_bytes,
          "the chosen row prices its own tensors and NextN share");
    check(pr::row_facts(qwen, chosen).model.mtp_bytes == table.mtp_bytes &&
              pr::row_facts(qwen, chosen).model.weight_bytes == table.tensor_bytes,
          "its facts are the row's (one code for the table, the pick and now)");
    {
        pr::PlanSourceFacts with_drafter = qwen;
        with_drafter.model.own_drafter_bytes = 2 * kGiB; // the shape's (an artifact's) own DFlash
        check(pr::row_facts(with_drafter, chosen).model.own_drafter_bytes == 0,
              "a GGUF row's table: no drafter share of the shape's, scaled or not");
    }
    for (const pr::QuantRow& r : plan.rows) {
        if (&r == &chosen) { continue; }
        check(r.weight_bytes == r.listing.bytes && r.basis == rt::WeightBasis::FileSize &&
                  !r.mtp_bytes,
              r.listing.quant + ": no table read, its file size");
    }
    // A table known already: not read again.
    reads                      = 0;
    const pr::QuantPlan again  = pr::plan_quants_read(qwen, listing, inputs, [&](const std::string&) {
        ++reads;
        return std::optional<pr::GgufTensorTable>();
    });
    check(reads == 0 && again.rows[*again.chosen].weight_bytes == table.tensor_bytes,
          "a known table is kept, not read again");
    // Rows above the pick: one is read; when it does not become the pick, nothing larger is.
    {
        std::vector<pr::QuantListing> wide = {
            {.quant = "Q4_K_M", .format = "gguf", .bytes = 16 * kGiB, .bits = 4},
            {.quant = "Q8_0", .format = "gguf", .bytes = 29 * kGiB, .bits = 8},
            {.quant = "BF16", .format = "gguf", .bytes = 54 * kGiB, .bits = 16}};
        std::vector<std::string> read_rows;
        const pr::QuantPlan p = pr::plan_quants_read(qwen, wide, inputs, [&](const std::string& quant) {
            read_rows.push_back(quant);
            const std::uint64_t file = quant == "Q4_K_M" ? 16 * kGiB : quant == "Q8_0" ? 29 * kGiB : 54 * kGiB;
            return std::optional<pr::GgufTensorTable>(pr::GgufTensorTable{.tensor_bytes = file - (1ULL << 20)});
        });
        check(p.chosen && p.rows[*p.chosen].listing.quant == "Q4_K_M", "Q4_K_M picked on 24 GB");
        check(read_rows == std::vector<std::string>{"Q4_K_M", "Q8_0"},
              "the pick and the one row above it are read, not BF16");
    }
    // A split pick (read, no whole table): its file size stands and the row above is still read.
    {
        std::vector<pr::QuantListing> wide = {
            {.quant = "Q5_K_M", .format = "gguf", .bytes = 19 * kGiB, .bits = 5},
            {.quant = "Q6_K", .format = "gguf", .bytes = 47 * kGiB / 2, .bits = 6}};
        std::vector<std::string> read_rows;
        (void)pr::plan_quants_read(qwen, wide, inputs, [&](const std::string& quant) {
            read_rows.push_back(quant);
            return std::optional<pr::GgufTensorTable>(pr::GgufTensorTable{});
        });
        check(read_rows == std::vector<std::string>{"Q5_K_M", "Q6_K"},
              "a split pick's empty table: the row above is read too (read: " +
                  [&] { std::string r; for (const auto& q : read_rows) { r += q + " "; } return r; }() + ")");
    }
    // An artifact's table: its own drafter is in its bytes, not in its bits.
    {
        std::vector<pr::QuantListing> art = {
            {.quant = "Q4_K_M", .format = "gguf", .bytes = 16 * kGiB, .bits = 4,
             .table = pr::GgufTensorTable{.tensor_bytes = 18 * kGiB, .mtp_bytes = 0,
                                          .own_drafter_bytes = 2 * kGiB,
                                          .basis = rt::WeightBasis::Artifact}}};
        std::vector<pr::QuantListing> gguf = {
            {.quant = "Q4_K_M", .format = "gguf", .bytes = 16 * kGiB, .bits = 4,
             .table = pr::GgufTensorTable{.tensor_bytes = 16 * kGiB}}};
        const pr::QuantPlan a = pr::plan_quants(qwen, art, inputs);
        const pr::QuantPlan g = pr::plan_quants(qwen, gguf, inputs);
        check(a.rows[0].basis == rt::WeightBasis::Artifact && a.rows[0].weight_bytes == 18 * kGiB,
              "an artifact's table: its bytes, its basis");
        check(std::abs(a.rows[0].candidate.bits_per_weight - g.rows[0].candidate.bits_per_weight) < 1e-9,
              "the bits of the target alone");
    }
    // A row with no label bits refused only by the width its file size gives: its table is read,
    // and its tensors at 8 bits or fewer plan it.
    {
        pr::DryRunInputs big = inputs;
        big.device           = card(80, 89);
        big.gpu              = pr::gpu_key_of(big.device);
        const double params  = qwen.model.bits_per_weight(1.0) > 0 ? 8.0 / qwen.model.bits_per_weight(1.0) : 0;
        const auto bytes_at  = [&](double bits) { return static_cast<std::uint64_t>(params * bits / 8.0); };
        std::vector<pr::QuantListing> one = {
            {.quant = "Q8_X", .format = "gguf", .bytes = bytes_at(9.5), .bits = 0}};
        const pr::QuantPlan before = pr::plan_quants(qwen, one, big);
        check(!before.rows[0].candidate.supported && before.rows[0].unsupported_code == "above_8_bits",
              "at its file size: above 8 bits");
        int reads = 0;
        const pr::QuantPlan after = pr::plan_quants_read(qwen, one, big, [&](const std::string&) {
            ++reads;
            return std::optional<pr::GgufTensorTable>(pr::GgufTensorTable{.tensor_bytes = bytes_at(8.4)});
        });
        check(reads == 1 && after.rows[0].candidate.supported && after.chosen,
              "its tensors at 8.4 bits: read and planned");
    }
    // From the facts of a head read: a whole file's tensors; a file size is no table.
    pr::PlanSourceFacts read = pr::with_weights(qwen, 5 * kGiB, rt::WeightBasis::GgufTensors);
    read.model.mtp_bytes     = 123;
    check(pr::gguf_tensor_table(read) && pr::gguf_tensor_table(read)->tensor_bytes == 5 * kGiB &&
              pr::gguf_tensor_table(read)->mtp_bytes == 123,
          "a head's tensor table");
    check(!pr::gguf_tensor_table(pr::with_weights(qwen, 5 * kGiB, rt::WeightBasis::FileSize)),
          "a file size is no tensor table");
}

// The quantizations a hub cache holds (product::cached_quants: one code for ninferno-serve and
// ninferno-ui, the root theirs): the downloads in the revision's snapshot (a split file's first
// part; projectors are not quantizations); where the snapshot was removed, the conversions a start
// serves in its place; the hub's own directory; an unreadable file leaves the row as it was.
void test_cached_quants() {
    namespace fs        = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "ninferno_test_cached_quants";
    fs::remove_all(root);
    const std::string commit(40, 'a');
    const fs::path repo = root / "models--org--Model-GGUF";
    const fs::path snap = repo / "snapshots" / commit;
    fs::create_directories(snap);
    fs::create_directories(repo / "refs");
    std::ofstream(repo / "refs" / "main") << commit;
    for (const char* name : {"Model-Q4_K_M.gguf", "Model-Q8_0-00001-of-00002.gguf",
                             "Model-Q8_0-00002-of-00002.gguf", "mmproj-F16.gguf"}) {
        std::ofstream(snap / name) << "not a gguf";
    }
    const auto cached = pr::cached_quants(root, "huggingface", "org/Model-GGUF", "");
    check(cached.size() == 2 && cached.contains("Q4_K_M") && cached.contains("Q8_0"),
          "a download and a split file's first part");
    check(cached.at("Q8_0").filename() == "Model-Q8_0-00001-of-00002.gguf", "the split file's first part");
    check(pr::cached_quants(root, "huggingface", "org/Model-GGUF", std::string(40, 'b')).empty(),
          "another revision's snapshot: none");
    check(pr::cached_quants(root, "modelscope", "org/Model-GGUF", "").empty(),
          "another hub's directory: none");
    const std::string stamp = pr::cached_stamp(cached);
    std::ofstream(snap / "Model-Q6_K.gguf") << "not a gguf either";
    check(pr::cached_stamp(pr::cached_quants(root, "huggingface", "org/Model-GGUF", "")) != stamp,
          "a download here changes the stamp");
    {
        const std::string before = pr::cached_stamp(pr::cached_quants(root, "huggingface", "org/Model-GGUF", ""));
        std::ofstream(snap / "Model-Q8_0-00002-of-00002.gguf", std::ios::app) << " completed";
        check(pr::cached_stamp(pr::cached_quants(root, "huggingface", "org/Model-GGUF", "")) != before,
              "a later part of a split file changing changes the stamp");
    }
    std::vector<pr::QuantListing> listing = {
        {.quant = "Q4_K_M", .format = "gguf", .bytes = 5ULL << 30, .bits = 4,
         .table = pr::GgufTensorTable{.tensor_bytes = 4ULL << 30}}};
    pr::tables_of_cached(listing, cached);
    check(listing.front().table && listing.front().table->tensor_bytes == (4ULL << 30),
          "an unreadable file here leaves the row's table as it was");
    // A conversion beside the snapshot's GGUF in its .ninferno-cache and its epoch's directory
    // (convert::kCacheEpoch, #1398), the GGUF gone: the epoch's, whichever the walk meets first.
    {
        const auto beside = snap / ".ninferno-cache";
        const auto epoch =
            ninferno::convert::local_conversion_dir(beside, ninferno::convert::kCacheEpoch);
        fs::create_directories(epoch);
        std::ofstream(beside / "Model-Q5_K_M.r1.ninferno") << "legacy";
        std::ofstream(epoch / "Model-Q5_K_M.r1.ninferno") << "epoch";
        const auto both = pr::cached_quants(root, "huggingface", "org/Model-GGUF", "");
        check(both.contains("Q5_K_M") && both.at("Q5_K_M") == epoch / "Model-Q5_K_M.r1.ninferno",
              "of a legacy and an epoch's conversion, the epoch's");
        fs::remove_all(beside);
    }
    // The snapshot removed, its conversion kept (<repo>/ninferno/<commit>/): no complete artifact
    // in this fixture, so none is served.
    fs::remove_all(repo / "snapshots");
    fs::create_directories(repo / "ninferno" / commit);
    std::ofstream(repo / "ninferno" / commit / "Model-Q4_K_M.r1.ninferno") << "partial";
    check(pr::cached_quants(root, "huggingface", "org/Model-GGUF", "").empty(),
          "an incomplete conversion is not served");
    // Complete in the legacy tree and in the epoch's: the epoch's.
    {
        const auto epoch =
            ninferno::convert::hub_conversion_root(repo, ninferno::convert::kCacheEpoch) / commit;
        fs::create_directories(epoch);
        for (const auto& dir : {repo / "ninferno" / commit, epoch}) {
            std::ofstream(dir / "Model-Q4_K_M.r1.ninferno.conversion.json") << "{}";
        }
        std::ofstream(epoch / "Model-Q4_K_M.r1.ninferno") << "epoch";
        const auto kept = pr::cached_quants(root, "huggingface", "org/Model-GGUF", "");
        check(kept.size() == 1 && kept.at("Q4_K_M") == epoch / "Model-Q4_K_M.r1.ninferno",
              "a kept conversion in both trees: the epoch's");
    }
    fs::remove_all(root);
}

// Another program takes memory after the choice and the drafter gives way: plain decode is then the
// start --spec none makes, not one on the KV codec, the state and the chunk the choice took to make
// room for a drafter (#2376). Where that start does not fit, the drafter's axes may still, and the
// context a user asked for holds either way.
void test_plain_decode_takes_its_own_axes() {
    std::string error;
    int turned = 0, moved = 0;
    // The context given: 0 is the automatic one.
    for (const std::uint32_t context : {0U, 16384U}) {
        for (const auto& [board, weights, lanes] : {std::tuple{"RTX 5070 Ti", 12500000000ULL, 2U},
                                                    {"RTX 5070 Ti", 13000000000ULL, 2U},
                                                    {"RTX 5070 Ti", 13000000000ULL, 4U},
                                                    {"RTX 4070 Ti", 9500000000ULL, 2U},
                                                    {"RTX 3060", 9500000000ULL, 2U},
                                                    {"RTX 2080 Ti", 8500000000ULL, 2U}}) {
            const auto device = pr::plan_device_of_board(board, &error);
            check(device.has_value(), error);
            if (!device) { continue; }
            pr::PlanSourceFacts facts;
            facts.model                   = qwen27b(weights);
            facts.shape.hidden_size       = 5120;
            facts.shape.num_hidden_layers = 64;
            facts.shape.vocab_size        = 248320;
            facts.shape.builtin_mtp       = true;
            facts.shape.active_params     = 27e9;
            pr::DryRunInputs inputs;
            inputs.device                        = *device;
            inputs.gpu                           = pr::gpu_key_of(*device);
            inputs.gpu.streams                   = lanes;
            const pr::SpeculationSubject subject = pr::planned_subject(
                pr::PlannedTarget{.repo = "unsloth/Qwen3.8-27B-GGUF", .facts = facts, .gguf = true},
                inputs.gpu);
            inputs.subject = &subject;
            const pr::LaunchPlanOptions o =
                pr::launch_options({.max_context = context, .max_concurrency = lanes});
            inputs.options        = o.options;
            inputs.ask            = o.ask;
            const auto served     = pr::choose_at_weights(facts, inputs, inputs.pins);
            pr::DryRunInputs bare = inputs;
            bare.ask              = pr::launch_options(
                           {.max_context = context, .max_concurrency = lanes, .spec = "none"})
                           .ask;
            const auto plain = pr::choose_at_weights(facts, bare, bare.pins);
            if (!served || !served->choice.chosen || !plain || !plain->choice.chosen) { continue; }
            const auto& own          = plain->choice.scored[*plain->choice.chosen].candidate;
            const std::uint64_t idle = rt::plan_idle_free_bytes(inputs.device);
            for (std::uint64_t taken = 0; taken <= 3 * kGiB; taken += 128 * kMiB) {
                const auto now = pr::plan_now(facts, inputs, &*served, inputs.pins, idle - taken);
                const bool gave_way = std::any_of(
                    now.speculation.fallbacks.begin(), now.speculation.fallbacks.end(),
                    [](const auto& at) {
                        return at.served && (at.step == "pool_plain" || at.step == "plain");
                    });
                const auto alone = pr::plan_now(facts, bare, &*plain, bare.pins, idle - taken);
                const rt::DryRunRung *a = now.plan.chosen(), *b = alone.plan.chosen();
                check(a != nullptr || b == nullptr, "a start --spec none makes is made");
                if (a == nullptr || !gave_way) { continue; }
                ++turned;
                const bool same = b == nullptr
                                      ? a->rung.max_context >= context
                                      : now.plan.kv_cache == alone.plan.kv_cache &&
                                            now.plan.recurrent == alone.plan.recurrent &&
                                            a->rung.prefill_chunk == b->rung.prefill_chunk &&
                                            a->rung.max_context == b->rung.max_context &&
                                            a->rung.kv_pages == b->rung.kv_pages;
                moved += !same;
                check(same,
                      std::string(board) + ", " + std::to_string(lanes) + " requests, context " +
                          std::to_string(context) + ", " + std::to_string(taken / kMiB) +
                          " MiB taken: " + std::to_string(a->rung.max_context) +
                          " tokens at chunk " + std::to_string(a->rung.prefill_chunk) + " and KV " +
                          std::to_string(static_cast<int>(now.plan.kv_cache)) +
                          ", without a drafter " +
                          (b == nullptr ? std::string("no start")
                                        : std::to_string(b->rung.max_context) + " at " +
                                              std::to_string(b->rung.prefill_chunk) + " and KV " +
                                              std::to_string(static_cast<int>(own.kv))));
            }
        }
    }
    std::cout << "plain decode in a drafter's place: " << turned << " starts, " << moved
              << " not the start --spec none makes\n";
    check(turned > 0, "a drafter gave way");
}

// What a start right now would get (product::plan_now): the idle card's plan at the free memory
// now; all of it free gives the idle plan, a share held elsewhere less context or no start.
void test_plan_now() {
    pr::PlanSourceFacts facts;
    facts.model = qwen27b(9 * kGiB);
    pr::DryRunInputs inputs;
    inputs.device = card(24, 89);
    inputs.gpu    = pr::gpu_key_of(inputs.device);
    const pr::LaunchPlanOptions o = pr::launch_options({.max_concurrency = 1, .spec = "none"});
    inputs.options = o.options;
    inputs.ask     = o.ask;
    const pr::PlannedSpeculation idle = pr::plan_model(facts, inputs);
    check(idle.plan.fits, "the idle card fits");
    const std::uint64_t all = idle.plan.free_bytes;
    const auto served       = pr::choose_at_weights(facts, inputs, inputs.pins);
    const pr::PlannedSpeculation at_all =
        pr::plan_now(facts, inputs, served ? &*served : nullptr, inputs.pins, all);
    check(at_all.plan.fits && at_all.plan.chosen()->rung.max_context ==
                                  pr::plan_now(facts, inputs, served ? &*served : nullptr,
                                               inputs.pins, all).plan.chosen()->rung.max_context,
          "all of it free: a start's plan");
    const nlohmann::json j = pr::plan_now_json(at_all, all);
    check(j["fits_now"] == true && j["free_now_bytes"] == all && j["context_now"].get<std::uint32_t>() > 0,
          "the now view as JSON");
    const pr::PlannedSpeculation half =
        pr::plan_now(facts, inputs, served ? &*served : nullptr, inputs.pins, all / 2 + 5 * kGiB);
    check(!half.plan.fits || half.plan.chosen()->rung.max_context <=
                                 at_all.plan.chosen()->rung.max_context,
          "less free: no more context");
    const pr::PlannedSpeculation none =
        pr::plan_now(facts, inputs, served ? &*served : nullptr, inputs.pins, 4 * kGiB);
    const nlohmann::json n = pr::plan_now_json(none, 4 * kGiB);
    check(!none.plan.fits && n["fits_now"] == false && n["context_now"] == 0 &&
              n["reason_code_now"] == "weights_too_big",
          "the weights do not fit what is free now: said with the code");
    // NVML's free bytes less the context a start creates first (the idle plan's rule).
    const std::uint64_t context = rt::plan_idle_context_bytes(inputs.device);
    check(pr::plan_free_now_of_nvml(context + kGiB, inputs.device) == kGiB &&
              pr::plan_free_now_of_nvml(context / 2, inputs.device) == 0,
          "the start's own context counted");
}

// The MoE step's routes on a planned board (#616 step 7): the registered query is the op's own
// (ops/moe moe_route_query on the board's class), asked per routed kind and rows, the answers by
// the kinds' bytes. gpt-oss-20b's MXFP4 banks (E32 k4 H2880 F2880) on the RTX 4090: R8 on the
// gate/up over the register-MMA down up to eight rows, both stages on the register MMA from nine,
// and the invariant profile's register MMA under --activations exact; a kind not read whole has no
// answer.
void test_moe_routes() {
    rt::register_plan_moe_route_query();
    pr::PlanSourceFacts f;
    f.model.experts              = 32;
    f.model.experts_used         = 4;
    f.model.hidden               = 2880;
    f.shape.experts              = 32;
    f.shape.experts_per_token    = 4;
    f.shape.routed_expert_params = 19e9;
    f.model.params               = 21e9;
    const std::string mx_layout  = std::string(
        ninferno::artifact::layout_name(ninferno::default_weight_layout(ninferno::QType::MXFP4)));
    rt::PlanExpertLayers mx;
    mx.gate_up_format = mx.down_format = "mxfp4";
    mx.gate_up_layout = mx.down_layout = mx_layout;
    mx.gate_up_k = mx.down_k = 2880;
    mx.policy                = rt::PlanExpertPolicy::AllowA8;
    mx.layers                = 24;
    mx.bytes                 = 3000;
    rt::PlanExpertLayers unread;
    unread.layers = 1;
    unread.bytes  = 1000;
    // The same banks with no recorded policy: the query is not answered (no guess at the policy).
    rt::PlanExpertLayers unrecorded = mx;
    unrecorded.policy               = rt::PlanExpertPolicy::Unknown;
    unrecorded.layers               = 1;
    unrecorded.bytes                = 500;
    f.model.expert_layers           = {mx, unread, unrecorded};
    rt::PlanDeviceFacts device;
    device.name                                 = "RTX 4090";
    device.compute_capability                   = 89;
    device.pci_device_id                        = 0x2684;
    device.sms                                  = 128;
    device.total_bytes                          = 24 * kGiB;
    ninferno::product::choice::ModelFacts model = pr::choice_model_of(f);
    pr::with_moe_routes(model, f, device);
    check(static_cast<bool>(model.moe_routes), "MoE routes: asked where a query is registered");
    if (model.moe_routes) {
        using K        = ninferno::product::choice::ExpertKernel;
        const auto has = [&](std::uint32_t rows, ninferno::ActivationMode a, K gate_up, K down,
                             double share) {
            for (const auto& r : model.moe_routes(rows, a)) {
                if (r.gate_up == gate_up && r.down == down && r.share == share) { return true; }
            }
            return false;
        };
        const auto fast  = ninferno::ActivationMode::Fast;
        const auto exact = ninferno::ActivationMode::Exact;
        const auto int8  = ninferno::ActivationMode::Int8;
        check(has(4, fast, K::Unknown, K::Unknown, 1500),
              "MoE routes: a kind not read whole and a kind of no recorded policy, unknown");
        // Under exact and int8 the start runs the experts at A16 / AllowA8 whatever was recorded
        // (models::effective_policy): the kind of no recorded policy is answered there.
        check(has(2, int8, K::Unknown, K::Unknown, 1000) &&
                  has(2, exact, K::Unknown, K::Unknown, 1000),
              "MoE routes: under exact and int8 only the kind not read whole unknown");
        // A build without tensor mma.sync (Volta's) runs other kernels.
        if (ninferno::build_features().mma_tensor) {
            check(has(4, fast, K::R8, K::RegisterMma, 3000),
                  "MoE routes: MXFP4 at four rows, R8 on the gate/up");
            check(has(8, fast, K::R8, K::RegisterMma, 3000),
                  "MoE routes: MXFP4 at eight rows, the same");
            check(has(20, fast, K::R8, K::RegisterMma, 3000),
                  "MoE routes: MXFP4 at twenty rows, two and a half an expert, the same");
            check(has(21, fast, K::RegisterMma, K::RegisterMma, 3000),
                  "MoE routes: MXFP4 past them, the register MMA");
            check(has(2, exact, K::RegisterMma, K::RegisterMma, 3500),
                  "MoE routes: exact activations, the invariant profile");
            check(has(4, int8, K::R8, K::RegisterMma, 3500),
                  "MoE routes: int8 activations, AllowA8 whatever was recorded");
        }
    }
    // BF16 banks (a GGUF's F16 experts, kept as bf16: plan_facts' floating-point weight banks):
    // asked too, and not on the measured pair (R8 over the register MMA) at four rows.
    {
        pr::PlanSourceFacts fb = f;
        rt::PlanExpertLayers bf;
        bf.gate_up_format = bf.down_format = "bf16";
        bf.gate_up_layout = bf.down_layout = std::string(ninferno::artifact::layout_name(
            ninferno::default_weight_layout(ninferno::QType::BF16)));
        bf.gate_up_k = bf.down_k                = 2880;
        bf.policy                               = rt::PlanExpertPolicy::A16Only;
        bf.layers                               = 24;
        bf.bytes                                = 700;
        fb.model.expert_layers                  = {bf};
        ninferno::product::choice::ModelFacts m = pr::choice_model_of(fb);
        pr::with_moe_routes(m, fb, device);
        check(static_cast<bool>(m.moe_routes), "MoE routes: BF16 banks asked");
        if (m.moe_routes) {
            const auto routes = m.moe_routes(4, ninferno::ActivationMode::Fast);
            const bool measured =
                routes.size() == 1 &&
                routes[0].gate_up == ninferno::product::choice::ExpertKernel::R8 &&
                routes[0].down == ninferno::product::choice::ExpertKernel::RegisterMma;
            check(routes.size() == 1 && routes[0].share == 700 && !measured,
                  "MoE routes: BF16 banks at four rows, not the measured pair");
        }
    }
    check(!model.moe_route_unqueried, "MoE routes: a registered query leaves the step unmarked");
    // An MoE whose facts list no routed layers (a hub row priced from another quantization's
    // header: no tensor table of its own, #799): nothing to ask, so the step is marked, not Own.
    {
        pr::PlanSourceFacts headerless = f;
        headerless.model.expert_layers.clear();
        ninferno::product::choice::ModelFacts m = pr::choice_model_of(headerless);
        pr::with_moe_routes(m, headerless, device);
        check(m.moe() && !m.moe_routes && m.moe_route_unqueried,
              "MoE routes: no routed layers in the facts, the model marked unqueried");
        // The same through a hub row's facts (plan_quants' estimate_row): a GGUF row priced at
        // the shape's bytes without its own tensor table gets no routed layers (row_facts), so
        // its model is marked too.
        pr::QuantRow hub;
        hub.listing.format                       = "gguf";
        hub.weight_bytes                         = f.model.weight_bytes;
        hub.basis                                = rt::WeightBasis::GgufTensors;
        const pr::PlanSourceFacts hub_facts      = pr::row_facts(f, hub);
        ninferno::product::choice::ModelFacts hm = pr::choice_model_of(hub_facts);
        pr::with_moe_routes(hm, hub_facts, device);
        check(hub_facts.model.expert_layers.empty() && hm.moe() && hm.moe_route_unqueried,
              "MoE routes: a hub row without its table is marked unqueried");
    }
    rt::set_plan_moe_route_query({});
    ninferno::product::choice::ModelFacts unasked = pr::choice_model_of(f);
    pr::with_moe_routes(unasked, f, device);
    check(!unasked.moe_routes, "MoE routes: not asked without a query");
    // Without a query (ninferno-ui, #766) the model is marked: its MoE steps are Transferred past
    // one row, "MoE route not queried" (product/choice speed_of, ninferno_choice_test).
    check(unasked.moe_route_unqueried, "MoE routes: no query, the model marked unqueried");
    pr::PlanSourceFacts dense                    = f;
    dense.model.experts                          = 0;
    dense.shape.experts                          = 0;
    dense.shape.routed_expert_params             = 0;
    ninferno::product::choice::ModelFacts single = pr::choice_model_of(dense);
    pr::with_moe_routes(single, dense, device);
    check(!single.moe() && !single.moe_route_unqueried, "MoE routes: a dense model is not marked");
}

// The plan JSON's `speed_why` (ninferno-dry-plan/1): in the choice's ESTIMATES (choice_json) and a
// quantization row's `estimate` (quant_plan_json) where a rule names a reason, absent otherwise.
void test_speed_why_json() {
    namespace ch = ninferno::product::choice;
    for (const bool named : {false, true}) {
        ch::Speed speed;
        speed.decode_per_stream = 100;
        speed.prefill           = 1000;
        speed.basis             = named ? ch::SpeedBasis::Transferred : ch::SpeedBasis::Own;
        speed.transferred       = named;
        if (named) { speed.why = "MoE route not queried"; }
        pr::ServedChoice served;
        ch::Scored s;
        s.speed = speed;
        served.choice.scored.push_back(s);
        served.choice.chosen        = 0;
        const nlohmann::json choice = pr::choice_json(served);
        pr::QuantPlan plan;
        pr::QuantRow row;
        row.estimate = speed;
        plan.rows.push_back(row);
        const nlohmann::json quants = pr::quant_plan_json(plan);
        const std::string at        = named ? "named" : "none";
        const auto& chosen          = choice.at("chosen");
        const auto& estimate        = quants.at("quants").at(0).at("estimate");
        if (named) {
            check(chosen.value("speed_why", "") == "MoE route not queried" &&
                      estimate.value("speed_why", "") == "MoE route not queried",
                  "speed_why: in the choice's and the row's estimates (" + at + ")");
        } else {
            check(!chosen.contains("speed_why") && !estimate.contains("speed_why"),
                  "speed_why: absent without a reason (" + at + ")");
        }
    }
}

// The plan JSON's gate codes and bands (#618 step 11, ninferno-dry-plan/1, additive): the choice's
// why and gate as codes with the measurement that opens a closed gate, the reference card it
// decided on, each estimate's decision price and bands, the answer scale where calibrated, the
// quantization's authority (the choice's and each quantization row's).
void test_choice_json_gates() {
    const auto served_on = [](int cc) {
        pr::PlanSourceFacts facts;
        facts.model = qwen27b(9 * kGiB);
        pr::DryRunInputs inputs;
        inputs.device                 = card(24, cc);
        inputs.gpu                    = pr::gpu_key_of(inputs.device);
        const pr::LaunchPlanOptions o = pr::launch_options({.max_concurrency = 1, .spec = "none"});
        inputs.options                = o.options;
        inputs.ask                    = o.ask;
        return pr::choose_at_weights(facts, inputs, inputs.pins);
    };
    const auto ada = served_on(89);
    check(ada && ada->choice.chosen, "gates JSON: Ada chooses");
    if (ada && ada->choice.chosen) {
        const nlohmann::json j = pr::choice_json(*ada);
        // Additive: the fields before #618 step 11 stay.
        for (const char* kept :
             {"why", "by_worth", "resolution", "resolution_basis", "resolution_decides",
              "resolution_floor", "chunk_by_speed", "chunk_basis", "kv_options",
              "activations_allowed", "chosen", "alternatives", "task"}) {
            check(j.contains(kept), std::string("gates JSON: ") + kept + " kept");
        }
        check(j.at("why_code") == "by_worth" && j.at("gate_code") == "open" &&
                  j.at("gates_closed").empty(),
              "gates JSON: Ada, Qwen 3.5: the worth decides, no gate closed");
        const nlohmann::json& on = j.at("decided_on");
        check(on.at("generation") == "ada" && on.at("cards") == "RTX 4070 Ti, RTX 4090" &&
                  on.at("lent") == false && on.at("decides") == true && on.at("sms") == 94 &&
                  on.at("clock_mhz") == 2565,
              "gates JSON: decided on Ada's reference card");
        // A 27B of the calibrated family: the scale is the 9B's, so it is not calibrated here.
        const nlohmann::json& scale = j.at("answer_scale");
        check(scale.at("calibrated") == false && scale.at("why_code") == "model_not_calibrated" &&
                  scale.at("model") == "Qwen3.5-9B" && scale.at("benchmark") == "mmlu_pro" &&
                  scale.at("points_per_kld") == 40.0 &&
                  scale.at("applies_to") == "quant_kld_vs_q8_0" &&
                  scale.at("basis").at("models") == 1 &&
                  scale.at("basis").at("quantizations") == 2 &&
                  scale.at("basis").at("noise_points") == 0.2,
              "gates JSON: the 9B's answer scale, not the 27B's, with its basis");
        const nlohmann::json& c = j.at("chosen");
        check(c.at("decision_seconds").is_number() && c.at("decision_seconds").get<double>() > 0 &&
                  c.at("decision_basis").is_string() && c.at("weighed_at").is_number(),
              "gates JSON: the chosen's decision price on the reference card");
        const nlohmann::json& band = c.at("band");
        check(band.at("decode").at("basis").is_string() && band.at("decode").at("rms").is_number(),
              "gates JSON: the decode band");
        const nlohmann::json& prefill = band.at("prefill");
        check(prefill.at("rms").is_null() && prefill.at("worst").is_null() &&
                  prefill.at("why_code").is_string() && prefill.at("why_code") != "" &&
                  prefill.at("from_prompt") == 3122 && prefill.at("to_prompt") == 21928 &&
                  prefill.at("stated_rms").is_number() && prefill.at("cards") == 3,
              "gates JSON: a 2K prompt claims no prefill error, Ada's stated row beside it");
        check(c.at("answer_points_lost").is_null() &&
                  c.at("answer_points_why_code") == "model_not_calibrated",
              "gates JSON: no answer points for a model the scale was not measured on");
        const std::string authority = c.at("quality_authority");
        check(authority == "direct" || authority == "transfer" || authority == "estimate" ||
                  authority == "unknown",
              "gates JSON: the quantization's authority");
        for (const nlohmann::json& a : j.at("alternatives")) {
            if (!a.contains("worth")) { continue; }
            check(a.contains("band") && a.contains("decision_seconds") &&
                      a.contains("answer_points_lost"),
                  "gates JSON: an alternative's estimates carry the same");
        }
    }
    // Turing: no reference card, so no decision price; the gate and what opens it.
    const auto turing = served_on(75);
    check(turing && turing->choice.chosen, "gates JSON: Turing chooses");
    if (turing && turing->choice.chosen) {
        const nlohmann::json j = pr::choice_json(*turing);
        check(j.at("why_code") == "defaults" && j.at("gate_code") == "no_reference_card" &&
                  j.at("decided_on").is_null(),
              "gates JSON: Turing keeps the defaults, no reference card");
        const nlohmann::json& g = j.at("gates_closed").at(0);
        check(g.at("axis") == "switches" && g.at("code") == "no_reference_card" &&
                  g.at("opens_with") == "reference_factors" && g.at("generation") == "turing" &&
                  g.at("cards") == 0,
              "gates JSON: opened by the KV and exact factors on two Turing cards");
        check(j.at("chosen").at("decision_seconds").is_null() &&
                  j.at("chosen").at("decision_basis").is_null(),
              "gates JSON: no decision price without a reference card");
    }
    // Another family: not calibrated; a refusal before choosing: its code.
    pr::ServedChoice other;
    other.family           = "gemma4_text";
    other.choice.why       = "refused";
    other.choice.why_code  = "kv_not_run";
    const nlohmann::json o = pr::choice_json(other);
    check(o.at("answer_scale").at("calibrated") == false &&
              o.at("answer_scale").at("why_code") == "family_not_calibrated" &&
              o.at("why_code") == "kv_not_run" && o.at("chosen").is_null() &&
              o.at("decided_on").is_null(),
          "gates JSON: another family is not calibrated; a refusal says its code");
    // The calibrated family without a chosen candidate (no fit, a refused pin): nothing says the
    // files are the calibrated model's, so the scale stays uncalibrated.
    pr::ServedChoice none;
    none.family            = "qwen3_5_text";
    none.choice.why        = "refused";
    none.choice.why_code   = "pin_refused";
    const nlohmann::json n = pr::choice_json(none);
    check(n.at("answer_scale").at("calibrated") == false &&
              n.at("answer_scale").at("why_code") == "no_choice" && n.at("chosen").is_null(),
          "gates JSON: the calibrated family without a choice is not calibrated (no_choice)");
    // A Q8_0 of the calibrated family: the curve's zero (Evidence::Reference) on a 27B is not the
    // 9B's measured file, so no scale and no points; the 9B's own Q8_0 file loses 0 points.
    for (const bool own : {false, true}) {
        namespace ch = pr::choice;
        pr::ServedChoice q8;
        q8.family = "qwen3_5_text";
        ch::Scored s;
        s.accuracy.terms = {{ch::Axis::Quant, "Q8_0", 0, own, false, "",
                             own ? ch::Evidence::Measured : ch::Evidence::Reference, "Qwen3.5-9B"}};
        q8.choice.scored.push_back(s);
        q8.choice.chosen       = 0;
        const nlohmann::json q = pr::choice_json(q8);
        const auto& sc         = q.at("answer_scale");
        const auto& c          = q.at("chosen");
        if (own) {
            check(sc.at("calibrated") == true && !sc.contains("why_code") &&
                      c.at("answer_points_lost") == 0.0 && c.at("answer_points_why_code") == "",
                  "gates JSON: the 9B's own Q8_0 file is calibrated, 0 points lost");
        } else {
            check(sc.at("calibrated") == false && sc.at("why_code") == "model_not_calibrated" &&
                      c.at("answer_points_lost").is_null() &&
                      c.at("answer_points_why_code") == "model_not_calibrated",
                  "gates JSON: a 27B's Q8_0 is not calibrated, no points");
        }
    }
    // A quantization row's authority.
    pr::QuantPlan plan;
    pr::QuantRow row;
    row.quality_authority = ninferno::product::choice::QualityAuthority::Direct;
    plan.rows.push_back(row);
    check(pr::quant_plan_json(plan).at("quants").at(0).at("quality_authority") == "direct",
          "gates JSON: a quantization row's authority");
}

int main() {
    // The plan's mechanics on the published profiles: the registry without the lab's measured
    // pairs (test_spec_pairs tests those), so a campaign's new pairs move none of these checks
    // (a pair group's preliminary choice would stand where the published profile is asked for).
    {
        std::ifstream in(std::string(NINFERNO_SOURCE_DIR) + "/src/spec/data/drafter_registry.json");
        nlohmann::json doc = nlohmann::json::parse(in);
        doc["pairs"]       = nlohmann::json::array();
        const auto path    = std::filesystem::temp_directory_path() / "ninferno_plan_dry_run_registry.json";
        std::ofstream(path) << doc.dump();
        ninferno::spec::Registry::use_file(path);
    }
    test_host_tier_spec();
    test_seams();
    test_scope_answers_as_afresh();
    test_choice_chunk();
    test_family_table();
    test_launch_options_match_serve();
    test_device_facts();
    test_rule();
    test_speculation_order();
    test_auto_quant_keeps_speculation();
    test_auto_quant_unknown_and_worth();
    test_qwen4_speculation_subject();
    test_start_attaches_drafters();
    test_start_attaches_only_drafters_it_runs();
    test_automatic_start_keeps_the_drafter();
    test_choice_activations();
    test_subjects_once();
    test_launch_ceiling();
    test_launch_takes_ceiling();
    test_rows_count_kept_memory();
    test_capped_context_before_drafter();
    test_rule_line_names_longer_pools();
    test_start_widens_a_narrowed_chunk();
    test_properties();
    test_rows_at_choice();
    test_exact_reads_no_continuous_fact();
    test_resolution_step();
    test_quant_option_one_rule();
    test_row_tensor_tables();
    test_cached_quants();
    test_kv_options();
    test_spec_not_run();
    test_expert_offload_not_run();
    test_plain_decode_takes_its_own_axes();
    test_plan_now();
    test_moe_routes();
    test_speed_why_json();
    test_choice_json_gates();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "plan dry run OK\n";
    return 0;
}
