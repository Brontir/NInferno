#include "product/plan/plan_choice.h"

#include "runtime/engine/plan_dry_run.h"
#include "convert/formats.h"
#include "core/device_class.h"
#include "core/format_facts.h"
#include "core/paged_kv_storage.h"
#include "ops/softmax_attention/gemma4/row_codec.h"
#include "product/speculation/speculation.h"
#include "spec/engine_support.h"
#include "spec/gpu_identity.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/quant_rule.h"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <utility>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninferno::product {

namespace {

using Json = nlohmann::json;

std::string activation_name(ActivationMode mode) {
    return mode == ActivationMode::Exact ? "exact" : mode == ActivationMode::Int8 ? "int8" : "fast";
}

double round_to(double value, int digits) {
    const double scale = std::pow(10.0, digits);
    return std::round(value * scale) / scale;
}

// A band an estimate carries (choice::Resolution): its basis, its rms of ln(predicted / measured),
// whether it would decide at its full width, and the Own floor a decision on it is held to.
Json band_json(const choice::Resolution& r) {
    return {{"basis", std::string(choice::resolution_basis_name(r.basis))},
            {"rms", round_to(r.rms, 4)},
            {"decides", r.decides},
            {"floor", round_to(r.floor, 4)}};
}

// The prefill estimate's measured error (choice::prefill_band_of): `rms` and `worst` only where it
// holds for this estimate (a dense model, the fast route, an Own estimate, a prompt inside the
// measured range, a generation with a row of two lab cards), else null and `why_code`. The
// generation's stated row beside it (`stated_rms`, `stated_worst`, `cards`; null without one).
Json prefill_band_json(const choice::PrefillBand& b) {
    const bool row = b.cards > 0;
    return {{"kind", b.moe ? "moe" : "dense"},
            {"prompt", b.prompt},
            {"from_prompt", b.from_prompt},
            {"to_prompt", b.to_prompt},
            {"rms", b.holds ? Json(round_to(b.stated_rms, 4)) : Json(nullptr)},
            {"worst", b.holds ? Json(round_to(b.stated_worst, 4)) : Json(nullptr)},
            {"why_code", std::string(b.why_code)},
            {"stated_rms", row ? Json(round_to(b.stated_rms, 4)) : Json(nullptr)},
            {"stated_worst", row ? Json(round_to(b.stated_worst, 4)) : Json(nullptr)},
            {"cards", b.cards}};
}

// What the estimates of one choice carry beside their numbers (#618 step 11).
struct EstimateContext {
    const choice::Resolutions* board   = nullptr; // the board's bands by basis
    const choice::AnswerScale* answers = nullptr; // nullptr: the family is not calibrated
};

Json estimates_json(const choice::Scored& s, const EstimateContext& ctx) {
    Json terms = Json::array();
    for (const choice::Term& t : s.accuracy.terms) {
        terms.push_back({{"axis", std::string(choice::axis_name(t.axis))},
                         {"value", t.value},
                         {"kld", round_to(t.kld, 5)},
                         {"measured", t.measured},
                         {"transferred", t.transferred},
                         {"source", t.source},
                         {"evidence", std::string(choice::evidence_name(t.evidence))}});
    }
    Json out = {{"own_context", s.own_context},
                {"pool_contexts", s.pool_contexts},
                {"fits", s.fits},
                {"decode_tok_s", round_to(s.speed.decode_per_stream, 1)},
                {"prefill_tok_s", round_to(s.speed.prefill, 0)},
                {"speed_transferred", s.speed.transferred},
                {"speed_basis", std::string(choice::speed_basis_name(s.speed.basis))},
                {"request_seconds", round_to(s.seconds, 3)},
                {"kld", round_to(s.accuracy.kld, 5)},
                {"kld_terms", terms},
                {"worth", round_to(s.worth, 4)}};
    // Why the speed is Transferred where a rule names it ("MoE route not queried", #766; "MoE route
    // not answered"; "MoE banks assumed", #784).
    if (!s.speed.why.empty()) { out["speed_why"] = std::string(s.speed.why); }
    // The narrower chunk the admitting plan runs, at which it is priced (#1389).
    if (s.served_chunk > 0) { out["served_chunk"] = s.served_chunk; }
    // The decision's own price: the request mix on the reference card (null without one), what it
    // rests on, and the width the resolution rule weighed it at (0: not weighed).
    const bool decided      = s.decision_seconds > 0;
    out["decision_seconds"] = decided ? Json(round_to(s.decision_seconds, 3)) : Json(nullptr);
    out["decision_basis"] =
        decided ? Json(std::string(choice::speed_basis_name(s.decision_basis))) : Json(nullptr);
    out["weighed_at"] = round_to(s.weighed_at, 4);
    // The bands of the numbers shown: decode by the board's generation and the estimate's basis,
    // prefill by its generation's measured error where that holds for it.
    Json band = Json::object();
    if (ctx.board != nullptr) {
        band["decode"] = band_json(choice::resolution_for(*ctx.board, s.speed.basis));
    }
    band["prefill"] = prefill_band_json(s.prefill_band);
    out["band"]     = band;
    // The MMLU-Pro points the quantization's KLD against Q8_0 stands for, lost against Q8_0 (the
    // calibration's quantity: not the switches' terms), on the calibrated model's own measured
    // files only; else null and why.
    std::string_view why_not;
    const auto points             = choice::answer_points(s.accuracy, ctx.answers, &why_not);
    out["answer_points_lost"]     = points ? Json(round_to(*points, 2)) : Json(nullptr);
    out["answer_points_why_code"] = std::string(why_not);
    return out;
}

Json candidate_json(const choice::Candidate& c) {
    return {{"chunk", c.chunk},
            {"kv", std::string(kv_cache_storage_name(c.kv))},
            {"ring", std::string(kv_cache_storage_name(c.ring))},
            {"state", std::string(recurrent_state_storage_name(c.state))},
            {"activations", activation_name(c.activations)}};
}

// Whether a start of `subject`, chosen for `mode`, keeps its drafter under the expert offload
// (GenerationService::price_offload): it holds itself against one without, whose cache has the
// drafter's room too.
bool start_drafts(SpeculationSubject subject, spec::Mode mode, const SpeculationAsk& ask,
                  const std::pair<spec::OffloadPrice, spec::GpuKey>& offload) {
    spec::OffloadPrice price = offload.first;
    if (const auto own = price.drafter_fraction.find(spec::mode_name(mode));
        own != price.drafter_fraction.end()) {
        price.cache_fraction = own->second;
    }
    if (!price_offload(subject, price, offload.second)) { return true; }
    const auto served = served_speculation(subject, ask.thinking, per_request_of(ask, &subject));
    return served && served->drafts();
}

} // namespace

DrafterAxis
drafter_axis(const SpeculationSubject& subject, const SpeculationAsk& ask,
             std::uint32_t concurrency,
             const std::optional<std::pair<spec::OffloadPrice, spec::GpuKey>>& offload) {
    DrafterAxis out;
    if (!subject.resolved || subject.resolved->profile.disabled) { return out; }
    const auto base = served_speculation(subject, ask.thinking, per_request_of(ask, &subject));
    const spec::Profile& profile = subject.resolved->profile;
    std::set<spec::Mode> modes;
    for (const spec::Measurement& m : profile.measurements) {
        if (m.config.enabled()) { modes.insert(m.config.mode); }
    }
    // Every drafter the target carries, the profile's or not (each kind resolved alone).
    for (const spec::ResolvedSpeculation& other : subject.resolved->other_kinds) {
        const auto drafts = spec::drafting_modes(other.profile);
        modes.insert(drafts.begin(), drafts.end());
    }
    if (profile.measurements.empty() && base && base->engine.backend != SpeculativeBackend::None) {
        modes.insert(base->menu.mode);
        // Every drafter the published profile chooses (drafting_modes: its choices and its fit
        // fallback, which drafts with another drafter where the default does not fit). The
        // profile's default mode is offered at either flag (subject_of_mode runs it where a
        // choice is another drafter's: #1330, the 27B's gb203 profile, mtp:3+head beside
        // dflash2:7 for thinking requests, offered only DFlash2 at the default flag); another
        // mode where the asked flag's choice drafts with it.
        const auto drafts = spec::drafting_modes(profile);
        modes.insert(drafts.begin(), drafts.end());
    }
    for (const spec::Mode mode : modes) {
        SpeculationSubject one = subject_of_mode(subject, mode);
        if (offload) {
            // One plain step for all of them: that of a start without a drafter.
            spec::OffloadPrice price = offload->first;
            if (price.plain_fraction > 0) { price.cache_fraction = price.plain_fraction; }
            price.plain_fraction = 0;
            price_offload(one, price, offload->second);
        }
        if (offload && !start_drafts(subject_of_mode(subject, mode), mode, ask, *offload)) {
            continue;
        }
        const spec::Profile& p = one.resolved->profile;
        // Per request or not as the server of this mode decides it (its own profile's
        // per_request_pays), which may differ from the root subject's.
        const bool per_request = per_request_of(ask, &one);
        const auto served      = served_speculation(one, ask.thinking, per_request);
        if (!served || served->engine.backend == SpeculativeBackend::None ||
            served->menu.mode != mode) {
            continue;
        }
        // The gain of the default thinking flag's choice. Per request with that choice plain
        // and the other flag's drafting (served_speculation seeds the menu with it), the gain
        // is only the other flag's requests': not weighed, so the profile's choice stands.
        // The choice is the one the Engine runs (served_choices, as served_speculation picks it):
        // where the profile's default is one the Engine cannot run, the served choice's speeds,
        // depth and joint price describe the option, never the rejected default's; a served
        // choice published without its speeds is not measured.
        const spec::Profile runs  = served_choices(p);
        const spec::Choice& own   = spec::pick(runs, ask.thinking);
        const spec::Choice& other = spec::pick(runs, !ask.thinking);
        const bool split = per_request && !own.config.enabled() && other.config.enabled();
        const spec::Choice& c = split ? other : own;
        choice::DrafterOption option;
        option.label   = served->menu.primary.config.label();
        option.drafter = c.drafter;
        option.speedup = std::max(1.0, c.speedup());
        option.measured = !split && c.tok_s > 0 && c.plain_tok_s > 0;
        option.basis   = one.resolved->basis;
        const bool thinking = split ? !ask.thinking : ask.thinking;
        // The table the server runs (served_load, as served_speculation's engine.load): without a
        // per-request choice, the primary's on every group of sections its requests decode.
        const ServedLoad table =
            served_load(p, served->menu.primary.config, per_request, ask.thinking);
        const std::vector<spec::LoadBound>& load = table.load;
        // A bounded depth's gain, measured or priced from a deeper one's as the load table prices
        // it (spec::priced_gain: a published profile lists its choices' depths alone), on the
        // sections the one-request gain is of. Where the table judges one configuration on every
        // group of sections its requests decode (spec::facts_load_one), the worst group bounds the
        // depth; the speed counted here stays the same requests' at every load.
        for (const spec::LoadBound& bound : load) {
            if (bound.depth == 0) {
                option.plain_from_streams = static_cast<std::uint32_t>(bound.lanes);
                break;
            }
            // A bound below the configuration's depth runs that depth (#303): its own measured
            // gain, not the configuration's; a bound at or above it, the configuration's.
            const std::int32_t depth = std::min(bound.depth, c.config.k);
            spec::SpecConfig at      = c.config;
            at.k                     = depth;
            const auto gain          = depth == c.config.k ? std::optional<double>(option.speedup)
                                                           : spec::priced_gain(p, at, thinking);
            // A DFlash bound's draft width is not a configuration of its own: the depth's gain at
            // one request's width stands for it (a ceiling, as the load's verify is).
            option.load.push_back({.streams  = static_cast<std::uint32_t>(bound.lanes),
                                   .speedup  = gain ? std::max(1.0, *gain) : 1.0,
                                   .depth    = static_cast<std::uint32_t>(depth),
                                   .bounded  = depth < c.config.k,
                                   .measured = gain.has_value()});
        }
        // The joint verify's price (#303): at C streams the profile runs the depth its load table
        // bounds (the configuration's below the first bound), and a round of C x (depth + 1) rows
        // costs more than one request's, R_1 / R_C of it, where the round cost prices it. A
        // DFlash bound's draft width (LoadBound::width) is not read: the facts price the drafter
        // at the engine's default width (DECISIONS 107: its block for one stream, k + 1
        // columns a stream from two).
        // The joint verify is priced at C = 2..kPricedStreams streams (Profile::joint_scale: a
        // round of C x (k + 1) rows up to kMostPricedRows). A gain nobody measured
        // (option.measured false) is not priced: the estimate does not count it.
        for (std::int32_t streams = 2; option.measured && streams <= spec::kPricedStreams;
             ++streams) {
            if (option.plain_from_streams != 0 &&
                static_cast<std::uint32_t>(streams) >= option.plain_from_streams) {
                break;
            }
            // The last bound at or below these streams, as the load table above reads it.
            std::int32_t depth = c.config.k;
            for (const spec::LoadBound& bound : load) {
                if (bound.lanes > streams) { break; }
                depth = std::min(bound.depth, c.config.k);
            }
            spec::SpecConfig at = c.config;
            at.k                = depth;
            const auto priced   = p.joint_scale.find(at.label());
            if (depth < 1 || priced == p.joint_scale.end()) { continue; }
            const auto scale = priced->second.find(streams);
            if (scale != priced->second.end()) {
                option.joint.push_back(
                    {.streams = static_cast<std::uint32_t>(streams), .scale = scale->second});
            }
        }
        out.options.push_back(std::move(option));
        out.served.push_back(*served);
        // Priced by the profile that measured this mode, as the pool rule prices a drafter.
        const HeadPrice price = load_price(drafter_priced_profile(one, mode), *served, concurrency);
        out.load_price.push_back(price.over_plain);
        out.asked_price.push_back(price.asked);
        if (base && base->engine.backend != SpeculativeBackend::None && base->menu.mode == mode) {
            out.default_drafter = out.options.size();
        }
    }
    // The profile's own drafter no longer pays under the offload: another one that does stands in.
    if (offload && out.default_drafter == 0 && !out.options.empty() && base &&
        base->engine.backend != SpeculativeBackend::None) {
        out.default_drafter = 1;
    }
    out.profile_drafter = out.default_drafter;
    // A server of several streams runs every load up to them: the drafter it gains most with over
    // those loads is its default (#1412, DECISIONS 117). RTX 3090, Qwen3.5-9B-MTP Q4_K_M, 32K x 8:
    // the profile's dflash:7+head is best at one stream (330 tok/s against mtp:4's 312) and 8-13 %
    // behind mtp:3 at 2-8 streams; priced over the loads 1, 2, 4, 8 the MTP option gains more. One
    // stream is judged the same way, over the whole mix (DECISIONS 334): the profile's choice for a
    // server that thinks rests on the corpus's thinking section alone, and runs for every request.
    const bool every_priced =
        std::all_of(out.load_price.begin(), out.load_price.end(),
                    [](const std::optional<double>& price) { return price.has_value(); });
    if (out.default_drafter != 0 && out.load_price.size() >= 2 && every_priced) {
        out.by_load = true;
        std::vector<spec::OverLoads> prices;
        for (std::size_t i = 0; i < out.load_price.size(); ++i) {
            prices.push_back({std::log(*out.load_price[i]), std::log(*out.asked_price[i])});
        }
        out.default_drafter = 1 + spec::first_over_loads(prices, out.default_drafter - 1);
    }
    return out;
}

choice::ModelFacts choice_model_of(const PlanSourceFacts& facts) {
    const runtime::PlanModelFacts m = facts.model;
    const PlanTargetShape& s        = facts.shape;
    choice::ModelFacts out;
    out.family               = m.model_type;
    out.params               = m.params;
    out.active_params        = s.active_params > 0 ? s.active_params : m.params;
    out.experts              = s.experts;
    out.experts_per_token    = s.experts_per_token;
    out.routed_expert_params = s.routed_expert_params;
    out.full_attention_width    = s.full_attention_width;
    out.full_layers             = m.full_layers;
    out.full_head_dim           = m.full_key_dim;
    out.full_kv_heads    = m.full_layers > 0 ? static_cast<double>(m.full_kv_heads_total) / m.full_layers : 0;
    out.sliding_layers   = m.sliding_layers;
    out.full_attending_layers    = m.full_attending_layers;
    out.sliding_attending_layers = m.sliding_attending_layers;
    out.sliding_head_dim = m.sliding_key_dim;
    out.sliding_kv_heads =
        m.sliding_layers > 0 ? static_cast<double>(m.sliding_kv_heads_total) / m.sliding_layers : 0;
    out.sliding_attention_width = s.sliding_attention_width;
    out.input_table_params =
        s.tied_embeddings ? 0.0 : static_cast<double>(s.vocab_size) * static_cast<double>(s.hidden_size);
    // As stored apart from the head (a tied model's converter may keep a table of its own: Gemma 4's
    // artifact holds a Q8 input table beside its Q6 head); 0 where one object serves both.
    out.input_table_bytes = static_cast<double>(s.input_table_bytes);
    out.layers            = static_cast<std::uint32_t>(s.num_hidden_layers);
    out.revisit_share     = s.revisit_share;
    out.prompt_params        = s.prompt_params;
    out.head_params       = static_cast<double>(s.vocab_size) * static_cast<double>(s.hidden_size);
    out.bf16_head_rows       = m.head_format == "bf16" ? static_cast<double>(m.rows_of_head()) : 0;
    out.decode_graph         = s.decode_graph;
    out.added_weight_kernels = s.added_weight_kernels;
    out.added_small_kernels  = s.added_small_kernels;
    out.hidden            = static_cast<double>(s.hidden_size);
    out.prompt_tail_calls = s.prompt_tail_calls;
    out.kv_bytes_per_token = [m](KvCacheStorage storage) {
        return runtime::plan_kv_bytes_per_token(m, storage);
    };
    if (m.state.indexer_dense_keys != 0) {
        out.selected_keys         = m.state.indexer_dense_keys;
        out.index_bytes_per_token = 2.0 * m.state.indexer_width * m.full_layers; // BF16 keys
    }
    if (m.sliding_layers != 0) {
        out.ring_bytes_per_token = [m](KvCacheStorage storage) {
            return runtime::plan_ring_bytes_per_token(m, storage);
        };
        out.window = m.window;
    }
    if (m.recurrent_layers != 0) {
        out.state_bytes = [m](RecurrentStateStorage storage) {
            return runtime::plan_state_bytes(m, storage);
        };
    }
    for (const runtime::PlanLinear& l : m.linears) {
        out.linears.push_back({l.n, l.k, l.per_token, l.expert, l.gated, l.format});
    }
    out.recurrent_state_elements = static_cast<double>(m.recurrent_state_elements);
    // The Qwen 3.5 families' Gated DeltaNet state takes --state-dtype, and so does Qwen4's (a GDN
    // hybrid on the same executor: its state is Qwen 3.5's, models::StateFamily::Qwen4, and its
    // default FP16, plan_dry_run.cpp kFamilyStorage); Nemotron-H keeps FP32.
    out.recurrent = m.recurrent_layers != 0 && (m.model_type.rfind("qwen3_5", 0) == 0 ||
                                                m.state.family == models::StateFamily::Qwen4);
    // FP8 sliding rings: Gemma 4 and the dense decoders (types.h sliding_kv_cache).
    out.fp8_ring = m.model_type == "gemma4_text" || m.model_type == "dense_decoder";
    return out;
}

choice::CardFacts choice_card_of(const spec::GpuKey& gpu) {
    choice::CardFacts out;
    out.major            = gpu.compute_capability / 10;
    out.minor            = gpu.compute_capability % 10;
    out.sms              = gpu.sms;
    out.clock_hz         = gpu.sm_clock_khz * 1e3;
    out.dram_bytes_per_s = gpu.dram_gbps * 1e9;
    out.l2_bytes         = gpu.l2_bytes;
    out.fp4              = gpu.nvfp4;
    return out;
}

namespace {

// The op's stage kernel (ops/moe MoeStageKernel, as the registered query hands it on) as the
// choice's table names it.
choice::ExpertKernel expert_kernel_of(runtime::PlanExpertKernel kernel) noexcept {
    switch (kernel) {
    case runtime::PlanExpertKernel::Unknown:
        return choice::ExpertKernel::Unknown;
    case runtime::PlanExpertKernel::R8:
        return choice::ExpertKernel::R8;
    case runtime::PlanExpertKernel::RegisterMma:
        return choice::ExpertKernel::RegisterMma;
    case runtime::PlanExpertKernel::W4a8:
        return choice::ExpertKernel::W4a8;
    case runtime::PlanExpertKernel::VoltaHmma:
        return choice::ExpertKernel::VoltaHmma;
    }
    return choice::ExpertKernel::Unknown;
}

} // namespace

void with_moe_routes(choice::ModelFacts& model, const PlanSourceFacts& facts,
                     const runtime::PlanDeviceFacts& device) {
    const runtime::PlanMoeRouteQuery& query = runtime::plan_moe_route_query();
    // No query registered (ninferno-ui, #766), or an MoE whose facts list no routed layers (#799:
    // a hub row priced from another quantization's header, a split GGUF part without expert
    // banks, a --plan-weight-bytes estimate): nobody asks which kernels its banks run on, so the
    // MoE step's estimate says it was not asked.
    model.moe_route_unqueried = model.moe() && (!query || facts.model.expert_layers.empty());
    if (!query || !model.moe() || facts.model.expert_layers.empty()) { return; }
    // What the query reads of the model: its routed layers and their geometry.
    runtime::PlanModelFacts layers;
    layers.experts       = facts.model.experts;
    layers.experts_used  = facts.model.experts_used;
    layers.hidden        = facts.model.hidden;
    layers.expert_layers = facts.model.expert_layers;

    struct Answers {
        std::mutex mutex;
        std::map<std::pair<std::uint32_t, ActivationMode>, std::vector<choice::MoeStepRoute>> at;
    };

    auto answers     = std::make_shared<Answers>();
    model.moe_routes = [query, layers = std::move(layers), device,
                        answers](std::uint32_t rows, ActivationMode activations) {
        const std::lock_guard<std::mutex> lock(answers->mutex);
        if (const auto it = answers->at.find({rows, activations}); it != answers->at.end()) {
            return it->second;
        }
        std::vector<choice::MoeStepRoute> out;
        for (const runtime::PlanExpertLayers& kind : layers.expert_layers) {
            choice::MoeStepRoute step;
            step.share = static_cast<double>(kind.bytes);
            if (const auto route = query(device, layers, kind, rows, activations)) {
                step.gate_up = expert_kernel_of(route->gate_up);
                step.down    = expert_kernel_of(route->down);
            }
            const auto same =
                std::find_if(out.begin(), out.end(), [&](const choice::MoeStepRoute& s) {
                    return s.gate_up == step.gate_up && s.down == step.down;
                });
            if (same != out.end()) {
                same->share += step.share;
            } else {
                out.push_back(step);
            }
        }
        answers->at.emplace(std::pair{rows, activations}, out);
        return out;
    };
}

namespace {

choice::PrefillKernel prefill_kernel_of(runtime::PlanPrefillKernel kernel) {
    switch (kernel) {
    case runtime::PlanPrefillKernel::Unknown:
        return choice::PrefillKernel::Unknown;
    case runtime::PlanPrefillKernel::Mmq:
        return choice::PrefillKernel::Mmq;
    case runtime::PlanPrefillKernel::W4a8:
        return choice::PrefillKernel::W4a8;
    case runtime::PlanPrefillKernel::OtherA8:
        return choice::PrefillKernel::OtherA8;
    case runtime::PlanPrefillKernel::A16:
        return choice::PrefillKernel::A16;
    case runtime::PlanPrefillKernel::Wide:
        return choice::PrefillKernel::Wide;
    }
    return choice::PrefillKernel::Unknown;
}

} // namespace

void with_prefill_routes(choice::ModelFacts& model, const runtime::PlanDeviceFacts& device) {
    const runtime::PlanPrefillRouteQuery& query = runtime::plan_prefill_route_query();
    if (!query || device.compute_capability == 0) { return; }
    using Key = std::tuple<std::string, double, double, bool, std::uint32_t, ActivationMode>;

    struct Answers {
        std::mutex mutex;
        std::map<Key, choice::PrefillKernel> at;
    };

    auto answers         = std::make_shared<Answers>();
    model.prefill_routes = [query, device, answers](const choice::LinearShape& l,
                                                    std::uint32_t tokens,
                                                    ActivationMode activations) {
        const Key key{l.format, l.n, l.k, l.gated, tokens, activations};
        const std::lock_guard<std::mutex> lock(answers->mutex);
        if (const auto it = answers->at.find(key); it != answers->at.end()) { return it->second; }
        const choice::PrefillKernel kernel =
            prefill_kernel_of(query(device, l.format, l.n, l.k, l.gated, tokens, activations));
        answers->at.emplace(key, kernel);
        return kernel;
    };
}

DryRunInputs inputs_with(const DryRunInputs& inputs, const choice::Candidate& c) {
    DryRunInputs out                        = inputs;
    out.options.kv_cache                    = c.kv;
    out.options.kv_cache_automatic          = false;
    out.options.sliding_kv_cache            = c.ring;
    out.options.recurrent_state             = c.state;
    out.options.recurrent_state_automatic   = false;
    out.options.activations                 = c.activations;
    out.options.prefill_chunk               = c.chunk; // the widest: the ladder may narrow it
    out.options.prefill_chunk_narrowed_from = 0;
    return out;
}

namespace {

// The weight class of formats as the facts spell them (artifact::format_name; a spelling the table
// does not name, a GGUF type the converter does not keep, is Other), else, where the facts name
// none (a hub row), the label's (choice::label_formats).
choice::WeightClass weight_class_of(const std::vector<std::string>& formats,
                                    const std::string& label) {
    if (formats.empty()) { return choice::label_class(label); }
    std::vector<QType> read;
    for (const std::string& f : formats) {
        const std::optional<QType> q = find_format(f);
        if (!q) { return choice::WeightClass::Other; }
        read.push_back(*q);
    }
    return choice::weight_class_of(read);
}

// A site of the format may take 8-bit activations: its codes widen to int8 (int8_input: every
// GGUF block format but the ternary TQ1_0 / TQ2_0 and the two-bit Q1_0 / Q2_0, which keep BF16
// activations), or it is an encoded FP8, MXFP4 or NVFP4 site (convert::encoded_matrix_format; an
// NVFP4 file routes apart, QuantOption::nvfp4).
bool a8_input(QType q) noexcept {
    return format_facts(q).int8_input ||
           convert::encoded_matrix_format(q) != convert::MatrixFormat::Auto;
}

// Why a start refuses --expert-offload for the model: "" when its loader keeps the experts in host
// memory, or the option is off.
std::string offload_refusal(const PlanSourceFacts& facts, const EngineOptions& options) {
    const std::string& type = facts.model.model_type;
    if (options.expert_offload == ExpertOffload::Off || type.empty()) { return ""; }
    if (!runtime::expert_offload_family(type)) { return runtime::expert_offload_refusal(type); }
    const bool dense = facts.model.known() && facts.model.experts == 0 && facts.shape.experts == 0;
    return std::string(dense ? runtime::kNoRoutedExperts : "");
}

} // namespace

namespace {

// One request's plain decode at the short prompt of DECISIONS 73, by its chunk.
std::function<std::optional<choice::Speed>(std::uint32_t chunk)>
one_stream_of(const PlanSourceFacts& facts, const runtime::PlanDeviceFacts& device,
              const spec::GpuKey& gpu, const choice::Candidate& storages) {
    choice::ModelFacts model = choice_model_of(facts);
    with_moe_routes(model, facts, device);
    with_prefill_routes(model, device);
    choice::Candidate base = storages;
    base.drafter           = 0;
    return [model = std::move(model), card = choice_card_of(gpu), quant = quant_option_of(facts),
            base](std::uint32_t chunk) -> std::optional<choice::Speed> {
        if (chunk == 0) { return std::nullopt; }
        choice::Candidate plain    = base;
        plain.chunk                = chunk;
        const std::uint32_t prompt = choice::kRequestPrompt;
        const choice::Speed speed  = choice::speed_of(model, card, quant, plain, 1,
                                                      prompt + choice::kRequestAnswer / 2.0, prompt);
        if (!(speed.prefill > 0) || !(speed.decode_per_stream > 0)) { return std::nullopt; }
        return speed;
    };
}

} // namespace

std::function<std::optional<double>(std::uint32_t chunk)>
prefill_token_price_of(const PlanSourceFacts& facts, const runtime::PlanDeviceFacts& device,
                       const spec::GpuKey& gpu, const choice::Candidate& storages) {
    return [speed_at = one_stream_of(facts, device, gpu, storages)](
               std::uint32_t chunk) -> std::optional<double> {
        const auto speed = speed_at(chunk);
        if (!speed) { return std::nullopt; }
        return speed->decode_per_stream / speed->prefill;
    };
}

double prompt_rate_of(const PlanSourceFacts& facts, const runtime::PlanDeviceFacts& device,
                      const spec::GpuKey& gpu, const EngineOptions& options) {
    const auto speed = one_stream_of(facts, device, gpu,
                                     candidate_storages_of(facts, options, gpu.compute_capability))(
        options.prefill_chunk);
    return speed ? speed->prefill : 0;
}

choice::Candidate candidate_storages_of(const PlanSourceFacts& facts,
                                        const ninferno::EngineOptions& options,
                                        int compute_capability) {
    choice::Candidate c;
    c.activations     = options.activations;
    c.ring            = options.sliding_kv_cache;
    const auto family = runtime::plan_family_storage(facts.model.model_type, compute_capability,
                                                     options.activations);
    c.kv              = options.kv_cache_automatic && family ? family->kv : options.kv_cache;
    c.state           = !options.recurrent_state_automatic ? options.recurrent_state
                        : options.activations == ActivationMode::Exact || !family
                            ? RecurrentStateStorage::FP32
                            : family->recurrent;
    return c;
}

choice::QuantOption quant_option_of(const PlanSourceFacts& facts, const std::string& asked) {
    const std::string label = asked.empty() ? facts.shape.quant_label : asked;
    choice::QuantOption quant;
    quant.label = label.empty() ? "the model's weights" : label;
    // The files the facts were read at (a hub row's own: row_facts): a label's accuracy point is
    // their measurement only if they are the files measured (#299).
    quant.files = facts.shape.weights;
    // The target's weights: the model's own DFlash drafter (an artifact's dflash component) is
    // the drafter's, priced by its round, and the proposal head (proposal/*) the drafters' (read in
    // their place of the full head, never by a decode step); the bits over the elements the same
    // bytes hold (a GGUF's tensor table, an artifact's tensors: one measure on both paths), a host
    // table in neither.
    const std::uint64_t aside = facts.model.own_drafter_bytes + facts.model.proposal_bytes;
    const std::uint64_t target =
        facts.model.weight_bytes > aside ? facts.model.weight_bytes - aside : facts.model.weight_bytes;
    const std::uint64_t table = facts.model.host_table_bytes;
    quant.bits_per_weight =
        facts.model.bits_per_weight(static_cast<double>(target > table ? target - table : target));
    // What one token's decode step reads: the trunk, not the MTP layers (read by an MTP round
    // only, which the drafter's gain prices), nor a host table (Qwen4's engram, 11.5 GB and up:
    // a token gathers 16 rows of it, ~1 KB, wherever the plan places it; PlanModelFacts::
    // host_table_bytes).
    const std::uint64_t unread = facts.model.mtp_bytes + facts.model.host_table_bytes;
    quant.weight_bytes         = static_cast<double>(target > unread ? target - unread : target);
    quant.routed_expert_bytes = static_cast<double>(facts.model.routed_expert_bytes);
    static_assert(static_cast<int>(runtime::ExpertPrefill::Mxfp4) == static_cast<int>(choice::ExpertBanks::Mxfp4));
    quant.expert_banks        = static_cast<choice::ExpertBanks>(facts.model.expert_prefill);
    quant.expert_banks_int8    = static_cast<choice::ExpertBanks>(facts.model.expert_prefill_int8);
    quant.expert_banks_assumed = facts.model.expert_prefill_assumed;
    quant.rest_weights         = weight_class_of(facts.shape.rest_layer_formats, label);
    // The weight class: the file's own layers' formats where known (a hub row's from its own
    // table only: row_facts; the vocabulary's apart), else the label (a row not read).
    quant.weights = weight_class_of(facts.shape.layer_formats, label);
    // The routes of the encodings the file holds (its weight_formats): NVFP4's where it holds
    // NVFP4, an int8 route where any format may take 8-bit activations (a8_input). A spelling the
    // table does not name (a GGUF type the converter does not keep) is not known to keep BF16 ones.
    const auto& formats = facts.shape.weight_formats;
    bool a8             = false;
    quant.nvfp4         = false;
    for (const std::string& f : formats) {
        const std::optional<QType> q = find_format(f);
        quant.nvfp4                  = quant.nvfp4 || q == QType::NVFP4;
        a8                           = a8 || !q || a8_input(*q);
    }
    quant.int8_route = formats.empty() || a8;
    // A quantization named by its listing's label whose formats were not read (a hub row without
    // its own table: row_facts gives it none of another file's) takes its routes from the formats
    // the label names (choice::label_formats; none named: an int8 route); one whose header was
    // read, and an artifact's recorded source, keep the routes of the encodings they hold (#811).
    if (!asked.empty() && formats.empty()) {
        const std::optional<std::set<QType>> named = choice::label_formats(label);
        quant.nvfp4                                = named && named->count(QType::NVFP4) > 0;
        quant.int8_route = !named || std::any_of(named->begin(), named->end(), a8_input);
    }
    return quant;
}

std::optional<double> start_seconds(const PlanSourceFacts& facts, const DryRunInputs& inputs,
                                    const PlannedSpeculation& planned, const std::string& label) {
    const runtime::DryRunRung* const rung = planned.plan.chosen();
    if (rung == nullptr || inputs.subject == nullptr || !inputs.subject->resolved) {
        return std::nullopt;
    }
    const auto streams =
        static_cast<std::int32_t>(std::max<std::uint32_t>(inputs.options.max_concurrency, 1));
    // Its drafter's rate at the requests asked for, over plain decode's with every expert held.
    spec::OffloadPrice price{.cache_fraction = 1, .plain_fraction = 1, .streams = streams};
    const auto offload = offload_price_of(facts, inputs);
    if (offload) { price = offload->first; }
    const SpeculativeBackend backend = planned.speculation.engine.backend;
    const bool drafts                = backend != SpeculativeBackend::None;
    const spec::Mode mode            = backend == SpeculativeBackend::Mtp ? spec::Mode::Mtp
                                       : backend == SpeculativeBackend::DFlash2 ? spec::Mode::DFlash2
                                                                                : spec::Mode::DFlash;
    const SpeculationSubject subject =
        drafts ? subject_of_mode(*inputs.subject, mode) : *inputs.subject;
    const spec::RoundFacts* const rounds = subject.resolved->facts ? &*subject.resolved->facts
                                           : subject.resolved->planned_facts
                                               ? &*subject.resolved->planned_facts
                                               : nullptr;
    if (rounds == nullptr) { return std::nullopt; }
    if (const auto own = price.drafter_fraction.find(spec::mode_name(mode));
        drafts && own != price.drafter_fraction.end()) {
        price.cache_fraction = own->second;
    }
    spec::SelectOptions options;
    options.portable_within = 0;
    options.served          = subject.support;
    const spec::CardRates rates = spec::card_rates(inputs.gpu);
    const auto rate =
        spec::start_rate(subject.resolved->profile, *rounds, rates, price, drafts, options);
    // A plain step of these requests by the price that rounds have, which servers under load are
    // held against (tests/test_spec_step_exam.cpp). The choice's estimate ranks the formats of one
    // model; beside the same servers it is 20 % short to 28 % long (#2599).
    const auto step = spec::StepPrices(*rounds, rates).plain(streams);
    if (!rate || !step) { return std::nullopt; }

    choice::ModelFacts model = choice_model_of(facts);
    with_moe_routes(model, facts, inputs.device);
    with_prefill_routes(model, inputs.device);
    const choice::CardFacts card = choice_card_of(inputs.gpu);
    const auto quant             = quant_option_of(facts, label);
    choice::Candidate plain =
        candidate_storages_of(facts, inputs.options, inputs.gpu.compute_capability);
    plain.kv      = planned.plan.kv_cache;
    plain.state   = planned.plan.recurrent;
    plain.drafter = 0;
    plain.chunk   = rung->rung.prefill_chunk;
    choice::Task task;
    task.concurrency = static_cast<std::uint32_t>(streams);
    task.contexts    = {inputs.options.max_context_automatic ? runtime::kExpertOffloadContext
                                                             : inputs.options.max_context};
    // A prompt call routes to nearly every expert and waits for those the cache lacks: by 66 ms a
    // call on an RTX 4070 Ti and 143 on a 4060 Ti, where their copies take 67 and 150 (#2599).
    const double held   = drafts ? price.cache_fraction : price.plain_fraction;
    const double copies = offload
                              ? (1 - held) * static_cast<double>(facts.model.routed_expert_bytes) /
                                    price.link_bytes_per_s
                              : 0;
    const auto seconds  = [&](std::uint32_t prompt) {
        const double all = choice::single_request_seconds(model, card, quant, plain, task, prompt);
        const auto estimated = [&](double context) {
            return 1 /
                   choice::speed_of(model, card, quant, plain, task.concurrency, context, prompt)
                       .decode_per_stream;
        };
        // Those servers had short contexts: what the keys of this one add is the estimate's.
        const double deep    = estimated(prompt + task.answer / 2.0);
        const double token   = *step + deep - estimated(task.answer / 2.0);
        const double calls   = std::ceil(static_cast<double>(prompt) / plain.chunk);
        const double prompts = all - task.answer * deep + calls * copies;
        return prompts + task.answer * token / *rate;
    };
    double out = std::log(seconds(task.prompt));
    if (const std::uint32_t prompt = task.long_prompt(); prompt != 0) {
        out = (out * choice::kMixShortRequests +
               std::log(seconds(prompt)) * choice::kMixLongRequests) /
              (choice::kMixShortRequests + choice::kMixLongRequests);
    }
    return std::isfinite(out) ? std::optional(std::exp(out)) : std::nullopt;
}

bool holds_one_request(const runtime::PlanRung& rung, const runtime::RequestNeed& need,
                       bool automatic_context) noexcept {
    return rung.max_context >= (automatic_context
                                    ? std::min(need.context, runtime::kExpertOffloadLaneTokens)
                                    : need.context);
}

StartPlan start_plan(const PlanSourceFacts& facts, const DryRunInputs& inputs,
                     PlannedSpeculation planned, const std::string& label) {
    const runtime::DryRunPlan& plan = planned.plan;
    StartPlan out;
    out.concurrency = std::max<std::uint32_t>(inputs.options.max_concurrency, 1);
    if (const runtime::DryRunRung* const chosen = plan.chosen()) {
        out.fits = true;
        out.rung = chosen->rung;
        const auto need    = runtime::request_need(plan.axes, runtime::kWholeModelLaneTokens);
        out.holds_requests = need.held_by(chosen->rung);
        out.holds_one = holds_one_request(chosen->rung, need, inputs.options.max_context_automatic);
        out.need_pages     = need.kv_pages;
    }
    if (plan.expert_cache_mib) {
        const std::uint64_t routed =
            facts.model.routed_expert_bytes + facts.model.mtp_routed_expert_bytes;
        out.every_expert_held = (std::uint64_t{*plan.expert_cache_mib} << 20) >= routed;
        if (plan.expert_file_layers == 0) { out.pinned_expert_bytes = plan.expert_pinned_bytes; }
    }
    out.seconds = [&facts, inputs, planned = std::move(planned), label] {
        return start_seconds(facts, inputs, planned, label);
    };
    return out;
}

StartPlan start_at_least_memory(const PlanSourceFacts& facts, const DryRunInputs& inputs,
                                const ChoicePins& pins) {
    DryRunInputs least = inputs;
    EngineOptions& o   = least.options;
    if (!pins.kv) {
        o.kv_cache           = KvCacheStorage::BFloat16;
        o.kv_cache_automatic = false;
        const auto bytes     = [&](KvCacheStorage kv) {
            return runtime::plan_kv_bytes_per_token(facts.model, kv);
        };
        for (const KvOption& kv : kv_options(facts, inputs.device.compute_capability)) {
            if (kv.allowed && bytes(kv.codec) < bytes(o.kv_cache)) { o.kv_cache = kv.codec; }
        }
    }
    if (!pins.ring && runtime::plan_ring_bytes_per_token(facts.model, o.kv_cache) != 0) {
        o.sliding_kv_cache = o.kv_cache;
    }
    if (!pins.state) {
        o.recurrent_state           = RecurrentStateStorage::BF16;
        o.recurrent_state_automatic = false;
    }
    if (inputs.ask.automatic) {
        least.ask.automatic          = false;
        least.ask.depth_from_profile = false;
        least.ask.given              = {};
        o.speculative                = {};
    }
    PlannedSpeculation planned = plan_model(facts, least);
    const bool known           = planned.plan.planned;
    StartPlan out              = start_plan(facts, least, std::move(planned), {});
    if (!known) { out.fits = out.holds_requests = true; } // nothing is said against it
    return out;
}

namespace {

// The words of a start that keeps the experts in system RAM by itself; "" where it would not.
std::string offload_words(const StartPlan& offloaded, const std::string& why) {
    if (!offloaded.fits || offloaded.pinned_expert_bytes == 0 || offloaded.every_expert_held) {
        return "";
    }
    char pinned[64];
    std::snprintf(pinned, sizeof pinned, "%.1f GiB of experts in pinned system RAM",
                  static_cast<double>(offloaded.pinned_expert_bytes) / 1073741824.0);
    return std::string(pinned) + " and the most used on the card, as --expert-offload auto: " + why;
}

} // namespace

std::string offload_for_room(const StartPlan& least, const StartPlan& offloaded,
                             const std::function<StartPlan()>& whole) {
    if (!least.fits) { return offload_words(offloaded, "the whole model does not fit"); }
    if (least.holds_requests ||
        (!offloaded.holds_requests && offloaded.rung.kv_pages <= least.rung.kv_pages)) {
        return "";
    }
    const std::string words = offload_words(
        offloaded, "the whole model leaves the requests too little context, at most " +
                       runtime::describe_plan_rung(least.rung, least.concurrency));
    if (words.empty() || !least.holds_one) { return words; }
    const StartPlan own = whole();
    const auto alone    = own.fits && own.seconds ? own.seconds() : std::nullopt;
    const auto other    = alone && offloaded.seconds ? offloaded.seconds() : std::nullopt;
    const auto held     = std::min<std::uint64_t>(offloaded.rung.kv_pages, least.need_pages);
    const double more   = static_cast<double>(held) / least.rung.kv_pages;
    return other && *other > *alone * std::max(1.0, more) ? "" : words;
}

std::string offload_for_price(const StartPlan& whole, const StartPlan& offloaded) {
    // How much faster the offload is to be priced (log): of starts served both ways, the price of
    // one against the other was up to 16 % too good for the offload (DECISIONS 469, #2599).
    constexpr double kOffloadPriceMargin = 0.2;
    if (!whole.fits) { return offload_words(offloaded, "the whole model does not fit"); }
    const auto alone = whole.seconds ? whole.seconds() : std::nullopt;
    const auto other = alone && offloaded.seconds ? offloaded.seconds() : std::nullopt;
    if (!other || std::log(*alone / *other) <= kOffloadPriceMargin) { return ""; }
    char why[96];
    std::snprintf(why, sizeof why,
                  "the requests are priced faster so, %.2f s for the mix against %.2f", *other,
                  *alone);
    return offload_words(offloaded, why);
}

std::optional<ServedChoice> choose_at_weights(const PlanSourceFacts& facts,
                                              const DryRunInputs& weighed, const ChoicePins& pins,
                                              const std::string& label, OwnContext memory,
                                              bool row_tier) {
    if (!facts.model.known()) { return std::nullopt; }
    // Its candidates' dry runs lay out many rungs alike: one memo of their arenas (#1505).
    const runtime::ScopedPlanWorkspaceMemo memo;
    const runtime::ScopedPlanProbe probe; // its plans say what a candidate holds
    // The KV codec, activations and state change the output bytes: the choice reads an idle card of
    // the device's class, never the free memory now (another process's share); the start's ladder
    // still takes the rung the free memory allows (docs/maintainer/deterministic-decisions.md).
    DryRunInputs inputs = weighed;
    std::optional<SpeculationSubject> bounded;
    if (inputs.subject != nullptr) {
        bounded = subject_by_memory(*inputs.subject, facts.model, inputs.device, inputs.options,
                                    inputs.ask, inputs.drafter_bytes, inputs.drafter_state);
        if (bounded) { inputs.subject = &*bounded; }
    }
    DryRunInputs idle  = inputs;
    idle.device.free_bytes.reset();
    // A ceiling on one request (--max-context-cap) ends the steps below. What a candidate holds is
    // planned without it: a drafter is weighed by the pool it leaves, the same under any ceiling.
    if (idle.options.max_context_automatic) { idle.options.max_context = 0; }
    ServedChoice out;
    choice::ModelFacts model       = choice_model_of(facts);
    with_moe_routes(model, facts, inputs.device);
    with_prefill_routes(model, inputs.device);
    const choice::CardFacts card   = choice_card_of(inputs.gpu);
    const choice::QuantOption quant = quant_option_of(facts, label);
    out.quant = quant;
    out.family                      = model.family;
    out.quant_authority             = choice::quant_authority(model, quant);

    choice::Pins p;
    // The drafter: an axis of the choice where the subject's profile offers one; --spec given pins
    // it (none: plain decode; a backend the axis offers: that option).
    DrafterAxis axis;
    if (inputs.subject != nullptr) {
        axis = drafter_axis(*inputs.subject, inputs.ask,
                            std::max<std::uint32_t>(inputs.options.max_concurrency, 1),
                            offload_price_of(facts, idle));
    }
    if (!axis.options.empty() && !inputs.ask.automatic) {
        std::optional<std::size_t> pinned;
        if (inputs.ask.given.backend == SpeculativeBackend::None) { pinned = 0; }
        for (std::size_t i = 0; i < axis.served.size(); ++i) {
            if (axis.served[i].engine.backend == inputs.ask.given.backend) { pinned = i + 1; }
        }
        if (pinned) {
            p.drafter = pinned;
        } else {
            axis = {}; // a speculation the axis does not offer: planned as given, not chosen
        }
    }
    model.drafters       = axis.options;
    model.default_drafter = axis.default_drafter;
    if (axis.by_load) {
        for (const auto& price : axis.load_price) { model.drafter_load_price.push_back(*price); }
        for (const auto& price : axis.asked_price) { model.drafter_asked_price.push_back(*price); }
    }
    const EngineOptions& o = inputs.options;
    if (pins.kv) { p.kv = o.kv_cache; }
    if (pins.activations) { p.activations = o.activations; }
    if (pins.state) { p.state = o.recurrent_state; }
    if (pins.ring) { p.ring = o.sliding_kv_cache; }
    if (pins.chunk) { p.chunk = o.prefill_chunk; }

    out.task.concurrency = std::max<std::uint32_t>(o.max_concurrency, 1);
    const runtime::QuantAsk ask = quant_ask_of(inputs, facts.model.native_context);
    const std::vector<std::uint32_t> steps = runtime::quant_own_targets(ask);
    static_assert(std::end(choice::kNarrowChunks)[-1] == runtime::kNarrowestAutomaticPrefillChunk);
    // Own contexts cached by what changes the memory (the KV codec, ring, state, chunk, drafter).
    std::vector<std::pair<choice::Candidate, choice::OwnContext>> seen;
    std::function<choice::OwnContext(const choice::Candidate&)> cached_own;
    // A drafter that holds no context of its own where its candidate without it holds the asked
    // (explicit) one: planned again as the start plans it, --spec auto at its mode, the pool rule
    // pricing its pool of fewer whole contexts against plain decode's over the mix (DECISIONS 73).
    // Where that plan serves the drafter on a fitting rung, the pool rule kept it: the choice
    // admits it at the asked context (#1349: RTX 4070, Qwen3.5-9B at 32K x 8, dflash:7 in 4 of 8
    // contexts, 180 tok/s a request against plain decode's 86), and its worth prices the chunk
    // that rung runs. A survival rung is such a rung (#1389, #1459: RTX 4070 Ti, Qwen3.6-35B-A3B
    // UD-IQ2_XXS at 32K x 1, dflash:3 started explicitly at 320 tok/s against the plain decode the
    // choice kept at 215), and so is one stream's plan, which has no automatic pool: the context
    // is its own.
    const auto pool_kept = [&](const choice::Candidate& c) -> choice::OwnContext {
        if (c.drafter == 0 || c.drafter > axis.served.size() || inputs.subject == nullptr ||
            !inputs.ask.automatic || inputs.options.max_context_automatic ||
            inputs.options.max_context == 0) {
            return {};
        }
        choice::Candidate bare      = c;
        bare.drafter                = 0;
        const std::uint32_t context = inputs.options.max_context;
        if (cached_own(bare).tokens < context) { return {}; }
        const SpeculativeBackend backend = axis.served[c.drafter - 1].engine.backend;
        const spec::Mode mode            = backend == SpeculativeBackend::Mtp ? spec::Mode::Mtp
                                           : backend == SpeculativeBackend::DFlash ? spec::Mode::DFlash
                                           : backend == SpeculativeBackend::DFlash2 ? spec::Mode::DFlash2
                                                                                    : spec::Mode::None;
        if (mode == spec::Mode::None) { return {}; }
        DryRunInputs again               = inputs_with(idle, c);
        const SpeculationSubject at_mode = subject_of_mode(*inputs.subject, mode);
        again.subject                    = &at_mode;
        const PlannedSpeculation planned = plan_model(facts, again);
        const runtime::DryRunRung* rung  = planned.plan.chosen();
        if (planned.speculation.engine.backend != backend || !planned.plan.fits ||
            rung == nullptr || rung->rung.max_context < context) {
            return {};
        }
        const std::uint32_t contexts = pool_whole_contexts(planned.plan, again.options);
        // One stream has no automatic pool: the rung's context is its own. Several without one
        // (an explicit --kv-capacity) are not the pool rule's to keep.
        const bool one = again.options.max_concurrency <= 1;
        if (contexts == 0 && !one) { return {}; }
        // The quantization rule's row (choose_at_weights): only an automatic pool above the floor
        // quality admits the drafter there, as before DECISIONS 116, so the rule's tiers do not
        // move for a drafter only the start admits.
        if (row_tier && (contexts == 0 || rung->rung.survival)) { return {}; }
        choice::OwnContext held(contexts == 0 ? rung->rung.max_context : 0);
        held.pool_contexts = contexts;
        held.pool_context  = contexts == 0 ? 0 : context;
        held.chunk         = rung->rung.prefill_chunk;
        held.ring_pages    = rung->rung.ring_pages;
        return held;
    };
    const auto own = [&](const choice::Candidate& c) -> choice::OwnContext {
        if (memory == OwnContext::Unbounded) { return std::numeric_limits<std::uint32_t>::max(); }
        DryRunInputs pinned = inputs_with(idle, c);
        // The candidate's drafter planned as given: its weights and state in the memory. An
        // explicit --spec pins its option and is planned with its own settings (depth, head).
        if (!axis.options.empty() && inputs.ask.automatic) {
            pinned.ask.automatic          = false;
            pinned.ask.depth_from_profile = false;
            pinned.ask.given = c.drafter > 0 ? axis.served[c.drafter - 1].engine : SpeculativeOptions{};
            pinned.options.speculative = pinned.ask.given;
        }
        const bool pool_pinned = shares_pinned_pool(o);
        if (memory == OwnContext::Steps && !pool_pinned) {
            // The first of Auto's steps it holds of its own (steps are tried longest first).
            for (const std::uint32_t step : steps) {
                if (holds_own_context(facts, pinned, step)) { return step; }
            }
            return pool_kept(c); // the quant axis weighs the drafter the Exact choice admits
        }
        const PlannedSpeculation planned = plan_model(facts, pinned);
        const runtime::DryRunRung* rung  = planned.plan.chosen();
        // Beside a pinned pool a candidate holds what one request may take of it, the same for all
        // whose plan fits: the worth is between those (DECISIONS 188).
        const std::uint32_t tokens = !pool_pinned ? own_context_of(facts, pinned, planned)
                                     : rung != nullptr && !rung->rung.survival
                                         ? rung->rung.max_context
                                         : 0;
        if (tokens != 0) {
            choice::OwnContext held(tokens);
            // The start's own plan, under its automatic context: what one request may take.
            if (rung != nullptr) {
                held.longest    = rung->rung.max_context;
                held.ring_pages = rung->rung.ring_pages;
            }
            return held;
        }
        choice::OwnContext kept = pool_kept(c);
        // Nothing of its own, no pool the rule keeps: the survival rung its plan serves, which the
        // choice reads only where no candidate holds the asked context (#1599).
        if (kept.pool_contexts == 0 && kept.tokens == 0 && planned.plan.fits && rung != nullptr) {
            kept.survival = rung->rung.max_context;
            // Its narrower chunk prices its prefill, as pool_kept's does (Codex on #1603).
            kept.chunk      = rung->rung.prefill_chunk;
            kept.ring_pages = rung->rung.ring_pages;
        }
        return kept;
    };
    cached_own = [&](const choice::Candidate& c) -> choice::OwnContext {
        for (const auto& [k, v] : seen) {
            if (k.kv == c.kv && k.ring == c.ring && k.state == c.state && k.chunk == c.chunk &&
                k.drafter == c.drafter) {
                return v;
            }
        }
        const choice::OwnContext v = own(c);
        seen.emplace_back(c, v);
        return v;
    };
    const choice::OwnContextFn cached = cached_own;
    // The family's automatic KV codec on this card (the default where the generation's constants
    // do not decide).
    const auto storage =
        runtime::plan_family_storage(facts.model.model_type, inputs.device.compute_capability,
                                     p.activations.value_or(ActivationMode::Fast));
    const choice::Allowed allowed =
        choice::allowed_axes(model, storage ? storage->kv : KvCacheStorage::BFloat16);
    out.task.contexts       = steps;
    out.task.first_step     = row_tier;
    out.task.pool_pinned    = shares_pinned_pool(o);
    out.allowed_activations = allowed.activations;
    out.kv_options          = kv_options(facts, inputs.device.compute_capability);
    // A mode the family does not run (int8 outside Qwen): the start refuses it, so there is no
    // choice to make at it.
    if (p.activations && std::find(allowed.activations.begin(), allowed.activations.end(),
                                   *p.activations) == allowed.activations.end()) {
        out.choice.why      = activation_refusal(facts, *p.activations);
        out.choice.why_code = "activations_not_run";
        return out;
    }
    // An explicit --spec the model's Engine family does not run: the start refuses it, likewise.
    if (std::string why = spec_refusal(facts, inputs.ask); !why.empty()) {
        out.choice.why      = std::move(why);
        out.choice.why_code = "spec_not_run";
        return out;
    }
    // A KV codec pinned that the model does not take: the start refuses it, likewise.
    if (p.kv) {
        if (std::string why = kv_refusal(facts, *p.kv); !why.empty()) {
            out.choice.why      = std::move(why);
            out.choice.why_code = "kv_not_run";
            return out;
        }
    }
    // --expert-offload for a model that stays on the GPU: the start refuses it, likewise.
    if (std::string why = offload_refusal(facts, inputs.options); !why.empty()) {
        out.choice.why      = std::move(why);
        out.choice.why_code = "expert_offload_not_run";
        return out;
    }
    const auto pages = [](const choice::OwnContext& held) {
        return held.ring_pages != 0 ? held.ring_pages : std::numeric_limits<std::uint32_t>::max();
    };
    // Shorter sliding rings buy context and a drafter (DECISIONS 294), not a wider KV codec or
    // prompt chunk: with the drafter it has, the choice is made again among the candidates that
    // keep whole rings, then kPlanRingPages, then a page less at a time while that is more than
    // the first choice kept, and the first that reaches as far stands. Below kPlanRingPages at the
    // chunk it has: a narrower one costs prompts more there than a page or two is worth.
    const auto choose_with = [&](const choice::Pins& asked) {
        choice::Choice taken =
            choice::choose(model, card, out.quant, allowed, asked, out.task, cached);
        for (std::uint32_t floor = std::numeric_limits<std::uint32_t>::max(); taken.chosen;
             floor               = std::min(floor - 1U, runtime::kPlanRingPages)) {
            const choice::Candidate first = taken.scored[*taken.chosen].candidate;
            const choice::OwnContext held = cached(first);
            if (pages(held) >= floor) { break; }
            choice::Pins same = asked;
            if (!model.drafters.empty()) { same.drafter = first.drafter; }
            if (floor < runtime::kPlanRingPages) { same.chunk = first.chunk; }
            choice::Choice again = choice::choose(
                model, card, out.quant, allowed, same, out.task, [&](const choice::Candidate& c) {
                    const choice::OwnContext v = cached(c);
                    return pages(v) >= floor ? v : choice::OwnContext{};
                });
            if (!again.chosen) { continue; }
            const choice::OwnContext v = cached(again.scored[*again.chosen].candidate);
            if (pages(v) >= floor && v.reach() >= held.reach()) {
                taken = std::move(again);
                break;
            }
        }
        return taken;
    };
    out.choice = choose_with(p);
    if (out.choice.chosen && inputs.ask.automatic) {
        const choice::Candidate& drafted = out.choice.scored[*out.choice.chosen].candidate;
        if (drafted.drafter != 0) {
            choice::Pins bare      = p;
            bare.drafter           = 0;
            bare.activations       = drafted.activations;
            choice::Choice without = choose_with(bare);
            if (without.chosen) { out.plain = std::move(without); }
        }
    }
    out.drafters       = std::move(axis.served);
    out.drafter_options = axis.options;
    out.drafter_load_price    = axis.load_price;
    out.drafter_asked_price   = axis.asked_price;
    out.profile_drafter       = axis.profile_drafter;
    out.default_drafter       = axis.default_drafter;
    const std::uint32_t asked = ask.context != 0 ? ask.context : runtime::quant_own_targets(ask).front();
    out.depth                 = std::max<std::uint32_t>(512, asked / 4);
    out.prompt_tail_calls     = model.prompt_tail_calls;
    if (out.choice.chosen) {
        out.decode_at_depth = choice::speed_of(model, card, quant, out.choice.scored[*out.choice.chosen].candidate,
                                               out.task.concurrency, out.depth)
                                  .decode_per_stream;
    }
    return out;
}

std::string activation_refusal(const PlanSourceFacts& facts, ActivationMode mode) {
    if (!facts.model.known()) { return ""; }
    const choice::Allowed allowed = choice::allowed_axes(choice_model_of(facts), KvCacheStorage::BFloat16);
    if (std::find(allowed.activations.begin(), allowed.activations.end(), mode) !=
        allowed.activations.end()) {
        return "";
    }
    return std::string("--activations ") + activation_name(mode) +
           " is for Qwen 3.5/3.6 models; this model (" + facts.model.model_type +
           ") runs fast or exact";
}

void refuse_unrun_activations_at_start(const std::filesystem::path& artifact, ActivationMode mode) {
    const std::string why = activation_refusal(plan_facts_of_artifact(artifact), mode);
    if (!why.empty()) { throw std::invalid_argument(why); }
}

std::vector<KvOption> kv_options(const PlanSourceFacts& facts, int compute_capability) {
    const KvCacheStorage codecs[] = {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64,
                                     KvCacheStorage::Fp8E4M3Row256, KvCacheStorage::Nvfp4Group16,
                                     KvCacheStorage::Fp8KeyNvfp4Value};
    const bool e4m3 =
        compute_capability <= 0 ||
        device_features_for(compute_capability / 10, compute_capability % 10).mma_fp8;
    const choice::ModelFacts model = choice_model_of(facts);
    const choice::Allowed allowed  = choice::allowed_axes(model, KvCacheStorage::BFloat16);
    // The Qwen families keep the paged pool, whose target append and attention are 256-wide only
    // (ops kv_cache_append, causal_softmax_attention: D256): its compact codecs need 256-wide
    // heads (paged_kv_storage_layout's 128-wide INT8 is the DFlash drafter pool's, not the target's).
    const bool paged = choice::is_qwen_family(model);
    std::vector<KvOption> out;
    for (const KvCacheStorage kv : codecs) {
        KvOption o;
        o.codec        = kv;
        // The Gemma 4 / dense one-byte rows hold int8 codes on the cards whose release engine
        // writes them so (ops/softmax_attention/gemma4/row_codec.h gemma4_rows_int8_on, #619
        // steps 9-10): widened natively, not slow. Gemma 4 multiplies them as they lie and takes
        // them by default (kv_storage_on). Elsewhere they trade prefill for half the KV bytes (RTX
        // 3090: gpt-oss-20b decode +6.5 / +12.6 / +16.1 % at 32K / 65K / 88K, prefill -1..-2 %), an
        // option, not the automatic KV. The Qwen paged pool's E4M3 rows are another kernel
        // (causal_softmax_attention) and stay software E4M3 below sm_89.
        const bool int8_rows = !paged && ops::gemma4_rows_int8_on(compute_capability);
        o.slow_on_card       = !e4m3 && ((kv == KvCacheStorage::Fp8E4M3Row256 && !int8_rows) ||
                                   kv == KvCacheStorage::Fp8KeyNvfp4Value);
        const std::string name(kv_cache_storage_name(kv));
        if (kv == KvCacheStorage::BFloat16) {
            out.push_back(o);
            continue;
        }
        if (!facts.model.known()) {
            o.allowed  = false;
            o.why_code = "shape_unknown";
            o.why      = "the model's shape is not read: --kv-dtype " + name + " cannot be checked";
        } else if (std::find(allowed.kv.begin(), allowed.kv.end(), kv) == allowed.kv.end()) {
            o.allowed  = false;
            o.why_code = "family_codec";
            o.why      = "this model (" + facts.model.model_type +
                    ") keeps keys and values in BF16 or FP8 (--kv-dtype bf16|fp8), not " + name;
        } else if (paged && facts.model.full_key_dim != kD256KVCacheHeadDim) {
            o.allowed  = false;
            o.why_code = "head_width";
            o.why      = "this model's heads are " + std::to_string(facts.model.full_key_dim) +
                    " wide: --kv-dtype " + name + " takes 256-wide heads";
        }
        out.push_back(o);
    }
    return out;
}

std::string kv_refusal(const PlanSourceFacts& facts, KvCacheStorage kv) {
    for (const KvOption& o : kv_options(facts, 0)) {
        if (o.codec == kv) { return o.allowed ? std::string() : o.why; }
    }
    return "";
}

void refuse_unrun_kv_at_start(const std::filesystem::path& artifact, KvCacheStorage kv) {
    // A shape the facts do not name (no context length or geometry in the config) is the
    // engine's to judge at load: refused here only by the family's codecs and the head width.
    const PlanSourceFacts facts = plan_facts_of_artifact(artifact);
    if (!facts.model.known()) { return; }
    const std::string why = kv_refusal(facts, kv);
    if (!why.empty()) { throw std::invalid_argument(why); }
}

std::string spec_refusal(const PlanSourceFacts& facts, const SpeculationAsk& ask) {
    const SpeculativeOptions& given = ask.given;
    if (ask.automatic || given.backend == SpeculativeBackend::None ||
        facts.model.model_type.empty()) {
        return "";
    }
    const spec::Mode mode = given.backend == SpeculativeBackend::Mtp       ? spec::Mode::Mtp
                            : given.backend == SpeculativeBackend::DFlash  ? spec::Mode::DFlash
                            : given.backend == SpeculativeBackend::DFlash2 ? spec::Mode::DFlash2
                                                                           : spec::Mode::None;
    if (mode == spec::Mode::None) { return ""; }
    const spec::EngineSupport support = spec::engine_support(facts.model.model_type);
    // The depth the profile gives (--spec without --draft-tokens) is one the family runs; an
    // explicit one is checked as the Engine checks it, the per-request depths too.
    std::vector<std::uint32_t> depths = given.request_draft_tokens;
    depths.push_back(given.draft_tokens == 0 ? 1U : given.draft_tokens);
    const std::string name = spec::mode_name(mode);
    if (!support.any()) {
        return "this model's Engine family runs no speculative decoding (--spec " + name +
               " is refused at start; --spec auto or none)";
    }
    for (const std::uint32_t k : depths) {
        const spec::SpecConfig config{.mode = mode,
                                      .k    = static_cast<std::int32_t>(k),
                                      .proposal_head =
                                          given.proposal_head == ProposalHead::Optimized};
        if (support.runs(config)) { continue; }
        if (config.proposal_head && !support.proposal_head) {
            return "this model's Engine family does not run the optimized proposal head "
                   "(--lm-head-draft is refused at start)";
        }
        const bool runs_mode = support.runs({.mode = mode, .k = 1});
        if (!runs_mode) {
            return "this model's Engine family does not run " + name + " speculation (--spec " +
                   name + " is refused at start)";
        }
        const std::int32_t deepest =
            mode == spec::Mode::Mtp ? support.mtp_depth : support.dflash_depth;
        return name + ":" + std::to_string(k) +
               " is deeper than this model's Engine family runs (" + name + " up to " +
               std::to_string(deepest) + " draft tokens)";
    }
    // --lm-head-draft with a drafter the artifact's proposal head does not serve (#1473): the
    // head binds a Use on that drafter's final hidden state, absent from a converted artifact
    // whose head serves others (one the converter made for MTP before it drafted for DFlash2
    // too), so the load would fail on the missing Use. Refused here, naming what runs. Only
    // where the artifact's head is read (proposal_bytes): a hub plan before its conversion
    // carries none and is judged at the start.
    if (given.proposal_head == ProposalHead::Optimized && facts.model.proposal_bytes > 0) {
        const runtime::PlanModelFacts& m = facts.model;
        const bool serves                = mode == spec::Mode::Mtp      ? m.proposal_serves_mtp
                                           : mode == spec::Mode::DFlash ? m.proposal_serves_dflash
                                                                        : m.proposal_serves_dflash2;
        if (!serves) {
            std::string served;
            for (const auto& [on, kind] : {std::pair{m.proposal_serves_mtp, "mtp"},
                                           std::pair{m.proposal_serves_dflash, "dflash"},
                                           std::pair{m.proposal_serves_dflash2, "dflash2"}}) {
                if (on) { served += (served.empty() ? "" : ", ") + std::string(kind); }
            }
            return "--lm-head-draft is not available with --spec " + name +
                   " for this artifact: its proposal head serves " +
                   (served.empty() ? std::string("no drafter") : served) + " (--spec " + name +
                   " without --lm-head-draft runs)";
        }
    }
    return "";
}

void refuse_unrun_spec_at_start(const std::filesystem::path& artifact,
                                const SpeculativeOptions& given) {
    SpeculationAsk ask;
    ask.automatic         = false;
    ask.given             = given;
    const std::string why = spec_refusal(plan_facts_of_artifact(artifact), ask);
    if (!why.empty()) { throw std::invalid_argument(why); }
}

PinRefusal pin_refusal(const PlanSourceFacts& facts, const DryRunInputs& inputs) {
    if (std::string why = spec_refusal(facts, inputs.ask); !why.empty()) {
        return {"spec_not_run", std::move(why)};
    }
    if (inputs.pins.activations) {
        if (std::string why = activation_refusal(facts, inputs.options.activations); !why.empty()) {
            return {"activations_not_run", std::move(why)};
        }
    }
    if (inputs.pins.kv && !inputs.options.kv_cache_automatic) {
        if (std::string why = kv_refusal(facts, inputs.options.kv_cache); !why.empty()) {
            return {"kv_not_run", std::move(why)};
        }
    }
    if (std::string why = offload_refusal(facts, inputs.options); !why.empty()) {
        return {"expert_offload_not_run", std::move(why)};
    }
    return {};
}

void refuse_unrun_pins(const PlanSourceFacts& facts, const DryRunInputs& inputs,
                       PlannedSpeculation& planned) {
    const PinRefusal refusal = pin_refusal(facts, inputs);
    if (refusal.code.empty()) { return; }
    planned.plan.fits         = false;
    planned.plan.rung         = 0;
    planned.plan.reason       = refusal.why;
    planned.plan.refused_code = refusal.code;
    planned.plan.fits_instead.clear();
}

std::uint64_t plan_free_now_of_nvml(std::uint64_t nvml_free_bytes,
                                    const runtime::PlanDeviceFacts& device) noexcept {
    const std::uint64_t own = runtime::plan_idle_context_bytes(device);
    return nvml_free_bytes > own ? nvml_free_bytes - own : 0;
}

PlannedSpeculation plan_now(const PlanSourceFacts& facts, const DryRunInputs& inputs,
                          const ServedChoice* served, const ChoicePins& pins,
                          std::uint64_t free_now_bytes) {
    DryRunInputs now      = served != nullptr ? inputs_at_choice(inputs, *served, pins) : inputs;
    now.device.free_bytes = free_now_bytes;
    PlannedSpeculation planned = plan_model(facts, now);
    if (served != nullptr) { planned = plan_at_choice(facts, now, *served, pins, std::move(planned)); }
    refuse_unrun_pins(facts, now, planned);
    return planned;
}

nlohmann::json plan_now_json(const PlannedSpeculation& now, std::uint64_t free_now_bytes) {
    const runtime::DryRunPlan& p      = now.plan;
    const runtime::DryRunRung* chosen = p.chosen();
    return {{"free_now_bytes", free_now_bytes},
            {"fits_now", p.fits},
            {"context_now", chosen != nullptr ? chosen->rung.max_context : 0U},
            {"rung_now", chosen != nullptr ? p.rung + 1 : 0U},
            {"rungs", p.ladder.size()},
            {"private_contexts_now", chosen != nullptr && p.private_contexts()},
            {"survival_now", chosen != nullptr && chosen->rung.survival},
            {"reason_now", p.reason},
            {"reason_code_now", plan_reason_code(p).code},
            {"reason_params_now", plan_reason_code(p).params}};
}

ArtifactPlan plan_artifact(const std::filesystem::path& artifact, DryRunInputs inputs,
                           const std::filesystem::path& spec_profile) {
    ArtifactPlan out;
    out.facts         = plan_facts_of_artifact(artifact);
    inputs.ask.thinking = inputs.ask.thinking && out.facts.shape.thinks;
    inputs.gpu.thinks   = inputs.ask.thinking;
    inputs.gpu.block_drafters =
        !runtime::host_table_on_disk(out.facts.model, inputs.device, inputs.options.host_table);
    out.subject       = std::make_unique<SpeculationSubject>(
        speculation_subject(artifact, inputs.gpu, spec_profile));
    inputs.subject    = out.subject.get();
    inputs.subject_of = {};
    out.inputs        = inputs;
    out.planned       = plan_model(out.facts, out.inputs);
    refuse_unrun_pins(out.facts, out.inputs, out.planned);
    out.served = choose_at_weights(out.facts, out.inputs, out.inputs.pins);
    // A start serves the choice's storages and drafter: the plan shown is of them. A pin refusal
    // stands whatever the memory; a host table the RAM cannot hold (#1373) may fit the card at
    // the choice's storages, as the start plans it.
    if (out.served && (out.planned.plan.refused_code.empty() ||
                       out.planned.plan.refused_code == "host_ram_short")) {
        out.planned = plan_at_choice(out.facts, out.inputs, *out.served, out.inputs.pins,
                                     std::move(out.planned));
    }
    return out;
}

nlohmann::json artifact_plan_document(const ArtifactPlan& plan, const std::string& source) {
    nlohmann::json doc =
        dry_plan_document(plan.facts, source, "artifact", plan.inputs, plan.planned, nullptr);
    if (plan.served) { doc["choice"] = choice_json(*plan.served); }
    return doc;
}

DryRunInputs inputs_at_choice(const DryRunInputs& inputs, const ServedChoice& served,
                              const ChoicePins& pins) {
    const StartAxes axes = start_axes(served, pins);
    DryRunInputs out     = inputs;
    apply_start_axes(out.options, StartAxes{.kv                  = axes.kv,
                                            .ring                = axes.ring,
                                            .state               = axes.state,
                                            .activations         = axes.activations,
                                            .chunk               = axes.chunk,
                                            .chunk_by_speed      = axes.chunk_by_speed,
                                            .chunk_narrowed_from = axes.chunk_narrowed_from});
    return out;
}

PlannedSpeculation plan_at_choice(const PlanSourceFacts& facts, const DryRunInputs& asked,
                                  const ServedChoice& served, const ChoicePins& pins,
                                  PlannedSpeculation planned) {
    if (!served.choice.chosen) { return planned; }
    // Its probes lay out the choice's rungs again (#1505).
    const runtime::ScopedPlanWorkspaceMemo memo;
    const StartAxes axes = start_axes(served, pins);
    // The storages a start runs (apply_start_axes: the KV codec, the state, the rings and the
    // activations the choice took for the axes left automatic): the plan shown is of them, its
    // memory and its context, not of the family's automatic codec the choice did not take.
    DryRunInputs inputs      = inputs_at_choice(asked, served, pins);
    const EngineOptions& was = asked.options;
    if (inputs.ask.automatic) { inputs.ask.plain = axes.plain; }
    // The start resolves its drafter in the activation mode the choice took.
    std::optional<SpeculationSubject> at_mode;
    if (axes.activations && *axes.activations != was.activations) {
        inputs.gpu.activations = *axes.activations;
        if (inputs.subject != nullptr) {
            at_mode        = subject_at(*inputs.subject, *axes.activations);
            inputs.subject = &*at_mode;
        }
    }
    const bool storages_differ =
        (axes.kv && *axes.kv != planned.plan.kv_cache) ||
        (axes.state && *axes.state != planned.plan.recurrent) ||
        (axes.ring && *axes.ring != was.sliding_kv_cache) ||
        (axes.activations && *axes.activations != was.activations) ||
        (axes.chunk && (*axes.chunk != was.prefill_chunk ||
                        inputs.options.prefill_chunk_widens != was.prefill_chunk_widens));
    if (!inputs.ask.automatic || inputs.subject == nullptr) {
        return storages_differ ? plan_model(facts, inputs) : planned;
    }
    const auto drafter = axes.drafter;
    const SpeculativeBackend backend = planned.speculation.engine.backend;
    const spec::Mode serving = backend == SpeculativeBackend::Mtp       ? spec::Mode::Mtp
                               : backend == SpeculativeBackend::DFlash  ? spec::Mode::DFlash
                               : backend == SpeculativeBackend::DFlash2 ? spec::Mode::DFlash2
                                                                        : spec::Mode::None;
    // The plan serves the choice's configuration already: its drafter at the depth the choice
    // weighed (a fit fallback or the model's head of the same mode is another configuration, and
    // the choice found its own fits: planned again at it).
    const choice::Scored& chosen_scored = served.choice.scored[*served.choice.chosen];
    const std::size_t option    = chosen_scored.candidate.drafter;
    // The head that stands in for a separate drafter runs that one's profile: one depth, not those
    // its own profile has for requests with and without thinking.
    const bool stands_in = std::any_of(
        planned.speculation.fallbacks.begin(), planned.speculation.fallbacks.end(),
        [](const auto& at) { return at.served && (at.step == "pool_head" || at.step == "head"); });
    const bool same_config = option == 0 || option > served.drafters.size() ||
                             (!stands_in && served.drafters[option - 1].engine.backend == backend &&
                              served.drafters[option - 1].engine.draft_tokens ==
                                  planned.speculation.engine.draft_tokens);
    if (!drafter) { return storages_differ ? plan_model(facts, inputs) : planned; }
    // Weighed against plain decode at the drafter's own axes: once more at plain decode's.
    const bool plain_differs = plain_axes_differ(inputs.options, inputs.ask.plain);
    if (*drafter == serving && same_config && !storages_differ && !plain_differs) {
        return planned;
    }
    // Planned again at the choice's drafter (its mode pinned: the profile's own pick at other
    // storages may be another) and the choice's storages.
    DryRunInputs again = inputs;
    std::optional<SpeculationSubject> chosen;
    if (*drafter == spec::Mode::None) {
        again.ask.automatic = false;
        again.ask.given     = {};
    } else {
        chosen        = subject_of_mode(*inputs.subject, *drafter);
        again.subject = &*chosen;
    }
    planned = plan_model(facts, again);
    if (*drafter == spec::Mode::None) {
        planned.speculation.ask   = "auto";
        planned.speculation.basis = "choice";
        planned.speculation.notes.push_back(
            "the configuration choice decodes plainly: no drafter it weighed is worth more at the "
            "asked context and streams");
    }
    return planned;
}

StartAxes start_axes(const ServedChoice& served, const ChoicePins& pins) {
    StartAxes out;
    if (!served.choice.chosen) { return out; }
    // The storages and the chunk `taken` chose, where the user left them automatic.
    const auto lay_out = [&](const choice::Choice& taken, auto& to) {
        const choice::Scored& s = taken.scored[*taken.chosen];
        const auto has          = [&](choice::Axis axis) {
            return std::any_of(s.accuracy.terms.begin(), s.accuracy.terms.end(),
                                        [axis](const choice::Term& t) { return t.axis == axis; });
        };
        if (!pins.kv) { to.kv = s.candidate.kv; }
        if (!pins.state && has(choice::Axis::State)) { to.state = s.candidate.state; }
        if (!pins.ring && has(choice::Axis::Ring)) { to.ring = s.candidate.ring; }
        if (!pins.chunk) {
            to.chunk          = s.candidate.chunk;
            to.chunk_by_speed = taken.chunk_by_speed;
            if (s.candidate.chunk < choice::kDefaultChunk) {
                to.chunk_narrowed_from = choice::kDefaultChunk;
            }
        }
    };
    lay_out(served.choice, out);
    const choice::Scored& s = served.choice.scored[*served.choice.chosen];
    if (!pins.activations) { out.activations = s.candidate.activations; }
    if (!served.drafters.empty()) {
        out.drafter = s.candidate.drafter == 0 ? spec::Mode::None
                                               : served.drafters[s.candidate.drafter - 1].menu.mode;
    }
    if (served.plain) { lay_out(*served.plain, out.plain.emplace()); }
    return out;
}

void apply_start_axes(EngineOptions& options, const StartAxes& axes) {
    if (axes.kv) {
        options.kv_cache           = *axes.kv;
        options.kv_cache_automatic = false;
    }
    if (axes.activations) { options.activations = *axes.activations; }
    if (axes.state) {
        options.recurrent_state           = *axes.state;
        options.recurrent_state_automatic = false;
    }
    if (axes.ring) { options.sliding_kv_cache = *axes.ring; }
    // The choice's chunk is the widest (still automatic: it may narrow). Where the choice decided
    // it, no wider automatic rung takes its place (#1483), at a start and in every dry run of the
    // choice alike; a default chunk that stood still widens.
    if (axes.chunk) {
        options.prefill_chunk        = *axes.chunk;
        options.prefill_chunk_widens = !axes.chunk_by_speed;
        options.prefill_chunk_narrowed_from = axes.chunk_narrowed_from;
    }
}

std::optional<ServedChoice>
choose_for_artifact(const std::filesystem::path& artifact, int device, const EngineOptions& options,
                    const SpeculationAsk& ask, const std::string& spec_profile,
                    const ChoicePins& pins, std::string* why) {
    try {
        DryRunInputs inputs;
        inputs.device  = plan_device_of_cuda(device, true, runtime::plan_automatic_fit(options));
        inputs.gpu         = spec::gpu_identity(device).key;
        inputs.gpu.streams = options.max_concurrency;
        inputs.gpu.activations            = options.activations;
        inputs.gpu.stop_chains            = options.speculative.stop_chains;
        inputs.options     = options;
        inputs.ask     = ask;
        const PlanSourceFacts facts       = plan_facts_of_artifact(artifact);
        inputs.ask.thinking               = ask.thinking && facts.shape.thinks;
        inputs.gpu.thinks                 = inputs.ask.thinking;
        inputs.gpu.block_drafters =
            !runtime::host_table_on_disk(facts.model, inputs.device, options.host_table);
        const SpeculationSubject subject = speculation_subject(artifact, inputs.gpu, spec_profile);
        inputs.subject                    = &subject;
        return choose_at_weights(facts, inputs, pins);
    } catch (const std::exception& e) {
        if (why != nullptr) { *why = e.what(); }
        return std::nullopt;
    }
}

std::string choice_line(const ServedChoice& served) {
    if (!served.choice.chosen) { return "choice | " + served.choice.why; }
    const choice::Scored& s = served.choice.scored[*served.choice.chosen];
    std::ostringstream out;
    out << "choice | KV " << kv_cache_storage_name(s.candidate.kv) << ", activations "
        << activation_name(s.candidate.activations);
    if (s.accuracy.terms.size() > 0) {
        for (const choice::Term& t : s.accuracy.terms) {
            if (t.axis == choice::Axis::State) { out << ", state " << t.value; }
        }
    }
    if (s.candidate.chunk != choice::kDefaultChunk) { out << ", chunk " << s.candidate.chunk; }
    out << std::fixed << std::setprecision(1) << " | " << s.speed.decode_per_stream
        << " tok/s decode, " << std::setprecision(0) << s.speed.prefill
        << " prefill at the short request";
    if (served.prompt_tail_calls != 0) {
        out << " (" << served.prompt_tail_calls << " tail calls)";
    }
    out << ", KLD " << std::setprecision(4) << s.accuracy.kld << " (estimates) | "
        << served.choice.why;
    return out.str();
}

Json choice_json(const ServedChoice& served) {
    // The mix the chosen request time was priced on: an automatic context that settled below its
    // first target re-scored at the settled one (choose()).
    choice::Task priced = served.task;
    if (served.choice.context != 0) { priced.contexts = {served.choice.context}; }
    Json out = {
        {"task",
         {{"context", served.choice.context},
          {"contexts", served.task.contexts},
          {"concurrency", served.task.concurrency},
          {"prompt", served.task.prompt},
          {"answer", served.task.answer},
          {"long_prompt", priced.long_prompt()},
          {"mix_short_requests", choice::kMixShortRequests},
          {"mix_long_requests", choice::kMixLongRequests},
          {"accuracy_weight", served.task.accuracy_weight}}},
        {"why", served.choice.why},
        // The longer own context plain decode alone holds, given up for the drafter (0: none).
        {"plain_context", served.choice.plain_context},
        {"by_worth", served.choice.by_worth},
        {"activations_by_worth", served.choice.activations_by_worth},
        {"resolution", round_to(served.choice.resolution, 4)},
        {"resolution_basis",
         std::string(choice::resolution_basis_name(served.choice.resolution_basis))},
        {"resolution_decides", served.choice.resolution_decides},
        {"resolution_floor", round_to(served.choice.resolution_floor, 4)},
        {"chunk_by_speed", served.choice.chunk_by_speed},
        {"chunk_basis", std::string(choice::chunk_basis_name(served.choice.chunk_basis))}};
    // The activation modes the model runs (a choice the user may pin: --activations), whatever
    // is pinned now: what a selector offers.
    Json modes = Json::array();
    for (const ActivationMode m : served.allowed_activations) { modes.push_back(activation_name(m)); }
    // Every KV codec a start takes or refuses here, and why (what a selector offers).
    Json kv = Json::array();
    for (const KvOption& o : served.kv_options) {
        kv.push_back({{"codec", std::string(kv_cache_storage_name(o.codec))},
                      {"allowed", o.allowed},
                      {"why_code", o.why_code},
                      {"why", o.why},
                      {"slow_on_card", o.slow_on_card}});
    }
    out["kv_options"] = kv;
    out["activations_allowed"] = modes;
    // The drafter axis's default (DrafterAxis, DECISIONS 117): each option's price over the loads
    // the server runs and at the load asked for alone (null: not priced), the default they give
    // and whether that moved it from the profile's own.
    const auto prices_of = [&](const std::vector<std::optional<double>>& prices) {
        Json by_label = Json::object();
        for (std::size_t i = 0; i < served.drafter_options.size(); ++i) {
            const auto price = i < prices.size() ? prices[i] : std::nullopt;
            by_label[served.drafter_options[i].label] =
                price ? Json(round_to(*price, 4)) : Json(nullptr);
        }
        return by_label;
    };
    const auto drafter_label = [&](std::size_t option) {
        return option == 0 || option > served.drafter_options.size()
                   ? std::string("plain")
                   : served.drafter_options[option - 1].label;
    };
    out["drafter_load_price"]      = prices_of(served.drafter_load_price);
    out["drafter_asked_price"]     = prices_of(served.drafter_asked_price);
    out["drafter_default"]         = drafter_label(served.default_drafter);
    out["drafter_default_by_load"] = served.default_drafter != served.profile_drafter;
    // The why and the gates as codes a caller words (#618 step 11): what kind of why, the first
    // closed gate of the switches ("open" where the worth decides them), every closed gate with
    // the measurement that would open it.
    out["why_code"]  = served.choice.why_code;
    out["gate_code"] = served.choice.gate_code;
    Json gates       = Json::array();
    for (const choice::ClosedGate& g : served.choice.gates_closed) {
        gates.push_back({{"axis", std::string(g.axis)},
                         {"code", std::string(g.code)},
                         {"opens_with", std::string(g.opens_with)},
                         {"generation", g.generation},
                         {"family", g.family},
                         {"cards", g.cards}});
    }
    out["gates_closed"] = gates;
    // The reference card the decision priced on, beside the board the estimates are for (null:
    // none, so nothing was decided by worth).
    if (const auto& ref = served.choice.reference) {
        out["decided_on"] = {{"generation", std::string(ref->generation)},
                             {"cards", std::string(ref->cards)},
                             {"lent", ref->lent},
                             {"decides", ref->decides},
                             {"activations_decide", ref->activations_decide},
                             {"sms", ref->card.sms},
                             {"clock_mhz", round_to(ref->card.clock_hz / 1e6, 0)},
                             {"dram_gb_s", round_to(ref->card.dram_bytes_per_s / 1e9, 0)}};
    } else {
        out["decided_on"] = nullptr;
    }
    // The KLD's answer scale (choice_constants.h kAnswerScales): calibrated only for the one model
    // it was measured on, on its own measured files (the chosen quantization's term says), and
    // only for the quantization's KLD against Q8_0; elsewhere not calibrated and why. Only a
    // chosen candidate's measured quantization clears it: without one (no fit, a refused pin)
    // nothing says the files are the calibrated model's (no_choice).
    const choice::AnswerScale* answers = choice::answer_scale_of(served.family);
    std::string_view uncalibrated      = answers == nullptr ? "family_not_calibrated" : "no_choice";
    if (answers != nullptr && served.choice.chosen) {
        (void)choice::answer_points(served.choice.scored[*served.choice.chosen].accuracy, answers,
                                    &uncalibrated);
    }
    Json scale = {{"calibrated", uncalibrated.empty()}, {"family", served.family}};
    if (answers != nullptr) {
        scale["model"]          = std::string(answers->model);
        scale["benchmark"]      = std::string(answers->benchmark);
        scale["points_per_kld"] = answers->points_per_kld;
        scale["applies_to"]     = "quant_kld_vs_q8_0";
        scale["basis"]          = {{"models", 1},
                                   {"quantizations", answers->quantizations},
                                   {"noise_points", answers->noise_points}};
    }
    if (!uncalibrated.empty()) { scale["why_code"] = std::string(uncalibrated); }
    out["answer_scale"] = scale;
    const EstimateContext ctx{&served.choice.board_resolutions, answers};
    // The chunk a carried curve predicts (an estimate for an A/B; the pick is the default).
    if (served.choice.chunk_estimate != 0) { out["chunk_estimate"] = served.choice.chunk_estimate; }
    if (!served.choice.chosen) {
        out["chosen"] = nullptr;
        return out;
    }
    const choice::Scored& s = served.choice.scored[*served.choice.chosen];
    Json chosen             = candidate_json(s.candidate);
    chosen["quant"]         = served.quant.label;
    chosen["drafter"]       = s.drafter;
    // Whether the decode estimates count the drafter's gain (a measured one).
    chosen["drafter_counted"] = s.candidate.drafter > 0 &&
                                s.candidate.drafter <= served.drafter_options.size() &&
                                served.drafter_options[s.candidate.drafter - 1].measured_at(
                                    served.task.concurrency);
    // The drafter's gain one request measured and the gain counted at the task's concurrency (the
    // depth its load table bounds there, scaled by the joint verify's price where the round cost
    // prices it; #303). Otherwise a ceiling under load.
    if (s.candidate.drafter > 0 && s.candidate.drafter <= served.drafter_options.size()) {
        const choice::DrafterOption& d = served.drafter_options[s.candidate.drafter - 1];
        const std::uint32_t streams    = served.task.concurrency;
        Json gain = {{"one_request", round_to(d.speedup, 3)},
                     {"at_concurrency", round_to(d.speedup_at(streams), 3)}};
        const choice::DrafterOption::LoadGain* in_force = nullptr;
        for (const choice::DrafterOption::LoadGain& g : d.load) {
            if (g.streams > streams) { break; }
            in_force = &g;
        }
        const bool plain = d.plain_from_streams != 0 && streams >= d.plain_from_streams;
        if (plain) {
            gain["plain_from_streams"] = d.plain_from_streams;
        } else if (in_force != nullptr && in_force->bounded) {
            gain["bounded_depth"]  = in_force->depth;
            gain["depth_measured"] = in_force->measured;
        }
        // Where a joint price supplies the gain the estimate counts
        // (DrafterOption::price_source_at, the one hold rule): none where the drafter is not
        // counted at these streams.
        const choice::DrafterOption::PriceSource source = d.price_source_at(streams);
        if (!plain && streams > 1 && d.measured_at(streams) && source.streams != 0) {
            // The one-request gain at the depth this load drafts times R_1 / R_C, the round cost's
            // price of the streams' rows verified together (spec/round_cost.h), at the count that
            // supplies the gain: this count's own price, or a smaller count's it is held to.
            gain["joint_verify_scale"] = round_to(source.scale, 3);
            const bool priced_here     = std::any_of(
                d.joint.begin(), d.joint.end(),
                [&](const choice::DrafterOption::JointScale& j) { return j.streams == streams; });
            if (source.streams == streams) {
                gain["note"] = "the one-request gain at the depth this load drafts, priced for the "
                               "streams' rows verified together (the round cost's R_1 / R_C); the "
                               "requests' attention and state bytes are not in it";
            } else {
                gain["joint_priced_at_streams"] = source.streams;
                gain["note"] = "the one-request gain at the depth this load drafts, held from the "
                               "price at " +
                               std::to_string(source.streams) +
                               " streams (the round cost's R_1 / R_C there; the joint verify at "
                               "this count is " +
                               (priced_here ? "priced no lower" : "not priced") +
                               "), the gain not climbing with load; the requests' attention and "
                               "state bytes are not in it";
            }
        } else if (!plain && streams > 1) {
            gain["note"] = "a ceiling: one request's gain at the depth this load drafts; the verify "
                           "of the streams' rows together is not priced";
        }
        chosen["drafter_gain"] = gain;
    }
    chosen["depth"]         = served.depth;
    chosen["decode_tok_s_at_depth"] = round_to(served.decode_at_depth, 1);
    // Whether the quantization's accuracy term may decide between quantizations.
    chosen["quality_authority"] =
        std::string(choice::quality_authority_name(served.quant_authority));
    chosen.update(estimates_json(s, ctx));
    out["chosen"]    = chosen;
    Json alternatives = Json::array();
    for (const choice::Alternative& a : choice::explain(served.choice)) {
        if (a.why_not.empty()) { continue; }
        Json row = {{"axis", std::string(choice::axis_name(a.axis))},
                    {"value", a.value},
                    {"why_not", a.why_not},
                    {"why_code", a.why_code}};
        if (a.scored != nullptr) {
            row.update(estimates_json(*a.scored, ctx));
            row["worth_delta"] = round_to(a.scored->worth - s.worth, 4);
        }
        alternatives.push_back(row);
    }
    out["alternatives"] = alternatives;
    return out;
}

} // namespace ninferno::product
