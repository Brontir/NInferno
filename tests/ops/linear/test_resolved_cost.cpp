// Host only. Read the actual selector and resolve an explicit route with and without workspace.
#include "core/device_class.h"
#include "ops/generic/resolved_cost.h"
#include "ops/generic/route_query.h"

#include <cstddef>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <string_view>

namespace {

namespace g = ninferno::ops::detail::generic;
namespace a = ninferno::ops::route_analyzer;
using ninferno::ops::LinearPolicy;
using ninferno::QType;
using a::PriceSource;

int failures = 0;

void check(bool ok, std::string_view what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

bool unavailable(const a::ResolvedCost& result) {
    return !result.ns && result.source == PriceSource::Unavailable;
}

constexpr a::Settings graph{.launch = a::LaunchMode::Graph};
constexpr a::Settings stream{.launch = a::LaunchMode::Stream};
constexpr std::size_t space = std::size_t{1} << 30;

void selected_call(const ninferno::DeviceClass& device, const a::Card& card) {
    const a::Call call{QType::Q8_G32_FP16, g::Epilogue::Store, 4096, 2048, 1};
    auto d = g::describe_call(device, call.qtype, LinearPolicy::A16Only, call.epilogue, call.n,
                              call.k, call.tokens, space);
    check(d && d->evidence, "describe_call returned a selection");
    if (!d) return;
    for (const auto& settings : {graph, stream}) {
        const auto ran = g::route_name(d->resolved.executed);
        const auto ns  = a::price_ns(card, call, ran, settings);
        const auto got = a::resolved_cost(&card, call, *d, settings);
        check(ns && *ns > 0 && got.ns == ns && got.source == PriceSource::Analyzer,
              "selected route uses the analyzer in the requested launch mode");
    }
    auto no_stream = card;
    no_stream.stream.reset();
    check(unavailable(a::resolved_cost(&no_stream, call, *d, stream)),
          "missing stream measurement cannot borrow graph time");
    d->resolved.group_sums = true;
    check(unavailable(a::resolved_cost(&card, call, *d, graph)),
          "unpriced group-sums pass cannot use plain register MMA");
}

void check_variants(const ninferno::DeviceClass& device, const a::Card& card) {
    const a::Call call{QType::GGML_Q4_K, g::Epilogue::Store, 4096, 2048, 2};
    const auto describe = [&](g::Family family) {
        return g::describe_route(device, {family, 0}, call.qtype, LinearPolicy::AllowA8,
                                 call.epilogue, call.n, call.k, call.tokens, std::size_t{0});
    };
    const auto bare = describe(g::Family::R8Mma);
    check(bare && bare->resolved.executed.family == g::Family::R8Mma &&
              !bare->resolved.r8_prequantized &&
              unavailable(a::resolved_cost(&card, call, *bare, graph)),
          "R8 quantizing in the CTA does not borrow the pre-pass price");

    const auto demoted = describe(g::Family::W4a8Mma);
    check(demoted && demoted->resolved.reason == g::Demotion::Workspace,
          "W4A8 with too little workspace demotes");
    if (!demoted) return;
    const auto ran = g::route_name(demoted->resolved.executed);
    const auto ns  = a::price_ns(card, call, ran, graph);
    const auto got = a::resolved_cost(&card, call, *demoted, graph);
    check(ns && got.ns == ns && got.source == PriceSource::Analyzer,
          "demotion prices the executed route, even when the requested route has no model");
}

void check_mmq_width() {
    const auto& row = *ninferno::find_gpu_facts(0x1E07);
    const auto d    = ninferno::board_class({.pci_device_id = row.pci_device_id,
                                             .major         = row.major,
                                             .minor         = row.minor,
                                             .sms           = row.sms});
    const auto card = a::card_of(d);
    const a::Call c{QType::GGML_Q4_K, g::Epilogue::Store, 4096, 1024, 24};
    const auto desc = g::describe_route(d, {g::Family::GgmlMmq, 0}, c.qtype, LinearPolicy::AllowA8,
                                        c.epilogue, c.n, c.k, c.tokens, space);
    check(card && desc, "Turing MMQ example available");
    if (!card || !desc) return;
    const auto price = a::resolved_cost(&*card, c, *desc, graph);
    check(price.mmq_columns == 16 && price.ns &&
              price.ns != a::price_ns(*card, c, "ggml_mmq", graph),
          "at T=24 the Turing launch uses J=16 instead of the ranker's J=32");
}

void check_selector(const ninferno::DeviceClass& device, const a::Card& card, g::Family family,
                    int tokens) {
    const a::Call call{QType::GGML_Q4_K, g::Epilogue::Store, 4096, 2048, tokens};
    const g::Route route{family, 0};
    auto d = g::describe_route(device, route, call.qtype, LinearPolicy::AllowA8, call.epilogue,
                               call.n, call.k, call.tokens, space);
    check(d && d->resolved.executed == route && d->cost_seconds && *d->cost_seconds > 0,
          "selector prices the executed schedule");
    if (!d || !d->cost_seconds) return;
    const auto got = a::resolved_cost(&card, call, *d, graph);
    check(got.source == PriceSource::Selector && got.ns == *d->cost_seconds * 1e9,
          "selector time is in nanoseconds and identified separately");
    check(unavailable(a::resolved_cost(&card, call, *d, stream)),
          "no selector estimate for stream");
    check(unavailable(a::resolved_cost(nullptr, call, *d, graph)),
          "a selector estimate cannot stand in for missing board facts");
    using Limits = std::numeric_limits<double>;
    for (const double bad : {0.0, -1.0, Limits::quiet_NaN(), Limits::infinity(), Limits::max()}) {
        d->cost_seconds = bad;
        check(unavailable(a::resolved_cost(&card, call, *d, graph)),
              "nonpositive, nonfinite or overflowing estimate rejected");
    }
    d->cost_seconds.reset();
    check(unavailable(a::resolved_cost(&card, call, *d, graph)), "no competing route's price");
}

} // namespace

int main() {
    ninferno::BoardClassSpec spec;
    spec.pci_device_id = 0x2684;
    spec.major         = 8;
    spec.minor         = 9;
    spec.sms           = 128;
    const auto device  = ninferno::board_class(spec);
    const auto card    = a::card_of(device);
    check(card.has_value(), "registered board has analyzer facts");
    if (!card) return 1;
    selected_call(device, *card);
    check_mmq_width();
    check_variants(device, *card);
    check_selector(device, *card, g::Family::W4a8Mma, 2);
    check_selector(device, *card, g::Family::W4a8Mma, a::kMaxTokens + 1);
    check_selector(device, *card, g::Family::RegisterMma, a::kMaxTokens + 1);
    return failures == 0 ? 0 : 1;
}
