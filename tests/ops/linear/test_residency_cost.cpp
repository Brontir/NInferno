// Host-only checks of the diagnostic's launch boundaries, traffic and refusal cases.
#include "ops/generic/residency_cost.h"

#include "core/launch_facts.h"
#include "ops/generic/kernel_roofline.h"

#include <cmath>
#include <iostream>
#include <limits>

namespace {

using namespace ninferno;
namespace a = ops::route_analyzer;
namespace g = ops::detail::generic;
using E     = g::Epilogue;

constexpr g::Route classic{g::Family::W4a8Mma, 0};
constexpr a::Settings graph{.launch = a::LaunchMode::Graph};
constexpr a::Settings stream{.launch = a::LaunchMode::Stream};
int failures = 0;

void check(bool ok, const char* message) {
    if (!ok) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

bool near(double x, double y) { return std::abs(x - y) < 1e-6; }

void boundaries(const DeviceClass& d) {
    const auto price = [&](int ctas, const a::Settings& s) {
        return a::residency_cost(d, {QType::GGML_Q4_K, E::Store, ctas * 128, 4096, 24}, classic, s);
    };
    const auto first = price(1, graph);
    const auto full  = price(d.sms, graph);
    const auto next  = price(d.sms + 1, graph);
    const auto twice = price(2 * d.sms, graph);
    const auto other = price(d.sms + 1, stream);
    check(first.ns && full.ns && next.ns && twice.ns && other.ns,
          "nominal board and supported launches");
    if (!first.ns || !full.ns || !next.ns || !twice.ns || !other.ns) return;
    check(next.resident_ctas == 1 && next.full_waves == 1 && next.tail_ctas == 1 &&
              next.k_steps == 32 && next.reason.empty(),
          "the 32x128 tile crosses a residency boundary at SM count plus one");
    check(first.full.ns == 0 && full.tail.ns == 0 && near(first.tail.ns, next.tail.ns) &&
              near(full.full.ns, next.full.ns) && full.full.bus_ns > first.tail.bus_ns &&
              near(full.full.sm_ns, first.tail.sm_ns),
          "a partial wave pays only for its own bus traffic and its busiest SM");
    const auto product = [](const a::ResidencyCost& r) {
        return *r.ns - r.quant_ns - r.launch_ns - r.output_ns;
    };
    check(near(product(next), product(full) + product(first)) &&
              near(product(twice), 2 * product(full)) && near(first.quant_ns, twice.quant_ns),
          "independent waves and one quantization per projection");
    const auto node   = launch_seconds(d.major, d.minor, LaunchKind::GraphNode);
    const auto queued = launch_seconds(d.major, d.minor, LaunchKind::Stream);
    check(node && queued && near(*other.ns - *next.ns, 2e9 * (*queued - *node)),
          "switching launch mode changes both launches exactly once");
}

void traffic(const DeviceClass& d) {
    const auto price = [&](E e) {
        return a::residency_cost(d, {QType::GGML_Q4_0, e, 128, 160, 24}, classic, graph);
    };
    const auto store = price(E::Store);
    const auto add   = price(E::AddResidual);
    const auto pair  = price(E::SwiGlu);
    const auto first =
        a::residency_cost(d, {QType::GGML_Q4_0, E::Store, 128, 32, 24}, classic, graph);
    const auto chip      = g::kernel_roofline::chip_facts_of(d);
    const double latency = chip.dram_latency_s.value() * 1e9;
    check(first.ns && first.k_steps == 1 && first.tail.sm_ns >= latency - 1e-6 && store.ns &&
              store.tail.sm_ns >= 2 * latency - 1e-6 &&
              near(store.tail.bus_ns, 5 * first.tail.bus_ns),
          "partial K issues one load window per step and skips padded weights");
    // Five real blocks read 64 B each. All eight blocks write 40 B each.
    check(store.ns && store.k_steps == 2 &&
              near(store.quant_ns - store.quant_launch_ns, 24 * (5 * 64 + 8 * 40) / d.dram_gbps()),
          "padded K reads only real BF16 values and writes all int8 blocks");
    check(add.ns && pair.ns && pair.ctas == 2 && near(pair.output_ns, store.output_ns) &&
              near(add.output_ns, 2 * store.output_ns) &&
              near(pair.tail.bus_ns, 2 * store.tail.bus_ns),
          "SwiGLU reads two weight sets, residual addition also reads the output");
}

void unsupported(DeviceClass device) {
    const auto refused = [&](a::Call c, g::Route r) {
        const auto result = a::residency_cost(device, c, r, graph);
        return !result.ns && !result.reason.empty();
    };
    a::Call c{QType::GGML_Q4_K, E::Store, 128, 4096, 24};
    check(refused(c, {g::Family::W4a8Mma, 4}) && refused(c, {g::Family::W4a8Mma, 5}) &&
              refused(c, {g::Family::GgmlMmq, 0}),
          "multiple resident CTAs, producer warps and other families have no price");
    c.n = 129;
    check(refused(c, classic), "nonuniform row tiles");
    c.n      = 128;
    c.tokens = 33;
    check(refused(c, classic), "multiple token tiles");
    c.tokens = 24;
    c.k      = std::numeric_limits<int>::max();
    check(refused(c, classic), "K cannot round past the signed indexing limit");
    c.n = c.k = 1 << 24;
    check(refused(c, classic), "width picker launch units cannot overflow");
    c.n          = 128;
    c.k          = 4096;
    device.facts = {};
    check(refused(c, classic), "no price without a clock and bus");
}

} // namespace

int main() {
    const auto device =
        ninferno::board_class({.pci_device_id = 0x2782, .major = 8, .minor = 9, .sms = 60});
    boundaries(device);
    traffic(device);
    unsupported(device);
    return failures == 0 ? 0 : 1;
}
