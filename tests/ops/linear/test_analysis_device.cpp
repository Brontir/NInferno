// A substitute can supply board facts independently of the analyzer's instruction timings.
// Exercise the real CPU class builder, including its rounding of unknown boards' driver clocks.
#include "ops/generic/analysis_device.h"

#include <cmath>
#include <iostream>
#include <string_view>

namespace {

using namespace ninferno;
using ops::route_analyzer::analysis_device;

int failures = 0;

void check(bool ok, std::string_view what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

void check_known() {
    BoardClassSpec spec;
    spec.pci_device_id = 0x2684; // RTX 4090, measured AD102
    spec.major         = 8;
    spec.minor         = 9;
    spec.sms           = 128;
    const auto exact   = analysis_device(board_class(spec));
    check(exact.card && exact.reason.empty() && exact.source == FactSource::Verified &&
              exact.has_roofline && exact.chip_from_pci && !exact.latency_transferred &&
              !exact.sm_rate_transfer_refuted,
          "verified board and measured die");

    // The RTX 5070 Ti refuted the transfer of the RTX 5090's SM rate law. This verdict
    // belongs to the architecture, independently of whose DRAM latency the query uses.
    spec.pci_device_id = 0x2B85;
    spec.major         = 12;
    spec.minor         = 0;
    spec.sms           = 170;
    const auto probe   = analysis_device(board_class(spec));
    check(probe.card && !probe.latency_transferred && probe.sm_rate_transfer_refuted,
          "the SM rate transfer warning also applies to the reference architecture row");

    spec.pci_device_id = 0x1F09; // GTX 1660 SUPER, no tensor cores even though the die is TU106
    spec.major         = 7;
    spec.minor         = 5;
    spec.sms           = 22;
    const auto slow    = analysis_device(board_class(spec));
    check(slow.has_roofline && !slow.card && slow.reason == "mma_slow",
          "the board overrides the architecture's MMA rate");
}

void check_unknown() {
    BoardClassSpec spec;
    spec.pci_device_id = 0xFFFF;
    spec.major         = 12;
    spec.sms           = 48;
    const auto empty   = analysis_device(board_class(spec));
    check(empty.source == FactSource::None && !empty.has_roofline && !empty.card &&
              empty.reason == "missing_roofline",
          "unknown PCI id without driver data");

    spec.driver        = BoardDriverView{0, 2500000, 14001000, 0};
    const auto partial = analysis_device(board_class(spec));
    check(partial.source == FactSource::Extrapolated && !partial.has_roofline && !partial.card,
          "partial clocks cannot fill in a missing bus width");

    spec.driver->memory_bus_bits = 192;
    auto board                   = board_class(spec);
    board.sm_clock_khz           = 0; // the query consumes the resolved facts only
    board.memory_clock_khz       = 0;
    const auto priced            = analysis_device(board);
    check(priced.source == FactSource::Extrapolated && !priced.chip_from_pci &&
              priced.latency_transferred && priced.sm_rate_transfer_refuted &&
              priced.has_roofline && priced.reason.empty() && priced.card &&
              priced.card->cc == 120 && priced.card->sms == spec.sms &&
              priced.card->bus == board.dram_gbps() &&
              std::abs(priced.card->clk - board.facts.reference_clock_khz * 1e-6) < 1e-12,
          "unlisted board uses its own canonical clocks, bus and SMs with transferred latency");

    spec.major        = 99;
    const auto future = analysis_device(board_class(spec));
    check(future.has_roofline && !future.card && future.reason == "unlisted_architecture",
          "a future architecture's default limits cannot supply timings");

    spec.major     = 12;
    spec.sms       = 0;
    const auto bad = analysis_device(board_class(spec));
    check(!bad.card && bad.reason == "missing_sm_count", "no price without a wave size");
}

} // namespace

int main() {
    check_known();
    check_unknown();
    return failures == 0 ? 0 : 1;
}
