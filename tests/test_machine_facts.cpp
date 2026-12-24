// The PCI-ID reference table and machine_facts() (core/machine_facts.h), no GPU: the embedded
// table is well formed and sourced, agrees with the chip table, and the facts a decision reads are
// a pure function of the id and the driver's values. For the lab cards the facts are compared with
// the driver values the cost model read before (the CUDA query of each stand, as the selector
// golden test records them): a change there moves routes, so the differences are printed and
// bounded.
#include "core/device_class.h"
#include "core/machine_facts.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninferno;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

bool same(const MachineFacts& a, const MachineFacts& b) {
    return a.source == b.source && a.driver_read == b.driver_read && a.sku == b.sku &&
           a.segment == b.segment && a.form == b.form &&
           a.reference_clock_khz == b.reference_clock_khz &&
           a.memory_bus_bits == b.memory_bus_bits && a.memory_clock_khz == b.memory_clock_khz &&
           a.tdp_w == b.tdp_w && a.vram_gib == b.vram_gib && a.pcie_gen == b.pcie_gen &&
           a.mma_slow == b.mma_slow && a.share == b.share && a.l2_mib == b.l2_mib &&
           a.subsystem_unknown == b.subsystem_unknown;
}

void table_well_formed() {
    const auto table = gpu_facts_table();
    expect(table.size() >= 40,
           "the table has at least 40 rows (" + std::to_string(table.size()) + ")");
    for (const GpuFactsRow& r : table) {
        char id[16];
        std::snprintf(id, sizeof(id), "0x%04X", r.pci_device_id);
        const std::string where = std::string(id) + " " + r.name;
        bool pci_ids            = false;
        for (const auto& s : r.sources) pci_ids |= s.rfind("https://pci-ids.ucw.cz/", 0) == 0;
        expect(r.sources.size() >= 2 && pci_ids,
               where + ": a spec source and the pci-ids entry of its id");
        // The unresolved targets (gpu-facts.md): the TU106 1660 SUPER, whose published cache
        // belongs to TU116, and the two rows #958 found the chip structure contradicts (the TU106
        // GTX 1650's 1 MiB is TU117's and unsourced for it, the RTX 4000 Ada's 48 MiB exceeds five
        // controllers' 40 at most), and three #905 rows by the same bound (the RTX 5000 Ada's 72
        // MiB at 256 bits, the RTX 4000 SFF Ada's 48 at 160, the GTX 1630's 1 MiB at 64 bits). Do
        // not borrow a value just to make coverage complete.
        const bool unresolved = r.pci_device_id == 0x1F09 || r.pci_device_id == 0x1F0A ||
                                r.pci_device_id == 0x27B2 || r.pci_device_id == 0x26B2 ||
                                r.pci_device_id == 0x27B0 || r.pci_device_id == 0x1F83;
        expect(!r.target || r.l2_mib > 0 || unresolved,
               where + ": a target needs a sourced L2 capacity (see gpu-facts.md)");
        expect(find_gpu_facts(r.pci_device_id) == &r, where + ": found by its id");
        // The memory a row names fits its bus and its pin rate: stacks of HBM on buses of 1024
        // bits a stack, GDDR chips of 32 bits on buses to 512; GDDR5 to 9 Gbit/s a pin, GDDR6 to
        // 20, GDDR6X 19 to 23, GDDR7 from 24, on Blackwell alone. Two GDDR7 boards are clocked
        // below that, as NVIDIA's pages give them (the RTX PRO 4000 Blackwell SFF Edition, 432
        // GB/s, and the RTX PRO 2000 Blackwell, 288): a row that does not fit is a slip or a
        // third such board, to be named here with its source.
        {
            const bool hbm =
                r.memory_type == MemoryType::Hbm2 || r.memory_type == MemoryType::Hbm2e ||
                r.memory_type == MemoryType::Hbm3 || r.memory_type == MemoryType::Hbm3e;
            const bool clocked_down = r.pci_device_id == 0x2C33 || r.pci_device_id == 0x2D30;
            bool fits = r.memory_type != MemoryType::Unknown && hbm == (r.bus_bits >= 1024);
            if (r.memory_type == MemoryType::Gddr5) fits = fits && r.gbps <= 9;
            if (r.memory_type == MemoryType::Gddr6) fits = fits && r.gbps <= 20;
            if (r.memory_type == MemoryType::Gddr6x) fits = fits && r.gbps >= 19 && r.gbps <= 23;
            if (r.memory_type == MemoryType::Gddr7) {
                fits = fits && r.major == 12 && ((r.gbps >= 24) != clocked_down);
            }
            expect(fits, where + ": its memory (" + std::string(to_string(r.memory_type)) +
                             ") fits its bus and its pin rate");
        }
        // The chip's structure bounds the L2 (#958 review): each 32-bit memory controller carries
        // at most 8 MiB on Ada and GB20x, 512 KiB on TU10x and GA10x, 256 KiB on TU116/TU117
        // (a board may carry less, with slices disabled). HBM chips (GV100, GA100, GH100, GB100)
        // are not bounded this way and are skipped. It caught the RTX 4000 Ada's 48 MiB at 160
        // bits.
        if (r.l2_mib > 0 && r.bus_bits > 0) {
            const auto starts = [&](std::string_view p) { return r.chip.rfind(p, 0) == 0; };
            const bool hbm =
                r.chip == "gv100" || r.chip == "ga100" || r.chip == "gh100" || r.chip == "gb100";
            const double per = hbm                                  ? 0.0
                               : starts("ad10") || starts("gb20")   ? 8.0
                               : starts("tu116") || starts("tu117") ? 0.25
                               : starts("tu1") || starts("ga10")    ? 0.5
                                                                    : 0.0;
            if (per > 0) {
                expect(r.l2_mib <= per * r.bus_bits / 32.0 + 1e-9,
                       where + ": L2 " + std::to_string(r.l2_mib) + " MiB exceeds " +
                           std::to_string(per) + " MiB a 32-bit controller at " +
                           std::to_string(r.bus_bits) + " bits");
            }
        }
        // The chip names the same chip gpu_chip finds by the id's block, where it knows the chip.
        const std::string chip = gpu_chip(r.pci_device_id, r.major, r.minor, r.sms);
        if (chip != gpu_arch_id(r.major, r.minor)) {
            expect(chip == r.chip, where + ": chip " + r.chip + " where gpu_chip says " + chip);
        }
        // mma_slow: every board of a chip without tensor cores (chip_mma_slow: TU116, TU117), so
        // the table, which decides for the ids it lists (board_mma_slow), never contradicts the
        // chip fallback the ids it lacks take; besides them only the GTX 16 boards of TU106. The
        // name is read here only to audit the data, never by a decision.
        const bool gtx_on_tu106 = r.chip == "tu106" && r.name.find("GTX") != std::string::npos;
        const bool slow_chip    = chip_mma_slow(r.major, r.minor, r.chip);
        expect(r.mma_slow == (slow_chip || gtx_on_tu106), where + ": mma_slow");
        // The whole device path (gpu_chip, machine_facts with the row's architecture and SMs,
        // board_mma_slow) lands on the row's fact, and on the chip's where the id is unknown.
        const DeviceClass d = synthetic_device_class(r.pci_device_id, r.major, r.minor, r.sms,
                                                     std::size_t{4} << 20, std::size_t{8} << 30);
        expect(d.features.mma_slow == r.mma_slow, where + ": the device class takes the row's");
        // A laptop row carries the bottom of its published boost range (the clock it is priced
        // at); no other row does (the parser refuses one).
        expect((r.form == FormFactor::Laptop) == (r.boost_min_mhz > 0),
               where + ": boost_min_mhz on laptops only, and on every laptop");
        // Bandwidth plausibility: 64..9000 GB/s.
        const double gbs = r.gbps * r.bus_bits / 8.0;
        expect(gbs >= 64 && gbs <= 9000, where + ": bandwidth " + std::to_string(gbs));
    }
}

// The driver values of the lab cards (tests/ops/linear/test_selector_golden.cpp: boost SM clock,
// memory clock = data rate / 2, bus width; the RTX 4070 Ti and 3060, not golden boards, spelled the
// same way from their datasheets; the Quadro GV100 as its driver reports on the lab's stand) against
// the table's facts.
struct LabCard {
    const char* name;
    std::uint32_t id;
    int major, minor, sms;
    int sm_clock_mhz, memory_clock_mhz, bus_bits;
};

constexpr LabCard kLab[] = {
    {"rtx5090", 0x2B85, 12, 0, 170, 2407, 14001, 512},
    {"rtx5080", 0x2C02, 12, 0, 84, 2617, 15001, 256},
    {"rtx5070ti", 0x2C05, 12, 0, 70, 2452, 14001, 256},
    {"rtx5060ti", 0x2D04, 12, 0, 36, 2572, 14001, 128},
    {"rtx4090", 0x2684, 8, 9, 128, 2520, 10501, 384},
    {"rtx4070ti", 0x2782, 8, 9, 60, 2610, 10501, 192},
    {"rtx4060ti", 0x2805, 8, 9, 34, 2535, 9001, 128},
    {"l4", 0x27B8, 8, 9, 58, 2040, 6251, 192},
    {"rtx3090", 0x2204, 8, 6, 82, 1695, 9751, 384},
    {"rtx3060", 0x2504, 8, 6, 28, 1777, 7501, 192},
    {"a10", 0x2236, 8, 6, 72, 1695, 6251, 384},
    {"a100", 0x20B0, 8, 0, 108, 1410, 1215, 5120},
    {"rtx2080ti", 0x1E07, 7, 5, 68, 1545, 7000, 352},
    {"v100", 0x1DB5, 7, 0, 80, 1530, 877, 4096},
    {"quadro-gv100", 0x1DBA, 7, 0, 80, 1627, 850, 4096},
    {"h100-sxm", 0x2330, 9, 0, 132, 1980, 2619, 5120},
};

void lab_cards_old_vs_new() {
    std::printf("%-10s %-24s %9s %9s %7s %9s %9s %7s\n", "card", "facts", "clk old", "clk new",
                "d clk", "GB/s old", "GB/s new", "d bw");
    for (const LabCard& c : kLab) {
        const DriverReport driver{
            c.id,      c.major, c.minor, c.sms, c.sm_clock_mhz * 1000, c.memory_clock_mhz * 1000,
            c.bus_bits};
        const MachineFacts f = machine_facts(driver);
        const double clk_old = c.sm_clock_mhz * 1e6;
        const double bw_old  = 2.0 * c.memory_clock_mhz * 1e6 * c.bus_bits / 8.0;
        const double d_clk   = f.reference_clock_hz() / clk_old - 1.0;
        const double d_bw    = f.dram_bytes_per_s() / bw_old - 1.0;
        std::printf("%-10s %-24s %9.0f %9.0f %+6.3f%% %9.1f %9.1f %+6.3f%%\n", c.name,
                    std::string(to_string(f.source)).c_str(), clk_old / 1e6,
                    f.reference_clock_hz() / 1e6, 100 * d_clk, bw_old / 1e9, f.dram_gbps(),
                    100 * d_bw);
        expect(f.source == FactSource::Verified, std::string(c.name) + ": verified");
        expect(std::abs(d_clk) < 1e-9,
               std::string(c.name) + ": the reference clock is the driver's");
        expect(std::abs(d_bw) < 2e-4, std::string(c.name) + ": bandwidth within 0.02 %");
    }
}

void deterministic_and_driver_blind() {
    // A known id takes the table's values whatever the driver reports: an overclocked board, a
    // driver that rounds, a MIG or WSL device that reports no clocks.
    const DriverReport stock{0x2684, 8, 9, 128, 2520000, 10501000, 384};
    const MachineFacts a = machine_facts(stock);
    expect(same(a, machine_facts(stock)), "the same report, the same facts");
    for (const DriverReport other :
         {DriverReport{0x2684, 8, 9, 128, 2610000, 10751000, 384},
          DriverReport{0x2684, 8, 9, 128, 0, 0, 0}, DriverReport{0x2684, 0, 0, 0, 0, 0, 0}}) {
        expect(same(a, machine_facts(other)), "the 4090's facts do not follow the driver's clocks");
    }
    expect(a.sku == "GeForce RTX 4090" && a.segment == Segment::GeForce && a.tdp_w == 450 &&
               a.vram_gib == 24 && a.pcie_gen == 4 && !a.mma_slow,
           "the 4090's discrete facts");
    expect(machine_facts(DriverReport{0x2182, 7, 5, 24, 0, 0, 0}).mma_slow, "TU116: mma_slow");
    expect(machine_facts(DriverReport{0x1F82, 7, 5, 14, 0, 0, 0}).mma_slow, "TU117: mma_slow");
    expect(!machine_facts(DriverReport{0x1E07, 7, 5, 68, 0, 0, 0}).mma_slow, "TU102: tensor cores");
    // A laptop's row is an approximation: its clocks follow the OEM's power limit.
    expect(machine_facts(DriverReport{0x2717, 8, 9, 76, 1755000, 10001000, 256}).source ==
               FactSource::Extrapolated,
           "a laptop is extrapolated");
    // An id the table has under another architecture is unknown (Jetson Thor's 0x2B00 sits in
    // GB202's block; here GB202's own id reported as sm_110).
    const MachineFacts reused =
        machine_facts(DriverReport{0x2B85, 11, 0, 20, 1575000, 4266000, 256});
    expect(reused.sku.empty() && reused.source == FactSource::Extrapolated,
           "an id reported by another architecture is not the table's row");
}

// An id shared by boards on different memories: the row's board takes the row, a variant on another
// bus or a slower memory takes the driver's memory (its clock on the grid) and is extrapolated,
// while an overclocked memory or a driver's rounding still reads as the row.
void memory_variants() {
    // RTX 4070: the row is the GDDR6X board (21 Gbps, 504 GB/s); the GDDR6 board under the same id
    // runs 20 Gbps (480 GB/s).
    const MachineFacts x = machine_facts(DriverReport{0x2786, 8, 9, 46, 2475000, 10501000, 192});
    expect(x.source == FactSource::Verified && !x.driver_read &&
               std::abs(x.dram_gbps() - 504) < 1e-9,
           "RTX 4070 GDDR6X: the row, verified");
    const MachineFacts g6 = machine_facts(DriverReport{0x2786, 8, 9, 46, 2475000, 10001000, 192});
    const int grid_10001  = static_cast<int>(std::llround(snap_to_fact_grid(10001000)));
    expect(g6.source == FactSource::Extrapolated && g6.driver_read &&
               g6.memory_clock_khz == grid_10001 && g6.reference_clock_khz == 2475000 &&
               g6.sku == "GeForce RTX 4070",
           "RTX 4070 GDDR6: the driver's memory clock on the grid, extrapolated");
    expect(std::abs(g6.dram_gbps() / 480 - 1) < 0.023,
           "RTX 4070 GDDR6: 480 GB/s within half a grid step (" + std::to_string(g6.dram_gbps()) +
               ")");
    // RTX 3060: the row is the 12 GB board on a 192-bit bus (360 GB/s); an 8 GB board under the
    // same id has a 128-bit bus (240 GB/s).
    const MachineFacts narrow =
        machine_facts(DriverReport{0x2503, 8, 6, 28, 1777000, 7501000, 128});
    expect(narrow.source == FactSource::Extrapolated && narrow.driver_read &&
               narrow.memory_bus_bits == 128 && std::abs(narrow.dram_gbps() - 240) < 1e-9,
           "RTX 3060 on a 128-bit bus: the driver's bus width, extrapolated");
    // Not variants: a memory overclock (+5 %, a grid step up), a driver's rounding either way, no
    // memory values at all.
    for (const int memory_khz : {11001000, 10501000, 10499000, 0}) {
        const MachineFacts same_board =
            machine_facts(DriverReport{0x2786, 8, 9, 46, 2475000, memory_khz, 192});
        expect(same(same_board, x),
               "RTX 4070 GDDR6X at " + std::to_string(memory_khz) + " kHz: the row's facts");
    }
    expect(same(machine_facts(DriverReport{0x2786, 8, 9, 46, 2475000, 10501000, 0}), x),
           "no bus width reported: the row's");
    // Values no memory has (a bus that is no whole number of 32-bit channels, a clock under
    // 100 MHz) are as good as unreported.
    expect(same(machine_facts(DriverReport{0x2786, 8, 9, 46, 2475000, 1, 1}), x) &&
               same(machine_facts(DriverReport{0x2786, 8, 9, 46, 2475000, 99999, 200}), x),
           "implausible driver memory values: the row's");
}

// One id, two boards the PCI subsystem tells apart (#903): the Quadro GV100 (0x1DBA, 1627 MHz) and
// the TITAN V CEO Edition (subsystem 10DE:12EB, 1455 MHz), both 80 SMs and 32 GB. The CEO Edition's
// subsystem takes its row of `subsystems`, verified; any other subsystem, or none asked (a plan's
// board), is the row's board; an unreadable subsystem on this id prices the slower board,
// extrapolated. An id whose row lists no subsystem boards is the row whatever the subsystem.
void subsystem_boards() {
    const auto report = [](std::uint32_t subsystem, bool unread) {
        return DriverReport{0x1DBA, 7, 0, 80, 1455000, 848000, 4096, subsystem, unread};
    };
    const MachineFacts plan = machine_facts(report(0, false));
    expect(plan.source == FactSource::Verified && plan.sku == "Quadro GV100" &&
               plan.reference_clock_khz == 1627000 && !plan.subsystem_unknown,
           "0x1DBA, no subsystem asked: the Quadro GV100's row, verified");
    expect(same(machine_facts(report(0x10DE12BA, false)), plan),
           "0x1DBA, a subsystem the row does not list: the row's board");
    const MachineFacts ceo = machine_facts(report(0x10DE12EB, false));
    expect(ceo.source == FactSource::Verified && ceo.sku == "TITAN V CEO Edition" &&
               ceo.reference_clock_khz == 1455000 && ceo.memory_bus_bits == 4096 &&
               ceo.memory_clock_khz == plan.memory_clock_khz && ceo.vram_gib == 32 &&
               !ceo.driver_read,
           "0x1DBA, subsystem 10DE:12EB: the TITAN V CEO Edition, verified (" + ceo.sku + ", " +
               std::to_string(ceo.reference_clock_khz) + " kHz)");
    expect(
        same(machine_facts(DriverReport{0x1DBA, 7, 0, 80, 1912000, 0, 0, 0x10DE12EB, false}), ceo),
        "the CEO Edition's facts do not read the driver's clocks");
    const MachineFacts unread = machine_facts(report(0, true));
    expect(unread.source == FactSource::Extrapolated && unread.subsystem_unknown &&
               unread.sku == "Quadro GV100" && unread.reference_clock_khz == 1455000 &&
               unread.memory_clock_khz == plan.memory_clock_khz,
           "0x1DBA, subsystem unreadable: the slower board's clock, extrapolated (" +
               std::to_string(unread.reference_clock_khz) + " kHz)");
    const MachineFacts rtx4090 = machine_facts(DriverReport{0x2684, 8, 9, 128, 0, 0, 0});
    expect(same(machine_facts(DriverReport{0x2684, 8, 9, 128, 0, 0, 0, 0, true}), rtx4090) &&
               same(machine_facts(DriverReport{0x2684, 8, 9, 128, 0, 0, 0, 0x10DE12EB, false}),
                    rtx4090),
           "an id without subsystem boards: the row, whatever the subsystem");
    DeviceClass d =
        synthetic_device_class(0x1DBA, 7, 0, 80, std::size_t{6} << 20, std::size_t{32} << 30);
    d.pci_subsystem_id = 0x10DE12EB;
    expect(machine_facts_of(d).sku == "TITAN V CEO Edition",
           "machine_facts_of passes the class's subsystem");
    d.pci_subsystem_id     = 0;
    d.pci_subsystem_unread = true;
    expect(machine_facts_of(d).subsystem_unknown, "machine_facts_of passes an unread subsystem");
}

// Principle 7: a laptop is priced at the bottom of its published boost range (an RTX 4090 Laptop
// GPU runs 80 to 150 W, 1455 to 2040 MHz), whatever its driver reports; a laptop row without the
// bottom takes the lower of its top and the driver's clock on the grid.
void laptops_conservative() {
    for (const DriverReport report : {DriverReport{0x2717, 8, 9, 76, 2040000, 9001000, 256},
                                      DriverReport{0x2717, 8, 9, 76, 1755000, 9001000, 256},
                                      DriverReport{0x2717, 8, 9, 76, 0, 0, 0}}) {
        const MachineFacts f = machine_facts(report);
        expect(f.source == FactSource::Extrapolated && f.form == FormFactor::Laptop &&
                   f.reference_clock_khz == 1455000 && f.memory_clock_khz == 9000000 &&
                   !f.driver_read,
               "RTX 4090 Laptop GPU: the bottom of 1455-2040 MHz, whatever the driver says");
    }
    expect(
        machine_facts(DriverReport{0x2520, 8, 6, 30, 1703000, 7001000, 192}).reference_clock_khz ==
            1283000,
        "RTX 3060 Laptop GPU: 1283 MHz, the bottom of 1283-1703");
    // A laptop's OEM memory clock or bus width is not read as a memory variant: two laptops of
    // one name keep the row's memory and fingerprint alike.
    const MachineFacts slow_memory =
        machine_facts(DriverReport{0x2717, 8, 9, 76, 1755000, 8001000, 192});
    expect(slow_memory.memory_clock_khz == 9000000 && slow_memory.memory_bus_bits == 256 &&
               !slow_memory.driver_read,
           "RTX 4090 Laptop GPU on a slower or narrower memory report: the row's memory");
    const std::string row =
        R"({"schema":1,"gpus":[{"id":"0x2717","name":"x","chip":"ad103","cc":89,)"
        R"("segment":"geforce","form":"laptop","sms":76,"boost_mhz":2040,"bus_bits":256,)"
        R"("gbps":18.0,"memory_type":"GDDR6","tdp_w":150,"vram_gib":16,"pcie":4,)"
        R"("sources":["https://example.org/"]}]})";
    const std::vector<GpuFactsRow> table = parse_gpu_facts(row);
    const auto clock                     = [&](int driver_khz) {
        return machine_facts(DriverReport{0x2717, 8, 9, 76, driver_khz, 9001000, 256}, table)
            .reference_clock_khz;
    };
    const int low = static_cast<int>(std::llround(snap_to_fact_grid(1500000)));
    expect(clock(1500000) == low && low < 2040000,
           "no bottom given: a lower driver clock, on the grid");
    expect(clock(2400000) == 2040000, "no bottom given: never above the row's top");
    expect(clock(0) == 2040000, "no bottom given, no driver clock: the row's top");
    expect(machine_facts(DriverReport{0x2717, 8, 9, 76, 1500000, 9001000, 256}, table).driver_read,
           "no bottom given: the driver's clock was read");
    std::printf(
        "laptop 4090: %s\n",
        describe(machine_facts(DriverReport{0x2717, 8, 9, 76, 2040000, 9001000, 256})).c_str());
}

void grid() {
    expect(snap_to_fact_grid(0) == 0 && snap_to_fact_grid(-5) == 0, "the grid of 0 is 0");
    for (int k = -32; k <= 400; ++k) {
        const double p = std::exp2(k / 16.0);
        expect(std::abs(snap_to_fact_grid(p) / p - 1) < 1e-12, "a grid point is its own snap");
        expect(std::abs(snap_to_fact_grid(p * 1.02) / p - 1) < 1e-12, "+2 % snaps down");
        expect(std::abs(snap_to_fact_grid(p * 0.98) / p - 1) < 1e-12, "-2 % snaps up");
    }
    // The integers either side of each midpoint 2^((k+1/2)/16), up to 2^31, snap to the grid
    // points either side (the margin snap_to_fact_grid's comment states holds on this libm).
    for (int k = 0; k < 496; ++k) {
        const double mid = std::exp2((k + 0.5) / 16.0);
        const double lo = std::floor(mid), hi = std::ceil(mid);
        // Only where the integer stays within the half-step on its side.
        if (lo >= std::exp2((k - 0.5) / 16.0)) {
            expect(snap_to_fact_grid(lo) == std::exp2(k / 16.0), "below a midpoint snaps down");
        }
        if (hi < std::exp2((k + 1.5) / 16.0)) {
            expect(snap_to_fact_grid(hi) == std::exp2((k + 1) / 16.0), "above a midpoint snaps up");
        }
    }

    // The hand-worked grid points shared with the audit's port (tests/test_facts_vs_driver.py):
    // tests/fixtures/facts/grid_points.txt, one "driver_khz stored_khz" pair a line.
    std::ifstream points(std::filesystem::path(NINFERNO_SOURCE_DIR) /
                         "tests/fixtures/facts/grid_points.txt");
    expect(points.good(), "the grid points fixture is readable");
    int read_points = 0;
    for (std::string line; std::getline(points, line);) {
        if (line.empty() || line[0] == '#') { continue; }
        std::istringstream fields(line);
        long long driver_khz = 0, stored_khz = 0;
        expect(static_cast<bool>(fields >> driver_khz >> stored_khz),
               "a grid point parses: " + line);
        expect(std::llround(snap_to_fact_grid(static_cast<double>(driver_khz))) == stored_khz,
               "grid point of " + std::to_string(driver_khz) + " kHz");
        ++read_points;
    }
    expect(read_points >= 20, "the fixture holds the grid points");
    double last = 0;
    for (double x = 1000; x < 4e6; x *= 1.003) {
        const double s = snap_to_fact_grid(x);
        expect(s >= last, "the grid is monotonic");
        expect(std::abs(std::log2(s / x)) <= 1.0 / 32 + 1e-12, "within half a step");
        last = s;
    }
    // An unknown id: the driver's clocks on the grid, so stock and factory-overclocked boards of
    // one unlisted kind land on the same point; the bus width is kept.
    const MachineFacts u =
        machine_facts(DriverReport{0, 12, 0, 48, 2500000, 14001000, 192}, gpu_facts_table());
    const MachineFacts oc = machine_facts(DriverReport{0, 12, 0, 48, 2530000, 14001000, 192});
    expect(u.source == FactSource::Extrapolated && u.sku.empty(), "unknown: extrapolated");
    expect(u.reference_clock_khz == oc.reference_clock_khz,
           "a 1.2 % overclock snaps to the same clock");
    expect(u.memory_bus_bits == 192, "the bus width is kept");
    expect(u.reference_clock_khz == static_cast<int>(std::llround(std::exp2(
                                        std::floor(16 * std::log2(2500000.0) + 0.5) / 16))),
           "the clock is the grid point");
    std::printf("unknown sm120 48 SM, driver 2500 MHz / 14001 MHz: %s\n", describe(u).c_str());
}

// The row's memory reaches the facts and gives a memory channel its width; a board off the table
// has no memory named and goes by its memory clock, as every board did before the rows named it.
void memory_types() {
    const MachineFacts sff =
        machine_facts(DriverReport{0x2C33, 12, 0, 70, 1342000, 9000000, 192}, gpu_facts_table());
    expect(sff.source == FactSource::Verified && sff.memory_type == MemoryType::Gddr7 &&
               dram_channel_bits(sff.memory_type, sff.memory_clock_khz) == 8 &&
               dram_channel_bits(MemoryType::Unknown, sff.memory_clock_khz) == 16,
           "RTX PRO 4000 Blackwell SFF Edition: GDDR7 at 18 Gbit/s has channels of 8 bits");
    const MachineFacts ada =
        machine_facts(DriverReport{0x2684, 8, 9, 128, 2520000, 10501000, 384}, gpu_facts_table());
    expect(ada.memory_type == MemoryType::Gddr6x &&
               dram_channel_bits(ada.memory_type, ada.memory_clock_khz) == 16,
           "RTX 4090: GDDR6X, channels of 16 bits");
    const MachineFacts unknown =
        machine_facts(DriverReport{0, 12, 0, 48, 2500000, 14001000, 192}, gpu_facts_table());
    expect(unknown.memory_type == MemoryType::Unknown &&
               dram_channel_bits(unknown.memory_type, unknown.memory_clock_khz) == 8 &&
               dram_channel_bits(MemoryType::Unknown, 9000000) == 16,
           "a board off the table: no memory named, its channels by its memory clock");
    for (const MemoryType t :
         {MemoryType::Gddr5, MemoryType::Gddr6, MemoryType::Gddr6x, MemoryType::Hbm2,
          MemoryType::Hbm2e, MemoryType::Hbm3, MemoryType::Hbm3e}) {
        expect(dram_channel_bits(t, 14001000) == 16 && to_string(t) != "unknown",
               "a named memory but GDDR7 has channels of 16 bits at any clock");
    }
}

void mig_and_zero_clocks() {
    // A MIG slice of an A100 (14 of 108 SMs) whose driver reports no clocks: the board's facts,
    // labelled extrapolated, with its share of the bandwidth.
    const MachineFacts slice = machine_facts(DriverReport{0x20B0, 8, 0, 14, 0, 0, 0});
    expect(slice.source == FactSource::Extrapolated, "MIG slice: extrapolated");
    expect(slice.has_roofline() && slice.reference_clock_khz == 1410000,
           "MIG slice: the table's clock");
    expect(std::abs(slice.share - 14.0 / 108) < 1e-12, "MIG slice: its share of the bandwidth");
    expect(std::abs(slice.dram_gbps() - 1555.2 * 14 / 108) < 1e-6, "MIG slice: bandwidth");
    // A slice whose driver reports its own part of the memory (a narrower bus, a lower clock) is
    // not a memory variant: the share prices that part once.
    const MachineFacts reported = machine_facts(DriverReport{0x20B0, 8, 0, 14, 0, 1000000, 640});
    expect(reported.memory_bus_bits == 5120 &&
               reported.memory_clock_khz == slice.memory_clock_khz &&
               std::abs(reported.dram_gbps() - slice.dram_gbps()) < 1e-6,
           "MIG slice reporting its memory: the board's memory times the share, once");
    // Two MIG GPU instances of one compute size and different memory (#906): the A100 SXM4 40GB's
    // 1g.5gb and 1g.10gb (NVIDIA's MIG profile table: 1/7 of the SMs each, 1/8 and 2/8 of the
    // memory slices, which carry the controllers). Their reported memory (a little under the
    // profile's, the driver's reserve) prices the bandwidth; the SMs still price the compute.
    const auto gi = [](std::uint64_t mib) {
        return machine_facts(DriverReport{
            .pci_device_id = 0x20B0, .major = 8, .minor = 0, .sms = 14, .global_bytes = mib << 20});
    };
    const MachineFacts g5 = gi(4864), g10 = gi(9984);
    expect(g5.share == slice.share && g10.share == slice.share,
           "MIG GPU instances: the SM share prices the compute");
    expect(std::abs(g5.memory_share - 4864.0 / 40960) < 1e-12 &&
               std::abs(g10.memory_share - 9984.0 / 40960) < 1e-12,
           "MIG GPU instances: the reported memory over the board's prices the bandwidth");
    expect(std::abs(g5.dram_gbps() - 1555.2 * 4864 / 40960) < 1e-6 &&
               g10.dram_gbps() > 2 * g5.dram_gbps() * 0.99 && g10.dram_gbps() <= 1555.2 * 0.25,
           "1g.10gb sees about twice 1g.5gb's bandwidth, under the published 2/8");
    expect(gi(1ULL << 20).memory_share == 1.0,
           "a memory above the board's: the share is capped at 1");
    expect(slice.memory_share == slice.share, "a slice reporting no memory: its SM share");
    expect(machine_facts(DriverReport{.pci_device_id = 0x20B0,
                                      .major         = 8,
                                      .minor         = 0,
                                      .sms           = 108,
                                      .global_bytes  = 40ULL << 30})
                   .memory_share == 1.0,
           "the whole board: its whole bandwidth");
    // The whole A100 with zero clocks (a WSL driver): verified table facts.
    const MachineFacts whole = machine_facts(DriverReport{0x20B0, 8, 0, 108, 0, 0, 0});
    expect(whole.source == FactSource::Verified && std::abs(whole.dram_gbps() - 1555.2) < 1e-6,
           "zero clocks on a known id: the table");
    // Unknown id, zero clocks: nothing known, no roofline (the cost model stands aside).
    const MachineFacts none = machine_facts(DriverReport{0, 8, 0, 14, 0, 0, 0});
    expect(none.source == FactSource::None && !none.has_roofline() && none.dram_gbps() == 0,
           "unknown id, zero clocks: none");
    // Clock but no memory clock: extrapolated, still no roofline.
    const MachineFacts half = machine_facts(DriverReport{0, 8, 9, 30, 2000000, 0, 128});
    expect(half.source == FactSource::Extrapolated && !half.has_roofline(),
           "half known: no roofline");
}

void device_class_wiring() {
    DeviceClass d =
        synthetic_device_class(0x2B85, 12, 0, 170, std::size_t{96} << 20, std::size_t{32} << 30);
    expect(d.facts.source == FactSource::None && d.dram_gbps() == 0,
           "a synthetic class has no facts until asked");
    d.facts = machine_facts_of(d);
    expect(d.facts.source == FactSource::Verified && std::abs(d.dram_gbps() - 1792) < 1e-9,
           "machine_facts_of: the 5090's row");
    expect(board_of(d).dram_gbps == d.dram_gbps(), "the board distance reads the facts");
    expect(d.facts.l2_mib == 96, "machine_facts_of: the 5090's L2 from its row");
    expect(machine_facts(DriverReport{0x2684, 8, 9, 128, 2520000, 10501000, 384}).l2_mib == 72 &&
               machine_facts(DriverReport{0x26B9, 8, 9, 142, 2520000, 9001000, 384}).l2_mib == 96,
           "L2 is SKU-specific: RTX 4090 and L40S share AD102 but have 72 and 96 MiB");
    expect(machine_facts(DriverReport{0x1F09, 7, 5, 22, 0, 0, 0}).l2_mib == 0,
           "the TU106 1660 SUPER keeps unknown L2, not TU116's capacity");
    // Sub-MiB and fractional-MiB caches must reach the byte-valued planning view intact.
    expect(registry_driver_view(*find_gpu_facts(0x1FF2)).l2_bytes == 524288 &&
               registry_driver_view(*find_gpu_facts(0x2584)).l2_bytes == 1572864,
           "T400 4GB and RTX 3050 6GB: 512 KiB and 1536 KiB, without integer truncation");
    // A GTX 1660 SUPER on TU106: no tensor cores by the table's fact though its chip has them. The
    // synthetic class takes the fact as the query does, and borrows only from chips without
    // tensor cores (TU116, TU117), never from TU102/TU104.
    const DeviceClass gtx =
        synthetic_device_class(0x1F09, 7, 5, 22, std::size_t{1} << 20, std::size_t{6} << 30);
    expect(gtx.chip == "tu106" && gtx.features.mma_slow, "GTX on TU106: mma_slow");
    expect(gtx.similar_chips() == std::vector<std::string>{"tu116", "tu117"},
           "GTX on TU106: similar to TU116/TU117 only");
    expect(gpu_similar_chips(7, 5, 36, "tu106") == std::vector<std::string>{"tu104", "tu102"},
           "an RTX board on TU106: similar to TU104/TU102");
    const auto chain = gtx.similarity_chain();
    for (const char* tensor : {"tu102", "tu104"}) {
        expect(std::find(chain.begin(), chain.end(), tensor) == chain.end(),
               std::string("GTX on TU106: ") + tensor + " not in its similarity chain");
    }
}

// One source for mma_slow: the table's row where it has the id, the chip's only where it has none.
void mma_slow_one_source() {
    // Every TU116 / TU117 board the table lists and the GTX 16 boards of TU106 (0x1F09 GTX 1660
    // SUPER, 0x1F0A GTX 1650) carry it; the RTX boards of TU106 do not.
    for (const std::uint32_t id : {0x1F09u, 0x1F0Au, 0x2182u, 0x21C4u, 0x2184u, 0x2187u, 0x2188u,
                                   0x1F82u, 0x1FF2u, 0x1FB1u, 0x1FF0u}) {
        const GpuFactsRow* r = find_gpu_facts(id);
        char hex[16];
        std::snprintf(hex, sizeof(hex), "0x%04X", id);
        expect(r != nullptr && r->mma_slow, std::string(hex) + ": listed with mma_slow");
        const DeviceClass d = synthetic_device_class(id, 7, 5, r != nullptr ? r->sms : 0,
                                                     std::size_t{1} << 20, std::size_t{4} << 30);
        expect(d.features.mma_slow, std::string(hex) + ": the class is mma_slow");
    }
    for (const std::uint32_t id : {0x1F02u, 0x1F06u, 0x1F07u, 0x1F08u}) {
        expect(!synthetic_device_class(id, 7, 5, 36, std::size_t{4} << 20, std::size_t{8} << 30)
                    .features.mma_slow,
               "an RTX board on TU106 has tensor cores");
    }
    // The table is authoritative: a row's fact stands against its chip either way.
    MachineFacts listed;
    listed.sku      = "a listed board";
    listed.mma_slow = false;
    expect(!board_mma_slow(listed, 7, 5, "tu116"), "a row without mma_slow wins over TU116");
    listed.mma_slow = true;
    expect(board_mma_slow(listed, 7, 5, "tu106"), "a row with mma_slow wins over TU106");
    // An id the table lacks: the chip's fact, by the id's block (0x1F99, TU117) or, the id
    // unknown, by the SM-count guess (a 16-SM Turing is TU117, the conservative label).
    const MachineFacts unlisted;
    expect(board_mma_slow(unlisted, 7, 5, "tu117") && !board_mma_slow(unlisted, 7, 5, "tu106") &&
               !board_mma_slow(unlisted, 8, 6, "tu116"),
           "unlisted: the chip's fact, Turing only");
    expect(find_gpu_facts(0x1F99) == nullptr &&
               synthetic_device_class(0x1F99, 7, 5, 16, std::size_t{1} << 20, std::size_t{4} << 30)
                   .features.mma_slow,
           "0x1F99 (TU117 block, not listed): mma_slow by the chip");
    expect(synthetic_device_class(0, 7, 5, 16, std::size_t{1} << 20, std::size_t{4} << 30)
               .features.mma_slow,
           "unknown id, 16 SMs: TU117 by the SM count, mma_slow");
    // A listed id on another architecture is not the row: the chip decides.
    expect(!synthetic_device_class(0x21C4, 8, 6, 22, std::size_t{1} << 20, std::size_t{4} << 30)
                .features.mma_slow,
           "a listed id reported by another architecture: not the row's fact");
}

void malformed_tables_refused() {
    const auto refused = [](std::string_view text, const char* what) {
        try {
            (void)parse_gpu_facts(text);
        } catch (const std::exception&) { return; }
        expect(false, std::string("refused: ") + what);
    };
    const std::string row =
        R"({"id":"0x2684","name":"x","chip":"ad102","cc":89,"segment":"geforce","form":"desktop",)"
        R"("sms":128,"boost_mhz":2520,"bus_bits":384,"gbps":21.0,"memory_type":"GDDR6X",)"
        R"("tdp_w":450,"vram_gib":24,"pcie":4,)";
    const std::string src = R"("sources":["https://example.org/"]})";
    expect(parse_gpu_facts(R"({"schema":1,"gpus":[)" + row + src + "]}").size() == 1, "one row");
    refused(R"({"schema":1,"gpus":[)" + row + R"("sources":[]}]})", "a row without a source");
    refused(R"({"schema":1,"gpus":[)" + row + R"("sources":["http://x"]}]})",
            "a plain-http source");
    refused(R"({"schema":1,"gpus":[)" + row + src + "," + row + src + "]}", "a repeated id");
    refused(R"({"schema":2,"gpus":[]})", "another schema");
    std::string no_memory = row;
    no_memory.erase(no_memory.find("\"memory_type\""),
                    std::string("\"memory_type\":\"GDDR6X\",").size());
    refused(R"({"schema":1,"gpus":[)" + no_memory + src + "]}", "a row without its memory");
    std::string odd_memory = row;
    odd_memory.replace(odd_memory.find("GDDR6X"), 6, "GDDR6Y");
    refused(R"({"schema":1,"gpus":[)" + odd_memory + src + "]}",
            "a memory the table does not know");
    std::string desktop_min = row;
    desktop_min.replace(desktop_min.find("\"bus_bits\""), 0, "\"boost_min_mhz\":1500,");
    refused(R"({"schema":1,"gpus":[)" + desktop_min + src + "]}", "boost_min_mhz on a desktop");
    std::string laptop_min = desktop_min;
    laptop_min.replace(laptop_min.find("desktop"), 7, "laptop");
    expect(parse_gpu_facts(R"({"schema":1,"gpus":[)" + laptop_min + src + "]}")[0].boost_min_mhz ==
               1500,
           "boost_min_mhz on a laptop");
    laptop_min.replace(laptop_min.find("1500"), 4, "2600");
    refused(R"({"schema":1,"gpus":[)" + laptop_min + src + "]}", "boost_min_mhz above boost_mhz");
    std::string bad = row;
    bad.replace(bad.find("\"pcie\":4"), 8, "\"pcie\":0");
    refused(R"({"schema":1,"gpus":[)" + bad + src + "]}", "PCIe generation 0");
    const std::string ceo =
        R"({"id":"0x10DE12EB","name":"y","boost_mhz":1455,"sources":["https://example.org/"]})";
    const auto with_subsystems = [&](const std::string& list) {
        return std::string(R"({"schema":1,"gpus":[)") + row + R"("subsystems":[)" + list + "]," +
               src.substr(0, src.size() - 1) + "}]}";
    };
    const std::vector<GpuFactsRow> one = parse_gpu_facts(with_subsystems(ceo));
    expect(one.size() == 1 && one[0].subsystems.size() == 1 &&
               one[0].subsystems[0].id == 0x10DE12EB && one[0].subsystems[0].boost_mhz == 1455 &&
               one[0].subsystems[0].gbps == 21.0 && one[0].subsystems[0].bus_bits == 384,
           "a subsystem board: its values, the row's elsewhere");
    refused(with_subsystems(ceo + "," + ceo), "a repeated subsystem");
    std::string short_id = ceo;
    short_id.replace(short_id.find("0x10DE12EB"), 10, "0x12EB");
    refused(with_subsystems(short_id), "a subsystem id of four digits");
    std::string prefixed = ceo;
    prefixed.replace(prefixed.find("0x10DE12EB"), 10, "0x0x12EB12");
    refused(with_subsystems(prefixed), "a subsystem id with a second 0x");
    std::string no_vendor = ceo;
    no_vendor.replace(no_vendor.find("0x10DE12EB"), 10, "0x000012EB");
    refused(with_subsystems(no_vendor), "a subsystem id without a vendor");
    std::string same_board = ceo;
    same_board.replace(same_board.find("1455"), 4, "2520");
    refused(with_subsystems(same_board), "a subsystem board that does not differ from the row");
    std::string extra = ceo;
    extra.replace(extra.find("\"boost_mhz\""), 0, "\"sms\":40,");
    refused(with_subsystems(extra), "a subsystem key machine_facts does not read");
    std::string odd_bus = ceo;
    odd_bus.replace(odd_bus.find("\"boost_mhz\""), 0, "\"bus_bits\":100,");
    refused(with_subsystems(odd_bus), "a subsystem bus of no whole 32-bit channels");
    std::string laptop = with_subsystems(ceo);
    laptop.replace(laptop.find("desktop"), 7, "laptop");
    laptop.replace(laptop.find("\"bus_bits\""), 0, "\"boost_min_mhz\":1500,");
    refused(laptop, "a laptop row listing subsystem boards");
    // --plan-device names a variant as a board of its own (#903): its name, as that lookup
    // compares names, names no row and no other variant.
    std::string as_row = ceo;
    as_row.replace(as_row.find("\"name\":\"y\""), 10, "\"name\":\" NVIDIA X \"");
    refused(with_subsystems(as_row), "a subsystem named as its row");
    std::string twin = ceo;
    twin.replace(twin.find("0x10DE12EB"), 10, "0x10DE12EC");
    twin.replace(twin.find("\"name\":\"y\""), 10, "\"name\":\"GeForce Y\"");
    // One name for two ids is one board under two vendors: equal values parse, others do not.
    expect(parse_gpu_facts(with_subsystems(ceo + "," + twin))[0].subsystems.size() == 2,
           "two ids of one board (one name, equal values)");
    std::string twin_slower = twin;
    twin_slower.replace(twin_slower.find("\"boost_mhz\""), 0, "\"tdp_w\":200,");
    refused(with_subsystems(ceo + "," + twin_slower), "two subsystems of one name, other values");
    std::string blank = ceo;
    blank.replace(blank.find("\"name\":\"y\""), 10, "\"name\":\"   \"");
    refused(with_subsystems(blank), "a subsystem name of only white space");
    std::string other = twin;
    other.replace(other.find("GeForce Y"), 9, "Y Prime");
    expect(parse_gpu_facts(with_subsystems(ceo + "," + other))[0].subsystems.size() == 2,
           "two subsystems of two names");
}

} // namespace

int main() {
    try {
        table_well_formed();
        lab_cards_old_vs_new();
        deterministic_and_driver_blind();
        memory_variants();
        memory_types();
        subsystem_boards();
        laptops_conservative();
        grid();
        mig_and_zero_clocks();
        device_class_wiring();
        mma_slow_one_source();
        malformed_tables_refused();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: threw " << e.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "PASS" : "FAILED") << " (" << gpu_facts_table().size()
              << " rows)\n";
    return failures == 0 ? 0 : 1;
}
