// What the sparse MoE's Q4/Q5 groupwise prefill frontier rests on (#616 step 3), host only, no GPU:
// sparse_moe_q4_groupwise_frontier_answer for every target SKU of the reference table
// (core/data/gpu_facts.json): Measured, Carried (donor, distance), Incomplete (the nearest entry
// has a fact unknown) or None (the table's declared literal), in the vocabulary of the measured
// gates. Compared with table_dispositions/dispositions.txt (keyed by PCI id; --update rewrites it,
// from the code under test, so it only pins what the code does). Also checks that the answer's
// value is the one the production lookup returns on the same board, that every measured board
// answers Measured for itself, that a literal has no donor, that a board at exactly the reach is
// Carried and one with its bandwidth unknown is Incomplete, the counts per disposition that
// docs/maintainer/table-dispositions.md quotes, and a few SKUs whose answer is written by hand from
// the measurement comments beside the table (the independent check).
#include "core/device_class.h"
#include "core/gate_atlas.h"
#include "core/machine_facts.h"
#include "core/measured_boards.h"
#include "core/weight.h"
#include "ops/generic/selector_facts.h"
#include "ops/sparse_moe/prefill/sparse_moe_prefill.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>

namespace {

using namespace ninferno;
namespace detail  = ninferno::ops::detail;
namespace generic = ninferno::ops::detail::generic;
using measured::Disposition;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok && ++failures <= 20) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

std::string board_text(const std::optional<Board>& b) {
    if (!b) return "-";
    char buf[96];
    std::snprintf(buf, sizeof buf, "sm%d%d/%dsm/%gMiB/%gGBps", b->major, b->minor, b->sms,
                  static_cast<double>(b->l2_mib), b->dram_gbps);
    return buf;
}

// Rows per disposition, over the target SKUs; the counts docs/maintainer/table-dispositions.md
// quotes (a change of either moves both, or this test fails).
struct Counts {
    int measured = 0, carried = 0, incomplete = 0, none = 0;

    void add(Disposition d) {
        switch (d) {
        case Disposition::Measured:
            ++measured;
            break;
        case Disposition::Carried:
            ++carried;
            break;
        case Disposition::Incomplete:
            ++incomplete;
            break;
        default:
            ++none;
            break;
        }
    }
};

std::string dump(Counts& counts) {
    std::ostringstream out;
    out << "# PCI id SKU | q4 frontier: disposition donor distance min_tokens\n";
    for (const GpuFactsRow& row : gpu_facts_table()) {
        if (!row.target) continue;
        const auto frontier =
            detail::sparse_moe_q4_groupwise_frontier_answer(measured::table_board(row));
        counts.add(frontier.disposition);
        char buf[64];
        std::snprintf(buf, sizeof buf, "0x%04X ", static_cast<unsigned>(row.pci_device_id));
        out << buf << row.name << " | q4 " << measured::disposition_name(frontier.disposition)
            << ' ' << board_text(frontier.donor) << ' ';
        std::snprintf(buf, sizeof buf, "%.2f", frontier.distance);
        out << buf << ' ' << frontier.min_tokens << '\n';
    }
    return out.str();
}

void check_against_production() {
    // The answer's value is the production lookup's on the same board (a substituted class).
    for (const generic::FactsBoard& fb : generic::kFactsBoards) {
        const DeviceClass d = generic::board_device_class(fb);
        const ScopedDeviceClass scoped(d);
        const Board board   = board_of(device_class());
        const auto frontier = detail::sparse_moe_q4_groupwise_frontier_answer(board);
        expect(frontier.min_tokens == detail::sparse_moe_prefill_min_tokens(
                                          QType::Q4_G64_FP16, QType::Q5_G64_FP16, false),
               std::string("frontier answer differs from the prefill minimum on ") + fb.name);
    }
}

void check_measured_boards_and_fallback() {
    for (const Board& b : {measured::kRtx5090, measured::kRtx4090, measured::kRtx3090}) {
        const auto f = detail::sparse_moe_q4_groupwise_frontier_answer(b);
        expect(f.disposition == Disposition::Measured && f.distance == 0 && f.donor,
               "a measured board's frontier is Measured");
    }
    // The V100 is far from every measured board: the declared literal.
    const auto f = detail::sparse_moe_q4_groupwise_frontier_answer(measured::kV100Sxm2);
    expect(f.disposition == Disposition::None && !f.donor &&
               f.min_tokens == detail::kSparseMoePrefillQ4Q5Min,
           "the V100 takes the frontier fallback literal");
    // A fact unknown against the nearest entry is Incomplete, not None, and still takes the
    // literal: the RTX 3090's row with its L2 unknown.
    Board no_l2_3090  = measured::kRtx3090;
    no_l2_3090.l2_mib = 0;
    const auto fi     = detail::sparse_moe_q4_groupwise_frontier_answer(no_l2_3090);
    expect(fi.disposition == Disposition::Incomplete && !fi.donor &&
               fi.min_tokens == detail::kSparseMoePrefillQ4Q5Min,
           "a 3090 without its L2 is Incomplete, with the literal");
}

// The reach is inclusive, and an unknown bandwidth counts as an unknown L2 does.
void check_reach_edge_and_unknown_bandwidth() {
    // A 4090 with twice the SMs is at exactly 1.0 of the 4090 (one doubling of the SMs; the L2 and
    // the bandwidth are the row's), which is kCarryDistance.
    Board twice = measured::kRtx4090;
    twice.sms   = 2 * measured::kRtx4090.sms;
    expect(board_distance(twice, measured::kRtx4090) == 1.0 && measured::kCarryDistance == 1.0,
           "a 4090 with twice the SMs is at exactly the reach");
    const auto f = detail::sparse_moe_q4_groupwise_frontier_answer(twice);
    expect(f.disposition == Disposition::Carried && f.distance == 1.0 && f.donor &&
               measured::same_board_facts(*f.donor, measured::kRtx4090),
           "a board at exactly the reach of the 4090 carries its frontier");
    // A 5090 whose bandwidth is unknown, its L2 known: no row is complete for it and the nearest
    // by plain distance is the 5090's own, so Incomplete with the literal.
    Board no_dram_5090     = measured::kRtx5090;
    no_dram_5090.dram_gbps = 0;
    const auto fi = detail::sparse_moe_q4_groupwise_frontier_answer(no_dram_5090);
    expect(fi.disposition == Disposition::Incomplete && !fi.donor && fi.distance == 0 &&
               fi.min_tokens == detail::kSparseMoePrefillQ4Q5Min,
           "a 5090 without its bandwidth is Incomplete, with the frontier literal");
    // The edge from the other side: the same doubled 4090 with its L2 unknown. The distance is
    // still exactly 1.0 (|log2| of the SM ratio is 1; an unknown L2 adds 0, as does the equal
    // bandwidth), so the nearest entry by plain distance is at the reach and is within it: the
    // edge is in. No entry is complete for the board, so Incomplete with the literal, no donor.
    Board twice_no_l2  = twice;
    twice_no_l2.l2_mib = 0;
    expect(board_distance(twice_no_l2, measured::kRtx4090) == 1.0,
           "a doubled 4090 without its L2 is still at exactly the reach");
    const auto ef = detail::sparse_moe_q4_groupwise_frontier_answer(twice_no_l2);
    expect(ef.disposition == Disposition::Incomplete && !ef.donor &&
               ef.min_tokens == detail::kSparseMoePrefillQ4Q5Min,
           "a board at exactly the reach with an unknown L2 is Incomplete, with the frontier "
           "literal");
}

// An entry of a local table: a measured board and a tag to tell the donors apart.
struct TaggedEntry {
    Board board;
    int tag;
};

// Two entries at the same distance from the board: the earlier one answers (the tie rule of
// nearest_known_measured, "ties to the earlier").
void check_tie_to_the_earlier() {
    Board small               = measured::kRtx4090;
    small.sms                 = measured::kRtx4090.sms / 2;
    Board large               = measured::kRtx4090;
    large.sms                 = 2 * measured::kRtx4090.sms;
    const TaggedEntry table[] = {{small, 1}, {large, 2}};
    expect(board_distance(measured::kRtx4090, small) == 1.0 &&
               board_distance(measured::kRtx4090, large) == 1.0,
           "the two entries are equally far from the 4090");
    const auto a = measured::table_answer(std::span<const TaggedEntry>(table), measured::kRtx4090,
                                          measured::kCarryDistance);
    expect(a.disposition == Disposition::Carried && a.entry != nullptr && a.entry->tag == 1,
           "a tie between two entries goes to the earlier");
    const TaggedEntry reversed[] = {{large, 2}, {small, 1}};
    const auto b                 = measured::table_answer(std::span<const TaggedEntry>(reversed),
                                                          measured::kRtx4090, measured::kCarryDistance);
    expect(b.disposition == Disposition::Carried && b.entry != nullptr && b.entry->tag == 2,
           "a tie between two entries goes to the earlier, in either order");
}

// One SKU's answer written by hand from the measurement or the distance recorded in the source
// beside the table (not read off the code under test): the disposition and the first T, and the
// distance and the donor where the source names them.
struct Expected {
    std::uint32_t id;
    const char* why;
    Disposition disposition;
    int min_tokens;
    double distance    = -1;      // < 0: not checked
    const Board* donor = nullptr; // null: the donor's identity is not checked (its presence is)
};

void check_hand_written() {
    constexpr Disposition M = Disposition::Measured, C = Disposition::Carried,
                          N = Disposition::None;
    const Expected rows[]   = {
        // sparse_moe_prefill_plan.cpp: the 5090 and the 4090 measured 47, the 3090 17.
        {0x2B85, "RTX 5090: a row of the table", M, 47},
        {0x2684, "RTX 4090: a row of the table", M, 47},
        {0x2204, "RTX 3090: a row of the table", M, 17},
        // measured_boards.h (kCarryDistance): the 4090 D is 0.17 from the 4090, the 3090 Ti 0.14
        // from the 3090.
        {0x2685, "RTX 4090 D: a variant of the 4090", C, 47, 0.17, &measured::kRtx4090},
        {0x2203, "RTX 3090 Ti: a variant of the 3090", C, 17, 0.14, &measured::kRtx3090},
        // No row of their own and none in reach: the literal, 47.
        {0x2C02, "RTX 5080: beyond kCarryDistance of the 5090", N, 47},
        {0x2BB3, "RTX PRO 5000 Blackwell: just outside the 5090's reach", N, 47},
        {0x2503, "RTX 3060: beyond kCarryDistance of the 3090", N, 47},
        {0x2484, "RTX 3070: beyond kCarryDistance of the 3090", N, 47},
        // measured_boards.h: the 4090's entries on the 4080 SUPER (1.2) are out of reach.
        {0x2702, "RTX 4080 SUPER: beyond kCarryDistance of the 4090", N, 47},
        {0x2803, "RTX 4060 Ti 8GB: beyond kCarryDistance of the 4090", N, 47},
        // Sourced L2 capacities complete these boards. Distances are independently calculated
        // from the published SMs, bandwidth and L2: |log2(SM ratio)| + |log2(BW ratio)| +
        // 0.5 * |log2(L2 ratio)|, all below the unchanged 1.0 carry threshold.
        {0x2237, "A10G: 6 MiB, near the 3090", C, 17, 0.677, &measured::kRtx3090},
        {0x220A, "RTX 3080 12GB: 6 MiB, near the 3090", C, 17, 0.266, &measured::kRtx3090},
        {0x2BB5, "RTX PRO 6000 Server: 128 MiB, near the 5090", C, 47, 0.353, &measured::kRtx5090},
        {0x26B9, "L40S: 96 MiB, near the 4090", C, 47, 0.580, &measured::kRtx4090},
    };
    for (const Expected& e : rows) {
        const GpuFactsRow* row = find_gpu_facts(e.id);
        if (row == nullptr) {
            expect(false, std::string("no facts row for ") + e.why);
            continue;
        }
        const auto frontier =
            detail::sparse_moe_q4_groupwise_frontier_answer(measured::table_board(*row));
        const std::string what = std::string(" for ") + e.why;
        expect(frontier.disposition == e.disposition, "frontier disposition" + what);
        expect(frontier.min_tokens == e.min_tokens, "frontier min tokens" + what);
        if (e.distance >= 0) {
            expect(std::abs(frontier.distance - e.distance) < 0.005, "frontier distance" + what);
        }
        // A board answers exactly on Measured and Carried, and it is the one the source names.
        expect(frontier.donor.has_value() == (e.disposition != N),
               "frontier donor presence" + what);
        if (e.donor != nullptr) {
            expect(frontier.donor && measured::same_board_facts(*frontier.donor, *e.donor),
                   "frontier donor" + what);
        }
    }
}

// The counts docs/maintainer/table-dispositions.md quotes over the 156 target SKUs
// (measured / carried / incomplete / none).
void check_counts(const Counts& c) {
    expect(c.measured == 4 && c.carried == 22 && c.incomplete == 0 && c.none == 130,
           "frontier counts differ from the document");
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool update = false;
        for (int i = 1; i < argc; ++i) update = update || std::string_view(argv[i]) == "--update";
        check_against_production();
        check_measured_boards_and_fallback();
        check_reach_edge_and_unknown_bandwidth();
        check_tie_to_the_earlier();
        Counts counts;
        const std::string now = dump(counts);
        check_hand_written();
        check_counts(counts);
        const std::filesystem::path path =
            std::filesystem::path(NINFERNO_TABLE_DISPOSITIONS_DIR) / "dispositions.txt";
        if (update) {
            std::filesystem::create_directories(path.parent_path());
            std::ofstream file(path, std::ios::binary);
            file << now;
            std::cout << "wrote " << path.string() << '\n';
        } else {
            std::ifstream file(path, std::ios::binary);
            const std::string was((std::istreambuf_iterator<char>(file)),
                                  std::istreambuf_iterator<char>());
            if (was != now) {
                std::cerr << "table dispositions: " << path.string()
                          << (was.empty() ? " is missing" : " differs from this build's answers")
                          << " (run with --update after a change that means to move them)\n";
                ++failures;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "table dispositions: " << e.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
