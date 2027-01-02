// The int8 ring tile's border past eight tokens, held to whole rounds of real models (DECISIONS
// 186). A row of tests/fixtures/ring_border/rounds.json is one kind of round that a server timed by
// turns with some of the model's matrices on the tile and with them on the routes of their ranking,
// all else alike: the medians, each as the companion's trial leaves the round (core/weight_walk.h).
// Where the trial ends the companion of the round on the tile, its matrices stay there without one.
//
// The tree's answers for those matrices (ring_verify_schedule) say which of the two rounds it runs;
// where it sends them two ways, a round between the two, by the weights on either. Its loss is what
// that takes over the shorter one. No GPU.
//
// Then the int4 weights with zero points (AWQ, GPTQ; DECISIONS 497) on every board of the facts
// table that has the tile: the widths and the bits a round has it in, and the exact profile, whose
// bytes the boards of one architecture share and so its kernel too.

#include "core/device_class.h"
#include "core/machine_facts.h"
#include "core/weight_walk_shape.h"
#include "ops/generic/generic_ring_shape.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/route_analyzer.h"
#include "ops/generic/selector_facts.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninferno;
namespace generic = ninferno::ops::detail::generic;
using Json        = nlohmann::json;

namespace {

// Of a round, percent. The rounds of one side lie within 0.2 % of each other.
constexpr double kWorst = 0.5, kMean = 0.1;

// The lab's card of that name (the fixture's PCI ids) from its row of the board registry.
DeviceClass board_of(const Json& ids, const std::string& name) {
    const auto id =
        static_cast<std::uint32_t>(std::stoul(ids.at(name).get<std::string>(), nullptr, 16));
    return generic::board_device_class(generic::registry_facts_board(name.c_str(), id));
}

// The part of the row's weights that the tree gives the tile.
double on_the_tile(const Json& row, const DeviceClass& board) {
    const std::int32_t tokens =
        row.at("requests").get<std::int32_t>() * row.at("tokens").get<std::int32_t>();
    const bool followed = weight_walk_rule(board).has_value();
    double all = 0.0, tile = 0.0;
    for (const Json& m : row.at("matrices")) {
        const auto qtype = ops::route_analyzer::format_of_name(m.at(0).get<std::string>());
        if (!qtype) throw std::invalid_argument("no format " + m.at(0).get<std::string>());
        const int n = m.at(1), k = m.at(2), count = m.at(4);
        const bool gated = m.at(3).get<std::string>() == "swiglu";
        const generic::Problem problem{*qtype, ops::LinearPolicy::AllowA8, n, k,
                                       gated ? generic::Epilogue::SwiGlu
                                             : generic::Epilogue::Store};
        const double weights = static_cast<double>(n) * (gated ? 2 : 1) * k * count;
        all += weights;
        if (generic::ring_verify_schedule(problem, tokens, followed)) tile += weights;
    }
    return tile / all;
}

// The boards of each architecture that were asked; a failure prints its board.
std::map<int, int> check_int4_zero_points(int& failures) {
    std::map<int, int> asked;
    for (const GpuFactsRow& row : gpu_facts_table()) {
        const DeviceClass board = generic::board_device_class(
            generic::registry_facts_board(row.name.c_str(), row.pci_device_id));
        const int arch = board.compute_capability();
        if (arch != 86 && arch != 89 && arch < 120) continue;
        ++asked[arch];
        const ScopedDeviceClass scoped(board);
        for (const QType qtype : {QType::U4_G32_ZP_FP16, QType::U4_G128_ZP_FP16}) {
            const auto fail = [&](const std::string& what) {
                std::fprintf(stderr, "FAIL: %s, int4 with zero points: %s\n", row.name.c_str(),
                             what.c_str());
                ++failures;
            };
            if (generic::ring_exact_profile(board, qtype) != (arch != 89)) {
                fail("the exact profile's kernel is not its architecture's");
            }
            const generic::Problem problem{qtype, ops::LinearPolicy::AllowA8, 12288, 4096,
                                           generic::Epilogue::SwiGlu};
            for (const int tokens : {1, 8, 9, 16, 17, 24, 32, 33, 48, 64}) {
                const auto got = generic::ring_verify_band(problem, tokens);
                // Under 17 tokens none, to 32 in 16 bits, past them in eight.
                const bool right = tokens < 17    ? !got
                                   : tokens <= 32 ? got == generic::kRingExact
                                                  : got && *got != generic::kRingExact;
                if (!right) {
                    fail("a round of " + std::to_string(tokens) + " tokens has " +
                         (got ? "the tile's schedule " + std::to_string(*got) : "no tile"));
                }
            }
        }
    }
    return asked;
}

} // namespace

int main() {
    try {
        std::ifstream in(std::string(NINFERNO_SOURCE_DIR) +
                         "/tests/fixtures/ring_border/rounds.json");
        const Json fixture = Json::parse(in);

        struct Sum {
            int rounds  = 0;
            double loss = 0.0, worst = 0.0;
        };

        std::map<std::string, Sum> boards;
        Sum every, left; // `left`: the rounds whose companion the trial has ended
        int failures = 0;
        for (const Json& row : fixture.at("rounds")) {
            const std::string name  = row.at("board");
            const DeviceClass board = board_of(fixture.at("boards"), name);
            const ScopedDeviceClass scoped(board);
            const double on = row.at("on_us"), off = row.at("off_us");
            const double tile = on_the_tile(row, board);
            const double loss =
                100.0 * ((tile * on + (1.0 - tile) * off) / std::min(on, off) - 1.0);
            const bool companion = row.at("companion");
            for (Sum* s : {&boards[name], &every, companion ? nullptr : &left}) {
                if (s == nullptr) continue;
                ++s->rounds;
                s->loss += loss;
                s->worst = std::max(s->worst, loss);
            }
            std::printf("%-12s %-26s %d x %d tokens  on the tile %8.0f us%s, off it %8.0f, the "
                        "tree %3.0f %% on it: +%.2f %%\n",
                        name.c_str(), row.at("model").get<std::string>().c_str(),
                        row.at("requests").get<int>(), row.at("tokens").get<int>(), on,
                        companion ? "" : " (its companion ended)", off, 100.0 * tile, loss);
            if (loss > kWorst) {
                std::fprintf(stderr, "FAIL: a round over %.1f %% behind the quicker one\n", kWorst);
                ++failures;
            }
        }
        if (every.rounds == 0) throw std::runtime_error("no rounds in the fixture");
        if (left.rounds == 0) throw std::runtime_error("no round whose companion has ended");
        boards["ended"] = left;
        for (const auto& [name, s] : boards) {
            std::printf("%-12s %2d rounds, %.2f %% behind in the mean, %.2f at worst\n",
                        name.c_str(), s.rounds, s.loss / s.rounds, s.worst);
        }
        std::printf("all          %2d rounds, %.2f %% behind in the mean, %.2f at worst\n",
                    every.rounds, every.loss / every.rounds, every.worst);
        if (every.loss / every.rounds > kMean) {
            std::fprintf(stderr, "FAIL: over %.1f %% behind in the mean\n", kMean);
            ++failures;
        }
        const std::map<int, int> asked = check_int4_zero_points(failures);
        for (const int arch : {86, 89, 120}) {
            const auto of = asked.find(arch);
            if (of == asked.end())
                throw std::runtime_error("no board of sm_" + std::to_string(arch));
            std::printf("int4 with zero points: %d boards of sm_%d\n", of->second, arch);
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ring border: %s\n", e.what());
        return 1;
    }
}
