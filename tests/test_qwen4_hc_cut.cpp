// The law that cuts a call of Qwen4's int8 hyper-connection mix into CTAs (ops/qwen4_hc/
// int8_cut.h). No GPU.
//
//   - its cuts on thirteen boards at 9 to 4096 columns are those of tools/fits/qwen4_hc/fit_cut.py,
//     whose loss on measured times is the law's (tests/fixtures/qwen4_hc/cuts.csv, written by
//     `fit_cut.py --cuts`);
//   - on any number of SMs every cut is one the kernels take.

#include "ops/qwen4_hc/int8_cut.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace hc = ninferno::ops::hc;

namespace {

int failures = 0;

void fail(const std::string& what) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
}

std::string text(const hc::Cut& c) {
    return std::to_string(c.eights) + ":" + std::to_string(c.slices) + ":" +
           std::to_string(c.bands) + ":" + std::to_string(c.tiles);
}

// Qwen4's mix: 4 streams of 2048 channels, 260 rows of down.
hc::CutCall qwen4(int tokens, int eights, int four_bands_tokens, std::size_t up_bytes) {
    return {.tokens            = tokens,
            .slices            = 16,
            .turn              = 4,
            .groups            = 32,
            .eights            = eights,
            .four_bands_tokens = four_bands_tokens,
            .down_bytes        = std::size_t{8192} * 260,
            .up_bytes          = up_bytes,
            .column_bytes      = std::size_t{2048} * (4 * 4 + 2)};
}

void check_fixture() {
    std::ifstream in(std::filesystem::path(NINFERNO_SOURCE_DIR) /
                     "tests/fixtures/qwen4_hc/cuts.csv");
    std::string line;
    std::getline(in, line); // the names of the columns
    int rows = 0;
    while (std::getline(in, line)) {
        std::vector<std::string> v;
        std::stringstream fields(line);
        for (std::string field; std::getline(fields, field, ',');) { v.push_back(field); }
        if (v.size() != 9) { return fail("not nine fields: " + line); }
        const hc::CutBoard board{.sms      = std::stoi(v[1]),
                                 .l2_bytes = std::stoull(v[2]),
                                 .costs    = v[3] == "1" ? hc::kEarlyCutCosts : hc::kCutCosts};
        const hc::Cut cut = hc::cut_of(
            qwen4(std::stoi(v[7]), std::stoi(v[4]), std::stoi(v[5]), std::stoull(v[6])), board);
        if (text(cut) != v[8]) { fail("the law cuts " + text(cut) + ": " + line); }
        ++rows;
    }
    if (rows != 13 * 2 * 20) { fail(std::to_string(rows) + " rows of the fixture"); }
}

void check_legal() {
    for (int sms = 1; sms <= 200; ++sms) {
        for (const std::size_t l2 : {std::size_t{2} << 20, std::size_t{64} << 20}) {
            for (const hc::CutCosts& costs : {hc::kCutCosts, hc::kEarlyCutCosts}) {
                for (const int eights : {2, 4}) {
                    for (const int tokens : {1, 2, 5, 8, 9, 17, 31, 33, 64, 100, 257, 1024, 4096}) {
                        const hc::Cut c =
                            hc::cut_of(qwen4(tokens, eights, 8, std::size_t{8192} * 256),
                                       {.sms = sms, .l2_bytes = l2, .costs = costs});
                        const int tiles = (tokens + 8 * c.eights - 1) / (8 * c.eights);
                        const bool wide = c.eights == 1 || c.eights == 2 || c.eights == 4;
                        const bool down =
                            (c.slices == 1 && (c.bands == 1 || c.bands == 2 ||
                                               (c.bands == 4 && c.eights == 1 && tokens <= 8))) ||
                            (c.slices == 4 && c.bands == 1);
                        if (!wide || c.eights > eights || !down || c.tiles < 1 || c.tiles > tiles) {
                            fail(text(c) + " at " + std::to_string(tokens) + " tokens on " +
                                 std::to_string(sms) + " SMs");
                        }
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    check_fixture();
    check_legal();
    if (failures == 0) { std::puts("qwen4_hc_cut: all checks passed"); }
    return failures == 0 ? 0 : 1;
}
