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
        const hc::Cut cut = hc::cut_of(
            qwen4(std::stoi(v[7]), std::stoi(v[4]), std::stoi(v[5]), std::stoull(v[6])),
            {.sms = std::stoi(v[1]), .l2_bytes = std::stoull(v[2]), .early = v[3] == "1"});
        if (text(cut) != v[8]) { fail("the law cuts " + text(cut) + ": " + line); }
        ++rows;
    }
    if (rows != 13 * 2 * 20) { fail(std::to_string(rows) + " rows of the fixture"); }
}

void check_q8_down_bands() {
    // At H=2048 the two Down grids have 32 and 64 CTAs. Up has 32.
    // Halving or doubling the grid sizes moves both boundaries.
    for (int slices : {8, 16, 32}) {
        const int groups = 2 * slices;
        for (int sms = 1; sms <= 256; ++sms) {
            for (int bands : {1, 2, 4}) {
                const int got  = hc::q8_down_bands(bands, slices, groups, sms);
                const int free = sms - groups;
                const bool fit = free >= 2 * slices && free < 4 * slices;
                if (got != (bands == 4 && fit ? 2 : bands)) {
                    fail("Q8 Down at " + std::to_string(sms) + " SMs");
                }
            }
        }
    }
}

// Check the limits in units of sixteen channels per short CTA.
// Exercise both sides of each transition without a CUDA runtime.
void check_q8_tile() {
    using enum hc::Q8Tile;
    for (int tokens = 1; tokens <= 9; ++tokens) {
        const auto test = [&](int sms, hc::Q8Tile want) {
            if (hc::q8_tile(2048, tokens, 4, sms) != (tokens > 8 ? Generic : want)) {
                fail("Q8 tile at " + std::to_string(tokens) + " tokens on " + std::to_string(sms) +
                     " SMs");
            }
        };
        test(25, Generic);
        test(26, Separate);
        test(31, Separate);
        test(32, tokens == 1 ? Fold : tokens <= 4 ? Generic : Separate);
        test(63, tokens == 1 ? Fold : tokens <= 4 ? Generic : Separate);
        test(64, tokens <= 4 ? Fold : Separate);
    }
    // A longer stream keeps its dynamic short reduction and can use
    // a separate one from five columns. Its wave needs twice as many SMs.
    if (hc::q8_tile(4096, 4, 8, 128) != Generic || hc::q8_tile(4096, 5, 8, 51) != Generic ||
        hc::q8_tile(4096, 5, 8, 52) != Separate) {
        fail("Q8 tile on a longer stream");
    }
}

void check_legal() {
    for (int sms = 1; sms <= 200; ++sms) {
        for (const std::size_t l2 : {std::size_t{2} << 20, std::size_t{64} << 20}) {
            for (const int eights : {2, 4}) {
                for (const int tokens : {1, 2, 5, 8, 9, 17, 31, 33, 64, 100, 257, 1024, 4096}) {
                    const hc::Cut c =
                        hc::cut_of(qwen4(tokens, eights, 8, std::size_t{8192} * 256),
                                   {.sms = sms, .l2_bytes = l2, .early = sms % 2 == 1});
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

} // namespace

int main() {
    check_fixture();
    check_q8_tile();
    check_q8_down_bands();
    check_legal();
    if (failures == 0) { std::puts("qwen4_hc_cut: all checks passed"); }
    return failures == 0 ? 0 : 1;
}
