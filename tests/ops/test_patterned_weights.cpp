// The weights the ops' tests multiply by have no period: every row, every column and every 32
// columns of a row differ. Where the pattern repeated every 16 rows and columns, a kernel that
// read the wrong tile, or added its tiles in another order, gave the same sums and passed. CPU.
#include "ops/direct_bf16_weight.h"
#include "ops/quantized_weight.h"

#include <cstdint>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

namespace qw = ninferno::test::quantized_weight;
using ninferno::QType;

constexpr std::int32_t kRows = 512, kColumns = 1024, kTile = 32;

int check(const std::string& name, const std::vector<float>& values) {
    const auto row = [&](std::int32_t r) { return values.begin() + std::ptrdiff_t{r} * kColumns; };
    std::set<std::vector<float>> rows, columns;
    std::size_t tiles = 0;
    for (std::int32_t r = 0; r < kRows; ++r) {
        rows.emplace(row(r), row(r + 1));
        std::set<std::vector<float>> different;
        for (std::int32_t c = 0; c < kColumns; c += kTile) {
            different.emplace(row(r) + c, row(r) + c + kTile);
        }
        tiles += different.size();
    }
    for (std::int32_t c = 0; c < kColumns; ++c) {
        std::vector<float> column(kRows);
        for (std::int32_t r = 0; r < kRows; ++r) { column[r] = row(r)[c]; }
        columns.insert(std::move(column));
    }
    // A block scale of zero makes a tile of zeros here and there (NVFP4).
    const std::size_t all = std::size_t{kRows} * (kColumns / kTile);
    if (rows.size() == kRows && columns.size() == kColumns && tiles >= all - all / 50) { return 0; }
    std::cerr << "FAIL " << name << ": " << rows.size() << " different rows of " << kRows << ", "
              << columns.size() << " columns of " << kColumns << ", " << tiles
              << " tiles of 32 columns of " << all << '\n';
    return 1;
}

} // namespace

int main() {
    int failures        = 0;
    std::uint32_t known = 0;
    for (std::uint16_t word = 0; word < 64; ++word) {
        const auto qtype = static_cast<QType>(word);
        qw::PatternedWeightOptions options;
        if (qtype == QType::NVFP4) {
            options.weight_scale_divisor = 16.0F;
            options.input_scale_divisor  = 1.0F;
        }
        qw::PackedWeight weight;
        try {
            weight = qw::make_patterned_weight(qtype, kRows, kColumns, 7U, options);
        } catch (const std::invalid_argument&) {
            continue; // no weight format, or a dense one
        }
        ++known;
        std::vector<std::int32_t> rows(kRows);
        for (std::int32_t r = 0; r < kRows; ++r) { rows[r] = r; }
        failures +=
            check("format " + std::to_string(word), qw::materialize_rows_fp32(weight, rows));
    }
    const auto dense = ninferno::test::direct_bf16_weight::make_patterned(kRows, kColumns, 7U);
    std::vector<float> values;
    for (const std::uint16_t word : dense.bits) {
        values.push_back(ninferno::test::bf16_to_f32(word));
    }
    failures += check("BF16", values);
    if (known < 30) {
        std::cerr << "FAIL only " << known << " quantized formats have a pattern\n";
        ++failures;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " patterned weights, " << known
              << " formats and BF16\n";
    return failures == 0 ? 0 : 1;
}
