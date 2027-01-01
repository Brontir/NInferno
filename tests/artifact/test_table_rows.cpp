// A table's rows read from its file through the row cache (artifact/table_rows.h). A file holds a
// table in two planes as NInferno stores an IQ4_NL engram table (64 code bytes and 8 scale bytes a
// row, each plane at an unaligned offset), each byte a function of its plane, row and column;
// gather() must return every asked row's bytes whatever the cache holds: rows that straddle a page,
// a row asked twice in one call, a cache much smaller than the rows (eviction), none at all, one
// I/O thread or many, and whether the table lies in one file or in two cut in the middle of a row,
// as an artifact split at its largest file does (#2532). Its hits are counted; a row outside the
// table and a layout past the file's end are refused. No GPU.

#include "artifact/table_rows.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using ninferno::artifact::TableRowReader;
using ninferno::artifact::TableRowsLayout;

int failures = 0;

void require(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

constexpr std::uint64_t kRows = 50000;
// Not page-aligned: some rows straddle pages.
constexpr std::uint64_t kOffset[2]   = {1000, 1000 + kRows * 64 + 555};
constexpr std::uint32_t kRowBytes[2] = {64, 8};

std::byte value(int plane, std::uint64_t row, std::uint32_t column) {
    return static_cast<std::byte>((row * 31 + column * 7 + (row >> 8) + plane * 101) & 0xff);
}

fs::path write_table() {
    const fs::path path =
        fs::temp_directory_path() /
        ("ninferno_table_rows_" + std::to_string(std::random_device{}()) + ".bin");
    std::vector<char> bytes(kOffset[1] + kRows * kRowBytes[1] + 123, 0x5a); // a tail after it
    for (int p = 0; p < 2; ++p) {
        for (std::uint64_t r = 0; r < kRows; ++r) {
            for (std::uint32_t c = 0; c < kRowBytes[p]; ++c) {
                bytes[kOffset[p] + r * kRowBytes[p] + c] = static_cast<char>(value(p, r, c));
            }
        }
    }
    std::ofstream(path, std::ios::binary)
        .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return path;
}

// The same table over two files cut at byte `cut` of `from`: the second starts after a header.
TableRowsLayout cut_table(const fs::path& from, const std::string& name, std::uint64_t cut) {
    std::ifstream in(from, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const fs::path first = from.string() + name + ".0", second = from.string() + name + ".1";
    const std::string header(4096, 'h');
    std::ofstream(first, std::ios::binary) << bytes.substr(0, cut);
    std::ofstream(second, std::ios::binary) << header << bytes.substr(cut);
    // The table's own bytes start at its first plane.
    return {first,
            kRows,
            {{0, kRowBytes[0]}, {kOffset[1] - kOffset[0], kRowBytes[1]}},
            {{first, kOffset[0], cut - kOffset[0]},
             {second, header.size(), kOffset[1] + kRows * kRowBytes[1] - cut}}};
}

struct Planes {
    std::vector<std::byte> codes, scales;
};

bool rows_match(const std::vector<std::int32_t>& rows, const Planes& out) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto row = static_cast<std::uint64_t>(rows[i]);
        for (std::uint32_t c = 0; c < kRowBytes[0]; ++c) {
            if (out.codes[i * kRowBytes[0] + c] != value(0, row, c)) { return false; }
        }
        for (std::uint32_t c = 0; c < kRowBytes[1]; ++c) {
            if (out.scales[i * kRowBytes[1] + c] != value(1, row, c)) { return false; }
        }
    }
    return true;
}

Planes gather(TableRowReader& reader, const std::vector<std::int32_t>& rows) {
    Planes out{std::vector<std::byte>(rows.size() * kRowBytes[0]),
               std::vector<std::byte>(rows.size() * kRowBytes[1])};
    std::byte* const planes[2] = {out.codes.data(), out.scales.data()};
    reader.gather(rows, planes);
    return out;
}

// Every arm over one layout; `chosen`: rows on the edges of pages and files.
void reads_exactly(const TableRowsLayout& layout, const std::vector<std::int32_t>& chosen,
                   const std::string& where) {
    std::mt19937 rng(7);
    std::uniform_int_distribution<std::int32_t> any(0, static_cast<std::int32_t>(kRows - 1));

    for (const std::uint32_t threads : {1U, 8U}) {
        const std::string arm = " (" + std::to_string(threads) + " I/O threads, " + where + ")";
        // No cache: every row is read, chosen ones and duplicates included.
        {
            TableRowReader reader(layout, 0, threads);
            std::vector<std::int32_t> rows = chosen;
            rows.push_back(0);
            rows.push_back(static_cast<std::int32_t>(kRows - 1));
            rows.push_back(rows[0]); // a row asked twice in one call
            for (int i = 0; i < 200; ++i) { rows.push_back(any(rng)); }
            require(rows_match(rows, gather(reader, rows)), "uncached rows read exactly" + arm);
            require(reader.stats().cache_hits == 0 && reader.stats().requests == rows.size(),
                    "no cache, no hits" + arm);
        }
        // A cache that holds them: the second call is all hits and still exact.
        {
            TableRowReader reader(layout, 4096, threads);
            std::vector<std::int32_t> rows = chosen;
            for (int i = 0; i < 300; ++i) { rows.push_back(any(rng)); }
            require(rows_match(rows, gather(reader, rows)), "first call exact" + arm);
            const auto before = reader.stats();
            require(rows_match(rows, gather(reader, rows)), "cached call exact" + arm);
            const auto after = reader.stats();
            require(after.cache_hits - before.cache_hits == rows.size() &&
                        after.page_reads == before.page_reads,
                    "a repeated call is served from the cache" + arm);
            require(reader.cache_bytes() == 4096ULL * (kRowBytes[0] + kRowBytes[1]),
                    "the cache's bytes" + arm);
        }
        // A cache far smaller than the rows: eviction never returns a wrong row.
        {
            TableRowReader reader(layout, 64, threads);
            std::uniform_int_distribution<std::int32_t> hot(0, 199);
            bool exact = true;
            for (int call = 0; call < 300; ++call) {
                std::vector<std::int32_t> rows;
                for (int i = 0; i < 16; ++i) { rows.push_back(i % 3 == 0 ? any(rng) : hot(rng)); }
                exact = exact && rows_match(rows, gather(reader, rows));
            }
            require(exact, "rows stay exact under eviction" + arm);
            const auto stats = reader.stats();
            require(stats.cache_hits > 0 && stats.cache_hits < stats.requests,
                    "a small cache serves some rows" + arm);
        }
    }
}

} // namespace

int main() {
    const fs::path path = write_table();
    const TableRowsLayout layout{
        path, kRows, {{kOffset[0], kRowBytes[0]}, {kOffset[1], kRowBytes[1]}}, {}};
    // Cut 21 bytes into the codes of row 30000, and 3 into the scales of row 777.
    constexpr std::int32_t kCutRow[2] = {30000, 777};
    const TableRowsLayout cut[2]      = {cut_table(path, ".codes", kOffset[0] + 30000 * 64 + 21),
                                         cut_table(path, ".scales", kOffset[1] + 777 * 8 + 3)};

    // Rows that straddle a page boundary in either plane: the row whose bytes cross 4096 * k.
    std::vector<std::int32_t> straddling;
    for (int p = 0; p < 2; ++p) {
        int found = 0;
        for (std::uint64_t page = 1; found < 6; ++page) {
            const std::uint64_t boundary = page * 4096;
            if (boundary <= kOffset[p]) { continue; }
            const std::uint64_t row = (boundary - kOffset[p]) / kRowBytes[p];
            if ((boundary - kOffset[p]) % kRowBytes[p] != 0 && row < kRows) {
                straddling.push_back(static_cast<std::int32_t>(row));
                ++found;
            }
        }
    }
    reads_exactly(layout, straddling, "one file");
    for (int p = 0; p < 2; ++p) {
        std::vector<std::int32_t> rows = straddling;
        for (const std::int32_t near : {-1, 0, 1}) { rows.push_back(kCutRow[p] + near); }
        reads_exactly(cut[p], rows,
                      p == 0 ? "two files cut in the codes" : "two files cut in the scales");
    }

    // Refusals.
    {
        TableRowReader reader(layout, 16, 2);
        bool threw = false;
        try {
            std::vector<std::byte> codes(kRowBytes[0]), scales(kRowBytes[1]);
            std::byte* const planes[2] = {codes.data(), scales.data()};
            const std::vector<std::int32_t> rows{static_cast<std::int32_t>(kRows)};
            reader.gather(rows, planes);
        } catch (const std::out_of_range&) { threw = true; }
        require(threw, "a row past the table is refused");
    }
    {
        bool threw = false;
        try {
            TableRowReader reader(
                TableRowsLayout{path,
                                kRows + 100,
                                {{kOffset[0], kRowBytes[0]}, {kOffset[1], kRowBytes[1]}},
                                {}},
                0, 1);
        } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "a layout past the file's end is refused");
    }
    {
        TableRowsLayout longer = cut[0];
        longer.parts[1].bytes += 124; // the file ends 123 bytes after the table
        bool threw = false;
        try {
            TableRowReader reader(longer, 0, 1);
        } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "a part past its file's end is refused");
    }

    std::error_code ec;
    fs::remove(path, ec);
    for (const TableRowsLayout& two : cut) {
        for (const auto& part : two.parts) { fs::remove(part.path, ec); }
    }
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "table rows: ok\n";
    return 0;
}
