// A table's rows read from its file through the row cache (artifact/table_rows.h). A file holds a
// table of 72-byte rows (an IQ4_NL engram row) at an unaligned offset, each byte a function of its
// row and column; gather() must return every asked row's bytes whatever the cache holds: rows that
// straddle a page, a row asked twice in one call, a cache much smaller than the rows (eviction),
// none at all, one I/O thread or many. Its hits are counted; a row outside the table and a layout
// past the file's end are refused. No GPU.

#include "artifact/table_rows.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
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

constexpr std::uint64_t kOffset   = 1000; // not page-aligned: some rows straddle pages
constexpr std::uint64_t kRows     = 50000;
constexpr std::uint32_t kRowBytes = 72;

std::byte value(std::uint64_t row, std::uint32_t column) {
    return static_cast<std::byte>((row * 31 + column * 7 + (row >> 8)) & 0xff);
}

fs::path write_table() {
    const fs::path path =
        fs::temp_directory_path() /
        ("ninferno_table_rows_" + std::to_string(std::random_device{}()) + ".bin");
    std::vector<char> bytes(kOffset + kRows * kRowBytes + 123, 0x5a); // a tail after the table
    for (std::uint64_t r = 0; r < kRows; ++r) {
        for (std::uint32_t c = 0; c < kRowBytes; ++c) {
            bytes[kOffset + r * kRowBytes + c] = static_cast<char>(value(r, c));
        }
    }
    std::ofstream(path, std::ios::binary)
        .write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return path;
}

bool rows_match(const std::vector<std::int32_t>& rows, const std::vector<std::byte>& out) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (std::uint32_t c = 0; c < kRowBytes; ++c) {
            if (out[i * kRowBytes + c] != value(static_cast<std::uint64_t>(rows[i]), c)) {
                return false;
            }
        }
    }
    return true;
}

std::vector<std::byte> gather(TableRowReader& reader, const std::vector<std::int32_t>& rows) {
    std::vector<std::byte> out(rows.size() * kRowBytes);
    reader.gather(rows, out);
    return out;
}

} // namespace

int main() {
    const fs::path path = write_table();
    const TableRowsLayout layout{path, kOffset, kRows, kRowBytes};

    // Rows that straddle a page boundary: the row whose bytes cross byte 4096 * k.
    std::vector<std::int32_t> straddling;
    for (std::uint64_t page = 1; straddling.size() < 8; ++page) {
        const std::uint64_t boundary = page * 4096;
        if (boundary <= kOffset) { continue; }
        const std::uint64_t row = (boundary - kOffset) / kRowBytes;
        if ((boundary - kOffset) % kRowBytes != 0) {
            straddling.push_back(static_cast<std::int32_t>(row));
        }
    }
    std::mt19937 rng(7);
    std::uniform_int_distribution<std::int32_t> any(0, static_cast<std::int32_t>(kRows - 1));

    for (const std::uint32_t threads : {1U, 8U}) {
        const std::string arm = " (" + std::to_string(threads) + " I/O threads)";
        // No cache: every row is read, straddling ones and duplicates included.
        {
            TableRowReader reader(layout, 0, threads);
            std::vector<std::int32_t> rows = straddling;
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
            std::vector<std::int32_t> rows = straddling;
            for (int i = 0; i < 300; ++i) { rows.push_back(any(rng)); }
            require(rows_match(rows, gather(reader, rows)), "first call exact" + arm);
            const auto before = reader.stats();
            require(rows_match(rows, gather(reader, rows)), "cached call exact" + arm);
            const auto after = reader.stats();
            require(after.cache_hits - before.cache_hits == rows.size() &&
                        after.page_reads == before.page_reads,
                    "a repeated call is served from the cache" + arm);
            require(reader.cache_bytes() == 4096ULL * kRowBytes, "the cache's bytes" + arm);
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

    // Refusals.
    {
        TableRowReader reader(layout, 16, 2);
        bool threw = false;
        try {
            std::vector<std::byte> out(kRowBytes);
            const std::vector<std::int32_t> rows{static_cast<std::int32_t>(kRows)};
            reader.gather(rows, out);
        } catch (const std::out_of_range&) { threw = true; }
        require(threw, "a row past the table is refused");
    }
    {
        bool threw = false;
        try {
            TableRowReader reader(TableRowsLayout{path, kOffset, kRows + 10, kRowBytes}, 0, 1);
        } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "a layout past the file's end is refused");
    }

    std::error_code ec;
    fs::remove(path, ec);
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "table rows: ok\n";
    return 0;
}
