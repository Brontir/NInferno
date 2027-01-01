#pragma once

// A lookup table's rows read from its file on demand, through a bounded RAM cache of rows.
//
// Qwen4's engram table (11.5-21.8 GB) is read 16 rows a token; where the host cannot pin it whole,
// it stays in the file and only the rows a call needs are read: from the row cache when a row was
// read before, else from the file in whole 4 KiB pages with direct I/O (InputFile::read_direct),
// so the table never fills the page cache. A row cache of a few percent of the table serves most
// reads (a corpus of code, English and Russian: 75 % of reads at 1 % of the rows, 80 % at 3 %,
// 83 % at 10 %; the rest are n-grams seen for the first time), and its rows are the hot ones
// whatever the text: CLOCK replacement keeps rows read again.
//
// gather() fills one destination buffer a plane with the asked rows in order.
// Misses of one call are read in parallel by a fixed pool of I/O threads (an NVMe drive needs a
// queue of reads to reach its rate); a page holding several asked rows is read once. One caller at
// a time: the engine's scheduler thread calls it before each launch whose rows it gathers.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace ninferno::artifact {

class Reader;
struct ParameterReference;

// A row is stored in one or more planes (a quantized table keeps its codes and its scales apart):
// plane p holds row r's bytes at planes[p].offset + r * planes[p].row_bytes.
struct TableRowsPlane {
    std::uint64_t offset    = 0; // byte offset of row 0's bytes in the file, or in `parts`
    std::uint32_t row_bytes = 0; // at most one page (4096)
};

// A stretch of a table's bytes in one file.
struct TableRowsPart {
    std::filesystem::path path;
    std::uint64_t offset = 0; // of its first byte in the file
    std::uint64_t bytes  = 0;
};

// An artifact is split at 32 GB (convert::kDefaultMaxFileBytes), wherever that falls in a table:
// `parts` are then the table's bytes laid end to end, which the planes' offsets count in. Empty:
// the table lies in `path`.
struct TableRowsLayout {
    std::filesystem::path path; // of its first byte
    std::uint64_t rows = 0;
    std::vector<TableRowsPlane> planes;
    std::vector<TableRowsPart> parts;
};

struct TableRowsStats {
    std::uint64_t requests   = 0; // rows asked for
    std::uint64_t cache_hits = 0; // rows served from the row cache
    std::uint64_t page_reads = 0; // pages read from the file
    std::uint64_t read_bytes = 0;
    double read_seconds      = 0; // wall time gather() spent waiting for its reads
};

// A file-resident table's rows as they lie in the artifact (Residency::File): one whole object of
// [rows, columns], its planes (codes, then high bits and scales where the format has them;
// core/weight_view.h's WeightGeometry) over the files the artifact is split into. Throws naming
// what does not hold.
[[nodiscard]] TableRowsLayout table_rows_layout(const Reader& reader,
                                                const ParameterReference& reference);

class TableRowReader {
public:
    // `cache_rows`: the row cache's capacity (0: none). `io_threads`: the reads one call keeps in
    // flight (at least 1). Throws when the layout does not fit the file or a row exceeds a page.
    TableRowReader(TableRowsLayout layout, std::uint64_t cache_rows, std::uint32_t io_threads);
    ~TableRowReader();
    TableRowReader(const TableRowReader&)            = delete;
    TableRowReader& operator=(const TableRowReader&) = delete;

    // Row rows[i]'s bytes of plane p to planes[p] + i * layout().planes[p].row_bytes, for every i
    // and p (each destination holds rows.size() rows of its plane). A row outside the table throws
    // (nothing the hash produces is), as does a failed read.
    void gather(std::span<const std::int32_t> rows, std::span<std::byte* const> planes);

    [[nodiscard]] const TableRowsLayout& layout() const noexcept;
    [[nodiscard]] std::uint64_t cache_capacity() const noexcept;
    [[nodiscard]] std::uint64_t cache_bytes() const noexcept;
    [[nodiscard]] TableRowsStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninferno::artifact
