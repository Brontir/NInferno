#pragma once

// Qwen4's engram table read from the artifact's file a call at a time (--host-table disk): neither
// in Device memory nor pinned whole in RAM, for a host that cannot pin it.
//
// Before a call the host knows every column's n-gram context (a prefill chunk's prompt tokens, a
// verify round's anchor and drafts, a plain step's token, each with the tokens before it), hashes
// it to the table rows (ops::qwen4_ple_hash_rows, the device Ops' reference) and gathers those rows
// into a pinned staging table through a RAM row cache (artifact::TableRowReader: the rows read
// before from RAM, the others from the file). The call then copies the staged rows to a Device
// table of the same encoding and gathers them by row index (ops::qwen4_ple_gather): row h + heads
// * j of the staged table is column j's head h. The copy is graph-capturable (fixed addresses); a
// verify round's graph copies its columns' rows, which the host staged before the launch.
//
// Two pinned tables: a prefill chunk stages into one while the chunk before it still copies out of
// the other (each copy records an event the next staging into that table waits for). Decode stages
// into the first, after the host waited for the round before.

#include "artifact/table_rows.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "ninferno/ops/qwen4_ple.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninferno::models::qwen3_5::execution {

class Qwen4EngramStage {
public:
    // `table`: the file-resident table's geometry (its encoding; rows x 128); `max_columns`: the
    // widest call (a prefill chunk, a verify round's columns); `cache_rows`: the RAM row cache.
    Qwen4EngramStage(artifact::TableRowsLayout layout, const WeightGeometry& table,
                     const ops::Qwen4PleHash& hash, std::uint32_t max_columns,
                     std::uint64_t cache_rows, std::uint32_t io_threads);
    ~Qwen4EngramStage();
    Qwen4EngramStage(const Qwen4EngramStage&)            = delete;
    Qwen4EngramStage& operator=(const Qwen4EngramStage&) = delete;

    // Host: the rows of `columns` columns into pinned table `buffer` (0 or 1), contexts[ngram * j
    // + s] column j's token s positions back (s = 0 its own; any negative: none). Waits for the
    // last copy out of that table first.
    void stage(std::span<const std::int32_t> contexts, std::int32_t columns, int buffer = 0);
    // Device, on `stream`: pinned table `buffer`'s first `columns` columns of rows into the Device
    // table. `record`: record the table's event (outside a graph capture).
    void copy(std::int32_t columns, cudaStream_t stream, int buffer = 0, bool record = true);

    // The Device table (rows max_columns x heads) and the row index of column j's head h,
    // h + heads * j, I32 [heads, columns].
    [[nodiscard]] const Weight& table() const noexcept { return table_; }

    [[nodiscard]] Tensor rows(std::int32_t columns) const;

    [[nodiscard]] std::int32_t heads() const noexcept { return heads_; }

    [[nodiscard]] std::int32_t ngram() const noexcept { return hash_.ngram; }

    [[nodiscard]] std::uint32_t max_columns() const noexcept { return max_columns_; }

    [[nodiscard]] artifact::TableRowsStats stats() const noexcept { return reader_.stats(); }

    [[nodiscard]] std::uint64_t cache_bytes() const noexcept { return reader_.cache_bytes(); }

    // The Device bytes it holds (the table and the row index), for the plan.
    [[nodiscard]] static std::uint64_t device_bytes(const WeightGeometry& table, std::int32_t heads,
                                                    std::uint32_t max_columns);

private:
    struct Plane {
        std::uint64_t offset    = 0; // in the staging geometry
        std::uint32_t row_bytes = 0;
    };

    artifact::TableRowReader reader_;
    ops::Qwen4PleHash hash_;
    std::int32_t heads_        = 0;
    std::uint32_t max_columns_ = 0;
    WeightGeometry geometry_; // the staging tables' (max_columns x heads rows)
    std::vector<Plane> planes_;
    DeviceBuffer device_; // the Device table, then the row index
    std::array<void*, 2> pinned_{};
    std::array<cudaEvent_t, 2> copied_{};
    std::array<bool, 2> pending_{};
    WeightParent parent_;
    Weight table_;
    Tensor row_index_;
    std::vector<std::int32_t> rows_host_;
};

} // namespace ninferno::models::qwen3_5::execution
