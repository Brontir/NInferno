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
// Three pinned tables. Decode stages into table 0 after the host waited for the round before, and
// its graphs copy out of table 0 alone (a graph's copy has a fixed source): the read runs on the
// stage's own thread while the round's layers before the engram's compute, and the graph's copy
// waits for it in a host node (RTX 3090, read before the launch: decode -3.6 % against the RAM
// placement). Prefill chunks alternate tables 1 and 2, read on the stage's own thread: a chunk's
// rows are read while the chunk before it computes, and its copy waits for them in the stream (a
// host function), so the disk's time hides behind the GPU's (RTX 3090, a 21K-token prompt: read in
// line, 2.2 s of reads cost 31 % of the prefill). Each prefill copy records an event the next
// staging into that table waits for; a prefill staged between a round's launch and its end never
// touches the round's rows. The Device table is one: every call copies its rows in on the one
// stream before it gathers them. The row cache is one: the two threads take turns.

#include "artifact/table_rows.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "ninferno/ops/qwen4_ple.h"

#include <cuda_runtime.h>

#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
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

    // Host: the rows of `columns` columns, contexts[ngram * j + s] column j's token s positions
    // back (s = 0 its own; any negative: none), on the stage's thread: into the decode table (0)
    // ahead of any queued read, or into the next prefill table (1 or 2, prefill_table() after it)
    // once the last copy out of it ended. A read that failed throws from the next call.
    void stage_decode(std::span<const std::int32_t> contexts, std::int32_t columns);
    void stage_prefill(std::span<const std::int32_t> contexts, std::int32_t columns);
    // Reads the rows of `columns` contexts into the RAM row cache on the stage's thread, after the
    // jobs before it, staging nothing: the next prefill chunk's, read while this one computes and
    // its call ends (a call synchronizes its stream before it returns).
    void prefetch(std::span<const std::int32_t> contexts, std::int32_t columns);

    [[nodiscard]] int prefill_table() const noexcept { return prefill_table_; }

    // Host, after the stream that copied the staged rows synchronized: throws the first read
    // failure since the last check (the calls that copied rows it left stale must not publish).
    void check() { rethrow_failure(); }

    // Device, on `stream`: pinned table `table`'s first `columns` columns of rows into the Device
    // table, after a host function that waits for its rows (in a decode graph, a host node: the
    // round's first layer runs while the rows are read), and records the table's event after it
    // (the next staging into the table waits for it).
    void copy(std::int32_t columns, cudaStream_t stream, int table);

    // The Device table (rows max_columns x heads) and the row index of column j's head h,
    // h + heads * j, I32 [heads, columns].
    [[nodiscard]] const Weight& table() const noexcept { return table_; }

    [[nodiscard]] Tensor rows(std::int32_t columns) const;

    [[nodiscard]] std::int32_t heads() const noexcept { return heads_; }

    [[nodiscard]] std::int32_t ngram() const noexcept { return hash_.ngram; }

    [[nodiscard]] std::uint32_t max_columns() const noexcept { return max_columns_; }

    [[nodiscard]] artifact::TableRowsStats stats() const {
        const std::lock_guard<std::mutex> lock(reader_mutex_);
        return reader_.stats();
    }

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

    struct Job {
        std::vector<std::int32_t> contexts;
        std::int32_t columns = 0;
        bool done            = true;
        std::exception_ptr error;
    };

    struct Wait {
        Qwen4EngramStage* stage = nullptr;
        std::size_t table       = 0;
    };

    // Hashes `columns` contexts to rows and gathers them into pinned table `table` (under
    // reader_mutex_).
    void gather_into(const std::int32_t* contexts, std::int32_t columns, std::size_t table);
    void run_worker();
    // Reads `columns` contexts' rows into the row cache (under reader_mutex_), keeping nothing.
    void warm(const std::int32_t* contexts, std::int32_t columns);
    static void CUDART_CB wait_for_rows(void* wait);
    void rethrow_failure();

    std::array<std::optional<PinnedHostBuffer>, 3> pinned_;
    std::array<cudaEvent_t, 3> copied_{};
    std::array<bool, 3> pending_{};
    int prefill_table_ = 2; // the prefill table last staged (1 or 2)
    WeightParent parent_;
    Weight table_;
    Tensor row_index_;
    std::array<std::vector<std::int32_t>, 3> rows_host_;
    std::uint64_t calls_ = 0;
    mutable std::mutex reader_mutex_; // reader_, rows_host_ and calls_
    std::mutex job_mutex_;            // jobs_, queue_, stop_ and failure_
    std::condition_variable job_cv_;
    std::array<Job, 3> jobs_;
    std::array<Wait, 3> waits_;

    // Jobs in order: a prefill table to stage (its contexts in jobs_), or a prefetch (`warm`, its
    // contexts here).
    struct Task {
        std::size_t table = 0;
        bool warm         = false;
        std::vector<std::int32_t> contexts;
        std::int32_t columns = 0;
    };

    std::deque<Task> queue_;
    std::vector<std::byte> warm_rows_; // a prefetch's gathered rows, discarded
    bool stop_ = false;
    std::exception_ptr failure_;
    std::thread worker_; // last: started after every member it reads
};

} // namespace ninferno::models::qwen3_5::execution
