#include "models/qwen3_5/execution/qwen4_engram.h"

#include "core/device.h" // CUDA_CHECK

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninferno::models::qwen3_5::execution {
namespace {

std::uint64_t aligned(std::uint64_t value, std::uint64_t to) { return (value + to - 1) / to * to; }

WeightGeometry staging_geometry(const WeightGeometry& table, std::int32_t heads,
                                std::uint32_t max_columns) {
    const std::uint64_t rows = std::uint64_t(heads) * max_columns;
    const std::vector<std::uint64_t> shape{rows, table.shape.at(1)};
    return weight_geometry(table.format, table.layout, shape, table.divisor_count);
}

} // namespace

std::uint64_t Qwen4EngramStage::device_bytes(const WeightGeometry& table, std::int32_t heads,
                                             std::uint32_t max_columns) {
    const WeightGeometry g = staging_geometry(table, heads, max_columns);
    return aligned(g.bytes, 256) + std::uint64_t(heads) * max_columns * sizeof(std::int32_t);
}

Qwen4EngramStage::Qwen4EngramStage(artifact::TableRowsLayout layout, const WeightGeometry& table,
                                   const ops::Qwen4PleHash& hash, std::uint32_t max_columns,
                                   std::uint64_t cache_rows, std::uint32_t io_threads)
    : reader_(std::move(layout), cache_rows, io_threads), hash_(hash), heads_(hash.heads()),
      max_columns_(max_columns) {
    if (table.shape.size() != 2 || table.shape[1] % 32 != 0 ||
        table.shape[1] > std::uint64_t(ops::kQwen4PleMaxDim) || heads_ <= 0 || max_columns_ == 0) {
        throw std::invalid_argument("Qwen4 engram stage: the table must be [rows, D], D a "
                                    "multiple of 32 up to " +
                                    std::to_string(ops::kQwen4PleMaxDim));
    }
    geometry_ = staging_geometry(table, heads_, max_columns_);
    // The file's planes in order (codes, high bits, scales) are the staging geometry's.
    planes_.push_back({0, static_cast<std::uint32_t>(geometry_.code_bytes_per_row)});
    if (geometry_.high_bytes_per_row != 0) {
        planes_.push_back(
            {geometry_.high_offset, static_cast<std::uint32_t>(geometry_.high_bytes_per_row)});
    }
    if (geometry_.scale_bytes_per_row != 0) {
        planes_.push_back(
            {geometry_.scale_offset, static_cast<std::uint32_t>(geometry_.scale_bytes_per_row)});
    }
    const auto& file_planes = reader_.layout().planes;
    if (file_planes.size() != planes_.size()) {
        throw std::invalid_argument(
            "Qwen4 engram stage: the file's planes differ from the table's");
    }
    for (std::size_t p = 0; p < planes_.size(); ++p) {
        if (file_planes[p].row_bytes != planes_[p].row_bytes) {
            throw std::invalid_argument(
                "Qwen4 engram stage: a plane's row differs from the table's");
        }
    }
    const std::uint64_t index_offset = aligned(geometry_.bytes, 256);
    const std::uint64_t index_count  = std::uint64_t(heads_) * max_columns_;
    device_ = DeviceBuffer(index_offset + index_count * sizeof(std::int32_t));
    std::vector<std::int32_t> identity(index_count);
    std::iota(identity.begin(), identity.end(), 0);
    device_.copy_from_host(identity.data(), identity.size() * sizeof(std::int32_t), index_offset);
    row_index_ = Tensor(static_cast<unsigned char*>(device_.p) + index_offset, DType::I32,
                        {static_cast<std::int32_t>(index_count)});
    for (std::size_t b = 0; b < pinned_.size(); ++b) {
        CUDA_CHECK(cudaHostAlloc(&pinned_[b], geometry_.bytes, cudaHostAllocDefault));
        // Zeros until staged: a warm-up call before any request (graphs.cpp) gathers finite rows.
        std::memset(pinned_[b], 0, geometry_.bytes);
        CUDA_CHECK(cudaEventCreateWithFlags(&copied_[b], cudaEventDisableTiming));
    }
    parent_ = WeightParent{geometry_, static_cast<const std::byte*>(device_.p), 0.0F};
    WeightView view;
    view.shape = geometry_.shape;
    view.parts.push_back({&parent_, 0, geometry_.elements});
    table_ = native_weight(view);
    for (std::size_t t = 0; t < rows_host_.size(); ++t) {
        rows_host_[t].resize(index_count);
        waits_[t] = {this, t};
    }
    worker_ = std::thread([this] { run_worker(); });
}

Qwen4EngramStage::~Qwen4EngramStage() {
    {
        const std::lock_guard<std::mutex> lock(job_mutex_);
        stop_ = true;
    }
    job_cv_.notify_all();
    if (worker_.joinable()) { worker_.join(); }
    for (std::size_t b = 0; b < pinned_.size(); ++b) {
        if (copied_[b] != nullptr) { (void)cudaEventDestroy(copied_[b]); }
        if (pinned_[b] != nullptr) { (void)cudaFreeHost(pinned_[b]); }
    }
}

void Qwen4EngramStage::rethrow_failure() {
    std::exception_ptr failure;
    {
        const std::lock_guard<std::mutex> lock(job_mutex_);
        failure = std::exchange(failure_, nullptr);
    }
    if (failure) { std::rethrow_exception(failure); }
}

void Qwen4EngramStage::stage_decode(std::span<const std::int32_t> contexts, std::int32_t columns) {
    rethrow_failure();
    if (columns < 0 || static_cast<std::uint32_t>(columns) > max_columns_ ||
        contexts.size() < static_cast<std::size_t>(columns) * hash_.ngram) {
        throw std::invalid_argument("Qwen4 engram stage: " + std::to_string(columns) +
                                    " columns exceed the stage or their contexts");
    }
    // On the stage's thread, ahead of any prefetch: the round's layers before the engram's run
    // while it reads (the copy waits for it in the stream). Its job and rows are reused only once
    // the table's last copy ended: a step launches its MTP rows and its plain rows before it waits
    // for either, and the second staging must not replace the rows the first launch still copies.
    // The event is recorded after every copy (a node of the decode graphs); never recorded, it
    // reads as complete.
    CUDA_CHECK(cudaEventSynchronize(copied_[0]));
    std::unique_lock<std::mutex> lock(job_mutex_);
    job_cv_.wait(lock, [&] { return jobs_[0].done; });
    Job& job = jobs_[0];
    job.contexts.assign(contexts.begin(), contexts.begin() + std::ptrdiff_t(columns) * hash_.ngram);
    job.columns = columns;
    job.done    = false;
    job.error   = nullptr;
    queue_.push_front({0, false, {}, 0});
    lock.unlock();
    job_cv_.notify_all();
}

void Qwen4EngramStage::stage_prefill(std::span<const std::int32_t> contexts, std::int32_t columns) {
    rethrow_failure();
    if (columns < 0 || static_cast<std::uint32_t>(columns) > max_columns_ ||
        contexts.size() < static_cast<std::size_t>(columns) * hash_.ngram) {
        throw std::invalid_argument("Qwen4 engram stage: " + std::to_string(columns) +
                                    " columns exceed the stage or their contexts");
    }
    prefill_table_ = prefill_table_ == 1 ? 2 : 1;
    const auto t   = static_cast<std::size_t>(prefill_table_);
    // The table's last copy out (its rows read by then), and its job (one staged, never copied).
    if (pending_[t]) {
        CUDA_CHECK(cudaEventSynchronize(copied_[t]));
        pending_[t] = false;
    }
    std::unique_lock<std::mutex> lock(job_mutex_);
    job_cv_.wait(lock, [&] { return jobs_[t].done; });
    Job& job = jobs_[t];
    job.contexts.assign(contexts.begin(), contexts.begin() + std::ptrdiff_t(columns) * hash_.ngram);
    job.columns = columns;
    job.done    = false;
    job.error   = nullptr;
    queue_.push_back({t, false, {}, 0});
    lock.unlock();
    job_cv_.notify_all();
}

void Qwen4EngramStage::prefetch(std::span<const std::int32_t> contexts, std::int32_t columns) {
    // In slices, so that a decode call's staging (which takes the row cache in turn) waits for
    // one slice's reads at most.
    constexpr std::int32_t kSlice = 256;
    columns                       = std::min<std::int32_t>(
        columns, static_cast<std::int32_t>(contexts.size() / std::size_t(hash_.ngram)));
    {
        const std::lock_guard<std::mutex> lock(job_mutex_);
        for (std::int32_t at = 0; at < columns; at += kSlice) {
            const std::int32_t n = std::min(kSlice, columns - at);
            const auto* from     = contexts.data() + std::ptrdiff_t(at) * hash_.ngram;
            queue_.push_back({0, true, std::vector<std::int32_t>(from, from + n * hash_.ngram), n});
        }
    }
    job_cv_.notify_all();
}

void Qwen4EngramStage::run_worker() {
    for (;;) {
        Task task;
        {
            std::unique_lock<std::mutex> lock(job_mutex_);
            job_cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) { return; } // stopping, nothing left
            task = std::move(queue_.front());
            queue_.pop_front();
        }
        if (task.warm) {
            // A failed prefetch costs nothing: the chunk's own staging reads the rows again.
            try {
                warm(task.contexts.data(), task.columns);
            } catch (...) {}
            continue;
        }
        const std::size_t t = task.table;
        std::exception_ptr error;
        try {
            gather_into(jobs_[t].contexts.data(), jobs_[t].columns, t);
        } catch (...) { error = std::current_exception(); }
        {
            const std::lock_guard<std::mutex> lock(job_mutex_);
            jobs_[t].done  = true;
            jobs_[t].error = error;
        }
        job_cv_.notify_all();
    }
}

void CUDART_CB Qwen4EngramStage::wait_for_rows(void* wait) {
    const auto& w = *static_cast<const Wait*>(wait);
    std::unique_lock<std::mutex> lock(w.stage->job_mutex_);
    w.stage->job_cv_.wait(lock, [&] { return w.stage->jobs_[w.table].done; });
    // A failed read leaves the table's old rows: the chunk is lost, and the next call throws.
    if (w.stage->jobs_[w.table].error && !w.stage->failure_) {
        w.stage->failure_ = w.stage->jobs_[w.table].error;
    }
}

void Qwen4EngramStage::warm(const std::int32_t* contexts, std::int32_t columns) {
    const std::lock_guard<std::mutex> lock(reader_mutex_);
    std::vector<std::int32_t> rows(std::size_t(heads_) * std::size_t(columns));
    for (std::int32_t j = 0; j < columns; ++j) {
        ops::qwen4_ple_hash_rows(hash_, contexts + std::size_t(hash_.ngram) * j,
                                 rows.data() + std::size_t(heads_) * j);
    }
    std::uint64_t row_bytes = 0;
    for (const Plane& plane : planes_) { row_bytes += plane.row_bytes; }
    warm_rows_.resize(rows.size() * row_bytes);
    std::vector<std::byte*> planes;
    std::uint64_t offset = 0;
    for (const Plane& plane : planes_) {
        planes.push_back(warm_rows_.data() + offset);
        offset += rows.size() * plane.row_bytes;
    }
    reader_.gather(rows, planes);
}

void Qwen4EngramStage::gather_into(const std::int32_t* contexts, std::int32_t columns,
                                   std::size_t table) {
    const std::lock_guard<std::mutex> lock(reader_mutex_);
    std::vector<std::int32_t>& rows = rows_host_[table];
    for (std::int32_t j = 0; j < columns; ++j) {
        ops::qwen4_ple_hash_rows(hash_, contexts + std::size_t(hash_.ngram) * j,
                                 rows.data() + std::size_t(heads_) * j);
    }
    std::vector<std::byte*> planes;
    planes.reserve(planes_.size());
    for (const Plane& plane : planes_) {
        planes.push_back(static_cast<std::byte*>(pinned_[table]) + plane.offset);
    }
    reader_.gather(
        std::span<const std::int32_t>(rows.data(), std::size_t(heads_) * std::size_t(columns)),
        planes);
    // Every 4096 calls: what the row cache served and what the disk cost (stderr; this
    // placement's only report).
    if (++calls_ % 4096 == 0) {
        const artifact::TableRowsStats s = reader_.stats();
        std::fprintf(stderr,
                     "[engram] %llu calls: %llu rows, %.1f %% from the RAM cache; %llu pages "
                     "(%.1f MiB) read from the disk in %.2f s\n",
                     static_cast<unsigned long long>(calls_),
                     static_cast<unsigned long long>(s.requests),
                     s.requests ? 100.0 * double(s.cache_hits) / double(s.requests) : 0.0,
                     static_cast<unsigned long long>(s.page_reads),
                     double(s.read_bytes) / double(1 << 20), s.read_seconds);
    }
}

void Qwen4EngramStage::copy(std::int32_t columns, cudaStream_t stream, int table) {
    if (columns <= 0 || static_cast<std::uint32_t>(columns) > max_columns_ || table < 0 ||
        table > 2) {
        throw std::invalid_argument("Qwen4 engram stage: copy of " + std::to_string(columns) +
                                    " columns from table " + std::to_string(table));
    }
    const auto t = static_cast<std::size_t>(table);
    // A host function (a host node in a decode graph) that returns once the table's rows are in.
    CUDA_CHECK(cudaLaunchHostFunc(stream, &wait_for_rows, &waits_[t]));
    const std::uint64_t rows = std::uint64_t(heads_) * std::uint64_t(columns);
    for (const Plane& plane : planes_) {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<unsigned char*>(device_.p) + plane.offset,
                                   static_cast<const unsigned char*>(pinned_[t]) + plane.offset,
                                   rows * plane.row_bytes, cudaMemcpyHostToDevice, stream));
    }
    // Inside a capture an external record node: each replay records the event, and the host can
    // wait for it (a plain record would leave it a captured event the host cannot wait for).
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture == cudaStreamCaptureStatusActive) {
        CUDA_CHECK(cudaEventRecordWithFlags(copied_[t], stream, cudaEventRecordExternal));
    } else {
        CUDA_CHECK(cudaEventRecord(copied_[t], stream));
    }
    if (t != 0) { pending_[t] = true; }
}

Tensor Qwen4EngramStage::rows(std::int32_t columns) const {
    return row_index_.slice(0, 0, heads_ * columns).view({heads_, columns});
}

} // namespace ninferno::models::qwen3_5::execution
