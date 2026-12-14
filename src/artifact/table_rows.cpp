#include "artifact/table_rows.h"

#include "artifact/binder.h"
#include "artifact/file_io.h"
#include "artifact/framing.h"
#include "artifact/reader.h"
#include "core/sys.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ninferno::artifact {
namespace {

constexpr std::uint64_t kPage = kPayloadAlignment;

// A page-aligned host buffer that grows and keeps its largest size.
class PageBuffer {
public:
    PageBuffer() = default;

    ~PageBuffer() { sys::aligned_free(data_); }

    PageBuffer(const PageBuffer&)            = delete;
    PageBuffer& operator=(const PageBuffer&) = delete;

    std::byte* reserve(std::size_t pages) {
        if (pages > pages_) {
            void* grown = sys::aligned_alloc(kPage, pages * kPage);
            if (grown == nullptr) { throw std::bad_alloc(); }
            sys::aligned_free(data_);
            data_  = static_cast<std::byte*>(grown);
            pages_ = pages;
        }
        return data_;
    }

private:
    std::byte* data_   = nullptr;
    std::size_t pages_ = 0;
};

// Runs fn(0 .. count-1) on a fixed set of threads and the caller's, returning when all are done
// (the first exception is rethrown). One run at a time.
class IoPool {
public:
    explicit IoPool(std::uint32_t threads) {
        for (std::uint32_t t = 1; t < threads; ++t) {
            workers_.emplace_back([this] { serve(); });
        }
    }

    ~IoPool() {
        {
            const std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (std::thread& worker : workers_) { worker.join(); }
    }

    IoPool(const IoPool&)            = delete;
    IoPool& operator=(const IoPool&) = delete;

    template <class Fn>
    void run(std::size_t count, Fn&& fn) {
        if (count == 0) { return; }
        auto run   = std::make_shared<Run>();
        run->fn    = [&fn](std::size_t i) { fn(i); };
        run->count = count;
        if (count > 1 && !workers_.empty()) {
            {
                const std::lock_guard lock(mutex_);
                current_ = run;
            }
            wake_.notify_all();
        }
        work(*run);
        std::unique_lock lock(run->mutex);
        run->done.wait(lock, [&] { return run->finished == run->count; });
        {
            const std::lock_guard pool_lock(mutex_);
            if (current_ == run) { current_.reset(); }
        }
        if (run->error) { std::rethrow_exception(run->error); }
    }

private:
    struct Run {
        std::function<void(std::size_t)> fn;
        std::size_t count = 0;
        std::atomic<std::size_t> next{0};
        std::mutex mutex;
        std::condition_variable done;
        std::size_t finished = 0; // under mutex
        std::exception_ptr error; // under mutex
    };

    static void work(Run& run) {
        for (std::size_t i = run.next.fetch_add(1); i < run.count; i = run.next.fetch_add(1)) {
            std::exception_ptr error;
            try {
                run.fn(i);
            } catch (...) { error = std::current_exception(); }
            const std::lock_guard lock(run.mutex);
            if (error && !run.error) { run.error = error; }
            if (++run.finished == run.count) { run.done.notify_all(); }
        }
    }

    void serve() {
        std::shared_ptr<Run> seen;
        for (;;) {
            std::shared_ptr<Run> run;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] { return stop_ || (current_ && current_ != seen); });
                if (stop_) { return; }
                run = current_;
            }
            seen = run;
            work(*run);
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::shared_ptr<Run> current_;
    bool stop_ = false;
};

// Row -> cache slot, open addressing with linear probing and backward-shift deletion.
class SlotMap {
public:
    explicit SlotMap(std::uint64_t entries) {
        std::uint64_t size = 16;
        bits_              = 4;
        while (size < 2 * entries) {
            size <<= 1;
            ++bits_;
        }
        keys_.assign(size, kEmpty);
        slots_.assign(size, 0);
        mask_ = size - 1;
    }

    [[nodiscard]] std::optional<std::uint32_t> find(std::int32_t row) const {
        for (std::uint64_t i = home(row);; i = (i + 1) & mask_) {
            if (keys_[i] == row) { return slots_[i]; }
            if (keys_[i] == kEmpty) { return std::nullopt; }
        }
    }

    void insert(std::int32_t row, std::uint32_t slot) {
        std::uint64_t i = home(row);
        while (keys_[i] != kEmpty) { i = (i + 1) & mask_; }
        keys_[i]  = row;
        slots_[i] = slot;
    }

    void erase(std::int32_t row) {
        std::uint64_t i = home(row);
        while (keys_[i] != row) {
            if (keys_[i] == kEmpty) { return; }
            i = (i + 1) & mask_;
        }
        // Shift later members of the probe run back into the hole when their home allows it.
        for (std::uint64_t j = (i + 1) & mask_; keys_[j] != kEmpty; j = (j + 1) & mask_) {
            const std::uint64_t k = home(keys_[j]);
            const bool stays      = i <= j ? (i < k && k <= j) : (i < k || k <= j);
            if (stays) { continue; }
            keys_[i]  = keys_[j];
            slots_[i] = slots_[j];
            i         = j;
        }
        keys_[i] = kEmpty;
    }

private:
    static constexpr std::int32_t kEmpty = -1;

    [[nodiscard]] std::uint64_t home(std::int32_t row) const {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(row)) *
                0x9E3779B97F4A7C15ULL) >>
               (64 - bits_);
    }

    std::vector<std::int32_t> keys_;
    std::vector<std::uint32_t> slots_;
    std::uint64_t mask_ = 0;
    int bits_           = 0;
};

} // namespace

struct TableRowReader::Impl {
    TableRowsLayout layout;
    InputFile file;
    std::uint64_t row_bytes = 0; // a row's bytes over every plane: one cache slot
    std::uint64_t capacity  = 0;
    std::vector<std::byte> slab;          // capacity x row_bytes, the planes of a row in order
    std::vector<std::int32_t> slot_row;   // the row a slot holds
    std::vector<std::uint8_t> referenced; // CLOCK bits
    std::uint64_t used = 0;
    std::uint64_t hand = 0;
    SlotMap map;
    IoPool pool;
    PageBuffer pages_buffer;
    std::vector<std::uint64_t> pages; // the call's distinct pages, ascending

    struct Miss {
        std::int32_t row;
        std::size_t index;
    };

    std::vector<Miss> misses;
    TableRowsStats stats;

    Impl(TableRowsLayout l, std::uint64_t cache_rows, std::uint32_t io_threads)
        : layout(std::move(l)), file(layout.path), capacity(cache_rows), map(cache_rows),
          pool(std::max<std::uint32_t>(io_threads, 1)) {
        if (layout.rows == 0 ||
            layout.rows > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument(layout.path.string() + ": table row count out of range");
        }
        if (layout.planes.empty()) {
            throw std::invalid_argument(layout.path.string() + ": a table has at least one plane");
        }
        for (const TableRowsPlane& plane : layout.planes) {
            if (plane.row_bytes == 0 || plane.row_bytes > kPage) {
                throw std::invalid_argument(layout.path.string() +
                                            ": a table row's plane must be 1..4096 bytes");
            }
            const std::uint64_t end = plane.offset + layout.rows * plane.row_bytes;
            if (end < plane.offset || end > file.bytes()) {
                throw std::invalid_argument(layout.path.string() +
                                            ": the table's rows run past the end of the file");
            }
            row_bytes += plane.row_bytes;
        }
        if (capacity >= std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument("table row cache too large");
        }
        slab.resize(capacity * row_bytes);
        slot_row.assign(capacity, -1);
        referenced.assign(capacity, 0);
        // The first direct read opens the direct descriptor; do it here, on one thread.
        std::byte* page = pages_buffer.reserve(1);
        (void)file.read_direct((layout.planes[0].offset / kPage) * kPage,
                               std::span<std::byte>(page, kPage));
    }

    // A cached row's bytes to every plane's destination (row index i).
    void scatter(const std::byte* from, std::span<std::byte* const> planes, std::size_t i) const {
        for (std::size_t p = 0; p < layout.planes.size(); ++p) {
            const std::uint32_t bytes = layout.planes[p].row_bytes;
            std::memcpy(planes[p] + i * bytes, from, bytes);
            from += bytes;
        }
    }

    void put(std::int32_t row, std::span<std::byte* const> planes, std::size_t i) {
        if (capacity == 0 || map.find(row)) { return; }
        std::uint64_t slot = 0;
        if (used < capacity) {
            slot = used++;
        } else {
            while (referenced[hand] != 0) {
                referenced[hand] = 0;
                hand             = (hand + 1) % capacity;
            }
            slot = hand;
            hand = (hand + 1) % capacity;
            map.erase(slot_row[slot]);
        }
        slot_row[slot]   = row;
        referenced[slot] = 0; // a row read once goes first; a hit marks it
        map.insert(row, static_cast<std::uint32_t>(slot));
        std::byte* to = slab.data() + slot * row_bytes;
        for (std::size_t p = 0; p < layout.planes.size(); ++p) {
            const std::uint32_t bytes = layout.planes[p].row_bytes;
            std::memcpy(to, planes[p] + i * bytes, bytes);
            to += bytes;
        }
    }

    // The pages holding `bytes` bytes at `at` (one, or two across a page boundary).
    void add_pages(std::uint64_t at, std::uint32_t bytes) {
        const std::uint64_t first = at / kPage;
        const std::uint64_t last  = (at + bytes - 1) / kPage;
        pages.push_back(first);
        if (last != first) { pages.push_back(last); }
    }

    void copy_out(const std::byte* buffer, std::uint64_t at, std::uint32_t bytes,
                  std::byte* to) const {
        std::uint32_t copied = 0;
        while (copied < bytes) {
            const std::uint64_t byte = at + copied;
            const auto p             = static_cast<std::size_t>(
                std::lower_bound(pages.begin(), pages.end(), byte / kPage) - pages.begin());
            const auto within = static_cast<std::size_t>(byte % kPage);
            const auto take =
                static_cast<std::uint32_t>(std::min<std::uint64_t>(bytes - copied, kPage - within));
            std::memcpy(to + copied, buffer + p * kPage + within, take);
            copied += take;
        }
    }

    void gather(std::span<const std::int32_t> rows, std::span<std::byte* const> planes) {
        if (planes.size() != layout.planes.size()) {
            throw std::invalid_argument("gather: one destination a plane");
        }
        misses.clear();
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const std::int32_t row = rows[i];
            if (row < 0 || static_cast<std::uint64_t>(row) >= layout.rows) {
                throw std::out_of_range("gather: table row " + std::to_string(row) +
                                        " outside the table's " + std::to_string(layout.rows));
            }
            if (const auto slot = capacity ? map.find(row) : std::nullopt) {
                scatter(slab.data() + *slot * row_bytes, planes, i);
                referenced[*slot] = 1;
            } else {
                misses.push_back({row, i});
            }
        }
        stats.requests += rows.size();
        stats.cache_hits += rows.size() - misses.size();
        if (misses.empty()) { return; }

        pages.clear();
        for (const Miss& miss : misses) {
            for (const TableRowsPlane& plane : layout.planes) {
                add_pages(plane.offset + static_cast<std::uint64_t>(miss.row) * plane.row_bytes,
                          plane.row_bytes);
            }
        }
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        std::byte* buffer = pages_buffer.reserve(pages.size());
        const auto start  = std::chrono::steady_clock::now();
        pool.run(pages.size(), [&](std::size_t p) {
            const std::span<std::byte> page(buffer + p * kPage, kPage);
            const std::uint64_t at   = pages[p] * kPage;
            const std::size_t got    = file.read_direct(at, page);
            const std::uint64_t need = std::min<std::uint64_t>(kPage, file.bytes() - at);
            if (got < need) {
                throw std::runtime_error(layout.path.string() + ": short table read at byte " +
                                         std::to_string(at));
            }
        });
        stats.read_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        stats.page_reads += pages.size();
        stats.read_bytes += pages.size() * kPage;

        for (const Miss& miss : misses) {
            for (std::size_t p = 0; p < layout.planes.size(); ++p) {
                const TableRowsPlane& plane = layout.planes[p];
                copy_out(buffer,
                         plane.offset + static_cast<std::uint64_t>(miss.row) * plane.row_bytes,
                         plane.row_bytes, planes[p] + miss.index * plane.row_bytes);
            }
        }
        for (const Miss& miss : misses) { put(miss.row, planes, miss.index); }
    }
};

TableRowsLayout table_rows_layout(const Reader& reader, const ParameterReference& reference) {
    const auto& parts = reference.binding.parts;
    if (parts.size() != 1 || parts[0].begin != 0) {
        throw ArtifactError(reference.name + ": a file-resident table must be one whole object");
    }
    const ObjectHandle handle = parts[0].object;
    const WeightGeometry& g   = reader.geometry(handle);
    if (g.shape.size() != 2 || parts[0].end != g.elements) {
        throw ArtifactError(reference.name + ": a file-resident table must be one whole matrix");
    }

    struct Plane {
        std::uint64_t offset, row_bytes;
    };

    std::vector<Plane> planes{{0, g.code_bytes_per_row}};
    if (g.high_bytes_per_row != 0) { planes.push_back({g.high_offset, g.high_bytes_per_row}); }
    if (g.scale_bytes_per_row != 0) { planes.push_back({g.scale_offset, g.scale_bytes_per_row}); }
    const std::uint64_t base = object_offset(reader.directory().object(handle));
    TableRowsLayout out;
    out.rows = g.shape[0];
    std::optional<std::size_t> file;
    for (const Plane& plane : planes) {
        if (plane.row_bytes == 0 || plane.row_bytes > kPage) {
            throw ArtifactError(reference.name + ": a table row's plane must be 1..4096 bytes");
        }
        const auto segments = reader.segments(base + plane.offset, out.rows * plane.row_bytes);
        if (segments.size() != 1 || (file && *file != segments[0].file_index)) {
            throw ArtifactError(reference.name + ": the table spans more than one file");
        }
        file = segments[0].file_index;
        out.planes.push_back(
            {segments[0].file_offset, static_cast<std::uint32_t>(plane.row_bytes)});
    }
    out.path = reader.file_path(*file);
    return out;
}

TableRowReader::TableRowReader(TableRowsLayout layout, std::uint64_t cache_rows,
                               std::uint32_t io_threads)
    : impl_(std::make_unique<Impl>(std::move(layout), cache_rows, io_threads)) {}

TableRowReader::~TableRowReader() = default;

void TableRowReader::gather(std::span<const std::int32_t> rows,
                            std::span<std::byte* const> planes) {
    impl_->gather(rows, planes);
}

const TableRowsLayout& TableRowReader::layout() const noexcept { return impl_->layout; }

std::uint64_t TableRowReader::cache_capacity() const noexcept { return impl_->capacity; }

std::uint64_t TableRowReader::cache_bytes() const noexcept { return impl_->slab.size(); }

TableRowsStats TableRowReader::stats() const noexcept { return impl_->stats; }

} // namespace ninferno::artifact
