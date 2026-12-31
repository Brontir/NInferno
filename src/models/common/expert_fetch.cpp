#include "models/common/expert_fetch.h"

#include "artifact/file_io.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace ninferno::models {

struct ExpertFetch::File {
    explicit File(const std::vector<std::filesystem::path>& paths) {
        files.reserve(paths.size());
        for (const auto& p : paths) { files.push_back(std::make_unique<artifact::InputFile>(p)); }
    }

    std::vector<std::unique_ptr<artifact::InputFile>> files; // InputFile neither copies nor moves
};

ExpertFetch::ExpertFetch(std::vector<std::filesystem::path> files, std::vector<FetchPiece> pieces,
                         std::vector<FetchLayer> layers, int slots, std::size_t slot_bytes,
                         int threads)
    : layers_(std::move(layers)), pieces_(std::move(pieces)), slots_(slots),
      slot_bytes_(slot_bytes), threads_(std::max(1, threads)),
      file_(std::make_unique<File>(files)) {
    for (const auto& p : pieces_) {
        if (p.file >= file_->files.size()) {
            throw std::invalid_argument("expert fetch: a piece names no file");
        }
    }
    if (slots_ <= 0 || slots_ > ops::host_moe::kMaxFetches || slot_bytes_ == 0) {
        throw std::invalid_argument("expert fetch: " + std::to_string(slots_) +
                                    " bounce slots of " + std::to_string(slot_bytes_) + " bytes");
    }
    for (auto& l : layers_) {
        if (!l.remote()) { continue; }
        if (l.slot == 0) { l.slot = slot_bytes_; }
        if (l.slot > slot_bytes_) {
            throw std::invalid_argument("expert fetch: a layer's slot past the bounce's");
        }
        for (int q = 0; q < ops::kExpertPlanes; ++q) {
            if (l.plane_bytes[q] != 0 && l.at[q] + l.plane_bytes[q] > l.slot) {
                throw std::invalid_argument("expert fetch: a plane past its slot");
            }
        }
    }
    box_memory_.emplace(sizeof(ops::host_moe::FetchBox));
    std::memset(box_memory_->data(), 0, box_memory_->size());
    box_ = static_cast<ops::host_moe::FetchBox*>(box_memory_->data());
    box_->progressive = 1;
    bounce_memory_.emplace(static_cast<std::size_t>(slots_) * slot_bytes_);
    bounce_ = static_cast<std::uint8_t*>(bounce_memory_->data());
    workers_.reserve(static_cast<std::size_t>(threads_));
    for (int i = 0; i < threads_; ++i) {
        workers_.emplace_back([this, i] { work(i); });
    }
    leader_ = std::thread([this] { lead(); });
}

ExpertFetch::~ExpertFetch() {
    stop_.store(true);
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        ++generation_;
    }
    wake_.notify_all();
    if (leader_.joinable()) { leader_.join(); }
    for (auto& w : workers_) {
        if (w.joinable()) { w.join(); }
    }
}

void ExpertFetch::read_one(int index, int part, int parts) {
    const int layer = layer_;
    if (layer < 0 || static_cast<std::size_t>(layer) >= layers_.size()) {
        throw std::runtime_error("expert fetch: layer " + std::to_string(layer) + " is not known");
    }
    const FetchLayer& l = layers_[static_cast<std::size_t>(layer)];
    const int e         = box_->expert[index];
    // The layer's own slot stride (its formats' planes), as the copy kernel reads the bounce.
    std::uint8_t* slot  = bounce_ + static_cast<std::size_t>(index) * l.slot;
    const std::size_t begin = static_cast<std::size_t>(part) * ops::host_moe::kFetchRange;
    const std::size_t end   = parts == 1 ? l.slot : begin + ops::host_moe::kFetchRange;
    std::uint64_t bytes = 0;
    for (int q = 0; q < ops::kExpertPlanes; ++q) {
        const auto first = std::max(begin, l.at[q]);
        const auto last  = std::min(end, l.at[q] + l.plane_bytes[q]);
        if (first >= last) { continue; }
        auto* dst = reinterpret_cast<std::byte*>(slot + first);
        read_at(l.offset[q] + static_cast<std::uint64_t>(e) * l.plane_bytes[q] + (first - l.at[q]),
                std::span<std::byte>(dst, last - first));
        bytes += last - first;
    }
    if (part == 0) { experts_.fetch_add(1); }
    bytes_.fetch_add(bytes);
}

void ExpertFetch::read_at(std::uint64_t offset, std::span<std::byte> destination) {
    while (!destination.empty()) {
        // The last piece starting at or before `offset`.
        auto it =
            std::upper_bound(pieces_.begin(), pieces_.end(), offset,
                             [](std::uint64_t o, const FetchPiece& p) { return o < p.offset; });
        if (it == pieces_.begin()) {
            throw std::runtime_error("expert fetch: offset before the pieces");
        }
        --it;
        if (offset >= it->offset + it->bytes) {
            throw std::runtime_error("expert fetch: offset " + std::to_string(offset) +
                                     " in no piece");
        }
        const std::uint64_t in   = offset - it->offset;
        const std::uint64_t take = std::min<std::uint64_t>(it->bytes - in, destination.size());
        file_->files[it->file]->read_exact(it->file_offset + in,
                                           destination.first(static_cast<std::size_t>(take)));
        destination = destination.subspan(static_cast<std::size_t>(take));
        offset += take;
    }
}

void ExpertFetch::work(int) {
    std::uint64_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&] { return generation_ != seen; });
            seen = generation_;
            if (stop_.load()) { return; }
        }
        // A failed read is fatal: the copy kernel would read a slot the readers never filled.
        try {
            const int jobs = count_ * parts_;
            for (int i = next_.fetch_add(1); i < jobs; i = next_.fetch_add(1)) {
                read_one(i / parts_, i % parts_, parts_);
                if (parts_ > 1) {
                    const int ticket = completed_.fetch_add(1, std::memory_order_relaxed);
                    auto& ready      = box_->ready[ticket];
                    ready.index      = i;
                    std::atomic_thread_fence(std::memory_order_release);
                    ready.seq = sequence_;
                }
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr, "expert fetch: %s\n", error.what());
            std::abort();
        }
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            if (--busy_ == 0) { finished_.notify_one(); }
        }
    }
}

void ExpertFetch::fetch_now() {
    layer_ = box_->layer;
    count_ = std::min(box_->count, slots_);
    for (int i = 0; i < count_; ++i) { read_one(i); }
}

// The leader: the plan publishes a call by its sequence word (after its entries); the readers'
// bytes are visible to the GPU before the done word, which the copy kernel spins on.
void ExpertFetch::lead() {
    std::uint32_t last = 0;
    while (!stop_.load(std::memory_order_relaxed)) {
        const std::uint32_t seq = box_->seq;
        if (seq == last) {
            std::this_thread::yield();
            continue;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const auto seen = std::chrono::steady_clock::now();
        last            = seq;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            layer_ = box_->layer;
            count_ = std::min(box_->count, slots_);
            // The producer sends one part for whole-slot reads and never
            // exceeds the fixed ticket budget for a range request.
            parts_ = std::max(box_->parts, 1);
            if (parts_ > 1 && (count_ <= 0 || parts_ > ops::host_moe::kFetchTickets / count_)) {
                std::fprintf(stderr, "expert fetch: invalid range count\n");
                std::abort();
            }
            sequence_ = seq;
            completed_.store(0, std::memory_order_relaxed);
            next_.store(0);
            busy_ = threads_;
            ++generation_;
            wake_.notify_all();
            finished_.wait(lock, [&] { return busy_ == 0; });
        }
        std::atomic_thread_fence(std::memory_order_release);
        box_->done = seq;
        calls_.fetch_add(1);
        call_ns_.fetch_add(
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - seen)
                                           .count()));
    }
}

} // namespace ninferno::models
