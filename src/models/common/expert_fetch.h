#pragma once
// The readers of the expert offload's file-resident layers (#1574; the mailbox and the call's
// side: ops/host_moe/expert_fetch.h). A leader thread spins on the mailbox's sequence word; for
// each call it splits the call's experts over the reader threads, which read each expert's planes
// from the artifact's file (positioned reads through the page cache) into the bounce slot of its
// copy index; then it writes the done word. The bounce is mapped pinned memory the copy kernel
// reads, laid out as a staging slot.

#include "core/arena.h"
#include "ninferno/ops/moe.h"
#include "ops/host_moe/expert_fetch.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <span>
#include <vector>

namespace ninferno::models {

// Where a stretch of the artifact lies in its files (artifact::MaterializedArtifact::
// remote_pieces): artifact offset, bytes, file index, offset in that file.
struct FetchPiece {
    std::uint64_t offset      = 0;
    std::uint64_t bytes       = 0;
    std::uint32_t file        = 0;
    std::uint64_t file_offset = 0;
};

// One layer as the readers see it: where each of its planes (ops::kExpertPlanes) holds expert 0's
// bytes in the artifact (an artifact offset, FetchPiece), one expert's bytes of each, and where
// each lies in a slot, and the slot's bytes: the copy kernel reads bounce slot i at i times the
// call's own slot bytes (ops::moe_expert_slot), not the largest layer's. A pinned layer's entry is
// all zero (never fetched).
struct FetchLayer {
    std::uint64_t offset[ops::kExpertPlanes]    = {};
    std::size_t plane_bytes[ops::kExpertPlanes] = {};
    std::size_t at[ops::kExpertPlanes]          = {};
    std::size_t slot                            = 0;

    [[nodiscard]] bool remote() const noexcept {
        for (const auto b : plane_bytes) {
            if (b != 0) { return true; }
        }
        return false;
    }
};

class ExpertFetch {
public:
    // `files` and `pieces` (sorted by offset): where the artifact's remote bytes lie. `layers` by
    // the plan's layer id; `slots` bounce slots of `slot_bytes` (at least every layer's slot);
    // `threads` readers.
    ExpertFetch(std::vector<std::filesystem::path> files, std::vector<FetchPiece> pieces,
                std::vector<FetchLayer> layers, int slots, std::size_t slot_bytes, int threads);
    ~ExpertFetch();
    ExpertFetch(const ExpertFetch&)            = delete;
    ExpertFetch& operator=(const ExpertFetch&) = delete;

    [[nodiscard]] ops::host_moe::FetchBox* box() const noexcept { return box_; }

    [[nodiscard]] void* device_box() const { return box_memory_->device(); }

    [[nodiscard]] std::uint8_t* device_bounce() const {
        return static_cast<std::uint8_t*>(bounce_memory_->device());
    }

    // The artifact's bytes from `offset` on, read now.
    void read_at(std::uint64_t offset, std::span<std::byte> destination);

    // The bounce as the host writes it.
    [[nodiscard]] const std::uint8_t* bounce() const noexcept { return bounce_; }

    [[nodiscard]] const std::vector<FetchLayer>& layers() const noexcept { return layers_; }

    [[nodiscard]] int threads() const noexcept { return threads_; }

    [[nodiscard]] std::uint64_t experts_read() const noexcept { return experts_.load(); }

    [[nodiscard]] std::uint64_t bytes_read() const noexcept { return bytes_.load(); }

    // The calls answered and the nanoseconds from a call's sequence word seen to its done word
    // written (the readers' share of a file-resident call's wait).
    [[nodiscard]] std::uint64_t calls() const noexcept { return calls_.load(); }

    [[nodiscard]] std::uint64_t call_ns() const noexcept { return call_ns_.load(); }

    // One call's fetches on the calling thread (tests): the box's experts into the bounce.
    void fetch_now();

private:
    void lead();
    void work(int id);
    void read_one(int index, int part = 0, int parts = 1);
    // The artifact's bytes at `offset` into `destination`, across pieces (continuation parts).

    std::vector<FetchLayer> layers_;
    std::vector<FetchPiece> pieces_;
    int slots_                    = 0;
    std::size_t slot_bytes_       = 0;
    int threads_                  = 1;
    std::optional<PinnedHostBuffer> box_memory_, bounce_memory_;
    ops::host_moe::FetchBox* box_ = nullptr;
    std::uint8_t* bounce_         = nullptr;
    struct File;
    std::unique_ptr<File> file_;
    // A call handed to the workers: its layer and count, and the next index to take.
    std::mutex mutex_;
    std::condition_variable wake_, finished_;
    std::uint64_t generation_ = 0;
    int layer_ = 0, count_ = 0, busy_ = 0;
    int parts_              = 1;
    std::uint32_t sequence_ = 0;
    std::atomic<int> next_{0}, completed_{0};
    std::vector<std::thread> workers_;
    std::thread leader_;
    std::atomic<bool> stop_{false};
    std::atomic<std::uint64_t> experts_{0}, bytes_{0}, calls_{0}, call_ns_{0};
};

} // namespace ninferno::models
