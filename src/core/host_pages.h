#pragma once

// Host memory whose pages threads of its own make: what a pin spends most of its time on
// (PinnedHostBuffer, core/arena.h, which decides where they serve).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace ninferno {

// A page of the kind that the host's memory management unit, the IOMMU and the board translate in
// one step.
inline constexpr std::size_t kLargePage = std::size_t{2} << 20;

// cudaMallocHost makes the pages on one thread and lets no other CUDA call of the process in
// meanwhile. 11 GiB took it 2.1 s on an RTX 4060 Ti's host, and an upload beside it 5.0 s for the
// 2.9 s it takes alone on a 5090's. Four threads make those pages in 0.6 s and slow no upload, and
// the driver then pins them in 0.1 s.
//
// They are of 2 MiB while the host has such pieces free, and the board also reads those faster than
// the driver's own of 4 KiB, a copy and a kernel alike: over PCIe 4.0 x16 by 7 % (RTX 5070 Ti) to
// twice (RTX 4090's host).
class HostPages {
public:
    // Starts making the pages of `bytes`. Null where the system has none of the kind (Windows),
    // refuses the address range, or has not as much memory left: a page is made by writing to it,
    // which no error can refuse.
    [[nodiscard]] static std::unique_ptr<HostPages> make(std::size_t bytes);
    ~HostPages();

    HostPages(const HostPages&)            = delete;
    HostPages& operator=(const HostPages&) = delete;

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    // The memory, once all of its pages are there.
    [[nodiscard]] void* wait() noexcept;

    // After wait(): how much of it lies in pages of kLargePage.
    [[nodiscard]] std::size_t large_bytes() const noexcept { return large_; }

    // Whether the host had places left, before the pages were made, that a pin moves them out of
    // (host_pages_may_need_moving). Once they are made it may have none: these pages took them.
    [[nodiscard]] bool may_need_moving() const noexcept { return may_need_moving_; }

    void expect_moving() noexcept { may_need_moving_ = true; } // for a test, on any host

private:
    HostPages(void* mapped, std::size_t bytes);
    void make_pieces() noexcept;

    void* mapped_; // the address range
    char* data_;   // the memory in it, from a boundary of 2 MiB on
    std::size_t size_;
    bool may_need_moving_;
    std::atomic<std::size_t> next_{0};  // the first piece nobody makes yet
    std::atomic<std::size_t> large_{0}; // bytes in large pages
    std::vector<std::thread> makers_;
};

} // namespace ninferno
