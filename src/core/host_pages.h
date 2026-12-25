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
    // which no error can refuse. Null too where a pin may have to move some of them first
    // (host_pages_may_need_moving), which the driver's own memory never needs.
    //
    // Such a pin can last for ever. It takes all the pages it moves off the kernel's lists at once,
    // and where a new place has to be put together from smaller ones the kernel waits, before it
    // does, until no more than a sixteenth of the listed pages are off: the pin waits for itself.
    // So stood 40 GiB on a host of 128 with 7.1 GiB of them in CMA blocks.
    [[nodiscard]] static std::unique_ptr<HostPages> make(std::size_t bytes);
    ~HostPages();

    HostPages(const HostPages&)            = delete;
    HostPages& operator=(const HostPages&) = delete;

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    // The memory, once all of its pages are there.
    [[nodiscard]] void* wait() noexcept;

    // After wait(): how much of it lies in pages of kLargePage.
    [[nodiscard]] std::size_t large_bytes() const noexcept { return large_; }

private:
    HostPages(void* mapped, std::size_t bytes);
    void make_pieces() noexcept;

    void* mapped_; // the address range
    char* data_;   // the memory in it, from a boundary of 2 MiB on
    std::size_t size_;
    std::atomic<std::size_t> next_{0};  // the first piece nobody makes yet
    std::atomic<std::size_t> large_{0}; // bytes in large pages
    std::vector<std::thread> makers_;
};

} // namespace ninferno
