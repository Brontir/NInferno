#pragma once

// Host memory whose pages threads of its own make while the caller does something else: what a pin
// spends most of its time on.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace ninferno {

// cudaMallocHost makes the pages on one thread and lets no other CUDA call of the process in
// meanwhile. 11 GiB took it 2.1 s on an RTX 4060 Ti's host, and an upload beside it 5.0 s for the
// 2.9 s it takes alone on a 5090's. Four threads make those pages in 0.6 s and slow no upload, and
// the driver then pins them in 0.1 s (PinnedHostBuffer).
//
// They are of 2 MiB while the host has such pieces free, and those are also copied faster than the
// driver's own of 4 KiB: over PCIe 4.0 x16 by an eighth (RTX 5090) to twice (RTX 4090).
class HostPages {
public:
    // Starts making the pages of `bytes`. Null where the system has none of the kind (Windows) or
    // refuses the address range, and where a pin may have to move some of them first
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

private:
    HostPages(void* mapped, std::size_t bytes);
    void make_pieces() noexcept;

    void* mapped_; // the address range
    char* data_;   // the memory in it, from a boundary of 2 MiB on
    std::size_t size_;
    std::atomic<std::size_t> next_{0};      // the first piece nobody makes yet
    std::atomic<std::int64_t> spent_ns_{0}; // on the pieces' first bytes: making a huge page
    std::atomic<std::int64_t> made_{0};     // so many of them
    std::atomic<bool> small_{false};        // the rest in pages of 4 KiB
    std::vector<std::thread> makers_;
};

} // namespace ninferno
