#include "core/host_pages.h"

#include "core/host_memory.h"

#ifdef __linux__
#    include <sys/mman.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <system_error>

namespace ninferno {

namespace {

constexpr std::size_t kMakers = 4;
constexpr std::size_t kPage   = 4096;

// Pages of 2 MiB are made in half the time of small ones, 0.4 ms each, and pinned in a third of it.
// Where the host's memory is full of files' pages the kernel first moves those about: 1.3 ms a page
// in the mean, 14 GiB in 2.4 s (RTX 5090's host). Where what is free lies in small pieces it takes
// 10 to 70 ms: 8 GiB took 47 s once (RTX 5070 Ti's). The board reads them for as long as the
// process runs, so they may take ten times what they do at best, all that it makes together, and a
// few slow ones more; past that the rest are small.
constexpr std::chrono::nanoseconds kPatience = std::chrono::milliseconds(50);
constexpr std::chrono::nanoseconds kWorth    = std::chrono::milliseconds(4);

std::atomic<std::int64_t> g_spent_ns{0}; // on large pages
std::atomic<std::int64_t> g_made{0};     // so many of them

bool worth_large_pages() {
    return std::chrono::nanoseconds(g_spent_ns.load()) <= kPatience + g_made.load() * kWorth;
}

} // namespace

std::unique_ptr<HostPages> HostPages::make(std::size_t bytes) {
#ifdef __linux__
    if (bytes == 0) { return nullptr; }
    if (const auto memory = read_host_memory(); !memory || memory->available_bytes < bytes) {
        return nullptr;
    }
    void* const mapped = mmap(nullptr, bytes + kLargePage, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (mapped == MAP_FAILED) { return nullptr; }
    std::unique_ptr<HostPages> pages(new HostPages(mapped, bytes));
    return pages->makers_.empty() ? nullptr : std::move(pages);
#else
    (void)bytes;
    return nullptr;
#endif
}

HostPages::HostPages(void* mapped, std::size_t bytes)
    : mapped_(mapped),
      data_(static_cast<char*>(mapped) +
            (kLargePage - reinterpret_cast<std::uintptr_t>(mapped) % kLargePage) % kLargePage),
      size_(bytes), may_need_moving_(host_pages_may_need_moving()) {
#ifdef __linux__
    (void)madvise(data_, size_, MADV_HUGEPAGE); // a kernel without them makes small ones
    // A fork copies pinned pages there and then: 3 GiB took it 0.9 s and as much memory again.
    (void)madvise(data_, size_, MADV_DONTFORK);
#endif
    // Fewer make them where the system refuses a thread (a container's limit on processes).
    makers_.reserve(kMakers);
    try {
        while (makers_.size() < kMakers) {
            makers_.emplace_back([this] { make_pieces(); });
        }
    } catch (const std::system_error&) {}
}

HostPages::~HostPages() {
    (void)wait();
#ifdef __linux__
    (void)munmap(mapped_, size_ + kLargePage);
#endif
}

void HostPages::make_pieces() noexcept {
    using Clock      = std::chrono::steady_clock;
    const auto touch = [&](std::size_t at) { const_cast<volatile char&>(data_[at]) = 0; };
    for (std::size_t from = 0; (from = next_.fetch_add(kLargePage)) < size_;) {
        const std::size_t to = std::min(from + kLargePage, size_);
#ifdef __linux__
        if (to - from == kLargePage && worth_large_pages()) {
            const auto started = Clock::now();
            touch(from);
            g_spent_ns += (Clock::now() - started) / std::chrono::nanoseconds(1);
            ++g_made;
            // Its first byte has brought the whole piece, or a small page of it.
            unsigned char there = 0;
            if (mincore(data_ + to - kPage, kPage, &there) == 0 && (there & 1U) != 0) {
                large_ += kLargePage;
                continue;
            }
        }
        (void)madvise(data_ + from, to - from, MADV_NOHUGEPAGE);
#endif
        for (std::size_t at = from; at < to; at += kPage) { touch(at); }
    }
}

void* HostPages::wait() noexcept {
    for (std::thread& maker : makers_) { maker.join(); }
    makers_.clear();
    return data_;
}

} // namespace ninferno
