#include "core/host_pages.h"

#ifdef __linux__
#    include <sys/mman.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>

namespace ninferno {

namespace {

constexpr int kMakers        = 4;
constexpr std::size_t kPage  = 4096;
constexpr std::size_t kPiece = std::size_t{2} << 20; // a huge page

// Pages of 2 MiB are made in half the time of small ones, 0.4 ms each, and pinned in a third of it.
// Where the host's free memory is in smaller pieces the kernel first moves other pages about, 10 to
// 70 ms for each: 8 GiB took 47 s once on an RTX 5070 Ti's host. A few such are a hiccup, but once
// all of them together have taken this long and a millisecond each, the rest are small.
constexpr std::chrono::nanoseconds kPatience = std::chrono::milliseconds(50);
constexpr std::chrono::nanoseconds kWorth    = std::chrono::milliseconds(1);

} // namespace

std::unique_ptr<HostPages> HostPages::make(std::size_t bytes) {
#ifdef __linux__
    if (bytes == 0) { return nullptr; }
    void* const mapped = mmap(nullptr, bytes + kPiece, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (mapped == MAP_FAILED) { return nullptr; }
    return std::unique_ptr<HostPages>(new HostPages(mapped, bytes));
#else
    (void)bytes;
    return nullptr;
#endif
}

HostPages::HostPages(void* mapped, std::size_t bytes)
    : mapped_(mapped), data_(static_cast<char*>(mapped) +
                             (kPiece - reinterpret_cast<std::uintptr_t>(mapped) % kPiece) % kPiece),
      size_(bytes) {
#ifdef __linux__
    (void)madvise(data_, size_, MADV_HUGEPAGE); // a kernel without them makes small ones
#endif
    for (int maker = 0; maker < kMakers; ++maker) {
        makers_.emplace_back([this] { make_pieces(); });
    }
}

HostPages::~HostPages() {
    (void)wait();
#ifdef __linux__
    (void)munmap(mapped_, size_ + kPiece);
#endif
}

void HostPages::make_pieces() noexcept {
    using Clock      = std::chrono::steady_clock;
    const auto touch = [&](std::size_t at) { const_cast<volatile char&>(data_[at]) = 0; };
    for (std::size_t from = 0; (from = next_.fetch_add(kPiece)) < size_;) {
        const std::size_t to = std::min(from + kPiece, size_);
#ifdef __linux__
        if (small_) { (void)madvise(data_ + from, to - from, MADV_NOHUGEPAGE); }
#endif
        const auto started = Clock::now();
        touch(from);
        const std::chrono::nanoseconds spent(spent_ns_ += (Clock::now() - started) /
                                                          std::chrono::nanoseconds(1));
        if (spent > kPatience + ++made_ * kWorth) { small_ = true; }
        for (std::size_t at = from + kPage; at < to; at += kPage) { touch(at); }
    }
}

void* HostPages::wait() noexcept {
    for (std::thread& maker : makers_) { maker.join(); }
    makers_.clear();
    return data_;
}

} // namespace ninferno
