// Host memory whose pages threads of its own make (core/host_pages.h), without a device.

#include "core/host_memory.h"
#include "core/host_pages.h"

#include <cstdio>

#ifdef __linux__
#    include <dlfcn.h>
#    include <pthread.h>
#    include <sys/mman.h>

#    include <cerrno>
#    include <cstddef>
#    include <cstdint>
#    include <memory>
#    include <vector>

namespace {
int threads_left = -1; // that the system still gives this process; -1: any number
} // namespace

// The C++ library finds this one before the C library's.
extern "C" int pthread_create(pthread_t* thread, const pthread_attr_t* attributes,
                              void* (*run)(void*), void* argument) {
    using Create           = int (*)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
    static const auto real = reinterpret_cast<Create>(dlsym(RTLD_NEXT, "pthread_create"));
    if (threads_left == 0) { return EAGAIN; }
    if (threads_left > 0) { --threads_left; }
    return real(thread, attributes, run, argument);
}

namespace {

int failures = 0;

void expect(bool condition, const char* what, int threads) {
    if (condition) { return; }
    std::fprintf(stderr, "%s (threads the system gives: %d)\n", what, threads);
    ++failures;
}

// How many of `bytes` from `data` on have a page behind them.
std::size_t made(void* data, std::size_t bytes) {
    std::vector<unsigned char> there((bytes + 4095) / 4096);
    if (mincore(data, bytes, there.data()) != 0) { return 0; }
    std::size_t pages = 0;
    for (const unsigned char page : there) { pages += page & 1U; }
    return pages * 4096;
}

} // namespace

int main() {
    using ninferno::HostPages;
    constexpr std::size_t kLarge = std::size_t{2} << 20;
    if (ninferno::host_pages_may_need_moving()) {
        expect(HostPages::make(4 * kLarge) == nullptr, "pages that a pin would have to move", -1);
        if (failures == 0) { std::puts("host pages: this host leaves them to the driver"); }
        return failures == 0 ? 0 : 1;
    }
    // One small piece, whole pieces, and a rest of a page.
    for (const std::size_t bytes : {std::size_t{17}, 4 * kLarge, 9 * kLarge + 4097}) {
        for (const int threads : {-1, 0, 1, 2, 3}) {
            threads_left                     = threads;
            std::unique_ptr<HostPages> pages = HostPages::make(bytes);
            threads_left                     = -1;
            if (threads == 0) {
                expect(pages == nullptr, "pages that nobody makes", threads);
                continue;
            }
            expect(pages != nullptr, "no pages, though a thread could make them", threads);
            if (pages == nullptr) { continue; }
            void* const data = pages->wait();
            expect(pages->size() == bytes, "another size", threads);
            expect(reinterpret_cast<std::uintptr_t>(data) % kLarge == 0,
                   "memory that cannot lie in large pages", threads);
            expect(made(data, bytes) >= bytes, "a page is missing", threads);
            expect(pages->wait() == data, "a second wait moved the memory", threads);
            pages.reset();
            unsigned char there = 0;
            expect(mincore(data, 1, &there) != 0 &&
                       mincore(static_cast<char*>(data) + (bytes - 1) / 4096 * 4096, 1, &there) !=
                           0,
                   "the memory outlived its pages", threads);
        }
    }
    expect(HostPages::make(0) == nullptr, "pages of nothing", -1);
    if (failures == 0) { std::puts("host pages: all passed"); }
    return failures == 0 ? 0 : 1;
}
#else
int main() {
    if (ninferno::HostPages::make(1) != nullptr) { return 1; }
    std::puts("host pages: this system has none");
    return 0;
}
#endif
