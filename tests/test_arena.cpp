#include "core/arena.h"
#include "core/device.h"
#include "core/host_pages.h"
#include "support/cuda.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

int fail(const char* message) {
    std::cerr << message << '\n';
    return 1;
}

template <typename Exception, typename Fn>
int expect_throws(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const Exception&) { return 0; }
    std::cerr << label << " did not throw expected exception\n";
    return 1;
}

int expect_size(std::size_t actual, std::size_t expected, const char* label) {
    if (actual == expected) { return 0; }
    std::cerr << label << " expected " << expected << ", got " << actual << '\n';
    return 1;
}

int expect_ptr(void* actual, void* expected, const char* label) {
    if (actual == expected) { return 0; }
    std::cerr << label << " expected " << expected << ", got " << actual << '\n';
    return 1;
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (count_err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(count_err) << '\n';
        return 1;
    }
    if (count == 0) {
        std::cout << "SKIP: no CUDA devices\n";
        return 77;
    }

    int failures = 0;
    CUDA_CHECK(cudaSetDevice(0));

    ninferno::DeviceBuffer empty;
    failures += expect_ptr(empty.p, nullptr, "empty device buffer pointer");
    failures += expect_size(empty.bytes, 0, "empty device buffer size");

    const std::array<std::uint8_t, 8> host_source{0, 1, 2, 3, 4, 5, 6, 7};
    std::array<std::uint8_t, 8> host_destination{};
    ninferno::DeviceBuffer buffer(host_source.size());
    buffer.copy_from_host(host_source.data(), host_source.size());
    buffer.copy_to_host(host_destination.data(), host_destination.size());
    if (host_destination != host_source) {
        ++failures;
        std::cerr << "device buffer round trip changed payload\n";
    }
    failures += expect_throws<std::out_of_range>(
        [&] { buffer.copy_from_host(host_source.data(), 2, buffer.bytes - 1); },
        "device buffer upload range");
    ninferno::DeviceBuffer moved_buffer(std::move(buffer));
    failures += expect_ptr(buffer.p, nullptr, "moved-from device buffer pointer");
    failures += expect_size(buffer.bytes, 0, "moved-from device buffer size");
    failures += expect_size(moved_buffer.bytes, host_source.size(), "moved device buffer size");

    ninferno::DeviceArena arena(1024);
    failures += expect_size(arena.capacity(), 1024, "arena.capacity");
    failures += expect_size(arena.used(), 0, "arena.used initial");
    failures += expect_size(arena.peak_used(), 0, "arena.peak initial");
    if (arena.base() == nullptr) {
        ++failures;
        std::cerr << "arena base is null\n";
    }

    auto* base       = static_cast<unsigned char*>(arena.base());
    ninferno::Tensor a = arena.alloc(ninferno::DType::BF16, {3, 5});
    failures += expect_ptr(a.data, base, "first allocation pointer");
    failures += expect_size(a.bytes(), 30, "first allocation bytes");
    failures += expect_size(arena.used(), 30, "arena.used after first allocation");
    failures += expect_size(arena.peak_used(), 30, "arena.peak after first allocation");

    ninferno::Tensor b = arena.alloc(ninferno::DType::U8, {17}, 64);
    failures += expect_ptr(b.data, base + 64, "second allocation pointer");
    if (reinterpret_cast<std::uintptr_t>(b.data) % 64 != 0) {
        ++failures;
        std::cerr << "second allocation is not 64-byte aligned\n";
    }
    failures += expect_size(arena.used(), 81, "arena.used after second allocation");
    failures += expect_size(arena.peak_used(), 81, "arena.peak after second allocation");

    const std::size_t used_before_scope = arena.used();
    void* transient_ptr                 = nullptr;
    std::size_t peak_after_transient    = 0;
    {
        auto outer_scope         = arena.scope();
        ninferno::Tensor transient = arena.alloc(ninferno::DType::U8, {11}, 128);
        transient_ptr            = transient.data;
        const std::size_t used   = arena.used();
        if (used <= used_before_scope) {
            ++failures;
            std::cerr << "transient allocation did not advance arena cursor\n";
        }
        {
            auto inner_scope = arena.scope();
            (void)arena.alloc(ninferno::DType::U8, {7}, 64);
        }
        failures += expect_size(arena.used(), used, "arena.used after nested scope");
        peak_after_transient = arena.peak_used();
    }
    failures += expect_size(arena.peak_used(), peak_after_transient, "arena.peak after scope exit");
    failures += expect_size(arena.used(), used_before_scope, "arena.used after scope exit");
    ninferno::Tensor reused = arena.alloc(ninferno::DType::U8, {5}, 128);
    failures += expect_ptr(reused.data, transient_ptr, "allocation after scope pointer");

    const std::size_t used_before_exception_scope = arena.used();
    failures += expect_throws<std::runtime_error>(
        [&] {
            auto exception_scope = arena.scope();
            (void)arena.alloc(ninferno::DType::U8, {9}, 64);
            throw std::runtime_error("scope unwind");
        },
        "arena scope exception");
    failures +=
        expect_size(arena.used(), used_before_exception_scope, "arena.used after exception scope");

    const std::size_t used_before_failures = arena.used();
    const std::size_t peak_before_failures = arena.peak_used();
    failures += expect_throws<std::bad_alloc>(
        [&] { (void)arena.alloc(ninferno::DType::FP32, {300}, 256); }, "arena oom");
    failures += expect_size(arena.used(), used_before_failures, "arena.used after oom");
    failures += expect_size(arena.peak_used(), peak_before_failures, "arena.peak after oom");

    arena.reset();
    failures += expect_size(arena.used(), 0, "arena.used after reset");
    failures += expect_size(arena.peak_used(), peak_before_failures, "arena.peak after reset");
    arena.reset_peak();
    failures += expect_size(arena.peak_used(), 0, "arena.peak after reset_peak on empty arena");
    ninferno::Tensor c = arena.alloc(ninferno::DType::U8, {4});
    failures += expect_ptr(c.data, base, "allocation after reset pointer");
    failures += expect_size(arena.peak_used(), 4, "arena.peak after reset allocation");

    // A scope that outlives a reset() must not rewind the next generation's live allocations.
    {
        auto stale_scope = arena.scope();
        (void)arena.alloc(ninferno::DType::U8, {8});
        arena.reset();
        (void)arena.alloc(ninferno::DType::U8, {64}, 64);
        (void)arena.alloc(ninferno::DType::U8, {64}, 64);
    }
    failures += expect_size(arena.used(), 128, "arena.used after a scope outlived reset");
    arena.reset();
    arena.reset_peak();
    ninferno::Tensor after_generation = arena.alloc(ninferno::DType::U8, {4});
    failures += expect_ptr(after_generation.data, base, "allocation after generation reset");

    ninferno::DeviceArena moved(std::move(arena));
    if (arena.base() != nullptr || arena.capacity() != 0 || arena.used() != 0) {
        ++failures;
        std::cerr << "move construction did not clear source arena\n";
    }
    failures += expect_size(arena.peak_used(), 0, "moved-from arena peak");
    failures += expect_size(moved.capacity(), 1024, "moved arena capacity");
    failures += expect_size(moved.peak_used(), 4, "moved arena peak");

    void* external = nullptr;
    CUDA_CHECK(cudaMalloc(&external, 512));
    {
        ninferno::DeviceArena borrowed(ninferno::DeviceSpan{external, 512});
        failures += expect_ptr(borrowed.base(), external, "borrowed arena base");
        failures += expect_size(borrowed.capacity(), 512, "borrowed arena capacity");
        const ninferno::Tensor item = borrowed.alloc(ninferno::DType::U8, {17}, 64);
        failures += expect_ptr(item.data, external, "borrowed arena allocation");
        failures += expect_size(borrowed.used(), 17, "borrowed arena used");
    }
    CUDA_CHECK(cudaMemset(external, 0, 512));
    CUDA_CHECK(cudaFree(external));

    ninferno::PinnedHostBuffer pinned(128);
    if (pinned.data() == nullptr) {
        ++failures;
        std::cerr << "pinned data is null\n";
    }
    failures += expect_size(pinned.size(), 128, "pinned.size");
    std::memset(pinned.data(), 0x5a, pinned.size());

    // A large buffer lies in pages that the process makes (core/host_pages.h), begun ahead or not:
    // a copy takes it by the host's address and a kernel by the board's own, and it counts, with
    // its large pages, until it goes.
    constexpr std::size_t kLarge = (std::size_t{5} << 20) + 17;
    for (const bool ahead : {false, true}) {
        const std::size_t base       = ninferno::pinned_host_bytes();
        const std::size_t base_large = ninferno::pinned_host_large_bytes();
        void* at                     = nullptr;
        {
            auto pages = ahead ? ninferno::PinnedHostBuffer::begin(kLarge) : nullptr;
            std::optional<ninferno::PinnedHostBuffer> made(std::in_place, kLarge, std::move(pages));
            at = made->data();
            failures += expect_size(made->size(), kLarge, "a large buffer's size");
            failures += expect_size(ninferno::pinned_host_bytes(), base + kLarge, "pinned bytes");
            if (ninferno::pinned_host_large_bytes() > base_large + kLarge) {
                ++failures;
                std::cerr << "more bytes in large pages than there are\n";
            }
            auto* const bytes = static_cast<unsigned char*>(at);
            for (std::size_t i = 0; i < kLarge; ++i) { bytes[i] = static_cast<unsigned char>(i); }
            // It goes where the buffer moves, and the buffers it left take nothing with them.
            std::optional<ninferno::PinnedHostBuffer> passed(std::in_place, std::move(*made));
            made.reset();
            ninferno::PinnedHostBuffer moved(128);
            moved = std::move(*passed);
            passed.reset();
            failures += expect_ptr(moved.data(), at, "its memory after two moves");
            failures +=
                expect_size(ninferno::pinned_host_bytes(), base + kLarge, "after two moves");
            void* device_copy = nullptr;
            CUDA_CHECK(cudaMalloc(&device_copy, kLarge));
            std::vector<unsigned char> back(kLarge);
            for (const bool mapped : {false, true}) {
                CUDA_CHECK(cudaMemset(device_copy, 0, kLarge));
                CUDA_CHECK(cudaMemcpy(device_copy, mapped ? moved.device() : moved.data(), kLarge,
                                      cudaMemcpyDefault));
                CUDA_CHECK(cudaMemcpy(back.data(), device_copy, kLarge, cudaMemcpyDeviceToHost));
                if (std::memcmp(back.data(), moved.data(), kLarge) != 0) {
                    ++failures;
                    std::cerr << "a copy out of a large buffer changed bytes\n";
                }
            }
            CUDA_CHECK(cudaFree(device_copy));
        }
        failures += expect_size(ninferno::pinned_host_bytes(), base, "the buffer is gone");
        failures += expect_size(ninferno::pinned_host_large_bytes(), base_large, "its pages too");
        unsigned int flags = 0;
        if (cudaHostGetFlags(&flags, at) == cudaSuccess) {
            ++failures;
            std::cerr << "the driver still pins memory that is gone\n";
        }
        (void)cudaGetLastError();
    }
    if (ninferno::HostPages::make(0) != nullptr ||
        ninferno::HostPages::make(std::size_t{1} << 45) != nullptr) {
        ++failures;
        std::cerr << "pages of nothing, or of more than the host has\n";
    }
    try {
        ninferno::PinnedHostBuffer beyond(std::size_t{1} << 45);
        ++failures;
        std::cerr << "a pinned buffer of 32 TiB\n";
    } catch (const ninferno::PinnedHostError& error) {
        failures += expect_size(error.bytes(), std::size_t{1} << 45, "the bytes of a refused pin");
    }
    // Pinned a piece at a time first (a host whose pages a pin has to move): one pin in the end,
    // which a copy may cross the pieces of, over the bytes that were there.
    constexpr std::size_t kPieces = (std::size_t{130} << 20) + 17;
    if (std::unique_ptr<ninferno::HostPages> pages = ninferno::HostPages::make(kPieces)) {
        auto* const bytes = static_cast<unsigned char*>(pages->wait());
        for (std::size_t i = 0; i < kPieces; i += 4093) {
            bytes[i] = static_cast<unsigned char>(i);
        }
        pages->expect_moving();
        const ninferno::PinnedHostBuffer whole(kPieces, std::move(pages));
        failures += expect_ptr(whole.data(), bytes, "a pin after its pieces");
        void* device_copy = nullptr;
        CUDA_CHECK(cudaMalloc(&device_copy, kPieces));
        std::vector<unsigned char> back(kPieces);
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(
            cudaMemcpyAsync(device_copy, whole.data(), kPieces, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(back.data(), device_copy, kPieces, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamDestroy(stream));
        CUDA_CHECK(cudaFree(device_copy));
        for (std::size_t i = 0; i < kPieces; i += 4093) {
            if (back[i] == static_cast<unsigned char>(i)) { continue; }
            ++failures;
            std::cerr << "a copy out of memory pinned in pieces first changed bytes\n";
            break;
        }
    }

    // HostTierPins (#473): each owns its buffers, so the pinned bytes follow its lifetime; two of
    // them do not touch each other; dropping one unpins exactly its own.
    {
        const std::size_t base = ninferno::pinned_host_bytes();
        ninferno::HostTierPins first;
        failures += expect_size(first.bytes(), 0, "empty pins");
        first.states.emplace(4096);
        first.kv.emplace(8192);
        failures += expect_size(first.bytes(), 4096 + 8192, "pins bytes");
        failures += expect_size(ninferno::pinned_host_bytes(), base + 4096 + 8192, "pinned bytes");
        void* const states_data = first.states->data();
        {
            ninferno::HostTierPins second;
            second.states.emplace(1024);
            failures += expect_size(ninferno::pinned_host_bytes(), base + 4096 + 8192 + 1024,
                                    "a second set pins its own");
            ninferno::HostTierPins moved = std::move(second);
            failures += expect_size(second.bytes(), 0, "a moved-from set holds nothing");
            failures += expect_size((second.states || second.kv) ? 1 : 0, 0,
                                    "a moved-from set has no engaged buffers");
            failures += expect_size(moved.bytes(), 1024, "the moved-to set holds the pins");
            failures += expect_size(ninferno::pinned_host_bytes(), base + 4096 + 8192 + 1024,
                                    "a move pins nothing new");
            failures += expect_ptr(first.states->data(), states_data, "the first set is untouched");
        }
        failures += expect_size(ninferno::pinned_host_bytes(), base + 4096 + 8192,
                                "the second set unpins only its own");
        first = ninferno::HostTierPins{};
        failures += expect_size(ninferno::pinned_host_bytes(), base, "dropping a set unpins it");
    }

    // The ticket page (#889): an owning arena has one, zeroed, outside its capacity; a view carved
    // from it shares it; a view of a foreign region has none; a move carries it.
    {
        ninferno::DeviceArena owner(4096);
        int* page = owner.ticket_page();
        if (page == nullptr) {
            ++failures;
            std::cerr << "an owning arena has no ticket page\n";
        } else {
            std::array<int, ninferno::kArenaTicketInts> host{};
            host.fill(-1);
            CUDA_CHECK(cudaMemcpy(host.data(), page, sizeof(host), cudaMemcpyDeviceToHost));
            for (int v : host) {
                if (v != 0) {
                    ++failures;
                    std::cerr << "the ticket page is not zero at construction\n";
                    break;
                }
            }
            failures += expect_size(owner.capacity(), 4096, "the page is outside the capacity");
            const ninferno::DeviceSpan carved = owner.alloc_bytes(1024);
            ninferno::DeviceArena view(carved);
            failures += expect_ptr(view.ticket_page(), page, "a carved view shares the page");
            ninferno::DeviceArena nested(view.alloc_bytes(256));
            failures += expect_ptr(nested.ticket_page(), page, "a view of a view shares it");
            ninferno::DeviceArena foreign(ninferno::DeviceSpan{owner.base(), 512});
            failures += expect_ptr(foreign.ticket_page(), nullptr, "a foreign region has none");
            ninferno::DeviceArena moved(std::move(owner));
            failures += expect_ptr(moved.ticket_page(), page, "a move carries the page");
            failures += expect_ptr(owner.ticket_page(), nullptr, "the moved-from arena has none");
        }
    }

    // The page's signals: as many bytes of 0xFF as asked for, none by default; a view and a move
    // carry them with the tickets.
    {
        ninferno::DeviceArena plain(4096);
        failures += expect_ptr(plain.page().signals, nullptr, "no signals unasked");
        ninferno::DeviceArena owner(4096, 1024);
        failures += expect_size(owner.capacity(), 4096, "the signals are outside the capacity");
        failures += expect_size(owner.page().signal_bytes, 1024, "the signals asked for");
        std::array<unsigned char, 1024> host{};
        CUDA_CHECK(
            cudaMemcpy(host.data(), owner.page().signals, sizeof(host), cudaMemcpyDeviceToHost));
        for (const unsigned char byte : host) {
            if (byte != 0xFF) {
                ++failures;
                std::cerr << "a signal is not 0xFF at construction\n";
                break;
            }
        }
        void* signals = owner.page().signals;
        ninferno::DeviceArena view(owner.alloc_bytes(1024));
        failures += expect_ptr(view.page().signals, signals, "a carved view shares the signals");
        failures += expect_size(view.page().signal_bytes, 1024, "and knows how many they are");
        ninferno::DeviceArena beside(owner.alloc_bytes(1024).beside());
        failures += expect_ptr(beside.page().signals, nullptr,
                               "an arena of another stream's grids has no signals");
        failures += expect_size(beside.page().signal_bytes, 0, "and asks for none");
        failures +=
            expect_ptr(beside.page().tickets, owner.page().tickets, "but the owner's tickets");
        ninferno::DeviceArena moved(std::move(owner));
        failures += expect_ptr(moved.page().signals, signals, "a move carries the signals");
        failures += expect_size(owner.page().signal_bytes, 0, "the moved-from arena has none");
    }

    return failures == 0 ? 0 : fail("arena test failed");
}
