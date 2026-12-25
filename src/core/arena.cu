#include "core/arena.h"
#include "core/cuda_error.h"
#include "core/host_memory.h"
#include "core/host_pages.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

namespace ninferno {
namespace {

bool is_power_of_two(std::size_t value) { return value != 0 && (value & (value - 1)) == 0; }

std::uintptr_t checked_add_uintptr(std::uintptr_t a, std::size_t b) {
    if (b > std::numeric_limits<std::uintptr_t>::max() - a) {
        throw std::overflow_error("arena address arithmetic overflow");
    }
    return a + b;
}

std::uintptr_t align_up_addr(std::uintptr_t addr, std::size_t align) {
    const std::size_t mask         = align - 1;
    const std::uintptr_t with_mask = checked_add_uintptr(addr, mask);
    return with_mask & ~static_cast<std::uintptr_t>(mask);
}

void free_device(void*& ptr) noexcept {
    if (ptr != nullptr) {
        log_cuda_error("cudaFree", cudaFree(ptr));
        ptr = nullptr;
    }
}

void free_pinned(void*& ptr) noexcept {
    if (ptr != nullptr) {
        log_cuda_error("cudaFreeHost", cudaFreeHost(ptr));
        ptr = nullptr;
    }
}

} // namespace

DeviceBuffer::DeviceBuffer(std::size_t size_bytes) : bytes(size_bytes) {
    if (bytes == 0) { return; }

    void* ptr             = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMalloc failed", err));
    }
    p = ptr;
}

DeviceBuffer::~DeviceBuffer() { free_device(p); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept : p(other.p), bytes(other.bytes) {
    other.p     = nullptr;
    other.bytes = 0;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this == &other) { return *this; }

    free_device(p);
    p     = other.p;
    bytes = other.bytes;

    other.p     = nullptr;
    other.bytes = 0;
    return *this;
}

void DeviceBuffer::fill(int byte_value) {
    if (bytes == 0) { return; }
    const cudaError_t err = cudaMemset(p, byte_value, bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMemset failed", err));
    }
    // cudaMemset of device memory may return before the fill runs, and the legacy default
    // stream does not order against the non-blocking streams every consumer uses: a kernel
    // queued next could write the buffer and then have the fill land on top of it. Settle the
    // default stream, as copy_from_host does.
    const cudaError_t settled = cudaStreamSynchronize(nullptr);
    if (settled != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMemset settle failed", settled));
    }
}

void DeviceBuffer::copy_from_host(const void* source, std::size_t count, std::size_t byte_offset) {
    require_range(byte_offset, count, "host-to-device copy");
    if (count == 0) { return; }
    void* destination     = static_cast<std::uint8_t*>(p) + byte_offset;
    const cudaError_t err = cudaMemcpy(destination, source, count, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMemcpy host-to-device failed", err));
    }
    // Pageable H2D copies may return before the device transfer completes. Settle the
    // default stream before callers submit consumers on non-blocking streams.
    const cudaError_t settled = cudaStreamSynchronize(nullptr);
    if (settled != cudaSuccess) {
        throw std::runtime_error(
            cuda_error_message("host-to-device copy synchronization failed", settled));
    }
}

void DeviceBuffer::copy_to_host(void* destination, std::size_t count,
                                std::size_t byte_offset) const {
    require_range(byte_offset, count, "device-to-host copy");
    if (count == 0) { return; }
    const void* source    = static_cast<const std::uint8_t*>(p) + byte_offset;
    const cudaError_t err = cudaMemcpy(destination, source, count, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMemcpy device-to-host failed", err));
    }
}

void DeviceBuffer::require_range(std::size_t byte_offset, std::size_t count,
                                 const char* operation) const {
    if (byte_offset > bytes || count > bytes - byte_offset) {
        throw std::out_of_range(std::string(operation) + " exceeds device buffer");
    }
}

DeviceArena::Scope::Scope(DeviceArena& arena) noexcept
    : arena_(&arena), saved_offset_(arena.off_), saved_generation_(arena.generation_) {}

DeviceArena::Scope::~Scope() noexcept {
    if (arena_ != nullptr && arena_->generation_ == saved_generation_ &&
        saved_offset_ <= arena_->off_) {
        arena_->off_ = saved_offset_;
    }
}

DeviceArena::Scope::Scope(Scope&& other) noexcept
    : arena_(other.arena_), saved_offset_(other.saved_offset_),
      saved_generation_(other.saved_generation_) {
    other.arena_ = nullptr;
}

DeviceArena::DeviceArena(std::size_t capacity_bytes, std::size_t signal_bytes) {
    if (capacity_bytes == 0) {
        throw std::invalid_argument("DeviceArena capacity must be nonzero");
    }

    void* ptr             = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, capacity_bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaMalloc failed", err));
    }

    base_ = ptr;
    cap_  = capacity_bytes;
    off_  = 0;

    constexpr std::size_t kTicketBytes = kArenaTicketInts * sizeof(int);
    static_assert(kTicketBytes % 128 == 0, "the signals start on a cache line");
    void* page                 = nullptr;
    const cudaError_t page_err = cudaMalloc(&page, kTicketBytes + signal_bytes);
    if (page_err != cudaSuccess) {
        free_device(base_);
        base_ = nullptr;
        throw std::runtime_error(
            cuda_error_message("cudaMalloc of the arena's page failed", page_err));
    }
    // The memsets run on the legacy stream and may return before they land; the compute streams are
    // non-blocking, so settle them here (as DeviceBuffer::fill does): the first router or D1 grid
    // must count from zero, and nothing re-zeroes a ticket afterwards.
    void* signals        = static_cast<unsigned char*>(page) + kTicketBytes;
    cudaError_t zero_err = cudaMemset(page, 0, kTicketBytes);
    if (zero_err == cudaSuccess && signal_bytes > 0) {
        zero_err = cudaMemset(signals, 0xFF, signal_bytes);
    }
    if (zero_err == cudaSuccess) zero_err = cudaStreamSynchronize(nullptr);
    if (zero_err != cudaSuccess) {
        free_device(page);
        free_device(base_);
        base_ = nullptr;
        throw std::runtime_error(cuda_error_message("setting the arena's page failed", zero_err));
    }
    page_.tickets = static_cast<int*>(page);
    if (signal_bytes > 0) {
        page_.signals      = signals;
        page_.signal_bytes = signal_bytes;
    }
    owns_page_ = true;
}

DeviceArena::DeviceArena(DeviceSpan storage)
    : base_(storage.data), cap_(storage.bytes), owns_(false), page_(storage.page),
      owns_page_(false) {
    if (base_ == nullptr || cap_ == 0) {
        throw std::invalid_argument("borrowed DeviceArena storage must be non-empty");
    }
}

DeviceArena::~DeviceArena() {
    if (owns_) { free_device(base_); }
    if (owns_page_) {
        void* page = page_.tickets;
        free_device(page);
    }
}

DeviceArena::DeviceArena(DeviceArena&& other) noexcept
    : base_(other.base_), cap_(other.cap_), off_(other.off_), peak_(other.peak_),
      generation_(other.generation_), owns_(other.owns_), page_(std::exchange(other.page_, {})),
      owns_page_(std::exchange(other.owns_page_, false)) {
    other.base_         = nullptr;
    other.cap_          = 0;
    other.off_          = 0;
    other.peak_         = 0;
    other.owns_         = true;
}

DeviceArena& DeviceArena::operator=(DeviceArena&& other) noexcept {
    if (this == &other) { return *this; }

    if (owns_) { free_device(base_); }
    if (owns_page_) {
        void* page = page_.tickets;
        free_device(page);
    }
    base_         = other.base_;
    cap_          = other.cap_;
    off_          = other.off_;
    peak_         = other.peak_;
    generation_   = other.generation_;
    owns_         = other.owns_;
    page_         = std::exchange(other.page_, {});
    owns_page_    = std::exchange(other.owns_page_, false);

    other.base_         = nullptr;
    other.cap_          = 0;
    other.off_          = 0;
    other.peak_         = 0;
    other.owns_         = true;
    return *this;
}

DeviceSpan DeviceArena::alloc_bytes(std::size_t bytes, std::size_t align) {
    if (base_ == nullptr) { throw std::runtime_error("DeviceArena has no backing allocation"); }
    if (!is_power_of_two(align)) {
        throw std::invalid_argument("arena alignment must be a nonzero power of two");
    }
    if (bytes == 0) { throw std::invalid_argument("arena allocation must be nonzero"); }

    const std::uintptr_t base_addr           = reinterpret_cast<std::uintptr_t>(base_);
    const std::uintptr_t current_addr        = checked_add_uintptr(base_addr, off_);
    const std::uintptr_t aligned_addr        = align_up_addr(current_addr, align);
    const std::uintptr_t aligned_offset_addr = aligned_addr - base_addr;
    if (aligned_offset_addr > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("arena aligned offset overflows size_t");
    }
    const auto aligned_offset = static_cast<std::size_t>(aligned_offset_addr);
    if (bytes > std::numeric_limits<std::size_t>::max() - aligned_offset) {
        throw std::overflow_error("arena allocation end offset overflows size_t");
    }
    const std::size_t end = aligned_offset + bytes;
    if (end > cap_) { throw std::bad_alloc(); }

    auto* ptr = static_cast<unsigned char*>(base_) + aligned_offset;
    off_      = end;
    if (off_ > peak_) { peak_ = off_; }
    return DeviceSpan{ptr, bytes, page_};
}

Tensor DeviceArena::alloc(DType dtype, std::initializer_list<std::int32_t> shape,
                          std::size_t align) {
    Tensor view(nullptr, dtype, shape);
    const DeviceSpan storage = alloc_bytes(view.bytes(), align);
    return Tensor(storage.data, dtype, shape);
}

DeviceArena::Scope DeviceArena::scope() noexcept { return Scope(*this); }

void DeviceArena::reset() noexcept {
    off_ = 0;
    ++generation_;
}

void* DeviceArena::base() const noexcept { return base_; }

std::size_t DeviceArena::used() const noexcept { return off_; }

std::size_t DeviceArena::capacity() const noexcept { return cap_; }

std::size_t DeviceArena::peak_used() const noexcept { return peak_; }

void DeviceArena::reset_peak() noexcept { peak_ = off_; }

namespace {

// What this process pins in PinnedHostBuffers, and what of it lies in large pages.
std::atomic<std::size_t> g_pinned_bytes{0}, g_pinned_large_bytes{0};

std::string gib_of(std::size_t bytes) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.2f GiB",
                  static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    return text;
}

void check_pin(cudaError_t err, const char* what, std::size_t bytes) {
    if (err == cudaSuccess) { return; }
    // The runtime keeps a refused pin as its last error; a caller that retries smaller must not
    // see it at its next launch check (cudaGetLastError after a kernel).
    (void)cudaGetLastError();
    throw PinnedHostError(cuda_error_message(what, err) + " (pinning " + gib_of(bytes) +
                              "; this process pins " + gib_of(g_pinned_bytes.load()) + " already)",
                          bytes);
}

// Says so where a pin of a GiB or more takes much longer than the slowest that ended (2 GiB a
// second, the driver's own memory where the kernel had to move pages): nothing can stop the
// driver's call, and a start that says nothing looks dead.
class PinWatch {
public:
    explicit PinWatch(std::size_t bytes) {
        const std::uint64_t gib = bytes >> 30;
        if (gib == 0) { return; }
        try {
            watch_ = std::thread([this, bytes, patience = std::chrono::seconds(10 + 2 * gib)] {
                std::unique_lock lock(mutex_);
                if (over_.wait_for(lock, patience, [&] { return done_; })) { return; }
                const auto spent = static_cast<std::uint64_t>(patience.count());
                std::fprintf(stderr, "warning: %s\n", slow_pin_text(bytes, spent).c_str());
            });
        } catch (const std::system_error&) {} // no thread to spare: unwatched
    }

    ~PinWatch() {
        if (!watch_.joinable()) { return; }
        {
            const std::lock_guard lock(mutex_);
            done_ = true;
        }
        over_.notify_one();
        watch_.join();
    }

    PinWatch(const PinWatch&)            = delete;
    PinWatch& operator=(const PinWatch&) = delete;

private:
    std::mutex mutex_;
    std::condition_variable over_;
    bool done_ = false;
    std::thread watch_;
};

// cudaHostRegister of memory the driver did not make. With `move_first` a small piece at a time is
// pinned and let go before the whole.
//
// A page may lie where a pin may not hold it (host_pages_may_need_moving), and Linux then moves it
// first. It takes all such pages of a call off its lists at once. Where a new place has to be put
// together from smaller ones it waits, before it does, until no more than a sixteenth of the listed
// pages are off: with more of them in one call it waits for itself, for ever. So stood a pin of
// 40 GiB on a host of 128 with 7.1 GiB of them in such places. A piece's are far fewer, and once
// moved they stay: the same 40 GiB in 5.6 s.
cudaError_t register_host_pages(void* memory, std::size_t bytes, bool move_first) noexcept {
    // A sixteenth of the pages in use, on a host that uses one GiB.
    constexpr std::size_t kPiece = std::size_t{64} << 20;
    for (std::size_t from = 0; move_first && bytes > kPiece && from < bytes; from += kPiece) {
        void* const piece = static_cast<char*>(memory) + from;
        cudaError_t err =
            cudaHostRegister(piece, std::min(kPiece, bytes - from), cudaHostRegisterDefault);
        if (err == cudaSuccess) { err = cudaHostUnregister(piece); }
        if (err != cudaSuccess) { return err; }
    }
    return cudaHostRegister(memory, bytes, cudaHostRegisterDefault);
}

// Refuses a buffer of more than the host has left. Nobody else would: a page is made by writing to
// it, by our threads or by the driver, and past the host's memory the kernel kills processes (a
// tier of more than an RTX 4070 Ti's host had took the machine down).
void check_host_has(std::size_t bytes) {
    const auto memory = read_host_memory();
    if (memory && memory->available_bytes < bytes) {
        throw PinnedHostError("the host has " + gib_of(memory->available_bytes) +
                                  " of memory left (pinning " + gib_of(bytes) + ")",
                              bytes);
    }
}

// Pins memory that the driver did not make. Whoever holds a buffer gives the GPU and the CPU one
// address of it, which CUDA promises for the driver's own memory only: where the two differ for
// this memory, it is not pinned.
bool pin_in_place(void* memory, std::size_t bytes, bool move_first) {
    if (register_host_pages(memory, bytes, move_first) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    void* device = nullptr;
    if (cudaHostGetDevicePointer(&device, memory, 0) == cudaSuccess && device == memory) {
        return true;
    }
    (void)cudaGetLastError();
    log_cuda_error("cudaHostUnregister", cudaHostUnregister(memory));
    return false;
}

// Whether it pins memory that it did not make: asked once, of a page.
bool driver_pins_any_memory() {
    static const bool answer = [] {
        const std::unique_ptr<HostPages> page = HostPages::make(kLargePage);
        if (page == nullptr || !pin_in_place(page->wait(), page->size(), false)) { return false; }
        log_cuda_error("cudaHostUnregister", cudaHostUnregister(page->wait()));
        return true;
    }();
    return answer;
}

} // namespace

std::unique_ptr<HostPages> PinnedHostBuffer::begin(std::size_t size_bytes) {
    return size_bytes >= kLargePage && driver_pins_any_memory() ? HostPages::make(size_bytes)
                                                                : nullptr;
}

PinnedHostBuffer::PinnedHostBuffer(std::size_t size_bytes)
    : PinnedHostBuffer(size_bytes, nullptr) {}

PinnedHostBuffer::PinnedHostBuffer(std::size_t size_bytes, std::unique_ptr<HostPages> begun)
    : size_(size_bytes), pages_(std::move(begun)) {
    if (size_bytes == 0) { throw std::invalid_argument("PinnedHostBuffer size must be nonzero"); }

    if (pages_ == nullptr || pages_->size() != size_bytes) {
        pages_.reset();
        if (size_bytes >= kLargePage) { check_host_has(size_bytes); }
        pages_ = begin(size_bytes);
    }
    const PinWatch watch(size_bytes);
    if (pages_ != nullptr) {
        void* const memory    = pages_->wait();
        const bool move_first = pages_->may_need_moving() || host_pages_may_need_moving();
        if (pin_in_place(memory, size_bytes, move_first)) {
            data_ = memory;
            g_pinned_large_bytes += pages_->large_bytes();
        } else {
            pages_.reset(); // before the driver makes as many
        }
    }
    if (data_ == nullptr) {
        check_pin(cudaMallocHost(&data_, size_bytes), "cudaMallocHost failed", size_bytes);
    }
    g_pinned_bytes += size_bytes;
}

PinnedHostBuffer::~PinnedHostBuffer() { release(); }

void PinnedHostBuffer::release() noexcept {
    if (data_ == nullptr) { return; }
    g_pinned_bytes -= size_;
    if (pages_ != nullptr) {
        g_pinned_large_bytes -= pages_->large_bytes();
        log_cuda_error("cudaHostUnregister", cudaHostUnregister(data_));
        pages_.reset();
        data_ = nullptr;
    }
    free_pinned(data_);
}

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
    : data_(other.data_), size_(other.size_), pages_(std::move(other.pages_)) {
    other.data_ = nullptr;
    other.size_ = 0;
}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
    if (this == &other) { return *this; }

    release();
    data_  = other.data_;
    size_  = other.size_;
    pages_ = std::move(other.pages_);

    other.data_ = nullptr;
    other.size_ = 0;
    return *this;
}

void* PinnedHostBuffer::data() const noexcept { return data_; }

void* PinnedHostBuffer::device() const {
    void* address = nullptr;
    if (const cudaError_t err = cudaHostGetDevicePointer(&address, data_, 0); err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaHostGetDevicePointer failed", err));
    }
    return address;
}

std::size_t PinnedHostBuffer::size() const noexcept { return size_; }

std::size_t pinned_host_bytes() noexcept { return g_pinned_bytes.load(); }

std::size_t pinned_host_large_bytes() noexcept { return g_pinned_large_bytes.load(); }

} // namespace ninferno
