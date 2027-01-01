#include "core/device.h"
#include "core/host_cpu_wait.h"
#include "core/kernel_recording.h"
#include "core/cuda_error.h"
#include "ninferno/option_enums.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#if defined(__linux__)
#    include <fcntl.h>
#    include <unistd.h>
#endif

namespace ninferno {
namespace {

struct SyncSchedule {
    CudaSyncSchedule schedule;
    std::string_view name;
    unsigned int flags;
};

constexpr SyncSchedule kSyncSchedules[] = {
    {CudaSyncSchedule::Spin, "spin", cudaDeviceScheduleSpin},
    {CudaSyncSchedule::Blocking, "blocking", cudaDeviceScheduleBlockingSync},
    {CudaSyncSchedule::Yield, "yield", cudaDeviceScheduleYield},
    {CudaSyncSchedule::Auto, "auto", cudaDeviceScheduleAuto},
};

unsigned int sync_schedule_flags(CudaSyncSchedule schedule) {
    for (const auto& entry : kSyncSchedules) {
        if (entry.schedule == schedule) { return entry.flags; }
    }
    throw std::invalid_argument("unknown CUDA synchronization schedule");
}

void destroy_stream(cudaStream_t& stream) noexcept {
    if (stream != nullptr) {
        log_cuda_error("cudaStreamDestroy", cudaStreamDestroy(stream));
        stream = nullptr;
    }
}

void destroy_event(cudaEvent_t& event) noexcept {
    if (event != nullptr) {
        log_cuda_error("cudaEventDestroy", cudaEventDestroy(event));
        event = nullptr;
    }
}

} // namespace

void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err == cudaSuccess) { return; }
    std::fprintf(stderr, "%s:%d: CUDA_CHECK(%s) failed: %s: %s\n", file, line, expr,
                 cudaGetErrorName(err), cudaGetErrorString(err));
    throw CudaError(err, cuda_error_message("CUDA call failed", err));
}

void rethrow_with_context(const std::string& context) {
    try {
        throw;
    } catch (const CudaError& error) {
        throw CudaError(error.code(), context + ": " + error.what());
    } catch (const std::exception& error) {
        throw std::runtime_error(context + ": " + error.what());
    }
}

// DeviceContext::synchronize()'s other wait: the rule, the file it reads and the event a sleeping
// thread waits on.
class HostSleep {
public:
    explicit HostSleep(const DeviceContext& context) {
        context.bind_to_current_thread();
        CUDA_CHECK(
            cudaEventCreateWithFlags(&event_, cudaEventBlockingSync | cudaEventDisableTiming));
    }

    ~HostSleep() {
        close_file();
        destroy_event(event_);
    }

    HostSleep(const HostSleep&)            = delete;
    HostSleep& operator=(const HostSleep&) = delete;

    // Whether the kernel keeps the time a thread waited for a core.
    [[nodiscard]] static bool supported() {
#if defined(__linux__)
        const int file        = ::open(kFile, O_RDONLY | O_CLOEXEC);
        const bool has_number = file >= 0 && waited_ns(file).has_value();
        if (file >= 0) { ::close(file); }
        return has_number;
#else
        return false;
#endif
    }

    // Sleeps until the work on `stream` is done where the rule says so; false: the caller waits.
    bool wait(cudaStream_t stream) {
        // One thread launches an engine's work. Another that waits at the same moment spins.
        const std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock) { return false; }
        const auto now = HostCpuWait::Clock::now();
        if (rule_.due(now)) { read(now); }
        sleeps_.store(rule_.sleeps(), std::memory_order_relaxed);
        if (!rule_.sleeps()) { return false; }
        CUDA_CHECK(cudaEventRecord(event_, stream));
        CUDA_CHECK(cudaEventSynchronize(event_));
        return true;
    }

    [[nodiscard]] bool sleeps() const noexcept { return sleeps_.load(std::memory_order_relaxed); }

private:
#if defined(__linux__)
    static constexpr const char* kFile = "/proc/thread-self/schedstat";

    // "<ns on a core> <ns ready without one> <turns>"
    [[nodiscard]] static std::optional<std::uint64_t> waited_ns(int file) {
        char text[96];
        const ssize_t size = ::pread(file, text, sizeof(text) - 1, 0);
        if (size <= 0) { return std::nullopt; }
        text[size]                = '\0';
        unsigned long long waited = 0;
        if (std::sscanf(text, "%*llu %llu", &waited) != 1) { return std::nullopt; }
        return waited;
    }

    void read(HostCpuWait::Clock::time_point now) {
        if (file_ < 0 || thread_ != std::this_thread::get_id()) {
            close_file();
            thread_ = std::this_thread::get_id();
            file_   = ::open(kFile, O_RDONLY | O_CLOEXEC);
            rule_.another_thread();
        }
        if (const auto waited = file_ >= 0 ? waited_ns(file_) : std::nullopt) {
            rule_.read(*waited, now);
        }
    }

    void close_file() noexcept {
        if (file_ >= 0) { ::close(file_); }
        file_ = -1;
    }
#else
    void read(HostCpuWait::Clock::time_point) {}

    void close_file() noexcept {}
#endif

    std::mutex mutex_;
    HostCpuWait rule_;
    std::atomic<bool> sleeps_{false};
    cudaEvent_t event_ = nullptr;
    std::thread::id thread_;
    int file_ = -1;
};

DeviceContext::DeviceContext(int device_id) : DeviceContext(device_id, CudaSyncSchedule::Spin) {}

DeviceContext::DeviceContext(int device_id, CudaSyncSchedule sync) : device(device_id) {
    const unsigned int sync_flags = sync_schedule_flags(sync);
    int count       = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaGetDeviceCount failed", err));
    }
    if (count <= 0) { throw std::runtime_error("no CUDA devices available"); }
    if (device_id < 0 || device_id >= count) { throw std::runtime_error("invalid CUDA device id"); }

    bind_to_current_thread();

    err = cudaSetDeviceFlags(sync_flags);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaSetDeviceFlags failed", err));
    }

    err = cudaGetDeviceProperties(&props, device_id);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaGetDeviceProperties failed", err));
    }
    // Query the device facts now, outside any stream capture, so Ops only ever read the cache, and
    // refuse a device this build carries no kernel image for before any kernel is launched.
    require_device_support(::ninferno::device_class(device_id), {}, "NInferno");

    cudaStream_t compute = nullptr;
    cudaStream_t load    = nullptr;
    err                  = cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        throw std::runtime_error(
            cuda_error_message("cudaStreamCreateWithFlags(stream) failed", err));
    }

    err = cudaStreamCreateWithFlags(&load, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        destroy_stream(compute);
        throw std::runtime_error(
            cuda_error_message("cudaStreamCreateWithFlags(transfer_stream) failed", err));
    }

    stream          = compute;
    transfer_stream = load;
}

DeviceContext::~DeviceContext() {
    if (stream != nullptr || transfer_stream != nullptr) { bind_to_current_thread_noexcept(); }
    host_sleep_.reset();
    destroy_stream(transfer_stream);
    destroy_stream(stream);
}

DeviceContext::DeviceContext(DeviceContext&& other) noexcept
    : device(other.device), stream(other.stream), transfer_stream(other.transfer_stream),
      props(other.props), host_sleep_(std::move(other.host_sleep_)) {
    other.stream          = nullptr;
    other.transfer_stream = nullptr;
}

DeviceContext& DeviceContext::operator=(DeviceContext&& other) noexcept {
    if (this == &other) { return *this; }

    if (stream != nullptr || transfer_stream != nullptr) { bind_to_current_thread_noexcept(); }
    destroy_stream(transfer_stream);
    destroy_stream(stream);
    host_sleep_ = std::move(other.host_sleep_);

    device          = other.device;
    props           = other.props;
    stream          = other.stream;
    transfer_stream = other.transfer_stream;

    other.stream          = nullptr;
    other.transfer_stream = nullptr;
    return *this;
}

void DeviceContext::bind_to_current_thread() const {
    const cudaError_t err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        throw CudaError(err, cuda_error_message("cudaSetDevice failed", err));
    }
}

void DeviceContext::bind_to_current_thread_noexcept() const noexcept {
    log_cuda_error("cudaSetDevice", cudaSetDevice(device));
}

int DeviceContext::compute_capability() const noexcept { return props.major * 10 + props.minor; }

int DeviceContext::multiprocessor_count() const noexcept { return props.multiProcessorCount; }

const DeviceClass& DeviceContext::device_class() const { return ::ninferno::device_class(device); }

DeviceExecutionView DeviceContext::execution_view() const noexcept {
    return {.stream = stream, .multiprocessor_count = multiprocessor_count()};
}

std::size_t DeviceContext::total_vram() const noexcept { return props.totalGlobalMem; }

const char* DeviceContext::sync_mode() const {
    bind_to_current_thread();
    unsigned int flags    = 0;
    const cudaError_t err = cudaGetDeviceFlags(&flags);
    if (err != cudaSuccess) {
        throw std::runtime_error(cuda_error_message("cudaGetDeviceFlags failed", err));
    }
    for (const auto& schedule : kSyncSchedules) {
        if ((flags & cudaDeviceScheduleMask) == schedule.flags) { return schedule.name.data(); }
    }
    throw std::runtime_error("unknown CUDA synchronization schedule");
}

void DeviceContext::synchronize() const {
    if (KernelRecording::on(stream)) { return; } // nothing runs on it
    if (host_sleep_) { (void)host_sleep_->wait(stream); }
    CUDA_CHECK(cudaStreamSynchronize(stream)); // returns at once after a sleep
}

void DeviceContext::sleep_while_cores_are_busy() {
    if (!host_sleep_ && HostSleep::supported()) {
        host_sleep_ = std::make_unique<HostSleep>(*this);
    }
}

bool DeviceContext::sleeps() const noexcept { return host_sleep_ && host_sleep_->sleeps(); }

CudaEventTimer::CudaEventTimer(const DeviceContext& ctx) : CudaEventTimer(ctx, ctx.stream) {}

CudaEventTimer::CudaEventTimer(const DeviceContext& ctx, cudaStream_t stream, bool blocking_stop)
    : stream_(stream) {
    if (stream == nullptr) { throw std::invalid_argument("CUDA timer stream is null"); }
    ctx.bind_to_current_thread();

    cudaEvent_t start = nullptr;
    cudaEvent_t stop  = nullptr;
    cudaError_t err   = cudaEventCreate(&start);
    if (err != cudaSuccess) {
        throw CudaError(err, cuda_error_message("cudaEventCreate(start) failed", err));
    }

    err = cudaEventCreateWithFlags(&stop, blocking_stop ? cudaEventBlockingSync : cudaEventDefault);
    if (err != cudaSuccess) {
        destroy_event(start);
        throw CudaError(err, cuda_error_message("cudaEventCreate(stop) failed", err));
    }

    start_ = start;
    stop_  = stop;
}

CudaEventTimer::~CudaEventTimer() {
    destroy_event(stop_);
    destroy_event(start_);
}

CudaEventTimer::CudaEventTimer(CudaEventTimer&& other) noexcept
    : stream_(other.stream_), start_(other.start_), stop_(other.stop_) {
    other.stream_ = nullptr;
    other.start_  = nullptr;
    other.stop_   = nullptr;
}

CudaEventTimer& CudaEventTimer::operator=(CudaEventTimer&& other) noexcept {
    if (this == &other) { return *this; }

    destroy_event(stop_);
    destroy_event(start_);

    stream_ = other.stream_;
    start_  = other.start_;
    stop_   = other.stop_;

    other.stream_ = nullptr;
    other.start_  = nullptr;
    other.stop_   = nullptr;
    return *this;
}

void CudaEventTimer::start() { CUDA_CHECK(cudaEventRecord(start_, stream_)); }

void CudaEventTimer::record_stop() { CUDA_CHECK(cudaEventRecord(stop_, stream_)); }

void CudaEventTimer::wait_stop() const { CUDA_CHECK(cudaEventSynchronize(stop_)); }

float CudaEventTimer::elapsed_ms() const {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
}

float CudaEventTimer::stop_ms() {
    record_stop();
    CUDA_CHECK(cudaEventSynchronize(stop_));
    return elapsed_ms();
}

CudaCompletionEvent::CudaCompletionEvent(const DeviceContext& ctx) : device_(ctx.device) {
    ctx.bind_to_current_thread();
    const cudaError_t err = cudaEventCreateWithFlags(&event_, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        throw CudaError(err, cuda_error_message("cudaEventCreateWithFlags failed", err));
    }
}

CudaCompletionEvent::~CudaCompletionEvent() { destroy_event(event_); }

CudaCompletionEvent::CudaCompletionEvent(CudaCompletionEvent&& other) noexcept
    : device_(other.device_), event_(std::exchange(other.event_, nullptr)) {}

CudaCompletionEvent& CudaCompletionEvent::operator=(CudaCompletionEvent&& other) noexcept {
    if (this == &other) { return *this; }
    destroy_event(event_);
    device_ = other.device_;
    event_  = std::exchange(other.event_, nullptr);
    return *this;
}

void CudaCompletionEvent::record(cudaStream_t stream) {
    if (event_ == nullptr || stream == nullptr) {
        throw std::logic_error("CUDA completion event is not recordable");
    }
    CUDA_CHECK(cudaEventRecord(event_, stream));
}

void CudaCompletionEvent::wait(cudaStream_t stream) const {
    if (event_ == nullptr || stream == nullptr) {
        throw std::logic_error("CUDA completion event is not waitable");
    }
    CUDA_CHECK(cudaStreamWaitEvent(stream, event_, 0));
}

bool CudaCompletionEvent::ready() const {
    if (event_ == nullptr) { throw std::logic_error("CUDA completion event is empty"); }
    const cudaError_t status = cudaEventQuery(event_);
    if (status == cudaSuccess) { return true; }
    if (status == cudaErrorNotReady) { return false; }
    CUDA_CHECK(status);
    return false;
}

void CudaCompletionEvent::synchronize() const {
    if (event_ == nullptr) { throw std::logic_error("CUDA completion event is empty"); }
    CUDA_CHECK(cudaEventSynchronize(event_));
}

CudaStream::CudaStream(const DeviceContext& ctx) {
    ctx.bind_to_current_thread();
    const cudaError_t err = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        throw CudaError(err, cuda_error_message("cudaStreamCreateWithFlags failed", err));
    }
}

CudaStream::~CudaStream() { destroy_stream(stream_); }

CudaStream::CudaStream(CudaStream&& other) noexcept
    : stream_(std::exchange(other.stream_, nullptr)) {}

CudaStream& CudaStream::operator=(CudaStream&& other) noexcept {
    if (this == &other) { return *this; }
    destroy_stream(stream_);
    stream_ = std::exchange(other.stream_, nullptr);
    return *this;
}

} // namespace ninferno
