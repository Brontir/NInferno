#include "core/board_heat.h"

#include "core/sys.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stop_token>
#include <thread>

namespace ninferno {
namespace {

// nvml.h's, of names whose layouts NVML keeps.
struct FieldValue { // nvmlFieldValue_t
    unsigned field, scope;
    long long timestamp, latency_us;
    int type, result;

    union {
        double real;
        unsigned long long whole;
    } value;
};

constexpr unsigned kSoftwareSlowdownNs = 269; // NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN
constexpr unsigned kHardwareSlowdownNs = 270; // NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN
constexpr int kUnsignedLongLong        = 3;   // NVML_VALUE_TYPE_UNSIGNED_LONG_LONG
constexpr unsigned long long kSlowed   = 0x20 | 0x40; // nvmlClocksEventReasonSwThermalSlowdown, Hw

class NvmlHeat final : public HeatSource {
public:
    explicit NvmlHeat(int device) {
        library_ = sys::load_library("libnvidia-ml.so.1", "nvml.dll");
        if (library_ == nullptr) { return; }
        const auto init = symbol<int (*)()>("nvmlInit_v2");
        const auto by_bus =
            symbol<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
        fields_  = symbol<Fields>("nvmlDeviceGetFieldValues");
        reasons_ = symbol<Reasons>("nvmlDeviceGetCurrentClocksEventReasons");
        // Its name before the drivers of the 535 branch.
        if (reasons_ == nullptr) {
            reasons_ = symbol<Reasons>("nvmlDeviceGetCurrentClocksThrottleReasons");
        }
        std::array<char, 32> bus{};
        if (init == nullptr || by_bus == nullptr || init() != 0) { return; }
        running_ = true;
        if (cudaDeviceGetPCIBusId(bus.data(), static_cast<int>(bus.size()), device) !=
                cudaSuccess ||
            by_bus(bus.data(), &board_) != 0) {
            (void)cudaGetLastError();
            board_ = nullptr;
        }
        if (board_ != nullptr && reasons_ != nullptr) {
            watcher_ = std::jthread([this](const std::stop_token& stop) { watch(stop); });
        }
    }

    ~NvmlHeat() override {
        watcher_ = {}; // stopped before NVML goes
        if (running_) {
            if (const auto shutdown = symbol<int (*)()>("nvmlShutdown")) { shutdown(); }
        }
        if (library_ != nullptr) { sys::free_library(library_); }
    }

    NvmlHeat(const NvmlHeat&)            = delete;
    NvmlHeat& operator=(const NvmlHeat&) = delete;

    [[nodiscard]] bool slowed() const override {
        unsigned long long mask = 0;
        return board_ != nullptr && reasons_ != nullptr && reasons_(board_, &mask) == 0 &&
               (mask & kSlowed) != 0;
    }

    [[nodiscard]] std::optional<double> seconds() const override {
        const auto counted = counters();
        if (!counted && !watcher_.joinable()) { return std::nullopt; }
        return counted.value_or(0) + std::chrono::duration<double>(kLook).count() * seen_.load();
    }

private:
    using Fields  = int (*)(void*, int, FieldValue*);
    using Reasons = int (*)(void*, unsigned long long*);

    static constexpr std::chrono::milliseconds kLook{100};

    // The driver's counters.
    [[nodiscard]] std::optional<double> counters() const {
        std::array<FieldValue, 2> asked{};
        asked[0].field = kSoftwareSlowdownNs;
        asked[1].field = kHardwareSlowdownNs;
        if (board_ == nullptr || fields_ == nullptr ||
            fields_(board_, static_cast<int>(asked.size()), asked.data()) != 0) {
            return std::nullopt;
        }
        double ns = 0;
        for (const FieldValue& f : asked) {
            if (f.result != 0 || f.type != kUnsignedLongLong) { return std::nullopt; }
            ns += static_cast<double>(f.value.whole);
        }
        return ns * 1e-9;
    }

    // And the reasons, looked at ten times a second: a Quadro GV100's counters stand still while
    // the reasons say that heat holds its clocks (1,447 MHz down to 1,267 at 82 C).
    void watch(const std::stop_token& stop) {
        std::mutex mutex;
        std::condition_variable_any wake;
        std::unique_lock lock(mutex);
        while (!stop.stop_requested()) {
            if (slowed()) { ++seen_; }
            wake.wait_for(lock, stop, kLook, [] { return false; });
        }
    }

    template <class F>
    F symbol(const char* name) const {
        return reinterpret_cast<F>(sys::symbol(library_, name));
    }

    void* library_   = nullptr;
    void* board_     = nullptr;
    Fields fields_   = nullptr;
    Reasons reasons_ = nullptr;
    bool running_    = false;  // nvmlInit's count is this one's to give back
    std::atomic<int> seen_{0}; // the looks that found it slowed
    std::jthread watcher_;
};

} // namespace

std::unique_ptr<HeatSource> board_heat(int device) { return std::make_unique<NvmlHeat>(device); }

} // namespace ninferno
