#include "ops/linear/bf16/bf16_instances.cuh"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_launch.cuh"
#include "core/device_class.h"

namespace ninferno::ops::detail {
namespace {
using Wide     = Bf16ScheduleInstance<Bf16A16MmaR32T32K256S3, 5120>;
using Pair     = Bf16ScheduleInstance<Bf16CompactMma<128, 3, 2>, 5120>;
using FullPair = Bf16ScheduleInstance<Bf16A16MmaR32T32K128S3, 5120>;
using Triple   = Bf16ScheduleInstance<Bf16CompactMma<64, 4, 3>, 5120>;

template <class Schedule>
constexpr int shared_slots =
    kSharedBytesPerSm /
    (bf16_mma_shared_bytes<Schedule, LinearIdentityEpilogue> + kSharedBytesReservedPerBlock);

void launch_selector_mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    // At one block per SM the wide tile leaves a second or third wave waiting.
    // Use the deepest compact pipeline that can fit this grid in one wave.
    if constexpr (shared_slots<Wide> == 1 && shared_slots<Pair> >= 2 && shared_slots<Triple> >= 3) {
        const auto tokens = x.ne[1];
        if (tokens > 160 && tokens <= 640) {
            const auto& device = device_class();
            const int sms      = device.sms;
            const int blocks =
                (w.n / Wide::kBlockRows) * div_up(static_cast<int>(tokens), Wide::kBlockTokens);
            if (device.features.mma_bf16_native && sms > 0 && blocks > sms) {
                // Keep all three K128 groups in flight once most SMs have a second CTA.
                if (2 * blocks <= 3 * sms) return launch_bf16_mma<Pair>(x, w, out, stream);
                if (blocks <= 2 * sms) return launch_bf16_mma<FullPair>(x, w, out, stream);
                if (blocks <= 3 * sms) return launch_bf16_mma<Triple>(x, w, out, stream);
            }
        }
    }
    launch_bf16_mma<Wide>(x, w, out, stream);
}

// Each CTA reuses its token panel across twice as many rows as FullPair
// with the same 48 KiB footprint. The two token fragments share a load.
struct TallPanel : Bf16A16MmaSchedule<64, 32, 64, 16, 16, 4, 1, Cache::cg, Cache::cg,
                                      Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast> {
    using PairedTokens = void;
};

using Tall = Bf16ScheduleInstance<TallPanel, 5120>;

template <Bf16Launch Original>
void launch_tall_panel(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if constexpr (shared_slots<Tall> >= 2) {
        const auto tokens = x.ne[1];
        if (tokens > 640 && tokens <= 1280) {
            const auto& d = device_class();
            const int blocks =
                (w.n / Tall::kBlockRows) * div_up(static_cast<int>(tokens), Tall::kBlockTokens);
            // Keep the original route on underfilled grids and native TMA devices.
            if (d.features.mma_bf16_native && !d.features.tma && d.sms > 0 && blocks > d.sms)
                return launch_bf16_mma<Tall>(x, w, out, stream);
        }
    }
    Original(x, w, out, stream);
}
} // namespace
Bf16Launch select_bf16_n256_k5120(std::int32_t tokens) {
    if (tokens <= 76)
        return launch_bf16_sliced_k_mma<
            Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 16>, 5120>>;
    if (tokens <= 160)
        return launch_bf16_sliced_k_mma<
            Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 8>, 5120>>;
    // TMA can stage twice as many token columns while keeping 32-row
    // tiles. Keep the 64-column grid above half a wave and within one
    // CTA per SM. A second wave or an underfilled GPU favors the originals.
    using Panel = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<32, 64, 64, 16, 16, 4>, 5120>;
    if (build_features().tma) {
        const auto& d    = device_class();
        const int blocks = (256 / Panel::kBlockRows) * div_up(tokens, Panel::kBlockTokens);
        if (d.features.tma && blocks > d.sms / 2 && blocks <= d.sms)
            return launch_bf16_tma_mma<Panel>;
    }
    if (tokens <= 640) return launch_selector_mma;
    if (tokens <= 1024) return launch_tall_panel<launch_bf16_mma<FullPair>>;
    if (tokens <= 1280)
        return launch_tall_panel<
            launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T32K64S3, 5120>>>;
    return launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T64K128S2, 5120>>;
}
} // namespace ninferno::ops::detail
