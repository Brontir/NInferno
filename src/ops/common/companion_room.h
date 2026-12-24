#pragma once

// The registers a decode graph's kernels leave the kernel beside the graph, the weight walk's
// companion (as the ring does: generic::kRingCompanionRegisters).
//
// The companion holds a warp of 96 registers a thread in each of the four register files of an SM,
// on 9/16 of the SMs, as long as the graph runs. A kernel whose CTAs fill an SM to the last
// register finds no room there for the last of them: that one waits until another has ended, and a
// call sized for one wave of CTAs runs in two. Qwen3.8-27B at 29 thousand tokens on an RTX 5090,
// 340 CTAs of int8 attention, two an SM of 32256 registers each: 91 us a call for 50.

namespace ninferno::ops {

inline constexpr int kRegistersPerSm = 64 * 1024;
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 89
inline constexpr int kCompanionRegisters = 4 * 32 * 96;
#else
inline constexpr int kCompanionRegisters = 0; // no board before sm_89 runs a companion
#endif

// The threads to give __launch_bounds__ for a kernel whose one CTA an SM has `threads`: as many
// more, in whole warps, as the companion takes of the registers. The compiler gives a thread what
// so many warps, spread over the four register files, leave it: 96 registers for sixteen warps (128
// without a companion), 128 for twelve (168), 168 for eight.
[[nodiscard]] constexpr int launch_threads_beside_companion(int threads) noexcept {
    constexpr int kLeft = kRegistersPerSm - kCompanionRegisters;
    return (threads / 32 * kRegistersPerSm + kLeft - 1) / kLeft * 32;
}

static_assert(kCompanionRegisters == 0 || launch_threads_beside_companion(384) == 480);

} // namespace ninferno::ops
