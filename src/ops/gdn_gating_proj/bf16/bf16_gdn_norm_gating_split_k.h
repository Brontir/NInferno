#pragma once

// The GDN norm + control kernel whose grid splits K (bf16_gdn_norm_gating_split_k.cuh): its
// geometry, one copy for the kernel, its launch and its workspace, and the calls it takes from the
// SIMT form (bf16_gdn_norm_gating_simt.cuh). Plain C++.

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#    define NINFERNO_GDN_SPLIT_HD __host__ __device__
#else
#    define NINFERNO_GDN_SPLIT_HD
#endif

namespace ninferno::ops::detail::gdn_split {

inline constexpr int kColumns = 64, kWarps = 8, kThreads = kWarps * 32;
// The widest call, and the largest geometry: the 27B's 48 heads of 5120.
inline constexpr int kMostTokens = 32, kMostRows = 96, kMostD = 5120;
// The tokens a CTA norms, and the lines (32 output rows of a token) a CTA adds up.
inline constexpr int kNormTokens = 2, kLines = 2;

[[nodiscard]] NINFERNO_GDN_SPLIT_HD constexpr int lines_of(int heads) {
    return (2 * heads + 31) / 32;
}

// The CTAs of a call in the order of their index: a split of K each, then the tokens' norms, then
// the sums of the splits' partial dots.
struct Grid {
    int splits = 0, norms = 0, folds = 0;

    // The CTAs that wait for nobody. Those after them wait for all of these.
    [[nodiscard]] NINFERNO_GDN_SPLIT_HD constexpr int parts() const { return splits + norms; }

    [[nodiscard]] NINFERNO_GDN_SPLIT_HD constexpr int ctas() const { return parts() + folds; }
};

[[nodiscard]] constexpr Grid grid_of(int d, int heads, int tokens) {
    return {d / kColumns, (tokens + kNormTokens - 1) / kNormTokens,
            (lines_of(heads) * tokens + kLines - 1) / kLines};
}

// Whether the kernel takes the call: whole MMA tiles of rows.
[[nodiscard]] constexpr bool takes(int d, int heads, int tokens) {
    return d % kColumns == 0 && d <= kMostD && heads % 8 == 0 && 2 * heads <= kMostRows &&
           tokens >= 1 && tokens <= kMostTokens;
}

// The CTA's shared memory: the weight rows and the tokens in FP16, or a sum a thread.
[[nodiscard]] constexpr int shared_bytes(int heads, int tokens) {
    const int operands = (2 * heads + (tokens + 7) / 8 * 8) * kColumns * 2;
    return operands > kThreads * 4 ? operands : kThreads * 4;
}

// The partial dots of every split and the tokens' RMS scales.
[[nodiscard]] constexpr std::size_t partial_bytes(int d, int heads, int tokens) {
    return static_cast<std::size_t>(tokens) *
           (static_cast<std::size_t>(d / kColumns) * lines_of(heads) * 32 + 1) * sizeof(float);
}

} // namespace ninferno::ops::detail::gdn_split

namespace ninferno::ops::detail {

// The CTAs of the SIMT form, one or two tokens each (`tile`), that an SM of compute capability `cc`
// holds at once. The kernel's launch bounds cap its registers to make it so: 64 a thread, on
// Blackwell 40 at one token a CTA, where ptxas needs no more. gdn_control_splits reads this and
// never the compiled kernel, so a call has one form, and a token one set of bytes, under every
// nvcc.
[[nodiscard]] NINFERNO_GDN_SPLIT_HD constexpr int gdn_simt_ctas_an_sm(int cc, int threads,
                                                                      int tile) {
    return (cc >= 120 && tile == 1 ? 1536 : 1024) / threads;
}

// The threads of a CTA of the SIMT form: a 16-byte load of each weight row a thread covers the row.
// Its launch has the same rule, gdn_norm_gating_simt_threads of ops/generic/segmented_gating.cu.
// That file is an input of the dense selector's kernel identity (relative_fit_inputs.txt), so it
// keeps its copy; ninferno_gdn_gating_proj_test holds the two together.
[[nodiscard]] constexpr int gdn_simt_threads(int d) {
    return d <= 128 * 8 ? 128 : d <= 256 * 8 ? 256 : 512;
}

// Whether the call runs split in K on a board of `sms` SMs, not in the SIMT form of `simt_threads`
// threads a CTA.
//
// A SIMT CTA takes one head and reads all of its token's x: a chain of round trips to memory. While
// the grid of one token a CTA is resident at once the call is one such chain, and nothing is
// faster; every CTA past that waits for a chain to end, and the split, whose time hardly follows
// the width, takes the call. Without tensor cores (`tensor_mma`) the split's MMA is FP32 FMAs, and
// it waits until two tokens a CTA would not fit the board either.
[[nodiscard]] constexpr bool gdn_control_splits(int d, int heads, int tokens, int simt_threads,
                                                int sms, int cc, bool tensor_mma) {
    const auto resident = [&](int tile) {
        return static_cast<std::int64_t>(heads) * ((tokens + tile - 1) / tile) <=
               static_cast<std::int64_t>(sms) * gdn_simt_ctas_an_sm(cc, simt_threads, tile);
    };
    return gdn_split::takes(d, heads, tokens) && !resident(1) && (tensor_mma || !resident(2));
}

} // namespace ninferno::ops::detail

#undef NINFERNO_GDN_SPLIT_HD
