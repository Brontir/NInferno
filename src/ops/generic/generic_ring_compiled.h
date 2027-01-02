#pragma once

// The codecs the int8 ring tile of the verify widths (Family::RingMma) is compiled for, as
// compiled_codecs.h lists the other families': its launch files' switches and the host's admission
// read one list. It has a header of its own because the relative ranking has no inputs of the tile:
// the tile's sources, generic_ring*, are no part of the kernels a fit's races timed
// (relative_fit_digest.cmake), and that header is.

#include "core/format_facts.h"

#include <array>

// X(CODEC, TYPE, ROW_BYTES, MINS, TABLE_BYTES, GROUP, DECODE): CODEC a WeightCodec enumerator, TYPE
// its codec in generic_ring_codecs.cuh, spelled only where a launch file expands the list
// (generic_ring_q4k.cu and the rest, a file a codec). ROW_BYTES, MINS and TABLE_BYTES are what the
// codec keeps in shared memory (RingCodec): the host counts the launch's CTAs from it. GROUP and
// DECODE are what it costs the warps (RingWork): the host weighs the tile's instructions against
// the weight's read.
#define NINFERNO_RING_CODECS(X)                                                                    \
    X(GgmlQ4K, ring::Q45K<4>, 144, 8, 0, 32, 450)                                                  \
    X(GgmlQ5K, ring::Q45K<5>, 176, 8, 0, 32, 530)                                                  \
    X(GgmlQ6K, ring::Q6K, 212, 0, 0, 16, 670)                                                      \
    X(GgmlIq4Xs, ring::Iq4Xs, 136, 0, 0, 32, 810)                                                  \
    X(GgmlIq3Xxs, ring::Iq3Xxs, 100, 0, 1152, 32, 750)                                             \
    X(GgmlIq3S, ring::Iq3S, 120, 0, 2048, 32, 820)                                                 \
    X(Q8, ring::Q8, 272, 0, 0, 32, 350)                                                            \
    X(GgmlIq4Nl, ring::Iq4Nl, 144, 0, 0, 32, 700)                                                  \
    X(GgmlQ40, ring::Q40, 144, 0, 0, 32, 420)                                                      \
    X(GgmlQ3K, ring::Q3K, 112, 0, 0, 16, 630)                                                      \
    X(GgmlQ2K, ring::Q2K, 84, 16, 0, 16, 520)                                                      \
    X(GgmlIq2Xxs, ring::Iq2Xxs, 68, 0, 1536, 32, 600)                                              \
    X(GgmlIq2Xs, ring::Iq2Xs, 80, 0, 3072, 16, 760)                                                \
    X(GgmlIq2S, ring::Iq2S, 96, 0, 8192, 16, 960)                                                  \
    X(GgmlIq1S, ring::Iq1S, 52, 0, 8192, 32, 630)                                                  \
    X(GgmlIq1M, ring::Iq1M, 56, 0, 8192, 16, 800)                                                  \
    X(Nvfp4, ring::Nvfp4, 144, 0, 0, 16, 700)                                                      \
    X(Q4, ring::Q4, 144, 0, 0, 32, 450)                                                            \
    X(U4Zp, ring::U4Zp<128>, 160, 0, 0, 32, 535)                                                   \
    X(U4ZpG32, ring::U4Zp<32>, 160, 0, 0, 32, 535)

namespace ninferno::ops::detail::generic {

struct RingCompiledCodec {
    WeightCodec codec;
    int row_bytes;
    int mins;
    int table_bytes;
    int group;
    int decode;
};

#define NINFERNO_COMPILED_RING_ROW(CODEC, TYPE, ROW_BYTES, MINS, TABLE_BYTES, GROUP, DECODE)       \
    RingCompiledCodec{WeightCodec::CODEC, ROW_BYTES, MINS, TABLE_BYTES, GROUP, DECODE},
inline constexpr std::array kCompiledRingCodecs =
    std::to_array<RingCompiledCodec>({NINFERNO_RING_CODECS(NINFERNO_COMPILED_RING_ROW)});
#undef NINFERNO_COMPILED_RING_ROW

// Whether this binary compiles the tile's kernels for the codec: whether the list has it, once.
constexpr bool ring_compiled(WeightCodec codec) noexcept {
    int entries = 0;
    for (const auto& entry : kCompiledRingCodecs) entries += entry.codec == codec;
    return entries == 1;
}

static_assert(
    [] {
        for (const auto& entry : kCompiledRingCodecs) {
            if (!ring_compiled(entry.codec)) return false;
        }
        return true;
    }(),
    "generic_ring_compiled.h: a codec listed twice");

} // namespace ninferno::ops::detail::generic
