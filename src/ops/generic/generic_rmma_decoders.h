#pragma once

// The register-MMA decoders of the generic path as the host needs them (#620): per weight codec,
// the decoder's canonical name in the kernel-facts snapshots (kernel_facts.h decoder_name) and the
// traits that decide which kernel instances a launch may take (generic_gemm.cuh: UnpackOf,
// StageActsOf, SpreadOf, FinishOf, GroupTailOf, MinTermOf, WideOf). The launch reads the types; the
// host reads this table, so rmma_resources (generic_rmma_describe.cpp) describes a launch with no
// CUDA. The table is the types' truth as of a probe of the decoders (a program printing
// decoder_name and the traits of each launch_rmma<Decoder> of generic_gemm_<format>.cu). Two
// checks hold it to the types: each generic_gemm_<format>.cu static_asserts the traits of its
// decoder against the row here (rmma_decoder_traits_match, generic_gemm_launch.cuh), so a decoder
// that changes a trait breaks that build; and ninferno_rmma_describe_test compares the host's
// description with the launch's own for every codec, schedule and epilogue, which also holds the
// names (a name is a runtime string: decoder_name).

#include "core/device_class.h"
#include "ops/generic/generic_gemm.h"

#include <cstdint>

namespace ninferno::ops::detail::generic {

// The Turing IQ1_S latency variant keeps the selected schedule and rank sums.
// The alternative operand packet is available on a single token tile.
constexpr bool rmma_iq1_half_arch(int cc) { return cc == 75; }

constexpr bool rmma_iq1_half_shape(int wm, int wk, int mt, int nt, int cluster) {
    return wm == 1 && (wk == 4 || wk == 8) && mt == 1 && nt == 1 && cluster == 1;
}

constexpr bool rmma_iq1_half_width(int tokens) { return tokens >= 1 && tokens <= 8; }

inline bool rmma_iq1_half_described(int tokens) {
    const auto* d = substituted_device_class();
    return rmma_iq1_half_width(tokens) &&
           rmma_iq1_half_arch(d ? d->major * 10 + d->minor : NINFERNO_BUILD_ARCH);
}

// The complete tile is a different implementation of the same four-way K
// split. Its activation addresses are valid through the final whole step.
inline constexpr const char* kQ3StoreFullName = "GgmlQ3KFullDecoder";

constexpr bool rmma_q3_store_full(int cc, int rows, int k, int tokens, int wm, int wk, int mt,
                                  int nt, int cluster) {
    return cc == 75 && wm == 1 && wk == 4 && mt == 1 && nt == 1 && cluster == 1 && tokens >= 1 &&
           tokens <= 8 && rows > 0 && rows % 32 == 0 && k > 0 && k % (128 * 4) == 0;
}

inline bool rmma_q3_store_full_call(const GemmArgs& a, const RmmaScheduleInfo& s) {
    const auto* d = substituted_device_class();
    const int cc  = d ? d->major * 10 + d->minor : NINFERNO_BUILD_ARCH;
    return rmma_q3_store_full(cc, a.rows, a.k, a.tokens, s.warps_m, s.warps_k, s.m_tiles, s.n_tiles,
                              s.cluster) &&
           reinterpret_cast<std::uintptr_t>(a.codes) % 8 == 0 &&
           reinterpret_cast<std::uintptr_t>(a.x) % 8 == 0 && a.ldx % 4 == 0;
}

// The FP8 row-F32 packet variants: native BF16 MMA with software E4M3 conversion,
// and four K warps sharing one output row per lane in the finish.
constexpr bool rmma_fp8_packet_arch(int cc) { return cc >= 80 && cc < 89; }

constexpr bool rmma_fp8_packet_shape(int wm, int wk, int mt, int nt, int cluster) {
    return wm == 1 && wk == 4 && mt == 1 && nt == 4 && cluster == 1;
}

// A single CTA column whose second token pair can be live. Half-full calls lose
// that pair for every owner. Multiple columns repeat the weight walk.
constexpr bool rmma_fp8_packet_width(int tokens) { return tokens > 2 * 8 && tokens <= 4 * 8; }

// Exactly three n8 tiles, still a single CTA column in the parent and
// the implementation. All four K warps keep their original assignments.
constexpr bool rmma_fp8_three_width(int tokens) { return tokens > 2 * 8 && tokens <= 3 * 8; }

// More resident CTAs can leave a thinner last wave. Keep the four-tile
// instance if that wave remains. A grid that already fits needs no tail.
constexpr bool rmma_fp8_three_grid(int rows, int sms, int plain, int three) {
    if (rows <= 0 || sms <= 0 || plain <= 0 || three < plain) return false;
    const auto waves = [&](int resident) {
        return 1 + (rows - 1) / (std::int64_t{16} * sms * resident);
    };
    return waves(plain) == 1 || waves(three) < waves(plain);
}

[[nodiscard]] bool rmma_fp8_three_takes(const GemmArgs& args);

// NVFP4's tile of eight K warps and 32 columns: the exact profile's from nine tokens on, whose K
// warps are the same at every width (invariant_rmma). A call of up to 24 tokens runs a tile of 16
// or 24 columns in its place, which no schedule names: a token's sums depend on the K warps alone,
// so its bytes are the same (DECISIONS 524).
constexpr bool rmma_nvfp4_wide_shape(int wm, int wk, int mt, int nt, int cluster) {
    return wm == 1 && wk == 8 && mt == 1 && nt == 4 && cluster == 1;
}

// The tiles of eight columns that hold the call.
constexpr int rmma_nvfp4_tiles(int tokens) {
    return tokens > 8 && tokens <= 24 ? (tokens + 7) / 8 : 4;
}

// A substituted board reads the kernel of its release build, even on a host-only build.
inline bool rmma_fp8_packet_described(int tokens) {
    const auto* d = substituted_device_class();
    return rmma_fp8_packet_width(tokens) &&
           rmma_fp8_packet_arch(d ? d->major * 10 + d->minor : NINFERNO_BUILD_ARCH);
}

// Both 256- and 512-thread packets reserve up to 128 registers per
// thread. On a 64K-register SM one wave holds sixteen warps. At least
// two complete K steps are needed to overlap the packet loads.
// Cap this short loop at eight packets per warp. Four live BF16
// columns span 1024 bytes per logical K step. With sixteen warps
// the sum of those spans is at most 128 KiB per wave. At larger
// depths the cluster controls beat this loop on some warm calls.
// A single CTA per SM needs the sixteen-way split to fill it. Keep
// forced eight-way calls below that point on the original body.
inline constexpr const char* kQ4StoreName = "GgmlQ45KStoreDecoder<4>";
inline constexpr const char* kQ5StoreName = "GgmlQ45KStoreDecoder<5>";

constexpr bool rmma_q45_store(int cc, int sms, int rows, int k, int tokens, int wm, int wk, int mt,
                              int nt, int cluster) {
    return (cc == 86 || cc == 120) && wm == 1 && (wk == 8 || wk == 16) && mt == 1 && nt == 1 &&
           cluster == 1 && rows > 0 && rows % 16 == 0 && tokens >= 1 && tokens <= 4 &&
           k >= 256 * wk && k <= 1024 * wk && k % (128 * wk) == 0 &&
           (wk == 16 || rows / 16 > sms) && std::int64_t(rows / 16) * wk <= std::int64_t(sms) * 16;
}

inline bool rmma_q45_store_call(const GemmArgs& a, const RmmaScheduleInfo& s) {
    if (a.group_sums != nullptr || a.tokens > 4 || s.warps_k < 8) return false;
#if NINFERNO_BUILD_ARCH != 86 && NINFERNO_BUILD_ARCH != 120
    // A compatible device may be running a different image, for example
    // SM80 SASS on an SM86 board. Only a substituted board description
    // may use the foreign release's compact kernel in this build.
    if (!substituted_device_class()) return false;
#endif
    const auto& d = device_class();
    return rmma_q45_store(d.major * 10 + d.minor, d.sms, a.rows, a.k, a.tokens, s.warps_m,
                          s.warps_k, s.m_tiles, s.n_tiles, s.cluster) &&
           reinterpret_cast<std::uintptr_t>(a.codes) % 16 == 0 &&
           reinterpret_cast<std::uintptr_t>(a.x) % 16 == 0 && a.ldx % 8 == 0;
}

struct RmmaDecoder {
    const char* name; // the decoder's key in the kernel-facts snapshots
    const char* wide; // the wide-load decoder's key; "" where none (WideOf)
    bool unpack;      // UnpackOf: load_raw() and unpack(): the latency variant's form
    bool stage_acts;  // StageActsOf (kStageActs)
    bool spread;      // SpreadOf: K split over lanes or a min term
    bool finish;      // FinishOf (kFinish)
    bool group_tail;  // GroupTailOf (kGroupTail)
    bool min_term;    // MinTermOf (kMinTerm): the add-sums variant's form
};

// Whether this build's MXFP4 register-MMA decoder is the byte-permute spread one (a build with
// NINFERNO_WITHOUT_NVFP4) rather than the FP4 converter's (Mxfp4RmmaDecoder, generic_gemm.cuh):
// the mxfp4_spread argument of this build's lookups.
#ifdef NINFERNO_WITHOUT_NVFP4
inline constexpr bool kRmmaMxfp4Spread = true;
#else
inline constexpr bool kRmmaMxfp4Spread = false;
#endif

// The decoder launch_rmma_<format> instantiates for a call of K values; name == nullptr where the
// codec has no register-MMA launch. U4Zp's G32 and G64 take their quad-run decoder at K a multiple
// of 128. MXFP4's is the FP4 converter's decoder (Mxfp4Decoder) where the build has one, else the
// byte-permute spread decoder (Mxfp4SpreadDecoder, a build with NINFERNO_WITHOUT_NVFP4:
// Mxfp4RmmaDecoder, generic_gemm.cuh): the caller says which (mxfp4_spread), so that this
// function has the one body in every build.
constexpr RmmaDecoder rmma_decoder_of(WeightCodec codec, std::int32_t k,
                                      bool mxfp4_spread = false) {
    switch (codec) {
    case WeightCodec::Bf16:
        return {"Bf16Decoder", "", false, false, false, false, false, false};
    case WeightCodec::Fp8:
        return {"Fp8Decoder", "", false, false, false, false, false, false};
    case WeightCodec::Nvfp4:
        return {"Nvfp4Decoder", "", false, false, false, false, false, false};
    case WeightCodec::Q4:
        return {"GroupwiseG64Decoder<4>", "", false, false, false, false, false, false};
    case WeightCodec::Q5:
        return {"GroupwiseG64Decoder<5>", "", false, false, false, false, false, false};
    case WeightCodec::Q6:
        return {"GroupwiseG64Decoder<6>", "", false, false, false, false, false, false};
    case WeightCodec::Q3G128:
        return {"GroupwiseQ3Decoder<128>", "", false, false, false, false, false, false};
    case WeightCodec::Q3G64:
        return {"GroupwiseQ3Decoder<64>", "", false, false, false, false, false, false};
    case WeightCodec::Q8:
        return {"Q8Decoder", "", false, false, false, false, false, false};
    case WeightCodec::Fp8RowF32:
        return {"Fp8RowF32Decoder", "", false, false, false, false, false, false};
    case WeightCodec::Fp8B128:
        return {"Fp8B128Decoder", "", false, false, false, false, false, false};
    case WeightCodec::U4Zp:
        return {"U4ZpDecoder", "", false, false, false, false, false, false};
    case WeightCodec::GgmlQ4K:
        return {"GgmlQ45KQuadDecoder<4>", "", true, true, true, false, false, true};
    case WeightCodec::GgmlQ5K:
        return {"GgmlQ45KQuadDecoder<5>", "", true, true, true, false, false, true};
    case WeightCodec::GgmlQ6K:
        return {"GgmlQ6KDecoder", "GgmlQ6KWideDecoder", false, true, true, false, false, false};
    case WeightCodec::GgmlQ3K:
        return {"GgmlQ3KDecoder", "", true, true, true, false, false, false};
    case WeightCodec::GgmlQ2K:
        return {"GgmlQ2KDecoder", "", false, false, true, false, false, true};
    case WeightCodec::GgmlIq4Xs:
        return {"GgmlIq4XsDecoder", "", false, false, true, false, false, false};
    case WeightCodec::GgmlIq3Xxs:
        return {"GgmlIq3XxsDecoder", "", false, false, true, false, false, false};
    case WeightCodec::GgmlIq3S:
        return {"GgmlIq3SDecoder", "", false, false, true, false, false, false};
    case WeightCodec::GgmlQ40:
        return {"Ggml32Decoder<0>", "", false, false, true, false, true, false};
    case WeightCodec::GgmlQ41:
        return {"Ggml32Decoder<1>", "", false, false, true, false, true, true};
    case WeightCodec::GgmlQ50:
        return {"Ggml32Decoder<2>", "", false, false, true, false, true, false};
    case WeightCodec::GgmlQ51:
        return {"Ggml32Decoder<3>", "", false, false, true, false, true, true};
    case WeightCodec::GgmlIq4Nl:
        return {"Ggml32Decoder<4>", "", false, false, true, false, true, false};
    case WeightCodec::GgmlIq2Xxs:
        return {"GgmlIq2XxsDecoder", "", false, false, true, false, false, false};
    case WeightCodec::GgmlIq2Xs:
        return {"GgmlIq2XsDecoder", "", false, false, true, false, false, false};
    case WeightCodec::GgmlIq2S:
        return {"GgmlIq2SDecoder", "", false, false, true, false, false, false};
    case WeightCodec::GgmlIq1S:
        return {"GgmlIq1SDecoder", "", false, false, true, false, false, false};
    case WeightCodec::GgmlIq1M:
        return {"GgmlIq1MDecoder", "", false, false, true, false, false, false};
    case WeightCodec::GgmlTq10:
        return {"GgmlTq10Decoder", "", false, false, true, false, false, false};
    case WeightCodec::GgmlTq20:
        return {"GgmlTq20Decoder", "", false, false, true, false, false, false};
    case WeightCodec::GgmlQ10:
        return {"GgmlQ10Decoder", "", false, false, true, false, false, false};
    case WeightCodec::GgmlQ20:
        return {"GgmlQ20Decoder", "", false, false, true, false, false, false};
    case WeightCodec::Mxfp4:
        return mxfp4_spread
                   ? RmmaDecoder{"Mxfp4SpreadDecoder", "", false, false, true, false, true, false}
                   : RmmaDecoder{"Mxfp4Decoder", "", false, false, false, false, false, false};
    case WeightCodec::U4ZpG32:
        return k % 128 == 0
                   ? RmmaDecoder{"U4ZpQuadDecoder<32>", "", false, false, true, false, false, false}
                   : RmmaDecoder{
                         "U4ZpSmallDecoder<32>", "", false, false, false, false, false, false};
    case WeightCodec::U4ZpG64:
        return k % 128 == 0
                   ? RmmaDecoder{"U4ZpQuadDecoder<64>", "", false, false, true, false, false, false}
                   : RmmaDecoder{
                         "U4ZpSmallDecoder<64>", "", false, false, false, false, false, false};
    default:
        return {nullptr, "", false, false, false, false, false, false};
    }
}

} // namespace ninferno::ops::detail::generic
