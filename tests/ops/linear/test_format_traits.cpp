// The format traits table (ops/generic/format_traits.h) against the switches it replaced: for
// every QType value, the old predicate (kept below in `legacy`, logically equivalent, comments
// stripped, until a follow-up deletes it) and the new read of the table agree; where the predicate
// is public in generic_gemm.h, the engine's function agrees as well. Values the enum does not
// name read as "no capability" in both. That every named QType has exactly one row, and every row a
// named QType, is a static_assert in the header over the compiler's own names of the enumerators
// (GCC and Clang), so a new QType without a row fails the build; no list here mirrors the enum.
//
// The compiled capability (#615 F4) left the table for the launch files' lists
// (ops/generic/compiled_codecs.h): the legacy predicates of it (r8_supports, r8_verify_compiled,
// w4a8_supports, w4a8_ws_supports, tiled_supports, volta_hmma_codec) are held to the lists' arrays
// and to the engine's functions, for every QType and every WeightCodec value.
//
// The measured per-format rules (#615 F6) left the table for format_rules.h's rows: the legacy
// predicates of them (mmq_verify_format, light_ggml_step, tall_tile_format, w4a8_ws_extra's
// formats, r8_verify_supports, and the Q4_0 of r8_verify_takes_shape) are held to `holds`, so
// adding or removing a format of a rule fails here as well as in the selector goldens.
#include "ops/common/native_nvfp4.h"
#include "ops/generic/compiled_codecs.h"
#include "ops/generic/format_rules.h"
#include "ops/generic/format_traits.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_select_internal.h"

#include <cstdint>
#include <iostream>
#include <string>

namespace generic = ninferno::ops::detail::generic;
using ninferno::QType;
using ninferno::WeightCodec;
using ninferno::ops::detail::kNativeNvfp4;

namespace legacy {

bool i8_format(QType qtype) {
    return qtype == QType::Q4_G64_FP16 || qtype == QType::Q5_G64_FP16 ||
           qtype == QType::Q6_G64_FP16;
}

bool qx_format(QType qtype) {
    return qtype == QType::Q4_G64_FP16 || qtype == QType::Q5_G64_FP16 ||
           qtype == QType::Q6_G64_FP16;
}

bool mmq_verify_format(QType q) {
    switch (q) {
    case QType::GGML_IQ1_S:
    case QType::GGML_IQ1_M:
    case QType::GGML_IQ2_XXS:
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ2_S:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_IQ4_XS:
    case QType::GGML_IQ4_NL:
        return true;
    default:
        return false;
    }
}

bool light_ggml_step(QType q) {
    switch (q) {
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
    case QType::GGML_IQ4_XS:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_IQ2_S:
    case QType::GGML_Q4_0:
    case QType::GGML_Q4_1:
    case QType::GGML_Q5_0:
    case QType::GGML_Q5_1:
    case QType::GGML_IQ4_NL:
        return true;
    default:
        return false;
    }
}

bool tall_tile_format(QType q) { return q == QType::GGML_Q4_K; }

// generic_workspace.cpp's own copy of the Q4/Q5/Q6 G64 test (the I8 workspace), and rules_r8's
// IQ2 class and decode-heavy set.
bool workspace_qx(QType q) {
    return q == QType::Q4_G64_FP16 || q == QType::Q5_G64_FP16 || q == QType::Q6_G64_FP16;
}

bool sched_iq2(QType q) {
    return q == QType::GGML_IQ2_XXS || q == QType::GGML_IQ2_XS || q == QType::GGML_IQ2_S ||
           q == QType::GGML_IQ1_S || q == QType::GGML_IQ1_M;
}

bool decode_heavy(QType q) {
    return sched_iq2(q) || q == QType::GGML_IQ3_S || q == QType::GGML_IQ3_XXS ||
           q == QType::GGML_Q3_K;
}

bool w4a8_ws_extra_format(QType q) {
    return q == QType::GGML_IQ4_XS || q == QType::GGML_IQ2_XS || q == QType::GGML_IQ2_XXS ||
           q == QType::GGML_IQ3_S;
}

bool w4a8_ws_supports(QType q) {
    return q == QType::GGML_IQ3_XXS || q == QType::GGML_IQ2_S || q == QType::GGML_Q4_K ||
           q == QType::GGML_Q6_K || q == QType::GGML_Q4_0 || q == QType::GGML_IQ4_XS ||
           q == QType::GGML_IQ2_XS || q == QType::GGML_IQ2_XXS || q == QType::GGML_IQ3_S;
}

bool r8_supports(QType qtype) {
    switch (qtype) {
    case QType::GGML_Q4_0:
    case QType::GGML_Q4_1:
    case QType::GGML_Q5_0:
    case QType::GGML_Q5_1:
    case QType::MXFP4:
    case QType::GGML_IQ4_NL:
    case QType::GGML_IQ4_XS:
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
    case QType::GGML_Q6_K:
    case QType::GGML_Q3_K:
    case QType::GGML_Q2_K:
    case QType::Q8_G32_FP16:
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
    case QType::U4_G128_ZP_FP16:
    case QType::U4_G32_ZP_FP16:
    case QType::U4_G64_ZP_FP16:
    case QType::Q3_G128_FP16:
    case QType::Q3_G64_FP16:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_IQ2_XXS:
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ2_S:
    case QType::GGML_IQ1_S:
    case QType::GGML_IQ1_M:
        return true;
    case QType::NVFP4:
        return !kNativeNvfp4;
    default:
        return false;
    }
}

std::int32_t r8_k_values(QType qtype) {
    switch (qtype) {
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
        return 64;
    case QType::GGML_Q6_K:
    case QType::GGML_Q3_K:
    case QType::GGML_Q2_K:
        return 128;
    default:
        return 32;
    }
}

bool r8_verify_supports(QType qtype) {
    switch (qtype) {
    case QType::Q8_G32_FP16:
    case QType::GGML_Q4_0:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_IQ2_XXS:
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ2_S:
        return true;
    default:
        return false;
    }
}

bool r8_verify_compiled(QType qtype) {
    return r8_supports(qtype) && qtype != QType::GGML_Q3_K && qtype != QType::GGML_Q2_K;
}

bool w4a8_k_admits(QType qtype, std::int32_t k) {
    if (k <= 0) return false;
    if (k % 128 == 0) return true;
    switch (qtype) {
    case QType::GGML_Q4_0:
    case QType::GGML_Q4_1:
    case QType::GGML_Q5_0:
    case QType::GGML_Q5_1:
    case QType::GGML_IQ4_NL:
    case QType::MXFP4:
    case QType::Q8_G32_FP16:
    case QType::U4_G32_ZP_FP16:
        return k % 32 == 0;
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
    case QType::U4_G64_ZP_FP16:
        return k % 64 == 0;
    default:
        return false;
    }
}

bool w4a8_supports(QType qtype) {
    switch (qtype) {
    case QType::GGML_Q4_0:
    case QType::GGML_Q4_1:
    case QType::GGML_Q5_0:
    case QType::GGML_Q5_1:
    case QType::MXFP4:
    case QType::GGML_IQ4_NL:
    case QType::GGML_IQ4_XS:
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
    case QType::GGML_Q6_K:
    case QType::GGML_Q3_K:
    case QType::GGML_Q2_K:
    case QType::U4_G128_ZP_FP16:
    case QType::U4_G32_ZP_FP16:
    case QType::U4_G64_ZP_FP16:
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
    case QType::Q3_G128_FP16:
    case QType::Q3_G64_FP16:
    case QType::Q8_G32_FP16:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_IQ2_XXS:
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ2_S:
    case QType::GGML_IQ1_S:
    case QType::GGML_IQ1_M:
    case QType::NVFP4:
        return true;
    default:
        return false;
    }
}

bool tiled_supports(WeightCodec codec) {
    switch (codec) {
    case WeightCodec::U4Zp:
    case WeightCodec::U4ZpG32:
    case WeightCodec::U4ZpG64:
    case WeightCodec::GgmlQ4K:
    case WeightCodec::GgmlQ5K:
    case WeightCodec::Q4:
    case WeightCodec::Q5:
    case WeightCodec::Q6:
    case WeightCodec::Q3G128:
    case WeightCodec::Q3G64:
        return true;
    default:
        return false;
    }
}

bool volta_hmma_codec(WeightCodec codec) {
    switch (codec) {
    case WeightCodec::GgmlQ4K:
    case WeightCodec::GgmlQ5K:
    case WeightCodec::GgmlQ6K:
    case WeightCodec::GgmlQ3K:
    case WeightCodec::GgmlQ2K:
    case WeightCodec::GgmlIq4Xs:
    case WeightCodec::GgmlIq3Xxs:
    case WeightCodec::GgmlIq3S:
    case WeightCodec::GgmlIq2Xxs:
    case WeightCodec::GgmlIq2Xs:
    case WeightCodec::GgmlIq2S:
    case WeightCodec::GgmlIq1S:
    case WeightCodec::GgmlIq1M:
    case WeightCodec::GgmlIq4Nl:
    case WeightCodec::GgmlQ40:
    case WeightCodec::GgmlQ41:
    case WeightCodec::GgmlQ50:
    case WeightCodec::GgmlQ51:
    case WeightCodec::Q8:
    case WeightCodec::Nvfp4:
        return true;
    default:
        return false;
    }
}

} // namespace legacy

namespace {

int failures     = 0;
long comparisons = 0;

void agree(bool old_value, bool new_value, const char* what, int q, long k = -1) {
    ++comparisons;
    if (old_value == new_value) return;
    ++failures;
    std::cerr << "FAIL: " << what << " disagrees for QType " << q;
    if (k >= 0) std::cerr << " K " << k;
    std::cerr << ": old " << old_value << ", table " << new_value << '\n';
}

} // namespace

int main() {
    using generic::compiled;
    using generic::format_traits;
    using generic::Variant;
    using generic::format_rules::holds;
    using generic::format_rules::Rule;

    // The table names each format once.
    for (std::size_t i = 0; i < generic::kFormatTraits.size(); ++i) {
        for (std::size_t j = i + 1; j < generic::kFormatTraits.size(); ++j) {
            if (generic::kFormatTraits[i].q == generic::kFormatTraits[j].q) {
                ++failures;
                std::cerr << "FAIL: two traits rows for QType "
                          << static_cast<int>(generic::kFormatTraits[i].q) << '\n';
            }
        }
    }

    // Every value a QType holds in a byte's range, named or not.
    for (int v = 0; v < 256; ++v) {
        const QType q = static_cast<QType>(v);
        const auto& t = format_traits(q);
        agree(legacy::i8_format(q), t.qx_g64, "i8_format", v);
        agree(legacy::qx_format(q), t.qx_g64, "qx_format", v);
        agree(legacy::workspace_qx(q), t.qx_g64, "workspace I8 format", v);
        agree(legacy::sched_iq2(q), t.sched_iq2, "rules_r8 iq2 class", v);
        agree(legacy::decode_heavy(q), t.decode_heavy, "rules_r8 decode_heavy", v);
        agree(legacy::mmq_verify_format(q), holds(Rule::MmqVerify, q), "mmq_verify_format", v);
        agree(legacy::light_ggml_step(q), holds(Rule::LightStep, q), "light_ggml_step", v);
        agree(legacy::tall_tile_format(q), holds(Rule::TallTile, q), "tall_tile_format", v);
        agree(legacy::w4a8_ws_extra_format(q), holds(Rule::W4a8WsTuned, q), "w4a8_ws_extra format",
              v);
        agree(q == QType::GGML_Q4_0, holds(Rule::R8VerifyQ40MinValues, q),
              "r8_verify_takes_shape's Q4_0", v);
        agree(legacy::w4a8_ws_supports(q), compiled(Variant::W4a8Ws, q), "w4a8_ws_supports", v);
        agree(legacy::w4a8_ws_supports(q), generic::w4a8_ws_supports(q), "engine w4a8_ws_supports",
              v);
        agree(legacy::r8_supports(q), compiled(Variant::R8, q), "r8_supports", v);
        agree(legacy::r8_supports(q), generic::r8_supports(q), "engine r8_supports", v);
        agree(legacy::r8_verify_supports(q), holds(Rule::R8Verify, q), "r8_verify_supports", v);
        agree(legacy::r8_verify_supports(q), generic::r8_verify_supports(q),
              "engine r8_verify_supports", v);
        agree(legacy::r8_verify_compiled(q), compiled(Variant::R8Prequant, q), "r8_verify_compiled",
              v);
        agree(legacy::r8_verify_compiled(q), generic::r8_verify_compiled(q),
              "engine r8_verify_compiled", v);
        agree(legacy::w4a8_supports(q), compiled(Variant::W4a8, q), "w4a8_supports", v);
        agree(legacy::w4a8_supports(q), generic::w4a8_supports(q), "engine w4a8_supports", v);
        agree(legacy::r8_k_values(q) == t.r8_k_values, true, "r8_k_values", v);
        agree(legacy::r8_k_values(q) == generic::r8_k_values(q), true, "engine r8_k_values", v);
        // K around every group boundary the rule looks at, and the edge values.
        for (std::int32_t k : {-128, -1,  0,   1,   16,   31,   32,   33,   48,   63,    64,   96,
                               127,  128, 160, 192, 2112, 2880, 4096, 4128, 4160, 12288, 12320}) {
            const std::int32_t tail = t.w4a8_tail_k;
            const bool table        = k > 0 && (k % 128 == 0 || (tail != 0 && k % tail == 0));
            agree(legacy::w4a8_k_admits(q, k), table, "w4a8_k_admits", v, k);
            agree(legacy::w4a8_k_admits(q, k), generic::w4a8_k_admits(q, k), "engine w4a8_k_admits",
                  v, k);
        }
    }

    // The codec-keyed predicates, for every value a WeightCodec holds in a byte's range.
    for (int v = 0; v < 256; ++v) {
        const auto c = static_cast<WeightCodec>(v);
        agree(legacy::tiled_supports(c), compiled(Variant::Tiled, c), "tiled_supports", v);
        agree(legacy::tiled_supports(c), generic::tiled_supports(c), "engine tiled_supports", v);
        agree(legacy::volta_hmma_codec(c), compiled(Variant::VoltaHmma, c), "volta_hmma_codec", v);
        agree(legacy::volta_hmma_codec(c), generic::volta_hmma_codec(c), "engine volta_hmma_codec",
              v);
        // Q8 alone takes the Volta tiles (tiled_takes), and NVFP4's R8 decode is the build's
        // without the native NVFP4 kernels.
        agree(c == WeightCodec::Q8, compiled(Variant::TiledVolta, c), "tiled Volta codecs", v);
    }
    agree(compiled(Variant::R8, WeightCodec::Nvfp4), !kNativeNvfp4, "NVFP4 R8 without native", 0);

    if (failures != 0) {
        std::cerr << failures << " disagreements in " << comparisons << " comparisons\n";
        return 1;
    }
    std::cout << "format traits: " << comparisons << " comparisons agree\n";
    return 0;
}
