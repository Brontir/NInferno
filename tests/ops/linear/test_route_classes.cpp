// Route selection on GPU classes this machine does not have (code review 30.09, item 5). For each
// board below a substituted DeviceClass (core/device_class.h) stands in for the device while the
// generic path chooses routes for every format it reads, each policy, three epilogues, three shapes
// and decode, verify and prefill widths. Every choice must be one route_admits accepts and must
// need no feature the board lacks (route_requires); a route whose kernels this build lacks
// (W4A4 and the NVFP4 tiled routes outside 120a) is never chosen, whatever the board; and the
// route table in effect is the nearest measured board's of its instruction set (board_distance,
// route_table.cpp), the board's own where routes/ has it. The register-MMA family's coverage
// (#307): route_admits takes a schedule exactly where rmma_refusal names no reason, a cluster
// schedule is not compiled outside the full build and needs clusters on the board, the 32-value
// decoders' large tiles are not compiled, and the family's own pick, where it does not run, says
// why (counted, not failed: the selection then takes another tile). The R8 family's too: each
// schedule's refusal as route_admits decides it, an A16 call refused for its policy, and why each
// call does or does not take R8 (counted).
//
// The route table and several heuristics cache what they read of the device on first use, so one
// process runs one board: without arguments the test runs itself once per board.
#include "ops/direct_bf16_weight.h"
#include "ops/quantized_weight.h"

#include "core/mmq_columns.h"
#include "core/device_class.h"
#include "core/units.h"
#include "core/weight.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/route_table.h"
#include "ops/common/native_nvfp4.h"
#include "ops/generic/build_manifest.h"
#include "ops/generic/compiled_codecs.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_wide.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_i8_schedules.h"
#include "ops/generic/ggml_mmq/ggml_mmq.h"
#include "ops/generic/kernel_facts.h"
#include "ops/generic/route_table.h"
#include "ops/generic/selector_facts.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ninferno;
using namespace ninferno::test;
namespace generic = ninferno::ops::detail::generic;
using ops::LinearPolicy;

// The I8 tiles' stages and shared memory as the price and the fit check read them
// (generic_i8_schedules.h; generic_i8.cu compiles its tiles from the same formula and
// static_asserts its bytes equal it, #761). On a 99 KiB block (sm_86 / 89 / 12x): Q6 at 256x128
// runs three stages (four would be 100 KiB), every other format and tile four; the price used to
// read four for every one, and the 4-bit tile's bytes.
constexpr std::size_t k99KiB = 99 * 1024;
static_assert(generic::i8_stages(256, 128, 6, k99KiB) == 3 &&
              generic::i8_stages(256, 128, 5, k99KiB) == 4 &&
              generic::i8_stages(256, 128, 4, k99KiB) == 4 &&
              generic::i8_stages(128, 128, 6, k99KiB) == 4 &&
              generic::i8_stages(128, 64, 6, k99KiB) == 4 &&
              generic::i8_smem_bytes(256, 128, 6, 4) == 102400 &&
              generic::i8_smem_bytes(256, 128, 6, 3) == 77824);
// A board's tile is its architecture's build limit's, whatever this tree's: sm_80 / 90 / 100
// (163 / 227 KiB blocks) compile Q6 256x128 with four stages, sm_86 / 89 / 120 with three.
static_assert(generic::i8_stages(256, 128, 6, ops::shared_bytes_per_block_for_arch(80)) == 4 &&
              generic::i8_stages(256, 128, 6, ops::shared_bytes_per_block_for_arch(90)) == 4 &&
              generic::i8_stages(256, 128, 6, ops::shared_bytes_per_block_for_arch(100)) == 4 &&
              generic::i8_stages(256, 128, 6, ops::shared_bytes_per_block_for_arch(86)) == 3 &&
              generic::i8_stages(256, 128, 6, ops::shared_bytes_per_block_for_arch(89)) == 3 &&
              generic::i8_stages(256, 128, 6, ops::shared_bytes_per_block_for_arch(120)) == 3);

// A golden board by name (ops/generic/selector_facts.h kFactsBoards).
constexpr generic::FactsBoard golden_board(std::string_view name) {
    for (const generic::FactsBoard& b : generic::kFactsBoards) {
        if (name == b.name) return b;
    }
    throw "not a golden board";
}

struct TestBoard {
    generic::FactsBoard facts; // pci id 0: unknown to the id table, the chip follows from the SMs
    const char* table; // the class of the nearest route table in routes/ ("" when none is near)
};

constexpr TestBoard kBoards[] = {
    {golden_board("rtx5090"), "gb202"},
    {golden_board("rtx5080"), "gb203"},
    {golden_board("rtx4090"), "ad102"},
    // no ad104 table: the RTX 4060 Ti's, 0.5 away
    {generic::registry_facts_board("rtx4070", 0x2786), "ad106"},
    {golden_board("rtx3090"), "ga102"},
    {golden_board("rtx2080ti"), "tu102"},
    {golden_board("unknown-sm120-48sm"), "gb206"}, // the RTX 5060 Ti's, the nearest
};

constexpr QType kFormats[] = {
    QType::Q4_G64_FP16,
    QType::Q5_G64_FP16,
    QType::Q6_G64_FP16,
    QType::Q8_G32_FP16,
    QType::FP8_E4M3FN_ROW_BF16,
    QType::FP8_E4M3FN_ROW_F32,
    QType::FP8_E4M3FN_B128_F32,
    QType::NVFP4,
    QType::MXFP4,
    QType::U4_G128_ZP_FP16,
    QType::GGML_Q4_K,
    QType::GGML_Q5_K,
    QType::GGML_Q6_K,
    QType::GGML_Q3_K,
    QType::GGML_Q2_K,
    QType::GGML_IQ4_XS,
    QType::GGML_IQ3_XXS,
    QType::GGML_IQ3_S,
    QType::GGML_IQ2_XXS,
    QType::GGML_IQ2_XS,
    QType::GGML_IQ2_S,
    QType::GGML_Q4_0,
    QType::GGML_Q5_0,
    QType::GGML_IQ4_NL,
};

struct Shape {
    std::int32_t n, k;
};

bool aligned(const void* p, std::uintptr_t bytes) {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) % bytes) == 0;
}

// W4A8's admission as route_admits decided it before w4a8_refusal, written apart from it: the
// generic path reads the weight, the board has the tile's instructions, a producer-warp tile reads
// a ggml high plane on 16 bytes, the tile's shared memory fits, A8 allowed, a W4A8 codec, a K of
// whole W4A8 groups, 16-byte codes, NVFP4 under its prefill A8 policy, and a producer-warp tile
// built for the format (the list below) with an IQ3_XXS sign plane on 8 bytes.
bool w4a8_old_rule(int index, const Weight& w, LinearPolicy policy,
                   const DeviceFeatures& features) {
    const generic::Route r{generic::Family::W4a8Mma, static_cast<std::uint8_t>(index)};
    const bool producer = generic::w4a8_schedule_info(index).producers > 0;
    const QType q       = w.qtype;
    const bool ws_built = q == QType::GGML_IQ3_XXS || q == QType::GGML_IQ2_S ||
                          q == QType::GGML_Q4_K || q == QType::GGML_Q6_K ||
                          q == QType::GGML_Q4_0 || q == QType::GGML_IQ4_XS ||
                          q == QType::GGML_IQ2_XS || q == QType::GGML_IQ2_XXS ||
                          q == QType::GGML_IQ3_S;
    const bool high_off =
        w.layout == QuantLayout::GgmlPlanes && w.qhigh != nullptr && !aligned(w.qhigh, 16);
    return generic::supports(w) && has_features(features, generic::route_requires(r)) &&
           !(producer && high_off) && generic::w4a8_fits(index, q) && allows_a8(policy) &&
           generic::w4a8_supports(q) && generic::w4a8_k_admits(q, w.k) && aligned(w.qdata, 16) &&
           (q != QType::NVFP4 || generic::nvfp4_prefill_a8_policy(q, policy)) &&
           (!producer || (ws_built && (q != QType::GGML_IQ3_XXS || aligned(w.qhigh, 8))));
}

// The tiled family's admission as route_admits decided it before tiled_refusal, written apart from
// it: the generic path reads the weight, the board has the tile's instructions, a ggml high plane
// on 16 bytes; a CUTLASS-only format (no tiled tile for its codec, on Volta) as schedule 0 with K
// in 64-value steps where the build has the CUTLASS kernel (the sm_70 tree; #1407: elsewhere the
// route cannot take the call); any other a codec the tiled kernel takes (Q8 too on Volta), the
// tile's shared memory, K in 64-value steps and 16-byte codes.
bool tiled_old_rule(int index, const Weight& w, const DeviceFeatures& features) {
    const generic::Route r{generic::Family::TiledMma, static_cast<std::uint8_t>(index)};
    if (!generic::supports(w) || !has_features(features, generic::route_requires(r))) return false;
    if (w.layout == QuantLayout::GgmlPlanes && w.qhigh != nullptr && !aligned(w.qhigh, 16)) {
        return false;
    }
    const auto codec = generic::codec_of(w);
    const bool takes = generic::tiled_supports(codec) ||
                       (codec == generic::WeightCodec::Q8 && !features.mma_tensor);
    if (!takes && !features.mma_tensor) {
        return index == 0 && (w.k % 64) == 0 && generic::volta_cutlass_compiled();
    }
    return index < generic::tiled_schedule_count() && takes && generic::tiled_fits(index, codec) &&
           (w.k % 64) == 0 && aligned(w.qdata, 16);
}

// The tiled family's coverage of `w` (#307): each schedule's refusal as route_admits decides it
// and as the old rule did; the counts; a ggml high plane 4 bytes off refuses every schedule that
// admitted the weight for alignment. Counts the refusals in `counts`.
template <class Fail>
void check_tiled(const Weight& w, const DeviceFeatures& features, const std::string& where,
                 std::map<std::string, int>& counts, Fail&& fail) {
    const auto c = generic::tiled_coverage(w);
    int legal    = 0;
    for (const auto& s : c.schedules) {
        const generic::Route r{generic::Family::TiledMma, static_cast<std::uint8_t>(s.schedule)};
        const bool admits = generic::route_admits(r, w, LinearPolicy::A16Only);
        ++counts[std::string(generic::schedule_refusal_name(s.refusal))];
        legal += s.refusal == generic::ScheduleRefusal::None;
        if (admits != (s.refusal == generic::ScheduleRefusal::None) ||
            admits != tiled_old_rule(s.schedule, w, features)) {
            fail(where + " " + generic::route_name(r) + ": " +
                 std::string(generic::schedule_refusal_name(s.refusal)) +
                 ", which route_admits or the old rule decides otherwise");
        }
    }
    if (c.declared != generic::tiled_schedule_count() || c.legal != legal ||
        (c.compiled != 0 && c.compiled != 1 && c.compiled != c.declared) ||
        (c.heuristic >= 0 && c.heuristic_refusal != c.schedules[c.heuristic].refusal)) {
        fail(where + ": tiled counts declared " + std::to_string(c.declared) + ", compiled " +
             std::to_string(c.compiled) + ", legal " + std::to_string(c.legal));
    }
    if (c.heuristic >= 0 && c.heuristic_refusal != generic::ScheduleRefusal::None) {
        ++counts["pick " + std::string(generic::schedule_refusal_name(c.heuristic_refusal))];
    }
    if (w.layout == QuantLayout::GgmlPlanes && w.qhigh != nullptr && legal > 0) {
        Weight off = w;
        off.qhigh  = static_cast<const char*>(w.qhigh) + 4;
        const auto o = generic::tiled_coverage(off);
        for (std::size_t i = 0; i < c.schedules.size(); ++i) {
            if (c.schedules[i].refusal == generic::ScheduleRefusal::None &&
                o.schedules[i].refusal != generic::ScheduleRefusal::Alignment) {
                fail(where + ": tiled with the high plane 4 bytes off");
            }
        }
        if (o.compiled != c.compiled) fail(where + ": tiled compiled count moved with the plane");
    }
    // A layout the generic path does not read: every schedule refused for format, and what the
    // build holds (compiled, the pick) unchanged.
    Weight bad = w;
    bad.layout =
        w.layout == QuantLayout::GgmlPlanes ? QuantLayout::RowSplit : QuantLayout::GgmlPlanes;
    if (!generic::supports(bad)) {
        const auto b          = generic::tiled_coverage(bad);
        const bool all_format = std::all_of(
            b.schedules.begin(), b.schedules.end(),
            [](const auto& s) { return s.refusal == generic::ScheduleRefusal::Format; });
        if (!all_format || b.compiled != c.compiled || b.heuristic != c.heuristic) {
            fail(where + ": tiled in a layout the generic path does not read");
        }
    }
}

// The staged family's admission as route_admits decided it before staged_refusal, written apart
// from it: the generic path reads the weight, the board has the tile's instructions, a ggml high
// plane on 16 bytes, the tile within the build's and the device's shared memory, a BF16 weight, K
// in 64-value steps and 16-byte codes.
bool staged_old_rule(int index, const Weight& w, const DeviceFeatures& features) {
    const generic::Route r{generic::Family::StagedMma, static_cast<std::uint8_t>(index)};
    if (!generic::supports(w) || !has_features(features, generic::route_requires(r))) return false;
    if (w.layout == QuantLayout::GgmlPlanes && w.qhigh != nullptr && !aligned(w.qhigh, 16)) {
        return false;
    }
    return index < generic::staged_schedule_count() && generic::staged_fits(index) &&
           generic::staged_device_fits(index) &&
           generic::codec_of(w) == generic::WeightCodec::Bf16 && (w.k % 64) == 0 &&
           aligned(w.qdata, 16);
}

// The staged family's coverage of `w` (#307): each schedule's refusal as route_admits decides it
// and as the old rule did; the counts; codes 8 bytes off refuse every schedule that admitted the
// weight for alignment.
template <class Fail>
void check_staged(const Weight& w, const DeviceFeatures& features, const std::string& where,
                  std::map<std::string, int>& counts, Fail&& fail) {
    const auto c = generic::staged_coverage(w);
    int legal    = 0;
    for (const auto& s : c.schedules) {
        const generic::Route r{generic::Family::StagedMma, static_cast<std::uint8_t>(s.schedule)};
        const bool admits = generic::route_admits(r, w, LinearPolicy::A16Only);
        ++counts[std::string(generic::schedule_refusal_name(s.refusal))];
        legal += s.refusal == generic::ScheduleRefusal::None;
        if (admits != (s.refusal == generic::ScheduleRefusal::None) ||
            admits != staged_old_rule(s.schedule, w, features)) {
            fail(where + " " + generic::route_name(r) + ": " +
                 std::string(generic::schedule_refusal_name(s.refusal)) +
                 ", which route_admits or the old rule decides otherwise");
        }
    }
    if (c.declared != generic::staged_schedule_count() || c.legal != legal ||
        (c.compiled != 0 && c.compiled != c.declared) ||
        (c.heuristic >= 0 && c.heuristic_refusal != c.schedules[c.heuristic].refusal)) {
        fail(where + ": staged counts declared " + std::to_string(c.declared) + ", compiled " +
             std::to_string(c.compiled) + ", legal " + std::to_string(c.legal));
    }
    if (c.heuristic >= 0 && c.heuristic_refusal != generic::ScheduleRefusal::None) {
        ++counts["pick " + std::string(generic::schedule_refusal_name(c.heuristic_refusal))];
    }
    if (legal > 0) {
        Weight off = w;
        off.qdata  = static_cast<const char*>(w.qdata) + 8;
        const auto o = generic::staged_coverage(off);
        for (std::size_t i = 0; i < c.schedules.size(); ++i) {
            if (c.schedules[i].refusal == generic::ScheduleRefusal::None &&
                o.schedules[i].refusal != generic::ScheduleRefusal::Alignment) {
                fail(where + ": staged with the codes 8 bytes off");
            }
        }
    }
}

// The I8 family's admission as route_admits decided it before i8_refusal, written apart from it:
// the generic path reads the weight, the board has the tile's instructions, a ggml high plane on
// 16 bytes, A8 allowed, Q4 / Q5 / Q6 G64, K and the padded K in whole 512-value runs, 16-byte
// codes and scales, a Q5 high plane on 8 bytes and a Q6 one on 16, and the tile's stages fit.
bool i8_old_rule(int index, const Weight& w, LinearPolicy policy, const DeviceFeatures& features) {
    const generic::Route r{generic::Family::I8Mma, static_cast<std::uint8_t>(index)};
    if (!generic::supports(w) || !has_features(features, generic::route_requires(r))) return false;
    if (w.layout == QuantLayout::GgmlPlanes && w.qhigh != nullptr && !aligned(w.qhigh, 16)) {
        return false;
    }
    const bool q4 = w.qtype == QType::Q4_G64_FP16, q5 = w.qtype == QType::Q5_G64_FP16,
               q6 = w.qtype == QType::Q6_G64_FP16;
    return index < generic::i8_schedule_count() && allows_a8(policy) && (q4 || q5 || q6) &&
           (w.k % 512) == 0 && (w.padded_shape[1] % 512) == 0 && aligned(w.qdata, 16) &&
           aligned(w.scales, 16) && (q4 || aligned(w.qhigh, q5 ? 8 : 16)) &&
           generic::i8_fits(index, w.qtype);
}

// The I8 family's coverage of `w` under `policy` (#307): each schedule's refusal as route_admits
// decides it and as the old rule did; the counts; i8_route takes the family's pick where some
// schedule admits the weight and none where none does.
template <class Fail>
void check_i8(const Weight& w, LinearPolicy policy, const DeviceFeatures& features,
              const std::string& where, std::map<std::string, int>& counts, Fail&& fail) {
    for (const std::int32_t tokens : {17, 512, 2048}) {
        const generic::Problem p{w.qtype, policy, w.n, w.k, generic::Epilogue::Store};
        const auto c = generic::i8_coverage(p, w, tokens);
        int legal    = 0;
        for (const auto& s : c.schedules) {
            const generic::Route r{generic::Family::I8Mma, static_cast<std::uint8_t>(s.schedule)};
            const bool admits = generic::route_admits(r, w, policy);
            if (tokens == 512) ++counts[std::string(generic::schedule_refusal_name(s.refusal))];
            legal += s.refusal == generic::ScheduleRefusal::None;
            if (admits != (s.refusal == generic::ScheduleRefusal::None) ||
                admits != i8_old_rule(s.schedule, w, policy, features)) {
                fail(where + " " + generic::route_name(r) + ": " +
                     std::string(generic::schedule_refusal_name(s.refusal)) +
                     ", which route_admits or the old rule decides otherwise");
            }
        }
        const auto route = generic::i8_route(p, w, tokens);
        if (c.declared != generic::i8_schedule_count() || c.legal != legal ||
            (c.compiled != 0 && c.compiled != c.declared) || route.has_value() != (legal > 0) ||
            (route && route->schedule != c.heuristic)) {
            fail(where + " T=" + std::to_string(tokens) + ": I8 counts declared " +
                 std::to_string(c.declared) + ", compiled " + std::to_string(c.compiled) +
                 ", legal " + std::to_string(c.legal) + ", pick " + std::to_string(c.heuristic));
        }
    }
}

// The remaining families' admission as route_admits decided it before their refusals, written
// apart from them: the generic checks (the generic path reads the weight, the tile's
// instructions, a ggml high plane on 16 bytes), then W4A4: a compiled schedule, NVFP4, A4 allowed
// and a finite positive input scale divisor; NVFP4 tiled: the 120a kernels, NVFP4, 8-byte codes;
// ggml's kernels: schedule 0 (the vector family also its few-row MMA tile, schedule 1, for the
// K-quants it decodes) and the kernel's own admission (ggml_mmq_admits / ggml_vec_admits).
bool other_old_rule(generic::Family family, int index, const Weight& w, LinearPolicy policy,
                    const DeviceFeatures& features) {
    const generic::Route r{family, static_cast<std::uint8_t>(index)};
    if (!generic::supports(w) || !has_features(features, generic::route_requires(r))) return false;
    if (w.layout == QuantLayout::GgmlPlanes && w.qhigh != nullptr && !aligned(w.qhigh, 16)) {
        return false;
    }
    switch (family) {
    case generic::Family::W4a4Mma:
        return index < generic::w4a4_schedule_count() && w.qtype == QType::NVFP4 &&
               allows_a4(policy) && std::isfinite(w.input_scale_divisor) &&
               w.input_scale_divisor > 0.0F;
    case generic::Family::Nvfp4TiledMma:
        return ops::detail::kNativeNvfp4 && index < generic::nvfp4_tiled_schedule_count() &&
               w.qtype == QType::NVFP4 && aligned(w.qdata, 8);
    case generic::Family::GgmlMmq:
        return index == 0 && generic::ggml_mmq_admits(w, policy);
    case generic::Family::GgmlVec:
        // Schedule 1, the few-row MMA tile (#1162): ggml's K-quants Q4_K, Q5_K and Q6_K only.
        // Schedule 1 needs the native int8 MMA (sm_80 on): below it the kernel is a trap.
        return (index == 0 || (index == 1 && features.mma_bf16_native &&
                               (w.qtype == QType::GGML_Q4_K || w.qtype == QType::GGML_Q5_K ||
                                w.qtype == QType::GGML_Q6_K))) &&
               generic::ggml_vec_admits(w, policy);
    case generic::Family::RingMma: // a plane the format does not have is null
        // Schedule 2 computes in A16.
        return index < 3 && generic::ring_supports(w.qtype) && (index == 2 || allows_a8(policy)) &&
               features.mma_bf16_native && aligned(w.qdata, 16) &&
               (w.qhigh == nullptr || aligned(w.qhigh, 16)) &&
               (w.scales == nullptr || aligned(w.scales, 16)) && w.k % 256 == 0 && w.k >= 512;
    case generic::Family::WideMma: // any policy: 16-bit activations
        return index == 0 && generic::wide_supports(w.qtype) && features.mma_bf16_native &&
               aligned(w.qdata, 16) && (w.qhigh == nullptr || aligned(w.qhigh, 16)) &&
               (w.scales == nullptr || aligned(w.scales, 16)) &&
               (w.k % 256 == 0 ||
                (w.k > 256 && w.k % 64 == 0 && // a scale a block: the last superblock unfilled
                 (w.qtype == QType::Q8_G32_FP16 || w.qtype == QType::GGML_Q4_0)));
    default:
        return false;
    }
}

// The remaining families' coverage of `w` under `policy` (#307): each declared schedule's refusal
// as route_admits decides it and as the old rule did, and the counts.
template <class Fail>
void check_others(const Weight& w, LinearPolicy policy, const DeviceFeatures& features,
                  const std::string& where, std::map<std::string, int>& counts, Fail&& fail) {
    for (const auto family :
         {generic::Family::W4a4Mma, generic::Family::Nvfp4TiledMma, generic::Family::GgmlMmq,
          generic::Family::GgmlVec, generic::Family::RingMma, generic::Family::WideMma}) {
        const auto c = generic::other_family_coverage(family, w, policy);
        int legal    = 0;
        for (const auto& s : c.schedules) {
            const generic::Route r{family, static_cast<std::uint8_t>(s.schedule)};
            const bool admits = generic::route_admits(r, w, policy);
            const std::string name = family == generic::Family::GgmlMmq   ? "mmq"
                                     : family == generic::Family::GgmlVec ? "vec"
                                     : family == generic::Family::RingMma ? "ring"
                                     : family == generic::Family::WideMma ? "wide"
                                     : family == generic::Family::W4a4Mma ? "w4a4"
                                                                          : "nvfp4t";
            ++counts[name + " " + std::string(generic::schedule_refusal_name(s.refusal))];
            legal += s.refusal == generic::ScheduleRefusal::None;
            if (admits != (s.refusal == generic::ScheduleRefusal::None) ||
                admits != other_old_rule(family, s.schedule, w, policy, features)) {
                fail(where + " policy=" + std::to_string(static_cast<int>(policy)) + " " +
                     generic::route_name(r) + ": " +
                     std::string(generic::schedule_refusal_name(s.refusal)) +
                     ", which route_admits or the old rule decides otherwise");
            }
        }
        if (c.legal != legal || c.compiled > c.declared || c.declared == 0) {
            fail(where + ": counts of family " + std::to_string(static_cast<int>(family)));
        }
    }
}

// The compiled-variant manifest (#307) against the families' refusals for a weight: a schedule
// the manifest says this build holds no kernel of for the weight's format is never admitted, and
// the refusal says so (not compiled, the codec's tile, a tile past the build's shared memory, or a
// format the family does not read); a schedule refused as not compiled, for its codec's tile
// (register MMA) or for the build's shared memory (tiled, W4A8, I8, staged past staged_fits) is
// one the manifest says is absent. A route whose instructions the build itself lacks
// (route_requires against build_features: I8 on sm_75) is not checked: a synthetic board above
// the build is offered routes whose kernels it compiled empty, which no real device of that build
// takes (its features are the build's in common).
generic::ScheduleRefusal family_refusal(generic::Route r, const Weight& w, LinearPolicy policy) {
    using generic::Family;
    switch (r.family) {
    case Family::RegisterMma: return generic::rmma_refusal(r.schedule, w);
    case Family::W4a4Mma: return generic::w4a4_refusal(r.schedule, w, policy);
    case Family::TiledMma: return generic::tiled_refusal(r.schedule, w);
    case Family::W4a8Mma: return generic::w4a8_refusal(r.schedule, w, policy);
    case Family::StagedMma: return generic::staged_refusal(r.schedule, w);
    case Family::Nvfp4TiledMma: return generic::nvfp4_tiled_refusal(r.schedule, w);
    case Family::R8Mma: return generic::r8_refusal(r.schedule, w, policy);
    case Family::GgmlMmq:
    case Family::GgmlVec: return generic::ggml_refusal(r.family, r.schedule, w, policy);
    case Family::I8Mma: return generic::i8_refusal(r.schedule, w, policy);
    case Family::Fp8BlockMma:
        return generic::fp8_block_refusal(r.schedule, w, policy);
    case Family::RingMma:
        return generic::ring_refusal(r.schedule, w, policy);
    case Family::WideMma:
        return generic::wide_refusal(r.schedule, w);
    case Family::Scalar: break;
    }
    return generic::ScheduleRefusal::None;
}

template <class Fail>
void check_manifest(const generic::BuildManifest& manifest, const Weight& w, LinearPolicy policy,
                    const std::string& where, std::map<std::string, int>& counts, Fail&& fail) {
    using generic::ScheduleRefusal;
    for (const auto& s : manifest.schedules) {
        if (s.route.family == generic::Family::Scalar ||
            !has_features(build_features(), generic::route_requires(s.route))) {
            continue;
        }
        const bool listed = s.only_formats.empty() ||
                            std::find(s.only_formats.begin(), s.only_formats.end(), w.qtype) !=
                                s.only_formats.end();
        const bool omitted =
            std::any_of(s.omitted_formats.begin(), s.omitted_formats.end(), [&](const auto& f) {
                return f.qtype == w.qtype && (f.k_multiple == 0 || w.k % f.k_multiple == 0);
            });
        const bool absent = !s.compiled || !listed || omitted;
        const auto why    = family_refusal(s.route, w, policy);
        using generic::Family;
        const Family family = s.route.family;
        const bool build_resource =
            why == ScheduleRefusal::Resource &&
            (family == Family::TiledMma || family == Family::W4a8Mma || family == Family::I8Mma ||
             (family == Family::StagedMma && !generic::staged_fits(s.route.schedule)));
        const bool unbuilt_refusal =
            why == ScheduleRefusal::NotCompiled || build_resource ||
            (why == ScheduleRefusal::CodecTile && family == Family::RegisterMma);
        const bool absent_refusal = unbuilt_refusal || why == ScheduleRefusal::Format ||
                                    why == ScheduleRefusal::CodecTile ||
                                    why == ScheduleRefusal::Resource;
        ++counts[absent ? "absent" : "held"];
        if ((unbuilt_refusal && !absent) || (absent && !absent_refusal) ||
            (absent && generic::route_admits(s.route, w, policy))) {
            fail(where + " policy=" + std::to_string(static_cast<int>(policy)) + " " +
                 generic::route_name(s.route) + ": the manifest says " +
                 (absent ? "absent" : "held") + ", the refusal " +
                 std::string(generic::schedule_refusal_name(why)));
        }
    }
}

// The manifest's schedules are the families' declared lists, in order, each once.
template <class Fail>
void check_manifest_lists(const generic::BuildManifest& manifest, Fail&& fail) {
    using generic::Family;
    std::map<Family, int> seen;
    for (const auto& s : manifest.schedules) {
        if (s.route.schedule != seen[s.route.family]++) {
            fail("manifest: " + generic::route_name(s.route) + " out of its family's order");
        }
    }
    const std::pair<Family, int> declared[] = {
        {Family::Scalar, 1},
        {Family::RegisterMma, generic::rmma_schedule_count()},
        {Family::W4a4Mma, generic::w4a4_schedule_names()},
        {Family::TiledMma, generic::tiled_schedule_count()},
        {Family::W4a8Mma, generic::w4a8_schedule_count()},
        {Family::StagedMma, generic::staged_schedule_count()},
        {Family::Nvfp4TiledMma, generic::nvfp4_tiled_schedule_count()},
        {Family::R8Mma, generic::r8_schedule_count()},
        {Family::GgmlMmq, 1},
        {Family::GgmlVec, generic::ggml_vec_schedule_count()},
        {Family::I8Mma, generic::i8_schedule_count()},
        {Family::Fp8BlockMma, generic::fp8_block_schedule_count()},
        {Family::RingMma, generic::ring_schedule_count()},
        {Family::WideMma, generic::wide_schedule_count()},
    };
    for (const auto& [family, count] : declared) {
        if (seen[family] != count) {
            fail("manifest: family " + std::to_string(static_cast<int>(family)) + " lists " +
                 std::to_string(seen[family]) + " schedules, " + std::to_string(count) +
                 " declared");
        }
    }
    const int compiled_w4a4 =
        static_cast<int>(std::count_if(manifest.schedules.begin(), manifest.schedules.end(),
                                       [](const auto& s) {
                                           return s.route.family == Family::W4a4Mma && s.compiled;
                                       }));
    if (compiled_w4a4 != generic::w4a4_schedule_count() ||
        manifest.native_nvfp4 != (generic::w4a4_schedule_count() > 0)) {
        fail("manifest: the W4A4 kernels held disagree with the build");
    }
    const auto json = generic::build_manifest_json(manifest, {{"version", "test"}});
    if (json.find("\"build\": {\n    \"version\": \"test\"") == std::string::npos ||
        json.find("\"rmma\"") == std::string::npos) {
        fail("manifest: the document lacks its fields");
    }
}

// What the launch files' codec switches hold, asked of the switches themselves (#615 F4), with no
// GPU: each probe passes arguments the instantiated path refuses before any CUDA call, so the
// refusal says whether the switch has a case for the codec. R8: K of whole groups and nine tokens
// with an activation plane: a verify-form case refuses the plane's width, a plain case (no plane)
// the nine tokens. W4A8 and tiled: a schedule past the list. Producer-warp W4A8, a described
// launch (nothing runs): a codec without the tile refuses by name. Volta HMMA and GEMV: an
// epilogue no case names, which a listed codec's epilogue switch passes over.
struct LaunchedCodec {
    bool r8 = false, r8_prequant = false, w4a8 = false, w4a8_ws = false, tiled = false;
    bool volta_hmma = false, volta_gemv = false;
};

template <class Launch>
std::string refusal_of(Launch&& launch) {
    try {
        launch();
    } catch (const std::exception& e) { return e.what(); }
    return {};
}

bool says(const std::string& message, std::string_view text) {
    return message.find(text) != std::string::npos;
}

template <class Fail>
LaunchedCodec probe_launch_files(WeightCodec codec, Fail&& fail) {
    namespace g = generic;
    LaunchedCodec out;
    const std::string name = "launch probe codec " + std::to_string(static_cast<int>(codec)) + ": ";
    const auto unexpected  = [&](const char* family, const std::string& message) {
        fail(name + family + " refused as '" + message + "'");
    };
    std::int8_t plane_byte = 0;
    float plane_value      = 0.0F;
    {
        g::GemmArgs args{};
        args.k      = 4096;
        args.tokens = 9;
        const g::W4a8Activation pre{&plane_byte, &plane_value, &plane_value, 0};
        const auto m =
            refusal_of([&] { g::launch_r8(0, codec, g::Epilogue::Store, args, nullptr, pre); });
        out.r8_prequant = says(m, "no verify-width form");
        out.r8          = out.r8_prequant || says(m, "more than kR8MaxTokens");
        if (!out.r8 && !says(m, "has no R8 codec")) unexpected("R8", m);
    }
    g::KernelResources described{};
    const g::ScopedKernelDescribe describe(described);
    g::GemmArgs args{};
    args.k = 4096;
    {
        const auto m = refusal_of([&] {
            g::launch_w4a8(g::w4a8_schedule_count(), codec, g::Epilogue::Store, args, nullptr,
                           nullptr, nullptr, false, nullptr);
        });
        out.w4a8     = says(m, "unknown schedule");
        if (!out.w4a8 && !says(m, "has no W4A8 codec")) unexpected("W4A8", m);
    }
    for (int i = 0; out.w4a8 && i < g::w4a8_schedule_count(); ++i) {
        if (g::w4a8_schedule_info(i).producers == 0) continue;
        const auto m = refusal_of([&] {
            g::launch_w4a8(i, codec, g::Epilogue::Store, args, nullptr, nullptr, nullptr, false,
                           nullptr);
        });
        out.w4a8_ws  = !says(m, "no producer-warp tile");
        break;
    }
    {
        const auto m =
            refusal_of([&] { g::launch_tiled(-1, codec, g::Epilogue::Store, args, nullptr); });
        out.tiled = says(m, "unknown schedule");
        if (!out.tiled && !says(m, "has no tiled codec")) unexpected("tiled", m);
    }
    const auto no_epilogue = static_cast<g::Epilogue>(0x7f);
    {
        const auto m =
            refusal_of([&] { g::launch_volta_hmma(codec, no_epilogue, args, nullptr, nullptr); });
        out.volta_hmma = m.empty();
        if (!out.volta_hmma && !says(m, "unsupported codec")) unexpected("Volta HMMA", m);
    }
    {
        const auto m = refusal_of([&] { g::launch_volta_gemv(codec, no_epilogue, args, nullptr); });
        out.volta_gemv = m.empty();
        if (!out.volta_gemv && !says(m, "unsupported codec")) unexpected("Volta GEMV", m);
    }
    return out;
}

// The lists of compiled_codecs.h, which the admission predicates and the manifest read, against
// what the launch files hold for every codec value (the enum's and one past it); and the
// manifest's per-format lists (R8's verify form, the producer-warp tiles' formats) against the
// launch files directly.
template <class Fail>
void check_compiled_lists(const generic::BuildManifest& manifest, Fail&& fail) {
    using generic::compiled;
    using generic::Variant;
    std::map<WeightCodec, LaunchedCodec> launched;
    for (int v = 0; v <= static_cast<int>(WeightCodec::Q3G64) + 1; ++v) {
        const auto c                        = static_cast<WeightCodec>(v);
        const LaunchedCodec p               = probe_launch_files(c, fail);
        launched[c]                         = p;
        const std::pair<bool, bool> pairs[] = {
            {p.r8, compiled(Variant::R8, c)},
            {p.r8_prequant, compiled(Variant::R8Prequant, c)},
            {p.w4a8, compiled(Variant::W4a8, c)},
            {p.w4a8_ws, compiled(Variant::W4a8Ws, c)},
            {p.tiled, compiled(Variant::Tiled, c) || compiled(Variant::TiledVolta, c)},
            {p.volta_hmma, compiled(Variant::VoltaHmma, c)},
            {p.volta_gemv, compiled(Variant::VoltaGemv, c)},
        };
        static constexpr const char* kNames[] = {"R8",    "R8 verify form", "W4A8",      "W4A8 ws",
                                                 "tiled", "Volta HMMA",     "Volta GEMV"};
        for (std::size_t i = 0; i < std::size(pairs); ++i) {
            if (pairs[i].first != pairs[i].second) {
                fail("compiled_codecs.h: codec " + std::to_string(v) + " " + kNames[i] + ": the " +
                     "launch file " + (pairs[i].first ? "holds" : "lacks") + " it, the list " +
                     (pairs[i].second ? "names" : "omits") + " it");
            }
        }
    }
    const auto has = [](const std::vector<QType>& list, QType q) {
        return std::find(list.begin(), list.end(), q) != list.end();
    };
    for (int n = 0; n <= 0xFF; ++n) {
        const auto q     = static_cast<QType>(n);
        const auto codec = format_facts(q).codec;
        if (!codec) continue;
        const LaunchedCodec& p = launched[*codec];
        if (has(manifest.r8_verify_formats, q) != p.r8_prequant) {
            fail("manifest: r8 verify formats " +
                 std::string(has(manifest.r8_verify_formats, q) ? "list" : "omit") + " QType " +
                 std::to_string(n) + " against the R8 launch files");
        }
        for (const auto& s : manifest.schedules) {
            if (s.route.family != generic::Family::W4a8Mma ||
                generic::w4a8_schedule_info(s.route.schedule).producers == 0) {
                continue;
            }
            if (has(s.only_formats, q) != p.w4a8_ws) {
                fail("manifest: " + generic::route_name(s.route) + " formats disagree with the " +
                     "producer-warp launch for QType " + std::to_string(n));
            }
        }
    }
}

constexpr Shape kShapes[]        = {{1024, 2048}, {5120, 5120}, {1024, 12288}};
constexpr std::int32_t kTokens[] = {1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 64, 128, 512, 2048};

// Volta (Quadro GV100, sm_70: no tensor mma.sync), where a format without a tiled tile takes the
// tiled route's CUTLASS path as schedule 0 and Q8 takes the tiles: the tiled family's coverage of
// every format and shape.
int run_volta_tiled() {
    const ScopedDeviceClass scoped(
        synthetic_device_class(0x1DBA, 7, 0, 80, 6 * kMiB, std::size_t{32} * 1024 * kMiB));
    const DeviceClass& d = device_class();
    int failures         = 0;
    std::map<std::string, int> counts;
    const auto fail = [&](const std::string& what) {
        if (++failures <= 20) std::cerr << "gv100 (" << d.id() << "): " << what << '\n';
    };
    void* const payload = reinterpret_cast<void*>(std::uintptr_t{1} << 32);
    for (const QType qtype : kFormats) {
        for (const Shape shape : kShapes) {
            quantized_weight::PatternedWeightOptions options;
            if (qtype == QType::NVFP4)
                options.weight_scale_divisor = options.input_scale_divisor = 1.0F;
            const auto host =
                quantized_weight::make_patterned_weight(qtype, shape.n, shape.k, 7U, options);
            const Weight w = host.device_weight(payload);
            if (!generic::supports(w)) continue;
            check_tiled(w, d.features,
                        std::string(generic::qtype_name(qtype)) + " " + std::to_string(shape.n) +
                            "x" + std::to_string(shape.k),
                        counts, fail);
        }
    }
    if (counts["codec_tile"] == 0 || counts["none"] == 0) {
        fail("no CUTLASS-only format or no admitted tile on Volta");
    }
    std::cout << "gv100 (" << d.id() << ", " << d.arch() << "): " << failures
              << " failures; tiled schedules:";
    for (const auto& [why, count] : counts) std::cout << " " << why << " " << count;
    std::cout << '\n';
    return failures == 0 ? 0 : 1;
}

// The summation orders: same_summation is an equivalence over every compiled route of every
// family (one order key each, summation_order), the register order holds the WarpsK == 1
// register-MMA and the staged schedules, the I8 tiles one order, and a W4A8 or R8 tile only itself.
int run_summation_orders() {
    std::vector<generic::Route> routes;
    const std::pair<generic::Family, int> families[] = {
        {generic::Family::RegisterMma, generic::rmma_schedule_count()},
        {generic::Family::W4a4Mma, generic::w4a4_schedule_count()},
        {generic::Family::TiledMma, generic::tiled_schedule_count()},
        {generic::Family::W4a8Mma, generic::w4a8_schedule_count()},
        {generic::Family::StagedMma, generic::staged_schedule_count()},
        {generic::Family::R8Mma, generic::r8_schedule_count()},
        {generic::Family::I8Mma, generic::i8_schedule_count()},
        {generic::Family::Fp8BlockMma, generic::fp8_block_schedule_count()},
        {generic::Family::Nvfp4TiledMma, generic::nvfp4_tiled_schedule_count()},
        {generic::Family::GgmlMmq, 1},
        {generic::Family::GgmlVec, generic::ggml_vec_schedule_count()},
        {generic::Family::RingMma, generic::ring_schedule_count()},
        {generic::Family::WideMma, generic::wide_schedule_count()},
    };
    for (const auto& [family, count] : families) {
        for (int i = 0; i < count; ++i) routes.push_back({family, static_cast<std::uint8_t>(i)});
    }
    int failures    = 0;
    const auto fail = [&](const std::string& what) {
        if (++failures <= 20) std::cerr << "summation orders: " << what << '\n';
    };
    const auto name = [](generic::Route r) { return generic::route_name(r); };
    for (const generic::Route a : routes) {
        if (!generic::same_summation(a, a)) fail(name(a) + " not its own order");
        for (const generic::Route b : routes) {
            const bool same = generic::same_summation(a, b);
            if (same != generic::same_summation(b, a)) {
                fail(name(a) + " / " + name(b) + " asymmetric");
            }
            if (same != (generic::summation_order(a) == generic::summation_order(b))) {
                fail(name(a) + " / " + name(b) + " differs from its order keys");
            }
            const bool one_family_kind =
                (a.family == generic::Family::I8Mma && b.family == generic::Family::I8Mma);
            if (one_family_kind && !same) fail(name(a) + " / " + name(b) + ": two I8 tiles");
            if ((a.family == generic::Family::W4a8Mma || a.family == generic::Family::R8Mma) &&
                !(a == b) && same) {
                fail(name(a) + " / " + name(b) + ": a W4A8 or R8 tile shares an order");
            }
        }
    }
    const generic::Route staged{generic::Family::StagedMma, 0};
    int register_one = 0;
    for (int i = 0; i < generic::rmma_schedule_count(); ++i) {
        const generic::Route r{generic::Family::RegisterMma, static_cast<std::uint8_t>(i)};
        if (generic::rmma_schedule_info(i).warps_k == 1 && generic::same_summation(r, staged)) {
            ++register_one;
        }
        if (generic::rmma_schedule_info(i).warps_k > 1 && generic::same_summation(r, staged)) {
            fail(name(r) + " (K split) in the staged order");
        }
    }
    if (generic::staged_schedule_count() > 0 && register_one == 0) {
        fail("no WarpsK == 1 register-MMA schedule in the staged order");
    }
    std::cout << "summation orders: " << routes.size() << " routes, " << register_one
              << " register-MMA schedules in the register order, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}

// The column tile the launch really takes (select_launch: the table's widths filtered by the config
// and shared memory the device admits) is the table's pick (core/mmq_columns.h, which the estimate
// and cost_route read unfiltered), for every format and every column count of a prefill slice.
int run_column_tiles() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "column tiles: CUDA unavailable; skipped\n";
        return 0;
    }
    const DeviceClass& d = device_class();
    int failures = 0, checked = 0;
    using ninferno::ops::ggml_mmq::Type;
    using ninferno::QType;
    // Each kernel format with its weight format: the table's format rule (work_tiles_format) is
    // the one the launch keeps.
    const std::pair<Type, QType> formats[] = {
        {Type::Q4_K, QType::GGML_Q4_K},       {Type::Q5_K, QType::GGML_Q5_K},
        {Type::Q6_K, QType::GGML_Q6_K},       {Type::IQ4_XS, QType::GGML_IQ4_XS},
        {Type::IQ3_XXS, QType::GGML_IQ3_XXS}, {Type::IQ3_S, QType::GGML_IQ3_S},
        {Type::Q4_0, QType::GGML_Q4_0},       {Type::Q4_1, QType::GGML_Q4_1},
        {Type::Q5_0, QType::GGML_Q5_0},       {Type::Q5_1, QType::GGML_Q5_1},
        {Type::IQ4_NL, QType::GGML_IQ4_NL},   {Type::Q2_K, QType::GGML_Q2_K},
        {Type::Q3_K, QType::GGML_Q3_K},       {Type::IQ2_XXS, QType::GGML_IQ2_XXS},
        {Type::IQ2_XS, QType::GGML_IQ2_XS},   {Type::IQ2_S, QType::GGML_IQ2_S},
        {Type::IQ1_S, QType::GGML_IQ1_S}};
    for (const auto& [type, qtype] : formats) {
        const bool format = ninferno::mmq_columns::work_tiles_format(qtype, d.major, d.minor);
        // The widest tile the device holds for the format: a wide product launches it, and the
        // estimate takes it from the shared memory the format's layout needs (widest_tile).
        const int launched = ninferno::ops::ggml_mmq::column_tile(type, 4096, 512, 4096);
        const int widest   = ninferno::mmq_columns::widest_tile(qtype, d.major, d.minor);
        ++checked;
        if (launched != widest && failures++ < 10) {
            std::cerr << "column tile: type " << static_cast<int>(type) << " widest " << widest
                      << " by the layout, the launch takes " << launched << '\n';
        }
        // The layout's bytes are the kernel's (mmq_get_nbytes_shared) where the MMA layout runs.
        if (d.major * 10 + d.minor >= 75) {
            if (const auto layout = ninferno::mmq_columns::sram_layout_of(qtype)) {
                for (const int j : {16, 32, 64, 80, 96, 128}) {
                    const std::size_t kernel = ninferno::ops::ggml_mmq::tile_shared_bytes(type, j);
                    const std::size_t host   = ninferno::mmq_columns::tile_shared_bytes(*layout, j);
                    ++checked;
                    if (kernel != 0 && kernel != host && failures++ < 10) {
                        std::cerr << "column tile: type " << static_cast<int>(type) << " J " << j
                                  << " kernel " << kernel << " bytes, the layout " << host << '\n';
                    }
                }
            }
        }
        // The 4096- and 12288-row grids of a dense model's linears (Qwen3-8B's o and gate: on 68
        // SMs one launch mode or the other by the width, which the launch law prices).
        for (const int rows : {4096, 12288}) {
            const ninferno::mmq_columns::LaunchFacts facts{
                rows, 4096, d.sms, d.facts.reference_clock_hz(), d.facts.dram_bytes_per_s()};
            for (int columns = 1; columns <= 512; ++columns) {
                const int picked =
                    ninferno::mmq_columns::pick(columns, d.major, d.minor, format, widest, facts);
                const int taken = ninferno::ops::ggml_mmq::column_tile(type, rows, columns, 4096);
                ++checked;
                if (taken != picked && failures++ < 10) {
                    std::cerr << "column tile: type " << static_cast<int>(type) << " rows " << rows
                              << " columns " << columns << " takes " << taken
                              << ", the table picks " << picked << '\n';
                }
            }
        }
    }
    std::cout << "column tiles: " << checked << " products on sm_" << d.major << d.minor << ", "
              << failures << " differ from the table\n";
    return failures == 0 ? 0 : 1;
}

// #298: the register-MMA kernels' compiled resources on this device (rmma_resources, the launch
// path described instead of run): a description exactly where the schedule is compiled for the
// weight's codec (rmma_refusal neither not compiled nor the codec's tile nor a format the generic
// path does not read, and K on the codec's step), with the schedule's threads, its grid over the
// call's rows and tokens, and registers the SM holds. Prints each codec's most registers and spill
// bytes over the schedules and widths a call takes.
int run_resources(bool detail) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "resources: CUDA unavailable; skipped\n";
        return 0;
    }
    int failures = 0, described = 0;
    const auto fail = [&](const std::string& what) {
        if (++failures <= 20) std::cerr << "resources: " << what << '\n';
    };
    int registers_per_sm = 65536;
    bool tensor_mma      = true;
    try {
        registers_per_sm = device_class().registers_per_sm > 0 ? device_class().registers_per_sm
                                                               : registers_per_sm;
        tensor_mma       = device_class().features.mma_tensor;
    } catch (const std::exception&) {}
    void* const payload = reinterpret_cast<void*>(std::uintptr_t{1} << 32);
    struct Most {
        int registers = 0;
        std::size_t local = 0;
        std::string where;
    };
    std::map<std::string, Most> most;
    for (const QType qtype : kFormats) {
        for (const Shape shape : {Shape{4096, 4096}, Shape{1024, 12288}}) {
            quantized_weight::PatternedWeightOptions options;
            if (qtype == QType::NVFP4)
                options.weight_scale_divisor = options.input_scale_divisor = 1.0F;
            const auto host =
                quantized_weight::make_patterned_weight(qtype, shape.n, shape.k, 7U, options);
            const Weight w = host.device_weight(payload);
            if (!generic::supports(w)) continue;
            for (int i = 0; i < generic::rmma_schedule_count(); ++i) {
                const auto why  = generic::rmma_refusal(i, w);
                const auto info = generic::rmma_schedule_info(i);
                const bool held = why != generic::ScheduleRefusal::NotCompiled &&
                                  why != generic::ScheduleRefusal::CodecTile &&
                                  why != generic::ScheduleRefusal::Format &&
                                  why != generic::ScheduleRefusal::Extent;
                for (const std::int32_t t : {1, 4, 8}) {
                    const auto r = generic::rmma_resources(i, w, generic::Epilogue::Store, t);
                    const generic::Route route{generic::Family::RegisterMma,
                                               static_cast<std::uint8_t>(i)};
                    const std::string at = std::string(generic::qtype_name(qtype)) + " " +
                                           std::to_string(shape.n) + "x" +
                                           std::to_string(shape.k) + " " +
                                           generic::route_name(route) + " T=" + std::to_string(t);
                    // Without tensor mma.sync Volta's HMMA and GEMV kernels take some held calls.
                    if (r.has_value() != held && (r || tensor_mma)) {
                        fail(at + ": described " + (r ? "yes" : "no") + ", refusal " +
                             std::string(generic::schedule_refusal_name(why)));
                        continue;
                    }
                    if (!r) continue;
                    ++described;
                    const int threads = 32 * info.warps_m * info.warps_k;
                    if (r->threads != threads || r->registers <= 0 || r->grid_x == 0 ||
                        r->grid_y == 0 || r->registers * r->threads > registers_per_sm ||
                        r->max_threads_per_block < r->threads) {
                        fail(at + ": threads " + std::to_string(r->threads) + " (schedule " +
                             std::to_string(threads) + "), registers " +
                             std::to_string(r->registers) + ", grid " + std::to_string(r->grid_x) +
                             "x" + std::to_string(r->grid_y));
                    }
                    // A slice of a fused weight describes the call's rows, not the parent's: half
                    // the rows launch fewer row blocks (the grid is the call's).
                    if (r->grid_x >= 2) {
                        const auto slice =
                            generic::rmma_resources(i, w, generic::Epilogue::Store, t, shape.n / 2);
                        if (!slice || slice->grid_x >= r->grid_x || slice->registers <= 0) {
                            fail(at + ": a half-rows slice does not launch the call's own grid");
                        }
                    }
                    if (detail) {
                        std::cout << at << ": " << r->registers << " registers, " << r->local_bytes
                                  << " B local, " << r->static_smem << " B smem, grid " << r->grid_x
                                  << "x" << r->grid_y << "x" << r->grid_z
                                  << (r->latency_variant ? ", latency" : "") << '\n';
                    }
                    Most& m = most[generic::qtype_name(qtype)];
                    if (r->registers > m.registers ||
                        (r->registers == m.registers && r->local_bytes > m.local)) {
                        m = {r->registers, r->local_bytes, at};
                    }
                    if (r->local_bytes > m.local) m.local = r->local_bytes;
                }
            }
        }
    }
    if (described == 0) fail("no register-MMA kernel described");
    // R8 (r8_resources): nothing where route_admits refuses R8 under AllowA8; where described, the
    // schedule's threads, one CTA per warps x rows of output rows, a one-dimensional grid, no
    // pre-quantized form for one token, and registers the SM holds.
    int r8_described = 0, r8_pre = 0, r8_admitted = 0;
    for (const QType qtype : kFormats) {
        const Shape shape{4096, 4096};
        quantized_weight::PatternedWeightOptions options;
        if (qtype == QType::NVFP4) options.weight_scale_divisor = options.input_scale_divisor = 1.0F;
        const auto host = quantized_weight::make_patterned_weight(qtype, shape.n, shape.k, 7U, options);
        const Weight w  = host.device_weight(payload);
        if (!generic::supports(w)) continue;
        for (int i = 0; i < generic::r8_schedule_count(); ++i) {
            const generic::Route route{generic::Family::R8Mma, static_cast<std::uint8_t>(i)};
            const bool admitted = generic::route_admits(route, w, LinearPolicy::AllowA8);
            const auto info     = generic::r8_schedule_info(i);
            r8_admitted += admitted ? 1 : 0;
            for (const std::int32_t t : {1, 2, 4, 8}) {
                const auto r = generic::r8_resources(i, w, generic::Epilogue::Store, t);
                const std::string at = std::string(generic::qtype_name(qtype)) + " " +
                                       generic::route_name(route) + " T=" + std::to_string(t);
                if (r && !admitted) {
                    fail(at + ": described although route_admits refuses it");
                    continue;
                }
                if (!r) continue;
                ++r8_described;
                r8_pre += r->prequantized ? 1 : 0;
                // The call's own rows (#298): a slice of half the rows launches half the CTAs.
                if (const auto half =
                        generic::r8_resources(i, w, generic::Epilogue::Store, t, shape.n / 2)) {
                    const unsigned ctas_half = static_cast<unsigned>(
                        (shape.n / 2 + info.warps * info.rows - 1) / (info.warps * info.rows));
                    if (half->kernel.grid_x != ctas_half) {
                        fail(at + ": slice of " + std::to_string(shape.n / 2) + " rows: grid " +
                             std::to_string(half->kernel.grid_x) + ", expected " +
                             std::to_string(ctas_half));
                    }
                }
                // The variant asked for is the one described, never the other (#298).
                if (const auto in_kernel =
                        generic::r8_resources(i, w, generic::Epilogue::Store, t, 0, false)) {
                    if (in_kernel->prequantized)
                        fail(at + ": in-kernel variant described pre-quantized");
                }
                if (const auto pre =
                        generic::r8_resources(i, w, generic::Epilogue::Store, t, 0, true)) {
                    if (!pre->prequantized)
                        fail(at + ": pre-quantized variant described in-kernel");
                } else if (r->prequantized) {
                    fail(at + ": pre-quantized variant asked for, not described");
                }
                const auto& k = r->kernel;
                const unsigned ctas = static_cast<unsigned>(
                    (shape.n + info.warps * info.rows - 1) / (info.warps * info.rows));
                if (k.threads != 32 * info.warps || k.grid_x != ctas || k.grid_y != 1 ||
                    k.grid_z != 1 || k.registers <= 0 ||
                    k.registers * k.threads > registers_per_sm || (t == 1 && r->prequantized)) {
                    fail(at + ": threads " + std::to_string(k.threads) + ", grid " +
                         std::to_string(k.grid_x) + "x" + std::to_string(k.grid_y) + "x" +
                         std::to_string(k.grid_z) + " (" + std::to_string(ctas) + " CTAs), " +
                         std::to_string(k.registers) + " registers" +
                         (r->prequantized ? ", pre-quantized" : ""));
                }
                if (detail) {
                    std::cout << at << ": " << k.registers << " registers, "
                              << k.local_bytes << " B local, " << k.dynamic_smem
                              << " B dynamic smem" << (r->prequantized ? ", pre-quantized" : "")
                              << '\n';
                }
            }
        }
    }
    // Where route_admits holds R8 for some format and schedule, some call takes it.
    if (r8_described == 0 && r8_admitted > 0) fail("no R8 kernel described");
    // The verify widths run the pre-quantized form (T = 2..kR8VerifyTokens) where a format has it.
    if (r8_admitted > 0 && r8_pre == 0) fail("no pre-quantized R8 kernel described");
    std::cout << "resources R8: " << r8_described << " described (" << r8_pre
              << " pre-quantized)\n";
    // The other families (route_resources): nothing where route_admits refuses the route under
    // AllowA8 (W4A4: AllowA4); where described, threads and registers the SM holds, a grid that
    // covers the call, dynamic shared memory one block takes, and the I8 and staged tiles at their
    // schedules' threads. Each family some format and schedule admits describes some call, at the
    // widths it serves (ggml's matrix kernel at verify and prefill-slice widths, its vector kernel
    // at decode and verify).
    std::size_t smem_optin = 0;
    try {
        smem_optin = device_class().smem_per_block_optin;
    } catch (const std::exception&) {}
    struct FamilyCount {
        generic::Family family;
        int (*count)();
        const char* name;
        std::vector<std::int32_t> widths;
        LinearPolicy policy = LinearPolicy::AllowA8;
        int admitted = 0, described = 0;
    };
    const auto one = +[] { return 1; };
    FamilyCount families[] = {
        {generic::Family::TiledMma, generic::tiled_schedule_count, "tiled", {64, 512}},
        {generic::Family::StagedMma, generic::staged_schedule_count, "staged", {64, 512}},
        {generic::Family::W4a8Mma, generic::w4a8_schedule_count, "w4a8", {64, 512}},
        {generic::Family::I8Mma, generic::i8_schedule_count, "i8", {64, 512}},
        {generic::Family::W4a4Mma,
         generic::w4a4_schedule_count,
         "w4a4",
         {64, 512},
         LinearPolicy::AllowA4},
        {generic::Family::Nvfp4TiledMma, generic::nvfp4_tiled_schedule_count, "nvfp4t", {64, 512}},
        {generic::Family::GgmlMmq, one, "mmq", {8, 64}},
        {generic::Family::GgmlVec, one, "vec", {1, 8}},
        {generic::Family::RingMma, generic::ring_schedule_count, "ring", {5, 64}},
        {generic::Family::WideMma, generic::wide_schedule_count, "wide", {64, 512}}};
    // The kFormats and BF16, which the staged tile takes alone.
    std::vector<QType> tile_formats(std::begin(kFormats), std::end(kFormats));
    tile_formats.push_back(QType::BF16);
    for (const QType qtype : tile_formats) {
        const Shape shape{4096, 4096};
        quantized_weight::PatternedWeightOptions options;
        if (qtype == QType::NVFP4) options.weight_scale_divisor = options.input_scale_divisor = 1.0F;
        quantized_weight::PackedWeight host;
        Weight w;
        if (qtype == QType::BF16) {
            // A plain BF16 matrix described at the stand-in address (the fixtures are quantized).
            w.qtype         = QType::BF16;
            w.layout        = QuantLayout::Contiguous;
            w.qdata         = payload;
            w.payload       = payload;
            w.payload_bytes = static_cast<std::size_t>(shape.n) * shape.k * 2;
            w.n = w.shape[0] = w.padded_shape[0] = shape.n;
            w.k = w.shape[1] = w.padded_shape[1] = shape.k;
            w.ndim = 2;
        } else {
            host = quantized_weight::make_patterned_weight(qtype, shape.n, shape.k, 7U, options);
            w    = host.device_weight(payload);
        }
        if (!generic::supports(w)) continue;
        for (FamilyCount& f : families) {
            for (int i = 0; i < f.count(); ++i) {
                const generic::Route route{f.family, static_cast<std::uint8_t>(i)};
                const bool admitted = generic::route_admits(route, w, f.policy);
                f.admitted += admitted ? 1 : 0;
                for (const std::int32_t t : f.widths) {
                    const auto r = generic::route_resources(route, w, generic::Epilogue::Store, t);
                    const std::string at = std::string(generic::qtype_name(qtype)) + " " +
                                           generic::route_name(route) + " T=" + std::to_string(t);
                    if (r && !admitted) {
                        fail(at + ": described although route_admits refuses it");
                        continue;
                    }
                    if (!r) continue;
                    ++f.described;
                    if (r->family != generic::family_facts(route.family)) {
                        fail(at + ": described without its family's record (family_facts)");
                    }
                    int threads = r->threads;
                    if (f.family == generic::Family::I8Mma) {
                        threads = generic::i8_schedule_info(i).threads;
                    } else if (f.family == generic::Family::StagedMma) {
                        const auto s = generic::staged_schedule_info(i);
                        threads      = 32 * s.warps_m * s.warps_n;
                    }
                    // The W4A8 tile's warps are not in its schedule facts: whole warps, and the
                    // producer-warp kernel's consumers beside its producers.
                    const int producers = f.family == generic::Family::W4a8Mma
                                              ? generic::w4a8_schedule_info(i).producers
                                              : 0;
                    if (r->threads % 32 != 0 || r->threads <= 32 * producers ||
                        r->threads != threads || r->registers <= 0 || r->grid_x == 0 ||
                        r->grid_y == 0 || r->registers * r->threads > registers_per_sm ||
                        r->max_threads_per_block < r->threads ||
                        (smem_optin > 0 && r->dynamic_smem + r->static_smem > smem_optin)) {
                        fail(at + ": threads " + std::to_string(r->threads) + " (schedule " +
                             std::to_string(threads) + "), " + std::to_string(r->registers) +
                             " registers, " + std::to_string(r->dynamic_smem) +
                             " B dynamic smem, grid " + std::to_string(r->grid_x) + "x" +
                             std::to_string(r->grid_y));
                    }
                    if (detail) {
                        std::cout << at << ": " << r->registers << " registers, " << r->local_bytes
                                  << " B local, " << r->dynamic_smem << " B dynamic smem, grid "
                                  << r->grid_x << "x" << r->grid_y << '\n';
                    }
                }
            }
        }
    }
    // ggml's kernels, the ring tile and the wide one also under SwiGLU (the gated kernels, the
    // matrix kernel's planes of both halves) and at K 5120 (the vector kernel's unrolled K):
    // described wherever admitted.
    for (const QType qtype : {QType::GGML_Q4_K, QType::GGML_Q6_K}) {
        const auto host = quantized_weight::make_patterned_weight(qtype, 4096, 5120, 7U, {});
        const Weight w  = host.device_weight(payload);
        if (!generic::supports(w)) continue;
        for (const auto family : {generic::Family::GgmlMmq, generic::Family::GgmlVec,
                                  generic::Family::RingMma, generic::Family::WideMma}) {
            const generic::Route route{family, 0};
            if (!generic::route_admits(route, w, LinearPolicy::AllowA8)) continue;
            for (const auto epilogue : {generic::Epilogue::Store, generic::Epilogue::SwiGlu}) {
                for (const std::int32_t t : {4, 8}) {
                    const auto r = generic::route_resources(route, w, epilogue, t);
                    const std::string at = std::string(generic::qtype_name(qtype)) + " 4096x5120 " +
                                           generic::route_name(route) +
                                           (epilogue == generic::Epilogue::SwiGlu ? " swiglu" : "") +
                                           " T=" + std::to_string(t);
                    if (!r || r->threads % 32 != 0 || r->registers <= 0 || r->grid_x == 0 ||
                        r->registers * r->threads > registers_per_sm) {
                        fail(at + (r ? ": implausible description" : ": admitted, not described"));
                    }
                }
            }
        }
    }
    std::cout << "resources tiles:";
    for (const FamilyCount& f : families) {
        const std::string family = f.name;
        // Volta's tiled calls of these widths run its CUTLASS copy: no tile kernel to describe.
        if (f.admitted > 0 && f.described == 0 &&
            (tensor_mma || f.family != generic::Family::TiledMma)) {
            fail("no " + family + " kernel described (" + std::to_string(f.admitted) +
                 " admitted)");
        }
        std::cout << " " << family << " " << f.described << "/" << f.admitted;
    }
    std::cout << " (described calls / admitted schedules)\n";
    std::cout << "resources (" << device_class().id() << "): " << described << " described, "
              << failures << " failures; per format the most registers and spill bytes:";
    for (const auto& [format, m] : most) {
        std::cout << " " << format << " " << m.registers << "r/" << m.local << "B";
    }
    std::cout << '\n';
    return failures == 0 ? 0 : 1;
}

int run_board(const TestBoard& b) {
    const generic::FactsBoard& f = b.facts;
    const ScopedDeviceClass scoped(synthetic_device_class(f.pci_device_id, f.major, f.minor, f.sms,
                                                          static_cast<std::size_t>(f.l2_mib * kMiB),
                                                          f.memory_gib * 1024 * kMiB));
    const DeviceClass& d = device_class();
    int failures = 0, checked = 0;
    int coverage_checked = 0;
    std::map<std::string, int> heuristic_refused; // the family's pick, refused: why, how often
    std::map<std::string, int> r8_calls;          // why a call does or does not take R8
    std::map<std::string, int> w4a8_refused;      // W4A8's schedules, per weight and policy: why
    std::map<std::string, int> tiled_refused;     // the tiled family's schedules, per weight: why
    std::map<std::string, int> staged_refused;    // the staged family's schedules, per weight: why
    std::map<std::string, int> i8_refused;        // the I8 family's schedules, per weight: why
    std::map<std::string, int> others_refused;    // W4A4, NVFP4 tiled, ggml: family and why
    std::map<std::string, int> manifest_checked;  // schedules the manifest holds or omits
    const auto fail = [&](const std::string& what) {
        if (++failures <= 20) std::cerr << b.facts.name << " (" << d.id() << "): " << what << '\n';
    };
    const generic::BuildManifest manifest = generic::build_manifest();
    check_manifest_lists(manifest, fail);
    check_compiled_lists(manifest, fail);
    // Weights are never read here: an aligned address stands in for the payload.
    void* const payload = reinterpret_cast<void*>(std::uintptr_t{1} << 32);
    for (const QType qtype : kFormats) {
        for (const Shape shape : kShapes) {
            quantized_weight::PatternedWeightOptions options;
            if (qtype == QType::NVFP4)
                options.weight_scale_divisor = options.input_scale_divisor = 1.0F;
            const auto host =
                quantized_weight::make_patterned_weight(qtype, shape.n, shape.k, 7U, options);
            const Weight w = host.device_weight(payload);
            if (!generic::supports(w)) continue;
            {
                const generic::Problem problem{qtype, LinearPolicy::A16Only, shape.n, shape.k,
                                               generic::Epilogue::Store};
                const auto c = generic::rmma_coverage(problem, w, 1, false);
                const std::string where = std::string(generic::qtype_name(qtype)) + " " +
                                          std::to_string(shape.n) + "x" + std::to_string(shape.k);
                int compiled = 0, legal = 0;
                for (const auto& s : c.schedules) {
                    const auto info = generic::rmma_schedule_info(s.schedule);
                    const generic::Route r{generic::Family::RegisterMma,
                                           static_cast<std::uint8_t>(s.schedule)};
                    const std::string at = where + " " + generic::route_name(r) + ": " +
                                           std::string(generic::schedule_refusal_name(s.refusal));
                    if (generic::route_admits(r, w, LinearPolicy::AllowA8) !=
                        (s.refusal == generic::ScheduleRefusal::None)) {
                        fail(at + ", which route_admits decides otherwise");
                    }
                    if (info.cluster > 1 && !ops::detail::kNativeNvfp4 &&
                        s.refusal != generic::ScheduleRefusal::NotCompiled) {
                        fail(at + ", a cluster schedule this build does not compile");
                    }
                    if (info.cluster > 1 && ops::detail::kNativeNvfp4 && !d.features.clusters &&
                        s.refusal != generic::ScheduleRefusal::Instruction) {
                        fail(at + ", a cluster schedule on a board without clusters");
                    }
                    const bool quad = qtype == QType::GGML_Q4_K || qtype == QType::GGML_Q6_K;
                    if (quad && info.cluster == 1 && info.m_tiles * info.n_tiles >= 16 &&
                        s.refusal != generic::ScheduleRefusal::CodecTile) {
                        fail(at + ", a large tile the ggml decoder is not compiled for");
                    }
                    compiled += s.refusal != generic::ScheduleRefusal::NotCompiled &&
                                s.refusal != generic::ScheduleRefusal::CodecTile;
                    legal += s.refusal == generic::ScheduleRefusal::None;
                }
                if (c.declared != generic::rmma_schedule_count() ||
                    static_cast<int>(c.schedules.size()) != c.declared || c.compiled != compiled ||
                    c.legal != legal || c.legal > c.compiled || c.compiled > c.declared) {
                    fail(where + ": coverage counts declared " + std::to_string(c.declared) +
                         ", compiled " + std::to_string(c.compiled) + ", legal " +
                         std::to_string(c.legal));
                }
                // A ggml high plane 4 bytes off its 16-byte boundary (a view into a packed buffer):
                // every schedule the build holds for the codec refuses it for alignment, and the
                // tiles it does not hold still count as not compiled.
                if (w.layout == QuantLayout::GgmlPlanes && w.qhigh != nullptr) {
                    Weight off = w;
                    off.qhigh  = static_cast<const char*>(w.qhigh) + 4;
                    const auto o = generic::rmma_coverage(problem, off, 1, false);
                    if (o.legal != 0 || o.compiled != c.compiled) {
                        fail(where + " qhigh +4: legal " + std::to_string(o.legal) + ", compiled " +
                             std::to_string(o.compiled) + " against " +
                             std::to_string(c.compiled));
                    }
                    for (std::size_t i = 0; i < o.schedules.size(); ++i) {
                        const auto aligned = c.schedules[i].refusal;
                        const auto refused = o.schedules[i].refusal;
                        const bool want =
                            aligned == generic::ScheduleRefusal::None
                                ? refused == generic::ScheduleRefusal::Alignment
                                : refused == aligned ||
                                      (aligned == generic::ScheduleRefusal::Extent &&
                                       refused == generic::ScheduleRefusal::Alignment);
                        const generic::Route r{generic::Family::RegisterMma,
                                               static_cast<std::uint8_t>(i)};
                        if (!want || generic::route_admits(r, off, LinearPolicy::AllowA8)) {
                            fail(where + " qhigh +4 " + generic::route_name(r) + ": " +
                                 std::string(generic::schedule_refusal_name(refused)));
                        }
                    }
                }
                // A weight of the same codec in a layout the generic path does not read: every
                // schedule refuses its format, and the compiled count stays the codec's.
                {
                    Weight bad = w;
                    bad.layout = w.layout == QuantLayout::GgmlPlanes ? QuantLayout::RowSplit
                                                                     : QuantLayout::GgmlPlanes;
                    if (!generic::supports(bad)) {
                        const auto b = generic::rmma_coverage(problem, bad, 1, false);
                        const bool all_format = std::all_of(
                            b.schedules.begin(), b.schedules.end(), [](const auto& s) {
                                return s.refusal == generic::ScheduleRefusal::Format ||
                                       s.refusal == generic::ScheduleRefusal::NotCompiled;
                            });
                        if (!all_format || b.legal != 0 || b.compiled != c.compiled) {
                            fail(where + " wrong layout: compiled " + std::to_string(b.compiled) +
                                 " against " + std::to_string(c.compiled));
                        }
                    }
                }
                // R8, per weight (#307): the schedule rule against the old one written apart
                // (the generic path reads the weight, the call's admission to R8, the ggml high
                // plane on 16 bytes); a high plane 4 bytes off refuses every schedule for
                // alignment; another layout refuses for format and keeps the compiled count.
                {
                    const generic::Problem a8{qtype, LinearPolicy::AllowA8, shape.n, shape.k,
                                              generic::Epilogue::Store};
                    const auto r8 = generic::r8_coverage(a8, w, 1);
                    const bool admitted = r8.call != generic::R8CallRefusal::NotAdmitted;
                    if (r8.family.declared != generic::r8_schedule_count() ||
                        (r8.family.compiled != 0 && r8.family.compiled != r8.family.declared) ||
                        r8.family.legal != (admitted ? r8.family.declared : 0)) {
                        fail(where + ": R8 counts declared " + std::to_string(r8.family.declared) +
                             ", compiled " + std::to_string(r8.family.compiled) + ", legal " +
                             std::to_string(r8.family.legal));
                    }
                    if (w.layout == QuantLayout::GgmlPlanes && w.qhigh != nullptr && admitted) {
                        Weight off = w;
                        off.qhigh  = static_cast<const char*>(w.qhigh) + 4;
                        const auto o = generic::r8_coverage(a8, off, 1);
                        const bool all_alignment = std::all_of(
                            o.family.schedules.begin(), o.family.schedules.end(), [](const auto& s) {
                                return s.refusal == generic::ScheduleRefusal::Alignment;
                            });
                        if (!all_alignment || o.family.compiled != r8.family.compiled) {
                            fail(where + ": R8 with the high plane 4 bytes off");
                        }
                    }
                    Weight bad = w;
                    bad.layout = w.layout == QuantLayout::GgmlPlanes ? QuantLayout::RowSplit
                                                                     : QuantLayout::GgmlPlanes;
                    if (!generic::supports(bad)) {
                        const auto b = generic::r8_coverage(a8, bad, 1);
                        const bool all_format = std::all_of(
                            b.family.schedules.begin(), b.family.schedules.end(), [](const auto& s) {
                                return s.refusal == generic::ScheduleRefusal::Format;
                            });
                        if (!all_format || b.family.compiled != r8.family.compiled) {
                            fail(where + ": R8 in a layout the generic path does not read");
                        }
                    }
                }
                // W4A8, per weight and policy (#307): route_admits decides each schedule by
                // w4a8_refusal, and agrees with the old rule written apart; an A16 call is refused
                // for its policy (or before it); the counts; a high plane 4 bytes off refuses the
                // producer-warp tiles for alignment and leaves the classic ones; another layout
                // refuses for format and keeps the compiled count.
                for (const LinearPolicy policy :
                     {LinearPolicy::A16Only, LinearPolicy::AllowA8, LinearPolicy::AllowA4}) {
                    const generic::Problem p{qtype, policy, shape.n, shape.k,
                                             generic::Epilogue::Store};
                    const auto c   = generic::w4a8_coverage(p, w, 512);
                    const auto pol = " policy=" + std::to_string(static_cast<int>(policy));
                    int legal      = 0;
                    for (const auto& s : c.schedules) {
                        const generic::Route r{generic::Family::W4a8Mma,
                                               static_cast<std::uint8_t>(s.schedule)};
                        const bool admits = generic::route_admits(r, w, policy);
                        if (s.schedule == c.heuristic &&
                            s.refusal != generic::ScheduleRefusal::None) {
                            ++w4a8_refused["pick " + std::string(generic::schedule_refusal_name(
                                                         s.refusal))];
                        }
                        ++w4a8_refused[std::string(generic::schedule_refusal_name(s.refusal))];
                        legal += s.refusal == generic::ScheduleRefusal::None;
                        if (admits != (s.refusal == generic::ScheduleRefusal::None) ||
                            admits != w4a8_old_rule(s.schedule, w, policy, d.features)) {
                            fail(where + pol + " " + generic::route_name(r) + ": " +
                                 std::string(generic::schedule_refusal_name(s.refusal)) +
                                 ", which route_admits or the old rule decides otherwise");
                        }
                        if (policy == LinearPolicy::A16Only &&
                            s.refusal != generic::ScheduleRefusal::Policy &&
                            s.refusal != generic::ScheduleRefusal::Format &&
                            s.refusal != generic::ScheduleRefusal::NotCompiled &&
                            s.refusal != generic::ScheduleRefusal::Resource) {
                            fail(where + pol + " " + generic::route_name(r) +
                                 ": an A16 call's W4A8 refusal is not its policy");
                        }
                    }
                    if (c.declared != generic::w4a8_schedule_count() || c.legal != legal ||
                        c.heuristic_refusal == generic::ScheduleRefusal::NotDeclared) {
                        fail(where + pol + ": W4A8 counts declared " + std::to_string(c.declared) +
                             ", compiled " + std::to_string(c.compiled) + ", legal " +
                             std::to_string(c.legal));
                    }
                    if (policy != LinearPolicy::AllowA8) continue;
                    if (w.layout == QuantLayout::GgmlPlanes && w.qhigh != nullptr) {
                        Weight off = w;
                        off.qhigh  = static_cast<const char*>(w.qhigh) + 4;
                        const auto o = generic::w4a8_coverage(p, off, 512);
                        for (std::size_t i = 0; i < c.schedules.size(); ++i) {
                            const bool producer =
                                generic::w4a8_schedule_info(c.schedules[i].schedule).producers > 0;
                            const auto before = c.schedules[i].refusal;
                            const auto after  = o.schedules[i].refusal;
                            const bool right =
                                producer && before == generic::ScheduleRefusal::None
                                    ? after == generic::ScheduleRefusal::Alignment
                                    : (producer || after == before);
                            if (!right) fail(where + ": W4A8 with the high plane 4 bytes off");
                        }
                        if (o.compiled != c.compiled) {
                            fail(where + ": W4A8's compiled count moved with the high plane");
                        }
                    }
                    Weight bad = w;
                    bad.layout = w.layout == QuantLayout::GgmlPlanes ? QuantLayout::RowSplit
                                                                     : QuantLayout::GgmlPlanes;
                    if (!generic::supports(bad)) {
                        const auto b = generic::w4a8_coverage(p, bad, 512);
                        const bool all_format =
                            std::all_of(b.schedules.begin(), b.schedules.end(), [](const auto& s) {
                                return s.refusal == generic::ScheduleRefusal::Format;
                            });
                        if (!all_format || b.compiled != c.compiled) {
                            fail(where + ": W4A8 in a layout the generic path does not read");
                        }
                    }
                }
                check_tiled(w, d.features, where, tiled_refused, fail);
                check_staged(w, d.features, where, staged_refused, fail);
                for (const LinearPolicy policy : {LinearPolicy::A16Only, LinearPolicy::AllowA8}) {
                    check_i8(w, policy, d.features, where, i8_refused, fail);
                }
                for (const LinearPolicy policy :
                     {LinearPolicy::A16Only, LinearPolicy::AllowA8, LinearPolicy::AllowA4}) {
                    check_others(w, policy, d.features, where, others_refused, fail);
                    check_manifest(manifest, w, policy, where, manifest_checked, fail);
                    // A ggml high plane 4 bytes off: ggml's kernels refuse it for alignment.
                    if (w.layout != QuantLayout::GgmlPlanes || w.qhigh == nullptr) continue;
                    Weight off = w;
                    off.qhigh  = static_cast<const char*>(w.qhigh) + 4;
                    for (const auto family : {generic::Family::GgmlMmq, generic::Family::GgmlVec}) {
                        if (generic::ggml_refusal(family, 0, w, policy) ==
                                generic::ScheduleRefusal::None &&
                            generic::ggml_refusal(family, 0, off, policy) !=
                                generic::ScheduleRefusal::Alignment) {
                            fail(where + ": ggml with the high plane 4 bytes off");
                        }
                    }
                }
                ++coverage_checked;
            }
            for (const LinearPolicy policy :
                 {LinearPolicy::A16Only, LinearPolicy::AllowA8, LinearPolicy::AllowA4}) {
                if (policy == LinearPolicy::AllowA4 && qtype != QType::NVFP4) continue;
                for (const generic::Epilogue epilogue :
                     {generic::Epilogue::Store, generic::Epilogue::AddResidual,
                      generic::Epilogue::SwiGlu}) {
                    const std::int32_t rows =
                        epilogue == generic::Epilogue::SwiGlu ? shape.n / 2 : shape.n;
                    const generic::Problem problem{qtype, policy, rows, shape.k, epilogue};
                    for (const std::int32_t t : kTokens) {
                        for (const bool prefill : {false, true}) {
                            if (prefill && t < 17) continue;
                            const std::string where =
                                std::string(generic::qtype_name(qtype)) + " " +
                                std::to_string(rows) + "x" + std::to_string(shape.k) +
                                " T=" + std::to_string(t) + (prefill ? " prefill" : "") +
                                " policy=" + std::to_string(static_cast<int>(policy)) +
                                " epilogue=" + std::to_string(static_cast<int>(epilogue));
                            generic::Route route;
                            try {
                                route = generic::select_route(problem, w, t, prefill);
                            } catch (const std::exception& error) {
                                fail(where + ": select_route threw: " + error.what());
                                continue;
                            }
                            ++checked;
                            const std::string name = generic::route_name(route);
                            const auto coverage =
                                generic::rmma_coverage(problem, w, t, prefill);
                            if (coverage.heuristic_refusal ==
                                generic::ScheduleRefusal::NotDeclared) {
                                fail(where + ": the register-MMA pick is no declared schedule");
                            } else if (coverage.heuristic_refusal !=
                                       generic::ScheduleRefusal::None) {
                                ++heuristic_refused[std::string(generic::schedule_refusal_name(
                                    coverage.heuristic_refusal))];
                            }
                            // R8's coverage (#307): route_admits decides each schedule by
                            // r8_refusal; a policy without A8 refuses every schedule of a format R8
                            // reads as Policy; a call that takes R8 has a schedule to run it on.
                            const auto r8 = generic::r8_coverage(problem, w, t);
                            ++r8_calls[std::string(generic::r8_call_refusal_name(r8.call))];
                            for (const auto& s : r8.family.schedules) {
                                const generic::Route r{generic::Family::R8Mma,
                                                       static_cast<std::uint8_t>(s.schedule)};
                                // The old rule, written apart from r8_refusal: the generic path
                                // reads the weight (filtered above) and the call's weight is
                                // admitted to R8 (allows_r8: r8_call_refusal's first test).
                                const bool old_rule =
                                    r8.call != generic::R8CallRefusal::NotAdmitted;
                                if (generic::route_admits(r, w, policy) != old_rule ||
                                    generic::route_admits(r, w, policy) !=
                                        (s.refusal == generic::ScheduleRefusal::None)) {
                                    fail(where + " " + generic::route_name(r) + ": " +
                                         std::string(generic::schedule_refusal_name(s.refusal)) +
                                         ", which route_admits decides otherwise");
                                }
                                if (policy == LinearPolicy::A16Only && r8.family.compiled > 0 &&
                                    s.refusal != generic::ScheduleRefusal::Policy &&
                                    s.refusal != generic::ScheduleRefusal::Format) {
                                    fail(where + " " + generic::route_name(r) +
                                         ": an A16 call's R8 refusal is not its policy");
                                }
                            }
                            if (r8.call == generic::R8CallRefusal::None && r8.family.legal == 0) {
                                fail(where + ": the call takes R8 and no R8 schedule admits it");
                            }
                            if (route.family == generic::Family::R8Mma && r8.family.legal == 0) {
                                fail(where + ": chose " + name + ", which no R8 schedule admits");
                            }
                            if (route.family == generic::Family::W4a8Mma &&
                                generic::w4a8_coverage(problem, w, t).legal == 0) {
                                fail(where + ": chose " + name + ", which no W4A8 schedule admits");
                            }
                            if (!generic::route_admits(route, w, policy)) {
                                fail(where + ": chose " + name + ", which route_admits refuses");
                            }
                            if (!has_features(d.features, generic::route_requires(route))) {
                                fail(where + ": chose " + name + ", which needs a feature " +
                                     "the board lacks");
                            }
                            if (!ops::detail::kNativeNvfp4 &&
                                (route.family == generic::Family::W4a4Mma ||
                                 route.family == generic::Family::Nvfp4TiledMma)) {
                                fail(where + ": chose " + name + ", absent from this build");
                            }
                        }
                    }
                }
            }
        }
    }
    // The staged family reads BF16 weights only, which the formats above leave out: every shape,
    // and a K off the 64-value steps (the generic path reads it, the staged tiles do not). Where
    // the BF16 MMA is native some schedule admits them.
    for (const Shape shape : {Shape{1024, 2048}, Shape{5120, 5120}, Shape{1024, 2080}}) {
        const auto host = direct_bf16_weight::make_patterned(shape.n, shape.k, 7U);
        const Weight w  = host.device_weight(payload);
        const std::string where =
            "BF16 " + std::to_string(shape.n) + "x" + std::to_string(shape.k);
        check_staged(w, d.features, where, staged_refused, fail);
        check_tiled(w, d.features, where, tiled_refused, fail);
        check_manifest(manifest, w, LinearPolicy::A16Only, where, manifest_checked, fail);
    }
    // The vector family's few-row MMA tile (Route{GgmlVec, 1}, #1162, #1189) on the substituted
    // board: described from its instance's committed facts (the "vecmma" section,
    // kernel_facts::vec_mma_facts), registers, spill and static shared memory, with 128 threads
    // and one CTA per 16 output rows (8 under SwiGLU), never this build's kernel. A board with no
    // release snapshot (sass_arch nullopt) is described with no resources.
    {
        namespace kf = generic::kernel_facts;
        const generic::Route mma{generic::Family::GgmlVec, 1};
        const std::optional<std::string> arch = kf::sass_arch();
        int mma_described                     = 0;
        // The ggml_type values the snapshot keys rows by (third_party/ggml-quants ggml.h).
        const std::pair<QType, int> kinds[] = {
            {QType::GGML_Q4_K, 12}, {QType::GGML_Q5_K, 13}, {QType::GGML_Q6_K, 14}};
        for (const auto& [qtype, ggml_type] : kinds) {
            constexpr std::int32_t kRows = 196,
                                   kK    = 5120; // 196: a last CTA of 4 rows (4 of 8 gated)
            for (const bool gated_call : {false, true}) {
                const auto host = quantized_weight::make_patterned_weight(
                    qtype, gated_call ? 2 * kRows : kRows, kK, 7U, {});
                const Weight w = host.device_weight(payload);
                if (!generic::supports(w) ||
                    !generic::route_admits(mma, w, LinearPolicy::AllowA8)) {
                    continue;
                }
                const auto epilogue =
                    gated_call ? generic::Epilogue::SwiGlu : generic::Epilogue::Store;
                const std::string at = std::string(generic::qtype_name(qtype)) +
                                       (gated_call ? " swiglu" : "") + " " +
                                       generic::route_name(mma);
                for (const std::int32_t t : {1, 8}) {
                    const auto r = generic::route_resources(mma, w, epilogue, t, kRows);
                    if (!r) {
                        fail(at + " T=" + std::to_string(t) + ": admitted, not described");
                        continue;
                    }
                    ++mma_described;
                    const unsigned per_cta = gated_call ? 8U : 16U;
                    const unsigned grid    = (kRows + per_cta - 1) / per_cta;
                    int registers          = 0;
                    std::size_t local = 0, smem = 0;
                    if (arch) {
                        const auto facts = kf::vec_mma_facts(*arch, ggml_type, gated_call);
                        if (!facts) {
                            fail(at + ": no vecmma row in the sm_" + *arch + " snapshot");
                            continue;
                        }
                        registers = facts->registers;
                        local     = facts->spill_bytes();
                        smem      = facts->static_shared_bytes;
                    }
                    if (r->registers != registers || r->local_bytes != local ||
                        r->static_smem != smem || r->threads != 128 || r->grid_x != grid ||
                        r->grid_y != 1 || (arch && registers <= 0)) {
                        fail(at + " T=" + std::to_string(t) + ": described " +
                             std::to_string(r->registers) + " regs " +
                             std::to_string(r->local_bytes) + " B local " +
                             std::to_string(r->static_smem) + " B static, " +
                             std::to_string(r->threads) + " threads, grid " +
                             std::to_string(r->grid_x) + "x" + std::to_string(r->grid_y) +
                             "; the facts " + std::to_string(registers) + " regs " +
                             std::to_string(local) + " B local " + std::to_string(smem) +
                             " B static, grid " + std::to_string(grid));
                    }
                }
            }
        }
        const bool mma_built = NINFERNO_BUILD_ARCH == 0 || NINFERNO_BUILD_ARCH >= 80;
        if (mma_built && d.features.mma_bf16_native && mma_described == 0) {
            fail("no few-row MMA tile described on a board with the native bf16 MMA");
        }
    }
    // ggml_mmq::device_supported reads the board (device_class), so a board with tensor mma.sync
    // admits some weight to the matrix kernel too.
    if (others_refused["vec none"] == 0 ||
        (d.features.mma_tensor && others_refused["mmq none"] == 0)) {
        fail("no ggml weight admitted to ggml's vector or matrix kernel");
    }
    if (manifest_checked["absent"] == 0 || manifest_checked["held"] == 0) {
        fail("the manifest held or omitted no schedule for any weight");
    }
    if (d.features.mma_bf16_native && i8_refused["none"] == 0) {
        fail("no G64 weight admitted to an I8 tile");
    }
    if (d.features.mma_bf16_native &&
        (staged_refused["none"] == 0 || staged_refused["extent"] == 0)) {
        fail("no BF16 weight admitted to a staged tile, or none refused for its K");
    }
    const auto status     = ops::route_table_status();
    const bool want_table = std::string_view(b.table) != "";
    if (status.loaded != want_table) {
        fail(std::string("route table ") + (status.loaded ? "loaded" : "not loaded") + " (" +
             status.message + "), expected " + (want_table ? b.table : "none"));
    }
    if (status.loaded && status.gpu_class != b.table) {
        fail("route table class " + status.gpu_class + ", expected the nearest board's " + b.table);
    }
    if (checked < 1000) fail("only " + std::to_string(checked) + " choices checked");
    std::cout << b.facts.name << " (" << d.id() << ", " << d.arch() << "): " << checked
              << " route choices, " << coverage_checked << " register-MMA coverages, " << failures
              << " failures; the register-MMA pick refused:";
    for (const auto& [why, count] : heuristic_refused) std::cout << " " << why << " " << count;
    std::cout << "; R8 calls:";
    for (const auto& [why, count] : r8_calls) std::cout << " " << why << " " << count;
    std::cout << "; W4A8 schedules:";
    for (const auto& [why, count] : w4a8_refused) std::cout << " " << why << " " << count;
    std::cout << "; tiled schedules:";
    for (const auto& [why, count] : tiled_refused) std::cout << " " << why << " " << count;
    std::cout << "; staged schedules:";
    for (const auto& [why, count] : staged_refused) std::cout << " " << why << " " << count;
    std::cout << "; I8 schedules:";
    for (const auto& [why, count] : i8_refused) std::cout << " " << why << " " << count;
    std::cout << "; others:";
    for (const auto& [why, count] : others_refused) std::cout << " " << why << " " << count;
    std::cout << "; manifest:";
    for (const auto& [what, count] : manifest_checked) std::cout << " " << what << " " << count;
    std::cout << '\n';
    return failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--board") {
            for (const TestBoard& b : kBoards) {
                if (std::string_view(argv[2]) == b.facts.name) return run_board(b);
            }
            std::cerr << "unknown board " << argv[2] << '\n';
            return 2;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--volta-tiled") return run_volta_tiled();
        if (argc == 2 && std::string_view(argv[1]) == "--column-tiles") return run_column_tiles();
        if (argc == 2 && std::string_view(argv[1]) == "--resources") return run_resources(false);
        if (argc == 2 && std::string_view(argv[1]) == "--resources-detail") {
            return run_resources(true);
        }
        int failed = 0;
        for (const TestBoard& b : kBoards) {
            const std::string command = std::string(argv[0]) + " --board " + b.facts.name;
            if (std::system(command.c_str()) != 0) ++failed;
        }
        if (std::system((std::string(argv[0]) + " --volta-tiled").c_str()) != 0) ++failed;
        if (std::system((std::string(argv[0]) + " --column-tiles").c_str()) != 0) ++failed;
        if (std::system((std::string(argv[0]) + " --resources").c_str()) != 0) ++failed;
        if (run_summation_orders() != 0) ++failed;
        if (failed != 0) {
            std::cerr << "route classes: " << failed << " boards failed\n";
            return 1;
        }
        std::cout << "route classes: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "route classes: " << error.what() << '\n';
        return 1;
    }
}
