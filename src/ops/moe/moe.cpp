// The generic MoE Op: validation, route choice, workspace layout and the launch sequence
// (include/ninferno/ops/moe.h, src/ops/moe/moe_internal.h).
#include "ops/moe/moe_consumer.h"
#include "ninferno/ops/moe.h"

#include "core/device.h" // CUDA_CHECK
#include "core/device_class.h"
#include "core/format_facts.h"
#include "core/ggml_frag.h"
#include "core/kernel_recording.h"
#include "core/layout.h"
#include "core/moe_w4a8_blocks.h"
#include "core/weight_walk.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/route_table.h"
#include "ninferno/ops/segmented_projection.h"
#include "ops/common/math.h"
#include "ops/common/native_nvfp4.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_select_detail.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/route_table.h"
#include "ops/host_moe/host_moe.h"
#include "ops/moe/moe_cost.h"
#include "ops/moe/moe_internal.h"
#include "ops/moe/moe_shared_gate.h"
#include "ops/moe/moe_wide_formats.h"
#include "ops/common/arch_limits.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>

namespace ninferno::ops {
namespace detail::moe {

const char* bank_refusal_name(BankRefusal why) {
    switch (why) {
    case BankRefusal::None: return "admitted";
    case BankRefusal::Policy: return "policy";
    case BankRefusal::Format: return "format";
    case BankRefusal::NativeBuild: return "native_build";
    case BankRefusal::FragCodec: return "frag_codec";
    case BankRefusal::KOrder: return "k_order";
    case BankRefusal::KGroup: return "k_group";
    case BankRefusal::Alignment: return "alignment";
    case BankRefusal::Nvfp4A4: return "nvfp4_a4";
    }
    return "unknown";
}

BankRefusal r8_bank_refusal(const Weight& w) {
    // NVFP4 experts run the build's native NVFP4 kernels where it has them (r8_expert_format).
    if (w.qtype == QType::NVFP4 && kNativeNvfp4) { return BankRefusal::NativeBuild; }
    if (!r8_expert_format(w.qtype) || !generic::r8_supports(w.qtype)) { return BankRefusal::Format; }
    // The codecs load vectors of up to 16 bytes, aligned within a bank that starts on a 16-byte
    // boundary. A ggml_frag_v1 bank has fragment-order codecs for IQ2_S, IQ3_XXS, Q4_K and Q4_0
    // (moe_r8.cuh) and stays on A16 otherwise.
    if (w.layout == QuantLayout::GgmlFrag && w.qtype != QType::GGML_IQ2_S &&
        w.qtype != QType::GGML_IQ3_XXS && w.qtype != QType::GGML_Q4_K &&
        w.qtype != QType::GGML_Q4_0) {
        return BankRefusal::FragCodec;
    }
    if (w.k_order != nullptr) { return BankRefusal::KOrder; }
    // K in whole load groups, as generic R8 (Gemma 4 26B's Q4_0 down K 704, NemotronH's 1856; a
    // ggml_frag_v1 Q4_0 row's last K/32 % 4 blocks stay natural).
    if (w.k % generic::r8_k_values(w.qtype) != 0) { return BankRefusal::KGroup; }
    if (reinterpret_cast<std::uintptr_t>(w.qdata) % 16 != 0) { return BankRefusal::Alignment; }
    return BankRefusal::None;
}

bool r8_expert_supports(const Weight& w) { return r8_bank_refusal(w) == BankRefusal::None; }

// The blocks an R8 lane of this bank loads together (GemmArgs::x_group, xq_group).
int r8_x_group(const Weight& w) { return generic::r8_k_values(w.qtype) / 32; }

// Lanes per row of an R8 warp on this bank (GemmArgs::r8_lanes): the fewest of 8, 16, 32 that
// cover the row's loads at three a lane (K / 32 blocks over the blocks one codec load holds: two
// for Q4_K and Q5_K, four for Q6_K and Q3_K, one otherwise). Only the speed depends on it
// (moe_r8.cuh).
int r8_lanes(const Weight& w) {
    int per_load = 1;
    switch (w.qtype) {
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
        per_load = 2;
        break;
    case QType::GGML_Q6_K:
    case QType::GGML_Q3_K:
        per_load = 4;
        break;
    default:
        break;
    }
    // Up to three loads a lane: fewer lanes per row keep more rows in flight per warp, and a
    // short row spread one load a lane over 32 lanes left most of the warp's loads empty (RTX
    // 5090, T = 1: Gemma 4 26B Q4_0 down K 704 (22 loads) 14.0 us on 32 lanes, 11.5 on 8;
    // Qwen3.6-35B Q4_K gate/up K 2048 (32 loads) 13.5 on 32, 11.5 on 16; rows of 58..90 loads
    // fastest on 32).
    const auto loads = static_cast<std::int64_t>(w.k) / 32 / per_load;
    return loads <= 24 ? 8 : loads <= 48 ? 16 : 32;
}

void launch_r8_gemm(generic::WeightCodec codec, bool frag, Stage stage, int schedule, int slots,
                    const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    if (launch_r8_gemm_iq2(codec, frag, stage, schedule, slots, args, grid, stream) ||
        launch_r8_gemm_iq3(codec, frag, stage, schedule, slots, args, grid, stream) ||
        launch_r8_gemm_kquant(codec, frag, stage, schedule, slots, args, grid, stream) ||
        launch_r8_gemm_ggml4(codec, frag, stage, schedule, slots, args, grid, stream) ||
        launch_r8_gemm_native(codec, frag, stage, schedule, slots, args, grid, stream)) {
        return;
    }
    throw std::invalid_argument("moe: no grouped R8 kernel for this expert format");
}

namespace {

// The route choices tests compare against their alternatives (set_mx8, set_fused_combine,
// set_staged_router).
std::atomic<bool> g_mx8{true};
std::atomic<bool> g_fused_combine{true};
std::atomic<int> g_mx8_wide_slots{kMoeMx8WideSlots};
std::atomic<bool> g_staged_router{true};
std::atomic<int> g_w4a8_ctas{-1}; // a sweep's (set_w4a8_ctas)

} // namespace

// Programmatic dependent launches through a decode layer's MoE chain, wherever the pass allows
// them (MoeConfig::pdl). A layer with a shared expert gained first (RTX 5090, C=1: Nemotron
// 3.5 +1.7 %); one without lost before the one-launch Gemma 4 attention (gpt-oss-20b -0.4 %,
// Gemma 4 26B -1.0 %) and gains since (A B B A: Gemma 4 26B C=1 +0.9 %, C=4 +1.2 %;
// gpt-oss-20b +0.9 %, +0.6 %). (Nemotron's
// warm-up failure with it was the decode graph's egress copy queued ahead of the token mask
// release on the copy engine, which the egress copy by kernel removed: ops::copy_to_pinned_host.)

void launch_gemm(generic::WeightCodec codec, bool frag, Stage stage, int schedule,
                 const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    if (frag) {
        switch (codec) {
        case generic::WeightCodec::GgmlQ40:
            return launch_gemm_ggml_q40_frag(stage, schedule, args, grid, stream);
        case generic::WeightCodec::GgmlQ4K:
            return launch_gemm_ggml_q4k_frag(stage, schedule, args, grid, stream);
        case generic::WeightCodec::GgmlIq3Xxs:
            return launch_gemm_ggml_iq3xxs_frag(stage, schedule, args, grid, stream);
        case generic::WeightCodec::GgmlIq2S:
            return launch_gemm_ggml_iq2s_frag(stage, schedule, args, grid, stream);
        default:
            throw std::invalid_argument("moe: no ggml_frag_v1 grouped kernel for this format");
        }
    }
    switch (codec) {
    case generic::WeightCodec::Bf16:
        return launch_gemm_bf16(stage, schedule, args, grid, stream);
    case generic::WeightCodec::Fp8:
        return launch_gemm_fp8(stage, schedule, args, grid, stream);
    case generic::WeightCodec::Nvfp4:
        return launch_gemm_nvfp4(stage, schedule, args, grid, stream);
    case generic::WeightCodec::Mxfp4:
        return launch_gemm_mxfp4(stage, schedule, args, grid, stream);
    case generic::WeightCodec::Q4:
        return launch_gemm_q4(stage, schedule, args, grid, stream);
    case generic::WeightCodec::Q5:
        return launch_gemm_q5(stage, schedule, args, grid, stream);
    case generic::WeightCodec::Q6:
        return launch_gemm_q6(stage, schedule, args, grid, stream);
    case generic::WeightCodec::Q8:
        return launch_gemm_q8(stage, schedule, args, grid, stream);
    case generic::WeightCodec::Fp8RowF32:
        return launch_gemm_fp8_row_f32(stage, schedule, args, grid, stream);
    case generic::WeightCodec::Fp8B128:
        return launch_gemm_fp8_b128(stage, schedule, args, grid, stream);
    case generic::WeightCodec::U4Zp:
        return launch_gemm_u4zp(stage, schedule, args, grid, stream);
    case generic::WeightCodec::U4ZpG32:
        return launch_gemm_u4zp_g32(stage, schedule, args, grid, stream);
    case generic::WeightCodec::U4ZpG64:
        return launch_gemm_u4zp_g64(stage, schedule, args, grid, stream);
    case generic::WeightCodec::Q3G128:
    case generic::WeightCodec::Q3G64:
        throw std::invalid_argument("moe: no grouped kernel for 3-bit groupwise experts");
    case generic::WeightCodec::GgmlQ4K:
        return launch_gemm_ggml_q4k(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlQ5K:
        return launch_gemm_ggml_q5k(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlQ6K:
        return launch_gemm_ggml_q6k(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlQ3K:
        return launch_gemm_ggml_q3k(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlQ2K:
        return launch_gemm_ggml_q2k(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlIq4Xs:
        return launch_gemm_ggml_iq4xs(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlIq3Xxs:
        return launch_gemm_ggml_iq3xxs(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlIq3S:
        return launch_gemm_ggml_iq3s(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlQ40:
        return launch_gemm_ggml_q40(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlQ41:
        return launch_gemm_ggml_q41(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlQ50:
        return launch_gemm_ggml_q50(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlQ51:
        return launch_gemm_ggml_q51(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlIq4Nl:
        return launch_gemm_ggml_iq4nl(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlIq2Xxs:
        return launch_gemm_ggml_iq2xxs(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlIq2Xs:
        return launch_gemm_ggml_iq2xs(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlIq2S:
        return launch_gemm_ggml_iq2s(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlIq1S:
        return launch_gemm_ggml_iq1s(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlIq1M:
        return launch_gemm_ggml_iq1m(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlTq10:
        return launch_gemm_ggml_tq10(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlTq20:
        return launch_gemm_ggml_tq20(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlQ10:
        return launch_gemm_ggml_q10(stage, schedule, args, grid, stream);
    case generic::WeightCodec::GgmlQ20:
        return launch_gemm_ggml_q20(stage, schedule, args, grid, stream);
    }
    throw std::invalid_argument("moe: unknown weight codec");
}

namespace {

[[noreturn]] void fail(const std::string& what) { throw std::invalid_argument("moe: " + what); }

bool present(const Weight& w) { return w.qdata != nullptr; }

// Whether the gate and up rows are banks of their own (MoeWeights::up).
bool halves(const MoeWeights& w) { return present(w.up); }

// The formats with a half stage (Stage::Half): those a GGUF's tensors come in.
bool half_format(QType q) { return ggml_block_values(q) != 0 || q == QType::Q8_G32_FP16; }

// The layer's geometry, read off (and checked against) its weights.
struct Geometry {
    // input: the gate/up bank's K, hidden or a zero-padded width above it (moe.h).
    std::int32_t experts = 0, hidden = 0, input = 0, inter = 0, shared_inter = 0;
    bool shared = false, shared_gate = false;
};

bool is_frag(const Weight& w) { return w.layout == QuantLayout::GgmlFrag; }

// A ggml_frag_v1 bank as the generic path's checks see it: its published layout (the planes,
// K and alignment are the same; only the order of each row's code bytes differs).
Weight published_view(const Weight& w) {
    Weight out = w;
    if (is_frag(w)) { out.layout = ggml_published_layout(w.qtype); }
    return out;
}

void require_weight(const Weight& w, const char* name, bool expert_bank) {
    // The grouped kernels read the input in its natural column order.
    if (w.k_order != nullptr) {
        fail(std::string(name) + ": a weight stored in another column order (act-order) has no "
                                 "grouped MoE route");
    }
    if (is_frag(w) && (!expert_bank || !ggml_frag_format(w.qtype))) {
        fail(std::string(name) + ": ggml_frag_v1 is read only for the routed experts' gate_up and "
                                 "down banks of ggml_q4_0, ggml_q4_k, ggml_iq3_xxs, ggml_iq2_s");
    }
    const Weight published = published_view(w);
    if (!generic::supports(published) ||
        !generic::route_admits(generic::Route{generic::Family::RegisterMma, 0}, published,
                               LinearPolicy::A16Only)) {
        fail(std::string(name) + ": format, layout, K or alignment the grouped kernel cannot read");
    }
}

void require_vector(const Tensor& t, std::int64_t n, const char* name, bool fp32_only) {
    if (t.data == nullptr) { return; }
    const bool type_ok = t.dtype == DType::FP32 || (!fp32_only && t.dtype == DType::BF16);
    if (!type_ok || !t.is_contiguous() || t.numel() != n) {
        fail(std::string(name) + " must be a contiguous " + (fp32_only ? "FP32" : "FP32/BF16") +
             " [" + std::to_string(n) + "]");
    }
}

Geometry validate(const MoeWeights& w, const MoeConfig& c) {
    Geometry g;
    if (!present(w.router) || !present(w.gate_up) || !present(w.down)) {
        fail("router, gate_up and down are required");
    }
    g.experts = w.router.n;
    g.hidden  = w.router.k;
    if (g.experts < 1 || g.experts > kMaxExperts) {
        fail("expert count " + std::to_string(g.experts) + " outside [1, 1024]");
    }
    if (c.top_k < 1 || c.top_k > std::min(g.experts, kMaxTopK)) {
        fail("top_k " + std::to_string(c.top_k) + " outside [1, min(E, 32)]");
    }
    const bool gated = c.activation != MoeActivation::Relu2;
    const int sets   = gated && !halves(w) ? 2 : 1;
    if (halves(w) &&
        (!gated || w.up.n != w.gate_up.n || w.up.k != w.gate_up.k || !half_format(w.up.qtype) ||
         !half_format(w.gate_up.qtype) || w.gate_up_bias.data != nullptr ||
         c.gate_up_layout != MoeGateUpLayout::Concatenated)) {
        fail("up is the second half of a gated bank: [E * F, K] as the gate rows in gate_up, both "
             "in formats of GGUF tensors, without expert biases");
    }
    if ((w.gate_up_experts != nullptr && halves(w)) != (w.up_experts != nullptr)) {
        fail("up_experts goes with up and the other relocation tables");
    }
    if (w.gate_up.n % (sets * g.experts) != 0 || w.gate_up.k < g.hidden) {
        fail(gated ? "gate_up must be [E * 2F, K >= H]"
                   : "a non-gated gate_up must be [E * F, K >= H]");
    }
    g.input = w.gate_up.k;
    g.inter = w.gate_up.n / (sets * g.experts);
    if (w.down.n != g.experts * g.hidden || w.down.k != g.inter) { fail("down must be [E * H, F]"); }
    if (g.hidden % 8 != 0 || g.input % 8 != 0 || g.inter % 8 != 0) {
        fail("H, the gate/up K and F must be multiples of 8");
    }
    require_weight(w.router, "router", false);
    require_weight(w.gate_up, "gate_up", true);
    if (halves(w)) { require_weight(w.up, "up", true); }
    require_weight(w.down, "down", true);
    require_vector(w.router_bias, g.experts, "router_bias", false);
    require_vector(w.selection_bias, g.experts, "selection_bias", true);
    require_vector(w.expert_scale, g.experts, "expert_scale", true);
    require_vector(w.gate_up_bias, static_cast<std::int64_t>(w.gate_up.n), "gate_up_bias", false);
    require_vector(w.down_bias, static_cast<std::int64_t>(w.down.n), "down_bias", false);
    g.shared = present(w.shared_gate_up);
    if (g.shared != present(w.shared_down)) { fail("shared_gate_up and shared_down go together"); }
    const bool apart = present(w.shared_up); // gate and up in two formats
    if (apart && !(g.shared && gated)) { fail("shared_up goes with a gated shared expert"); }
    if (g.shared) {
        const int stacked = apart || !gated ? 1 : 2;
        if (w.shared_gate_up.k != g.hidden || w.shared_gate_up.n % stacked != 0 ||
            w.shared_down.n != g.hidden || w.shared_down.k != w.shared_gate_up.n / stacked) {
            fail(gated ? "shared expert must be gate_up [2Fs, H] and down [H, Fs]"
                       : "a non-gated shared expert must be up [Fs, H] and down [H, Fs]");
        }
        if (apart && (w.shared_up.n != w.shared_gate_up.n || w.shared_up.k != g.hidden ||
                      !generic::supports(w.shared_up) || w.shared_up.k_order != nullptr)) {
            fail("shared_up must be [Fs, H] as the gate rows, in a format the generic path reads");
        }
        if (c.activation != MoeActivation::SwiGlu && c.activation != MoeActivation::Relu2) {
            fail("a shared expert needs SwiGlu or Relu2");
        }
        if (!generic::supports(w.shared_gate_up) || !generic::supports(w.shared_down) ||
            w.shared_gate_up.k_order != nullptr || w.shared_down.k_order != nullptr) {
            fail("shared expert format the generic path cannot read");
        }
        g.shared_inter = w.shared_gate_up.n / stacked;
        g.shared_gate  = present(w.shared_gate);
        if (g.shared_gate &&
            (w.shared_gate.n != 1 || w.shared_gate.k != g.hidden || !generic::supports(w.shared_gate) ||
             w.shared_gate.k_order != nullptr)) {
            fail("shared_gate must be [1, H]");
        }
    } else if (present(w.shared_gate)) {
        fail("shared_gate without a shared expert");
    }
    if (c.activation == MoeActivation::ClampedSwiGlu && !(c.limit > 0.0F)) {
        fail("ClampedSwiGlu needs a positive limit");
    }
    if (!(c.relu2_clamp >= 0.0F) ||
        (c.relu2_clamp > 0.0F && c.activation != MoeActivation::Relu2)) {
        fail("relu2_clamp is a non-negative soft cap of the Relu2 activation only");
    }
    if (c.activation == MoeActivation::Situ && !(c.alpha > 0.0F && c.limit > 0.0F)) {
        fail("Situ needs positive gate and up caps (alpha, limit)");
    }
    return g;
}

// Route choice. Decode and verify calls stream weights with K split across warps while an expert
// has few slots; the prefill profile's calls of 17 tokens or more take one WarpsK == 1 schedule, so
// a token's bytes do not depend on the call.

constexpr int kWideSplit8      = 7; // 1 x 8 warps, 16 rows x 32 columns
constexpr int kWideSplit4      = 8; // 1 x 4 warps, 16 rows x 32 columns

// The invariant route profile (prefill_routes.h): the streaming K split of every stage at every T,
// on tiles of 32 columns where the experts of a call have the rows for them (`wide`: wide_call) and
// of eight elsewhere; the router, which every token reads, on those of 32 from nine tokens on. The
// order of the additions depends on WarpsK alone, so both give a token the same bytes. A tile
// multiplies all its columns: of 32, with the two or three rows an expert has in a round of eight
// requests with three drafts, the experts of Qwen3.6 35B UD-IQ3_XXS took 39 of a round's 47 ms on
// an RTX 5070 Ti (DECISIONS 311).
MoePlan invariant_plan(const Geometry& g, std::int32_t tokens, bool wide) {
    const auto tile = [&](int schedule, bool columns) {
        if (!columns) { return schedule; }
        return schedule == 0 ? kWideSplit8 : schedule == 1 ? kWideSplit4 : kPrefillSchedule;
    };
    MoePlan p;
    p.router_schedule  = tile(streaming_schedule(g.hidden), tokens > 8);
    p.gate_up_schedule = tile(streaming_schedule(g.input), wide);
    p.down_schedule    = tile(streaming_schedule(g.inter), wide);
    p.job_columns      = 8;
    for (const int s : {p.gate_up_schedule, p.down_schedule}) {
        p.job_columns = std::max(p.job_columns, schedule_info(s).tokens_per_cta());
    }
    return p;
}

// Whether a step of the register MMA's K loop takes twice the instructions or more on a build
// without BF16 MMAs (below sm_80) that it takes on one with them: the formats whose weights become
// floats by an exponent, a zero point or a table of levels, and the one-bit ones (the kernel facts
// of sm_75 and sm_86, instructions per 128 values: FP8 1631 and 280, BF16 708 and 200, MXFP4 982
// and 484, IQ4_XS 956 and 425; every other format 1.3 to 1.7 times).
bool long_step_without_bf16(QType format) {
    switch (format) {
    case QType::BF16:
    case QType::FP8_E4M3FN_ROW_BF16:
    case QType::FP8_E4M3FN_ROW_F32:
    case QType::FP8_E4M3FN_B128_F32:
    case QType::NVFP4:
    case QType::MXFP4:
    case QType::U4_G128_ZP_FP16:
    case QType::U4_G64_ZP_FP16:
    case QType::U4_G32_ZP_FP16:
    case QType::GGML_IQ4_NL:
    case QType::GGML_IQ4_XS:
    case QType::GGML_Q1_0:
    case QType::GGML_TQ2_0:
    case QType::GGML_IQ1_S:
    case QType::GGML_IQ1_M:
        return true;
    default:
        return false;
    }
}

// The down stage's streaming schedule outside the invariant profile: by the steps of the K loop, a
// long one counted twice. Volta's register MMA runs on FP32 FMAs, a step there is arithmetic before
// it is a round trip, and the split stays by K (GV100: 1 x 8 leads by 8 % at FP8 and K = 1024).
int down_schedule_of(const MoeWeights& w, const Geometry& g) {
    if (!build_features().mma_tensor) { return streaming_schedule(g.inter); }
    const std::int64_t step  = generic::rmma_step_values(w.down.qtype, g.inter);
    const std::int64_t steps = (g.inter + step - 1) / step;
    const bool twice = !build_features().mma_bf16_native && long_step_without_bf16(w.down.qtype);
    return down_streaming_schedule(twice ? 2 * steps : steps);
}

// Whether a call takes the tiles of kJobColumns slots: a prefill call from the band edge, so that
// every width of it does, and one of the speed profile where its experts have the slots for them
// (a call of fewer tokens fills no tile, whatever the experts it goes to).
bool wide_call(const MoeWeights& w, const Geometry& g, std::int32_t top_k, std::int32_t tokens,
               bool prefill) {
    if (prefill) { return tokens >= kMoeBandEdgeTokens; }
    return tokens >= kJobColumns && static_cast<double>(tokens) * top_k >
                                        narrow_mean_slots(expert_bytes_per_weight(w)) * g.experts;
}

MoePlan plan_for(const MoeWeights& w, const Geometry& g, bool wide) {
    MoePlan p;
    if (wide) {
        p.router_schedule = p.gate_up_schedule = p.down_schedule = kPrefillSchedule;
        p.job_columns = kJobColumns;
    } else {
        p.router_schedule  = streaming_schedule(g.hidden);
        p.gate_up_schedule = streaming_schedule(g.input);
        p.down_schedule    = down_schedule_of(w, g);
        p.job_columns      = 8; // every streaming schedule covers eight columns
    }
    return p;
}

struct Workspace {
    Tensor logits, ids, weights, packed_token, slot_of, job_expert, job_begin, job_count, job_total,
        mid, y, shared_mid, shared_out, shared_gate, padded_x;
    // MoePlan::volta_hmma: x as f16 rows (launch_volta_x_f16); `mid` then holds f16 halves.
    Tensor x_h;
    // MoePlan::w4a8: the quantized x ([T] rows) and intermediate ([T * top_k] slot rows).
    Tensor x_codes, x_scales, x_sums, mid_codes, mid_scales, mid_sums;
    // The call's last-block tickets (#882), the fused combine's run tickets (combine_ticket_count;
    // empty: none). They were device globals, shared by every engine's MoE on the GPU: two grids in
    // flight on one counter could elect a last CTA early.
    Tensor tickets;
    // MoePlan::fp16_gate_up, fp16_down: x and `mid` in FP16, a power of two a token.
    // That of `mid` takes its place, in rows of whole superblocks (mid_row).
    Tensor x_fp16, x_fp16_scales, mid_fp16_scales;
};

// The fused combine's run tickets a layer may take: one per CTA column of an R8 down stage at the
// fewest rows a CTA holds (32 lanes a row), at most kCombineTickets (r8_down_fuses_combine); none
// with a shared expert, which keeps the separate combine. Geometry only, so every plan's
// workspace bound holds them.
std::int32_t combine_ticket_count(const Geometry& g) {
    if (g.shared) { return 0; }
    int rows = r8_schedule_info(0).rows_per_cta();
    for (int s = 1; s < r8_schedule_count(); ++s) {
        rows = std::min(rows, r8_schedule_info(s).rows_per_cta());
    }
    return static_cast<std::int32_t>(std::min<std::int64_t>(
        kCombineTickets, (static_cast<std::int64_t>(g.hidden) + rows - 1) / rows));
}

// The router's CTAs quantize x for an R8 gate/up (GemmArgs::xq): the stage's one source of it, a
// zero-padded bank's too (the quantizer writes the zero blocks past the router's width).
// FUSION-SITE: moe_router_quantize_x
bool router_quantizes_x(const MoePlan& p) { return p.gate_up_r8 >= 0; }

// The kernel that computes a call's router logits (run, step 1). The SIMT router: a BF16 router
// at decode and verify widths outside the invariant profile (whose router streams with the K split
// of every width) and outside a token-invariant plan (the prefill schedule); the choice does not
// depend on the hidden size: a token's logits are the same at every T <= kRouterSimtMaxTokens.
// Volta's HMMA plan takes a BF16 router on the tensor cores too (the register MMA there runs on
// the emulation: gpt-oss-20b prefill, 9.3 % of the V100's GPU time, 572 us a 1024-token chunk),
// where the router does not quantize x; anything else runs on the register MMA.
MoeRouterKernel router_kernel(const MoeWeights& w, const Geometry& g, const MoePlan& p,
                              std::int32_t tokens) {
    const bool bf16 = generic::codec_of(w.router) == generic::WeightCodec::Bf16;
    if (tokens <= kRouterSimtMaxTokens && bf16 && !invariant_routes_active() &&
        p.router_schedule != kPrefillSchedule) {
        return MoeRouterKernel::Simt;
    }
    if (p.volta_hmma && !router_quantizes_x(p) && bf16 && g.hidden % 64 == 0) {
        return MoeRouterKernel::VoltaHmma;
    }
    return MoeRouterKernel::RegisterMma;
}

// The tile of a wide plan's router: the fewest columns (8, 32 or 64) whose grid takes at most half
// the SMs (decision 342). A CTA multiplies every column of its tile, and a router has few rows: at
// 44 tokens and 256 experts the 64 columns made four CTAs on the 128 SMs of an RTX 4090, 20 columns
// of each empty. The three tiles sum in one order (WarpsK 1), so a token's logits do not depend on
// the choice.
int router_tile(const Geometry& g, int schedule, std::int32_t tokens) {
    if (schedule != kPrefillSchedule) { return schedule; }
    for (const int narrow : {3, 4}) {
        const auto s = schedule_info(narrow);
        if (2 * div_up(g.experts, s.rows_per_cta()) * div_up(tokens, s.tokens_per_cta()) <=
            device_class().sms) {
            return narrow;
        }
    }
    return schedule;
}

// A row of the FP16 tile's copy of an activation of `k` values: whole superblocks of 256.
std::int32_t fp16_row(std::int32_t k) { return (k + 255) / 256 * 256; }

// The stride of the intermediate's rows.
std::int32_t mid_row(const Geometry& g, const MoePlan& p) {
    return p.fp16_down && !p.w4a8_down ? fp16_row(g.inter) : g.inter;
}

template <class Arena>
Workspace allocate(Arena& arena, const Geometry& g, const MoeConfig& c, std::int32_t tokens,
                   const MoePlan& p) {
    Workspace w;
    const std::int32_t a    = tokens * c.top_k;
    const std::int32_t jobs = max_jobs(a, g.experts, p.job_columns);
    w.logits                = arena.alloc(DType::FP32, {g.experts, tokens});
    w.ids                   = arena.alloc(DType::I32, {a});
    w.weights               = arena.alloc(DType::FP32, {a});
    w.packed_token          = arena.alloc(DType::I32, {a});
    w.slot_of               = arena.alloc(DType::I32, {a});
    w.job_expert            = arena.alloc(DType::I32, {jobs});
    w.job_begin             = arena.alloc(DType::I32, {jobs});
    w.job_count             = arena.alloc(DType::I32, {jobs});
    w.job_total             = arena.alloc(DType::I32, {1});
    w.mid                   = arena.alloc(DType::BF16, {mid_row(g, p), a});
    w.y                     = arena.alloc(DType::BF16, {g.hidden, a});
    // Volta's HMMA stages read x through the f16 pre-pass, which writes the padding zeros itself,
    // and an R8 gate/up the router's quantized rows.
    if (g.input != g.hidden && !p.volta_hmma && !router_quantizes_x(p)) {
        w.padded_x = arena.alloc(DType::BF16, {g.input, tokens});
    }
    if (p.volta_hmma) { w.x_h = arena.alloc(DType::FP16, {g.input, tokens}); }
    if (p.w4a8_gate_up || router_quantizes_x(p)) {
        // x at the zero-padded bank's K (g.input): the quantizer writes the tail as zeros (an R8
        // gate/up's x, quantized by the router, takes the same rows).
        const std::int32_t lh = moe_w4a8_ld(g.input);
        w.x_codes    = arena.alloc(DType::I8, {lh, tokens});
        w.x_scales   = arena.alloc(DType::FP32, {lh / 32, tokens});
        w.x_sums     = arena.alloc(DType::FP32, {lh / 32, tokens});
    }
    if (p.w4a8_down) {
        const std::int32_t li = moe_w4a8_ld(g.inter);
        w.mid_codes  = arena.alloc(DType::I8, {li, a});
        w.mid_scales = arena.alloc(DType::FP32, {li / 32, a});
        w.mid_sums   = arena.alloc(DType::FP32, {li / 32, a});
    }
    if (g.shared) {
        w.shared_mid = arena.alloc(DType::BF16, {g.shared_inter, tokens});
        w.shared_out = arena.alloc(DType::BF16, {g.hidden, tokens});
        if (g.shared_gate) { w.shared_gate = arena.alloc(DType::BF16, {1, tokens}); }
    }
    if (p.fp16_gate_up && !p.w4a8_gate_up) {
        w.x_fp16        = arena.alloc(DType::FP16, {fp16_row(g.input), tokens});
        w.x_fp16_scales = arena.alloc(DType::FP32, {tokens});
    }
    if (p.fp16_down && !p.w4a8_down) { w.mid_fp16_scales = arena.alloc(DType::FP32, {a}); }
    // Last, so the buffers above keep their offsets.
    if (const std::int32_t n = combine_ticket_count(g); n > 0) {
        w.tickets = arena.alloc(DType::I32, {n});
    }
    return w;
}

// Whether a call admits its misses into the layer's device cache: a decode's round at any width,
// for the next one routes to most of the same experts; a prompt's where it is short.
bool call_admits(const MoeDeviceCache& cache, int assignments) {
    return !cache.lent && (!prefill_routes_active() || assignments <= cache.admit_assignments);
}

// What a staged copy of `w`'s experts reads of the layer: its tables, its cache and an expert's
// planes. Whether each plane is whole 16-byte chunks, which the copies move.
bool stage_layer(StageArgs& s, const MoeWeights& w, int experts) {
    const MoeExpertSlot slot = moe_expert_slot(w, experts);
    bool whole               = true;
    s.slot_bytes             = slot.bytes;
    s.planes                 = halves(w) ? kExpertPlanes : 6;
    for (std::size_t q = 0; q < slot.plane.size(); ++q) {
        whole       = whole && slot.plane[q] % 16 == 0;
        s.at[q]     = slot.at[q];
        s.chunks[q] = static_cast<std::int64_t>(slot.plane[q] / 16);
        s.chunks_per_expert += s.chunks[q];
    }
    s.experts     = experts;
    s.tables[0]   = w.gate_up_experts;
    s.tables[1]   = w.down_experts;
    s.tables[2]   = w.up_experts;
    s.arena_begin = w.held_begin;
    s.arena_end   = w.held_end;
    if (w.device_cache != nullptr) { s.cache = *w.device_cache; }
    return whole;
}

generic::GemmArgs weight_args(const Weight& w) {
    // The generic path's own argument builder, over a one-token dummy call: only the weight
    // planes and K are read by the grouped kernel.
    generic::GemmArgs a;
    a.k      = w.k;
    a.codes  = static_cast<const std::uint8_t*>(w.qdata);
    a.high   = static_cast<const std::uint8_t*>(w.qhigh);
    a.scales = static_cast<const std::uint8_t*>(w.scales);
    switch (w.qtype) {
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
        a.groups_per_row = w.padded_shape[1] / 64;
        break;
    case QType::Q8_G32_FP16:
        a.groups_per_row = w.padded_shape[1] / 32;
        break;
    case QType::FP8_E4M3FN_B128_F32:
        a.scale_tiles = (w.k + 127) / 128;
        break;
    case QType::U4_G128_ZP_FP16:
    case QType::U4_G32_ZP_FP16:
    case QType::U4_G64_ZP_FP16:
        a.groups_per_row = w.k / static_cast<int>(u4_zp_group(w.qtype));
        break;
    case QType::Q3_G128_FP16:
    case QType::Q3_G64_FP16:
        a.groups_per_row = w.padded_shape[1] / static_cast<int>(q3_group(w.qtype));
        break;
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
    case QType::GGML_Q6_K:
    case QType::GGML_Q3_K:
    case QType::GGML_Q2_K:
    case QType::GGML_IQ4_XS:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_Q4_0:
    case QType::GGML_Q4_1:
    case QType::GGML_Q5_0:
    case QType::GGML_Q5_1:
    case QType::GGML_IQ4_NL:
    case QType::GGML_IQ2_XXS:
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ2_S:
    case QType::GGML_IQ1_S:
    case QType::GGML_IQ1_M:
    case QType::GGML_TQ1_0:
    case QType::GGML_TQ2_0:
    case QType::GGML_Q1_0:
    case QType::GGML_Q2_0:
        a.groups_per_row = w.k / static_cast<int>(ggml_block_values(w.qtype));
        break;
    case QType::NVFP4:
        a.scale_tiles     = w.k / 64;
        a.inverse_divisor = 1.0F / w.weight_scale_divisor;
        if (w.weight_divisors != nullptr && w.weight_divisor_rows > 0 &&
            w.weight_divisor_rows < w.n) {
            a.divisors     = static_cast<const float*>(w.weight_divisors);
            a.divisor_rows = w.weight_divisor_rows;
        }
        break;
    default:
        break;
    }
    return a;
}

unsigned blocks(std::int64_t n, std::int64_t per) { return static_cast<unsigned>(div_up(n, per)); }

// Whether an expert bank may take the grouped W4A8 (MoePlan::w4a8_gate_up / w4a8_down, whatever T:
// w4a8_bank_refusal): an A8 expert policy and a format the int8 tile decodes (a ggml_frag_v1 bank:
// each format with a map, moe_w4a8_frag.cu).
// A fragment-ordered bank takes the grouped W4A8 only for the formats ggml_frag_w4a8 names
// (core/ggml_frag.h: Q4_0, Q4_K).
bool w4a8_frag_admits(QType qtype) { return ggml_frag_w4a8(qtype); }

// NVFP4 banks take it under a policy that allows A8 and, where the build has the W4A4 kernels
// (sm_120a), not A4 (generic::nvfp4_prefill_a8_policy): an A4 expert policy (either bank recorded
// for A4, moe_policy) keeps both banks on the A16 register MMA there as before, and a W4A16
// checkpoint under --activations int8 prefills its experts on int8 activations as on the builds
// without those kernels.
//
// The plan with each grouped stage on the int8 tier where `on` and its own bank admits it (#311):
// a layer whose one bank the tier cannot read (a codebook format in fragment order, refused because
// its register MMA was the faster) runs the other bank's stage there. One layer, W4A8 against the
// register MMA on both banks (ninferno_moe_bench, T = 512 / 2048): RTX 3060 0.57-0.71, RTX 2080 Ti
// 0.29-0.74, GV100 0.35-0.48 (IQ2_XXS, IQ3_S, IQ4_NL at the Qwen3.6-35B and Gemma 4 26B experts):
// a down stage of a third of the bytes, or a gate/up of two thirds, takes its share of that.
// An NVFP4 bank under an A4 policy (Nvfp4A4) vetoes the layer, as above: the other stage stays on
// the A16 register MMA too.
} // namespace
MoePlan with_w4a8(MoePlan p, const MoeWeights& w, bool on) {
    const BankRefusal gate = w4a8_bank_refusal(w, w.gate_up);
    const BankRefusal gate_up =
        halves(w) && gate == BankRefusal::None ? w4a8_bank_refusal(w, w.up) : gate;
    const BankRefusal down    = w4a8_bank_refusal(w, w.down);
    const bool a4             = gate_up == BankRefusal::Nvfp4A4 || down == BankRefusal::Nvfp4A4;
    p.w4a8_gate_up            = on && !a4 && gate_up == BankRefusal::None;
    p.w4a8_down               = on && !a4 && down == BankRefusal::None;
    return p;
}
bool w4a8_stages_admitted(const MoePlan& p, const MoeWeights& w) {
    const MoePlan allowed = with_w4a8(MoePlan{}, w, true);
    return (!p.w4a8_gate_up || allowed.w4a8_gate_up) && (!p.w4a8_down || allowed.w4a8_down);
}
namespace {

bool w4a8_bank_admitted(const MoeWeights& w) {
    return with_w4a8(MoePlan{}, w, true).w4a8();
}

// Whether a layer takes Volta's grouped HMMA stages (MoePlan::volta_hmma) from T = 17: a build
// without mma.sync, both banks of a format with an f16 A fragment (Q4_K in either layout),
// K a multiple of the format's step, and x rows of whole 4-value groups at 8-byte alignment.
bool volta_hmma_admitted(const MoeWeights& w, const Geometry& g) {
    if (build_features().mma_tensor) { return false; }
    const auto admits = [](const Weight& bank) {
        const auto codec = generic::codec_of(bank);
        // Both layouts of a format with a fragment-order twin must run one route (their bytes
        // agree, moe_frag_test): Q4_K reads both (HK4Frag); Q4_0, whose twin has no decoder here,
        // keeps the other routes in either layout.
        const bool layout = !ggml_frag_format(bank.qtype) || codec == generic::WeightCodec::GgmlQ4K;
        return layout && moe_volta_hmma_codec(codec) &&
               bank.k % moe_volta_hmma_k_multiple(codec) == 0;
    };
    return admits(w.gate_up) && (!halves(w) || admits(w.up)) && admits(w.down) &&
           g.input % 4 == 0 && g.hidden % 4 == 0 && g.inter % 4 == 0;
}

// The call-level predicate: the band edge on top of the layer's admission. The workspace bound and
// the plan check ask volta_hmma_admitted (any width); a call asks this.
bool volta_hmma_admitted_at(const MoeWeights& w, const Geometry& g, std::int32_t tokens) {
    return tokens >= kMoeVoltaHmmaMinTokens && volta_hmma_admitted(w, g);
}

// Whether the heuristic prefill plan takes the grouped W4A8 where the banks admit it: on by
// default (RTX 5090, one MoE layer at T = 64..8192 against the register MMA:
// Qwen3.6-35B-A3B Q4_K/Q6_K 0.64-0.69, IQ2_S/IQ3_XXS 0.89-0.91, Gemma 4 26B Q4_0 0.80-0.86,
// Nemotron 3.5 Q4_0 relu2 0.70-0.83).

// MXFP4 expert banks (gate/up and down) take the block-scaled MMA with MXFP8 activations instead of
// the int8 W4A8 on sm_120a builds: gpt-oss prefill experts 1.25-1.32x at T = 1K-8K on the RTX 5090,
// serve prefill +16 %, the same perplexity on llama.cpp's tokens.
bool mx8_enabled() {
#ifdef NINFERNO_WITHOUT_NVFP4
    return false;
#else
    return g_mx8.load(std::memory_order_relaxed);
#endif
}

bool mx8_banks(const MoeWeights& w) {
    return mx8_enabled() && !is_frag(w.gate_up) && !is_frag(w.down) &&
           generic::codec_of(w.gate_up) == generic::WeightCodec::Mxfp4 &&
           generic::codec_of(w.down) == generic::WeightCodec::Mxfp4;
}

// NVFP4 expert banks take the FP4 block-scaled MMA with the activation in two NVFP4 rows instead of
// the int8 W4A8 where the build has it (launch_moe_a4x2): a K of whole 64s, jobs of up to 128
// slots. Experts of few slots take it too, though a call of 64 tokens is 2 to 5 % slower than on
// the int8 tile of 16: a token's bytes do not ride on where its prompt was cut (decision 421).
bool a4x2_banks(const MoeWeights& w) {
    const auto whole = [](const Weight& b) {
        return generic::codec_of(b) == generic::WeightCodec::Nvfp4 && b.k % 64 == 0;
    };
    return kNativeNvfp4 && !halves(w) && whole(w.gate_up) && whole(w.down) &&
           w.gate_up.k == w.router.k;
}

bool a4x2_plan(const MoeWeights& w, const MoePlan& p) { return p.w4a8() && a4x2_banks(w); }

// Whether a grouped stage over `b` takes the FP16 tile (launch_moe_wide) in a prompt's calls: by
// the bank and the generation alone, at every width, or a token's bytes would ride on its call's.
bool fp16_bank(const Weight& b, const Tensor& bias) {
    const DeviceClass& d = device_class();
    const bool fp4       = d.major == 12;
    const int step       = moe_wide_step(b.qtype, fp4);
    return build_features().mma_bf16_native &&
           (fp4 || (d.major == 8 && (d.minor == 6 || d.minor == 9))) && step > 0 &&
           b.k % step == 0 && b.k <= kMoeWideMostK && bias.data == nullptr;
}

// That of the gate and up, which may be two banks of two formats (MoeWeights::up).
bool fp16_gate_up(const MoeWeights& w) {
    return fp16_bank(w.gate_up, w.gate_up_bias) && (!halves(w) || fp16_bank(w.up, w.gate_up_bias));
}

bool fp16_layer(const MoeWeights& w) { return fp16_gate_up(w) || fp16_bank(w.down, w.down_bias); }

// `plan` of a prompt's call with each stage on the FP16 tile whose bank takes it.
MoePlan with_fp16(MoePlan p, const MoeWeights& w) {
    p.fp16_gate_up = fp16_gate_up(w);
    p.fp16_down    = fp16_bank(w.down, w.down_bias);
    p.w4a8_gate_up = p.w4a8_gate_up && !p.fp16_gate_up;
    p.w4a8_down    = p.w4a8_down && !p.fp16_down;
    return p;
}

// MXFP4 banks take the same tile of 128 slots (Codes::Mx) where an expert has enough of them to
// fill it, and the W4A8's of 64 below. The bytes are the same, so a prompt's cut may change it.
bool mx8_wide_plan(const MoeWeights& w, const MoePlan& p, std::int64_t assignments, int experts) {
    return p.w4a8_gate_up && p.w4a8_down && mx8_banks(w) && !halves(w) && w.gate_up.k % 64 == 0 &&
           w.down.k % 64 == 0 && w.gate_up.k == w.router.k &&
           assignments >= static_cast<std::int64_t>(experts) *
                              g_mx8_wide_slots.load(std::memory_order_relaxed);
}

} // namespace

bool w4a8_tile_admitted(const MoeWeights& w, int columns) {
    // Relocated experts and the block-scaled MMA of MXFP4 banks know the tile of 64 slots alone,
    // the FP4 MMA its own of 128.
    const bool whole =
        mx8_banks(w) || a4x2_banks(w) || w.gate_up_experts != nullptr || w.down_experts != nullptr;
    return moe_w4a8_tile(columns) && (columns == kJobColumns || !whole);
}

namespace {

double bank_values(const Weight& bank) { return static_cast<double>(bank.n) * bank.k; }

// A bank of some rows of a larger weight has the whole weight's payload (Weight::priced_bytes).
double bank_bytes(const Weight& bank) {
    return static_cast<double>(bank.priced_bytes ? bank.priced_bytes : bank.payload_bytes);
}

// The slots of a wide call's jobs, and the columns of its tiles, by the slots an expert has on
// average.
int wide_columns(double slots) {
    return slots <= kMoeNarrowTileSlots ? 16 : slots <= kMoeMiddleTileSlots ? 32 : kJobColumns;
}

int w4a8_columns(const MoeWeights& w, double slots) {
    constexpr bool kWidePays = moe_w4a8_wide_pays(kSharedBytesPerSm, kSharedBytesReservedPerBlock);
    const int columns        = std::min(wide_columns(slots), kWidePays ? kJobColumns : 32);
    return w4a8_tile_admitted(w, columns) ? columns : kJobColumns;
}

// The same of the register MMA. Its tile of 16 slots is two of eight columns, which read the
// weights of an expert of more slots twice: only weights that come faster than such a tile works
// them off are worth it (kMoeStreamReadBytes: not FP8's, not BF16's).
int rmma_columns(const MoeWeights& w, double slots) {
    return expert_bytes_per_weight(w) <= kMoeStreamReadBytes ? wide_columns(slots) : kJobColumns;
}

// What moe_w4a8_ctas asks of the board for a stage of `bank`.
void set_sm_memory(GemmArgs& args, const Weight& bank) {
    const generic::RingBoard board = generic::ring_board(device_class());
    if (board.sms < 1 || board.bytes_a_clock <= 0) { return; }
    args.w4a8_sum_clocks = static_cast<float>(bank_bytes(bank) / bank_values(bank) /
                                              board.bytes_a_clock / moe_w4a8_sums(bank.qtype));
    args.w4a8_banks      = static_cast<float>(board.banks) / static_cast<float>(board.sms);
}

// `plan`, a wide one, with its tiles by the slots an expert has on average. A stage of it on the
// register MMA takes as many columns as the jobs have slots, or eight.
MoePlan with_wide_tiles(MoePlan plan, const MoeWeights& w, double slots) {
    plan.job_columns   = plan.w4a8() ? w4a8_columns(w, slots) : rmma_columns(w, slots);
    const int schedule = plan.job_columns == 16 ? 3 : plan.job_columns == 32 ? 4 : kPrefillSchedule;
    if (!plan.w4a8_gate_up) { plan.gate_up_schedule = schedule; }
    if (!plan.w4a8_down) { plan.down_schedule = schedule; }
    return plan;
}

// The slots an expert has on average from which a round's MXFP4 experts take jobs of 16.
constexpr double kSixteenSlots = 4;

// `plan` with jobs of 16 slots for a round's MXFP4 experts on the tiles of eight columns. An expert
// of more than eight tokens had two jobs, which read and decoded its weights twice: the step tile
// takes such a job in one CTA. The sums are the same, and so are a token's bytes. gpt-oss-20b, 32
// and 64 tokens, RTX 3090: 688 and 857 -> 600 and 640 us. On RTX 30 and 40 alone: without BF16 MMAs
// the products are what takes long (RTX 2080 Ti, 32 tokens: 3 % slower), and with FP4 ones a job of
// 16 gained nothing (RTX 5070 Ti: 2 to 3 % slower at every width; DECISIONS 495).
MoePlan with_sixteens(MoePlan plan, const MoeWeights& w, double slots) {
    const bool step = build_features().mma_bf16_native && !build_features().mma_mxf4nvf4 &&
                      !plan.w4a8() && !plan.volta_hmma && plan.gate_up_r8 < 0 && plan.down_r8 < 0 &&
                      plan.job_columns == 8;
    if (step && slots >= kSixteenSlots && w.gate_up.qtype == QType::MXFP4 &&
        w.down.qtype == QType::MXFP4) {
        plan.job_columns = 16;
    }
    return plan;
}

MoeW4a8Buffers w4a8_buffers(const Tensor& codes, const Tensor& scales, const Tensor& sums) {
    return {static_cast<std::int8_t*>(codes.data), static_cast<float*>(scales.data),
            static_cast<float*>(sums.data), static_cast<int>(codes.ne[0])};
}

void launch_w4a8(generic::WeightCodec codec, bool frag, Stage stage, const GemmArgs& args,
                 const MoeW4a8Activation& act, dim3 grid, cudaStream_t stream) {
    if (frag) {
        if (launch_moe_w4a8_frag(codec, stage, args, act, grid, stream)) { return; }
        fail("no grouped W4A8 tile for this ggml_frag_v1 format");
    }
    if (launch_moe_w4a8_ggml32(codec, stage, args, act, grid, stream) ||
        launch_moe_w4a8_superblock(codec, stage, args, act, grid, stream) ||
        launch_moe_w4a8_codebook(codec, stage, args, act, grid, stream) ||
        launch_moe_w4a8_native(codec, stage, args, act, grid, stream)) {
        return;
    }
    fail("no grouped W4A8 tile for this expert format");
}

// The policy one shared-expert projection runs under. AllowA4 (a projection of the pair recorded
// for A4, moe_policy) runs as the AllowA8 it collapsed to before: on the generic path no W4A4, and
// where the build has the W4A4 kernels no W4A8 for NVFP4 either, so an NVFP4 projection runs A16
// there (the routes AllowA8 gave it; the dense tuner keys it a16) and every other one AllowA8.
LinearPolicy shared_projection_policy(const MoeWeights& w, const Weight& m) {
    if (!allows_a4(w.shared_policy)) { return w.shared_policy; }
    return m.qtype == QType::NVFP4 && generic::w4a4_schedule_count() > 0 ? LinearPolicy::A16Only
                                                                         : LinearPolicy::AllowA8;
}

// The shared expert's gate and up rows of two formats (shared_up) as the two slices of one
// projection, as a dense FFN's (prepare_dense_gate_up_weights).
SegmentedProjectionWeights shared_halves(const MoeWeights& w) {
    const auto slice = [&](const Weight& m) {
        return ProjectionSlice{m, 0, m.n, shared_projection_policy(w, m)};
    };
    return {{slice(w.shared_gate_up), slice(w.shared_up)}};
}

// The workspace the shared expert's projections take on the generic path (where they run, whatever
// the Linear tables own: a Q8 shape with its own kernels has no A8 there), under whatever policy
// they run: an A8 one's activation planes, and under any policy what its A16 route reads too (on
// Volta the FP16 copy a CUTLASS-only format's prefill call decodes its rows into, as
// linear_workspace_capacity_bytes reserves it for a Linear). An A16 expert's was not reserved, so
// the Nemotron 3.5 MTP head's Q4_0 shared expert (A16: a drafter keeps BF16 inputs) found no room
// for the copy and ran the scalar kernel, 60 ms a prefill call on the GV100 (#1407). 0 where its
// routes read none (every A16 call with tensor mma.sync and the group-sums plane off).
std::size_t shared_planes_bytes(const MoeWeights& w, std::int32_t min_tokens,
                                std::int32_t max_tokens) {
    const auto bytes = [&](const Weight& m, LinearPolicy policy) {
        return generic::workspace_capacity_bytes(
            {m.qtype, policy, m.n, m.k, generic::Epilogue::Store}, &m, min_tokens, max_tokens);
    };
    std::size_t out = std::max(
        present(w.shared_up)
            ? segmented_swiglu_workspace_capacity_bytes(shared_halves(w), min_tokens, max_tokens)
            : bytes(w.shared_gate_up, shared_projection_policy(w, w.shared_gate_up)),
        bytes(w.shared_down, shared_projection_policy(w, w.shared_down)));
    // The shared gate (one row, A16) on the same arena (run's run_shared).
    if (present(w.shared_gate)) {
        out = std::max(out, bytes(w.shared_gate, LinearPolicy::A16Only));
    }
    return out;
}

} // namespace

bool moe_volta_hmma_admitted(const MoeWeights& weights, const MoeConfig& config,
                             std::int32_t tokens) {
    return volta_hmma_admitted_at(weights, validate(weights, config), tokens);
}

bool moe_mx8_banks(const MoeWeights& weights) { return mx8_banks(weights); }

bool shared_in_ring_passes(const MoeWeights& w, std::int32_t tokens) {
    if (!invariant_routes_active() || tokens <= generic::ring_pass_tokens(generic::kRingExact)) {
        return false;
    }
    const auto in_passes = [&](const Weight& m, generic::Epilogue epilogue) {
        const LinearPolicy policy = shared_projection_policy(w, m);
        return generic::ring_dispatched(generic::kRingExact, {m.qtype, policy, m.n, m.k, epilogue},
                                        tokens) &&
               generic::ring_refusal(generic::kRingExact, m, policy) ==
                   generic::ScheduleRefusal::None;
    };
    return present(w.shared_up) ? in_passes(w.shared_gate_up, generic::Epilogue::Store) ||
                                      in_passes(w.shared_up, generic::Epilogue::Store)
                                : in_passes(w.shared_gate_up, generic::Epilogue::SwiGlu);
}

} // namespace detail::moe

bool moe_short_prompt_tier(const MoeWeights& weights) { return detail::moe::a4x2_banks(weights); }

namespace {

// Under the profile in force.
std::size_t profile_workspace_bytes(const MoeWeights& weights, const MoeConfig& config,
                                    std::int32_t min_tokens, std::int32_t max_tokens) {
    using namespace detail::moe;
    const Geometry g = validate(weights, config);
    if (min_tokens < 1 || max_tokens < min_tokens) {
        throw std::invalid_argument("moe workspace: invalid token interval");
    }
    if (weights.offloaded && max_tokens > kMoeOffloadTile) {
        // run_tiles: the routing of every token beside the logits, then the buffers, of a tile.
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::I32, {config.top_k, max_tokens});
        (void)layout.alloc(DType::FP32, {config.top_k, max_tokens});
        const std::size_t tile = profile_workspace_bytes(weights, config, 1, kMoeOffloadTile);
        (void)layout.alloc_bytes(
            std::max(tile, sizeof(float) * static_cast<std::size_t>(g.experts) * kMoeOffloadTile),
            256);
        return layout.peak_bytes(256);
    }
    // Every buffer grows with T; the job list also grows as the job width narrows, and the route
    // table may give any band or the prefill plan any width. The largest T at the narrowest width
    // any plan can have (one CTA's columns) bounds every plan the Op may select.
    MoePlan narrowest;
    narrowest.job_columns = kJobColumns;
    for (int s = 0; s < schedule_count(); ++s) {
        narrowest.job_columns = std::min(narrowest.job_columns, schedule_info(s).tokens_per_cta());
    }
    narrowest = with_w4a8(narrowest, weights, true);
    const auto bound = [&](std::int32_t tokens, const MoePlan& plan) {
        WorkspaceLayoutBuilder layout;
        (void)allocate(layout, g, config, tokens, plan);
        // The shared expert's projections take their workspace after the Op's buffers, under any
        // policy (shared_planes_bytes; none taken where it is 0).
        if (g.shared) {
            (void)layout.alloc_bytes(shared_planes_bytes(weights, min_tokens, max_tokens), 256);
        }
        return layout.peak_bytes(256);
    };
    // A prompt's call copies to FP16 what a wide call outside the prefill profile quantizes.
    std::size_t bytes =
        std::max(bound(max_tokens, narrowest), bound(max_tokens, with_fp16(narrowest, weights)));
    if (volta_hmma_admitted(weights, g)) {
        MoePlan v    = narrowest;
        v.volta_hmma = true;
        bytes        = std::max(bytes, bound(max_tokens, v));
    }
    // A plan with an R8 stage, at the widest T it takes: an R8 gate/up reads x as the router's CTAs
    // quantized it (router_quantizes_x), planes the bound above holds only when its banks take
    // W4A8.
    const std::int32_t r8_tokens = std::min(max_tokens, kR8Tokens);
    for (const bool gate_up : {true, false}) {
        if (r8_tokens < min_tokens ||
            !r8_admits(weights, gate_up ? weights.gate_up : weights.down, r8_tokens)) {
            continue;
        }
        MoePlan r8      = with_r8(narrowest, gate_up ? 0 : -1, gate_up ? -1 : 0);
        r8.w4a8_gate_up = r8.w4a8_down = false;
        bytes                          = std::max(bytes, bound(r8_tokens, r8));
    }
    return bytes;
}

} // namespace

std::size_t moe_workspace_bytes(const MoeWeights& weights, const MoeConfig& config,
                                std::int32_t min_tokens, std::int32_t max_tokens) {
    const std::size_t asked = profile_workspace_bytes(weights, config, min_tokens, max_tokens);
    if (!weights.prompt_a8) return asked;
    // The bound holds under either profile: a prompt has a tier of its own, and a round may send
    // the shared expert where a prompt does not (the ring tile).
    const ScopedPrefillRoutes other(!prefill_routes_active());
    return std::max(asked, profile_workspace_bytes(weights, config, min_tokens, max_tokens));
}

namespace detail::moe {

BankRefusal w4a8_bank_refusal(const MoeWeights& w, const Weight& b) {
    const LinearPolicy policy =
        w.prompt_a8 && prefill_routes_active() ? LinearPolicy::AllowA8 : w.expert_policy;
    if (!allows_a8(policy)) { return BankRefusal::Policy; }
    if (!generic::w4a8_supports(b.qtype)) { return BankRefusal::Format; }
    // The bank's K and the activation the stage quantizes in whole 32-value blocks
    // (core/moe_w4a8_blocks.h, the rule product/plan reads too): the gate/up stage quantizes x at
    // the router's width (run: launch_moe_w4a8_quantize / launch_moe_mx8_quantize with k =
    // g.hidden), the down stage the intermediate at its own K. Callers pass a bank of `w`.
    if (!moe_w4a8_whole_blocks(b.k, &b == &w.gate_up || &b == &w.up ? w.router.k : b.k)) {
        return BankRefusal::KGroup;
    }
    if (b.qtype == QType::NVFP4 && !generic::nvfp4_prefill_a8_policy(b.qtype, policy)) {
        return BankRefusal::Nvfp4A4;
    }
    if (is_frag(b) && !(ggml_frag_format(b.qtype) && w4a8_frag_admits(b.qtype))) {
        return BankRefusal::FragCodec;
    }
    return BankRefusal::None;
}

bool plan_compiled(const MoeWeights& w, const MoePlan& plan) {
    const auto compiled = [](const Weight& weight, int schedule) {
        const auto s = schedule_info(schedule);
        return generic::rmma_tile_compiled(generic::codec_of(weight), s.m_tiles, s.n_tiles,
                                           weight.k);
    };
    const auto stage = [&](const Weight& weight, int schedule, int r8) {
        if (r8 >= 0) { return r8 < r8_schedule_count() && r8_expert_supports(weight); }
        return compiled(weight, schedule);
    };
    return compiled(w.router, plan.router_schedule) &&
           stage(w.gate_up, plan.gate_up_schedule, plan.gate_up_r8) &&
           (!halves(w) || stage(w.up, plan.gate_up_schedule, plan.gate_up_r8)) &&
           stage(w.down, plan.down_schedule, plan.down_r8);
}

bool moe_format_has_min(QType q) {
    return q == QType::GGML_Q4_1 || q == QType::GGML_Q5_1 || q == QType::GGML_Q4_K ||
           q == QType::GGML_Q5_K;
}

bool r8_admits(const MoeWeights& w, const Weight& bank, std::int32_t tokens) {
    if (!allows_a8(w.expert_policy) || tokens < 1 || tokens > kR8Tokens ||
        !r8_expert_supports(bank)) {
        return false;
    }
    // What a CTA holds of its job's activation (36 bytes per 32 values and slot, 40 for a codec
    // with a min, which keeps each block's sum), and below sm_80 the copy of a codebook's grid,
    // within its default 48 KiB of shared memory, at every T: a token's route does not depend on T.
    // A gate/up CTA holds kR8NearSlots of the router's rows, K padded to moe_w4a8_ld, whose blocks
    // the router quantizes whole; a down CTA its whole job.
    if (&bank == &w.gate_up || &bank == &w.up) {
        // Two halves read the one x the router quantized: in one order of blocks.
        if (&bank == &w.gate_up && halves(w) &&
            (r8_lanes(w.up) != r8_lanes(bank) || r8_x_group(w.up) != r8_x_group(bank) ||
             !r8_admits(w, w.up, tokens))) {
            return false;
        }
        return moe_w4a8_whole_blocks(bank.k, w.router.k) &&
               generic::r8_activation_fits(bank.qtype, moe_w4a8_ld(bank.k), kR8NearSlots);
    }
    return generic::r8_activation_fits(bank.qtype, bank.k, kR8JobColumns);
}

namespace {

// Whether the plan's R8 stages may run at T on this layer (moe_with_plan's check); x is the Op's
// activation (the gate/up stage reads it in 16-byte words; the down stage reads the workspace).
bool r8_stages_admitted(const MoeWeights& w, const MoePlan& p, std::int32_t tokens) {
    return (p.gate_up_r8 < 0 || r8_admits(w, w.gate_up, tokens)) &&
           (p.down_r8 < 0 || r8_admits(w, w.down, tokens));
}

// The R8 schedule of a heuristic plan's stage (NINFERNO_MOE_R8_SCHEDULES).
constexpr int kR8Schedule = 0;

double r8_mean_slots(QType gate_up) {
    switch (gate_up) {
    case QType::GGML_Q4_0:
        return kR8MeanSlotsCheap;
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
    case QType::GGML_Q5_1:
        return kR8MeanSlotsDear;
    default:
        return kR8MeanSlots;
    }
}

} // namespace

bool gate_up_r8_rule(const MoeWeights& w, const MoeConfig& c, std::int32_t tokens) {
    return r8_admits(w, w.gate_up, tokens) &&
           (tokens <= kRouterSimtMaxTokens || !build_features().mma_tensor ||
            static_cast<double>(tokens) * c.top_k <= r8_mean_slots(w.gate_up.qtype) * w.router.n);
}

double expert_bytes_per_weight(const MoeWeights& w) {
    const double up_bytes = halves(w) ? bank_bytes(w.up) : 0,
                 up       = halves(w) ? bank_values(w.up) : 0;
    return (bank_bytes(w.gate_up) + up_bytes + bank_bytes(w.down)) /
           (bank_values(w.gate_up) + up + bank_values(w.down));
}

bool down_r8_rule(const MoeWeights& w, std::int32_t tokens) {
    return !build_features().mma_tensor && r8_admits(w, w.down, tokens);
}

namespace {

// The plan with its gate/up on R8 where the rule puts it there (`tuned`: a route-table band, whose
// down schedule was measured and stays).
MoePlan with_decode_r8(const MoeWeights& w, const MoeConfig& c, MoePlan p, std::int32_t tokens,
                       bool tuned = false) {
    if (!gate_up_r8_rule(w, c, tokens)) { return p; }
    // Without tensor mma.sync (Volta's build) the down stage's register MMA runs on FP32 FMAs
    // while R8 reads the same bytes with integer dot products: a heuristic plan's down stage takes
    // R8 wherever the layer admits it (V100, gpt-oss-20b decode: the down's emulated MMA 142 us a
    // layer, the R8 gate/up, twice its bytes, 72 us). A table band keeps its measured down.
    const bool down = !tuned && down_r8_rule(w, tokens);
    return with_r8(p, kR8Schedule, down ? kR8Schedule : -1);
}

// The plan without its R8 stages: each on the streaming register MMA.
MoePlan without_r8(MoePlan p, const MoeWeights& w, const Geometry& g) {
    if (p.gate_up_r8 >= 0) { p.gate_up_schedule = streaming_schedule(g.input); }
    if (p.down_r8 >= 0) { p.down_schedule = down_schedule_of(w, g); }
    return with_r8(p, -1, -1);
}

} // namespace

std::string plan_name(const MoePlan& plan) {
    const std::string down =
        plan.down_r8 >= 0 ? r8_schedule_name(plan.down_r8) : schedule_name(plan.down_schedule);
    return (plan.gate_up_r8 >= 0 ? r8_schedule_name(plan.gate_up_r8)
                                 : schedule_name(plan.gate_up_schedule)) +
           "|" + down + (plan.a16 ? "|a16" : "") + (plan.volta_hmma ? "|volta.hmma" : "") +
           (plan.w4a8_gate_up && plan.w4a8_down ? "|w4a8"
            : plan.w4a8_gate_up                 ? "|w4a8.gate_up"
            : plan.w4a8_down                    ? "|w4a8.down"
                                                : "") +
           (plan.fp16_gate_up && plan.fp16_down ? "|fp16"
            : plan.fp16_gate_up                 ? "|fp16.gate_up"
            : plan.fp16_down                    ? "|fp16.down"
                                                : "");
}

MoeStageRoutes stage_routes(const MoeWeights& weights, const MoePlan& plan) {
    const BankRefusal gate_up_w4a8 = w4a8_bank_refusal(weights, weights.gate_up);
    const BankRefusal down_w4a8    = w4a8_bank_refusal(weights, weights.down);
    const auto stage = [&](const Weight& bank, int r8_schedule, int rmma_schedule, BankRefusal w4a8,
                           bool on_tier, bool fp16) {
        MoeStageRoute s;
        s.r8   = r8_bank_refusal(bank);
        s.w4a8 = w4a8;
        if (plan.volta_hmma) {
            s.kernel = MoeStageKernel::VoltaHmma;
            s.name   = "volta.hmma";
        } else if (on_tier) {
            // Two plain MXFP4 banks on an sm_120a build run the block-scaled MMA with MXFP8
            // activations (launch_moe_w4a8_mx) in the tier's place.
            s.kernel = MoeStageKernel::W4a8;
            s.name   = a4x2_plan(weights, plan) ? "w4a8.a4x2"
                       : mx8_banks(weights)     ? "w4a8.mx8"
                                                : "w4a8";
        } else if (fp16) {
            s.kernel = MoeStageKernel::Fp16;
            s.name   = "fp16";
        } else if (r8_schedule >= 0) {
            s.kernel   = MoeStageKernel::R8;
            s.schedule = r8_schedule;
            s.name     = r8_schedule_name(r8_schedule);
        } else {
            s.kernel   = MoeStageKernel::RegisterMma;
            s.schedule = rmma_schedule;
            s.name     = schedule_name(rmma_schedule);
        }
        return s;
    };
    return {stage(weights.gate_up, plan.gate_up_r8, plan.gate_up_schedule, gate_up_w4a8,
                  plan.w4a8_gate_up, plan.fp16_gate_up),
            stage(weights.down, plan.down_r8, plan.down_schedule, down_w4a8, plan.w4a8_down,
                  plan.fp16_down)};
}

MoeRouteKey route_key(const MoeWeights& weights, const MoeConfig& config) {
    const Geometry g = validate(weights, config);
    return {weights.gate_up.qtype, weights.down.qtype, g.experts, config.top_k, g.hidden, g.inter};
}

bool table_covers(const MoeWeights& weights, const MoeConfig& config, std::int32_t tokens) {
    return table_plan(route_key(weights, config), tokens, false).has_value();
}

const char* authority_name(MoeAuthority authority) {
    switch (authority) {
    case MoeAuthority::Invariant:
        return "invariant";
    case MoeAuthority::Tuner:
        return "tuner";
    case MoeAuthority::TableAsMeasured:
        return "table";
    case MoeAuthority::TableW4a8:
        return "table+w4a8";
    case MoeAuthority::TableR8:
        return "table+r8";
    case MoeAuthority::TableR8Refused:
        return "table-r8-refused";
    case MoeAuthority::VoltaHmma:
        return "volta-hmma";
    case MoeAuthority::PrefillW4a8:
        return "prefill-w4a8";
    case MoeAuthority::PrefillFp16:
        return "prefill-fp16";
    case MoeAuthority::PrefillSchedule:
        return "prefill-schedule";
    case MoeAuthority::SpeedW4a8:
        return "speed-w4a8";
    case MoeAuthority::SpeedSchedule:
        return "speed-schedule";
    case MoeAuthority::DecodeR8:
        return "decode-r8";
    case MoeAuthority::DecodeStreaming:
        return "decode-streaming";
    }
    return "?";
}

namespace {

// select_plan's cascade as named authorities (#616 step 2)
//
// An authority is a pure function of the call: it answers with a plan, the label the goldens print
// (MoeAuthority) and the evidence the plan rests on, or abstains. kAuthorities is the order the
// old cascade asked them in, and the first answer wins: the tuner, the invariant profile, the route
// table, Volta's HMMA, the prefill call on the grouped W4A8, the prefill call on the one prefill
// schedule, the wide speed call on the grouped W4A8, the decode heuristics (an R8 gate/up).
// The plans are the ones the cascade gave (ninferno_moe_plan_golden_test holds them byte for
// byte). The Evidence type mirrors generic::Evidence (route_authorities.h, #614) in kinds and
// names; it is local to moe until that lands.

// What the authorities read, resolved once per call; the pure derived values are computed on
// demand, where the cascade computed them.
struct MoeCall {
    const MoeWeights& weights;
    const MoeConfig& config;
    std::int32_t tokens;
    bool prefill;
    Geometry g;
    bool wide; // wide_call
    MoePlan p; // the plan's own schedules for this width (plan_for)
    // Whether the answers carry their Evidence (moe_plan_query); select_plan, called on every
    // moe() call, leaves the lookups the evidence needs out.
    bool want_evidence = false;

    [[nodiscard]] bool prefill_band() const { return prefill && tokens >= kMoeBandEdgeTokens; }

    // The slots an expert has on average over the layer's.
    [[nodiscard]] double slots() const {
        return static_cast<double>(tokens) * config.top_k / g.experts;
    }

    // A prefill call of 17 tokens or more that admits the grouped W4A8 takes it, as a dense W4A8
    // call does (generic_select.cpp select_route): the tables' prefill plans are A16 schedules,
    // measured before the grouped W4A8 was the default, and one would hide it (RTX 5080, gpt-oss
    // MXFP4 experts: the gb203 entry 2950 us at T=1024, the W4A8 2110 us).
    [[nodiscard]] bool w4a8_prefill() const {
        return prefill_band() && w4a8_bank_admitted(weights) && p.job_columns == kJobColumns;
    }

    // A wide call outside the prefill profile takes the grouped W4A8 on the plan's own
    // register-MMA schedules where the banks admit it, as the prefill profile does from T=17: the
    // int8 tier is 2-4x BF16 on every card (ad102 op bench, Gemma 4 26B Q4_0 experts: T=64 947 ->
    // 771 us, T=8192 7776 -> 6054 us). Not NVFP4 banks where the build has the W4A4 kernels: there
    // the grouped W4A8 is the int8 prefill of a W4A16 checkpoint (prefill profile only, as
    // owned_prefill_w4a8 for the dense projections), and a wide verify keeps its A16 plan.
    [[nodiscard]] MoePlan speed_w4a8(MoePlan plan) const {
        const bool nvfp4_native =
            generic::w4a4_schedule_count() > 0 &&
            (weights.gate_up.qtype == QType::NVFP4 || weights.down.qtype == QType::NVFP4);
        return with_w4a8(plan, weights,
                         !prefill && !nvfp4_native && wide && !plan.a16 && plan.gate_up_r8 < 0 &&
                             plan.down_r8 < 0 && plan.job_columns == kJobColumns);
    }
};

struct MoeAnswer {
    MoePlan plan;
    MoeAuthority label;
    Evidence evidence;
};

using MoeAuthorityFn = std::optional<MoeAnswer> (*)(const MoeCall&);

struct NamedMoeAuthority {
    std::string_view name; // Evidence::source of its answers
    MoeAuthorityFn answer;
};

Evidence by_rule(std::string_view source) {
    return Evidence{Evidence::Kind::Ranker, Evidence::Ranker::Rule, source, {}, 0};
}

Evidence measured_here(std::string_view source) {
    return Evidence{Evidence::Kind::Measured, Evidence::Ranker::None, source, {}, 0};
}

// What the table entry of this layer rests on. The provenance travels with the entry
// (table_origin): an entry the loaded table lent from another (fill_from) is Borrowed from that
// table's class at its distance, whichever table it sits in; an entry of the table itself is
// Measured where the table is keyed by one of this device's classes, else Carried from the
// table's class at its distance.
Evidence table_evidence(const MoeRouteKey& key) {
    Evidence e;
    e.ranker          = Evidence::Ranker::None;
    e.source          = "route-table";
    const auto origin = table_origin(key);
    if (!origin) { return e; }
    if (!origin->lender.empty()) {
        e.kind     = Evidence::Kind::Borrowed;
        e.donor    = origin->lender;
        e.distance = origin->lender_distance;
    } else if (origin->own) {
        e.kind = Evidence::Kind::Measured;
    } else {
        e.kind  = Evidence::Kind::Carried;
        e.donor = origin->table_class;
        e.distance =
            origin->table_distance; // infinity (another architecture's table) stays infinite
    }
    return e;
}

std::optional<MoeAnswer> tuner_authority(const MoeCall& c) {
    if (invariant_routes_active() || c.tokens > kTuneMaxTokens) { return std::nullopt; }
    auto tuned = tuned_plan(c.weights, c.config, c.tokens);
    if (!tuned || table_covers(c.weights, c.config, c.tokens) ||
        !r8_stages_admitted(c.weights, *tuned, c.tokens)) {
        return std::nullopt;
    }
    return MoeAnswer{*tuned, MoeAuthority::Tuner, measured_here("tuner")};
}

// The invariant profile: the streaming K split of every stage at every T.
std::optional<MoeAnswer> invariant_authority(const MoeCall& c) {
    if (!invariant_routes_active()) { return std::nullopt; }
    // By the rows an expert has, in a prompt's calls as in a round's: no token's bytes ride on it.
    const bool wide = wide_call(c.weights, c.g, c.config.top_k, c.tokens, /*prefill=*/false);
    return MoeAnswer{invariant_plan(c.g, c.tokens, wide), MoeAuthority::Invariant,
                     by_rule("invariant-profile")};
}

// A route-table band (measured and published), unless the grouped W4A8 prefill takes the call.
std::optional<MoeAnswer> table_authority(const MoeCall& c) {
    const MoeRouteKey key = route_key(c.weights, c.config);
    const auto tuned      = c.w4a8_prefill() ? std::nullopt : table_plan(key, c.tokens, c.prefill);
    if (!tuned || (c.prefill_band() && !plan_is_token_invariant(*tuned))) { return std::nullopt; }
    const auto answer = [&](MoePlan plan, MoeAuthority label) {
        return MoeAnswer{std::move(plan), label,
                         c.want_evidence ? table_evidence(key) : Evidence{}};
    };
    if (const MoePlan wide = c.speed_w4a8(*tuned); wide.w4a8()) {
        return answer(with_wide_tiles(wide, c.weights, c.slots()), MoeAuthority::TableW4a8);
    }
    // A table's R8 stages run only where this layer admits them (the streaming register MMA
    // otherwise). A band of register-MMA stages takes an R8 gate/up on top unless it is marked A16;
    // its schedules stay as measured.
    if (!r8_stages_admitted(c.weights, *tuned, c.tokens)) {
        return answer(without_r8(*tuned, c.weights, c.g), MoeAuthority::TableR8Refused);
    }
    if (tuned->gate_up_r8 < 0 && tuned->down_r8 < 0 && !tuned->a16) {
        // Not admitted (an A16 policy, no R8 at this width): the band stands as measured.
        const MoePlan on_top = with_decode_r8(c.weights, c.config, *tuned, c.tokens, true);
        return answer(on_top, on_top.gate_up_r8 >= 0 ? MoeAuthority::TableR8
                                                     : MoeAuthority::TableAsMeasured);
    }
    return answer(*tuned, MoeAuthority::TableAsMeasured);
}

// Volta from T = 17, under a band of no route table: its own tensor cores (the int8 tier and the
// register MMA run emulated there).
std::optional<MoeAnswer> volta_authority(const MoeCall& c) {
    if (!volta_hmma_admitted_at(c.weights, c.g, c.tokens)) { return std::nullopt; }
    MoePlan v    = plan_for(c.weights, c.g, true);
    v.volta_hmma = true;
    return MoeAnswer{v, MoeAuthority::VoltaHmma, by_rule("volta-hmma")};
}

std::optional<MoeAnswer> prefill_w4a8_authority(const MoeCall& c) {
    if (!c.w4a8_prefill()) { return std::nullopt; }
    return MoeAnswer{with_wide_tiles(with_w4a8(c.p, c.weights, true), c.weights, c.slots()),
                     MoeAuthority::PrefillW4a8, by_rule("prefill-w4a8")};
}

// The register MMA's prefill tiles: the columns by the slots an expert has, no board in it.
std::optional<MoeAnswer> prefill_schedule_authority(const MoeCall& c) {
    if (!c.prefill_band()) { return std::nullopt; }
    return MoeAnswer{with_wide_tiles(with_w4a8(c.p, c.weights, false), c.weights, c.slots()),
                     MoeAuthority::PrefillSchedule, by_rule("prefill-schedule")};
}

// A prompt's call with a stage on the FP16 tile. The other stage, and with it the jobs' width, is
// as the two rules above have it; two FP16 stages take jobs of 64 slots.
std::optional<MoeAnswer> prefill_fp16_authority(const MoeCall& c) {
    if (!c.prefill_band() || !fp16_layer(c.weights)) { return std::nullopt; }
    const auto other = c.w4a8_prefill() ? prefill_w4a8_authority(c) : prefill_schedule_authority(c);
    MoePlan p        = with_fp16(other->plan, c.weights);
    if (p.fp16_gate_up && p.fp16_down) { p.job_columns = kJobColumns; }
    return MoeAnswer{p, MoeAuthority::PrefillFp16, by_rule("prefill-fp16")};
}

std::optional<MoeAnswer> speed_w4a8_authority(const MoeCall& c) {
    const MoePlan wide = c.speed_w4a8(c.p);
    if (!wide.w4a8()) { return std::nullopt; }
    return MoeAnswer{with_wide_tiles(wide, c.weights, c.slots()), MoeAuthority::SpeedW4a8,
                     by_rule("speed-w4a8")};
}

// Decode widths: the streaming schedules by K, and R8 on top where the layer admits it.
std::optional<MoeAnswer> decode_authority(const MoeCall& c) {
    const MoePlan decode = with_decode_r8(c.weights, c.config, c.p, c.tokens);
    if (decode.gate_up_r8 < 0 && decode.down_r8 < 0) {
        // plan_for's wide schedule outside the prefill band, the grouped W4A8 refused, is not a
        // decode schedule.
        return MoeAnswer{decode,
                         c.wide ? MoeAuthority::SpeedSchedule : MoeAuthority::DecodeStreaming,
                         by_rule("decode")};
    }
    return MoeAnswer{decode, MoeAuthority::DecodeR8, by_rule("decode")};
}

constexpr NamedMoeAuthority kAuthorities[] = {
    {"tuner", tuner_authority},
    {"invariant-profile", invariant_authority},
    {"prefill-fp16", prefill_fp16_authority},
    {"route-table", table_authority},
    {"volta-hmma", volta_authority},
    {"prefill-w4a8", prefill_w4a8_authority},
    {"prefill-schedule", prefill_schedule_authority},
    {"speed-w4a8", speed_w4a8_authority},
    {"decode", decode_authority},
};

// The first answer of the list, with or without the tuner's place in it.
MoePlanQuery walk(const MoeWeights& weights, const MoeConfig& config, std::int32_t tokens,
                  bool prefill, bool with_tuner, bool want_evidence) {
    const Geometry g = validate(weights, config);
    // A prefill call below the band plans as its first width (prefill_route_tokens).
    if (prefill && !invariant_routes_active()) { tokens = std::max(tokens, kMoeBandEdgeTokens); }
    const bool wide = wide_call(weights, g, config.top_k, tokens, prefill);
    const MoeCall call{weights,      config, tokens, prefill, g, wide, plan_for(weights, g, wide),
                       want_evidence};
    for (const NamedMoeAuthority& a : kAuthorities) {
        if (!with_tuner && a.name == "tuner") { continue; }
        if (auto answer = a.answer(call)) {
            return {with_sixteens(answer->plan, weights, call.slots()), answer->label,
                    std::move(answer->evidence)};
        }
    }
    fail("moe: no authority answered"); // the decode authority always answers
}

} // namespace

std::vector<std::string_view> authority_order() {
    std::vector<std::string_view> names;
    for (const NamedMoeAuthority& a : kAuthorities) { names.push_back(a.name); }
    return names;
}

const char* evidence_kind_name(Evidence::Kind k) {
    switch (k) {
    case Evidence::Kind::Pin:
        return "pin";
    case Evidence::Kind::Measured:
        return "measured";
    case Evidence::Kind::Ranker:
        return "ranker";
    case Evidence::Kind::Carried:
        return "carried";
    case Evidence::Kind::Transferred:
        return "transferred";
    case Evidence::Kind::Borrowed:
        return "borrowed";
    case Evidence::Kind::Predicted:
        return "predicted";
    }
    return "ranker";
}

MoePlanQuery moe_plan_query(const MoeWeights& weights, const MoeConfig& config, std::int32_t tokens,
                            bool prefill) {
    return walk(weights, config, tokens, prefill, true, true);
}

MoePlan select_plan(const MoeWeights& weights, const MoeConfig& config, std::int32_t tokens,
                    bool prefill) {
    return walk(weights, config, tokens, prefill, true, false).plan;
}

MoePlan untuned_plan(const MoeWeights& weights, const MoeConfig& config, std::int32_t tokens,
                     bool prefill) {
    return walk(weights, config, tokens, prefill, false, false).plan;
}

std::size_t plan_workspace_bytes(const MoeWeights& weights, const MoeConfig& config,
                                 std::int32_t tokens, const MoePlan& plan) {
    WorkspaceLayoutBuilder layout;
    (void)allocate(layout, validate(weights, config), config, tokens, plan);
    return layout.peak_bytes(256);
}

namespace {

// The shared expert's branch: this thread's second stream on the current device, which a call
// forks to after its workspace is laid out and joins back before the combine (a capture follows
// the fork into the graph as two parallel chains), and the fork's two events. The shared expert
// is a separate small GEMV pair at decode (Qwen3.6-35B-A3B GGUF: Q8 [1024,2048] + [2048,512],
// two to four CTAs of rows per SM at most), so beside the router, plan and grouped experts it
// fills SMs those leave idle instead of following them.
struct SharedBranch {
    cudaStream_t stream = nullptr;
    cudaEvent_t fork    = nullptr;
    cudaEvent_t join    = nullptr;
};

SharedBranch& shared_branch() {
    thread_local std::array<SharedBranch, 16> branches{};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= static_cast<int>(branches.size())) {
        fail("the shared-expert branch covers 16 devices");
    }
    SharedBranch& b = branches[static_cast<std::size_t>(device)];
    if (b.stream == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&b.fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&b.join, cudaEventDisableTiming));
    }
    return b;
}

// The R8 down stage combines in its epilogue; set_fused_combine(false) keeps the separate combine
// kernel, which the test compares it with in one process (read at every call).
bool fused_combine_enabled() { return g_fused_combine.load(std::memory_order_relaxed); }

// Whether an R8 down stage of this layer can combine in its epilogue: not with a shared expert (its
// branch joins after the down stage), and only while the row grid fits the ticket array.
bool r8_down_fuses_combine(const MoeWeights& w, const Geometry& g, int down_r8) {
    if (g.shared) { return false; }
    const int rows = r8_schedule_info(down_r8).rows_per_cta() * (32 / r8_lanes(w.down));
    return blocks(g.hidden, rows) <= kCombineTickets;
}

CombineArgs combine_args(const Workspace& ws, const Geometry& g, const MoeConfig& c,
                         MoeEpilogue epilogue, Tensor& out, std::int32_t t, bool pdl) {
    CombineArgs args;
    args.y            = ws.y.data;
    args.slot_of      = static_cast<const int*>(ws.slot_of.data);
    args.weights      = static_cast<const float*>(ws.weights.data);
    args.shared       = g.shared ? ws.shared_out.data : nullptr;
    args.shared_gate  = g.shared_gate ? ws.shared_gate.data : nullptr;
    args.out          = out.data;
    args.hidden       = g.hidden;
    args.top_k        = c.top_k;
    args.tokens       = t;
    args.add_residual = epilogue == MoeEpilogue::AddResidual;
    args.pdl          = pdl;
    return args;
}

// The launch sequence.
// The router of a call too wide for the SIMT one.
void launch_wide_router(MoeRouterKernel router, const MoeWeights& w, const Geometry& g,
                        const MoePlan& p, std::int32_t t, const GemmArgs& args,
                        cudaStream_t stream) {
    if (router == MoeRouterKernel::VoltaHmma) {
        launch_moe_volta_hmma(generic::WeightCodec::Bf16, false, Stage::Router, args,
                              dim3(blocks(g.experts, kVoltaHmmaRows), blocks(t, kVoltaHmmaSlots)),
                              stream);
        return;
    }
    if (p.router_schedule == kPrefillSchedule &&
        generic::codec_of(w.router) == generic::WeightCodec::Bf16 &&
        g_staged_router.load(std::memory_order_relaxed) &&
        launch_router_staged(args, device_class().sms, stream)) {
        return;
    }
    const int tile      = router_tile(g, p.router_schedule, t);
    const auto schedule = schedule_info(tile);
    launch_gemm(
        generic::codec_of(w.router), false, Stage::Router, tile, args,
        dim3(blocks(g.experts, schedule.rows_per_cta()), blocks(t, schedule.tokens_per_cta())),
        stream);
}

GemmArgs router_args(const MoeWeights& w, const Geometry& g, const void* x, std::int32_t t,
                     float* logits, bool pdl) {
    GemmArgs args;
    args.pdl         = pdl;
    args.w           = weight_args(w.router);
    args.x           = x;
    args.ldx         = g.hidden;
    args.tokens      = t;
    args.rows        = g.experts;
    args.expert_rows = 0;
    args.bias        = w.router_bias.data;
    args.bias_bf16   = w.router_bias.dtype == DType::BF16;
    args.out_f32     = logits;
    return args;
}

SelectArgs select_args(const MoeWeights& w, const MoeConfig& c, const Geometry& g, std::int32_t t,
                       const float* logits, int* ids, float* weights) {
    SelectArgs args;
    args.logits         = logits;
    args.selection_bias = static_cast<const float*>(w.selection_bias.data);
    args.expert_scale   = static_cast<const float*>(w.expert_scale.data);
    args.experts        = g.experts;
    args.top_k          = c.top_k;
    args.tokens         = t;
    args.sigmoid        = c.scoring == MoeScoring::Sigmoid;
    args.renormalize    = c.renormalize;
    args.routed_scale   = c.routed_scale;
    args.ids            = ids;
    args.weights        = weights;
    return args;
}

// Where a call reads its experts, and what is left to do for them at its end.
struct StagedCall {
    const std::uint8_t* const* gate_up = nullptr;
    const std::uint8_t* const* down    = nullptr;
    const std::uint8_t* const* up      = nullptr;
    bool cpu_merge                     = false;
    const MoeWeights* prestage_next    = nullptr; // #1578: started at the call's end
};

// The expert offload's miss staging (moe_stage.cu) for the `t` tokens routed to `ids`: their missed
// experts into VRAM, and the call's own tables of them.
StagedCall stage_call(const MoeWeights& w, const MoeConfig& c, const Geometry& g, const Tensor& x,
                      const Tensor& ids, const Tensor& weights, std::int32_t t, bool pdl,
                      cudaStream_t stream, const PlanArgs* jobs = nullptr) {
    StagedCall call{w.gate_up_experts, w.down_experts, w.up_experts};
    if (w.gate_up_experts == nullptr || w.staging == nullptr || w.call_tables == nullptr ||
        w.stage_plan == nullptr) {
        return call;
    }
    const std::int32_t a = t * c.top_k;
    StageArgs s;
    const bool whole = stage_layer(s, w, g.experts);
    if (whole && w.staging_bytes >= s.slot_bytes && g.experts <= kStageMaxExperts) {
        // Prestaging (#1578): a prefill-width call, outside a capture, takes the copies the
        // previous layer started for it (and starts the next layer's at its end).
        if (MoePrestage* pre = w.prestage; pre != nullptr) {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
            // The kernel warm-up records an eager call: its kernels are that call's.
            const bool recording = KernelRecording::on(stream);
            const bool wide      = (capture == cudaStreamCaptureStatusNone || recording) &&
                              a >= pre->min_assignments_per_expert * g.experts;
            if (pre->pending != nullptr) {
                // Copies into the bank (this call's or, never taken, another layer's): no
                // staging writes it before they have landed.
                if (!pre->recorded) { CUDA_CHECK(cudaStreamWaitEvent(stream, pre->join, 0)); }
                if (wide && pre->pending == &w && pre->recorded == recording) {
                    s.prestage         = pre->bank;
                    s.prestage_slot_of = pre->slot_of;
                }
                pre->pending = nullptr;
            }
            if (wide && w.prestage_next != nullptr && w.prestage_next->fetch_box == nullptr) {
                call.prestage_next = w.prestage_next;
            }
        }
        s.ids         = static_cast<const int*>(ids.data);
        s.assignments = a;
        s.top_k       = c.top_k;
        s.admits      = call_admits(s.cache, a);
        for (int bank = 0; bank < s.planes / 3; ++bank) {
            s.out[bank] = w.call_tables + static_cast<std::size_t>(3 * bank) * g.experts;
        }
        s.staging = w.staging;
        s.stats   = w.stage_stats;
        s.plan    = w.stage_plan;
        // Prestaged: a miss the bank lacks is read in place (bank 0, the staging, may be
        // filling for the next layer).
        s.staging_slots =
            s.prestage != nullptr ? 0 : static_cast<int>(w.staging_bytes / s.slot_bytes);
        if (w.fetch_box != nullptr) {
            s.fetch        = w.fetch_box;
            s.fetch_bounce = w.fetch_bounce;
            s.fetch_state  = w.fetch_state;
            s.layer        = w.cpu_layer; // the readers' layer id, as the CPU pool's
        } else if (w.cpu_mailbox != nullptr && t <= host_moe::kMaxTokens) {
            s.mailbox        = w.cpu_mailbox;
            s.x_offset       = w.cpu_x_offset;
            s.state          = w.cpu_state;
            s.zero           = w.zero_expert;
            s.pcie_share256  = w.pcie_share256;
            s.cpu_min_misses = w.cpu_min_misses;
            s.layer          = w.cpu_layer;
            s.tokens         = t;
            s.hidden         = g.hidden;
            s.weights        = static_cast<const float*>(weights.data);
            s.x              = static_cast<const std::uint16_t*>(x.data);
            call.cpu_merge   = true;
        }
        launch_stage(s, device_class().sms, pdl, stream, jobs);
        call.gate_up = s.out[0];
        call.down    = s.out[1];
        call.up      = s.out[2];
    }
    return call;
}

// Prestaging (#1578): `next`'s misses into the bank, now free (the call's expert stages are done or
// before the fork on the stream), on the copy stream beside its attention.
void start_prestage(const MoeWeights& w, const MoeWeights& next, const Geometry& g,
                    cudaStream_t stream) {
    MoePrestage& pre = *w.prestage;
    StageArgs p;
    (void)stage_layer(p, next, g.experts);
    p.staging       = pre.bank;
    p.plan          = pre.plan;
    p.staging_slots = static_cast<int>(pre.slot_bytes * pre.slots / p.slot_bytes);
    CUDA_CHECK(cudaEventRecord(pre.fork, stream));
    CUDA_CHECK(cudaStreamWaitEvent(pre.stream, pre.fork, 0));
    launch_prestage(p, pre.slot_of, std::max(4, device_class().sms / 8), pre.stream);
    CUDA_CHECK(cudaEventRecord(pre.join, pre.stream));
    pre.pending  = &next;
    pre.recorded = KernelRecording::on(stream);
    // A recording ends only with the copy stream joined, and a prompt's chunk may end before
    // the next layer's call.
    if (pre.recorded) { CUDA_CHECK(cudaStreamWaitEvent(stream, pre.join, 0)); }
}

// A call's routing done before it, for the tokens it computes (run_tiles).
struct RoutedTokens {
    Tensor ids, weights;
    const StagedCall* staged = nullptr;
};

// What a call's router reads: x's shape beside it, or with router_input_logits the scores.
void check_router_input(const MoeWeights& w, const MoeConfig& c, const Geometry& g, std::int32_t t,
                        const Tensor* in) {
    const auto fail = [](const char* what) {
        throw std::invalid_argument(std::string("moe: ") + what);
    };
    const bool scores = c.router_input_logits;
    if (scores && (in == nullptr || w.router_bias.data != nullptr)) {
        fail("precomputed logits require router_input and no router bias");
    }
    if (in != nullptr && (in->data == nullptr || in->dtype != DType::BF16 || !in->is_contiguous() ||
                          in->ne[0] != (scores ? g.experts : g.hidden) || in->ne[1] != t ||
                          in->ne[2] != 1 || in->ne[3] != 1)) {
        fail(scores ? "precomputed logits must be contiguous BF16 [E, T]"
                    : "router_input must be contiguous BF16 [H, T] like x");
    }
}

// FUSION-SITE: moe_select_plan
// FUSION-SITE: moe_router_select_plan
// FUSION-SITE: moe_combine_fused
void run(const Tensor& x, const MoeWeights& w, const MoeConfig& c, MoeEpilogue epilogue,
         Tensor& out, WorkspaceArena& workspace, cudaStream_t stream, const MoePlan& p,
         const Tensor* router_input = nullptr, const RoutedTokens* routed = nullptr,
         CombineConsumer* consumer = nullptr) {
    namespace generic = detail::generic;
    const Geometry g = validate(w, c);
    for (const int s : {p.router_schedule, p.gate_up_schedule, p.down_schedule}) {
        if (s < 0 || s >= schedule_count()) { fail("unknown schedule in the plan"); }
    }
    if (!plan_compiled(w, p)) { fail("a schedule of the plan is not compiled for its format"); }
    // The register-MMA CTAs a job of the plan takes: one for a job narrower than the schedule.
    const auto sub_tiles = [&](int schedule) {
        return static_cast<int>(blocks(p.job_columns, schedule_info(schedule).tokens_per_cta()));
    };
    const auto fits = [&](int schedule) {
        const int columns = schedule_info(schedule).tokens_per_cta();
        return p.job_columns < columns || p.job_columns % columns == 0;
    };
    if (p.job_columns < 1 || p.job_columns > kJobColumns ||
        (p.gate_up_r8 < 0 && !fits(p.gate_up_schedule)) ||
        (p.down_r8 < 0 && !fits(p.down_schedule)) ||
        ((p.gate_up_r8 >= 0 || p.down_r8 >= 0) && p.job_columns > kR8JobColumns)) {
        fail("the job width must be at most 64 columns, a multiple of both grouped schedules' "
             "columns or within one tile of them, and at most kR8JobColumns beside an R8 stage");
    }
    if (p.w4a8() && (!w4a8_tile_admitted(w, p.job_columns) || !w4a8_stages_admitted(p, w) ||
                     p.gate_up_r8 >= 0 || p.down_r8 >= 0)) {
        fail("a W4A8 stage needs its bank admitted (and no A4 NVFP4 partner), no R8 stage and a "
             "job width of 16, 32 or 64 slots (64 for the block-scaled MMA and relocated experts)");
    }
    if (p.volta_hmma && (!volta_hmma_admitted(w, g) || p.job_columns % kVoltaHmmaSlots != 0 ||
                         p.w4a8() || p.gate_up_r8 >= 0 || p.down_r8 >= 0)) {
        fail("Volta's HMMA stages need a Volta build, both banks admitted, no W4A8 or R8 stage and "
             "a job width of whole 32-slot tiles");
    }
    const std::int32_t t = x.ne[1];
    // Every plan reads the activation in 16-byte words: the router's BF16 register MMA (and the
    // gate/up stage's, R8 or register MMA, for most formats). An A16 fallback would not help an
    // activation off that alignment, so every plan refuses it before a launch.
    const auto aligned16 = [](const void* ptr) {
        return reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0;
    };
    if (!aligned16(x.data) || (router_input != nullptr && !aligned16(router_input->data))) {
        fail("x (and router_input) must be 16-byte aligned: the grouped kernels read the "
             "activation in 16-byte words");
    }
    if (!r8_stages_admitted(w, p, t)) {
        fail("an R8 stage needs an A8 expert policy, a format its kernel reads, at most " +
             std::to_string(kR8Tokens) + " tokens and an activation that fits a CTA");
    }
    if (x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[0] != g.hidden || t < 1 ||
        x.ne[2] != 1 || x.ne[3] != 1) {
        fail("x must be contiguous BF16 [H, T]");
    }
    if (out.dtype != DType::BF16 || !out.is_contiguous() || out.ne[0] != g.hidden ||
        out.ne[1] != t || out.ne[2] != 1 || out.ne[3] != 1) {
        fail("out must be contiguous BF16 [H, T]");
    }
    if (routed == nullptr) { check_router_input(w, c, g, t, router_input); }
    auto scope       = workspace.scope();
    Workspace ws     = allocate(workspace, g, c, t, p);
    if (routed != nullptr) {
        if (router_quantizes_x(p)) { fail("a routed tile reads no rows of the router's"); }
        ws.ids     = routed->ids;
        ws.weights = routed->weights;
    }
    const std::int32_t a = t * c.top_k;
    // The list of jobs is the shorter the more slots a CTA has; the workspace holds the longer one.
    const bool mx8_wide     = mx8_wide_plan(w, p, a, g.experts);
    const int job_columns   = mx8_wide || (p.w4a8_gate_up && p.w4a8_down && a4x2_plan(w, p))
                                  ? kMoeA4x2Slots
                                  : p.job_columns;
    const std::int32_t jobs = max_jobs(a, g.experts, job_columns);

    // The shared expert, through the generic projection path: x and its own buffers only, and
    // its routes' workspace (A8 activation planes, Volta's FP16 copy) in `arena`. On the branch it
    // runs beside steps 1-5, which take nothing from the workspace past ws, so its planes get a
    // region of their own right after ws (moe_workspace_bytes reserves it there).
    const auto run_shared = [&](cudaStream_t s, WorkspaceArena* arena) {
        if (!g.shared) return;
        Tensor mid  = ws.shared_mid;
        Tensor sout = ws.shared_out;
        const LinearPolicy gate_up_policy = shared_projection_policy(w, w.shared_gate_up);
        if (present(w.shared_up)) {
            segmented_swiglu(x, shared_halves(w), /*gelu=*/false, mid, *arena, s);
        } else if (c.activation == MoeActivation::Relu2) {
            generic::linear_relu2(x, w.shared_gate_up, mid, gate_up_policy, arena, s);
        } else {
            generic::linear_swiglu(x, w.shared_gate_up, mid, gate_up_policy, arena, s);
        }
        generic::linear(mid, w.shared_down, sout, shared_projection_policy(w, w.shared_down), arena,
                        s);
        if (g.shared_gate) {
            Tensor gate = ws.shared_gate;
            shared_gate(x, w.shared_gate, gate, arena, s);
        }
    };
    // The shared expert runs on the branch (on the stream: RTX 4090, Qwen3.6-35B-A3B -6..-10 %,
    // Nemotron -3 %), with its routes' workspace in a region of its own. One of a weight stored
    // in another column order stays on the stream: its gathered activation takes workspace no
    // capacity bound covers here. So does one in passes of the exact ring. A tile of that takes
    // 100 KiB of an SM's memory from its L1, and an SM keeps the split until it is empty: a down
    // stage that starts beside such a tile runs to its end with the smaller L1 (RTX 4090,
    // Qwen3.6-35B-A3B Q4_K_M, a chunk's Q5_K down stage: 2.38 ms, 2.06 behind another kernel).
    SharedBranch* branch = nullptr;
    std::optional<WorkspaceArena> branch_arena;
    if (g.shared && !shared_in_ring_passes(w, t) && w.shared_gate_up.k_order == nullptr &&
        w.shared_down.k_order == nullptr && (!g.shared_gate || w.shared_gate.k_order == nullptr)) {
        // Under any policy (an A16 expert's Volta copy as an A8 one's planes); a route that takes
        // no workspace at this T reads none.
        if (const std::size_t bytes = shared_planes_bytes(w, t, t); bytes > 0) {
            branch_arena.emplace(workspace.alloc_bytes(bytes, 256));
        }
        branch = &shared_branch();
        CUDA_CHECK(cudaEventRecord(branch->fork, stream));
        CUDA_CHECK(cudaStreamWaitEvent(branch->stream, branch->fork, 0));
    }
    // The shared expert's launches go to the branch after the router's and the plan's. The fork
    // is recorded before the router, so the branch depends on nothing the router writes; only the
    // order the two chains reach the GPU is late. Enqueued first, the shared expert's grids
    // (Nemotron: 1000+ CTAs of R8) fill the SMs and the router's 32 CTAs, on the path that sets
    // the layer's length, wait behind them (decode census: 2.5 us alone, 7.7-10 us beside them).
    const auto run_shared_late = [&] {
        if (branch != nullptr) {
            run_shared(branch->stream, branch_arena ? &*branch_arena : &workspace);
        }
    };

    // Whether the R8 down stage combines (step 5, GemmArgs::combine_tickets), on how many runs of
    // rows: each run counts on a ticket of the call's own (ws.tickets), which the plan zeroes in
    // stream order before the down stage.
    std::int32_t combine_runs = 0;
    if (branch == nullptr && !p.volta_hmma && !p.w4a8_down && p.down_r8 >= 0 &&
        fused_combine_enabled() && r8_down_fuses_combine(w, g, p.down_r8)) {
        const int rows = r8_schedule_info(p.down_r8).rows_per_cta() * (32 / r8_lanes(w.down));
        combine_runs   = static_cast<std::int32_t>(blocks(g.hidden, rows));
        if (combine_runs > ws.tickets.ne[0]) {
            fail("the fused combine's tickets exceed the workspace's");
        }
    }
    const bool fused_combine = combine_runs > 0;
    // The tickets: the arena's ticket page where it has one (#889: zero since its construction,
    // each grid leaves it at zero, no launch), else the call's workspace (#882). The combine
    // tickets are the plan's to zero either way, at no cost.
    int* const page = workspace.ticket_page();
    int* const run_tickets =
        page != nullptr ? page + arena_tickets::kMoeCombine : static_cast<int*>(ws.tickets.data);

    // The router's kernel (router_kernel, the rule the layer price reads too).
    const MoeRouterKernel router = router_kernel(w, g, p, t);
    const bool router_simt       = router == MoeRouterKernel::Simt;
    // The SIMT router selects and plans too (a launch fewer), a layer of at most 256 experts and
    // top-k 8 (moe_route_short.cuh). Without PDL each launch is a gap (RTX 3090: Gemma 4 26B C=1
    // +1.3 %, C=4 +2.1 %, Qwen3.6-35B and Nemotron C=1 +1.2 / +1.4 %; RTX 4090 +2.0 %, GV100
    // +3.0 %). Under PDL it wins too now that the routing router triggers no dependents
    // (moe_router_simt.cu): an early trigger let the routed experts' CTAs sit resident through the
    // router and the shared expert's branch stream waited behind them (RTX 5090, Qwen3.6-35B C=4
    // -6.1 %); triggering at exit it is +1.1 % (#617 K). Its CTAs leave the logits for the one that
    // routes on the ticket page, and in the call's workspace, cleared first, where there is none.
    // With projected BF16 logits the short planner can instead read the scores itself.
    const bool route_in_router =
        router_simt && !c.router_input_logits && short_route(g.experts, c.top_k);
    float* const logits        = route_in_router && page != nullptr
                                     ? reinterpret_cast<float*>(page + arena_tickets::kMoeLogits)
                                     : static_cast<float*>(ws.logits.data);

    // 2. Selection and 3. plan: one launch for a call of at most kPlanWarps tokens.
    const SelectArgs select = select_args(w, c, g, t, logits, static_cast<int*>(ws.ids.data),
                                          static_cast<float*>(ws.weights.data));
    PlanArgs plan;
    {
        plan.ids          = static_cast<const int*>(ws.ids.data);
        plan.assignments  = a;
        plan.top_k        = c.top_k;
        plan.experts      = g.experts;
        plan.job_columns  = job_columns;
        plan.packed_token = static_cast<int*>(ws.packed_token.data);
        plan.slot_of      = static_cast<int*>(ws.slot_of.data);
        plan.job_expert   = static_cast<int*>(ws.job_expert.data);
        plan.job_begin    = static_cast<int*>(ws.job_begin.data);
        plan.job_count    = static_cast<int*>(ws.job_count.data);
        plan.job_total    = static_cast<int*>(ws.job_total.data);
        plan.zero_tickets = run_tickets;
        plan.zero_count   = combine_runs;
    }
    // Programmatic dependent launches (decode chain): each kernel below waits for the previous one
    // before its first load; a copy or a quantizer between two stages keeps the plain launch.
    const bool pdl = device_class().features.pdl && c.pdl;
    // 1. Router logits.
    bool planned = false;
    if (routed == nullptr) {
        GemmArgs args = router_args(w, g, router_input != nullptr ? router_input->data : x.data, t,
                                    logits, pdl);
        if (router_quantizes_x(p)) {
            args.xq        = x.data;
            args.xq_ldx    = g.hidden;
            args.xq_k      = g.hidden;
            args.xq_ld     = static_cast<int>(ws.x_codes.ne[0]);
            args.xq_codes  = static_cast<std::int8_t*>(ws.x_codes.data);
            args.xq_scales = static_cast<float*>(ws.x_scales.data);
            args.xq_sums   = static_cast<float*>(ws.x_sums.data);
            args.xq_lanes  = r8_lanes(w.gate_up);
            args.xq_group  = r8_x_group(w.gate_up);
        }
        if (c.router_input_logits && try_projected_selection(select, args, stream)) {
            launch_plan(plan, stream);
            planned = true;
        } else if (c.router_input_logits) {
            planned = args.xq != nullptr ? try_packed_plan(select, plan, args, stream, pdl)
                                         : try_projected_plan(select, plan, args.x, stream, pdl);
            if (!planned) { launch_projected_router(args, stream); }
        } else if (router_simt) {
            if (route_in_router && page == nullptr) {
                CUDA_CHECK(cudaMemsetAsync(
                    logits, 0, sizeof(float) * static_cast<std::size_t>(t) * g.experts, stream));
            }
            launch_router_simt(args, stream, route_in_router ? &select : nullptr, &plan);
        } else {
            launch_wide_router(router, w, g, p, t, args, stream);
        }
    }
    // 3. Plan (with 2. selection in the same launch when it is short enough).
    if (routed != nullptr) {
        launch_plan(plan, stream);
    } else if (route_in_router || planned) {
        // The router or its fused consumer has published the plan.
    } else if (t <= kPlanWarps) {
        launch_select_plan(select, plan, stream, pdl && (router_simt || c.router_input_logits));
    } else {
        launch_select(select, stream);
        launch_plan(plan, stream);
    }
    // The experts of the call: staged with all of a tiled call's, or now.
    const StagedCall staged =
        routed != nullptr ? *routed->staged
                          : stage_call(w, c, g, x, ws.ids, ws.weights, t, pdl, stream, &plan);
    run_shared_late();
    // Reserve NT=1 for a one-token call. Its gate/up uses token zero
    // and its down projection has one slot per selected expert. Even a
    // custom one-column plan on multiple tokens needs the general route.
    const int r8_slots = std::min(t, std::max(2, p.job_columns));
    GemmArgs grouped;
    grouped.job_expert   = static_cast<const int*>(ws.job_expert.data);
    grouped.job_begin    = static_cast<const int*>(ws.job_begin.data);
    grouped.job_count    = static_cast<const int*>(ws.job_count.data);
    grouped.job_total    = static_cast<const int*>(ws.job_total.data);
    // 4. Gate/up and the activation, per slot. A zero-padded bank reads x widened with zeros.
    const void* gate_up_x = x.data;
    // Volta's HMMA stages read x through the f16 pre-pass, W4A8's and R8's as int8 rows: each
    // writes the zeros itself.
    if (g.input != g.hidden && !p.w4a8_gate_up && !p.volta_hmma && !router_quantizes_x(p)) {
        launch_padded_input(x.data, g.hidden, g.input, t, ws.padded_x.data, stream);
        gate_up_x = ws.padded_x.data;
    }
    // Two banks of two formats (MoeWeights::up): the gate's half, then the up's into its output.
    for (const Weight* half : {&w.gate_up, halves(w) ? &w.up : nullptr}) {
        if (half == nullptr) { break; }
        const Weight& bank     = *half;
        const bool second      = half == &w.up;
        GemmArgs args     = grouped;
        args.w                 = weight_args(bank);
        args.expert_codes      = second ? staged.up : staged.gate_up;
        args.table_experts     = g.experts;
        args.x                 = gate_up_x;
        args.ldx               = g.input;
        args.packed_token = static_cast<const int*>(ws.packed_token.data);
        args.rows         = g.inter;
        const bool gated  = c.activation != MoeActivation::Relu2;
        args.expert_rows       = gated && !halves(w) ? 2 * g.inter : g.inter;
        const bool interleaved = gated && c.gate_up_layout == MoeGateUpLayout::Interleaved;
        args.row_step     = interleaved ? 2 : 1;
        args.up_offset    = interleaved ? 1 : g.inter; // GateUp's second set (Up has one)
        args.bias         = w.gate_up_bias.data;
        args.bias_bf16    = w.gate_up_bias.dtype == DType::BF16;
        args.activation        = static_cast<int>(c.activation) + (second ? kUpHalf : 0);
        args.relu2_clamp       = c.activation == MoeActivation::Relu2 ? c.relu2_clamp : 0.0F;
        args.alpha        = c.alpha;
        args.limit        = c.limit;
        args.out_bf16     = ws.mid.data;
        args.pdl               = pdl && gate_up_x == x.data && !p.w4a8_gate_up;
        // A non-gated expert reads its one up row once, not as both sets of a gated one.
        const Stage first = halves(w) ? Stage::Half : gated ? Stage::GateUp : Stage::Up;
        args.ldo          = mid_row(g, p);
        if (p.volta_hmma) {
            if (!second) {
                launch_volta_x_f16(x.data, g.hidden, t, g.hidden, g.input, ws.x_h.data, stream);
            }
            args.xh        = ws.x_h.data;
            args.ldxh      = g.input;
            args.sub_tiles = p.job_columns / kVoltaHmmaSlots;
            launch_moe_volta_hmma(
                generic::codec_of(bank), is_frag(bank), first, args,
                dim3(blocks(g.inter, kVoltaHmmaRows), static_cast<unsigned>(jobs * args.sub_tiles)),
                stream);
        } else if (p.w4a8_gate_up) {
            const auto xq  = w4a8_buffers(ws.x_codes, ws.x_scales, ws.x_sums);
            const bool mx  = mx8_banks(w);
            const int rows = moe_w4a8_tile_rows(p.job_columns);
            const dim3 grid(blocks(g.inter, first == Stage::GateUp ? rows / 2 : rows),
                            static_cast<unsigned>(jobs));
            args.w4a8_columns = p.job_columns;
            args.w4a8_ctas    = g_w4a8_ctas.load(std::memory_order_relaxed);
            set_sm_memory(args, bank);
            if (a4x2_plan(w, p)) {
                launch_moe_a4x2_quantize(x.data, g.hidden, g.hidden, t, xq, stream);
                launch_moe_a4x2(first, false, args, xq.view(), jobs, stream);
            } else if (mx8_wide) {
                launch_moe_mx8_wide_quantize(x.data, g.hidden, g.hidden, t, xq, stream);
                launch_moe_a4x2(first, true, args, xq.view(), jobs, stream);
            } else if (mx) {
                launch_moe_mx8_quantize(x.data, g.hidden, g.hidden, t, xq, stream);
                if (!launch_moe_w4a8_mx(generic::codec_of(bank), first, args, xq.view(), grid,
                                        stream)) {
                    fail("no block-scaled MoE tile for this expert format");
                }
            } else {
                if (!second) {
                    launch_moe_w4a8_quantize(x.data, g.hidden, g.hidden, t, xq, stream);
                }
                launch_w4a8(generic::codec_of(bank), is_frag(bank), first, args, xq.view(), grid,
                            stream);
            }
        } else if (p.fp16_gate_up) {
            launch_moe_wide(generic::codec_of(bank), is_frag(bank), first, args, t, jobs,
                            ws.x_fp16.data, static_cast<float*>(ws.x_fp16_scales.data), stream);
        } else if (p.gate_up_r8 >= 0) {
            args.x_codes   = static_cast<const std::int8_t*>(ws.x_codes.data);
            args.x_scales  = static_cast<const float*>(ws.x_scales.data);
            args.x_sums    = static_cast<const float*>(ws.x_sums.data);
            args.x_ld      = static_cast<int>(ws.x_codes.ne[0]);
            args.x_group   = r8_x_group(bank);
            args.r8_lanes  = r8_lanes(bank);
            const int rows = r8_schedule_info(p.gate_up_r8).rows_per_cta() * (32 / args.r8_lanes);
            launch_r8_gemm(generic::codec_of(bank), is_frag(bank), first, p.gate_up_r8, r8_slots,
                           args, dim3(blocks(g.inter, rows), static_cast<unsigned>(jobs)), stream);
        } else {
            const auto s   = schedule_info(p.gate_up_schedule);
            args.sub_tiles = sub_tiles(p.gate_up_schedule);
            launch_gemm(generic::codec_of(bank), is_frag(bank), first, p.gate_up_schedule, args,
                        dim3(blocks(g.inter, s.rows_per_cta()),
                             static_cast<unsigned>(jobs * args.sub_tiles)),
                        stream);
        }
    }
    // 5. Down, per slot.
    {
        GemmArgs args      = grouped;
        args.w             = weight_args(w.down);
        args.expert_codes  = staged.down;
        args.table_experts = g.experts;
        args.x             = ws.mid.data;
        args.ldx           = mid_row(g, p);
        args.rows        = g.hidden;
        args.expert_rows = g.hidden;
        args.bias        = w.down_bias.data;
        args.bias_bf16   = w.down_bias.dtype == DType::BF16;
        args.out_bf16    = ws.y.data;
        args.ldo         = g.hidden;
        args.pdl         = pdl && !p.w4a8_down;
        if (p.volta_hmma) {
            args.xh        = ws.mid.data; // f16 halves, as the gate/up stage wrote them
            args.ldxh      = g.inter;
            args.sub_tiles = p.job_columns / kVoltaHmmaSlots;
            launch_moe_volta_hmma(generic::codec_of(w.down), is_frag(w.down), Stage::Down, args,
                                  dim3(blocks(g.hidden, kVoltaHmmaRows),
                                       static_cast<unsigned>(jobs * args.sub_tiles)),
                                  stream);
        } else if (p.w4a8_down) {
            const auto mq  = w4a8_buffers(ws.mid_codes, ws.mid_scales, ws.mid_sums);
            const dim3 grid(blocks(g.hidden, moe_w4a8_tile_rows(p.job_columns)),
                            static_cast<unsigned>(jobs));
            args.w4a8_columns = p.job_columns;
            args.w4a8_ctas    = g_w4a8_ctas.load(std::memory_order_relaxed);
            set_sm_memory(args, w.down);
            if (a4x2_plan(w, p)) {
                launch_moe_a4x2_quantize(ws.mid.data, g.inter, g.inter, a, mq, stream);
                launch_moe_a4x2(Stage::Down, false, args, mq.view(), jobs, stream);
            } else if (mx8_wide) {
                launch_moe_mx8_wide_quantize(ws.mid.data, g.inter, g.inter, a, mq, stream);
                launch_moe_a4x2(Stage::Down, true, args, mq.view(), jobs, stream);
            } else if (mx8_banks(w)) {
                launch_moe_mx8_quantize(ws.mid.data, g.inter, g.inter, a, mq, stream);
                if (!launch_moe_w4a8_mx(generic::codec_of(w.down), Stage::Down, args, mq.view(),
                                        grid, stream)) {
                    fail("no block-scaled MoE tile for this expert format");
                }
            } else {
                launch_moe_w4a8_quantize(ws.mid.data, g.inter, g.inter, a, mq, stream);
                launch_w4a8(generic::codec_of(w.down), is_frag(w.down), Stage::Down, args,
                            mq.view(), grid, stream);
            }
        } else if (p.fp16_down) {
            launch_moe_wide(generic::codec_of(w.down), is_frag(w.down), Stage::Down, args, a, jobs,
                            ws.mid.data, static_cast<float*>(ws.mid_fp16_scales.data), stream);
        } else if (p.down_r8 >= 0) {
            args.r8_lanes  = r8_lanes(w.down);
            const int rows = r8_schedule_info(p.down_r8).rows_per_cta() * (32 / args.r8_lanes);
            if (fused_combine) {
                args.combine_tickets = run_tickets;
                args.combine         = combine_args(ws, g, c, epilogue, out, t, false);
            }
            launch_r8_gemm(generic::codec_of(w.down), is_frag(w.down), Stage::Down, p.down_r8,
                           r8_slots, args,
                           dim3(blocks(g.hidden, rows), static_cast<unsigned>(jobs)), stream);
        } else {
            const auto s   = schedule_info(p.down_schedule);
            args.sub_tiles = sub_tiles(p.down_schedule);
            launch_gemm(generic::codec_of(w.down), is_frag(w.down), Stage::Down,
                        p.down_schedule, args,
                        dim3(blocks(g.hidden, s.rows_per_cta()),
                             static_cast<unsigned>(jobs * args.sub_tiles)),
                        stream);
        }
    }
    // The shared expert (forked at the top of the call, or here on the stream).
    if (branch != nullptr) {
        CUDA_CHECK(cudaEventRecord(branch->join, branch->stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, branch->join, 0));
        // Launched on the branch, its calls told the companion of a captured graph nothing.
        WeightWalk::passes(stream, static_cast<std::uint64_t>(
                                       bank_bytes(w.shared_gate_up) + bank_bytes(w.shared_down) +
                                       (present(w.shared_up) ? bank_bytes(w.shared_up) : 0.0)));
    } else {
        run_shared(stream, &workspace);
    }
    // 6. Combine (unless the R8 down stage's last CTAs did it).
    if (!fused_combine) {
        // After the join the stream's previous work is the shared branch's too: a plain launch.
        const auto args = combine_args(ws, g, c, epilogue, out, t, pdl && branch == nullptr);
        if (consumer && !w.offloaded && !staged.cpu_merge &&
            consumer->launch(args, consumer->context, stream)) {
            consumer->used = true;
        } else {
            launch_combine(args, stream);
        }
    }
    // 7. The CPU experts' sums (ops/host_moe), once the pool has answered.
    if (staged.cpu_merge) {
        launch_cpu_merge(w.cpu_mailbox, w.cpu_y_offset, w.cpu_state,
                         static_cast<std::uint16_t*>(out.data), t, g.hidden, stream);
    }
    // 8. A tiled call's next layer waits for its last tile.
    if (routed == nullptr && staged.prestage_next != nullptr) {
        start_prestage(w, *staged.prestage_next, g, stream);
    }
}

// A wide call of offloaded experts (kMoeOffloadTile): every token routed, all their missed experts
// copied once, and the experts computed over tiles of the tokens, whose workspace is a tile's.
void run_tiles(const Tensor& x, const MoeWeights& w, const MoeConfig& c, MoeEpilogue epilogue,
               Tensor& out, WorkspaceArena& workspace, cudaStream_t stream,
               const Tensor* router_input, const std::function<MoePlan(std::int32_t)>& plan_of) {
    const Geometry g        = validate(w, c);
    const std::int32_t t    = x.ne[1];
    check_router_input(w, c, g, t, router_input);
    const bool pdl          = device_class().features.pdl && c.pdl;
    auto scope              = workspace.scope();
    Tensor ids              = workspace.alloc(DType::I32, {c.top_k, t});
    Tensor weights          = workspace.alloc(DType::FP32, {c.top_k, t});
    const std::int32_t tile = moe_offload_tile(t);
    {
        auto routing  = workspace.scope();
        Tensor logits = workspace.alloc(DType::FP32, {g.experts, tile});
        for (std::int32_t at = 0; at < t; at += tile) {
            const std::int32_t n = std::min(tile, t - at);
            const MoePlan p      = plan_of(n);
            const Tensor seen    = (router_input != nullptr ? *router_input : x).slice(1, at, n);
            auto* const values   = static_cast<float*>(logits.data);
            const GemmArgs args  = router_args(w, g, seen.data, n, values, pdl);
            if (c.router_input_logits) {
                launch_projected_router(args, stream);
            } else {
                launch_wide_router(router_kernel(w, g, p, n), w, g, p, n, args, stream);
            }
            launch_select(select_args(w, c, g, n, values,
                                      static_cast<int*>(ids.slice(1, at, n).data),
                                      static_cast<float*>(weights.slice(1, at, n).data)),
                          stream);
        }
    }
    const StagedCall staged = stage_call(w, c, g, x, ids, weights, t, pdl, stream);
    for (std::int32_t at = 0; at < t; at += tile) {
        const std::int32_t n = std::min(tile, t - at);
        const RoutedTokens routed{ids.slice(1, at, n), weights.slice(1, at, n), &staged};
        Tensor part = out.slice(1, at, n);
        run(x.slice(1, at, n), w, c, epilogue, part, workspace, stream, plan_of(n), nullptr,
            &routed);
    }
    if (staged.prestage_next != nullptr) { start_prestage(w, *staged.prestage_next, g, stream); }
}

} // namespace

bool moe_r8_down_fuses_combine(const MoeWeights& weights, const MoeConfig& config, int down_r8) {
    return r8_down_fuses_combine(weights, validate(weights, config), down_r8);
}

MoeRouterKernel moe_router_kernel(const MoeWeights& weights, const MoeConfig& config,
                                  const MoePlan& plan, std::int32_t tokens) {
    return router_kernel(weights, validate(weights, config), plan, tokens);
}

void set_mx8(bool enabled) { g_mx8.store(enabled, std::memory_order_relaxed); }

void set_mx8_wide_slots(int slots) { g_mx8_wide_slots.store(slots, std::memory_order_relaxed); }

void set_fused_combine(bool enabled) { g_fused_combine.store(enabled, std::memory_order_relaxed); }

void set_staged_router(bool enabled) { g_staged_router.store(enabled, std::memory_order_relaxed); }

void set_w4a8_ctas(int ctas) { g_w4a8_ctas.store(ctas, std::memory_order_relaxed); }

static void run_selected(const Tensor& x, const MoeWeights& w, const MoeConfig& c,
                         MoeEpilogue epilogue, Tensor& out, WorkspaceArena& workspace,
                         cudaStream_t stream, const MoePlan& p, const Tensor* router_input,
                         CombineConsumer* consumer) {
    if ((w.gate_up_experts != nullptr) != (w.down_experts != nullptr)) {
        throw std::invalid_argument(
            "moe: expert relocation needs both the gate/up and down tables");
    }
    run(x, w, c, epilogue, out, workspace, stream, p, router_input, nullptr, consumer);
}

void moe_with_plan(const Tensor& x, const MoeWeights& w, const MoeConfig& c, MoeEpilogue epilogue,
                   Tensor& out, WorkspaceArena& workspace, cudaStream_t stream, const MoePlan& p,
                   const Tensor* router_input) {
    run_selected(x, w, c, epilogue, out, workspace, stream, p, router_input, nullptr);
}

namespace {

// Under NINFERNO_MOE_PLAN_RECORD=<file>: each distinct call of the op (both banks' formats and
// layouts, the geometry, the expert policy, T, the route profile, the device class) appended once
// as "<gate_up> <down> E<n> k<n> H<n>[ pad<n>] F<n> p<policy> T=<n> <speed|prefill|invariant>
// <plan> <authority>", the layer named as the MoE plan goldens name it (H the router's K, pad the
// gate/up bank's extra K) and a ggml_frag_v1 bank marked "<format>.frag": which plan and which
// authority of select_plan's cascade a model's MoE layers take (#1166). The query is
// moe_plan_query, select_plan with its reason; it runs once per distinct call. A file that cannot
// be written is reported once on stderr.
void record_plan(const MoeWeights& w, const MoeConfig& c, std::int32_t t, bool prefill) {
    static const char* path = std::getenv("NINFERNO_MOE_PLAN_RECORD");
    if (path == nullptr || *path == 0) return;
    const bool invariant = invariant_routes_active();
    std::uint32_t pci    = 0;
    int sms              = 0;
    try {
        const auto& d = device_class();
        pci           = d.pci_device_id;
        sms           = d.sms;
    } catch (const std::exception&) {}
    using Key =
        std::tuple<int, int, int, int, int, std::int32_t, std::int32_t, std::int32_t, std::int32_t,
                   std::int32_t, int, std::int32_t, bool, bool, std::uint32_t, int>;
    static std::mutex mutex;
    static std::set<Key> seen;
    static bool warned = false;
    const Key key{static_cast<int>(w.gate_up.qtype),
                  static_cast<int>(w.gate_up.layout),
                  halves(w) ? static_cast<int>(w.up.qtype) : -1,
                  static_cast<int>(w.down.qtype),
                  static_cast<int>(w.down.layout),
                  w.router.n,
                  c.top_k,
                  w.router.k,
                  w.gate_up.k,
                  w.down.k,
                  static_cast<int>(w.expert_policy),
                  t,
                  prefill && !invariant,
                  invariant,
                  pci,
                  sms};
    const std::lock_guard lock(mutex);
    if (!seen.insert(key).second) return;
    std::ofstream file(path, std::ios::app);
    const auto failed = [&] {
        // A failed write leaves the key unseen, so the next call of this shape tries again.
        seen.erase(key);
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "NINFERNO_MOE_PLAN_RECORD: cannot write %s\n", path);
        }
    };
    // An unwritable path costs only the failed open, not a second plan query.
    if (!file.is_open()) return failed();
    const MoePlanQuery q = moe_plan_query(w, c, t, prefill);
    const auto bank      = [](const Weight& b) {
        return std::string(generic::qtype_name(b.qtype)) +
               (b.layout == QuantLayout::GgmlFrag ? ".frag" : "");
    };
    const std::int32_t pad = w.gate_up.k - w.router.k;
    file << bank(w.gate_up) << (halves(w) ? "+" + bank(w.up) : std::string()) << ' ' << bank(w.down)
         << " E" << w.router.n << " k" << c.top_k << " H" << w.router.k
         << (pad != 0 ? " pad" + std::to_string(pad) : std::string()) << " F" << w.down.k << " p"
         << static_cast<int>(w.expert_policy) << " T=" << t
         << (invariant ? " invariant "
             : prefill ? " prefill "
                       : " speed ")
         << plan_name(q.plan) << ' ' << authority_name(q.authority) << '\n';
    file.flush();
    if (!file.good()) failed();
}

} // namespace

} // namespace detail::moe

std::uint64_t moe_expected_bytes(const MoeWeights& w, const MoeConfig& c, std::int32_t tokens) {
    const std::int32_t experts = w.router.n;
    if (experts <= 0) return 0;
    return static_cast<std::uint64_t>(
        detail::moe::expected_experts_touched(experts, c.top_k, tokens) / experts *
        (detail::moe::bank_bytes(w.gate_up) +
         (w.up.qdata != nullptr ? detail::moe::bank_bytes(w.up) : 0.0) +
         detail::moe::bank_bytes(w.down)));
}

void moe(const Tensor& x, const MoeWeights& w, const MoeConfig& c, MoeEpilogue epilogue,
         Tensor& out, WorkspaceArena& workspace, cudaStream_t stream,
         const Tensor* router_input) {
    detail::moe::moe_with_consumer(x, w, c, epilogue, out, workspace, stream, router_input,
                                   nullptr);
}

void detail::moe::moe_with_consumer(const Tensor& x, const MoeWeights& w, const MoeConfig& c,
                                    MoeEpilogue epilogue, Tensor& out, WorkspaceArena& workspace,
                                    cudaStream_t stream, const Tensor* router_input,
                                    CombineConsumer* consumer) {
    const std::int32_t t = x.ne[1];
    if (w.offloaded && t > kMoeOffloadTile) {
        detail::moe::run_tiles(
            x, w, c, epilogue, out, workspace, stream, router_input, [&](std::int32_t n) {
                detail::moe::record_plan(w, c, n, prefill_routes_active());
                return detail::moe::select_plan(w, c, n, prefill_routes_active());
            });
        WeightWalk::passes(stream, moe_expected_bytes(w, c, t));
        return;
    }
    const auto plan = detail::moe::select_plan(w, c, t, prefill_routes_active());
    detail::moe::record_plan(w, c, t, prefill_routes_active());
    detail::moe::run_selected(x, w, c, epilogue, out, workspace, stream, plan, router_input,
                              consumer);
    WeightWalk::passes(stream, moe_expected_bytes(w, c, t));
}

namespace {

// The rows of an NVFP4 scale tile, and of the blocks its words are interleaved by: the scales of
// row r, of 64 values a word, are 16 bytes from those of row r + 1 within a block, and the four
// blocks lie a word apart.
constexpr std::size_t kScaleTileRows  = 128;
constexpr std::size_t kScaleTileBlock = 32;
constexpr std::size_t kScaleTileBytes = 512;

constexpr std::size_t scale_tile_rows(std::size_t rows) {
    return (rows + kScaleTileRows - 1) / kScaleTileRows * kScaleTileRows;
}

} // namespace

bool moe_shares_scale_tiles(const Weight& bank, std::int32_t experts) noexcept {
    return bank.qtype == QType::NVFP4 && bank.scales != nullptr && experts > 0 &&
           static_cast<std::size_t>(bank.n / experts) % kScaleTileRows != 0;
}

void moe_own_scale_tiles(const Weight& bank, std::int32_t experts, const std::uint8_t* scales,
                         std::uint8_t* out) {
    const std::size_t bytes = moe_expert_plane_bytes(bank, experts)[2]; // refuses what cannot move
    const auto rows         = static_cast<std::size_t>(bank.n / experts);
    const auto k =
        static_cast<std::size_t>(bank.padded_shape[1] > 0 ? bank.padded_shape[1] : bank.k);
    const std::size_t across = k / 64; // tiles
    // Where the words of a block of 32 rows start in the tile `t` of its 128.
    const auto word = [&](std::size_t row, std::size_t t) {
        return (row / kScaleTileRows * across + t) * kScaleTileBytes +
               row % kScaleTileRows / kScaleTileBlock * 4;
    };
    for (std::size_t e = 0; e < static_cast<std::size_t>(experts); ++e, out += bytes) {
        std::memset(out, 0, bytes); // the rows that fill the last tile up
        for (std::size_t row = 0; row < rows; row += kScaleTileBlock) {
            for (std::size_t t = 0; t < across; ++t) {
                const std::uint8_t* from = scales + word(e * rows + row, t);
                std::uint8_t* to         = out + word(row, t);
                for (std::size_t r = 0; r < kScaleTileBlock; ++r) {
                    std::memcpy(to + r * 16, from + r * 16, 4);
                }
            }
        }
    }
}

std::array<std::size_t, 3> moe_expert_plane_bytes(const Weight& bank, std::int32_t experts) {
    if (experts <= 0 || bank.n % experts != 0) {
        throw std::invalid_argument("moe_expert_plane_bytes: the bank is not whole experts");
    }
    const auto rows = static_cast<std::size_t>(bank.n / experts);
    const auto k =
        static_cast<std::size_t>(bank.padded_shape[1] > 0 ? bank.padded_shape[1] : bank.k);
    if (bank.qtype == QType::BF16 && bank.qhigh == nullptr && bank.scales == nullptr) {
        return {rows * k * 2, 0, 0};
    }
    // NVFP4: codes [N, K/2], then a byte of scale per 16 values in tiles of 128 rows and 64 values,
    // the tiles of 128 rows one after another: an expert of whole tiles is a run of each plane,
    // and another's scales take tiles of its own (moe_own_scale_tiles). The divisors are the bank's
    // (moe_expert_planes finds the expert's).
    if (bank.qtype == QType::NVFP4 && bank.scales != nullptr) {
        if (rows % kScaleTileBlock != 0 || k % 64 != 0) {
            throw std::invalid_argument("--expert-offload: the experts of this NVFP4 file have " +
                                        std::to_string(rows) +
                                        " rows, not whole blocks of 32, and cannot be moved one "
                                        "by one: drop it, or use a GGUF");
        }
        return {rows * (k / 2), 0, scale_tile_rows(rows) * (k / 16)};
    }
    // MXFP4 (core/weight.h): codes [N, K/2] in one plane, the E8M0 exponents [N, K/32] in the
    // scale plane; an expert is its rows of each.
    if (bank.qtype == QType::MXFP4 && bank.scales != nullptr && bank.qhigh == nullptr) {
        if (k % 32 != 0) { throw std::invalid_argument("moe_expert_plane_bytes: MXFP4 K % 32"); }
        return {rows * (k / 2), 0, rows * (k / 32)};
    }
    if (is_ggml_block(bank.qtype)) {
        const auto blocks = k / ggml_block_values(bank.qtype);
        // In fragment order too a format of whole blocks (Q4_K, Q5_K) is one plane.
        const auto p = ggml_plane_bytes(bank.qtype);
        if (bank.layout == QuantLayout::GgmlBlocks ||
            (bank.layout == QuantLayout::GgmlFrag &&
             (p.code == 0 || (bank.qhigh == nullptr && bank.scales == nullptr)))) {
            return {rows * blocks * ggml_block_bytes(bank.qtype), 0, 0};
        }
        if (bank.layout == QuantLayout::GgmlPlanes || bank.layout == QuantLayout::GgmlFrag) {
            return {rows * blocks * p.code, bank.qhigh != nullptr ? rows * blocks * p.high : 0,
                    bank.scales != nullptr ? rows * blocks * p.scale : 0};
        }
    }
    // The groupwise formats (generic_gemm.cuh GroupwiseG64Decoder, the Q8 decoder): row r's groups
    // are r * groups_per_row onward in every plane, 32 code bytes a group (4-bit codes of 64
    // values, or 8-bit codes of 32), 8 (Q5) or 16 (Q6) high bytes a 64-value group, one binary16
    // scale a group. A Qwen4 artifact of the default recipe (q4) and a GGUF's Q8_0 experts.
    const bool g64 = bank.qtype == QType::Q4_G64_FP16 || bank.qtype == QType::Q5_G64_FP16 ||
                     bank.qtype == QType::Q6_G64_FP16;
    if ((g64 || bank.qtype == QType::Q8_G32_FP16) && bank.layout == QuantLayout::RowSplit &&
        bank.scales != nullptr) {
        const std::size_t group = g64 ? 64 : 32;
        if (k % group != 0) {
            throw std::invalid_argument("moe_expert_plane_bytes: K is not whole groups");
        }
        const std::size_t groups = rows * (k / group);
        const std::size_t high   = bank.qtype == QType::Q5_G64_FP16   ? 8
                                   : bank.qtype == QType::Q6_G64_FP16 ? 16
                                                                      : 0;
        return {groups * 32, bank.qhigh != nullptr ? groups * high : 0, groups * 2};
    }
    throw std::invalid_argument(
        "moe_expert_plane_bytes: not a ggml, groupwise, MXFP4, NVFP4 or BF16 bank");
}

MoeExpertSlot moe_expert_slot(const MoeWeights& w, std::int32_t experts) {
    MoeExpertSlot out;
    const Weight* banks[kExpertPlanes / 3] = {&w.gate_up, &w.down,
                                              w.up.qdata != nullptr ? &w.up : nullptr};
    for (std::size_t q = 0; q < out.plane.size(); q += 3) {
        if (banks[q / 3] == nullptr) { continue; }
        std::ranges::copy(moe_expert_plane_bytes(*banks[q / 3], experts), &out.plane[q]);
    }
    for (std::size_t q = 0; q < out.plane.size(); ++q) {
        out.at[q] = out.bytes;
        out.bytes += (out.plane[q] + 255) & ~std::size_t(255);
    }
    return out;
}

bool moe_prefetch(const MoeWeights& w, const MoeConfig& config, const int* ids, int assignments,
                  int ctas, cudaStream_t stream) {
    if (w.gate_up_experts == nullptr || w.device_cache == nullptr || w.prefetch_plan == nullptr ||
        w.fetch_box != nullptr || w.device_cache->slots <= 0 || assignments <= 0) {
        return false;
    }
    const detail::moe::Geometry g = detail::moe::validate(w, config);
    detail::moe::StageArgs s;
    if (!detail::moe::stage_layer(s, w, g.experts)) { return false; }
    if (g.experts > detail::moe::kStageMaxExperts ||
        !detail::moe::call_admits(*w.device_cache, assignments)) {
        return false;
    }
    s.ids         = ids;
    s.assignments = assignments;
    s.admits      = true;
    s.plan        = w.prefetch_plan;
    detail::moe::launch_prefetch(s, ctas > 0 ? ctas : std::max(16, device_class().sms / 4), stream);
    return true;
}

namespace {

detail::moe::StageArgs lent_layer(const MoeWeights& w, int first, int count) {
    if (w.device_cache == nullptr || w.gate_up_experts == nullptr || w.stage_plan == nullptr ||
        w.fetch_box != nullptr || first < 0 || count < 1 || first + count > w.device_cache->slots ||
        count > detail::moe::kStageMaxExperts) {
        throw std::invalid_argument("moe: a layer lends slots of a device cache over banks in host "
                                    "memory");
    }
    detail::moe::StageArgs s;
    if (!detail::moe::stage_layer(s, w, w.router.n)) {
        throw std::invalid_argument("moe: a layer lends slots of whole 16-byte planes");
    }
    s.plan = w.stage_plan;
    return s;
}

} // namespace

void moe_lend_batch(std::span<const MoeLoan> layers, cudaStream_t stream) {
    if (layers.size() > kMoeLoanLayers)
        throw std::invalid_argument("moe: too many layers in a cache loan batch");
    if (layers.size() < 4) {
        for (const auto& layer : layers) moe_lend(*layer.weights, 0, layer.count, stream);
        return;
    }
    detail::moe::LoanBatch rows{};
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        rows.layers[i] =
            detail::moe::loan_entry(lent_layer(*layer.weights, 0, layer.count), layer.count);
    }
    detail::moe::launch_loan_batch(rows, static_cast<int>(layers.size()), stream);
}

void moe_lend(const MoeWeights& w, int first, int count, cudaStream_t stream) {
    detail::moe::launch_lend(lent_layer(w, first, count), first, count, stream);
}

void moe_take_back(const MoeWeights& w, int first, int count, cudaStream_t stream) {
    detail::moe::launch_take_back(lent_layer(w, first, count), first, count,
                                  std::min(device_class().sms, 32), stream);
}

LinearPolicy moe_policy(LinearPolicy gate_up, LinearPolicy down) {
    if (!allows_a8(gate_up) || !allows_a8(down)) { return LinearPolicy::A16Only; }
    return allows_a4(gate_up) || allows_a4(down) ? LinearPolicy::AllowA4 : LinearPolicy::AllowA8;
}

LinearPolicy shared_moe_policy(LinearPolicy gate_up, LinearPolicy down) {
    return moe_policy(gate_up, down);
}

} // namespace ninferno::ops
