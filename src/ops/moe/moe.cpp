// The generic MoE Op: validation, route choice, workspace layout and the launch sequence
// (include/ninferno/ops/moe.h, src/ops/moe/moe_internal.h).
#include "ninferno/ops/moe.h"

#include "core/device.h" // CUDA_CHECK
#include "core/device_class.h"
#include "core/measured_boards.h"
#include "core/format_facts.h"
#include "core/ggml_frag.h"
#include "core/layout.h"
#include "core/moe_w4a8_blocks.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/route_table.h"
#include "ops/common/math.h"
#include "ops/common/native_nvfp4.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_select_detail.h"
#include "ops/generic/route_table.h"
#include "ops/host_moe/host_moe.h"
#include "ops/moe/moe_internal.h"
#include "ops/moe/moe_regime_rules.h"
#include "ops/common/arch_limits.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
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

void launch_r8_gemm(generic::WeightCodec codec, bool frag, Stage stage, int schedule, int tokens,
                    const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    if (launch_r8_gemm_iq2(codec, frag, stage, schedule, tokens, args, grid, stream) ||
        launch_r8_gemm_iq3(codec, frag, stage, schedule, tokens, args, grid, stream) ||
        launch_r8_gemm_kquant(codec, frag, stage, schedule, tokens, args, grid, stream) ||
        launch_r8_gemm_ggml4(codec, frag, stage, schedule, tokens, args, grid, stream) ||
        launch_r8_gemm_native(codec, frag, stage, schedule, tokens, args, grid, stream)) {
        return;
    }
    throw std::invalid_argument("moe: no grouped R8 kernel for this expert format");
}

namespace {

// The two route choices tests compare against their alternatives (set_mx8, set_fused_combine).
std::atomic<bool> g_mx8{true};
std::atomic<bool> g_fused_combine{true};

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
    const int sets   = gated ? 2 : 1;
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
    require_weight(w.down, "down", true);
    require_vector(w.router_bias, g.experts, "router_bias", false);
    require_vector(w.selection_bias, g.experts, "selection_bias", true);
    require_vector(w.expert_scale, g.experts, "expert_scale", true);
    require_vector(w.gate_up_bias, static_cast<std::int64_t>(w.gate_up.n), "gate_up_bias", false);
    require_vector(w.down_bias, static_cast<std::int64_t>(w.down.n), "down_bias", false);
    // Relocated experts are read at row 0 of their own planes; the expert biases are indexed by
    // that row, so a bank with biases cannot be relocated (yet).
    if (w.gate_up_experts != nullptr &&
        (w.gate_up_bias.data != nullptr || w.down_bias.data != nullptr)) {
        fail("relocated experts (gate_up_experts) take no expert biases");
    }
    g.shared = present(w.shared_gate_up);
    if (g.shared != present(w.shared_down)) { fail("shared_gate_up and shared_down go together"); }
    if (g.shared) {
        if (w.shared_gate_up.k != g.hidden || w.shared_gate_up.n % sets != 0 ||
            w.shared_down.n != g.hidden || w.shared_down.k != w.shared_gate_up.n / sets) {
            fail(gated ? "shared expert must be gate_up [2Fs, H] and down [H, Fs]"
                       : "a non-gated shared expert must be up [Fs, H] and down [H, Fs]");
        }
        if (c.activation != MoeActivation::SwiGlu && c.activation != MoeActivation::Relu2) {
            fail("a shared expert needs SwiGlu or Relu2");
        }
        if (!generic::supports(w.shared_gate_up) || !generic::supports(w.shared_down) ||
            w.shared_gate_up.k_order != nullptr || w.shared_down.k_order != nullptr) {
            fail("shared expert format the generic path cannot read");
        }
        g.shared_inter = w.shared_gate_up.n / sets;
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

// Route choice. Decode widths (T <= 16, or any T outside the prefill profile below 64) stream
// weights with K split across warps; the prefill profile's calls of 17 tokens or more take one
// WarpsK == 1 schedule, so a token's bytes do not depend on the call.


constexpr int kWideSplit8      = 7; // 1 x 8 warps, 16 rows x 32 columns
constexpr int kWideSplit4      = 8; // 1 x 4 warps, 16 rows x 32 columns

// The invariant route profile (prefill_routes.h): the streaming K split of every stage at every
// T, eight columns per CTA through T = 8 and 32 above (the order depends on WarpsK alone).
MoePlan invariant_plan(const Geometry& g, std::int32_t tokens) {
    const auto wide = [&](int schedule) {
        if (tokens <= 8) { return schedule; }
        return schedule == 0 ? kWideSplit8 : schedule == 1 ? kWideSplit4 : kPrefillSchedule;
    };
    MoePlan p;
    p.router_schedule  = wide(streaming_schedule(g.hidden));
    p.gate_up_schedule = wide(streaming_schedule(g.input));
    p.down_schedule    = wide(streaming_schedule(g.inter));
    p.job_columns      = 8;
    for (const int s : {p.gate_up_schedule, p.down_schedule}) {
        p.job_columns = std::max(p.job_columns, schedule_info(s).tokens_per_cta());
    }
    return p;
}

MoePlan plan_for(const Geometry& g, std::int32_t tokens, bool prefill) {
    MoePlan p;
    const bool wide = (prefill && tokens >= kMoeBandEdgeTokens) || tokens >= 64;
    if (wide) {
        p.router_schedule = p.gate_up_schedule = p.down_schedule = kPrefillSchedule;
        p.job_columns = kJobColumns;
    } else {
        p.router_schedule  = streaming_schedule(g.hidden);
        p.gate_up_schedule = streaming_schedule(g.input);
        p.down_schedule    = streaming_schedule(g.inter);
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
    // The call's last-block tickets (#882): [0] the SIMT router's route ticket, then the fused
    // combine's run tickets (combine_ticket_count). They were device globals, shared by every
    // engine's MoE on the GPU: two grids in flight on one counter could elect a last CTA early.
    Tensor tickets;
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

// The router's CTAs quantize x for an R8 gate/up (GemmArgs::xq) where x is the bank's input as
// it is (no zero-padded copy).
// FUSION-SITE: moe_router_quantize_x
bool router_quantizes_x(const Geometry& g, const MoePlan& p, std::int32_t tokens) {
    return p.gate_up_r8 >= 0 && !p.w4a8() && g.input == g.hidden && tokens <= kR8Tokens;
}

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
    if (p.volta_hmma && !router_quantizes_x(g, p, tokens) && bf16 && g.hidden % 64 == 0) {
        return MoeRouterKernel::VoltaHmma;
    }
    return MoeRouterKernel::RegisterMma;
}

// What one run() of a call does: all of it, or for a call of more than kMoeTileTokens tokens
// (run_tiled) its routing and staging over every token, then each tile's plan and experts.
enum class CallPart {
    Whole,
    Route,
    Tile
};

template <class Arena>
Workspace allocate(Arena& arena, const Geometry& g, const MoeConfig& c, std::int32_t tokens,
                   const MoePlan& p, CallPart part = CallPart::Whole) {
    Workspace w;
    const std::int32_t a    = tokens * c.top_k;
    const std::int32_t jobs = max_jobs(a, g.experts, p.job_columns);
    // A tile reads the routing the whole call took (run_tiled holds it).
    if (part != CallPart::Tile) {
        w.logits  = arena.alloc(DType::FP32, {g.experts, tokens});
        w.ids     = arena.alloc(DType::I32, {a});
        w.weights = arena.alloc(DType::FP32, {a});
    }
    if (part == CallPart::Route) {
        w.tickets = arena.alloc(DType::I32, {1 + combine_ticket_count(g)});
        return w;
    }
    w.packed_token = arena.alloc(DType::I32, {a});
    w.slot_of      = arena.alloc(DType::I32, {a});
    w.job_expert   = arena.alloc(DType::I32, {jobs});
    w.job_begin    = arena.alloc(DType::I32, {jobs});
    w.job_count    = arena.alloc(DType::I32, {jobs});
    w.job_total    = arena.alloc(DType::I32, {1});
    w.mid          = arena.alloc(DType::BF16, {g.inter, a});
    w.y            = arena.alloc(DType::BF16, {g.hidden, a});
    // Volta's HMMA stages read x through the f16 pre-pass, which writes the padding zeros itself.
    if (g.input != g.hidden && !p.volta_hmma) {
        w.padded_x = arena.alloc(DType::BF16, {g.input, tokens});
    }
    if (p.volta_hmma) { w.x_h = arena.alloc(DType::FP16, {g.input, tokens}); }
    if (p.w4a8_gate_up || router_quantizes_x(g, p, tokens)) {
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
    // Last, so the buffers above keep their offsets.
    w.tickets = arena.alloc(DType::I32, {1 + combine_ticket_count(g)});
    return w;
}

// A bank whose experts can be relocated (MoeWeights::gate_up_experts / down_experts): row-major
// planes whose rows are intrinsic, without per-source divisors (not NVFP4).
bool relocatable_bank(const Weight& w) { return w.weight_divisors == nullptr; }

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
    const BankRefusal gate_up = w4a8_bank_refusal(w, w.gate_up);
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
    return admits(w.gate_up) && admits(w.down) && g.input % 4 == 0 && g.hidden % 4 == 0 &&
           g.inter % 4 == 0;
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
    std::size_t out =
        std::max(bytes(w.shared_gate_up, shared_projection_policy(w, w.shared_gate_up)),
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

} // namespace detail::moe

std::size_t moe_workspace_bytes(const MoeWeights& weights, const MoeConfig& config,
                                std::int32_t min_tokens, std::int32_t max_tokens) {
    using namespace detail::moe;
    const Geometry g = validate(weights, config);
    if (min_tokens < 1 || max_tokens < min_tokens) {
        throw std::invalid_argument("moe workspace: invalid token interval");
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
        // A tiled call (run_tiled): its routing over every token, then one tile's buffers.
        if (tokens > kMoeTileTokens) {
            (void)allocate(layout, g, config, tokens, plan, CallPart::Route);
            (void)allocate(layout, g, config, kMoeTileTokens, plan, CallPart::Tile);
        } else {
            (void)allocate(layout, g, config, tokens, plan);
        }
        // The shared expert's projections take their workspace after the Op's buffers, under any
        // policy (shared_planes_bytes; none taken where it is 0).
        if (g.shared) {
            (void)layout.alloc_bytes(shared_planes_bytes(weights, min_tokens, max_tokens), 256);
        }
        return layout.peak_bytes(256);
    };
    std::size_t bytes = bound(max_tokens, narrowest);
    if (volta_hmma_admitted(weights, g)) {
        MoePlan v    = narrowest;
        v.volta_hmma = true;
        bytes        = std::max(bytes, bound(max_tokens, v));
    }
    // An R8 gate/up of at most kR8Tokens tokens reads x as the router's CTAs quantized it
    // (router_quantizes_x): planes the bound above holds only when its banks take W4A8. The
    // widest T the bank admits R8 at (a wide K admits it at T = 1 only) sizes them.
    if (g.input == g.hidden) {
        for (std::int32_t t = std::min(max_tokens, kR8Tokens); t >= min_tokens; --t) {
            if (!r8_admits(weights, weights.gate_up, t)) continue;
            // Neither stage on the tier: a W4A8 down would keep the router from quantizing x.
            MoePlan xq      = narrowest;
            xq.gate_up_r8   = 0;
            xq.w4a8_gate_up = xq.w4a8_down = false;
            bytes         = std::max(bytes, bound(t, xq));
            break;
        }
    }
    return bytes;
}

namespace detail::moe {

BankRefusal w4a8_bank_refusal(const MoeWeights& w, const Weight& b) {
    if (!allows_a8(w.expert_policy)) { return BankRefusal::Policy; }
    if (!generic::w4a8_supports(b.qtype)) { return BankRefusal::Format; }
    // The bank's K and the activation the stage quantizes in whole 32-value blocks
    // (core/moe_w4a8_blocks.h, the rule product/plan reads too): the gate/up stage quantizes x at
    // the router's width (run: launch_moe_w4a8_quantize / launch_moe_mx8_quantize with k =
    // g.hidden), the down stage the intermediate at its own K. Callers pass a bank of `w`.
    if (!moe_w4a8_whole_blocks(b.k, &b == &w.gate_up ? w.router.k : b.k)) {
        return BankRefusal::KGroup;
    }
    if (b.qtype == QType::NVFP4 && !generic::nvfp4_prefill_a8_policy(b.qtype, w.expert_policy)) {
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
           stage(w.down, plan.down_schedule, plan.down_r8);
}


std::int32_t r8_token_limit() {
    // The generation's rule (moe_regime_rules.h): eight on Ada and consumer Blackwell, measured on
    // two cards each; four elsewhere, and on a generation the table does not know.
    const auto& d = device_class();
    return regime::generation_rule(d.major, d.minor).limit;
}

regime::R8LimitAnswer regime::r8_limit_answer(const Weight& bank) {
    // Only a ggml_frag_v1 bank's rules read the board's DRAM bytes per SM cycle.
    const BankFacts facts{bank.qtype, bank.layout,
                          bank.layout == QuantLayout::GgmlFrag ? generic::dram_bytes_per_sm_cycle()
                                                               : 0.0};
    // The rules' `arch` reads the board's features in common with the build's: a substituted class
    // (a golden's, a plan's) carries its architecture's features alone, not the build's
    // (common_features keeps the board's mma_slow).
    ArchFacts arch = generic::current_arch_facts();
    arch.features  = common_features(arch.features, build_features());
    return r8_limit_answer(arch, facts);
}

std::int32_t r8_token_limit(const Weight& bank) { return regime::r8_limit_answer(bank).limit; }

bool moe_format_has_min(QType q) {
    return q == QType::GGML_Q4_1 || q == QType::GGML_Q5_1 || q == QType::GGML_Q4_K ||
           q == QType::GGML_Q5_K;
}

bool r8_admits(const MoeWeights& w, const Weight& bank, std::int32_t tokens) {
    if (!allows_a8(w.expert_policy) || tokens < 1 || tokens > r8_token_limit(bank) ||
        !r8_expert_supports(bank)) {
        return false;
    }
    // The layer's own gate/up of an unpadded x: the router's CTAs quantize x into the workspace
    // (router_quantizes_x) and the kernel reads its codes from there, no shared memory, at any K.
    if (&bank == &w.gate_up && bank.k == w.router.k) { return true; }
    // Otherwise (the down stage, a padded gate/up) the kernel's quantized activation for its
    // widest job (1, 2, 4 or 8 slots: a job has at most T; 36 bytes per 32 values and slot, 40 for
    // a codec with a min, which keeps each block's sum) within the default 48 KiB: K <= 43690 at
    // T = 1, 21845 at T = 2, 10922 at T = 3 or 4, 5461 at T = 5..8 (with a min 39321, 19660, 9830,
    // 4915).
    std::int64_t slots = 1;
    while (slots < tokens) { slots *= 2; }
    const bool sums = moe_format_has_min(bank.qtype);
    return slots * (static_cast<std::int64_t>(bank.k) / 32) * (sums ? 40 : 36) <=
           kStaticSharedBytesPerBlock;
}

namespace {


// Whether the plan's R8 stages may run at T on this layer (moe_with_plan's check); x is the Op's
// activation (the gate/up stage reads it in 16-byte words; the down stage reads the workspace).
bool r8_stages_admitted(const MoeWeights& w, const MoePlan& p, std::int32_t tokens) {
    return (p.gate_up_r8 < 0 || r8_admits(w, w.gate_up, tokens)) &&
           (p.down_r8 < 0 || r8_admits(w, w.down, tokens));
}

// The default A8 route per GPU class, measured where it is listed (bench/ops/moe_bench.cu --a8 1
// --plans sweep [--frag 1], E 128, k 8, H 2048, F 512): the R8 schedule of a published-layout
// gate/up bank of a kRowFormats format (the 2-bit codebooks IQ2_XXS, IQ2_XS, IQ2_S, and Q5_K, a
// row each) at each T, and the schedule an IQ3_XXS
// down of width 512..1023 then takes instead of the streaming 1 x 4 warps, the same at every T of
// an A8 call so that a token's bytes do not depend on T (the A16 route keeps the streaming order).
// Every other R8 gate/up bank takes w4r1 at every T (A8Route::gate_up_at). Two rows per warp
// (w4r2) read each quantized activation once for both rows: it pays only where a row's weights
// are the fewest bytes per value, so the activation reads are the largest share, and costs one
// timer step (2 us) or more everywhere else; one row per warp also suits ggml_frag_v1's 2-byte
// gathers. R8 schedules give the same bytes, so a schedule may change with T.
// Down stays on the register MMA everywhere: its K (the expert width) is short, so an R8 warp's
// lanes share a few 32-value blocks. A board of an instruction set without an entry takes w4r1 on
// gate/up at every T and keeps the down (kFallbackA8Route). IQ2_XXS takes the 2-bit column by
// the same property (fewest bytes per value; not measured). Gate/up us, the call (gb202 and
// gb203: Q5_K down, 2026-10-31, master 1fe59ada, w4r1 against the board's former route; ad102:
// the earlier run on the IQ2_S / IQ3_XXS experts):
//   ad102 published, T = 1 / 2 / 4: w4r1 17.4 / 24.8 / 44.0 against the register MMA 19.5 /
//          33.8 / 54.3; down 2 x 2 12.3 / 20.5 / 31.7 against 1 x 4 13.3 / 19.5 / 30.8.
//   gb202, T = 2 / 3 / 4: Q6_K w4r1 49.1 / 71.7 / 86.0 (w2r1 84.0 at 4) against w4r2 69.6 / 112.6
//          / 122.9; Q4_K 36.9 / 51.2 / 61.4 against 40.9 / 55.3 / 67.6; IQ4_XS, IQ3_S, Q5_0
//          the same or 2 us ahead; IQ2_S and IQ2_XS within one timer step either way. Frag Q4_K,
//          T = 3 / 4: w4r1 53.2 / 65.5 against w8r1 55.3 / 65.5. Down: 2 x 2 no faster (12.3 /
//          16.4 / 20.5 / 24.6 both), 4 x 1 2 us behind at T = 1; it keeps the streaming 1 x 4.
//   gb203, T = 3 / 4: IQ2_S w4r2 77.8 / 94.2 against w4r1 79.9 / 100.3, IQ2_XS 73.7 / 90.1
//          against 77.8 / 96.3; at T = 1 / 2 w4r1 the same or 2 us ahead (IQ2_S 36.9 / 55.3
//          against w4r2 36.9 / 57.3; w8r1, the former T = 1 schedule, 36.9 at T = 1). IQ4_XS,
//          IQ3_S, Q5_0, Q4_K, Q6_K: w4r1 (or w2r1) best at every T, w4r2 2..40 us behind (Q6_K T =
//          3: 40 %). Frag Q4_K, T = 3 / 4: w4r1 85.7 / 106.5 against w8r1 92.2 / 114.7; IQ2_S frag
//          w4r1 83.9 / 102.4 against w4r2 92.2 / 112.6. Down, T = 1..4: 4 x 1 16.4 / 22.5 / 26.6
//          / 34.8 against 1 x 4 16.4 / 22.5 / 32.5 / 38.9 (2 x 2 16.4 / 24.6 / 32.8 / 40.6);
//          Qwen3.6 decode x1.004 at C = 1, x1.015 at C = 4.
// The lists name the boards (ad102: the RTX 4090, gb202: the RTX 5090, gb203: the RTX 5080,
// ga102: the RTX 3090, ga106: the RTX 3060); a
// device takes the nearest measured board's route within measured::kCarryDistance, else the
// fallback below (nearest_measured).
struct ClassA8Route {
    Board board;
    A8Route route;
};

// T = 1..8 with the R8 route to eight tokens (2026-11-03, master dd137f47, gate/up with the
// register-MMA down, published layout, the schedule against w4r1):
//   gb202: IQ2_XXS w4r2 -4.2 / -3.2 / -3.0 / -5.7 / -5.3 % at T = 4..8 (w4r1 best at 1..3);
//          IQ2_XS w4r1 best to T = 7, w4r2 -2.6 % at 8; IQ2_S w4r1 best but T = 5 (w2r1 -3.1 %,
//          one width alone: w4r1 kept).
//   gb203: IQ2_XXS w4r2 -6.1 / -2.6 / -6.9 / -8.2 / -8.8 / -9.3 % at T = 3..8; IQ2_XS w4r2
//          -3.2 / -2.9 / -2.4 / -3.6 / -6.5 / -5.8 / -6.6 % at T = 2..8; IQ2_S w4r1 best to T =
//          3, w2r1 -2.3 / -1.4 / -1.5 / -1.4 % at T = 4..7, w4r1 at 8.
//   ad106 (RTX 4060 Ti, no entry): every schedule within 1..3 % of w4r1.
//   ga102 / ga106 (RTX 3090 / 3060, #1166, 2026-11-23, PR 1167 head 84dd6982a, Qwen3.6-35B's
//          shape E 256, k 8, H 2048, F 512, --plans sweep --a8 1, the register-MMA 4 x 1 down):
//          Q5_K gate/up at T = 5..8, w4r2 against w4r1 / the register MMA: RTX 3090 142.3 /
//          158.7 / 173.1 / 185.3 us against 136.2 / 156.7 / 174.1 / 185.3 and 156.7 / 173.1 /
//          192.5 / 200.7; RTX 3060 326.7 / 371.7 / 428.0 / 452.6 against 335.9 / 395.3 / 458.8
//          / 488.5 and 341.0 / 389.1 / 436.2 / 455.7: on the 3060 w4r1 falls behind the register
//          MMA from T = 6 (+1.6..+7.2 %) and w4r2 leads both, so ga106's Q5_K row is w4r2 at T =
//          5..8; on the 3090 w4r1 is ahead of w4r2 at T = 5 / 6 (-4.3 / -1.3 %) and level at 7 / 8,
//          so ga102 keeps w4r1 (its entry is all w4r1: measured, not the fallback). T = 1..4 keep
//          w4r1 on both; their 2-bit rows keep w4r1 (decision 101's end-to-end A/B).
// Rows: IQ2_XXS, IQ2_XS, IQ2_S, Q5_K (A8Route::kRowFormats).
// R8 schedules (NINFERNO_MOE_R8_SCHEDULES): 0 w4r1, 1 w4r2, 2 w8r1, 3 w2r1.
constexpr ClassA8Route kA8Routes[] = {
    {measured::kRtx4090, {{}, 2}},
    {measured::kRtx5090,
     {{{{0, 0, 0, 1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0, 0, 1}, {0, 0, 0, 0, 0, 0, 0, 0}}}, -1}},
    {measured::kRtx5080,
     {{{{0, 0, 1, 1, 1, 1, 1, 1}, {0, 1, 1, 1, 1, 1, 1, 1}, {0, 0, 0, 3, 3, 3, 3, 0}}}, 3}},
    {measured::kRtx3090, {{}, -1}},
    {measured::kRtx3060, {{{{}, {}, {}, {0, 0, 0, 0, 1, 1, 1, 1}}}, -1}},
};
static_assert(measured_boards_known(std::span(kA8Routes)));
// Every other class. The MoE tuner's choices of eight cards (A100, RTX 2080 Ti, 3090, 4060 Ti,
// 5060 Ti, V100, and the 4090 and 5090 above) put an R8 schedule on gate/up at T = 1..4 for
// nearly every A8 layer, mostly w4r1, where the register MMA lost by x1.15..1.36 per card (median
// of the layers; V100 x3.5..4); ad102's route, w4r1 at every T and the streaming down.
constexpr A8Route kFallbackA8Route{{}, -1};

} // namespace

bool down_r8_rule(const MoeWeights& w, std::int32_t tokens) {
    // Admitted at the bank's widest R8 call too, so the down's route (and a token's bytes) is the
    // same at every T up to the limit: a wide expert (K past the shared memory a CTA's quantized
    // activation takes at four slots) keeps the register MMA at every T.
    return !build_features().mma_tensor && r8_admits(w, w.down, tokens) &&
           r8_admits(w, w.down, r8_token_limit(w.down));
}

namespace {

// The class's default A8 route on top of plan p: R8 on gate/up where the layer admits it and, on a
// heuristic plan (not a route-table band's, whose down schedule was measured), the class's down.
MoePlan heuristic_r8(const MoeWeights& w, const Geometry& g, MoePlan p, std::int32_t tokens,
                     bool tuned = false) {
    const auto route = a8_default_route();
    if (!route || !r8_admits(w, w.gate_up, tokens)) { return p; }
    const int gate_up = route->gate_up_at(tokens, w.gate_up);
    if (gate_up < 0) { return p; }
    if (!tuned && route->down >= 0 && w.down.qtype == QType::GGML_IQ3_XXS &&
        streaming_schedule(g.inter) == 1 && p.down_schedule == 1) {
        p.down_schedule = route->down;
    }
    // Without tensor mma.sync (Volta's build) the down stage's register MMA runs on FP32 FMAs
    // while R8 reads the same bytes with integer dot products: a heuristic plan's down stage takes
    // R8 wherever the layer admits it (V100, gpt-oss-20b decode: the down's emulated MMA 142 us a
    // layer, the R8 gate/up, twice its bytes, 72 us). A table band keeps its measured down.
    const bool down = !tuned && down_r8_rule(w, tokens);
    return with_r8(p, gate_up, down ? gate_up : -1);
}

} // namespace

A8RouteAnswer a8_route_answer(const Board& board) {
    const auto answer =
        measured::table_answer(std::span(kA8Routes), board, measured::kCarryDistance);
    A8RouteAnswer out;
    out.route       = answer.entry != nullptr ? answer.entry->route : kFallbackA8Route;
    out.disposition = answer.disposition;
    out.distance    = answer.distance;
    if (answer.entry != nullptr) { out.donor = answer.entry->board; }
    return out;
}

std::optional<A8Route> a8_default_route() {
    return a8_route_answer(board_of(device_class())).route;
}

namespace {

// The plan without its R8 stages: each on the streaming register MMA.
MoePlan without_r8(MoePlan p, const Geometry& g) {
    if (p.gate_up_r8 >= 0) { p.gate_up_schedule = streaming_schedule(g.input); }
    if (p.down_r8 >= 0) { p.down_schedule = streaming_schedule(g.inter); }
    p.gate_up_r8 = p.down_r8 = -1;
    p.job_columns = std::max({8, schedule_info(p.gate_up_schedule).tokens_per_cta(),
                              schedule_info(p.down_schedule).tokens_per_cta()});
    return p;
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
                                                : "");
}

MoeStageRoutes stage_routes(const MoeWeights& weights, const MoePlan& plan) {
    const BankRefusal gate_up_w4a8 = w4a8_bank_refusal(weights, weights.gate_up);
    const BankRefusal down_w4a8    = w4a8_bank_refusal(weights, weights.down);
    const auto stage = [&](const Weight& bank, int r8_schedule, int rmma_schedule, BankRefusal w4a8,
                           bool on_tier) {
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
            s.name   = mx8_banks(weights) ? "w4a8.mx8" : "w4a8";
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
                  plan.w4a8_gate_up),
            stage(weights.down, plan.down_r8, plan.down_schedule, down_w4a8,
                  plan.w4a8_down)};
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
    case MoeAuthority::TableClassA8:
        return "table+class-a8";
    case MoeAuthority::TableR8Refused:
        return "table-r8-refused";
    case MoeAuthority::VoltaHmma:
        return "volta-hmma";
    case MoeAuthority::PrefillW4a8:
        return "prefill-w4a8";
    case MoeAuthority::PrefillSchedule:
        return "prefill-schedule";
    case MoeAuthority::SpeedW4a8:
        return "speed-w4a8";
    case MoeAuthority::SpeedSchedule:
        return "speed-schedule";
    case MoeAuthority::MoePick:
        return "moe-pick";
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
// schedule, the wide speed call on the grouped W4A8, the decode heuristics (the class's A8 route).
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
    MoePlan p; // the plan's own schedules for this width (plan_for)
    // Whether the answers carry their Evidence (moe_plan_query); select_plan, called on every
    // moe() call, leaves the lookups the evidence needs out.
    bool want_evidence = false;

    [[nodiscard]] bool prefill_band() const { return prefill && tokens >= kMoeBandEdgeTokens; }

    // A prefill call of 17 tokens or more that admits the grouped W4A8 takes it, as a dense W4A8
    // call does (generic_select.cpp select_route): the tables' prefill plans are A16 schedules,
    // measured before the grouped W4A8 was the default, and one would hide it (RTX 5080, gpt-oss
    // MXFP4 experts: the gb203 entry 2950 us at T=1024, the W4A8 2110 us).
    [[nodiscard]] bool w4a8_prefill() const {
        return prefill_band() && w4a8_bank_admitted(weights) && p.job_columns % kMoeW4a8BlockM == 0;
    }

    // A wide call outside the prefill profile takes the grouped W4A8 on the plan's own
    // register-MMA schedules where the banks admit it, as the prefill profile does from T=17: the
    // int8 tier is 2-4x BF16 on every card (ad102 op bench, Gemma 4 26B Q4_0 experts: T=64 947 ->
    // 771 us, T=8192 7776 -> 6054 us), and Gemma 4 prefills in the speed profile. Not NVFP4 banks
    // where the build has the W4A4 kernels: there the grouped W4A8 is the int8 prefill of a
    // W4A16 checkpoint (prefill profile only, as owned_prefill_w4a8 for the dense projections),
    // and a wide verify keeps its A16 plan.
    [[nodiscard]] MoePlan speed_w4a8(MoePlan plan) const {
        const bool nvfp4_native =
            generic::w4a4_schedule_count() > 0 &&
            (weights.gate_up.qtype == QType::NVFP4 || weights.down.qtype == QType::NVFP4);
        return with_w4a8(plan, weights,
                         !prefill && !nvfp4_native && tokens >= kMoeW4a8SpeedMinTokens &&
                             !plan.a16 && plan.gate_up_r8 < 0 && plan.down_r8 < 0 &&
                             plan.job_columns % kMoeW4a8BlockM == 0);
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

// The measured board an A8 route entry was timed on, by name.
std::string board_label(const Board& b) {
    const auto same = [&](const Board& m) {
        return b.major == m.major && b.minor == m.minor && b.sms == m.sms;
    };
    if (same(measured::kRtx4090)) { return "rtx4090"; }
    if (same(measured::kRtx5090)) { return "rtx5090"; }
    if (same(measured::kRtx5080)) { return "rtx5080"; }
    return std::to_string(b.major) + "." + std::to_string(b.minor) + ":" + std::to_string(b.sms) +
           "sm";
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
    return MoeAnswer{invariant_plan(c.g, c.tokens), MoeAuthority::Invariant,
                     by_rule("invariant-profile")};
}

// The evidence of the class's A8 route, read from the one answer a8_default_route gives
// (a8_route_answer): the measured board whose route this device takes (Measured or Carried), else
// the fallback route (a literal of eight measured cards, no donor; None or Incomplete).
Evidence a8_route_evidence() {
    Evidence e        = by_rule("decode");
    const auto answer = a8_route_answer(board_of(device_class()));
    // A donor is there exactly when the disposition is Measured or Carried (a8_route_answer).
    if (answer.donor) {
        e.ranker   = Evidence::Ranker::None;
        e.distance = answer.distance;
        e.kind = answer.disposition == measured::Disposition::Measured ? Evidence::Kind::Measured
                                                                       : Evidence::Kind::Carried;
        // A measured answer has no donor: the board is its own source at distance 0.
        if (e.kind == Evidence::Kind::Carried) { e.donor = board_label(*answer.donor); }
    } else {
        e.donor = "fallback-a8-route";
    }
    return e;
}

// This board's predicted MoE plan for the call (routes/moe_pick, #987): a decode width (T <= 8)
// of a layer and layouts its file holds, where the layer admits the plan's R8 stages.
std::optional<MoePlan> pick_of(const MoeCall& c) {
    if (c.prefill_band() || c.tokens > kR8Tokens) { return std::nullopt; }
    auto plan = predicted_plan(route_key(c.weights, c.config), c.tokens, is_frag(c.weights.gate_up),
                               is_frag(c.weights.down));
    if (plan && !r8_stages_admitted(c.weights, *plan, c.tokens)) { plan.reset(); }
    return plan;
}

// Whether the table's entry of the layer was measured on this board or one within
// kCarryDistance (its own, not lent by another table, the table near): only such an entry stands
// above this board's predicted plan, as the dense overlay's bands stand above a borrowed or
// transferred entry (table_route_answer).
bool table_entry_near(const MoeRouteKey& key) {
    const auto origin = table_origin(key);
    return origin && origin->lender.empty() && origin->table_distance <= measured::kCarryDistance;
}

// A route-table band (measured and published), unless the grouped W4A8 prefill takes the call,
// or the board's predicted plan does where the entry is lent or far (#987).
std::optional<MoeAnswer> table_authority(const MoeCall& c) {
    const MoeRouteKey key = route_key(c.weights, c.config);
    const auto tuned      = c.w4a8_prefill() ? std::nullopt : table_plan(key, c.tokens, c.prefill);
    if (!tuned || (c.prefill_band() && !plan_is_token_invariant(*tuned))) { return std::nullopt; }
    if (pick_of(c) && !table_entry_near(key)) { return std::nullopt; }
    const auto answer = [&](MoePlan plan, MoeAuthority label) {
        if (!c.want_evidence) { return MoeAnswer{std::move(plan), label, Evidence{}}; }
        Evidence e = table_evidence(key);
        // The class's A8 route changed the band: the schedule it put on top rests on that route's
        // provenance, which the table's does not tell.
        if (label == MoeAuthority::TableClassA8) {
            const Evidence a8 = a8_route_evidence();
            e.overlay         = Evidence::Overlay{a8.kind, a8.donor, a8.distance};
        }
        return MoeAnswer{std::move(plan), label, std::move(e)};
    };
    if (const MoePlan wide = c.speed_w4a8(*tuned); wide.w4a8()) {
        return answer(wide, MoeAuthority::TableW4a8);
    }
    // A table's R8 stages run only where this layer admits them (the streaming register MMA
    // otherwise). A band of register-MMA stages takes the class's A8 gate/up on top unless it is
    // marked A16; its schedules stay as measured.
    if (!r8_stages_admitted(c.weights, *tuned, c.tokens)) {
        return answer(without_r8(*tuned, c.g), MoeAuthority::TableR8Refused);
    }
    if (tuned->gate_up_r8 < 0 && tuned->down_r8 < 0 && !tuned->a16) {
        const MoePlan on_top = heuristic_r8(c.weights, c.g, *tuned, c.tokens, true);
        // The class's route may add nothing (A16 policy, no R8 at this width, R8 not admitted):
        // then the band stands as measured.
        return answer(on_top, on_top.gate_up_r8 >= 0 || on_top.down_r8 >= 0
                                  ? MoeAuthority::TableClassA8
                                  : MoeAuthority::TableAsMeasured);
    }
    return answer(*tuned, MoeAuthority::TableAsMeasured);
}

// The expert-call law's plan (routes/moe_pick/<class>.json, tools/bench/moe_expert_law.py pick,
// #987): a decode width of a layer the board's sealed grid covered, priced from the kernel facts
// and this board's warp_inflight probe, nothing measured. Below a table entry of this board or a
// near one (table_entry_near; an entry lent by another table, or of a far table, yields to it in
// table_authority), above the heuristics; its R8 stages only where this layer admits them
// (abstains otherwise, as the table's do not: the law priced the plan whole).
std::optional<MoeAnswer> moe_pick_authority(const MoeCall& c) {
    const auto plan = pick_of(c);
    if (!plan) { return std::nullopt; }
    return MoeAnswer{
        *plan, MoeAuthority::MoePick,
        Evidence{Evidence::Kind::Predicted, Evidence::Ranker::None, "moe-pick", {}, 0}};
}

// Volta from T = 17, under a band of no route table: its own tensor cores (the int8 tier and the
// register MMA run emulated there).
std::optional<MoeAnswer> volta_authority(const MoeCall& c) {
    if (!volta_hmma_admitted_at(c.weights, c.g, c.tokens)) { return std::nullopt; }
    MoePlan v    = plan_for(c.g, c.tokens, true);
    v.volta_hmma = true;
    return MoeAnswer{v, MoeAuthority::VoltaHmma, by_rule("volta-hmma")};
}

std::optional<MoeAnswer> prefill_w4a8_authority(const MoeCall& c) {
    if (!c.w4a8_prefill()) { return std::nullopt; }
    return MoeAnswer{with_w4a8(c.p, c.weights, true), MoeAuthority::PrefillW4a8,
                     by_rule("prefill-w4a8")};
}

// One register-MMA schedule for every board (kPrefillSchedule): a literal, no board in it.
std::optional<MoeAnswer> prefill_schedule_authority(const MoeCall& c) {
    if (!c.prefill_band()) { return std::nullopt; }
    return MoeAnswer{with_w4a8(c.p, c.weights, false), MoeAuthority::PrefillSchedule,
                     by_rule("prefill-schedule")};
}

std::optional<MoeAnswer> speed_w4a8_authority(const MoeCall& c) {
    const MoePlan wide = c.speed_w4a8(c.p);
    if (!wide.w4a8()) { return std::nullopt; }
    return MoeAnswer{wide, MoeAuthority::SpeedW4a8, by_rule("speed-w4a8")};
}

// Decode widths: the streaming schedules by K, and the class's default A8 route on top (the
// nearest measured board within kCarryDistance, else the fallback route).
std::optional<MoeAnswer> decode_authority(const MoeCall& c) {
    const MoePlan decode = heuristic_r8(c.weights, c.g, c.p, c.tokens);
    if (decode.gate_up_r8 < 0 && decode.down_r8 < 0) {
        // plan_for's wide schedule (T >= 64 outside the prefill band, the grouped W4A8 refused) is
        // not a decode schedule.
        return MoeAnswer{
            decode, c.tokens >= 64 ? MoeAuthority::SpeedSchedule : MoeAuthority::DecodeStreaming,
            by_rule("decode")};
    }
    return MoeAnswer{decode, MoeAuthority::DecodeR8,
                     c.want_evidence ? a8_route_evidence() : by_rule("decode")};
}

constexpr NamedMoeAuthority kAuthorities[] = {
    {"tuner", tuner_authority},
    {"invariant-profile", invariant_authority},
    {"route-table", table_authority},
    {"moe-pick", moe_pick_authority},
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
    const MoeCall call{weights,      config, tokens, prefill, g, plan_for(g, tokens, prefill),
                       want_evidence};
    for (const NamedMoeAuthority& a : kAuthorities) {
        if (!with_tuner && a.name == "tuner") { continue; }
        if (auto answer = a.answer(call)) {
            return {answer->plan, answer->label, std::move(answer->evidence)};
        }
    }
    fail("moe: no authority answered"); // the decode authority always answers
}

} // namespace

// The provenance of the class's A8 route (what DecodeR8 answers and a table band's A8 overlay
// carry).
Evidence class_a8_route_evidence() { return a8_route_evidence(); }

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

// The routing of a tiled call (run_tiled): the whole call's ids and weights (a tile: its slice of
// them), the expert tables its staging wrote and the prestage it leaves for after its tiles.
struct Routed {
    Tensor ids, weights;
    const std::uint8_t* const* gate_up_table = nullptr;
    const std::uint8_t* const* down_table    = nullptr;
    const MoeWeights* prestage_next          = nullptr;
};

void start_prestage(const MoeWeights& w, const Geometry& g, const MoeWeights& n,
                    cudaStream_t stream);

// The launch sequence (`part`: CallPart; `routed` is what a Route writes and a Tile reads).
// FUSION-SITE: moe_select_plan
// FUSION-SITE: moe_router_select_plan
// FUSION-SITE: moe_combine_fused
void run(const Tensor& x, const MoeWeights& w, const MoeConfig& c, MoeEpilogue epilogue,
         Tensor& out, WorkspaceArena& workspace, cudaStream_t stream, const MoePlan& p,
         const Tensor* router_input = nullptr, CallPart part = CallPart::Whole,
         Routed* routed = nullptr) {
    namespace generic = detail::generic;
    const Geometry g = validate(w, c);
    for (const int s : {p.router_schedule, p.gate_up_schedule, p.down_schedule}) {
        if (s < 0 || s >= schedule_count()) { fail("unknown schedule in the plan"); }
    }
    if (!plan_compiled(w, p)) { fail("a schedule of the plan is not compiled for its format"); }
    if (p.job_columns < 1 || p.job_columns > kJobColumns ||
        (p.gate_up_r8 < 0 &&
         p.job_columns % schedule_info(p.gate_up_schedule).tokens_per_cta() != 0) ||
        (p.down_r8 < 0 && p.job_columns % schedule_info(p.down_schedule).tokens_per_cta() != 0)) {
        fail("the job width must be a multiple of both grouped schedules' columns, <= 64");
    }
    if (p.w4a8() &&
        (p.job_columns % kMoeW4a8BlockM != 0 || !w4a8_stages_admitted(p, w) ||
         p.gate_up_r8 >= 0 || p.down_r8 >= 0)) {
        fail("a W4A8 stage needs its bank admitted (and no A4 NVFP4 partner), no R8 stage and a "
             "job width of whole W4A8 tiles");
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
        fail("an R8 stage needs an A8 expert policy, a codebook format, at most r8_token_limit() "
             "tokens (8 on Ada and consumer Blackwell but for FP4 elements and some frag banks, "
             "and for "
             "GA10x's measured cells; 4 otherwise) and an activation that fits a CTA");
    }
    if (x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[0] != g.hidden || t < 1 ||
        x.ne[2] != 1 || x.ne[3] != 1) {
        fail("x must be contiguous BF16 [H, T]");
    }
    if (out.dtype != DType::BF16 || !out.is_contiguous() || out.ne[0] != g.hidden ||
        out.ne[1] != t || out.ne[2] != 1 || out.ne[3] != 1) {
        fail("out must be contiguous BF16 [H, T]");
    }
    if (router_input != nullptr &&
        (router_input->dtype != DType::BF16 || !router_input->is_contiguous() ||
         router_input->ne[0] != g.hidden || router_input->ne[1] != t || router_input->ne[2] != 1 ||
         router_input->ne[3] != 1)) {
        fail("router_input must be contiguous BF16 [H, T] like x");
    }
    // A Route's buffers outlive it: the tiles read them (run_tiled's scope holds them).
    std::optional<WorkspaceArena::Scope> scope;
    if (part != CallPart::Route) { scope.emplace(workspace.scope()); }
    Workspace ws = allocate(workspace, g, c, t, p, part);
    if (part == CallPart::Tile) {
        ws.ids     = routed->ids;
        ws.weights = routed->weights;
    }
    const std::int32_t a = t * c.top_k;
    const std::int32_t jobs = max_jobs(a, g.experts, p.job_columns);

    // The shared expert, through the generic projection path: x and its own buffers only, and
    // its routes' workspace (A8 activation planes, Volta's FP16 copy) in `arena`. On the branch it
    // runs beside steps 1-5, which take nothing from the workspace past ws, so its planes get a
    // region of their own right after ws (moe_workspace_bytes reserves it there).
    const auto run_shared = [&](cudaStream_t s, WorkspaceArena* arena) {
        if (!g.shared) return;
        Tensor mid  = ws.shared_mid;
        Tensor sout = ws.shared_out;
        const LinearPolicy gate_up_policy = shared_projection_policy(w, w.shared_gate_up);
        if (c.activation == MoeActivation::Relu2) {
            generic::linear_relu2(x, w.shared_gate_up, mid, gate_up_policy, arena, s);
        } else {
            generic::linear_swiglu(x, w.shared_gate_up, mid, gate_up_policy, arena, s);
        }
        generic::linear(mid, w.shared_down, sout, shared_projection_policy(w, w.shared_down), arena,
                        s);
        if (g.shared_gate) {
            Tensor gate = ws.shared_gate;
            generic::linear(x, w.shared_gate, gate, LinearPolicy::A16Only, arena, s);
        }
    };
    // The shared expert runs on the branch (on the stream: RTX 4090, Qwen3.6-35B-A3B -6..-10 %,
    // Nemotron -3 %), with its routes' workspace in a region of its own. One of a weight stored
    // in another column order stays on the stream: its gathered activation takes workspace no
    // capacity bound covers here.
    SharedBranch* branch = nullptr;
    std::optional<WorkspaceArena> branch_arena;
    if (part != CallPart::Route && g.shared && w.shared_gate_up.k_order == nullptr &&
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
    // rows: each run counts on a ticket of the call's own (ws.tickets past the route ticket), which
    // the plan zeroes in stream order before the down stage.
    std::int32_t combine_runs = 0;
    if (part != CallPart::Route && branch == nullptr && !p.volta_hmma && !p.w4a8_down &&
        p.down_r8 >= 0 && fused_combine_enabled() && r8_down_fuses_combine(w, g, p.down_r8)) {
        const int rows = r8_schedule_info(p.down_r8).rows_per_cta() * (32 / r8_lanes(w.down));
        combine_runs   = static_cast<std::int32_t>(blocks(g.hidden, rows));
        if (combine_runs > ws.tickets.ne[0] - 1) {
            fail("the fused combine's tickets exceed the workspace's");
        }
    }
    const bool fused_combine = combine_runs > 0;
    // The tickets: the arena's ticket page where it has one (#889: zero since its construction,
    // each grid leaves its ticket at zero, no launch), else the call's workspace (#882), whose
    // route ticket is zeroed in stream order below. The combine tickets are the plan's to zero
    // either way, at no cost.
    int* const page = workspace.ticket_page();
    int* const route_ticket =
        page != nullptr ? page + arena_tickets::kMoeRoute : static_cast<int*>(ws.tickets.data);
    int* const run_tickets = page != nullptr ? page + arena_tickets::kMoeCombine
                                             : static_cast<int*>(ws.tickets.data) + 1;

    // 2. Selection and 3. plan: one launch for a call of at most kPlanWarps tokens.
    SelectArgs select;
    {
        SelectArgs& args    = select;
        args.logits         = static_cast<const float*>(ws.logits.data);
        args.selection_bias = static_cast<const float*>(w.selection_bias.data);
        args.expert_scale   = static_cast<const float*>(w.expert_scale.data);
        args.experts        = g.experts;
        args.top_k          = c.top_k;
        args.tokens         = t;
        args.sigmoid        = c.scoring == MoeScoring::Sigmoid;
        args.renormalize    = c.renormalize;
        args.routed_scale   = c.routed_scale;
        args.ids            = static_cast<int*>(ws.ids.data);
        args.weights        = static_cast<float*>(ws.weights.data);
    }
    PlanArgs plan;
    {
        plan.ids          = static_cast<const int*>(ws.ids.data);
        plan.assignments  = a;
        plan.top_k        = c.top_k;
        plan.experts      = g.experts;
        plan.job_columns  = p.job_columns;
        plan.packed_token = static_cast<int*>(ws.packed_token.data);
        plan.slot_of      = static_cast<int*>(ws.slot_of.data);
        plan.job_expert   = static_cast<int*>(ws.job_expert.data);
        plan.job_begin    = static_cast<int*>(ws.job_begin.data);
        plan.job_count    = static_cast<int*>(ws.job_count.data);
        plan.job_total    = static_cast<int*>(ws.job_total.data);
        plan.zero_tickets = run_tickets;
        plan.zero_count   = combine_runs;
    }
    // The router's kernel (router_kernel, the rule the layer price reads too).
    const MoeRouterKernel router = router_kernel(w, g, p, t);
    const bool router_simt       = router == MoeRouterKernel::Simt;
    // Programmatic dependent launches (decode chain): each kernel below waits for the previous one
    // before its first load; a copy or a quantizer between two stages keeps the plain launch.
    const bool pdl = device_class().features.pdl && c.pdl;
    // The SIMT router's last CTA selects and plans (one launch fewer) when the warp plan covers
    // the call (at most 32 assignments, on the device) and its warps' selection does (at most 256
    // experts, top-k 8: moe_route.cuh select_warps). Without PDL each launch is a gap (RTX
    // 3090: Gemma 4 26B C=1 +1.3 %, C=4 +2.1 %, Qwen3.6-35B and Nemotron C=1 +1.2 / +1.4 %; RTX
    // 4090 +2.0 %, GV100 +3.0 %). Under PDL it wins too now that the routing router triggers no
    // dependents (moe_router_simt.cu): an early trigger let the routed experts' CTAs sit resident
    // through the router and the shared expert's branch stream waited behind them (RTX 5090,
    // Qwen3.6-35B C=4 -6.1 %); triggering at exit it is +1.1 % (#617 K).
    const bool route_in_router = part == CallPart::Whole && router_simt && t <= kRouterSimtWarps &&
                                 a <= 32 && g.experts <= kRouterRouteExperts &&
                                 c.top_k <= kRouterRouteTopK;
    // 1. Router logits (a tile's are the whole call's).
    if (part != CallPart::Tile) {
        GemmArgs args;
        args.pdl         = pdl;
        args.w           = weight_args(w.router);
        args.x           = router_input != nullptr ? router_input->data : x.data;
        args.ldx         = g.hidden;
        args.tokens      = t;
        args.rows        = g.experts;
        args.expert_rows = 0;
        args.bias        = w.router_bias.data;
        args.bias_bf16   = w.router_bias.dtype == DType::BF16;
        args.out_f32     = static_cast<float*>(ws.logits.data);
        if (router_quantizes_x(g, p, t)) {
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
        const bool router_hmma = router == MoeRouterKernel::VoltaHmma;
        if (router_simt) {
            // The route ticket is zero in stream order when the router starts: the workspace's
            // bytes are another op's in between (#882).
            if (route_in_router && page == nullptr) {
                CUDA_CHECK(cudaMemsetAsync(route_ticket, 0, sizeof(int), stream));
            }
            launch_router_simt(args, stream, route_in_router ? &select : nullptr, &plan,
                               route_ticket);
        } else if (router_hmma) {
            launch_moe_volta_hmma(generic::WeightCodec::Bf16, false, Stage::Router, args,
                                  dim3(blocks(g.experts, kVoltaHmmaRows), blocks(t, kVoltaHmmaSlots)),
                                  stream);
        } else {
            const auto s = schedule_info(p.router_schedule);
            launch_gemm(generic::codec_of(w.router), false, Stage::Router, p.router_schedule, args,
                        dim3(blocks(g.experts, s.rows_per_cta()), blocks(t, s.tokens_per_cta())),
                        stream);
        }
    }
    // 3. Plan (with 2. selection in the same launch when it is short enough). A tiled call selects
    // once and plans each tile.
    if (part == CallPart::Route) {
        launch_select(select, stream);
    } else if (part == CallPart::Tile) {
        launch_plan(plan, stream);
    } else if (route_in_router) {
        // Done by the router's last CTA.
    } else if (t <= kPlanWarps) {
        launch_select_plan(select, plan, stream);
    } else {
        launch_select(select, stream);
        launch_plan(plan, stream);
    }
    // The expert offload's miss staging (moe_stage.cu): a short call's missed experts into VRAM.
    bool cpu_merge                           = false;
    const MoeWeights* prestage_next          = nullptr; // #1578: started at the call's end
    const std::uint8_t* const* gate_up_table = w.gate_up_experts;
    const std::uint8_t* const* down_table    = w.down_experts;
    if (part != CallPart::Tile && w.gate_up_experts != nullptr && w.staging != nullptr &&
        w.call_tables != nullptr && w.stage_plan != nullptr) {
        StageArgs s;
        std::array<std::size_t, 6> at{};
        s.slot_bytes  = moe_expert_slot_bytes(w.gate_up, w.down, g.experts, &at);
        const auto gp = moe_expert_plane_bytes(w.gate_up, g.experts);
        const auto dp = moe_expert_plane_bytes(w.down, g.experts);
        bool whole    = true;
        for (std::size_t q = 0; q < 6; ++q) {
            const std::size_t b = q < 3 ? gp[q] : dp[q - 3];
            whole               = whole && b % 16 == 0;
            s.at[q]             = at[q];
            s.chunks[q]         = static_cast<std::int64_t>(b / 16);
            s.chunks_per_expert += s.chunks[q];
        }
        if (whole && w.staging_bytes >= s.slot_bytes && g.experts <= kStageMaxExperts) {
            // Prestaging (#1578): a prefill-width call, outside a capture, takes the copies the
            // previous layer started for it (and starts the next layer's at its end).
            if (MoePrestage* pre = w.prestage; pre != nullptr) {
                cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
                CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
                const bool wide = capture == cudaStreamCaptureStatusNone &&
                                  a >= pre->min_assignments_per_expert * g.experts;
                if (pre->pending != nullptr) {
                    // Copies into the bank (this call's or, never taken, another layer's): no
                    // staging writes it before they have landed.
                    CUDA_CHECK(cudaStreamWaitEvent(stream, pre->join, 0));
                    if (wide && pre->pending == &w) {
                        s.prestage         = pre->bank;
                        s.prestage_slot_of = pre->slot_of;
                    }
                    pre->pending = nullptr;
                }
                if (wide && w.prestage_next != nullptr && w.prestage_next->fetch_box == nullptr) {
                    prestage_next = w.prestage_next;
                }
            }
            s.ids           = static_cast<const int*>(ws.ids.data);
            s.assignments   = a;
            s.experts       = g.experts;
            s.tables[0]     = w.gate_up_experts;
            s.tables[1]     = w.down_experts;
            s.out[0]        = w.call_tables;
            s.out[1]        = w.call_tables + 3 * static_cast<std::size_t>(g.experts);
            s.arena_begin   = w.held_begin;
            s.arena_end     = w.held_end;
            s.staging       = w.staging;
            s.stats         = w.stage_stats;
            s.plan          = w.stage_plan;
            // Prestaged: a miss the bank lacks is read in place (bank 0, the staging, may be
            // filling for the next layer).
            s.staging_slots =
                s.prestage != nullptr ? 0 : static_cast<int>(w.staging_bytes / s.slot_bytes);
            if (w.device_cache != nullptr) s.cache = *w.device_cache;
            if (w.fetch_box != nullptr) {
                s.fetch        = w.fetch_box;
                s.fetch_bounce = w.fetch_bounce;
                s.fetch_state  = w.fetch_state;
                s.layer        = w.cpu_layer; // the readers' layer id, as the CPU pool's
            } else if (part == CallPart::Whole && w.cpu_mailbox != nullptr &&
                       t <= host_moe::kMaxTokens) {
                s.mailbox        = w.cpu_mailbox;
                s.x_offset       = w.cpu_x_offset;
                s.state          = w.cpu_state;
                s.zero           = w.zero_expert;
                s.pcie_share256  = w.pcie_share256;
                s.cpu_min_misses = w.cpu_min_misses;
                s.layer          = w.cpu_layer;
                s.top_k          = c.top_k;
                s.tokens         = t;
                s.hidden         = g.hidden;
                s.weights        = static_cast<const float*>(ws.weights.data);
                s.x              = static_cast<const std::uint16_t*>(x.data);
                cpu_merge        = true;
            }
            launch_stage(s, device_class().sms, pdl, stream);
            gate_up_table = s.out[0];
            down_table    = s.out[1];
        }
    }
    if (part == CallPart::Tile) {
        gate_up_table = routed->gate_up_table;
        down_table    = routed->down_table;
    } else if (part == CallPart::Route) {
        routed->ids           = ws.ids;
        routed->weights       = ws.weights;
        routed->gate_up_table = gate_up_table;
        routed->down_table    = down_table;
        routed->prestage_next = prestage_next;
        return;
    }
    run_shared_late();
    GemmArgs grouped;
    grouped.job_expert   = static_cast<const int*>(ws.job_expert.data);
    grouped.job_begin    = static_cast<const int*>(ws.job_begin.data);
    grouped.job_count    = static_cast<const int*>(ws.job_count.data);
    grouped.job_total    = static_cast<const int*>(ws.job_total.data);
    // 4. Gate/up and the activation, per slot. A zero-padded bank reads x widened with zeros.
    const void* gate_up_x = x.data;
    // Volta's HMMA stages read x through the f16 pre-pass, which writes the zeros itself.
    if (g.input != g.hidden && !p.w4a8_gate_up && !p.volta_hmma) {
        const std::size_t row  = sizeof(std::uint16_t) * static_cast<std::size_t>(g.input);
        const std::size_t live = sizeof(std::uint16_t) * static_cast<std::size_t>(g.hidden);
        auto* padded           = static_cast<char*>(ws.padded_x.data);
        CUDA_CHECK(cudaMemcpy2DAsync(padded, row, x.data, live, live, static_cast<std::size_t>(t),
                                     cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemset2DAsync(padded + live, row, 0, row - live, static_cast<std::size_t>(t),
                                     stream));
        gate_up_x = padded;
    }
    {
        GemmArgs args     = grouped;
        args.w            = weight_args(w.gate_up);
        args.expert_codes      = gate_up_table;
        args.table_experts     = g.experts;
        args.x                 = gate_up_x;
        args.ldx               = g.input;
        args.packed_token = static_cast<const int*>(ws.packed_token.data);
        args.rows         = g.inter;
        const bool gated  = c.activation != MoeActivation::Relu2;
        args.expert_rows  = gated ? 2 * g.inter : g.inter;
        const bool interleaved = gated && c.gate_up_layout == MoeGateUpLayout::Interleaved;
        args.row_step     = interleaved ? 2 : 1;
        args.up_offset    = interleaved ? 1 : g.inter; // GateUp's second set (Up has one)
        args.bias         = w.gate_up_bias.data;
        args.bias_bf16    = w.gate_up_bias.dtype == DType::BF16;
        args.activation   = static_cast<int>(c.activation);
        args.relu2_clamp       = c.activation == MoeActivation::Relu2 ? c.relu2_clamp : 0.0F;
        args.alpha        = c.alpha;
        args.limit        = c.limit;
        args.out_bf16     = ws.mid.data;
        args.pdl               = pdl && gate_up_x == x.data && !p.w4a8_gate_up;
        // A non-gated expert reads its one up row once, not as both sets of a gated one.
        const Stage first = gated ? Stage::GateUp : Stage::Up;
        args.ldo          = g.inter;
        if (p.volta_hmma) {
            launch_volta_x_f16(x.data, g.hidden, t, g.hidden, g.input, ws.x_h.data, stream);
            args.xh        = ws.x_h.data;
            args.ldxh      = g.input;
            args.sub_tiles = p.job_columns / kVoltaHmmaSlots;
            launch_moe_volta_hmma(generic::codec_of(w.gate_up), is_frag(w.gate_up), first, args,
                                  dim3(blocks(g.inter, kVoltaHmmaRows),
                                       static_cast<unsigned>(jobs * args.sub_tiles)),
                                  stream);
        } else if (p.w4a8_gate_up) {
            const auto xq  = w4a8_buffers(ws.x_codes, ws.x_scales, ws.x_sums);
            const bool mx  = mx8_banks(w);
            args.sub_tiles = p.job_columns / kMoeW4a8BlockM;
            const dim3 grid(blocks(g.inter, gated ? kMoeW4a8BlockN / 2 : kMoeW4a8BlockN),
                            static_cast<unsigned>(jobs * args.sub_tiles));
            if (mx) {
                launch_moe_mx8_quantize(x.data, g.hidden, g.hidden, t, xq, stream);
                if (!launch_moe_w4a8_mx(generic::codec_of(w.gate_up), first, args, xq.view(), grid,
                                        stream)) {
                    fail("no block-scaled MoE tile for this expert format");
                }
            } else {
                launch_moe_w4a8_quantize(x.data, g.hidden, g.hidden, t, xq, stream);
                launch_w4a8(generic::codec_of(w.gate_up), is_frag(w.gate_up), first, args,
                            xq.view(), grid, stream);
            }
        } else if (p.gate_up_r8 >= 0) {
            if (router_quantizes_x(g, p, t)) {
                args.x_codes  = static_cast<const std::int8_t*>(ws.x_codes.data);
                args.x_scales = static_cast<const float*>(ws.x_scales.data);
                args.x_sums   = static_cast<const float*>(ws.x_sums.data);
                args.x_ld     = static_cast<int>(ws.x_codes.ne[0]);
                args.x_group  = r8_x_group(w.gate_up);
            }
            args.r8_lanes  = r8_lanes(w.gate_up);
            const int rows = r8_schedule_info(p.gate_up_r8).rows_per_cta() * (32 / args.r8_lanes);
            launch_r8_gemm(generic::codec_of(w.gate_up), is_frag(w.gate_up), first, p.gate_up_r8, t,
                           args, dim3(blocks(g.inter, rows), static_cast<unsigned>(jobs)), stream);
        } else {
            const auto s   = schedule_info(p.gate_up_schedule);
            args.sub_tiles = p.job_columns / s.tokens_per_cta();
            launch_gemm(generic::codec_of(w.gate_up), is_frag(w.gate_up), first,
                        p.gate_up_schedule, args,
                        dim3(blocks(g.inter, s.rows_per_cta()),
                             static_cast<unsigned>(jobs * args.sub_tiles)),
                        stream);
        }
    }
    // 5. Down, per slot.
    {
        GemmArgs args      = grouped;
        args.w             = weight_args(w.down);
        args.expert_codes  = down_table;
        args.table_experts = g.experts;
        args.x             = ws.mid.data;
        args.ldx         = g.inter;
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
            args.sub_tiles = p.job_columns / kMoeW4a8BlockM;
            const dim3 grid(blocks(g.hidden, kMoeW4a8BlockN),
                            static_cast<unsigned>(jobs * args.sub_tiles));
            if (mx8_banks(w)) {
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
        } else if (p.down_r8 >= 0) {
            args.r8_lanes  = r8_lanes(w.down);
            const int rows = r8_schedule_info(p.down_r8).rows_per_cta() * (32 / args.r8_lanes);
            if (fused_combine) {
                args.combine_tickets = run_tickets;
                args.combine         = combine_args(ws, g, c, epilogue, out, t, false);
            }
            launch_r8_gemm(generic::codec_of(w.down), is_frag(w.down), Stage::Down, p.down_r8, t,
                           args, dim3(blocks(g.hidden, rows), static_cast<unsigned>(jobs)), stream);
        } else {
            const auto s   = schedule_info(p.down_schedule);
            args.sub_tiles = p.job_columns / s.tokens_per_cta();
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
    } else {
        run_shared(stream, &workspace);
    }
    // 6. Combine (unless the R8 down stage's last CTAs did it).
    if (!fused_combine) {
        // After the join the stream's previous work is the shared branch's too: a plain launch.
        launch_combine(combine_args(ws, g, c, epilogue, out, t, pdl && branch == nullptr), stream);
    }
    // 7. The CPU experts' sums (ops/host_moe), once the pool has answered.
    if (cpu_merge) {
        launch_cpu_merge(w.cpu_mailbox, w.cpu_y_offset, w.cpu_state,
                         static_cast<std::uint16_t*>(out.data), t, g.hidden, stream);
    }
    // 8. Prestaging (#1578): the next layer's misses into the bank, now free (this call's expert
    // stages are before the fork on the stream), on the copy stream beside its attention.
    if (prestage_next != nullptr) { start_prestage(w, g, *prestage_next, stream); }
}

void start_prestage(const MoeWeights& w, const Geometry& g, const MoeWeights& n,
                    cudaStream_t stream) {
    MoePrestage& pre = *w.prestage;
    StageArgs p;
    std::array<std::size_t, 6> nat{};
    p.slot_bytes   = moe_expert_slot_bytes(n.gate_up, n.down, g.experts, &nat);
    const auto ngp = moe_expert_plane_bytes(n.gate_up, g.experts);
    const auto ndp = moe_expert_plane_bytes(n.down, g.experts);
    for (std::size_t q = 0; q < 6; ++q) {
        p.at[q]     = nat[q];
        p.chunks[q] = static_cast<std::int64_t>((q < 3 ? ngp[q] : ndp[q - 3]) / 16);
        p.chunks_per_expert += p.chunks[q];
    }
    p.experts       = g.experts;
    p.tables[0]     = n.gate_up_experts;
    p.tables[1]     = n.down_experts;
    p.arena_begin   = n.held_begin;
    p.arena_end     = n.held_end;
    p.staging       = pre.bank;
    p.plan          = pre.plan;
    p.staging_slots = static_cast<int>(pre.slot_bytes * pre.slots / p.slot_bytes);
    if (n.device_cache != nullptr) p.cache = *n.device_cache;
    CUDA_CHECK(cudaEventRecord(pre.fork, stream));
    CUDA_CHECK(cudaStreamWaitEvent(pre.stream, pre.fork, 0));
    launch_prestage(p, pre.slot_of, std::max(4, device_class().sms / 8), pre.stream);
    CUDA_CHECK(cudaEventRecord(pre.join, pre.stream));
    pre.pending = &n;
}

} // namespace

bool moe_r8_down_fuses_combine(const MoeWeights& weights, const MoeConfig& config, int down_r8) {
    return r8_down_fuses_combine(weights, validate(weights, config), down_r8);
}

MoeRouterKernel moe_router_kernel(const MoeWeights& weights, const MoeConfig& config,
                                  const MoePlan& plan, std::int32_t tokens) {
    return router_kernel(weights, validate(weights, config), plan, tokens);
}

bool moe_router_quantizes_x(const MoeWeights& weights, const MoeConfig& config, const MoePlan& plan,
                            std::int32_t tokens) {
    return router_quantizes_x(validate(weights, config), plan, tokens);
}

void set_mx8(bool enabled) { g_mx8.store(enabled, std::memory_order_relaxed); }

void set_fused_combine(bool enabled) { g_fused_combine.store(enabled, std::memory_order_relaxed); }

void moe_with_plan(const Tensor& x, const MoeWeights& w, const MoeConfig& c,
                   MoeEpilogue epilogue, Tensor& out, WorkspaceArena& workspace,
                   cudaStream_t stream, const MoePlan& p, const Tensor* router_input) {
    if ((w.gate_up_experts != nullptr) != (w.down_experts != nullptr)) {
        throw std::invalid_argument(
            "moe: expert relocation needs both the gate/up and down tables");
    }
    if (w.gate_up_experts != nullptr &&
        (!relocatable_bank(w.gate_up) || !relocatable_bank(w.down))) {
        throw std::invalid_argument(
            "moe: expert relocation needs banks without divisors (not NVFP4)");
    }
    run(x, w, c, epilogue, out, workspace, stream, p, router_input);
}

std::int32_t moe_split_tokens(const MoeWeights& w, const MoeConfig& c, std::int32_t t) {
    // Without tensor mma.sync (Volta's build) the register-MMA stages run on FP32 FMAs, and R8
    // stops at r8_token_limit(): a verify step of 5..16 tokens runs as calls of at most four, each
    // on its own plan, where four tokens take R8 (V100, Gemma 4 26B experts, tuned: R8 at T = 4
    // 214 us against the register MMA's 1535 at T = 5). R8 sums a token the same way at every T,
    // so a column's bytes are those of plain decode.
    const std::int32_t r8_tokens = r8_token_limit(w.gate_up);
    const bool split = !build_features().mma_tensor && t > r8_tokens && t < kMoeBandEdgeTokens &&
                       !prefill_routes_active() && !invariant_routes_active() &&
                       select_plan(w, c, r8_tokens, false).gate_up_r8 >= 0;
    return split ? r8_tokens : 0;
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
        std::tuple<int, int, int, int, std::int32_t, std::int32_t, std::int32_t, std::int32_t,
                   std::int32_t, int, std::int32_t, bool, bool, std::uint32_t, int>;
    static std::mutex mutex;
    static std::set<Key> seen;
    static bool warned = false;
    const Key key{static_cast<int>(w.gate_up.qtype),
                  static_cast<int>(w.gate_up.layout),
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
    file << bank(w.gate_up) << ' ' << bank(w.down) << " E" << w.router.n << " k" << c.top_k << " H"
         << w.router.k << (pad != 0 ? " pad" + std::to_string(pad) : std::string()) << " F"
         << w.down.k << " p" << static_cast<int>(w.expert_policy) << " T=" << t
         << (invariant ? " invariant "
             : prefill ? " prefill "
                       : " speed ")
         << plan_name(q.plan) << ' ' << authority_name(q.authority) << '\n';
    file.flush();
    if (!file.good()) failed();
}

// A call of more than kMoeTileTokens tokens (prefill): the router, the selection and the expert
// offload's staging once over every token, so each missed expert crosses the bus once, then the
// plan, the experts and the combine tile by tile on the routing and the tables it took.
void run_tiled(const Tensor& x, const MoeWeights& w, const MoeConfig& c, MoeEpilogue epilogue,
               Tensor& out, WorkspaceArena& workspace, cudaStream_t stream, bool prefill,
               const Tensor* router_input) {
    const std::int32_t t = x.ne[1];
    auto scope           = workspace.scope(); // the routing, until the last tile
    Routed routed;
    run(x, w, c, epilogue, out, workspace, stream, select_plan(w, c, kMoeTileTokens, prefill),
        router_input, CallPart::Route, &routed);
    for (std::int32_t begin = 0; begin < t; begin += kMoeTileTokens) {
        const std::int32_t n = std::min(kMoeTileTokens, t - begin);
        const Tensor xs      = x.slice(1, begin, n);
        Tensor outs          = out.slice(1, begin, n);
        const Tensor routes  = router_input != nullptr ? router_input->slice(1, begin, n) : xs;
        Routed tile          = routed;
        tile.ids             = routed.ids.slice(0, begin * c.top_k, n * c.top_k);
        tile.weights         = routed.weights.slice(0, begin * c.top_k, n * c.top_k);
        const auto plan      = select_plan(w, c, n, prefill);
        record_plan(w, c, n, prefill);
        run(xs, w, c, epilogue, outs, workspace, stream, plan,
            router_input != nullptr ? &routes : nullptr, CallPart::Tile, &tile);
    }
    if (routed.prestage_next != nullptr) {
        start_prestage(w, validate(w, c), *routed.prestage_next, stream);
    }
}

} // namespace

} // namespace detail::moe

void moe(const Tensor& x, const MoeWeights& w, const MoeConfig& c, MoeEpilogue epilogue,
         Tensor& out, WorkspaceArena& workspace, cudaStream_t stream,
         const Tensor* router_input) {
    const std::int32_t t = x.ne[1];
    // Volta's build: calls of at most the R8 limit, each on its own plan (moe_split_tokens).
    if (const std::int32_t r8_tokens = detail::moe::moe_split_tokens(w, c, t); r8_tokens > 0) {
        for (std::int32_t begin = 0; begin < t; begin += r8_tokens) {
            const std::int32_t n = std::min(r8_tokens, t - begin);
            const Tensor xs      = x.slice(1, begin, n);
            Tensor outs          = out.slice(1, begin, n);
            const Tensor routes  = router_input != nullptr ? router_input->slice(1, begin, n) : xs;
            const auto plan      = detail::moe::select_plan(w, c, n, false);
            detail::moe::record_plan(w, c, n, false);
            detail::moe::moe_with_plan(xs, w, c, epilogue, outs, workspace, stream, plan,
                                       router_input != nullptr ? &routes : nullptr);
        }
        return;
    }
    if (t > detail::moe::kMoeTileTokens) {
        detail::moe::run_tiled(x, w, c, epilogue, out, workspace, stream, prefill_routes_active(),
                               router_input);
        return;
    }
    const auto plan = detail::moe::select_plan(w, c, t, prefill_routes_active());
    detail::moe::record_plan(w, c, t, prefill_routes_active());
    detail::moe::moe_with_plan(x, w, c, epilogue, out, workspace, stream, plan, router_input);
}

std::array<std::size_t, 3> moe_expert_plane_bytes(const Weight& bank, std::int32_t experts) {
    if (experts <= 0 || bank.n % experts != 0) {
        throw std::invalid_argument("moe_expert_plane_bytes: the bank is not whole experts");
    }
    if (bank.weight_divisors != nullptr) {
        throw std::invalid_argument("moe_expert_plane_bytes: a bank with divisors (NVFP4)");
    }
    const auto rows = static_cast<std::size_t>(bank.n / experts);
    const auto k =
        static_cast<std::size_t>(bank.padded_shape[1] > 0 ? bank.padded_shape[1] : bank.k);
    if (bank.qtype == QType::BF16 && bank.qhigh == nullptr && bank.scales == nullptr) {
        return {rows * k * 2, 0, 0};
    }
    // MXFP4 (core/weight.h): codes [N, K/2] in one plane, the E8M0 exponents [N, K/32] in the
    // scale plane; an expert is its rows of each.
    if (bank.qtype == QType::MXFP4 && bank.scales != nullptr && bank.qhigh == nullptr) {
        if (k % 32 != 0) { throw std::invalid_argument("moe_expert_plane_bytes: MXFP4 K % 32"); }
        return {rows * (k / 2), 0, rows * (k / 32)};
    }
    if (is_ggml_block(bank.qtype)) {
        const auto blocks = k / ggml_block_values(bank.qtype);
        if (bank.layout == QuantLayout::GgmlBlocks ||
            (bank.layout == QuantLayout::GgmlFrag && bank.qhigh == nullptr &&
             bank.scales == nullptr)) {
            return {rows * blocks * ggml_block_bytes(bank.qtype), 0, 0};
        }
        if (bank.layout == QuantLayout::GgmlPlanes || bank.layout == QuantLayout::GgmlFrag) {
            const auto p = ggml_plane_bytes(bank.qtype);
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
    throw std::invalid_argument("moe_expert_plane_bytes: not a ggml, groupwise or BF16 bank");
}

std::size_t moe_expert_slot_bytes(const Weight& gate_up, const Weight& down, std::int32_t experts,
                                  std::array<std::size_t, 6>* at) {
    const auto g      = moe_expert_plane_bytes(gate_up, experts);
    const auto d      = moe_expert_plane_bytes(down, experts);
    std::size_t total = 0;
    for (std::size_t q = 0; q < 6; ++q) {
        if (at != nullptr) (*at)[q] = total;
        total += ((q < 3 ? g[q] : d[q - 3]) + 255) & ~std::size_t(255);
    }
    return total;
}

bool moe_prefetch(const MoeWeights& w, const MoeConfig& config, const int* ids, int assignments,
                  int ctas, cudaStream_t stream) {
    if (w.gate_up_experts == nullptr || w.device_cache == nullptr || w.prefetch_plan == nullptr ||
        w.fetch_box != nullptr || w.device_cache->slots <= 0 || assignments <= 0) {
        return false;
    }
    const detail::moe::Geometry g = detail::moe::validate(w, config);
    detail::moe::StageArgs s;
    std::array<std::size_t, 6> at{};
    s.slot_bytes  = moe_expert_slot_bytes(w.gate_up, w.down, g.experts, &at);
    const auto gp = moe_expert_plane_bytes(w.gate_up, g.experts);
    const auto dp = moe_expert_plane_bytes(w.down, g.experts);
    for (std::size_t q = 0; q < 6; ++q) {
        const std::size_t b = q < 3 ? gp[q] : dp[q - 3];
        if (b % 16 != 0) return false;
        s.at[q]     = at[q];
        s.chunks[q] = static_cast<std::int64_t>(b / 16);
        s.chunks_per_expert += s.chunks[q];
    }
    if (g.experts > detail::moe::kStageMaxExperts ||
        assignments > w.device_cache->admit_assignments) {
        return false;
    }
    s.ids         = ids;
    s.assignments = assignments;
    s.experts     = g.experts;
    s.tables[0]   = w.gate_up_experts;
    s.tables[1]   = w.down_experts;
    s.arena_begin = w.held_begin;
    s.arena_end   = w.held_end;
    s.cache       = *w.device_cache;
    s.plan        = w.prefetch_plan;
    detail::moe::launch_prefetch(s, ctas > 0 ? ctas : std::max(16, device_class().sms / 4), stream);
    return true;
}

LinearPolicy moe_policy(LinearPolicy gate_up, LinearPolicy down) {
    if (!allows_a8(gate_up) || !allows_a8(down)) { return LinearPolicy::A16Only; }
    return allows_a4(gate_up) || allows_a4(down) ? LinearPolicy::AllowA4 : LinearPolicy::AllowA8;
}

LinearPolicy shared_moe_policy(LinearPolicy gate_up, LinearPolicy down) {
    return moe_policy(gate_up, down);
}

} // namespace ninferno::ops
