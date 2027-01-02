// ggml_frag_v1 routed-expert banks (core/ggml_frag.h) in the grouped MoE kernel: for every format
// with a map, a layer whose gate/up and down banks hold their code bytes in fragment order gives
// the same bytes as the published layer at every T from 1 to 64, under the prefill and invariant
// profiles, on every compiled schedule pair, and (IQ2_S, IQ3_XXS, Q4_K, Q4_0) on the A8 route's
// R8 kernel at decode widths. A control reads the fragment-order bytes as published and must differ
// (the permutation is not the identity on this data). A projection (ops::linear) refuses a frag
// weight.
#include "core/arena.h"
#include "core/ggml_frag.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/moe/moe_internal.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninferno;
namespace qw   = ninferno::test::quantized_weight;
namespace dmoe = ninferno::ops::detail::moe;

bool cuda_available() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

std::uint16_t to_bf16(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
}

// One bank on the device, published, and its fragment-order copy.
struct Bank {
    qw::PackedWeight packed;
    DeviceBuffer published, frag;
    Weight published_weight{}, frag_weight{};
};

std::unique_ptr<Bank> make_bank(QType format, std::int32_t n, std::int32_t k, std::uint32_t seed) {
    auto bank    = std::make_unique<Bank>();
    bank->packed = qw::make_patterned_weight(format, n, k, seed);
    const std::uint64_t shape[] = {static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k)};
    const auto g = weight_geometry(format, bank->packed.weight.layout, shape);
    if (g.code_bytes_per_row * n != bank->packed.code_plane_bytes) {
        throw std::runtime_error("the fixture's code plane is not the geometry's");
    }
    auto bytes = bank->packed.payload;
    if (ggml_frag_format(format)) {
        for (std::int32_t r = 0; r < n; ++r) {
            const auto at = static_cast<std::size_t>(r) * g.code_bytes_per_row;
            ggml_frag_row(format, static_cast<std::uint64_t>(k), bank->packed.payload.data() + at,
                          bytes.data() + at, true);
        }
    }
    bank->published = DeviceBuffer(bank->packed.payload.size());
    bank->published.copy_from_host(bank->packed.payload.data(), bank->published.bytes);
    bank->frag = DeviceBuffer(bytes.size());
    bank->frag.copy_from_host(bytes.data(), bank->frag.bytes);
    bank->published_weight = bank->packed.device_weight(bank->published.p);
    bank->frag_weight      = bank->packed.device_weight(bank->frag.p);
    if (ggml_frag_format(format)) { bank->frag_weight.layout = QuantLayout::GgmlFrag; }
    return bank;
}

std::unique_ptr<Bank> make_router(std::int32_t experts, std::int32_t hidden, std::uint32_t seed) {
    auto bank = std::make_unique<Bank>();
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 0.08F);
    std::vector<std::uint16_t> words(static_cast<std::size_t>(experts) * hidden);
    for (auto& w : words) { w = to_bf16(normal(rng)); }
    bank->published = DeviceBuffer(words.size() * 2);
    bank->published.copy_from_host(words.data(), bank->published.bytes);
    Weight w{};
    w.qtype  = QType::BF16;
    w.layout = QuantLayout::Contiguous;
    w.qdata = w.payload = bank->published.p;
    w.payload_bytes     = bank->published.bytes;
    w.n = w.shape[0] = w.padded_shape[0] = experts;
    w.k = w.shape[1] = w.padded_shape[1] = hidden;
    w.ndim                 = 2;
    bank->published_weight = bank->frag_weight = w;
    return bank;
}

struct Case {
    std::string label;
    QType gate_up, down;
    std::int32_t experts, top_k, hidden, inter;
    ops::MoeActivation activation;
};

struct Layer {
    std::unique_ptr<Bank> router, gate_up, down;
    ops::MoeWeights published, frag, control;
    ops::MoeConfig config;
};

Layer make_layer(const Case& c, std::uint32_t seed) {
    Layer l;
    const int sets = c.activation == ops::MoeActivation::Relu2 ? 1 : 2;
    l.router  = make_router(c.experts, c.hidden, seed);
    l.gate_up = make_bank(c.gate_up, c.experts * sets * c.inter, c.hidden, seed + 1);
    l.down    = make_bank(c.down, c.experts * c.hidden, c.inter, seed + 2);
    l.published.router = l.frag.router = l.control.router = l.router->published_weight;
    l.published.gate_up = l.gate_up->published_weight;
    l.published.down    = l.down->published_weight;
    l.frag.gate_up      = l.gate_up->frag_weight;
    l.frag.down         = l.down->frag_weight;
    // The fragment-order bytes read as published.
    l.control.gate_up         = l.gate_up->published_weight;
    l.control.gate_up.qdata   = l.gate_up->frag_weight.qdata;
    l.control.gate_up.payload = l.gate_up->frag_weight.payload;
    l.control.down            = l.down->published_weight;
    l.control.down.qdata      = l.down->frag_weight.qdata;
    l.control.down.payload    = l.down->frag_weight.payload;
    l.config.top_k            = c.top_k;
    l.config.activation       = c.activation;
    if (c.activation == ops::MoeActivation::Relu2) {
        l.config.scoring      = ops::MoeScoring::Sigmoid;
        l.config.routed_scale = 2.5F;
    }
    return l;
}

std::vector<std::uint16_t> run(const Case& c, const Layer& l, const ops::MoeWeights& w,
                               const std::vector<std::uint16_t>& x, std::int32_t t,
                               const dmoe::MoePlan* plan = nullptr) {
    DeviceBuffer dx(static_cast<std::size_t>(t) * c.hidden * 2);
    dx.copy_from_host(x.data(), dx.bytes);
    DeviceBuffer dout(dx.bytes);
    check(cudaMemset(dout.p, 0xff, dout.bytes), "poison");
    const auto capacity = plan ? dmoe::plan_workspace_bytes(w, l.config, t, *plan)
                               : ops::moe_workspace_bytes(w, l.config, t, t);
    DeviceArena workspace(std::max<std::size_t>(capacity, 256));
    Tensor tx(dx.p, DType::BF16, {c.hidden, t});
    Tensor tout(dout.p, DType::BF16, {c.hidden, t});
    if (plan) {
        dmoe::moe_with_plan(tx, w, l.config, ops::MoeEpilogue::Store, tout, workspace, nullptr,
                            *plan);
    } else {
        ops::moe(tx, w, l.config, ops::MoeEpilogue::Store, tout, workspace, nullptr);
    }
    check(cudaDeviceSynchronize(), "moe");
    std::vector<std::uint16_t> out(static_cast<std::size_t>(t) * c.hidden);
    check(cudaMemcpy(out.data(), dout.p, dout.bytes, cudaMemcpyDeviceToHost), "download");
    return out;
}

std::vector<std::uint16_t> random_bf16(std::size_t n, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    std::vector<std::uint16_t> out(n);
    for (auto& v : out) { v = to_bf16(u(rng)); }
    return out;
}

int compare(const std::string& label, const std::vector<std::uint16_t>& a,
            const std::vector<std::uint16_t>& b) {
    if (a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 2) == 0) { return 0; }
    std::size_t first = 0;
    while (first < std::min(a.size(), b.size()) && a[first] == b[first]) { ++first; }
    std::cerr << label << ": frag differs from published (first at " << first << ")\n";
    return 1;
}

int check_case(const Case& c, std::uint32_t seed) {
    const Layer l = make_layer(c, seed);
    const auto x  = random_bf16(static_cast<std::size_t>(300) * c.hidden, seed + 7);
    int failures  = 0;
    int compared  = 0;
    // Default routes: decode, streaming and wide widths.
    for (std::int32_t t = 1; t <= 64; ++t, ++compared) {
        failures += compare(c.label + " T=" + std::to_string(t), run(c, l, l.published, x, t),
                            run(c, l, l.frag, x, t));
    }
    // The prefill profile (the wide schedule from 17 tokens) and the invariant profile.
    for (const std::int32_t t : {17, 33, 64, 130, 300}) {
        const ops::ScopedPrefillRoutes profile(true);
        failures += compare(c.label + " prefill T=" + std::to_string(t),
                            run(c, l, l.published, x, t), run(c, l, l.frag, x, t));
        ++compared;
    }
    for (const std::int32_t t : {1, 8, 40, 300}) {
        const ops::ScopedInvariantRoutes invariant(true);
        failures += compare(c.label + " invariant T=" + std::to_string(t),
                            run(c, l, l.published, x, t), run(c, l, l.frag, x, t));
        ++compared;
    }
    // Every compiled schedule pair.
    int plans = 0;
    for (int gu = 0; gu < dmoe::schedule_count(); ++gu) {
        for (int dn = 0; dn < dmoe::schedule_count(); ++dn) {
            dmoe::MoePlan p;
            p.router_schedule  = dmoe::select_plan(l.published, l.config, 1, false).router_schedule;
            p.gate_up_schedule = gu;
            p.down_schedule    = dn;
            p.job_columns      = dmoe::plan_job_columns(p);
            if (!dmoe::plan_compiled(l.published, p)) { continue; }
            ++plans;
            for (const std::int32_t t : {1, 9, 40}) {
                failures += compare(c.label + " plan " + dmoe::plan_name(p) + " T=" +
                                        std::to_string(t),
                                    run(c, l, l.published, x, t, &p),
                                    run(c, l, l.frag, x, t, &p));
                ++compared;
            }
        }
    }
    // Compare each side of the half-job and whole-job boundaries
    // with a short fragment Down tile of 32 or 64 slots. Force a 32-slot
    // first stage so the Down schedule sets the job width.
    if (c.down == QType::GGML_IQ2_S ||
        (c.down == QType::GGML_IQ3_XXS && c.gate_up == QType::GGML_IQ2_S)) {
        Case dense       = c;
        dense.top_k      = dense.experts;
        const Layer full = make_layer(dense, seed);
        for (const int schedule : {4, 5}) {
            dmoe::MoePlan p;
            p.router_schedule =
                dmoe::select_plan(full.published, full.config, 1, false).router_schedule;
            p.gate_up_schedule = 4;
            p.down_schedule    = schedule;
            p.job_columns      = dmoe::plan_job_columns(p);
            if (!dmoe::plan_compiled(full.published, p)) continue;
            for (const std::int32_t t : {31, 32, 33, 63, 64, 65, 129}) {
                failures +=
                    compare(c.label + " prompt " + dmoe::plan_name(p) + " T=" + std::to_string(t),
                            run(dense, full, full.published, x, t, &p),
                            run(dense, full, full.frag, x, t, &p));
                ++compared;
            }
        }
    }
    // Control: the permuted bytes under the published layout must give other results.
    const bool permuted = ggml_frag_format(c.gate_up) || ggml_frag_format(c.down);
    if (permuted && run(c, l, l.published, x, 8) == run(c, l, l.control, x, 8)) {
        std::cerr << c.label << ": the fragment-order bytes read as published gave the same "
                     "output; the comparison would not see a wrong map\n";
        ++failures;
    }
    if (failures == 0) {
        std::cout << c.label << ": " << compared << " calls byte-identical (" << plans
                  << " schedule pairs)\n";
    }
    return failures;
}

// The A8 route (R8, moe_r8.cuh) on a frag bank: under an A8 expert policy an IQ2_S, IQ3_XXS,
// Q4_K or Q4_0 frag bank gives the published bank's bytes, on the default route up to eight tokens
// and on every R8 schedule of either stage the bank admits up to the widest R8 call (Q4_0 at any K
// of whole blocks, its natural tail too); the fragment-order bytes read as published differ.
int check_a8(const Case& c, std::uint32_t seed) {
    if (c.gate_up != QType::GGML_IQ2_S && c.gate_up != QType::GGML_IQ3_XXS &&
        c.gate_up != QType::GGML_Q4_K && c.gate_up != QType::GGML_Q4_0) {
        return 0;
    }
    Layer l = make_layer(c, seed);
    for (auto* w : {&l.published, &l.frag, &l.control}) {
        w->expert_policy = ops::LinearPolicy::AllowA8;
    }
    const bool down_r8 = dmoe::r8_expert_supports(l.frag.down);
    // Under a wide tile's 64 tokens, so that the default plan is a streaming one in every layer.
    constexpr std::int32_t widest = 63;
    const auto x = random_bf16(static_cast<std::size_t>(widest) * c.hidden, seed + 7);
    int failures = 0, compared = 0;
    // The default route takes w4r1 on the frag bank at every T.
    for (std::int32_t t = 1; t <= 8; ++t, ++compared) {
        const auto p = dmoe::select_plan(l.frag, l.config, t, false);
        if (p.gate_up_r8 != 0) {
            std::cerr << c.label << " T=" << t << ": the frag bank took " << dmoe::plan_name(p)
                      << ", not w4r1\n";
            ++failures;
        }
        failures += compare(c.label + " A8 default T=" + std::to_string(t),
                            run(c, l, l.published, x, t), run(c, l, l.frag, x, t));
    }
    for (int s = 0; s < dmoe::r8_schedule_count(); ++s) {
        for (const std::int32_t t : {1, 3, 8, widest}) {
            auto p        = dmoe::select_plan(l.published, l.config, t, false);
            p.gate_up_r8  = s;
            p.down_r8     = down_r8 ? s : -1;
            p.volta_hmma  = false;
            p.job_columns = dmoe::plan_job_columns(p);
            failures += compare(c.label + " A8 " + dmoe::plan_name(p) + " T=" + std::to_string(t),
                                run(c, l, l.published, x, t, &p), run(c, l, l.frag, x, t, &p));
            ++compared;
        }
    }
    auto p        = dmoe::select_plan(l.published, l.config, 2, false);
    p.gate_up_r8  = 0;
    p.down_r8     = down_r8 ? 0 : -1;
    p.volta_hmma  = false;
    p.job_columns = dmoe::plan_job_columns(p);
    if (run(c, l, l.published, x, 2, &p) == run(c, l, l.control, x, 2, &p)) {
        std::cerr << c.label << ": the fragment-order bytes read as published by R8 gave the "
                     "same output\n";
        ++failures;
    }
    if (failures == 0) { std::cout << c.label << ": " << compared << " A8 calls byte-identical\n"; }
    return failures;
}

// The grouped W4A8 (MoePlan::w4a8_gate_up / w4a8_down, moe_w4a8_frag.cu) on a frag bank: under an A8 expert policy
// the prefill plan with both stages on the int8 tile gives the published bank's bytes at widths
// across a job and with partial tiles; the fragment-order bytes read as published differ.
int check_w4a8(const Case& c, std::uint32_t seed) {
    Layer l = make_layer(c, seed);
    for (auto* w : {&l.published, &l.frag, &l.control}) {
        w->expert_policy = ops::LinearPolicy::AllowA8;
    }
    const auto x = random_bf16(static_cast<std::size_t>(130) * c.hidden, seed + 9);
    // A fragment-ordered i-quant bank does not take the grouped W4A8 (its fragment loaders already
    // match it): a forced plan is refused before a launch.
    const auto iquant = [](QType q) { return q == QType::GGML_IQ2_S || q == QType::GGML_IQ3_XXS; };
    if (iquant(c.gate_up) || iquant(c.down)) {
        auto p         = dmoe::select_plan(l.published, l.config, 17, true);
        p.w4a8_gate_up = p.w4a8_down = true;
        p.volta_hmma   = false; // the forced stages, not Volta's HMMA plan
        bool refused   = false;
        try {
            (void)run(c, l, l.frag, x, 17, &p);
        } catch (const std::invalid_argument&) { refused = true; }
        if (!refused) {
            std::cerr << c.label << ": the fragment-order i-quant bank took the grouped W4A8\n";
            return 1;
        }
        // The other bank's stage takes the tier where it admits it (#311) and has no FP16 tile: the
        // prefill plan of the fragment-order layer puts that stage alone on it, and gives the
        // published layer's bytes under the same plan, the FP16 tile's stages too.
        const auto admitted = [&](const Weight& bank) {
            return dmoe::w4a8_bank_refusal(l.frag, bank) == dmoe::BankRefusal::None;
        };
        int failures = 0;
        for (const std::int32_t t : {17, 130}) {
            const auto s = dmoe::select_plan(l.frag, l.config, t, true);
            if (s.w4a8_gate_up != (admitted(l.frag.gate_up) && !s.fp16_gate_up) ||
                s.w4a8_down != (admitted(l.frag.down) && !s.fp16_down) ||
                (iquant(c.gate_up) && s.w4a8_gate_up) || (iquant(c.down) && s.w4a8_down)) {
                std::cerr << c.label << ": T=" << t << " plan " << dmoe::plan_name(s)
                          << " does not put exactly the admitted banks' stages on the tier\n";
                ++failures;
                continue;
            }
            failures += compare(c.label + " " + dmoe::plan_name(s) + " T=" + std::to_string(t),
                                run(c, l, l.published, x, t, &s), run(c, l, l.frag, x, t, &s));
        }
        if (failures == 0) {
            std::cout << c.label << ": W4A8 refused on the fragment-order bank, the other stage's "
                                    "plan byte-identical across layouts\n";
        }
        return failures;
    }
    int failures = 0, compared = 0;
    for (const std::int32_t t : {17, 64, 130}) {
        auto p = dmoe::select_plan(l.published, l.config, t, true);
        p.w4a8_gate_up = p.w4a8_down = true;
        p.volta_hmma   = false; // the forced stages, not Volta's HMMA plan
        failures += compare(c.label + " W4A8 T=" + std::to_string(t),
                            run(c, l, l.published, x, t, &p), run(c, l, l.frag, x, t, &p));
        ++compared;
    }
    auto p = dmoe::select_plan(l.published, l.config, 17, true);
    p.w4a8_gate_up = p.w4a8_down = true;
    p.volta_hmma   = false; // the forced stages, not Volta's HMMA plan
    if (run(c, l, l.published, x, 17, &p) == run(c, l, l.control, x, 17, &p)) {
        std::cerr << c.label
                  << ": the fragment-order bytes read as published by W4A8 gave the "
                     "same output\n";
        ++failures;
    }
    if (failures == 0) {
        std::cout << c.label << ": " << compared << " W4A8 calls byte-identical\n";
    }
    return failures;
}

// Routing to all experts makes every job's slot count deterministic.
// Compare both unmodified published tiles with the fragment-order path,
// including the first slot of a second half and of a second whole job.
int check_iq2_prompts(const Case& c, std::uint32_t seed) {
    Layer l = make_layer(c, seed);
    if (c.activation == ops::MoeActivation::Situ) {
        l.config.alpha = 4.0F;
        l.config.limit = 25.0F;
    }
    const auto x = random_bf16(static_cast<std::size_t>(129) * c.hidden, seed + 5);
    int failures = 0;
    for (int schedule : {4, 5}) {
        dmoe::MoePlan p;
        p.router_schedule  = 3;
        p.gate_up_schedule = schedule;
        p.down_schedule    = 4;
        p.job_columns      = dmoe::plan_job_columns(p);
        // Fill only one column in each successive group of eight and check the last real one.
        for (const int t : {1, 7, 9, 17, 25, 31, 32, 33, 63, 64, 65, 129}) {
            failures += compare(c.label + " " + dmoe::plan_name(p) + " T=" + std::to_string(t),
                                run(c, l, l.published, x, t, &p), run(c, l, l.frag, x, t, &p));
        }
    }
    return failures;
}

// A gate bank and an up bank in two formats run as two launches. The tile of 8 slots keeps the
// general kernel, and every tile sums K in one order, so the wider ones must give its bytes.
int check_prompt_halves(const Case& c, QType up, std::uint32_t seed) {
    Layer l       = make_layer(c, seed);
    l.gate_up     = make_bank(c.gate_up, c.experts * c.inter, c.hidden, seed + 7);
    const auto ub = make_bank(up, c.experts * c.inter, c.hidden, seed + 8);
    const auto of = [](const Bank& b, QType q) {
        return ggml_frag_format(q) ? b.frag_weight : b.published_weight;
    };
    l.frag.gate_up = of(*l.gate_up, c.gate_up);
    l.frag.up      = of(*ub, up);
    const auto x   = random_bf16(static_cast<std::size_t>(129) * c.hidden, seed + 5);
    int failures   = 0;
    for (const int t : {1, 31, 32, 33, 63, 64, 65, 129}) {
        dmoe::MoePlan p;
        p.router_schedule    = 3;
        p.gate_up_schedule   = 3;
        p.down_schedule      = 4;
        p.job_columns        = dmoe::plan_job_columns(p);
        const auto reference = run(c, l, l.frag, x, t, &p);
        for (const int schedule : {4, 5}) {
            p.gate_up_schedule = schedule;
            p.job_columns      = dmoe::plan_job_columns(p);
            failures += compare(c.label + " " + dmoe::plan_name(p) + " T=" + std::to_string(t),
                                reference, run(c, l, l.frag, x, t, &p));
        }
    }
    return failures;
}

// Published IQ3_S uses grouped W4A8. Route every token to every expert so
// the last job has a known width. Compare the 64-slot GateUp tile to the
// existing 32-slot one with the same router and register MMA Down stage.
int check_iq3s_gate_up(const Case& c, std::uint32_t seed) {
    Layer l                   = make_layer(c, seed);
    l.published.expert_policy = ops::LinearPolicy::AllowA8;
    const auto x              = random_bf16(static_cast<std::size_t>(129) * c.hidden, seed + 9);
    dmoe::MoePlan small;
    small.router_schedule  = 3;
    small.gate_up_schedule = 4;
    small.down_schedule    = 4;
    small.job_columns      = 32;
    small.w4a8_gate_up     = true;
    auto wide              = small;
    wide.job_columns       = 64;
    int failures           = 0;
    for (const int t : {1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 129}) {
        failures +=
            compare(c.label + " T=" + std::to_string(t), run(c, l, l.published, x, t, &small),
                    run(c, l, l.published, x, t, &wide));
    }
    return failures;
}

// Four assignments to four experts put exactly t slots in every list.
// Compare the unmodified 16-column grouping with both wider plans,
// through the two launches of a mixed Gate and Up as well as GateUp.
int check_iq2_a8_prompts(const Case& c, std::uint32_t seed) {
    Layer l = make_layer(c, seed);
    std::unique_ptr<Bank> up;
    if (c.gate_up == QType::GGML_IQ2_XXS) {
        l.gate_up = make_bank(c.gate_up, c.experts * c.inter, c.hidden, seed + 7);
        up        = make_bank(QType::GGML_IQ2_XS, c.experts * c.inter, c.hidden, seed + 8);
        l.published.gate_up = l.gate_up->published_weight;
        l.published.up      = up->published_weight;
    }
    l.published.expert_policy = ops::LinearPolicy::AllowA8;
    const auto x              = random_bf16(static_cast<std::size_t>(129) * c.hidden, seed + 9);
    int failures              = 0;
    for (const int t : {1, 31, 32, 33, 47, 48, 49, 63, 64, 65, 129}) {
        auto p         = dmoe::select_plan(l.published, l.config, t, true);
        p.w4a8_gate_up = p.w4a8_down = true;
        p.volta_hmma                 = false;
        p.gate_up_r8 = p.down_r8 = -1;
        p.job_columns            = 16;
        const auto reference     = run(c, l, l.published, x, t, &p);
        for (const int columns : {32, 64}) {
            p.job_columns = columns;
            const auto label =
                c.label + " T=" + std::to_string(t) + " W=" + std::to_string(columns);
            failures += compare(label, reference, run(c, l, l.published, x, t, &p));
        }
    }
    return failures;
}

// Every token visits every expert, so the two plans cover both sides of
// the 32- and 64-slot job boundaries without depending on router scores.
// The 32-slot Down always uses the scalar stores. Also compare both Q4_K layouts.
int check_down_pairs(const Case& c, std::uint32_t seed) {
    Layer l                   = make_layer(c, seed);
    l.published.expert_policy = l.frag.expert_policy = ops::LinearPolicy::AllowA8;
    const auto x = random_bf16(static_cast<std::size_t>(129) * c.hidden, seed + 9);
    int failures = 0;
    // Q4_K can skip a 16-slot band in either warp. Cross both boundaries.
    for (const int t : {15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 129}) {
        if (c.down != QType::GGML_Q4_K && (t <= 17 || (t >= 47 && t <= 49))) continue;
        auto p         = dmoe::select_plan(l.published, l.config, t, true);
        // The FP16 Down on the plan's own choice, before the int8 controls are forced: both layouts
        // take K in the same order.
        if (c.down == QType::GGML_Q4_K && p.fp16_down && !p.w4a8_down) {
            failures += compare(c.label + " FP16 T=" + std::to_string(t),
                                run(c, l, l.published, x, t, &p), run(c, l, l.frag, x, t, &p));
        }
        p.w4a8_gate_up = p.w4a8_down = true;
        p.volta_hmma                 = false;
        p.gate_up_r8 = p.down_r8 = -1;
        p.job_columns            = 32;
        const auto reference     = run(c, l, l.published, x, t, &p);
        p.job_columns            = 64;
        const auto label         = c.label + " T=" + std::to_string(t);
        failures += compare(label, reference, run(c, l, l.published, x, t, &p));
        if (c.down == QType::GGML_Q4_K) {
            failures += compare(label + " fragment", reference, run(c, l, l.frag, x, t, &p));
        }
    }
    return failures;
}

int check_linear_refuses(std::uint32_t seed) {
    const auto bank = make_bank(QType::GGML_Q4_0, 64, 2048, seed);
    DeviceBuffer dx(2048 * 2), dout(64 * 2);
    Tensor x(dx.p, DType::BF16, {2048, 1});
    Tensor out(dout.p, DType::BF16, {64, 1});
    try {
        ops::linear(x, bank->frag_weight, out, nullptr);
    } catch (const std::exception& error) {
        if (std::string(error.what()).find("ggml_frag_v1") != std::string::npos) {
            std::cout << "linear refuses a frag weight: " << error.what() << '\n';
            return 0;
        }
        std::cerr << "linear refused a frag weight with another message: " << error.what()
                  << '\n';
        return 1;
    }
    std::cerr << "linear accepted a ggml_frag_v1 weight\n";
    return 1;
}

} // namespace

int main() {
    if (!cuda_available()) {
        std::cout << "CUDA unavailable; skipping moe frag test\n";
        return 77;
    }
    using A = ops::MoeActivation;
    // Each adopted format; K with and without a Q4_0 tail (K/32 % 4 blocks left natural); the
    // shapes of the shipped layers at reduced E (Nemotron Q4_0 2688 / 1856, Gemma 4 26B Q4_0
    // 2816 / 704, Qwen3.6 Q4_K 2048 with a Q6_K down, Qwen3.6 IQ2_S / IQ3_XXS 2048 / 512).
    const Case cases[] = {
        {"q40 H1024 F224", QType::GGML_Q4_0, QType::GGML_Q4_0, 8, 2, 1024, 224, A::SwiGlu},
        {"nemotron-like q40 H2688 F1856", QType::GGML_Q4_0, QType::GGML_Q4_0, 8, 6, 2688, 1856,
         A::Relu2},
        {"gemma-like q40 H2816 F704", QType::GGML_Q4_0, QType::GGML_Q4_0, 8, 4, 2816, 704,
         A::GeGluTanh},
        {"q4k H512 F256", QType::GGML_Q4_K, QType::GGML_Q4_K, 8, 2, 512, 256, A::SwiGlu},
        {"qwen-like q4k/q6k H2048 F512", QType::GGML_Q4_K, QType::GGML_Q6_K, 8, 4, 2048, 512,
         A::SwiGlu},
        {"iq3xxs H512 F512", QType::GGML_IQ3_XXS, QType::GGML_IQ3_XXS, 8, 2, 512, 512, A::SwiGlu},
        {"iq2s H2048 F768", QType::GGML_IQ2_S, QType::GGML_IQ2_S, 4, 2, 2048, 768, A::SwiGlu},
        {"iq2s H512 F256", QType::GGML_IQ2_S, QType::GGML_IQ2_S, 8, 2, 512, 256, A::SwiGlu},
        // One fragment-order i-quant bank beside a plain one (#311: the plain IQ3_S / IQ2_XXS
        // bank's stage alone on the int8 tier): Qwen3.6-35B-A3B UD-Q3_K_S and UD-IQ2_XXS.
        {"qwen-like iq3xxs/iq3s H2048 F512", QType::GGML_IQ3_XXS, QType::GGML_IQ3_S, 8, 4, 2048,
         512, A::SwiGlu},
        {"qwen-like iq2xxs/iq2s H2048 F512", QType::GGML_IQ2_XXS, QType::GGML_IQ2_S, 8, 4, 2048,
         512, A::SwiGlu},
        {"qwen-like iq2s/iq3xxs H2048 F512", QType::GGML_IQ2_S, QType::GGML_IQ3_XXS, 8, 4, 2048,
         512, A::SwiGlu},
    };
    int failures = 0;
    try {
        std::uint32_t seed = 20260927U;
        for (const auto& c : cases) {
            failures += check_case(c, seed += 100);
            failures += check_a8(c, seed + 50);
            failures += check_w4a8(c, seed + 70);
        }
        // Every expert receives every token. Widths 5..8 must consume
        // the tail slots and the last width exercises all eight.
        // check_a8 compares fragment order to the published-byte path.
        failures += check_a8({"iq2s all slots H3072 F256", QType::GGML_IQ2_S, QType::GGML_IQ3_XXS,
                              8, 8, 3072, 256, A::SwiGlu},
                             seed + 2);
        failures += check_iq2_prompts({"iq2s SwiGLU prompt", QType::GGML_IQ2_S, QType::GGML_IQ3_XXS,
                                       4, 4, 2048, 512, A::SwiGlu},
                                      seed + 3);
        failures += check_iq2_prompts({"iq2s GeGLU prompt", QType::GGML_IQ2_S, QType::GGML_IQ4_NL,
                                       4, 4, 2816, 704, A::GeGluTanh},
                                      seed + 4);
        failures += check_iq2_prompts(
            {"iq2s Situ prompt", QType::GGML_IQ2_S, QType::GGML_IQ4_NL, 4, 4, 2304, 1152, A::Situ},
            seed + 5);
        failures += check_iq2_prompts({"iq3xxs SwiGLU prompt", QType::GGML_IQ3_XXS,
                                       QType::GGML_IQ4_NL, 4, 4, 2048, 704, A::SwiGlu},
                                      seed + 6);
        failures += check_iq2_prompts({"iq3xxs GeGLU prompt", QType::GGML_IQ3_XXS,
                                       QType::GGML_IQ4_NL, 4, 4, 2816, 704, A::GeGluTanh},
                                      seed + 7);
        failures += check_iq2_prompts({"iq3xxs Situ prompt", QType::GGML_IQ3_XXS,
                                       QType::GGML_IQ4_NL, 4, 4, 2304, 1152, A::Situ},
                                      seed + 8);
        for (const auto& [gate, up] : {std::pair{QType::GGML_IQ3_XXS, QType::GGML_IQ3_S},
                                       std::pair{QType::GGML_IQ2_S, QType::GGML_IQ3_XXS},
                                       std::pair{QType::GGML_IQ3_S, QType::GGML_IQ2_S}}) {
            failures +=
                check_prompt_halves({"prompt halves " + std::to_string(static_cast<int>(gate)),
                                     gate, QType::GGML_IQ3_XXS, 4, 4, 2048, 512, A::SwiGlu},
                                    up, seed += 100);
        }
        failures += check_iq3s_gate_up(
            {"iq3s SwiGLU prompt", QType::GGML_IQ3_S, QType::GGML_Q4_0, 4, 4, 2048, 512, A::SwiGlu},
            seed + 3);
        failures += check_iq3s_gate_up({"iq3s GeGLU prompt", QType::GGML_IQ3_S, QType::GGML_Q4_0, 4,
                                        4, 2816, 704, A::GeGluTanh},
                                       seed + 4);
        failures += check_iq2_a8_prompts(
            {"IQ2 XS prompt", QType::GGML_IQ2_XS, QType::GGML_IQ2_XS, 4, 4, 2048, 512, A::SwiGlu},
            seed += 100);
        failures += check_iq2_a8_prompts({"IQ2 mixed prompt", QType::GGML_IQ2_XXS,
                                          QType::GGML_IQ2_XS, 4, 4, 2048, 512, A::SwiGlu},
                                         seed += 100);
        for (const auto q :
             {QType::GGML_IQ3_S, QType::GGML_IQ4_XS, QType::GGML_IQ4_NL, QType::GGML_Q4_K}) {
            const int k = q == QType::GGML_IQ4_NL ? 704 : 512;
            failures += check_down_pairs({"paired Down " + std::to_string(static_cast<int>(q)),
                                          QType::GGML_Q4_0, q, 4, 4, 512, k, A::SwiGlu},
                                         seed += 100);
        }
        failures += check_down_pairs({"Q4_K fragment Down K=768", QType::GGML_Q4_0,
                                      QType::GGML_Q4_K, 4, 4, 512, 768, A::SwiGlu},
                                     seed + 2);
        failures += check_linear_refuses(seed + 1);
    } catch (const std::exception& e) {
        std::cerr << "moe frag test: unexpected exception: " << e.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << "moe frag: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "moe frag: all cases passed\n";
    return 0;
}
