// The causal cache attention's one admitted domain (#312, causal_cache/plan_rules.h
// causal_domain_refusal), no GPU: each refusal names its reason and its kind (not a call, the
// execution contract, not compiled), and the plans' admission and the workspace query agree on
// every row count, width and envelope at the boundaries for every KV storage. And the INT8 plan of
// a decode graph on the boards' SM counts: one CTA an SM where they fill the card once; the time of
// a prompt call's CTAs, against each of them dealt in turn; and the calls of the invariant route
// profile that take the narrow split's kernel.
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/softmax_attention.h"
#include "ops/common/companion_room.h"
#include "ops/generic/generic_ring_shape.h"
#include "ops/softmax_attention/common/causal_geometry.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/plan.h"
#include "ops/softmax_attention/dense/causal_cache/int8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/int8/prompt_fast_layout.h"
#include "ops/softmax_attention/dense/causal_cache/plan_rules.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace detail = ninferno::ops::detail;
using detail::CausalRestriction;
using ninferno::ops::CausalAttentionExecutionEnvelope;
using ninferno::ops::kCausalAttentionMaximumVisibleKeys;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok && ++failures <= 12) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

bool refused_as(int heads, int kv, int batch, int width, CausalAttentionExecutionEnvelope e,
                CausalRestriction kind) {
    const auto refusal = detail::causal_domain_refusal(heads, kv, batch, width, width, e);
    return refusal && refusal->kind == kind;
}

// The attention and the ring leave the kernel beside a decode graph the same registers.
static_assert(ninferno::ops::kCompanionRegisters == 0 ||
              ninferno::ops::kCompanionRegisters == detail::generic::kRingCompanionRegisters);

// The CTAs of a decode graph's INT8 call (Int8KvCausalPlan::one_cta_per_sm): alone on their SMs
// they fill the card once; the build that has the other tile takes it where they would not, and
// Ampere's for a window too deep for the SMs. No shorter window gets the tile a deeper one is
// refused.
void check_int8_decode_wave() {
    if (!detail::kInt8KvOneCtaTile) return;
    using Plan = detail::Int8KvCausalPlan;
    for (const detail::CausalHeadPair p : detail::kCausalHeadPairs) {
        for (const int sms : {170, 128, 82, 70, 66, 60, 34, 28}) {
            for (int batch = 1; batch <= detail::kCausalMaxBatch; ++batch) {
                const int wave   = sms / (batch * p.kv_heads) * (batch * p.kv_heads);
                const bool fills = 10 * wave >= 9 * sms - 9;
                const bool two   = detail::int8_kv_two_cta_tile(batch > 1);
                for (int width = 1; width <= Plan::kTokenTile; ++width) {
                    bool one = true;
                    for (const std::uint32_t keys : {512u, 4096u, 32768u}) {
                        const Plan plan = detail::make_int8_kv_causal_plan(
                            p.query_heads, p.kv_heads, width, batch, {1, keys}, sms);
                        const int ctas = plan.partition.target * batch * p.kv_heads;
                        const std::string cell =
                            std::to_string(p.query_heads) + "/" + std::to_string(p.kv_heads) +
                            " heads, " + std::to_string(batch) + " x " + std::to_string(width) +
                            " tokens, " + std::to_string(keys) + " keys, " + std::to_string(sms) +
                            " SMs";
                        expect(plan.family == detail::Int8KvFamily::Grouped,
                               "a decode's family: " + cell);
                        expect(!plan.one_cta_per_sm || !fills || ctas == wave,
                               "one CTA an SM, not one wave of them: " + cell);
                        expect(plan.one_cta_per_sm || two, "a tile the build has not: " + cell);
                        expect(!plan.one_cta_per_sm || fills || !two,
                               "one CTA an SM leaves SMs idle: " + cell);
                        expect(one || !plan.one_cta_per_sm,
                               "one CTA an SM past a window of two: " + cell);
                        one = plan.one_cta_per_sm;
                    }
                    // From Ada on a deep window parts from it where a wave leaves SMs idle and
                    // three row tiles keep the others busy.
                    const bool uneven = batch > 1 && 15 * wave < 14 * sms &&
                                        width * (p.query_heads / p.kv_heads) > 32;
                    expect(!fills || one != uneven || NINFERNO_BUILD_ARCH < 89,
                           "32768 keys, " + std::to_string(batch) + " rows on " +
                               std::to_string(sms) + " SMs");
                }
            }
        }
    }
}

// int8_prompt_fast_makespan moves the SMs that free together at once; the CTAs one by one, each to
// the SM that frees first, end at the same time.
void check_int8_prompt_makespan() {
    for (const int sms : {1, 7, 28, 60, 70, 128, 170}) {
        for (int wide = 0; wide <= 3 * sms; wide += 1 + sms / 9) {
            for (int narrow = 0; narrow <= 5 * sms; narrow += 1 + sms / 7) {
                std::vector<long long> free_at(sms, 0);
                for (int i = 0; i < wide + narrow; ++i) {
                    *std::min_element(free_at.begin(), free_at.end()) +=
                        i < wide ? 100 : ninferno::ops::kInt8PromptHalfCtaPercent;
                }
                expect(detail::int8_prompt_fast_makespan(wide, narrow, sms) ==
                           *std::max_element(free_at.begin(), free_at.end()),
                       "INT8 prompt makespan: " + std::to_string(wide) + " CTAs and " +
                           std::to_string(narrow) + " half ones on " + std::to_string(sms) +
                           " SMs");
            }
        }
    }
}

// The narrow split's kernel under the invariant route profile (causal_narrow_split_tiles): one row
// tile at any depth, and in a short window any verify, none past a verify's widths and none of
// another profile.
template <class Plan>
void check_narrow_split(const char* dtype,
                        Plan (*make)(int, int, int, int, CausalAttentionExecutionEnvelope, int)) {
    for (const detail::CausalHeadPair p : detail::kCausalHeadPairs) {
        for (const int sms : {170, 128, 82, 70, 66, 60, 34, 28}) {
            for (const int batch : {1, 2, 8}) {
                for (int width = 1; width <= (batch == 1 ? 65 : detail::kCausalMaxBatchedWidth);
                     ++width) {
                    for (const std::uint32_t keys : {512u, 4096u, 32768u, 262144u}) {
                        const auto plan_of = [&] {
                            return make(p.query_heads, p.kv_heads, width, batch, {1, keys}, sms);
                        };
                        const std::string cell =
                            std::string(dtype) + " " + std::to_string(p.query_heads) + "/" +
                            std::to_string(p.kv_heads) + " heads, " + std::to_string(batch) +
                            " x " + std::to_string(width) + " tokens, " + std::to_string(keys) +
                            " keys, " + std::to_string(sms) + " SMs";
                        expect(!plan_of().narrow_split, "outside the profile: " + cell);
                        const ninferno::ops::ScopedInvariantRoutes invariant;
                        const Plan plan     = plan_of();
                        const int row_tiles = (width * (p.query_heads / p.kv_heads) + 15) / 16;
                        const bool verify =
                            NINFERNO_BUILD_ARCH >= 80 && width <= detail::kCausalMaxBatchedWidth;
                        expect(!plan.narrow_split || (verify && plan.partition.aligned &&
                                                      plan.launch_columns == width),
                               "not a verify's call: " + cell);
                        expect(!verify || plan.narrow_split || row_tiles > 1,
                               "a narrow call on the other tile: " + cell);
                        expect(!verify || plan.narrow_split || keys > 512 || batch * width > 8,
                               "a short window on the other tile: " + cell);
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    check_int8_decode_wave();
    check_int8_prompt_makespan();
    check_narrow_split("INT8", detail::make_int8_kv_causal_plan);
    check_narrow_split("BF16", detail::make_bf16_kv_causal_plan);
    const CausalAttentionExecutionEnvelope ok{1, 4096};
    // Admitted at the boundaries: 8 rows of 16 columns, one row of any width, every pair.
    for (const detail::CausalHeadPair p : detail::kCausalHeadPairs) {
        expect(!detail::causal_domain_refusal(p.query_heads, p.kv_heads, 8, 16, 16, ok) &&
                   !detail::causal_domain_refusal(p.query_heads, p.kv_heads, 1, 1, 4096, ok),
               "an admitted call refused");
    }
    expect(!detail::causal_domain_refusal(24, 4, 1, 1, 1,
                                          {1, kCausalAttentionMaximumVisibleKeys}),
           "the partition's whole capacity refused");
    // Each refusal and its kind.
    expect(refused_as(24, 4, 0, 1, ok, CausalRestriction::Semantic), "no row: not a call");
    expect(refused_as(24, 4, 1, 0, ok, CausalRestriction::Semantic), "no column: not a call");
    expect(refused_as(24, 4, 1, 1, {0, 16}, CausalRestriction::Semantic), "an empty envelope");
    expect(refused_as(24, 4, 1, 1, {32, 16}, CausalRestriction::Semantic), "an inverted envelope");
    expect(refused_as(24, 4, 9, 1, ok, CausalRestriction::Contract), "nine rows: the contract");
    expect(refused_as(24, 4, 2, 17, ok, CausalRestriction::Contract),
           "17 columns in a call of two rows: the contract");
    expect(refused_as(24, 4, 1, 1, {1, kCausalAttentionMaximumVisibleKeys + 1},
                      CausalRestriction::Contract),
           "past the partition's capacity: the contract");
    expect(refused_as(32, 4, 1, 1, ok, CausalRestriction::Coverage), "32/4: not compiled");
    // The message names the reason and the kind.
    try {
        detail::require_causal_plan_inputs("BF16", 24, 4, 17, 2, ok);
        expect(false, "a plan admitted 2 rows of 17 columns");
    } catch (const std::invalid_argument& error) {
        const std::string what = error.what();
        expect(what.find("BF16 attention: more than 16 columns") == 0 &&
                   what.find("(the execution contract)") != std::string::npos,
               "the plan's refusal: " + what);
    }
    // Through the public workspace query: an uncompiled pair and head size are not compiled, a
    // geometry no attention has is not a call.
    for (const auto& [geometry, kind] :
         {std::pair{ninferno::ops::AttentionHeadGeometry{detail::kCausalHeadDim, 32, 4},
                    "(not compiled)"},
          std::pair{ninferno::ops::AttentionHeadGeometry{128, 24, 4}, "(not compiled)"},
          std::pair{ninferno::ops::AttentionHeadGeometry{detail::kCausalHeadDim, 24, 5},
                    "(not a call)"}}) {
        std::string what = "admitted";
        try {
            (void)ninferno::ops::causal_softmax_attention_workspace_capacity_bytes(
                geometry, ninferno::KvCacheStorage::BFloat16, ok, 1, 1, 1, {nullptr, 80});
        } catch (const std::invalid_argument& error) { what = error.what(); }
        expect(what.size() >= std::strlen(kind) &&
                   what.compare(what.size() - std::strlen(kind), std::string::npos, kind) == 0,
               "the workspace query's geometry refusal names its kind: " + what);
    }
    // The plans and the workspace query agree on every boundary, for every storage.
    for (const ninferno::KvCacheStorage storage :
         {ninferno::KvCacheStorage::BFloat16, ninferno::KvCacheStorage::Int8Group64,
          ninferno::KvCacheStorage::Fp8E4M3Row256, ninferno::KvCacheStorage::Nvfp4Group16,
          ninferno::KvCacheStorage::Fp8KeyNvfp4Value}) {
        for (const int batch : {0, 1, 2, 8, 9}) {
            for (const int width : {0, 1, 16, 17}) {
                for (const CausalAttentionExecutionEnvelope e :
                     {ok, CausalAttentionExecutionEnvelope{0, 16},
                      CausalAttentionExecutionEnvelope{
                          1, kCausalAttentionMaximumVisibleKeys + 1}}) {
                    const bool admitted = !detail::causal_domain_refusal(24, 4, batch, width, width, e);
                    bool sized          = true;
                    try {
                        (void)ninferno::ops::causal_softmax_attention_workspace_capacity_bytes(
                            {detail::kCausalHeadDim, 24, 4}, storage, e, batch, width, width,
                            {nullptr, 80});
                    } catch (const std::invalid_argument&) { sized = false; }
                    expect(admitted == sized, "plan and workspace disagree at B=" +
                                                  std::to_string(batch) + " W=" +
                                                  std::to_string(width) + " keys " +
                                                  std::to_string(e.max_visible_keys));
                }
            }
        }
    }
    if (failures != 0) {
        std::fprintf(stderr, "causal admission: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("causal admission: one domain, each refusal named with its kind; a decode graph's "
                "INT8 CTAs fill the card\n");
    return 0;
}
