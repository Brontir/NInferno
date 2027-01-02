#include "ops/generic/registered_claim.h"

#include "core/device_class.h"
#include "core/weight_walk.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_fp8_block.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/relative_score.h"
#include "ops/generic/route_duel.h"
#include "ops/generic/route_duel_run.h"
#include "ops/generic/route_table.h"
#include "ops/route_pins.h"

#include <algorithm>

namespace ninferno::ops::detail::generic {
namespace {

// Whether the ranking has a call of a registered shape that lies in the ring tile's band and is too
// little work for the tile (ring_verify_takes): until a start's duel gives the call to the shape's
// own kernel, which the start records with it. What the three take over the fastest of them, the
// mean over the calls of Q8_0 that the tile's rule leaves, eight shapes and more at 5 to 48 tokens,
// percent:
//                      RTX 3060   3090   4070 Ti   4070 Ti SUPER   4090   5090
//   own kernel             52      53       77          50          45     38
//   the ranking's           0.3     1.3      0           0           0      5.2
//   the ring tile          22      20       45          41          36     19
bool ranked_over_own(const Ask& ask, const Problem& problem, const Weight& weight) {
    return !wide_outside_round(ask, problem.qtype) &&
           ring_verify_reads(problem, weight, ask.tokens) && !own_won_duel(ask, problem) &&
           !records_dense_calls();
}

// What takes a decode or verify call: Owned where nothing does, or where a pin of the decode
// widths keeps the call on the shape's kernel (owned_decode_r8).
RegisteredClaim verify_claim(const Problem& problem, const Weight& weight, std::int32_t tokens) {
    if (tokens <= kDecodePinMaxTokens && route_pins().decode != DecodeRoute::Auto) {
        return RegisteredClaim::Owned;
    }
    if (owned_bf16_emulated(weight.qtype)) return RegisteredClaim::Bf16Emulated;
    const Ask ask = resolve_ask(tokens, false);
    // The generic path has the calls of the tile's rule, whichever of its routes it gives them.
    if (ring_verify_ruled(ask, problem, weight)) return RegisteredClaim::RingVerify;
    if (dueled_over_own(ask, problem, weight)) return RegisteredClaim::Duel;
    return ranked_over_own(ask, problem, weight) ? RegisteredClaim::RingBand
                                                 : RegisteredClaim::Owned;
}

} // namespace

const char* registered_claim_name(RegisteredClaim claim) {
    switch (claim) {
    case RegisteredClaim::Owned:
        return "owned";
    case RegisteredClaim::Invariant:
        return "invariant";
    case RegisteredClaim::Unregistered:
        return "unregistered";
    case RegisteredClaim::OwnedDecodeR8:
        return "owned_decode_r8";
    case RegisteredClaim::PrefillA8:
        return "prefill_a8";
    case RegisteredClaim::OwnedPrefillW4a8:
        return "owned_prefill_w4a8";
    case RegisteredClaim::VoltaTiled:
        return "volta_tiled";
    case RegisteredClaim::Bf16Emulated:
        return "bf16_emulated";
    case RegisteredClaim::RingVerify:
        return "ring_verify";
    case RegisteredClaim::RingBand:
        return "ring_band";
    case RegisteredClaim::Duel:
        return "duel";
    case RegisteredClaim::RouteTable:
        return "route_table";
    }
    return "unknown";
}

bool owned_bf16_emulated(QType qtype) {
    const auto features = current_features();
    return qtype == QType::Q8_G32_FP16 && features.mma_tensor && !features.mma_bf16_native;
}

RegisteredDecision registered_decision(const Weight& weight, LinearPolicy policy,
                                       std::int32_t tokens, Epilogue epilogue, bool registered) {
    tokens                       = prefill_route_tokens(tokens);
    const LinearPolicy a8_policy = prefill_a8_policy(weight.qtype, policy);
    const bool prefill_a8        = q8_prefill_a8(weight, a8_policy, tokens);
    RegisteredDecision d{.policy = prefill_a8 ? a8_policy : policy};
    const bool swiglu = epilogue == Epilogue::SwiGlu;
    const Problem problem{weight.qtype, d.policy, swiglu ? weight.n / 2 : weight.n, weight.k,
                          epilogue};
    if (!registered) {
        d.claim =
            invariant_routes_active() ? RegisteredClaim::Invariant : RegisteredClaim::Unregistered;
        return d;
    }
    if (!swiglu && owned_decode_r8(weight, d.policy, tokens)) {
        d.claim = RegisteredClaim::OwnedDecodeR8;
    } else if (prefill_a8) {
        d.claim = RegisteredClaim::PrefillA8;
    } else if (owned_prefill_w4a8(weight, d.policy, tokens)) {
        d.claim = RegisteredClaim::OwnedPrefillW4a8;
    } else if (volta_generic_owns(weight, d.policy, tokens)) {
        d.claim = RegisteredClaim::VoltaTiled;
    } else if (!prefill_routes_active() && !invariant_routes_active() && supports(weight)) {
        d.claim = verify_claim(problem, weight, tokens);
    }
    if (d.claim == RegisteredClaim::Owned && table_claims(problem, tokens, prefill_routes_active()))
        d.claim = RegisteredClaim::RouteTable;
    return d;
}

void run_own(const Call& call, LinearPolicy policy, const OwnLaunch& own, cudaStream_t stream) {
    record_own_call(call, policy, own, stream);
    own(call, stream);
    passes_companion({call.weight->qtype, policy, call.rows, call.weight->k, call.epilogue},
                     stream);
}

void run_registered(const Call& call, LinearPolicy policy, WorkspaceArena* workspace,
                    const OwnLaunch& own, cudaStream_t stream) {
    const ScopedFollowed followed(WeightWalk::reads_ahead(stream));
    const auto d = registered_decision(*call.weight, policy, call.x->ne[1], call.epilogue,
                                       !invariant_routes_active());
    if (d.claim == RegisteredClaim::Owned) {
        run_own(call, policy, own, stream);
    } else {
        run(call, d.policy, workspace, stream);
    }
}

std::size_t registered_workspace_bytes(const Problem& asked, std::int32_t min_tokens,
                                       std::int32_t max_tokens) {
    Problem problem = asked;
    // The generic path has no A8 route of FP8 with a multiplier a row but the prompts' tile
    // (generic_fp8_row.cu), and a registered shape's prompts run on its own kernels.
    if (fp8_row_scaled(problem.qtype)) problem.policy = LinearPolicy::A16Only;
    const bool every = invariant_routes_active();
    const bool ring  = ring_verify_min_tokens(device_class(), problem.qtype).has_value();
    // The formats the rule leaves to the shape's own kernels: a duel holds the ring against them.
    const bool duel = route_policy() == RoutePolicy::Relative && ring_supports(problem.qtype);
    // The ring's 16-bit schedule apart, the A16 routes of these widths take none.
    if (!every && !ring && !duel && !allows_a8(problem.policy)) return 0;
    std::int32_t widest = kR8DecodeTokens;
    if (every || owned_bf16_emulated(problem.qtype)) widest = max_tokens;
    if (ring) widest = std::max(widest, kRingRoundTokens);
    if (duel) widest = std::max(widest, kRingContestedTokens);
    if (route_policy() == RoutePolicy::Relative) {
        // Where the ranking holds no race of the format, a start times the shape's kernel against
        // the evidence walk's route at every width of a round (duel_menu).
        const std::int32_t ranked = relative_fit_tokens(problem.qtype);
        widest                    = std::max(widest, ranked != 0 ? ranked : kRingMaxColumns);
    }
    return min_tokens > widest ? 0
                               : workspace_capacity_bytes(problem, nullptr, min_tokens,
                                                          std::min(max_tokens, widest));
}

} // namespace ninferno::ops::detail::generic
