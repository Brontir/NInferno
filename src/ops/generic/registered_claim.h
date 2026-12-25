#pragma once

// Who runs a call of a weight whose shape has kernels of its own: the tables of ops::linear, the
// plans of linear_add and linear_swiglu, the fused input projections. Every one of those ops asks
// registered_decision, so what hands such a call to the generic path, a rule or a duel of this
// board (route_duel.h), is written once.

#include "ops/generic/generic_gemm.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>

namespace ninferno::ops::detail::generic {

// The first reason that hands the call to the generic path.
enum class RegisteredClaim {
    Owned,            // none: the shape's own kernels run it
    Unregistered,     // the op has no kernel of its own for this [N,K]
    Invariant,        // nor one the invariant route profile (--activations exact) may run
    OwnedDecodeR8,    // the R8 decode kernel takes the shape (owned_decode_r8)
    PrefillA8,        // an int8 prefill (q8_prefill_a8)
    OwnedPrefillW4a8, // an NVFP4 prefill under A8 but not A4 (owned_prefill_w4a8)
    VoltaTiled,       // the tiled tensor-core route without mma.sync (volta_generic_owns)
    Bf16Emulated,     // a decode or verify call without a BF16 MMA (owned_bf16_emulated)
    RingVerify,       // the ring tile takes the width whole (ring_verify_route)
    RingBand,         // it leaves the width to the ranking (ranked_over_own)
    Duel,             // a route this board's own timing put before the shape's kernel: a duel's
                      // winner, or the tile its rounds gave the call (dueled_over_own)
    RouteTable,       // a route-table entry claims these widths (table_claims)
};
[[nodiscard]] const char* registered_claim_name(RegisteredClaim claim);

// `policy` is the policy the call runs under: an int8 prefill promotes it (prefill_a8_policy).
struct RegisteredDecision {
    RegisteredClaim claim = RegisteredClaim::Owned;
    LinearPolicy policy   = LinearPolicy::A16Only;
};

// `registered`: whether the op has a kernel of its own for the call: for the weight's shape and,
// under the invariant route profile, with a column's bytes the same at every width.
[[nodiscard]] RegisteredDecision registered_decision(const Weight& weight, LinearPolicy policy,
                                                     std::int32_t tokens, Epilogue epilogue,
                                                     bool registered);

// Whether the shape's own kernels of this format compute their BF16 products on f16 tensor cores
// here (Turing). A Q8_G32 tile then fills a SM's register file alone, so a grid of few tiles runs
// in several waves, and converts its operands beside every product: 2048 x 4096 on an RTX 2080 Ti
// (ncu) takes 1.9 waves at 4 tokens and 3.8 at 24, and 3.4 and 4 times the register MMA's
// instructions, with video memory busy a quarter of the time. Of eleven shapes there, K 1024 to
// 8192, the median took 2 to 4 times the best generic route's time at 2 to 24 tokens and 5 at 32.
// At one token those on the vector kernel are level with it and the others take 2 to 3 times.
[[nodiscard]] bool owned_bf16_emulated(QType qtype);

// Launches a registered shape's own kernel on a call, which takes no workspace.
using OwnLaunch = std::function<void(const Call& call, cudaStream_t stream)>;

// Runs a call registered_decision leaves to the shape's own kernel, which a start's duels then
// time against the generic path's routes (route_duel_run.h).
void run_own(const Call& call, LinearPolicy policy, const OwnLaunch& own, cudaStream_t stream);
// Runs a call of a shape whose kernel `own` the invariant profile may not run where
// registered_decision says, on the generic path or on `own`.
void run_registered(const Call& call, LinearPolicy policy, WorkspaceArena* workspace,
                    const OwnLaunch& own, cudaStream_t stream);

// The workspace of the decode and verify calls of [min_tokens, max_tokens] tokens the generic path
// may take from a registered shape's kernels, on any route.
[[nodiscard]] std::size_t registered_workspace_bytes(const Problem& problem,
                                                     std::int32_t min_tokens,
                                                     std::int32_t max_tokens);

} // namespace ninferno::ops::detail::generic
