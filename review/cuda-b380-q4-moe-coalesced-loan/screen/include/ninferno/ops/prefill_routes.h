#pragma once

#include "ninferno/option_enums.h"

#include <cstdint>

namespace ninferno::ops {

/**
 * Prefill route profile.
 *
 * A prefill chunk's size is decided by where a request was cut (the chunk size, a cache frontier,
 * a restore base), not by the model, so a token's prefill result should not depend on the size of
 * the call that carries it. Inside a ScopedPrefillRoutes the ops whose route tables change with T
 * take only routes that give a column the same bytes in every call (route_is_token_invariant), and
 * one of fewer than 17 tokens asks for its routes as one of 17 (prefill_route_tokens). A BF16
 * weight of few rows splits K among the warps of a CTA there, by K alone (few_rows_route). The
 * GGUF block formats and Q8_0 are the exception under fast activations, where their kernels are
 * the fastest by the call's width:
 *   - On RTX 30, 40 and 50 the int8 ring tile (Family::RingMma) runs a call that one pass of it
 *     holds, 64 tokens, and cuts K by the call's columns. The wide tile (Family::WideMma) runs a
 *     longer one: FP16 products whose sums are cut by K alone, so there a token's bytes are the
 *     same in a call of any width.
 *   - The formats the wide tile does not read, and all of them on RTX 20, run ggml's int8 matrix
 *     kernel (Family::GgmlMmq) in slices of kMmqPrefillSlice tokens. When a slice's tiles leave
 *     the last wave under 90 % full it splits K across SMs by the slice's tile count (stream-k).
 *   - On Volta a call of up to 128 tokens runs the kernel of a round of that width, which reads the
 *     weight as it lies. A longer one decodes it to FP16 first, whatever its own width.
 * A few keep the kernels of the call's own width, the faster ones, and there a token's last bits
 * follow the width: Qwen's attention where prefill_attention_ignores_width below is false; up to 16
 * tokens the router of the fused NVFP4 MoE; and those 16-bit kernels of registered shapes that
 * choose their split of K by the width.
 * So a prefill resumed at another point of a prompt can give a token other bytes (#492). Byte
 * invariance at any cut is what the exact profile gives.
 * Outside it (decode, speculative verify, drafters, other models) they keep their speed-tuned
 * tables: a verify pass is compared against its own draft and needs no invariance. So do the one
 * column of a prompt's head and the drafts it starts.
 *
 * The profile is a host-side, per-thread choice read when an op resolves its route, so it applies
 * to eager launches and to captures alike. Workspace capacity queries cover both profiles.
 */
[[nodiscard]] bool prefill_routes_active() noexcept;

/**
 * The width a call of `tokens` tokens takes its routes at: its own, but inside the prefill profile
 * (and outside the invariant one, which has one way for every width) at least 17. What is left of a
 * prompt for a last call can be of any width, and a narrow one computes its tokens as one of 17
 * would have that held them too. The kernels run at the call's own width, and so do the queries of
 * their workspace: the route by this width, the planes by the call's.
 */
[[nodiscard]] std::int32_t prefill_route_tokens(std::int32_t tokens) noexcept;

class ScopedPrefillRoutes {
public:
    // `active` false selects the speed profile for the scope, so a verify pass nested in a
    // prefill (none today) could not inherit the prefill routes.
    explicit ScopedPrefillRoutes(bool active = true) noexcept;
    ~ScopedPrefillRoutes();

    ScopedPrefillRoutes(const ScopedPrefillRoutes&)            = delete;
    ScopedPrefillRoutes& operator=(const ScopedPrefillRoutes&) = delete;

private:
    bool previous_;
};

/**
 * Whether causal_softmax_attention in the prefill profile gives a token the same bytes in a one-row
 * call of any width (one token on) over a KV row of any capacity, by the KV storage and the
 * architecture the tree is built for (NINFERNO_BUILD_ARCH). every storage does from sm_80 on:
 * the prompt kernel folds blocks of keys cut by their position (causal_cache/prompt/schedule.h),
 * which a wide call runs in turn and a narrow one side by side. INT8 has one exception: a tile of
 * 64 keys with a value past 1016 divides its scales before it sums in FP16, so where such a key is
 * the next one behind a call's last token, up to 63 tokens before it can differ in the last place
 * from a call that holds it too. The others, and these below sm_80, split the keys of a narrow call
 * by its width. In the invariant profile below every storage does.
 */
[[nodiscard]] constexpr bool prefill_attention_ignores_width(KvCacheStorage storage,
                                                             int build_arch) noexcept {
    return build_arch >= 80 &&
           (storage == KvCacheStorage::BFloat16 || storage == KvCacheStorage::Int8Group64 ||
            storage == KvCacheStorage::Fp8E4M3Row256 || storage == KvCacheStorage::Nvfp4Group16 ||
            storage == KvCacheStorage::Fp8KeyNvfp4Value);
}

/**
 * A scope in which a prefill pass resolves the speed profile's routes: ScopedPrefillRoutes(true)
 * inside it selects nothing. A scoring pass that runs its targets a decode step's or a
 * speculative round's tokens per call (ScoreDetailRequest::step_tokens) scores the routes a
 * decode or verify call of that width takes, the release's ranking among them.
 */
class ScopedSpeedRoutesOnly {
public:
    explicit ScopedSpeedRoutesOnly(bool active = true) noexcept;
    ~ScopedSpeedRoutesOnly();

    ScopedSpeedRoutesOnly(const ScopedSpeedRoutesOnly&)            = delete;
    ScopedSpeedRoutesOnly& operator=(const ScopedSpeedRoutesOnly&) = delete;

private:
    bool previous_;
};

/**
 * Invariant route profile (ActivationMode::Exact, ninferno/types.h).
 *
 * Inside a ScopedInvariantRoutes a token's bytes do not depend on the call that carries it at any
 * width: not on how many batch rows share a decode step, nor on where a prompt was cut (a prefix
 * cache frontier may leave a prefill call of a single token). The ops that read it add a token up
 * in one way at every T, with 16-bit activations:
 *   - the generic projections (ops/generic): the ring tile's 16-bit schedule where it reads the
 *     weight (Family::RingMma: the GGUF block formats, from sm_80 on), a pass of 32 tokens at a
 *     time. The activation is integers of one scale per 256 values of K, and the products add up
 *     in integers, which no order of additions changes. Every other weight takes the register MMA
 *     with the problem's K split and BF16 activations. Never a table entry, a tiled, W4A4 or W4A8
 *     route, and never a registered shape's own kernels;
 *   - the generic MoE (ops::moe): the register MMA's schedules, one K split per problem, for the
 *     router and both grouped GEMMs;
 *   - gemma4_attention: every call takes the prefill kernel, whose row blocks and key tiles sit
 *     on the absolute-position grid: a prompt cut anywhere, a verify call and the decode steps of
 *     its columns give a token the same bytes, whatever the batch's envelope;
 *   - causal_softmax_attention (every KV storage): one grouped kernel instance at every width, a
 *     call wider than 64 columns in chunks of 64, each token's key splits aligned to its own
 *     position (at most 64 over the keys it sees, a power of two of at least 512 keys each,
 *     CausalKvPartition::aligned_to_positions) and merged in split order: a decode step, a verify
 *     pass, a batch neighbour, a prompt cut or the KV capacity a session sized from free memory
 *     leaves a token's bytes unchanged;
 *   - inkling2_attention: sixteen splits of the keys a token sees at every width;
 *   - gated_delta_net: every call takes the token-serial recurrent kernel (the one decode and
 *     verify run) instead of the 16-token chunked scan, so a prompt cut or a cache restore at any
 *     position, a KV-lease re-prefill and the decode steps give a token and the state the same
 *     bytes.
 * It changes routes only; a family whose ops do not read it gives no such guarantee. One that runs
 * inside the profile and does not read it: the DFlash drafter's attention over its own context
 * (context_softmax_attention, dense/context/launch.cu) takes its split count and key block from
 * the session's capacity (envelope.max_context), so a session sized from free memory can draft
 * other tokens and accept a different number of them; under greedy decoding the target's verify
 * still decides every emitted token, so the emitted bytes do not change.
 */
[[nodiscard]] bool invariant_routes_active() noexcept;

class ScopedInvariantRoutes {
public:
    explicit ScopedInvariantRoutes(bool active = true) noexcept;
    ~ScopedInvariantRoutes();

    ScopedInvariantRoutes(const ScopedInvariantRoutes&)            = delete;
    ScopedInvariantRoutes& operator=(const ScopedInvariantRoutes&) = delete;

private:
    bool previous_;
};

/**
 * Lanes of the current round.
 *
 * A verify or MTP pass of T columns may carry one sequence (a C1 copy round: 16 columns of one
 * request) or several (a C4 verify: 4 requests of 4 columns); the width alone does not tell them
 * apart, while the routes that pay at one lose at the other (the ggml matrix kernel at verify
 * widths gains with several sequences and loses with one). Inside a
 * ScopedRoundLanes the ops read the number of sequences in the call; 0 (outside any scope: prefill,
 * tests, capacity queries) leaves them to decide by width alone. Read when an op resolves its
 * route, so it applies to eager launches and to graph captures, whose profiles already differ by
 * batch size.
 *
 * round_tokens(): the tokens of each of them, one in a plain round and those the target verifies
 * where the model speculates. No op chooses by it. It tells apart the rounds a start records, since
 * a drafter's block can be wider than the verify. 0 where the scope names none.
 */
[[nodiscard]] int round_lanes() noexcept;
[[nodiscard]] int round_tokens() noexcept;

class ScopedRoundLanes {
public:
    explicit ScopedRoundLanes(int lanes, int tokens = round_tokens()) noexcept;
    ~ScopedRoundLanes();

    ScopedRoundLanes(const ScopedRoundLanes&)            = delete;
    ScopedRoundLanes& operator=(const ScopedRoundLanes&) = delete;

private:
    int previous_lanes_, previous_tokens_;
};

} // namespace ninferno::ops
