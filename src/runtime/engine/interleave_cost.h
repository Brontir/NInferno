#pragma once

// The predicted device cost of a prefill unit and of a decode round, from their shapes alone, so
// that --concurrent-prefill shares the GPU between them (Scheduler::fair_decode_credit) the same
// way on every machine of a chip type for the same requests. Both sides are priced with the
// context cache's machine cost model (context_cost.h: per-call, per-token and per-attention-pair
// prefill costs, fitted per card class), which the decode side extends by declared ratios:
//
// - A decode round reads, once, the weights its tokens touch (memory-bound), where a prompt token
//   costs its share of the matrix FLOPs (compute-bound). With 4-bit weights and the FLOP-to-byte
//   ratios of the supported cards (about 100-200 from V100 to RTX 5090), reading the active
//   weights once costs about kWeightReadPromptTokens prompt tokens. A MoE round of L lanes touches
//   the experts its L tokens route to: an expected fraction 1 - (1 - k/E)^L of each layer's
//   routed experts under uniform routing, so L = 8 lanes of a 256-expert top-8 model read about
//   seven times the routed bytes one lane reads, while a prefill chunk reads every expert once.
// - Each lane's attention reads its whole context once per round, without the reuse a prefill
//   chunk's queries share: one context token costs kDecodeAttentionPairs prefill attention pairs.
// - Each lane's token adds one prompt token of compute.
// - A step pays the larger of the call's fixed cost and its weight read, never both: the prefill
//   fit's per-call cost (chunk_ns) is mostly the one read of the weights a call makes, so adding
//   the read on top of it counted the weights twice.
// - A round runs steps_per_round steps (round_pacing.h: 16 under a CPU quota, else 1, or
//   --decode-steps), each reading the weights again; a speculative round runs one verify step of
//   verify_tokens_per_lane tokens per lane (the drafter's largest window plus the bonus token),
//   which reads the weights once and computes and attends for every token. The engine prices a
//   round before it runs and does not know whether a speculative lane will draft: a lane that
//   stopped drafting (load_plain, context_plain) or a shallower window verifies fewer tokens, so
//   such a round is priced above its cost and decode gets somewhat less than its equal share beside
//   a prefill. A step's growth of the contexts within a round is not priced.
//
// The ratios are estimates to refit on lab cards; a wrong ratio only moves the split of GPU time
// between prefill and decode, never a request's output. Arithmetic is integer and saturating.

#include "runtime/contract/resources.h"
#include "runtime/engine/context_cache/context_cost.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>

namespace ninferno::runtime {

// Facts of the served model's shape, fixed at load.
struct DecodeRoundShape {
    std::uint64_t weight_bytes        = 0; // every weight tensor of the artifact
    std::uint64_t routed_expert_bytes = 0; // of them, the routed-expert objects (0: dense)
    std::uint32_t experts             = 0; // routed experts of a MoE layer
    std::uint32_t experts_per_token   = 0; // routed experts each token selects
    // The round's shape (Program::decode_pacing): steps an ordinary round runs, and tokens each
    // lane verifies in a speculative round (1: not speculative).
    std::uint32_t steps_per_round        = 1;
    std::uint32_t verify_tokens_per_lane = 1;
};

struct InterleavePricing {
    static constexpr std::uint64_t kWeightReadPromptTokens = 32;
    static constexpr std::uint64_t kDecodeAttentionPairs   = 16;
};

namespace interleave_detail {

inline constexpr std::uint64_t kSaturated = std::numeric_limits<std::uint64_t>::max();

[[nodiscard]] constexpr std::uint64_t add(std::uint64_t a, std::uint64_t b) noexcept {
    return a > kSaturated - b ? kSaturated : a + b;
}

[[nodiscard]] constexpr std::uint64_t mul(std::uint64_t a, std::uint64_t b) noexcept {
    return b != 0 && a > kSaturated / b ? kSaturated : a * b;
}

// value_q32 * n / 2^32 without a 128-bit type: with value = hi * 2^32 + lo and
// n = n_hi * 2^32 + n_lo, it is hi * n + lo * n_hi + lo * n_lo / 2^32.
[[nodiscard]] constexpr std::uint64_t q32_times(std::uint64_t value_q32, std::uint64_t n) noexcept {
    const std::uint64_t hi   = value_q32 >> 32U;
    const std::uint64_t lo   = value_q32 & 0xffff'ffffULL;
    const std::uint64_t n_hi = n >> 32U;
    const std::uint64_t n_lo = n & 0xffff'ffffULL;
    return add(add(mul(hi, n), mul(lo, n_hi)), (lo * n_lo) >> 32U);
}

} // namespace interleave_detail

// The expected fraction (Q32) of a layer's routed experts that `lanes` tokens touch, each choosing
// `per_token` of `experts`: 1 - (1 - per_token/experts)^lanes, in fixed point.
[[nodiscard]] constexpr std::uint64_t touched_expert_fraction_q32(std::uint32_t experts,
                                                                  std::uint32_t per_token,
                                                                  std::uint32_t lanes) noexcept {
    constexpr std::uint64_t one = 1ULL << 32U;
    if (experts == 0 || per_token == 0 || lanes == 0) { return 0; }
    if (per_token >= experts) { return one; }
    const std::uint64_t keep = (static_cast<std::uint64_t>(experts - per_token) << 32U) / experts;
    std::uint64_t untouched  = one;
    for (std::uint32_t lane = 0; lane < lanes; ++lane) { untouched = (untouched * keep) >> 32U; }
    return one - untouched;
}

// Every active request gets an equal share of the GPU: a prefill unit predicted to take
// `prefill_ns`, serving one of `prefilling` requests, owes the `decoding` ones
// prefill_ns * decoding / prefilling of decode, and each decode round pays its own predicted cost
// (decode_round_ns). One decode round per chunk (the plain alternation) gave a decoding request a
// few tokens a second beside a long prompt's 2048-token chunks.
[[nodiscard]] constexpr std::uint64_t fair_decode_credit(std::uint64_t prefill_ns,
                                                         std::uint32_t decoding,
                                                         std::uint32_t prefilling) noexcept {
    if (prefilling == 0 || decoding == 0) { return 0; }
    return interleave_detail::mul(prefill_ns / prefilling, decoding);
}

// Without --concurrent-prefill one prompt is read at a time beside the decoding requests, and none
// joins them until it ends, so how many rounds they run between two chunks puts no two together
// that were apart.
// That split is timed, not priced: the prices of a model no machine was fitted on (the class
// prefill, a dense 27B's) are several times those of a MoE.
//
// The share of the GPU, in percent, that they keep (--answer-share): a chunk that took `chunk_ns`
// owes them this much decode.
inline constexpr std::uint32_t kMaximumAnswerShare = 90;

[[nodiscard]] constexpr std::uint64_t answer_share_credit(std::uint64_t chunk_ns,
                                                          std::uint32_t percent) noexcept {
    const std::uint32_t share = std::min(percent, kMaximumAnswerShare);
    return interleave_detail::mul(chunk_ns / (100U - share), share);
}

// A prompt's head start: the time it takes beside them, one round a chunk of the full width, before
// they are owed their share. Four clients that send 10K-token prompts one after another (RTX 4090,
// Qwen4 35B) took 9 % longer with the share kept from the first chunk on, and answered no faster.
inline constexpr std::uint64_t kPromptHeadStartNs = 500'000'000;

// The longest a chunk keeps them waiting where a narrower one can help, and the narrowest one taken
// for it: a 55K-token prompt of that model reads 2 % slower in 2048-token chunks than in 4096-token
// ones, 6 % slower in 1024-token ones.
inline constexpr std::uint64_t kBesideChunkNs     = 150'000'000;
inline constexpr std::uint32_t kBesideChunkTokens = 1024;

// The widest chunk for a prompt read beside them: `chunk` halved until it takes kBesideChunkNs at
// most at the `token_ns` a prompt token took last (0: none was timed yet).
[[nodiscard]] constexpr std::uint32_t beside_chunk_tokens(std::uint32_t chunk,
                                                          std::uint64_t token_ns) noexcept {
    while (chunk / 2 >= kBesideChunkTokens &&
           interleave_detail::mul(token_ns, chunk) > kBesideChunkNs) {
        chunk = chunk / 2 / 128 * 128; // --prefill-chunk is a multiple of 128
    }
    return chunk;
}

// Whether a waiting prompt of `tokens` is read before the next round. Requests whose prompts are
// read one after another share every round from their first one on; with a round after each prompt,
// eight clients that ask for one word each were answered no faster than one (RTX 4070 Ti, Qwen3.5
// 9B). The others wait meanwhile, no longer than one chunk may keep them, at one round (`waited_ns`
// passed in prompts since the last one) and over a whole answer (`held_ns`, the most that any of
// them has waited for prompts read this way): without the second limit a chat beside seven such
// clients fell from 119 tokens/s to 15. The next prompt is expected to take what the last unit did,
// or more by its tokens.
[[nodiscard]] constexpr bool prompt_joins_next_round(std::uint64_t waited_ns, std::uint64_t held_ns,
                                                     std::uint64_t tokens,
                                                     std::uint64_t last_unit_tokens,
                                                     std::uint64_t last_unit_ns) noexcept {
    if (last_unit_tokens == 0) { return false; }
    const std::uint64_t expected =
        interleave_detail::mul(last_unit_ns, std::max(tokens, last_unit_tokens)) / last_unit_tokens;
    return interleave_detail::add(std::max(waited_ns, held_ns), expected) <= kBesideChunkNs;
}

// The tokens of several requests' prompts that one call reads (Program::joint_prefill_tokens). A
// call costs a read of every weight and then a time a token: past a thousand tokens the first part
// is small, and the first of the requests would only wait for the others.
inline constexpr std::uint32_t kJointPromptTokens = 1024;
// A request waits for the prompt being read instead, if that has as many tokens more in common with
// its own than it could go on from now: what that prompt leaves behind saves it their reading. So
// it is with another question of a conversation whose last one is being read, which holds the
// conversation's state.
inline constexpr std::uint32_t kJointPromptShared = 256;
// How long admitted prompts wait for the state of one more to be copied in.
inline constexpr std::uint64_t kJointPromptWaitNs = 5'000'000;

// Whether prompts whose states are kept on the host wait to be read together. Each fetches one and
// leaves one. A call of one prompt hides the next one's copies behind its own work, and prompts
// that wait for one another's do not. `copy_ns`: one such copy. `call_ns`: what a short prompt's
// own call last took (0: none was timed), nearly all of it the read of the weights that sharing
// saves. Apart was 8 % faster where a call is 1.2 to 1.6 times the two copies, 4 % where it is 2.3
// to 3.3 times them, and together 42 to 68 % where it is 6.5 times (decisions 498 and 505): a call
// has to be worth the two four times.
[[nodiscard]] inline bool joint_prompts_pay(std::uint64_t copy_ns, std::uint64_t call_ns) noexcept {
    return interleave_detail::mul(copy_ns, 4) <= call_ns;
}

// And how many requests a server has to have for that. One alone has nobody to share with, and of
// two the one that came first waits longer than the shared call saves.
inline constexpr std::size_t kJointPromptRequests = 3;

// The widest call that tells it, in tokens.
inline constexpr std::uint32_t kShortPromptTokens = 256;

// Predicted device nanoseconds of a prefill unit of this work.
[[nodiscard]] inline std::uint64_t prefill_unit_ns(const ContextMachineCostModel& model,
                                                   const PrefillWork& work) noexcept {
    return model.prefill_ns(work);
}

// Predicted device nanoseconds of a decode round whose lanes hold these contexts (prompt plus
// generated tokens).
[[nodiscard]] constexpr std::uint64_t
decode_round_ns(const ContextPrefillCost& prefill, const DecodeRoundShape& shape,
                std::span<const std::uint64_t> lane_contexts) noexcept {
    using namespace interleave_detail;
    if (lane_contexts.empty()) { return 0; }
    const std::uint64_t per_lane = std::max(shape.verify_tokens_per_lane, 1U);
    // Tokens one step computes; the expert fraction saturates long before 2^32 tokens.
    const auto lanes = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(mul(lane_contexts.size(), per_lane), 0xffff'ffffULL));
    const std::uint64_t routed = std::min(shape.routed_expert_bytes, shape.weight_bytes);
    const std::uint64_t dense  = shape.weight_bytes - routed;
    const bool moe             = routed != 0 && shape.experts != 0 && shape.experts_per_token != 0;
    // Bytes one token reads (the active weights) and bytes the round's tokens read.
    const std::uint64_t active =
        moe ? add(dense,
                  q32_times(touched_expert_fraction_q32(shape.experts, shape.experts_per_token, 1),
                            routed))
            : shape.weight_bytes;
    const std::uint64_t touched =
        moe ? add(dense, q32_times(touched_expert_fraction_q32(shape.experts,
                                                               shape.experts_per_token, lanes),
                                   routed))
            : shape.weight_bytes;
    const std::uint64_t one_read_ns =
        q32_times(prefill.token_ns_q32, InterleavePricing::kWeightReadPromptTokens);
    // touched / active in Q16 (touched >= active).
    const std::uint64_t ratio_q16 =
        active == 0 ? (1ULL << 16U) : mul(touched, 1ULL << 16U) / active;
    std::uint64_t step  = std::max(prefill.chunk_ns, mul(one_read_ns, ratio_q16) >> 16U);
    step                = add(step, q32_times(prefill.token_ns_q32, lanes));
    std::uint64_t pairs = 0;
    for (const std::uint64_t context : lane_contexts) {
        pairs = add(pairs, mul(mul(context, InterleavePricing::kDecodeAttentionPairs), per_lane));
    }
    step = add(step, q32_times(prefill.attention_pair_ns_q32, pairs));
    return mul(step, std::max(shape.steps_per_round, 1U));
}

} // namespace ninferno::runtime
