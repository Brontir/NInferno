#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h> // cudaStream_t

namespace ninferno::ops {

// Counter-based RNG subkey. Distinct purposes keep draws at the same logical position separate.
enum SamplePurpose : std::int32_t {
    kSamplePurposePrefill               = 0,
    kSamplePurposeDecode                = 1,
    kSamplePurposeSpeculativeAccept     = 2, // these four: speculative_accept_sparse_drafts
    kSamplePurposeSpeculativeCorrection = 3,
    kSamplePurposeSpeculativeBonus      = 4,
    kSamplePurposeDFlash2Proposal       = 5,
};

// Device-resident sampling parameters. token_counts is an optional device I32
// [token_domain] committed generated-token occurrence-count array used by both penalties.
//
// token_mask is an optional allowed-token bitmask (constrained decoding). When it is non-null,
// token v may be selected at sampled column c only if bit (v & 31) of
// token_mask[c * token_mask_words + (v >> 5)] is set; column c is 0 for sample() and the verify
// column for speculative acceptance. A disallowed token is treated as a -inf adjusted logit before
// penalties, top-k, min-p and top-p, so the support is renormalized over allowed tokens only.
// Every column a kernel reads must admit at least one token.
//
// The mask may be written by the host after the launch: a block reads it only after one of its
// threads observes (int32)(*token_mask_release - token_mask_epoch) >= 0 with a system-scope
// acquire, and mask words are read with uncached loads, so both pointers may address device
// memory written by a concurrent copy or device-mapped pinned host memory. Mapped memory is
// correct but slow: every sampler block polls and reads over PCIe (hundreds of microseconds per
// call on the multi-block route), so the Engine keeps both in device memory. Rows must start
// 16-byte aligned (token_mask_words is a multiple of 4). If the release is not observed within
// the Op's wait bound (renewed while *token_mask_progress advances, up to an overall bound), the
// block stores 1 to *token_mask_fault (when non-null) and proceeds; the result of such a call is
// unconstrained and the caller must discard it. A null token_mask keeps the unconstrained route
// unchanged.
// The token_counts bit that marks a prompt token for repetition_penalty; the count of a token in
// the output is the rest of the word.
inline constexpr std::int32_t kPromptTokenSeen = 1 << 30;

struct SamplingConfig {
    float temperature          = 0.0f; // <= 0 => greedy argmax (bit-identical to argmax())
    std::int32_t top_k         = 20;   // runtime contract is [1, kMaximumTopK]; Op caps otherwise
    float top_p                = 1.0f; // >= 1 => disabled
    float min_p                = 0.0f; // <= 0 => disabled
    float presence_penalty     = 0.0f;
    float frequency_penalty    = 0.0f;
    // 1 => off. A token in the prompt or the output: logit / penalty when positive, * penalty
    // when negative, before the presence/frequency penalties (vLLM's order). The prompt's tokens
    // carry kPromptTokenSeen in token_counts, which the output counts do not include.
    float repetition_penalty   = 1.0f;
    unsigned long long seed    = 0;
    std::int32_t* token_counts = nullptr; // device [token_domain] i32, or null
    // device [token_domain] f32 added to the raw logit first (logit_bias), or null.
    const float* logit_bias = nullptr;
    // token_logprobs(): -1 => off, else the number of most likely tokens it reports, in
    // [0, kMaximumTopLogprobs]. sample() ignores it.
    std::int32_t logprobs = -1;
    const std::uint32_t* token_mask         = nullptr; // [columns, token_mask_words], or null
    const std::uint32_t* token_mask_release = nullptr; // release counter, required with a mask
    std::uint32_t* token_mask_fault         = nullptr; // optional wait-bound fault flag
    // Optional counter the host advances while it is still computing masks (device-mapped host
    // memory, read only once a wait is already long). Each advance renews the wait bound.
    const std::uint32_t* token_mask_progress = nullptr;
    std::uint32_t token_mask_epoch           = 0;
    std::int32_t token_mask_words            = 0; // >= ceil(token_domain / 32) with a mask
};

// How long one block waits for the host to release its token mask without the host showing
// progress, and the bound on the whole wait however the host progresses.
inline constexpr unsigned long long kTokenMaskReleaseWaitNs    = 1'500'000'000ULL;
inline constexpr unsigned long long kTokenMaskReleaseMaxWaitNs = 30'000'000'000ULL;

// Caller-owned transient capacity for every parallel sampling-lane count in the inclusive
// interval. For sample(), one lane is one batch row (a call of more than sixty-four runs in slices
// of sixty-four, so the interval's capacity is at most one slice's); speculative acceptance uses
// the same workspace substrate for its verification columns. token_domain is the fixed route
// profile. Invalid profiles or intervals throw; a legal single-block route returns zero.
[[nodiscard]] std::size_t sampling_workspace_capacity_bytes(std::int32_t token_domain,
                                                            std::int32_t min_lanes,
                                                            std::int32_t max_lanes);

/**
 * Produces one token id per independent request row. `logits` is contiguous BF16
 * [physical_rows,B], `out` and `logical_positions` are contiguous I32 [B], and only vocabulary
 * rows v in [0,token_domain) participate. `configs` is a device-resident contiguous
 * SamplingConfig[B] array. Greedy and stochastic rows may coexist in one invocation.
 *
 * For row b with configs[b].temperature<=0:
 *
 * With either greedy or positive-temperature sampling, let
 * c_v=configs[b].token_counts[v] (or zero when the pointer is null):
 *
 *   adjusted_v = float(logits[v,b])
 *                - configs[b].presence_penalty * (c_v > 0)
 *                - configs[b].frequency_penalty * c_v.
 *
 * A greedy row selects min argmax_v adjusted_v and skips filters and RNG. Candidates for a
 * positive-temperature row are sorted by adjusted_v descending with lower token id breaking
 * ties. Per-row top_k in [1, kMaximumTopK - 1] keeps that many candidates; top_k <= 0 or
 * top_k >= kMaximumTopK keeps min(kMaximumTopK, token_domain) (20 on the single-block fallback,
 * which only a vocabulary within one sampler tile takes).
 * Candidate weights are exp(adjusted_v/temperature-max). min_p removes the suffix below
 * min_p*max_weight; top_p keeps the shortest remaining prefix whose cumulative weight reaches
 * top_p times the pre-truncation candidate weight. At least the best candidate remains and the
 * support is renormalized to probabilities p_v. The row's token is
 *
 *   argmin_v E_v / p_v = argmax_v (log p_v - log E_v),
 *
 * E_v the noise of token v there: a draw of the unit exponential distribution (-log E_v is a Gumbel
 * draw) keyed by (configs[b].seed,logical_positions[b],purpose,v). Token v wins with the
 * probability p_v. The noise is a pure function of its key, without mutable RNG state or dependence
 * on the compact row index, so whoever knows the seed and the place knows it before the logits:
 * speculative rounds draw the tokens single steps would, and a drafter can weigh its choices with
 * the noise of the draw to come (draft_choices, candidate_selector_path). In every mode the
 * selected token atomically increments configs[b].token_counts when it is non-null. Non-null
 * token-count arrays belonging to distinct active requests must not alias. `out` must not overlap
 * logits, configs, logical_positions, or any token-count array. The Op writes all of out, uses
 * caller-owned transient storage reported by sampling_workspace_capacity_bytes(), and has no other
 * persistent-state side effect.
 */
void sample(const Tensor& logits, Tensor& out, std::int32_t token_domain,
            const SamplingConfig* configs, const Tensor& logical_positions, std::int32_t purpose,
            WorkspaceArena& workspace, cudaStream_t stream);

// The most alternatives token_logprobs() reports per row (OpenAI's top_logprobs bound).
inline constexpr std::int32_t kMaximumTopLogprobs = 20;
// token_logprobs() orders tokens by a key of the BF16 logit and the token id, which holds ids
// below 2^20.
inline constexpr std::int32_t kMaximumLogprobTokenDomain = 1 << 20;

// One row's log probabilities from the raw logits: log_softmax over the token domain, before
// logit_bias, the penalties, temperature, the filters and the token mask (vLLM's raw logprobs).
struct TokenLogprobs {
    float sampled      = 0.0f; // the sampled token's
    std::int32_t count = 0;    // entries in ids/values
    std::int32_t ids[kMaximumTopLogprobs]{};
    float values[kMaximumTopLogprobs]{};
};

// Joint prefill only. configs[b] on the host points to that row's device
// config. Consecutive slots in the same table can run together. As in sample(),
// rows are independent, including their writable token counts. The arena only
// needs capacity for one row, larger runs use the available slack.
void sample_prefill_rows(const Tensor& logits, Tensor& drawn, std::int32_t token_domain,
                         const SamplingConfig* const* configs, const Tensor& positions,
                         TokenLogprobs* records, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * For each row b of `logits` (contiguous BF16 [physical_rows,B]) with configs[b].logprobs >= 0,
 * writes out[b]: the log probability of sampled[b] (contiguous I32 [B]) and of the
 * min(configs[b].logprobs, token_domain) most likely tokens in [0,token_domain), by logit
 * descending with the lower id first among equal logits. A NaN logit ranks and reports as -inf.
 * Rows with logprobs < 0 are left untouched. `out` is device memory of B entries; token_domain
 * is at most kMaximumLogprobTokenDomain.
 */
void token_logprobs(const Tensor& logits, const Tensor& sampled, std::int32_t token_domain,
                    const SamplingConfig* configs, TokenLogprobs* out, cudaStream_t stream);

// The same for columns of one request, each with its own token: `alternatives` (0 or more) is the
// request's SamplingConfig::logprobs.
void token_logprobs(const Tensor& logits, const Tensor& sampled, std::int32_t token_domain,
                    std::int32_t alternatives, TokenLogprobs* out, cudaStream_t stream);

// Flat [width * count] output, one row per request. Positions before
// produced - 1 use their own column. The terminal token uses last_column,
// which can be a side draft. Negative alternatives skip a request.
struct TokenLogprobWindow {
    static constexpr int kCapacity = 8;

    struct Request {
        std::int32_t produced;
        std::int32_t last_column;
        std::int32_t alternatives;
    };

    Request requests[kCapacity];
    std::int32_t count;
};

void token_logprobs(const Tensor& logits, const Tensor& sampled, std::int32_t token_domain,
                    const TokenLogprobWindow& window, TokenLogprobs* out, cudaStream_t stream);

// Adds every id in the contiguous non-empty I32 token_ids vector to the contiguous I32
// [token_domain] committed count array. IDs must be in [0,token_domain).
void increment_token_counts(const Tensor& token_ids, Tensor& token_counts, cudaStream_t stream);

// A joint append uploads all forced ids together. Only selected rows
// have token counts to update. Row and lane are separate orderings.
struct TokenCountRows {
    static constexpr int kCapacity = 8;

    struct Entry {
        std::int32_t row, lane;
    };

    Entry entries[kCapacity]{};
    int count = 0;
};

// token_ids is I32 [stride,rows], token_counts is I32 [domain,lanes].
// Each listed pair adds its row's ids to that lane. All ids must be
// in [0,domain) and the entries must name distinct rows and lanes.
void increment_token_counts(const Tensor& token_ids, Tensor& token_counts,
                            const TokenCountRows& active, cudaStream_t stream);

} // namespace ninferno::ops
