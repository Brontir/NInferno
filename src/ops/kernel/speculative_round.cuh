#pragma once

// Implements: include/ninferno/ops/speculative_round.h
// Match: contiguous request-major state and BF16 verification logits.
// Algorithm assumptions: small vocabularies use one cooperative block; the
// registered full-vocabulary stochastic route uses the sampling partial/group
// pipeline and caller-owned workspace. Sparse acceptance and emission use one warp per request.

#include "ops/common/speculative_hidden.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/sampling_device.cuh"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops {

inline constexpr int kSparseSpeculativeCandidates = 16;

__global__ void speculative_prepare_verify_inputs_kernel(const std::int32_t* anchors,
                                                         const std::int32_t* drafts,
                                                         const std::int32_t* base_positions,
                                                         const std::int32_t* current_extents,
                                                         std::int32_t* verify_ids,
                                                         std::int32_t* positions, std::int32_t k) {
    const int row = static_cast<int>(blockIdx.y);
    const int T   = k + 1;
    int extent    = current_extents[row];
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    for (int j = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; j < T;
         j += blockDim.x * gridDim.x) {
        const int off = row * T + j;
        verify_ids[off] =
            j == 0 ? anchors[row] : (j <= extent ? drafts[row * k + j - 1] : anchors[row]);
        if (positions != nullptr) {
            positions[off] = base_positions[row] + (j <= extent ? j : extent);
        }
    }
}

// A single CTA covers the row. Every live j is already <= k, so only
// the lower extent clamp is needed for the position value.
__global__ void speculative_prepare_verify_positions_kernel(
    const std::int32_t* anchors, const std::int32_t* drafts, const std::int32_t* base_positions,
    const std::int32_t* current_extents, std::int32_t* verify_ids, std::int32_t* positions,
    std::int32_t k) {
    const int row = static_cast<int>(blockIdx.y);
    const int T   = k + 1;
    const int j   = static_cast<int>(threadIdx.x);
    if (j >= T) return;
    const int anchor = anchors[row];
    const int base   = base_positions[row];
    const int extent = current_extents[row];
    const int off    = row * T + j;
    verify_ids[off]  = j > 0 && j <= extent ? drafts[row * k + j - 1] : anchor;
    positions[off]   = base + min(j, max(0, extent));
}

// One block a row. Host tokens are read with cache-volatile loads: the host rewrites them between
// calls.
__global__ void
speculative_take_dictated_drafts_kernel(std::int32_t* drafts, const std::int32_t* dictates,
                                        const std::uint32_t* epoch, const std::int32_t* host_drafts,
                                        const std::uint32_t* host_release,
                                        const SamplingConfig* configs, std::int32_t k) {
    const int row = static_cast<int>(blockIdx.x);
    if (dictates[row] == 0) { return; }
    SamplingConfig wait     = configs[row];
    wait.token_mask_release = host_release;
    wait.token_mask_epoch   = *epoch;
    sampling_acquire_token_mask(wait);
    const std::uint32_t released = sampling_load_acquire_system(host_release);
    if (static_cast<std::int32_t>(released - wait.token_mask_epoch) < 0) { return; }
    for (int j = static_cast<int>(threadIdx.x); j < k; j += static_cast<int>(blockDim.x)) {
        drafts[row * k + j] = __ldcv(host_drafts + row * k + j);
    }
}

template <typename T>
__device__ inline T* speculative_workspace_offset(T* ptr, std::size_t byte_offset) {
    return ptr == nullptr
               ? nullptr
               : reinterpret_cast<T*>(reinterpret_cast<unsigned char*>(ptr) + byte_offset);
}

__device__ inline SamplingWorkspace
speculative_workspace_row(SamplingWorkspace workspace, std::size_t row_stride, std::int32_t row) {
    const std::size_t offset = static_cast<std::size_t>(row) * row_stride;
    workspace.partial_keys   = speculative_workspace_offset(workspace.partial_keys, offset);
    workspace.dist_idx       = speculative_workspace_offset(workspace.dist_idx, offset);
    workspace.dist_prob      = speculative_workspace_offset(workspace.dist_prob, offset);
    workspace.dist_support   = speculative_workspace_offset(workspace.dist_support, offset);
    workspace.group_done     = speculative_workspace_offset(workspace.group_done, offset);
    workspace.speculative_finalize_count =
        speculative_workspace_offset(workspace.speculative_finalize_count, offset);
    return workspace;
}

// The columns of a verify beside its rows' chains (SpeculativeSideDrafts); null pointers: none.
struct SpeculativeSides {
    const std::int32_t* valid_columns = nullptr;
    const std::int32_t* places        = nullptr;
    std::int32_t* last_columns        = nullptr;
    std::int32_t* moved_from          = nullptr;
    std::int32_t* moved_to            = nullptr;

    // One past the row's last column that holds a token of its own: the chain's last one, or its
    // last side draft's.
    __device__ __forceinline__ int end(int row, int cols, int extent) const {
        return valid_columns == nullptr ? extent + 1
                                        : min(max(valid_columns[row], extent + 1), cols);
    }

    // The chain's column that a side column follows (column 0's place is the anchor's).
    __device__ __forceinline__ int parent(int row, int cols, int column) const {
        return places[row * cols + column] - places[row * cols] - 1;
    }

    // The side column that holds `token` right after the chain's column `a`, or -1. Only a chain
    // that broke there (a < extent) has one: a side draft is never the token after its end.
    __device__ __forceinline__ int column_of(const std::int32_t* row_drafts, int row, int cols,
                                             int extent, int a, int token) const {
        if (a >= extent) { return -1; }
        for (int c = extent + 1; c < end(row, cols, extent); ++c) {
            if (row_drafts[c - 1] == token && parent(row, cols, c) == a) { return c; }
        }
        return -1;
    }
};

// The row's result: the first `accepted_count` drafts and the token after them; with `side` >= 0,
// the side column that holds that token, also `next_token`, the one its logits gave.
template <bool UpdateTokenCounts>
__device__ __forceinline__ void speculative_store_accept_result(
    const std::int32_t* row_drafts, std::int32_t k, std::int32_t row, std::int32_t accepted_count,
    std::int32_t terminal_token, std::int32_t* lengths, std::int32_t* anchors,
    std::int32_t* row_tokens, std::int32_t* licensed_counts, std::int32_t* accepted,
    const SamplingConfig* config, const SpeculativeSides& sides = {}, std::int32_t side = -1,
    std::int32_t next_token = 0) {
    for (int i = 0; i <= k; ++i) { row_tokens[i] = 0; }
    for (int i = 0; i < accepted_count; ++i) { row_tokens[i] = row_drafts[i]; }
    row_tokens[accepted_count] = terminal_token;
    if (sides.last_columns != nullptr) {
        const int place         = lengths[row] + accepted_count + 1;
        sides.last_columns[row] = side >= 0 ? side : accepted_count;
        sides.moved_from[row]   = side >= 0 ? lengths[row] + side : -1;
        sides.moved_to[row]     = side >= 0 ? place : -1;
    }
    if (side >= 0) {
        terminal_token               = next_token;
        row_tokens[++accepted_count] = next_token;
    }

    const int produced   = accepted_count + 1;
    licensed_counts[row] = produced;
    accepted[row]        = accepted_count;
    anchors[row]         = terminal_token;
    lengths[row] += produced;
    if constexpr (UpdateTokenCounts) {
        if (config->token_counts != nullptr) {
            for (int i = 0; i < produced; ++i) {
                atomicAdd(&config->token_counts[row_tokens[i]], 1);
            }
        }
    }
}

__device__ __forceinline__ float speculative_sparse_probability(const std::int32_t* candidate_ids,
                                                                const float* proposal_q,
                                                                std::int32_t token) {
    float probability = 0.0f;
#pragma unroll
    for (int candidate = 0; candidate < kSparseSpeculativeCandidates; ++candidate) {
        if (candidate_ids[candidate] == token) {
            probability = proposal_q[candidate];
            break;
        }
    }
    return probability;
}

// One warp owns a request. Each draft's acceptance event is independent given the provided
// path and its conditional p/q distributions; the first failed event determines the prefix.
__device__ __forceinline__ void speculative_sparse_warp_store(const int* drafts, int k, int row,
                                                              int accepted_count, int terminal,
                                                              int* lengths, int* anchors,
                                                              int* licensed_tokens,
                                                              int* licensed_counts, int* accepted) {
    const int lane = threadIdx.x & 31;
    if (lane <= k)
        licensed_tokens[row * (k + 1) + lane] = lane < accepted_count    ? drafts[row * k + lane]
                                                : lane == accepted_count ? terminal
                                                                         : 0;
    if (lane == 0) {
        licensed_counts[row] = accepted_count + 1;
        accepted[row]        = accepted_count;
        anchors[row]         = terminal;
        lengths[row] += accepted_count + 1;
    }
}

__device__ __forceinline__ void speculative_sparse_warp_greedy(const int* target_tokens,
                                                               const int* drafts, int* lengths,
                                                               int* anchors, int* licensed_tokens,
                                                               int* licensed_counts, int* accepted,
                                                               int row, int extent, int k) {
    const int lane        = threadIdx.x & 31;
    const int old_length  = lengths[row];
    const int at          = row * (k + 1) + lane;
    const int target      = lane <= extent ? target_tokens[at] : 0;
    const bool mismatch   = lane < extent && target != drafts[row * k + lane];
    const unsigned reject = __ballot_sync(0xffffffffu, mismatch);
    const int n           = reject ? __ffs(reject) - 1 : extent;
    const int terminal    = __shfl_sync(0xffffffffu, target, n);
    if (lane <= k) licensed_tokens[at] = lane <= n ? target : 0;
    if (lane == 0) {
        licensed_counts[row] = n + 1;
        accepted[row]        = n;
        anchors[row]         = terminal;
        lengths[row]         = old_length + n + 1;
    }
}

__global__ __launch_bounds__(256) void speculative_accept_sparse_warp_greedy_kernel(
    const int* target_tokens, const int* drafts, const int* current_extents, int* lengths,
    int* anchors, int* licensed_tokens, int* licensed_counts, int* accepted, int k) {
    const int row    = threadIdx.x / 32;
    const int extent = min(k, max(0, current_extents[row]));
    speculative_sparse_warp_greedy(target_tokens, drafts, lengths, anchors, licensed_tokens,
                                   licensed_counts, accepted, row, extent, k);
}

__device__ __forceinline__ void speculative_sparse_warp_accept(
    SamplingWorkspace workspace, const int* drafts, const int* candidate_ids,
    const float* proposal_q, const SamplingConfig& cfg, int k, int row, int extent, bool greedy,
    int* lengths, int* anchors, int* licensed_tokens, int* licensed_counts, int* accepted) {
    const int lane       = threadIdx.x & 31;
    const int old_length = lengths[row];
    int a;
    if (greedy) {
        const bool reject = lane < extent && workspace.dist_idx[sampling_dist_offset(lane, 0)] !=
                                                 drafts[row * k + lane];
        const unsigned failures = __ballot_sync(0xffffffffU, reject);
        a                       = failures ? __ffs(failures) - 1 : extent;
    } else {
        // At most fifteen conditional proposals and at least sixteen
        // warps in the finishing CTA. Each warp checks one draft.
        __shared__ int failed[16];
        const int step = threadIdx.x >> 5;
        if (step < extent) {
            const int d             = drafts[row * k + step];
            const int count         = workspace.dist_support[step];
            const int start         = sampling_dist_offset(step, 0);
            const int at            = (row * k + step) * kSparseSpeculativeCandidates;
            constexpr unsigned mask = 0xffffffffu;
            const unsigned lo =
                __ballot_sync(mask, lane < count && workspace.dist_idx[start + lane] == d);
            const unsigned hi = __ballot_sync(mask, lane + 32 < count &&
                                                        workspace.dist_idx[start + lane + 32] == d);
            const unsigned q  = __ballot_sync(mask, lane < kSparseSpeculativeCandidates &&
                                                        candidate_ids[at + lane] == d);
            if (lane == 0) {
                const int rank = lo ? __ffs(lo) - 1 : hi ? 32 + __ffs(hi) - 1 : -1;
                const float pd = rank < 0 ? 0.0F : workspace.dist_prob[start + rank];
                const float qd = q ? proposal_q[at + __ffs(q) - 1] : 0.0F;
                const float u  = sampling_uniform(cfg.seed, old_length + step + 1,
                                                  kSamplePurposeSpeculativeAccept, 0);
                failed[step]   = !(qd > 0.0F && (pd >= qd || u * qd < pd));
            }
        }
        __syncthreads();
        if (threadIdx.x >= 32) return;
        const unsigned failures = __ballot_sync(0xffffffffu, lane < extent && failed[lane]);
        a                       = failures ? __ffs(failures) - 1 : extent;
    }
    int terminal;
    if (greedy)
        terminal = workspace.dist_idx[sampling_dist_offset(a, 0)];
    else {
        const int n  = workspace.dist_support[a];
        int token    = 0;
        float weight = 0.0f;
        if (lane < n) {
            const int at = sampling_dist_offset(a, lane);
            token        = workspace.dist_idx[at];
            weight       = workspace.dist_prob[at];
            if (a < extent) {
                const int q_at = (row * k + a) * kSparseSpeculativeCandidates;
                weight         = fmaxf(weight - speculative_sparse_probability(candidate_ids + q_at,
                                                                               proposal_q + q_at, token),
                                       0.0f);
            }
        }
        float cdf = weight;
#pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            const float earlier = __shfl_up_sync(0xffffffffU, cdf, offset);
            if (lane >= offset) cdf += earlier;
        }
        // A target distribution can retain 64 alternatives. Preserve
        // the original lower scan, then offset the upper one by its mass.
        static_assert(kSamplerCandidateCap == 64);
        float mass         = __shfl_sync(0xffffffffU, cdf, 31);
        float upper_weight = 0.0F, upper_cdf = 0.0F;
        int upper_token = 0;
        if (n > 32) {
            if (lane + 32 < n) {
                const int at = sampling_dist_offset(a, lane + 32);
                upper_token  = workspace.dist_idx[at];
                upper_weight = workspace.dist_prob[at];
                if (a < extent) {
                    const int q_at = (row * k + a) * kSparseSpeculativeCandidates;
                    upper_weight   = fmaxf(
                        upper_weight - speculative_sparse_probability(
                                           candidate_ids + q_at, proposal_q + q_at, upper_token),
                        0.0F);
                }
            }
            upper_cdf = upper_weight;
#pragma unroll
            for (int offset = 1; offset < 32; offset *= 2) {
                const float earlier = __shfl_up_sync(0xffffffffU, upper_cdf, offset);
                if (lane >= offset) upper_cdf += earlier;
            }
            upper_cdf += mass;
            mass = __shfl_sync(0xffffffffU, upper_cdf, 31);
        }
        const int purpose =
            a < extent ? kSamplePurposeSpeculativeCorrection : kSamplePurposeSpeculativeBonus;
        const float u           = sampling_uniform(cfg.seed, old_length + a + 1, purpose, 0);
        const float goal        = u * mass;
        const unsigned positive = __ballot_sync(0xffffffffU, lane < n && weight > 0.0f);
        const unsigned candidates =
            __ballot_sync(0xffffffffU, lane < n && weight > 0.0f && goal < cdf);
        int selected = !(mass > 0.0f) ? 0
                       : candidates   ? __ffs(candidates) - 1
                       : positive     ? 31 - __clz(positive)
                                      : 0;
        if (n > 32 && !candidates && mass > 0.0F) {
            const unsigned live = __ballot_sync(0xffffffffU, upper_weight > 0.0F);
            const unsigned hits =
                __ballot_sync(0xffffffffU, upper_weight > 0.0F && goal < upper_cdf);
            if (live) selected = 32 + (hits ? __ffs(hits) - 1 : 31 - __clz(live));
        }
        terminal = __shfl_sync(0xffffffffU, selected < 32 ? token : upper_token, selected & 31);
    }
    speculative_sparse_warp_store(drafts, k, row, a, terminal, lengths, anchors, licensed_tokens,
                                  licensed_counts, accepted);
}

// Parallel uses a whole warp. The scalar fallback is called by lane zero alone.
// Resolve the first disagreement
// and, where present, the first side column at the same parent and token.
template <bool Parallel>
__device__ __forceinline__ void
speculative_greedy_row(const int* row_targets, const int* row_drafts, int k, int row, int extent,
                       int* lengths, int* anchors, int* row_tokens, int* licensed_counts,
                       int* accepted, const SamplingConfig& cfg, const SpeculativeSides sides) {
    const int lane = threadIdx.x;
    const int cols = k + 1;
    if (!Parallel || k >= 32) {
        if (!Parallel || lane == 0) {
            int a = 0;
            while (a < extent && row_targets[a] == row_drafts[a]) ++a;
            const int terminal = row_targets[a];
            const int side     = sides.column_of(row_drafts, row, cols, extent, a, terminal);
            speculative_store_accept_result<true>(row_drafts, k, row, a, terminal, lengths, anchors,
                                                  row_tokens, licensed_counts, accepted, &cfg,
                                                  sides, side, side >= 0 ? row_targets[side] : 0);
        }
        return;
    }
    const int old         = lengths[row];
    const int target      = lane <= extent ? row_targets[lane] : 0;
    const unsigned reject = __ballot_sync(0xffffffffu, lane < extent && target != row_drafts[lane]);
    const int at          = reject ? __ffs(reject) - 1 : extent;
    int side              = -1;
    if (sides.valid_columns != nullptr && at < extent) {
        const int stop   = sides.end(row, cols, extent);
        const int token  = __shfl_sync(0xffffffffu, target, at);
        const bool valid = lane > extent && lane < stop && row_drafts[lane - 1] == token &&
                           sides.parent(row, cols, lane) == at;
        const unsigned mask = __ballot_sync(0xffffffffu, valid);
        if (mask) side = __ffs(mask) - 1;
    }
    const int n = at + int(side >= 0);
    // A verified draft already equals its target. The side winner contributes
    // the token from the extra column just after the rejection token.
    const int own   = lane == side ? row_targets[lane] : target;
    const int last  = __shfl_sync(0xffffffffu, own, side >= 0 ? side : at);
    const int value = lane <= at ? target : lane == n ? last : 0;
    if (lane <= k) row_tokens[lane] = value;
    if (lane == 0) {
        if (sides.last_columns) {
            sides.last_columns[row] = side >= 0 ? side : at;
            sides.moved_from[row]   = side >= 0 ? old + side : -1;
            sides.moved_to[row]     = side >= 0 ? old + at + 1 : -1;
        }
        licensed_counts[row] = n + 1;
        accepted[row]        = n;
        anchors[row]         = last;
        lengths[row]         = old + n + 1;
    }
    if (lane <= n && cfg.token_counts) atomicAdd(&cfg.token_counts[value], 1);
}

// Commits the round's accepted tokens plus one correction/bonus token, then
// advances the target length. The greedy branch
// (config temperature <= 0) is bit-identical to the original argmax accept: keep
// the longest draft prefix whose target argmax matches, then take the target
// argmax at the divergence column. The sampling branch (temperature > 0) does the
// same with each column's draw, a pure function of its distribution, the seed and
// the place (sampling_draw_rank): the tokens are plain decoding's, whatever was
// drafted. Launch with a single block of kSamplerBlock threads; only thread 0
// performs the sequential accept/commit while the whole block cooperates on the
// per-column truncated-distribution build.
__launch_bounds__(kSamplerBlock) __global__ void speculative_accept_greedy_drafts_kernel(
    const std::int32_t* target_tokens, const __nv_bfloat16* logits, const std::int32_t* drafts,
    const std::int32_t* current_extents, std::int32_t* lengths, std::int32_t* anchors,
    std::int32_t* licensed_tokens, std::int32_t* licensed_counts, std::int32_t* accepted,
    const SamplingConfig* configs, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t k, const SpeculativeSides sides) {
    const int tid                   = threadIdx.x;
    const int row                   = static_cast<int>(blockIdx.x);
    const int cols                  = k + 1;
    int extent                      = current_extents[row];
    extent                          = extent < 0 ? 0 : (extent > k ? k : extent);
    const SamplingConfig cfg        = configs[row];
    const std::int32_t* row_targets = target_tokens + row * cols;
    const std::int32_t* row_drafts  = drafts + row * k;
    std::int32_t* row_tokens        = licensed_tokens + row * cols;
    const __nv_bfloat16* row_logits =
        logits + static_cast<std::int64_t>(row) * cols * physical_rows;
    const bool adjusted = sampling_adjusts(cfg);

    if (!(cfg.temperature > 0.0f) && !adjusted) {
        if (tid == 0) {
            int a = 0;
            while (a < extent && row_targets[a] == row_drafts[a]) { ++a; }
            const int t_star = row_targets[a];
            const int side   = sides.column_of(row_drafts, row, cols, extent, a, t_star);
            speculative_store_accept_result<true>(row_drafts, k, row, a, t_star, lengths, anchors,
                                                  row_tokens, licensed_counts, accepted, &cfg,
                                                  sides, side, side >= 0 ? row_targets[side] : 0);
        }
        return;
    }

    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    // merge_val is also the mask stage of the greedy route and of the block builder.
    __shared__ __align__(16) float merge_val[kSamplerBlock * kSamplerFastCandidates];
    __shared__ int merge_idx[kSamplerBlock * kSamplerFastCandidates];
    __shared__ int n_support;
    __shared__ int a_sh;
    __shared__ int done_sh;
    __shared__ int tstar_sh;
    __shared__ int L_sh;
    __shared__ int side_sh; // the side column the row goes on from, or -1
    __shared__ int next_sh; // the token after it

    const int partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const int group_count    = sampler_group_count(partial_blocks);
    // No-op when the scratch/group path owns this shape.
    if (sampler_multiblock_ok(token_domain, cols, partial_blocks, group_count)) { return; }
    sampling_acquire_token_mask(cfg);

    if (tid == 0) {
        a_sh     = 0;
        done_sh  = 0;
        tstar_sh = 0;
        L_sh     = lengths[row];
        side_sh  = -1;
        next_sh  = 0;
    }
    __syncthreads();

    if (!(cfg.temperature > 0.0f)) {
        // red_idx[0]: the adjusted argmax of a column. All threads of the block call.
        const auto best_of = [&](int column, const SamplingRoundPrefix& prefix) {
            const std::int64_t base = static_cast<std::int64_t>(column) * physical_rows;
            float best_value        = -CUDART_INF_F;
            int best_index          = INT_MAX;
            sampling_for_each_token(
                cfg, column, token_domain, reinterpret_cast<std::uint32_t*>(merge_val),
                kSamplerBlock * kSamplerFastCandidates,
                [&](int v, const std::uint32_t* stage, int stage_first) {
                    const float value = sampling_staged_logit(
                        __bfloat162float(row_logits[base + v]), v, cfg, stage, stage_first, prefix);
                    if (sampling_better(value, v, best_value, best_index)) {
                        best_value = value;
                        best_index = v;
                    }
                });
            red_val[tid] = best_value;
            red_idx[tid] = best_index;
            __syncthreads();
            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (tid < stride && sampling_better(red_val[tid + stride], red_idx[tid + stride],
                                                    red_val[tid], red_idx[tid])) {
                    red_val[tid] = red_val[tid + stride];
                    red_idx[tid] = red_idx[tid + stride];
                }
                __syncthreads();
            }
        };
        for (int i = 0; i <= extent; ++i) {
            best_of(i, {row_drafts, i});
            if (tid == 0) {
                const int selected = red_idx[0];
                if (i < extent && selected == row_drafts[i]) {
                    a_sh = i + 1;
                } else {
                    tstar_sh = selected;
                    done_sh  = 1;
                }
            }
            __syncthreads();
            if (done_sh) { break; }
        }
        if (tid == 0) { side_sh = sides.column_of(row_drafts, row, cols, extent, a_sh, tstar_sh); }
        __syncthreads();
        if (side_sh >= 0) {
            best_of(side_sh, {row_drafts, a_sh, tstar_sh});
            if (tid == 0) { next_sh = red_idx[0]; }
        }

        if (tid == 0) {
            speculative_store_accept_result<true>(row_drafts, k, row, a_sh, tstar_sh, lengths,
                                                  anchors, row_tokens, licensed_counts, accepted,
                                                  &cfg, sides, side_sh, next_sh);
        }
        return;
    }

    // cand_idx, prob, n_support: the distribution of a column. All threads of the block call.
    const auto distribution_of = [&](int column, const SamplingRoundPrefix& prefix) {
        const std::int64_t base = static_cast<std::int64_t>(column) * physical_rows;
        if (token_domain <= kSamplerTileItems) {
            sampling_build_truncated_small(row_logits, base, token_domain, cfg, red_val, red_idx,
                                           cand_val, cand_idx, prob, &n_support, prefix, column);
        } else {
            sampling_build_truncated_block_fast(row_logits, base, token_domain, cfg, merge_val,
                                                merge_idx, cand_val, cand_idx, prob, &n_support,
                                                prefix, column);
        }
    };

    for (int i = 0; i <= extent; ++i) {
        // Column i is only reached when drafts[0..i-1] were all accepted, so the round's tokens
        // before this column are exactly those i drafts.
        distribution_of(i, {row_drafts, i});
        if (tid < 32) {
            const int rank =
                sampling_draw_rank(cand_idx, prob, n_support, cfg, L_sh + i, kSamplePurposeDecode);
            if (tid == 0) {
                const int drawn = cand_idx[rank];
                if (i < extent && drawn == row_drafts[i]) {
                    a_sh = i + 1;
                } else {
                    tstar_sh = drawn;
                    done_sh  = 1;
                }
            }
        }
        __syncthreads();
        if (done_sh) { break; }
    }
    if (tid == 0) { side_sh = sides.column_of(row_drafts, row, cols, extent, a_sh, tstar_sh); }
    __syncthreads();
    if (side_sh >= 0) {
        // The token after the side draft, from its own column's distribution.
        distribution_of(side_sh, {row_drafts, a_sh, tstar_sh});
        if (tid < 32) {
            const int rank = sampling_draw_rank(cand_idx, prob, n_support, cfg, L_sh + a_sh + 1,
                                                kSamplePurposeDecode);
            if (tid == 0) { next_sh = cand_idx[rank]; }
        }
    }

    if (tid == 0) {
        speculative_store_accept_result<true>(row_drafts, k, row, a_sh, tstar_sh, lengths, anchors,
                                              row_tokens, licensed_counts, accepted, &cfg, sides,
                                              side_sh, next_sh);
    }
}

__launch_bounds__(kSamplerBlock) __global__ void speculative_sampling_partial_topk_kernel(
    const __nv_bfloat16* logits, const std::int32_t* drafts, const std::int32_t* current_extents,
    const SamplingConfig* configs, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t cols, std::int32_t k, SamplingWorkspace workspace,
    std::size_t workspace_row_stride, const SpeculativeSides sides) {
    const int row     = static_cast<int>(blockIdx.z);
    const int col     = static_cast<int>(blockIdx.y);
    const int partial = static_cast<int>(blockIdx.x);
    int extent        = current_extents[row];
    extent            = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col >= sides.end(row, cols, extent)) { return; }
    const SamplingConfig cfg = configs[row];
    const bool greedy        = !(cfg.temperature > 0.0f);
    const bool adjusted      = sampling_adjusts(cfg);
    if ((greedy && !adjusted) || token_domain <= kSamplerTileItems) { return; }
    workspace = speculative_workspace_row(workspace, workspace_row_stride, row);
    if (partial == 0 && threadIdx.x == 0) {
        workspace.group_done[col] = 0;
        if (col == 0) { *workspace.speculative_finalize_count = 0; }
    }

    __shared__ SamplingPartialTopKStorage topk_storage;
    __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];

    const int cap                  = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base        = (static_cast<std::int64_t>(row) * cols + col) * physical_rows;
    const std::int32_t* row_drafts = drafts + row * k;
    const int tile_start           = partial * kSamplerPartialTileItems;
    if (!adjusted) {
        unsigned int keys[kSamplerItemsPerThread];
#pragma unroll
        for (int item = 0; item < kSamplerItemsPerThread; ++item) {
            const int tile_index = item * blockDim.x + threadIdx.x;
            const int v          = tile_start + tile_index;
            keys[item] =
                v < token_domain ? sampling_bf16_tile_sort_key(logits[base + v], tile_index) : 0u;
        }
        // One stochastic candidate needs only the greatest ordered key.
        // Reuse the adjusted reduction and its scratch. Widening a tile key
        // preserves its order and avoids a second shuffle path on older targets.
        // Leave the speculative draw and its counters to the usual finalizer.
        if (cap == 1) {
            const unsigned int best = static_cast<unsigned int>(sampling_tile_max(
                static_cast<unsigned long long>(max(keys[0], keys[1])), greedy_warp_keys));
            if (threadIdx.x == 0) {
                const int off               = sampling_partial_offset(workspace, col, partial, 0);
                workspace.partial_keys[off] = sampling_expand_bf16_tile_sort_key(best, tile_start);
            }
            return;
        }
        sampling_store_tile(keys, cap, tile_start, workspace, col, partial, topk_storage.bf16);
        return;
    }

    unsigned long long keys[kSamplerItemsPerThread];
    __shared__ __align__(16) std::uint32_t mask_stage[kSamplerPartialTileItems / 32];
    sampling_acquire_token_mask(cfg);
    const std::uint32_t* stage = nullptr;
    if (cfg.token_mask != nullptr) {
        if (!sampling_stage_tile_mask(cfg, col, partial, mask_stage)) {
            // Every in-domain score ties at minus infinity. A missing
            // tail id is still padding, strictly below any live key.
            const int rank = threadIdx.x;
            if (rank < cap) {
                const int v   = tile_start + rank;
                const int off = sampling_partial_offset(workspace, col, partial, rank);
                workspace.partial_keys[off] =
                    v < token_domain ? sampling_sort_key(-CUDART_INF_F, v) : 0ull;
            }
            return;
        }
        stage = mask_stage;
    }
    if (stage != nullptr && !sampling_has_penalties(cfg)) {
        sampling_store_masked_tile(logits + base, token_domain, tile_start, cap, stage, workspace,
                                   col, partial, false, topk_storage);
        return;
    }
    // The round's tokens before column col are the first `col` drafts (see accept loop), and in a
    // side column the chain through its parent and its own token; applying the penalties before
    // top-k selection lets them change the candidate set, not just the post-truncation
    // probabilities. The same holds for column col's token mask.
    const SamplingRoundPrefix prefix =
        col <= extent
            ? SamplingRoundPrefix{row_drafts, col}
            : SamplingRoundPrefix{row_drafts, sides.parent(row, cols, col), row_drafts[col - 1]};
    const auto residue = sampling_adjusted_tile_keys(logits + base, token_domain, tile_start, cfg,
                                                     stage, keys, prefix);
    if (cap == 1) {
        unsigned long long best = keys[0];
#pragma unroll
        for (int item = 1; item < kSamplerItemsPerThread; ++item) {
            if (keys[item] > best) { best = keys[item]; }
        }
        best = sampling_tile_max(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            const int off               = sampling_partial_offset(workspace, col, partial, 0);
            workspace.partial_keys[off] = best;
        }
        return;
    }
    // Only the shortest adjusted lists amortize one ballot per output.
    if (cap <= kSamplingTileWarps) {
        sampling_store_tile_topk(keys, cap, workspace, col, partial, topk_storage.small);
    } else {
        if (sampling_exact_tile(keys, residue, cap, tile_start, workspace, col, partial,
                                topk_storage))
            return;
        sampling_store_tile(keys, cap, tile_start, workspace, col, partial, topk_storage.fp32);
    }
}

// Every group of Width lanes owns one complete descending run.
// Four warps cover 32 lists of eight, eight cover 32 lists of sixteen.
template <int Width = 8>
__device__ __forceinline__ void
speculative_merge_short(SamplingWorkspace workspace, int col, int begin, int count, int cap,
                        SamplingMergeScratch& storage,
                        unsigned long long (&keys)[kSamplerGroupItemsPerThread]) {
    static_assert(kSamplerPartialsPerGroup == 32 && (Width == 8 || Width == 16));
    const int lane    = threadIdx.x & 31;
    const int warp    = threadIdx.x >> 5;
    const int j       = lane & (Width - 1);
    const auto finish = [&](unsigned long long key) {
#pragma unroll
        for (int d = Width / 2; d; d /= 2) {
            const auto v = __shfl_xor_sync(0xffffffffu, key, d);
            key          = (j & d) ? min(v, key) : max(v, key);
        }
        return key;
    };
    const auto reduce = [&](unsigned long long x) {
        if constexpr (Width == 8) x = finish(max(x, __shfl_xor_sync(0xffffffffu, x, 15)));
        return finish(max(x, __shfl_xor_sync(0xffffffffu, x, 31)));
    };
    if (warp < Width / 2) {
        const auto read = [&](int p, int rank) {
            return p < count && rank < cap
                       ? workspace
                             .partial_keys[sampling_partial_offset(workspace, col, begin + p, rank)]
                       : 0ull;
        };
        const int p  = warp * (64 / Width) + 2 * (lane / Width);
        const auto v = reduce(finish(max(read(p, j), read(p + 1, Width - 1 - j))));
        if (lane < Width) storage.keys[warp * Width + lane] = v;
    }
    __syncthreads();
    if constexpr (Width == 16) {
        // Eight sorted runs become two. Separate the published
        // slots from the inputs so both readers can run concurrently.
        if (warp < 2) {
            const auto* pair = storage.keys + warp * 64 + 32 * (lane / 16);
            const auto v     = reduce(finish(max(pair[j], pair[31 - j])));
            if (lane < 16) storage.keys[128 + warp * 16 + lane] = v;
        }
        __syncthreads();
    }
    if (warp == 0) {
        keys[0] = reduce(storage.keys[Width == 8 ? lane : 128 + lane]);
        keys[1] = 0;
    }
}

template <bool SparseProposal, bool ByColumn = false>
__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_sampling_group_finalize_kernel(
    const std::int32_t* target_tokens, const std::int32_t* drafts,
    const std::int32_t* candidate_ids, const float* proposal_q, const std::int32_t* current_extents,
    std::int32_t* lengths, std::int32_t* anchors, std::int32_t* licensed_tokens,
    std::int32_t* licensed_counts, std::int32_t* accepted, const SamplingConfig* configs,
    std::int32_t token_domain, std::int32_t cols, std::int32_t partial_blocks,
    std::int32_t group_count, SamplingWorkspace workspace, std::size_t workspace_row_stride,
    const SpeculativeSides sides) {
    const int row   = static_cast<int>(ByColumn ? blockIdx.y : blockIdx.z);
    const int group = static_cast<int>(blockIdx.x);
    const int col   = static_cast<int>(ByColumn ? blockIdx.z : blockIdx.y);
    const int tid   = threadIdx.x;
    const int k     = cols - 1;
// On Blackwell the ordinary side path keeps the earlier extent check and
// scalar commit to avoid slowing adjusted and positive-temperature sampling.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr bool owner = SparseProposal;
#else
    constexpr bool owner = true;
#endif
    int extent, end;
    if constexpr (!owner) {
        extent = current_extents[row];
        extent = extent < 0 ? 0 : (extent > k ? k : extent);
        end    = sides.end(row, cols, extent);
        if (col >= end) return;
    }
    const SamplingConfig cfg        = configs[row];
    const std::int32_t* row_targets = target_tokens + row * cols;
    const std::int32_t* row_drafts  = drafts + row * k;
    std::int32_t* row_tokens        = licensed_tokens + row * cols;
    if (token_domain <= kSamplerTileItems) { return; }
    const bool greedy   = !(cfg.temperature > 0.0f);
    const bool adjusted = sampling_adjusts(cfg);

    if constexpr (owner) {
        if (greedy && !adjusted && (col != 0 || group != 0)) return;
        extent = min(k, max(0, current_extents[row]));
    }
    if (greedy && !adjusted) {
        if constexpr (SparseProposal) {
            if (tid < 32)
                speculative_sparse_warp_greedy(target_tokens, drafts, lengths, anchors,
                                               licensed_tokens, licensed_counts, accepted, row,
                                               extent, k);
        } else {
            if (owner ? tid < 32 : tid == 0 && col == 0 && group == 0)
                speculative_greedy_row<owner>(row_targets, row_drafts, k, row, extent, lengths,
                                              anchors, row_tokens, licensed_counts, accepted, cfg,
                                              sides);
        }
        return;
    }
    if constexpr (owner) {
        end = SparseProposal ? extent + 1 : sides.end(row, cols, extent);
        if (col >= end) return;
    }

    workspace = speculative_workspace_row(workspace, workspace_row_stride, row);

    __shared__ SamplingMergeScratch sort_storage;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ int is_last_group;
    unsigned long long keys[kSamplerGroupItemsPerThread];

    const int cap = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    // The preceding partial launch initializes all caller-owned counters. CUDA
    // stream ordering makes those writes visible before this launch begins.

    const int group_begin = group * kSamplerPartialsPerGroup;
    int group_partials    = partial_blocks - group_begin;
    if (group_partials < 0) { group_partials = 0; }
    if (group_partials > kSamplerPartialsPerGroup) { group_partials = kSamplerPartialsPerGroup; }
    if (cap == 1) {
        // The partial launch has already published every rank-zero key. One
        // CTA can finish the column without a group ticket. Busy grids launch
        // only 512 threads, so the largest vocabulary needs a second read.
        if (group != 0) { return; }
        unsigned long long best = 0ull;
        for (int p = tid; p < partial_blocks; p += blockDim.x) {
            best = max(best, workspace.partial_keys[sampling_partial_offset(workspace, col, p, 0)]);
        }
        keys[0] = sampling_block_max_key(best, sort_storage.keys);
        keys[1] = 0ull;
    } else {
        if (cap <= 8)
            speculative_merge_short(workspace, col, group_begin, group_partials, cap, sort_storage,
                                    keys);
        else if (cap <= 16)
            speculative_merge_short<16>(workspace, col, group_begin, group_partials, cap,
                                        sort_storage, keys);
        else
            sampling_merge_group<true>(workspace, col, group_begin, group_partials, cap,
                                       sort_storage, keys);
        sampling_store_group_topk(keys, cap, workspace, col, partial_blocks + group);
        __syncthreads();

        if (tid == 0) {
            __threadfence();
            const int done = atomicAdd(&workspace.group_done[col], 1) + 1;
            is_last_group  = (done == group_count) ? 1 : 0;
        }
        __syncthreads();
        if (!is_last_group) { return; }

        if (cap <= 8)
            speculative_merge_short(workspace, col, partial_blocks, group_count, cap, sort_storage,
                                    keys);
        else if (cap <= 16)
            speculative_merge_short<16>(workspace, col, partial_blocks, group_count, cap,
                                        sort_storage, keys);
        else
            sampling_merge_group<true>(workspace, col, partial_blocks, group_count, cap,
                                       sort_storage, keys);
    }
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int rank = tid + 32 * item;
        if (tid < 32 && rank < cap) {
            cand_val[rank] = sampling_key_float(keys[item]);
            cand_idx[rank] = sampling_key_index(keys[item]);
        }
    }
    __syncthreads();

    if constexpr (SparseProposal) {
        __shared__ int last_column;
        if (greedy) {
            if (tid == 0) {
                workspace.dist_idx[sampling_dist_offset(col, 0)] = cand_idx[0];
                workspace.group_done[col]                        = 0;
                __threadfence();
                last_column = atomicAdd(workspace.speculative_finalize_count, 1) + 1 == extent + 1;
            }
            __syncthreads();
            if (last_column && tid < 32)
                speculative_sparse_warp_accept(workspace, drafts, candidate_ids, proposal_q, cfg, k,
                                               row, extent, true, lengths, anchors, licensed_tokens,
                                               licensed_counts, accepted);
            if (last_column && tid == 0) *workspace.speculative_finalize_count = 0;
            return;
        }
        sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
        if (tid == 0) {
            workspace.dist_support[col] = n_support;
            for (int j = 0; j < n_support; ++j) {
                const int at            = sampling_dist_offset(col, j);
                workspace.dist_idx[at]  = cand_idx[j];
                workspace.dist_prob[at] = prob[j];
            }
            workspace.group_done[col] = 0;
            __threadfence();
            last_column = atomicAdd(workspace.speculative_finalize_count, 1) + 1 == extent + 1;
        }
        __syncthreads();
        if (last_column)
            speculative_sparse_warp_accept(workspace, drafts, candidate_ids, proposal_q, cfg, k,
                                           row, extent, false, lengths, anchors, licensed_tokens,
                                           licensed_counts, accepted);
        if (last_column && tid == 0) *workspace.speculative_finalize_count = 0;
        return;
    } else {

        if (greedy) {
            if (tid == 0) {
                workspace.dist_idx[sampling_dist_offset(col, 0)] = cand_idx[0];
                workspace.group_done[col]                        = 0;
                __threadfence();
                const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
                if (done_cols == end) {
                    int a     = 0;
                    int tstar = 0;
                    for (int i = 0; i <= extent; ++i) {
                        const int selected = workspace.dist_idx[sampling_dist_offset(i, 0)];
                        if (i < extent && selected == row_drafts[i]) {
                            a = i + 1;
                            continue;
                        }
                        tstar = selected;
                        break;
                    }
                    const int side = sides.column_of(row_drafts, row, cols, extent, a, tstar);
                    speculative_store_accept_result<!SparseProposal>(
                        row_drafts, k, row, a, tstar, lengths, anchors, row_tokens, licensed_counts,
                        accepted, &cfg, sides, side,
                        side >= 0 ? workspace.dist_idx[sampling_dist_offset(side, 0)] : 0);
                    *workspace.speculative_finalize_count = 0;
                }
            }
            return;
        }

        // A one-candidate stochastic support always draws rank zero.
        // The skipped random variate has no persistent state.
        int rank = 0;
        if (cap > 1) {
            sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);

            // A column draws the token plain decoding draws there. A side column stands at its
            // parent's place in the text, not at its storage slot's.
            if (tid >= 32) return;
            const int place = col <= extent ? col : sides.parent(row, cols, col) + 1;
            rank = sampling_draw_rank(cand_idx, prob, n_support, cfg, lengths[row] + place,
                                      kSamplePurposeDecode);
        }
        if (tid == 0) {
            // This branch consumes no proposal probabilities: its private distribution size holds
            // the drawn token.
            workspace.dist_support[col] = cand_idx[rank];
            workspace.group_done[col] = 0;
            __threadfence();
            const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
            if (done_cols == end) {
                int a     = 0;
                int tstar = 0;
                for (; a <= extent; ++a) {
                    tstar = workspace.dist_support[a];
                    if (a == extent || tstar != row_drafts[a]) { break; }
                }
                const int side = sides.column_of(row_drafts, row, cols, extent, a, tstar);
                const int next = side < 0 ? 0 : workspace.dist_support[side];
                speculative_store_accept_result<!SparseProposal>(
                    row_drafts, k, row, a, tstar, lengths, anchors, row_tokens, licensed_counts,
                    accepted, &cfg, sides, side, next);
                *workspace.speculative_finalize_count = 0;
            }
        }
    }
}

__global__ void speculative_select_accepted_hidden_kernel(const __nv_bfloat16* hidden,
                                                          const std::int32_t* selectors,
                                                          __nv_bfloat16* out, std::int32_t rows,
                                                          std::int32_t cols) {
    const int batch = static_cast<int>(blockIdx.y);
    const int row   = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) { return; }
    const int col = selectors[batch];
    if (col < 0 || col >= cols) { return; }
    out[static_cast<std::int64_t>(batch) * rows + row] =
        hidden[(static_cast<std::int64_t>(batch) * cols + col) * rows + row];
}

__global__ void speculative_place_side_drafts_kernel(std::int32_t* verify_ids,
                                                     __nv_bfloat16* hidden,
                                                     const std::int32_t* accepted,
                                                     const std::int32_t* last_columns,
                                                     std::int32_t rows, std::int32_t cols) {
    const int batch = static_cast<int>(blockIdx.y);
    const int row   = blockIdx.x * blockDim.x + threadIdx.x;
    const int to = accepted[batch], from = last_columns[batch];
    if (from == to || row >= rows || from < 0 || from >= cols || to < 0 || to >= cols) { return; }
    if (row == 0) { verify_ids[batch * cols + to] = verify_ids[batch * cols + from]; }
    const std::int64_t first          = static_cast<std::int64_t>(batch) * cols;
    hidden[(first + to) * rows + row] = hidden[(first + from) * rows + row];
}

struct SpeculativeDraftColumnsArgs {
    const std::int32_t* choices; // [ranks, k, B], as the probabilities
    const float* probabilities;
    const std::int32_t* anchors;
    const std::int32_t* drafts;
    const std::int32_t* base_positions;
    const std::int32_t* extents;
    const std::int32_t* room;
    const std::int32_t* whole_chains;
    const std::int32_t* copies; // [cols - 1, B], as their misses; null without copies
    const float* copy_misses;
    const std::int32_t* copy_counts;
    std::int32_t* verify_ids;
    std::int32_t* verify_drafts;
    std::int32_t* positions;
    std::int32_t* places;
    std::int32_t* rope_positions;
    std::int32_t* valid_columns;
    std::int32_t* chain_extents;
    std::int32_t* chain_columns;
    std::int32_t* copied_drafts;
    float sharpness, cover, copy_odds;
    int ranks, k, cols;
};

// One warp prepares each draft. Warp zero selects the row's columns. Tree 0 follows the
// drafter's chain, tree 1 the copy's from the place where they differ (`fork`). A place's
// choices stand in `chance` with the chain's own first, then the drafter's others by rank,
// then the other chain's token at the fork. Equal chances prefer the earlier place and then
// the draft on that chain.
__global__
__launch_bounds__(480) void speculative_draft_columns_kernel(const SpeculativeDraftColumnsArgs a) {
    constexpr int kPlaces = 32, kSlots = 17;
    // Up to 15 branching places, then at most 31 - full copied
    // places. Each tree fits in 15 * 17 + 16 = 271 candidate slots.
    // The second warp can choose independently after normalization.
    constexpr int kPitch = 16 * kSlots;
    __shared__ float chances[2][kPitch];
    __shared__ int tokens_of[2][kPitch];

    struct Pick {
        int chain, sides;
        float tokens;
    };

    __shared__ Pick picks[2];
    __shared__ int side_place[2][kPlaces], side_token[2][kPlaces];
    const int lane = threadIdx.x % kWarpSize, row = blockIdx.x, first = row * a.k, ranks = a.ranks;
    const int warp = threadIdx.x / kWarpSize;
    // A copy count, when present, is valid for every row and independent of its budget.
    const int available = a.copies == nullptr ? 0 : min(a.cols - 1, max(0, a.copy_counts[row]));
    const int extent    = min(a.k, max(0, a.extents[row]));
    const int columns   = min(a.cols - 1, max(0, a.room[row]));
    const bool whole    = a.whole_chains[row] != 0;
    const int copied    = whole || columns == 0 ? 0 : available;
    // With no copy the first own draft bounds all other chances and wins ties.
    // If at most one place is available, the clipped chain already gives the answer.
    const bool choose = !whole && (columns > 1 || (columns > 0 && copied > 0));
    const int* copy   = copied > 0 ? a.copies + row * (a.cols - 1) : nullptr;
    auto publish      = [&](int tree, int chain, int sides, int drafted) {
        const int last   = chain + sides;
        const int column = min(lane, last);
        const int place  = column <= chain ? column : side_place[tree][column - chain - 1] + 1;
        const int token  = lane == 0 || lane > last ? a.anchors[row]
                                : lane > chain           ? side_token[tree][lane - chain - 1]
                                : lane <= drafted        ? a.drafts[first + lane - 1]
                                                         : copy[lane - 1];
        const int rope   = a.rope_positions[row * a.cols];
        __syncwarp();
        if (lane < a.cols) {
            const int out     = row * a.cols + lane;
            a.verify_ids[out] = token;
            if (lane > 0) a.verify_drafts[row * (a.cols - 1) + lane - 1] = token;
            a.positions[out]      = a.base_positions[row] + column;
            a.places[out]         = a.base_positions[row] + place;
            a.rope_positions[out] = rope + place;
        }
        if (lane == 0) {
            a.valid_columns[row] = last + 1;
            a.chain_extents[row] = chain;
            a.chain_columns[row] = chain + 1;
            a.copied_drafts[row] = max(0, chain - drafted);
        }
    };
    if (!choose) {
        if (warp == 0) publish(0, min(extent, columns), 0, extent);
        return;
    }
    const float* miss_of = copied > 0 ? a.copy_misses + row * (a.cols - 1) : nullptr;
    const int both       = min(extent, copied);
    // One lane per place covers the full row (<=15 drafts and <=31 copied tokens).
    // Only the overlapping prefix can have a first mismatch.
    int fork      = both;
    int own_token = 0, copy_token = 0;
    float miss_chance = 1.0f;
    if (copied > 0) {
        own_token             = lane < extent ? a.drafts[first + lane] : 0;
        copy_token            = lane < copied ? copy[lane] : 0;
        miss_chance           = lane < copied ? miss_of[lane] : 1.0f;
        const unsigned differ = __ballot_sync(0xffffffffu, lane < both && own_token != copy_token);
        if (differ) fork = __ffs(differ) - 1;
    }
    const bool forks       = fork < both;
    const float local_miss = __shfl_sync(0xffffffffu, miss_chance, warp);
    // Warp i prepares the i-th place. Share normalization is independent of every
    // earlier place and identical in the draft and copy trees.
    // The operator admits at most 15 drafts and 16 choices per place.
    __shared__ float part[15][16], own_share[15];
    __shared__ int choice[15][16], own_rank[15];
    if (warp < extent) {
        const int i        = warp;
        const int at       = (first + i) * ranks + lane;
        const int token    = lane < ranks ? a.choices[at] : 0;
        const float p      = lane < ranks ? a.probabilities[at] : 0.0f;
        const float weight = p > 0.0f ? powf(p, a.sharpness) : 0.0f; // no NaN
        const float sum    = warp_sum(weight);
        const float share  = sum > 0.0f ? a.cover * (weight / sum) : 0.0f;
        const unsigned own_lanes =
            __ballot_sync(0xffffffffU, lane < ranks && token == a.drafts[first + i]);
        const int rank = own_lanes ? __ffs(own_lanes) - 1 : 0;
        if (lane == 0) own_rank[i] = rank;
        if (lane == rank) {
            // A matching copy leaves one local transition per
            // place. Divergent trees read their shares from part.
            own_share[i] = i < copied ? 1.0f - (1.0f - share) * local_miss : share;
        }
        if (lane < ranks) {
            part[i][lane]   = share;
            choice[i][lane] = token;
        }
    }
    __syncthreads();
    // Without a fork, ranks slots per place suffice. Warp i follows the same
    // left-to-right probability products as the serial chain. Each warp has at
    // most 14 prior places. Only side slots consume token_of during selection.
    if (!forks) {
        if (warp < extent && lane < ranks) {
            const int i    = warp;
            const int rank = own_rank[i];
            float reached  = 1.0f;
#pragma unroll
            for (int j = 0; j < 14; ++j)
                if (j < i) reached *= own_share[j];
            const float held           = reached * own_share[i];
            const int slot             = lane == rank ? 0 : lane < rank ? lane + 1 : lane;
            chances[0][i * ranks + slot] =
                lane == rank ? held : fminf(reached * part[i][lane] * local_miss, held);
            tokens_of[0][i * ranks + slot] = choice[i][lane];
        }
        __syncthreads();
    }
    if (!forks && warp != 0) return;
    const int slots     = forks ? ranks + 1 : ranks;
    const float inverse = 1.0f / float(slots);
    const bool parallel = forks && blockDim.x > kWarpSize;
#pragma unroll 1
    for (int tree = warp; tree < (forks ? 2 : 1); tree += parallel ? 2 : 1) {
        float* chance     = chances[tree];
        int* token_of     = tokens_of[tree];
        const bool copies = tree != 0;
        const int places  = copies ? copied : forks ? extent : max(extent, copied);
        const int full    = copies ? fork + 1 : extent;
        const int dense   = full * slots;
        float held        = 1.0f; // the chance the chain holds up to the place
        if (forks) {
#pragma unroll 1
            for (int i = 0; i < full; ++i) {
                const float miss    = __shfl_sync(0xffffffffu, miss_chance, i);
                const int copied_id = __shfl_sync(0xffffffffu, copy_token, i);
                const int own_id    = __shfl_sync(0xffffffffu, own_token, i);
                const int token   = lane < ranks ? choice[i][lane] : 0;
                const int rank    = own_rank[i];
                const float share = lane < ranks ? part[i][lane] : 0.0f;
                const float draft = __shfl_sync(0xffffffffU, share, rank);
                // What the copy leaves (`rest`) of the chances the drafter gives its choices. All
                // of them come out of one expression, so that equal ones stay equal.
                const float reached = held;
                const bool here     = forks && i == fork;
                float rest = 1.0f, copys = 0.0f; // the chance of the copy's token at the fork
                if (i < fork) {
                    rest = miss;
                } else if (here) {
                    const float left = fmaxf(1.0f - draft, 1e-6f);
                    const float odds = a.copy_odds * (1.0f - miss) / miss;
                    const float all  = 1.0f + odds + draft / left;
                    copys            = reached * (odds / all);
                    rest             = 1.0f / (all * left);
                }
                const float drafts = reached * draft * rest;
                held               = i < fork         ? reached * (1.0f - (1.0f - draft) * miss)
                                     : here && copies ? copys
                                                      : drafts;
                if (lane < slots) {
                    const int slot = lane == rank ? 0 : lane < rank ? lane + 1 : lane;
                    float value    = fminf(reached * share * rest, here ? 1.0f : held);
                    int taken      = token;
                    if (lane == rank) {
                        value = held;
                        taken = copies && here ? copied_id : own_id;
                    } else if (lane == ranks) { // the other chain's token at the fork
                        value = !here ? 0.0f : copies ? drafts : copys;
                        taken = copies ? own_id : copied > i ? copied_id : 0;
                    } else if (here && token == copied_id) {
                        value = 0.0f;
                    }
                    chance[i * slots + slot]   = value;
                    token_of[i * slots + slot] = taken;
                }
            }
        }
        if (places > full) {
            // The shared prefix already contains every matched
            // chain product in its first slot.
            if (!forks && full > 0) held = chance[(full - 1) * slots];
            // The unbranched copy contributes only its chain.
            // Keep the original order of products and tied winners.
#pragma unroll 1
            for (int i = full; i < places; ++i) {
                const float miss = __shfl_sync(0xffffffffu, miss_chance, i);
                held *= 1.0f - miss;
                if (lane == 0) chance[dense + (i - full)] = held;
            }
        }
        __syncwarp();
        const int values = dense + places - full;
        int chain = 0, sides = 0;
        float tokens = 0.0f;
        // Each lane owns its own stripe. Only the winning lane clears a chance,
        // so subsequent scans need neither shared loads nor a publication barrier.
        auto select = [&]<int Items>() {
            float stripe[Items];
            {
#pragma unroll
                for (int j = 0; j < Items; ++j)
                    stripe[j] = lane + 32 * j < values ? chance[lane + 32 * j] : 0.0f;
            }
#pragma unroll 1
            while (chain + sides < columns) {
                float best = 0.0f;
                int at     = values;
                {
#pragma unroll
                    for (int j = 0; j < Items; ++j) {
                        if (stripe[j] > best) {
                            best = stripe[j];
                            at   = lane + 32 * j;
                        }
                    }
                }
                // best starts at positive zero and only increases. Its unsigned
                // representation has exactly the order of the positive FP32 chances.
#if __CUDA_ARCH__ >= 800
                const float most =
                    __uint_as_float(__reduce_max_sync(0xffffffffU, __float_as_uint(best)));
#else
                const float most = warp_max(best);
#endif
                if (!(most > 0.0f)) { break; }
                at = best == most ? at : values;
#if __CUDA_ARCH__ >= 800
                at = __reduce_min_sync(0xffffffffU, at);
#else
#    pragma unroll
                for (int offset = 16; offset > 0; offset /= 2)
                    at = min(at, __shfl_xor_sync(0xffffffffU, at, offset));
#endif
                // At most 32 places with up to 17 slots each. Shifting the
                // integer index by half a slot keeps the quotient at least 1/34
                // from either integer boundary, far beyond fast division error.
                const int place = int((float(at) + 0.5f) * inverse);
                const bool own  = at >= dense || at == place * slots;
                if (lane == 0) {
                    if (!own) {
                        side_place[tree][sides] = place;
                        side_token[tree][sides] = token_of[at];
                    }
                }
                tokens += most;
                chain += own ? 1 : 0;
                sides += own ? 0 : 1;
                {
#pragma unroll
                    for (int j = 0; j < Items; ++j) {
                        if (at == lane + 32 * j) { stripe[j] = 0.0f; }
                    }
                }
            }
        };
        if (values <= 32)
            select.template operator()<1>();
        else if (values <= 64)
            select.template operator()<2>();
        else if (values <= 128)
            select.template operator()<4>();
        else if (values <= 256)
            select.template operator()<8>();
        else
            // 15 full places of up to 17 slots, then 16 singletons.
            select.template operator()<9>();
        if (!forks) {
            // No other warp consumes this tree. Its side choices
            // still need to be visible before publishing the row.
            __syncwarp();
            publish(0, chain > 0 ? chain : min(extent, columns), sides, extent);
            return;
        }
        if (lane == 0) picks[tree] = {chain, sides, tokens};
    }
    if (!forks) return;
    // A one-draft block evaluates both trees in the same warp.
    if (parallel)
        __syncthreads();
    else
        __syncwarp();
    if (warp != 0) return;
    const int tree    = (picks[1].tokens > picks[0].tokens ||
                      (picks[1].tokens == picks[0].tokens && picks[1].chain > picks[0].chain));
    const int sides   = picks[tree].sides;
    const int chain   = picks[tree].chain > 0 ? picks[tree].chain : min(extent, columns);
    const int drafted = tree != 0 ? fork : extent;              // the chain's drafts of the drafter
    publish(tree, chain, sides, drafted);
}

__global__ void speculative_place_side_columns_kernel(__nv_bfloat16* columns,
                                                      const std::int32_t* lanes,
                                                      const std::int32_t* accepted,
                                                      const std::int32_t* last_columns,
                                                      std::int32_t rows, std::int64_t lane_stride) {
    const int batch = static_cast<int>(blockIdx.y);
    const int row   = blockIdx.x * blockDim.x + threadIdx.x;
    const int to = accepted[batch], from = last_columns[batch];
    if (from == to || row >= rows) { return; }
    __nv_bfloat16* own = columns + lanes[batch] * lane_stride;
    own[static_cast<std::int64_t>(to) * rows + row] =
        own[static_cast<std::int64_t>(from) * rows + row];
}

__global__ void proposal_remap_token_ids_kernel(std::int32_t* proposal_tokens,
                                                std::int32_t proposal_count,
                                                const std::int32_t* id_map, std::int32_t n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= proposal_count) { return; }
    const int idx = proposal_tokens[i];
    if (idx >= 0 && idx < n) { proposal_tokens[i] = id_map[idx]; }
}

template <class Element>
struct SpeculativeFeatureLanes {
    Element* data;
    const std::int32_t* lanes;
    std::int64_t stride;
    int rows;
    int first_block;
};

template <class Element, bool Features = false>
__global__ void speculative_place_scatter_hidden_kernel(
    std::int32_t* ids, Element* hidden, const std::int32_t* accepted,
    const std::int32_t* last_columns, const std::int32_t* destinations, Element* selected,
    Element* store, int rows, int cols, SpeculativeFeatureLanes<Element> features = {}) {
    const int batch = blockIdx.y;
    if constexpr (Features) {
        if (blockIdx.x >= features.first_block) {
            const int row = (blockIdx.x - features.first_block) * blockDim.x + threadIdx.x;
            const int to = accepted[batch], from = last_columns[batch];
            if (row >= features.rows || to == from) return;
            Element* lane = features.data + features.lanes[batch] * features.stride;
            lane[static_cast<std::int64_t>(to) * features.rows + row] =
                lane[static_cast<std::int64_t>(from) * features.rows + row];
            return;
        }
    }
    const int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= rows) return;
    const int to = accepted[batch], from = last_columns[batch], dest = destinations[batch];
    const std::int64_t first = static_cast<std::int64_t>(batch) * cols;
    const std::int64_t slot  = static_cast<std::int64_t>(batch) * rows + row;
    Element value;
    if (to >= 0 && to < cols) {
        const int col = from >= 0 && from < cols ? from : to;
        value         = hidden[(first + col) * rows + row];
        if (col != to) {
            if (row == 0) ids[first + to] = ids[first + col];
            hidden[(first + to) * rows + row] = value;
        }
        selected[slot] = value;
    } else {
        value = selected[slot];
    }
    store[static_cast<std::int64_t>(dest) * rows + row] = value;
}

template <class Element>
__global__ void
speculative_select_scatter_hidden_kernel(const Element* hidden, const std::int32_t* selectors,
                                         const std::int32_t* destinations, Element* selected,
                                         Element* store, int rows, int cols) {
    const SpeculativeHiddenColumns<Element> columns{hidden, selectors, destinations, selected,
                                                    store,  rows,      cols};
    columns.copy(blockIdx.y, blockDim.x * blockIdx.x + threadIdx.x);
}

} // namespace ninferno::ops
