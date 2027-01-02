#pragma once

// Implements: include/ninferno/ops/sampling.h
// Match: contiguous BF16 logits, physical stride >= token domain, and at most
// sixty-four columns on the multi-block route.
// Algorithm assumptions: 256-thread/2-item partial tiles feed bounded top-64
// group merges through caller-owned workspace; unsupported finite geometries
// use the single-block fallback (top-20).

#include "ops/kernel/sampling_device.cuh"

namespace ninferno::ops {

__launch_bounds__(kSamplerBlock) __global__
    void sample_row_kernel(const __nv_bfloat16* logits, std::int32_t* out,
                           const SamplingConfig* configs, const std::int32_t* logical_positions,
                           std::int32_t purpose, std::int32_t token_domain,
                           std::int32_t physical_rows) {
    const int row            = static_cast<int>(blockIdx.x);
    const std::int64_t base  = static_cast<std::int64_t>(row) * physical_rows;
    const int tid            = threadIdx.x;
    const SamplingConfig cfg = configs[row];

    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];
    // The greedy route borrows merge_val as its mask stage; the sampled route merges in it.
    __shared__ __align__(16) float merge_val[kSamplerBlock * kSamplerFastCandidates];
    __shared__ int merge_idx[kSamplerBlock * kSamplerFastCandidates];

    // With penalties and masks disabled this remains the exact raw-logit argmax route.
    if (!(cfg.temperature > 0.0f)) {
        float bv            = -CUDART_INF_F;
        int bi              = INT_MAX;
        const bool adjusted = sampling_adjusts(cfg);
        sampling_acquire_token_mask(cfg);
        if (!adjusted) {
            for (int v = tid; v < token_domain; v += blockDim.x) {
                const float x = __bfloat162float(logits[base + v]);
                if (sampling_better(x, v, bv, bi)) {
                    bv = x;
                    bi = v;
                }
            }
        } else {
            sampling_for_each_token(
                cfg, 0, token_domain, reinterpret_cast<std::uint32_t*>(merge_val),
                kSamplerBlock * kSamplerFastCandidates,
                [&](int v, const std::uint32_t* stage, int stage_first) {
                    const float x = sampling_staged_logit(__bfloat162float(logits[base + v]), v,
                                                          cfg, stage, stage_first);
                    if (sampling_better(x, v, bv, bi)) {
                        bv = x;
                        bi = v;
                    }
                });
        }
        red_val[tid] = bv;
        red_idx[tid] = bi;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s &&
                sampling_better(red_val[tid + s], red_idx[tid + s], red_val[tid], red_idx[tid])) {
                red_val[tid] = red_val[tid + s];
                red_idx[tid] = red_idx[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            out[row] = red_idx[0];
            if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[red_idx[0]], 1); }
        }
        return;
    }

    const int partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const int group_count    = sampler_group_count(partial_blocks);
    // No-op when the scratch/group path owns this shape (see sample_batch_launch).
    if (sampler_multiblock_ok(token_domain, static_cast<int>(gridDim.x), partial_blocks,
                              group_count)) {
        return;
    }
    sampling_acquire_token_mask(cfg);

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;

    if (token_domain <= kSamplerTileItems) {
        sampling_build_truncated_small(logits, base, token_domain, cfg, red_val, red_idx, cand_val,
                                       cand_idx, prob, &n_support);
    } else {
        sampling_build_truncated_block_fast(logits, base, token_domain, cfg, merge_val, merge_idx,
                                            cand_val, cand_idx, prob, &n_support);
    }

    if (tid >= 32) { return; }
    const int rank =
        sampling_draw_rank(cand_idx, prob, n_support, cfg, logical_positions[row], purpose);
    if (tid != 0) { return; }
    const int picked = cand_idx[rank];
    out[row]         = picked;
    if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
}

__launch_bounds__(kSamplerBlock) __global__
    void sampling_partial_topk_kernel(const __nv_bfloat16* logits, const SamplingConfig* cfg_ptr,
                                      std::int32_t token_domain, std::int32_t physical_rows,
                                      SamplingWorkspace workspace) {
    const int col            = static_cast<int>(blockIdx.y);
    const int partial        = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = cfg_ptr[col];
    if (partial == 0 && threadIdx.x == 0) { workspace.group_done[col] = 0; }

    __shared__ SamplingPartialTopKStorage topk_storage;
    __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
    unsigned long long keys[kSamplerItemsPerThread];

    const bool greedy       = !(cfg.temperature > 0.0f);
    const bool adjusted     = sampling_adjusts(cfg);
    const int cap           = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_start    = partial * kSamplerPartialTileItems;
    __shared__ __align__(16) std::uint32_t mask_stage[kSamplerPartialTileItems / 32];
    // A one-candidate column has a single reader in the next launch.
    // Pack the winners at its own row base. Other columns still use
    // partial_stride full lists and never alias this prefix.
    if (!adjusted) {
        unsigned int raw_keys[kSamplerItemsPerThread];
#pragma unroll
        for (int item = 0; item < kSamplerItemsPerThread; ++item) {
            const int local = item * blockDim.x + threadIdx.x;
            const int v     = tile_start + local;
            raw_keys[item]  = 0u;
            if (v < token_domain) {
                // Keep score_id_order_key's NaN-as-minus-infinity rule on the compact key.
                const auto raw    = logits[base + v];
                const auto ranked = (__bfloat16_as_ushort(raw) & 0x7fffu) > 0x7f80u
                                        ? __ushort_as_bfloat16(0xff80u)
                                        : raw;
                raw_keys[item]    = sampling_bf16_tile_sort_key(ranked, local);
            }
        }
        if (cap == 1) {
            const unsigned int best =
                sampling_tile_max(max(raw_keys[0], raw_keys[1]), topk_storage.bf16);
            if (threadIdx.x == 0) {
                const int off = sampling_partial_offset(workspace, col, 0, 0) + partial;
                workspace.partial_keys[off] = sampling_expand_bf16_tile_sort_key(best, tile_start);
            }
            return;
        }
        sampling_store_tile(raw_keys, cap, tile_start, workspace, col, partial, topk_storage.bf16);
        return;
    }
    sampling_acquire_token_mask(cfg);
    const std::uint32_t* stage = nullptr;
    if (cfg.token_mask != nullptr) {
        if (!sampling_stage_tile_mask(cfg, 0, partial, mask_stage)) {
            // Every in-domain score ties at minus infinity. A missing
            // tail id is still padding, strictly below any live key.
            const int rank = threadIdx.x;
            if (rank < cap) {
                const int v   = tile_start + rank;
                const int off = cap == 1 ? sampling_partial_offset(workspace, col, 0, 0) + partial
                                         : sampling_partial_offset(workspace, col, partial, rank);
                workspace.partial_keys[off] =
                    v < token_domain ? sampling_sort_key(-CUDART_INF_F, v) : 0ull;
            }
            return;
        }
        stage = mask_stage;
    }
    if (stage != nullptr && !sampling_has_penalties(cfg)) {
        sampling_store_masked_tile(logits + base, token_domain, tile_start, cap, stage, workspace,
                                   col, partial, true, topk_storage);
        return;
    }
    const auto residue =
        sampling_adjusted_tile_keys(logits + base, token_domain, tile_start, cfg, stage, keys);
    if (cap == 1) {
        unsigned long long best = keys[0];
#pragma unroll
        for (int item = 1; item < kSamplerItemsPerThread; ++item) {
            if (keys[item] > best) { best = keys[item]; }
        }
        best = sampling_tile_max(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            const int off               = sampling_partial_offset(workspace, col, 0, 0) + partial;
            workspace.partial_keys[off] = best;
        }
        return;
    }
    if (sampling_exact_tile(keys, residue, cap, tile_start, workspace, col, partial, topk_storage))
        return;
    sampling_store_tile(keys, cap, tile_start, workspace, col, partial, topk_storage.fp32);
}

// One warp combines a pair of partial lists. Tile capacity in the workspace
// stays fixed, independent of how many threads participate in this launch.
inline constexpr int kSampleMergeThreads = (kSamplerPartialsPerGroup / 2) * 32;

__launch_bounds__(kSampleMergeThreads) __global__ void sampling_group_finalize_sample_kernel(
    std::int32_t* out, const SamplingConfig* cfg_ptr, const std::int32_t* logical_positions,
    std::int32_t purpose, std::int32_t token_domain, std::int32_t partial_blocks,
    std::int32_t group_count, SamplingWorkspace workspace) {
    const int group          = static_cast<int>(blockIdx.x);
    const int col            = static_cast<int>(blockIdx.y);
    const int tid            = threadIdx.x;
    const SamplingConfig cfg = cfg_ptr[col];
    __shared__ SamplingMergeScratch sort_storage;
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int is_last;
    __shared__ unsigned long long greedy_warp_keys[kSampleMergeThreads / 32];
    unsigned long long keys[kSamplerGroupItemsPerThread];

    const bool greedy = !(cfg.temperature > 0.0f);
    const int cap     = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    // The preceding partial launch initializes group_done[col], so caller-owned
    // workspace does not rely on prior contents or a separate memset launch.

    const int group_begin = group * kSamplerPartialsPerGroup;
    int group_partials    = partial_blocks - group_begin;
    if (group_partials < 0) { group_partials = 0; }
    if (group_partials > kSamplerPartialsPerGroup) { group_partials = kSamplerPartialsPerGroup; }

    // Both partial paths already emit only rank zero when the support
    // has size one. Positive-temperature top_k=1 also selects that key
    // deterministically. Drawing from a singleton has no persistent RNG state.
    if (cap == 1) {
        // sampler_multiblock_ok bounds a row to at most 32 groups of 32 partials.
        // The preceding launch published every partial, so no inter-group ticket is needed.
        static_assert(kSamplerPartialsPerGroup * kSamplerPartialsPerGroup <=
                      2 * kSampleMergeThreads);
        if (group != 0) { return; }
        unsigned long long best = 0ull;
        for (int p = tid; p < partial_blocks; p += kSampleMergeThreads) {
            best = max(best,
                       workspace.partial_keys[sampling_partial_offset(workspace, col, 0, 0) + p]);
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            const int picked = sampling_key_index(best);
            out[col]         = picked;
            if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
            workspace.group_done[col] = 0;
        }
        return;
    }

    sampling_merge_ordinary_group(sampling_adjusts(cfg), workspace, col, group_begin,
                                  group_partials, cap, sort_storage, keys);
    sampling_store_group_topk(keys, cap, workspace, col, partial_blocks + group);
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const int done = atomicAdd(&workspace.group_done[col], 1) + 1;
        is_last        = (done == group_count) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) { return; }

    const int position = logical_positions[col];
    sampling_merge_ordinary_group(sampling_adjusts(cfg), workspace, col, partial_blocks,
                                  group_count, cap, sort_storage, keys);
    // The final warp already owns all ranks. Preserve the sequential
    // sum at the split by starting each upper prefix with rank 31's mass.
    static_assert(kSamplerCandidateCap == 64 && kSamplerGroupItemsPerThread == 2);
    if (tid >= 32) return;
    const int lane          = tid;
    constexpr unsigned mask = 0xffffffffu;
    const float inv         = 1.0f / cfg.temperature;
    const float x           = sampling_key_float(keys[0]);
    const float y           = sampling_key_float(keys[1]);
    const float m           = __shfl_sync(mask, x, 0) * inv;
    const float p           = __expf(x * inv - m);
    const float q           = __expf(y * inv - m);
    cand_idx[lane]          = sampling_key_index(keys[0]);
    cand_idx[lane + 32]     = sampling_key_index(keys[1]);
    prob[lane]              = p;
    prob[lane + 32]         = q;
    __syncwarp();

    float lo = 0.0f;
#pragma unroll
    for (int j = 0; j < 31; ++j)
        if (j < lane) lo += prob[j];
    const float left = lo + p;
    float hi         = __shfl_sync(mask, left, 31);
    if (cap > 32) {
#pragma unroll
        for (int j = 0; j < 31; ++j)
            if (j < lane) hi += prob[32 + j];
    }
    const float right  = hi + q;
    const float total  = __shfl_sync(mask, cap > 32 ? right : left, (cap - 1) & 31);
    const float cutoff = cfg.min_p > 0.0f ? cfg.min_p * prob[0] : -1.0f;
    const auto retain  = [&](int rank, float v, float score, float prior) {
        return rank == 0 ||
               (rank < cap && v > -CUDART_INF_F && !(cutoff >= 0.0f && score < cutoff) &&
                !(cfg.top_p < 1.0f && prior >= cfg.top_p * total));
    };
    const int first   = __popc(__ballot_sync(mask, retain(lane, x, p, lo)));
    const int second  = __popc(__ballot_sync(mask, retain(lane + 32, y, q, hi)));
    const int support = first + second;
    const float mass  = __shfl_sync(mask, support > 32 ? right : left, (support - 1) & 31);
    const float scale = 1.0f / mass;
    __syncwarp();
    prob[lane]      = p * scale;
    prob[lane + 32] = q * scale;
    __syncwarp();
    const int rank = sampling_draw_rank(cand_idx, prob, support, cfg, position, purpose);
    if (tid == 0) {
        const int picked = cand_idx[rank];
        out[col]         = picked;
        if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
        workspace.group_done[col] = 0;
    }
}

} // namespace ninferno::ops
