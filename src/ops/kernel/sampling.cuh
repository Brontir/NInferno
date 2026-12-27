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

    if (tid != 0) { return; }
    const int support = n_support;
    const float u     = sampling_uniform(cfg.seed, logical_positions[row], purpose, 0u);
    float acc         = 0.0f;
    int picked        = cand_idx[support - 1];
    for (int j = 0; j < support; ++j) {
        acc += prob[j]; // prob is normalized: goal == u
        if (u < acc) {
            picked = cand_idx[j];
            break;
        }
    }
    out[row] = picked;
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
        if (greedy) {
            const unsigned int best =
                sampling_tile_max(max(raw_keys[0], raw_keys[1]), topk_storage.bf16);
            if (threadIdx.x == 0) {
                const int off               = sampling_partial_offset(workspace, col, partial, 0);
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
        sampling_stage_mask_words(cfg, 0, tile_start, kSamplerPartialTileItems, mask_stage);
        stage = mask_stage;
    }
    sampling_adjusted_tile_keys(logits + base, token_domain, tile_start, cfg, stage, keys);
    if (greedy) {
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
    sampling_store_tile(keys, cap, tile_start, workspace, col, partial, topk_storage.fp32);
}

__launch_bounds__(kSamplerGroupBlock) __global__ void sampling_group_finalize_sample_kernel(
    std::int32_t* out, const SamplingConfig* cfg_ptr, const std::int32_t* logical_positions,
    std::int32_t purpose, std::int32_t token_domain, std::int32_t partial_blocks,
    std::int32_t group_count, SamplingWorkspace workspace) {
    const int group          = static_cast<int>(blockIdx.x);
    const int col            = static_cast<int>(blockIdx.y);
    const int tid            = threadIdx.x;
    const SamplingConfig cfg = cfg_ptr[col];
    __shared__ SamplingMergeScratch sort_storage;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ int is_last;
    __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];
    unsigned long long keys[kSamplerGroupItemsPerThread];

    const bool greedy = !(cfg.temperature > 0.0f);
    const int cap     = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    // The preceding partial launch initializes group_done[col], so caller-owned
    // workspace does not rely on prior contents or a separate memset launch.

    const int group_begin = group * kSamplerPartialsPerGroup;
    int group_partials    = partial_blocks - group_begin;
    if (group_partials < 0) { group_partials = 0; }
    if (group_partials > kSamplerPartialsPerGroup) { group_partials = kSamplerPartialsPerGroup; }

    if (greedy) {
        unsigned long long best = 0ull;
        for (int p = tid; p < group_partials; p += blockDim.x) {
            const int off = sampling_partial_offset(workspace, col, group_begin + p, 0);
            if (workspace.partial_keys[off] > best) { best = workspace.partial_keys[off]; }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            const int out_off = sampling_partial_offset(workspace, col, partial_blocks + group, 0);
            workspace.partial_keys[out_off] = best;
            __threadfence();
            const int done = atomicAdd(&workspace.group_done[col], 1) + 1;
            is_last        = (done == group_count) ? 1 : 0;
        }
        __syncthreads();
        if (!is_last) { return; }

        best = 0ull;
        for (int p = tid; p < group_count; p += blockDim.x) {
            const int off = sampling_partial_offset(workspace, col, partial_blocks + p, 0);
            if (workspace.partial_keys[off] > best) { best = workspace.partial_keys[off]; }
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

    sampling_merge_group(workspace, col, group_begin, group_partials, cap, sort_storage, keys);
    sampling_store_group_topk(keys, cap, workspace, col, partial_blocks + group);
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const int done = atomicAdd(&workspace.group_done[col], 1) + 1;
        is_last        = (done == group_count) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) { return; }

    sampling_merge_group(workspace, col, partial_blocks, group_count, cap, sort_storage, keys);
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int rank = tid + 32 * item;
        if (tid < 32 && rank < cap) {
            cand_val[rank] = sampling_key_float(keys[item]);
            cand_idx[rank] = sampling_key_index(keys[item]);
        }
    }
    __syncthreads();

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
    if (tid == 0) {
        const int support = n_support;
        const float u     = sampling_uniform(cfg.seed, logical_positions[col], purpose, 0u);
        float acc         = 0.0f;
        int picked        = cand_idx[support - 1];
        for (int j = 0; j < support; ++j) {
            acc += prob[j];
            if (u < acc) {
                picked = cand_idx[j];
                break;
            }
        }
        out[col] = picked;
        if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
        workspace.group_done[col] = 0;
    }
}

} // namespace ninferno::ops
