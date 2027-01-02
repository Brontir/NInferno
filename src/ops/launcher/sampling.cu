// Implements: include/ninferno/ops/sampling.h
// Match: validated contiguous BF16/I32 tensors and a shared-layout workspace.
// Algorithm assumptions: launcher and kernels use sampler_multiblock_ok() from
// the same layout authority, so exactly one finite route owns each shape.
#include "ops/launcher/sampling.h"

#include "ops/common/math.h"
#include "ops/kernel/sampling.cuh"
#include "ops/kernel/token_logprobs.cuh"
#include "core/device.h"

namespace ninferno::ops::detail {

__global__ void increment_token_counts_kernel(const std::int32_t* token_ids, std::int32_t count,
                                              std::int32_t* token_counts) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) { atomicAdd(&token_counts[token_ids[index]], 1); }
}

__global__ void increment_token_rows_kernel(const int* ids, int stride, int* counts, int domain,
                                            TokenCountRows active) {
    const auto at    = active.entries[blockIdx.y];
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < static_cast<unsigned>(stride)) {
        const int id = ids[static_cast<std::int64_t>(at.row) * stride + i];
        atomicAdd(counts + static_cast<std::int64_t>(at.lane) * domain + id, 1);
    }
}

void increment_token_rows_launch(const Tensor& token_ids, Tensor& token_counts,
                                 const TokenCountRows& active, cudaStream_t stream) {
    const int stride = token_ids.ne[0];
    const int block  = stride <= 32 ? 32 : 256;
    const dim3 grid(1 + (stride - 1) / block, active.count);
    increment_token_rows_kernel<<<grid, block, 0, stream>>>(
        static_cast<const int*>(token_ids.data), stride, static_cast<int*>(token_counts.data),
        token_counts.ne[0], active);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t sampling_workspace_exact_bytes(std::int32_t token_domain, std::int32_t columns) {
    return make_sampling_workspace_layout(token_domain, columns).bytes;
}

void token_logprob_lists_launch(const Tensor& logits, const Tensor& sampled, int domain, int wanted,
                                TokenLogprobs* out, cudaStream_t stream) {
    const int columns = logits.ne[1];
    const auto* x     = static_cast<const __nv_bfloat16*>(logits.data);
    const auto* ids   = static_cast<const int*>(sampled.data);
    auto launch       = [&]<int K, int Groups>() {
        logprob_lists<K, Groups><<<dim3(Groups, columns), kLogprobBlock / Groups, 0, stream>>>(
            x, logits.ne[0], domain, out);
        CUDA_CHECK(cudaGetLastError());
        logprob_finish_lists<K, Groups>
            <<<columns, 32, 0, stream>>>(x, logits.ne[0], domain, ids, wanted, out);
        CUDA_CHECK(cudaGetLastError());
    };
    if (wanted == 2)
        launch.template operator()<2, 8>();
    else
        launch.template operator()<5, 4>();
}

void sample_batch_launch(const Tensor& logits, Tensor& out, std::int32_t token_domain,
                         const SamplingConfig* configs, const Tensor& logical_positions,
                         std::int32_t purpose, DeviceSpan workspace, cudaStream_t stream) {
    const std::int32_t physical_rows     = logits.ne[0];
    const std::int32_t batch             = logits.ne[1];
    const auto* positions                = static_cast<const std::int32_t*>(logical_positions.data);
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, batch);
    if (!layout.multiblock) {
        sample_row_kernel<<<static_cast<unsigned int>(batch), kSamplerBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), static_cast<std::int32_t*>(out.data),
            configs, positions, purpose, token_domain, physical_rows);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(partial_blocks),
                            static_cast<unsigned int>(batch));
    sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), configs, token_domain, physical_rows,
        scratch);
    CUDA_CHECK(cudaGetLastError());
    const dim3 group_grid(static_cast<unsigned int>(groups), static_cast<unsigned int>(batch));
    sampling_group_finalize_sample_kernel<<<group_grid, kSampleMergeThreads, 0, stream>>>(
        static_cast<std::int32_t*>(out.data), configs, positions, purpose, token_domain,
        partial_blocks, groups, scratch);
    CUDA_CHECK(cudaGetLastError());
}

void token_logprobs_launch(const Tensor& logits, const Tensor& sampled, std::int32_t token_domain,
                           const SamplingConfig* configs, std::int32_t alternatives,
                           TokenLogprobs* out, cudaStream_t stream) {
    // A verification request has a host-known count. Device configurations
    // retain the single launch, including rows which request no record.
    if (configs == nullptr && (alternatives == 0 || alternatives == 1) && token_domain >= 65536 &&
        logits.ne[1] <= 16) {
        const int rows = logits.ne[1];
        const auto* x  = static_cast<const __nv_bfloat16*>(logits.data);
        logprob_groups<<<dim3(kLogprobGroups, rows), kLogprobBlock / kLogprobGroups, 0, stream>>>(
            x, logits.ne[0], token_domain, out);
        CUDA_CHECK(cudaGetLastError());
        logprob_join<<<rows, 32, 0, stream>>>(x, logits.ne[0], token_domain,
                                              static_cast<const std::int32_t*>(sampled.data),
                                              alternatives == 1, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    token_logprobs_kernel<<<static_cast<unsigned int>(logits.ne[1]), kLogprobBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), logits.ne[0], token_domain,
        static_cast<const std::int32_t*>(sampled.data), configs, alternatives, out);
    CUDA_CHECK(cudaGetLastError());
}

void token_logprobs_launch(const Tensor& logits, const Tensor& sampled, std::int32_t token_domain,
                           const TokenLogprobWindow& window, TokenLogprobs* out,
                           cudaStream_t stream) {
    const dim3 grid(logits.ne[1] / window.count, window.count);
    token_logprobs_kernel<<<grid, kLogprobBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), logits.ne[0], token_domain,
        static_cast<const std::int32_t*>(sampled.data), nullptr, window, out);
    CUDA_CHECK(cudaGetLastError());
}

void increment_token_counts_launch(const Tensor& token_ids, Tensor& token_counts,
                                   cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int count      = token_ids.ne[0];
    increment_token_counts_kernel<<<div_up(count, kBlock), kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(token_ids.data), count,
        static_cast<std::int32_t*>(token_counts.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
