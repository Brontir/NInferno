#pragma once

// ninferno::ops::detail - private launch prototype for sample.

#include "core/tensor.h"
#include "ninferno/ops/sampling.h"

#include <cstdint>

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

void token_logprob_lists_launch(const Tensor& logits, const Tensor& sampled, int domain, int wanted,
                                TokenLogprobs* out, cudaStream_t stream);

void sample_batch_launch(const Tensor& logits, Tensor& out, std::int32_t token_domain,
                         const SamplingConfig* configs, const Tensor& logical_positions,
                         std::int32_t purpose, DeviceSpan workspace, cudaStream_t stream);

void token_logprobs_launch(const Tensor& logits, const Tensor& sampled, std::int32_t token_domain,
                           const SamplingConfig* configs, std::int32_t alternatives,
                           TokenLogprobs* out, cudaStream_t stream);

void token_logprobs_launch(const Tensor& logits, const Tensor& sampled, std::int32_t token_domain,
                           const TokenLogprobWindow& window, TokenLogprobs* out,
                           cudaStream_t stream);

void increment_token_counts_launch(const Tensor& token_ids, Tensor& token_counts,
                                   cudaStream_t stream);

void increment_token_rows_launch(const Tensor& token_ids, Tensor& token_counts,
                                 const TokenCountRows& active, cudaStream_t stream);

[[nodiscard]] std::size_t sampling_workspace_exact_bytes(std::int32_t token_domain,
                                                         std::int32_t columns);

} // namespace ninferno::ops::detail
