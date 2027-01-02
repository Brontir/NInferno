#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninferno::ops::detail {

void validate_masked_block(const Tensor& anchors, const Tensor& lengths,
                           const Tensor& valid_columns, std::int32_t mask_id, const Tensor& ids,
                           const Tensor& positions);

void masked_rms_launch(const Tensor& anchors, const Tensor& lengths, const Tensor& valid_columns,
                       std::int32_t mask_id, const Weight& table, Tensor& ids, Tensor& positions,
                       Tensor& out, const Tensor& gain, Tensor& normed, float eps, bool full,
                       cudaStream_t stream);

void masked_embedding_dense_launch(const Tensor& anchors, const Tensor& lengths,
                                   const Tensor& valid_columns, std::int32_t mask_id,
                                   const Weight& table, Tensor& ids, Tensor& positions, Tensor& out,
                                   bool full, cudaStream_t stream);

void masked_embedding_quant_launch(const Tensor& anchors, const Tensor& lengths,
                                   const Tensor& valid_columns, std::int32_t mask_id,
                                   const Weight& table, Tensor& ids, Tensor& positions, Tensor& out,
                                   bool full, cudaStream_t stream);

void prepare_masked_block_launch(const Tensor& anchors, const Tensor& lengths,
                                 const Tensor& valid_columns, std::int32_t mask_id, Tensor& ids,
                                 Tensor& positions, std::int32_t block_size, cudaStream_t stream);

} // namespace ninferno::ops::detail
