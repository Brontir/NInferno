#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninferno::ops::detail {

void fill_i32_positions_launch(Tensor& positions, std::int32_t start, cudaStream_t stream);
void offset_i32_positions_launch(const Tensor& source, const Tensor& delta, Tensor& destination,
                                 cudaStream_t stream);
void offset_i32_positions_block_launch(const Tensor& source, const Tensor& delta,
                                       Tensor& destination, int block, cudaStream_t stream);
void feed_sampled_tokens_launch(const Tensor& sampled, Tensor& record, Tensor& tokens,
                                Tensor& cache_positions, Tensor& rope_positions,
                                cudaStream_t stream);

void mtp_seed_positions_launch(int first, const Tensor& delta, Tensor& positions, Tensor& rope,
                               Tensor& frontier, cudaStream_t stream);

void prefill_positions_launch(Tensor& positions, Tensor* rope, Tensor* next, Tensor* next_rope,
                              int start, int delta, cudaStream_t stream);

void offset_i32_immediate_launch(const Tensor& source, int delta, Tensor& destination,
                                 cudaStream_t stream);

void mtp_final_ids_launch(const Tensor& current, const Tensor& bonus, Tensor& shifted,
                          cudaStream_t stream);

void prime_session_launch(Tensor& position, Tensor& step, int first, const Tensor* pending,
                          Tensor* emitted, cudaStream_t stream);

} // namespace ninferno::ops::detail
