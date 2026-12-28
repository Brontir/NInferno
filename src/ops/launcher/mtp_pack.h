#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

void mtp_pack_fc_input_launch(const Tensor& embedding_norm, const Tensor& hidden_norm, Tensor& out,
                              cudaStream_t stream);

void mtp_split_attn_in_launch(const Tensor& attn_in, Tensor& q, Tensor& k, Tensor& gate, Tensor& v,
                              cudaStream_t stream);

void mtp_tail_launch(const Tensor& residual, const Tensor& hidden, const Tensor& positions,
                     Tensor& last_residual, Tensor& last_hidden, Tensor* last_positions,
                     cudaStream_t stream);

} // namespace ninferno::ops::detail
