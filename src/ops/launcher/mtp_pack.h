#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

bool mtp_residual_norm_launch(Tensor& x, const Tensor& branch, const Tensor& weight, float eps,
                              Tensor& out, cudaStream_t stream);

void mtp_norm_pack_launch(const Tensor& embedding, const Tensor& hidden, const Tensor& e_gain,
                          const Tensor& h_gain, float eps, Tensor& out, cudaStream_t stream);

void mtp_pack_fc_input_launch(const Tensor& embedding_norm, const Tensor& hidden_norm, Tensor& out,
                              cudaStream_t stream);

void mtp_split_attn_in_launch(const Tensor& attn_in, Tensor& q, Tensor& k, Tensor& gate, Tensor& v,
                              cudaStream_t stream);

} // namespace ninferno::ops::detail
