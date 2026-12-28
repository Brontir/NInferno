#pragma once

// ninferno::ops::detail - private launch prototypes for embedding variants.

#include "core/weight.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

enum class Q8EmbedRoute {
    Auto,
    Grouped,
    Row,
};

bool embedding_norm_launch(const Tensor& ids, const Weight& table, float scale,
                           const Tensor& weight, float eps, Tensor& x, Tensor& out,
                           cudaStream_t stream);
void embed_gather_dense_launch(const Tensor& ids, const Tensor& table, Tensor& out,
                               cudaStream_t stream);
void embed_gather_q6_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            cudaStream_t stream);
void embed_gather_q8_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            cudaStream_t stream);
void embed_gather_fp8_launch(const Tensor& ids, const Weight& table, Tensor& out,
                             cudaStream_t stream);
// ggml K-quant tables (the generic projection path's scalar decode).
void embed_gather_generic_launch(const Tensor& ids, const Weight& table, Tensor& out,
                                 cudaStream_t stream);
void embed_gather_q8_2048_launch(const Tensor& ids, const Weight& table, Tensor& out,
                                 Q8EmbedRoute route, cudaStream_t stream);

} // namespace ninferno::ops::detail
