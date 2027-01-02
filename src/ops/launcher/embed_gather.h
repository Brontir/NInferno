#pragma once

// ninferno::ops::detail - private launch prototypes for embedding variants.

#include "core/weight.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

void gemma4_ple_lookup_launch(const Tensor& ids, const Weight& table, const Tensor& weight,
                              float eps, float projection_scale, float embedding_scale,
                              float input_scale, Tensor& projection, cudaStream_t stream);

enum class Q8EmbedRoute {
    Auto,
    Grouped,
    Row,
};

bool embedding_norm_launch(const Tensor& ids, const Weight& table, float scale,
                           const Tensor& weight, float eps, Tensor& x, Tensor& out,
                           cudaStream_t stream);
void embed_with_hidden_launch(const Tensor& ids, const Weight& table, const Tensor& hidden,
                              float scale, Tensor& out, cudaStream_t stream);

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

void embed_norm_concat_launch(const Tensor& ids, const Weight& table, const Tensor& wa,
                              const Tensor& hidden, const Tensor& wb, float eps, Tensor& out,
                              bool offset, cudaStream_t stream);

} // namespace ninferno::ops::detail
