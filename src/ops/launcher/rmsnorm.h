#pragma once

// ninferno::ops::detail - private launch prototype for rmsnorm.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

void rmsnorm_offset_store_launch(const Tensor& x, const Tensor& weight, float eps, Tensor& out,
                                 const Tensor& destinations, Tensor& store, cudaStream_t stream);

// heads, groups: the head regroup of the output (groups 0: none; launch_rmsnorm's warp route).
void rmsnorm_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                    const Tensor* z, Tensor& out, std::int32_t multiprocessor_count,
                    std::int32_t heads, std::int32_t groups, cudaStream_t stream,
                    bool sigmoid_gate = false);


enum class RmsTransform { Concat, Dual, Add };

void rmsnorm_transform_launch(RmsTransform mode, const Tensor& x, const Tensor& weight,
                              const Tensor* other, const Tensor* gain, Tensor& out, Tensor* second,
                              float eps, cudaStream_t stream);

void rmsnorm_three_launch(const Tensor (&x)[3], const Tensor (&weight)[3], float eps,
                          Tensor (&out)[3], cudaStream_t stream);

void rmsnorm_sum_launch(const Tensor& x, const Tensor& branch, const Tensor& weight, float eps,
                        Tensor& out, cudaStream_t stream);

} // namespace ninferno::ops::detail
