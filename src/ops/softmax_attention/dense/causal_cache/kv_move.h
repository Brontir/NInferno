#pragma once

#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <span>

namespace ninferno::ops::detail {

void causal_kv_move_launch(std::span<const PagedKVBatchLayerView> layers,
                           const Tensor& kv_table_rows, const Tensor& from, const Tensor& to,
                           cudaStream_t stream);

} // namespace ninferno::ops::detail
