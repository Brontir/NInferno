#pragma once

#include "core/paged_kv_cache.h"

namespace ninferno::detail {

bool try_copy_kv_page(std::span<const Tensor> planes, PagedKVPlaneOrder order, int source,
                      int destination, cudaStream_t stream);

} // namespace ninferno::detail
