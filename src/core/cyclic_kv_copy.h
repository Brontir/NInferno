#pragma once

#include "core/cyclic_kv_cache.h"

namespace ninferno::detail {

bool try_copy_cyclic_prefix(std::span<const Tensor> keys, std::span<const Tensor> values,
                            std::span<const Tensor> from_keys, std::span<const Tensor> from_values,
                            int source, int destination, std::span<const CyclicKVCache::Box> boxes,
                            cudaStream_t stream);

} // namespace ninferno::detail
