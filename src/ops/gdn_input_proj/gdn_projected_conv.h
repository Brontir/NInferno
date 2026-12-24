#pragma once

#include "core/tensor.h"
#include "ninferno/ops/gated_delta_net.h" // GdnSideColumns

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

void gdn_projected_conv_snapshot_launch(const Tensor& projected, const Tensor& conv_weight,
                                        Tensor& conv_states, const Tensor& valid_columns,
                                        const Tensor& initial_state_slots,
                                        const Tensor& snapshot_base_slots, Tensor& query,
                                        Tensor& key, Tensor& value, cudaStream_t stream);

void gdn_projected_conv_record_launch(const Tensor& conv_record, const Tensor& conv_weight,
                                      const Tensor& conv_states, const Tensor& valid_columns,
                                      const Tensor& initial_state_slots, Tensor& query, Tensor& key,
                                      Tensor& value, cudaStream_t stream);

// The record's convolution with columns beside the chains; `chain_too` false: of those alone.
void gdn_projected_conv_sides_launch(const Tensor& conv_record, const Tensor& conv_weight,
                                     const Tensor& conv_states, const Tensor& valid_columns,
                                     const GdnSideColumns& sides, const Tensor& initial_state_slots,
                                     Tensor& query, Tensor& key, Tensor& value, bool chain_too,
                                     cudaStream_t stream);

} // namespace ninferno::ops::detail
