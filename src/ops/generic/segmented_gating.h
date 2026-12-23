#pragma once

// The GDN control's gate kernels (segmented_gating.cu, and the one split in K:
// ops/gdn_gating_proj/bf16/bf16_gdn_norm_gating_split_k.cu), for segmented_gdn_norm_gating_proj.
#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic {

// One control projection's rows for the fused kernel: BF16 rows (scales null), or Q8_G32_FP16
// row-split codes with their FP16 scales, one per 32 values; the row stride is the call's K.
struct GdnControlRows {
    const void* rows   = nullptr;
    const void* scales = nullptr;
};

// The gates from the [a; b] plane of a composed control projection.
void launch_gdn_gating_runtime(const Tensor& ab, const Tensor& A_log, const Tensor& dt_bias,
                               Tensor& g, Tensor& beta, cudaStream_t stream);

// The threads of a CTA of the launch below: one 16-byte load of each weight row per thread covers
// the row, so the call is a single DRAM round trip per CTA and wider CTAs only idle.
[[nodiscard]] constexpr int gdn_norm_gating_simt_threads(std::int32_t d) noexcept {
    return d <= 128 * 8 ? 128 : d <= 256 * 8 ? 256 : 512;
}

// The norm, both control projections and the gates in one launch (a and b of one format), a CTA a
// head and token tile.
void launch_gdn_norm_gating_simt(const Tensor& x, const Tensor& norm_weight, float eps,
                                 const GdnControlRows& a, const GdnControlRows& b,
                                 const Tensor& A_log, const Tensor& dt_bias, Tensor& h, Tensor& g,
                                 Tensor& beta, cudaStream_t stream);
// The same launch split in K, its partial dots in the workspace, and whether the call takes that
// form on the current device (gdn_control_splits).
void launch_gdn_norm_gating_split_k(const Tensor& x, const Tensor& norm_weight, float eps,
                                    const GdnControlRows& a, const GdnControlRows& b,
                                    const Tensor& A_log, const Tensor& dt_bias,
                                    WorkspaceArena& workspace, Tensor& h, Tensor& g, Tensor& beta,
                                    cudaStream_t stream);
[[nodiscard]] std::size_t
gdn_norm_gating_split_k_workspace_bytes(std::int32_t d, std::int32_t heads, std::int32_t tokens);
[[nodiscard]] bool gdn_norm_gating_splits(std::int32_t d, std::int32_t heads, std::int32_t tokens);

} // namespace ninferno::ops::detail::generic
