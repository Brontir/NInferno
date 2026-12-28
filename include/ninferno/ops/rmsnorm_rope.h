#pragma once

#include "core/device_class.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops {

/**
 * Apply plain per-head RMSNorm followed by full-head split-half 1-D RoPE in place.
 *
 * The pair profile is q BF16 [128,Hq,W,B], k BF16 [128,Hk,W,B] with (Hq,Hk) = (32,8) or (16,2),
 * q_norm_weight and k_norm_weight BF16 [128], and positions I32 [W,B], with W=2..16 and B=1..8.
 * For each head and
 * physical token, the complete mathematical operation is
 *
 *   inv       = 1 / sqrt(sum_d x[d]^2 / 128 + 1e-6)
 *   n[d]      = x[d] * inv * norm_weight[d]
 *   angle(i)  = position * (1e7)^(-2*i/128), 0<=i<64
 *   out[i]    = n[i]    * cos(angle(i)) - n[i+64] * sin(angle(i))
 *   out[i+64] = n[i+64] * cos(angle(i)) + n[i]    * sin(angle(i)).
 *
 * Normalization and rotation form one semantic operation: there is no observable BF16
 * materialization of n. q and k are completely overwritten in place and must not overlap each
 * other, positions, or either norm weight. Read-only norm weights may overlap each other.
 * positions and weights remain unchanged. All tensors are contiguous and 4-byte aligned. The
 * independent oracle evaluates the complete formula naively in FP64 from the represented BF16
 * inputs; final BF16 outputs are promoted for comparison. Reduction order, coefficient range
 * reduction, and intermediate arithmetic precision are private implementation choices. The Op
 * owns no workspace or persistent state.
 */
void rmsnorm_rope(const Tensor& positions, const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                  Tensor& q, Tensor& k, cudaStream_t stream);

/**
 * Single-K form of the same formula and effects. x is BF16 [128,8,T], norm_weight is BF16 [128],
 * and positions is I32 [T], with T=1..2048. x is completely overwritten in place and must not
 * overlap either read-only input.
 */
void rmsnorm_rope(const Tensor& positions, const Tensor& norm_weight, Tensor& x,
                  cudaStream_t stream);

/**
 * Text form of the same fusion: wider heads, a narrower rotation, and out of place.
 *
 * The profile is q_in BF16 [256,Q,T], k_in BF16 [256,K,T], q_out and k_out of the same shapes as
 * their inputs, q_norm_weight and k_norm_weight BF16 [256], and positions I32 [T], with
 * (Q,K) either (16,2) or (24,4) and T any positive count the launch grid can address. For
 * each head and token,
 *
 *   inv       = 1 / sqrt(sum_d x[d]^2 / 256 + 1e-6)
 *   n[d]      = x[d] * inv * (norm_weight[d] + 1)
 *   angle(i)  = position * (1e7)^(-2*i/64), 0<=i<32
 *   out[i]    = n[i]    * cos(angle(i)) - n[i+32] * sin(angle(i))
 *   out[i+32] = n[i+32] * cos(angle(i)) + n[i]    * sin(angle(i))
 *   out[d]    = n[d]                                for d >= 64.
 *
 * Only the first 64 channels rotate; the remaining 192 carry the normalized value through. The
 * weight enters as a delta around one - the Offset epilogue the text stack normalizes with -
 * unlike the two in-place forms above, which multiply by the stored weight directly. Unlike
 * the in-place forms above, n IS observable at BF16 for d >= 64, and the rotation consumes the
 * BF16 represented n, so the result is bit-identical to rmsnorm(q_in) -> rmsnorm(k_in) ->
 * rope(q_out, k_out) with the Offset epilogue. The outputs must not overlap each other, the
 * inputs, positions, or either norm weight; read-only operands may overlap each other. All
 * tensors are contiguous and 4-byte aligned. The Op owns no workspace or persistent state.
 */
void rmsnorm_rope(const Tensor& positions, const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                  const Tensor& q_in, const Tensor& k_in, Tensor& q_out, Tensor& k_out,
                  cudaStream_t stream);

// The (query, key) head counts the text form above is instantiated for: Qwen3.5's attention
// layers (0.8B/2B 8,2; 4B/9B 16,4; 27B 24,4; 35B 16,2; 122B/397B 32,2).
[[nodiscard]] bool rmsnorm_rope_text_heads(std::int32_t query_heads, std::int32_t key_heads);

// The widest text-form call (tokens) a dispatch should still fuse for one geometry on `device`:
// the launches the fusion saves (three kernels become one: two) against the per-token time it
// loses to the three separate kernels, which each choose their own shape (the launch-amortisation
// law, ops/common/sm_wave_rules.h launch_amortized_tokens: a per-warp latency chain over the
// board's SMs, resident warps and clock). The resident warps are the occupancy of the kernel's
// committed facts (registers, shared memory) on the board's limits; the launch is the generation's
// graph node (core/cost_constants.h launch_node_seconds). One constant is not a fact: the fused
// kernel's chain excess in SM cycles, Fitted and not calibrated (route_cost::kPendingFits). Until
// it is, wherever the generation has no launch node, and wherever the kernel-facts snapshots carry
// no facts of the text kernel (every architecture today), the answer is 256, the width measured on
// the RTX 5090 (the fused form won through it and lost at 1024). A call wider than a graph is
// captured for pays the eager launch, so the bound is understated there. Both forms are the same
// arithmetic bit for bit.
[[nodiscard]] std::int32_t rmsnorm_rope_text_fused_max_tokens(const DeviceClass& device,
                                                              std::int32_t query_heads,
                                                              std::int32_t key_heads);

// Whether a text-form call of `tokens` is within the fused width for this geometry on `device`: the
// geometry is instantiated and tokens <= rmsnorm_rope_text_fused_max_tokens. The model's other
// conditions (RoPE kind, theta, epsilon, head width) stay its own. The dispatch and the fusion-site
// manifest (ops/common/fusion_site_manifest.h) both ask this function.
[[nodiscard]] bool rmsnorm_rope_text_takes_width(const DeviceClass& device,
                                                 std::int32_t query_heads, std::int32_t key_heads,
                                                 std::int32_t tokens);

// MTP packed text projection [Q|K|Gate|V] BF16 [2*256*(QHeads+KHeads),T].
// Normalize and rotate Q/K with the D256 text contract above, copy gate
// and V unchanged. All outputs have their respective [256,heads,T]
// shape and must be fresh. False requests the staged path without writes.
[[nodiscard]] bool try_mtp_unpack_rope(const Tensor& positions, const Tensor& q_norm,
                                       const Tensor& k_norm, const Tensor& packed, Tensor& q,
                                       Tensor& k, Tensor& gate, Tensor& value, cudaStream_t stream);

// Single-plane unit-offset RMSNorm followed by text RoPE. BF16
// [256,heads,T] -> fresh BF16 of the same shape. Gain BF16 [256],
// positions I32 [T] or [T,3] with pair axis i%3. Epsilon 1e-6,
// theta 1e7, rotary width 64. False leaves out untouched.
[[nodiscard]] bool try_mtp_plane_rope(const Tensor& positions, const Tensor& gain,
                                      const Tensor& input, Tensor& out, cudaStream_t stream);

// Same K/V result as extracting [Q|K|Gate|V] and applying
// try_mtp_plane_rope to K, without reading Q or gate. Packed input
// [512*(QHeads+KHeads),T], fresh outputs [256,KHeads,T]. False
// requests the ordinary split without writing.
[[nodiscard]] bool try_mtp_unpack_kv(const Tensor& positions, const Tensor& gain,
                                     const Tensor& packed, Tensor& key, Tensor& value,
                                     cudaStream_t stream);

} // namespace ninferno::ops
