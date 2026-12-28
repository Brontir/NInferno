#pragma once

#include "core/device.h"
#include "core/tensor.h"

namespace ninferno::ops {

/**
 * Applies split-half NeoX RoPE in place. For pair i in [0,rotary_dim/2), angle phi(i,t), and
 * each head:
 *
 *   ideal[i]              = x[i] * cos(phi) - x[i+R/2] * sin(phi)
 *   ideal[i+rotary_dim/2] = x[i+R/2] * cos(phi) + x[i] * sin(phi).
 *
 * Dimensions [rotary_dim,head_dim) are unchanged. Supported modes are:
 *
 * - Text 1-D: positions I32 [T], either head_dim=256 with even 0<rotary_dim<=256, or the
 *   DFlash full-head domain head_dim=rotary_dim=128; phi=positions[t]*theta^(-2*i/rotary_dim).
 * - Text MRoPE: positions I32 [T,3], head_dim=256, rotary_dim=64; pair i uses axis i%3 with
 *   the same frequency as Text 1-D.
 * - Vision 2-D: positions I32 [T,2], head_dim=rotary_dim=72; pairs 0..17 use axis 0 and pairs
 *   18..35 use axis 1, each with local frequency theta^(-2*(i%18)/36).
 *
 * positions is contiguous and theta is positive and finite. Q/K tensors are BF16
 * [head_dim,heads,T] with positive head counts, contiguous head features and heads, and an optional
 * padded token stride. The registered optimized domains are D256/R64 Text Q/K head geometries
 * 24/4 and 16/2, D128/R128 1-D Text geometry 32/8, plus Vision geometry 16/16. q and k must not
 * overlap one another or positions. The Op mutates only dimensions [0,rotary_dim) of the supplied
 * Q/K tensor storage. The oracle evaluates the rotated dimensions naively in FP64 from the
 * represented inputs. The updated BF16 values are promoted and compared directly with that result;
 * output storage rounding belongs to the Op's numerical criterion, not the oracle. Unrotated
 * dimensions remain bit-exact. Private kernel arithmetic is implementation-defined. The Op uses no
 * workspace or persistent state. `execution` supplies the stream and the selected device's
 * positive physical SM count; the count selects launch geometry, not the transformation.
 */
void rope(const Tensor& positions, int rotary_dim, float theta, Tensor& q, Tensor& k,
          DeviceExecutionView execution);

// Single-tensor form with the same formula and storage contract. The head count comes directly
// from x; Q versus K role does not change the transformation.
void rope(const Tensor& positions, int rotary_dim, float theta, Tensor& x,
          DeviceExecutionView execution);

/**
 * `rope` in its Text modes (positions [T] or MRoPE [T,3], head_dim 256) with explicit
 * frequencies: pair i turns at inverse_frequencies[i] instead of theta^(-2*i/rotary_dim), and
 * both coefficients carry attention_scale:
 *
 *   phi(i,t) = positions[axis(i)][t] * inverse_frequencies[i]
 *   ideal[i] = attention_scale * (x[i] * cos(phi) - x[i+R/2] * sin(phi)), likewise for i+R/2.
 *
 * This is how YaRN context extension rotates (HF's rope_type "yarn": the per-pair frequencies
 * interpolated between the original and the stretched ladder, and the mscale on cos and sin).
 * inverse_frequencies is contiguous device FP32 [rotary_dim/2]; attention_scale is positive and
 * finite. Shapes, storage and the oracle are as for `rope`.
 */
void rope_scaled(const Tensor& positions, int rotary_dim, const Tensor& inverse_frequencies,
                 float attention_scale, Tensor& q, Tensor& k, DeviceExecutionView execution);

// Single-tensor form with the same formula and storage contract.
void rope_scaled(const Tensor& positions, int rotary_dim, const Tensor& inverse_frequencies,
                 float attention_scale, Tensor& x, DeviceExecutionView execution);

/// Add a BF16 bias to packed BF16 [3*D*heads,T] QKV, then rotate the
/// rounded Q/K values on two axes at theta 10000. Position IDs are I32
/// [T,2]. Returns false without launching if the layout is unsupported.
[[nodiscard]] bool try_vision_bias_rope(const Tensor& positions, const Tensor& bias, int head_dim,
                                        Tensor& packed, cudaStream_t stream);

} // namespace ninferno::ops
