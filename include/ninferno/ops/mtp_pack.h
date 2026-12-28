#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops {

/**
 * Op: mtp_pack_fc_input
 *
 * Math / indexing:
 *   out[0:D, t] = embedding_norm[:, t]
 *   out[D:2D, t] = hidden_norm[:, t]
 *
 * Logical shapes:
 *   BF16 embedding_norm and hidden_norm [D,T], out [2D,T], contiguous. The registered domains are
 *   D=5120 for Qwen3.6-27B and D=2048 for Qwen3.6-35B-A3B.
 *
 * Numeric:
 *   Exact BF16 element copies; no arithmetic or conversion.
 *
 * Effects:
 *   Writes the full output. Inputs and output must not alias.
 *
 * Workspace:
 *   None. The Op has no persistent state side effect.
 */
void mtp_pack_fc_input(const Tensor& embedding_norm, const Tensor& hidden_norm, Tensor& out,
                       cudaStream_t stream);

/**
 * Op: mtp_split_attn_in
 *
 * Math / indexing:
 *   With Q = D*Hq and KV = D*Hkv rows, each token's rows [0,Q), [Q,Q+KV), [Q+KV,2Q+KV) and
 *   [2Q+KV,2Q+2KV) are copied to flattened Q, K, Gate and V, respectively (27B: D=256, Hq=24,
 *   Hkv=4, 14336 rows).
 *
 * Logical shapes:
 *   attn_in [2*D*(Hq+Hkv),T]; q/gate [D,Hq,T]; k/v [D,Hkv,T], all contiguous BF16.
 *
 * Numeric:
 *   Exact BF16 element copies with only an index remap.
 *
 * Effects:
 *   Writes every output element. Outputs and input must be pairwise non-aliasing.
 *
 * Workspace:
 *   None. The Op has no persistent state side effect.
 */
void mtp_split_attn_in(const Tensor& attn_in, Tensor& q, Tensor& k, Tensor& gate, Tensor& v,
                       cudaStream_t stream);

// Retain the last columns of two contiguous BF16 [D,T] states into
// fresh BF16 [D] buffers before releasing the prompt arena. Copy I32
// positions [T,3] to [1,3] in the same grid. For [T] positions the
// caller uses a view and passes nullptr for last_positions.
void mtp_collect_tail(const Tensor& residual, const Tensor& hidden, const Tensor& positions,
                      Tensor& last_residual, Tensor& last_hidden, Tensor* last_positions,
                      cudaStream_t stream);

} // namespace ninferno::ops
