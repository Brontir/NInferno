#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops {

/// Update x with BF16(x + branch), then write its unit-offset RMSNorm
/// to out. Contiguous BF16 matrices [D,T] and gain [D]. Both destinations
/// must be disjoint from each other and the other inputs. On false no
/// launch or write occurs and the caller must use the two original ops.
[[nodiscard]] bool try_mtp_residual_norm(Tensor& x, const Tensor& branch, const Tensor& weight,
                                         float eps, Tensor& out, cudaStream_t stream);

// On success, pack the unit-offset RMSNorm of embedding and hidden
// directly into the two halves of out. All tensors are contiguous
// BF16. Inputs [D,T], gains [D], output [2D,T]. Requires fresh output
// storage. False leaves out untouched and requests staged execution.
[[nodiscard]] bool try_mtp_norm_pack(const Tensor& embedding, const Tensor& hidden,
                                     const Tensor& e_gain, const Tensor& h_gain, float eps,
                                     Tensor& out, cudaStream_t stream);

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

} // namespace ninferno::ops
