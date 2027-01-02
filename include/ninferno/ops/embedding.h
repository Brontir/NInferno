#pragma once

#include "core/weight.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops {

/// Short in-place gemma4_ple_inputs with table_rows = embedding(ids, table).
/// IDs and table follow embedding's contract. The projection is BF16 [L*P,T]
/// and must not overlap any other argument. Returns false without launching
/// when the caller must gather and combine in two steps.
bool try_gemma4_ple_lookup(const Tensor& ids, const Weight& table, const Tensor& weight, float eps,
                           float projection_scale, float embedding_scale, float input_scale,
                           Tensor& projection, cudaStream_t stream);

/**
 * Gathers one embedding row per token:
 *
 *   ideal[d,t] = dequantize(table)[ids[t],d].
 *
 * `ids` is contiguous I32 [T], `out` is contiguous BF16 [D,T], and every id is in
 * [0,vocab). `table` has logical shape [vocab,D] and is contiguous BF16, Q6_G64_FP16
 * RowSplit, Q8_G32_FP16 RowSplit, or FP8_E4M3FN_ROW_BF16 RowScale. Dense BF16 values are copied
 * bit-exactly. For quantized tables, the oracle independently decodes each code and multiplies it
 * by the exact stored scale in FP64; the BF16 output is promoted and compared directly with that
 * ideal. Final output storage rounding belongs to the quantized embedding criterion, not the
 * oracle. The registered domains are Q6 `[248320,5120]`, Q8 `[248320,2048]`, `[248320,5120]`,
 * `[262144,2816]` or `[262144,5376]`, and FP8 `[248320,5120]`. Q6/Q8 scales are FP16; FP8 has
 * one BF16 multiplier per row and requires 4-byte-aligned output storage. `out` must not overlap
 * `ids` or any table plane.
 * There is no workspace or persistent state side effect.
 */
void embedding(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream);

/// Text prelude. Write x = BF16(scale * embedding(ids,table)) and
/// out = RMSNorm(x, weight, eps). The two BF16 outputs must not overlap
/// each other or any input. The embedding contract applies to IDs and
/// the table. Returns false without launching for unsupported layouts.
bool try_embedding_norm(const Tensor& ids, const Weight& table, float scale, const Tensor& weight,
                        float eps, Tensor& x, Tensor& out, cudaStream_t stream);

/**
 * Concatenate the token embedding and a carried hidden state in BF16 [2D,T].
 * The ids and table follow embedding. The first D elements are embedding's BF16 result
 * multiplied by finite scale in FP32 and rounded to BF16. The second D are an exact
 * copy of contiguous BF16 hidden [D,T]. The contiguous output must be disjoint from
 * every input. False leaves the output untouched when the layout has no fused route.
 */
bool try_embedding_with_hidden(const Tensor& ids, const Weight& table, const Tensor& hidden,
                               float scale, Tensor& out, cudaStream_t stream);

/// As masked_embedding (full_masked_embedding if full) followed by plain RMSNorm.
/// Keep both disjoint BF16 outputs. Returns false without writing for unsupported layouts.
[[nodiscard]] bool try_masked_embedding_rms(const Tensor& anchors, const Tensor& lengths,
                                            Tensor& valid_columns, std::int32_t mask_id,
                                            const Weight& table, Tensor& ids, Tensor& positions,
                                            Tensor& out, const Tensor& gain, Tensor& normed,
                                            float eps, bool full, cudaStream_t stream);

/**
 * Op: masked_embedding
 *
 * Prepare the same [W,B] I32 IDs and positions as prepare_masked_block, then
 * gather each ID from table into contiguous BF16 out [D,W*B]. The columns
 * after the first have the same mask embedding even past the valid extent.
 * The two input contracts apply, including W=1..16, B=1..8, in-range token
 * IDs and disjoint outputs. The operation has no workspace.
 */
void masked_embedding(const Tensor& anchors, const Tensor& lengths, const Tensor& valid_columns,
                      std::int32_t mask_id, const Weight& table, Tensor& ids, Tensor& positions,
                      Tensor& out, cudaStream_t stream);

/**
 * Op: full_masked_embedding
 *
 * As masked_embedding with every column live. valid_columns is a disjoint
 * output I32 [B] filled with W. Its previous contents are ignored.
 */
void full_masked_embedding(const Tensor& anchors, const Tensor& lengths, Tensor& valid_columns,
                           std::int32_t mask_id, const Weight& table, Tensor& ids,
                           Tensor& positions, Tensor& out, cudaStream_t stream);

/// Gather, normalize two BF16 inputs independently and store [norm(embedding), norm(hidden)]
/// for each token, as embedding followed by try_rmsnorm_concat. IDs obey embedding's contract.
/// Returns false without launching outside the short contiguous case.
[[nodiscard]] bool try_embedding_norm_concat(const Tensor& ids, const Weight& table,
                                             const Tensor& wa, const Tensor& hidden,
                                             const Tensor& wb, float eps, Tensor& out,
                                             cudaStream_t stream);

/// As embedding followed by try_mtp_norm_pack, with (1 + gain) on both inputs.
/// Returns false without launching for unsupported types, sizes and layouts.
[[nodiscard]] bool try_embedding_mtp_pack(const Tensor& ids, const Weight& table, const Tensor& wa,
                                          const Tensor& hidden, const Tensor& wb, float eps,
                                          Tensor& out, cudaStream_t stream);

} // namespace ninferno::ops
