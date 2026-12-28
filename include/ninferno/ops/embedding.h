#pragma once

#include "core/weight.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops {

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

/**
 * Concatenate the token embedding and a carried hidden state in BF16 [2D,T].
 * The ids and table follow embedding. The first D elements are embedding's BF16 result
 * multiplied by finite scale in FP32 and rounded to BF16. The second D are an exact
 * copy of contiguous BF16 hidden [D,T]. The contiguous output must be disjoint from
 * every input. False leaves the output untouched when the layout has no fused route.
 */
bool try_embedding_with_hidden(const Tensor& ids, const Weight& table, const Tensor& hidden,
                               float scale, Tensor& out, cudaStream_t stream);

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

} // namespace ninferno::ops
