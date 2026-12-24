#pragma once

// ninferno::ops - fused GDN Q/K/V/Z input projections.

#include "core/weight.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "ninferno/ops/gated_delta_net.h"
#include "ninferno/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops {

/**
 * Op: gdn_input_proj
 *
 * Math / indexing:
 *   qkv[:,t] = concat(qk_weight * x[:,t], value_z_weight[0:6144,:] * x[:,t])
 *   z[:,t]   = value_z_weight[6144:12288,:] * x[:,t]
 *
 * Logical shapes:
 *   x [5120,T], qk weight/output rows 4096, value/z rows 6144 each, qkv [10240,T],
 *   z [6144,T]. T may be any positive value. x, qkv, and z are contiguous BF16.
 *   qk_weight is Q4_G64_FP16 RowSplit [4096,5120] and value_z_weight is one
 *   Q5_G64_FP16 RowSplit parent [12288,5120] in [value,z] row order, both with FP16 scales.
 *
 * Numeric:
 *   The oracle exact-decodes both weight parents and evaluates all four logical projections
 *   naively in FP64 from the represented input. The BF16 qkv and z outputs are promoted and
 *   compared directly with those ideal values; final output storage rounding belongs to
 *   GdnInputProj's named A16 criterion, not the oracle. Production routes may choose their
 *   private precision independently; every registered route writes both final allocations.
 *
 * Effects:
 *   Writes the full qkv and z outputs; inputs and outputs must not alias.
 *
 * Workspace:
 *   No transient bytes are required.
 */
void gdn_input_proj(const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight,
                    Tensor& qkv, Tensor& z, cudaStream_t stream);

/**
 * The same projection with call-scoped transient storage sized by
 * gdn_input_proj_pair_workspace_capacity_bytes(): under int8 prefill activations a prefill call
 * computes both parents on int8 activations (the generic path's W4A8 tiers), as linear does for
 * these formats. Without the option the capacity is zero and the call is the one above.
 */
[[nodiscard]] std::size_t gdn_input_proj_pair_workspace_capacity_bytes(std::int32_t min_tokens,
                                                                       std::int32_t max_tokens);

void gdn_input_proj(const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight,
                    Tensor& qkv, Tensor& z, WorkspaceArena& workspace, cudaStream_t stream);

/** The pair projection with optional transient storage (nullptr: the grouped A16 kernels). */
void gdn_input_proj(const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight,
                    Tensor& qkv, Tensor& z, WorkspaceArena* workspace, cudaStream_t stream);

/**
 * Single-parent GDN projection. Registered parent forms are:
 *
 * - Q8_G32_FP16 RowSplit [12288,2048], with stored row counts [2048,2048,4096,4096];
 * - NVFP4 BlockScaleK16M128x4 [16384,5120], with stored row counts [2048,2048,6144,6144].
 * - FP8_E4M3FN_ROW_BF16 RowScale [16384,5120], with stored row counts
 *   [2048,2048,6144,6144].
 *
 * The first three ranges are written contiguously to qkv and the final range is written to z.
 * Q8 uses A16 under A16Only. Under AllowA8 a call of one token may take the generic path's R8 and
 * one inside a prefill (ops::prefill_routes_active) its int8 tiers; every other call keeps the
 * shape's A16 kernels. NVFP4 uses A16 under A16Only. Under AllowA8 (A8 without A4) a call inside a
 * prefill (ops::prefill_routes_active) computes both parts on the generic path's int8 W4A8
 * (activations quantized per 32 values); every other AllowA8 call (decode, speculative verify of
 * any width) keeps the A16 routes. AllowA4 permits private
 * activation quantization at every positive T. FP8 accepts all policies; AllowA8/AllowA4
 * selects A16 through T=7 and private activation quantization followed by A8 Tensor Core
 * contraction at every T>=8. Every route writes the two independent final allocations directly.
 * The complete projection is evaluated against the same exact-decode/naive-FP64 oracle;
 * activation quantization and the production reduction profile are private effects covered by the
 * selected criterion. x, both persistent weight planes, qkv, z, and the live workspace must be
 * mutually non-overlapping.
 *
 * `policy` is what the artifact records for the weight's input (WeightUsePolicy): no overload
 * leaves it out. The caller owns the call-scoped transient storage, sized by
 * gdn_input_proj_workspace_capacity_bytes(); A16 requires zero bytes.
 */
[[nodiscard]] std::size_t
gdn_input_proj_workspace_capacity_bytes(QType parent_qtype, std::int32_t parent_rows,
                                        std::int32_t input_rows, LinearPolicy policy,
                                        std::int32_t min_tokens, std::int32_t max_tokens);

void gdn_input_proj(const Tensor& x, const Weight& query_key_value_z_weight, Tensor& qkv, Tensor& z,
                    LinearPolicy policy, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Returns the transient capacity required by the registered two-parent Q4/Q5 snapshot profile.
 * `batch_size` is exact and the query covers every W in the inclusive width interval. B=1
 * preserves the format-specific fused/composed resolver. B=2..8 uses aggregate
 * projection plus one BF16 [C,B*W] projected plane. The query throws for an unregistered row
 * profile or unsupported B/W domain.
 */
[[nodiscard]] std::size_t gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
    std::int32_t query_rows, std::int32_t key_rows, std::int32_t value_rows,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width);

/**
 * Returns the transient capacity for a registered single-parent snapshot profile: Q8 [12288,2048],
 * NVFP4 or row-scaled FP8 [16384,5120]. `batch_size` is exact and the query covers every W in the
 * inclusive width interval. B=1 preserves the format-specific fused/materialized resolver; B=2..8
 * covers its aggregate projection mechanism plus any projected BF16 plane selected by the
 * complete-Op plan.
 */
[[nodiscard]] std::size_t gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
    QType parent_qtype, std::int32_t parent_rows, std::int32_t input_rows, LinearPolicy policy,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width);

/**
 * Op: gdn_input_proj_conv_snapshot
 *
 * Math / indexing:
 *   For each row b, let p[:,j,b] be the concatenated q/k/value projection of x[:,j,b], while
 *   z[:,j,b] is the independent z projection. Starting from the BF16 width-three history selected
 *   by initial_state_slots[b], evaluate the width-four depthwise convolution over p, apply SiLU,
 *   and publish its channel ranges to query, key, and value. After valid column j, write the new
 *   width-three history to snapshot_base_slots[b]+j. Z bypasses convolution.
 *
 * Logical shapes:
 *   The 27B registered form has x [5120,W,B], Q4 q/k weight [4096,5120], one Q5 value/z parent
 *   [12288,5120], conv_weight [10240,4], conv_states [10240,3,Slots], query/key [2048,W,B],
 *   value/z [6144,W,B], and I32 selectors [B]. B=1 accepts every positive W; B=2..8 accepts
 *   W=1..16. `valid_columns` is empty for a dense invocation or I32 [B] for a mixed-width batch.
 *   A mixed-width invocation has B>=1 and every valid extent lies in [1,W].
 *
 * Numeric:
 *   The oracle exact-decodes packed weights and evaluates projection, convolution, SiLU, z, and
 *   every snapshot value naively in FP64 from represented inputs. BF16 query/key/value/z and
 *   snapshots are promoted and compared directly with those ideal values; their final storage
 *   rounding belongs to the Op's named A16 criterion, not the oracle. Former unfused projection
 *   tensors are not observable cast boundaries; production routes use their natural private
 *   accumulator and staging precision. This two-parent Q4/Q5 form does not quantize activation;
 *   the single-parent policy-bearing form below defines its own permitted compute profiles.
 *
 * Effects:
 *   Each row writes query/key/value through its valid prefix and exact zero to its invalid tail;
 *   z is projected for all B*W safe input columns. A row writes only its valid destination state
 *   prefix. The caller reserves disjoint complete [base,base+W) intervals, prevents one row from
 *   overwriting another row's initial slot, and may overlap a row's own initial slot with its
 *   destination after that initial history has been loaded. Other slots are unchanged. Newly
 *   projected convolution channels remain private to the call while published snapshots are BF16.
 */
void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& qk_weight,
                                  const Weight& value_z_weight, const Tensor& conv_weight,
                                  Tensor& conv_states, const Tensor& valid_columns,
                                  const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, WorkspaceArena& ws,
                                  cudaStream_t stream);

/**
 * Single-parent form of gdn_input_proj_conv_snapshot. Registered parents are Q8_G32_FP16 RowSplit
 * [12288,2048], NVFP4 BlockScaleK16M128x4 [16384,5120], and FP8_E4M3FN_ROW_BF16 RowScale
 * [16384,5120], all in q/k/value/z row order. Q8 projects as gdn_input_proj does under the same
 * policy where the projection runs apart from the convolution (B=2..8, and B=1 from W=17), and in
 * A16 inside the fused kernels of the other widths. NVFP4 uses A16 under A16Only, and under AllowA8
 * except a prefill call of 17 tokens or more, whose projection runs on the generic int8 W4A8
 * (gdn_input_proj); AllowA4 may use A4. FP8 may use A8 under AllowA8/AllowA4. B=1 accepts every
 * positive W for FP8; the batched domain is B=2..8 and W=1..16. Tensor operands, the complete FP8
 * parent, and live workspace must be mutually non-overlapping, except that the read-only
 * initial_state_slots and snapshot_base_slots selectors may alias each other; same-row state-slot
 * overlap remains governed by the snapshot state contract.
 */
void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& query_key_value_z_weight,
                                  const Tensor& conv_weight, Tensor& conv_states,
                                  const Tensor& valid_columns, const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, LinearPolicy policy, WorkspaceArena& ws,
                                  cudaStream_t stream);

/**
 * Returns the transient capacity for the registered Q4/Q5 record-producing profile. `batch_size`
 * is exact, and the inclusive T interval must lie within ReplaySSM's B=1..8, T=2..16 execution
 * domain. The profile requires no transient storage because materialized projection writes
 * directly to caller-owned conv_record.
 */
[[nodiscard]] std::size_t gdn_input_proj_conv_record_workspace_capacity_bytes(
    std::int32_t query_rows, std::int32_t key_rows, std::int32_t value_rows,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width);

/**
 * Returns the transient capacity for a registered single-parent record-producing profile: Q8
 * [12288,2048], NVFP4 or row-scaled FP8 [16384,5120]. Fused and materialized A16 routes require no
 * storage. AllowA4/AllowA8 returns only the activation-quantization workspace selected by this
 * complete-Op route (NVFP4 AllowA8: the int8 W4A8 planes of a call of 17 tokens or more, reserved
 * whether or not the call runs inside a prefill); conv_record is caller-owned.
 */
[[nodiscard]] std::size_t gdn_input_proj_conv_record_workspace_capacity_bytes(
    QType parent_qtype, std::int32_t parent_rows, std::int32_t input_rows, LinearPolicy policy,
    std::int32_t batch_size, std::int32_t min_width, std::int32_t max_width);

/**
 * Op: gdn_input_proj_conv_record
 *
 * For each batch row, evaluates the registered projection, width-four causal convolution, SiLU,
 * and q/k/value/z split from the BF16 history selected by initial_state_slots. It writes each BF16
 * newest history column to conv_record [C,T,B]. Query, key,
 * and value are zero in each row's invalid tail; z is projected for every physical column.
 *
 * The execution domain is B=1..8 and T=2..16. valid_columns is empty for dense input or device
 * I32 [B], with each caller-supplied extent in [1,T]. conv_states is a read-only BF16 [C,3,S]
 * state-pool view, and initial_state_slots contains absolute slots in [0,S). Source state is not
 * modified. Only the valid prefix of conv_record is semantically defined. Outputs and valid
 * record columns are bit-identical to the corresponding snapshot execution from the same initial
 * history, inputs, physical T/B, format and policy; records equal its newest history columns.
 * A private convolution intermediate need not be rounded to BF16 before use.
 *
 * The two-parent form registers Q4 q/k [4096,5120] and the Q5 value/z parent [12288,5120]. All
 * tensor operands, outputs, conv_record, source state, and live workspace must be disjoint.
 */
void gdn_input_proj_conv_record(const Tensor& x, const Weight& qk_weight,
                                const Weight& value_z_weight, const Tensor& conv_weight,
                                const Tensor& conv_states, const Tensor& valid_columns,
                                const Tensor& initial_state_slots, Tensor& conv_record,
                                Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                                WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Single-parent record-producing form. Registered parents are Q8_G32_FP16 [12288,2048], NVFP4
 * [16384,5120], and FP8_E4M3FN_ROW_BF16 [16384,5120]. Q8 projects as gdn_input_proj does under
 * the same policy at B=2..8, and in A16 inside the fused kernel at B=1; NVFP4 uses A16 under
 * A16Only, and under AllowA8 except a prefill call of 17 tokens or more (the
 * generic int8 W4A8, as gdn_input_proj), and may use A4 under AllowA4. FP8 may use A8 under
 * AllowA8/AllowA4. Record and snapshot share arithmetic route selection. Every tensor operand, the
 * complete FP8 parent, and live workspace must be mutually non-overlapping.
 */
void gdn_input_proj_conv_record(const Tensor& x, const Weight& query_key_value_z_weight,
                                const Tensor& conv_weight, const Tensor& conv_states,
                                const Tensor& valid_columns, const Tensor& initial_state_slots,
                                Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                                Tensor& z, LinearPolicy policy, WorkspaceArena& workspace,
                                cudaStream_t stream);

/**
 * Op: gdn_side_columns_conv
 *
 * After a gdn_input_proj_conv_record of the same block: writes query, key and value of the rows'
 * side columns (gated_delta_net.h GdnSideColumns) anew, from the inputs of their paths, the
 * column's own and the last three up to its parent, as conv_record and the initial history hold
 * them. No other column is written. valid_columns is required and counts the side columns.
 */
void gdn_side_columns_conv(const Tensor& conv_record, const Tensor& conv_weight,
                           const Tensor& conv_states, const Tensor& valid_columns,
                           const GdnSideColumns& sides, const Tensor& initial_state_slots,
                           Tensor& query, Tensor& key, Tensor& value, cudaStream_t stream);

} // namespace ninferno::ops
