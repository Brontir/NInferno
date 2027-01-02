#pragma once

// The Inkling 2 family's own Ops (docs/maintainer/inkling2-model.md). Each states its mathematics
// per token column; the oracles in tests/ops/test_inkling2_*.cpp evaluate it in FP64 from the
// represented inputs. n(x) = x / sqrt(mean(x^2) + 1e-6) over a column.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninferno/ops/gemma4_attention.h"

#include <cuda_runtime.h>

#include <array>
#include <span>
#include <cstddef>
#include <cstdint>

namespace ninferno::ops {

/// The most states one depth mix reads: every residual block of a 24-layer decoder (4 blocks of
/// the prelude and core, 2 of the coda) plus the current stream.
inline constexpr std::int32_t kInkling2MaxMixStates = 12;
/// The most queries one depth mix answers: q, k, v of a full layer, or the loop's four messages.
inline constexpr std::int32_t kInkling2MaxMixQueries = 4;

/**
 * Op: depth mix (llama.cpp inkling2.cpp graph::mix), attention over the depth.
 *
 *   S_s      = n(states[s][:, t])                                for s < count
 *   w_{r,s}  = softmax_s( S_s . query[r, :] / sqrt(H) )
 *   out_r[:, t] = sum_s w_{r,s} S_s                              for r < queries
 *
 * states: `count` contiguous BF16 [H, T] tensors (1 <= count <= kInkling2MaxMixStates), the
 * current stream last by convention (the result does not depend on the order). query: contiguous
 * FP32 [queries, H]. out: `queries` contiguous BF16 [H, T] tensors, disjoint from every state.
 * H a multiple of 8, T >= 1. The softmax and both dot products accumulate in FP32; each output
 * value is rounded to BF16 once.
 */
struct Inkling2MixStates {
    std::array<const void*, kInkling2MaxMixStates> data{};
    std::int32_t count = 0;
};

struct Inkling2MixOutputs {
    std::array<void*, kInkling2MaxMixQueries> data{};
    std::int32_t count = 0;
};

/// The scratch one depth mix of `tokens` tokens takes (its per-chunk sums, FP32).
[[nodiscard]] std::size_t inkling2_depth_mix_scratch_bytes(std::int32_t hidden,
                                                           std::int32_t tokens);

void inkling2_depth_mix(const Inkling2MixStates& states, const Tensor& query, std::int32_t hidden,
                        std::int32_t tokens, const Inkling2MixOutputs& out, const Tensor& scratch,
                        cudaStream_t stream);

/// Independent loop messages and attention inputs, each with the depth-mix
/// contract. All output planes must be disjoint from one another and from
/// both sets of inputs. Both sets of inputs must already be available.
struct Inkling2MixRequest {
    Inkling2MixStates states;
    Tensor query;
    Inkling2MixOutputs out;
};

/// A short pair shares launch grids and uses two independent scratch regions.
/// Returns false without launch when either request needs the general route.
[[nodiscard]] bool try_inkling2_depth_pair(const Inkling2MixRequest& messages,
                                           const Inkling2MixRequest& attention, std::int32_t hidden,
                                           std::int32_t tokens, DeviceArena& work,
                                           cudaStream_t stream);

/**
 * Op: short causal convolution with its state and a residual (graph::convolve).
 *
 * With u[c, -3..-1] the three inputs before this call (the state's) and u[c, t] = x[c, t]:
 *
 *   y[c, t] = (x[c, t] + sum_{k<4} weight[c, k] u[c, t - 3 + k]
 *              + [taps] sum_{lag<4} taps[(c / (C / heads)) * 4 + lag, t] u[c, t - lag]) * scale
 *   scale   = 1 / sqrt(4 * (taps ? 2 : 1) + 1)
 *
 * The state is a ring of the inputs by absolute position: that of position p is in row
 * p % rows. Batch row b's call begins at P = positions[0, b]: it reads the rows of P - 3 .. P - 1
 * and leaves its own inputs behind. With T + 3 <= rows it writes every column's (or the first
 * stored[b]), so a later call may begin behind any of them: a verify whose drafts were not all
 * accepted has nothing to undo. A longer call writes its last three. A row never written is zero.
 *
 * x, out: contiguous BF16 [C, T, B] (out may alias x exactly): B sequences of T tokens each.
 * weight: contiguous FP32 [C, 4]. taps: empty, or contiguous BF16 [heads * 4, T, B] (a dynamic tap
 * per head and token; C % heads == 0). The ring of batch row b is the BF16 [C, rows] plane at
 * state.data + slot_b * state.slot_stride, `stride` values from one position's row to the next,
 * slot_b = state.slots[b] (device I32 [B]; null: b); the batch rows' planes are distinct. T >= 1.
 * With a residual (static taps only), round y to BF16 before adding the
 * contiguous BF16 [C,T,B] residual and rounding the output again.
 */
struct Inkling2ConvState {
    void* data                    = nullptr; // BF16
    std::int64_t stride           = 0;       // values between the rows of two positions, >= C
    std::int32_t rows             = 0;       // positions the ring holds: a power of two, >= 4
    std::int64_t slot_stride      = 0;       // values between two slots' planes
    const std::int32_t* slots     = nullptr;
    const std::int32_t* positions = nullptr; // device I32 [T, B]; read at column 0
    const std::int32_t* stored    = nullptr; // device I32 [B], with T + 3 <= rows; null: all T

    // The same ring's channels from `channel` on.
    [[nodiscard]] Inkling2ConvState from(std::int64_t channel) const noexcept {
        Inkling2ConvState out = *this;
        out.data              = static_cast<unsigned char*>(data) + channel * 2;
        return out;
    }
};

// The fewest rows a ring takes for calls that write each of `columns` columns.
[[nodiscard]] constexpr std::int32_t inkling2_conv_rows(std::int32_t columns) noexcept {
    std::int32_t rows = 4;
    while (rows < columns + 3) { rows *= 2; }
    return rows;
}

// The block-start output can borrow the idle residual plane to
// parallelize over time. Bound both BF16 planes together to 16 MiB.
[[nodiscard]] constexpr bool inkling2_conv_tiles(int channels, int tokens, int batch) noexcept {
    return batch == 1 && tokens >= 512 && channels >= 1024 && channels % 32 == 0 &&
           std::int64_t(tokens) * channels <= 4 * 1024 * 1024;
}

void inkling2_conv(const Tensor& x, const Tensor& weight, const Tensor& taps, std::int32_t heads,
                   const Inkling2ConvState& state, Tensor& out, cudaStream_t stream,
                   const Tensor* residual = nullptr);

struct MoeWeights;
struct MoeConfig;

/// Store an MoE result and apply a static four-tap convolution plus the residual.
/// x and temporary are [H,T*B]. The output and residual are disjoint [H,T,B] planes.
/// A separate combine can keep the intermediate BF16 rows inside its block, so
/// temporary is only scratch and must not be observed.
void inkling2_moe_conv(const Tensor& x, const MoeWeights& weights, const MoeConfig& config,
                       Tensor& temporary, WorkspaceArena& workspace, const Tensor& weight,
                       const Inkling2ConvState& state, const Tensor& residual, Tensor& out,
                       cudaStream_t stream);

/// A complete prompt split by one or two cache captures. Each state
/// names one distinct, preselected ring (data already addresses its
/// selected slot, no slots or stored pointers). Positions follow each
/// other through all pieces. Piece 0 reads its original state and each
/// next piece starts with the entire preceding result, including rows
/// that neither piece updates.
struct Inkling2Capture {
    Inkling2ConvState state;
    std::int32_t columns;
};

/// One static residual convolution on disjoint BF16 [C,T] planes,
/// producing the same history at every cut as serial inkling2_conv
/// calls. On refusal neither output nor any history is written.
[[nodiscard]] bool try_inkling2_capture_conv(const Tensor& x, const Tensor& weight,
                                             const Tensor& residual,
                                             std::span<const Inkling2Capture> cuts, Tensor& out,
                                             cudaStream_t stream);

// Two in-place convolutions with the same shape and tap mode. The K and V
// planes, including their histories, must be disjoint.
void inkling2_conv_pair(Tensor& key, const Tensor& key_weight, const Tensor& key_taps,
                        const Inkling2ConvState& key_state, Tensor& value,
                        const Tensor& value_weight, const Tensor& value_taps,
                        const Inkling2ConvState& value_state, std::int32_t heads,
                        cudaStream_t stream);

/// A single-piece prompt. state covers 2048 consecutive channels
/// per history row, keys first. The position and slot pointers are
/// already those of the prompt. Histories of all prompts are disjoint.
struct Inkling2KvPrompt {
    Inkling2ConvState state;
    std::int32_t columns;
};

/// The paired convolutions of consecutive prompt segments on packed
/// BF16 [1024,sum(columns)] projections, eight heads, no padding.
/// Returns false without writing any output for unsupported groups.
[[nodiscard]] bool try_inkling2_joint_kv(Tensor& key, const Tensor& key_weight,
                                         const Tensor& key_taps, Tensor& value,
                                         const Tensor& value_weight, const Tensor& value_taps,
                                         std::span<const Inkling2KvPrompt> prompts,
                                         cudaStream_t stream);

/**
 * Op: loop controller update (graph::control), the elementwise half after the low-rank pair.
 *
 *   out[:, t] = cur[:, t] - tanh(forget[:, t]) * cur[:, t] + tanh(gain[:, t]) * message[:, t]
 *
 * gain and forget are the controller's two rank-r projections of [n(cur); n(message)]. Every
 * tensor is contiguous BF16 [H, T]; out may alias cur exactly.
 */
void inkling2_control(const Tensor& cur, const Tensor& message, const Tensor& gain,
                      const Tensor& forget, Tensor& out, cudaStream_t stream);

/**
 * Op: [n(a); n(b)] stacked column by column into one [2H, T] input (the controller's pair).
 * a, b contiguous BF16 [H, T]; out contiguous BF16 [2H, T].
 */
void inkling2_norm_pair(const Tensor& a, const Tensor& b, Tensor& out, cudaStream_t stream);

// Project the three independent A16 message pairs on one grid only if all three
// BF16 Store calls select the same supported register MMA schedule. On refusal
// the caller still owns the three ordinary projections.
[[nodiscard]] bool try_inkling2_control_down(const Tensor (&pair)[3],
                                             const Weight* const (&down)[3], Tensor (&out)[3],
                                             DeviceArena& work, cudaStream_t stream);

// Combine two A16 gain/forget projections only when they cover one BF16
// weight parent and use the same register MMA schedule. Returns false when
// the caller should issue the two ordinary projections instead.
[[nodiscard]] bool try_inkling2_control_pair(const Tensor& x, const Weight& a, const Weight& b,
                                             const Weight& pair, Tensor& gain, Tensor& forget,
                                             DeviceArena& work, cudaStream_t stream);

// Three independently packed BF16 pairs with all low-rank inputs ready.
// On refusal the original per-controller pair calls remain available.
struct Inkling2ControlExpansion {
    Tensor x;
    const Weight *gain, *forget, *packed;
    Tensor gain_out, forget_out;
};

[[nodiscard]] bool try_inkling2_control_expand(Inkling2ControlExpansion (&calls)[3],
                                               DeviceArena& work, cudaStream_t stream);

/// A short FFN controller expansion immediately consumed by its state update.
/// The two rounded coefficients stay local. The output is the rounded BF16 state.
/// Use the ordinary pair's two distinct destination buffers as out and scratch
/// to ask the same two projection plans. The scratch contents are unspecified.
[[nodiscard]] bool try_inkling2_control_update(const Tensor& x, const Weight& gain,
                                               const Weight& forget, const Weight& packed,
                                               const Tensor& current, const Tensor& message,
                                               Tensor& out, Tensor& scratch, DeviceArena& work,
                                               cudaStream_t stream);

// A rounded controller update followed by an ordinary weighted RMSNorm.
// Each output must be fresh. Returns false without launching if the geometry,
// alignment or disjointness of one FFN or three attention planes does not fit.
struct Inkling2ControlInput {
    Tensor current, message, gain, forget, weight;
};

[[nodiscard]] bool try_inkling2_control_norm(std::span<const Inkling2ControlInput> inputs,
                                             std::span<Tensor> outputs, float eps,
                                             cudaStream_t stream);

// The three Q/K/V controller inputs [n(cur); n(message)] for a loop visit.
// Inputs are contiguous BF16 [H,T]. Each output is a distinct BF16 [2H,T]
// plane disjoint from all inputs. The fourth message is reserved for the FFN.
void inkling2_message_pairs(const Tensor (&cur)[3], const Tensor (&msg)[4], Tensor (&out)[3],
                            cudaStream_t stream);

// A16 sink projections with few query heads. Return false to keep the
// selected linear path when its K reduction or the layout does not fit.
[[nodiscard]] bool try_inkling2_sink(const Tensor& x, const Weight& w, Tensor& out,
                                     DeviceArena& work, cudaStream_t stream);

/**
 * Op: the attention inputs of one layer visit (the clips, the value norm, the log scaling).
 *
 *   clip(x, c) = c x / max(|x|, c) over each head's row
 *   q[:, h, t] = clip(q_clip[h, :] * q[:, h, t], qk_clip) * tau_t
 *   k[:, g, t] = clip(k[:, g, t], qk_clip)
 *   v[:, g, t] = v[:, g, t] / sqrt(mean_d v^2 + eps)
 *   r[:, h, t] = clip(rel_clip[h, :] * r[:, h, t], rel_clip_value) * tau_t
 *   tau_t      = full ? 1 + alpha ln(max(1, (p_t + 1) / floor)) : 1
 *
 * q: BF16 [D, Hq, T], k and v: BF16 [D, Hkv, T], r: BF16 [Dr, Hq, T], all updated in place;
 * q_clip FP32 [Hq, D], rel_clip FP32 [Hq, Dr]; positions device I32 [T].
 */
struct Inkling2PrepareParams {
    float qk_clip = 0, rel_clip = 0, eps = 0, alpha = 0, floor = 1;
    bool full = false;
    // At D128/Dr16, also append the prepared K/V columns to disjoint BF16
    // planes. The positions and columns are flattened from [row_tokens, B].
    // Same slots, binding, stored counts and caller obligations as gemma4_kv_append.
    const Gemma4KvLayer* append = nullptr;
    std::int32_t row_tokens     = 0;
};

void inkling2_attention_prepare(Tensor& q, Tensor& k, Tensor& v, Tensor& r, const Tensor& q_clip,
                                const Tensor& rel_clip, const Tensor& positions,
                                const Inkling2PrepareParams& params, cudaStream_t stream);

// Prepare D128 Q and Dr16 relative rows in place and append prepared K and V
// directly to params.append (required BF16 planes). K and V stay unchanged.
// Same flattened positions, row_tokens and disjointness as above.
void inkling2_prepare_to_cache(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                               const Tensor& q_clip, const Tensor& rel_clip,
                               const Tensor& positions, const Inkling2PrepareParams& params,
                               cudaStream_t stream);

// One complete prompt piece. As in inkling2_prepare_to_cache, K and V
// remain immutable. Filter their projections into the cache and advance
// both convolution rings. Use the same weights and taps as inkling2_conv_pair.
void inkling2_filter_to_cache(Tensor& q, const Tensor& k, const Tensor& v, Tensor& r,
                              const Tensor& q_clip, const Tensor& rel_clip, const Tensor& positions,
                              const Inkling2PrepareParams& params, const Tensor& key_weight,
                              const Tensor& value_weight, const Tensor& key_taps,
                              const Tensor& value_taps, const Inkling2ConvState& key_state,
                              const Inkling2ConvState& value_state, cudaStream_t stream);

// Static pair followed by attention preparation. Q/K/V/R have the shapes
// above with T*B columns each and distinct storage. The weights and states
// follow inkling2_conv_pair. A false result leaves all planes untouched.
[[nodiscard]] bool try_inkling2_conv_prepare(
    Tensor& q, Tensor& k, Tensor& v, Tensor& r, const Tensor& q_clip, const Tensor& rel_clip,
    const Tensor& positions, const Inkling2PrepareParams& params, std::int32_t tokens,
    const Tensor& key_weight, const Tensor& value_weight, const Inkling2ConvState& key_state,
    const Inkling2ConvState& value_state, cudaStream_t stream);

/**
 * Op: causal attention with a learned relative-position bias and a per-query sink.
 *
 *   s_ij   = q_i . k_j / sqrt(D) + r_i . bias[min(p_i - p_j, extent), :]   (bias row extent = 0)
 *   o_i    = sum_j exp(s_ij) v_j / (exp(sink_i) + sum_j exp(s_ij))
 *
 * (llama.cpp's build_attn_rel_pos folds the bias minus the sink into the mask, which the softmax
 * adds after the scale, beside a zero sink.)
 *
 * over the keys j with 0 <= p_i - p_j (and p_i - p_j < window on a sliding layer, cache.window),
 * for every head h with its key head h / (Hq / Hkv). q: BF16 [D, Hq, T, B] (prepared), r: BF16
 * [Dr, Hq, T, B], sink: BF16 [Hq, T, B], bias: FP32 [extent, Dr], positions: device I32 [T, B],
 * out: BF16 [D, Hq, T, B]. The keys and values are a Gemma4KvLayer's BF16 planes (one ring image
 * per batch row, or the paged pool through block tables; gemma4_attention.h), already holding this
 * call's rows (gemma4_kv_append): batch row b reads its binding cache.rows[b]. D <= 128 (a
 * multiple of 4), Dr <= 32, Hq / Hkv <= 4. A call splits each (key head, column)'s keys over
 * blocks when its columns alone would not fill the GPU; `scratch` (FP32) holds the splits'
 * partials, inkling2_attention_scratch_bytes of them (0: one split, no scratch read). Inside the
 * invariant route profile (ops/prefill_routes.h) every call takes the most splits, 64 columns a
 * launch, so that a token's bytes do not follow the width of its call. Outside it a call of 32
 * tokens a batch row or more, D = 128 and Dr = 16, runs on the tensor cores (from sm_75 on) with
 * the probabilities rounded to BF16; the positions of such a call go up by one.
 */
[[nodiscard]] std::size_t
inkling2_attention_scratch_bytes(std::int32_t q_heads, std::int32_t kv_heads, std::int32_t columns);

// An optional separate contiguous BF16 gate with the shape of out applies
// sigmoid_mul to the rounded context. Omit it to inspect the context itself.
void inkling2_attention(const Tensor& q, const Tensor& r, const Tensor& sink, const Tensor& bias,
                        const Gemma4KvLayer& cache, const Tensor& positions, std::int32_t extent,
                        const Tensor& scratch, Tensor& out, cudaStream_t stream,
                        const Tensor& gate = {});

} // namespace ninferno::ops
