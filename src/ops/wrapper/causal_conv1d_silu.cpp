// ninferno::ops - causal_conv1d wrapper: public api validation and launcher dispatch.
#include "ninferno/ops/causal_conv1d_silu.h"

#include "ops/common/tensor_checks.h"
#include "ops/launcher/causal_conv1d.h" // detail::causal_conv1d_*_launch

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninferno::ops {
namespace {

void require_x_shape(const Tensor& x) {
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("causal_conv1d: x must have shape [C,T]");
    }
    if (x.ne[0] <= 0) { throw std::invalid_argument("causal_conv1d: C must be positive"); }
}

void require_snapshot_x_shape(const Tensor& x) {
    constexpr std::int32_t kMaximumBatch = 8;
    constexpr std::int32_t kMaximumWidth = 16;
    const std::int32_t width             = x.ne[1];
    const std::int32_t batch             = x.ne[2];
    if (x.ne[0] <= 0 || width <= 0 || batch <= 0 || batch > kMaximumBatch || x.ne[3] != 1 ||
        (batch > 1 && width > kMaximumWidth)) {
        throw std::invalid_argument("causal_conv1d: unsupported snapshot [C,W,B] shape");
    }
}

void require_weight_shape(const Tensor& weight, std::int32_t C) {
    if (weight.ne[0] != C || weight.ne[1] != 4 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        throw std::invalid_argument("causal_conv1d: weight must have shape [C,4]");
    }
}

void require_state_shape(const Tensor& conv_state, std::int32_t C) {
    if (conv_state.ne[0] != C || conv_state.ne[1] != 3 || conv_state.ne[2] != 1 ||
        conv_state.ne[3] != 1) {
        throw std::invalid_argument("causal_conv1d: conv_state must have shape [C,3]");
    }
}

void require_snapshot_state_shape(const Tensor& conv_states, std::int32_t C, std::int32_t width,
                                  std::int32_t batch) {
    if (conv_states.ne[0] != C || conv_states.ne[1] != 3 || conv_states.ne[2] < width * batch ||
        conv_states.ne[3] != 1) {
        throw std::invalid_argument(
            "causal_conv1d: conv_states must have shape [C,3,S] with S>=B*W");
    }
}

void require_out_shape(const Tensor& x, const Tensor& out) {
    for (int d = 0; d < 4; ++d) {
        if (out.ne[d] != x.ne[d]) {
            throw std::invalid_argument("causal_conv1d: out shape must match x");
        }
    }
}

void require_selector_shape(const Tensor& selector, std::int32_t batch, const char* label) {
    if (selector.ne[0] != batch || selector.ne[1] != 1 || selector.ne[2] != 1 ||
        selector.ne[3] != 1) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label +
                                    " must have shape [B]");
    }
}

std::int64_t validate_common(const Tensor& x, const Tensor& weight, const Tensor& conv_state,
                             const Tensor& out) {
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 || conv_state.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("causal_conv1d: x/weight/conv_state/out must be BF16");
    }

    const std::int64_t n = numel_allow_zero(x, "causal_conv1d", "x");
    (void)numel_allow_zero(weight, "causal_conv1d", "weight");
    (void)numel_allow_zero(conv_state, "causal_conv1d", "conv_state");
    (void)numel_allow_zero(out, "causal_conv1d", "out");

    require_x_shape(x);
    require_weight_shape(weight, x.ne[0]);
    require_state_shape(conv_state, x.ne[0]);
    require_out_shape(x, out);
    return n;
}

void require_non_empty_accessible(const Tensor& x, const Tensor& weight, const Tensor& conv_state,
                                  const Tensor& out) {
    if (!x.is_contiguous() || !weight.is_contiguous() || !conv_state.is_contiguous() ||
        !out.is_contiguous()) {
        throw std::invalid_argument("causal_conv1d: all tensors must be contiguous");
    }
    if (x.data == nullptr || weight.data == nullptr || conv_state.data == nullptr ||
        out.data == nullptr) {
        throw std::invalid_argument("causal_conv1d: all tensor data pointers must be non-null");
    }
}

void require_metadata_accessible(const Tensor& metadata, const char* label) {
    if (!metadata.is_contiguous()) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label + " must be contiguous");
    }
    if (metadata.data == nullptr) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label +
                                    " data pointer must be non-null");
    }
}

void require_accessible(const Tensor& tensor, const char* label) {
    if (!tensor.is_contiguous()) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label + " must be contiguous");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label +
                                    " data pointer must be non-null");
    }
}

// Any partition of the channels into three even row counts (a pair must not straddle two
// destinations): the kernels read the boundaries at run time.
void require_split_partition(const Tensor& x, const Tensor& out0, const Tensor& out1,
                             const Tensor& out2) {
    if (out0.dtype != DType::BF16 || out1.dtype != DType::BF16 || out2.dtype != DType::BF16) {
        throw std::invalid_argument("causal_conv1d: split destinations must be BF16");
    }
    if (out0.ne[2] != 1 || out0.ne[3] != 1 || out1.ne[2] != 1 || out1.ne[3] != 1 ||
        out2.ne[2] != 1 || out2.ne[3] != 1) {
        throw std::invalid_argument("causal_conv1d: split destinations must be rank-2");
    }
    if (out0.ne[1] != x.ne[1] || out1.ne[1] != x.ne[1] || out2.ne[1] != x.ne[1]) {
        throw std::invalid_argument("causal_conv1d: split destinations must match the x column "
                                    "count");
    }
    if (out0.ne[0] <= 0 || out1.ne[0] <= 0 || out2.ne[0] <= 0 ||
        out0.ne[0] + out1.ne[0] + out2.ne[0] != x.ne[0] || (out0.ne[0] % 2) != 0 ||
        (out1.ne[0] % 2) != 0 || (out2.ne[0] % 2) != 0) {
        throw std::invalid_argument(
            "causal_conv1d: split needs three positive even row counts covering the channels");
    }
}

// The prefill split route reads and writes __nv_bfloat162. The requirement is stated uniformly for
// the entry rather than per route, so a caller does not have to know which route its column count
// selects.
void require_pair_aligned(const Tensor& tensor, const char* label) {
    constexpr std::uintptr_t kPairBytes = 4; // one BF16 pair
    const auto address                  = reinterpret_cast<std::uintptr_t>(tensor.data);
    if ((address & (kPairBytes - 1)) != 0) {
        throw std::invalid_argument(std::string("causal_conv1d: ") + label +
                                    " must be four-byte aligned");
    }
}

// The contract allows the two state arguments to be disjoint or exactly the same storage, and
// nothing in between: every route either reads a state element before publishing it from another
// thread, or declares both pointers restrict.
void require_state_alias_rule(const Tensor& conv_state_in, const Tensor& conv_state_out) {
    if (conv_state_in.data == conv_state_out.data) { return; }
    if (overlaps(conv_state_in, conv_state_out)) {
        throw std::invalid_argument("causal_conv1d: conv_state_in and conv_state_out must be "
                                    "disjoint or exactly the same storage");
    }
}

void require_packed_nonoverlap(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                               const Tensor& conv_state_out, const Tensor& out) {
    const Tensor* const written[2] = {&out, &conv_state_out};
    const Tensor* const others[3]  = {&x, &weight, &conv_state_in};
    for (const Tensor* target : written) {
        for (const Tensor* other : others) {
            // The state pair is governed by require_state_alias_rule, which admits an exact alias.
            if (target == &conv_state_out && other == &conv_state_in) { continue; }
            if (overlaps(*target, *other)) {
                throw std::invalid_argument(
                    "causal_conv1d: out and conv_state_out must not overlap x, weight, or "
                    "conv_state_in");
            }
        }
    }
    if (overlaps(out, conv_state_out)) {
        throw std::invalid_argument("causal_conv1d: out must not overlap conv_state_out");
    }
}

void require_split_nonoverlap(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                              const Tensor& conv_state_out, const Tensor& out0, const Tensor& out1,
                              const Tensor& out2) {
    const Tensor* const writes[4] = {&out0, &out1, &out2, &conv_state_out};
    const Tensor* const others[4] = {&x, &weight, &conv_state_in, &conv_state_out};
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (overlaps(*writes[i], *writes[j])) {
                throw std::invalid_argument(
                    "causal_conv1d: split destinations must not overlap each other");
            }
        }
        for (const Tensor* other : others) {
            // The state pair is governed by require_state_alias_rule, which admits an exact alias.
            if (writes[i] == &conv_state_out && other == &conv_state_in) { continue; }
            if (writes[i] == other) { continue; }
            if (overlaps(*writes[i], *other)) {
                throw std::invalid_argument(
                    "causal_conv1d: split destinations must not overlap x, weight, or the state");
            }
        }
    }
}

} // namespace

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                        Tensor& conv_state_out, Tensor& out, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 ||
        conv_state_in.dtype != DType::BF16 || conv_state_out.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("causal_conv1d: x/weight/conv_state/out must be BF16");
    }

    const std::int64_t n = numel_allow_zero(x, "causal_conv1d", "x");
    (void)numel_allow_zero(weight, "causal_conv1d", "weight");
    (void)numel_allow_zero(conv_state_in, "causal_conv1d", "conv_state_in");
    (void)numel_allow_zero(conv_state_out, "causal_conv1d", "conv_state_out");
    (void)numel_allow_zero(out, "causal_conv1d", "out");

    require_x_shape(x);
    require_weight_shape(weight, x.ne[0]);
    require_state_shape(conv_state_in, x.ne[0]);
    require_state_shape(conv_state_out, x.ne[0]);
    require_out_shape(x, out);
    if (n == 0) { return; }

    require_non_empty_accessible(x, weight, conv_state_in, out);
    if (!conv_state_out.is_contiguous() || conv_state_out.data == nullptr) {
        throw std::invalid_argument(
            "causal_conv1d: conv_state_out must be contiguous and non-null");
    }
    require_state_alias_rule(conv_state_in, conv_state_out);
    require_packed_nonoverlap(x, weight, conv_state_in, conv_state_out, out);
    if (x.ne[1] == 1) {
        detail::causal_conv1d_decode_launch(x, weight, conv_state_in, conv_state_out, out, stream);
    } else if (x.ne[1] <= detail::kCausalConvParallelMaxTokens) {
        detail::causal_conv1d_smallt_launch(x, weight, conv_state_in, conv_state_out, out, stream);
    } else {
        detail::causal_conv1d_prefill_launch(x, weight, conv_state_in, conv_state_out, out, stream);
    }
}

void causal_conv1d_silu_split(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                              Tensor& conv_state_out, Tensor& out0, Tensor& out1, Tensor& out2,
                              cudaStream_t stream) {
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 ||
        conv_state_in.dtype != DType::BF16 || conv_state_out.dtype != DType::BF16) {
        throw std::invalid_argument("causal_conv1d: x/weight/conv_state must be BF16");
    }
    require_x_shape(x);
    require_weight_shape(weight, x.ne[0]);
    require_state_shape(conv_state_in, x.ne[0]);
    require_state_shape(conv_state_out, x.ne[0]);
    require_split_partition(x, out0, out1, out2);

    const std::int64_t n = numel_allow_zero(x, "causal_conv1d", "x");
    (void)numel_allow_zero(weight, "causal_conv1d", "weight");
    (void)numel_allow_zero(conv_state_in, "causal_conv1d", "conv_state_in");
    (void)numel_allow_zero(conv_state_out, "causal_conv1d", "conv_state_out");
    (void)numel_allow_zero(out0, "causal_conv1d", "out0");
    (void)numel_allow_zero(out1, "causal_conv1d", "out1");
    (void)numel_allow_zero(out2, "causal_conv1d", "out2");
    if (n == 0) { return; }

    const std::pair<const Tensor*, const char*> operands[7] = {{&x, "x"},
                                                               {&weight, "weight"},
                                                               {&conv_state_in, "conv_state_in"},
                                                               {&conv_state_out, "conv_state_out"},
                                                               {&out0, "out0"},
                                                               {&out1, "out1"},
                                                               {&out2, "out2"}};
    for (const auto& operand : operands) {
        require_accessible(*operand.first, operand.second);
        require_pair_aligned(*operand.first, operand.second);
    }
    require_state_alias_rule(conv_state_in, conv_state_out);
    require_split_nonoverlap(x, weight, conv_state_in, conv_state_out, out0, out1, out2);

    // A small-T block covers all tokens and one channel tile. Longer calls
    // use prefill, which can publish state in its first four-token tile.
    if (x.ne[1] <= detail::kCausalConvParallelMaxTokens) {
        detail::causal_conv1d_smallt_split_launch(x, weight, conv_state_in, conv_state_out, out0,
                                                  out1, out2, stream);
    } else {
        detail::causal_conv1d_prefill_split_launch(x, weight, conv_state_in, conv_state_out, out0,
                                                   out1, out2, stream);
    }
}

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, Tensor& conv_state, Tensor& out,
                        cudaStream_t stream) {
    const std::int64_t n = validate_common(x, weight, conv_state, out);
    if (n == 0) { return; }

    require_non_empty_accessible(x, weight, conv_state, out);
    require_packed_nonoverlap(x, weight, conv_state, conv_state, out);
    if (x.ne[1] == 1) {
        detail::causal_conv1d_decode_launch(x, weight, conv_state, conv_state, out, stream);
    } else if (x.ne[1] <= detail::kCausalConvParallelMaxTokens) {
        detail::causal_conv1d_smallt_launch(x, weight, conv_state, conv_state, out, stream);
    } else {
        detail::causal_conv1d_prefill_launch(x, weight, conv_state, conv_state, out, stream);
    }
}

void causal_conv1d_silu_snapshot(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                 const Tensor& valid_columns, const Tensor& initial_state_slots,
                                 const Tensor& snapshot_base_slots, Tensor& out,
                                 cudaStream_t stream) {
    const bool masked = valid_columns.data != nullptr;
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 || conv_states.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("causal_conv1d: x/weight/conv_states/out must be BF16");
    }
    if (initial_state_slots.dtype != DType::I32 || snapshot_base_slots.dtype != DType::I32 ||
        (masked && valid_columns.dtype != DType::I32)) {
        throw std::invalid_argument("causal_conv1d: snapshot selectors must be I32");
    }

    const std::int64_t n = numel_allow_zero(x, "causal_conv1d", "x");
    (void)numel_allow_zero(weight, "causal_conv1d", "weight");
    (void)numel_allow_zero(conv_states, "causal_conv1d", "conv_states");
    if (masked) { (void)numel_allow_zero(valid_columns, "causal_conv1d", "valid_columns"); }
    (void)numel_allow_zero(initial_state_slots, "causal_conv1d", "initial_state_slots");
    (void)numel_allow_zero(snapshot_base_slots, "causal_conv1d", "snapshot_base_slots");
    (void)numel_allow_zero(out, "causal_conv1d", "out");

    require_snapshot_x_shape(x);
    const std::int32_t batch = x.ne[2];
    require_weight_shape(weight, x.ne[0]);
    require_snapshot_state_shape(conv_states, x.ne[0], x.ne[1], batch);
    if (masked) { require_selector_shape(valid_columns, batch, "valid_columns"); }
    require_selector_shape(initial_state_slots, batch, "initial_state_slots");
    require_selector_shape(snapshot_base_slots, batch, "snapshot_base_slots");
    require_out_shape(x, out);
    if (n == 0) { return; }

    require_non_empty_accessible(x, weight, conv_states, out);
    if (masked) { require_metadata_accessible(valid_columns, "valid_columns"); }
    require_metadata_accessible(initial_state_slots, "initial_state_slots");
    require_metadata_accessible(snapshot_base_slots, "snapshot_base_slots");
    detail::causal_conv1d_snapshot_launch(x, weight, conv_states, valid_columns,
                                          initial_state_slots, snapshot_base_slots, out, stream);
}

bool try_causal_conv1d_histories(const Tensor& x, const Tensor& weight,
                                 const CausalConvHistoryRows& prompts, Tensor& q, Tensor& k,
                                 Tensor& v, cudaStream_t stream) {
    if (prompts.count < 4 || prompts.count > 8 || x.ne[0] != 8192 || q.ne[0] != 2048 ||
        k.ne[0] != 2048 || v.ne[0] != 4096 || x.dtype != DType::BF16 || weight.dtype != DType::BF16)
        return false;
    int columns  = 0;
    bool capture = false;
    for (int i = 0; i < prompts.count; i++) {
        const auto& row = prompts.rows[i];
        if (row.count < 1 || row.count > 3) return false;
        capture |= row.count > 1;
        for (int j = 0; j < row.count; j++) {
            if (row.lengths[j] < 1 || row.lengths[j] > 32) return false;
            columns += row.lengths[j];
        }
    }
    if (!capture || columns != x.ne[1]) return false;
    require_x_shape(x);
    require_weight_shape(weight, x.ne[0]);
    require_split_partition(x, q, k, v);
    const Tensor* inputs[] = {&x, &weight, &q, &k, &v};
    for (const Tensor* arg : inputs) {
        require_accessible(*arg, "checkpoint operand");
        require_pair_aligned(*arg, "checkpoint operand");
    }
    for (int i = 0; i < prompts.count; i++) {
        const auto& row = prompts.rows[i];
        for (int j = -1; j < row.count; j++) {
            const auto& state = j < 0 ? row.input : row.snapshots[j];
            if (state.dtype != DType::BF16) return false;
            require_state_shape(state, x.ne[0]);
            require_accessible(state, "checkpoint history");
            require_pair_aligned(state, "checkpoint history");
            if (j >= 0) require_split_nonoverlap(x, weight, row.input, state, q, k, v);
        }
    }
    for (int i = 0; i < prompts.count; i++) {
        const auto& row = prompts.rows[i];
        for (int j = 0; j < row.count; j++) {
            const auto& dest = row.snapshots[j];
            for (int u = 0; u < prompts.count; u++) {
                const auto& other = prompts.rows[u];
                if (!(u == i && j == 0 && dest.data == row.input.data) &&
                    overlaps(dest, other.input))
                    return false;
                for (int p = 0; p < other.count; p++)
                    if ((u != i || p != j) && overlaps(dest, other.snapshots[p])) return false;
            }
        }
    }
    detail::causal_conv1d_histories_launch(x, weight, prompts, q, k, v, stream);
    return true;
}

} // namespace ninferno::ops
