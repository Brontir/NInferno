#include "models/qwen3_5/program/round_buffers.h"
#include "models/load_options.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ninferno::models::qwen3_5 {
namespace {

constexpr std::size_t kArenaAlign = 256;

TensorRegion add_tensor(LayoutBuilder& builder, DType dtype,
                        std::initializer_list<std::int32_t> shape, const char* label) {
    return builder.add_tensor(dtype, shape, kArenaAlign, label);
}

// A contiguous prefix of `tensor`'s storage viewed with `shape` (at most as many elements).
Tensor prefix_view(const Tensor& tensor, std::initializer_list<std::int32_t> shape) {
    Tensor out(tensor.data, tensor.dtype, shape);
    if (!tensor.is_contiguous() || out.numel() > tensor.numel()) {
        throw std::logic_error("narrowed decode frame exceeds its storage");
    }
    return out;
}

std::int32_t checked_i32(std::uint64_t value, const char* label) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(label);
    }
    return static_cast<std::int32_t>(value);
}

void validate_spec(const RoundStateSpec& spec) {
    if (spec.causal_scoring && (spec.backend != SpeculativeBackend::None ||
                                spec.draft_window != 0 || spec.batch_capacity != 1)) {
        throw std::invalid_argument("scoring controls require one non-speculative sequence");
    }
    if (spec.hidden <= 0) { throw std::invalid_argument("RoundState hidden must be positive"); }
    if (spec.output_rows <= 0) {
        throw std::invalid_argument("RoundState output_rows must be positive");
    }
    if (spec.backend == SpeculativeBackend::Mtp && spec.draft_window == 0) {
        throw std::invalid_argument("RoundState cannot enable MTP with an empty draft window");
    }
    if (spec.backend == SpeculativeBackend::Mtp && spec.draft_window > kMtpDecodeMaximumDrafts) {
        throw std::invalid_argument("RoundState MTP draft window exceeds the decode frame domain");
    }
    if (is_masked_draft_backend(spec.backend) &&
        (spec.draft_window == 0 || spec.draft_window > kDFlashDecodeMaximumDrafts)) {
        throw std::invalid_argument(
            "RoundState DFlash draft window exceeds the decode frame domain");
    }
    if (spec.batch_capacity == 0 || spec.batch_capacity > kMaximumConcurrency) {
        throw std::invalid_argument("RoundState batch capacity must be in [1,8]");
    }
    (void)checked_i32(static_cast<std::uint64_t>(spec.draft_window) + 1ULL,
                      "RoundState draft window exceeds int32");
}

} // namespace

RoundStateLayout begin_round_state_layout(LayoutBuilder& builder, const RoundStateSpec& spec) {
    validate_spec(spec);
    RoundStateLayout layout;
    layout.spec = spec;
    // Every generation engine has the ordinary decode frame: a speculative engine runs its plain
    // rows (a request whose acceptance watchdog tripped) through it.
    if (!spec.causal_scoring) {
        OrdinaryDecodeStateLayout& ordinary = layout.ordinary.emplace();
        ordinary.ingress =
            builder.add(sizeof(OrdinaryDecodeIngress), 256, "ordinary decode ingress");
        ordinary.egress = builder.add(sizeof(OrdinaryDecodeEgress), 256, "ordinary decode egress");
        ordinary.logits = add_tensor(
            builder, DType::BF16,
            {spec.output_rows, checked_i32(spec.batch_capacity, "RoundState batch capacity")},
            "ordinary decode logits");
        ordinary.hidden =
            add_tensor(builder, DType::BF16,
                       {spec.hidden, checked_i32(spec.batch_capacity, "RoundState batch capacity")},
                       "ordinary decode hidden");
    }
    if (!spec.causal_scoring) {
        layout.token    = add_tensor(builder, DType::I32, {1}, "step token");
        layout.pos      = add_tensor(builder, DType::I32, {1}, "step position");
        layout.rope_pos = add_tensor(builder, DType::I32, {1}, "step rope position");
    }
    layout.rope_delta = add_tensor(builder, DType::I32, {1}, "step rope delta");
    if (!spec.causal_scoring) {
        layout.logits = add_tensor(builder, DType::BF16, {spec.output_rows, 1}, "step logits");
    }
    layout.text_kv_table_row = add_tensor(builder, DType::I32, {1}, "step Text KV table row");
    if (!spec.causal_scoring) {
        layout.backend_kv_table_row =
            add_tensor(builder, DType::I32, {1}, "step backend KV table row");
    }
    return layout;
}

OrdinaryDecodeState::OrdinaryDecodeState(DeviceSpan backing,
                                         const OrdinaryDecodeStateLayout& layout,
                                         std::uint32_t batch_capacity) {
    if (batch_capacity == 0 || batch_capacity > kMaximumConcurrency) {
        throw std::invalid_argument("ordinary decode batch capacity must be in [1,8]");
    }
    static_assert(std::is_standard_layout_v<OrdinaryDecodeIngress>);
    static_assert(std::is_standard_layout_v<OrdinaryDecodeEgress>);

    ingress                   = layout.ingress.bind(backing);
    egress                    = layout.egress.bind(backing);
    const auto count          = static_cast<std::int32_t>(batch_capacity);
    const auto ingress_tensor = [&](std::size_t offset, DType dtype) {
        return Tensor(static_cast<unsigned char*>(ingress.data) + offset, dtype, {count});
    };
    tokens          = ingress_tensor(offsetof(OrdinaryDecodeIngress, tokens), DType::I32);
    cache_positions = ingress_tensor(offsetof(OrdinaryDecodeIngress, cache_positions), DType::I32);
    rope_positions  = ingress_tensor(offsetof(OrdinaryDecodeIngress, rope_positions), DType::I32);
    text_kv_table_rows =
        ingress_tensor(offsetof(OrdinaryDecodeIngress, text_kv_table_rows), DType::I32);
    state_source_slots =
        ingress_tensor(offsetof(OrdinaryDecodeIngress, state_source_slots), DType::I32);
    state_destination_slots =
        ingress_tensor(offsetof(OrdinaryDecodeIngress, state_destination_slots), DType::I32);
    sampling = reinterpret_cast<const ops::SamplingConfig*>(
        static_cast<const unsigned char*>(ingress.data) +
        offsetof(OrdinaryDecodeIngress, sampling));
    sampled_tokens = Tensor(static_cast<unsigned char*>(egress.data) +
                                offsetof(OrdinaryDecodeEgress, sampled_tokens),
                            DType::I32, {count});
    step_tokens    = Tensor(static_cast<unsigned char*>(egress.data) +
                                offsetof(OrdinaryDecodeEgress, step_tokens),
                            DType::I32,
                            {static_cast<std::int32_t>(kMaximumConcurrency *
                                                       (kMaximumOrdinaryDecodeSteps - 1U))});
    logprobs       = reinterpret_cast<ops::TokenLogprobs*>(
        static_cast<unsigned char*>(egress.data) + offsetof(OrdinaryDecodeEgress, logprobs));
    logits         = layout.logits.bind(backing);
    hidden         = layout.hidden.bind(backing);
}

void complete_round_state_layout(LayoutBuilder& builder, RoundStateLayout& layout) {
    if (layout.complete) { throw std::logic_error("RoundState layout is already complete"); }
    validate_spec(layout.spec);
    const std::int32_t columns =
        checked_i32(static_cast<std::uint64_t>(layout.spec.draft_window) + 1ULL,
                    "RoundState columns exceed int32");
    const std::int32_t drafts = checked_i32(std::max<std::uint64_t>(1ULL, layout.spec.draft_window),
                                            "RoundState drafts exceed int32");
    const auto i32            = [&](std::int32_t count, const char* label) {
        return add_tensor(builder, DType::I32, {count}, label);
    };
    if (layout.spec.backend == SpeculativeBackend::Mtp) {
        layout.mtp.emplace();
        const auto ar_steps =
            checked_i32(std::max<std::uint64_t>(1ULL, layout.spec.draft_window - 1ULL),
                        "RoundState MTP AR steps exceed int32");
        layout.mtp->position         = i32(1, "MTP prefill autoregressive position");
        layout.mtp->ar_hidden        = add_tensor(builder, DType::BF16, {layout.spec.hidden, 1},
                                                  "MTP prefill autoregressive hidden");
        layout.mtp->draft_tokens     = i32(drafts, "MTP prefill draft tokens");
        layout.mtp->target_input_ids = i32(columns, "MTP prefill target input ids");
        layout.mtp->target_positions = i32(columns, "MTP prefill target positions");

        layout.mtp_decode.emplace();
        MtpDecodeStateLayout& decode = *layout.mtp_decode;
        decode.ingress = builder.add(sizeof(MtpDecodeIngress), kArenaAlign, "MTP decode ingress");
        decode.egress  = builder.add(sizeof(MtpDecodeEgress), kArenaAlign, "MTP decode egress");
        const auto batch =
            checked_i32(layout.spec.batch_capacity, "RoundState MTP batch capacity exceeds int32");
        decode.verify_ids =
            add_tensor(builder, DType::I32, {columns, batch}, "MTP decode verify ids");
        decode.target_positions =
            add_tensor(builder, DType::I32, {columns, batch}, "MTP decode target positions");
        decode.target_argmax =
            add_tensor(builder, DType::I32, {columns, batch}, "MTP decode target argmax");
        decode.target_logits =
            add_tensor(builder, DType::BF16, {layout.spec.output_rows, columns, batch},
                       "MTP decode target logits");
        decode.target_hidden = add_tensor(
            builder, DType::BF16, {layout.spec.hidden, columns, batch}, "MTP decode target hidden");
        decode.target_continuation_hidden =
            add_tensor(builder, DType::BF16, {layout.spec.hidden, batch},
                       "MTP decode target continuation hidden");
        decode.proposal_logits = add_tensor(builder, DType::BF16, {layout.spec.output_rows, batch},
                                            "MTP decode proposal logits");
        decode.alignment_ids =
            add_tensor(builder, DType::I32, {columns, batch}, "MTP decode alignment ids");
        decode.alignment_hidden =
            add_tensor(builder, DType::BF16, {layout.spec.hidden, columns, batch},
                       "MTP decode alignment hidden");
        decode.ar_hidden = add_tensor(builder, DType::BF16, {layout.spec.hidden, batch},
                                      "MTP decode autoregressive hidden");
        decode.next_hidden =
            add_tensor(builder, DType::BF16, {layout.spec.hidden, batch}, "MTP decode next hidden");
        decode.ar_positions      = add_tensor(builder, DType::I32, {batch, ar_steps},
                                              "MTP decode autoregressive positions");
        decode.ar_rope_positions = add_tensor(builder, DType::I32, {batch, ar_steps},
                                              "MTP decode autoregressive rope positions");
        decode.ar_valid_columns  = add_tensor(builder, DType::I32, {batch, ar_steps},
                                              "MTP decode autoregressive valid columns");
    }
    if (is_masked_draft_backend(layout.spec.backend)) {
        DFlashPrefillStateLayout& prefill = layout.dflash_prefill.emplace();
        prefill.ingress =
            builder.add(sizeof(DFlashPrefillIngress), kArenaAlign, "DFlash prefill ingress");
        prefill.local_append_count      = i32(1, "DFlash prefill local append count");
        DFlashDecodeStateLayout& decode = layout.dflash_decode.emplace();
        decode.ingress =
            builder.add(sizeof(DFlashDecodeIngress), kArenaAlign, "DFlash decode ingress");
        decode.egress =
            builder.add(sizeof(DFlashDecodeEgress), kArenaAlign, "DFlash decode egress");
        const auto batch = checked_i32(layout.spec.batch_capacity,
                                       "RoundState DFlash batch capacity exceeds int32");
        decode.proposal_ids =
            add_tensor(builder, DType::I32, {columns, batch}, "DFlash proposal ids");
        decode.proposal_positions =
            add_tensor(builder, DType::I32, {columns, batch}, "DFlash proposal positions");
        decode.verify_positions =
            add_tensor(builder, DType::I32, {columns, batch}, "target verify cache positions");
        decode.verify_places =
            add_tensor(builder, DType::I32, {columns, batch}, "target verify places");
        decode.verify_drafts =
            add_tensor(builder, DType::I32, {columns - 1, batch}, "target verify drafts");
        decode.chain_columns =
            add_tensor(builder, DType::I32, {batch}, "target verify chain columns");
        if (layout.spec.backend == SpeculativeBackend::DFlash2) {
            decode.candidate_ids =
                add_tensor(builder, DType::I32, {16, columns - 1, batch}, "DFlash2 candidate ids");
            decode.proposal_q = add_tensor(builder, DType::FP32, {16, columns - 1, batch},
                                           "DFlash2 sampled proposal q");
        }
        decode.append_positions =
            add_tensor(builder, DType::I32, {columns, batch}, "DFlash append positions");
        decode.append_counts = add_tensor(builder, DType::I32, {batch}, "DFlash append counts");
        decode.draft_tokens =
            add_tensor(builder, DType::I32, {columns - 1, batch}, "DFlash proposal draft tokens");
        decode.verify_ids =
            add_tensor(builder, DType::I32, {columns, batch}, "DFlash target verify ids");
        decode.target_argmax =
            add_tensor(builder, DType::I32, {columns, batch}, "DFlash target argmax");
        decode.target_logits =
            add_tensor(builder, DType::BF16, {layout.spec.output_rows, columns, batch},
                       "DFlash target logits");
        decode.target_hidden = add_tensor(
            builder, DType::BF16, {layout.spec.hidden, columns, batch}, "DFlash target hidden");
        decode.target_continuation_hidden = add_tensor(
            builder, DType::BF16, {layout.spec.hidden, batch}, "DFlash target continuation hidden");
    }
    if (!layout.spec.causal_scoring) {
        layout.token_logprobs =
            builder.add(sizeof(ops::TokenLogprobs), 256, "step token logprobs");
    }
    layout.complete = true;
}

MtpPrefillState::MtpPrefillState(DeviceSpan backing, const MtpPrefillStateLayout& layout)
    : position(layout.position.bind(backing)), ar_hidden(layout.ar_hidden.bind(backing)),
      draft_tokens(layout.draft_tokens.bind(backing)),
      target_input_ids(layout.target_input_ids.bind(backing)),
      target_positions(layout.target_positions.bind(backing)) {}

DFlashPrefillState::DFlashPrefillState(DeviceSpan backing, const DFlashPrefillStateLayout& layout)
    : ingress(layout.ingress.bind(backing)),
      local_append_count(layout.local_append_count.bind(backing)) {
    static_assert(std::is_standard_layout_v<DFlashPrefillIngress>);
    const auto scalar = [&](std::size_t offset) {
        return Tensor(static_cast<unsigned char*>(ingress.data) + offset, DType::I32, {1});
    };
    append_count           = scalar(offsetof(DFlashPrefillIngress, append_count));
    state_destination_slot = scalar(offsetof(DFlashPrefillIngress, state_destination_slot));
    full_kv_table_row      = scalar(offsetof(DFlashPrefillIngress, full_kv_table_row));
}

MtpDecodeState::MtpDecodeState(DeviceSpan backing, const MtpDecodeStateLayout& layout,
                               std::uint32_t batch_capacity, std::uint32_t draft_window) {
    if (batch_capacity == 0 || batch_capacity > kMaximumConcurrency || draft_window == 0 ||
        draft_window > kMtpDecodeMaximumDrafts) {
        throw std::invalid_argument("MTP decode state dimensions are outside the supported domain");
    }
    static_assert(std::is_standard_layout_v<MtpDecodeIngress>);
    static_assert(std::is_standard_layout_v<MtpDecodeEgress>);
    const auto batch          = static_cast<std::int32_t>(batch_capacity);
    const auto drafts         = static_cast<std::int32_t>(draft_window);
    const auto width          = drafts + 1;
    const auto steps          = std::max(drafts - 1, 1);
    ingress                   = layout.ingress.bind(backing);
    egress                    = layout.egress.bind(backing);
    const auto ingress_tensor = [&](std::size_t offset, DType dtype,
                                    std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<unsigned char*>(ingress.data) + offset, dtype, shape);
    };
    const auto egress_tensor = [&](std::size_t offset, DType dtype,
                                   std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<unsigned char*>(egress.data) + offset, dtype, shape);
    };
    anchors = ingress_tensor(offsetof(MtpDecodeIngress, anchors), DType::I32, {batch});
    base_frontiers =
        ingress_tensor(offsetof(MtpDecodeIngress, base_frontiers), DType::I32, {batch});
    remaining_budgets =
        ingress_tensor(offsetof(MtpDecodeIngress, remaining_budgets), DType::I32, {batch});
    current_extents =
        ingress_tensor(offsetof(MtpDecodeIngress, current_extents), DType::I32, {batch});
    verify_extents =
        ingress_tensor(offsetof(MtpDecodeIngress, verify_extents), DType::I32, {batch});
    target_valid_columns =
        ingress_tensor(offsetof(MtpDecodeIngress, target_valid_columns), DType::I32, {batch});
    current_drafts =
        ingress_tensor(offsetof(MtpDecodeIngress, current_drafts), DType::I32, {drafts, batch});
    target_rope_positions = ingress_tensor(offsetof(MtpDecodeIngress, target_rope_positions),
                                           DType::I32, {width, batch});
    target_places =
        ingress_tensor(offsetof(MtpDecodeIngress, target_places), DType::I32, {width, batch});
    chain_columns = ingress_tensor(offsetof(MtpDecodeIngress, chain_columns), DType::I32, {batch});
    text_kv_table_rows =
        ingress_tensor(offsetof(MtpDecodeIngress, text_kv_table_rows), DType::I32, {batch});
    mtp_kv_table_rows =
        ingress_tensor(offsetof(MtpDecodeIngress, mtp_kv_table_rows), DType::I32, {batch});
    state_source_slots =
        ingress_tensor(offsetof(MtpDecodeIngress, state_source_slots), DType::I32, {batch});
    state_destination_slots =
        ingress_tensor(offsetof(MtpDecodeIngress, state_destination_slots), DType::I32, {batch});
    rope_deltas = ingress_tensor(offsetof(MtpDecodeIngress, rope_deltas), DType::I32, {batch});
    sampling    = reinterpret_cast<const ops::SamplingConfig*>(
        static_cast<const unsigned char*>(ingress.data) + offsetof(MtpDecodeIngress, sampling));

    licensed_tokens =
        egress_tensor(offsetof(MtpDecodeEgress, licensed_tokens), DType::I32, {width, batch});
    licensed_counts =
        egress_tensor(offsetof(MtpDecodeEgress, licensed_counts), DType::I32, {batch});
    accepted_drafts =
        egress_tensor(offsetof(MtpDecodeEgress, accepted_drafts), DType::I32, {batch});
    next_drafts =
        egress_tensor(offsetof(MtpDecodeEgress, next_drafts), DType::I32, {batch, drafts});
    next_extents     = egress_tensor(offsetof(MtpDecodeEgress, next_extents), DType::I32, {batch});
    last_columns     = egress_tensor(offsetof(MtpDecodeEgress, last_columns), DType::I32, {batch});
    moved_from       = egress_tensor(offsetof(MtpDecodeEgress, moved_from), DType::I32, {batch});
    moved_to         = egress_tensor(offsetof(MtpDecodeEgress, moved_to), DType::I32, {batch});
    choices_arrived =
        egress_tensor(offsetof(MtpDecodeEgress, choices_arrived), DType::I32, {batch});
    constexpr auto choices = static_cast<std::int32_t>(detail::kDraftStepChoices);
    next_choices           = egress_tensor(offsetof(MtpDecodeEgress, next_choices), DType::I32,
                                           {choices, batch, drafts});
    next_probabilities = egress_tensor(offsetof(MtpDecodeEgress, next_probabilities), DType::FP32,
                                       {choices, batch, drafts});
    verify_ids       = layout.verify_ids.bind(backing);
    target_positions = layout.target_positions.bind(backing);
    target_argmax    = layout.target_argmax.bind(backing);
    target_logits    = layout.target_logits.bind(backing);
    target_hidden    = layout.target_hidden.bind(backing);
    target_continuation_hidden = layout.target_continuation_hidden.bind(backing);
    proposal_logits            = layout.proposal_logits.bind(backing);
    alignment_ids              = layout.alignment_ids.bind(backing);
    alignment_hidden           = layout.alignment_hidden.bind(backing);
    ar_hidden                  = layout.ar_hidden.bind(backing);
    next_hidden                = layout.next_hidden.bind(backing);
    ar_positions               = layout.ar_positions.bind(backing);
    ar_rope_positions          = layout.ar_rope_positions.bind(backing);
    ar_valid_columns           = layout.ar_valid_columns.bind(backing);
    if (ar_positions.ne[0] != batch || ar_positions.ne[1] != steps) {
        throw std::logic_error("MTP decode AR layout does not match its configured dimensions");
    }
}

DFlashDecodeState::DFlashDecodeState(DeviceSpan backing, const DFlashDecodeStateLayout& layout,
                                     std::uint32_t batch_capacity, std::uint32_t draft_window) {
    if (batch_capacity == 0 || batch_capacity > kMaximumConcurrency || draft_window == 0 ||
        draft_window > kDFlashDecodeMaximumDrafts) {
        throw std::invalid_argument(
            "DFlash decode state dimensions are outside the supported domain");
    }
    static_assert(std::is_standard_layout_v<DFlashDecodeIngress>);
    static_assert(std::is_standard_layout_v<DFlashDecodeEgress>);
    const auto batch          = static_cast<std::int32_t>(batch_capacity);
    const auto drafts         = static_cast<std::int32_t>(draft_window);
    const auto width          = drafts + 1;
    ingress                   = layout.ingress.bind(backing);
    egress                    = layout.egress.bind(backing);
    const auto ingress_tensor = [&](std::size_t offset, DType dtype,
                                    std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<unsigned char*>(ingress.data) + offset, dtype, shape);
    };
    const auto egress_tensor = [&](std::size_t offset, DType dtype,
                                   std::initializer_list<std::int32_t> shape) {
        return Tensor(static_cast<unsigned char*>(egress.data) + offset, dtype, shape);
    };
    anchors = ingress_tensor(offsetof(DFlashDecodeIngress, anchors), DType::I32, {batch});
    execution_frontiers =
        ingress_tensor(offsetof(DFlashDecodeIngress, execution_frontiers), DType::I32, {batch});
    context_frontiers =
        ingress_tensor(offsetof(DFlashDecodeIngress, context_frontiers), DType::I32, {batch});
    proposal_extents =
        ingress_tensor(offsetof(DFlashDecodeIngress, proposal_extents), DType::I32, {batch});
    target_valid_columns =
        ingress_tensor(offsetof(DFlashDecodeIngress, target_valid_columns), DType::I32, {batch});
    proposal_valid_columns =
        ingress_tensor(offsetof(DFlashDecodeIngress, proposal_valid_columns), DType::I32, {batch});
    draft_room   = ingress_tensor(offsetof(DFlashDecodeIngress, draft_room), DType::I32, {batch});
    whole_chains = ingress_tensor(offsetof(DFlashDecodeIngress, whole_chains), DType::I32, {batch});
    verify_positions = layout.verify_positions.bind(backing);
    verify_places    = layout.verify_places.bind(backing);
    verify_drafts    = layout.verify_drafts.bind(backing);
    chain_columns    = layout.chain_columns.bind(backing);
    if (layout.candidate_ids) { candidate_ids = layout.candidate_ids->bind(backing); }
    if (layout.proposal_q) { proposal_q = layout.proposal_q->bind(backing); }
    target_rope_positions = ingress_tensor(offsetof(DFlashDecodeIngress, target_rope_positions),
                                           DType::I32, {width, batch});
    text_kv_table_rows =
        ingress_tensor(offsetof(DFlashDecodeIngress, text_kv_table_rows), DType::I32, {batch});
    dflash_kv_table_rows =
        ingress_tensor(offsetof(DFlashDecodeIngress, dflash_kv_table_rows), DType::I32, {batch});
    active_lanes = ingress_tensor(offsetof(DFlashDecodeIngress, active_lanes), DType::I32, {batch});
    state_source_slots =
        ingress_tensor(offsetof(DFlashDecodeIngress, state_source_slots), DType::I32, {batch});
    state_destination_slots =
        ingress_tensor(offsetof(DFlashDecodeIngress, state_destination_slots), DType::I32, {batch});
    sampling = reinterpret_cast<const ops::SamplingConfig*>(
        static_cast<const unsigned char*>(ingress.data) + offsetof(DFlashDecodeIngress, sampling));
    licensed_tokens =
        egress_tensor(offsetof(DFlashDecodeEgress, licensed_tokens), DType::I32, {width, batch});
    licensed_counts =
        egress_tensor(offsetof(DFlashDecodeEgress, licensed_counts), DType::I32, {batch});
    accepted_drafts =
        egress_tensor(offsetof(DFlashDecodeEgress, accepted_drafts), DType::I32, {batch});
    chain_extents = egress_tensor(offsetof(DFlashDecodeEgress, chain_extents), DType::I32, {batch});
    verified_columns =
        egress_tensor(offsetof(DFlashDecodeEgress, valid_columns), DType::I32, {batch});
    last_columns = egress_tensor(offsetof(DFlashDecodeEgress, last_columns), DType::I32, {batch});
    moved_from   = egress_tensor(offsetof(DFlashDecodeEgress, moved_from), DType::I32, {batch});
    moved_to     = egress_tensor(offsetof(DFlashDecodeEgress, moved_to), DType::I32, {batch});
    proposal_ids               = layout.proposal_ids.bind(backing);
    proposal_positions         = layout.proposal_positions.bind(backing);
    append_positions           = layout.append_positions.bind(backing);
    append_counts              = layout.append_counts.bind(backing);
    draft_tokens               = layout.draft_tokens.bind(backing);
    verify_ids                 = layout.verify_ids.bind(backing);
    target_argmax              = layout.target_argmax.bind(backing);
    target_logits              = layout.target_logits.bind(backing);
    target_hidden              = layout.target_hidden.bind(backing);
    target_continuation_hidden = layout.target_continuation_hidden.bind(backing);
}

MtpDecodeState MtpDecodeState::narrowed(std::uint32_t draft_window) const {
    const std::int32_t batch = anchors.ne[0];
    if (draft_window == 0 || static_cast<std::int32_t>(draft_window) > current_drafts.ne[0]) {
        throw std::invalid_argument("MTP decode frame cannot widen");
    }
    const auto drafts = static_cast<std::int32_t>(draft_window);
    const auto width  = drafts + 1;
    const auto steps  = std::max(drafts - 1, 1);
    MtpDecodeState out    = *this;
    out.current_drafts        = prefix_view(current_drafts, {drafts, batch});
    out.target_rope_positions = prefix_view(target_rope_positions, {width, batch});
    out.target_places         = prefix_view(target_places, {width, batch});
    out.licensed_tokens       = prefix_view(licensed_tokens, {width, batch});
    // Step-major [batch, drafts]: the narrower window keeps the first steps.
    out.next_drafts        = prefix_view(next_drafts, {batch, drafts});
    out.next_choices       = prefix_view(next_choices, {next_choices.ne[0], batch, drafts});
    out.next_probabilities = prefix_view(next_probabilities, {next_choices.ne[0], batch, drafts});
    out.verify_ids         = prefix_view(verify_ids, {width, batch});
    out.target_positions = prefix_view(target_positions, {width, batch});
    out.target_argmax    = prefix_view(target_argmax, {width, batch});
    out.target_logits    = prefix_view(target_logits, {target_logits.ne[0], width, batch});
    out.target_hidden    = prefix_view(target_hidden, {target_hidden.ne[0], width, batch});
    out.alignment_ids    = prefix_view(alignment_ids, {width, batch});
    out.alignment_hidden = prefix_view(alignment_hidden, {alignment_hidden.ne[0], width, batch});
    out.ar_positions      = prefix_view(ar_positions, {batch, steps});
    out.ar_rope_positions = prefix_view(ar_rope_positions, {batch, steps});
    out.ar_valid_columns  = prefix_view(ar_valid_columns, {batch, steps});
    return out;
}

MtpDecodeState MtpDecodeState::rows(std::int32_t rows) const {
    const auto cut = [rows](const Tensor& t, int axis) {
        return t.data == nullptr ? t : t.slice(axis, 0, rows);
    };
    MtpDecodeState out             = *this;
    out.anchors                    = cut(anchors, 0);
    out.base_frontiers             = cut(base_frontiers, 0);
    out.remaining_budgets          = cut(remaining_budgets, 0);
    out.current_extents            = cut(current_extents, 0);
    out.verify_extents             = cut(verify_extents, 0);
    out.target_valid_columns       = cut(target_valid_columns, 0);
    out.chain_columns              = cut(chain_columns, 0);
    out.text_kv_table_rows         = cut(text_kv_table_rows, 0);
    out.mtp_kv_table_rows          = cut(mtp_kv_table_rows, 0);
    out.state_source_slots         = cut(state_source_slots, 0);
    out.state_destination_slots    = cut(state_destination_slots, 0);
    out.rope_deltas                = cut(rope_deltas, 0);
    out.licensed_counts            = cut(licensed_counts, 0);
    out.accepted_drafts            = cut(accepted_drafts, 0);
    out.next_extents               = cut(next_extents, 0);
    out.ar_positions               = cut(ar_positions, 0);
    out.ar_rope_positions          = cut(ar_rope_positions, 0);
    out.ar_valid_columns           = cut(ar_valid_columns, 0);
    out.next_drafts                = cut(next_drafts, 0);
    out.last_columns               = cut(last_columns, 0);
    out.moved_from                 = cut(moved_from, 0);
    out.moved_to                   = cut(moved_to, 0);
    out.choices_arrived            = cut(choices_arrived, 0);
    out.next_choices               = cut(next_choices, 1);
    out.next_probabilities         = cut(next_probabilities, 1);
    out.current_drafts             = cut(current_drafts, 1);
    out.target_rope_positions      = cut(target_rope_positions, 1);
    out.target_places              = cut(target_places, 1);
    out.verify_ids                 = cut(verify_ids, 1);
    out.target_positions           = cut(target_positions, 1);
    out.target_argmax              = cut(target_argmax, 1);
    out.target_continuation_hidden = cut(target_continuation_hidden, 1);
    out.licensed_tokens            = cut(licensed_tokens, 1);
    out.alignment_ids              = cut(alignment_ids, 1);
    out.ar_hidden                  = cut(ar_hidden, 1);
    out.next_hidden                = cut(next_hidden, 1);
    out.proposal_logits            = cut(proposal_logits, 1);
    out.target_logits              = cut(target_logits, 2);
    out.target_hidden              = cut(target_hidden, 2);
    out.alignment_hidden           = cut(alignment_hidden, 2);
    return out;
}

DFlashDecodeState DFlashDecodeState::narrowed(std::uint32_t draft_window,
                                              std::uint32_t chain) const {
    const std::int32_t batch = anchors.ne[0];
    if (chain == 0 || draft_window < chain ||
        static_cast<std::int32_t>(draft_window) > draft_tokens.ne[0]) {
        throw std::invalid_argument("DFlash decode frame cannot widen");
    }
    const auto drafts         = static_cast<std::int32_t>(chain);
    const auto block          = drafts + 1; // what the drafter runs and the round appends
    const auto width          = static_cast<std::int32_t>(draft_window) + 1;
    DFlashDecodeState out     = *this;
    out.target_rope_positions = prefix_view(target_rope_positions, {width, batch});
    out.licensed_tokens       = prefix_view(licensed_tokens, {width, batch});
    out.proposal_ids          = prefix_view(proposal_ids, {block, batch});
    out.proposal_positions    = prefix_view(proposal_positions, {block, batch});
    out.verify_positions      = prefix_view(verify_positions, {width, batch});
    out.verify_places         = prefix_view(verify_places, {width, batch});
    out.verify_drafts         = prefix_view(verify_drafts, {width - 1, batch});
    if (candidate_ids.data) {
        out.candidate_ids = prefix_view(candidate_ids, {candidate_ids.ne[0], drafts, batch});
    }
    if (proposal_q.data) {
        out.proposal_q = prefix_view(proposal_q, {proposal_q.ne[0], drafts, batch});
    }
    out.append_positions = prefix_view(append_positions, {block, batch});
    out.draft_tokens     = prefix_view(draft_tokens, {drafts, batch});
    out.verify_ids       = prefix_view(verify_ids, {width, batch});
    out.target_argmax    = prefix_view(target_argmax, {width, batch});
    out.target_logits    = prefix_view(target_logits, {target_logits.ne[0], width, batch});
    out.target_hidden    = prefix_view(target_hidden, {target_hidden.ne[0], width, batch});
    return out;
}

RoundState::RoundState(DeviceSpan backing, const RoundStateLayout& layout) {
    if (!layout.complete) { throw std::invalid_argument("RoundState layout is incomplete"); }
    if (layout.ordinary) {
        ordinary.emplace(backing, *layout.ordinary, layout.spec.batch_capacity);
    }
    rope_delta        = layout.rope_delta.bind(backing);
    text_kv_table_row = layout.text_kv_table_row.bind(backing);
    if (!layout.spec.causal_scoring) {
        token                = layout.token.bind(backing);
        pos                  = layout.pos.bind(backing);
        rope_pos             = layout.rope_pos.bind(backing);
        logits               = layout.logits.bind(backing);
        backend_kv_table_row = layout.backend_kv_table_row.bind(backing);
    }
    if (layout.token_logprobs) {
        token_logprobs = static_cast<ops::TokenLogprobs*>(layout.token_logprobs->bind(backing).data);
    }
    if (layout.mtp) { mtp.emplace(backing, *layout.mtp); }
    if (layout.dflash_prefill) { dflash_prefill.emplace(backing, *layout.dflash_prefill); }
    if (layout.mtp_decode) {
        mtp_decode.emplace(backing, *layout.mtp_decode, layout.spec.batch_capacity,
                           layout.spec.draft_window);
    }
    if (layout.dflash_decode) {
        dflash_decode.emplace(backing, *layout.dflash_decode, layout.spec.batch_capacity,
                              layout.spec.draft_window);
    }
}

} // namespace ninferno::models::qwen3_5
