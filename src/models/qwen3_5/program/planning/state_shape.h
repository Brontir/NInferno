#pragma once

// What a family's persistent state reads of its model: the shape its ModelExecution::
// persistent_layout lays out (the paged KV of the full layers and of the MTP layer, the sliding
// rings, the recurrent states and their replay records, a DFlash drafter's own KV, the Program's
// buffers). A family fills it from its bound config; the plan without the weights
// (runtime/engine/plan_dry_run.h) from a GGUF header, a config.json or an artifact's text config.
// Both then lay it out with the same function (sequence_bytes.h, plan_persistent_layout), whose
// per-family rules (codecs, ring capacities, convolution widths) live there alone. Plain data: no
// CUDA, no weights.

#include "ninferno/ops/prefill_routes.h"

#include <cstdint>
#include <optional>

namespace ninferno::models {

// The Program family whose layout the shape takes.
enum class StateFamily : std::uint8_t {
    Qwen35,       // Qwen 3.5 / 3.6, dense and MoE (qwen3_5_text, qwen3_5_moe_text)
    DenseDecoder, // the dense decoder family (dense_decoder, moe_decoder: gpt-oss among them)
    Gemma4,       // Gemma 4 (gemma4_text)
    NemotronH,    // NemotronH hybrids (nemotron_h)
    Inkling2,     // Inkling 2 (inkling2_text): a slot a visit of the looped schedule
    Qwen4,        // Qwen4 (qwen4_moe_text): Qwen 3.5's state, plus the QSA indexer cache, the
                  // PLE convolution history and the hyper-connection residual
};

// The copies from the context a family's rounds verify (SpeculativeOptions::ngram_draft_tokens).
enum class CopyRounds : std::uint8_t {
    None,
    Tree,  // in the tree of its drafter: MTP's, whose columns the host chooses, and DFlash2's where
           // the round chooses them (side drafts); past that tree one row's copy alone
    Alone, // Tree, and behind DFlash2 without side drafts one row's copy alone, a plain chain
};

// Whether the family's prefill calls join (ModelTraits::joined_prefill): one runs over the prompt's
// execution boundaries and the captures of a turn. Elsewhere each of them ends a call, the
// boundaries behind the last message too (a plan's tail calls). Not Qwen4, whose n-gram and indexer
// states a call past a capture would have to leave twice, nor Inkling 2, whose convolution states
// run in one piece a call (nor NemoChonk: joins_prefill).
[[nodiscard]] constexpr bool family_joins_prefill(StateFamily family) noexcept {
    return family == StateFamily::Qwen35 || family == StateFamily::DenseDecoder ||
           family == StateFamily::Gemma4 || family == StateFamily::NemotronH;
}

// Whether the attention of the family's prefill gives a token the same bytes in a call of any width
// outside the exact mode (in which every KV storage does): gemma4_attention's prefill kernels, by
// their grid of absolute positions, over every storage; causal_softmax_attention by the storage of
// the keys and values and the architecture the tree is built for.
[[nodiscard]] constexpr bool family_attention_ignores_width(StateFamily family,
                                                            KvCacheStorage storage,
                                                            int build_arch) noexcept {
    switch (family) {
    case StateFamily::DenseDecoder:
    case StateFamily::Gemma4:
        return true;
    case StateFamily::Qwen35:
        return ops::prefill_attention_ignores_width(storage, build_arch);
    case StateFamily::NemotronH:
    case StateFamily::Inkling2:
    case StateFamily::Qwen4:
        break;
    }
    return false;
}

// A DFlash drafter's own state: its full layers' paged KV and, per StateImage slot, its sliding
// layers' ring; the target features it reads (taps x hidden rows a column).
struct DrafterStateShape {
    std::uint32_t full_layers  = 0;
    std::uint32_t local_layers = 0;
    std::uint32_t window       = 0; // the sliding layers' window (0: none)
    std::int32_t kv_heads      = 0;
    std::int32_t head_dim      = 0;
    // Rows of one pending feature column (target taps x hidden), and of one prefill feature
    // column (the same, or the hidden width when the drafter projects each tap on its own).
    std::int32_t feature_rows         = 0;
    std::int32_t prefill_feature_rows = 0;
    bool dflash2                      = false; // Qwen 3.8's DFlash2 drafter

    friend bool operator==(const DrafterStateShape&, const DrafterStateShape&) = default;
};

// The widest call Gemma 4's short rings hold (gemma4::kRingCallTokens, held equal by a
// static_assert in models/gemma4/program_family.cpp): the planners outside the family read it from
// here.
inline constexpr std::uint32_t kGemma4RingCallTokens = 65;

struct StateShape {
    StateFamily family = StateFamily::Qwen35;
    // Full-attention layers with keys and values of their own (one geometry for all of them).
    std::uint32_t full_layers = 0;
    std::int32_t kv_heads     = 0;
    std::int32_t head_dim     = 0;
    // Sliding-window layers (a ring of window + the widest call - 1 rows per StateImage slot).
    std::uint32_t sliding_layers  = 0;
    std::int32_t sliding_kv_heads = 0;
    std::int32_t sliding_head_dim = 0;
    std::uint32_t window          = 0;
    // The widest call a sliding ring holds where the family keeps a wider prefill call's rows in
    // its workspace (Gemma 4, gemma4::kRingCallTokens); 0: the whole chunk (ring_widest_call).
    std::uint32_t ring_call = 0;
    // Recurrent mixers: GatedDeltaNet (value heads x value width, key heads x key width) or Mamba2
    // (heads x head width; key_heads the groups, key_dim the state), and GatedDeltaNet's
    // convolution kernel (Mamba2's layout keeps its own three rows: 0).
    std::uint32_t recurrent_layers = 0;
    std::int32_t value_heads       = 0;
    std::int32_t value_dim         = 0;
    std::int32_t key_heads         = 0;
    std::int32_t key_dim           = 0;
    std::int32_t conv_kernel       = 0;
    // Inkling 2: the short convolutions' channels a visit slot (keys, values, the attention and
    // the MoE outputs), each a ring of its inputs; recurrent_layers counts the slots.
    std::int32_t conv_channels = 0;
    // Qwen4 (docs/maintainer/qwen4-model.md): the values a cell of every attention layer's (and
    // the MTP layer's) QSA indexer cache holds (its pooled keys: 128 / compress_ratio = 32;
    // NemoChonk: its DSA indexer's key, 128 a cell, ninferno/ops/dsa.h); the
    // PLE convolution's FP32 history a sequence ([channels, rows]: hc x hidden, (taps - 1) x
    // dilation); the hyper-connection streams (the residual: streams x hidden FP32 a token).
    std::int32_t indexer_width     = 0;
    std::int32_t ple_conv_channels = 0;
    std::int32_t ple_conv_rows     = 0;
    std::int32_t hc_streams        = 0;
    // What a captured round launches (planning/graph_profiles.h): the decoder's layers, the query
    // heads of its attention, the keys up to which a call of an indexer's layers attends as without
    // one (0: no such layer, or none that ever does), whether layers route experts, whether each
    // reads an input of its own (Gemma 4 E2B and E4B).
    std::uint32_t layers             = 0;
    std::int32_t query_heads         = 0;
    std::uint32_t indexer_dense_keys = 0;
    bool experts                     = false;
    bool layer_inputs                = false;
    // The Program's buffers: the residual width, the head's rows, the ids a request may carry.
    std::int32_t hidden        = 0;
    std::int32_t output_rows   = 0;
    std::int32_t public_tokens = 0;
    // A DFlash drafter the plan runs (none: no DFlash, or a family without one).
    std::optional<DrafterStateShape> drafter;

    friend bool operator==(const StateShape&, const StateShape&) = default;
};

// The same of a model: not NemoChonk, which shares Nemotron-H's family and whose recurrence and
// indexer run in one piece a call.
[[nodiscard]] constexpr bool joins_prefill(const StateShape& shape) noexcept {
    return family_joins_prefill(shape.family) &&
           (shape.family != StateFamily::NemotronH || shape.indexer_width == 0);
}

} // namespace ninferno::models
