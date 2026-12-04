#pragma once

// Qwen4-35B-A3B (llama.cpp's qwen4exp, Hugging Face qwen4_moe): the Qwen 3.6 MoE trunk plus three
// mechanisms, carried as data beside qwen3_5::TextConfig (docs/maintainer/qwen4-model.md):
//
//   hyper-connections  the residual is `count` streams of hidden values; before every sublayer
//                      (and the head) a grouped RMSNorm, a low-rank down/inject projection, SiLU,
//                      an up projection and a sigmoid-gated mean over the streams replace the
//                      per-layer input norm; the head's mixer replaces the final norm;
//   QSA indexer        the attention layers (and the MTP block) keep a raw and a pooled indexer
//                      key per cell and attend over the top_k / compress_ratio best pooled blocks
//                      plus the unfinished tail;
//   PLE (engram)       one layer adds a gated n-gram embedding gathered from a 160M-row table and a
//                      dilated depthwise causal convolution over its history.
//
// Plain data: the artifact's text config (models/qwen3_5/config.cpp), the plan without the weights
// (product/plan/plan_facts.cpp) and the converter fill it from the same keys.

#include <cstdint>
#include <optional>
#include <vector>

namespace ninferno::models::qwen3_5 {

// The GatedDeltaNet output norm's gate: Qwen 3.5 gates with SiLU(z), Qwen4 with sigmoid(z).
enum class GdnOutputGate : std::uint8_t { Silu, Sigmoid };

struct HyperConnectionConfig {
    std::uint32_t count    = 0; // residual streams (4)
    std::uint32_t low_rank = 0; // the mixer's low-rank width (256)

    // The residual's width a token: count x hidden.
    [[nodiscard]] std::uint64_t residual_width(std::uint32_t hidden) const noexcept {
        return std::uint64_t(count) * hidden;
    }

    // The rows of a merged down/inject projection: the low-rank rows, then one inject row a
    // stream.
    [[nodiscard]] std::uint64_t down_inject_rows() const noexcept {
        return std::uint64_t(low_rank) + count;
    }
};

struct IndexerConfig {
    std::uint32_t heads    = 0; // query heads (4)
    std::uint32_t head_dim = 0; // 128
    std::uint32_t top_k    = 0; // tokens a query keeps (2048)
    // The pooled block (4 cells), one for every QSA layer; 0 on a layer without an indexer.
    std::uint32_t compress_ratio = 0;
    // A ratio a block, the trunk's layers then the MTP blocks' (the GGUF's
    // attention.compress_ratios).
    std::vector<std::uint32_t> layer_ratios;

    // The pooled blocks a query keeps (top_k / compress_ratio: 512).
    [[nodiscard]] std::uint32_t top_blocks() const noexcept {
        return compress_ratio != 0 ? top_k / compress_ratio : 0;
    }

    // Context lengths up to this select every cell: dense attention (top_k plus a tail shorter
    // than one block).
    [[nodiscard]] std::uint32_t dense_context() const noexcept {
        return compress_ratio != 0 ? top_k + compress_ratio - 1 : 0;
    }
};

struct PleConfig {
    std::uint32_t layer           = 0; // the one layer that adds it (0-based; layer 1)
    std::uint32_t ngram_size      = 0; // 3: bigrams and trigrams
    std::uint32_t heads_per_ngram = 0; // 8
    std::uint32_t conv_kernel     = 0; // 4 taps, dilation ngram_size
    std::uint32_t eos_token_id    = 0; // cuts the n-gram window
    std::uint32_t image_token_id  = 0; // the predecessor where none is known (0: eos_token_id)
    std::uint32_t dim             = 0; // a table row's width (128)
    std::vector<std::uint64_t> layer_multipliers; // ngram_size hash multipliers
    std::vector<std::uint32_t> head_offsets;      // heads(): each head's first table row
    std::vector<std::uint32_t> head_vocab_sizes;  // heads(): each head's row count
    std::uint64_t table_rows = 0;                 // the table's rows (>= every head's range)

    [[nodiscard]] std::uint32_t heads() const noexcept {
        return ngram_size > 1 ? (ngram_size - 1) * heads_per_ngram : 0;
    }

    // The gathered width a token: heads x dim (2048).
    [[nodiscard]] std::uint64_t gathered_width() const noexcept {
        return std::uint64_t(heads()) * dim;
    }

    // The convolution's history a sequence: (taps - 1) x dilation tokens (9).
    [[nodiscard]] std::uint32_t conv_history() const noexcept {
        return conv_kernel > 0 ? (conv_kernel - 1) * ngram_size : 0;
    }

    // The token a missing predecessor reads (llama.cpp ple_embd_token).
    [[nodiscard]] std::uint32_t missing_token() const noexcept {
        return image_token_id != 0 ? image_token_id : eos_token_id;
    }
};

// What a Qwen4 text config adds to the Qwen 3.6 MoE one. Its layers have no input or
// post-attention norm and the trunk no final norm: the hyper-connection mixers carry them.
struct Qwen4TextConfig {
    HyperConnectionConfig hc;
    IndexerConfig indexer;
    std::optional<PleConfig> ple;
    GdnOutputGate gdn_gate   = GdnOutputGate::Sigmoid;
    std::uint32_t mtp_layers = 0; // NextN blocks after the trunk (1)
};

} // namespace ninferno::models::qwen3_5
