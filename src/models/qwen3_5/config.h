#pragma once

#include "models/load_options.h"
#include "models/qwen3_5/qwen4_config.h"
#include "models/registry.h"

#include <array>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <variant>
#include <vector>

namespace ninferno::artifact {
struct Directory;
}

namespace ninferno::models::qwen3_5 {

enum class MixerKind { FullAttention, LinearAttention };
enum class DraftAttentionKind { FullAttention, SlidingAttention };

struct AttentionConfig {
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }
};

struct RopeConfig {
    float rope_theta            = 0;
    float partial_rotary_factor = 0;
    std::array<std::uint32_t, 3> mrope_section{};
    std::uint32_t rotary_dim = 0;
    std::vector<std::uint8_t> pair_axes;
    // YaRN (LoadOptions::rope_yarn_factor > 1, core/yarn.h): each rotated pair's frequency and
    // the scale on cos and sin; `yarn_frequencies` is their device copy, owned by the Model.
    // Empty: the theta ladder.
    std::vector<float> yarn_inv_freq;
    float yarn_attention_scale     = 1.0F;
    const float* yarn_frequencies  = nullptr;
    std::uint32_t yarn_original    = 0; // the checkpoint's max_position_embeddings
    // The checkpoint's own YaRN (rope_scaling type "yarn", carried by the converter): applied at
    // load unless --rope-yarn-factor names another factor. 1: none.
    double artifact_yarn_factor          = 1.0;
    std::uint32_t artifact_yarn_original = 0;

    [[nodiscard]] bool yarn() const noexcept { return !yarn_inv_freq.empty(); }
};

struct GdnConfig {
    std::uint32_t linear_num_key_heads   = 0;
    std::uint32_t linear_key_head_dim    = 0;
    std::uint32_t linear_num_value_heads = 0;
    std::uint32_t linear_value_head_dim  = 0;
    std::uint32_t linear_conv_kernel_dim = 0;
    // out_proj's input columns hold the value heads in llama.cpp's tiled order (a GGUF K-quant
    // out_proj kept as published): value head g * per + j is column chunk j * key_heads + g.
    bool output_heads_tiled = false;

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(linear_num_key_heads) * linear_key_head_dim;
    }

    [[nodiscard]] std::uint64_t value_width() const noexcept {
        return std::uint64_t(linear_num_value_heads) * linear_value_head_dim;
    }

    [[nodiscard]] std::uint64_t conv_channels() const;
};

struct DenseConfig {
    std::uint32_t intermediate_size = 0;
};

struct MoeConfig {
    std::uint32_t num_experts                     = 0;
    std::uint32_t num_experts_per_tok             = 0;
    std::uint32_t moe_intermediate_size           = 0;
    std::uint32_t shared_expert_intermediate_size = 0;
};

struct TextConfig {
    Architecture architecture             = Architecture::Qwen3_5;
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    bool tie_word_embeddings              = false;
    float rms_norm_eps                    = 0;
    std::vector<MixerKind> layer_types;
    std::vector<std::uint32_t> compact_layer_indices;
    std::uint32_t full_attention_layers   = 0;
    std::uint32_t linear_attention_layers = 0;
    std::optional<AttentionConfig> attention;
    std::optional<RopeConfig> rope_parameters;
    std::optional<GdnConfig> gdn;
    std::variant<DenseConfig, MoeConfig> ffn;
    // Qwen4 (Architecture::Qwen4Moe): hyper-connections, the QSA indexer, PLE; none otherwise.
    std::optional<Qwen4TextConfig> qwen4;
};

struct VisionConfig {
    std::uint32_t depth                   = 0;
    std::uint32_t hidden_size             = 0;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t num_heads               = 0;
    std::uint32_t patch_size              = 0;
    std::uint32_t temporal_patch_size     = 0;
    std::uint32_t spatial_merge_size      = 0;
    std::uint32_t num_position_embeddings = 0;
    std::uint32_t position_grid_side      = 0;
    [[nodiscard]] std::uint64_t patch_width() const;
    [[nodiscard]] std::uint64_t merger_width() const;
};

struct DFlash2Config {
    std::uint32_t conv_kernel_size = 0;
    std::uint32_t conv_group_size  = 0;
    std::uint32_t selector_rank    = 0;
    std::uint32_t selector_top_k   = 0;
};

struct DraftConfig {
    AttentionConfig attention;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0;
    float rope_theta                      = 0;
    std::vector<DraftAttentionKind> layer_types;
    std::optional<std::uint32_t> sliding_window;
    // FOLD (arXiv 2610.20392): its full-attention layers read a window of these many context rows
    // at their own positions and the rows before at one shared position (0: plain full attention).
    std::uint32_t fold_window = 0;
    std::vector<std::uint32_t> target_layer_ids;
    std::uint32_t mask_token_id = 0;
    std::optional<DFlash2Config> dflash2;
    // is_causal: the draft block attends causally (row i sees block rows j <= i; Qwen4's DFlash2
    // drafter), else bidirectionally. Its sliding layers only (the full-layer ops are symmetric).
    bool causal_block = false;

    [[nodiscard]] std::uint32_t local_layer_count() const noexcept {
        return static_cast<std::uint32_t>(std::count(layer_types.begin(), layer_types.end(),
                                                     DraftAttentionKind::SlidingAttention));
    }

    [[nodiscard]] std::uint32_t full_layer_count() const noexcept {
        return num_hidden_layers - local_layer_count();
    }

    // The positions it drafts at: its trained ones where a full-attention layer reads distances up
    // to them; a drafter of sliding layers only, or whose full layers fold, reads distances within
    // its window (its RoPE angles computed per position, its caches cyclic), at any position.
    [[nodiscard]] std::uint64_t position_capacity() const noexcept {
        return full_layer_count() != 0 && fold_window == 0
                   ? max_position_embeddings
                   : std::numeric_limits<std::uint64_t>::max();
    }

    [[nodiscard]] std::uint32_t compact_layer_index(std::uint32_t layer) const {
        const auto kind = layer_types.at(layer);
        return static_cast<std::uint32_t>(
            std::count(layer_types.begin(), layer_types.begin() + layer, kind));
    }
};

struct Config {
    TextConfig text;
    std::optional<VisionConfig> vision;
    bool mtp = false;
    std::optional<DraftConfig> draft;
};

[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

// The geometry the Qwen4 kernels are built for (hidden 2048, attention 256 x 16/2, 4 x 256
// hyper-connections, the 4 x 128 indexer keeping 2048 keys in pools of 4, PLE trigrams of 8 heads
// x 128 with a 4-tap conv). The config parse admits more (the converter's synthetic models are
// smaller); an engine refuses anything else at start, naming the field and the value it needs,
// instead of running it wrong.
void require_qwen4_kernel_geometry(const TextConfig& text);

} // namespace ninferno::models::qwen3_5
