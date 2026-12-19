#pragma once

// The instance config of a NemotronH decoder (model_type "nemotron_h") as the converter writes it
// (src/convert/dense.cpp, resolve_nemotron_h): one mixer per block, x += mixer(RMSNorm(x)), each
// block a Mamba2 mixer, a NoPE attention or a relu^2 MoE; a final RMSNorm and the head.

#include "artifact/schema.h"
#include "ninferno/ops/mamba2.h"
#include "ninferno/ops/moe.h"

#include <cstdint>
#include <vector>

namespace ninferno::models::nemotron_h {

// Mistral 5 (NemoChonk, #1608) adds Gdp (a gated delta product mixer, computed on the GDN Ops as
// `householder` delta steps a token) and Mlp (a dense relu^2 FFN); its MoE rides on a mixer's layer
// (the shortcut block: Layer::moe beside a Gdp or Attention mixer).
enum class Block : std::uint8_t { Mamba, Attention, Moe, Gdp, Mlp };

enum class Variant : std::uint8_t { NemotronH, NemoChonk };

// NemoChonk's GDP mixer: per token `householder` delta-rule steps on a [value_dim x key_dim] state
// a head; the converter's projections are q [heads*key], k [heads*householder*key], v
// [heads*householder*value] (head-major), beta [heads*householder], decay [heads], gate
// [heads*value].
struct GdpSpec {
    std::int32_t heads       = 0;
    std::int32_t key_dim     = 0;
    std::int32_t value_dim   = 0;
    std::int32_t householder = 0;

    [[nodiscard]] std::int32_t q_rows() const noexcept { return heads * key_dim; }

    [[nodiscard]] std::int32_t k_rows() const noexcept { return heads * householder * key_dim; }

    [[nodiscard]] std::int32_t v_rows() const noexcept { return heads * householder * value_dim; }

    [[nodiscard]] std::int32_t conv_channels() const noexcept {
        return q_rows() + k_rows() + v_rows();
    }

    [[nodiscard]] std::int32_t beta_rows() const noexcept { return heads * householder; }

    [[nodiscard]] std::int32_t gate_rows() const noexcept { return heads * value_dim; }

    // The packed projection: [q; k; v; beta; decay; gate].
    [[nodiscard]] std::int32_t in_rows() const noexcept {
        return conv_channels() + beta_rows() + heads + gate_rows();
    }
};

// NemoChonk's wide residual: `streams` copies of the hidden state, read through sigmoid weights
// and written as X_k = (1 - max_forget sigmoid(-r_k)) X_k + 2 sigmoid(w_k) U.
struct WideResidualSpec {
    std::int32_t streams = 0;
    float max_forget     = 0;
};

struct MambaSpec {
    ops::Mamba2Geometry geometry;
    bool conv_bias = true;

    [[nodiscard]] std::int32_t inner() const noexcept {
        return geometry.heads * geometry.head_dim;
    }
    // x, B and C: the convolution's channels.
    [[nodiscard]] std::int32_t conv_channels() const noexcept {
        return inner() + 2 * geometry.groups * geometry.state;
    }
    // z, xBC and dt: in_proj's rows.
    [[nodiscard]] std::int32_t in_rows() const noexcept {
        return inner() + conv_channels() + geometry.heads;
    }
    [[nodiscard]] std::int32_t norm_group() const noexcept { return inner() / geometry.groups; }
};

struct MoeSpec {
    std::int32_t experts      = 0;
    std::int32_t input        = 0; ///< the routed up bank's K: hidden, or zero-padded above it
    std::int32_t inter        = 0;
    std::int32_t shared_inter = 0;
    std::int32_t latent       = 0; ///< NemoChonk: the experts' latent width (0: none)
    ops::MoeConfig op;
};

struct Config {
    std::int32_t hidden_size   = 0;
    std::int32_t vocab_size    = 0;
    std::int32_t layers        = 0;
    std::int32_t max_positions = 0;
    float rms_norm_eps         = 0;
    std::int32_t query_heads   = 0;
    std::int32_t kv_heads      = 0;
    std::int32_t head_dim      = 0;
    float attention_scale      = 1;
    MambaSpec mamba;
    MoeSpec moe;
    std::vector<Block> blocks;
    // NemoChonk (Variant::NemoChonk): the GDP mixer, the dense FFN's width, the wide residual and
    // which mixer layers carry a shortcut MoE. `mamba` then only sizes the GDP layers' state
    // images (heads x 128 values x 128 keys, the GDN layout with values padded to 128, and the
    // convolution over q, k and v): program_family.cpp state_shape.
    Variant variant = Variant::NemotronH;
    GdpSpec gdp;
    std::int32_t mlp_inter = 0;
    WideResidualSpec wide;
    std::vector<bool> shortcut_moe;
    std::int32_t indexer_heads = 0, indexer_dim = 0, indexer_top_k = 0;
    float indexer_eps      = 1.0e-6F; // the indexer's LayerNorms
    std::int32_t mtp_depth = 0;       // NemoChonk: the embedded MTP head's depth (0: none)

    [[nodiscard]] std::uint32_t count(Block kind) const noexcept;
};

[[nodiscard]] Config parse_config(const artifact::Json& text_config);

// The instance config of a drafter artifact's text component (model_type "nemotron_h_mtp"): the
// head's attention geometry and MoE, as the converter wrote it (resolve_nemotron_h_mtp). Only the
// fields the pairing checks read; the head has no Mamba2 layers.
struct MtpConfig {
    std::int32_t hidden_size   = 0;
    std::int32_t vocab_size    = 0;
    std::int32_t max_positions = 0;
    float rms_norm_eps         = 0;
    float layer_norm_eps       = 0;
    std::int32_t query_heads   = 0;
    std::int32_t kv_heads      = 0;
    std::int32_t head_dim      = 0;
    MoeSpec moe;
};

[[nodiscard]] MtpConfig parse_mtp_config(const artifact::Json& text_config);

} // namespace ninferno::models::nemotron_h
