#pragma once

// A loaded NemotronH decoder: its config and every parameter in the form its Op consumes.
// Immutable; the recurrent and attention state lives in the Program's pools.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/nemotron_h/config.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/weight_input.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

namespace ninferno::models {
struct ArtifactBacking; // models/common/loading.h
class ExpertCache;      // models/common/expert_cache.h
} // namespace ninferno::models

namespace ninferno::artifact {
class Reader;
struct Directory;
} // namespace ninferno::artifact

namespace ninferno::models::nemotron_h {

using Projection = ops::SingleProjectionWeight;

struct MambaWeights {
    Projection in_proj;  // [z; xBC; dt] rows, [2*inner + 2*G*N + H, hidden]
    Tensor conv_weight;  // BF16 [4, C]
    Tensor conv_bias;    // BF16 [C] (empty without)
    Tensor dt_bias;      // FP32 [H]
    Tensor a_log;        // FP32 [H]
    Tensor d;            // FP32 [H]
    Tensor norm;         // BF16 [inner]
    Projection out_proj; // [hidden, inner]
};

struct AttentionWeights {
    std::optional<Projection> qkv; // [q; k; v] packed, else the three apart
    Projection query, key, value;
    Projection output;
};

// NemoChonk (Variant::NemoChonk) ------------------------------------------------------------------

// A wide-residual port: FP32 [streams] logits (WideResidualSpec).
struct WidePort {
    Tensor read, write, retention;
};

// The GDP mixer: the projection [q; k; v; beta; decay; gate] (GdpSpec::in_rows), one packed weight
// or, where the six matrices are published in formats of their own (a GGUF), their slices; the
// depthwise convolution over q, k and v (BF16 [4, C], no bias), the decay's A_log and dt_bias (FP32
// [heads]), the gated RMSNorm over each head's values, the output projection.
struct GdpWeights {
    ops::ProjectionWeights in_proj;
    Tensor conv_weight;
    Tensor a_log, dt_bias;
    Tensor output_norm; // BF16 [heads * value_dim]
    Projection out_proj;
};

// The DSA indexer of an attention layer (long contexts past its top-k; dense attention is exact
// within it): bound now, run once a context passes the top-k.
struct IndexerWeights {
    Projection query, key, weights;
    Tensor key_norm, key_norm_bias, query_input_norm, query_input_norm_bias;
};

struct MlpWeights {
    Projection up, down; // relu^2 between, soft-capped (MoeSpec::op.relu2_clamp)
};

// The shortcut MoE of a block: the router reads norm(read(streams)) before the mixer writes; the
// routed experts run in the latent (latent_down, then the MoE Op over `latent` values, then
// latent_norm and latent_up); the shared expert reads the ffn port after the mixer. moe.router is
// the identity over the router logits laid in the latent's first rows (Model::identity_router_):
// the real router is `gate`, applied to the 3072-wide routed input outside the Op.
struct ShortcutMoe {
    Tensor read;     // FP32 [streams]
    Tensor norm;     // BF16 [H]
    Projection gate; // [E, H]
    Projection latent_down, latent_up;
    Tensor latent_norm; // BF16 [latent]
    ops::MoeWeights moe;
    Projection shared_up, shared_down;
};

struct Layer {
    Block kind = Block::Mamba;
    Tensor norm;
    std::uint32_t index = 0; // place among the layers of its kind (state slot plane, KV plane)
    std::optional<MambaWeights> mamba;
    std::optional<AttentionWeights> attention;
    std::optional<ops::MoeWeights> moe;
    // NemoChonk: the mixer's or the FFN's port and norms, and the parts of its kind.
    WidePort mixer_port, ffn_port;
    Tensor ffn_norm;
    std::optional<GdpWeights> gdp;
    std::optional<IndexerWeights> indexer;
    std::optional<MlpWeights> mlp;
    std::optional<ShortcutMoe> shortcut;
};

// The MTP (NextN) head of the published drafter: one block of a NoPE attention and a MoE sub-layer
// over the fusion of the next token's embedding and the previous hidden. The embedding and the
// LM head are the target's.
struct MtpWeights {
    Tensor enorm;                // BF16 [H]: RMSNorm of the embedding
    Tensor hnorm;                // BF16 [H]: RMSNorm of the previous hidden
    Projection eh_proj;          // [H, 2H], input rows [norm(e); norm(h)]
    Tensor attn_norm;            // BF16 [H]
    AttentionWeights attention;  // NoPE, its own keys and values
    Tensor post_attention_norm;  // BF16 [H], before the MoE
    ops::MoeWeights moe;         // the trunk's MoE math (Config::moe.op)
    Tensor final_norm;           // BF16 [H]: LayerNorm weight, no bias
    float rms_norm_eps   = 0;    // the drafter's: enorm, hnorm, attn_norm, post_attention_norm
    float layer_norm_eps = 0;    // the drafter's layer_norm_epsilon: final_norm (as llama.cpp)
    // NemoChonk's embedded head (pass_nemochonk.cu mtp_forward_nemochonk): the shortcut MoE
    // (routed from shortcut_norm(x) before the attention, shared from ffn_norm after it) in place
    // of `moe`, and final_norm an RMSNorm applied in forward (the hidden the chain carries).
    std::optional<ShortcutMoe> shortcut;
    Tensor ffn_norm;
    std::optional<IndexerWeights> indexer;
};

struct Weights {
    Weight token_embedding;
    Projection output_head;
    Tensor final_norm;
    std::vector<Layer> layers;
    Tensor readout; // NemoChonk: FP32 [streams], the head's read of the wide residual
};

enum class ActivationProfile : std::uint8_t { Artifact, A16 };

// Expert offload (models/common/expert_cache.h): the routed experts in mapped pinned host memory
// and a Device cache of `cache_mib` (NemoChonk; as gemma4::ExpertOffloadLoad).
struct ExpertOffloadLoad {
    bool mapped             = false;
    std::uint32_t cache_mib = 0;
    bool cpu                = false;
    // The last file_layers routed layers (the MTP head's last) stay in the artifact's file: the
    // host could not pin them (LoadOptions::expert_file_layers, #1574).
    std::uint32_t file_layers = 0;
};

class Model {
public:
    static std::unique_ptr<Model> load(const std::filesystem::path& path, DeviceContext& device,
                                       ActivationProfile profile,
                                       const ExpertOffloadLoad& offload = {});
    // The model an artifact's directory describes, without its payload or a device (the plan
    // without the weights, #615): the parameters load binds and prepares, each a view of its
    // object at an address that is never read (loading::Demands::describe), so what the start's
    // workspace planner reads (target_workspace_plan) is the start's. Throws where load would
    // refuse the bindings, or where one reads the payload (a Use's activation divisor reads as 1).
    static std::unique_ptr<Model> describe(const artifact::Directory& directory,
                                           ActivationProfile profile);
    ~Model();

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const Weights& weights() const noexcept { return weights_; }
    [[nodiscard]] std::uint64_t device_bytes() const noexcept;
    [[nodiscard]] double upload_seconds() const noexcept;
    [[nodiscard]] std::uint64_t host_to_device_bytes() const noexcept;

private:
    Model() = default;
    // load and describe: `device` null binds without the payload.
    static std::unique_ptr<Model> build(const artifact::Reader& reader, DeviceContext* device,
                                        ActivationProfile profile,
                                        const ExpertOffloadLoad& offload = {});
    // NemoChonk's bindings (load_nemochonk.cpp), called by build for Variant::NemoChonk.
    static void build_nemochonk(Model& model, const artifact::Reader& reader, DeviceContext* device,
                                ActivationProfile profile, const ExpertOffloadLoad& offload);

public:
    [[nodiscard]] ExpertCache* expert_cache() const noexcept { return expert_cache_.get(); }

    // NemoChonk: the MTP head bound from this artifact (null: none).
    [[nodiscard]] const MtpWeights* embedded_mtp() const noexcept {
        return embedded_mtp_ ? &*embedded_mtp_ : nullptr;
    }

    [[nodiscard]] const ExpertOffloadLoad& expert_offload() const noexcept { return offload_; }

    // NemoChonk: a stream and its fork/join events for the shortcut MoE's routed half, which runs
    // beside the layer's mixer (its routing is known before the mixer; pass_nemochonk.cu).
    // `prefetch`: the next MoE layer's predicted experts copied into its cache beside the current
    // layer (pfork: its input is read; pgate[b]: its router has read input buffer b; pjoin: its
    // copies are done).
    struct SideBranch {
        CudaStream stream;
        CudaCompletionEvent fork, join;
        CudaStream prefetch;
        CudaCompletionEvent pfork, pjoin;
        CudaCompletionEvent pgate[2];
    };

    [[nodiscard]] SideBranch* side_branch() const noexcept { return side_.get(); }

private:
    std::unique_ptr<ArtifactBacking> backing_;
    Config config_;
    Weights weights_;
    DeviceBuffer identity_router_; // NemoChonk: [I | 0] BF16 [E, latent] (ShortcutMoe)
    std::unique_ptr<ExpertCache> expert_cache_;
    std::optional<MtpWeights> embedded_mtp_;
    ExpertOffloadLoad offload_;
    std::unique_ptr<SideBranch> side_;
};

// The drafter artifact of the MTP head (a nemotron-h-mtp GGUF converted by itself): its config
// and every parameter of the head in the form its Op consumes, validated against the target it
// pairs with. The embedding and the LM head stay the target's; nothing of them is loaded here.
class MtpDrafter {
public:
    // Binds a drafter artifact and checks it fits `target`: hidden width, attention geometry and
    // the MoE (experts, top-k, routing, relu^2, shared expert) the trunk computes.
    static std::unique_ptr<MtpDrafter> load(const std::filesystem::path& path,
                                            DeviceContext& device, const Config& target);
    ~MtpDrafter();

    [[nodiscard]] const MtpWeights& weights() const noexcept { return weights_; }

    [[nodiscard]] std::uint64_t device_bytes() const noexcept;
    [[nodiscard]] std::uint64_t host_to_device_bytes() const noexcept;

private:
    MtpDrafter() = default;
    std::unique_ptr<ArtifactBacking> backing_;
    MtpWeights weights_;
};

} // namespace ninferno::models::nemotron_h
