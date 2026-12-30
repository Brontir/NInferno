#pragma once

// The dense decoder's forward pass: one KV cache per layer (a ring on sliding layers), every layer
// over a batch of tokens at given positions, and the head. Prefill, scoring and decode all run
// this one pass and differ only in what they read from its final-normed output.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "models/dense/model.h"
#include "models/speculation/draft_target.h"
#include "ninferno/ops/gemma4_attention.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninferno::models::dense {

// Every projection's activations: the Use's recorded policy, or a verify pass's
// (ops::verify_linear_policy: the recorded one, never W4A4), or a prompt's: the recorded one, but
// int8 for the attention's 16-bit matrices where Model::prompt_int8 takes them. The head has no
// prompt of its own: it reads one column of it, at the recorded policy.
enum class Activations : std::uint8_t { Recorded, Verify, Prompt };

// Where a forward copies the residual stream after chosen layers (a DFlash drafter's context
// features).
using speculation::FeatureTap;

// The keys and values one forward reads and appends: one binding per layer. batch > 1 runs B
// sequences at once: the T columns of the call are B consecutive runs of T/B tokens, run b at the
// positions pos[b*T/B .. (b+1)*T/B) through each layer's binding rows[b] (see ops::Gemma4KvLayer).
struct KvBindings {
    std::span<const ops::Gemma4KvLayer> layers;
    std::int32_t batch = 1;
    // I32 [T], or null: where each column stands in its text, for a verify whose side drafts stand
    // beside the chain (ops::gemma4_attention's places); `pos` says where its keys and values go.
    const Tensor* places = nullptr;
    // A prompt's call (batch 1) of which the caller reads the last output alone: forward returns
    // that one column. The last layer writes the keys and values of every token, and what is behind
    // them runs for the last one.
    bool last_output = false;
};

// A prompt's call, by who reads its outputs (KvBindings::last_output).
struct PromptCall {
    bool scores          = false; // every output is scored
    bool ends_prompt     = false; // the first token is drawn behind it
    bool ends_capture    = false; // a checkpoint keeps its last output
    bool passes_captures = false; // checkpoints keep outputs inside it
    bool taps_last_layer = false; // a drafter reads the last layer's output of every token
};

// Whether nothing but the call's last output is read, and that only by a request that is closed
// behind it and goes on from there. A call that ends the prompt or a capture is computed whole too,
// so that a first token follows from the kernels of its call's width.
[[nodiscard]] constexpr bool reads_last_output_alone(const PromptCall& call) noexcept {
    return !call.scores && !call.ends_prompt && !call.ends_capture && !call.passes_captures &&
           !call.taps_last_layer;
}

// The forward pass over caches it does not own: the Program's paged pool and state-image rings,
// or a Target's own planes. It holds only the model; every call carves its activations from the
// arena it is given.
class DensePass {
public:
    DensePass(const Model& model, DeviceContext& device);

    // Activations of one call of `tokens` columns and of a head over `head_columns` columns, plus
    // every Op's own transient capacity at its worst T, for attention up to `max_context` keys.
    // Activations::Prompt: of a prompt's call or a round's, whichever takes more.
    [[nodiscard]] static std::size_t
    workspace_bytes(const Model& model, std::int32_t max_context, std::int32_t tokens,
                    std::int32_t head_columns, Activations activations = Activations::Recorded);

    // Embeds the T ids already on the device and runs every layer over them at the absolute
    // positions `pos`; returns final_norm(x), the head's input.
    // An optional final_output is the verifier's dedicated contiguous BF16 [hidden, T] frame,
    // disjoint from work and the inputs. Only the closing norm writes it. Otherwise the result
    // lives in work.
    // `session_context` is the context of the session the call belongs to (its max_context),
    // which fixes a LongRoPE group's rotation mode (RopeGroup::long_mode); a model with LongRoPE
    // refuses a call without one (0). With `tap`, each tapped layer's output is copied into its
    // row block of the sink.
    Tensor forward(DeviceArena& work, const Tensor& ids, const Tensor& pos, KvBindings kv,
                   std::int32_t session_context, ops::Gemma4AttentionEnvelope envelope,
                   Activations activations = Activations::Recorded, const FeatureTap* tap = nullptr,
                   const Tensor* final_output = nullptr) const;

    // The head (soft-capped when the model caps) over the columns of `normed`.
    void head(DeviceArena& work, const Tensor& normed, Tensor& out,
              Activations activations = Activations::Recorded) const;

    // The head without its logit multiplier and soft cap, for callers that only take an argmax:
    // both are monotonic, so the argmax is the same.
    void uncapped_head(DeviceArena& work, const Tensor& normed, Tensor& out,
                       Activations activations) const;

    [[nodiscard]] const Model& model() const noexcept { return model_; }

private:
    [[nodiscard]] ops::LinearPolicy policy_of(const Projection& p, Activations activations) const;
    void project(DeviceArena& work, const Tensor& x, const Projection& p, Tensor& out,
                 Activations activations) const;
    // Several projections of one x, each into its own output, side by side (project_side_by_side,
    // target.cu); false, with nothing launched, where they must run apart.
    bool project_side_by_side(DeviceArena& work, const Tensor& x,
                              std::span<const Projection* const> projections,
                              std::span<Tensor* const> outputs, Activations activations) const;
    // The dense feed-forward (gate/up, activation, down) of one layer into `branch`, or (add)
    // added into it in the down projection's epilogue.
    // With `release`, the down projection into the branch may release the next kernel: the
    // return says whether it did (ops::linear_release_next), and that kernel must wait.
    bool dense_mlp(DeviceArena& work, const Layer& layer, const Tensor& mlp_input, Tensor& branch,
                   std::int32_t t, Activations activations, bool add = false,
                   bool release = false) const;
    bool project_release_next(DeviceArena& work, const Tensor& x, const Projection& p, Tensor& out,
                              Activations activations) const;

    const Model& model_;
    const Config& c_;
    DeviceContext& device_;
};

// The target of speculative rounds too (speculation::DraftTarget): the verify pass, the uncapped
// head and the token table.
class Target final : public speculation::DraftTarget {
public:
    // `work` is the session's workspace, sized with workspace_bytes() among its other users.
    // kv_fp8: FP8 keys and values with a scale per row (Gemma4KvLayer's FP8 storage), half the
    // BF16 cache bytes.
    Target(const Model& model, DeviceContext& device, DeviceArena& work, std::int32_t max_context,
           std::int32_t prefill_chunk, bool kv_fp8 = false);

    // Activations of one whole chunk and of a head over `head_columns` columns, plus every Op's
    // own transient capacity at its worst T.
    [[nodiscard]] static std::size_t workspace_bytes(const Model& model, std::int32_t max_context,
                                                     std::int32_t prefill_chunk,
                                                     std::int32_t head_columns);

    // Embeds the T ids already on the device and runs every layer over them at the absolute
    // positions `pos`; returns final_norm(x), the head's input, carved from the workspace.
    Tensor forward(const Tensor& ids, const Tensor& pos, ops::Gemma4AttentionEnvelope envelope,
                   Activations activations = Activations::Recorded,
                   const FeatureTap* tap   = nullptr);

    // The head (soft-capped when the model caps) over the columns of `normed`.
    void head(const Tensor& normed, Tensor& out, Activations activations = Activations::Recorded);

    [[nodiscard]] std::uint64_t kv_bytes() const noexcept;

    // speculation::DraftTarget.
    [[nodiscard]] speculation::TargetShape shape() const noexcept override;
    Tensor draft_forward(const Tensor& ids, const Tensor& pos,
                         ops::Gemma4AttentionEnvelope envelope, bool verify,
                         const FeatureTap* tap) override;
    void greedy_logits(const Tensor& normed, Tensor& out, bool verify) override;
    void draft_embedding(const Tensor& ids, Tensor& out) override;

private:
    struct KvPlanes {
        DeviceBuffer k, v, k_scale, v_scale; // scales: FP8 planes only
    };

    const Model& model_;
    DeviceContext& device_;
    DeviceArena& work_;
    std::int32_t max_context_;
    std::vector<KvPlanes> kv_;
    std::vector<ops::Gemma4KvLayer> views_;
    DensePass pass_;
};

} // namespace ninferno::models::dense
