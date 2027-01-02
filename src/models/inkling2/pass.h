#pragma once

// The Inkling 2 forward over bindings (docs/maintainer/inkling2-model.md; llama.cpp inkling2.cpp
// build_layer / build_output and inkling2-loop.cpp's schedule, op by op): B sequences of T tokens
// each, column b * T + t, every visit's keys, values and convolution state where the caller keeps
// them (Target: one sequence's own planes; the Program: its paged pool, rings and state images).

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "models/common/verify_head.h"
#include "models/inkling2/model.h"
#include "models/speculation/draft_target.h"
#include "ninferno/ops/gemma4_attention.h"
#include "ninferno/ops/inkling2.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ninferno::models::inkling2 {

// One call's state, per visit slot (Visit::slot): its keys and values (a full visit's from the
// paged pool or a slot plane, a sliding visit's from a ring a batch row: gemma4_attention.h's
// layouts, cache.rows naming each batch row's binding), and its convolution state (the slot's
// ring of BF16 [C, rows], C = Config::conv_channels(): K, V, the attention output, the MoE output
// at channel offsets 0, KV, 2 KV, 2 KV + H; Inkling2ConvState::slots naming each batch row's ring;
// the call gives it the positions). With `stored` (I32 [B]) batch row b writes the state of its
// first stored[b] columns only (a verify's padding); the kv layers name the same.
// Consecutive columns of one prompt whose convolution states end in one place: a later piece goes
// on from where the one before it ended, and leaves that as it was.
struct ConvPiece {
    std::vector<ops::Inkling2ConvState> conv; // one a visit slot, `slots` naming one ring
    std::int32_t slot    = 0;                 // that ring, as the host knows it
    std::int32_t columns = 0;
};

// A prompt's columns in a call over those of several requests, or in one past a checkpoint.
struct PromptPart {
    std::vector<ops::Gemma4KvLayer> kv; // one a visit slot
    std::vector<ConvPiece> pieces;      // its columns in order
};

struct Bindings {
    std::span<const ops::Gemma4KvLayer> kv;
    std::span<const ops::Inkling2ConvState> conv;
    std::int32_t batch = 1;
    Tensor stored;
    // The prompts of one or several requests (batch 1, `kv`, `conv` and `stored` empty): their
    // columns follow one another, and each part keeps and reads its own state.
    std::span<const PromptPart> parts;
};

// Stream planes live for one forward. Block entries outlive the visiting
// layer, so place a boundary's residual directly in its retained plane.
// The previous core pass is read throughout the next one. Its boundaries
// and last residual alternate between two disjoint sets of planes.
struct StreamPlanes {
    enum Id : std::int32_t { kCur0, kCur1, kX, kAttn, kPass0, kPass1, kHidden, kBlocks };

    static std::int32_t output(const Config& c, Visit v, std::int32_t current) {
        const auto next = v.layer + 1;
        if (next % c.block_size == 0) {
            if (c.looped() && next == c.core_end) return v.pass % 2 ? kPass1 : kPass0;
            if (next < c.layers) {
                if (v.pass % 2)
                    return kBlocks + c.layers / c.block_size +
                           (next - c.core_start) / c.block_size - 1;
                return kBlocks + next / c.block_size;
            }
        }
        return current == kCur0 ? kCur1 : kCur0;
    }
};

class Pass {
public:
    explicit Pass(const Model& model);

    // tokens, positions: device I32 [T * B] (positions sequential within each batch row). Appends
    // every visit's keys and values, advances its convolution state, and returns the final-normed
    // hidden of every column, BF16 [H, T * B], in `work` (with the call's stream planes: the
    // caller's scope around the call frees them). A `tap` takes the residual stream a visit begins
    // with, by the visit's place in visits(), and behind the last visit's the final-normed hidden:
    // visits().size() + 1 slots.
    Tensor forward(DeviceArena& work, const Tensor& tokens, const Tensor& positions,
                   const Bindings& bound, cudaStream_t s,
                   const speculation::FeatureTap* tap = nullptr);

    // logits = softcap(output_head(hidden)): BF16 [vocab_rows, columns].
    // `read`: what is read of the logits, where that is known.
    void head(DeviceArena& work, const Tensor& hidden, Tensor& logits, cudaStream_t s,
              const HeadRead& read = {}) const;

    [[nodiscard]] const std::vector<Visit>& visits() const noexcept { return visits_; }

    [[nodiscard]] std::int32_t slots() const noexcept { return slots_; }

    // An upper bound of the work arena one call of `columns` takes (its temporaries, the MoE's
    // workspace, the projections' own).
    [[nodiscard]] static std::size_t work_bytes(const Model& model, std::int32_t columns);

    // Optional: every visit's output stream ("l_out", BF16 [H, T * B]) and, on the first visit,
    // its intermediate tensors under llama.cpp's names (visit -1), for a comparison with a
    // reference dump. The stream is synchronized before each call.
    std::function<void(const char* name, std::int32_t visit, const Tensor& value)> observe;

private:
    // Whether `bound` has the visit slots and the columns of a call of `tokens`.
    [[nodiscard]] bool binds(const Bindings& bound, std::int32_t tokens) const;

    const Model& model_;
    const Config& c_;
    std::vector<Visit> visits_;
    std::int32_t slots_ = 0, max_blocks_ = 0, max_bank_ = 0;
};

} // namespace ninferno::models::inkling2
