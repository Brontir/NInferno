#include "models/qwen3_5/program/lent_prompt.h"

#include "models/common/expert_cache.h"
#include "models/qwen3_5/program/model_family.h"
#include "models/qwen3_5/program/planning/sequence_plan.h"
#include "models/qwen3_5/program/storage/draft_context.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <stdexcept>

namespace ninferno::models::qwen3_5::detail {
namespace {

constexpr std::size_t aligned(std::size_t bytes) noexcept { return (bytes + 255) / 256 * 256; }

// The persistent tensors with a column a token of the chunk.
std::size_t chunk_bytes(const PersistentLayout& layout) {
    std::size_t bytes = aligned(layout.prefill_hidden.region.bytes);
    if (layout.dflash) {
        bytes += aligned(layout.dflash->prefill_features.region.bytes) +
                 aligned(layout.dflash->prefill_positions.region.bytes);
    }
    return bytes;
}

} // namespace

std::vector<LentWidth> lent_widths(const SequencePlanImpl& plan) {
    std::vector<LentWidth> out;
    const std::size_t rest = plan.persistent.bytes - chunk_bytes(plan.persistent);
    for (std::uint32_t tokens = plan.prefill_chunk * 2;
         tokens <= kWidestLentPrompt && tokens < 2 * plan.capacity; tokens *= 2) {
        SequencePlanImpl wide             = plan;
        wide.prefill_chunk                = tokens;
        const PersistentLayout persistent = plan.model->persistent_layout(wide);
        const std::size_t columns         = chunk_bytes(persistent);
        if (persistent.bytes - columns != rest) { break; }
        const WorkspacePlan workspace = plan.model->workspace_plan(wide);
        const std::size_t work        = aligned(
            std::max({workspace.text_prefill, workspace.mtp_prefill, workspace.dflash_context}));
        out.push_back({.tokens = tokens, .work = work, .bytes = work + columns});
    }
    return out;
}

const LentWidth* lent_width(std::span<const LentWidth> widths, const LentPrices& prices,
                            std::size_t lendable_bytes, std::uint32_t chunk,
                            std::uint32_t tokens) noexcept {
    // The part of a prompt's time that the copies run beside: the attention and the recurrences.
    // Served prompts of 30,000 tokens on an RTX 3060, 3090 and 4070 Ti: of the time expected
    // without the offload 0.4 hides what they hid (DECISIONS 340).
    constexpr double kBeside = 0.4;
    const auto waited        = [&](std::uint32_t width, std::size_t lent) {
        const double calls  = std::ceil(static_cast<double>(tokens) / width);
        const double link   = prices.link_rate > 0 ? prices.link_rate : 1.0;
        const double beside = prices.prompt_rate > 0 && prices.link_rate > 0
                                         ? kBeside * tokens / calls / prices.prompt_rate
                                         : 0.0;
        const auto copied   = static_cast<double>(prices.missed_bytes + lent);
        // The lent experts are missed by the call too, and copied once more to their slots.
        return calls * (std::max(0.0, copied / link - beside) + static_cast<double>(lent) / link);
    };
    const LentWidth* best = nullptr;
    double least          = waited(chunk, 0);
    for (const LentWidth& w : widths) {
        if (w.bytes > lendable_bytes) { break; }
        if (const double seconds = waited(w.tokens, w.bytes); seconds < least) {
            least = seconds;
            best  = &w;
        }
    }
    return best;
}

LentPrompt::LentPrompt(ExpertCache& cache, const LentWidth& width, const ArenaPage& page,
                       const Tensor& hidden, DFlashPersistentState* dflash, cudaStream_t stream)
    : cache_(cache), dflash_(dflash), stream_(stream), memory_(cache.lend(width.bytes, stream)),
      work(DeviceSpan{memory_.data, width.work, page}) {
    std::size_t at    = width.work;
    const auto placed = [&](const Tensor& own) {
        auto* data = static_cast<std::byte*>(memory_.data) + at;
        Tensor t =
            own.ne[1] == 1
                ? Tensor(data, own.dtype, {static_cast<std::int32_t>(width.tokens)})
                : Tensor(data, own.dtype, {own.ne[0], static_cast<std::int32_t>(width.tokens)});
        at += aligned(t.bytes());
        return t;
    };
    prefill_hidden = placed(hidden);
    if (dflash_ != nullptr) {
        own_features_              = dflash_->prefill_features;
        own_positions_             = dflash_->prefill_positions;
        dflash_->prefill_features  = placed(own_features_);
        dflash_->prefill_positions = placed(own_positions_);
    }
}

LentPrompt::~LentPrompt() {
    if (dflash_ != nullptr) {
        dflash_->prefill_features  = own_features_;
        dflash_->prefill_positions = own_positions_;
    }
    try {
        cache_.take_back(stream_);
    } catch (const std::exception& e) {
        // The device has failed: the call that lent the memory reports it.
        std::fprintf(stderr, "expert cache | its experts did not come back: %s\n", e.what());
    }
}

} // namespace ninferno::models::qwen3_5::detail
