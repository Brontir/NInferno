#pragma once
// A prompt's call wider than the start's chunk, in memory that the expert offload's cache lends for
// the time of the call (DECISIONS 340). Such a call copies the experts the cache lacks once, not
// once a chunk; the memory it needs would hold experts for the rest of the time.
#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninferno::models {
class ExpertCache;
}

namespace ninferno::models::qwen3_5::detail {

struct DFlashPersistentState;
struct SequencePlanImpl;

// The widest: the attention and the recurrence of a call hide the copies of the next layer's
// experts by then, and a wider one has nothing left to save (DECISIONS 339).
inline constexpr std::uint32_t kWidestLentPrompt = 32768;

struct LentWidth {
    std::uint32_t tokens = 0;
    std::size_t work     = 0; // the call's workspace, at the front
    std::size_t bytes    = 0; // and behind it what else the program sizes by its chunk
};

// The doublings of the plan's chunk, up to the context, that `plan`'s model can run a prompt's call
// of in lent memory. None where more of its state than the prompt's hidden states and the drafter's
// features follows the chunk (rings that hold a whole call).
[[nodiscard]] std::vector<LentWidth> lent_widths(const SequencePlanImpl& plan);

// What a prompt's calls cost beyond their computing, on this board.
struct LentPrices {
    std::size_t missed_bytes = 0; // the experts without a slot: what every call copies
    double link_rate         = 0; // bytes a second to the device; 0: unknown, any
    double prompt_rate       = 0; // EngineOptions::prompt_rate; 0: unknown, nothing is hidden
};

// The width at which the calls over `tokens` wait the shortest for copies, those of the experts
// that make room and come back after each call among them; null: the start's own chunk. A call
// hides the copies that its attention and recurrences take longer than.
[[nodiscard]] const LentWidth* lent_width(std::span<const LentWidth> widths,
                                          const LentPrices& prices, std::size_t lendable_bytes,
                                          std::uint32_t chunk, std::uint32_t tokens) noexcept;

// The memory of one unit's calls at `width`, lent from the first of them to the end of the scope;
// `page`: of the arena whose place it takes. The drafter's prompt tensors lie in it meanwhile.
class LentPrompt {
public:
    LentPrompt(ExpertCache& cache, const LentWidth& width, const ArenaPage& page,
               const Tensor& prefill_hidden, DFlashPersistentState* dflash, cudaStream_t stream);
    ~LentPrompt();
    LentPrompt(const LentPrompt&)            = delete;
    LentPrompt& operator=(const LentPrompt&) = delete;

private:
    ExpertCache& cache_;
    DFlashPersistentState* dflash_;
    cudaStream_t stream_;
    DeviceSpan memory_;
    Tensor own_features_, own_positions_;

public:
    WorkspaceArena work;
    Tensor prefill_hidden;
};

} // namespace ninferno::models::qwen3_5::detail
