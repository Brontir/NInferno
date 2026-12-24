#include "ops/softmax_attention/gemma4/prompt.h"

#include "core/device.h"
#include "core/device_class.h"
#include "core/per_device.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/softmax_attention/gemma4/launch_args.cuh"
#include "ops/softmax_attention/gemma4/prompt.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace ninferno::ops::detail {
namespace {

// The architectures whose rows are E4M3 (row_codec.h) and whose MMAs take them.
constexpr bool built(int arch) { return arch >= 89; }

// The alignment of a call's two buffers.
constexpr std::size_t kScratchSlack = 512;

std::atomic<int> g_slots{0}; // gemma4_prompt_set_slots

// How many CTAs of heads of 512 run at a time.
int prompt_slots() {
    const int slots = g_slots.load(std::memory_order_relaxed);
    return slots > 0 ? slots : device_class().sms;
}

template <int D, int R, bool Sweep>
void launch(const Gemma4AttentionArgs& args, const Gemma4PromptWork& work, int ctas,
            cudaStream_t stream) {
    using Tile        = Gemma4PromptTile<D, R>;
    const auto kernel = gemma4_prompt_kernel<D, R, Sweep>;
    static ::ninferno::PerDevice<bool> raised;
    ::ninferno::allow_dynamic_smem(raised, kernel, Tile::Bytes);
    kernel<<<ctas, Tile::Threads, Tile::Bytes, stream>>>(args, work);
    CUDA_CHECK(cudaGetLastError());
}

// A call of heads of 256.
void launch_sliding(const Gemma4AttentionArgs& args, std::int32_t batch, cudaStream_t stream) {
    constexpr int D = 256, R = kGemma4PromptItemRows;
    Gemma4PromptWork work{};
    work.row_blocks = gemma4_prompt_row_blocks(args.tokens, args.q_heads / args.kv_heads);
    for (std::int32_t b = 0; b < batch; ++b) {
        launch<D, R, false>(gemma4_batch_row_args(args, b, D), work,
                            work.row_blocks * args.kv_heads, stream);
    }
}

// A full layer's, in items of R rows (prompt_cut.h).
template <int R>
void launch_full(const Gemma4AttentionArgs& args, std::int32_t batch,
                 const Gemma4PromptSchedule& schedule, bool cut, WorkspaceArena& workspace,
                 cudaStream_t stream) {
    constexpr int D = kGemma4PromptCutHeadDim;
    Gemma4PromptWork work{};
    work.row_blocks = schedule.items / args.kv_heads;
    work.swept      = schedule.sweeps;
    work.tail       = cut ? schedule.items - schedule.sweeps : 0;
    auto scope      = workspace.scope();
    if (cut) {
        const auto sums = [&](int count) {
            return static_cast<float4*>(
                workspace.alloc_bytes(count * gemma4_prompt_sum_bytes(R)).data);
        };
        work.states = sums(schedule.items);
        if (schedule.parts > 0) { work.sums = sums(schedule.a_launch); }
    }
    for (std::int32_t b = 0; b < batch; ++b) {
        const Gemma4AttentionArgs row = gemma4_batch_row_args(args, b, D);
        if (!cut) {
            launch<D, R, false>(row, work, schedule.items, stream);
            continue;
        }
        work.part = 0;
        do {
            work.sweeps = work.part == 0 ? work.swept : 0;
            work.parts  = std::min(schedule.a_launch, schedule.parts - work.part);
            work.last   = work.part + work.parts == schedule.parts ? 1 : 0;
            if (work.sweeps == 0) {
                launch<D, R, false>(row, work, work.parts, stream);
            } else if constexpr (R == kGemma4PromptItemRows) {
                launch<D, R, true>(row, work, work.sweeps + work.parts, stream);
            }
            if (work.parts > 0) {
                gemma4_prompt_merge_kernel<D, R>
                    <<<work.tail * Gemma4PromptShape<D, R>::Folders, 32, 0, stream>>>(row, work);
                CUDA_CHECK(cudaGetLastError());
            }
            work.part += work.parts;
        } while (work.part < schedule.parts);
    }
}

} // namespace

void gemma4_prompt_set_slots(int slots) { g_slots.store(slots, std::memory_order_relaxed); }

bool gemma4_prompt_takes(int arch, std::int32_t head_dim, std::int32_t q_heads,
                         std::int32_t kv_heads, std::int32_t window, std::int32_t tokens,
                         bool unit_codes, bool sinks) {
    const std::int32_t group = q_heads / kv_heads;
    return built(arch) && unit_codes && !sinks &&
           (tokens > kGemma4DecodeMaxTokens || prefill_routes_active()) &&
           (head_dim == 256 || (head_dim == kGemma4PromptCutHeadDim && window == 0)) &&
           (group & (group - 1)) == 0 && !invariant_routes_active();
}

std::size_t gemma4_prompt_scratch(std::int32_t head_dim, std::int32_t q_heads,
                                  std::int32_t kv_heads, std::int32_t window, std::int32_t tokens,
                                  std::int32_t keys) {
    // By the board's architecture: a plan may be for another than the build's.
    const DeviceClass& board = device_class();
    if (!built(board.major * 10 + board.minor) || invariant_routes_active() ||
        !gemma4_prompt_cuts(head_dim, window, keys)) {
        return 0;
    }
    return gemma4_prompt_sums_bytes(tokens, q_heads / kv_heads, kv_heads, keys, prompt_slots()) +
           kScratchSlack;
}

void gemma4_prompt_launch(const Gemma4AttentionLaunch& call, std::int32_t batch, std::int32_t keys,
                          WorkspaceArena& workspace, cudaStream_t stream) {
    if constexpr (built(kGemma4BuildArch)) {
        const Gemma4AttentionArgs args = gemma4_attention_args(call);
        if (call.q.ne[0] == 256) {
            launch_sliding(args, batch, stream);
            return;
        }
        const auto schedule = gemma4_prompt_schedule(args.tokens, args.q_heads / args.kv_heads,
                                                     args.kv_heads, keys, prompt_slots());
        const bool cut      = gemma4_prompt_blocks(keys) > 1;
        if (schedule.rows == kGemma4PromptNarrowRows) {
            launch_full<kGemma4PromptNarrowRows>(args, batch, schedule, cut, workspace, stream);
        } else {
            launch_full<kGemma4PromptItemRows>(args, batch, schedule, cut, workspace, stream);
        }
    }
}

} // namespace ninferno::ops::detail
