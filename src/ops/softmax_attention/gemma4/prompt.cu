#include "ops/softmax_attention/gemma4/prompt.h"

#include "core/device.h"
#include "core/device_class.h"
#include "core/per_device.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/softmax_attention/gemma4/launch_args.cuh"
#include "ops/softmax_attention/gemma4/prompt.cuh"
#include "ops/softmax_attention/gemma4/prompt_int8.cuh"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>

namespace ninferno::ops::detail {
namespace {

// The architectures whose MMAs take the codes of their rows (row_codec.h): int8, from sm_89 on
// E4M3.
constexpr bool built(int arch) { return arch >= 80; }

template <int D, int R, bool Sweep>
struct PromptKernel {
    using Tile =
        std::conditional_t<kGemma4RowInt8, Gemma4Int8PromptTile<D, R>, Gemma4PromptTile<D, R>>;

    static constexpr auto run() {
        if constexpr (kGemma4RowInt8) {
            if constexpr (Tile::Line) {
                return gemma4_int8_prompt_line_kernel<D, false>;
            } else {
                return gemma4_int8_prompt_kernel<D, Sweep>;
            }
        } else if constexpr (Tile::Line) {
            return gemma4_prompt_line_kernel<D>;
        } else {
            return gemma4_prompt_kernel<D, Sweep>;
        }
    }
};

// The alignment of a call's two buffers.
constexpr std::size_t kScratchSlack = 512;

std::atomic<int> g_slots{0}; // gemma4_prompt_set_slots

// How many SMs a schedule counts on.
int prompt_slots() {
    const int slots = g_slots.load(std::memory_order_relaxed);
    return slots > 0 ? slots : device_class().sms;
}

template <int D, int R, bool Sweep>
void launch(const Gemma4AttentionArgs& args, const Gemma4PromptWork& work, int ctas,
            cudaStream_t stream) {
    using Kernel      = PromptKernel<D, R, Sweep>;
    using Tile        = typename Kernel::Tile;
    const auto kernel = Kernel::run();
    static ::ninferno::PerDevice<bool> raised;
    ::ninferno::allow_dynamic_smem(raised, kernel, Tile::Bytes);
    kernel<<<ctas, Tile::Threads, Tile::Bytes, stream>>>(args, work);
    CUDA_CHECK(cudaGetLastError());
}

// A call in items of R rows, as `schedule` deals them (prompt_cut.h).
template <int D, int R>
void launch_call(const Gemma4AttentionArgs& args, std::int32_t batch,
                 const Gemma4PromptSchedule& schedule, WorkspaceArena& workspace,
                 cudaStream_t stream) {
    using Shape    = Gemma4PromptShape<D, R>;
    const bool cut = Shape::Cuts && schedule.sweeps + schedule.parts > 0;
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
        if constexpr (Shape::Cuts) {
            work.part = 0;
            do {
                work.sweeps = work.part == 0 ? work.swept : 0;
                work.parts  = std::min(schedule.a_launch, schedule.parts - work.part);
                work.last   = work.part + work.parts == schedule.parts ? 1 : 0;
                if (work.sweeps == 0) {
                    launch<D, R, false>(row, work, work.parts, stream);
                } else if constexpr (!Shape::Line) {
                    launch<D, R, true>(row, work, work.sweeps + work.parts, stream);
                }
                if (work.parts > 0) {
                    gemma4_prompt_merge_kernel<D, R>
                        <<<work.tail * Shape::Folders, 32, 0, stream>>>(row, work);
                    CUDA_CHECK(cudaGetLastError());
                }
                work.part += work.parts;
            } while (work.part < schedule.parts);
        }
    }
}

} // namespace

void gemma4_prompt_set_slots(int slots) { g_slots.store(slots, std::memory_order_relaxed); }

bool gemma4_prompt_takes(int arch, std::int32_t head_dim, std::int32_t q_heads,
                         std::int32_t kv_heads, std::int32_t window, std::int32_t tokens,
                         bool coded, bool sinks) {
    const std::int32_t group = q_heads / kv_heads;
    return built(arch) && coded && !sinks &&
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

namespace {

// The launches are templates of the build's architecture: an untaken `if constexpr` of a plain
// function still compiles its kernels.
template <int Arch>
void prompt_launch(const Gemma4AttentionLaunch& call, std::int32_t batch, std::int32_t keys,
                   WorkspaceArena& workspace, cudaStream_t stream) {
    if constexpr (built(Arch)) {
        const Gemma4AttentionArgs args = gemma4_attention_args(call);
        const auto launch_in           = [&]<int D>() {
            const auto schedule =
                gemma4_prompt_schedule(D, args.tokens, args.q_heads / args.kv_heads, args.kv_heads,
                                                 keys, prompt_slots(), kGemma4RowInt8);
            if (schedule.rows == kGemma4PromptNarrowRows) {
                launch_call<D, kGemma4PromptNarrowRows>(args, batch, schedule, workspace, stream);
            } else {
                launch_call<D, kGemma4PromptItemRows>(args, batch, schedule, workspace, stream);
            }
        };
        if (call.q.ne[0] == kGemma4PromptCutHeadDim) {
            launch_in.template operator()<kGemma4PromptCutHeadDim>();
        } else {
            launch_in.template operator()<256>();
        }
    }
}

} // namespace

void gemma4_prompt_launch(const Gemma4AttentionLaunch& call, std::int32_t batch, std::int32_t keys,
                          WorkspaceArena& workspace, cudaStream_t stream) {
    prompt_launch<kGemma4BuildArch>(call, batch, keys, workspace, stream);
}

bool gemma4_step_takes(int arch, std::int32_t head_dim, std::int32_t q_heads, std::int32_t kv_heads,
                       std::int32_t window, bool coded, bool sinks) {
    const std::int32_t group = q_heads / kv_heads;
    return gemma4_rows_turned_on(arch) && coded && !sinks && !prefill_routes_active() &&
           !invariant_routes_active() &&
           (head_dim == 256 || (head_dim == kGemma4PromptCutHeadDim && window == 0)) &&
           (group & (group - 1)) == 0;
}

Gemma4DecodePlan gemma4_step_plan(std::int32_t q_heads, std::int32_t kv_heads, std::int32_t window,
                                  std::int32_t tokens, std::int32_t batch) {
    Gemma4DecodePlan plan;
    plan.line       = true;
    plan.rows       = tokens * (q_heads / kv_heads);
    plan.warp_rows  = 1;
    plan.row_groups = div_up(plan.rows, kGemma4PromptNarrowRows);
    plan.splits =
        gemma4_step_splits(plan.row_groups, kv_heads * batch, window, tokens, prompt_slots());
    return plan;
}

namespace {

template <int Arch>
void step_launch(const Gemma4AttentionArgs& args, std::int32_t head_dim, dim3 grid,
                 cudaStream_t stream) {
    if constexpr (gemma4_rows_turned_on(Arch)) {
        const auto launch_in = [&]<int D>() {
            using Tile        = Gemma4Int8PromptTile<D, kGemma4PromptNarrowRows>;
            const auto kernel = gemma4_int8_prompt_line_kernel<D, true>;
            static ::ninferno::PerDevice<bool> raised;
            ::ninferno::allow_dynamic_smem(raised, kernel, Tile::Bytes);
            kernel<<<grid, Tile::Threads, Tile::Bytes, stream>>>(args, Gemma4PromptWork{});
            CUDA_CHECK(cudaGetLastError());
        };
        if (head_dim == kGemma4PromptCutHeadDim) {
            launch_in.template operator()<kGemma4PromptCutHeadDim>();
        } else {
            launch_in.template operator()<256>();
        }
    }
}

} // namespace

void gemma4_step_launch(const Gemma4AttentionArgs& args, std::int32_t head_dim, dim3 grid,
                        cudaStream_t stream) {
    step_launch<kGemma4BuildArch>(args, head_dim, grid, stream);
}

} // namespace ninferno::ops::detail
