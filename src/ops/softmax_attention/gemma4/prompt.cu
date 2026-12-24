#include "ops/softmax_attention/gemma4/prompt.h"

#include "core/device.h"
#include "core/device_class.h"
#include "core/per_device.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/common/math.h"
#include "ops/softmax_attention/gemma4/launch_args.cuh"
#include "ops/softmax_attention/gemma4/prompt.cuh"

#include <cstdint>

namespace ninferno::ops::detail {
namespace {

// The architectures whose rows are E4M3 (row_codec.h) and whose MMAs take them.
constexpr bool built(int arch) { return arch >= 89; }

template <int D>
void launch_rows(const Gemma4AttentionArgs& args, std::int32_t batch, cudaStream_t stream) {
    using Tile        = Gemma4PromptTile<D>;
    const auto kernel = gemma4_prompt_kernel<D>;
    static ::ninferno::PerDevice<bool> raised;
    ::ninferno::allow_dynamic_smem(raised, kernel, Tile::Bytes);
    const std::int32_t rows = args.tokens * (args.q_heads / args.kv_heads);
    const dim3 grid(static_cast<unsigned>(div_up(rows, Tile::Rows)),
                    static_cast<unsigned>(args.kv_heads));
    for (std::int32_t b = 0; b < batch; ++b) {
        kernel<<<grid, Tile::Threads, Tile::Bytes, stream>>>(gemma4_batch_row_args(args, b, D));
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

bool gemma4_prompt_takes(int arch, std::int32_t head_dim, std::int32_t q_heads,
                         std::int32_t kv_heads, std::int32_t tokens, bool unit_codes, bool sinks) {
    const std::int32_t group = q_heads / kv_heads;
    return built(arch) && unit_codes && !sinks && tokens > kGemma4DecodeMaxTokens &&
           (head_dim == 256 || head_dim == 512) && (group & (group - 1)) == 0 &&
           !invariant_routes_active();
}

void gemma4_prompt_launch(const Gemma4AttentionLaunch& launch, std::int32_t batch,
                          cudaStream_t stream) {
    if constexpr (built(kGemma4BuildArch)) {
        const Gemma4AttentionArgs args = gemma4_attention_args(launch);
        if (launch.q.ne[0] == 256) {
            launch_rows<256>(args, batch, stream);
        } else {
            launch_rows<512>(args, batch, stream);
        }
    }
}

} // namespace ninferno::ops::detail
