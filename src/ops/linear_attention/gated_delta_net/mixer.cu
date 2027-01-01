// The launch of a verify call's convolution, recurrence and gated norm in one kernel (mixer.cuh).
#include "ops/linear_attention/gated_delta_net/mixer.cuh"

#include "ops/linear_attention/gated_delta_net/launch.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail::gated_delta_net {
namespace {

// The call's counters, zero between grids: one for the grid and one for each value head of each
// row. On an arena with a page of tickets they are the words of the generic MoE's fused combine:
// the grids of one stream, each done with them before the next looks. Else they are zeroed behind
// the inverse norms, whose tensor holds 16 times what the norms take.
constexpr int kCounters = arena_tickets::kMoeCombine;
static_assert(kCounters + 1 + mixer::kMostHeads * 8 <= arena_tickets::kMoeLogits);

unsigned* counters(const GdnMixRecord& r, WorkspaceArena& workspace, cudaStream_t stream) {
    if (int* page = workspace.ticket_page(); page != nullptr) {
        return reinterpret_cast<unsigned*>(page + kCounters);
    }
    const std::int64_t norms = 2LL * r.query.ne[1] * r.query.ne[2] * r.query.ne[3];
    auto* words              = static_cast<unsigned*>(r.value.data) + norms;
    const std::size_t bytes  = sizeof(unsigned) * (1 + std::size_t(r.out.ne[1]) * r.out.ne[3]);
    CUDA_CHECK(cudaMemsetAsync(words, 0, bytes, stream));
    return words;
}

template <RmsEpilogue Gate, class StateT>
void launch(const GdnMixRecord& r, WorkspaceArena& workspace, cudaStream_t stream) {
    const auto of = [](const Tensor& t, auto* type) { return static_cast<decltype(type)>(t.data); };
    const auto* const none = static_cast<const std::int32_t*>(nullptr);
    __nv_bfloat16* bf16    = nullptr;
    __nv_bfloat162* pairs  = nullptr;
    unsigned* words        = counters(r, workspace, stream);
    MixCall<StateT> c{
        of(r.projected, bf16),
        of(r.conv_weight, bf16),
        of(r.conv_states, bf16),
        of(r.g, static_cast<float*>(nullptr)),
        of(r.beta, static_cast<float*>(nullptr)),
        of(r.ssm_states, static_cast<StateT*>(nullptr)),
        of(r.valid_columns, none),
        of(r.initial_state_slots, none),
        r.sides != nullptr ? of(r.sides->places, none) : none,
        r.sides != nullptr ? of(r.sides->chain_columns, none) : none,
        of(r.key_record, bf16),
        of(r.value_record, bf16),
        of(r.gate_record, static_cast<uint2*>(nullptr)),
        of(r.norm, pairs),
        of(r.gate, pairs),
        {of(r.query, bf16), of(r.key, bf16)},
        of(r.value, static_cast<float*>(nullptr)),
        of(r.recurrent, bf16),
        of(r.out, pairs),
        words,
        words + 1,
        head_map::of(r.query.ne[1], r.out.ne[1]),
        r.out.ne[2],
        r.out.ne[3],
        r.groups,
        r.scale,
        r.eps,
    };
    if (r.owed != nullptr) {
        c.owed_key   = of(r.owed->key, bf16);
        c.owed_value = of(r.owed->value, bf16);
        c.owed_gate  = of(r.owed->gate, static_cast<uint2*>(nullptr));
        c.owed_words = of(r.owed->slots, none);
        c.owed_width = r.owed->key.ne[2];
    }
    int producers = mixer::convolvers(c.heads.H_qk, c.width, c.batches);
    // Where the device has PDL the state loads go out under the projection's tail.
    const bool early = device_class().features.pdl;
#if NINFERNO_BUILD_ARCH >= 80
    if constexpr (std::is_same_v<StateT, __half>) {
        // A CTA for a whole head, half an SM's threads: between half a CTA and one an SM. With
        // fewer heads SMs stand empty, and a second wave costs more than the kernel saves
        // (DECISIONS 422).
        const int heads = c.heads.H_v * c.batches;
        const int sms   = device_class().sms;
        if (r.owed == nullptr && r.sides == nullptr && c.width >= 2 && c.width <= 8 &&
            heads * 2 >= sms && heads <= sms) {
            const size_t bytes = c.width * sizeof(MixHeadStage::Token);
            CUDA_CHECK(pdl::launch({dim3(unsigned(heads)), dim3(1024), bytes, stream}, early, false,
                                   gdn_mix_head_kernel<Gate>, c));
            return;
        }
    }
#endif
    const auto start = [&](auto kernel, std::size_t shared) {
        const int ctas = producers + mixer::kTiles * c.heads.H_v * c.batches;
        const pdl::LaunchConfig config{
            dim3(static_cast<unsigned>(ctas)), dim3(mixer::kThreads),
            static_cast<std::size_t>(c.width) * mixer::kStageBytes + shared, stream};
        CUDA_CHECK(pdl::launch(config, early, false, kernel, c));
    };
    if (r.owed != nullptr) {
        const auto kernel = r.sides == nullptr     ? gdn_mix_owed_kernel<Gate, false, StateT>
                            : c.width < 12         ? gdn_mix_owed_kernel<Gate, true, StateT>
                            : c.width <= kWarpSize ? gdn_mix_owed_kernel<Gate, true, StateT, 1>
                                                   : gdn_mix_owed_kernel<Gate, true, StateT, 2>;
        return start(kernel, std::size_t(c.owed_width) * kFoldStageBytes);
    }
    auto kernel = gdn_mix_record_kernel<Gate, false, StateT>;
    if (r.sides != nullptr) {
        // One parent word per lane suffices through 32 columns. Smaller
        // trees do not consistently amortize constructing even one mask.
        if (c.width < 12)
            kernel = gdn_mix_record_kernel<Gate, true, StateT>;
        else if (c.width <= kWarpSize)
            kernel = gdn_mix_record_kernel<Gate, true, StateT, 1>;
        else
            kernel = gdn_mix_record_kernel<Gate, true, StateT, 2>;
    }
    // A packed CTA trades registers for more independent loads. A warp can
    // stage one token in this layout. Above four tokens the second trip
    // needs enough work to keep two waves of eight packed blocks busy.
    if constexpr (std::is_same_v<StateT, __half>) {
        const int blocks_per_sm = c.width <= mixer::kWarps ? 12 : 16;
        const auto tiles        = std::int64_t{mixer::kTiles} * c.heads.H_v * c.batches;
        const bool packed       = c.width < 12 && tiles > blocks_per_sm * device_class().sms;
        // A short sigmoid norm can pay for packed loads even on the first wave.
        // SiLU only takes the short form where the packed grid already won.
        // Limit this to two waves of eight readers per SM. Deeper grids
        // saw little benefit and sometimes lost to the regular packed path.
        if (r.sides == nullptr && c.width >= 2 && c.width <= mixer::kWarps &&
            tiles >= 128 * mixer::kTiles && tiles <= 16 * device_class().sms &&
            (packed || Gate == RmsEpilogue::GatedSigmoid)) {
            kernel    = gdn_mix_record_short_kernel<Gate>;
            producers = mixer::head_convolvers(c.heads.H_qk, c.width, c.batches);
        } else if (packed) {
            kernel = r.sides != nullptr ? gdn_mix_packed_kernel<Gate, true>
                                        : gdn_mix_packed_kernel<Gate, false>;
        }
    }
    start(kernel, 0);
}

template <RmsEpilogue Gate>
void launch_state(const GdnMixRecord& r, WorkspaceArena& workspace, cudaStream_t stream) {
    switch (r.ssm_states.dtype) {
    case DType::FP32:
        return launch<Gate, float>(r, workspace, stream);
    case DType::FP16:
        return launch<Gate, __half>(r, workspace, stream);
    case DType::BF16:
        return launch<Gate, __nv_bfloat16>(r, workspace, stream);
    default:
        throw std::invalid_argument("gated_delta_net_mix_record: the state must be FP32, FP16 or "
                                    "BF16");
    }
}

} // namespace

void launch_mix_record(const GdnMixRecord& record, WorkspaceArena& workspace, cudaStream_t stream) {
    if (record.activation == GateActivation::Sigmoid) {
        launch_state<RmsEpilogue::GatedSigmoid>(record, workspace, stream);
    } else {
        launch_state<RmsEpilogue::Gated>(record, workspace, stream);
    }
}

} // namespace ninferno::ops::detail::gated_delta_net
