// Implements: include/ninferno/ops/speculative_round.h
// Match: validated speculative state and BF16 verification logits.
// Algorithm assumptions: the shared sampling layout selects either one block
// or a two-launch partial/group pipeline without host reads of device config.
#include "ops/launcher/speculative_round.h"

#include "ops/common/math.h"
#include "ops/kernel/speculative_round.cuh"
#include "core/device.h"
#include "core/decode_graph.h"
#include "core/device_class.h"

#include <algorithm>
#include <cstdint>

namespace ninferno::ops::detail {

namespace {

bool by_column_grid(int batch, int cols, int groups) {
    return static_cast<std::int64_t>(batch) * cols * groups >= 256;
}

// A pair of descending lists needs one warp. On a busy grid, launch exactly
// those warps. Schedule each column across requests before moving to later
// columns: short chains can put a long unused tail behind the active prefix.
template <bool Sparse, class... Args>
void launch_speculative_groups(int batch, int cols, int groups, cudaStream_t stream, Args... args) {
    constexpr int kMergeThreads = (kSamplerPartialsPerGroup / 2) * kWarpSize;
    if (by_column_grid(batch, cols, groups)) {
        const dim3 grid(groups, batch, cols);
        speculative_sampling_group_finalize_kernel<Sparse, true>
            <<<grid, kMergeThreads, 0, stream>>>(args...);
    } else {
        const dim3 grid(groups, cols, batch);
        speculative_sampling_group_finalize_kernel<Sparse, false>
            <<<grid, kSamplerGroupBlock, 0, stream>>>(args...);
    }
}

} // namespace

void speculative_prepare_verify_inputs_launch(const Tensor& anchors, const Tensor& drafts,
                                              const Tensor& base_positions,
                                              const Tensor& current_extents, Tensor& verify_ids,
                                              Tensor& positions, cudaStream_t stream) {
    constexpr int kBlock = 32;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    const dim3 grid(static_cast<unsigned int>(div_up(k + 1, kBlock)),
                    static_cast<unsigned int>(batch));
    const auto input = [](const Tensor& t) { return static_cast<const std::int32_t*>(t.data); };
    auto* ids        = static_cast<std::int32_t*>(verify_ids.data);
    auto* pos        = static_cast<std::int32_t*>(positions.data);
    if (grid.x <= 4) {
        speculative_prepare_verify_positions_kernel<<<dim3(1, batch), grid.x * kBlock, 0, stream>>>(
            input(anchors), input(drafts), input(base_positions), input(current_extents), ids, pos,
            k);
    } else {
        speculative_prepare_verify_inputs_kernel<<<grid, kBlock, 0, stream>>>(
            input(anchors), input(drafts), input(base_positions), input(current_extents), ids, pos,
            k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void speculative_prepare_verify_ids_launch(const Tensor& anchors, const Tensor& drafts,
                                           const Tensor& current_extents, Tensor& verify_ids,
                                           cudaStream_t stream) {
    constexpr int kBlock = 32;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    const dim3 grid(static_cast<unsigned int>(div_up(k + 1, kBlock)),
                    static_cast<unsigned int>(batch));
    speculative_prepare_verify_inputs_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(anchors.data),
        static_cast<const std::int32_t*>(drafts.data), nullptr,
        static_cast<const std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(verify_ids.data), nullptr, k);
    CUDA_CHECK(cudaGetLastError());
}

void speculative_take_dictated_drafts_launch(Tensor& drafts, const Tensor& dictates,
                                             const Tensor& epoch, const std::int32_t* host_drafts,
                                             const std::uint32_t* host_release,
                                             const SamplingConfig* configs, cudaStream_t stream) {
    speculative_take_dictated_drafts_kernel<<<drafts.ne[1], kWarpSize, 0, stream>>>(
        static_cast<std::int32_t*>(drafts.data), static_cast<const std::int32_t*>(dictates.data),
        static_cast<const std::uint32_t*>(epoch.data), host_drafts, host_release, configs,
        drafts.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

void speculative_accept_greedy_drafts_launch(const Tensor& target_tokens, const Tensor& logits,
                                             const Tensor& drafts, const Tensor& current_extents,
                                             Tensor& lengths, Tensor& anchors,
                                             Tensor& licensed_tokens, Tensor& licensed_counts,
                                             Tensor& accepted, std::int32_t token_domain,
                                             const SamplingConfig* configs, DeviceSpan workspace,
                                             cudaStream_t stream,
                                             const SpeculativeSideDrafts* side_drafts) {
    const SpeculativeSides sides =
        side_drafts == nullptr
            ? SpeculativeSides{}
            : SpeculativeSides{static_cast<const std::int32_t*>(side_drafts->valid_columns.data),
                               static_cast<const std::int32_t*>(side_drafts->places.data),
                               static_cast<std::int32_t*>(side_drafts->last_columns.data),
                               static_cast<std::int32_t*>(side_drafts->moved_from.data),
                               static_cast<std::int32_t*>(side_drafts->moved_to.data)};
    const std::int32_t physical_rows     = logits.ne[0];
    const std::int32_t cols              = drafts.ne[0] + 1;
    const std::int32_t batch             = drafts.ne[1];
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, cols);
    if (!layout.multiblock) {
        speculative_accept_greedy_drafts_kernel<<<batch, kSamplerBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(target_tokens.data),
            static_cast<const __nv_bfloat16*>(logits.data),
            static_cast<const std::int32_t*>(drafts.data),
            static_cast<const std::int32_t*>(current_extents.data),
            static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
            static_cast<std::int32_t*>(licensed_tokens.data),
            static_cast<std::int32_t*>(licensed_counts.data),
            static_cast<std::int32_t*>(accepted.data), configs, token_domain, physical_rows,
            drafts.ne[0], sides);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(partial_blocks),
                            static_cast<unsigned int>(cols), static_cast<unsigned int>(batch));
    speculative_sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(current_extents.data), configs, token_domain,
        physical_rows, cols, drafts.ne[0], scratch, layout.bytes, sides);
    CUDA_CHECK(cudaGetLastError());
    const auto first = static_cast<std::int64_t>(partial_blocks) * cols * batch >= 8192
                           ? DecodeGraphDefinition::last_kernel(stream)
                           : nullptr;
    launch_speculative_groups<false>(
        batch, cols, groups, stream, static_cast<const std::int32_t*>(target_tokens.data),
        static_cast<const std::int32_t*>(drafts.data), nullptr, nullptr,
        static_cast<const std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
        static_cast<std::int32_t*>(licensed_tokens.data),
        static_cast<std::int32_t*>(licensed_counts.data), static_cast<std::int32_t*>(accepted.data),
        configs, token_domain, cols, partial_blocks, groups, scratch, layout.bytes, sides);
    CUDA_CHECK(cudaGetLastError());
    // Group zero and column zero already own every unadjusted greedy
    // transition. The finalizer maps the request axis by grid density.
    if (first) {
        const bool by_column = by_column_grid(batch, cols, groups);
        DecodeGraphDefinition::mark_pair(stream, first,
                                         by_column ? dim3(1, batch, 1) : dim3(1, 1, batch), batch);
    }
}

void speculative_accept_sparse_drafts_launch(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
    Tensor& round_lengths, Tensor& round_anchors, Tensor& licensed_tokens, Tensor& licensed_counts,
    Tensor& accepted_drafts, std::int32_t token_domain, const SamplingConfig* configs,
    bool raw_greedy, DeviceSpan workspace, cudaStream_t stream) {
    const std::int32_t batch = drafts.ne[1];
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t cols  = k + 1;
    if (raw_greedy) {
        speculative_accept_sparse_warp_greedy_kernel<<<1, 32 * batch, 0, stream>>>(
            static_cast<const int*>(target_tokens.data), static_cast<const int*>(drafts.data),
            static_cast<const int*>(current_extents.data), static_cast<int*>(round_lengths.data),
            static_cast<int*>(round_anchors.data), static_cast<int*>(licensed_tokens.data),
            static_cast<int*>(licensed_counts.data), static_cast<int*>(accepted_drafts.data), k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, cols);
    const std::int32_t partial_blocks    = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups            = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch      = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(partial_blocks),
                            static_cast<unsigned int>(cols), static_cast<unsigned int>(batch));
    speculative_sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(current_extents.data), configs, token_domain, logits.ne[0],
        cols, k, scratch, layout.bytes, SpeculativeSides{});
    CUDA_CHECK(cudaGetLastError());

    launch_speculative_groups<true>(
        batch, cols, groups, stream, static_cast<const std::int32_t*>(target_tokens.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(candidate_ids.data),
        static_cast<const float*>(proposal_q.data),
        static_cast<const std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(round_lengths.data),
        static_cast<std::int32_t*>(round_anchors.data),
        static_cast<std::int32_t*>(licensed_tokens.data),
        static_cast<std::int32_t*>(licensed_counts.data),
        static_cast<std::int32_t*>(accepted_drafts.data), configs, token_domain, cols,
        partial_blocks, groups, scratch, layout.bytes, SpeculativeSides{});

    CUDA_CHECK(cudaGetLastError());
}

void speculative_select_accepted_hidden_launch(const Tensor& hidden, const Tensor& selectors,
                                               Tensor& out, cudaStream_t stream) {
    const int rows  = hidden.ne[0];
    const int batch = hidden.ne[2];
    const auto run  = [&]<class Element>(int width, int block) {
        const dim3 grid(div_up(width, block), batch);
        speculative_select_accepted_hidden_kernel<<<grid, block, 0, stream>>>(
            static_cast<const Element*>(hidden.data),
            static_cast<const std::int32_t*>(selectors.data), static_cast<Element*>(out.data),
            width, hidden.ne[1]);
    };
    const auto bases =
        reinterpret_cast<std::uintptr_t>(hidden.data) | reinterpret_cast<std::uintptr_t>(out.data);
    // A packet CTA covers 1024 features. Preserve the scalar fan-out
    // until two waves can overlap the dependent selector reads.
    constexpr int block = 128;
    const auto full     = std::int64_t(rows / (8 * block)) * batch;
    if (rows % 8 == 0 && bases % alignof(uint4) == 0 && full >= device_class().wave(2)) {
        run.template operator()<uint4>(rows / 8, block);
    } else {
        run.template operator()<__nv_bfloat16>(rows, 256);
    }
    CUDA_CHECK(cudaGetLastError());
}

void speculative_place_side_drafts_launch(Tensor& verify_ids, Tensor& hidden,
                                          const Tensor& accepted_drafts, const Tensor& last_columns,
                                          cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int rows       = hidden.ne[0];
    const dim3 grid(static_cast<unsigned int>(std::max(1, div_up(rows, kBlock))),
                    static_cast<unsigned int>(hidden.ne[2]));
    speculative_place_side_drafts_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<std::int32_t*>(verify_ids.data), static_cast<__nv_bfloat16*>(hidden.data),
        static_cast<const std::int32_t*>(accepted_drafts.data),
        static_cast<const std::int32_t*>(last_columns.data), rows, hidden.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

void speculative_draft_columns_launch(const Tensor& choices, const Tensor& probabilities,
                                      const Tensor& anchors, const Tensor& drafts,
                                      const Tensor& base_positions, const Tensor& current_extents,
                                      const Tensor& room, const Tensor& whole_chains,
                                      SpeculativeChoiceLaw law, SpeculativeDraftColumns& out,
                                      cudaStream_t stream, const SpeculativeCopies* copies) {
    const auto ints = [](const Tensor& t) { return static_cast<const std::int32_t*>(t.data); };
    const auto made = [](Tensor& t) { return static_cast<std::int32_t*>(t.data); };
    const Tensor none{};
    const SpeculativeDraftColumnsArgs args{
        .choices        = ints(choices),
        .probabilities  = static_cast<const float*>(probabilities.data),
        .anchors        = ints(anchors),
        .drafts         = ints(drafts),
        .base_positions = ints(base_positions),
        .extents        = ints(current_extents),
        .room           = ints(room),
        .whole_chains   = ints(whole_chains),
        .copies         = ints(copies ? copies->tokens : none),
        .copy_misses    = static_cast<const float*>((copies ? copies->misses : none).data),
        .copy_counts    = ints(copies ? copies->counts : none),
        .verify_ids     = made(out.verify_ids),
        .verify_drafts  = made(out.verify_drafts),
        .positions      = made(out.positions),
        .places         = made(out.places),
        .rope_positions = made(out.rope_positions),
        .valid_columns  = made(out.valid_columns),
        .chain_extents  = made(out.chain_extents),
        .chain_columns  = made(out.chain_columns),
        .copied_drafts  = made(out.copied_drafts),
        .sharpness      = law.sharpness,
        .cover          = law.cover,
        .copy_odds      = copies ? copies->odds : 1.0F,
        .ranks          = choices.ne[0],
        .k              = drafts.ne[0],
        .cols           = out.verify_ids.ne[0]};
    speculative_draft_columns_kernel<<<drafts.ne[1], kWarpSize * args.k, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void speculative_place_side_columns_launch(Tensor& columns, const Tensor& lanes,
                                           const Tensor& accepted_drafts,
                                           const Tensor& last_columns, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const dim3 grid(static_cast<unsigned int>(div_up(columns.ne[0], kBlock)),
                    static_cast<unsigned int>(lanes.ne[0]));
    speculative_place_side_columns_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<__nv_bfloat16*>(columns.data), static_cast<const std::int32_t*>(lanes.data),
        static_cast<const std::int32_t*>(accepted_drafts.data),
        static_cast<const std::int32_t*>(last_columns.data), columns.ne[0],
        static_cast<std::int64_t>(columns.nb[2] / sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaGetLastError());
}

void proposal_remap_token_ids_launch(Tensor& proposal_tokens, const std::int32_t* id_map,
                                     std::int32_t n, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int count      = proposal_tokens.ne[0];
    const int grid       = std::max(1, div_up(count, kBlock));
    proposal_remap_token_ids_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<std::int32_t*>(proposal_tokens.data), count, id_map, n);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

template <class Launch>
void launch_continuation(const Tensor& hidden, const Tensor& selected, const Tensor& store,
                         Launch run) {
    const auto bases = reinterpret_cast<std::uintptr_t>(hidden.data) |
                       reinterpret_cast<std::uintptr_t>(selected.data) |
                       reinterpret_cast<std::uintptr_t>(store.data);
    const int rows = hidden.ne[0];
    if (rows % 8 == 0 && bases % alignof(uint4) == 0) {
        run.template operator()<uint4>(rows / 8, 128);
    } else {
        run.template operator()<__nv_bfloat16>(rows, 256);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void speculative_place_scatter_hidden_launch(Tensor& verify_ids, Tensor& hidden,
                                             const Tensor& accepted, const Tensor& last_columns,
                                             const Tensor& destinations, Tensor& selected,
                                             Tensor& store, cudaStream_t stream) {
    launch_continuation(hidden, selected, store, [&]<class Element>(int width, int block) {
        const dim3 grid(div_up(width, block), hidden.ne[2]);
        speculative_place_scatter_hidden_kernel<<<grid, block, 0, stream>>>(
            static_cast<std::int32_t*>(verify_ids.data), static_cast<Element*>(hidden.data),
            static_cast<const std::int32_t*>(accepted.data),
            static_cast<const std::int32_t*>(last_columns.data),
            static_cast<const std::int32_t*>(destinations.data),
            static_cast<Element*>(selected.data), static_cast<Element*>(store.data), width,
            hidden.ne[1]);
    });
}

void speculative_place_scatter_features_launch(Tensor& verify_ids, Tensor& hidden,
                                               const Tensor& accepted, const Tensor& last_columns,
                                               const Tensor& destinations, Tensor& selected,
                                               Tensor& store, Tensor& features, const Tensor& lanes,
                                               cudaStream_t stream) {
    const auto bases = reinterpret_cast<std::uintptr_t>(hidden.data) |
                       reinterpret_cast<std::uintptr_t>(selected.data) |
                       reinterpret_cast<std::uintptr_t>(store.data) |
                       reinterpret_cast<std::uintptr_t>(features.data);
    constexpr int pack = sizeof(uint4) / sizeof(__nv_bfloat16);
    if (bases % alignof(uint4) != 0 || hidden.ne[0] % pack || features.ne[0] % pack ||
        features.nb[2] % alignof(uint4) != 0) {
        speculative_place_scatter_hidden_launch(verify_ids, hidden, accepted, last_columns,
                                                destinations, selected, store, stream);
        speculative_place_side_columns_launch(features, lanes, accepted, last_columns, stream);
        return;
    }
    constexpr int block = 128;
    const int width     = hidden.ne[0] / pack;
    // The feature pitch can span more columns than this verification window.
    const std::int64_t pitch = features.nb[2] / static_cast<std::int64_t>(sizeof(uint4));
    const SpeculativeFeatureLanes<uint4> extra{static_cast<uint4*>(features.data),
                                               static_cast<const std::int32_t*>(lanes.data), pitch,
                                               features.ne[0] / pack, div_up(width, block)};
    const dim3 grid(extra.first_block + div_up(extra.rows, block), hidden.ne[2]);
    speculative_place_scatter_hidden_kernel<uint4, true><<<grid, block, 0, stream>>>(
        static_cast<std::int32_t*>(verify_ids.data), static_cast<uint4*>(hidden.data),
        static_cast<const std::int32_t*>(accepted.data),
        static_cast<const std::int32_t*>(last_columns.data),
        static_cast<const std::int32_t*>(destinations.data), static_cast<uint4*>(selected.data),
        static_cast<uint4*>(store.data), width, hidden.ne[1], extra);
    CUDA_CHECK(cudaGetLastError());
}

void speculative_select_scatter_hidden_launch(const Tensor& hidden, const Tensor& selectors,
                                              const Tensor& destinations, Tensor& selected,
                                              Tensor& store, cudaStream_t stream) {
    const auto run = [&]<class Element>(int width, int block) {
        const dim3 grid(div_up(width, block), hidden.ne[2]);
        speculative_select_scatter_hidden_kernel<<<grid, block, 0, stream>>>(
            static_cast<const Element*>(hidden.data),
            static_cast<const std::int32_t*>(selectors.data),
            static_cast<const std::int32_t*>(destinations.data),
            static_cast<Element*>(selected.data), static_cast<Element*>(store.data), width,
            hidden.ne[1]);
    };
    launch_continuation(hidden, selected, store, run);
}

} // namespace ninferno::ops::detail
