#pragma once

// The launches of the prompt kernel (prompt/kernel.cuh), sm_80 and later.

#include "core/device.h"
#include "core/per_device.h"
#include "ops/softmax_attention/dense/causal_cache/prompt/kernel.cuh"

#include <algorithm>
#include <stdexcept>

namespace ninferno::ops::detail {

template <class Shape, class G>
void invoke_causal_prompt(const CausalAttentionOperands& p, typename Shape::Codec::Cache cache,
                          const CausalPromptMetadata& metadata, dim3 grid,
                          const CausalPromptBlocks& blocks, cudaStream_t stream) {
    static constexpr auto kernel = causal_prompt_kernel<Shape, G>;
    static ::ninferno::PerDevice<bool> status;
    ::ninferno::allow_dynamic_smem(status, kernel, Shape::kSharedBytes);
    kernel<<<grid, Shape::kThreads, Shape::kSharedBytes, stream>>>(
        p.q, cache, metadata, p.positions, p.scale, p.out, p.width, blocks);
    CUDA_CHECK(cudaGetLastError());
}

// One row's call. `workspace` holds the state of the rows that sweeps take between two blocks, then
// the partials of the others' (causal_prompt_workspace_bytes); the schedule is in no byte.
template <class Codec, class G>
void launch_causal_prompt(const CausalAttentionOperands& p, typename Codec::Cache cache,
                          CausalPromptMetadata metadata, int multiprocessors,
                          WorkspaceArena& workspace, cudaStream_t stream) {
    if (p.batch != 1 || p.query_heads != G::QHeads || p.kv_heads != G::KVHeads || !p.q ||
        !p.positions || !p.out || p.width < 1 || p.visible_capacity < 1)
        throw std::invalid_argument("prompt attention: one row of queries over its cache");
    constexpr CausalPromptCtas kCtas = Codec::kCtas;
    using Sweep =
        CausalPromptShape<Codec, kCtas.rows / kCausalPromptWarpRows, Codec::kSweepStages, false>;
    using Parallel = CausalPromptShape<Codec, kCtas.parallel_rows / kCausalPromptWarpRows, 1, true>;
    static_assert(Parallel::kMinBlocks == kCtas.paired);
    CausalPromptBlocks blocks;
    blocks.cuts     = kCausalPromptCuts;
    const int count = blocks.cuts.count(p.visible_capacity, G::KVHeads);
    auto scope      = workspace.scope();
    DeviceSpan scratch;
    if (count > 1) {
        scratch = workspace.alloc_bytes(
            std::min(causal_prompt_workspace_bytes(G::QHeads, G::KVHeads, p.width,
                                                   p.visible_capacity, multiprocessors),
                     workspace.capacity() - workspace.used()));
    }
    const auto schedule = causal_prompt_schedule(
        kCtas, G::QHeads, G::KVHeads, p.width, p.visible_capacity, multiprocessors, scratch.bytes);
    const int rest = p.width - schedule.swept;
    if (schedule.swept == 0 && schedule.at_once == 0)
        throw std::invalid_argument("prompt attention: the workspace holds no block");
    if (schedule.swept > 0) {
        auto first        = p;
        first.width       = schedule.swept;
        blocks.state      = static_cast<uint4*>(scratch.data);
        blocks.half_slots = schedule.half_slots;
        const int full =
            div_up(std::max(first.width - schedule.half_slots * Sweep::kQueryRows / 2, 0),
                   Sweep::kQueryRows);
        invoke_causal_prompt<Sweep, G>(first, cache, metadata,
                                       dim3(schedule.half_slots + full, G::QHeads), blocks, stream);
        blocks.state      = nullptr;
        blocks.half_slots = 0;
    }
    if (rest == 0) return;
    auto last          = p;
    const auto skipped = static_cast<std::int64_t>(schedule.swept) * G::QHeads * G::kHeadDim;
    last.width         = rest;
    last.q += skipped;
    last.out += skipped;
    metadata.first_token = schedule.swept;
    if (count > 1) {
        // The rows' state between two launches is a partial after theirs.
        const int held         = schedule.at_once + (schedule.at_once < count ? 1 : 0);
        const std::size_t rows = std::size_t(G::QHeads) * rest * held;
        auto* const values     = static_cast<std::byte*>(scratch.data);
        blocks.partial         = {reinterpret_cast<__half*>(values),
                                  reinterpret_cast<float2*>(values + rows * kCausalPromptPartialValues)};
    }
    // K8V4 (HeldValues) can enlist extra warps to fetch and decode V while two
    // warps take 32 rows. Limit that grid to one CTA per SM. Choose it here
    // so the sweep, block cuts and merge are the original schedule's.
    constexpr bool kWorkers = Codec::kTurn == CausalPromptTurn::HeldValues;
    constexpr int kFewRows  = kWorkers ? 2 * kCausalPromptWarpRows : kCtas.few_rows;
    const bool few          = kWorkers ? div_up(G::GroupSize * rest, 2 * kCausalPromptWarpRows) *
                                        G::KVHeads * schedule.at_once <=
                                    multiprocessors
                                       : causal_prompt_few(kCtas, G::QHeads, G::KVHeads, rest,
                                                           schedule.at_once, multiprocessors);
    const int ctas          = few ? div_up(G::GroupSize * rest, kFewRows)
                                  : causal_prompt_parallel_ctas(kCtas, G::QHeads, G::KVHeads, rest);
    for (; blocks.first < count; blocks.first += schedule.at_once) {
        const int part = std::min(schedule.at_once, count - blocks.first);
        const dim3 grid(ctas, G::KVHeads, part);
        const auto paired = [&]<class Tile>() {
            using Pair = CausalPromptPair<Tile>;
            if constexpr (requires { Pair::kQueryRows; }) {
                // With another wave, reading the pages again can cost more
                // than the shorter QK and PV save. Keep the original cuts.
                const int rows = div_up(G::GroupSize * rest, Pair::kQueryRows);
                if (static_cast<std::int64_t>(rows) * G::KVHeads * part <= multiprocessors) {
                    invoke_causal_prompt<Pair, G>(last, cache, metadata,
                                                  dim3(rows, G::KVHeads, part), blocks, stream);
                    return true;
                }
            }
            return false;
        };
        if constexpr (kFewRows > 0) {
            using Tile = typename Codec::Few;
            using Few  = CausalPromptShape<Tile, kFewRows / kCausalPromptWarpRows, 1, true>;
            if (few && !paired.template operator()<Tile>()) {
                invoke_causal_prompt<Few, G>(last, cache, metadata, grid, blocks, stream);
            }
        }
        if (!few && !paired.template operator()<Codec>()) {
            invoke_causal_prompt<Parallel, G>(last, cache, metadata, grid, blocks, stream);
        }
        if (count == 1) continue;
        const auto merge = [&]<bool Scan, int Panel = 0>() {
            causal_prompt_merge_kernel<G, Scan, Codec::kRotatedValues, Panel>
                <<<div_up(rest * G::QHeads, 8), 256, 0, stream>>>(
                    blocks.partial, metadata, rest, part, schedule.at_once, blocks.first == 0,
                    blocks.first + part == count, p.scale, last.out);
        };
        // A complete short row needs no cross-launch state.
        // For long rows, overlap rescaling with the serial fold
        // only if at least half the statistics warp is consumed.
        if (part == count && part == 2)
            merge.template operator()<false, 2>();
        else if (part == count && part == 3)
            merge.template operator()<false, 3>();
        else if (part == count && part == 4)
            merge.template operator()<false, 4>();
        else if (part >= 16 && rest * G::QHeads <= 256)
            merge.template operator()<true>();
        else
            merge.template operator()<false>();
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninferno::ops::detail
