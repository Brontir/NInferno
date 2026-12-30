#pragma once

// The Engine's load bounds (SpeculativeOptions::load) as the planner and the decode step read
// them. Header-only and free of device types, so CPU tests check them directly.

#include "models/qwen3_5/program/planning/side_drafts.h"
#include "ninferno/types.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <vector>

namespace ninferno::models::qwen3_5::detail {

// Whether the load bounds (SpeculativeOptions::load) have strictly ascending lanes from 2 (one
// request is never bounded), depths no deeper than the engine's window (the largest of
// draft_tokens and request_draft_tokens: a bound never widens a launch), and no speculating bound
// after a bound of 0 (a row turned plain cannot resume speculating).
[[nodiscard]] inline bool speculation_load_valid(const SpeculativeOptions& options) {
    std::uint32_t window = options.draft_tokens;
    for (const std::uint32_t k : options.request_draft_tokens) { window = std::max(window, k); }
    std::uint32_t lanes = 1;
    bool plain          = false;
    for (const SpeculationLoad& bound : options.load) {
        if (bound.lanes <= lanes || bound.draft_tokens > window ||
            (plain && bound.draft_tokens != 0)) {
            return false;
        }
        lanes = bound.lanes;
        plain = bound.draft_tokens == 0;
    }
    return true;
}

// The load bound of a step of `rows` rows: the entry with the largest lanes at most `rows`, or
// the largest uint32 (no bound) below the first entry.
[[nodiscard]] inline std::uint32_t speculation_load_bound(const std::vector<SpeculationLoad>& load,
                                                          std::size_t rows) noexcept {
    std::uint32_t bound = std::numeric_limits<std::uint32_t>::max();
    for (const SpeculationLoad& entry : load) {
        if (entry.lanes > rows) { break; }
        bound = entry.draft_tokens;
    }
    return bound;
}

// The DFlash drafter's width in a round of `rows` rows: `forced` when it names one
// (SpeculativeOptions::draft_width), else the width of the load bound that applies to the rows
// when it names one, else the engine's choice: the whole block for one row, K + 1 columns from two
// rows on. One row's block is cheap beside its verify, and the block's full attention proposes
// better drafts; from two rows on the drafter's columns grow with every row and the narrow pass
// pays (RTX 5090, Muse Glimmer 30B NVFP4 + DFlash, served tok/s, block -> K + 1: C=2 K3 270.7 ->
// 280.9, C=4 K3 380.9 -> 401.9; C=1 K7 164.8 -> 160.7).
[[nodiscard]] inline DFlashDraftWidth dflash_draft_width(DFlashDraftWidth forced,
                                                         const std::vector<SpeculationLoad>& load,
                                                         std::size_t rows) noexcept {
    if (forced != DFlashDraftWidth::Default) { return forced; }
    DFlashDraftWidth bound = DFlashDraftWidth::Default;
    for (const SpeculationLoad& entry : load) {
        if (entry.lanes > rows) { break; }
        bound = entry.draft_width;
    }
    if (bound != DFlashDraftWidth::Default) { return bound; }
    return rows <= 1 ? DFlashDraftWidth::Block : DFlashDraftWidth::Drafts;
}

// Whether the options name a DFlash draft width anywhere (SpeculativeOptions::draft_width or a
// load bound's).
[[nodiscard]] inline bool names_draft_width(const SpeculativeOptions& options) noexcept {
    return options.draft_width != DFlashDraftWidth::Default ||
           std::any_of(options.load.begin(), options.load.end(), [](const SpeculationLoad& bound) {
               return bound.draft_width != DFlashDraftWidth::Default;
           });
}

// The widest speculative launch under `load` for up to `max_concurrency` rows: below the lanes of
// its bound of 0, if any.
[[nodiscard]] inline std::uint32_t speculative_batch_limit(const std::vector<SpeculationLoad>& load,
                                                           std::uint32_t max_concurrency) noexcept {
    for (const SpeculationLoad& entry : load) {
        if (entry.draft_tokens == 0) { return std::min(max_concurrency, entry.lanes - 1U); }
    }
    return max_concurrency;
}

// The entry of `chains` for a launch of `rows` rows (SpeculativeOptions::sure_chains); null: its
// chains are as deep as its launch.
[[nodiscard]] inline const SureChains* sure_chains_of(const std::vector<SureChains>& chains,
                                                      std::size_t rows) noexcept {
    for (const SureChains& entry : chains) {
        if (entry.rows == rows && entry.most != 0) { return &entry; }
    }
    return nullptr;
}

// The most drafts a chain of a launch window has in a launch of at most `rows` rows: `depth`, the
// window's own, or as many as the chains that stop themselves go to there. The copy window of one
// row alone (`alone`) runs no such chain.
[[nodiscard]] inline std::uint32_t deepest_chain(const std::vector<SureChains>& chains,
                                                 std::uint32_t depth, bool alone,
                                                 std::uint32_t rows) noexcept {
    for (const SureChains& entry : chains) {
        if (!alone && entry.rows <= rows) { depth = std::max(depth, entry.most); }
    }
    return depth;
}

// The side drafts of a row in a launch of `rows` rows whose chains are `draft_tokens` deep
// (SpeculativeOptions::side_draft_tokens): as many as asked and fit beside its chain; else what the
// launch's entry of sure_chains says of a chain that ended there, or the first entry of side_drafts
// for one as deep as its launch.
[[nodiscard]] inline std::uint32_t side_draft_columns(const SpeculativeOptions& options,
                                                      std::uint32_t draft_tokens,
                                                      std::uint32_t rows) noexcept {
    constexpr auto most = static_cast<std::uint32_t>(kMaximumRowDrafts);
    if (!drafts_beside_chains(options.backend) || draft_tokens >= most) { return 0; }
    std::uint32_t asked = options.side_draft_tokens;
    if (asked == SpeculativeOptions::kSideDraftsAuto) {
        asked                  = 0;
        const SureChains* sure = sure_chains_of(options.sure_chains, rows);
        if (sure != nullptr && draft_tokens >= 1 && draft_tokens <= sure->most) {
            asked = sure->sides.at(draft_tokens - 1U);
        } else {
            for (const SideDrafts& entry : options.side_drafts) {
                if (entry.draft_tokens == draft_tokens && entry.rows == rows) {
                    asked = entry.columns;
                    break;
                }
            }
        }
    }
    return std::min(asked, most - draft_tokens);
}

// Whether `mask` (launch_window_batches, LaunchWindowShape::rows) holds a batch of `batch` rows.
[[nodiscard]] inline bool window_runs_batch(std::uint32_t mask, std::uint32_t batch) noexcept {
    return batch >= 1 && batch <= 32 && ((mask >> (batch - 1U)) & 1U) != 0;
}

// A launch window's shape as the planner lays it out (ProgramImpl's LaunchWindow has the same
// members): the drafts a row of its launches verifies, those beside the row's chain among them, and
// the speculative batches its graphs may cover: from min_batch rows on, those of `rows`.
struct LaunchWindowShape {
    std::uint32_t drafts    = 0; // its launches verify drafts + 1 columns a row
    std::uint32_t min_batch = 1;
    std::uint32_t sides     = 0; // of the drafts, side drafts (side_draft_columns)
    // The batches its side drafts are for, bit (batch - 1); every batch in a depth without any.
    std::uint32_t rows = std::numeric_limits<std::uint32_t>::max();
    bool copies        = false; // a copy window: no depth picks it (launch_window_of)
    // A copy window whose chain is one row's copy alone, without a drafter and side drafts.
    bool alone = false;
};

// The deepest chain of drafts a launch in `window` verifies.
template <class Window>
[[nodiscard]] std::uint32_t window_chain(const Window& window) noexcept {
    return window.drafts - window.sides;
}

// The steps the drafter of window `w` takes a round: its chain; in a copy window the deepest chain
// below it.
template <class Windows>
[[nodiscard]] std::uint32_t launch_window_depth(const Windows& windows, std::size_t w) {
    return window_chain(windows[windows[w].copies && w != 0 ? w - 1 : w]);
}

// The launch windows an engine captures for `speculative` at `max_concurrency`, ascending by chain:
// every menu depth (draft_tokens and request_draft_tokens) from one row, and every depth only a
// load bound asks from the fewest lanes of the bounds that ask it (a smaller speculative batch
// takes the next wider window; a bound of more lanes than the engine admits never applies) to the
// most they hold for (a larger step has another bound), every depth of the chains that stop
// themselves (SpeculativeOptions::sure_chains) for the rows they are for, then the copy window. A
// depth whose batches differ in their side drafts has a window for each number of them, ascending.
// None for plain decode.
[[nodiscard]] inline std::vector<LaunchWindowShape>
launch_window_shapes(const SpeculativeOptions& speculative, std::uint32_t max_concurrency) {
    std::vector<LaunchWindowShape> out;
    if (speculative.backend == SpeculativeBackend::None) { return out; }
    std::vector<std::uint32_t> menu = speculative.request_draft_tokens;
    menu.push_back(speculative.draft_tokens);
    std::vector<std::uint32_t> depths = menu;
    for (const SpeculationLoad& bound : speculative.load) {
        if (bound.draft_tokens != 0 && bound.lanes <= max_concurrency) {
            depths.push_back(bound.draft_tokens);
        }
    }
    const std::uint32_t limit = speculative_batch_limit(speculative.load, max_concurrency);
    for (const SureChains& chains : speculative.sure_chains) {
        for (std::uint32_t depth = 1; chains.rows <= limit && depth <= chains.most; ++depth) {
            depths.push_back(depth);
        }
    }
    std::sort(depths.begin(), depths.end());
    depths.erase(std::unique(depths.begin(), depths.end()), depths.end());
    for (const std::uint32_t depth : depths) {
        std::uint32_t first = 1, last = limit;
        if (std::find(menu.begin(), menu.end(), depth) == menu.end()) {
            first = max_concurrency, last = 0;
            for (std::size_t i = 0; i < speculative.load.size(); ++i) {
                const SpeculationLoad& bound = speculative.load[i];
                if (bound.draft_tokens != depth || bound.lanes > max_concurrency) { continue; }
                first = std::min(first, bound.lanes);
                last  = std::max(last, i + 1 < speculative.load.size()
                                           ? speculative.load[i + 1].lanes - 1U
                                           : max_concurrency);
            }
            last = std::min(last, limit);
        }
        std::uint32_t all = 0; // the batches it is for, bit (batch - 1)
        for (std::uint32_t batch = first; batch <= std::min(last, 32U); ++batch) {
            all |= 1U << (batch - 1U);
        }
        const std::uint32_t asked = all;
        for (const SureChains& chains : speculative.sure_chains) {
            if (chains.rows >= 1 && chains.rows <= std::min(limit, 32U) && depth <= chains.most) {
                all |= 1U << (chains.rows - 1U);
            }
        }
        std::map<std::uint32_t, std::uint32_t> batches; // by side drafts
        for (std::uint32_t batch = 1; batch <= 32U; ++batch) {
            if (!window_runs_batch(all, batch)) { continue; }
            batches[side_draft_columns(speculative, depth, batch)] |= 1U << (batch - 1U);
        }
        if (batches.size() <= 1) {
            const std::uint32_t sides = batches.empty() ? 0U : batches.begin()->first;
            if (all != 0) { first = static_cast<std::uint32_t>(std::countr_zero(all)) + 1U; }
            out.push_back({.drafts = depth + sides, .min_batch = first, .sides = sides});
            if ((last < limit || all != asked) && !batches.empty()) { out.back().rows = all; }
            continue;
        }
        for (const auto& [sides, rows] : batches) {
            out.push_back({.drafts    = depth + sides,
                           .min_batch = static_cast<std::uint32_t>(std::countr_zero(rows)) + 1U,
                           .sides     = sides,
                           .rows      = rows});
        }
    }
    // The copy windows (SpeculativeOptions::ngram_draft_tokens), after every other: rounds whose
    // rows verify copies deeper than every depth. In the first, of one row to four, a copy is one
    // more drafter of the tree: an MTP round's chain is any draft the host has; a DFlash round's
    // drafter drafts the deepest depth, and the columns past it, side drafts in the other windows,
    // hold the copies. The second, for copies past kMaximumRowDrafts, is one row's copy alone, and
    // the only one of a DFlash2 round without side drafts, which verifies its drafter's chain as it
    // is.
    if (speculative.backend != SpeculativeBackend::DFlash &&
        speculative.ngram_draft_tokens != SpeculativeOptions::kCopyWindowAuto &&
        speculative.ngram_draft_tokens > depths.back()) {
        // At more rows than this the first pays only where most of them copy at once
        // (copy_window_pays), and its graphs and workspace would cost every start their memory.
        constexpr std::uint32_t kMostCopyRows = 4;
        const std::uint32_t drafts =
            std::min(speculative.ngram_draft_tokens, std::uint32_t{kMaximumRowDrafts});
        const bool tree = speculative.backend != SpeculativeBackend::DFlash2 ||
                          speculative.side_draft_tokens != 0;
        if (tree && drafts > depths.back()) {
            out.push_back({.drafts    = drafts,
                           .min_batch = 1,
                           .sides     = speculative.backend == SpeculativeBackend::DFlash2
                                            ? drafts - depths.back()
                                            : 0U,
                           .rows      = (1U << kMostCopyRows) - 1U,
                           .copies    = true});
        }
        if (!tree || speculative.ngram_draft_tokens > drafts) {
            out.push_back({.drafts    = speculative.ngram_draft_tokens,
                           .min_batch = 1,
                           .rows      = 1U,
                           .copies    = true,
                           .alone     = true});
        }
    }
    return out;
}

// The window a speculative launch of `batch` rows takes when its deepest row's chain is `drafts`:
// the first of `windows` (ascending by chain, with LaunchWindowShape's members) whose chain covers
// it and whose graphs cover `batch` rows (a depth only a load bound asks is captured from the
// bound's lanes on; one with side drafts for the batches that have so many). None when no window
// does; never one row's copy alone. ProgramImpl::launch_window_for, the masks of
// launch_window_batches and the riding budget (stopped_rows_ride) all take this one.
template <class Window>
[[nodiscard]] std::optional<std::size_t> launch_window_of(const std::vector<Window>& windows,
                                                          std::uint32_t drafts,
                                                          std::uint32_t batch) noexcept {
    for (std::size_t i = 0; i < windows.size(); ++i) {
        if (!windows[i].alone && window_chain(windows[i]) >= drafts &&
            windows[i].min_batch <= batch && window_runs_batch(windows[i].rows, batch)) {
            return i;
        }
    }
    return std::nullopt;
}

// Whether `stopped` rows (their drafting stopped by the watchdog) ride the speculative launch in
// window `window` of `windows`, verifying for nothing: their columns, `stopped` times that
// window's width (drafts + 1), stay within `ride_columns`.
template <class Window>
[[nodiscard]] bool stopped_rows_ride(const std::vector<Window>& windows, std::size_t window,
                                     std::uint32_t stopped, std::uint32_t ride_columns) {
    return stopped * (windows.at(window).drafts + 1U) <= ride_columns;
}

// The speculative batches each launch window runs under `load`, as bit (batch - 1) of the window's
// mask: `windows` as launch_window_shapes lays them out (the last chain the engine's deepest). A
// launch of `batch` rows in a step of `rows` >= batch rows (the rest decode plainly) verifies
// at most the step's bound per row (speculation_load_bound; 0 launches nothing), and takes the
// window launch_window_of picks for its deepest row. Batches up to `batch_limit` (at most 32).
// The copy windows (SpeculativeOptions::ngram_draft_tokens) run every batch they are for: a copy
// round is not bounded by the load (copy_window_pays decides it). Nor is a chain that stops itself
// (`chains`, SpeculativeOptions::sure_chains): its entry bounds it.
[[nodiscard]] inline std::vector<std::uint32_t>
launch_window_batches(const std::vector<LaunchWindowShape>& windows,
                      const std::vector<SpeculationLoad>& load, std::uint32_t max_concurrency,
                      std::uint32_t batch_limit, const std::vector<SureChains>& chains = {}) {
    std::vector<std::uint32_t> out(windows.size(), 0U);
    if (windows.empty()) { return out; }
    std::uint32_t widest = 0; // the deepest chain a depth takes
    for (const LaunchWindowShape& window : windows) {
        if (!window.alone) { widest = std::max(widest, window_chain(window)); }
    }
    for (std::uint32_t batch = 1; batch <= std::min(batch_limit, 32U); ++batch) {
        std::uint32_t deepest = 0;
        for (std::uint32_t rows = batch; rows <= max_concurrency; ++rows) {
            deepest = std::max(deepest, std::min(speculation_load_bound(load, rows), widest));
        }
        if (const SureChains* sure = sure_chains_of(chains, batch)) {
            deepest = std::max(deepest, std::min(sure->most, widest));
        }
        for (std::uint32_t depth = 1; depth <= deepest; ++depth) {
            if (const auto w = launch_window_of(windows, depth, batch)) {
                out[*w] |= 1U << (batch - 1U);
            }
        }
        for (std::size_t w = 0; w < windows.size(); ++w) {
            if (windows[w].copies && windows[w].min_batch <= batch &&
                window_runs_batch(windows[w].rows, batch)) {
                out[w] |= 1U << (batch - 1U);
            }
        }
    }
    return out;
}

} // namespace ninferno::models::qwen3_5::detail
