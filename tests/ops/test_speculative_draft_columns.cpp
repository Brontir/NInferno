// speculative_prepare_draft_columns: which places of a row's draft tree its verify columns hold,
// with a copy as its second chain and without one, against an FP64 oracle of the documented rule
// and against the host's choose_draft_columns, which a round chosen on the host takes; then
// speculative_place_side_columns.
#include "ninferno/ops/speculative_round.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "models/qwen3_5/program/planning/side_drafts.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

namespace plan = ninferno::models::qwen3_5::detail;

constexpr ops::SpeculativeChoiceLaw kLaw{.sharpness = plan::kChoiceSharpness,
                                         .cover     = plan::kChoiceCover};

struct Row {
    std::vector<std::int32_t> choices; // [k][ranks]
    std::vector<float> shares;
    std::vector<std::int32_t> drafts; // [k]
    std::int32_t anchor = 0, base = 0, rope = 0, extent = 0, room = 0, whole = 0;
    std::vector<std::int32_t> copy; // of a law with `match` equal tokens behind it
    int match  = 0;
    float miss = 0.0F;
};

struct Expected {
    std::vector<std::int32_t> ids, drafts, positions, places, ropes;
    std::int32_t valid = 0, extent = 0, columns = 0, copied = 0;
    int sides = 0;
    bool near = false; // two chances too close for FP32 to order as FP64 does
};

struct Choice {
    double chance;
    int place, rank, token; // rank -1: the chain's own; `ranks`: the other chain's at the fork
};

// The tree along one chain: every choice of a place, its chain's own first.
std::vector<Choice> tree_of(const Row& r, int ranks, int extent, bool copies, int fork) {
    std::vector<Choice> all;
    const int copied = static_cast<int>(r.copy.size());
    const bool forks = fork < std::min(extent, copied);
    const int places = copies ? copied : forks ? extent : std::max(extent, copied);
    double held      = 1.0;
    for (int i = 0; i < places; ++i) {
        const double miss =
            i < copied
                ? double(plan::copy_miss_chance(r.miss, static_cast<std::uint32_t>(r.match + i)))
                : 1.0;
        if (i >= extent || (copies && i > fork)) {
            held *= 1.0 - miss;
            all.push_back({held, i, -1, r.copy[i]});
            continue;
        }
        std::vector<double> weight;
        double sum = 0.0;
        int own    = 0;
        for (int j = ranks - 1; j >= 0; --j) {
            if (r.choices[static_cast<std::size_t>(i) * ranks + j] == r.drafts[i]) { own = j; }
        }
        for (int j = 0; j < ranks; ++j) {
            const double p = r.shares[static_cast<std::size_t>(i) * ranks + j];
            weight.push_back(p > 0.0 ? std::pow(p, double(kLaw.sharpness)) : 0.0);
            sum += weight.back();
        }
        const auto chance = [&](int j) {
            return sum > 0.0 ? double(kLaw.cover) * weight[j] / sum : 0.0;
        };
        const double draft = chance(own);
        const bool here    = forks && i == fork;
        double chain = draft, rest = 1.0, copys = 0.0;
        if (i < fork) {
            chain = 1.0 - (1.0 - draft) * miss;
            rest  = miss;
        } else if (here) {
            const double odds  = double(plan::kCopyOdds) * (1.0 - miss) / miss;
            const double whole = 1.0 + odds + draft / (1.0 - draft);
            copys              = odds / whole;
            rest               = 1.0 / (whole * (1.0 - draft));
            chain              = copies ? copys : draft * rest;
        }
        const double drafted = held * draft * rest; // as its equals among the other choices
        all.push_back({here && !copies ? drafted : held * chain, i, -1,
                       here && copies ? r.copy[i] : r.drafts[i]});
        for (int j = 0; j < ranks; ++j) {
            const int token = r.choices[static_cast<std::size_t>(i) * ranks + j];
            if (j == own || (here && token == r.copy[i])) { continue; }
            const double c = held * chance(j) * rest;
            all.push_back({here ? c : std::min(c, held * chain), i, j, token});
        }
        if (here) {
            all.push_back(
                {copies ? drafted : held * copys, i, ranks, copies ? r.drafts[i] : r.copy[i]});
        }
        held *= chain;
    }
    std::erase_if(all, [&](const Choice& c) { return r.whole != 0 || !(c.chance > 0.0); });
    std::stable_sort(all.begin(), all.end(), [](const Choice& a, const Choice& b) {
        if (a.chance != b.chance) { return a.chance > b.chance; }
        return a.place != b.place ? a.place < b.place : a.rank < b.rank;
    });
    return all;
}

Expected oracle(const Row& r, int ranks, int k, int cols) {
    const int extent = std::clamp(r.extent, 0, k), columns = std::clamp(r.room, 0, cols - 1);
    const int both = std::min(extent, static_cast<int>(r.copy.size()));
    int fork       = 0;
    while (fork < both && r.copy[fork] == r.drafts[fork]) { ++fork; }

    struct Tree {
        std::vector<Choice> chain, sides;
        double tokens = 0.0;
    };

    Expected out;
    const auto cut = [&](bool copies) {
        const std::vector<Choice> all = tree_of(r, ranks, extent, copies, fork);
        for (std::size_t i = 1; i < all.size(); ++i) {
            const double ratio = all[i].chance / all[i - 1].chance;
            out.near           = out.near || (ratio != 1.0 && ratio > 1.0 - 3e-5) ||
                       (ratio == 1.0 && all[i].place != all[i - 1].place);
        }
        Tree tree;
        for (std::size_t i = 0; i < all.size() && static_cast<int>(i) < columns; ++i) {
            (all[i].rank < 0 ? tree.chain : tree.sides).push_back(all[i]);
            tree.tokens += all[i].chance;
        }
        return tree;
    };
    Tree best   = cut(false);
    int drafted = extent; // the drafter's own places along the chain
    if (fork < both) {
        const Tree copying = cut(true);
        const double ratio = copying.tokens / best.tokens;
        const bool even    = std::abs(ratio - 1.0) < 1e-12; // the same places in both
        out.near           = out.near || (!even && std::abs(ratio - 1.0) < 3e-5);
        if (even ? copying.chain.size() > best.chain.size() : ratio > 1.0) {
            best    = copying;
            drafted = fork;
        }
    }
    std::vector<int> chain;
    for (const Choice& c : best.chain) { chain.push_back(c.token); }
    if (chain.empty()) {
        chain.assign(r.drafts.begin(), r.drafts.begin() + std::min(extent, columns));
        best.sides.clear();
    }
    const int held = static_cast<int>(chain.size());
    const int last = held + static_cast<int>(best.sides.size());
    for (int j = 0; j < cols; ++j) {
        const int column = std::min(j, last);
        const int place  = column <= held ? column : best.sides[column - held - 1].place + 1;
        const int token  = j == 0 || j > last ? r.anchor
                           : j <= held        ? chain[j - 1]
                                              : best.sides[j - held - 1].token;
        out.ids.push_back(token);
        if (j > 0) { out.drafts.push_back(token); }
        out.positions.push_back(r.base + column);
        out.places.push_back(r.base + place);
        out.ropes.push_back(r.rope + place);
    }
    out.valid = last + 1, out.extent = held, out.columns = held + 1;
    out.copied = std::max(0, held - drafted);
    out.sides  = static_cast<int>(best.sides.size());
    return out;
}

// A copy for a row: its first tokens the drafter's, then one of the choices its drafter weighed or
// another token, then tokens of its own; or shorter than the chain; or past its end.
void add_copy(std::mt19937& rng, Row& r, int ranks, int cols) {
    const auto below = [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng); };
    const int length = 1 + below(cols - 1), agrees = below(static_cast<int>(r.drafts.size()) + 2);
    for (int i = 0; i < length; ++i) {
        const bool drafted = i < static_cast<int>(r.drafts.size());
        r.copy.push_back(drafted && i < agrees ? r.drafts[i]
                         : drafted && i == agrees && below(2) == 0
                             ? r.choices[static_cast<std::size_t>(i) * ranks + below(ranks)]
                             : 300001 + 2 * below(50000));
    }
    r.match = 1 + below(below(2) == 0 ? 6 : 32);
    r.miss  = std::pow(10.0F, std::uniform_real_distribution<float>(-2.5F, 0.6F)(rng));
}

Row make_row(std::mt19937& rng, int ranks, int k, int cols, int kind) {
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    const auto below = [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng); };
    Row r;
    r.anchor = below(200000), r.base = 1000 + below(100000), r.rope = r.base + below(500) - 250;
    r.extent = kind == 1 ? below(k + 1) : k;
    r.room   = kind == 2 ? below(cols + 2) : cols - 1;
    r.whole  = kind == 3 ? 1 : 0;
    for (int i = 0; i < k; ++i) {
        std::vector<float> share;
        // A confident step now and then, else a flat one.
        const float power = unit(rng) < 0.5F ? 12.0F : 1.5F;
        float sum         = 0.0F;
        for (int j = 0; j < ranks; ++j) {
            share.push_back(std::pow(unit(rng), power) + 1e-7F);
            sum += share.back();
        }
        for (float& p : share) { p /= sum; }
        std::sort(share.begin(), share.end(), std::greater<>());
        if (kind == 5 && ranks > 2) { share[1] = share[0]; }            // an exact tie
        if (kind == 6 && ranks > 2) { share[ranks - 1] = 0.0F; }        // an impossible token
        if (kind == 7) { std::fill(share.begin(), share.end(), 0.0F); } // no chance at all
        if (kind == 8 && i == k / 2) {
            std::fill(share.begin(), share.end(), std::numeric_limits<float>::quiet_NaN());
        }
        const int first = below(100000) * 2;
        for (int j = 0; j < ranks; ++j) {
            r.choices.push_back(first + (j * 7) % (2 * ranks) + j * 2 * ranks);
            r.shares.push_back(share[j]);
        }
        // Kind 4: a draft that is not its place's likeliest choice.
        r.drafts.push_back(
            r.choices[static_cast<std::size_t>(i) * ranks + (kind == 4 ? below(ranks) : 0)]);
    }
    return r;
}

int g_sides = 0, g_cut = 0, g_copied = 0, g_lost = 0;

int run_columns(int ranks, int k, int cols, int batch, bool copies, std::uint32_t seed,
                bool full_copies = false) {
    std::mt19937 rng(seed);
    const std::string label = "ranks " + std::to_string(ranks) + " K " + std::to_string(k) +
                              " columns " + std::to_string(cols) + " batch " +
                              std::to_string(batch) + (copies ? " copies" : "") + " seed " +
                              std::to_string(seed);
    std::vector<std::int32_t> choices, drafts, anchors, bases, extents, rooms, wholes, ropes;
    std::vector<float> shares;
    std::vector<std::int32_t> ids, verify, positions, places, out_ropes, valid, chains, columns;
    std::vector<std::int32_t> copied, copy_tokens, copy_counts;
    std::vector<float> copy_misses;
    int failures = 0;
    for (int b = 0; b < batch; ++b) {
        const int kind = static_cast<int>((seed + b) % 9);
        const auto row = [&] {
            Row made = make_row(rng, ranks, k, cols, kind);
            // A row with no copy stands among the others.
            if (copies && b % 4 != 3) {
                add_copy(rng, made, ranks, cols);
                if (full_copies) {
                    made.copy.resize(cols - 1);
                    for (int i = 0; i < cols - 1; ++i) {
                        made.copy[i] = (b % 2 == 0 && i < k) ? made.drafts[i] : 450000 + i;
                    }
                }
            }
            return made;
        };
        Row r         = row();
        Expected want = oracle(r, ranks, k, cols);
        for (int tries = 0; want.near && tries < 100; ++tries) {
            r    = row();
            want = oracle(r, ranks, k, cols);
        }
        copy_counts.push_back(static_cast<std::int32_t>(r.copy.size()));
        for (int i = 0; i < cols - 1; ++i) {
            const bool held = i < static_cast<int>(r.copy.size());
            copy_tokens.push_back(held ? r.copy[i] : -1);
            copy_misses.push_back(
                held ? plan::copy_miss_chance(r.miss, static_cast<std::uint32_t>(r.match + i))
                     : std::numeric_limits<float>::quiet_NaN());
        }
        choices.insert(choices.end(), r.choices.begin(), r.choices.end());
        shares.insert(shares.end(), r.shares.begin(), r.shares.end());
        drafts.insert(drafts.end(), r.drafts.begin(), r.drafts.end());
        anchors.push_back(r.anchor), bases.push_back(r.base), extents.push_back(r.extent);
        rooms.push_back(r.room), wholes.push_back(r.whole), ropes.push_back(r.rope);
        ids.insert(ids.end(), want.ids.begin(), want.ids.end());
        verify.insert(verify.end(), want.drafts.begin(), want.drafts.end());
        positions.insert(positions.end(), want.positions.begin(), want.positions.end());
        places.insert(places.end(), want.places.begin(), want.places.end());
        out_ropes.insert(out_ropes.end(), want.ropes.begin(), want.ropes.end());
        valid.push_back(want.valid), chains.push_back(want.extent), columns.push_back(want.columns);
        copied.push_back(want.copied);
        g_copied += want.copied;
        g_lost += !r.copy.empty() && want.copied == 0 ? 1 : 0;
        g_sides += want.sides;
        g_cut += want.extent < std::min({r.extent, cols - 1, std::max(r.room, 0)}) ? 1 : 0;
        if (ranks == static_cast<int>(plan::kDraftStepChoices) && r.whole == 0 && kind != 4 &&
            cols <= static_cast<int>(plan::kMaximumRowDrafts) + 1) {
            // The host's function takes the same places.
            std::vector<plan::DraftStepChoices> steps(static_cast<std::size_t>(r.extent));
            for (std::size_t i = 0; i < steps.size(); ++i) {
                std::copy_n(r.choices.begin() + i * ranks, ranks, steps[i].tokens.begin());
                std::copy_n(r.shares.begin() + i * ranks, ranks, steps[i].probabilities.begin());
            }
            std::array<plan::SideDraft, plan::kMaximumRowDrafts> sides{};
            std::array<TokenId, plan::kMaximumRowDrafts> chain{};
            const plan::DraftColumns got = plan::choose_draft_columns(
                steps,
                {.tokens = r.copy, .match = static_cast<std::uint32_t>(r.match), .miss = r.miss},
                static_cast<std::uint32_t>(std::clamp(r.room, 0, cols - 1)), true, sides, chain);
            bool same =
                static_cast<int>(got.chain) == want.extent &&
                static_cast<int>(got.sides) == want.sides &&
                static_cast<int>(got.copied) == want.copied &&
                std::equal(chain.begin(), chain.begin() + want.extent, want.ids.begin() + 1);
            for (std::uint32_t s = 0; same && s < got.sides; ++s) {
                same = sides[s].token == want.ids[want.extent + 1 + s] &&
                       static_cast<int>(sides[s].parent) + 1 + r.base ==
                           want.places[want.extent + 1 + s];
            }
            if (!same) {
                std::cerr << label << " row " << b << ": the host takes other columns\n";
                ++failures;
            }
        }
    }
    DeviceBuffer d_choices = to_device(choices), d_shares = to_device(shares),
                 d_drafts = to_device(drafts), d_anchors = to_device(anchors),
                 d_bases = to_device(bases), d_extents = to_device(extents),
                 d_rooms = to_device(rooms), d_wholes = to_device(wholes),
                 d_copy_tokens = to_device(copy_tokens), d_copy_misses = to_device(copy_misses),
                 d_copy_counts = to_device(copy_counts);
    const std::size_t full = static_cast<std::size_t>(cols) * batch * 4;
    GuardedDeviceBuffer d_ids(full), d_verify(full - batch * 4), d_positions(full), d_places(full),
        d_ropes(full), d_valid(batch * 4), d_chains(batch * 4), d_columns(batch * 4),
        d_copied(batch * 4);
    ops::SpeculativeDraftColumns out{
        .verify_ids     = Tensor(d_ids.data(), DType::I32, {cols, batch}),
        .verify_drafts  = Tensor(d_verify.data(), DType::I32, {cols - 1, batch}),
        .positions      = Tensor(d_positions.data(), DType::I32, {cols, batch}),
        .places         = Tensor(d_places.data(), DType::I32, {cols, batch}),
        .rope_positions = Tensor(d_ropes.data(), DType::I32, {cols, batch}),
        .valid_columns  = Tensor(d_valid.data(), DType::I32, {batch}),
        .chain_extents  = Tensor(d_chains.data(), DType::I32, {batch}),
        .chain_columns  = Tensor(d_columns.data(), DType::I32, {batch}),
        .copied_drafts  = Tensor(d_copied.data(), DType::I32, {batch})};
    const ops::SpeculativeCopies second{
        .tokens = Tensor(d_copy_tokens.p, DType::I32, {cols - 1, batch}),
        .misses = Tensor(d_copy_misses.p, DType::FP32, {cols - 1, batch}),
        .counts = Tensor(d_copy_counts.p, DType::I32, {batch}),
        .odds   = plan::kCopyOdds};
    DeviceContext context;
    const auto launch = [&] {
        ops::speculative_prepare_draft_columns(
            Tensor(d_choices.p, DType::I32, {ranks, k, batch}),
            Tensor(d_shares.p, DType::FP32, {ranks, k, batch}),
            Tensor(d_anchors.p, DType::I32, {batch}), Tensor(d_drafts.p, DType::I32, {k, batch}),
            Tensor(d_bases.p, DType::I32, {batch}), Tensor(d_extents.p, DType::I32, {batch}),
            Tensor(d_rooms.p, DType::I32, {batch}), Tensor(d_wholes.p, DType::I32, {batch}), kLaw,
            out, context.stream, copies ? &second : nullptr);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(context.stream, launch);
    graph.instantiate(definition);
    std::vector<std::int32_t> rope_in(static_cast<std::size_t>(cols) * batch, -7);
    for (int b = 0; b < batch; ++b) { rope_in[static_cast<std::size_t>(b) * cols] = ropes[b]; }
    for (const char* pass : {"eager", "replay"}) {
        for (GuardedDeviceBuffer* buffer : {&d_ids, &d_verify, &d_positions, &d_places, &d_valid,
                                            &d_chains, &d_columns, &d_copied}) {
            buffer->fill(0xee);
        }
        d_ropes.copy_from_host(rope_in.data(), full);
        cuda_synchronize();
        if (pass == std::string("replay")) {
            graph.launch(context.stream);
        } else {
            launch();
        }
        context.synchronize();
        const auto check = [&](const char* what, const GuardedDeviceBuffer& buffer,
                               const std::vector<std::int32_t>& want) {
            failures += verify_exact((label + " " + pass + ": " + what).c_str(),
                                     from_device<std::int32_t>(buffer.data(), want.size()), want);
            failures += buffer.verify_guards(label + " " + what);
        };
        check("ids", d_ids, ids);
        check("drafts", d_verify, verify);
        check("positions", d_positions, positions);
        check("places", d_places, places);
        check("rope positions", d_ropes, out_ropes);
        check("valid columns", d_valid, valid);
        check("chain extents", d_chains, chains);
        check("chain columns", d_columns, columns);
        check("copied drafts", d_copied, copied);
    }
    return failures;
}

// speculative_place_side_columns: a row that went on from a side column has that column of its lane
// at its accepted place; the other lanes and columns keep theirs.
int run_place(int rows, int columns, int gap, std::uint32_t seed) {
    constexpr int kBatch = 4, kLanes = 6;
    std::mt19937 rng(seed);
    const std::size_t stride = static_cast<std::size_t>(rows) * columns + gap;
    std::vector<std::uint16_t> values(stride * kLanes);
    for (auto& x : values) { x = static_cast<std::uint16_t>(rng()); }
    const std::vector<std::int32_t> lanes = {5, 0, 3, 1}, accepted = {2, 0, columns - 1, 1},
                                    last = {columns - 1, 0, columns - 1, 2};
    GuardedDeviceBuffer d_values(values.size() * 2);
    d_values.copy_from_host(values.data(), d_values.bytes());
    DeviceBuffer d_lanes = to_device(lanes), d_accepted = to_device(accepted),
                 d_last = to_device(last);
    Tensor view(d_values.data(), DType::BF16, {rows, columns, kLanes});
    view.nb[2] = static_cast<std::int64_t>(stride * 2);
    view.nb[3] = view.nb[2] * kLanes;
    DeviceContext context;
    ops::speculative_place_side_columns(view, Tensor(d_lanes.p, DType::I32, {kBatch}),
                                        Tensor(d_accepted.p, DType::I32, {kBatch}),
                                        Tensor(d_last.p, DType::I32, {kBatch}), context.stream);
    context.synchronize();
    for (int b = 0; b < kBatch; ++b) {
        const auto lane = values.begin() + static_cast<std::ptrdiff_t>(stride * lanes[b]);
        std::copy_n(lane + static_cast<std::ptrdiff_t>(last[b]) * rows, rows,
                    lane + static_cast<std::ptrdiff_t>(accepted[b]) * rows);
    }
    const std::string label =
        "place columns of " + std::to_string(rows) + " gap " + std::to_string(gap);
    return verify_exact(label.c_str(), from_device<std::uint16_t>(d_values.data(), values.size()),
                        values) +
           d_values.verify_guards(label);
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures       = 0;
    std::uint32_t seed = 1;
    for (const int ranks : {2, 8, 16}) {
        for (const auto& [k, cols] : {std::pair{1, 2},
                                      {1, 5},
                                      {4, 5},
                                      {5, 8},
                                      {5, 16},
                                      {7, 8},
                                      {7, 4},
                                      {7, 12},
                                      {15, 8},
                                      {15, 16},
                                      {7, 32}}) {
            for (const int batch : {1, 9}) {
                failures += run_columns(ranks, k, cols, batch, false, seed++);
            }
            for (int round = 0; round < 4; ++round) {
                failures += run_columns(ranks, k, cols, 9, true, seed++);
            }
        }
    }
    // A single free column forces the first chain draft only without a competing copy.
    // Include a non-power-of-two choice count and launch the full fifteen warps.
    for (bool copies : {false, true}) { failures += run_columns(5, 15, 2, 9, copies, seed++); }
    // One draft evaluates competing choices in one warp. Wider
    // rows can split the work, including the 271-slot upper bound.
    for (int k : {1, 2, 7, 15}) {
        for (int width : {17, 18, 32}) {
            failures += run_columns(16, k, width, 9, true, seed++, true);
        }
    }
    // A matched prefix needs no slot for an alternative copy.
    // Test copies shorter than, equal to and longer than the draft.
    std::uint32_t matched_seed = 17001;
    for (int k : {1, 3, 7}) {
        for (int width : {2, 4, 8}) {
            failures += run_columns(8, k, width, 9, true, matched_seed++, true);
        }
    }
    // Nine ranks make the winning slot cross warp boundaries between successive places.
    // The full output width exercises repeated maximum and minimum reductions.
    for (bool copies : {false, true}) { failures += run_columns(9, 7, 32, 9, copies, seed++); }
    // Hit the 32-, 64- and 128-entry stripe boundaries, their first overflow
    // and a 255-entry draft. The final register stripe covers a longer copy.
    for (bool copies : {false, true}) {
        for (const int k : {2, 4, 8}) {
            failures += run_columns(15, k, 32, 9, copies, seed++);
            failures += run_columns(16, k, 32, 9, copies, seed++);
        }
        failures += run_columns(16, 15, 32, 9, copies, seed++);
    }
    // Place recovery uses ranks, or ranks + 1 at a fork. Include every legal width.
    for (int ranks = 2; ranks <= 16; ++ranks) {
        failures += run_columns(ranks, 15, 32, 9, true, seed++);
        failures += run_columns(ranks, 15, 32, 9, false, seed++);
    }
    // Every legal prefix length, including ties and zero-share places.
    for (int k = 1; k <= 15; ++k) { failures += run_columns(7, k, 32, 9, false, seed++); }
    // Test conflicts at place zero and copies that
    // agree throughout the draft prefix and run beyond its last place.
    failures += run_columns(16, 15, 17, 9, true, seed++, true);
    failures += run_columns(8, 4, 32, 9, true, seed++, true);
    failures += run_columns(9, 1, 32, 9, true, seed++, true);
    for (const int gap : {0, 96}) {
        for (const int rows : {2560, 100}) { failures += run_place(rows, 6, gap, seed++); }
    }
    std::cout << "side drafts: " << g_sides << ", chains cut: " << g_cut
              << ", copied drafts: " << g_copied << ", copies left out: " << g_lost << '\n';
    if (g_sides < 200 || g_cut < 40 || g_copied < 1000 || g_lost < 100) {
        std::cerr << "too few side drafts, cut chains or copies to prove anything\n";
        ++failures;
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " speculative draft columns (" << failures
              << " failures)\n";
    return failures == 0 ? 0 : 1;
}
