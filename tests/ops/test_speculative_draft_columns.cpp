// speculative_prepare_draft_columns: which places of a row's draft tree its verify columns hold,
// against an FP64 oracle of the documented rule and against the host's choose_draft_columns, which
// a round chosen on the host takes; then speculative_place_side_columns.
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
};

struct Expected {
    std::vector<std::int32_t> ids, drafts, positions, places, ropes;
    std::int32_t valid = 0, extent = 0, columns = 0;
    int sides = 0;
    bool near = false; // two chances too close for FP32 to order as FP64 does
};

Expected oracle(const Row& r, int ranks, int k, int cols) {
    struct Choice {
        double chance;
        int place, rank, token;
        bool own;
    };

    std::vector<Choice> all;
    const int extent = std::clamp(r.extent, 0, k), columns = std::clamp(r.room, 0, cols - 1);
    double held = 1.0;
    for (int i = 0; i < extent; ++i) {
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
            return sum > 0.0 ? held * double(kLaw.cover) * weight[j] / sum : 0.0;
        };
        const double chain = chance(own);
        for (int j = 0; j < ranks; ++j) {
            all.push_back({r.whole ? chance(j) : std::min(chance(j), chain), i, j,
                           r.choices[static_cast<std::size_t>(i) * ranks + j], j == own});
        }
        held = chain;
    }
    std::erase_if(all, [&](const Choice& c) { return !(c.chance > 0.0) || (r.whole && c.own); });
    std::stable_sort(all.begin(), all.end(), [](const Choice& a, const Choice& b) {
        if (a.chance != b.chance) { return a.chance > b.chance; }
        if (a.place != b.place) { return a.place < b.place; }
        if (a.own != b.own) { return a.own; }
        return a.rank < b.rank;
    });
    Expected out;
    for (std::size_t i = 1; i < all.size(); ++i) {
        const double ratio = all[i].chance / all[i - 1].chance;
        out.near           = out.near || (ratio != 1.0 && ratio > 1.0 - 3e-5) ||
                   (ratio == 1.0 && all[i].place != all[i - 1].place);
    }
    int chain = r.whole ? std::min(extent, columns) : 0;
    std::vector<Choice> sides;
    for (const Choice& c : all) {
        if (chain + static_cast<int>(sides.size()) >= columns) { break; }
        if (c.own) {
            ++chain;
        } else {
            sides.push_back(c);
        }
    }
    if (chain == 0) {
        chain = std::min(extent, columns);
        sides.clear();
    }
    const int last = chain + static_cast<int>(sides.size());
    for (int j = 0; j < cols; ++j) {
        const int column = std::min(j, last);
        const int place  = column <= chain ? column : sides[column - chain - 1].place + 1;
        const int token  = j == 0 || j > last ? r.anchor
                           : j <= chain       ? r.drafts[j - 1]
                                              : sides[j - chain - 1].token;
        out.ids.push_back(token);
        if (j > 0) { out.drafts.push_back(token); }
        out.positions.push_back(r.base + column);
        out.places.push_back(r.base + place);
        out.ropes.push_back(r.rope + place);
    }
    out.valid = last + 1, out.extent = chain, out.columns = chain + 1;
    out.sides = static_cast<int>(sides.size());
    return out;
}

Row make_row(std::mt19937& rng, int ranks, int k, int cols, int kind) {
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    const auto below = [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng); };
    Row r;
    r.anchor = below(200000), r.base = 1000 + below(100000), r.rope = r.base + below(500) - 250;
    r.extent = kind == 1 ? below(k + 1) : k;
    r.room   = kind == 2 ? below(cols + 2) : cols - 1;
    r.whole  = kind == 3 || kind == 4 ? 1 : 0;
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
        // A sampled row's draft is drawn (kind 4), any other's is the likeliest.
        r.drafts.push_back(
            r.choices[static_cast<std::size_t>(i) * ranks + (kind == 4 ? below(ranks) : 0)]);
    }
    return r;
}

int g_sides = 0, g_cut = 0;

int run_columns(int ranks, int k, int cols, int batch, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const std::string label = "ranks " + std::to_string(ranks) + " K " + std::to_string(k) +
                              " columns " + std::to_string(cols) + " batch " +
                              std::to_string(batch) + " seed " + std::to_string(seed);
    std::vector<std::int32_t> choices, drafts, anchors, bases, extents, rooms, wholes, ropes;
    std::vector<float> shares;
    std::vector<std::int32_t> ids, verify, positions, places, out_ropes, valid, chains, columns;
    int failures = 0;
    for (int b = 0; b < batch; ++b) {
        const int kind = static_cast<int>((seed + b) % 9);
        Row r          = make_row(rng, ranks, k, cols, kind);
        Expected want  = oracle(r, ranks, k, cols);
        for (int tries = 0; want.near && tries < 100; ++tries) {
            r    = make_row(rng, ranks, k, cols, kind);
            want = oracle(r, ranks, k, cols);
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
        g_sides += want.sides;
        g_cut += want.extent < std::min({r.extent, cols - 1, std::max(r.room, 0)}) ? 1 : 0;
        if (ranks == static_cast<int>(plan::kDraftStepChoices) && r.whole == 0) {
            // The host's function takes the same places.
            std::vector<plan::DraftStepChoices> steps(static_cast<std::size_t>(r.extent));
            for (std::size_t i = 0; i < steps.size(); ++i) {
                std::copy_n(r.choices.begin() + i * ranks, ranks, steps[i].tokens.begin());
                std::copy_n(r.shares.begin() + i * ranks, ranks, steps[i].probabilities.begin());
            }
            std::array<plan::SideDraft, plan::kMaximumRowDrafts> sides{};
            const plan::DraftColumns got = plan::choose_draft_columns(
                steps, static_cast<std::uint32_t>(std::clamp(r.room, 0, cols - 1)), sides);
            bool same = static_cast<int>(got.chain) == want.extent &&
                        static_cast<int>(got.sides) == want.sides;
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
                 d_rooms = to_device(rooms), d_wholes = to_device(wholes);
    const std::size_t full = static_cast<std::size_t>(cols) * batch * 4;
    GuardedDeviceBuffer d_ids(full), d_verify(full - batch * 4), d_positions(full), d_places(full),
        d_ropes(full), d_valid(batch * 4), d_chains(batch * 4), d_columns(batch * 4);
    ops::SpeculativeDraftColumns out{
        .verify_ids     = Tensor(d_ids.data(), DType::I32, {cols, batch}),
        .verify_drafts  = Tensor(d_verify.data(), DType::I32, {cols - 1, batch}),
        .positions      = Tensor(d_positions.data(), DType::I32, {cols, batch}),
        .places         = Tensor(d_places.data(), DType::I32, {cols, batch}),
        .rope_positions = Tensor(d_ropes.data(), DType::I32, {cols, batch}),
        .valid_columns  = Tensor(d_valid.data(), DType::I32, {batch}),
        .chain_extents  = Tensor(d_chains.data(), DType::I32, {batch}),
        .chain_columns  = Tensor(d_columns.data(), DType::I32, {batch})};
    DeviceContext context;
    const auto launch = [&] {
        ops::speculative_prepare_draft_columns(
            Tensor(d_choices.p, DType::I32, {ranks, k, batch}),
            Tensor(d_shares.p, DType::FP32, {ranks, k, batch}),
            Tensor(d_anchors.p, DType::I32, {batch}), Tensor(d_drafts.p, DType::I32, {k, batch}),
            Tensor(d_bases.p, DType::I32, {batch}), Tensor(d_extents.p, DType::I32, {batch}),
            Tensor(d_rooms.p, DType::I32, {batch}), Tensor(d_wholes.p, DType::I32, {batch}), kLaw,
            out, context.stream);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(context.stream, launch);
    graph.instantiate(definition);
    std::vector<std::int32_t> rope_in(static_cast<std::size_t>(cols) * batch, -7);
    for (int b = 0; b < batch; ++b) { rope_in[static_cast<std::size_t>(b) * cols] = ropes[b]; }
    for (const char* pass : {"eager", "replay"}) {
        for (GuardedDeviceBuffer* buffer :
             {&d_ids, &d_verify, &d_positions, &d_places, &d_valid, &d_chains, &d_columns}) {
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
                                      {15, 16}}) {
            for (const int batch : {1, 9}) {
                failures += run_columns(ranks, k, cols, batch, seed++);
            }
        }
    }
    for (const int gap : {0, 96}) {
        for (const int rows : {2560, 100}) { failures += run_place(rows, 6, gap, seed++); }
    }
    std::cout << "side drafts: " << g_sides << ", chains cut: " << g_cut << '\n';
    if (g_sides < 200 || g_cut < 40) {
        std::cerr << "too few side drafts or cut chains to prove anything\n";
        ++failures;
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " speculative draft columns (" << failures
              << " failures)\n";
    return failures == 0 ? 0 : 1;
}
