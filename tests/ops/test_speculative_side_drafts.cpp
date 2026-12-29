// speculative_accept_greedy_drafts with side drafts (SpeculativeSideDrafts): rows whose chain
// breaks where a side draft holds the token go on from its column. An FP64 oracle of the documented
// rule walks each row alone; greedy, penalized and sampled rows share a call, on the single-block
// route and the multi-block one.
#include "ninferno/ops/speculative_round.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

double uniform(std::uint64_t seed, int position, int purpose) {
    std::uint64_t key =
        splitmix64(seed ^ (static_cast<std::uint32_t>(position) * 0xD1B54A32D192ED03ull));
    key = splitmix64(key ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(purpose)) << 21));
    return static_cast<double>(key >> 40) / 16777216.0;
}

struct Case {
    int domain = 0, k = 0, batch = 0;
    std::vector<std::uint16_t> logits; // [batch][k + 1][domain]
    std::vector<std::int32_t> targets; // [batch][k + 1], the raw argmax
    std::vector<std::int32_t> drafts;  // [batch][k]
    std::vector<std::int32_t> places;  // [batch][k + 1]
    std::vector<std::int32_t> extents, valid, lengths;
    std::vector<ops::SamplingConfig> configs;
    std::vector<std::int32_t> counts; // [batch][domain]

    [[nodiscard]] float logit(int row, int column, int token) const {
        return bf16_to_f32(
            logits[(static_cast<std::size_t>(row) * (k + 1) + column) * domain + token]);
    }
};

Case make_case(int domain, int k, int batch, std::uint32_t seed, int top_k) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0F, 1.5F);
    std::uniform_int_distribution<int> any(0, domain - 1);
    const auto chance = [&](double p) { return std::uniform_real_distribution<>(0, 1)(rng) < p; };
    const auto below  = [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng); };
    Case c;
    c.domain = domain, c.k = k, c.batch = batch;
    c.logits.resize(static_cast<std::size_t>(batch) * (k + 1) * domain);
    for (std::uint16_t& x : c.logits) { x = f32_to_bf16(noise(rng)); }
    for (int row = 0; row < batch; ++row) {
        const int chain  = row == 0 ? k / 2 : below(k + 1);
        const int sides  = chain == 0 || row == 1 ? 0 : k - chain;
        const int base   = 1000 * (row + 1);
        const int origin = base + 37 * row; // places may run from another origin than positions
        std::vector<int> best(static_cast<std::size_t>(k + 1)); // each column's likely token
        for (int i = 0; i <= k; ++i) { best[i] = any(rng); }
        c.places.push_back(origin);
        for (int i = 0; i < k; ++i) {
            if (i < chain) {
                c.drafts.push_back(chance(0.7) ? best[i] : any(rng));
                c.places.push_back(origin + i + 1);
            } else if (i < chain + sides) {
                const int parent = below(chain);
                // Often the token that breaks the chain there, sometimes at another place.
                c.drafts.push_back(chance(0.8) ? best[parent] : best[below(chain)]);
                c.places.push_back(origin + parent + 1);
            } else {
                c.drafts.push_back(any(rng));
                c.places.push_back(origin + chain + sides);
            }
        }
        for (int i = 0; i <= k; ++i) {
            auto* column = c.logits.data() + (static_cast<std::size_t>(row) * (k + 1) + i) * domain;
            column[best[i]] = f32_to_bf16(9.0F);
            c.targets.push_back(static_cast<std::int32_t>(
                std::max_element(column, column + domain,
                                 [](std::uint16_t a, std::uint16_t b) {
                                     return bf16_to_f32(a) < bf16_to_f32(b);
                                 }) -
                column));
        }
        c.extents.push_back(chain);
        c.valid.push_back(1 + chain + sides);
        c.lengths.push_back(base);
        ops::SamplingConfig config;
        const int mode = row % 4; // greedy, penalized greedy, sampled, penalized and sampled
        if (mode == 1 || mode == 3) {
            config.presence_penalty  = 6.0F;
            config.frequency_penalty = 2.0F;
        }
        if (mode >= 2) {
            config.temperature = 0.9F;
            config.top_k       = top_k;
            config.top_p       = 0.98F;
            config.seed        = 77 + seed * 31 + row;
        }
        c.configs.push_back(config);
        for (int v = 0; v < domain; ++v) { c.counts.push_back(0); }
        // Some of the row's likely tokens came before: the penalties move the choices.
        for (int i = 0; i <= k; i += 3) {
            c.counts[static_cast<std::size_t>(row) * domain + best[i]] = 1 + i % 2;
        }
    }
    return c;
}

// The tokens a column may give, best first, with their probabilities.
struct Distribution {
    std::vector<int> ids;
    std::vector<double> p;
};

Distribution distribution(const Case& c, int row, int column, const std::vector<int>& prefix) {
    const ops::SamplingConfig& config = c.configs[row];
    std::vector<double> value(static_cast<std::size_t>(c.domain));
    for (int v = 0; v < c.domain; ++v) {
        const int count = c.counts[static_cast<std::size_t>(row) * c.domain + v] +
                          static_cast<int>(std::count(prefix.begin(), prefix.end(), v));
        value[v] = double(c.logit(row, column, v)) -
                   (count > 0 ? double(config.presence_penalty) : 0.0) -
                   double(config.frequency_penalty) * count;
    }
    std::vector<int> order(static_cast<std::size_t>(c.domain));
    std::iota(order.begin(), order.end(), 0);
    const bool greedy   = !(config.temperature > 0.0F);
    const std::size_t n = greedy ? 1 : std::min(config.top_k, c.domain);
    std::partial_sort(order.begin(), order.begin() + n, order.end(), [&](int a, int b) {
        return value[a] > value[b] || (value[a] == value[b] && a < b);
    });
    Distribution out;
    if (greedy) { return {{order[0]}, {1.0}}; }
    std::vector<double> weight;
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        weight.push_back(std::exp((value[order[i]] - value[order[0]]) / config.temperature));
        total += weight.back();
    }
    double kept = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        out.ids.push_back(order[i]);
        out.p.push_back(weight[i]);
        kept += weight[i];
        if (kept >= double(config.top_p) * total) { break; }
    }
    for (double& p : out.p) { p /= kept; }
    return out;
}

int draw(const Distribution& d, int without, double u) {
    double mass = 0.0;
    for (std::size_t i = 0; i < d.ids.size(); ++i) { mass += d.ids[i] == without ? 0.0 : d.p[i]; }
    double sum = 0.0;
    int last   = d.ids[0];
    for (std::size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == without) { continue; }
        sum += d.p[i];
        last = d.ids[i];
        if (u * mass < sum) { break; }
    }
    return last;
}

struct Expected {
    std::vector<std::int32_t> tokens, licensed, accepted, lengths, anchors, columns, from, to,
        counts;
    int mended = 0;
};

Expected oracle(const Case& c, bool with_sides) {
    Expected out;
    out.counts = c.counts;
    for (int row = 0; row < c.batch; ++row) {
        const ops::SamplingConfig& config = c.configs[row];
        const std::int32_t* drafts        = c.drafts.data() + static_cast<std::size_t>(row) * c.k;
        const bool greedy                 = !(config.temperature > 0.0F);
        const int base = c.lengths[row], chain = c.extents[row];
        std::vector<int> tokens;
        int column = 0;
        while (true) { // the chain
            const Distribution d = distribution(c, row, column, tokens);
            if (column == chain) {
                tokens.push_back(greedy ? d.ids[0]
                                        : draw(d, -1,
                                               uniform(config.seed, base + chain + 1,
                                                       ops::kSamplePurposeSpeculativeBonus)));
                break;
            }
            const int draft = drafts[column];
            const auto at   = std::find(d.ids.begin(), d.ids.end(), draft);
            const double p  = at == d.ids.end() ? 0.0 : d.p[at - d.ids.begin()];
            if (greedy ? d.ids[0] == draft
                       : uniform(config.seed, base + column + 1,
                                 ops::kSamplePurposeSpeculativeAccept) < p) {
                tokens.push_back(draft);
                ++column;
                continue;
            }
            tokens.push_back(greedy ? d.ids[0]
                                    : draw(d, draft,
                                           uniform(config.seed, base + column + 1,
                                                   ops::kSamplePurposeSpeculativeCorrection)));
            break;
        }
        int side = -1;
        for (int s = chain + 1; with_sides && column < chain && s < c.valid[row] && side < 0; ++s) {
            const int parent = c.places[static_cast<std::size_t>(row) * (c.k + 1) + s] -
                               c.places[static_cast<std::size_t>(row) * (c.k + 1)] - 1;
            if (parent == column && drafts[s - 1] == tokens.back()) { side = s; }
        }
        if (side >= 0) {
            const Distribution d = distribution(c, row, side, tokens);
            tokens.push_back(greedy ? d.ids[0]
                                    : draw(d, -1,
                                           uniform(config.seed, base + column + 2,
                                                   ops::kSamplePurposeSpeculativeBonus)));
            ++out.mended;
        }
        const int produced = static_cast<int>(tokens.size());
        out.licensed.push_back(produced);
        out.accepted.push_back(produced - 1);
        out.lengths.push_back(base + produced);
        out.anchors.push_back(tokens.back());
        out.columns.push_back(side >= 0 ? side : column);
        out.from.push_back(side >= 0 ? base + side : -1);
        out.to.push_back(side >= 0 ? base + column + 1 : -1);
        for (const int token : tokens) {
            ++out.counts[static_cast<std::size_t>(row) * c.domain + token];
        }
        tokens.resize(static_cast<std::size_t>(c.k + 1), 0);
        out.tokens.insert(out.tokens.end(), tokens.begin(), tokens.end());
    }
    return out;
}

int g_mended = 0;

int run_case(int domain, int k, int batch, std::uint32_t seed, int top_k = 16) {
    const std::string label = "domain " + std::to_string(domain) + " K " + std::to_string(k) +
                              " batch " + std::to_string(batch) + " seed " + std::to_string(seed);
    const Case c          = make_case(domain, k, batch, seed, top_k);
    const int columns     = k + 1;
    DeviceBuffer d_logits = to_device(c.logits), d_targets = to_device(c.targets),
                 d_drafts = to_device(c.drafts), d_places = to_device(c.places),
                 d_extents = to_device(c.extents), d_valid = to_device(c.valid),
                 d_counts = to_device(c.counts);
    auto configs          = c.configs;
    for (int row = 0; row < batch; ++row) {
        configs[row].token_counts =
            static_cast<std::int32_t*>(d_counts.p) + static_cast<std::size_t>(row) * domain;
    }
    DeviceBuffer d_configs = to_device(configs);
    GuardedDeviceBuffer d_lengths(batch * 4), d_anchors(batch * 4), d_tokens(batch * columns * 4),
        d_licensed(batch * 4), d_accepted(batch * 4), d_columns(batch * 4), d_from(batch * 4),
        d_to(batch * 4);
    const auto vector_of = [&](GuardedDeviceBuffer& b) {
        return Tensor(b.data(), DType::I32, {batch});
    };
    Tensor lengths = vector_of(d_lengths), anchors = vector_of(d_anchors),
           licensed = vector_of(d_licensed), accepted = vector_of(d_accepted);
    Tensor tokens(d_tokens.data(), DType::I32, {columns, batch});
    const ops::SpeculativeSideDrafts sides{
        .valid_columns = Tensor(d_valid.p, DType::I32, {batch}),
        .places        = Tensor(d_places.p, DType::I32, {columns, batch}),
        .last_columns  = vector_of(d_columns),
        .moved_from    = vector_of(d_from),
        .moved_to      = vector_of(d_to),
    };
    const std::size_t bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(domain, k, k, batch, batch);
    GuardedDeviceBuffer d_workspace(std::max<std::size_t>(bytes, 4));
    WorkspaceArena workspace(DeviceSpan{d_workspace.data(), d_workspace.bytes()});
    DeviceContext context;
    const auto launch = [&](bool with_sides) {
        ops::speculative_accept_greedy_drafts(
            Tensor(d_targets.p, DType::I32, {columns, batch}),
            Tensor(d_logits.p, DType::BF16, {domain, columns, batch}),
            Tensor(d_drafts.p, DType::I32, {k, batch}), Tensor(d_extents.p, DType::I32, {batch}),
            lengths, anchors, tokens, licensed, accepted, domain,
            static_cast<const ops::SamplingConfig*>(d_configs.p), workspace, context.stream,
            with_sides ? &sides : nullptr);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(context.stream, [&] { launch(true); });
    graph.instantiate(definition);
    int failures = 0;
    for (const char* pass : {"sides", "replay", "chain alone"}) {
        const bool with_sides = pass != std::string("chain alone");
        const Expected want   = oracle(c, with_sides);
        g_mended += want.mended;
        d_lengths.copy_from_host(c.lengths.data(), d_lengths.bytes());
        d_counts.copy_from_host(c.counts.data(), c.counts.size() * 4);
        for (GuardedDeviceBuffer* out :
             {&d_anchors, &d_tokens, &d_licensed, &d_accepted, &d_columns, &d_from, &d_to}) {
            out->fill(0xee);
        }
        cuda_synchronize();
        if (pass == std::string("replay")) {
            graph.launch(context.stream);
        } else {
            launch(with_sides);
        }
        context.synchronize();
        const auto check = [&](const char* what, const void* data,
                               const std::vector<std::int32_t>& expected) {
            failures += verify_exact((label + " " + pass + ": " + what).c_str(),
                                     from_device<std::int32_t>(data, expected.size()), expected);
        };
        check("tokens", d_tokens.data(), want.tokens);
        check("counts", d_licensed.data(), want.licensed);
        check("accepted", d_accepted.data(), want.accepted);
        check("lengths", d_lengths.data(), want.lengths);
        check("anchors", d_anchors.data(), want.anchors);
        check("token counts", d_counts.p, want.counts);
        if (with_sides) {
            check("last columns", d_columns.data(), want.columns);
            check("moved from", d_from.data(), want.from);
            check("moved to", d_to.data(), want.to);
        }
        for (GuardedDeviceBuffer* buffer :
             {&d_lengths, &d_anchors, &d_tokens, &d_licensed, &d_accepted, &d_columns, &d_from,
              &d_to, &d_workspace}) {
            failures += buffer->verify_guards(label);
        }
    }
    return failures;
}

// speculative_place_side_drafts: a row that went on from a side column has that column's id and
// hidden at its accepted place; the other rows, and every other column, keep theirs.
int run_place(int rows, int columns, std::uint32_t seed, bool fused = false,
              bool features = false) {
    constexpr int kBatch = 4;
    std::mt19937 rng(seed);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(columns) * kBatch);
    std::vector<std::uint16_t> hidden(ids.size() * rows);
    for (auto& x : ids) { x = static_cast<std::int32_t>(rng() % 100000); }
    for (auto& x : hidden) { x = static_cast<std::uint16_t>(rng()); }
    const std::vector<std::int32_t> accepted = {2, 0, columns - 1, 1},
                                    last     = {columns - 1, 0, columns - 1, 2};
    GuardedDeviceBuffer d_ids(ids.size() * 4), d_hidden(hidden.size() * 2);
    d_ids.copy_from_host(ids.data(), d_ids.bytes());
    d_hidden.copy_from_host(hidden.data(), d_hidden.bytes());
    DeviceBuffer d_accepted = to_device(accepted), d_last = to_device(last);
    Tensor id_view(d_ids.data(), DType::I32, {columns, kBatch});
    Tensor hidden_view(d_hidden.data(), DType::BF16, {rows, columns, kBatch});
    DeviceContext context;
    constexpr int kSlots                  = 2 * kBatch + 1;
    const std::vector<std::int32_t> slots = {7, 1, 5, 3};
    DeviceBuffer d_slots                  = to_device(slots);
    GuardedDeviceBuffer d_selected(rows * kBatch * 2), d_store(rows * kSlots * 2);
    d_store.fill(0x35);
    Tensor selected(d_selected.data(), DType::BF16, {rows, kBatch});
    Tensor store(d_store.data(), DType::BF16, {rows, kSlots});
    int feature_failures = 0;
    if (features) {
        const int width                       = 3 * rows;
        const int pitch                       = columns + 3;
        const std::vector<std::int32_t> lanes = {6, 2, 7, 0};
        std::vector<std::uint16_t> h(static_cast<std::size_t>(width) * pitch * kSlots);
        for (auto& x : h) x = static_cast<std::uint16_t>(rng());
        GuardedDeviceBuffer f(h.size() * 2);
        f.copy_from_host(h.data(), f.bytes());
        DeviceBuffer indices = to_device(lanes);
        Tensor view = Tensor(f.data(), DType::BF16, {width, pitch, kSlots}).slice(1, 0, columns);
        ops::speculative_place_scatter_features(
            id_view, hidden_view, Tensor(d_accepted.p, DType::I32, {kBatch}),
            Tensor(d_last.p, DType::I32, {kBatch}), Tensor(d_slots.p, DType::I32, {kBatch}),
            selected, store, view, Tensor(indices.p, DType::I32, {kBatch}), context.stream);
        context.synchronize();
        for (int b = 0; b < kBatch; ++b) {
            if (last[b] == accepted[b]) continue;
            const auto base = h.begin() + lanes[b] * pitch * width;
            std::copy_n(base + last[b] * width, width, base + accepted[b] * width);
        }
        feature_failures +=
            verify_exact("features", from_device<std::uint16_t>(f.data(), h.size()), h);
        feature_failures += f.verify_guards("features");
    } else if (fused) {
        ops::speculative_place_scatter_hidden(
            id_view, hidden_view, Tensor(d_accepted.p, DType::I32, {kBatch}),
            Tensor(d_last.p, DType::I32, {kBatch}), Tensor(d_slots.p, DType::I32, {kBatch}),
            selected, store, context.stream);
    } else {
        ops::speculative_place_side_drafts(id_view, hidden_view,
                                           Tensor(d_accepted.p, DType::I32, {kBatch}),
                                           Tensor(d_last.p, DType::I32, {kBatch}), context.stream);
    }
    context.synchronize();
    for (int b = 0; b < kBatch; ++b) {
        const std::size_t from = static_cast<std::size_t>(b) * columns + last[b],
                          to   = static_cast<std::size_t>(b) * columns + accepted[b];
        ids[to]                = ids[from];
        std::copy_n(hidden.begin() + from * rows, rows, hidden.begin() + to * rows);
    }
    const std::string label = "place rows " + std::to_string(rows);
    int failures            = feature_failures;
    if (fused) {
        std::vector<std::uint16_t> expected(rows * kBatch), state(rows * kSlots, 0x3535);
        for (int b = 0; b < kBatch; ++b) {
            const auto from = hidden.begin() + (b * columns + accepted[b]) * rows;
            std::copy_n(from, rows, expected.begin() + b * rows);
            std::copy_n(from, rows, state.begin() + slots[b] * rows);
        }
        failures += verify_exact(
            "selected", from_device<std::uint16_t>(d_selected.data(), expected.size()), expected);
        failures +=
            verify_exact("stored", from_device<std::uint16_t>(d_store.data(), state.size()), state);
        failures += d_selected.verify_guards(label) + d_store.verify_guards(label);
    }
    return failures +
           verify_exact((label + " ids").c_str(),
                        from_device<std::int32_t>(d_ids.data(), ids.size()), ids) +
           verify_exact((label + " hidden").c_str(),
                        from_device<std::uint16_t>(d_hidden.data(), hidden.size()), hidden) +
           d_ids.verify_guards(label) + d_hidden.verify_guards(label);
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures       = 0;
    std::uint32_t seed = 1;
    // One block a row for small vocabularies, then the multi-block
    // route.
    for (const auto& [domain, k] :
         {std::pair{64, 7}, {64, 15}, {2000, 18}, {4099, 7}, {4099, 15}}) {
        for (const int batch : {1, 4, 8, 8, 8}) { failures += run_case(domain, k, batch, seed++); }
    }
    // Chain plus terminal fills a warp at k=31. The next size needs the wide path.
    for (int k : {30, 31, 32}) { failures += run_case(4099, k, 4, seed++); }
    failures += run_case(262144, 15, 4, seed++);
    // Both halves of the correction distribution and both group layouts.
    for (int cap : {1, 2, 31, 32, 33, 40, 63, 64}) {
        failures += run_case(4099, 15, 8, 32001 + cap, cap);
    }
    failures += run_case(114689, 7, 4, 32101, 64);
    // Four requests and eight columns. One extra token introduces group eight and
    // reaches the 256-block launch boundary, including the side-column replays.
    failures += run_case(114688, 7, 4, seed++);
    failures += run_case(114689, 7, 4, seed++);
    for (const int rows : {2560, 100}) { failures += run_place(rows, 6, seed++); }
    for (int rows : {1023, 4096}) { failures += run_place(rows, 16, seed++, true); }
    for (int rows : {1023, 4096}) { failures += run_place(rows, 16, seed++, true, true); }
    std::cout << "side drafts taken: " << g_mended << '\n';
    if (g_mended < 40) {
        std::cerr << "too few rows went on from a side draft to prove anything\n";
        ++failures;
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " speculative side drafts (" << failures
              << " failures)\n";
    return failures == 0 ? 0 : 1;
}
