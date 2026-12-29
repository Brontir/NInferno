// The sampled tokens of speculative_accept_greedy_drafts are those sample() gives for the same
// logits, seeds and places, whatever was drafted, and their frequencies the exact probabilities,
// though the drafts are chosen with the noise of the draws: one after another over rounds of
// changing places, alone and in pairs, on the single-block route and the multi-block one.
#include "ninferno/ops/speculative_round.h"

#include "core/device.h"
#include "ninferno/ops/draft_choices.h"
#include "ninferno/ops/sampling.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

constexpr int kDrafts = 3, kColumns = kDrafts + 1, kBatch = 8;

struct Options {
    const char* name;
    ops::SamplingConfig config;
};

// Seven standard deviations of a frequency, as test_sampling.cpp.
int check_frequency(const std::string& what, double count, double n, double p) {
    const double gap = std::abs(count / n - p), limit = 7.0 * std::sqrt(p * (1 - p) / n) + 2.0 / n;
    if (gap <= limit) { return 0; }
    std::cerr << what << ": frequency " << count / n << ", not " << p << " +- " << limit << '\n';
    return 1;
}

// The kept tokens of a column and their probabilities, by the documented rule.
std::map<int, double> exact(const std::vector<float>& logits, const ops::SamplingConfig& config) {
    std::vector<int> order(logits.size());
    for (std::size_t v = 0; v < order.size(); ++v) { order[v] = static_cast<int>(v); }
    const std::size_t cap = config.top_k > 0 ? std::min(config.top_k, 64) : 64;
    const std::size_t n   = std::min(cap, order.size());
    std::partial_sort(
        order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n), order.end(),
        [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); });
    std::vector<double> weight;
    double total = 0.0, kept = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        weight.push_back(
            std::exp((double(logits[order[i]]) - logits[order[0]]) / config.temperature));
        total += weight.back();
    }
    std::map<int, double> p;
    for (std::size_t i = 0; i < n; ++i) {
        if (i > 0 && (weight[i] < config.min_p || kept >= config.top_p * total)) { break; }
        p[order[i]] = weight[i];
        kept += weight[i];
    }
    for (auto& [token, share] : p) { share /= kept; }
    return p;
}

int run_case(int domain, const Options& options, int rounds) {
    const std::string label = "domain " + std::to_string(domain) + " " + options.name;
    std::mt19937 rng(static_cast<std::uint32_t>(domain));
    std::normal_distribution<float> crowd(-14.0F, 1.0F), few(3.0F, 1.5F);
    std::vector<std::vector<float>> column(kColumns); // the same for every row
    std::vector<std::uint16_t> logits;
    for (auto& values : column) {
        for (int v = 0; v < domain; ++v) { values.push_back(crowd(rng)); }
        for (int i = 0; i < 30; ++i) { values[rng() % domain] = few(rng); }
        for (float& x : values) { x = bf16_to_f32(f32_to_bf16(x)); }
    }
    for (int row = 0; row < kBatch; ++row) {
        for (const auto& values : column) {
            for (const float x : values) { logits.push_back(f32_to_bf16(x)); }
        }
    }
    std::vector<ops::SamplingConfig> configs(kBatch, options.config);
    std::vector<ops::SamplingConfig> spread; // a config a column, for sample()
    for (int row = 0; row < kBatch; ++row) {
        configs[row].seed = 1000 + row; // neighbours, as a client numbers its requests
        spread.insert(spread.end(), kColumns, configs[row]);
    }
    DeviceBuffer d_logits = to_device(logits), d_configs = to_device(configs),
                 d_spread  = to_device(spread), d_targets(kBatch * kColumns * 4),
                 d_extents = to_device(std::vector<std::int32_t>(kBatch, kDrafts)),
                 d_lengths(kBatch * 4), d_places(kBatch * kColumns * 4),
                 d_drafts(kBatch * kDrafts * 4), d_plain(kBatch * kColumns * 4),
                 d_tokens(kBatch * kColumns * 4), d_counts(kBatch * 4), d_accepted(kBatch * 4),
                 d_anchors(kBatch * 4), d_next(kBatch * kColumns * 4),
                 d_choices(kBatch * kColumns * 8 * 4), d_shares(kBatch * kColumns * 8 * 4),
                 d_arrived = to_device(std::vector<std::int32_t>(kBatch * kColumns, 0));
    const auto* rows       = static_cast<const ops::SamplingConfig*>(d_configs.p);
    const auto* every      = static_cast<const ops::SamplingConfig*>(d_spread.p);
    WorkspaceArena workspace(64U << 20);
    DeviceContext context;
    const Tensor flat(d_logits.p, DType::BF16, {domain, kColumns * kBatch});
    const Tensor places(d_places.p, DType::I32, {kColumns * kBatch});
    std::map<int, double> first;
    std::map<std::pair<int, int>, double> pairs;
    double held  = 0.0;
    int failures = 0;
    for (int round = 0; round < rounds && failures == 0; ++round) {
        std::vector<std::int32_t> lengths, at, drafts;
        for (int row = 0; row < kBatch; ++row) {
            lengths.push_back(100 + round * 2);
            for (int i = 0; i < kColumns; ++i) { at.push_back(lengths.back() + i); }
        }
        d_lengths.copy_from_host(lengths.data(), lengths.size() * 4);
        d_places.copy_from_host(at.data(), at.size() * 4);
        // Drafts of a drafter that thinks as the target does and knows the noise.
        Tensor next(d_next.p, DType::I32, {kColumns * kBatch});
        ops::DraftChoices choices{.tokens = Tensor(d_choices.p, DType::I32, {8, kColumns * kBatch}),
                                  .probabilities =
                                      Tensor(d_shares.p, DType::FP32, {8, kColumns * kBatch}),
                                  .arrived = Tensor(d_arrived.p, DType::I32, {kColumns * kBatch}),
                                  .noise   = {every, places, 0, 0.6F}};
        ops::draft_choices(flat, domain, nullptr, next, choices, workspace, context.stream);
        Tensor plain(d_plain.p, DType::I32, {kColumns * kBatch});
        ops::sample(flat, plain, domain, every, places, ops::kSamplePurposeDecode, workspace,
                    context.stream);
        context.synchronize();
        const auto drafted = from_device<std::int32_t>(d_next.p, kColumns * kBatch);
        for (int row = 0; row < kBatch; ++row) {
            for (int i = 0; i < kDrafts; ++i) { drafts.push_back(drafted[row * kColumns + i]); }
        }
        d_drafts.copy_from_host(drafts.data(), drafts.size() * 4);
        Tensor lengths_t(d_lengths.p, DType::I32, {kBatch}),
            anchors(d_anchors.p, DType::I32, {kBatch}),
            tokens(d_tokens.p, DType::I32, {kColumns, kBatch}),
            counts(d_counts.p, DType::I32, {kBatch}), accepted(d_accepted.p, DType::I32, {kBatch});
        ops::speculative_accept_greedy_drafts(
            Tensor(d_targets.p, DType::I32, {kColumns, kBatch}),
            Tensor(d_logits.p, DType::BF16, {domain, kColumns, kBatch}),
            Tensor(d_drafts.p, DType::I32, {kDrafts, kBatch}),
            Tensor(d_extents.p, DType::I32, {kBatch}), lengths_t, anchors, tokens, counts, accepted,
            domain, rows, workspace, context.stream);
        context.synchronize();
        const auto want  = from_device<std::int32_t>(d_plain.p, kColumns * kBatch);
        const auto got   = from_device<std::int32_t>(d_tokens.p, kColumns * kBatch);
        const auto taken = from_device<std::int32_t>(d_counts.p, kBatch);
        for (int row = 0; row < kBatch; ++row) {
            int n = 0; // plain decoding's tokens up to the first that was not drafted
            while (n < kDrafts && want[row * kColumns + n] == drafts[row * kDrafts + n]) { ++n; }
            failures += taken[row] != n + 1;
            for (int i = 0; i <= n; ++i) {
                failures += got[row * kColumns + i] != want[row * kColumns + i];
            }
            if (failures != 0) {
                std::cerr << label << ": round " << round << " row " << row
                          << " is not plain decoding's\n";
                break;
            }
            held += n;
            first[got[row * kColumns]] += 1.0;
            pairs[{want[row * kColumns], want[row * kColumns + 1]}] += 1.0;
        }
    }
    const double n = double(rounds) * kBatch;
    const auto p0  = exact(column[0], options.config);
    const auto p1  = exact(column[1], options.config);
    double seen    = 0.0;
    for (const auto& [token, p] : p0) {
        failures += check_frequency(label + " token " + std::to_string(token), first[token], n, p);
        seen += first[token];
        for (const auto& [after, q] : p1) { // independent of each other
            const std::pair<int, int> both{token, after};
            failures += check_frequency(label + " a pair", pairs[both], n, p * q);
        }
    }
    if (seen != n) {
        std::cerr << label << ": tokens the options do not keep\n";
        ++failures;
    }
    std::cout << "  " << label << ": " << p0.size() << " kept tokens, " << held / n
              << " of 3 drafts taken a round" << (failures == 0 ? " ok" : " FAIL") << '\n';
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const auto config = [](float temperature, int top_k, float top_p, float min_p) {
        ops::SamplingConfig out;
        out.temperature = temperature, out.top_k = top_k, out.top_p = top_p, out.min_p = min_p;
        return out;
    };
    int failures = 0;
    for (const auto& [domain, rounds] : {std::pair{200, 1500}, {248077, 1500}}) {
        for (const Options& options :
             {Options{"T 1", config(1.0F, 0, 1.0F, 0.0F)},
              Options{"T 0.7 top-k 20 top-p 0.8", config(0.7F, 20, 0.8F, 0.0F)},
              Options{"T 1.3 min-p 0.05", config(1.3F, 40, 1.0F, 0.05F)}}) {
            failures += run_case(domain, options, rounds);
        }
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " speculative_draws (" << failures
              << " failures)\n";
    return failures == 0 ? 0 : 1;
}
