#include "ninferno/ops/candidate_selector.h"

#include "ops/op_tester.h"
#include "core/decode_graph.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

constexpr std::int32_t kCandidates   = 16;
int kSteps                           = 7;
float g_softcap                      = 0.0F; // the Op's soft cap of every edge; 0: none
constexpr std::int32_t kRank         = 256;
constexpr std::int32_t kCodebookRows = 248320;
constexpr std::int32_t kTokenDomain  = 248077;
constexpr std::int32_t kMaxBatch     = 8;

// How the codebooks reach the Op: BF16 Tensors, BF16 Weights, or Q4_0 GGUF planes (the published
// dflash GGUF's form) read by the generic decode. The Q4_0 fixture values are (q - 8) / 16,
// exact in BF16 as well, so every form shares one oracle.
enum class CodebookForm { Bf16Tensor, Bf16Weight, Q4_0Weight, Q8Weight, Q4ToQ8 };
CodebookForm g_form = CodebookForm::Bf16Tensor;

CodebookForm codebook_form(bool predecessor) {
    if (g_form != CodebookForm::Q4ToQ8) return g_form;
    return predecessor ? CodebookForm::Q4_0Weight : CodebookForm::Q8Weight;
}

constexpr PointwiseCriterion kProbabilityCriterion{/*absolute=*/2.0e-6,
                                                   /*relative=*/2.0e-5};

std::uint32_t mix32(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

float represented_pattern(std::uint32_t first, std::uint32_t second, std::uint32_t seed,
                          float scale, bool four_bit = false) {
    const std::uint32_t mixed = mix32(first * 0x9e3779b9U ^ second * 0x85ebca6bU ^ seed);
    int centered              = four_bit ? static_cast<int>((mixed >> 8) & 0xfU) - 8
                                         : static_cast<int>((mixed >> 8) & 0xffU) - 128;
    if (centered == 0) { centered = ((first + second) & 1U) == 0 ? 1 : -1; }
    return bf16_to_f32(f32_to_bf16(static_cast<float>(centered) * scale));
}

float predecessor_value(std::int32_t token, std::int32_t rank) {
    // Q4_0 codebooks: (q - 8) / 16, the same range as the BF16 fixture's c / 256.
    const bool q4 = codebook_form(true) == CodebookForm::Q4_0Weight;
    return represented_pattern(static_cast<std::uint32_t>(token), static_cast<std::uint32_t>(rank),
                               101U, q4 ? 1.0F / 16.0F : 1.0F / 256.0F, q4);
}

float successor_value(std::int32_t token, std::int32_t rank) {
    // Q4_0 codebooks: (q - 8) / 16, the same range as the BF16 fixture's c / 256.
    const bool q4 = codebook_form(false) == CodebookForm::Q4_0Weight;
    return represented_pattern(static_cast<std::uint32_t>(token), static_cast<std::uint32_t>(rank),
                               211U, q4 ? 1.0F / 16.0F : 1.0F / 256.0F, q4);
}

std::size_t candidate_offset(std::int32_t batch, std::int32_t step, std::int32_t candidate) {
    return (static_cast<std::size_t>(batch) * kSteps + step) * kCandidates + candidate;
}

std::size_t lattice_offset(std::int32_t batch, std::int32_t step, std::int32_t predecessor_rank,
                           std::int32_t candidate) {
    return ((static_cast<std::size_t>(batch) * kSteps + step) * kCandidates + predecessor_rank) *
               kCandidates +
           candidate;
}

std::vector<std::int32_t> make_candidate_ids() {
    std::vector<std::int32_t> result(static_cast<std::size_t>(kMaxBatch) * kSteps * kCandidates);
    for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
        for (std::int32_t step = 0; step < kSteps; ++step) {
            for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                const std::int32_t token = 1000 + batch * 20000 + step * 257 + candidate;
                if (token >= kTokenDomain) { throw std::logic_error("candidate fixture overflow"); }
                result[candidate_offset(batch, step, candidate)] = token;
            }
        }
    }
    return result;
}

std::vector<float> make_unary_scores(std::uint32_t salt = 0) {
    std::vector<float> result(static_cast<std::size_t>(kMaxBatch) * kSteps * kCandidates);
    for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
        for (std::int32_t step = 0; step < kSteps; ++step) {
            for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                const std::uint32_t mixed = mix32(static_cast<std::uint32_t>(
                    (batch * kSteps + step) * kCandidates + candidate + 307 + salt * 7919));
                const float variation =
                    static_cast<float>(static_cast<int>((mixed >> 10) & 0xffU) - 128) / 512.0F;
                result[candidate_offset(batch, step, candidate)] =
                    variation + static_cast<float>(kCandidates - candidate) * 0.0078125F;
            }
        }
    }
    return result;
}

std::vector<std::uint16_t> make_projected_hidden() {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(kMaxBatch) * kSteps * kRank);
    for (std::int32_t column = 0; column < kMaxBatch * kSteps; ++column) {
        for (std::int32_t rank = 0; rank < kRank; ++rank) {
            result[static_cast<std::size_t>(column) * kRank + rank] = f32_to_bf16(
                represented_pattern(static_cast<std::uint32_t>(column),
                                    static_cast<std::uint32_t>(rank), 401U, 1.0F / 512.0F));
        }
    }
    return result;
}

std::vector<std::int32_t> make_anchors() {
    std::vector<std::int32_t> result(kMaxBatch);
    for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
        result[batch] = 220000 + batch * 101;
    }
    return result;
}

std::vector<std::int32_t> make_base_positions() {
    std::vector<std::int32_t> result(kMaxBatch);
    for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) { result[batch] = 1000 + batch * 97; }
    return result;
}

std::vector<std::int32_t> accessed_tokens(const std::vector<std::int32_t>& candidate_ids,
                                          const std::vector<std::int32_t>& anchors) {
    std::set<std::int32_t> tokens(anchors.begin(), anchors.end());
    tokens.insert(candidate_ids.begin(), candidate_ids.end());
    return {tokens.begin(), tokens.end()};
}

void populate_codebook(DeviceBuffer& device, std::span<const std::int32_t> tokens,
                       bool predecessor) {
    std::vector<std::uint16_t> row(kRank);
    for (const std::int32_t token : tokens) {
        for (std::int32_t rank = 0; rank < kRank; ++rank) {
            const float value =
                predecessor ? predecessor_value(token, rank) : successor_value(token, rank);
            row[rank] = f32_to_bf16(value);
        }
        device.copy_from_host(row.data(), row.size() * sizeof(std::uint16_t),
                              static_cast<std::size_t>(token) * kRank * sizeof(std::uint16_t));
    }
}

// ggml Q4_0 planes of [248320, 256]: per 32-value block 16 qs bytes (value j the low nibble of
// qs[j], value j + 16 the high one), then per block its binary16 d (here 1/16).
constexpr std::size_t kQ4Blocks     = kRank / 32;
constexpr std::size_t kQ4CodeBytes  = static_cast<std::size_t>(kCodebookRows) * kQ4Blocks * 16;
constexpr std::size_t kQ4ScaleBytes = static_cast<std::size_t>(kCodebookRows) * kQ4Blocks * 2;

void populate_q4_codebook(DeviceBuffer& device, std::span<const std::int32_t> tokens,
                          bool predecessor) {
    std::vector<std::uint8_t> codes(kQ4Blocks * 16);
    const std::vector<std::uint16_t> scales(kQ4Blocks, 0x2C00); // binary16 1/16
    for (const std::int32_t token : tokens) {
        std::fill(codes.begin(), codes.end(), 0);
        for (std::int32_t rank = 0; rank < kRank; ++rank) {
            const float value =
                predecessor ? predecessor_value(token, rank) : successor_value(token, rank);
            const int q = static_cast<int>(std::lround(value * 16.0F)) + 8;
            if (q < 0 || q > 15) throw std::runtime_error("Q4_0 codebook fixture out of range");
            const std::size_t block = static_cast<std::size_t>(rank) / 32, v = rank % 32;
            codes[block * 16 + (v & 15)] |= static_cast<std::uint8_t>(v < 16 ? q : q << 4);
        }
        device.copy_from_host(codes.data(), codes.size(),
                              static_cast<std::size_t>(token) * kQ4Blocks * 16);
        device.copy_from_host(scales.data(), scales.size() * sizeof(std::uint16_t),
                              kQ4CodeBytes + static_cast<std::size_t>(token) * kQ4Blocks * 2);
    }
}

constexpr std::size_t kQ8CodeBytes = static_cast<std::size_t>(kCodebookRows) * kRank;

void populate_q8_codebook(DeviceBuffer& device, std::span<const std::int32_t> tokens,
                          bool predecessor) {
    std::array<std::int8_t, kRank> codes{};
    std::array<std::uint16_t, kRank / 32> scales{};
    scales.fill(0x1C00); // binary16 1/256
    for (const int token : tokens) {
        for (int r = 0; r < kRank; ++r) {
            const float value =
                predecessor ? predecessor_value(token, r) : successor_value(token, r);
            codes[r] = static_cast<std::int8_t>(std::lround(value * 256.0F));
        }
        device.copy_from_host(codes.data(), sizeof(codes),
                              static_cast<std::size_t>(token) * sizeof(codes));
        device.copy_from_host(scales.data(), sizeof(scales),
                              kQ8CodeBytes + static_cast<std::size_t>(token) * sizeof(scales));
    }
}

Weight codebook_weight(void* data, CodebookForm form) {
    Weight w;
    w.payload       = data;
    w.ndim          = 2;
    w.n = w.shape[0] = w.padded_shape[0] = kCodebookRows;
    w.k = w.shape[1] = w.padded_shape[1] = kRank;
    w.qdata                              = data;
    if (form == CodebookForm::Q4_0Weight) {
        w.qtype         = QType::GGML_Q4_0;
        w.layout        = QuantLayout::GgmlPlanes;
        w.payload_bytes = kQ4CodeBytes + kQ4ScaleBytes;
        w.scales        = static_cast<std::uint8_t*>(data) + kQ4CodeBytes;
        w.scale_dtype   = DType::FP16;
        w.group_size    = 32;
        w.group         = 32;
    } else if (form == CodebookForm::Q8Weight) {
        w.qtype         = QType::Q8_G32_FP16;
        w.layout        = QuantLayout::RowSplit;
        w.payload_bytes = kQ8CodeBytes + kQ8CodeBytes / 32 * 2;
        w.scales        = static_cast<std::uint8_t*>(data) + kQ8CodeBytes;
        w.scale_dtype   = DType::FP16;
        w.group_size = w.group = 32;
    } else {
        w.qtype         = QType::BF16;
        w.layout        = QuantLayout::Contiguous;
        w.payload_bytes = static_cast<std::uint64_t>(kCodebookRows) * kRank * 2;
    }
    return w;
}

std::vector<double> build_lattice(const std::vector<std::int32_t>& candidate_ids,
                                  const std::vector<float>& unary_scores,
                                  const std::vector<std::uint16_t>& projected_hidden,
                                  const std::vector<std::int32_t>& anchors) {
    std::vector<double> lattice(static_cast<std::size_t>(kMaxBatch) * kSteps * kCandidates *
                                kCandidates);
    for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
        for (std::int32_t step = 0; step < kSteps; ++step) {
            for (std::int32_t predecessor_rank = 0; predecessor_rank < kCandidates;
                 ++predecessor_rank) {
                const std::int32_t predecessor =
                    step == 0 ? anchors[batch]
                              : candidate_ids[candidate_offset(batch, step - 1, predecessor_rank)];
                for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                    const std::int32_t successor =
                        candidate_ids[candidate_offset(batch, step, candidate)];
                    double edge = unary_scores[candidate_offset(batch, step, candidate)];
                    const std::size_t hidden_base =
                        static_cast<std::size_t>(batch * kSteps + step) * kRank;
                    for (std::int32_t rank = 0; rank < kRank; ++rank) {
                        edge +=
                            static_cast<double>(predecessor_value(predecessor, rank)) *
                            static_cast<double>(bf16_to_f32(projected_hidden[hidden_base + rank])) *
                            static_cast<double>(successor_value(successor, rank));
                    }
                    if (g_softcap > 0.0F) { edge = g_softcap * std::tanh(edge / g_softcap); }
                    lattice[lattice_offset(batch, step, predecessor_rank, candidate)] = edge;
                }
            }
        }
    }
    return lattice;
}

std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

float oracle_uniform(std::uint64_t seed, std::int32_t position) {
    std::uint64_t key = seed;
    key = splitmix64(key ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(position)) *
                            0xD1B54A32D192ED03ULL));
    key = splitmix64(key ^ (static_cast<std::uint64_t>(ops::kSamplePurposeDFlash2Proposal) << 21));
    const std::uint32_t bits = static_cast<std::uint32_t>(key >> 40);
    return static_cast<float>(bits) * (1.0F / 16777216.0F);
}

// The noise the target draws with for `token` at a place (sampling.h).
double noise_of(std::uint64_t seed, std::int32_t place, std::int32_t token) {
    std::uint64_t key =
        splitmix64(seed ^ (static_cast<std::uint32_t>(place) * 0xD1B54A32D192ED03ULL));
    key = splitmix64(key ^ (static_cast<std::uint64_t>(ops::kSamplePurposeDecode) << 21) ^
                     (static_cast<std::uint32_t>(token) * 0x2545F4914F6CDD1DULL));
    return -std::log1p(-(static_cast<double>(key >> 32) + 0.5) / 4294967296.0);
}

// The Op's noise in the runs that have one.
std::optional<ops::SelectorNoise> g_noise;

// Penalties that tell tokens apart, in the runs that have them, and how often a row's output has a
// token. In the others every token has the same count, which changes no choice.
bool g_penalties            = false;
constexpr float kRepetition = 1.2F, kFrequency = 0.5F, kPresence = 0.25F;

std::int32_t count_of(std::int32_t token) { return g_penalties ? token % 3 : 7; }

void penalize(std::vector<ops::SamplingConfig>& configs, std::int32_t* counts) {
    for (ops::SamplingConfig& config : configs) {
        config.repetition_penalty = g_penalties ? kRepetition : 1.0F;
        config.presence_penalty   = g_penalties ? kPresence : 2.0F;
        config.frequency_penalty  = g_penalties ? kFrequency : 3.0F;
        config.token_counts       = counts;
    }
}

double penalized(double edge, std::int32_t token) {
    const std::int32_t count = count_of(token);
    if (count == 0) { return edge; }
    return (edge > 0 ? edge / kRepetition : edge * kRepetition) - kPresence -
           double(kFrequency) * count;
}

struct WalkResult {
    std::vector<std::int32_t> drafts;
    std::vector<double> probabilities;
    std::array<double, kMaxBatch> minimum_decision_margin;
};

WalkResult walk_oracle(const std::vector<std::int32_t>& candidate_ids,
                       const std::vector<double>& lattice,
                       const std::vector<ops::SamplingConfig>& configs,
                       const std::vector<std::int32_t>& base_positions) {
    WalkResult result;
    result.drafts.resize(static_cast<std::size_t>(kMaxBatch) * kSteps);
    result.probabilities.resize(static_cast<std::size_t>(kMaxBatch) * kSteps * kCandidates);
    result.minimum_decision_margin.fill(std::numeric_limits<double>::infinity());
    for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
        std::int32_t predecessor_rank = 0;
        for (std::int32_t step = 0; step < kSteps; ++step) {
            const std::size_t edge_base = lattice_offset(batch, step, predecessor_rank, 0);
            std::int32_t selected       = 0;
            std::array<double, kCandidates> edges{};
            for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                edges[candidate] = lattice[edge_base + candidate];
                if (g_penalties) {
                    edges[candidate] = penalized(
                        edges[candidate], candidate_ids[candidate_offset(batch, step, candidate)]);
                }
                if (g_noise.has_value() && configs[batch].temperature > 0.0F) {
                    edges[candidate] -=
                        double(g_noise->weight) * configs[batch].temperature *
                        std::log(noise_of(configs[batch].seed, base_positions[batch] + step,
                                          candidate_ids[candidate_offset(batch, step, candidate)]));
                }
            }
            // The softmax of the edges at the temperature of a row that draws, any other's at 1.
            const bool draws         = configs[batch].temperature > 0.0F && !g_noise.has_value();
            const double temperature = draws ? double(configs[batch].temperature) : 1.0;
            const double maximum     = *std::max_element(edges.begin(), edges.end());
            double sum = 0.0;
            for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                const double probability = std::exp((edges[candidate] - maximum) / temperature);
                result.probabilities[candidate_offset(batch, step, candidate)] = probability;
                sum += probability;
            }
            for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                result.probabilities[candidate_offset(batch, step, candidate)] /= sum;
            }
            if (draws) {
                const double uniform =
                    oracle_uniform(configs[batch].seed, base_positions[batch] + step);
                double lower      = 0.0;
                double cumulative = 0.0;
                selected          = kCandidates - 1;
                for (std::int32_t candidate = 0; candidate < kCandidates; ++candidate) {
                    cumulative += result.probabilities[candidate_offset(batch, step, candidate)];
                    if (uniform < cumulative) {
                        selected = candidate;
                        result.minimum_decision_margin[batch] =
                            std::min(result.minimum_decision_margin[batch],
                                     std::min(uniform - lower, cumulative - uniform));
                        break;
                    }
                    lower = cumulative;
                }
            } else {
                double best   = edges[0];
                double second = -std::numeric_limits<double>::infinity();
                for (std::int32_t candidate = 1; candidate < kCandidates; ++candidate) {
                    const double edge = edges[candidate];
                    if (edge > best) {
                        second   = best;
                        best     = edge;
                        selected = candidate;
                    } else {
                        second = std::max(second, edge);
                    }
                }
                result.minimum_decision_margin[batch] =
                    std::min(result.minimum_decision_margin[batch], best - second);
            }
            result.drafts[static_cast<std::size_t>(batch) * kSteps + step] =
                candidate_ids[candidate_offset(batch, step, selected)];
            predecessor_rank = selected;
        }
    }
    return result;
}

std::vector<ops::SamplingConfig> choose_configs(const std::vector<std::int32_t>& candidate_ids,
                                                const std::vector<double>& lattice,
                                                const std::vector<std::int32_t>& base_positions) {
    std::vector<ops::SamplingConfig> configs(kMaxBatch);
    for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
        if ((batch & 1) != 0) {
            configs[batch].temperature = 0.0F;
            configs[batch].seed        = 1000 + batch;
            continue;
        }
        configs[batch].temperature = 0.75F + 0.1F * static_cast<float>(batch % 3);
        bool found                 = false;
        for (std::uint64_t seed = 1; seed < 100000; ++seed) {
            configs[batch].seed = seed;
            const WalkResult candidate =
                walk_oracle(candidate_ids, lattice, configs, base_positions);
            if (candidate.minimum_decision_margin[batch] > 5.0e-3) {
                found = true;
                break;
            }
        }
        if (!found) { throw std::runtime_error("failed to choose selector RNG fixture"); }
    }
    const WalkResult final = walk_oracle(candidate_ids, lattice, configs, base_positions);
    for (std::int32_t batch = 0; batch < kMaxBatch; ++batch) {
        const double minimum_margin = configs[batch].temperature > 0.0F ? 5.0e-3 : 5.0e-4;
        if (final.minimum_decision_margin[batch] <= minimum_margin) {
            throw std::runtime_error(
                "selector fixture has an unstable decision boundary at B=" + std::to_string(batch) +
                ": " + std::to_string(final.minimum_decision_margin[batch]));
        }
    }
    return configs;
}

int verify_draws(const std::string& label, int batch, const std::vector<int>& ids,
                 const std::vector<ops::SamplingConfig>& configs, const std::vector<int>& positions,
                 const std::vector<int>& drafts, const std::vector<float>& q) {
    int failures = 0;
    for (int b = 0; b < batch; ++b)
        for (int i = 0; i < kSteps; ++i) {
            const auto base = candidate_offset(b, i, 0);
            double mass     = 0;
            for (int c = 0; c < kCandidates; ++c) {
                const float value = q[base + c];
                if (!std::isfinite(value) || value < 0) ++failures;
                mass += value;
            }
            if (std::abs(mass - 1.0) > 2.0e-6) ++failures;
            if (configs[b].temperature <= 0 || g_noise.has_value()) { // the likeliest, not a draw
                const auto first = q.begin() + static_cast<std::ptrdiff_t>(base);
                const int at     = static_cast<int>(
                    std::find(ids.begin() + static_cast<std::ptrdiff_t>(base),
                                  ids.begin() + static_cast<std::ptrdiff_t>(base + kCandidates),
                                  drafts[b * kSteps + i]) -
                    (ids.begin() + static_cast<std::ptrdiff_t>(base)));
                if (at == kCandidates ||
                    q[base + at] < *std::max_element(first, first + kCandidates))
                    ++failures;
                continue;
            }
            const float uniform = oracle_uniform(configs[b].seed, positions[b] + i);
            float cumulative    = 0;
            int selected        = kCandidates - 1;
            for (int c = 0; c < kCandidates; ++c) {
                cumulative += q[base + c];
                if (uniform < cumulative) {
                    selected = c;
                    break;
                }
            }
            if (drafts[b * kSteps + i] != ids[base + selected]) ++failures;
        }
    if (failures) std::cerr << label << " output q does not describe the actual draw\n";
    return failures;
}

int run(bool ties = false, bool dependent = false) {

    std::vector<std::int32_t> candidate_ids = make_candidate_ids();
    std::vector<float> unary_scores;
    std::vector<std::uint16_t> projected_hidden    = make_projected_hidden();
    const std::vector<std::int32_t> anchors        = make_anchors();
    const std::vector<std::int32_t> base_positions = make_base_positions();
    std::vector<double> lattice;
    bool stable = false;
    const std::vector<ops::SamplingConfig> greedy_probe(kMaxBatch);
    for (std::uint32_t salt = 0; salt < 64; ++salt) {
        unary_scores     = make_unary_scores(salt);
        lattice          = build_lattice(candidate_ids, unary_scores, projected_hidden, anchors);
        const auto probe = walk_oracle(candidate_ids, lattice, greedy_probe, base_positions);
        stable           = true;
        for (int b = 1; b < kMaxBatch; b += 2) stable &= probe.minimum_decision_margin[b] > 5.0e-4;
        if (stable) break;
    }
    if (!stable) throw std::runtime_error("could not construct stable selector fixture");
    if (ties) {
        std::fill(unary_scores.begin(), unary_scores.end(), 0.0F);
        std::fill(projected_hidden.begin(), projected_hidden.end(), 0);
        for (std::size_t first = 0; first < candidate_ids.size(); first += kCandidates)
            std::reverse(candidate_ids.begin() + first,
                         candidate_ids.begin() + first + kCandidates);
        lattice = build_lattice(candidate_ids, unary_scores, projected_hidden, anchors);
    }
    if (dependent) {
        std::fill(unary_scores.begin(), unary_scores.end(), 0.0F);
        lattice = build_lattice(candidate_ids, unary_scores, projected_hidden, anchors);
        for (int b = 0; b < kMaxBatch; ++b) {
            for (int c = 0; c < kCandidates; ++c)
                unary_scores[candidate_offset(b, 0, c)] = c == 5 ? 1000.0F : -1000.0F;
            int left = 0, right = 1;
            double largest = 0, midpoint = 0;
            for (int c = 0; c < kCandidates; ++c)
                for (int d = 0; d < kCandidates; ++d) {
                    const double actual =
                        lattice[lattice_offset(b, 1, 5, c)] - lattice[lattice_offset(b, 1, 5, d)];
                    const double other =
                        lattice[lattice_offset(b, 1, 0, c)] - lattice[lattice_offset(b, 1, 0, d)];
                    if (actual - other > largest) {
                        largest  = actual - other;
                        left     = c;
                        right    = d;
                        midpoint = (actual + other) / 2;
                    }
                }
            if (largest < 0.05) throw std::runtime_error("weak predecessor-sensitive fixture");
            for (int c = 0; c < kCandidates; ++c)
                unary_scores[candidate_offset(b, 1, c)] = -1000.0F;
            unary_scores[candidate_offset(b, 1, left)]  = static_cast<float>(-midpoint);
            unary_scores[candidate_offset(b, 1, right)] = 0;
        }
        for (int b = 0; b < kMaxBatch; ++b)
            for (int i = 2; i < kSteps; ++i)
                for (int c = 0; c < kCandidates; ++c)
                    unary_scores[candidate_offset(b, i, c)] = c == 0 ? 1000.0F : -1000.0F;
        lattice = build_lattice(candidate_ids, unary_scores, projected_hidden, anchors);
    }
    std::vector<ops::SamplingConfig> configs;
    if (ties || dependent) {
        configs.resize(kMaxBatch);
        for (int b = 0; b < kMaxBatch; ++b) {
            configs[b].temperature = !dependent && (b % 2 == 0) ? 0.75F : 0.0F;
            configs[b].seed        = 1234 + b;
        }
    } else
        configs = choose_configs(candidate_ids, lattice, base_positions);
    std::vector<int> host_counts(kTokenDomain);
    for (int token = 0; token < kTokenDomain; ++token) { host_counts[token] = count_of(token); }
    DeviceBuffer counts = to_device(host_counts);
    for (auto& config : configs) {
        config.top_k = 1;
        config.top_p = 0.01F;
        config.min_p = 0.9F;
    }
    penalize(configs, static_cast<int*>(counts.p));
    const WalkResult expected = walk_oracle(candidate_ids, lattice, configs, base_positions);

    DeviceBuffer candidate_device = to_device(candidate_ids);
    DeviceBuffer unary_device     = to_device(unary_scores);
    DeviceBuffer hidden_device    = to_device(projected_hidden);
    DeviceBuffer anchor_device    = to_device(anchors);
    DeviceBuffer position_device  = to_device(base_positions);
    DeviceBuffer config_device    = to_device(configs);
    const auto bytes              = [](CodebookForm form) {
        if (form == CodebookForm::Q4_0Weight) return kQ4CodeBytes + kQ4ScaleBytes;
        if (form == CodebookForm::Q8Weight) return kQ8CodeBytes + kQ8CodeBytes / 32 * 2;
        return static_cast<std::size_t>(kRank) * kCodebookRows * sizeof(std::uint16_t);
    };
    DeviceBuffer predecessor_device(bytes(codebook_form(true)));
    DeviceBuffer successor_device(bytes(codebook_form(false)));
    const std::vector<std::int32_t> tokens = accessed_tokens(candidate_ids, anchors);
    const auto populate                    = [&](DeviceBuffer& device, bool pred) {
        device.fill();
        if (codebook_form(pred) == CodebookForm::Q4_0Weight)
            populate_q4_codebook(device, tokens, pred);
        else if (codebook_form(pred) == CodebookForm::Q8Weight)
            populate_q8_codebook(device, tokens, pred);
        else
            populate_codebook(device, tokens, pred);
        return codebook_weight(device.p, codebook_form(pred));
    };
    const Weight predecessor_weight = populate(predecessor_device, true);
    const Weight successor_weight   = populate(successor_device, false);
    Tensor predecessor(predecessor_device.p, DType::BF16, {kRank, kCodebookRows});
    Tensor successor(successor_device.p, DType::BF16, {kRank, kCodebookRows});
    // The Op under the selected codebook form; the Tensor arguments are the BF16 form's.
    const auto selector_path = [&](const Tensor& i, const Tensor& u, const Tensor& h,
                                   const Tensor& a, const Tensor& pred, const Tensor& succ,
                                   const Tensor& pos, const ops::SamplingConfig* c, Tensor& d,
                                   Tensor& q, WorkspaceArena& w, cudaStream_t stream) {
        if (g_form == CodebookForm::Bf16Tensor) {
            ops::candidate_selector_path(i, u, h, a, pred, succ, pos, c, d, q, w, stream, g_softcap,
                                         g_noise);
        } else {
            ops::candidate_selector_path(i, u, h, a, predecessor_weight, successor_weight, pos, c,
                                         d, q, w, stream, g_softcap, g_noise);
        }
    };

    int failures = 0;
    std::vector<float> first_row_q;
    for (int batch_size = 1; batch_size <= kMaxBatch; ++batch_size) {
        const std::size_t draft_count = static_cast<std::size_t>(batch_size) * kSteps;
        const std::size_t q_count     = draft_count * kCandidates;
        GuardedDeviceBuffer draft_device(draft_count * sizeof(std::int32_t));
        GuardedDeviceBuffer q_device(q_count * sizeof(float));
        draft_device.fill(0xff);
        q_device.fill(0xff);
        Tensor ids(candidate_device.p, DType::I32, {kCandidates, kSteps, batch_size});
        Tensor unary(unary_device.p, DType::FP32, {kCandidates, kSteps, batch_size});
        Tensor hidden(hidden_device.p, DType::BF16, {kRank, kSteps, batch_size});
        Tensor anchor(anchor_device.p, DType::I32, {batch_size});
        Tensor positions(position_device.p, DType::I32, {batch_size});
        Tensor drafts(draft_device.data(), DType::I32, {kSteps, batch_size});
        Tensor q(q_device.data(), DType::FP32, {kCandidates, kSteps, batch_size});
        const auto capacity = ops::candidate_selector_path_workspace_capacity_bytes(
            kSteps, kSteps, batch_size, batch_size);
        GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 1));
        WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
        const auto launch_with = [&](const ops::SamplingConfig* rows, cudaStream_t stream) {
            selector_path(ids, unary, hidden, anchor, predecessor, successor, positions, rows,
                          drafts, q, workspace, stream);
        };
        const auto launch = [&](cudaStream_t stream) {
            launch_with(static_cast<const ops::SamplingConfig*>(config_device.p), stream);
        };
        launch(nullptr);
        cuda_synchronize();

        const std::string label = "candidate_selector_path K=" + std::to_string(kSteps) +
                                  " B=" + std::to_string(batch_size);
        failures += verify_exact((label + " drafts").c_str(),
                                 from_device<std::int32_t>(draft_device.data(), draft_count),
                                 std::vector<std::int32_t>(expected.drafts.begin(),
                                                           expected.drafts.begin() + draft_count));
        const std::vector<float> actual_q = from_device<float>(q_device.data(), q_count);
        // A wider batch can switch the lattice to paired transitions.
        // Row zero's candidates, predecessor and RNG key do not change.
        if (kSteps >= 5) {
            if (batch_size == 1) {
                first_row_q = actual_q;
            } else {
                failures += verify_exact(
                    (label + " first-row q").c_str(),
                    std::vector<float>(actual_q.begin(), actual_q.begin() + first_row_q.size()),
                    first_row_q);
            }
        }
        std::vector<double> actual_q_double(actual_q.begin(), actual_q.end());
        failures += verify_pointwise(
            label + " proposal_q", actual_q_double,
            std::span<const double>(expected.probabilities.data(), q_count), kProbabilityCriterion);
        failures += verify_draws(label, batch_size, candidate_ids, configs, base_positions,
                                 from_device<int>(draft_device.data(), draft_count), actual_q);
        failures += draft_device.verify_guards(label + " drafts");
        failures += q_device.verify_guards(label + " proposal_q");
        failures += scratch.verify_guards(label + " workspace");
        if (workspace.used() != 0 || workspace.peak_used() != capacity) {
            std::cerr << label << " workspace scope/peak\n";
            ++failures;
        }
        if (batch_size == 1 || batch_size == 8 || (batch_size == 2 && kSteps == 4)) {
            cudaStream_t stream = nullptr;
            cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                       "selector graph stream");
            {
                DecodeGraphDefinition definition;
                DecodeGraphExecutable executable;
                definition.capture(stream, [&] { launch(stream); });
                executable.instantiate(definition);
                executable.launch(stream);
                executable.launch(stream);
                cuda_synchronize(stream);
                // Change positions and seeds after capture. In particular
                // the K=4 direct suffix prepares all counters at once.
                if (!ties && !dependent &&
                    ((batch_size == 8 &&
                      (kSteps == 1 || kSteps == 5 || kSteps == 7 || kSteps == 8 || kSteps == 15)) ||
                     (batch_size == 2 && kSteps == 4))) {
                    auto next_positions = base_positions;
                    for (auto& position : next_positions) position += 4096;
                    auto next_configs = choose_configs(candidate_ids, lattice, next_positions);
                    penalize(next_configs, static_cast<int*>(counts.p));
                    const auto next_expected =
                        walk_oracle(candidate_ids, lattice, next_configs, next_positions);
                    cuda_check(cudaMemcpyAsync(position_device.p, next_positions.data(),
                                               next_positions.size() * sizeof(int),
                                               cudaMemcpyHostToDevice, stream),
                               "update graph positions");
                    cuda_check(cudaMemcpyAsync(config_device.p, next_configs.data(),
                                               next_configs.size() * sizeof(ops::SamplingConfig),
                                               cudaMemcpyHostToDevice, stream),
                               "update graph configs");
                    executable.launch(stream);
                    cuda_synchronize(stream);
                    const auto next_drafts = from_device<int>(draft_device.data(), draft_count);
                    const auto next_q      = from_device<float>(q_device.data(), q_count);
                    failures +=
                        verify_exact("selector graph updated RNG", next_drafts,
                                     std::vector<int>(next_expected.drafts.begin(),
                                                      next_expected.drafts.begin() + draft_count));
                    failures += verify_pointwise(
                        "selector graph updated conditional q",
                        std::vector<double>(next_q.begin(), next_q.end()),
                        std::span<const double>(next_expected.probabilities.data(), q_count),
                        kProbabilityCriterion);
                    failures += verify_draws("selector graph updated q", batch_size, candidate_ids,
                                             next_configs, next_positions, next_drafts, next_q);
                    cuda_check(cudaMemcpyAsync(position_device.p, base_positions.data(),
                                               base_positions.size() * sizeof(int),
                                               cudaMemcpyHostToDevice, stream),
                               "restore graph positions");
                    cuda_check(cudaMemcpyAsync(config_device.p, configs.data(),
                                               configs.size() * sizeof(ops::SamplingConfig),
                                               cudaMemcpyHostToDevice, stream),
                               "restore graph configs");
                    executable.launch(stream);
                    cuda_synchronize(stream);
                }
            }
            cuda_check(cudaStreamDestroy(stream), "destroy selector stream");
            failures += verify_exact(
                (label + " graph drafts").c_str(),
                from_device<int>(draft_device.data(), draft_count),
                std::vector<int>(expected.drafts.begin(), expected.drafts.begin() + draft_count));
            failures += verify_exact((label + " graph q").c_str(),
                                     from_device<float>(q_device.data(), q_count), actual_q);
            failures += scratch.verify_guards(label + " graph workspace");
        }
        // Without configs every row drafts its likeliest tokens, as greedy configs say.
        const std::vector<ops::SamplingConfig> greedy(batch_size);
        DeviceBuffer greedy_device = to_device(greedy);
        std::array<std::vector<int>, 2> greedy_drafts;
        std::array<std::vector<float>, 2> greedy_q;
        for (const int given : {0, 1}) {
            draft_device.fill(0xff);
            q_device.fill(0xff);
            launch_with(given != 0 ? static_cast<const ops::SamplingConfig*>(greedy_device.p)
                                   : nullptr,
                        nullptr);
            cuda_synchronize();
            greedy_drafts[given] = from_device<int>(draft_device.data(), draft_count);
            greedy_q[given]      = from_device<float>(q_device.data(), q_count);
        }
        failures += verify_exact((label + " drafts without configs").c_str(), greedy_drafts[0],
                                 greedy_drafts[1]);
        failures += verify_exact((label + " q without configs").c_str(), greedy_q[0], greedy_q[1]);
        failures += verify_draws(label + " q without configs", batch_size, candidate_ids, greedy,
                                 base_positions, greedy_drafts[0], greedy_q[0]);
    }
    if (!ties && !dependent &&
        (kSteps == 1 || kSteps == 5 || kSteps == 7 || kSteps == 8 || kSteps == 15)) {
        constexpr std::array<int, 3> order{7, 0, 4};
        const auto pack = [&]<class T>(const std::vector<T>& values, int stride) {
            std::vector<T> out;
            for (int b : order)
                out.insert(out.end(), values.begin() + b * stride,
                           values.begin() + (b + 1) * stride);
            return out;
        };
        const auto pi = pack(candidate_ids, kSteps * kCandidates);
        const auto pu = pack(unary_scores, kSteps * kCandidates);
        const auto ph = pack(projected_hidden, kSteps * kRank);
        const auto pa = pack(anchors, 1), pp = pack(base_positions, 1);
        const auto pc = pack(configs, 1);
        const auto ed = pack(expected.drafts, kSteps);
        const auto eq = pack(expected.probabilities, kSteps * kCandidates);
        auto di = to_device(pi), du = to_device(pu), dh = to_device(ph), da = to_device(pa),
             dp = to_device(pp), dc = to_device(pc);
        GuardedDeviceBuffer dd(3 * kSteps * 4), dq(3 * kSteps * kCandidates * 4);
        const auto capacity =
            ops::candidate_selector_path_workspace_capacity_bytes(kSteps, kSteps, 3, 3);
        GuardedDeviceBuffer sw(std::max<std::size_t>(capacity, 1));
        WorkspaceArena workspace(DeviceSpan{sw.data(), sw.bytes()});
        Tensor ti(di.p, DType::I32, {kCandidates, kSteps, 3}),
            tu(du.p, DType::FP32, {kCandidates, kSteps, 3});
        Tensor th(dh.p, DType::BF16, {kRank, kSteps, 3}), ta(da.p, DType::I32, {3}),
            tp(dp.p, DType::I32, {3});
        Tensor td(dd.data(), DType::I32, {kSteps, 3}),
            tq(dq.data(), DType::FP32, {kCandidates, kSteps, 3});
        selector_path(ti, tu, th, ta, predecessor, successor, tp,
                                     static_cast<const ops::SamplingConfig*>(dc.p), td, tq,
                                     workspace, nullptr);
        cuda_synchronize();
        const auto actual_d = from_device<int>(dd.data(), 3 * kSteps);
        const auto actual_q = from_device<float>(dq.data(), 3 * kSteps * kCandidates);
        failures += verify_exact("selector compact row RNG", actual_d, ed);
        failures += verify_pointwise("selector compact conditional q",
                                     std::vector<double>(actual_q.begin(), actual_q.end()), eq,
                                     kProbabilityCriterion);
        failures += verify_draws("selector compact", 3, pi, pc, pp, actual_d, actual_q);
        failures += dd.verify_guards("compact drafts") + dq.verify_guards("compact q") +
                    sw.verify_guards("compact workspace");
    }
    failures +=
        verify_exact("selector preserves candidate ids",
                     from_device<int>(candidate_device.p, candidate_ids.size()), candidate_ids);
    failures += verify_exact("selector preserves unary",
                             from_device<float>(unary_device.p, unary_scores.size()), unary_scores);
    failures += verify_exact("selector preserves hidden",
                             from_device<std::uint16_t>(hidden_device.p, projected_hidden.size()),
                             projected_hidden);
    failures += verify_exact("selector ignores token counts",
                             from_device<int>(counts.p, host_counts.size()), host_counts);
    return failures;
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        int failures = 0;
        for (kSteps = 1; kSteps <= 15; ++kSteps) failures += run();
        // The codebook Weight overload: BF16 (the BF16 kernels) and GGUF Q4_0 (generic decode).
        for (const auto form : {CodebookForm::Bf16Weight, CodebookForm::Q4_0Weight}) {
            g_form = form;
            for (kSteps = 1; kSteps <= 15; kSteps += 7) failures += run();
            // Odd and even lattice sizes, with a different
            // predecessor at each step and exactly the advertised workspace.
            for (int steps : {5, 6, 9, 12, 14, 15}) {
                kSteps = steps;
                failures += run(false, true);
            }
        }
        // A matched pair and a mixed pair exercise static and dynamic
        // decoding on both sides of the direct/lattice boundary.
        for (const auto form :
             {CodebookForm::Q8Weight, CodebookForm::Q4_0Weight, CodebookForm::Q4ToQ8}) {
            g_form = form;
            for (int steps : {1, 2, 3, 4, 5}) {
                kSteps = steps;
                failures += run(false, steps > 1); // one draft has no predecessor among them
            }
        }
        g_form = CodebookForm::Bf16Tensor;
        {
            kSteps = 1;
            failures += run(true);
            kSteps = 15;
            failures += run(true);
            kSteps = 2;
            failures += run(false, true);
            kSteps = 15;
            failures += run(false, true);
        }
        // A soft cap over the corrected scores, in every kernel: the prepared walks, the direct
        // one, both lattices, and a generic codebook's.
        g_softcap = 4.0F;
        for (const auto form : {CodebookForm::Bf16Tensor, CodebookForm::Q4_0Weight}) {
            g_form = form;
            for (int steps : {1, 3, 4, 7, 15}) {
                kSteps = steps;
                failures += run();
            }
        }
        // And weighed with the noise of the target's draw.
        g_noise = ops::SelectorNoise{0.5F};
        for (const float cap : {4.0F, 0.0F}) {
            g_softcap = cap;
            for (const auto form : {CodebookForm::Q4_0Weight, CodebookForm::Bf16Tensor}) {
                g_form = form;
                for (const int steps : {1, 2, 3, 4, 5, 7, 15}) {
                    for (const bool penalties : {false, true}) {
                        kSteps      = steps;
                        g_penalties = penalties;
                        failures += run();
                    }
                }
            }
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " candidate_selector_path\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "candidate_selector_path test: " << error.what() << '\n';
        return 1;
    }
}
