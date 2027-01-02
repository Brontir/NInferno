#include "ninferno/ops/speculative_round.h"
#include "ops/op_tester.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_class.h"
#include <string_view>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

template <typename T>
void initialize(GuardedDeviceBuffer& buffer, const std::vector<T>& values) {
    buffer.copy_from_host(values.data(), values.size() * sizeof(T));
}

template <typename T>
std::vector<T> read(const GuardedDeviceBuffer& buffer, std::size_t count) {
    return from_device<T>(buffer.data(), count);
}

DeviceBuffer device_config(const ops::SamplingConfig& config) {
    return to_device(std::vector<ops::SamplingConfig>{config});
}

// Rows that wait for the host take its tokens once it has released the call, others keep theirs.
int dictated_drafts_case(int k, int batch) {
    std::vector<std::int32_t> drafts(k * batch), dictates(batch);
    for (std::size_t i = 0; i < drafts.size(); ++i) { drafts[i] = 1000 + static_cast<int>(i); }
    for (int b = 0; b < batch; ++b) { dictates[b] = (b + 1) % 2; }
    void* pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&pinned, (drafts.size() + 1) * sizeof(std::int32_t)));
    auto* const host    = static_cast<std::int32_t*>(pinned);
    auto* const release = reinterpret_cast<std::uint32_t*>(host + drafts.size());
    *release            = 6;
    std::vector<ops::SamplingConfig> configs(batch);
    DeviceBuffer d_mask  = to_device(std::vector<std::uint32_t>(8, ~0U));
    DeviceBuffer d_fault = to_device(std::vector<std::uint32_t>(1, 0U));
    for (auto& config : configs) {
        config.token_mask       = static_cast<const std::uint32_t*>(d_mask.p);
        config.token_mask_fault = static_cast<std::uint32_t*>(d_fault.p);
    }
    DeviceBuffer d_drafts = to_device(drafts), d_dictates = to_device(dictates);
    DeviceBuffer d_epoch = to_device(std::vector<std::int32_t>{7}), d_configs = to_device(configs);
    Tensor d(d_drafts.p, DType::I32, {k, batch}), w(d_dictates.p, DType::I32, {batch});
    Tensor e(d_epoch.p, DType::I32, {1});
    DeviceContext context;
    cuda_synchronize();
    ops::speculative_take_dictated_drafts(d, w, e, host, release,
                                          static_cast<const ops::SamplingConfig*>(d_configs.p),
                                          context.stream);
    // The call waits: the tokens are written after its launch.
    for (std::size_t i = 0; i < drafts.size(); ++i) { host[i] = 5000 + static_cast<int>(i); }
    std::atomic_ref<std::uint32_t>(*release).store(7, std::memory_order_release);
    context.synchronize();
    std::vector<std::int32_t> expected = drafts;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (dictates[i / static_cast<std::size_t>(k)] != 0) { expected[i] = host[i]; }
    }
    int failures = verify_exact("dictated drafts",
                                from_device<std::int32_t>(d_drafts, drafts.size()), expected);
    failures += verify_exact("dictated drafts: no fault", from_device<std::uint32_t>(d_fault, 1),
                             std::vector<std::uint32_t>{0U});
    CUDA_CHECK(cudaFreeHost(pinned));
    return failures;
}

int prepare_verify_case(int k, int batch) {
    const int width = k + 1;
    std::vector<std::int32_t> anchors(batch), lengths(batch), extents(batch), drafts(k * batch);
    for (int b = 0; b < batch; ++b) {
        anchors[b] = 70000 + 11 * b;
        lengths[b] = 131072 + 1009 * b;
        for (int j = 0; j < k; ++j) drafts[b * k + j] = 37 + 257 * b + 7919 * j;
    }
    DeviceBuffer d_anchors = to_device(anchors), d_lengths = to_device(lengths), d_drafts = to_device(drafts);
    DeviceBuffer d_extents = to_device(extents);
    GuardedDeviceBuffer d_full(width * batch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_ids(d_full.bytes()), d_positions(d_full.bytes());
    Tensor a(d_anchors.p, DType::I32, {batch}), l(d_lengths.p, DType::I32, {batch});
    Tensor d(d_drafts.p, DType::I32, {k, batch}), e(d_extents.p, DType::I32, {batch});
    Tensor full(d_full.data(), DType::I32, {width, batch}), ids(d_ids.data(), DType::I32, {width, batch});
    Tensor positions(d_positions.data(), DType::I32, {width, batch});
    DeviceContext context;
    cuda_synchronize();
    const auto launch = [&] {
        ops::speculative_prepare_verify_inputs(a, d, l, e, full, positions, context.stream);
        ops::speculative_prepare_verify_ids(a, d, e, ids, context.stream);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    if (k == 15 && batch == 8) { definition.capture(context.stream, launch); graph.instantiate(definition); }
    int failures = 0;
    for (int phase = -1; phase <= k + 1; ++phase) {
        for (int b = 0; b < batch; ++b) {
            extents[b] = phase < 0 || phase > k ? phase : (phase + 3 * b) % width;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_extents.p, extents.data(), d_extents.bytes, cudaMemcpyHostToDevice, context.stream));
        if (graph.ready()) graph.launch(context.stream); else launch();
        context.synchronize();
        std::vector<std::int32_t> expected_ids(width * batch), expected_positions(width * batch);
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < width; ++j) {
                expected_ids[b * width + j] = j > 0 && j <= extents[b] ? drafts[b * k + j - 1] : anchors[b];
                expected_positions[b * width + j] = lengths[b] + std::clamp(extents[b], 0, j);
            }
        failures += verify_exact("verify ids", read<std::int32_t>(d_ids, expected_ids.size()), expected_ids);
        failures += verify_exact("verify full ids", read<std::int32_t>(d_full, expected_ids.size()), expected_ids);
        failures += verify_exact("verify positions", read<std::int32_t>(d_positions, expected_positions.size()), expected_positions);
        failures += verify_exact("extents unchanged", from_device<std::int32_t>(d_extents, batch), extents);
    }
    failures += verify_exact("anchors unchanged", from_device<std::int32_t>(d_anchors, batch), anchors);
    failures += verify_exact("lengths unchanged", from_device<std::int32_t>(d_lengths, batch), lengths);
    failures += verify_exact("drafts unchanged", from_device<std::int32_t>(d_drafts, drafts.size()), drafts);
    failures += d_full.verify_guards("verify full ids");
    failures += d_ids.verify_guards("verify ids");
    failures += d_positions.verify_guards("verify positions");
    return failures;
}

struct AcceptExpected {
    std::vector<std::int32_t> sampled;
    std::int32_t num_sampled;
    std::int32_t accepted;
    std::int32_t length;
    std::int32_t token;
};

// Qwen 3.5 / Qwen4's padded head; Muse Glimmer 1.5's (202048 rows, all valid) runs the same
// suite (#1617).
constexpr int kQwenSparseRows     = 248320;
constexpr int kQwenSparseDomain   = 248077;
constexpr int kSparseCandidates   = 16;
constexpr int kTargetCandidateCap = kMaximumTopK;

struct SparseAcceptSuite {
    const int kSparseDrafts;
    const int kSparseColumns;
    const int kSparseBatch;
    const int kSparsePhysicalRows;
    const int kSparseTokenDomain;
    std::size_t observed_workspace = 0;

    SparseAcceptSuite(int drafts, int batch, int physical_rows = kQwenSparseRows,
                      int token_domain = kQwenSparseDomain)
        : kSparseDrafts(drafts), kSparseColumns(drafts + 1), kSparseBatch(batch),
          kSparsePhysicalRows(physical_rows), kSparseTokenDomain(token_domain) {}

    std::size_t sparse_logit_index(int row, int column, int token) {
        return (static_cast<std::size_t>(row) * kSparseColumns + column) * kSparsePhysicalRows +
               token;
    }

    std::size_t sparse_candidate_index(int row, int draft, int candidate) {
        return (static_cast<std::size_t>(row) * kSparseDrafts + draft) * kSparseCandidates +
               candidate;
    }

    std::uint64_t oracle_splitmix64(std::uint64_t value) {
        value += 0x9E3779B97F4A7C15ull;
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
        return value ^ (value >> 31);
    }

    float oracle_uniform(std::uint64_t seed, int position, int purpose) {
        std::uint64_t key = seed;
        key               = oracle_splitmix64(key ^
                                              (static_cast<std::uint64_t>(static_cast<std::uint32_t>(position)) *
                                 0xD1B54A32D192ED03ull));
        key               = oracle_splitmix64(
            key ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(purpose)) << 21));
        const std::uint32_t bits = static_cast<std::uint32_t>(key >> 40);
        return static_cast<float>(bits) * (1.0f / 16777216.0f);
    }

    std::uint64_t find_seed_for_uniform(int position, int purpose, float lower, float upper) {
        for (std::uint64_t seed = 1; seed < 1000000; ++seed) {
            const float value = oracle_uniform(seed, position, purpose);
            if (value > lower && value < upper) { return seed; }
        }
        throw std::runtime_error("failed to find deterministic sparse-accept seed");
    }

    struct TargetDistribution {
        std::vector<std::int32_t> ids;
        std::vector<double> probabilities;
    };

    TargetDistribution sparse_target_distribution(const std::vector<std::uint16_t>& logits, int row,
                                                  int column, const ops::SamplingConfig& config,
                                                  const std::vector<std::int32_t>& token_counts,
                                                  const std::vector<std::int32_t>& drafts) {
        const auto adjusted = [&](int token) {
            double value = bf16_to_f32(logits[sparse_logit_index(row, column, token)]);
            int count    = token_counts[static_cast<std::size_t>(row) * kSparseTokenDomain + token];
            for (int previous = 0; previous < column; ++previous) {
                if (drafts[static_cast<std::size_t>(row) * kSparseDrafts + previous] == token) {
                    ++count;
                }
            }
            if (count > 0) value -= config.presence_penalty;
            value -= config.frequency_penalty * static_cast<double>(count);
            return value;
        };
        const auto better = [](const auto& lhs, const auto& rhs) {
            return lhs.first > rhs.first || (lhs.first == rhs.first && lhs.second < rhs.second);
        };

        if (!(config.temperature > 0.0f)) {
            std::pair<double, std::int32_t> best{-std::numeric_limits<double>::infinity(), 0};
            for (int token = 0; token < kSparseTokenDomain; ++token) {
                const std::pair<double, std::int32_t> candidate{adjusted(token), token};
                if (better(candidate, best)) best = candidate;
            }
            return {{best.second}, {1.0}};
        }

        int cap = kTargetCandidateCap;
        if (config.top_k > 0 && config.top_k < cap) cap = config.top_k;
        cap = std::min(cap, kSparseTokenDomain);
        std::vector<std::pair<double, std::int32_t>> ranked(
            static_cast<std::size_t>(kSparseTokenDomain));
        for (int token = 0; token < kSparseTokenDomain; ++token) {
            ranked[static_cast<std::size_t>(token)] = {adjusted(token), token};
        }
        std::partial_sort(ranked.begin(), ranked.begin() + cap, ranked.end(), better);
        ranked.resize(static_cast<std::size_t>(cap));

        std::vector<double> weights(static_cast<std::size_t>(cap));
        const double inverse_temperature = 1.0 / static_cast<double>(config.temperature);
        const double maximum             = ranked.front().first * inverse_temperature;
        double total                     = 0.0;
        for (int item = 0; item < cap; ++item) {
            weights[static_cast<std::size_t>(item)] = std::exp(
                ranked[static_cast<std::size_t>(item)].first * inverse_temperature - maximum);
            total += weights[static_cast<std::size_t>(item)];
        }

        const double min_p_threshold = config.min_p > 0.0f ? config.min_p * weights.front() : -1.0;
        const bool top_p_active      = config.top_p < 1.0f;
        const double top_p_target    = config.top_p * total;
        double cumulative            = 0.0;
        int support                  = 0;
        for (int item = 0; item < cap; ++item) {
            if (min_p_threshold >= 0.0 &&
                weights[static_cast<std::size_t>(item)] < min_p_threshold) {
                break;
            }
            cumulative += weights[static_cast<std::size_t>(item)];
            support = item + 1;
            if (top_p_active && cumulative >= top_p_target) break;
        }
        support            = std::max(1, support);
        double support_sum = 0.0;
        for (int item = 0; item < support; ++item) {
            support_sum += weights[static_cast<std::size_t>(item)];
        }

        TargetDistribution distribution;
        distribution.ids.resize(static_cast<std::size_t>(support));
        distribution.probabilities.resize(static_cast<std::size_t>(support));
        for (int item = 0; item < support; ++item) {
            distribution.ids[static_cast<std::size_t>(item)] =
                ranked[static_cast<std::size_t>(item)].second;
            distribution.probabilities[static_cast<std::size_t>(item)] =
                weights[static_cast<std::size_t>(item)] / support_sum;
        }
        return distribution;
    }

    double distribution_probability(const TargetDistribution& distribution, int token) {
        for (std::size_t item = 0; item < distribution.ids.size(); ++item) {
            if (distribution.ids[item] == token) return distribution.probabilities[item];
        }
        return 0.0;
    }

    double sparse_proposal_probability(const std::vector<std::int32_t>& candidate_ids,
                                       const std::vector<float>& proposal_q, int row, int draft,
                                       int token) {
        for (int candidate = 0; candidate < kSparseCandidates; ++candidate) {
            const std::size_t index = sparse_candidate_index(row, draft, candidate);
            if (candidate_ids[index] == token) return proposal_q[index];
        }
        return 0.0;
    }

    int sample_target_distribution(const TargetDistribution& distribution, double uniform) {
        double cumulative = 0.0;
        for (std::size_t item = 0; item < distribution.ids.size(); ++item) {
            cumulative += distribution.probabilities[item];
            if (uniform < cumulative) return distribution.ids[item];
        }
        return distribution.ids.back();
    }

    int sample_sparse_residual(const TargetDistribution& target,
                               const std::vector<std::int32_t>& candidate_ids,
                               const std::vector<float>& proposal_q, int row, int draft,
                               double uniform) {
        double mass = 0.0;
        for (std::size_t item = 0; item < target.ids.size(); ++item) {
            const double q = sparse_proposal_probability(candidate_ids, proposal_q, row, draft,
                                                         target.ids[item]);
            mass += std::max(target.probabilities[item] - q, 0.0);
        }
        if (!(mass > 0.0)) return target.ids.front();
        const double goal = uniform * mass;
        double cumulative = 0.0;
        int selected      = target.ids.back();
        for (std::size_t item = 0; item < target.ids.size(); ++item) {
            const double q = sparse_proposal_probability(candidate_ids, proposal_q, row, draft,
                                                         target.ids[item]);
            const double residual = std::max(target.probabilities[item] - q, 0.0);
            if (!(residual > 0.0)) continue;
            cumulative += residual;
            selected = target.ids[item];
            if (goal < cumulative) return selected;
        }
        return selected;
    }

    struct SparseExpected {
        std::vector<std::int32_t> licensed_tokens;
        std::vector<std::int32_t> licensed_counts;
        std::vector<std::int32_t> accepted;
        std::vector<std::int32_t> lengths;
        std::vector<std::int32_t> anchors;
    };

    SparseExpected sparse_accept_oracle(const std::vector<std::uint16_t>& logits,
                                        const std::vector<std::int32_t>& drafts,
                                        const std::vector<std::int32_t>& candidate_ids,
                                        const std::vector<float>& proposal_q,
                                        const std::vector<std::int32_t>& extents,
                                        const std::vector<std::int32_t>& initial_lengths,
                                        const std::vector<ops::SamplingConfig>& configs,
                                        const std::vector<std::int32_t>& token_counts) {
        SparseExpected expected{
            .licensed_tokens = std::vector<std::int32_t>(kSparseColumns * kSparseBatch, 0),
            .licensed_counts = std::vector<std::int32_t>(kSparseBatch),
            .accepted        = std::vector<std::int32_t>(kSparseBatch),
            .lengths         = initial_lengths,
            .anchors         = std::vector<std::int32_t>(kSparseBatch),
        };
        for (int row = 0; row < kSparseBatch; ++row) {
            const int extent = std::clamp(extents[static_cast<std::size_t>(row)], 0, kSparseDrafts);
            int accepted_count = 0;
            int terminal_token = 0;
            for (int column = 0; column <= extent; ++column) {
                const TargetDistribution target = sparse_target_distribution(
                    logits, row, column, configs[static_cast<std::size_t>(row)], token_counts,
                    drafts);
                if (column == extent) {
                    const double uniform =
                        oracle_uniform(configs[static_cast<std::size_t>(row)].seed,
                                       initial_lengths[static_cast<std::size_t>(row)] + extent + 1,
                                       ops::kSamplePurposeSpeculativeBonus);
                    terminal_token = sample_target_distribution(target, uniform);
                    break;
                }

                const int draft = drafts[static_cast<std::size_t>(row) * kSparseDrafts + column];
                if (!(configs[static_cast<std::size_t>(row)].temperature > 0.0f)) {
                    if (target.ids.front() == draft) {
                        ++accepted_count;
                        continue;
                    }
                    terminal_token = target.ids.front();
                    break;
                }

                const double p = distribution_probability(target, draft);
                const double q =
                    sparse_proposal_probability(candidate_ids, proposal_q, row, column, draft);
                const double uniform =
                    oracle_uniform(configs[static_cast<std::size_t>(row)].seed,
                                   initial_lengths[static_cast<std::size_t>(row)] + column + 1,
                                   ops::kSamplePurposeSpeculativeAccept);
                if (p >= q || uniform * q < p) {
                    ++accepted_count;
                    continue;
                }
                const double correction_uniform =
                    oracle_uniform(configs[static_cast<std::size_t>(row)].seed,
                                   initial_lengths[static_cast<std::size_t>(row)] + column + 1,
                                   ops::kSamplePurposeSpeculativeCorrection);
                terminal_token = sample_sparse_residual(target, candidate_ids, proposal_q, row,
                                                        column, correction_uniform);
                break;
            }

            const std::size_t row_base   = static_cast<std::size_t>(row) * kSparseColumns;
            const std::size_t draft_base = static_cast<std::size_t>(row) * kSparseDrafts;
            for (int item = 0; item < accepted_count; ++item) {
                expected.licensed_tokens[row_base + item] = drafts[draft_base + item];
            }
            expected.licensed_tokens[row_base + accepted_count]     = terminal_token;
            expected.licensed_counts[static_cast<std::size_t>(row)] = accepted_count + 1;
            expected.accepted[static_cast<std::size_t>(row)]        = accepted_count;
            expected.lengths[static_cast<std::size_t>(row)] += accepted_count + 1;
            expected.anchors[static_cast<std::size_t>(row)] = terminal_token;
        }
        return expected;
    }

    int execute_sparse_accept_case(
        const std::string& label, const std::vector<std::int32_t>& target_tokens,
        const std::vector<std::uint16_t>& logits, const std::vector<std::int32_t>& drafts,
        const std::vector<std::int32_t>& candidate_ids, const std::vector<float>& proposal_q,
        const std::vector<std::int32_t>& extents, const std::vector<std::int32_t>& initial_lengths,
        const std::vector<std::int32_t>& initial_anchors,
        const std::vector<ops::SamplingConfig>& host_configs,
        const std::vector<std::int32_t>& token_counts,
        ops::SpeculativeAcceptExecutionEnvelope envelope) {
        const SparseExpected expected =
            sparse_accept_oracle(logits, drafts, candidate_ids, proposal_q, extents,
                                 initial_lengths, host_configs, token_counts);

        DeviceBuffer d_target_tokens                    = to_device(target_tokens);
        DeviceBuffer d_logits                           = to_device(logits);
        DeviceBuffer d_drafts                           = to_device(drafts);
        DeviceBuffer d_candidate_ids                    = to_device(candidate_ids);
        DeviceBuffer d_proposal_q                       = to_device(proposal_q);
        DeviceBuffer d_extents                          = to_device(extents);
        DeviceBuffer d_token_counts                     = to_device(token_counts);
        std::vector<ops::SamplingConfig> device_configs = host_configs;
        for (int row = 0; row < kSparseBatch; ++row) {
            device_configs[static_cast<std::size_t>(row)].token_counts =
                static_cast<std::int32_t*>(d_token_counts.p) +
                static_cast<std::size_t>(row) * kSparseTokenDomain;
        }
        DeviceBuffer d_configs = to_device(device_configs);

        GuardedDeviceBuffer d_lengths(kSparseBatch * sizeof(std::int32_t));
        GuardedDeviceBuffer d_anchors(kSparseBatch * sizeof(std::int32_t));
        GuardedDeviceBuffer d_licensed(kSparseColumns * kSparseBatch * sizeof(std::int32_t));
        GuardedDeviceBuffer d_licensed_counts(kSparseBatch * sizeof(std::int32_t));
        GuardedDeviceBuffer d_accepted(kSparseBatch * sizeof(std::int32_t));
        initialize(d_lengths, initial_lengths);
        initialize(d_anchors, initial_anchors);
        d_licensed.fill(0xcd);
        d_licensed_counts.fill(0xef);
        d_accepted.fill(0xab);

        Tensor target_tensor(d_target_tokens.p, DType::I32, {kSparseColumns, kSparseBatch});
        Tensor logits_tensor(d_logits.p, DType::BF16,
                             {kSparsePhysicalRows, kSparseColumns, kSparseBatch});
        Tensor drafts_tensor(d_drafts.p, DType::I32, {kSparseDrafts, kSparseBatch});
        Tensor candidate_tensor(d_candidate_ids.p, DType::I32,
                                {kSparseCandidates, kSparseDrafts, kSparseBatch});
        Tensor q_tensor(d_proposal_q.p, DType::FP32,
                        {kSparseCandidates, kSparseDrafts, kSparseBatch});
        Tensor extent_tensor(d_extents.p, DType::I32, {kSparseBatch});
        Tensor lengths_tensor(d_lengths.data(), DType::I32, {kSparseBatch});
        Tensor anchors_tensor(d_anchors.data(), DType::I32, {kSparseBatch});
        Tensor licensed_tensor(d_licensed.data(), DType::I32, {kSparseColumns, kSparseBatch});
        Tensor licensed_counts_tensor(d_licensed_counts.data(), DType::I32, {kSparseBatch});
        Tensor accepted_tensor(d_accepted.data(), DType::I32, {kSparseBatch});
        const std::size_t workspace_bytes =
            ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                kSparseTokenDomain, envelope, kSparseDrafts, kSparseDrafts, kSparseBatch,
                kSparseBatch);
        GuardedDeviceBuffer scratch(std::max<std::size_t>(workspace_bytes, 1));
        WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
        const auto launch = [&](cudaStream_t stream) {
            ops::speculative_accept_sparse_drafts(
                target_tensor, logits_tensor, drafts_tensor, candidate_tensor, q_tensor,
                extent_tensor, lengths_tensor, anchors_tensor, licensed_tensor,
                licensed_counts_tensor, accepted_tensor, kSparseTokenDomain,
                static_cast<const ops::SamplingConfig*>(d_configs.p), envelope, workspace, stream);
        };
        launch(nullptr);
        cuda_synchronize();

        const auto check_result = [&](const SparseExpected& wanted, const std::string& phase) {
            int checks = verify_exact((label + phase + " licensed tokens").c_str(),
                                      read<std::int32_t>(d_licensed, wanted.licensed_tokens.size()),
                                      wanted.licensed_tokens);
            checks += verify_exact((label + phase + " licensed counts").c_str(),
                                   read<std::int32_t>(d_licensed_counts, kSparseBatch),
                                   wanted.licensed_counts);
            checks += verify_exact((label + phase + " accepted drafts").c_str(),
                                   read<std::int32_t>(d_accepted, kSparseBatch), wanted.accepted);
            checks += verify_exact((label + phase + " provisional lengths").c_str(),
                                   read<std::int32_t>(d_lengths, kSparseBatch), wanted.lengths);
            checks += verify_exact((label + phase + " provisional anchors").c_str(),
                                   read<std::int32_t>(d_anchors, kSparseBatch), wanted.anchors);
            return checks;
        };
        int failures = check_result(expected, " eager");
        if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) ++failures;
        failures += scratch.verify_guards(label + " workspace");
        observed_workspace = std::max(observed_workspace, workspace.peak_used());
        if (kSparseBatch == 1 || kSparseBatch == 8) {
            cudaStream_t stream = nullptr;
            cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                       "sparse graph stream");
            {
                DecodeGraphDefinition definition;
                DecodeGraphExecutable executable;
                definition.capture(stream, [&] { launch(stream); });
                executable.instantiate(definition);
                for (int pass = 0; pass < 3; ++pass) {
                    auto next_extents = extents;
                    auto next_lengths = initial_lengths;
                    if (pass == 1)
                        for (int row = 0; row < kSparseBatch; ++row) {
                            next_extents[row] = (row + kSparseDrafts / 2) % (kSparseDrafts + 1);
                            next_lengths[row] += 4096;
                        }
                    const bool change_inputs =
                        !envelope.all_rows_greedy_without_penalties && kSparseBatch == 8 &&
                        (kSparseDrafts == 1 || kSparseDrafts == 7 || kSparseDrafts == 15);
                    std::vector<std::uint16_t> replay_logits;
                    std::vector<float> replay_q;
                    if (change_inputs) {
                        replay_logits = logits;
                        replay_q      = proposal_q;
                        if (pass == 1) {
                            for (auto& value : replay_logits)
                                value = f32_to_bf16(2.0f * bf16_to_f32(value));
                            for (int row = 0; row < kSparseBatch; ++row)
                                if (host_configs[row].temperature > 0.0f)
                                    for (int column = 0; column < kSparseDrafts; ++column) {
                                        const int base = sparse_candidate_index(row, column, 0);
                                        int rank       = 0;
                                        while (rank < 16 &&
                                               candidate_ids[base + rank] !=
                                                   drafts[row * kSparseDrafts + column])
                                            ++rank;
                                        if (rank == 16)
                                            throw std::runtime_error("invalid proposal fixture");
                                        std::fill_n(replay_q.begin() + base, 16, 0.0f);
                                        replay_q[base + rank]            = 0.75f;
                                        replay_q[base + (rank + 1) % 16] = 0.25f;
                                    }
                        }
                        d_logits.copy_from_host(replay_logits.data(),
                                                replay_logits.size() * sizeof(std::uint16_t));
                        d_proposal_q.copy_from_host(replay_q.data(),
                                                    replay_q.size() * sizeof(float));
                    }
                    const auto& current_logits = change_inputs ? replay_logits : logits;
                    const auto& current_q      = change_inputs ? replay_q : proposal_q;
                    initialize(d_lengths, next_lengths);
                    initialize(d_anchors, initial_anchors);
                    d_extents.copy_from_host(next_extents.data(),
                                             next_extents.size() * sizeof(int));
                    cuda_synchronize();
                    executable.launch(stream);
                    cuda_synchronize(stream);
                    const auto wanted = sparse_accept_oracle(current_logits, drafts, candidate_ids,
                                                             current_q, next_extents, next_lengths,
                                                             host_configs, token_counts);
                    failures += check_result(wanted, " replay " + std::to_string(pass));
                    if (change_inputs) {
                        failures += verify_exact(
                            "replay logits readonly",
                            from_device<std::uint16_t>(d_logits, current_logits.size()),
                            current_logits);
                        failures += verify_exact("replay q readonly",
                                                 from_device<float>(d_proposal_q, current_q.size()),
                                                 current_q);
                    }
                    failures += verify_exact("sparse extent readonly",
                                             from_device<int>(d_extents, next_extents.size()),
                                             next_extents);
                    failures += scratch.verify_guards(label + " replay workspace");
                    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes)
                        ++failures;
                }
            }
            cuda_check(cudaStreamDestroy(stream), "destroy sparse graph stream");
        }
        failures += verify_exact("sparse logits readonly",
                                 from_device<std::uint16_t>(d_logits, logits.size()), logits);
        failures +=
            verify_exact("sparse targets readonly",
                         from_device<int>(d_target_tokens, target_tokens.size()), target_tokens);
        failures += verify_exact("sparse drafts readonly",
                                 from_device<int>(d_drafts, drafts.size()), drafts);
        failures +=
            verify_exact("sparse candidate ids readonly",
                         from_device<int>(d_candidate_ids, candidate_ids.size()), candidate_ids);
        failures += verify_exact("sparse actual q readonly",
                                 from_device<float>(d_proposal_q, proposal_q.size()), proposal_q);
        const auto* config_bytes = reinterpret_cast<const std::uint8_t*>(device_configs.data());
        failures += verify_exact(
            "sparse configs readonly", from_device<std::uint8_t>(d_configs, d_configs.bytes),
            std::vector<std::uint8_t>(config_bytes, config_bytes + d_configs.bytes));
        failures += verify_exact((label + " token counts read-only").c_str(),
                                 from_device<std::int32_t>(d_token_counts, token_counts.size()),
                                 token_counts);
        failures += d_lengths.verify_guards((label + " lengths guards").c_str());
        failures += d_anchors.verify_guards((label + " anchors guards").c_str());
        failures += d_licensed.verify_guards((label + " licensed guards").c_str());
        failures += d_licensed_counts.verify_guards((label + " licensed-count guards").c_str());
        failures += d_accepted.verify_guards((label + " accepted guards").c_str());
        return failures;
    }

    int sparse_greedy_direct_case(int pattern = 0, bool general = false) {
        std::vector<std::int32_t> targets(kSparseColumns * kSparseBatch),
            drafts(kSparseDrafts * kSparseBatch);
        std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) *
                                              kSparseColumns * kSparseBatch,
                                          f32_to_bf16(-20.0f));
        std::vector<int> ids(kSparseCandidates * kSparseDrafts * kSparseBatch),
            extents(kSparseBatch), lengths(kSparseBatch), anchors(kSparseBatch, -1);
        std::vector<float> q(ids.size(), 0.0f);
        std::vector<ops::SamplingConfig> configs(kSparseBatch);
        std::vector<int> history(kSparseTokenDomain * kSparseBatch, 3);
        for (int row = 0; row < kSparseBatch; ++row) {
            const int kind   = (row + pattern) % 8;
            extents[row]     = kind == 0   ? kSparseDrafts
                               : kind == 1 ? 0
                               : kind == 5 ? -2
                               : kind == 6 ? kSparseDrafts + 3
                               : kind == 7 ? kSparseDrafts / 2
                                           : kSparseDrafts;
            const int extent = std::clamp(extents[row], 0, kSparseDrafts);
            const int reject = kind == 2   ? 0
                               : kind == 3 ? kSparseDrafts / 2
                               : kind == 4 ? kSparseDrafts - 1
                                           : extent;
            lengths[row]     = 4096 + row * 13;
            for (int col = 0; col < kSparseColumns; ++col) {
                const int target                             = 100000 + row * 128 + col;
                targets[row * kSparseColumns + col]          = target;
                logits[sparse_logit_index(row, col, target)] = f32_to_bf16(20.0f);
                for (int v = kSparseTokenDomain; v < kSparsePhysicalRows; ++v)
                    logits[sparse_logit_index(row, col, v)] = f32_to_bf16(100.0f);
            }
            for (int col = 0; col < kSparseDrafts; ++col) {
                const int base = sparse_candidate_index(row, col, 0);
                for (int rank = 0; rank < kSparseCandidates; ++rank)
                    ids[base + rank] = 30000 + row * 1024 + col * 16 + rank;
                ids[base]                         = targets[row * kSparseColumns + col];
                const int rank                    = col == reject && reject < extent ? 15 : 0;
                drafts[row * kSparseDrafts + col] = ids[base + rank];
                q[base + rank]                    = 1.0f;
            }
        }
        return execute_sparse_accept_case("sparse greedy K=" + std::to_string(kSparseDrafts) +
                                              " B=" + std::to_string(kSparseBatch),
                                          targets, logits, drafts, ids, q, extents, lengths,
                                          anchors, configs, history, {!general});
    }

    // The target id is at rank 19. Its proposal probability is in
    // the last lane of the 16-entry support. Two rows fail at different
    // steps, one takes a bonus immediately and one accepts all fifteen.
    int late_rank_accept_case() {
        std::vector<int> targets(4 * 16, 0), drafts(4 * 15, 19), ids(4 * 15 * 16);
        const std::vector<int> extents{0, 5, 13, 15}, fail{-1, 2, 12, -1};
        const std::vector<int> lengths(4, 7000), anchors(4, -1);
        const std::vector<int> counts(4 * kSparseTokenDomain, 0);
        const std::vector<std::uint16_t> logits(4 * 16 * kSparsePhysicalRows, f32_to_bf16(0.0F));
        std::vector<float> q(ids.size(), 0.0F);
        std::vector<ops::SamplingConfig> configs(4);
        for (int row = 0; row < 4; ++row) {
            auto& cfg       = configs[row];
            cfg.top_k       = 20;
            cfg.temperature = 1.0F;
            cfg.seed        = fail[row] < 0 ? 123
                                            : find_seed_for_uniform(lengths[row] + fail[row] + 1,
                                                                    ops::kSamplePurposeSpeculativeAccept,
                                                                    0.5F, 0.8F);
            for (int step = 0; step < 15; step++) {
                const int start = sparse_candidate_index(row, step, 0);
                for (int rank = 0; rank < 15; ++rank) ids[start + rank] = 100 + rank;
                ids[start + 15] = 19;
                q[start + 15]   = step == fail[row] ? 1.0F : 1.0F / 32;
                q[start]        = 1.0F - q[start + 15];
            }
        }
        return execute_sparse_accept_case("late target and proposal ranks", targets, logits, drafts,
                                          ids, q, extents, lengths, anchors, configs, counts,
                                          {false});
    }

    int generated_general_case() {
        std::vector<int> targets(kSparseColumns * kSparseBatch),
            drafts(kSparseDrafts * kSparseBatch);
        std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) *
                                              kSparseColumns * kSparseBatch,
                                          f32_to_bf16(-20.0f));
        std::vector<int> ids(kSparseCandidates * kSparseDrafts * kSparseBatch),
            extents(kSparseBatch), lengths(kSparseBatch), anchors(kSparseBatch, -1);
        std::vector<float> q(ids.size(), 0.0f);
        std::vector<ops::SamplingConfig> configs(kSparseBatch);
        std::vector<int> history(kSparseTokenDomain * kSparseBatch, 0);
        for (int row = 0; row < kSparseBatch; ++row) {
            const int kind        = (row + kSparseDrafts) % 4;
            auto& cfg             = configs[row];
            cfg.temperature       = (kind == 1 || kind == 2) ? 0.0f : 0.75f;
            cfg.top_k             = kind == 3 ? 13 : 20;
            cfg.top_p             = kind == 3 ? 0.78f : 1.0f;
            cfg.min_p             = kind == 3 ? 0.3f : 0.0f;
            cfg.presence_penalty  = kind == 1 || kind == 3 ? 0.5f : 0.0f;
            cfg.frequency_penalty = kind == 1 || kind == 3 ? 0.125f : 0.0f;
            cfg.seed              = 10007 + 31 * row + 17 * kSparseDrafts;
            lengths[row]          = 9000 + 37 * row;
            const int extent      = row == kSparseBatch - 1 ? kSparseDrafts
                                    : row % 4 == 0          ? 0
                                                            : std::max(1, kSparseDrafts - row % 3);
            extents[row]          = extent;
            const int style       = (2 * row + kSparseDrafts) % 5;
            const int reject      = style == 0 || style == 4 ? extent
                                    : style == 1             ? 0
                                    : style == 2             ? extent / 2
                                                             : std::max(0, extent - 1);
            for (int col = 0; col < kSparseDrafts; ++col) {
                const int base = sparse_candidate_index(row, col, 0);
                for (int rank = 0; rank < 16; ++rank) {
                    ids[base + rank] = 10000 + row * 4096 + col * 32 + rank;
                    q[base + rank]   = cfg.temperature > 0.0f ? 1.0f / 16.0f
                                       : rank == 0            ? 1.0f
                                                              : 0.0f;
                    history[row * kSparseTokenDomain + ids[base + rank]] = (col + rank) % 3;
                }
                drafts[row * kSparseDrafts + col] = ids[base];
                if (kind == 0 && col == reject && reject < extent)
                    drafts[row * kSparseDrafts + col] = ids[base + 9];
            }
            for (int col = 0; col < kSparseColumns; ++col) {
                const int base = 10000 + row * 4096 + col * 32;
                if (col < reject && col < kSparseDrafts) {
                    targets[row * kSparseColumns + col] = drafts[row * kSparseDrafts + col];
                    logits[sparse_logit_index(row, col, targets[row * kSparseColumns + col])] =
                        f32_to_bf16(16.0f);
                } else {
                    for (int rank = 0; rank < 20; ++rank)
                        logits[sparse_logit_index(row, col, base + 1 + rank)] =
                            f32_to_bf16(2.0f - rank * 0.0625f);
                    targets[row * kSparseColumns + col] = base + 1;
                }
                for (int v = kSparseTokenDomain; v < kSparsePhysicalRows; ++v)
                    logits[sparse_logit_index(row, col, v)] = f32_to_bf16(100.0f);
            }
        }
        return execute_sparse_accept_case("sparse general K=" + std::to_string(kSparseDrafts) +
                                              " B=" + std::to_string(kSparseBatch),
                                          targets, logits, drafts, ids, q, extents, lengths,
                                          anchors, configs, history, {false});
    }

    // One draft, four requests. The first two take a bonus, the
    // others reject id 100 and remove ids 0..14 from the residual.
    // The chosen uniform forces a rank beyond lane 31 in every row.
    int wide_terminal_case() {
        std::vector<int> targets(8, 0), drafts(4, 100), ids(4 * 16);
        const std::vector<int> extents{0, 0, 1, 1}, lengths(4, 7000), anchors(4, -1);
        const std::vector<float> q(ids.size(), 1.0F / 16);
        const std::vector<std::uint16_t> logits(8 * kSparsePhysicalRows, f32_to_bf16(0.0F));
        const std::vector<int> counts(4 * kSparseTokenDomain, 0);
        std::vector<ops::SamplingConfig> configs(4);
        for (int row = 0; row < 4; ++row) {
            ids[16 * row] = 100;
            for (int j = 1; j < 16; ++j) ids[16 * row + j] = j - 1;
            auto& cfg         = configs[row];
            cfg.top_k         = row % 2 ? 64 : 33;
            cfg.temperature   = 1.0F;
            const int purpose = extents[row] ? ops::kSamplePurposeSpeculativeCorrection
                                             : ops::kSamplePurposeSpeculativeBonus;
            cfg.seed          = find_seed_for_uniform(lengths[row] + 1, purpose, 0.980F, 0.982F);
        }
        return execute_sparse_accept_case("sparse terminal past lane 31", targets, logits, drafts,
                                          ids, q, extents, lengths, anchors, configs, counts,
                                          {false});
    }

    int repeated_history_case(bool stochastic) {
        std::vector<int> targets(kSparseColumns * kSparseBatch, 100),
            drafts(kSparseDrafts * kSparseBatch, 100);
        std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) *
                                              kSparseColumns * kSparseBatch,
                                          f32_to_bf16(-20.0f));
        std::vector<int> ids(kSparseCandidates * kSparseDrafts * kSparseBatch),
            extents(kSparseBatch, kSparseDrafts), lengths(kSparseBatch, 7000),
            anchors(kSparseBatch, -1);
        std::vector<float> q(ids.size(), 0.0f);
        std::vector<ops::SamplingConfig> configs(kSparseBatch);
        std::vector<int> history(kSparseTokenDomain * kSparseBatch, 0);
        for (int row = 0; row < kSparseBatch; ++row) {
            // Exercise the first and last lane of each stripe and
            // both sides of the 512-token tile boundary.
            constexpr int edges[]{0, 31, 32, 255, 256, 287, 511, 512};
            const int token = kSparseBatch == 1 ? 100 : edges[row];
            std::fill_n(targets.begin() + row * kSparseColumns, kSparseColumns, token);
            std::fill_n(drafts.begin() + row * kSparseDrafts, kSparseDrafts, token);
            auto& cfg                               = configs[row];
            cfg.temperature                         = stochastic ? 1.0f : 0.0f;
            cfg.top_k                               = 2;
            cfg.frequency_penalty                   = 1.0f;
            cfg.seed                                = 523 + row;
            history[row * kSparseTokenDomain + token] = 2;
            for (int col = 0; col < kSparseDrafts; ++col) {
                const int base = sparse_candidate_index(row, col, 0);
                for (int rank = 0; rank < 16; ++rank) ids[base + rank] = token + rank;
                q[base] = 1.0f;
            }
            for (int col = 0; col < kSparseColumns; ++col) {
                logits[sparse_logit_index(row, col, token)]     = f32_to_bf16(5.0f);
                logits[sparse_logit_index(row, col, token + 1)] = f32_to_bf16(0.5f);
            }
        }
        return execute_sparse_accept_case(
            "sparse repeated-history K=" + std::to_string(kSparseDrafts) +
                (stochastic ? " stochastic" : " greedy"),
            targets, logits, drafts, ids, q, extents, lengths, anchors, configs, history, {false});
    }

    int sparse_general_mixed_case(bool short_adjusted = false) {
        std::vector<std::int32_t> targets(kSparseColumns * kSparseBatch);
        std::vector<std::uint16_t> logits(static_cast<std::size_t>(kSparsePhysicalRows) *
                                              kSparseColumns * kSparseBatch,
                                          f32_to_bf16(-20.0f));
        std::vector<std::int32_t> drafts(kSparseDrafts * kSparseBatch);
        std::vector<std::int32_t> candidate_ids(kSparseCandidates * kSparseDrafts * kSparseBatch);
        std::vector<float> proposal_q(candidate_ids.size(), 0.0f);
        std::vector<std::int32_t> extents{2, 1, 1, kSparseDrafts, 0, 3, 2, 4};
        for (auto& extent : extents) extent = std::min(extent, kSparseDrafts);
        std::vector<std::int32_t> lengths(kSparseBatch);
        std::vector<std::int32_t> anchors(kSparseBatch, -1);
        std::vector<ops::SamplingConfig> configs(kSparseBatch);
        std::vector<std::int32_t> token_counts(
            static_cast<std::size_t>(kSparseTokenDomain) * kSparseBatch, 0);

        for (int row = 0; row < kSparseBatch; ++row) {
            lengths[static_cast<std::size_t>(row)]             = 4000 + 31 * row;
            configs[static_cast<std::size_t>(row)].temperature = 1.0f;
            configs[static_cast<std::size_t>(row)].top_k       = 1;
            configs[static_cast<std::size_t>(row)].top_p       = 1.0f;
            configs[static_cast<std::size_t>(row)].seed        = 100 + row;
            for (int draft = 0; draft < kSparseDrafts; ++draft) {
                for (int candidate = 0; candidate < kSparseCandidates; ++candidate) {
                    candidate_ids[sparse_candidate_index(row, draft, candidate)] =
                        1000 + row * 2048 + draft * kSparseCandidates + candidate;
                }
                const std::size_t base = sparse_candidate_index(row, draft, 0);
                drafts[static_cast<std::size_t>(row) * kSparseDrafts + draft] = candidate_ids[base];
                proposal_q[base]                                              = 0.5f;
                proposal_q[base + 1]                                          = 0.5f;
            }

            const int extent = extents[static_cast<std::size_t>(row)];
            for (int column = 0; column < kSparseColumns; ++column) {
                const int token =
                    column < extent ? drafts[static_cast<std::size_t>(row) * kSparseDrafts + column]
                                    : 190000 + row * 8 + column;
                targets[static_cast<std::size_t>(row) * kSparseColumns + column] = token;
                logits[sparse_logit_index(row, column, token)] = f32_to_bf16(12.0f);
                if (column > extent) {
                    // The domain's last tokens, away from the targets above.
                    const int poison = kSparseTokenDomain - 1 - row * kSparseColumns - column;
                    logits[sparse_logit_index(row, column, poison)] = f32_to_bf16(24.0f);
                    targets[static_cast<std::size_t>(row) * kSparseColumns + column] = poison;
                }
            }
        }

        // A committed-history penalty changes row 0's first target argmax.
        configs[0].temperature      = 0.0f;
        configs[0].presence_penalty = 2.0f;
        const int row0_draft        = drafts[0];
        const int row0_alternative  = candidate_ids[sparse_candidate_index(0, 0, 1)];
        logits[sparse_logit_index(0, 0, row0_draft)]       = f32_to_bf16(5.0f);
        logits[sparse_logit_index(0, 0, row0_alternative)] = f32_to_bf16(4.0f);
        targets[0]                                         = row0_draft;
        token_counts[static_cast<std::size_t>(row0_draft)] = 1;

        // p(d)=1/4, q(d)=1/2, and u is inside (p,p/q): row 1 must accept by p/q.
        configs[1].top_k         = 4;
        const int previous_draft = candidate_ids[sparse_candidate_index(1, 0, 0)];
        logits[sparse_logit_index(1, 0, previous_draft)] = f32_to_bf16(-20.0f);
        candidate_ids[sparse_candidate_index(1, 0, 0)]   = kSparseTokenDomain - 1;
        drafts[kSparseDrafts]                            = kSparseTokenDomain - 1;
        targets[kSparseColumns] = candidate_ids[sparse_candidate_index(1, 0, 1)];
        for (int candidate = 0; candidate < 4; ++candidate) {
            const int token = candidate_ids[sparse_candidate_index(1, 0, candidate)];
            logits[sparse_logit_index(1, 0, token)] = f32_to_bf16(0.0f);
        }
        configs[1].seed = find_seed_for_uniform(lengths[1] + 1,
                                                ops::kSamplePurposeSpeculativeAccept, 0.30f, 0.45f);

        // Row 2's draft has p=0. Sparse q removes the two larger target masses, so candidate 3 is
        // the only positive residual correction.
        configs[2].top_k     = 3;
        const int row2_draft = candidate_ids[sparse_candidate_index(2, 0, 0)];
        const int row2_a     = candidate_ids[sparse_candidate_index(2, 0, 1)];
        const int row2_b     = candidate_ids[sparse_candidate_index(2, 0, 2)];
        const int row2_c     = candidate_ids[sparse_candidate_index(2, 0, 3)];
        logits[sparse_logit_index(2, 0, row2_draft)] = f32_to_bf16(-20.0f);
        logits[sparse_logit_index(2, 0, row2_a)]     = f32_to_bf16(3.0f);
        logits[sparse_logit_index(2, 0, row2_b)]     = f32_to_bf16(2.0f);
        logits[sparse_logit_index(2, 0, row2_c)]     = f32_to_bf16(1.0f);
        targets[2 * kSparseColumns]                  = row2_a;
        const std::size_t row2_q                     = sparse_candidate_index(2, 0, 0);
        std::fill_n(proposal_q.begin() + static_cast<std::ptrdiff_t>(row2_q), kSparseCandidates,
                    0.0f);
        proposal_q[row2_q]     = 0.05f;
        proposal_q[row2_q + 1] = 0.70f;
        proposal_q[row2_q + 2] = 0.25f;

        if (short_adjusted) {
            // Short adjusted lists combine ties from several warps.
            // Zero-extent rows still draw one terminal token.
            for (int row : {3, 4, 6}) {
                configs[row].top_k            = row == 3 ? 2 : row == 4 ? 5 : 8;
                configs[row].presence_penalty = 0.25f;
                for (int rank = 0; rank < 10; ++rank) {
                    const int id                           = 64 * rank + 31;
                    logits[sparse_logit_index(row, 0, id)] = f32_to_bf16(13.0f);
                }
            }
        }

        // Row 5 is raw greedy inside the general mixed-batch route.
        configs[5].temperature = 0.0f;

        return execute_sparse_accept_case(
            "sparse speculative general mixed B=8", targets, logits, drafts, candidate_ids,
            proposal_q, extents, lengths, anchors, configs, token_counts,
            ops::SpeculativeAcceptExecutionEnvelope{.all_rows_greedy_without_penalties = false});
    }
};

AcceptExpected accept_state_oracle(const std::vector<std::int32_t>& drafts, std::int32_t accepted,
                                   std::int32_t terminal_token, std::int32_t initial_length) {
    const int k = static_cast<int>(drafts.size());
    AcceptExpected expected{
        .sampled     = std::vector<std::int32_t>(static_cast<std::size_t>(k + 1), 0),
        .num_sampled = accepted + 1,
        .accepted    = accepted,
        .length      = initial_length + accepted + 1,
        .token       = terminal_token,
    };
    for (int i = 0; i < accepted; ++i) {
        expected.sampled[static_cast<std::size_t>(i)] = drafts[static_cast<std::size_t>(i)];
    }
    expected.sampled[static_cast<std::size_t>(accepted)] = terminal_token;
    return expected;
}

int execute_accept_case(const std::string& label, const std::vector<std::int32_t>& target_tokens,
                        const std::vector<std::uint16_t>& logits_bits, int physical_rows,
                        const std::vector<std::int32_t>& drafts, std::int32_t initial_length,
                        int token_domain, ops::SamplingConfig config,
                        const std::vector<std::int32_t>& initial_token_counts,
                        const AcceptExpected& expected) {
    const int k              = static_cast<int>(drafts.size());
    DeviceBuffer d_targets   = to_device(target_tokens);
    DeviceBuffer d_logits    = to_device(logits_bits);
    DeviceBuffer d_drafts    = to_device(drafts);
    DeviceBuffer d_counts    = to_device(initial_token_counts);
    config.token_counts      = static_cast<std::int32_t*>(d_counts.p);
    DeviceBuffer d_config    = device_config(config);
    const auto config_before = from_device<std::uint8_t>(d_config, sizeof(ops::SamplingConfig));

    GuardedDeviceBuffer d_length(sizeof(std::int32_t));
    GuardedDeviceBuffer d_token(sizeof(std::int32_t));
    GuardedDeviceBuffer d_sampled(static_cast<std::size_t>(k + 1) * sizeof(std::int32_t));
    GuardedDeviceBuffer d_num(sizeof(std::int32_t));
    GuardedDeviceBuffer d_accepted(sizeof(std::int32_t));
    DeviceBuffer d_extent = to_device<std::int32_t>({k});
    initialize(d_length, std::vector<std::int32_t>{initial_length});
    initialize(d_token, std::vector<std::int32_t>{-1234567});
    d_sampled.fill(0x9d);
    initialize(d_num, std::vector<std::int32_t>{-11});
    initialize(d_accepted, std::vector<std::int32_t>{-13});

    Tensor targets(d_targets.p, DType::I32, {k + 1});
    Tensor logits(d_logits.p, DType::BF16, {physical_rows, k + 1});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k});
    Tensor extent(d_extent.p, DType::I32, {1});
    Tensor length(d_length.data(), DType::I32, {1});
    Tensor token(d_token.data(), DType::I32, {1});
    Tensor sampled(d_sampled.data(), DType::I32, {k + 1});
    Tensor num_sampled(d_num.data(), DType::I32, {1});
    Tensor accepted(d_accepted.data(), DType::I32, {1});
    const std::size_t workspace_bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, 1, 1);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    ops::speculative_accept_greedy_drafts(
        targets, logits, draft_tensor, extent, length, token, sampled, num_sampled, accepted,
        token_domain, static_cast<const ops::SamplingConfig*>(d_config.p), workspace, nullptr);
    cuda_synchronize();

    int failures = verify_exact((label + " sampled").c_str(), read<std::int32_t>(d_sampled, k + 1),
                                expected.sampled);
    failures += verify_exact((label + " num sampled").c_str(), read<std::int32_t>(d_num, 1),
                             {expected.num_sampled});
    failures += verify_exact((label + " accepted").c_str(), read<std::int32_t>(d_accepted, 1),
                             {expected.accepted});
    failures += verify_exact((label + " length").c_str(), read<std::int32_t>(d_length, 1),
                             {expected.length});
    failures +=
        verify_exact((label + " token").c_str(), read<std::int32_t>(d_token, 1), {expected.token});

    failures +=
        verify_exact((label + " target tokens unchanged").c_str(),
                     from_device<std::int32_t>(d_targets, target_tokens.size()), target_tokens);
    failures += verify_exact((label + " logits unchanged").c_str(),
                             from_device<std::uint16_t>(d_logits, logits_bits.size()), logits_bits);
    failures += verify_exact((label + " drafts unchanged").c_str(),
                             from_device<std::int32_t>(d_drafts, drafts.size()), drafts);
    failures += verify_exact((label + " config unchanged").c_str(),
                             from_device<std::uint8_t>(d_config, sizeof(ops::SamplingConfig)),
                             config_before);

    auto expected_counts = initial_token_counts;
    for (int i = 0; i < expected.num_sampled; ++i) {
        ++expected_counts[static_cast<std::size_t>(expected.sampled[static_cast<std::size_t>(i)])];
    }
    failures +=
        verify_exact((label + " token counts").c_str(),
                     from_device<std::int32_t>(d_counts, expected_counts.size()), expected_counts);

    failures += d_length.verify_guards((label + " length guards").c_str());
    failures += d_token.verify_guards((label + " token guards").c_str());
    failures += d_sampled.verify_guards((label + " sampled guards").c_str());
    failures += d_num.verify_guards((label + " num guards").c_str());
    failures += d_accepted.verify_guards((label + " accepted guards").c_str());
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int greedy_accept_case(int k, int accepted_count, int token_domain = 64) {
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k));
    for (int i = 0; i <= k; ++i) {
        targets[static_cast<std::size_t>(i)] = 3 + 2 * i;
        if (i < k) drafts[static_cast<std::size_t>(i)] = targets[static_cast<std::size_t>(i)];
    }
    if (accepted_count < k) {
        drafts[static_cast<std::size_t>(accepted_count)] =
            targets[static_cast<std::size_t>(accepted_count)] + 1;
    }
    const std::int32_t initial_length = 200 + k;
    const auto expected               = accept_state_oracle(
        drafts, accepted_count, targets[static_cast<std::size_t>(accepted_count)], initial_length);
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(token_domain) * (k + 1));
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<std::uint16_t>(0x3f00u + (i % 127u));
    }
    std::vector<std::int32_t> token_counts(token_domain);
    for (int i = 0; i < token_domain; ++i) token_counts[static_cast<std::size_t>(i)] = i % 5;
    return execute_accept_case("speculative greedy K=" + std::to_string(k) +
                                   " A=" + std::to_string(accepted_count),
                               targets, logits, token_domain, drafts, initial_length, token_domain,
                               ops::SamplingConfig{}, token_counts, expected);
}

int deterministic_sampling_case(int k = 5, int accepted = 2) {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    std::vector<std::int32_t> drafts{17, 7919, 65537, 131071, 200003};
    for (int i = static_cast<int>(drafts.size()); i < k; ++i) { drafts.push_back(1000 + 37 * i); }
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    for (int i = 0; i <= k; ++i) targets[static_cast<std::size_t>(i)] = 101 + i;
    constexpr std::int32_t correction = 150001;

    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * (k + 1), -20.0f);
    for (int col = 0; col <= k; ++col) {
        const std::size_t base = static_cast<std::size_t>(col) * physical_rows;
        const int winner =
            col < accepted ? drafts[static_cast<std::size_t>(col)] : correction + col - accepted;
        logits[base + static_cast<std::size_t>(winner)] = 20.0f;
        logits[base + token_domain]                     = 100.0f;
        logits[base + physical_rows - 1]                = 200.0f;
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) logits_bits[i] = f32_to_bf16(logits[i]);

    const std::int32_t initial_length = 4093;
    const auto expected = accept_state_oracle(drafts, accepted, correction, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    token_counts[static_cast<std::size_t>(drafts[0])]  = 3;
    token_counts[static_cast<std::size_t>(drafts[1])]  = 5;
    token_counts[static_cast<std::size_t>(correction)] = 7;

    ops::SamplingConfig config{};
    config.temperature = 1.0f;
    config.top_k       = 1;
    config.top_p       = 0.9f;
    config.min_p       = 0.5f;
    config.seed        = 0x123456789abcdef0ull;
    return execute_accept_case("speculative sampling deterministic support K=" + std::to_string(k),
                               targets, logits_bits, physical_rows, drafts, initial_length,
                               token_domain, config, token_counts, expected);
}

// top_k past the single-block cap of 20 (0 = the full 64) on a 248K vocabulary: the multi-block
// route keeps 64 candidates per partial, group and final merge. One logit dominates, so the
// sample is the oracle's.
int deterministic_wide_topk_case(int top_k, bool adjusted = false, bool tail = false) {
    const int physical_rows     = tail ? 524288 : 248320;
    const int token_domain      = tail ? 524285 : 248077;
    constexpr int k             = 5;
    constexpr int accepted      = 2;
    const std::vector<std::int32_t> drafts{17, 7919, 65537, 131071, 200003};
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    for (int i = 0; i <= k; ++i) targets[static_cast<std::size_t>(i)] = 101 + i;
    const std::int32_t correction = tail ? 524270 : 150001;

    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * (k + 1), -20.0f);
    for (int col = 0; col <= k; ++col) {
        const std::size_t base = static_cast<std::size_t>(col) * physical_rows;
        const int winner =
            col < accepted ? drafts[static_cast<std::size_t>(col)] : correction + col - accepted;
        logits[base + static_cast<std::size_t>(winner)] = 20.0f;
        logits[base + token_domain]                     = 100.0f;
        logits[base + physical_rows - 1]                = 200.0f;
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) logits_bits[i] = f32_to_bf16(logits[i]);

    const std::int32_t initial_length = 4093;
    const auto expected = accept_state_oracle(drafts, accepted, correction, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    token_counts[static_cast<std::size_t>(drafts[0])]  = 3;
    token_counts[static_cast<std::size_t>(drafts[1])]  = 5;
    token_counts[static_cast<std::size_t>(correction)] = 7;

    ops::SamplingConfig config{};
    config.temperature = 1.0f;
    config.top_k       = top_k;
    config.top_p       = 1.0f;
    config.min_p       = 0.0f;
    config.seed        = 0x123456789abcdef0ull;
    if (adjusted) {
        config.presence_penalty  = 0.125f;
        config.frequency_penalty = 0.0625f;
    }
    return execute_accept_case("speculative sampling wide top_k", targets, logits_bits,
                               physical_rows, drafts, initial_length, token_domain, config,
                               token_counts, expected);
}

int verification_winners_case() {
    constexpr int stride = 131072, width = 8, total = width * 2;
    std::vector<std::uint16_t> logits(stride * total, f32_to_bf16(-10.0F));
    std::vector<std::int32_t> expect(total, -11);
    for (int col = 0; col < total; col++) {
        logits[stride * col + 83 + col]   = f32_to_bf16(2.0F);
        logits[stride * col + stride - 2] = f32_to_bf16(2.0F);
        logits[stride * col + stride - 1] = f32_to_bf16(9.0F);
    }
    std::vector<ops::SamplingConfig> cfg(2);
    cfg[0].temperature = 0.8F;
    auto c = to_device(cfg), x = to_device(logits), z = to_device(expect);
    Tensor input(x.p, DType::BF16, {stride, total}), out(z.p, DType::I32, {total});
    ops::speculative_argmax(input, out, stride - 1, width,
                            static_cast<const ops::SamplingConfig*>(c.p), nullptr);
    cuda_synchronize();
    for (int col = width; col < total; ++col) expect[col] = 83 + col;
    int failures = verify_exact("sampled scratch and greedy winners",
                                from_device<std::int32_t>(z, total), expect);
    DeviceContext device;
    auto adjusted                  = cfg;
    adjusted[0].temperature        = -0.0F;
    adjusted[1].repetition_penalty = 1.1F;
    std::vector<std::int32_t> live = {ops::raw_winner_columns(adjusted[0], 3),
                                      ops::raw_winner_columns(adjusted[1], width)};
    if (live[0] != 3 || live[1] != 0 || ops::raw_winner_columns(cfg[0], width) != 0) ++failures;
    auto limits = to_device(live), actual = to_device(adjusted);
    ops::speculative_argmax(input, out, stride - 1, width,
                            static_cast<const ops::SamplingConfig*>(actual.p), device.stream,
                            static_cast<const std::int32_t*>(limits.p));
    device.synchronize();
    for (int col = 0; col < 3; ++col) expect[col] = 83 + col;
    failures +=
        verify_exact("live prefix before acceptance", from_device<std::int32_t>(z, total), expect);
    ops::speculative_argmax(input, out, stride - 1, width, nullptr, nullptr);
    cuda_synchronize();
    for (int col = 0; col < width; ++col) expect[col] = 83 + col;
    return failures +
           verify_exact("null greedy verification", from_device<std::int32_t>(z, total), expect);
}

int greedy_penalty_case(int token_domain) {
    constexpr int k = 2;
    const std::vector<std::int32_t> drafts{1, 1};
    const std::vector<std::int32_t> raw_targets{1, 1, 3};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0F);
    logits[1]                    = 5.0F;
    logits[token_domain + 1]     = 5.0F;
    logits[token_domain + 4]     = 4.5F;
    logits[2 * token_domain + 3] = 5.0F;
    std::vector<std::uint16_t> bits(logits.size());
    for (std::size_t index = 0; index < logits.size(); ++index) {
        bits[index] = f32_to_bf16(logits[index]);
    }

    ops::SamplingConfig config{};
    config.temperature      = 0.0F;
    config.presence_penalty = 1.0F;
    const std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    const auto expected = accept_state_oracle(drafts, 1, 4, 100);
    return execute_accept_case(
        "speculative greedy penalty token-domain=" + std::to_string(token_domain), raw_targets,
        bits, token_domain, drafts, 100, token_domain, config, counts, expected);
}

// A verify column of NaN logits (a numerically failed forward) still selects an id of the domain:
// NaN ranks as -inf, so the correction is id 0 and the count it increments stays in its buffer.
int greedy_nan_column_case(int token_domain, bool sampled = false) {
    constexpr int k = 2;
    const std::vector<std::int32_t> drafts{1, 1};
    const std::vector<std::int32_t> raw_targets{1, 1, 3};
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(token_domain) * (k + 1),
                                    f32_to_bf16(-20.0F));
    std::fill(bits.begin(), bits.begin() + token_domain, std::uint16_t{0x7fc0u});
    ops::SamplingConfig config{};
    config.temperature = sampled ? 0.75f : 0.0f;
    if (sampled) config.top_k = 1;
    config.presence_penalty = 1.0F;
    const std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    const auto expected = accept_state_oracle(drafts, 0, 0, 100);
    return execute_accept_case(
        "speculative NaN column token-domain=" + std::to_string(token_domain), raw_targets, bits,
        token_domain, drafts, 100, token_domain, config, counts, expected);
}

// Per-column allowed-token masks on the verify columns. The raw target argmax is deliberately
// wrong for the masked row: column 0's raw winner is disallowed (so the draft that matches the
// masked choice must be accepted) and a draft equal to column 2's raw winner is disallowed (so it
// must be rejected and replaced by the masked correction).
class MappedMaskWords {
public:
    explicit MappedMaskWords(std::size_t count) {
        cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host_), count * sizeof(std::uint32_t),
                                 cudaHostAllocMapped),
                   "cudaHostAlloc mapped");
        std::fill(host_, host_ + count, 0u);
        cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device_), host_, 0),
                   "cudaHostGetDevicePointer");
    }
    ~MappedMaskWords() { cudaFreeHost(host_); }
    MappedMaskWords(const MappedMaskWords&)            = delete;
    MappedMaskWords& operator=(const MappedMaskWords&) = delete;
    [[nodiscard]] std::uint32_t* host() const noexcept { return host_; }
    [[nodiscard]] std::uint32_t* device() const noexcept { return device_; }

private:
    std::uint32_t* host_   = nullptr;
    std::uint32_t* device_ = nullptr;
};

int masked_accept_case(int physical_rows, int token_domain, float temperature,
                       bool all_drafts_valid, bool sparse = false) {
    constexpr int k       = 3;
    constexpr int columns = k + 1;
    const int words       = ((((token_domain + 31) / 32) + 7) & ~7);
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * columns, -10.0f);
    const auto set = [&](int column, int token, float value) {
        logits[static_cast<std::size_t>(column) * physical_rows + token] = value;
    };
    set(0, 5, 9.0f);
    set(0, 6, 8.0f);
    set(1, 7, 9.0f);
    set(2, 9, 9.0f);
    set(2, 10, 8.0f);
    set(2, 11, 7.0f);
    set(3, 13, 9.0f);
    std::vector<std::uint16_t> bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { bits[i] = f32_to_bf16(logits[i]); }
    const std::vector<std::int32_t> raw_targets{5, 7, 9, 13};

    MappedMaskWords masks(static_cast<std::size_t>(words) * columns);
    MappedMaskWords release(1);
    for (int column = 0; column < columns; ++column) {
        std::uint32_t* row = masks.host() + static_cast<std::size_t>(column) * words;
        if (sparse) {
            constexpr int allowed[] = {6, 7, 11, 13};
            row[0]                  = 1u << allowed[column];
        } else {
            for (int token = 0; token < token_domain; ++token)
                row[token >> 5] |= 1u << (token & 31);
        }
    }
    const auto disallow = [&](int column, int token) {
        masks.host()[static_cast<std::size_t>(column) * words + (token >> 5)] &=
            ~(1u << (token & 31));
    };
    disallow(0, 5);
    disallow(2, 9);
    disallow(2, 10);
    __atomic_store_n(release.host(), 3u, __ATOMIC_RELEASE);

    ops::SamplingConfig config{};
    config.temperature        = temperature;
    config.top_k              = sparse ? 33 : 1;
    config.seed               = 0x5eed;
    config.token_mask         = masks.device();
    config.token_mask_release = release.device();
    config.token_mask_epoch   = 3;
    config.token_mask_words   = words;

    const std::vector<std::int32_t> drafts =
        all_drafts_valid ? std::vector<std::int32_t>{6, 7, 11} : std::vector<std::int32_t>{6, 7, 9};
    const std::int32_t accepted = all_drafts_valid ? 3 : 2;
    const std::int32_t terminal = all_drafts_valid ? 13 : 11;
    const auto expected         = accept_state_oracle(drafts, accepted, terminal, 500);
    const std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    return execute_accept_case("speculative masked domain=" + std::to_string(token_domain) +
                                   " T=" + std::to_string(temperature) +
                                   (all_drafts_valid ? " bonus" : " reject"),
                               raw_targets, bits, physical_rows, drafts, 500, token_domain, config,
                               counts, expected);
}

int batched_sampling_workspace_stride_case() {
    constexpr int physical_rows = 257;
    constexpr int token_domain  = 257;
    constexpr int k             = 3;
    constexpr int batch         = 2;
    constexpr int columns       = k + 1;

    const std::vector<std::int32_t> drafts{10, 11, 12, 30, 31, 32};
    const std::vector<std::int32_t> winners{10, 20, 21, 22, 30, 31, 32, 33};
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * columns * batch,
                                      f32_to_bf16(-20.0f));
    for (int row = 0; row < batch; ++row) {
        for (int col = 0; col < columns; ++col) {
            const std::size_t base =
                (static_cast<std::size_t>(row) * columns + col) * physical_rows;
            logits[base + static_cast<std::size_t>(winners[row * columns + col])] =
                f32_to_bf16(20.0f);
        }
    }

    DeviceBuffer d_targets = to_device(winners);
    DeviceBuffer d_logits  = to_device(logits);
    DeviceBuffer d_drafts  = to_device(drafts);
    DeviceBuffer d_extents = to_device<std::int32_t>({k, k});
    DeviceBuffer d_lengths = to_device<std::int32_t>({100, 200});
    DeviceBuffer d_anchors = to_device<std::int32_t>({-1, -1});
    DeviceBuffer d_licensed(static_cast<std::size_t>(columns) * batch * sizeof(std::int32_t));
    DeviceBuffer d_counts(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_accepted(static_cast<std::size_t>(batch) * sizeof(std::int32_t));

    ops::SamplingConfig config{};
    config.temperature = 1.0f;
    config.top_k       = 1;
    const std::vector<ops::SamplingConfig> configs{config, config};
    DeviceBuffer d_configs = to_device(configs);

    Tensor targets(d_targets.p, DType::I32, {columns, batch});
    Tensor logits_tensor(d_logits.p, DType::BF16, {physical_rows, columns, batch});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k, batch});
    Tensor extents(d_extents.p, DType::I32, {batch});
    Tensor lengths(d_lengths.p, DType::I32, {batch});
    Tensor anchors(d_anchors.p, DType::I32, {batch});
    Tensor licensed(d_licensed.p, DType::I32, {columns, batch});
    Tensor counts(d_counts.p, DType::I32, {batch});
    Tensor accepted(d_accepted.p, DType::I32, {batch});
    const std::size_t workspace_bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, batch,
                                                                       batch);
    WorkspaceArena workspace(workspace_bytes);
    ops::speculative_accept_greedy_drafts(
        targets, logits_tensor, draft_tensor, extents, lengths, anchors, licensed, counts, accepted,
        token_domain, static_cast<const ops::SamplingConfig*>(d_configs.p), workspace, nullptr);
    cuda_synchronize();

    int failures = verify_exact("speculative sampling B=2 licensed",
                                from_device<std::int32_t>(d_licensed, columns * batch),
                                {10, 20, 0, 0, 30, 31, 32, 33});
    failures += verify_exact("speculative sampling B=2 counts",
                             from_device<std::int32_t>(d_counts, batch), {2, 4});
    failures += verify_exact("speculative sampling B=2 accepted",
                             from_device<std::int32_t>(d_accepted, batch), {1, 3});
    failures += verify_exact("speculative sampling B=2 lengths",
                             from_device<std::int32_t>(d_lengths, batch), {102, 204});
    failures += verify_exact("speculative sampling B=2 anchors",
                             from_device<std::int32_t>(d_anchors, batch), {20, 33});
    return failures;
}

int select_hidden_case(int rows, int columns, int accepted_value) {
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(rows) * columns);
    for (int col = 0; col < columns; ++col) {
        for (int row = 0; row < rows; ++row) {
            hidden[static_cast<std::size_t>(col) * rows + row] =
                static_cast<std::uint16_t>(0x0100u + ((col * 257 + row * 13) & 0x7fffu));
        }
    }
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(rows));
    std::copy_n(hidden.begin() + static_cast<std::ptrdiff_t>(accepted_value) * rows, rows,
                expected.begin());

    DeviceBuffer d_hidden   = to_device(hidden);
    DeviceBuffer d_accepted = to_device<std::int32_t>({accepted_value});
    GuardedDeviceBuffer d_out(static_cast<std::size_t>(rows) * sizeof(std::uint16_t));
    d_out.fill(0xcd);
    Tensor hidden_tensor(d_hidden.p, DType::BF16, {rows, columns});
    Tensor accepted(d_accepted.p, DType::I32, {1});
    Tensor out(d_out.data(), DType::BF16, {rows, 1});
    ops::speculative_select_accepted_hidden(hidden_tensor, accepted, out, nullptr);
    cuda_synchronize();

    const std::string label =
        "speculative select D=" + std::to_string(rows) + " A=" + std::to_string(accepted_value);
    int failures = verify_exact((label + " output").c_str(),
                                read<std::uint16_t>(d_out, expected.size()), expected);
    failures += verify_exact((label + " hidden unchanged").c_str(),
                             from_device<std::uint16_t>(d_hidden, hidden.size()), hidden);
    failures += verify_exact((label + " accepted unchanged").c_str(),
                             from_device<std::int32_t>(d_accepted, 1), {accepted_value});
    failures += d_out.verify_guards((label + " output guards").c_str());
    return failures;
}

int batched_select_hidden_case(int width, int batch, int rows = 5120) {
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(rows) * width * batch);
    for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = static_cast<std::uint16_t>(i * 257 + i / rows * 6113);
    std::vector<std::int32_t> selectors(batch);
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(rows) * batch);
    DeviceBuffer input = to_device(hidden), indices = to_device(selectors);
    GuardedDeviceBuffer output(expected.size() * sizeof(std::uint16_t));
    output.fill(0xcd);
    Tensor h(input.p, DType::BF16, {rows, width, batch}), i(indices.p, DType::I32, {batch});
    Tensor o(output.data(), DType::BF16, {rows, batch});
    DeviceContext context;
    cuda_synchronize();
    const auto launch = [&] { ops::speculative_select_accepted_hidden(h, i, o, context.stream); };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    if (width == 16 && batch == 8) { definition.capture(context.stream, launch); graph.instantiate(definition); }
    int failures = 0;
    // Final commit N is positive here; a zero commit never issues this gather with selector -1.
    for (int phase = 0; phase < width; ++phase) {
        for (int b = 0; b < batch; ++b) {
            selectors[b] = (phase + 3 * b) % width;
            std::copy_n(hidden.begin() + static_cast<std::size_t>(b * width + selectors[b]) * rows,
                         rows, expected.begin() + b * rows);
        }
        CUDA_CHECK(cudaMemcpyAsync(indices.p, selectors.data(), indices.bytes, cudaMemcpyHostToDevice, context.stream));
        if (graph.ready()) graph.launch(context.stream); else launch();
        context.synchronize();
        failures += verify_exact("committed hidden N-1", read<std::uint16_t>(output, expected.size()), expected);
        failures += verify_exact("selectors unchanged", from_device<std::int32_t>(indices, batch), selectors);
    }
    failures += verify_exact("hidden unchanged", from_device<std::uint16_t>(input, hidden.size()), hidden);
    failures += output.verify_guards("committed hidden");
    return failures;
}

int select_scatter_case(int rows, int shift, int width = 8) {
    constexpr int batch = 4, capacity = 9;
    // A terminal partial row can select an earlier column than its
    // neighbors. Keep both that row and the continuation store exact.
    const std::vector<std::int32_t> selectors{0, width - 1, width / 2 - 1, width - 2},
        slots{6, 1, 7, 2};
    std::vector<std::uint16_t> hidden(rows * width * batch + shift),
        selected(rows * batch + shift, 0xdead), store(rows * capacity + shift, 0xbeef);
    for (std::size_t i = 0; i < hidden.size(); ++i)
        hidden[i] = static_cast<std::uint16_t>(i * 7919 + 71);
    DeviceBuffer input = to_device(hidden), chosen = to_device(selectors), dest = to_device(slots);
    GuardedDeviceBuffer out(selected.size() * 2), state(store.size() * 2);
    initialize(out, selected);
    initialize(state, store);
    for (int b = 0; b < batch; ++b) {
        auto first = hidden.begin() + shift + rows * (b * width + selectors[b]);
        std::copy_n(first, rows, selected.begin() + shift + rows * b);
        std::copy_n(first, rows, store.begin() + shift + rows * slots[b]);
    }
    Tensor selected_tensor(static_cast<std::uint16_t*>(out.data()) + shift, DType::BF16,
                           {rows, batch});
    Tensor store_tensor(static_cast<std::uint16_t*>(state.data()) + shift, DType::BF16,
                        {rows, capacity});
    DeviceContext context;
    ops::speculative_select_scatter_hidden(
        Tensor(static_cast<std::uint16_t*>(input.p) + shift, DType::BF16, {rows, width, batch}),
        Tensor(chosen.p, DType::I32, {batch}), Tensor(dest.p, DType::I32, {batch}), selected_tensor,
        store_tensor, context.stream);
    context.synchronize();
    return verify_exact("selected hidden", read<std::uint16_t>(out, selected.size()), selected) +
           verify_exact("continuation slots", read<std::uint16_t>(state, store.size()), store) +
           verify_exact("hidden unchanged", from_device<std::uint16_t>(input, hidden.size()),
                        hidden) +
           out.verify_guards("selected hidden") + state.verify_guards("continuation slots");
}

int remap_case(int token_count) {
    constexpr int map_size = 131072;
    std::vector<std::int32_t> id_map(map_size);
    for (int i = 0; i < map_size; ++i) {
        const auto value                    = 65537u * static_cast<std::uint32_t>(i) + 17u;
        id_map[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(value & (map_size - 1u));
    }
    std::vector<std::int32_t> proposals(static_cast<std::size_t>(token_count));
    for (int i = 0; i < token_count; ++i) {
        proposals[static_cast<std::size_t>(i)] =
            i == 0 ? 0 : (i == token_count - 1 ? map_size - 1 : (7919 * i) & (map_size - 1));
    }
    std::vector<std::int32_t> expected(proposals.size());
    for (std::size_t i = 0; i < proposals.size(); ++i) {
        expected[i] = id_map[static_cast<std::size_t>(proposals[i])];
    }

    DeviceBuffer d_map = to_device(id_map);
    GuardedDeviceBuffer d_proposals(proposals.size() * sizeof(std::int32_t));
    initialize(d_proposals, proposals);
    Tensor proposal_tensor(d_proposals.data(), DType::I32, {token_count});
    ops::proposal_remap_token_ids(proposal_tensor, static_cast<const std::int32_t*>(d_map.p),
                                  map_size, nullptr);
    cuda_synchronize();

    const std::string label = "proposal remap T=" + std::to_string(token_count);
    int failures            = verify_exact((label + " in-place output").c_str(),
                                           read<std::int32_t>(d_proposals, proposals.size()), expected);
    failures += verify_exact((label + " map unchanged").c_str(),
                             from_device<std::int32_t>(d_map, id_map.size()), id_map);
    failures += d_proposals.verify_guards((label + " guards").c_str());
    return failures;
}

int transforms_conformance() {
    int failures = 0;
    for (int k = 1; k <= 15; ++k)
        for (int batch : {1, 8}) failures += prepare_verify_case(k, batch);
    for (int k : {31, 32, 33, 127, 128}) failures += prepare_verify_case(k, 8);
    for (int width = 2; width <= 16; ++width)
        for (int batch : {1, 8}) failures += batched_select_hidden_case(width, batch);
    const int boundary = static_cast<int>((device_class().wave(2) + 3) / 4);
    for (int batch : {std::max(1, boundary - 1), boundary, boundary + 1}) {
        failures += batched_select_hidden_case(4, batch, 4096);
        failures += batched_select_hidden_case(4, batch, 4097);
    }
    failures += select_hidden_case(5120, 6, 0);
    failures += select_hidden_case(5120, 6, 5);
    failures += select_hidden_case(2048, 16, 7);
    failures += remap_case(1);
    failures += remap_case(15);
    failures += remap_case(120);
    failures += select_scatter_case(4096, 0);
    failures += select_scatter_case(4096, 1);
    failures += select_scatter_case(1027, 0);
    failures += select_scatter_case(5120, 0, 16);
    failures += select_scatter_case(2816, 1, 4);
    failures += select_scatter_case(4096, 0, 2);
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "speculative_round: SKIP (CUDA unavailable)\n";
        return 77;
    }

    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--transforms-only")) {
        std::cerr << "usage: ninferno_speculative_round_test [--transforms-only]\n";
        return 2;
    }
    int failures = transforms_conformance();
    for (const int k : {3, 15, 40}) {
        failures += dictated_drafts_case(k, 1) + dictated_drafts_case(k, 8);
    }
    if (argc == 2) {
        std::cout << (failures == 0 ? "PASS" : "FAIL") << " speculative transforms\n";
        return failures == 0 ? 0 : 1;
    }
    failures += verification_winners_case();
    const std::size_t k63 =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 63, 63, 1, 1);
    if (k63 == 0 || k63 != ops::sampling_workspace_capacity_bytes(257, 64, 64) ||
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 15, 15, 1, 1) !=
            ops::sampling_workspace_capacity_bytes(257, 16, 16) ||
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 64, 64, 1, 1) != 0 ||
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 1, 64, 1, 1) != k63 ||
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 63, 63, 1, 2) !=
            2 * k63) {
        std::cerr << "speculative accept workspace did not close over K+1 sampling columns\n";
        ++failures;
    }
    try {
        (void)ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 0, 15, 1, 1);
        std::cerr << "speculative accept workspace accepted an invalid draft interval\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    failures += greedy_accept_case(1, 0);
    failures += greedy_accept_case(5, 2);
    failures += greedy_accept_case(5, 5);
    failures += greedy_accept_case(15, 7, 257);
    // One row's copy alone: up to 63 drafts, and one past what the multi-block route holds.
    failures += greedy_accept_case(31, 31, 257);
    failures += greedy_accept_case(63, 40, 257);
    failures += greedy_accept_case(63, 63, 257);
    failures += greedy_accept_case(64, 64, 257);
    failures += greedy_penalty_case(64);
    failures += greedy_penalty_case(257);
    failures += greedy_nan_column_case(64);
    failures += greedy_nan_column_case(257);
    // A one-candidate stochastic column must emit its only id even
    // when the score and the former normalization are nonfinite.
    failures += greedy_nan_column_case(248077, true);
    failures += deterministic_sampling_case();
    failures += deterministic_sampling_case(31, 31);
    failures += deterministic_sampling_case(63, 50);
    // Short supports, incomplete last groups and a winner at the
    // end of the last group in the widest supported domain.
    for (int cap : {2, 3, 4, 5, 6, 7, 8}) {
        failures += deterministic_wide_topk_case(cap, false, true);
        failures += deterministic_wide_topk_case(cap, true, true);
    }
    // Cross both ends of a 16-lane run. Check the last partial
    // and a winner in the final group with and without penalties.
    for (int cap = 9; cap <= 17; ++cap) {
        failures += deterministic_wide_topk_case(cap, false, true);
        failures += deterministic_wide_topk_case(cap, true, true);
    }
    for (const int cap : {1, 2, 5, 8, 9, 20, 32, 33}) {
        failures += deterministic_wide_topk_case(cap);
        failures += deterministic_wide_topk_case(cap, true);
    }
    for (const int cap : {3, 4}) {
        failures += deterministic_wide_topk_case(cap);
        failures += deterministic_wide_topk_case(cap, true);
    }
    failures += deterministic_wide_topk_case(1, true, true);
    failures += deterministic_wide_topk_case(0);
    failures += deterministic_wide_topk_case(40);
    failures += batched_sampling_workspace_stride_case();
    for (const auto& [physical_rows, token_domain] :
         std::vector<std::pair<int, int>>{{64, 64}, {248320, 248077}}) {
        for (float temperature : {0.0f, 1.0f}) {
            for (bool all_valid : {false, true}) {
                failures += masked_accept_case(physical_rows, token_domain, temperature, all_valid);
                // Only one allowed id in the first tile. The final tile
                // has one real token and 511 padding positions.
                if (token_domain > 64)
                    failures += masked_accept_case(131584, 131073, temperature, all_valid, true);
            }
        }
    }
    failures += SparseAcceptSuite(7, 8).sparse_general_mixed_case(true);
    std::size_t sparse_peak = 0;
    for (int k = 1; k <= 15; ++k) {
        for (int batch = 1; batch <= 8; ++batch) {
            SparseAcceptSuite suite(k, batch);
            failures += suite.sparse_greedy_direct_case();
            failures += suite.generated_general_case();
            sparse_peak = std::max(sparse_peak, suite.observed_workspace);
            if (batch == 1)
                for (int pattern = 1; pattern < 8; ++pattern)
                    failures += suite.sparse_greedy_direct_case(pattern);
        }
    }
    if (ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
            kQwenSparseDomain, {false}, 1, 15, 1, 8) != sparse_peak ||
        ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(kQwenSparseDomain, {true}, 1,
                                                                       15, 1, 8) != 0) {
        std::cerr << "sparse interval workspace does not cover the observed domain\n";
        ++failures;
    }
    for (bool raw : {false, true}) {
        try {
            (void)ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                kQwenSparseDomain, {raw}, 1, 16, 1, 8);
            std::cerr << "sparse query admitted K=16\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
    }
    failures += SparseAcceptSuite(1, 4, 4096, 4096).wide_terminal_case();
    for (int k : {1, 7, 15}) {
        SparseAcceptSuite suite(k, 8);
        failures += suite.sparse_general_mixed_case();
        failures += suite.sparse_greedy_direct_case(0, true);
        failures += SparseAcceptSuite(k, 1).repeated_history_case(false);
        failures += SparseAcceptSuite(k, 1).repeated_history_case(true);
    }
    failures += SparseAcceptSuite(15, 4, 4096, 4096).late_rank_accept_case();
    // Muse Glimmer 1.5's vocabulary (its DFlash2 drafter, #1617): no padded rows.
    for (int k : {7, 15}) {
        SparseAcceptSuite glimmer(k, 8, 202048, 202048);
        failures += glimmer.sparse_general_mixed_case();
        failures += glimmer.sparse_greedy_direct_case(0, true);
        // Inkling 2's: 966 padded rows.
        SparseAcceptSuite inkling(k, 8, 201024, 200058);
        failures += inkling.sparse_general_mixed_case();
        failures += inkling.sparse_greedy_direct_case(0, true);
    }

    failures += SparseAcceptSuite(15, 8, 4096, 4096).repeated_history_case(true);
    failures += SparseAcceptSuite(15, 8, 4096, 4096).repeated_history_case(false);

    if (failures != 0) {
        std::cerr << "speculative_round failures=" << failures << '\n';
        return 1;
    }
    std::cout << "speculative_round: PASS\n";
    return 0;
}
