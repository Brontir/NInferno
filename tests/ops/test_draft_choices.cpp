// ops::draft_choices (a draft step's token and the seven next best with their probabilities)
// against a host oracle, its first token against argmax() and proposal_remap_token_ids(), eager and
// replayed from a graph over one `arrived` buffer; and ops::draft_chain_continue, which ends chains
// of such steps, against a host oracle.
#include "ninferno/ops/draft_choices.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "ninferno/ops/argmax.h"
#include "ninferno/ops/logit_softcap.h"
#include "ninferno/ops/speculative_round.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

constexpr int kBest = ops::kDraftChoices;

enum class Fill {
    OneLane, // all the winners in one lane of the last partial tile
    Normal,  // a drafter's logits: a few rows far above the crowd
    Ties,    // eight values in all, so the order is the rows'
    Special, // NaN, both infinities, both zeros among the rest
};

std::vector<std::uint16_t> make_logits(int rows, int batch, Fill fill, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> crowd(-4.0F, 3.0F);
    std::uniform_int_distribution<int> any(0, rows - 1), few(-3, 4);
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(rows) * batch);
    for (std::uint16_t& x : logits) {
        x = f32_to_bf16(fill == Fill::Ties ? static_cast<float>(few(rng)) : crowd(rng));
    }
    for (int b = 0; b < batch; ++b) {
        std::uint16_t* column = logits.data() + static_cast<std::size_t>(b) * rows;
        if (fill == Fill::Normal) {
            for (int i = 0; i < 5; ++i) {
                column[any(rng)] = f32_to_bf16(14.0F + static_cast<float>(i) * (b + 1) * 0.5F);
            }
        } else if (fill == Fill::OneLane) {
            for (int i = 0; i < kBest; ++i) { column[rows - kBest + i] = f32_to_bf16(32.0F); }
        } else if (fill == Fill::Special) {
            for (int i = 0; i < rows / 3; ++i) {
                constexpr std::uint16_t kSpecial[] = {0x7fc0, 0xffc1, 0xff80, 0x8000, 0x0000};
                column[any(rng)]                   = kSpecial[(i + b) % 5];
            }
            // Nothing above zero: the best are zeros of either sign, by the lower row.
            for (int v = 0; v < rows; ++v) {
                if (bf16_to_f32(column[v]) > 0.0F) { column[v] ^= 0x8000; }
            }
        }
    }
    return logits;
}

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// The noise the target draws with for `token` at a place (sampling.h).
double noise_of(std::uint64_t seed, int place, int token) {
    std::uint64_t key =
        splitmix64(seed ^ (static_cast<std::uint32_t>(place) * 0xD1B54A32D192ED03ull));
    key = splitmix64(key ^ (static_cast<std::uint64_t>(ops::kSamplePurposeDecode) << 21) ^
                     (static_cast<std::uint32_t>(token) * 0x2545F4914F6CDD1Dull));
    return -std::log1p(-(static_cast<double>(key >> 32) + 0.5) / 4294967296.0);
}

constexpr float kWeight     = 0.6F;
constexpr std::int32_t kOff = 3; // DraftNoise::offset

// Rows of every kind: a greedy one, then sampled ones. `counts`, a row's tokens so far over
// [domain], and `bias` on the device, `penalized`: every row but the third has penalties, the
// second a bias too.
std::vector<ops::SamplingConfig> make_configs(int batch, std::uint32_t seed, bool penalized,
                                              std::int32_t* counts, const float* bias) {
    std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b) {
        configs[b].temperature = b % 3 == 0 && batch > 1 ? 0.0F : 0.7F + 0.3F * (b % 2);
        configs[b].seed        = 0x9E3779B97F4A7C15ull * (seed + b);
        if (!penalized || b == 2) { continue; }
        configs[b].repetition_penalty = b % 2 == 0 ? 1.3F : 1.0F;
        configs[b].frequency_penalty  = b % 2 == 0 ? 0.0F : 0.8F;
        configs[b].presence_penalty   = b % 4 == 3 ? 1.5F : 0.0F;
        configs[b].token_counts       = counts;
        if (b == 1) { configs[b].logit_bias = bias; }
    }
    return configs;
}

constexpr std::int32_t kDomain = 300001; // of the tokens, those of a map too

// How often the output has a token: a third of them not, some only in the prompt.
std::int32_t count_of(std::int32_t token) {
    return token % 5 == 4 ? ops::kPromptTokenSeen : token % 3;
}

float bias_of(std::int32_t token) {
    return token % 7 == 0 ? -std::numeric_limits<float>::infinity() : token % 4 == 0 ? 2.5F : 0.0F;
}

// What sample() adds to a token's logit, down to a ban's.
double adjustment_of(const ops::SamplingConfig& config, double value, std::int32_t token) {
    constexpr double kRuledOut = -80.0;
    const std::int32_t stored  = count_of(token);
    double out                 = value;
    if (config.logit_bias != nullptr) {
        if (bias_of(token) <= -100.0F) { return kRuledOut; }
        out += bias_of(token);
    }
    if (stored != 0) {
        out = out > 0 ? out / config.repetition_penalty : out * config.repetition_penalty;
    }
    if (stored != 0 && stored != ops::kPromptTokenSeen) {
        out -= config.presence_penalty + double(config.frequency_penalty) * stored;
    }
    return std::max(out - value, kRuledOut);
}

struct Expected {
    std::vector<std::int32_t> tokens;  // [batch][8]
    std::vector<double> probabilities; // [batch][8]
    std::vector<double> values;        // [batch][8], the logits
    // [batch]: how much the scale of a column under penalties may be off. It is 1 less the eight's
    // sum that FP32 rounds, against that and what the penalties leave of them.
    std::vector<double> cancelled;
};

Expected oracle(const std::vector<std::uint16_t>& logits, const std::vector<std::int32_t>& map,
                int rows, int batch) {
    Expected out;
    out.cancelled.assign(batch, 0.0);
    for (int b = 0; b < batch; ++b) {
        std::vector<double> value(static_cast<std::size_t>(rows));
        for (int v = 0; v < rows; ++v) {
            const float x = bf16_to_f32(logits[static_cast<std::size_t>(b) * rows + v]);
            value[v]      = std::isnan(x) ? -std::numeric_limits<double>::infinity() : double(x);
        }
        std::vector<int> order(static_cast<std::size_t>(rows));
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + kBest, order.end(), [&](int l, int r) {
            return value[l] > value[r] || (value[l] == value[r] && l < r);
        });
        double sum = 0.0;
        for (const double x : value) { sum += std::exp(x - value[order[0]]); }
        for (int r = 0; r < kBest; ++r) {
            out.tokens.push_back(map.empty() ? order[r] : map[order[r]]);
            out.probabilities.push_back(std::exp(value[order[r]] - value[order[0]]) / sum);
            out.values.push_back(value[order[r]]);
        }
    }
    return out;
}

// The same choices weighed with the noise of the target's draws, for rows of `steps` columns.
void weigh(Expected& expected, const std::vector<ops::SamplingConfig>& configs,
           const std::vector<std::int32_t>& places, int steps) {
    for (std::size_t b = 0; b < configs.size() * steps; ++b) {
        const ops::SamplingConfig& config = configs[b / steps];
        const int place                   = places[b / steps] + kOff + static_cast<int>(b % steps);
        const bool adjusts = config.token_counts != nullptr || config.logit_bias != nullptr;
        if (!(config.temperature > 0.0F) && !adjusts) { continue; }
        auto* tokens       = expected.tokens.data() + b * kBest;
        auto* p            = expected.probabilities.data() + b * kBest;
        const auto* values = expected.values.data() + b * kBest;
        std::vector<std::pair<double, std::int32_t>> weighed;
        double before = 0.0, after = 0.0, adjusted = 0.0;
        for (int r = 0; r < kBest; ++r) {
            const double noise =
                config.temperature > 0.0F ? noise_of(config.seed, place, tokens[r]) : 1.0;
            const double factor =
                adjusts ? std::exp(adjustment_of(config, values[r], tokens[r])) : 1.0;
            weighed.emplace_back(
                p[r] * factor * std::pow(noise, -double(kWeight) * config.temperature), tokens[r]);
            before += p[r];
            adjusted += p[r] * factor;
            after += weighed.back().first;
        }
        if (adjusts) {
            const double whole    = std::max(1.0 - before, 0.0) + adjusted;
            expected.cancelled[b] = 1e-6 / whole;
            before                = adjusted / whole;
        }
        std::stable_sort(weighed.begin(), weighed.end(),
                         [](const auto& l, const auto& r) { return l.first > r.first; });
        for (int r = 0; r < kBest; ++r) {
            tokens[r] = weighed[r].second;
            p[r]      = weighed[r].first * before / after;
        }
    }
}

int run_capped(int rows, int batch, bool active) {
    constexpr float cap = 20.0F, scale = 0.19611614F;
    const auto host = make_logits(rows, batch, Fill::Normal, 2725);
    auto data       = to_device(host);
    Tensor logits(data.p, DType::BF16, {rows, batch});
    GuardedDeviceBuffer next_bytes(batch * 4), tokens(batch * kBest * 4), probs(batch * kBest * 4);
    auto arrived = to_device(std::vector<int>(batch, 0));
    ops::DraftChoices choices{.tokens        = Tensor(tokens.data(), DType::I32, {kBest, batch}),
                              .probabilities = Tensor(probs.data(), DType::FP32, {kBest, batch}),
                              .arrived       = Tensor(arrived.p, DType::I32, {batch})};
    Tensor next(next_bytes.data(), DType::I32, {batch});
    WorkspaceArena work(ops::draft_choices_workspace_bytes(rows, batch) + 256);
    DeviceContext device;
    const bool taken = ops::try_capped_draft_choices(logits, rows, nullptr, next, choices, work,
                                                     cap, scale, device.stream);
    if (active != taken) return 1;
    device.synchronize();
    if (work.used() != 0 || from_device<std::uint16_t>(data, host.size()) != host) return 1;
    if (!taken) return 0;
    const auto n = from_device<int>(next_bytes.data(), batch);
    const auto t = from_device<int>(tokens.data(), batch * kBest);
    const auto p = from_device<std::uint32_t>(probs.data(), batch * kBest);
    ops::logit_softcap(logits, cap, device.stream, scale);
    ops::draft_choices(logits, rows, nullptr, next, choices, work, device.stream);
    device.synchronize();
    if (n != from_device<int>(next_bytes.data(), batch) ||
        t != from_device<int>(tokens.data(), batch * kBest) ||
        p != from_device<std::uint32_t>(probs.data(), batch * kBest) ||
        from_device<int>(arrived, batch) != std::vector<int>(batch, 0))
        return 1;
    return tokens.verify_guards("capped tokens") + probs.verify_guards("capped probabilities") +
           next_bytes.verify_guards("capped draft");
}

// `beyond`: rows of the logits past those a draft may have, all above every other. `steps`: columns
// a row of the noise, 0 for none.
int run_case(int rows, int batch, Fill fill, bool mapped, std::uint32_t seed, int beyond = 0,
             int steps = 0, bool penalized = false) {
    const bool noised       = steps > 0;
    const int stride        = rows + beyond;
    const std::string label = "rows " + std::to_string(rows) + " of " + std::to_string(stride) +
                              " batch " + std::to_string(batch) +
                              (fill == Fill::Ties      ? " ties"
                               : fill == Fill::OneLane ? " one lane"
                               : fill == Fill::Special ? " special"
                                                       : "") +
                              (mapped ? " mapped" : "") +
                              (noised ? " noised by " + std::to_string(steps) : "") +
                              (penalized ? " penalized" : "");
    std::vector<std::int32_t> map;
    for (int v = 0; mapped && v < rows; ++v) { map.push_back(300000 - 2 * v); }
    DeviceContext context;
    DeviceBuffer d_map(std::max<std::size_t>(map.size() * 4, 4));
    if (mapped) { d_map.copy_from_host(map.data(), map.size() * 4); }
    const std::int32_t* ids = mapped ? static_cast<const std::int32_t*>(d_map.p) : nullptr;
    const std::size_t count = static_cast<std::size_t>(stride) * batch;
    const int counters      = std::max(batch, 8);
    GuardedDeviceBuffer d_logits(count * 2), d_next(batch * 4), d_tokens(batch * kBest * 4),
        d_probabilities(batch * kBest * 4), d_arrived(counters * 4), d_argmax(batch * 4),
        d_workspace(ops::draft_choices_workspace_bytes(rows, batch));
    const std::vector<std::int32_t> zeros(counters, 0);
    d_arrived.copy_from_host(zeros.data(), d_arrived.bytes());
    const Tensor logits(d_logits.data(), DType::BF16, {stride, batch});
    Tensor next(d_next.data(), DType::I32, {batch});
    ops::DraftChoices choices{.tokens = Tensor(d_tokens.data(), DType::I32, {kBest, batch}),
                              .probabilities =
                                  Tensor(d_probabilities.data(), DType::FP32, {kBest, batch}),
                              .arrived = Tensor(d_arrived.data(), DType::I32, {counters})};
    std::vector<std::int32_t> counts(kDomain);
    std::vector<float> bias(kDomain);
    for (std::int32_t token = 0; token < kDomain; ++token) {
        counts[token] = count_of(token);
        bias[token]   = bias_of(token);
    }
    DeviceBuffer d_counts = to_device(counts), d_bias = to_device(bias);
    const std::vector<ops::SamplingConfig> configs =
        make_configs(batch / std::max(steps, 1), seed, penalized,
                     static_cast<std::int32_t*>(d_counts.p), static_cast<const float*>(d_bias.p));
    std::vector<std::int32_t> places;
    for (std::size_t r = 0; r < configs.size(); ++r) { places.push_back(1000 * r + 17); }
    DeviceBuffer d_configs = to_device(configs), d_places = to_device(places);
    if (noised) {
        choices.noise = {static_cast<const ops::SamplingConfig*>(d_configs.p),
                         Tensor(d_places.p, DType::I32, {batch / steps}), kOff, kWeight, steps};
    }
    Tensor argmax(d_argmax.data(), DType::I32, {batch});
    WorkspaceArena workspace(DeviceSpan{d_workspace.data(), d_workspace.bytes()});
    const auto launch = [&] {
        ops::draft_choices(logits, rows, ids, next, choices, workspace, context.stream);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(context.stream, launch);
    graph.instantiate(definition);
    int failures = 0;
    std::vector<std::uint8_t> first_bytes;
    for (int pass = 0; pass < 4; ++pass) { // eager, then replays; the last over the first's logits
        const auto host = make_logits(rows, batch, fill, seed + pass % 3);
        std::vector<std::uint16_t> wide(count, f32_to_bf16(60.0F));
        for (int b = 0; b < batch; ++b) {
            std::copy_n(host.begin() + static_cast<std::ptrdiff_t>(b) * rows, rows,
                        wide.begin() + static_cast<std::ptrdiff_t>(b) * stride);
        }
        d_logits.copy_from_host(wide.data(), d_logits.bytes());
        for (GuardedDeviceBuffer* out : {&d_next, &d_tokens, &d_probabilities}) { out->fill(0xff); }
        cuda_synchronize();
        if (pass == 0) {
            launch();
        } else {
            graph.launch(context.stream);
        }
        ops::argmax(logits, argmax, rows, context.stream);
        if (mapped) { ops::proposal_remap_token_ids(argmax, ids, rows, context.stream); }
        context.synchronize();
        Expected want = oracle(host, map, rows, batch);
        if (noised) { weigh(want, configs, places, steps); }
        const auto got      = from_device<std::int32_t>(d_tokens.data(), want.tokens.size());
        const auto p        = from_device<float>(d_probabilities.data(), want.tokens.size());
        const auto got_next = from_device<std::int32_t>(d_next.data(), batch);
        failures += verify_exact((label + " tokens").c_str(), got, want.tokens);
        auto first = from_device<std::int32_t>(d_argmax.data(), batch);
        for (int b = 0; noised && b < batch; ++b) { first[b] = want.tokens[b * kBest]; }
        failures += verify_exact((label + " next").c_str(), got_next, first);
        // The noise adds up to thirty to an FP32 exponent.
        for (std::size_t i = 0; i < p.size(); ++i) {
            const double tolerance = noised ? 3e-5 + want.cancelled[i / kBest] : 1e-5;
            if (!(std::abs(p[i] - want.probabilities[i]) <=
                  tolerance * want.probabilities[i] + 1e-30)) {
                std::cerr << label << ": probability " << i << " is " << p[i] << ", not "
                          << want.probabilities[i] << '\n';
                ++failures;
            }
        }
        failures += verify_exact((label + " arrived").c_str(),
                                 from_device<std::int32_t>(d_arrived.data(), counters), zeros);
        auto bytes = from_device<std::uint8_t>(d_probabilities.data(), d_probabilities.bytes());
        if (pass == 0) { first_bytes = bytes; }
        if (pass == 3 && bytes != first_bytes) {
            std::cerr << label << ": the same logits gave other bytes\n";
            ++failures;
        }
        for (GuardedDeviceBuffer* buffer :
             {&d_logits, &d_next, &d_tokens, &d_probabilities, &d_arrived, &d_workspace}) {
            failures += buffer->verify_guards(label);
        }
    }
    std::cout << "  " << label << (failures == 0 ? " ok" : " FAIL") << '\n';
    return failures;
}

int rejections() {
    DeviceBuffer scratch(1 << 16);
    WorkspaceArena workspace(1 << 16);
    const auto attempt = [&](int stride, int rows, int batch, int counters, int best) {
        const Tensor logits(scratch.p, DType::BF16, {stride, batch});
        Tensor next(scratch.p, DType::I32, {batch});
        ops::DraftChoices choices{.tokens        = Tensor(scratch.p, DType::I32, {best, batch}),
                                  .probabilities = Tensor(scratch.p, DType::FP32, {best, batch}),
                                  .arrived       = Tensor(scratch.p, DType::I32, {counters})};
        try {
            ops::draft_choices(logits, rows, nullptr, next, choices, workspace, nullptr);
        } catch (const std::invalid_argument&) { return 0; }
        std::cerr << "accepted " << rows << " rows of " << stride << " batch " << batch
                  << " counters " << counters << " choices " << best << '\n';
        return 1;
    };
    constexpr int kTooMany = (1 << 20) + 1;
    return attempt(64, 7, 1, 1, kBest) + attempt(kTooMany, kTooMany, 1, 1, kBest) +
           attempt(64, 65, 1, 1, kBest) + attempt(64, 64, 2, 1, kBest) +
           attempt(64, 64, 1, 1, kBest - 1);
}

// Chains of `chances` ([step][row], a draft's probability) that stop themselves at `floor` and
// `row_floor`: from a graph each ends where the host's does and the steps past the last one's end
// do not run; eager, every step runs and no chain ends. `caps`: the most drafts of a row (empty:
// the steps).
int run_chain(const std::string& label, const std::vector<std::vector<float>>& chances, float floor,
              float row_floor, std::vector<std::int32_t> caps = {}) {
    const int steps = static_cast<int>(chances.size());
    const int batch = static_cast<int>(chances[0].size());
    if (caps.empty()) { caps.assign(batch, steps); }
    // The oracle: how deep each row's chain goes, and how many steps run.
    std::vector<std::int32_t> want(batch, steps);
    std::vector<float> held(batch, 1.0F);
    int ran = steps;
    for (int done = 1; done < steps; ++done) {
        float sum = 0.0F;
        for (int b = 0; b < batch; ++b) {
            if (want[b] <= done) { continue; }
            held[b] *= chances[done - 1][b];
            if (held[b] >= row_floor && caps[b] > done) {
                sum += held[b];
            } else {
                want[b] = done;
            }
        }
        if (sum <= 0.0F || sum < floor * static_cast<float>(batch)) {
            for (std::int32_t& extent : want) { extent = std::min(extent, done); }
            ran = done;
            break;
        }
    }
    DeviceContext context;
    GuardedDeviceBuffer d_source(steps * batch * kBest * 4), d_step(batch * kBest * 4),
        d_held(batch * 4), d_extents(batch * 4), d_caps(batch * 4), d_ran(4);
    d_caps.copy_from_host(caps.data(), d_caps.bytes());
    std::vector<float> source(static_cast<std::size_t>(steps) * batch * kBest, 0.0F);
    for (int step = 0; step < steps; ++step) {
        for (int b = 0; b < batch; ++b) {
            source[static_cast<std::size_t>(step * batch + b) * kBest] = chances[step][b];
        }
    }
    d_source.copy_from_host(source.data(), d_source.bytes());
    std::vector<std::int32_t> counted(steps + 1);
    std::iota(counted.begin(), counted.end(), 0);
    GuardedDeviceBuffer d_counted((steps + 1) * 4);
    d_counted.copy_from_host(counted.data(), d_counted.bytes());
    const Tensor probabilities(d_step.data(), DType::FP32, {kBest, batch});
    Tensor t_held(d_held.data(), DType::FP32, {batch});
    Tensor t_extents(d_extents.data(), DType::I32, {batch});
    const Tensor t_caps(d_caps.data(), DType::I32, {batch});
    GuardedDeviceBuffer d_all(4);
    const Tensor t_all(d_all.data(), DType::I32, {1});
    const std::function<void(int)> from = [&](int step) {
        // A step leaves its rows' probabilities and its number.
        CUDA_CHECK(cudaMemcpyAsync(d_step.data(),
                                   static_cast<const std::byte*>(d_source.data()) +
                                       static_cast<std::size_t>(step) * d_step.bytes(),
                                   d_step.bytes(), cudaMemcpyDeviceToDevice, context.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ran.data(),
                                   static_cast<const std::int32_t*>(d_counted.data()) + step + 1, 4,
                                   cudaMemcpyDeviceToDevice, context.stream));
        if (step + 1 == steps) { return; }
        DecodeGraphDefinition::part(
            context.stream,
            [&](cudaGraphConditionalHandle next) {
                ops::draft_chain_continue(probabilities, step + 1, floor, row_floor, t_caps, t_all,
                                          t_held, t_extents, next, context.stream);
            },
            [&] { from(step + 1); });
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(context.stream, [&] { from(0); });
    graph.instantiate(definition);
    int failures = 0;
    // Eager, then a replay that runs every step, then one that stops where the chains do.
    for (int pass = 0; pass < 3; ++pass) {
        const std::vector<std::int32_t> all(batch, steps);
        const std::int32_t run_all = pass == 1 ? 1 : 0;
        d_all.copy_from_host(&run_all, sizeof(run_all));
        d_extents.copy_from_host(all.data(), d_extents.bytes());
        d_held.fill(0xff);
        if (pass == 0) {
            from(0);
        } else {
            graph.launch(context.stream);
        }
        context.synchronize();
        failures += verify_exact((label + " extents").c_str(),
                                 from_device<std::int32_t>(d_extents.data(), batch),
                                 pass == 0 ? all : want);
        failures +=
            verify_exact((label + " steps").c_str(), from_device<std::int32_t>(d_ran.data(), 1),
                         std::vector<std::int32_t>{pass < 2 ? steps : ran});
        for (GuardedDeviceBuffer* buffer : {&d_step, &d_held, &d_extents, &d_ran}) {
            failures += buffer->verify_guards(label);
        }
    }
    std::cout << "  " << label << (failures == 0 ? " ok" : " FAIL") << '\n';
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = rejections();
    failures += run_capped(131072, 15, false);
    failures += run_capped(131072, 16, true);
    failures += run_capped(248077, 9, true);
    // The heads of the shipped drafters (a 131072-row shortlist, the whole 262144-row vocabulary),
    // then rows that end inside a tile, a thread's sixteen and the first list.
    std::uint32_t seed = 1;
    for (const int rows : {131072, 262144, 100003, 4104, 4096, 40, 8}) {
        for (const int batch : {1, 3, 8}) {
            failures += run_case(rows, batch, Fill::Normal, rows == 131072, seed);
            failures += run_case(rows, batch, Fill::Ties, rows != 131072, seed + 10);
            seed += 20;
        }
        failures += run_case(rows, 2, Fill::Special, false, seed);
        seed += 20;
    }
    failures += run_case(131072 + kBest, 3, Fill::OneLane, true, seed);
    // Split the eight equal maxima across the last two tiles, and
    // separately put all eight in the short last tile. Exercise the
    // mapped, penalized and ordinary draws in each call.
    for (const int tail : {3, kBest}) {
        failures += run_case(131072 + tail, 15, Fill::OneLane, true, seed + 1, 3, 5, true);
    }
    // Qwen's head has rows past its vocabulary (248320 of which 248077 are tokens); one more ends
    // no thread's sixteen, one starts no column on 16 bytes.
    for (const auto& [rows, beyond] : {std::pair{248077, 243}, {4096, 1}, {4099, 4}}) {
        failures += run_case(rows, 3, Fill::Normal, false, seed, beyond);
        seed += 20;
    }
    for (const int rows : {131072, 248077, 4099, 40}) {
        for (const int batch : {1, 4, 8}) {
            failures += run_case(rows, batch, Fill::Normal, rows == 131072, seed, 0, 1);
            seed += 20;
        }
        // A block of drafts a row: one row of seven, three rows of five.
        failures += run_case(rows, 7, Fill::Normal, rows == 131072, seed, 0, 7);
        failures += run_case(rows, 15, Fill::Normal, rows == 131072, seed + 10, 0, 5);
        for (const Fill fill : {Fill::Normal, Fill::Ties}) {
            failures += run_case(rows, 1, fill, false, seed + 20, 0, 1, true);
            failures += run_case(rows, 8, fill, rows == 131072, seed + 21, 0, 1, true);
            failures += run_case(rows, 20, fill, rows == 131072, seed + 22, 0, 5, true);
        }
        seed += 20;
    }
    // One-tile draft selection and the first tiled records. Use a
    // displaced pitch and repeated, remapped and reweighted draws.
    for (const int rows : {kBest, 255, 2048, 4095, 4096, 4097}) {
        failures += run_case(rows, 15, Fill::Ties, true, seed, 3, 5, true);
        failures += run_case(rows, 7, Fill::Normal, true, seed + 20, 0, 7);
        seed += 40;
    }
    failures += run_chain("one chain to the end", {{0.99F}, {0.98F}, {0.97F}, {0.1F}}, 0.7F, 0.2F);
    failures += run_chain("one chain ends", {{0.9F}, {0.8F}, {0.9F}, {0.99F}}, 0.7F, 0.2F);
    failures += run_chain("one unsure draft", {{0.3F}, {0.99F}, {0.99F}}, 0.7F, 0.2F);
    // A row that ends leaves the others going while they carry the mean.
    failures +=
        run_chain("rows end apart",
                  {{0.1F, 0.99F, 0.99F}, {0.99F, 0.99F, 0.9F}, {0.99F, 0.5F, 0.4F}}, 0.5F, 0.2F);
    // A row that names its depth ends there, alone or beside others that go on.
    failures += run_chain("one draft named", {{0.99F}, {0.99F}, {0.99F}}, 0.5F, 0.2F, {1});
    failures += run_chain("two drafts named", {{0.99F}, {0.99F}, {0.99F}}, 0.5F, 0.2F, {2});
    failures += run_chain("a depth named beside others",
                          {{0.99F, 0.99F, 0.99F}, {0.99F, 0.99F, 0.99F}, {0.99F, 0.99F, 0.99F}},
                          0.5F, 0.2F, {1, 4, 2});
    failures += run_chain("a NaN ends its row", {{std::nanf("")}, {0.9F}}, 0.7F, 0.2F);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " draft_choices (" << failures
              << " failures)\n";
    return failures == 0 ? 0 : 1;
}
