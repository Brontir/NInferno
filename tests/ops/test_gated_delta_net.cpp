#include "ninferno/ops/gated_delta_net.h"

#include "core/device.h"

#include "ops/gdn_ref.h"
#include "ops/op_tester.h"
#include "ninferno/ops/prefill_routes.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {
DeviceExecutionView execution(cudaStream_t stream) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    return {stream, props.multiProcessorCount};
}

constexpr int kStateDim = 128;

enum class PrecisionProfile { Recurrent, ChunkedNormalized, ChunkedRaw };

struct Criteria {
    const char* name;
    ReductionCriterion out;
    ReductionCriterion state;
};

// Engineering limits for the represented public inputs, not universal forward-error
// bounds. The chunked profile keeps the master state in FP32, uses TF32 residual products and
// BF16 readout/update operands, and optionally materializes normalized Q/K once in BF16.
// Output has an additional final BF16 conversion. These profile-wide regression limits retain
// margin around the qualified error envelope and apply uniformly across head counts, sequence
// lengths and gate values. The unchanged recurrent profile retains its limits.
constexpr std::array<Criteria, 3> kCriteria{{
    {"recurrent", {4.1e-3, 5.0e-6, 5.5e-3}, {2.7e-3, 1.0e-5, 3.9e-3}},
    {"chunked-normalized", {6.0e-3, 5.0e-6, 8.0e-3}, {4.5e-3, 1.0e-5, 9.0e-3}},
    {"chunked-raw", {4.5e-3, 5.0e-6, 7.0e-3}, {3.0e-3, 1.0e-5, 4.0e-3}},
}};

PrecisionProfile prefill_profile(int tokens, bool normalize_qk) {
    // Qualify the current public prefill boundary explicitly, including T=15/16/17.
    if (tokens < 16 || ops::invariant_routes_active()) return PrecisionProfile::Recurrent;
    return normalize_qk ? PrecisionProfile::ChunkedNormalized : PrecisionProfile::ChunkedRaw;
}

enum class InputPattern {
    Ordinary,
    WeakDecay,
    ZeroDecay,
    SmallBeta,
    StrongDecay,
    NearCollinear,
    ZeroState,
    ZeroQuery,
    ZeroSignal,
    ZeroBeta,
    UnitBeta,
};

struct Case {
    const char* name;
    int qk_heads;
    int value_heads;
    int tokens;
    bool normalize_qk;
    bool near_zero_qk = false;
};

void fill_uniform(std::vector<float>& values, std::mt19937& generator, float low, float high) {
    std::uniform_real_distribution<float> distribution(low, high);
    for (float& value : values) { value = distribution(generator); }
}

void normalize_rows(std::vector<float>& values, int width) {
    const std::size_t rows = values.size() / static_cast<std::size_t>(width);
    for (std::size_t row = 0; row < rows; ++row) {
        float* base  = values.data() + row * static_cast<std::size_t>(width);
        double sumsq = 0.0;
        for (int d = 0; d < width; ++d) {
            const double value = static_cast<double>(base[d]);
            sumsq += value * value;
        }
        const double inv = 1.0 / std::sqrt(sumsq);
        for (int d = 0; d < width; ++d) {
            base[d] = static_cast<float>(static_cast<double>(base[d]) * inv);
        }
    }
}

gdn_ref::Inputs make_inputs(const Case& test_case, std::uint32_t seed,
                            InputPattern pattern = InputPattern::Ordinary) {
    gdn_ref::Inputs in;
    in.head_dim    = kStateDim;
    in.qk_heads    = test_case.qk_heads;
    in.value_heads = test_case.value_heads;
    in.tokens      = test_case.tokens;

    const std::size_t qk_size =
        static_cast<std::size_t>(kStateDim * test_case.qk_heads * test_case.tokens);
    const std::size_t value_size =
        static_cast<std::size_t>(kStateDim * test_case.value_heads * test_case.tokens);
    const std::size_t state_size =
        static_cast<std::size_t>(kStateDim * kStateDim * test_case.value_heads);
    in.q.resize(qk_size);
    in.k.resize(qk_size);
    in.v.resize(value_size);
    in.g.resize(static_cast<std::size_t>(test_case.value_heads * test_case.tokens));
    in.beta.resize(static_cast<std::size_t>(test_case.value_heads * test_case.tokens));
    in.state.resize(state_size);

    std::mt19937 generator(seed);
    fill_uniform(in.q, generator, -1.0f, 1.0f);
    fill_uniform(in.k, generator, -1.0f, 1.0f);
    fill_uniform(in.v, generator, -0.5f, 0.5f);
    fill_uniform(in.g, generator, -0.10f, -0.005f);
    fill_uniform(in.beta, generator, 0.05f, 0.95f);
    fill_uniform(in.state, generator, -0.02f, 0.02f);

    if (test_case.near_zero_qk) {
        for (float& value : in.q) { value *= 1.0e-4f; }
        for (float& value : in.k) { value *= 1.0e-4f; }
    } else if (!test_case.normalize_qk) {
        // Raw-Q/K mode still receives a stable, entirely valid public input. This host-side
        // generation choice is not part of the oracle.
        normalize_rows(in.q, kStateDim);
        normalize_rows(in.k, kStateDim);
    }

    round_to_bf16(in.q);
    round_to_bf16(in.k);
    round_to_bf16(in.v);
    switch (pattern) {
    case InputPattern::Ordinary:
        break;
    case InputPattern::WeakDecay:
        std::fill(in.g.begin(), in.g.end(), -1.0e-6F);
        break;
    case InputPattern::ZeroDecay:
        std::fill(in.g.begin(), in.g.end(), 0.0F);
        break;
    case InputPattern::SmallBeta:
        std::fill(in.g.begin(), in.g.end(), 0.0F);
        std::fill(in.beta.begin(), in.beta.end(), 0.002F);
        break;
    case InputPattern::StrongDecay:
        std::fill(in.g.begin(), in.g.end(), -80.0F);
        break;
    case InputPattern::NearCollinear: {
        std::fill(in.g.begin(), in.g.end(), 0.0F);
        std::fill(in.beta.begin(), in.beta.end(), 0.98F);
        for (float& value : in.state) value *= 50.0F;
        const std::vector<float> base(in.k.begin(), in.k.begin() + test_case.qk_heads * kStateDim);
        for (int t = 0; t < test_case.tokens; ++t) {
            for (int qh = 0; qh < test_case.qk_heads; ++qh) {
                for (int d = 0; d < kStateDim; ++d) {
                    const auto offset = (t * test_case.qk_heads + qh) * kStateDim + d;
                    in.k[offset]      = base[qh * kStateDim + d] + 0.002F * in.k[offset];
                }
            }
        }
        round_to_bf16(in.k);
        // Make V close to the prediction from the initial state. This stresses cancellation
        // in the update; it does not change the independent mathematical oracle.
        for (int t = 0; t < test_case.tokens; ++t) {
            for (int h = 0; h < test_case.value_heads; ++h) {
                const int qh      = h / (test_case.value_heads / test_case.qk_heads);
                const auto offset = (t * test_case.qk_heads + qh) * kStateDim;
                double sum        = 1.0e-6;
                for (int d = 0; d < kStateDim; ++d)
                    sum += double(in.k[offset + d]) * in.k[offset + d];
                const double inv = test_case.normalize_qk ? 1.0 / std::sqrt(sum) : 1.0;
                for (int row = 0; row < kStateDim; ++row) {
                    double prediction = 0.0;
                    for (int d = 0; d < kStateDim; ++d)
                        prediction += double(in.state[(h * kStateDim + row) * kStateDim + d]) *
                                      in.k[offset + d] * inv;
                    in.v[(t * test_case.value_heads + h) * kStateDim + row] =
                        static_cast<float>(prediction);
                }
            }
        }
        round_to_bf16(in.v);
        break;
    }
    case InputPattern::ZeroState:
        std::fill(in.state.begin(), in.state.end(), 0.0F);
        break;
    case InputPattern::ZeroQuery:
        std::fill(in.q.begin(), in.q.end(), 0.0F);
        break;
    case InputPattern::ZeroSignal:
        std::fill(in.state.begin(), in.state.end(), 0.0F);
        std::fill(in.v.begin(), in.v.end(), 0.0F);
        break;
    case InputPattern::ZeroBeta:
        std::fill(in.g.begin(), in.g.end(), 0.0F);
        std::fill(in.beta.begin(), in.beta.end(), 0.0F);
        break;
    case InputPattern::UnitBeta:
        std::fill(in.g.begin(), in.g.end(), 0.0F);
        std::fill(in.beta.begin(), in.beta.end(), 1.0F);
        break;
    }
    return in;
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

std::vector<double> doubles(const std::vector<float>& values) {
    return std::vector<double>(values.begin(), values.end());
}

template <typename T>
int verify_exact(const std::string& label, const std::vector<T>& got,
                 const std::vector<T>& expected) {
    return ninferno::test::verify_exact(label.c_str(), got, expected);
}

struct WorstError {
    double value = 0.0;
    std::string label;

    void include(double candidate, const std::string& name) {
        if (label.empty() || candidate > value) {
            value = candidate;
            label = name;
        }
    }
};

struct ProfileSummary {
    std::size_t heads_checked = 0;
    WorstError relative_l2;
    WorstError gross_ratio;
};

std::array<std::array<ProfileSummary, 2>, kCriteria.size()> summaries;

int verify_heads(const std::string& label, std::span<const double> got,
                 std::span<const double> expected, int value_heads, int tokens,
                 PrecisionProfile profile, bool state) {
    const auto profile_index = static_cast<std::size_t>(profile);
    const auto& criteria     = kCriteria[profile_index];
    const auto& criterion    = state ? criteria.state : criteria.out;
    const std::size_t head_size =
        static_cast<std::size_t>(kStateDim) * (state ? kStateDim : tokens);
    if (got.size() != head_size * value_heads || got.size() != expected.size()) {
        throw std::logic_error("GDN per-head comparison shape mismatch");
    }
    std::vector<double> head_got(head_size), head_ref(head_size);
    int failures = 0;
    for (int h = 0; h < value_heads; ++h) {
        if (state) {
            std::copy_n(got.data() + h * head_size, head_size, head_got.data());
            std::copy_n(expected.data() + h * head_size, head_size, head_ref.data());
        } else {
            for (int t = 0; t < tokens; ++t) {
                const auto source = (static_cast<std::size_t>(t) * value_heads + h) * kStateDim;
                std::copy_n(got.data() + source, kStateDim, head_got.data() + t * kStateDim);
                std::copy_n(expected.data() + source, kStateDim, head_ref.data() + t * kStateDim);
            }
        }
        const std::string head_label = label + " head=" + std::to_string(h);
        const auto stats = compute_reduction_stats(head_got.data(), head_ref.data(), head_size);
        const double gross_limit = gross_error_limit(stats, criterion);
        auto& summary            = summaries[profile_index][state ? 1 : 0];
        ++summary.heads_checked;
        summary.relative_l2.include(stats.relative_l2, head_label);
        summary.gross_ratio.include(stats.maximum_absolute_error / gross_limit, head_label);
        report_reduction_stats(head_label, head_size, stats, criterion);
        if (!reduction_passes(stats, head_size, criterion)) {
            std::cerr << head_label << ": " << criteria.name << " rel_l2=" << stats.relative_l2
                      << " limit=" << criterion.relative_l2
                      << " max_abs=" << stats.maximum_absolute_error
                      << " gross_limit=" << gross_limit << " non_finite=" << stats.first_non_finite
                      << '\n';
            ++failures;
        }
    }
    return failures;
}

void print_summaries() {
    for (std::size_t p = 0; p < kCriteria.size(); ++p) {
        for (int state = 0; state < 2; ++state) {
            const auto& summary   = summaries[p][state];
            const auto& criterion = state ? kCriteria[p].state : kCriteria[p].out;
            std::cout << "GDN_PROFILE profile=" << kCriteria[p].name
                      << " kind=" << (state ? "state" : "out")
                      << " heads_checked=" << summary.heads_checked << std::setprecision(10)
                      << " max_rel_l2=" << summary.relative_l2.value
                      << " rel_l2_limit=" << criterion.relative_l2
                      << " max_gross_ratio=" << summary.gross_ratio.value
                      << " l2_case=" << summary.relative_l2.label
                      << " gross_case=" << summary.gross_ratio.label << '\n';
        }
    }
}

std::vector<double> read_f32(const void* device, std::size_t count) {
    return doubles(from_device<float>(device, count));
}

int verify_common_inputs_unchanged(const std::string& label, const gdn_ref::Inputs& in,
                                   const DeviceBuffer& q, const DeviceBuffer& k,
                                   const DeviceBuffer& v, const DeviceBuffer& g,
                                   const DeviceBuffer& beta) {
    int failures = 0;
    failures += verify_exact(label + " q unchanged", from_device<std::uint16_t>(q, in.q.size()),
                             bf16_bits(in.q));
    failures += verify_exact(label + " k unchanged", from_device<std::uint16_t>(k, in.k.size()),
                             bf16_bits(in.k));
    failures += verify_exact(label + " v unchanged", from_device<std::uint16_t>(v, in.v.size()),
                             bf16_bits(in.v));
    failures += verify_exact(label + " g unchanged", from_device<float>(g, in.g.size()), in.g);
    failures +=
        verify_exact(label + " beta unchanged", from_device<float>(beta, in.beta.size()), in.beta);
    return failures;
}

struct DeviceInputs {
    explicit DeviceInputs(const gdn_ref::Inputs& in)
        : q(to_device_bf16(in.q)), k(to_device_bf16(in.k)), v(to_device_bf16(in.v)),
          g(to_device_f32(in.g)), beta(to_device_f32(in.beta)) {}

    DeviceBuffer q;
    DeviceBuffer k;
    DeviceBuffer v;
    DeviceBuffer g;
    DeviceBuffer beta;
};

gdn_ref::Result reference_prefix(const gdn_ref::Inputs& in, int tokens, float scale,
                                 bool normalize_qk) {
    if (tokens == in.tokens) return gdn_ref::evaluate(in, scale, normalize_qk);
    gdn_ref::Inputs prefix;
    prefix.head_dim    = in.head_dim;
    prefix.qk_heads    = in.qk_heads;
    prefix.value_heads = in.value_heads;
    prefix.tokens      = tokens;
    prefix.q.assign(in.q.begin(), in.q.begin() + tokens * in.qk_heads * kStateDim);
    prefix.k.assign(in.k.begin(), in.k.begin() + tokens * in.qk_heads * kStateDim);
    prefix.v.assign(in.v.begin(), in.v.begin() + tokens * in.value_heads * kStateDim);
    prefix.g.assign(in.g.begin(), in.g.begin() + tokens * in.value_heads);
    prefix.beta.assign(in.beta.begin(), in.beta.begin() + tokens * in.value_heads);
    prefix.state = in.state;
    // Re-evaluate a few logical prefixes from the original public state. Neither GPU state nor
    // a cast of an earlier FP64 result is fed back into the oracle at a call boundary.
    return gdn_ref::evaluate(prefix, scale, normalize_qk);
}

int run_case(const Case& test_case, std::uint32_t seed,
             InputPattern pattern = InputPattern::Ordinary, bool inplace = false,
             std::vector<int> partitions = {}) {
    const gdn_ref::Inputs in = make_inputs(test_case, seed, pattern);
    if (partitions.empty()) partitions.push_back(test_case.tokens);
    if (std::accumulate(partitions.begin(), partitions.end(), 0) != test_case.tokens ||
        *std::min_element(partitions.begin(), partitions.end()) <= 0) {
        throw std::logic_error("invalid GDN continuation partition");
    }
    const std::string label =
        std::string(test_case.name) + " H=" + std::to_string(test_case.qk_heads) + "/" +
        std::to_string(test_case.value_heads) + " T=" + std::to_string(test_case.tokens) +
        (test_case.normalize_qk ? " normalized" : " raw") +
        (inplace ? " inplace" : " distinct-state");
    std::cout << "GDN_CASE " << label << " calls=" << partitions.size() << std::endl;
    const float scale = 1.0F / std::sqrt(static_cast<float>(kStateDim));
    DeviceInputs device(in);
    GuardedDeviceBuffer state_a(in.state.size() * sizeof(float));
    GuardedDeviceBuffer state_b(in.state.size() * sizeof(float));
    GuardedDeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
    state_a.copy_from_host(in.state.data(), state_a.bytes());
    out.fill(0xff);
    Tensor q(device.q.p, DType::BF16, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor k(device.k.p, DType::BF16, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor v(device.v.p, DType::BF16, {kStateDim, test_case.value_heads, test_case.tokens});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor output(out.data(), DType::BF16, {kStateDim, test_case.value_heads, test_case.tokens});

    const int maximum_call     = *std::max_element(partitions.begin(), partitions.end());
    const auto workspace_bytes = ops::gated_delta_net_workspace_capacity_bytes(
        test_case.qk_heads, test_case.value_heads, 1, maximum_call);
    GuardedDeviceBuffer scratch(std::max<std::size_t>(workspace_bytes, 256));
    scratch.fill(0xff);
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    DeviceContext context;
    const auto device_execution = execution(context.stream);

    GuardedDeviceBuffer* current = &state_a;
    int failures                 = 0;
    int begin                    = 0;
    bool consumed_chunked        = false;
    for (int length : partitions) {
        auto* destination = inplace ? current : (current == &state_a ? &state_b : &state_a);
        std::vector<float> source_before;
        if (!inplace) {
            source_before = from_device<float>(current->data(), in.state.size());
            destination->fill(0xff);
        }
        Tensor input_state(current->data(), DType::FP32,
                           {kStateDim, kStateDim, test_case.value_heads});
        Tensor output_state(destination->data(), DType::FP32,
                            {kStateDim, kStateDim, test_case.value_heads});
        Tensor qs = q.slice(2, begin, length), ks = k.slice(2, begin, length);
        Tensor vs = v.slice(2, begin, length), gs = g.slice(1, begin, length);
        Tensor bs = beta.slice(1, begin, length), os = output.slice(2, begin, length);
        if (inplace) {
            ops::gated_delta_net(qs, ks, vs, gs, bs, scale, test_case.normalize_qk, workspace,
                                 output_state, os, device_execution);
        } else {
            ops::gated_delta_net(qs, ks, vs, gs, bs, scale, test_case.normalize_qk, workspace,
                                 input_state, output_state, os, device_execution);
        }
        cuda_synchronize();
        begin += length;
        consumed_chunked |=
            prefill_profile(length, test_case.normalize_qk) != PrecisionProfile::Recurrent;
        // A recurrent suffix inherits earlier chunked error. Check the complete prefix against
        // the sequence's arithmetic profile; do not reset its error by seeding the oracle with
        // the GPU's intermediate state.
        const auto profile           = consumed_chunked
                                           ? prefill_profile(test_case.tokens, test_case.normalize_qk)
                                           : PrecisionProfile::Recurrent;
        const std::string checkpoint = label + " prefix=" + std::to_string(begin);
        const auto ref               = reference_prefix(in, begin, scale, test_case.normalize_qk);
        const auto output_count =
            static_cast<std::size_t>(begin) * test_case.value_heads * kStateDim;
        const auto got_output = from_device_bf16(out.data(), output_count);
        const auto got_state  = read_f32(destination->data(), in.state.size());
        failures += verify_heads(checkpoint + " out", got_output, ref.out, test_case.value_heads,
                                 begin, profile, false);
        if (partitions.size() > 1) {
            const auto offset =
                static_cast<std::size_t>(begin - length) * test_case.value_heads * kStateDim;
            failures += verify_heads(checkpoint + " current out",
                                     std::span<const double>(got_output).subspan(offset),
                                     std::span<const double>(ref.out).subspan(offset),
                                     test_case.value_heads, length, profile, false);
        }
        failures += verify_heads(checkpoint + " state", got_state, ref.final_state,
                                 test_case.value_heads, 1, profile, true);
        if (pattern == InputPattern::ZeroQuery || pattern == InputPattern::ZeroSignal) {
            failures += verify_exact(checkpoint + " exact zero output", got_output,
                                     std::vector<double>(output_count, 0.0));
        }
        if (pattern == InputPattern::ZeroSignal) {
            failures += verify_exact(checkpoint + " exact zero state", got_state,
                                     std::vector<double>(in.state.size(), 0.0));
        }
        if (pattern == InputPattern::ZeroBeta) {
            failures += verify_exact(checkpoint + " identity state", got_state, doubles(in.state));
        }
        if (!inplace) {
            failures +=
                verify_exact(checkpoint + " source state unchanged",
                             from_device<float>(current->data(), in.state.size()), source_before);
        }
        if (output_count < in.v.size()) {
            const auto* suffix = static_cast<const std::uint16_t*>(out.data()) + output_count;
            failures +=
                verify_exact(checkpoint + " unconsumed output unchanged",
                             from_device<std::uint16_t>(suffix, in.v.size() - output_count),
                             std::vector<std::uint16_t>(in.v.size() - output_count, 0xffffU));
        }
        failures += state_a.verify_guards(checkpoint + " state-a");
        failures += state_b.verify_guards(checkpoint + " state-b");
        failures += out.verify_guards(checkpoint + " out");
        failures += scratch.verify_guards(checkpoint + " workspace");
        if (workspace.used() != 0) {
            std::cerr << checkpoint << ": workspace was not released\n";
            ++failures;
        }
        current = destination;
    }
    failures += verify_common_inputs_unchanged(label, in, device.q, device.k, device.v, device.g,
                                               device.beta);
    if (workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int batch_update_case(const Case& test_case, const std::vector<int>& source_slots,
                      const std::vector<int>& destination_slots, int slots, std::uint32_t seed) {
    if (test_case.tokens != 1) { throw std::logic_error("batch_update_case requires W=1"); }
    if (source_slots.size() != destination_slots.size()) {
        throw std::logic_error("batch_update_case selector sizes differ");
    }
    const int batch   = static_cast<int>(source_slots.size());
    const int width   = 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    const std::size_t qk_row_size =
        static_cast<std::size_t>(kStateDim * test_case.qk_heads * width);
    const std::size_t value_row_size =
        static_cast<std::size_t>(kStateDim * test_case.value_heads * width);
    const std::size_t gate_row_size = static_cast<std::size_t>(test_case.value_heads * width);
    const std::size_t state_size =
        static_cast<std::size_t>(kStateDim * kStateDim * test_case.value_heads);

    gdn_ref::Inputs aggregate;
    aggregate.head_dim    = kStateDim;
    aggregate.qk_heads    = test_case.qk_heads;
    aggregate.value_heads = test_case.value_heads;
    aggregate.tokens      = static_cast<std::int64_t>(width) * batch;
    aggregate.q.reserve(qk_row_size * static_cast<std::size_t>(batch));
    aggregate.k.reserve(qk_row_size * static_cast<std::size_t>(batch));
    aggregate.v.reserve(value_row_size * static_cast<std::size_t>(batch));
    aggregate.g.reserve(gate_row_size * static_cast<std::size_t>(batch));
    aggregate.beta.reserve(gate_row_size * static_cast<std::size_t>(batch));

    std::vector<gdn_ref::Inputs> rows;
    rows.reserve(static_cast<std::size_t>(batch));
    std::vector<float> initial_states(state_size * static_cast<std::size_t>(slots), 0.125f);
    for (int row = 0; row < batch; ++row) {
        gdn_ref::Inputs input =
            make_inputs(test_case, seed + static_cast<std::uint32_t>(row) * 97U);
        aggregate.q.insert(aggregate.q.end(), input.q.begin(), input.q.end());
        aggregate.k.insert(aggregate.k.end(), input.k.begin(), input.k.end());
        aggregate.v.insert(aggregate.v.end(), input.v.begin(), input.v.end());
        aggregate.g.insert(aggregate.g.end(), input.g.begin(), input.g.end());
        aggregate.beta.insert(aggregate.beta.end(), input.beta.begin(), input.beta.end());
        std::copy(input.state.begin(), input.state.end(),
                  initial_states.begin() +
                      static_cast<std::size_t>(source_slots[static_cast<std::size_t>(row)]) *
                          state_size);
        rows.push_back(std::move(input));
    }

    std::vector<gdn_ref::Result> references;
    references.reserve(static_cast<std::size_t>(batch));
    std::vector<bool> written_slots(static_cast<std::size_t>(slots), false);
    for (int row = 0; row < batch; ++row) {
        gdn_ref::Result reference =
            gdn_ref::evaluate(rows[static_cast<std::size_t>(row)], static_cast<double>(scale),
                              test_case.normalize_qk);
        written_slots[static_cast<std::size_t>(destination_slots[static_cast<std::size_t>(row)])] =
            true;
        references.push_back(std::move(reference));
    }

    DeviceInputs device(aggregate);
    GuardedDeviceBuffer states(initial_states.size() * sizeof(float));
    GuardedDeviceBuffer out(aggregate.v.size() * sizeof(std::uint16_t));
    states.copy_from_host(initial_states.data(), states.bytes());
    out.fill(0xff);
    DeviceBuffer device_source_slots      = to_device(source_slots);
    DeviceBuffer device_destination_slots = to_device(destination_slots);

    Tensor q(device.q.p, DType::BF16, {kStateDim, test_case.qk_heads, width, batch});
    Tensor k(device.k.p, DType::BF16, {kStateDim, test_case.qk_heads, width, batch});
    Tensor v(device.v.p, DType::BF16, {kStateDim, test_case.value_heads, width, batch});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, width, batch});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, width, batch});
    Tensor states_tensor(states.data(), DType::FP32,
                         {kStateDim, kStateDim, test_case.value_heads, slots});
    Tensor source_slots_tensor(device_source_slots.p, DType::I32, {batch});
    Tensor destination_slots_tensor(device_destination_slots.p, DType::I32, {batch});
    Tensor out_tensor(out.data(), DType::BF16, {kStateDim, test_case.value_heads, width, batch});
    ops::gated_delta_net_batch_update(q, k, v, g, beta, scale, test_case.normalize_qk,
                                      states_tensor, source_slots_tensor, destination_slots_tensor,
                                      out_tensor, nullptr);
    cuda_synchronize();

    const std::string label =
        std::string(test_case.name) + " batch update B=" + std::to_string(batch);
    int failures                         = 0;
    const std::vector<double> got_output = from_device_bf16(out.data(), aggregate.v.size());
    const std::vector<float> got_states  = from_device<float>(states.data(), initial_states.size());
    for (int row = 0; row < batch; ++row) {
        const auto row_label = label + " row=" + std::to_string(row);
        failures += verify_heads(
            row_label + " out",
            std::span<const double>(got_output).subspan(row * value_row_size, value_row_size),
            references[static_cast<std::size_t>(row)].out, test_case.value_heads, 1,
            PrecisionProfile::Recurrent, false);
        const std::size_t begin =
            static_cast<std::size_t>(destination_slots[static_cast<std::size_t>(row)]) * state_size;
        failures +=
            verify_heads(row_label + " state",
                         doubles(std::vector<float>(got_states.begin() + begin,
                                                    got_states.begin() + begin + state_size)),
                         references[static_cast<std::size_t>(row)].final_state,
                         test_case.value_heads, 1, PrecisionProfile::Recurrent, true);
    }
    for (int slot = 0; slot < slots; ++slot) {
        if (written_slots[static_cast<std::size_t>(slot)]) continue;
        const std::size_t begin = static_cast<std::size_t>(slot) * state_size;
        failures += verify_exact(
            label + " untouched slot " + std::to_string(slot),
            std::vector<float>(got_states.begin() + begin, got_states.begin() + begin + state_size),
            std::vector<float>(initial_states.begin() + begin,
                               initial_states.begin() + begin + state_size));
    }
    failures +=
        verify_exact(label + " source selectors unchanged",
                     from_device_i32(device_source_slots, source_slots.size()), source_slots);
    failures += verify_exact(label + " destination selectors unchanged",
                             from_device_i32(device_destination_slots, destination_slots.size()),
                             destination_slots);
    failures += states.verify_guards((label + " states").c_str());
    failures += out.verify_guards((label + " out").c_str());
    failures += verify_common_inputs_unchanged(label, aggregate, device.q, device.k, device.v,
                                               device.g, device.beta);
    return failures;
}

int contract_rejection_cases() {
    DeviceBuffer q_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    DeviceBuffer k_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    DeviceBuffer v_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    DeviceBuffer g_buffer(8 * sizeof(float));
    DeviceBuffer beta_buffer(8 * sizeof(float));
    DeviceBuffer state_buffer(kStateDim * kStateDim * 8 * sizeof(float));
    DeviceBuffer out_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    WorkspaceArena workspace(256);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kStateDim));

    DeviceContext context;
    auto is_rejected = [&](int activation_dim, int state_dim, int qk_heads, int value_heads) {
        Tensor q(q_buffer.p, DType::BF16, {activation_dim, qk_heads, 1});
        Tensor k(k_buffer.p, DType::BF16, {activation_dim, qk_heads, 1});
        Tensor v(v_buffer.p, DType::BF16, {activation_dim, value_heads, 1});
        Tensor g(g_buffer.p, DType::FP32, {value_heads, 1});
        Tensor beta(beta_buffer.p, DType::FP32, {value_heads, 1});
        Tensor state(state_buffer.p, DType::FP32, {state_dim, state_dim, value_heads});
        Tensor out(out_buffer.p, DType::BF16, {activation_dim, value_heads, 1});
        try {
            ops::gated_delta_net(q, k, v, g, beta, scale, true, workspace, state, out,
                                 execution(context.stream));
        } catch (const std::invalid_argument&) { return true; }
        cuda_synchronize();
        return false;
    };

    int failures = 0;
    if (!is_rejected(64, kStateDim, 4, 8)) {
        std::cerr << "gated_delta_net accepted Q/K/V head dimension 64\n";
        ++failures;
    }
    if (!is_rejected(kStateDim, 64, 4, 8)) {
        std::cerr << "gated_delta_net accepted state dimension 64\n";
        ++failures;
    }
    if (!is_rejected(kStateDim, kStateDim, 4, 6)) {
        std::cerr << "gated_delta_net accepted a non-divisible head map\n";
        ++failures;
    }
    return failures;
}

// A BF16 or FP16 state (RecurrentStateStorage::BF16 / FP16) runs the same recurrence in FP32
// registers and rounds the state to the storage at every chunk end of a prefill call and when it
// stores it. All arms start from the same BF16-representable
// state and take the same calls: chunked prefill calls, then width-one decode steps through the
// batch update, whose rounding carries from step to step. Outputs and the final state stay within
// a relative L2 of 2e-2 of the FP32 arm (a BF16 store alone is 2^-9 relative, an FP16 one 2^-12).
double relative_l2(std::span<const double> got, std::span<const double> want) {
    double error = 0.0;
    double norm  = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = got[i] - want[i];
        error += d * d;
        norm += want[i] * want[i];
    }
    return norm > 0.0 ? std::sqrt(error / norm) : std::sqrt(error);
}

float round_to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16) & 1U);
    bits &= 0xffff0000U;
    float out = 0.0F;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

DeviceBuffer to_device_f16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        const __half h = __float2half_rn(values[i]);
        std::memcpy(&bits[i], &h, sizeof(bits[i]));
    }
    return to_device(bits);
}

std::vector<double> from_device_f16(const void* device, std::size_t n) {
    const std::vector<std::uint16_t> bits = from_device<std::uint16_t>(device, n);
    std::vector<double> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        __half h;
        std::memcpy(&h, &bits[i], sizeof(h));
        out[i] = static_cast<double>(__half2float(h));
    }
    return out;
}

int bf16_state_case(const Case& test_case, std::uint32_t seed, const std::vector<int>& prefill,
                    int decode_steps) {
    Case whole         = test_case;
    whole.tokens       = std::accumulate(prefill.begin(), prefill.end(), 0) + decode_steps;
    gdn_ref::Inputs in = make_inputs(whole, seed);
    for (float& value : in.state) { value = round_to_bf16(value); }
    const std::string label = std::string(test_case.name) +
                              " bf16 state T=" + std::to_string(whole.tokens) +
                              " decode=" + std::to_string(decode_steps);
    std::cout << "GDN_CASE " << label << std::endl;
    const float scale = 1.0F / std::sqrt(static_cast<float>(kStateDim));
    DeviceInputs device(in);
    DeviceBuffer state32 = to_device_f32(in.state);
    DeviceBuffer state16 = to_device_bf16(in.state);
    DeviceBuffer stateh  = to_device_f16(in.state);
    DeviceBuffer out32(in.v.size() * sizeof(std::uint16_t));
    DeviceBuffer out16(in.v.size() * sizeof(std::uint16_t));
    DeviceBuffer outh(in.v.size() * sizeof(std::uint16_t));
    DeviceBuffer slot = to_device(std::vector<int>{0});
    const int qk = whole.qk_heads, vh = whole.value_heads;
    Tensor q(device.q.p, DType::BF16, {kStateDim, qk, whole.tokens});
    Tensor k(device.k.p, DType::BF16, {kStateDim, qk, whole.tokens});
    Tensor v(device.v.p, DType::BF16, {kStateDim, vh, whole.tokens});
    Tensor g(device.g.p, DType::FP32, {vh, whole.tokens});
    Tensor beta(device.beta.p, DType::FP32, {vh, whole.tokens});
    Tensor slots(slot.p, DType::I32, {1});
    const int widest = *std::max_element(prefill.begin(), prefill.end());
    GuardedDeviceBuffer scratch(std::max<std::size_t>(
        ops::gated_delta_net_workspace_capacity_bytes(qk, vh, 1, widest), 256));
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    DeviceContext context;
    const auto device_execution = execution(context.stream);

    for (const DType dtype : {DType::FP32, DType::BF16, DType::FP16}) {
        void* state_data = dtype == DType::FP32 ? state32.p
                           : dtype == DType::BF16 ? state16.p
                                                  : stateh.p;
        void* out_data = dtype == DType::FP32 ? out32.p : dtype == DType::BF16 ? out16.p : outh.p;
        Tensor state(state_data, dtype, {kStateDim, kStateDim, vh});
        Tensor output(out_data, DType::BF16, {kStateDim, vh, whole.tokens});
        int begin = 0;
        for (const int length : prefill) {
            Tensor os = output.slice(2, begin, length);
            ops::gated_delta_net(q.slice(2, begin, length), k.slice(2, begin, length),
                                 v.slice(2, begin, length), g.slice(1, begin, length),
                                 beta.slice(1, begin, length), scale, test_case.normalize_qk,
                                 workspace, state, os, device_execution);
            begin += length;
        }
        Tensor pool = state.view({kStateDim, kStateDim, vh, 1});
        for (int step = 0; step < decode_steps; ++step, ++begin) {
            Tensor os = output.slice(2, begin, 1).view({kStateDim, vh, 1, 1});
            ops::gated_delta_net_batch_update(
                q.slice(2, begin, 1).view({kStateDim, qk, 1, 1}),
                k.slice(2, begin, 1).view({kStateDim, qk, 1, 1}),
                v.slice(2, begin, 1).view({kStateDim, vh, 1, 1}),
                g.slice(1, begin, 1).view({vh, 1, 1}), beta.slice(1, begin, 1).view({vh, 1, 1}),
                scale, test_case.normalize_qk, pool, slots, slots, os, context.stream);
        }
        cuda_synchronize();
    }

    const auto out_fp32      = from_device_bf16(out32.p, in.v.size());
    const auto out_bf16      = from_device_bf16(out16.p, in.v.size());
    const auto state_fp32    = read_f32(state32.p, in.state.size());
    const auto state_bf16    = from_device_bf16(state16.p, in.state.size());
    const double out_error   = relative_l2(out_bf16, out_fp32);
    const double state_error = relative_l2(state_bf16, state_fp32);
    const auto out_f16         = from_device_bf16(outh.p, in.v.size());
    const auto state_f16       = from_device_f16(stateh.p, in.state.size());
    const double out_error_h   = relative_l2(out_f16, out_fp32);
    const double state_error_h = relative_l2(state_f16, state_fp32);
    std::cout << "GDN_BF16_STATE " << label << " out_rel_l2=" << out_error
              << " state_rel_l2=" << state_error << '\n';
    std::cout << "GDN_F16_STATE " << label << " out_rel_l2=" << out_error_h
              << " state_rel_l2=" << state_error_h << '\n';
    int failures = 0;
    if (!(out_error < 2.0e-2) || !(state_error < 2.0e-2)) {
        std::cerr << label << ": BF16 state drifted from the FP32 state (out " << out_error
                  << ", state " << state_error << ")\n";
        ++failures;
    }
    if (!(out_error_h < 2.0e-2) || !(state_error_h < 2.0e-2)) {
        std::cerr << label << ": FP16 state drifted from the FP32 state (out " << out_error_h
                  << ", state " << state_error_h << ")\n";
        ++failures;
    }
    return failures;
}

// The last token reads the first chunk's FP16 state. A one-hot key at
// token zero and no further updates leave both signs outside FP16 range
// until the chunk boundary. BF16 rounds +/-65504 back to +/-65536.
int prompt_rows_case() {
    const ops::ScopedPrefillRoutes prefill;
    constexpr int n = 28, width = 128 * 128 * 32;
    const auto in = make_inputs({"prompt rows", 16, 32, n, true}, 421u);
    DeviceInputs d(in);
    DeviceContext context;
    auto exec = execution(context.stream);
    if (exec.multiprocessor_count < 128 || exec.multiprocessor_count >= 256) return 0;
    DeviceBuffer a(in.v.size() * 2), b(in.v.size() * 2);
    Tensor q(d.q.p, DType::BF16, {128, 16, n}), k(d.k.p, DType::BF16, {128, 16, n});
    Tensor v(d.v.p, DType::BF16, {128, 32, n}), g(d.g.p, DType::FP32, {32, n}),
        beta(d.beta.p, DType::FP32, {32, n});
    Tensor ref(a.p, DType::BF16, {128, 32, n}), joined(b.p, DType::BF16, {128, 32, n});
    DeviceBuffer src = to_device_f32(in.state), sa(width * 4 * sizeof(float)),
                 sb(width * 4 * sizeof(float));
    const Tensor source(src.p, DType::FP32, {128, 128, 32});
    Tensor dst_a(sa.p, DType::FP32, {128, 128, 32, 4}), dst_b(sb.p, DType::FP32, {128, 128, 32, 4});
    const float scale = 1.f / std::sqrt(128.f);
    WorkspaceArena ws(ops::gated_delta_net_workspace_capacity_bytes(16, 32, 1, 4 * 16));
    ops::GdnPrompt rows[4]{};
    int j = 0, at = 0;
    for (int count : {1, 8, 3, 16}) {
        auto out   = ref.slice(2, at, count);
        auto state = dst_a.slice(3, j, 1);
        ops::gated_delta_net(q.slice(2, at, count), k.slice(2, at, count), v.slice(2, at, count),
                             g.slice(1, at, count), beta.slice(1, at, count), scale, true, ws,
                             source, state, out, exec);
        at += count;
        rows[j] = {source, dst_b.slice(3, j, 1), at};
        ++j;
    }
    const auto launch = [&] {
        return ops::try_gated_delta_net_prompts(q, k, v, g, beta, scale, rows, ws, joined, exec);
    };
    rows[2].source = rows[1].destination;
    if (launch()) return 1;
    rows[2].source = source;
    {
        const ops::ScopedInvariantRoutes invariant;
        if (launch()) return 1;
    }
    if (!launch()) return 1;
    context.synchronize();
    return from_device<float>(sa, width * 4) != from_device<float>(sb, width * 4) ||
           from_device<std::uint16_t>(a, in.v.size()) != from_device<std::uint16_t>(b, in.v.size());
}

int clipped_chunk_case() {
    constexpr int width = 17;
    auto in             = make_inputs({"clipped chunk", 1, 1, width, false}, 17720U);
    for (auto* values : {&in.q, &in.k, &in.g, &in.beta, &in.state}) {
        std::fill(values->begin(), values->end(), 0.0F);
    }
    // The output is the state by the query by 1/sqrt(128): a query of sqrt(128) reads the state
    // back.
    const float scale = 1.0F / std::sqrt(static_cast<float>(kStateDim));
    in.k[0] = in.beta[0] = 1.0F;
    in.q[16 * kStateDim] = 1.0F / scale;
    std::fill(in.v.begin(), in.v.end(), 0.0F);
    for (int i = 0; i < kStateDim; ++i) { in.v[i] = i & 1 ? -131072.0F : 131072.0F; }

    DeviceInputs device(in);
    DeviceBuffer state = to_device_f16(in.state);
    DeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
    Tensor q(device.q.p, DType::BF16, {kStateDim, 1, width});
    Tensor k(device.k.p, DType::BF16, {kStateDim, 1, width});
    Tensor v(device.v.p, DType::BF16, {kStateDim, 1, width});
    Tensor g(device.g.p, DType::FP32, {1, width});
    Tensor beta(device.beta.p, DType::FP32, {1, width});
    Tensor output(out.p, DType::BF16, {kStateDim, 1, width});
    Tensor image(state.p, DType::FP16, {kStateDim, kStateDim, 1});
    DeviceContext context;
    const ops::ScopedPrefillRoutes prefill;
    GuardedDeviceBuffer scratch(ops::gated_delta_net_workspace_capacity_bytes(1, 1, 1, width));
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    ops::gated_delta_net(q, k, v, g, beta, scale, false, workspace, image, output,
                         execution(context.stream));
    cuda_synchronize();
    const auto got = from_device_bf16(out.p, in.v.size());
    const auto end = from_device_f16(state.p, in.state.size());
    for (int i = 0; i < kStateDim; ++i) {
        const float sign = i & 1 ? -1.0F : 1.0F;
        if (got[16 * kStateDim + i] != sign * 65536.0F || end[i * kStateDim] != sign * 65504.0F) {
            std::cerr << "FP16 state overflow at chunk boundary, row " << i << '\n';
            return 1;
        }
    }
    return 0;
}

// With no decay, unit beta and one-hot keys, every step replaces
// exactly one state column. The matching query reads it back. The
// second chunk revisits all 16 columns and the last token changes
// the first one again. Give each value pair and each row distinct data.
int check_chunk_columns(int heads) {
    constexpr int qk = 16, width = 33;
    auto in = make_inputs({"chunk columns", qk, heads, width, false}, 22711U);
    for (auto* values : {&in.q, &in.k, &in.g, &in.state}) {
        std::fill(values->begin(), values->end(), 0.0F);
    }
    std::fill(in.beta.begin(), in.beta.end(), 1.0F);
    const float scale = 1.0F / std::sqrt(static_cast<float>(kStateDim));
    std::vector<double> state_ref(in.state.size()), out_ref(in.v.size());
    for (int t = 0; t < width; ++t) {
        const int col = t % 16;
        for (int h = 0; h < qk; ++h) {
            const auto i = (t * qk + h) * kStateDim + col;
            in.q[i] = in.k[i] = 1.0F;
        }
        for (int i = 0; i < heads * kStateDim; ++i) {
            const auto at                  = t * heads * kStateDim + i;
            const auto v                   = static_cast<float>((7 * t + 3 * i) % 127 - 63);
            state_ref[i * kStateDim + col] = v;
            in.v[at]                       = v;
            out_ref[at]                    = round_to_bf16(v * scale);
        }
    }
    DeviceInputs device(in);
    DeviceBuffer state = to_device_f16(in.state);
    DeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
    Tensor q(device.q.p, DType::BF16, {kStateDim, qk, width});
    Tensor k(device.k.p, DType::BF16, {kStateDim, qk, width});
    Tensor v(device.v.p, DType::BF16, {kStateDim, heads, width});
    Tensor g(device.g.p, DType::FP32, {heads, width});
    Tensor beta(device.beta.p, DType::FP32, {heads, width});
    Tensor output(out.p, DType::BF16, {kStateDim, heads, width});
    Tensor image(state.p, DType::FP16, {kStateDim, kStateDim, heads});
    DeviceContext context;
    const ops::ScopedPrefillRoutes prefill;
    GuardedDeviceBuffer scratch(ops::gated_delta_net_workspace_capacity_bytes(qk, heads, 1, width));
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    ops::gated_delta_net(q, k, v, g, beta, scale, false, workspace, image, output,
                         execution(context.stream));
    cuda_synchronize();
    if (from_device_bf16(out.p, out_ref.size()) != out_ref ||
        from_device_f16(state.p, state_ref.size()) != state_ref) {
        std::cerr << "DeltaNet chunk column order at " << heads << " heads\n";
        return 1;
    }
    return 0;
}

// A BF16 or FP16 state value as the chunked scan stores it (gated_delta_net/chunked/recurrence.cu,
// stored_value): BF16 rounded to nearest, FP16 saturated at its largest finite value first.
float round_to_state(float value, DType dtype) {
    if (dtype == DType::BF16) return round_to_bf16(value);
    return __half2float(__float2half_rn(std::clamp(value, -65504.0F, 65504.0F)));
}

// The spacing of the stored state type at `value`.
double state_ulp(float value, DType dtype) {
    const float floor_value = dtype == DType::BF16 ? 1.0e-30F : 6.103515625e-05F;
    const int exponent      = std::ilogb(std::max(std::abs(value), floor_value));
    return std::ldexp(1.0, exponent - (dtype == DType::BF16 ? 7 : 10));
}

// An independent oracle for a BF16 or FP16 state: the FP64 reference (gdn_ref.h) run chunk by
// chunk, its state rounded to the stored type after every 16-token chunk of a call, counted from
// the call's first token, and at the call's end, as the chunked scan stores it. On random inputs
// the chunked scan's FP32 arithmetic already differs from FP64 by more than the stored type's
// spacing, which hides where it rounds; so the keys are zero and the state only decays (each head
// and token its own gate, alpha = exp(g)): the scan then computes in FP32 what the oracle computes
// in FP64 to far below that spacing, and the stored state must equal the oracle's rounded one,
// while rounding at the calls' ends only, or another element's or head's value, cannot. Under
// the prefill route profile every call takes the chunked scan. The calls take the model's shapes,
// chunk-aligned and ragged widths and calls starting off the 16-token grid.
int rounded_state_oracle_case(const Case& test_case, std::uint32_t seed,
                              const std::vector<int>& calls, DType dtype) {
    Case whole         = test_case;
    whole.tokens       = std::accumulate(calls.begin(), calls.end(), 0);
    gdn_ref::Inputs in = make_inputs(whole, seed);
    for (float& value : in.state) { value = round_to_state(value, dtype); }
    // Zero keys (the state only decays) and small gates of their own per head and token.
    std::fill(in.k.begin(), in.k.end(), 0.0F);
    for (std::size_t i = 0; i < in.g.size(); ++i) {
        in.g[i] = -0.0005F - 0.0001F * static_cast<float>((i * 7) % 11);
    }
    std::string shape;
    for (const int length : calls) shape += (shape.empty() ? "" : "+") + std::to_string(length);
    const std::string label = std::string(test_case.name) +
                              (dtype == DType::BF16 ? " bf16" : " f16") +
                              " rounded-state oracle calls=" + shape;
    std::cout << "GDN_CASE " << label << std::endl;
    const float scale             = 1.0F / std::sqrt(static_cast<float>(kStateDim));
    const std::size_t qk_column   = static_cast<std::size_t>(whole.qk_heads) * kStateDim;
    const std::size_t v_column    = static_cast<std::size_t>(whole.value_heads) * kStateDim;
    const std::size_t gate_column = static_cast<std::size_t>(whole.value_heads);

    // The oracle from the initial state, rounding after every 16-token chunk of a call
    // (every_chunk) or only at each call's end.
    const auto oracle = [&](bool every_chunk) {
        std::vector<double> out(in.v.size());
        std::vector<float> state = in.state;
        int begin                = 0;
        for (const int length : calls) {
            const int step = every_chunk ? 16 : length;
            for (int first = begin; first < begin + length; first += step) {
                const int last = std::min(first + step, begin + length);
                gdn_ref::Inputs part;
                part.head_dim    = in.head_dim;
                part.qk_heads    = in.qk_heads;
                part.value_heads = in.value_heads;
                part.tokens      = last - first;
                const auto slice = [](const std::vector<float>& values, std::size_t column,
                                      int from, int to) {
                    return std::vector<float>(values.begin() + std::ptrdiff_t(column * from),
                                              values.begin() + std::ptrdiff_t(column * to));
                };
                part.q     = slice(in.q, qk_column, first, last);
                part.k     = slice(in.k, qk_column, first, last);
                part.v     = slice(in.v, v_column, first, last);
                part.g     = slice(in.g, gate_column, first, last);
                part.beta  = slice(in.beta, gate_column, first, last);
                part.state = state;
                const gdn_ref::Result result =
                    gdn_ref::evaluate(part, scale, test_case.normalize_qk);
                std::copy(result.out.begin(), result.out.end(),
                          out.begin() + std::ptrdiff_t(v_column * first));
                for (std::size_t i = 0; i < state.size(); ++i) {
                    state[i] = round_to_state(static_cast<float>(result.final_state[i]), dtype);
                }
            }
            begin += length;
        }
        return std::pair{std::move(out), std::move(state)};
    };
    const auto [chunk_out, chunk_state] = oracle(true);
    const auto [call_out, call_state]   = oracle(false);

    DeviceInputs device(in);
    DeviceBuffer state = dtype == DType::BF16 ? to_device_bf16(in.state) : to_device_f16(in.state);
    DeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
    const int qk = whole.qk_heads, vh = whole.value_heads;
    Tensor q(device.q.p, DType::BF16, {kStateDim, qk, whole.tokens});
    Tensor k(device.k.p, DType::BF16, {kStateDim, qk, whole.tokens});
    Tensor v(device.v.p, DType::BF16, {kStateDim, vh, whole.tokens});
    Tensor g(device.g.p, DType::FP32, {vh, whole.tokens});
    Tensor beta(device.beta.p, DType::FP32, {vh, whole.tokens});
    Tensor output(out.p, DType::BF16, {kStateDim, vh, whole.tokens});
    Tensor state_tensor(state.p, dtype, {kStateDim, kStateDim, vh});
    const int widest = *std::max_element(calls.begin(), calls.end());
    GuardedDeviceBuffer scratch(std::max<std::size_t>(
        ops::gated_delta_net_workspace_capacity_bytes(qk, vh, 1, widest), 256));
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    DeviceContext context;
    const auto device_execution = execution(context.stream);
    {
        const ops::ScopedPrefillRoutes prefill;
        int begin = 0;
        for (const int length : calls) {
            Tensor os = output.slice(2, begin, length);
            ops::gated_delta_net(q.slice(2, begin, length), k.slice(2, begin, length),
                                 v.slice(2, begin, length), g.slice(1, begin, length),
                                 beta.slice(1, begin, length), scale, test_case.normalize_qk,
                                 workspace, state_tensor, os, device_execution);
            begin += length;
        }
        cuda_synchronize();
    }
    const auto got_state = dtype == DType::BF16 ? from_device_bf16(state.p, in.state.size())
                                                : from_device_f16(state.p, in.state.size());
    const auto got_out   = from_device_bf16(out.p, in.v.size());

    // The share of state elements equal to an oracle's, and the largest difference in units of
    // the stored type's spacing.
    const auto agreement = [&](const std::vector<float>& want) {
        std::size_t equal = 0;
        double worst      = 0.0;
        for (std::size_t i = 0; i < want.size(); ++i) {
            const double got = got_state[i];
            if (got == static_cast<double>(want[i])) {
                ++equal;
            } else {
                worst = std::max(worst, std::abs(got - want[i]) / state_ulp(want[i], dtype));
            }
        }
        return std::pair{static_cast<double>(equal) / static_cast<double>(want.size()), worst};
    };
    const auto [chunk_equal, chunk_worst] = agreement(chunk_state);
    const auto [call_equal, call_worst]   = agreement(call_state);
    const double chunk_out_error          = relative_l2(got_out, chunk_out);
    const double call_out_error           = relative_l2(got_out, call_out);
    std::cout << "GDN_ROUNDED_STATE " << label << " chunk_oracle: equal=" << chunk_equal
              << " worst_ulps=" << chunk_worst << " out_rel_l2=" << chunk_out_error
              << " | call_oracle: equal=" << call_equal << " worst_ulps=" << call_worst
              << " out_rel_l2=" << call_out_error << '\n';
    // Measured on an RTX 5070 Ti: the per-chunk oracle matches 99.98-100 % of the elements within
    // one spacing, the per-call one 3-39 % (up to 26 spacings apart).
    int failures = 0;
    if (!(chunk_equal >= 0.999) || !(chunk_worst <= 1.0) || !(chunk_out_error < 5.0e-3)) {
        std::cerr << label << ": the stored state is not the per-chunk rounded oracle's (equal "
                  << chunk_equal << ", worst " << chunk_worst << " spacings, out "
                  << chunk_out_error << ")\n";
        ++failures;
    }
    if (!(chunk_equal - call_equal >= 0.5)) {
        std::cerr << label << ": the oracle no longer tells per-chunk from per-call rounding\n";
        ++failures;
    }
    return failures;
}

int bf16_state_contract_cases() {
    DeviceBuffer buffer(kStateDim * kStateDim * 8 * sizeof(float));
    WorkspaceArena workspace(256);
    DeviceContext context;
    const float scale = 1.0F / std::sqrt(static_cast<float>(kStateDim));
    Tensor q(buffer.p, DType::BF16, {kStateDim, 1, 1});
    Tensor v(buffer.p, DType::BF16, {kStateDim, 1, 1});
    Tensor g(buffer.p, DType::FP32, {1, 1});
    Tensor out(buffer.p, DType::BF16, {kStateDim, 1, 1});
    auto rejected = [&](DType in_dtype, DType out_dtype) {
        Tensor state_in(buffer.p, in_dtype, {kStateDim, kStateDim, 1});
        Tensor state_out(buffer.p, out_dtype, {kStateDim, kStateDim, 1});
        try {
            ops::gated_delta_net(q, q, v, g, g, scale, true, workspace, state_in, state_out, out,
                                 execution(context.stream));
        } catch (const std::invalid_argument&) { return true; }
        cuda_synchronize();
        return false;
    };
    int failures = 0;
    // An FP16 state is one dtype in and out (--state-dtype f16); mixed with another it is refused.
    if (!rejected(DType::FP16, DType::BF16) || !rejected(DType::FP32, DType::FP16)) {
        std::cerr << "gated_delta_net accepted an FP16 state with another dtype\n";
        ++failures;
    }
    if (!rejected(DType::BF16, DType::FP32)) {
        std::cerr << "gated_delta_net accepted a BF16 state in with an FP32 state out\n";
        ++failures;
    }
    return failures;
}

int gdp_decode_case(int steps) {
    constexpr int batch = 3, h = 4, d = 128, size = d * d * h;
    const float scale = 1.0F / std::sqrt(float(d));
    const std::vector<std::int32_t> slots{3, 1, 2};
    std::vector<float> pool(size * (batch + 1), 0.25F);
    auto aggregate = make_inputs({"GDP interleaved", h, h, steps * batch, true}, 21879U);
    std::vector<gdn_ref::Result> expected;
    for (int row = 0; row < batch; ++row) {
        const auto input = make_inputs({"GDP row", h, h, steps, true}, 117U + row);
        std::copy(input.state.begin(), input.state.end(), pool.begin() + size * slots[row]);
        expected.push_back(gdn_ref::evaluate(input, scale, true));
        for (int i = 0; i < steps; ++i) {
            auto place = [&](auto& to, const auto& from, int width) {
                std::copy_n(from.data() + i * width, width, to.data() + (i * batch + row) * width);
            };
            place(aggregate.q, input.q, h * d);
            place(aggregate.k, input.k, h * d);
            place(aggregate.v, input.v, h * d);
            place(aggregate.g, input.g, h);
            place(aggregate.beta, input.beta, h);
        }
    }
    DeviceInputs x(aggregate);
    auto state = to_device(pool), indices = to_device(slots);
    const int t = steps * batch;
    GuardedDeviceBuffer result(2 * h * d * t);
    result.fill(0);
    Tensor q(x.q.p, DType::BF16, {d, h, t}), k(x.k.p, DType::BF16, {d, h, t}),
        v(x.v.p, DType::BF16, {d, h, t});
    Tensor g(x.g.p, DType::FP32, {h, t}), beta(x.beta.p, DType::FP32, {h, t});
    Tensor states(state.p, DType::FP32, {d, d, h, batch + 1}),
        selector(indices.p, DType::I32, {batch});
    Tensor out(result.data(), DType::BF16, {d, h, t});
    const ops::GdpPlanes planes{q, k, v, g, beta, scale};
    if (ops::try_gdp_decode(planes, states, selector, q, nullptr)) return 1;
    const bool ok = ops::try_gdp_decode(planes, states, selector, out, nullptr);
    if (steps < 2 || steps > 8) return ok ? 1 : 0;
    if (!ok) return 1;
    cuda_synchronize();
    auto got          = from_device_bf16(out.data, h * d * t);
    const auto final  = doubles(from_device<float>(state, pool.size()));
    const auto before = (steps - 1) * batch * h * d;
    if (!std::all_of(got.begin(), got.begin() + before, [](double a) { return a == 0.0; }) ||
        !std::equal(pool.begin(), pool.begin() + size, final.begin()))
        return 1;
    int failures = 0;
    for (int r = 0; r < batch; r++) {
        failures += verify_heads("GDP decode out",
                                 std::span<const double>(got).subspan(before + r * h * d, h * d),
                                 std::span<const double>(expected[r].out).last(h * d), h, 1,
                                 PrecisionProfile::Recurrent, false);
        failures += verify_heads("GDP decode state",
                                 std::span<const double>(final).subspan(slots[r] * size, size),
                                 expected[r].final_state, h, 1, PrecisionProfile::Recurrent, true);
    }
    return failures;
}

int gdp_verify_case(int batch, int tokens, int steps, int value_dim, bool active,
                    bool advance = false) {
    constexpr int h = 3, d = 128, size = d * d * h;
    const int n = tokens * steps, t = n * batch;
    const float scale = 1.0F / std::sqrt(float(d));
    std::vector<std::int32_t> slots(batch, 1);
    auto aggregate = make_inputs({"GDP verification", h, h, t, true}, 62884U);
    std::vector<float> pool(3 * size, 0.25F);
    std::copy(aggregate.state.begin(), aggregate.state.end(), pool.begin() + size);
    DeviceInputs x(aggregate);
    auto state = to_device(pool), indices = to_device(slots);
    GuardedDeviceBuffer result(2 * h * d * t);
    result.fill(0);
    Tensor q(x.q.p, DType::BF16, {d, h, t}), k(x.k.p, DType::BF16, {d, h, t}),
        v(x.v.p, DType::BF16, {d, h, t});
    Tensor g(x.g.p, DType::FP32, {h, t}), beta(x.beta.p, DType::FP32, {h, t});
    Tensor states(state.p, DType::FP32, {d, d, h, 3}), selector(indices.p, DType::I32, {batch});
    Tensor out(result.data(), DType::BF16, {d, h, t});
    const ops::GdpPlanes planes{q, k, v, g, beta, scale};
    if (advance && ops::try_gdp_prefill(planes, states, selector, steps, q, nullptr)) return 1;
    const bool ok =
        advance ? ops::try_gdp_prefill(planes, states, selector, steps, out, nullptr)
                : ops::try_gdp_verify(planes, states, selector, steps, value_dim, out, nullptr);
    if (!active) return ok ? 1 : 0;
    if (!ok) return 1;
    cuda_synchronize();
    auto got = from_device_bf16(out.data, h * d * t);
    auto final_pool = from_device<float>(state, pool.size());
    if (!advance && final_pool != pool) return 1;
    std::vector<double> expected(h * d * t);
    for (int row = 0; row < batch; ++row) {
        auto input   = aggregate;
        input.tokens = n;
        auto cut     = [&](auto& to, const auto& from, int width) {
            to.assign(from.begin() + row * n * width, from.begin() + (row + 1) * n * width);
        };
        cut(input.q, aggregate.q, h * d);
        cut(input.k, aggregate.k, h * d);
        cut(input.v, aggregate.v, h * d);
        cut(input.g, aggregate.g, h);
        cut(input.beta, aggregate.beta, h);
        if (advance) std::copy_n(pool.begin() + size, size, input.state.begin());
        const auto ref = gdn_ref::evaluate(input, scale, true);
        if (advance) std::copy_n(ref.final_state.begin(), size, pool.begin() + size);
        for (int i = steps - 1; i < n; i += steps) {
            for (int j = 0; j < h; ++j) {
                std::copy_n(ref.out.data() + (i * h + j) * d, value_dim,
                            expected.data() + ((row * n + i) * h + j) * d);
            }
        }
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (expected[i] == 0.0 && got[i] != 0.0) return 1;
    }
    if (advance) {
        for (int i = 0; i < 3 * size; ++i)
            if ((i < size || i >= 2 * size) && pool[i] != final_pool[i]) return 1;
        if (verify_heads("GDP prefill state", doubles(final_pool), doubles(pool), 3 * h, 1,
                         PrecisionProfile::Recurrent, true))
            return 1;
    }
    return verify_heads("GDP verification", got, expected, h, t, PrecisionProfile::Recurrent,
                        false);
}

int gdp_commit_case(int t, bool in_place) {
    constexpr int h = 3, d = 128;
    const auto input    = make_inputs({"GDP commit", h, h, t, true}, 62884U + t);
    const auto expected = gdn_ref::evaluate(input, 1.0 / std::sqrt(double(d)), true);
    DeviceInputs x(input);
    auto state = to_device(input.state);
    GuardedDeviceBuffer result(input.state.size() * sizeof(float));
    Tensor k(x.k.p, DType::BF16, {d, h, t}), v(x.v.p, DType::BF16, {d, h, t});
    Tensor g(x.g.p, DType::FP32, {h, t}), beta(x.beta.p, DType::FP32, {h, t});
    Tensor source(state.p, DType::FP32, {d, d, h});
    Tensor destination(in_place ? state.p : result.data(), DType::FP32, {d, d, h});
    const bool ok = ops::try_gdp_commit(k, v, g, beta, source, destination, nullptr);
    if (t < 2 || t > 6) return ok ? 1 : 0;
    if (!ok) return 1;
    cuda_synchronize();
    if (!in_place && from_device<float>(state, input.state.size()) != input.state) return 1;
    return verify_heads("GDP committed state",
                        doubles(from_device<float>(destination.data, input.state.size())),
                        expected.final_state, h, 1, PrecisionProfile::Recurrent, true);
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;

    failures += prompt_rows_case();
    for (int n : {1, 2, 3, 4, 8, 9}) failures += gdp_decode_case(n);

    failures += gdp_verify_case(1, 2, 2, 128, true, true);
    failures += gdp_verify_case(3, 2, 3, 128, true, true);
    failures += gdp_verify_case(1, 1, 3, 128, false, true);
    failures += gdp_verify_case(2, 8, 2, 128, false, true);
    failures += gdp_verify_case(1, 2, 2, 128, true);
    failures += gdp_verify_case(3, 3, 4, 64, true);
    failures += gdp_verify_case(2, 2, 3, 56, true);
    failures += gdp_verify_case(1, 4, 4, 64, false);

    for (int t = 1; t <= 7; ++t) {
        failures += gdp_commit_case(t, true);
        failures += gdp_commit_case(t, false);
    }

    const std::size_t interval = ops::gated_delta_net_workspace_capacity_bytes(16, 48, 15, 17);
    const std::size_t witness  = ops::gated_delta_net_workspace_capacity_bytes(16, 48, 17, 17);
    if (interval != witness) {
        std::cerr << "gated_delta_net interval capacity missed the chunk boundary\n";
        ++failures;
    }
    try {
        (void)ops::gated_delta_net_workspace_capacity_bytes(16, 48, 0, 65);
        std::cerr << "gated_delta_net accepted an invalid token interval\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    try {
        (void)ops::gated_delta_net_workspace_capacity_bytes(4, 6, 1, 65);
        std::cerr << "gated_delta_net workspace accepted a non-divisible head map\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    failures += contract_rejection_cases();

    failures += run_case({"27b recurrent", 16, 48, 1, true}, 12001U, InputPattern::Ordinary, true);
    failures += run_case({"27b recurrent", 16, 48, 7, false}, 12007U);
    failures += run_case({"35b recurrent", 16, 32, 15, true}, 12015U);

    {
        const ops::ScopedInvariantRoutes invariant;
        for (bool normalize : {false, true}) {
            failures += run_case({"lane recurrence", 16, 48, 33, normalize}, 17254U,
                                 InputPattern::Ordinary, !normalize);
            failures += run_case({"lane boundaries", 16, 32, 55, normalize}, 18254U,
                                 InputPattern::Ordinary, normalize, {7, 15, 16, 17});
        }
    }

    struct Geometry {
        const char* name;
        int qk_heads, value_heads, tokens;
    };

    for (const auto geometry :
         {Geometry{"qwen-27b", 16, 48, 1025}, Geometry{"qwen-35b-a3b", 16, 32, 1025},
          Geometry{"heads-96", 96, 96, 1025}, Geometry{"heads-64", 64, 64, 1025},
          Geometry{"single-head", 1, 1, 65}, Geometry{"shared-qk", 1, 3, 65},
          Geometry{"generic-grouped-map", 5, 15, 65}}) {
        for (bool normalize : {false, true}) {
            failures += run_case({geometry.name, geometry.qk_heads, geometry.value_heads,
                                  geometry.tokens, normalize},
                                 16180U + geometry.value_heads, InputPattern::Ordinary, !normalize);
        }
    }
    for (int tokens : {15, 16, 17, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 4095, 4096}) {
        failures += run_case({"prefill boundary", 1, 3, tokens, true}, 90000U + tokens,
                             InputPattern::Ordinary, tokens % 2 != 0);
    }
    for (int tokens : {15, 16, 17}) {
        failures += run_case({"raw prefill boundary", 5, 15, tokens, false}, 91000U + tokens);
    }

    struct Stress {
        const char* name;
        InputPattern pattern;
        int tokens;
        std::uint32_t seed;
    };

    // Retain the previously observed error cases, including long weak/zero decay. The limits
    // above are fixed before qualification, shared by every geometry and every input pattern.
    for (const auto stress :
         {Stress{"weak decay", InputPattern::WeakDecay, 16385, 332211U},
          Stress{"zero decay", InputPattern::ZeroDecay, 16385, 332212U},
          Stress{"small beta", InputPattern::SmallBeta, 16385, 332213U},
          Stress{"strong decay", InputPattern::StrongDecay, 16385, 332214U},
          Stress{"near collinear", InputPattern::NearCollinear, 4097, 332215U}}) {
        failures += run_case({stress.name, 1, 3, stress.tokens, true}, stress.seed, stress.pattern);
    }
    for (const auto stress : {Stress{"raw weak decay", InputPattern::WeakDecay, 16385, 332211U},
                              Stress{"raw zero decay", InputPattern::ZeroDecay, 16385, 332212U}}) {
        failures +=
            run_case({stress.name, 1, 3, stress.tokens, false}, stress.seed, stress.pattern, true);
    }
    failures += run_case({"triangular solve", 3, 9, 47, true}, 99471U, InputPattern::NearCollinear);
    failures += run_case({"35b zero decay", 16, 32, 4097, true}, 16032U, InputPattern::ZeroDecay);
    failures +=
        run_case({"35b weak decay", 16, 32, 4097, true}, 16032U, InputPattern::WeakDecay, true);
    failures +=
        run_case({"packet write tail", 8, 32, 137, false}, 22139U, InputPattern::StrongDecay);
    failures += run_case({"27b strong tail", 16, 48, 65, true}, 12065U, InputPattern::StrongDecay);
    // The first checkpoint is the aligned T=64 prefix of the identical T=65 stress input.
    failures += run_case({"two bundles per QK", 8, 32, 513, true}, 37233U, InputPattern::WeakDecay);
    failures +=
        run_case({"six values per QK", 8, 48, 1025, false}, 32933U, InputPattern::StrongDecay);
    failures += run_case({"27b strong continuation", 16, 48, 65, true}, 12065U,
                         InputPattern::StrongDecay, true, {64, 1});

    failures += run_case({"27b prefill continuation", 16, 48, 2049, true}, 14249U,
                         InputPattern::ZeroState, false, {1024, 1024, 1});
    failures += run_case({"weak prefill continuation", 1, 3, 4097, true}, 14297U,
                         InputPattern::WeakDecay, true, {1024, 1024, 1024, 1024, 1});
    failures += run_case({"raw uneven continuation", 5, 15, 1025, false}, 14125U,
                         InputPattern::ZeroDecay, false, {15, 17, 992, 1});
    failures += run_case({"equal heads prefill", 16, 16, 385, true}, 17723U);
    failures += run_case({"near-zero normalization", 1, 3, 17, true, true}, 14017U);
    for (bool normalize : {false, true}) {
        failures += run_case({"zero query", 1, 3, 17, normalize}, 14317U, InputPattern::ZeroQuery);
        failures +=
            run_case({"zero signal", 1, 3, 17, normalize}, 14417U, InputPattern::ZeroSignal, true);
        failures += run_case({"zero beta", 1, 3, 17, normalize}, 14517U, InputPattern::ZeroBeta);
        failures +=
            run_case({"unit beta", 1, 3, 257, normalize}, 14657U, InputPattern::UnitBeta, true);
    }

    // The production decode path updates selected state-pool slots in place at width one.
    failures += batch_update_case({"27b selected-slot fused-qk-norm", 16, 48, 1, true}, {7}, {7}, 8,
                                  12101u);
    failures += batch_update_case({"35b selected-slot near-zero", 16, 32, 1, true, true}, {6}, {6},
                                  8, 12201u);
    failures += batch_update_case({"35b ordinary", 16, 32, 1, true}, {8, 9, 10, 11, 12, 13, 14, 15},
                                  {8, 9, 10, 11, 12, 13, 14, 15}, 16, 13001u);
    failures += batch_update_case({"35b mixed fork destinations", 16, 32, 1, true}, {0, 2, 4, 6},
                                  {1, 3, 5, 7}, 8, 13101u);

    failures += clipped_chunk_case();
    for (const int heads : {32, 48}) failures += check_chunk_columns(heads);
    failures += bf16_state_contract_cases();
    failures += bf16_state_case({"27b", 16, 48, 0, true}, 17001U, {1024, 1024, 17}, 64);
    failures += bf16_state_case({"35b-a3b", 16, 32, 0, true}, 17002U, {4096}, 256);
    failures += bf16_state_case({"35b-a3b raw", 16, 32, 0, false}, 17003U, {15, 17}, 32);
    for (const DType dtype : {DType::FP16, DType::BF16}) {
        failures +=
            rounded_state_oracle_case({"27b", 16, 48, 0, true}, 17101U, {1024, 1024, 17}, dtype);
        // One control per Q/K head, a final single row, and a
        // shorter subsequent update of the same state.
        failures +=
            rounded_state_oracle_case({"equal heads", 16, 16, 0, true}, 17721U, {385, 17}, dtype);
        failures += rounded_state_oracle_case({"equal heads raw", 16, 16, 0, false}, 17722U,
                                              {397, 16}, dtype);
        failures += rounded_state_oracle_case({"warp transpose", 8, 40, 0, true}, 17713U,
                                              {32, 137, 17}, dtype);
        failures += rounded_state_oracle_case({"35b-a3b", 16, 32, 0, true}, 17102U, {2048}, dtype);
        failures += rounded_state_oracle_case({"35b-a3b raw", 16, 32, 0, false}, 17103U,
                                              {15, 17, 7, 100, 33}, dtype);
    }

    print_summaries();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " gated_delta_net correctness\n";
    return failures == 0 ? 0 : 1;
}
