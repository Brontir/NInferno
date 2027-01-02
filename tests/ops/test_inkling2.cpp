// The Inkling 2 family Ops (ninferno/ops/inkling2.h) against FP64 oracles of their stated
// mathematics, evaluated from the represented (BF16 / FP32) inputs.
#include "core/device.h"
#include "core/device_class.h"
#include "ninferno/ops/inkling2.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/linear_q8_short.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/rmsnorm.h"
#include "ninferno/ops/sigmoid_mul.h"
#include "ops/generic/route_authorities.h"
#include "ops/linear/linear_registry.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

// One BF16 rounding of the result, FP32 arithmetic before it.
constexpr PointwiseCriterion kBf16Out{/*absolute*/ 2.0e-4, /*relative*/ 8.0e-3};
// The same over shares rounded to BF16: each adds at most 2^-9 of itself times a value under 2.
constexpr PointwiseCriterion kBf16Shares{/*absolute*/ 4.0e-3, /*relative*/ 8.0e-3};

std::vector<float> bf16_values(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    round_to_bf16(v);
    return v;
}

std::vector<double> rms_normed(const std::vector<float>& x, std::size_t h, std::size_t t) {
    double sq = 0;
    for (std::size_t i = 0; i < h; ++i) { sq += double(x[t * h + i]) * x[t * h + i]; }
    const double inv = 1.0 / std::sqrt(sq / double(h) + 1e-6);
    std::vector<double> out(h);
    for (std::size_t i = 0; i < h; ++i) { out[i] = x[t * h + i] * inv; }
    return out;
}

int depth_pair_case(int hidden, int tokens, int count, int queries, bool accepted) {
    const std::size_t n = std::size_t(hidden) * tokens;
    auto states         = to_device_bf16(bf16_values(6 * n, 118u, -3.0f, 3.0f));
    std::vector<float> q(7 * hidden);
    fill_uniform(q, 176u, -0.5f, 0.5f);
    auto query = to_device_f32(q);
    DeviceBuffer result(14 * n), ref(14 * n);
    const auto request = [&](int slot, int num, int outputs, int first) {
        ops::Inkling2MixRequest job;
        job.states.count = num;
        for (int i = 0; i < num; ++i) {
            job.states.data[std::size_t(i)] =
                static_cast<std::uint16_t*>(states.p) + (slot + i) * n;
        }
        job.query =
            Tensor(static_cast<float*>(query.p) + first * hidden, DType::FP32, {hidden, outputs});
        job.out.count = outputs;
        for (int i = 0; i < outputs; ++i) {
            job.out.data[std::size_t(i)] = static_cast<std::uint16_t*>(result.p) + (first + i) * n;
        }
        return job;
    };
    const auto msg = request(0, 2, 4, 0), attn = request(2, count, queries, 4);
    DeviceArena work(1U << 20);
    const bool paired = ops::try_inkling2_depth_pair(msg, attn, hidden, tokens, work, nullptr);
    if (paired != accepted || work.used() != 0) return 1;
    if (!paired) return 0;
    const auto scratch = work.alloc(
        DType::FP32,
        {static_cast<std::int32_t>(ops::inkling2_depth_mix_scratch_bytes(hidden, tokens) / 4)});
    const auto compare = [&](ops::Inkling2MixRequest job, int first) {
        for (int i = 0; i < job.out.count; ++i) {
            job.out.data[std::size_t(i)] = static_cast<std::uint16_t*>(ref.p) + (first + i) * n;
        }
        ops::inkling2_depth_mix(job.states, job.query, hidden, tokens, job.out, scratch, nullptr);
    };
    compare(msg, 0);
    compare(attn, 4);
    cuda_synchronize();
    return verify_exact("inkling2_depth_pair", from_device<std::uint16_t>(ref, (4 + queries) * n),
                        from_device<std::uint16_t>(result, (4 + queries) * n));
}

int depth_mix_case(int hidden, int tokens, int count, int queries, std::uint32_t seed) {
    std::vector<std::vector<float>> states;
    std::vector<DeviceBuffer> device_states;
    ops::Inkling2MixStates in;
    for (int s = 0; s < count; ++s) {
        states.push_back(bf16_values(std::size_t(hidden) * tokens, seed + s, -3.0f, 3.0f));
        device_states.push_back(to_device_bf16(states.back()));
        in.data[std::size_t(s)] = device_states.back().p;
    }
    in.count   = count;
    auto query = std::vector<float>(std::size_t(queries) * hidden);
    fill_uniform(query, seed + 99, -0.5f, 0.5f);
    auto device_query = to_device_f32(query);
    std::vector<DeviceBuffer> device_out;
    ops::Inkling2MixOutputs out;
    for (int r = 0; r < queries; ++r) {
        device_out.push_back(DeviceBuffer(std::size_t(hidden) * tokens * 2));
        out.data[std::size_t(r)] = device_out.back().p;
    }
    out.count = queries;
    Tensor q(device_query.p, DType::FP32, {hidden, queries});
    const std::size_t scratch_bytes = ops::inkling2_depth_mix_scratch_bytes(hidden, tokens);
    DeviceBuffer scratch(scratch_bytes);
    const Tensor scratch_t(scratch.p, DType::FP32, {static_cast<std::int32_t>(scratch_bytes / 4)});
    ops::inkling2_depth_mix(in, q, hidden, tokens, out, scratch_t, nullptr);
    cuda_synchronize();
    int failures = 0;
    // A second query forces the ordinary pitch and the original output kernel.
    // The first query must retain every BF16 bit, including its rounding points.
    if (queries == 1 && tokens <= 17) {
        const auto n = static_cast<std::size_t>(hidden) * tokens;
        auto pair    = query;
        pair.insert(pair.end(), query.begin(), query.end());
        auto dq = to_device_f32(pair);
        DeviceBuffer ref(2 * n), other(2 * n);
        ops::Inkling2MixOutputs both;
        both.count   = 2;
        both.data[0] = ref.p;
        both.data[1] = other.p;
        ops::inkling2_depth_mix(in, Tensor(dq.p, DType::FP32, {hidden, 2}), hidden, tokens, both,
                                scratch_t, nullptr);
        cuda_synchronize();
        failures += verify_exact("inkling2_depth_short", from_device<std::uint16_t>(ref.p, n),
                                 from_device<std::uint16_t>(out.data[0], n));
    }
    for (int r = 0; r < queries; ++r) {
        std::vector<double> expected(std::size_t(hidden) * tokens);
        for (int t = 0; t < tokens; ++t) {
            std::vector<std::vector<double>> normed;
            std::vector<double> score;
            for (int s = 0; s < count; ++s) {
                normed.push_back(rms_normed(states[std::size_t(s)], hidden, t));
                double dot = 0;
                for (int h = 0; h < hidden; ++h) {
                    dot += normed.back()[std::size_t(h)] * query[std::size_t(r) * hidden + h];
                }
                score.push_back(dot / std::sqrt(double(hidden)));
            }
            const double m = *std::max_element(score.begin(), score.end());
            double z       = 0;
            for (auto& s : score) { z += (s = std::exp(s - m)); }
            for (int h = 0; h < hidden; ++h) {
                double acc = 0;
                for (int s = 0; s < count; ++s) {
                    acc += score[std::size_t(s)] / z * normed[std::size_t(s)][std::size_t(h)];
                }
                expected[std::size_t(t) * hidden + h] = acc;
            }
        }
        failures += verify_pointwise("inkling2_depth_mix",
                                     from_device_bf16(device_out[std::size_t(r)], expected.size()),
                                     expected, kBf16Out);
    }
    return failures;
}

// Two calls in a row (the state carries the last three inputs from the first into the second).
// A ring of the convolutions' inputs (ops::Inkling2ConvState) on the device for `slots` sequences,
// and what it holds: each channel's inputs at the positions before `base`.
struct ConvRings {
    int channels, rows;
    std::vector<float> values;
    DeviceBuffer device;

    ConvRings(int channels_in, int rows_in, int slots, std::uint32_t seed)
        : channels(channels_in), rows(rows_in),
          values(bf16_values(std::size_t(channels) * rows * slots, seed, -1.0f, 1.0f)),
          device(to_device_bf16(values)) {}

    [[nodiscard]] ops::Inkling2ConvState state(const DeviceBuffer& positions,
                                               const DeviceBuffer* slots  = nullptr,
                                               const DeviceBuffer* stored = nullptr) const {
        return {.data        = device.p,
                .stride      = channels,
                .rows        = rows,
                .slot_stride = std::int64_t(channels) * rows,
                .slots       = slots ? static_cast<const std::int32_t*>(slots->p) : nullptr,
                .positions   = static_cast<const std::int32_t*>(positions.p),
                .stored      = stored ? static_cast<const std::int32_t*>(stored->p) : nullptr};
    }

    float& at(int slot, int position, int c) {
        return values[(std::size_t(slot) * rows + std::size_t(position & (rows - 1))) * channels +
                      c];
    }

    // The ring after a call of `tokens` columns x from `base`, of which `stored` are written.
    void advance(int slot, int base, int tokens, int stored, const float* x) {
        const int first = tokens + 3 <= rows ? 0 : std::max(0, tokens - 3);
        for (int t = first; t < std::min(tokens, stored); ++t) {
            for (int c = 0; c < channels; ++c) {
                at(slot, base + t, c) = x[std::size_t(t) * channels + c];
            }
        }
    }

    int verify(const char* name) const {
        const auto got = from_device_bf16(device, values.size());
        const std::vector<double> want(values.begin(), values.end());
        return verify_pointwise(name, got, want, {0.0, 0.0});
    }
};

// Every column's position: `tokens` a sequence from its base on.
DeviceBuffer conv_positions(const std::vector<int>& bases, int tokens) {
    std::vector<int> out;
    for (const int base : bases) {
        for (int t = 0; t < tokens; ++t) { out.push_back(base + t); }
    }
    return to_device_i32(out);
}

// The convolution's oracle for one sequence, its state read from `rings`.
std::vector<double> conv_expected(ConvRings& rings, int slot, int base, int tokens, int heads,
                                  const std::vector<float>& weight, const float* x,
                                  const float* taps) {
    const int channels = rings.channels;
    const double scale = 1.0 / std::sqrt(4.0 * (taps ? 2 : 1) + 1.0);
    std::vector<double> out(std::size_t(channels) * tokens);
    for (int c = 0; c < channels; ++c) {
        std::vector<double> u;
        for (int t = -3; t < tokens; ++t) {
            u.push_back(t < 0 ? rings.at(slot, base + t, c) : x[std::size_t(t) * channels + c]);
        }
        const int head = c / (channels / heads);
        for (int t = 0; t < tokens; ++t) {
            const std::size_t i = std::size_t(t) + 3; // u index of x_t
            double y            = u[i];
            for (int k = 0; k < 4; ++k) {
                y += weight[std::size_t(c) * 4 + k] * u[i - 3 + std::size_t(k)];
            }
            for (int lag = 0; taps && lag < 4; ++lag) {
                y += taps[(std::size_t(t) * heads + head) * 4 + lag] * u[i - std::size_t(lag)];
            }
            out[std::size_t(t) * channels + c] = y * scale;
        }
    }
    return out;
}

// Sequences in one call, their rings in slots of another order, each at its own position and with
// its own number of columns written; dynamic taps.
int conv_batch_case(int channels, int heads, int tokens, std::uint32_t seed) {
    const std::vector<int> slots{2, 0, 1}, bases{0, 13, 1022}, stored{tokens, 1, 0};
    const int batch = 3;
    auto weight     = std::vector<float>(std::size_t(channels) * 4);
    fill_uniform(weight, seed, -0.8f, 0.8f);
    ConvRings rings(channels, 16, batch, seed + 1);
    auto x    = bf16_values(std::size_t(channels) * tokens * batch, seed + 2, -2.0f, 2.0f);
    auto taps = bf16_values(std::size_t(heads) * 4 * tokens * batch, seed + 3, -0.5f, 0.5f);
    auto dw = to_device_f32(weight), dx = to_device_bf16(x), dt = to_device_bf16(taps),
         dslots = to_device_i32(slots), dstored = to_device_i32(stored),
         dpos = conv_positions(bases, tokens);
    DeviceBuffer dout(x.size() * 2);
    Tensor tx(dx.p, DType::BF16, {channels, tokens, batch}), tw(dw.p, DType::FP32, {4, channels});
    Tensor tt(dt.p, DType::BF16, {heads * 4, tokens, batch});
    Tensor to(dout.p, DType::BF16, {channels, tokens, batch});
    ops::inkling2_conv(tx, tw, tt, heads, rings.state(dpos, &dslots, &dstored), to, nullptr);
    cuda_synchronize();
    std::vector<double> expected;
    for (int b = 0; b < batch; ++b) {
        const float* row = x.data() + std::size_t(b) * tokens * channels;
        const auto y     = conv_expected(rings, slots[b], bases[b], tokens, heads, weight, row,
                                         taps.data() + std::size_t(b) * tokens * heads * 4);
        expected.insert(expected.end(), y.begin(), y.end());
        rings.advance(slots[b], bases[b], tokens, stored[b], row);
    }
    return verify_pointwise("inkling2_conv batch", from_device_bf16(dout, expected.size()),
                            expected, kBf16Out) +
           rings.verify("inkling2_conv batch state");
}

// Calls that follow each other: longer than the ring, within it, and of one token.
int conv_case(int channels, int heads, bool dynamic, std::uint32_t seed, bool in_place = false,
              int first = 21) {
    auto weight = std::vector<float>(std::size_t(channels) * 4);
    fill_uniform(weight, seed, -0.8f, 0.8f);
    auto device_weight = to_device_f32(weight);
    ConvRings rings(channels, 8, 1, seed + 1);
    int failures = 0, base = 5, call = 0;
    for (const int tokens : {in_place ? first : 6, 5, 1}) {
        auto x        = bf16_values(std::size_t(channels) * tokens, seed + 10 + call, -2.0f, 2.0f);
        auto taps     = bf16_values(std::size_t(heads) * 4 * tokens, seed + 20 + call, -0.5f, 0.5f);
        auto device_x = to_device_bf16(x), device_taps = to_device_bf16(taps);
        auto positions = conv_positions({base}, tokens);
        DeviceBuffer device_out(std::size_t(channels) * tokens * 2);
        Tensor tx(device_x.p, DType::BF16, {channels, tokens});
        Tensor tw(device_weight.p, DType::FP32, {4, channels});
        Tensor tt = dynamic ? Tensor(device_taps.p, DType::BF16, {heads * 4, tokens}) : Tensor();
        Tensor to(in_place ? device_x.p : device_out.p, DType::BF16, {channels, tokens});
        ops::inkling2_conv(tx, tw, tt, heads, rings.state(positions), to, nullptr);
        cuda_synchronize();
        const auto expected = conv_expected(rings, 0, base, tokens, heads, weight, x.data(),
                                            dynamic ? taps.data() : nullptr);
        rings.advance(0, base, tokens, tokens, x.data());
        failures +=
            verify_pointwise(dynamic ? "inkling2_conv dynamic" : "inkling2_conv",
                             from_device_bf16(in_place ? device_x : device_out, expected.size()),
                             expected, kBf16Out);
        failures += rings.verify("inkling2_conv state");
        base += tokens;
        ++call;
    }
    return failures;
}

int capture_conv_case(int a, int b, int rows) {
    constexpr int first = 43, c = 2304;
    const int tokens = first + a + b, n = c * tokens;
    const auto values = bf16_values(n, 819u, -1.f, 1.f);
    auto x = to_device_bf16(values), residual = to_device_bf16(bf16_values(n, 820u, -1.f, 1.f));
    std::vector<float> gains(4 * c);
    fill_uniform(gains, 821u, -0.5f, 0.5f);
    auto w = to_device_f32(gains);
    Tensor input(x.p, DType::BF16, {c, tokens}), r(residual.p, DType::BF16, {c, tokens}),
        weight(w.p, DType::FP32, {4, c});
    DeviceBuffer result(2 * n), baseline(2 * n);
    Tensor y(result.p, DType::BF16, {c, tokens}), z(baseline.p, DType::BF16, {c, tokens});
    const auto pos = conv_positions({61}, tokens);
    ConvRings sa(c, rows, 3, 822u), sb(c, rows, 3, 822u);
    ops::Inkling2Capture cuts[3]{};
    int offset = 0, i = 0;
    for (int width : {first, a, b}) {
        if (!width) break;
        auto st = sa.state(pos).from(i * c * rows);
        st.positions += offset;
        cuts[i] = {st, width};
        if (i > 0)
            std::copy_n(sa.values.begin() + (i - 1) * c * rows, c * rows,
                        sa.values.begin() + i * c * rows);
        sa.advance(i, 61 + offset, width, width, values.data() + c * offset);
        offset += width;
        ++i;
    }
    // Full-span arithmetic is independent of the stops.
    auto all = sb.state(pos);
    ops::inkling2_conv(input, weight, {}, 1, all, z, nullptr, &r);
    const std::span<const ops::Inkling2Capture> pieces(cuts, static_cast<std::size_t>(i));
    if (ops::try_inkling2_capture_conv(input, weight, r, pieces, input, nullptr)) return 1;
    if (!ops::try_inkling2_capture_conv(input, weight, r, pieces, y, nullptr)) return 1;
    cuda_synchronize();
    return int(from_device<std::uint16_t>(result, n) != from_device<std::uint16_t>(baseline, n)) +
           sa.verify("inkling2 retained histories");
}

int conv_add_case(int tokens, bool in_place, int rows) {
    constexpr int channels = 2304;
    const int count        = tokens * channels;
    auto values            = bf16_values(count, 116u, -1.f, 1.f);
    auto skip              = bf16_values(count, 117u, -1.f, 1.f);
    auto x = to_device_bf16(values), residual = to_device_bf16(skip);
    std::vector<float> gains(4 * channels);
    fill_uniform(gains, 118u, -0.5f, 0.5f);
    auto w = to_device_f32(gains);
    ConvRings sa(channels, rows, 1, 119u), sb(channels, rows, 1, 119u);
    const auto positions = conv_positions({7}, tokens);
    DeviceBuffer tmp(count * 2), storage(count * 2);
    Tensor input(x.p, DType::BF16, {channels, tokens}),
        branch(tmp.p, DType::BF16, {channels, tokens});
    Tensor add(residual.p, DType::BF16, {channels, tokens}),
        out(in_place ? x.p : storage.p, DType::BF16, {channels, tokens});
    Tensor weight(w.p, DType::FP32, {4, channels});
    ops::inkling2_conv(input, weight, {}, 1, sa.state(positions), branch, nullptr);
    ops::inkling2_conv(input, weight, {}, 1, sb.state(positions), out, nullptr, &add);
    cuda_synchronize();
    sb.advance(0, 7, tokens, tokens, values.data());
    auto expected = from_device<std::uint16_t>(tmp, count);
    for (int i = 0; i < count; ++i) expected[i] = f32_to_bf16(skip[i] + bf16_to_f32(expected[i]));
    return (expected != from_device<std::uint16_t>(out.data, count)) +
           sb.verify("inkling2_conv add state");
}

// A partial final time tile and a wrapping ring. Follow with
// a single step so the last history records are consumed.
int conv_strip_case() {
    constexpr int channels = 2304;
    std::vector<float> weight(4 * channels);
    fill_uniform(weight, 137u, -0.8f, 0.8f);
    const auto weights = to_device_f32(weight);
    const Tensor tw(weights.p, DType::FP32, {4, channels});
    ConvRings rings(channels, 8, 1, 138u);
    int base = 5, errors = 0;
    for (int count : {517, 1}) {
        const auto x  = bf16_values(std::size_t(channels) * count, 139u + count, -2.f, 2.f);
        const auto dx = to_device_bf16(x), pos = conv_positions({base}, count);
        DeviceBuffer output(x.size() * 2);
        Tensor tx(dx.p, DType::BF16, {channels, count}),
            out(output.p, DType::BF16, {channels, count});
        ops::inkling2_conv(tx, tw, {}, 1, rings.state(pos), out, nullptr);
        cuda_synchronize();
        const auto ref = conv_expected(rings, 0, base, count, 1, weight, x.data(), nullptr);
        rings.advance(0, base, count, count, x.data());
        errors += verify_pointwise("inkling2_conv strip", from_device_bf16(output, ref.size()), ref,
                                   kBf16Out);
        errors += rings.verify("inkling2_conv strip history");
        base += count;
    }
    return errors;
}

int conv_pair_case(int tokens, bool dynamic, int channels = 1024) {
    constexpr int heads = 8, batch = 3;
    const int n = tokens * channels * batch;
    auto x = bf16_values(n, 130u, -1.f, 1.f), y = bf16_values(n, 131u, -1.f, 1.f);
    auto k = to_device_bf16(x), v = to_device_bf16(y), kr = to_device_bf16(x),
         vr   = to_device_bf16(y);
    auto taps = to_device_bf16(bf16_values(8 * heads * tokens * batch, 132u, -1.f, 1.f));
    std::vector<float> gains(8 * channels);
    fill_uniform(gains, 133u, -0.5f, 0.5f);
    auto w = to_device_f32(gains);
    // Each slot's ring holds the keys' channels, then the values'.
    ConvRings sa(2 * channels, 16, batch, 134u), sb(2 * channels, 16, batch, 134u);
    auto slots = to_device_i32({2, 0, 1}), positions = conv_positions({0, 5, 40}, tokens);
    auto plane = [&](auto& buf) { return Tensor(buf.p, DType::BF16, {channels, tokens, batch}); };
    auto state = [&](const ConvRings& rings, int offset) {
        return rings.state(positions, &slots).from(std::int64_t(offset) * channels);
    };
    auto ka = plane(kr), va = plane(vr), kb = plane(k), vb = plane(v);
    Tensor kw(w.p, DType::FP32, {4, channels});
    Tensor vw(static_cast<float*>(w.p) + 4 * channels, DType::FP32, {4, channels});
    Tensor kt, vt;
    if (dynamic) {
        kt = Tensor(taps.p, DType::BF16, {4 * heads, tokens, batch});
        vt = Tensor(static_cast<std::uint16_t*>(taps.p) + kt.numel(), DType::BF16,
                    {4 * heads, tokens, batch});
    }
    ops::inkling2_conv(ka, kw, kt, heads, state(sa, 0), ka, nullptr);
    ops::inkling2_conv(va, vw, vt, heads, state(sa, 1), va, nullptr);
    ops::inkling2_conv_pair(kb, kw, kt, state(sb, 0), vb, vw, vt, state(sb, 1), heads, nullptr);
    cuda_synchronize();
    return from_device<std::uint16_t>(k, n) != from_device<std::uint16_t>(kr, n) ||
           from_device<std::uint16_t>(v, n) != from_device<std::uint16_t>(vr, n) ||
           from_device<std::uint16_t>(sa.device, sa.values.size()) !=
               from_device<std::uint16_t>(sb.device, sb.values.size());
}

// Four unequal packed segments. Verify both histories and all
// filtered columns against independent in-place calls.
int joint_kv_case(bool dynamic, int longest) {
    const int widths[]     = {longest, longest - 1, longest / 2, 8};
    constexpr int channels = 1024, heads = 8;
    const int total = longest + longest - 1 + longest / 2 + 8, n = total * channels;
    auto input = bf16_values(2 * n, 840u, -1.f, 1.f);
    auto a = to_device_bf16(input), b = to_device_bf16(input);
    auto taps = to_device_bf16(bf16_values(8 * heads * total, 841u, -.5f, .5f));
    std::vector<float> gains(8 * channels);
    fill_uniform(gains, 842u, -.5f, .5f);
    auto weights = to_device_f32(gains);
    ConvRings left(2 * channels, 16, 4, 843u), right(2 * channels, 16, 4, 843u);
    auto slots = to_device_i32({2, 0, 3, 1});
    auto pos   = conv_positions({127, 0, 19, 53}, longest);
    auto plane = [&](const DeviceBuffer& buf, int c, int i) {
        return Tensor(static_cast<std::uint16_t*>(buf.p) + i * c * total, DType::BF16, {c, total});
    };
    Tensor kw(weights.p, DType::FP32, {4, channels});
    Tensor vw(static_cast<float*>(weights.p) + 4 * channels, DType::FP32, {4, channels});
    auto ka = plane(a, channels, 0), va = plane(a, channels, 1), kb = plane(b, channels, 0),
         vb = plane(b, channels, 1);
    auto kt = dynamic ? plane(taps, 4 * heads, 0) : Tensor{},
         vt = dynamic ? plane(taps, 4 * heads, 1) : Tensor{};
    ops::Inkling2KvPrompt rows[4]{};
    int offset = 0;
    for (int i = 0; i < 4; i++) {
        auto history = [&](const ConvRings& rings) {
            auto st = rings.state(pos, &slots);
            st.slots += i;
            st.positions += i * longest;
            return st;
        };
        rows[i]  = {history(right), widths[i]};
        auto cut = [&](const Tensor& t) {
            return t.data ? t.slice(1, offset, widths[i]) : Tensor{};
        };
        auto k = cut(ka), v = cut(va);
        auto st = history(left);
        ops::inkling2_conv_pair(k, kw, cut(kt), st, v, vw, cut(vt), st.from(channels), heads,
                                nullptr);
        offset += widths[i];
    }
    if (ops::try_inkling2_joint_kv(kb, kw, kt, vb, vw, vt, {rows, 3}, nullptr)) return 1;
    if (!ops::try_inkling2_joint_kv(kb, kw, kt, vb, vw, vt, rows, nullptr)) return 1;
    cuda_synchronize();
    return from_device<std::uint16_t>(a, 2 * n) != from_device<std::uint16_t>(b, 2 * n) ||
           from_device<std::uint16_t>(left.device, left.values.size()) !=
               from_device<std::uint16_t>(right.device, right.values.size());
}

// Compare the combined visit with the two operators checked separately
// against the FP64 references. Include inactive rows and partial history.
int prepare_append_case(int tokens, bool paged, bool direct = false, int hq = 12) {
    constexpr int d = 128, dr = 16, hkv = 4, c = d * hkv, batch = 3;
    const int n = tokens * batch, size = n * (2 * c + (d + dr) * hq), plane = 128 * c * batch;
    const auto host = bf16_values(size, 753u, -2, 2);
    auto a = to_device_bf16(host), b = to_device_bf16(host);
    const auto input = from_device<std::uint16_t>(b, size);
    std::vector<float> gains(8 * c + (d + dr) * hq);
    fill_uniform(gains, 754u, -.6f, .6f);
    auto weights = to_device_f32(gains);
    auto* w      = static_cast<float*>(weights.p);
    Tensor kw(w, DType::FP32, {4, c}), vw(w + 4 * c, DType::FP32, {4, c});
    Tensor qc(w + 8 * c, DType::FP32, {d, hq}), rc(w + 8 * c + d * hq, DType::FP32, {dr, hq});
    auto indices = conv_positions(
        paged ? std::vector<int>{63, 61, 62} : std::vector<int>{127, 125, 126}, tokens);
    auto slots = to_device_i32({2, 0, 1}), counts = to_device_i32({tokens, 0, tokens / 2});
    auto tables = to_device_i32({4, 1, 2, 5, 0, 3});
    const Tensor positions(indices.p, DType::I32, {n});
    const auto empty = std::vector<float>(2 * plane, -7.f);
    auto left = to_device_bf16(empty), right = to_device_bf16(empty);
    const auto run = [&](DeviceBuffer& mem, DeviceBuffer& cache, bool together) {
        auto* x = static_cast<std::uint16_t*>(mem.p);
        Tensor k(x, DType::BF16, {d, hkv, n}), v(x + c * n, DType::BF16, {d, hkv, n});
        Tensor q(x + 2 * c * n, DType::BF16, {d, hq, n}),
            r(x + (2 * c + d * hq) * n, DType::BF16, {dr, hq, n});
        ops::Gemma4KvLayer layer{};
        const auto image = [&](int off) {
            auto* p = static_cast<std::uint16_t*>(cache.p) + off;
            return paged ? Tensor(p, DType::BF16, {d, 64, 2 * batch, hkv})
                         : Tensor(p, DType::BF16, {d, 128, hkv, batch});
        };
        layer.k      = image(0);
        layer.v      = image(plane);
        layer.rows   = Tensor(slots.p, DType::I32, {batch});
        layer.stored = Tensor(counts.p, DType::I32, {batch});
        if (paged) layer.block_tables = Tensor(tables.p, DType::I32, {2, batch});
        ops::Inkling2PrepareParams p{
            22.627417f, 8.f, 1.e-6f, .1f, 8192.f, paged, together ? &layer : nullptr, tokens};
        if (direct && together) {
            ops::inkling2_prepare_to_cache(q, k, v, r, qc, rc, positions, p, nullptr);
        } else if (!paged && tokens < 8) {
            ConvRings state(2 * c, 16, batch, 755u);
            const auto ks = state.state(indices, &slots, &counts);
            if (!ops::try_inkling2_conv_prepare(q, k, v, r, qc, rc, positions, p, tokens, kw, vw,
                                                ks, ks.from(c), nullptr))
                return false;
        } else
            ops::inkling2_attention_prepare(q, k, v, r, qc, rc, positions, p, nullptr);
        if (!together)
            ops::gemma4_kv_append(k.view({d, hkv, tokens, batch}), v.view({d, hkv, tokens, batch}),
                                  positions.view({tokens, batch}), layer, nullptr);
        return true;
    };
    if (!run(a, left, false) || !run(b, right, true)) return 1;
    cuda_synchronize();
    auto expected = from_device<std::uint16_t>(a, size);
    if (direct) std::copy_n(input.begin(), 2 * c * n, expected.begin());
    return expected != from_device<std::uint16_t>(b, size) ||
           from_device<std::uint16_t>(left, 2 * plane) !=
               from_device<std::uint16_t>(right, 2 * plane);
}

int filter_cache_case(int tokens, bool paged, bool full, int rows) {
    constexpr int d = 128, dr = 16, hq = 12, hkv = 4, c = d * hkv, batch = 3;
    const int n = tokens * batch, size = n * (2 * c + (d + dr) * hq), plane = 384 * c * batch;
    const auto host = bf16_values(size, 753u, -2, 2);
    auto a = to_device_bf16(host), b = to_device_bf16(host);
    const auto input = from_device<std::uint16_t>(b, size);
    std::vector<float> gains(8 * c + (d + dr) * hq);
    fill_uniform(gains, 754u, -.6f, .6f);
    auto weights = to_device_f32(gains);
    auto* w      = static_cast<float*>(weights.p);
    Tensor kw(w, DType::FP32, {4, c}), vw(w + 4 * c, DType::FP32, {4, c});
    Tensor qc(w + 8 * c, DType::FP32, {d, hq}), rc(w + 8 * c + d * hq, DType::FP32, {dr, hq});
    auto indices = conv_positions(
        paged ? std::vector<int>{63, 61, 62} : std::vector<int>{127, 125, 126}, tokens);
    auto slots = to_device_i32({2, 0, 1}), counts = to_device_i32({tokens, 0, tokens / 2});
    auto tables     = to_device_i32({3, 5, 7, 9, 11, 13, 0, 1, 2, 4, 6, 8, 10, 12, 14, 15, 16, 17});
    auto taps       = to_device_bf16(bf16_values(8 * hkv * n, 713u, -.3f, .3f));
    const Tensor kt = full ? Tensor(taps.p, DType::BF16, {hkv * 4, tokens, batch}) : Tensor{};
    const Tensor vt = full ? Tensor(static_cast<std::uint16_t*>(taps.p) + 4 * hkv * n, DType::BF16,
                                    {hkv * 4, tokens, batch})
                           : Tensor{};
    ConvRings sa(2 * c, rows, batch, 714u), sb(2 * c, rows, batch, 714u);

    const Tensor positions(indices.p, DType::I32, {n});
    const auto empty = std::vector<float>(2 * plane, -7.f);
    auto left = to_device_bf16(empty), right = to_device_bf16(empty);
    const auto run = [&](DeviceBuffer& mem, DeviceBuffer& cache, bool together) {
        auto* x = static_cast<std::uint16_t*>(mem.p);
        Tensor k(x, DType::BF16, {d, hkv, n}), v(x + c * n, DType::BF16, {d, hkv, n});
        Tensor q(x + 2 * c * n, DType::BF16, {d, hq, n}),
            r(x + (2 * c + d * hq) * n, DType::BF16, {dr, hq, n});
        ops::Gemma4KvLayer layer{};
        const auto image = [&](int off) {
            auto* p = static_cast<std::uint16_t*>(cache.p) + off;
            return paged ? Tensor(p, DType::BF16, {d, 64, 6 * batch, hkv})
                         : Tensor(p, DType::BF16, {d, 384, hkv, batch});
        };
        layer.k      = image(0);
        layer.v      = image(plane);
        layer.rows   = Tensor(slots.p, DType::I32, {batch});
        layer.stored = Tensor(counts.p, DType::I32, {batch});
        if (paged) layer.block_tables = Tensor(tables.p, DType::I32, {6, batch});
        ops::Inkling2PrepareParams p{22.627417f, 8.f, 1.e-6f, .1f, 81.f, full, &layer, tokens};
        const auto ks = (together ? sb : sa)
                            .state(indices, &slots, rows >= tokens + 3 ? &counts : nullptr),
                   vs = ks.from(c);
        if (together) {
            ops::inkling2_filter_to_cache(q, k, v, r, qc, rc, positions, p, kw, vw, kt, vt, ks, vs,
                                          nullptr);
        } else {
            auto key = k.view({c, tokens, batch}), value = v.view({c, tokens, batch});
            ops::inkling2_conv_pair(key, kw, kt, ks, value, vw, vt, vs, hkv, nullptr);
            ops::inkling2_prepare_to_cache(q, k, v, r, qc, rc, positions, p, nullptr);
        }
        return true;
    };
    if (!run(a, left, false) || !run(b, right, true)) return 1;
    cuda_synchronize();
    auto expected = from_device<std::uint16_t>(a, size);
    std::copy_n(input.begin(), 2 * c * n, expected.begin());
    return from_device<std::uint16_t>(sa.device, sa.values.size()) !=
               from_device<std::uint16_t>(sb.device, sb.values.size()) ||
           expected != from_device<std::uint16_t>(b, size) ||
           from_device<std::uint16_t>(left, 2 * plane) !=
               from_device<std::uint16_t>(right, 2 * plane);
}

int conv_prepare_case(int tokens, int hq, int hkv, int rows) {
    constexpr int d = 128, dr = 16, batch = 3;
    const int c = d * hkv, n = tokens * batch;
    const int size  = n * (d * hq + dr * hq + 2 * c);
    const auto host = bf16_values(size, 271u, -3.f, 3.f);
    auto a = to_device_bf16(host), b = to_device_bf16(host);
    std::vector<float> gains(8 * c + (d + dr) * hq);
    fill_uniform(gains, 272u, -.6f, .6f);
    auto weights = to_device_f32(gains);
    auto* w      = static_cast<float*>(weights.p);
    Tensor kw(w, DType::FP32, {4, c}), vw(w + 4 * c, DType::FP32, {4, c});
    Tensor qc(w + 8 * c, DType::FP32, {d, hq}), rc(w + 8 * c + d * hq, DType::FP32, {dr, hq});
    auto indices = conv_positions({15, 27, 6}, tokens), slots = to_device_i32({2, 0, 1});
    auto counts = to_device_i32({tokens, 0, tokens / 2});
    const Tensor positions(indices.p, DType::I32, {n});
    ConvRings sa(2 * c, rows, batch, 273u), sb(2 * c, rows, batch, 273u);
    const auto run = [&](DeviceBuffer& mem, const ConvRings& state, bool combined) {
        auto* x = static_cast<std::uint16_t*>(mem.p);
        Tensor k(x, DType::BF16, {d, hkv, n}), v(x + c * n, DType::BF16, {d, hkv, n});
        Tensor q(x + 2 * c * n, DType::BF16, {d, hq, n}),
            r(x + (2 * c + d * hq) * n, DType::BF16, {dr, hq, n});
        const auto ks = state.state(indices, &slots, rows >= tokens + 3 ? &counts : nullptr),
                   vs = ks.from(c);
        ops::Inkling2PrepareParams p{22.627417f, 8.f, 1.e-6f, .1f, 8192.f, false};
        if (combined) {
            const auto joined = [&]() {
                return ops::try_inkling2_conv_prepare(q, k, v, r, qc, rc, positions, p, tokens, kw,
                                                      vw, ks, vs, nullptr);
            };
            p.full = true;
            if (joined()) return false;
            p.full = false;
            if (joined()) return tokens < 8;
            if (tokens < 8) return false;
        }
        auto kr = k.view({c, tokens, batch}), vr = v.view({c, tokens, batch});
        ops::inkling2_conv_pair(kr, kw, {}, ks, vr, vw, {}, vs, hkv, nullptr);
        ops::inkling2_attention_prepare(q, k, v, r, qc, rc, positions, p, nullptr);
        return true;
    };
    if (!run(a, sa, false) || !run(b, sb, true)) return 1;
    cuda_synchronize();
    return from_device<std::uint16_t>(a, size) != from_device<std::uint16_t>(b, size) ||
           from_device<std::uint16_t>(sa.device, sa.values.size()) !=
               from_device<std::uint16_t>(sb.device, sb.values.size());
}

// Only stored inputs may replace history. Both filtered planes
// must still be produced even for a sequence storing no columns.
int conv_prefix_case(int tokens) {
    constexpr int channels = 256, heads = 2, batch = 3;
    const int n = tokens * channels * batch;
    auto input  = bf16_values(2 * n, 153u, -1.f, 1.f);
    auto a = to_device_bf16(input), b = to_device_bf16(input);
    auto taps = to_device_bf16(bf16_values(8 * heads * tokens * batch, 154u, -.5f, .5f));
    std::vector<float> gains(8 * channels);
    fill_uniform(gains, 155u, -.5f, .5f);
    auto weights      = to_device_f32(gains);
    const int history = ops::inkling2_conv_rows(tokens);
    ConvRings sa(2 * channels, history, batch, 157u), sb(2 * channels, history, batch, 157u);
    auto slots = to_device_i32({2, 0, 1}), positions = conv_positions({0, 5, 40}, tokens),
         stored = to_device_i32({tokens, tokens / 2, 0});
    auto plane  = [&](const DeviceBuffer& buf, int c, int i) {
        return Tensor(static_cast<std::uint16_t*>(buf.p) + i * c * tokens * batch, DType::BF16,
                       {c, tokens, batch});
    };
    const auto ref   = sa.state(positions, &slots, &stored),
               joint = sb.state(positions, &slots, &stored);
    Tensor kw(weights.p, DType::FP32, {4, channels});
    Tensor vw(static_cast<float*>(weights.p) + 4 * channels, DType::FP32, {4, channels});
    const auto kt = plane(taps, 4 * heads, 0), vt = plane(taps, 4 * heads, 1);
    auto ka = plane(a, channels, 0), va = plane(a, channels, 1), kb = plane(b, channels, 0),
         vb = plane(b, channels, 1);
    ops::inkling2_conv(ka, kw, kt, heads, ref, ka, nullptr);
    ops::inkling2_conv(va, vw, vt, heads, ref.from(channels), va, nullptr);
    ops::inkling2_conv_pair(kb, kw, kt, joint, vb, vw, vt, joint.from(channels), heads, nullptr);
    cuda_synchronize();
    return from_device<std::uint16_t>(a, 2 * n) != from_device<std::uint16_t>(b, 2 * n) ||
           from_device<std::uint16_t>(sa.device, sa.values.size()) !=
               from_device<std::uint16_t>(sb.device, sb.values.size());
}

// A verify whose drafts were not all accepted: the call behind it begins inside it, over columns
// it wrote, and gives the bytes of a sequence that never held the refused ones.
int conv_refused_case(int accepted) {
    constexpr int channels = 1024, width = 8, next = 4, base = 30;
    std::vector<float> gains(4 * channels);
    fill_uniform(gains, 140u, -0.5f, 0.5f);
    auto w = to_device_f32(gains);
    Tensor weight(w.p, DType::FP32, {4, channels});
    const auto right = bf16_values(std::size_t(channels) * (accepted + next), 141u, -1.f, 1.f);
    auto drafted     = bf16_values(std::size_t(channels) * width, 142u, -1.f, 1.f);
    std::copy_n(right.begin(), std::size_t(accepted) * channels, drafted.begin());
    ConvRings plain(channels, 16, 1, 143u), round(channels, 16, 1, 143u);
    const auto run = [&](const ConvRings& rings, std::vector<float> x, int at) {
        const int tokens     = static_cast<int>(x.size()) / channels;
        auto device          = to_device_bf16(x);
        const auto positions = conv_positions({at}, tokens);
        Tensor plane(device.p, DType::BF16, {channels, tokens});
        ops::inkling2_conv(plane, weight, {}, 1, rings.state(positions), plane, nullptr);
        cuda_synchronize();
        return from_device<std::uint16_t>(device, x.size());
    };
    const std::vector<float> tail(right.begin() + std::ptrdiff_t(accepted) * channels, right.end());
    run(round, drafted, base);
    const auto got  = run(round, tail, base + accepted);
    const auto want = run(plain, right, base);
    return !std::equal(got.begin(), got.end(), want.begin() + std::ptrdiff_t(accepted) * channels);
}

int controller_down_case(int k, int n, int t) {
    const ops::ScopedInvariantRoutes routes;
    auto values = to_device_bf16(bf16_values(3 * k * t, 731u, -2, 2));
    auto matrix = to_device_bf16(bf16_values(3 * n * k, 733u, -1, 1));
    DeviceBuffer result(6 * n * t), ref(6 * n * t);
    Tensor input[3], want[3], got[3];
    Weight w[3]{};
    const Weight* down[3] = {&w[0], &w[1], &w[2]};
    DeviceArena work(4U << 20);
    DeviceContext device;
    for (int j = 0; j < 3; ++j) {
        const auto plane = [=](void* p, int rows) {
            return Tensor(static_cast<std::uint16_t*>(p) + j * rows * t, DType::BF16, {rows, t});
        };
        input[j]    = plane(values.p, k);
        got[j]      = plane(result.p, n);
        want[j]     = plane(ref.p, n);
        w[j].qtype  = QType::BF16;
        w[j].layout = QuantLayout::Contiguous;
        w[j].qdata = w[j].payload = static_cast<std::uint16_t*>(matrix.p) + j * k * n;
        w[j].payload_bytes        = std::size_t(n) * k * 2;
        w[j].n = w[j].shape[0] = w[j].padded_shape[0] = n;
        w[j].k = w[j].shape[1] = w[j].padded_shape[1] = k;
        w[j].ndim                                     = 2;
    }
    const auto run = [&] {
        return ops::try_inkling2_control_down(input, down, got, work, device.stream);
    };
    if (!device_class().features.mma_bf16_native || t > 8) return run() ? 1 : 0;
    for (int j = 0; j < 3; ++j)
        ops::linear(input[j], w[j], want[j], ops::LinearPolicy::A16Only, work, device.stream);
    if (!run()) return 1; // invariant one-tile w1x8 must reach the grouped implementation
    cuda_synchronize(device.stream);
    const int failures =
        verify_exact("inkling2_control_down", from_device<std::uint16_t>(ref, 3 * n * t),
                     from_device<std::uint16_t>(result, 3 * n * t));

    const auto saved = got[2];
    got[2]           = got[1];
    if (run()) return 1;
    got[2].data = input[0].data;
    if (run()) return 1;
    got[2] = saved;
    --w[2].payload_bytes;
    if (run()) return 1;
    ++w[2].payload_bytes;
    input[1].data = static_cast<std::uint16_t*>(values.p) + 1;
    if (run()) return 1;
    return failures;
}

int control_expand_case(int n, int t) {
    constexpr int k = 64;
    const ops::ScopedInvariantRoutes routes;
    auto values = to_device_bf16(bf16_values(3 * k * t, 911u, -2, 2));
    auto matrix = to_device_bf16(bf16_values(6 * n * k, 913u, -1, 1));
    DeviceBuffer result(12 * n * t), ref(12 * n * t);
    DeviceArena work(4U << 20);
    DeviceContext device;
    ops::Inkling2ControlExpansion group[3];
    Weight planes[6]{}, pairs[3]{};
    const auto weight = [&](Weight& w, int offset, int rows) {
        w.qtype  = QType::BF16;
        w.layout = QuantLayout::Contiguous;
        w.qdata = w.payload = static_cast<std::uint16_t*>(matrix.p) + offset * k;
        w.payload_bytes     = std::size_t(rows) * k * 2;
        w.n = w.shape[0] = w.padded_shape[0] = rows;
        w.k = w.shape[1] = w.padded_shape[1] = k;
        w.ndim                               = 2;
    };
    const auto plane = [=](void* p, int i, int rows) {
        return Tensor(static_cast<std::uint16_t*>(p) + i * rows * t, DType::BF16, {rows, t});
    };
    for (int i = 0; i < 6; ++i) weight(planes[i], i * n, n);
    for (int j = 0; j < 3; ++j) {
        weight(pairs[j], 2 * j * n, 2 * n);
        group[j] = {plane(values.p, j, k),     &planes[2 * j],
                    &planes[2 * j + 1],        &pairs[j],
                    plane(result.p, 2 * j, n), plane(result.p, 2 * j + 1, n)};
    }
    const auto run = [&] { return ops::try_inkling2_control_expand(group, work, device.stream); };
    auto cur = plane(ref.p, 2, n), msg = plane(ref.p, 3, n);
    const auto update = [&] {
        auto& c = group[0];
        return ops::try_inkling2_control_update(c.x, *c.gain, *c.forget, *c.packed, cur, msg,
                                                c.gain_out, c.forget_out, work, device.stream);
    };
    if (!device_class().features.mma_bf16_native || t > 8) return run() || update() ? 1 : 0;
    for (int j = 0; j < 3; ++j) {
        auto g = plane(ref.p, 2 * j, n), f = plane(ref.p, 2 * j + 1, n);
        if (!ops::try_inkling2_control_pair(group[j].x, planes[2 * j], planes[2 * j + 1], pairs[j],
                                            g, f, work, device.stream))
            return 1;
    }
    if (!run()) return 1;
    cuda_synchronize(device.stream);
    const int failures =
        verify_exact("inkling2_control_expand", from_device<std::uint16_t>(ref, 6 * n * t),
                     from_device<std::uint16_t>(result, 6 * n * t));
    auto a = plane(ref.p, 0, n), b = plane(ref.p, 1, n), expected = plane(ref.p, 4, n);
    ops::inkling2_control(cur, msg, a, b, expected, device.stream);
    if (!update()) return 1;
    cuda_synchronize(device.stream);
    if (verify_exact("inkling2_control_update", from_device<std::uint16_t>(expected.data, n * t),
                     from_device<std::uint16_t>(group[0].gain_out.data, n * t)))
        return 1;
    const auto keep = cur;
    cur             = group[0].gain_out;
    if (update()) return 1;
    cur = keep;
    --pairs[0].payload_bytes;
    if (update()) return 1;
    ++pairs[0].payload_bytes;
    const auto saved  = group[2];
    group[2].gain_out = group[1].forget_out;
    if (run()) return 1;
    group[2].gain_out.data = group[0].x.data;
    if (run()) return 1;
    group[2]        = saved;
    group[2].packed = &pairs[1];
    if (run()) return 1;
    group[2] = saved;
    --pairs[1].payload_bytes;
    if (run()) return 1;
    return failures;
}

int q8_short_case(int n, int t) {
    namespace g           = ops::detail::generic;
    constexpr int k       = 2304;
    constexpr auto policy = ops::LinearPolicy::AllowA8;
    const int codes       = n * k;
    auto values           = to_device_bf16(bf16_values(k * t, 316u, -2, 2));
    std::vector<std::uint8_t> words(codes + codes / 16);
    for (int i = 0; i < codes; ++i) words[i] = static_cast<std::uint8_t>(i + i / k);
    for (int i = codes; i < static_cast<int>(words.size()); i += 2)
        words[i + 1] = 0x20; // binary16 1/128
    auto matrix = to_device(words);
    Weight w{};
    w.qtype  = QType::Q8_G32_FP16;
    w.layout = QuantLayout::RowSplit;
    w.qdata = w.payload = matrix.p;
    w.scales            = static_cast<std::uint8_t*>(matrix.p) + codes;
    w.payload_bytes     = words.size();
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.ndim                               = 2;
    w.group = w.group_size = 32;
    w.scale_dtype          = DType::FP16;
    w.scale_ne[0]          = k / 32;
    w.scale_ne[1]          = n;
    w.scale_nb[0]          = 2;
    w.scale_nb[1]          = k / 16;
    w.scale_nb[2] = w.scale_nb[3] = n * k / 16;
    DeviceBuffer result(2 * n * t), ref(2 * n * t);
    Tensor x(values.p, DType::BF16, {k, t}), y(result.p, DType::BF16, {n, t}),
        expected(ref.p, DType::BF16, {n, t});
    DeviceArena work(4U << 20);
    DeviceContext device;
    const auto run = [&](Tensor& output) {
        return ops::try_linear_q8_short(x, w, output, policy, work, device.stream);
    };
    if (t > 8 || !device_class().features.mma_bf16_native) return run(y) ? 1 : 0;
    Tensor alias(x.data, DType::BF16, {n, t});
    if (run(alias)) return 1;
    --w.payload_bytes;
    if (run(y)) return 1;
    ++w.payload_bytes;
    w.padded_shape[1] += 32;
    if (run(y)) return 1;
    w.padded_shape[1] -= 32;
    {
        const ops::ScopedInvariantRoutes invariant;
        if (run(y)) return 1; // WK8 or a different family
    }
    const auto choice = ops::detail::linear_decision(w, policy, t);
    const auto plan =
        g::launch_answer({w.qtype, choice.policy, n, k, g::Epilogue::Store}, w, false,
                         {.ldx = k, .tokens = t, .rows = n, .workspace_free = work.capacity()});
    const bool eligible = n / 16 <= device_class().sms &&
                          plan.executed.family == g::Family::RegisterMma &&
                          g::rmma_schedule_info(plan.executed.schedule).warps_k == 16;
    ops::linear(x, w, expected, policy, work, device.stream);
    const bool ran = run(y);
    cuda_synchronize(device.stream);
    if (ran != eligible) return 1;
    if (!ran) return 0;
    return verify_exact("q8_short", from_device<std::uint16_t>(ref, n * t),
                        from_device<std::uint16_t>(result, n * t));
}

int projection_pair_case(int t) {
    constexpr int n = 2304, k = 64;
    auto values       = to_device_bf16(bf16_values(k * t, 91u, -2, 2));
    auto matrix       = to_device_bf16(bf16_values(2 * n * k, 97u, -1, 1));
    const auto weight = [&](int size, int offset) {
        Weight w{};
        w.qtype  = QType::BF16;
        w.layout = QuantLayout::Contiguous;
        w.qdata = w.payload = static_cast<std::uint16_t*>(matrix.p) + offset;
        w.payload_bytes     = std::size_t(size) * k * 2;
        w.n = w.shape[0] = w.padded_shape[0] = size;
        w.k = w.shape[1] = w.padded_shape[1] = k;
        w.ndim                               = 2;
        return w;
    };
    const auto a = weight(n, 0), b = weight(n, n * k), parent = weight(2 * n, 0);
    DeviceBuffer result(4 * n * t), ref(4 * n * t);
    Tensor x(values.p, DType::BF16, {k, t});
    const auto plane = [&](auto& buf, int index) {
        return Tensor(static_cast<std::uint16_t*>(buf.p) + index * n * t, DType::BF16, {n, t});
    };
    auto gain = plane(result, 0), forget = plane(result, 1), ga = plane(ref, 0), fb = plane(ref, 1);
    DeviceArena work(4U << 20);
    DeviceContext device;
    ops::linear(x, a, ga, ops::LinearPolicy::A16Only, work, device.stream);
    ops::linear(x, b, fb, ops::LinearPolicy::A16Only, work, device.stream);
    const bool ran =
        ops::try_inkling2_control_pair(x, a, b, parent, gain, forget, work, device.stream);
    cuda_synchronize(device.stream);
    if (ops::try_inkling2_control_pair(x, b, a, parent, gain, forget, work, device.stream))
        return 1;
    if (ops::try_inkling2_control_pair(x, a, b, parent, gain, gain, work, device.stream)) return 1;
    if (!ran) return 0;
    return verify_exact("inkling2_control_pair", from_device<std::uint16_t>(ref, 2 * n * t),
                        from_device<std::uint16_t>(result, 2 * n * t));
}

int control_norm_case(int h, int t, int count) {
    const std::size_t n = std::size_t(h) * t;
    auto values         = to_device_bf16(bf16_values(12 * n, 93u, -2, 2));
    const auto input    = [&](int i) {
        return Tensor(static_cast<std::uint16_t*>(values.p) + n * i, DType::BF16, {h, t});
    };
    DeviceBuffer result(2 * n * count), ref(2 * n * count), scratch(2 * n);
    DeviceContext device;
    Tensor tmp(scratch.p, DType::BF16, {h, t}), outputs[3];
    ops::Inkling2ControlInput x[3];
    for (int i = 0; i < count; ++i) {
        Tensor weight(input(3 * i).data, DType::BF16, {h});
        x[i]       = {input(i), input(i + 3), input(i + 6), input(i + 9), weight};
        outputs[i] = Tensor(static_cast<std::uint16_t*>(result.p) + n * i, DType::BF16, {h, t});
        Tensor target(static_cast<std::uint16_t*>(ref.p) + n * i, DType::BF16, {h, t});
        ops::inkling2_control(x[i].current, x[i].message, x[i].gain, x[i].forget, tmp,
                              device.stream);
        ops::rmsnorm(tmp, weight, 1e-6F, false, target, device.stream);
    }
    const auto run = [&] {
        return ops::try_inkling2_control_norm({x, std::size_t(count)},
                                              {outputs, std::size_t(count)}, 1e-6F, device.stream);
    };
    bool ok    = run();
    outputs[0] = x[count - 1].gain;
    ok         = !run() && ok;
    cuda_synchronize(device.stream);
    if (!ok) return 1;
    return verify_exact("inkling2_control_norm", from_device<std::uint16_t>(ref, n * count),
                        from_device<std::uint16_t>(result, n * count));
}

int message_pairs_case(int h, int t, bool common) {
    const std::size_t n = std::size_t(h) * t;
    auto values         = to_device_bf16(bf16_values(7 * n, 82u, -3, 3));
    const auto input    = [&](int i) {
        return Tensor(static_cast<std::uint16_t*>(values.p) + n * i, DType::BF16, {h, t});
    };
    const Tensor cur[3] = {input(0), input(common ? 0 : 1), input(common ? 0 : 2)};
    const Tensor msg[4] = {input(3), input(4), input(5), input(6)};
    DeviceBuffer result(12 * n), ref(12 * n);
    Tensor out[3], expected[3];
    DeviceContext device;
    for (int i = 0; i < 3; ++i) {
        out[i] = Tensor(static_cast<std::uint16_t*>(result.p) + 2 * n * i, DType::BF16, {2 * h, t});
        expected[i] =
            Tensor(static_cast<std::uint16_t*>(ref.p) + 2 * n * i, DType::BF16, {2 * h, t});
        ops::inkling2_norm_pair(cur[i], msg[i], expected[i], device.stream);
    }
    ops::inkling2_message_pairs(cur, msg, out, device.stream);
    cuda_synchronize(device.stream);
    return verify_exact("inkling2_message_pairs", from_device<std::uint16_t>(result, 6 * n),
                        from_device<std::uint16_t>(ref, 6 * n));
}

int control_case(int hidden, int tokens, std::uint32_t seed) {
    const std::size_t n = std::size_t(hidden) * tokens;
    auto cur = bf16_values(n, seed, -3, 3), msg = bf16_values(n, seed + 1, -3, 3);
    auto gain = bf16_values(n, seed + 2, -2, 2), forget = bf16_values(n, seed + 3, -2, 2);
    auto dc = to_device_bf16(cur), dm = to_device_bf16(msg), dg = to_device_bf16(gain),
         df = to_device_bf16(forget);
    DeviceBuffer dout(n * 2), dpair(n * 4);
    Tensor tc(dc.p, DType::BF16, {hidden, tokens}), tm(dm.p, DType::BF16, {hidden, tokens});
    Tensor tg(dg.p, DType::BF16, {hidden, tokens}), tf(df.p, DType::BF16, {hidden, tokens});
    Tensor to(dout.p, DType::BF16, {hidden, tokens}),
        tp(dpair.p, DType::BF16, {2 * hidden, tokens});
    ops::inkling2_control(tc, tm, tg, tf, to, nullptr);
    ops::inkling2_norm_pair(tc, tm, tp, nullptr);
    cuda_synchronize();
    std::vector<double> expected(n), pair(2 * n);
    for (std::size_t i = 0; i < n; ++i) {
        expected[i] =
            cur[i] - std::tanh(double(forget[i])) * cur[i] + std::tanh(double(gain[i])) * msg[i];
    }
    for (int t = 0; t < tokens; ++t) {
        const auto a = rms_normed(cur, std::size_t(hidden), std::size_t(t)),
                   b = rms_normed(msg, std::size_t(hidden), std::size_t(t));
        for (int h = 0; h < hidden; ++h) {
            pair[std::size_t(t) * 2 * hidden + h]          = a[std::size_t(h)];
            pair[std::size_t(t) * 2 * hidden + hidden + h] = b[std::size_t(h)];
        }
    }
    return verify_pointwise("inkling2_control", from_device_bf16(dout, n), expected, kBf16Out) +
           verify_pointwise("inkling2_norm_pair", from_device_bf16(dpair, 2 * n), pair, kBf16Out);
}

std::vector<double> clipped(const std::vector<double>& x, double c) {
    double sq = 0;
    for (double v : x) { sq += v * v; }
    const double f = c / std::max(std::sqrt(sq), c);
    std::vector<double> out(x);
    for (auto& v : out) { v *= f; }
    return out;
}

int prepare_case(bool full, std::uint32_t seed, int hq = 24, int hkv = 8, int dr = 16) {
    const int d = 128, tokens = 3;
    const std::vector<int> positions = {9000, 9001, 20000};
    auto q                           = bf16_values(std::size_t(d) * hq * tokens, seed, -3, 3),
         k                           = bf16_values(std::size_t(d) * hkv * tokens, seed + 1, -3, 3);
    auto v                           = bf16_values(std::size_t(d) * hkv * tokens, seed + 2, -3, 3),
         r                           = bf16_values(std::size_t(dr) * hq * tokens, seed + 3, -3, 3);
    std::vector<float> qc(std::size_t(hq) * d), rc(std::size_t(hq) * dr);
    fill_uniform(qc, seed + 4, 0.2f, 2.0f);
    fill_uniform(rc, seed + 5, 0.2f, 2.0f);
    auto dq = to_device_bf16(q), dk = to_device_bf16(k), dv = to_device_bf16(v),
         drr = to_device_bf16(r);
    auto dqc = to_device_f32(qc), drc = to_device_f32(rc);
    auto dp = to_device_i32(std::vector<int>(positions));
    Tensor tq(dq.p, DType::BF16, {d, hq, tokens}), tk(dk.p, DType::BF16, {d, hkv, tokens});
    Tensor tv(dv.p, DType::BF16, {d, hkv, tokens}), tr(drr.p, DType::BF16, {dr, hq, tokens});
    Tensor tqc(dqc.p, DType::FP32, {d, hq}), trc(drc.p, DType::FP32, {dr, hq});
    Tensor tp(dp.p, DType::I32, {tokens});
    ops::Inkling2PrepareParams params{22.627417f, 8.0f, 1e-6f, 0.1f, 8192.0f, full};
    ops::inkling2_attention_prepare(tq, tk, tv, tr, tqc, trc, tp, params, nullptr);
    cuda_synchronize();
    std::vector<double> eq(q.size()), ek(k.size()), ev(v.size()), er(r.size());
    for (int t = 0; t < tokens; ++t) {
        const double tau =
            full ? 1.0 + 0.1 * std::log(std::max(1.0, (positions[std::size_t(t)] + 1.0) / 8192.0))
                 : 1.0;
        const auto rows = [&](const std::vector<float>& x, std::vector<double>& e, int heads, int n,
                              const std::vector<float>* scale, double c, double post, bool rms) {
            for (int h = 0; h < heads; ++h) {
                std::vector<double> row(static_cast<std::size_t>(n));
                const std::size_t base = (std::size_t(t) * heads + h) * n;
                for (int i = 0; i < n; ++i) {
                    row[std::size_t(i)] =
                        x[base + i] * (scale ? (*scale)[std::size_t(h) * n + i] : 1.0f);
                }
                if (rms) {
                    double sq = 0;
                    for (double y : row) { sq += y * y; }
                    for (auto& y : row) { y /= std::sqrt(sq / n + 1e-6); }
                } else {
                    row = clipped(row, c);
                    for (auto& y : row) { y *= post; }
                }
                std::copy(row.begin(), row.end(), e.begin() + std::ptrdiff_t(base));
            }
        };
        rows(q, eq, hq, d, &qc, 22.627417, tau, false);
        rows(k, ek, hkv, d, nullptr, 22.627417, 1.0, false);
        rows(v, ev, hkv, d, nullptr, 0, 1.0, true);
        rows(r, er, hq, dr, &rc, 8.0, tau, false);
    }
    return verify_pointwise("inkling2_prepare q", from_device_bf16(dq, q.size()), eq, kBf16Out) +
           verify_pointwise("inkling2_prepare k", from_device_bf16(dk, k.size()), ek, kBf16Out) +
           verify_pointwise("inkling2_prepare v", from_device_bf16(dv, v.size()), ev, kBf16Out) +
           verify_pointwise("inkling2_prepare r", from_device_bf16(drr, r.size()), er, kBf16Out);
}

// Compare every BF16 slot, including unused holes and an entirely
// suppressed row, on both sides of the short-call boundary.
int append_columns_case(int tokens) {
    const int d = 128, heads = 8, batch = 2, capacity = 79;
    const auto n = static_cast<std::size_t>(d) * heads * tokens * batch;
    const auto m = static_cast<std::size_t>(d) * heads * capacity * batch;
    auto k = bf16_values(n, 67u, -1, 1), v = bf16_values(n, 68u, -2, 2);
    auto dk = to_device_bf16(k), dv = to_device_bf16(v);
    std::vector<float> empty(m, 0.0F);
    auto ck = to_device_bf16(empty), cv = to_device_bf16(empty);
    std::vector<int> positions(static_cast<std::size_t>(tokens) * batch);
    for (int i = 0; i < tokens * batch; ++i) { positions[i] = 77 + i % tokens; }
    auto pos    = to_device_i32(positions);
    auto rows   = to_device_i32(std::vector<int>{1, 0});
    auto counts = to_device_i32(std::vector<int>{tokens - 1, 0});
    ops::Gemma4KvLayer layer{};
    layer.k      = Tensor(ck.p, DType::BF16, {d, capacity, heads, batch});
    layer.v      = Tensor(cv.p, DType::BF16, {d, capacity, heads, batch});
    layer.rows   = Tensor(rows.p, DType::I32, {batch});
    layer.stored = Tensor(counts.p, DType::I32, {batch});
    layer.window = 8;
    ops::gemma4_kv_append(Tensor(dk.p, DType::BF16, {d, heads, tokens, batch}),
                          Tensor(dv.p, DType::BF16, {d, heads, tokens, batch}),
                          Tensor(pos.p, DType::I32, {tokens, batch}), layer, nullptr);
    cuda_synchronize();
    auto ek = empty, ev = empty;
    for (int t = 0; t < tokens - 1; ++t) {
        for (int h = 0; h < heads; ++h) {
            const auto src = (t * heads + h) * d;
            const auto dst = ((heads + h) * capacity + (77 + t) % capacity) * d;
            std::copy_n(k.begin() + src, d, ek.begin() + dst);
            std::copy_n(v.begin() + src, d, ev.begin() + dst);
        }
    }
    const auto actual_k = from_device_bf16(ck, m);
    const auto actual_v = from_device_bf16(cv, m);
    if (!std::equal(ek.begin(), ek.end(), actual_k.begin()) ||
        !std::equal(ev.begin(), ev.end(), actual_v.begin())) {
        std::cerr << "BF16 KV append wrote a wrong slot at T=" << tokens << '\n';
        return 1;
    }
    return 0;
}

int sink_case(int n, int k, int t) {
    const ops::ScopedInvariantRoutes invariant;
    auto values = to_device_bf16(bf16_values(k * t, 370u, -2, 2));
    auto matrix = to_device_bf16(bf16_values(n * k, 371u, -1, 1));
    Weight w{};
    w.qtype  = QType::BF16;
    w.layout = QuantLayout::Contiguous;
    w.qdata = w.payload = matrix.p;
    w.payload_bytes     = std::size_t(n) * k * 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.ndim                               = 2;
    DeviceBuffer result(2 * n * t), ref(2 * n * t);
    Tensor x(values.p, DType::BF16, {k, t}), y(result.p, DType::BF16, {n, t}),
        expected(ref.p, DType::BF16, {n, t});
    DeviceArena work(4U << 20);
    DeviceContext device;
    const auto run = [&](Tensor& output) {
        return ops::try_inkling2_sink(x, w, output, work, device.stream);
    };
    if (t > 8 || n % 8 || k % 32 || !device_class().features.mma_bf16_native) return run(y) ? 1 : 0;
    Tensor alias(x.data, DType::BF16, {n, t});
    if (run(alias)) return 1;
    --w.payload_bytes;
    if (run(y)) return 1;
    ++w.payload_bytes;
    ops::linear(x, w, expected, ops::LinearPolicy::A16Only, work, device.stream);
    if (!run(y)) return 1;
    cuda_synchronize(device.stream);
    return verify_exact("inkling2_sink", from_device<std::uint16_t>(ref, n * t),
                        from_device<std::uint16_t>(result, n * t));
}

enum class KvLayout { Ring, Images, Paged };

// Per batch row b: keys 0..last_b appended in calls of `chunk` (gemma4_kv_append through the row's
// own binding), then the last call's queries attend. Ring: one sequence, slot storage with no
// bindings; Images: two rows, one ring image each; Paged: two rows of a full layer in a page pool,
// their pages scattered and interleaved.
int attention_case(int window, int extent, std::uint32_t seed, KvLayout layout, int tokens = 3,
                   int hq = 24, int d = 128) {
    const int hkv = 8, dr = 16, chunk = 3;
    const int batch = layout == KvLayout::Ring ? 1 : 2;
    const int base  = layout == KvLayout::Paged ? 150 : 62; // the paged rows span three pages
    std::vector<int> last(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b) { last[std::size_t(b)] = base - 7 * b; }
    const int keys     = base + 1;
    const int capacity = window ? window + std::max(chunk, tokens) - 1 : keys;
    const int pages = 6, per_row = 3;
    const std::vector<int> table = {3, 0, 5, 1, 4, 2}; // I32 [per_row, 2]: row 0 then row 1
    std::vector<std::vector<float>> k(static_cast<std::size_t>(batch)),
        v(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b) {
        k[std::size_t(b)] = bf16_values(std::size_t(d) * hkv * keys, seed + 10 * b, -1.5f, 1.5f);
        v[std::size_t(b)] = bf16_values(std::size_t(d) * hkv * keys, seed + 10 * b + 1, -2, 2);
    }
    std::vector<float> bias(std::size_t(extent) * dr);
    fill_uniform(bias, seed + 2, -1, 1);
    const std::size_t plane = layout == KvLayout::Paged ? std::size_t(d) * 64 * pages * hkv
                                                        : std::size_t(d) * capacity * hkv * batch;
    DeviceBuffer kc(plane * 2), vc(plane * 2);
    auto dtable = to_device_i32(table);
    ops::Gemma4KvLayer cache;
    cache.window = window;
    if (layout == KvLayout::Paged) {
        cache.k            = Tensor(kc.p, DType::BF16, {d, 64, pages, hkv});
        cache.v            = Tensor(vc.p, DType::BF16, {d, 64, pages, hkv});
        cache.block_tables = Tensor(dtable.p, DType::I32, {per_row, 2});
    } else if (layout == KvLayout::Images) {
        cache.k = Tensor(kc.p, DType::BF16, {d, capacity, hkv, batch});
        cache.v = Tensor(vc.p, DType::BF16, {d, capacity, hkv, batch});
    } else {
        cache.k = Tensor(kc.p, DType::BF16, {d, capacity, hkv});
        cache.v = Tensor(vc.p, DType::BF16, {d, capacity, hkv});
    }
    std::vector<DeviceBuffer> row_ids;
    row_ids.reserve(std::size_t(batch));
    for (int b = 0; b < batch; ++b) {
        ops::Gemma4KvLayer one = cache;
        if (layout != KvLayout::Ring) {
            row_ids.push_back(to_device_i32(std::vector<int>{b}));
            one.rows = Tensor(row_ids.back().p, DType::I32, {1});
        }
        const int count = last[std::size_t(b)] + 1;
        for (int first = 0; first < count; first += chunk) {
            const int n    = std::min(chunk, count - first);
            const auto& kb = k[std::size_t(b)];
            const auto& vb = v[std::size_t(b)];
            std::vector<float> ks(kb.begin() + std::ptrdiff_t(first) * d * hkv,
                                  kb.begin() + std::ptrdiff_t(first + n) * d * hkv);
            std::vector<float> vs(vb.begin() + std::ptrdiff_t(first) * d * hkv,
                                  vb.begin() + std::ptrdiff_t(first + n) * d * hkv);
            std::vector<int> pos(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) { pos[std::size_t(i)] = first + i; }
            auto dks = to_device_bf16(ks), dvs = to_device_bf16(vs), dpos = to_device_i32(pos);
            const Tensor tk(dks.p, DType::BF16, {d, hkv, n, 1}),
                tv(dvs.p, DType::BF16, {d, hkv, n, 1}), tp(dpos.p, DType::I32, {n, 1});
            ops::gemma4_kv_append(tk, tv, tp, one, nullptr);
        }
    }
    auto rows_all = to_device_i32(std::vector<int>{0, 1});
    if (layout != KvLayout::Ring) { cache.rows = Tensor(rows_all.p, DType::I32, {batch}); }
    std::vector<int> positions;
    for (int b = 0; b < batch; ++b) {
        for (int t = 0; t < tokens; ++t) {
            positions.push_back(last[std::size_t(b)] - (tokens - 1) + t);
        }
    }
    auto q    = bf16_values(std::size_t(d) * hq * tokens * batch, seed + 3, -1.5f, 1.5f),
         r    = bf16_values(std::size_t(dr) * hq * tokens * batch, seed + 4, -2, 2);
    auto sink = bf16_values(std::size_t(hq) * tokens * batch, seed + 5, -4, 4);
    auto dq = to_device_bf16(q), drr = to_device_bf16(r), ds = to_device_bf16(sink),
         db = to_device_f32(bias);
    auto dp = to_device_i32(positions);
    DeviceBuffer dout(std::size_t(d) * hq * tokens * batch * 2);
    Tensor tq(dq.p, DType::BF16, {d, hq, tokens, batch}),
        tr(drr.p, DType::BF16, {dr, hq, tokens, batch});
    Tensor ts(ds.p, DType::BF16, {hq, tokens, batch}), tb(db.p, DType::FP32, {dr, extent});
    Tensor tp(dp.p, DType::I32, {tokens, batch}), to(dout.p, DType::BF16, {d, hq, tokens, batch});
    const std::size_t scratch_bytes =
        ops::inkling2_attention_scratch_bytes(hq, hkv, tokens * batch);
    DeviceBuffer scratch(std::max<std::size_t>(scratch_bytes, 4));
    const Tensor part = scratch_bytes == 0 ? Tensor{}
                                           : Tensor(scratch.p, DType::FP32,
                                                    {static_cast<std::int32_t>(scratch_bytes / 4)});
    ops::inkling2_attention(tq, tr, ts, tb, cache, tp, extent, part, to, nullptr);
    cuda_synchronize();
    std::vector<double> expected(std::size_t(d) * hq * tokens * batch);
    const double sc = 1.0 / std::sqrt(double(d));
    for (int b = 0; b < batch; ++b) {
        const auto& kb = k[std::size_t(b)];
        const auto& vb = v[std::size_t(b)];
        for (int t = 0; t < tokens; ++t) {
            const std::size_t col = std::size_t(b) * tokens + std::size_t(t);
            for (int h = 0; h < hq; ++h) {
                const int g = h / (hq / hkv), p = positions[col];
                std::vector<double> s;
                std::vector<int> js;
                for (int j = 0; j <= p; ++j) {
                    if (window && p - j >= window) { continue; }
                    double dot = 0;
                    for (int i = 0; i < d; ++i) {
                        dot += double(q[(col * hq + h) * d + i]) *
                               kb[(std::size_t(j) * hkv + g) * d + i];
                    }
                    dot *= sc;
                    if (p - j < extent) {
                        for (int i = 0; i < dr; ++i) {
                            dot += double(r[(col * hq + h) * dr + i]) *
                                   bias[std::size_t(p - j) * dr + i];
                        }
                    }
                    s.push_back(dot);
                    js.push_back(j);
                }
                const double sk = sink[col * hq + h];
                double m        = sk;
                for (double x : s) { m = std::max(m, x); }
                double z = std::exp(sk - m);
                for (auto& x : s) { z += (x = std::exp(x - m)); }
                for (int i = 0; i < d; ++i) {
                    double acc = 0;
                    for (std::size_t n = 0; n < s.size(); ++n) {
                        acc += s[n] * vb[(std::size_t(js[n]) * hkv + g) * d + i];
                    }
                    expected[(col * hq + h) * d + i] = acc / z;
                }
            }
        }
    }
    const char* name = layout == KvLayout::Paged    ? "inkling2_attention paged"
                       : layout == KvLayout::Images ? "inkling2_attention images"
                       : window                     ? "inkling2_attention sliding"
                                                    : "inkling2_attention full";
    int failures     = verify_pointwise(name, from_device_bf16(dout, expected.size()), expected,
                                    tokens >= 32 && d == 128 ? kBf16Shares : kBf16Out);
    // Compare the exact second rounding with the two calls under both route profiles.
    auto dg = to_device_bf16(bf16_values(expected.size(), seed + 6, -8, 8));
    Tensor gate(dg.p, DType::BF16, {d, hq, tokens, batch});
    const auto check_gate = [&](const Tensor& workspace, Tensor& raw) {
        ops::sigmoid_mul(gate, raw, nullptr);
        ops::inkling2_attention(tq, tr, ts, tb, cache, tp, extent, workspace, to, nullptr, gate);
        cuda_synchronize();
        if (from_device<std::uint16_t>(raw.data, expected.size()) !=
            from_device<std::uint16_t>(to.data, expected.size())) {
            std::cerr << name << ": gated attention mismatch at T=" << tokens << '\n';
            ++failures;
        }
    };
    DeviceBuffer draw(expected.size() * 2);
    Tensor raw(draw.p, DType::BF16, {d, hq, tokens, batch});
    ops::inkling2_attention(tq, tr, ts, tb, cache, tp, extent, part, raw, nullptr);
    check_gate(part, raw);
    if (scratch_bytes && d == 128 && hq == 24 && tokens == 3 && !window) {
        // A valid FP32 view with no float2 alignment takes the scalar join.
        DeviceBuffer buffer(scratch_bytes + sizeof(float));
        Tensor shifted(static_cast<float*>(buffer.p) + 1, DType::FP32,
                       {static_cast<std::int32_t>(scratch_bytes / sizeof(float))});
        ops::inkling2_attention(tq, tr, ts, tb, cache, tp, extent, shifted, raw, nullptr);
        check_gate(shifted, raw);
    }
    // The invariant profile gives a token the same bytes in the whole call and in one of its own.
    const ops::ScopedInvariantRoutes routes;
    const std::size_t most = ops::inkling2_attention_scratch_bytes(hq, hkv, tokens * batch);
    DeviceBuffer partials(most), dwhole(expected.size() * 2), dalone(expected.size() * 2);
    const Tensor parts(partials.p, DType::FP32, {static_cast<std::int32_t>(most / 4)});
    Tensor whole(dwhole.p, DType::BF16, {d, hq, tokens, batch});
    Tensor alone(dalone.p, DType::BF16, {d, hq, tokens, batch});
    ops::inkling2_attention(tq, tr, ts, tb, cache, tp, extent, parts, whole, nullptr);
    for (int b = 0; b < batch; ++b) {
        ops::Gemma4KvLayer one = cache;
        if (layout != KvLayout::Ring) { one.rows = cache.rows.slice(0, b, 1); }
        for (int t = 0; t < tokens; ++t) {
            Tensor to_one = alone.slice(3, b, 1).slice(2, t, 1);
            ops::inkling2_attention(
                tq.slice(3, b, 1).slice(2, t, 1), tr.slice(3, b, 1).slice(2, t, 1),
                ts.slice(2, b, 1).slice(1, t, 1), tb, one, tp.slice(1, b, 1).slice(0, t, 1), extent,
                parts, to_one, nullptr);
        }
    }
    cuda_synchronize();
    const auto together = from_device_bf16(dwhole, expected.size());
    failures += verify_pointwise(std::string(name) + " invariant", together, expected, kBf16Out);
    if (together != from_device_bf16(dalone, expected.size())) {
        std::cerr << name << ": the invariant profile's bytes follow the width at T=" << tokens
                  << '\n';
        ++failures;
    }
    check_gate(parts, whole);
    return failures;
}

// At 24/8 heads 1025 tokens fill 200 CTAs of 128 rows, enough for the wide launch.
// A key's weight is one or zero. The sink contributes one. A blocked key has
// q.k / sqrt(128) below -180 or a bias of -128, so its exponential rounds to zero.
// V counts the surviving keys by residue. Check the right boundary of the bias
// and multiple turns through the two tiles without a quadratic dot product oracle.
template <int t, int prior>
int attention_wide() {
    constexpr int keys = prior + t, d = 128, dr = 16;
    constexpr int hq = 24, hkv = 8, extent = 1024;
    std::vector<int> pos(t);
    std::vector<float> q(t * hq * d), r(t * hq * dr), sink(t * hq), b(extent * dr);
    std::vector<float> k(keys * hkv * d), v(k.size());
    for (int i = 0; i < t; ++i) pos[i] = i + prior;
    for (int i = 0; i < t * hq; ++i) q[i * d] = r[i * dr] = 1.0F;
    for (int i = 0; i < extent; ++i) b[i * dr] = i % 7 == 3 ? -128.0F : 0.0F;
    for (int g = 0; g < hkv; ++g) {
        for (int j = 0; j < keys; ++j) {
            const int at = (g * keys + j) * d;
            k[at]        = j % 11 == 2 ? -2048.0F : 0.0F;
            for (int c = 0; c < d; ++c) v[at + c] = (j + g) % 16 == c % 16 ? 1.0F : 0.0F;
        }
    }
    auto dq = to_device_bf16(q), drs = to_device_bf16(r), ds = to_device_bf16(sink);
    auto dk = to_device_bf16(k), dv = to_device_bf16(v), db = to_device_f32(b),
         dp = to_device_i32(pos);
    ops::Gemma4KvLayer cache;
    cache.k = Tensor(dk.p, DType::BF16, {d, keys, hkv});
    cache.v = Tensor(dv.p, DType::BF16, {d, keys, hkv});
    Tensor tq(dq.p, DType::BF16, {d, hq, t, 1}), tr(drs.p, DType::BF16, {dr, hq, t, 1});
    Tensor ts(ds.p, DType::BF16, {hq, t, 1}), tb(db.p, DType::FP32, {dr, extent});
    Tensor tp(dp.p, DType::I32, {t, 1});
    DeviceBuffer result(q.size() * 2);
    Tensor to(result.p, DType::BF16, {d, hq, t, 1});
    ops::inkling2_attention(tq, tr, ts, tb, cache, tp, extent, {}, to, nullptr);
    cuda_synchronize();
    std::vector<double> expected(q.size());
    for (int i = 0; i < t; ++i) {
        int count[16]{}, total = 1;
        for (int j = 0; j <= pos[i]; ++j) {
            const int distance = pos[i] - j;
            if (j % 11 == 2 || (distance < extent && distance % 7 == 3)) continue;
            ++count[j % 16];
            ++total;
        }
        for (int h = 0; h < hq; ++h) {
            for (int c = 0; c < d; ++c) {
                expected[(i * hq + h) * d + c] = double(count[(c + 16 - h / 3) % 16]) / total;
            }
        }
    }
    return verify_pointwise("inkling2_attention wide", from_device_bf16(result, q.size()), expected,
                            kBf16Out);
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    // Independent multi-query output, all states and both neighboring widths.
    failures += depth_mix_case(2048, 5, 2, 4, 601U);
    failures += depth_mix_case(2304, 11, 4, 3, 602U);
    failures += depth_mix_case(2304, 2, 1, 2, 603U);
    failures += depth_mix_case(2304, 3, 3, 4, 604U);
    failures += depth_mix_case(2560, 7, 4, 4, 605U);
    // Include a padded state count and a long grid on the 3/4-query paths.
    failures += depth_mix_case(2304, 769, 3, 3, 191U);
    failures += depth_mix_case(2304, 773, 2, 4, 192U);
    failures += depth_mix_case(2304, 385, 3, 1, 92u);
    failures += depth_mix_case(3072, 385, 8, 1, 93u);
    for (int t = 1; t <= 9; ++t) failures += controller_down_case(4608, 64, t);
    for (int rows : {4, 8, 16, 32}) {
        failures += capture_conv_case(1, 2, rows);
        failures += capture_conv_case(13, 0, rows);
    }
    failures += controller_down_case(4576, 64, 4);
    failures += controller_down_case(4640, 64, 3);
    failures += controller_down_case(4608, 48, 2);
    failures += controller_down_case(2080, 48, 5);
    for (int t : {1, 3, 16, 64}) failures += projection_pair_case(t);
    for (int t : {1, 3, 4, 8, 9}) failures += control_expand_case(2304, t);
    for (int t : {1, 3, 4, 8, 9})
        for (int n : {384, 1024}) failures += q8_short_case(n, t);
    failures += control_norm_case(2304, 7, 3);
    failures += control_norm_case(2048, 5, 3);
    failures += control_norm_case(4096, 2, 3);
    failures += control_norm_case(2304, 512, 1);
    for (int states : {2, 3, 4}) {
        failures += depth_pair_case(2304, 1, states, 1, true);
        failures += depth_pair_case(2304, 4, states, 3, true);
    }
    for (int h = 256; h <= 2304; h += 256) {
        failures += depth_pair_case(h, 3, 3, 1, true);
        failures += depth_pair_case(h, 16, 4, 3, true);
    }
    failures += depth_pair_case(256, 16, 3, 3, true);
    failures += depth_pair_case(2304, 17, 3, 3, false);
    failures += depth_pair_case(2312, 1, 3, 1, false);
    failures += depth_pair_case(2304, 3, 1, 1, false);
    failures += depth_pair_case(2304, 3, 3, 2, false);
    failures += depth_mix_case(2304, 1, 1, 1, 11u);
    failures += depth_mix_case(2312, 4, 6, 1, 12u);
    failures += depth_mix_case(2304, 6, 7, 1, 13u);
    failures += depth_mix_case(2304, 3, 5, 3, 21u);
    failures += depth_mix_case(2304, 3, 2, 1, 101u);
    failures += depth_mix_case(2304, 4, 3, 1, 102u);
    failures += depth_mix_case(2304, 8, 4, 1, 103u);
    failures += depth_mix_case(2304, 13, 5, 1, 104u);
    failures += depth_mix_case(2304, 16, 6, 1, 105u);
    failures += depth_mix_case(2304, 17, 4, 1, 106u);
    failures += depth_mix_case(2304, 2, 12, 4, 31u);
    failures += depth_mix_case(1032, 9, 2, 2, 32u);
    failures += depth_mix_case(2304, 8, 3, 4, 33u);
    failures += depth_mix_case(2304, 3, 2, 1, 37u);
    failures += depth_mix_case(2304, 4, 4, 1, 38u);
    // Two live bank states and four message queries in a repeated core visit.
    failures += depth_mix_case(2304, 4, 2, 4, 34u);
    // Only eight output channels live in the last CTA. The other warps must
    // still contribute all query weights before the output guard.
    failures += depth_mix_case(264, 3, 12, 4, 35u);
    failures += depth_mix_case(8, 1, 5, 3, 36u);
    for (int longest : {32, 33, 90, 128}) {
        failures += joint_kv_case(false, longest);
        failures += joint_kv_case(true, longest);
    }
    failures += conv_case(1024, 8, false, 41u);
    failures += conv_case(1024, 8, true, 51u);
    failures += conv_case(2304, 1, false, 61u);
    failures += conv_case(1032, 8, true, 62u, true);
    failures += conv_case(2304, 1, false, 63u, true);
    // In-place output convolution followed by two short calls consuming its state.
    failures += conv_case(2304, 1, false, 464u, true, 31);
    failures += conv_case(2304, 1, false, 465u, true, 32);
    failures += conv_case(2304, 1, false, 466u, true, 67);
    failures += conv_case(1032, 1, false, 467u, true, 71);
    failures += conv_batch_case(1024, 8, 2, 65u);
    failures += conv_batch_case(1024, 8, 8, 66u);
    for (int accepted = 1; accepted <= 8; ++accepted) { failures += conv_refused_case(accepted); }
    failures += control_case(2304, 192, 261u);
    failures += control_case(2051, 195, 262u);
    failures += control_case(1032, 5, 66u);
    failures += control_case(4096, 2, 67u);
    failures += control_case(4104, 2, 68u);
    for (int t : {1, 2, 3, 4, 5, 6, 7, 8, 9, 21, 128}) {
        for (const int rows : {4, 16}) {
            failures += conv_add_case(t, false, rows);
            failures += conv_add_case(t, true, rows);
        }
        failures += conv_pair_case(t, true);
        failures += conv_pair_case(t, false);
    }
    for (int t : {3, 4, 9, 15, 16, 24, 32, 33}) {
        failures += conv_prefix_case(t);
        failures += conv_pair_case(t, true, 256);
    }
    for (int t : {16, 17, 31, 32, 33, 65, 257}) {
        failures += conv_pair_case(t, true, 512);
        failures += conv_pair_case(t, false, 512);
    }
    failures += conv_pair_case(33, true, 520);
    failures += conv_strip_case();
    for (bool common : {false, true}) {
        for (const int t : {1, 4, 7, 8, 9}) failures += message_pairs_case(2304, t, common);
        // Long resident message rows and both neighboring widths.
        failures += message_pairs_case(2304, 17, common);
        failures += message_pairs_case(2304, 43, common);
        failures += message_pairs_case(2302, 19, common);
        failures += message_pairs_case(2306, 19, common);
        failures += message_pairs_case(2302, 4, common);
        failures += message_pairs_case(2306, 4, common);
        failures += message_pairs_case(1536, 13, common);
        failures += message_pairs_case(512, 1, common);
    }
    failures += control_case(2304, 3, 71u);
    failures += control_case(2304, 8, 195u);
    failures += control_case(2304, 9, 196u);
    failures += control_case(2818, 11, 263u);
    failures += control_case(3073, 5, 264u);
    failures += filter_cache_case(129, false, false, 4);
    failures += filter_cache_case(177, true, true, 256);
    failures += filter_cache_case(239, true, false, 8);
    failures += filter_cache_case(191, false, true, 4);
    for (int t = 1; t <= 8; ++t) {
        failures += conv_prepare_case(t, 24, 8, 16);
        failures += prepare_append_case(t, false);
        failures += prepare_append_case(t, true);
        failures += conv_prepare_case(t, 15, 5, 4);
    }
    for (int t : {42, 43, 64}) {
        failures += prepare_append_case(t, false, true);
        failures += prepare_append_case(t, true, true);
    }
    // 12,288 query rows. Exercise the saturated half-warp
    // path with direct writes as well as an odd-head control.
    failures += prepare_append_case(64, false, true, 64);
    failures += prepare_append_case(64, true, true, 64);
    failures += prepare_append_case(64, true, true, 63);
    failures += prepare_case(true, 81u);
    failures += prepare_case(true, 83u, 15, 6);      // two unused warps in the final CTA
    failures += prepare_case(false, 84u, 12, 4, 17); // generic relative width
    failures += prepare_case(false, 91u);
    failures += append_columns_case(64);
    failures += append_columns_case(65);
    for (int t : {1, 3, 4, 8, 9}) failures += sink_case(24, 2304, t);
    failures += sink_case(8, 1024, 4);
    failures += sink_case(64, 4096, 3);
    failures += sink_case(17, 2304, 4);
    failures += sink_case(24, 2248, 4);
    failures += attention_case(0, 16, 101u, KvLayout::Ring);  // the bias ends below the context
    failures += attention_case(8, 8, 111u, KvLayout::Ring);   // a ring of window + chunk - 1 slots
    failures += attention_case(0, 128, 121u, KvLayout::Ring); // every distance biased
    failures += attention_case(8, 8, 131u, KvLayout::Images); // two sequences, a ring image each
    failures += attention_case(0, 64, 141u, KvLayout::Paged);
    failures += attention_case(0, 33, 143u, KvLayout::Paged, 1);
    failures += attention_case(0, 11, 144u, KvLayout::Ring, 7);
    failures += attention_case(0, 17, 145u, KvLayout::Ring, 13); // two sequences in a page pool
    // 48 queries: enough blocks without key splits (the one-split path writes the output itself).
    failures += attention_case(0, 64, 151u, KvLayout::Ring, 48);
    failures += attention_case(0, 17, 152u, KvLayout::Paged, 4, 8);
    failures += attention_case(0, 71, 153u, KvLayout::Ring, 5, 16);
    failures += attention_case(0, 67, 154u, KvLayout::Ring, 4, 32);
    failures += attention_case(9, 9, 155u, KvLayout::Images, 2, 24, 64);
    // D128 gated joins with a short history (possibly empty splits)
    // and a wider batch, including a non-three-head GQA group.
    failures += attention_case(5, 5, 252u, KvLayout::Images, 2);
    failures += attention_case(0, 100, 253u, KvLayout::Paged, 6, 32);
    // More columns than a launch of the invariant profile takes.
    failures += attention_case(0, 40, 156u, KvLayout::Paged, 50);
    // Decode, G3 D128. At T9, row zero starts at position 142. A window of 128
    // starts at key 15, with the last virtual key of page zero paired with the first
    // of page one. These pages are scattered. The bias also starts at key 64.
    failures += attention_case(128, 79, 163u, KvLayout::Paged, 9);
    // Capacity 23. Key 45 wraps into 46 inside an odd-width window.
    failures += attention_case(19, 13, 164u, KvLayout::Images, 5);
    // A full layer with 22 columns per request covers repeated pairs per warp
    // and odd tails while staying below the prompt path.
    failures += attention_case(0, 83, 165u, KvLayout::Paged, 22);
    // Below the prompt threshold, 496 groups fit one key split on
    // devices of up to 248 SMs. Compare the fused output with the
    // separate BF16 round trip and sigmoid for both cache layouts.
    failures += attention_case(0, 101, 240u, KvLayout::Paged, 31);
    failures += attention_case(19, 19, 241u, KvLayout::Images, 31);
    // A one-key tail and a full group mixing a second key with zero positional bias.
    failures += attention_case(1, 1, 171u, KvLayout::Ring, 1);
    failures += attention_case(0, 1, 172u, KvLayout::Paged, 4);
    // A prompt's tiles: the window's edge and the bias's inside one, page pools, fewer rows than a
    // tile's, one to four query heads a key head.
    // A ragged second query tile with two staged cache planes on
    // supported devices. Exercise a page boundary and a single image.
    failures += attention_case(0, 68, 274u, KvLayout::Paged, 35);
    failures += attention_case(17, 17, 275u, KvLayout::Ring, 42);
    failures += attention_wide<1025, 1087>();
    // Reverse the grid over a full prompt without history. This ends
    // one token before a complete group of thirty wide tiles.
    failures += attention_wide<1279, 0>();
    failures += attention_case(37, 37, 157u, KvLayout::Images, 45);
    failures += attention_case(70, 33, 158u, KvLayout::Ring, 61);
    failures += attention_case(0, 200, 159u, KvLayout::Paged, 140);
    failures += attention_case(0, 90, 160u, KvLayout::Paged, 75, 8);
    // Boundaries of the two-page G3 prompt schedule.
    for (int t : {64, 65, 127, 128, 129})
        failures += attention_case(0, 91, 352u + t, KvLayout::Paged, t);
    failures += attention_case(0, 21, 161u, KvLayout::Images, 33, 16);
    failures += attention_case(40, 40, 162u, KvLayout::Images, 47, 32);
    std::cout << (failures ? "FAIL" : "OK") << " inkling2\n";
    return failures ? 1 : 0;
}
