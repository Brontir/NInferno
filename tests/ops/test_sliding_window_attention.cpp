#include "ninferno/ops/sliding_window_attention.h"

#include "ninferno/ops/kv_cache_append.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/oracle.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {
constexpr int Lanes = 8;
// The profile under test (use_profile): D128 with 32/8 heads, then D64 with 64/8 (#564), then
// D128 with 16/2 (Qwen4's DFlash2 drafter), whose block is causal (Causal) or symmetric.
int D       = 128;
int Hq      = 32;
int Hkv     = 8;
float Scale = 0.08838834764831844055f;
ops::AttentionHeadGeometry Geometry{D, Hq, Hkv};
bool Causal = false;
// The error bound of one output element, derived from the kernel's arithmetic (not fitted). With
// w_j the exact softmax weights and M = sum_j w_j |v_j| (the oracle run on |v|):
//   * P enters the PV MMA as FP16 (relative rounding <= 2^-11) while the row sum adds the FP32 p:
//     <= 2^-11 M;
//   * scores are FP32 sums of D exact BF16 products: |ds| <= scale D 2^-24 |q| |k| (Cauchy-Schwarz
//     over the largest query and key norms), moving every weight by a factor within e^(+-2 ds):
//     <= 2 ds M (2 ds e^(2 ds), ds << 1);
//   * ex2.approx and the split merge's FP32 rescales: relative <= 2^-20 a weight: <= 2^-20 M;
//   * V is exact in FP16 (FP16 rings, BF16 query rows inside FP16 range), PV accumulates in FP32.
// That is acc = (2^-11 + 2 ds + 2^-20) M before the store; the BF16 store adds at most half a BF16
// ulp of the stored value, 2^-8 (|ref| + acc).
constexpr double kPRounding = 1.0 / 2048.0, kApprox = 1.0 / 1048576.0, kHalfUlp = 1.0 / 256.0;

int verify_bound(const std::string& label, const std::vector<double>& got,
                 const std::vector<double>& ref, const std::vector<double>& magnitude,
                 double score_error) {
    int bad        = 0;
    double worst   = 0.0;
    std::size_t at = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::cerr << label << ": non-finite value at index " << i << '\n';
            return 1;
        }
        const double acc   = (kPRounding + 2.0 * score_error + kApprox) * magnitude[i];
        const double bound = acc + kHalfUlp * (std::fabs(ref[i]) + acc) + 1e-30;
        const double ratio = std::fabs(got[i] - ref[i]) / bound;
        if (ratio > worst) {
            worst = ratio;
            at    = i;
        }
        if (ratio > 1.0) ++bad;
    }
    if (bad) {
        std::cerr << label << ": " << bad << " element(s) past the derived bound; worst index "
                  << at << " actual=" << got[at] << " reference=" << ref[at]
                  << " |err|/bound=" << worst << '\n';
        return 1;
    }
    return 0;
}

// The largest L2 norm of `rows` rows of D values.
double max_row_norm(const std::vector<float>& x) {
    double best = 0.0;
    for (std::size_t row = 0; row + D <= x.size(); row += D) {
        double sum = 0.0;
        for (int d = 0; d < D; ++d) sum += double(x[row + d]) * x[row + d];
        best = std::max(best, std::sqrt(sum));
    }
    return best;
}
constexpr std::array<int, 8> LaneOrder{7, 0, 4, 2, 6, 1, 5, 3};

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& v) {
    std::vector<std::uint16_t> bits(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) bits[i] = f32_to_bf16(v[i]);
    return bits;
}

std::vector<std::uint16_t> fp16_bits(std::vector<float>& v) {
    std::vector<std::uint16_t> bits(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        const __half h = __float2half_rn(v[i]);
        std::memcpy(&bits[i], &h, sizeof(h));
        // Persistent V is represented FP16, independently of its producer's earlier BF16 value.
        v[i] = __half2float(h);
    }
    return bits;
}

// Int8Group64 ring rows (core/cyclic_kv_cache.h): per lane the codes [D] x padded x heads, then
// the FP16 G64 scales [2] x padded x heads.
int Int8Row = D + 2 * (D / 64);

void use_profile(int d, int query_heads, int kv_heads = 8) {
    D        = d;
    Hq       = query_heads;
    Hkv      = kv_heads;
    Scale    = 1.0f / std::sqrt(static_cast<float>(d));
    Geometry = {D, Hq, Hkv};
    Int8Row  = D + 2 * (D / 64);
}

// One G64 group as the append kernels encode it: scale FP16-RNE(absmax / 127), codes RNE(x / scale)
// clamped to +-127; x becomes the decoded code * scale (rounded to the storage type by the caller).
__half quantize_group(float* x, std::int8_t* codes) {
    float m = 0.0f;
    for (int i = 0; i < 64; ++i) m = std::max(m, std::fabs(x[i]));
    const __half scale  = __float2half_rn(m > 0.0f ? m / 127.0f : 0.0f);
    const float shown   = __half2float(scale);
    const float inverse = shown > 0.0f ? 1.0f / shown : 0.0f;
    for (int i = 0; i < 64; ++i) {
        const int q =
            inverse == 0.0f
                ? 0
                : std::max(-127, std::min(127, static_cast<int>(std::nearbyint(x[i] * inverse))));
        codes[i] = static_cast<std::int8_t>(q);
        x[i]     = static_cast<float>(q) * shown;
    }
    return scale;
}

// Encodes rows [lanes][heads][padded] of D values into the packed int8 lane layout.
std::vector<std::uint8_t> pack_int8(std::vector<float>& x, int padded) {
    const std::size_t rows = static_cast<std::size_t>(padded) * Hkv;
    std::vector<std::uint8_t> out(Lanes * rows * Int8Row, 0);
    for (int lane = 0; lane < Lanes; ++lane)
        for (std::size_t row = 0; row < rows; ++row)
            for (int g = 0; g < D / 64; ++g) {
                float* values           = &x[(lane * rows + row) * D + g * 64];
                std::uint8_t* lane_base = out.data() + lane * rows * Int8Row;
                const __half scale      = quantize_group(
                    values, reinterpret_cast<std::int8_t*>(lane_base + row * D + g * 64));
                std::memcpy(lane_base + rows * D + (row * 2 + g) * 2, &scale, 2);
            }
    return out;
}

struct Cache {
    int window, padded;
    bool boundary;
    bool int8;
    std::vector<float> k, v;
    std::vector<std::uint16_t> k_bits, v_bits;
    std::vector<std::uint8_t> k_packed, v_packed;
    GuardedDeviceBuffer device_k, device_v;

    std::size_t index(int lane, int head, int position, int d) const {
        return (((static_cast<std::size_t>(lane) * Hkv + head) * padded +
                 (position & (window - 1))) *
                D) +
               d;
    }

    Cache(int w, bool edge = false, bool i8 = false)
        : window(w), padded(w + 8), boundary(edge), int8(i8),
          k(static_cast<std::size_t>(D) * padded * Hkv * Lanes), v(k.size()),
          device_k(i8 ? k.size() / D * Int8Row : k.size() * 2),
          device_v(i8 ? v.size() / D * Int8Row : v.size() * 2) {
        if (!edge) {
            fill_uniform(k, 401U + w, -0.4f, 0.4f);
            fill_uniform(v, 503U + w, -0.8f, 0.8f);
        } else {
            for (int lane = 0; lane < Lanes; ++lane)
                for (int head = 0; head < Hkv; ++head)
                    for (int d = 0; d < D; ++d) {
                        v[index(lane, head, 0, d)] = 512.0f;
                        v[index(lane, head, 1, d)] = 256.0f;
                    }
        }
        round_to_bf16(k);
        round_to_bf16(v);
        if (int8) {
            // The oracle reads the decoded values as the kernel stages them: K as BF16, V as FP16.
            k_packed = pack_int8(k, padded);
            v_packed = pack_int8(v, padded);
            round_to_bf16(k);
            (void)fp16_bits(v);
            device_k.copy_from_host(k_packed.data(), k_packed.size());
            device_v.copy_from_host(v_packed.data(), v_packed.size());
            return;
        }
        k_bits = bf16_bits(k);
        v_bits = fp16_bits(v);
        device_k.copy_from_host(k_bits.data(), k_bits.size() * 2);
        device_v.copy_from_host(v_bits.data(), v_bits.size() * 2);
    }

    CyclicKVCacheLayerView view() {
        if (int8) {
            return {.k        = Tensor(device_k.data(), DType::I8, {Int8Row, padded, Hkv, Lanes}),
                    .v        = Tensor(device_v.data(), DType::I8, {Int8Row, padded, Hkv, Lanes}),
                    .capacity = static_cast<std::uint32_t>(window),
                    .padded_capacity = static_cast<std::uint32_t>(padded),
                    .num_kv_heads    = Hkv,
                    .head_dim        = D,
                    .lane_capacity   = Lanes,
                    .int8            = true};
        }
        return {.k               = Tensor(device_k.data(), DType::BF16, {D, padded, Hkv, Lanes}),
                .v               = Tensor(device_v.data(), DType::FP16, {D, padded, Hkv, Lanes}),
                .capacity        = static_cast<std::uint32_t>(window),
                .padded_capacity = static_cast<std::uint32_t>(padded),
                .num_kv_heads    = Hkv,
                .head_dim        = D,
                .lane_capacity   = Lanes};
    }

    int verify() const {
        int failures =
            device_k.verify_guards("context K guards") + device_v.verify_guards("context V guards");
        if (int8) {
            failures +=
                verify_exact("int8 context K unchanged",
                             from_device<std::uint8_t>(device_k.data(), k_packed.size()), k_packed);
            failures +=
                verify_exact("int8 context V unchanged",
                             from_device<std::uint8_t>(device_v.data(), v_packed.size()), v_packed);
            return failures;
        }
        failures +=
            verify_exact("context K unchanged",
                         from_device<std::uint16_t>(device_k.data(), k_bits.size()), k_bits);
        failures +=
            verify_exact("context V unchanged",
                         from_device<std::uint16_t>(device_v.data(), v_bits.size()), v_bits);
        return failures;
    }
};

// One naive FP64 oracle for both cache windows, every route, and every execution mode. The
// cached interval and |key_position-query_position| predicate come from the public formula.
std::vector<double> oracle(const Cache& cache, int width, int batch, const std::vector<float>& q,
                           const std::vector<float>& qk, const std::vector<float>& qv,
                           const std::vector<int>& positions, const std::vector<int>& valid,
                           const std::vector<int>& lanes, bool magnitude = false) {
    // magnitude: the same weights over |v| (M of the error bound).
    const auto value_of = [magnitude](double x) { return magnitude ? std::fabs(x) : x; };
    std::vector<double> out(static_cast<std::size_t>(D) * Hq * width * batch, 0.0);
    std::vector<std::thread> workers;
    for (int b = 0; b < batch; ++b)
        workers.emplace_back([&, b] {
            if (valid[b] == 0) return;
            const int length        = positions[b * width];
            const int start         = std::max(0, length - cache.window);
            const int context_count = length - start;
            for (int token = 0; token < valid[b]; ++token) {
                const int p = positions[b * width + token];
                naive_dense_softmax_attention(
                    Geometry, 1, context_count + valid[b], static_cast<double>(Scale),
                    [&](int d, int h, int) {
                        return static_cast<double>(
                            q[((static_cast<std::size_t>(b) * width + token) * Hq + h) * D + d]);
                    },
                    [&](int d, int h, int key) {
                        return key < context_count
                                   ? static_cast<double>(
                                         cache.k[cache.index(lanes[b], h, start + key, d)])
                                   : static_cast<double>(qk[((static_cast<std::size_t>(b) * width +
                                                              key - context_count) *
                                                                 Hkv +
                                                             h) *
                                                                D +
                                                            d]);
                    },
                    [&](int d, int h, int key) {
                        return value_of(
                            key < context_count
                                ? static_cast<double>(
                                      cache.v[cache.index(lanes[b], h, start + key, d)])
                                : static_cast<double>(qv[((static_cast<std::size_t>(b) * width +
                                                           key - context_count) *
                                                              Hkv +
                                                          h) *
                                                             D +
                                                         d]));
                    },
                    [&](int, int key) {
                        // A causal block: query row j visible to token i only when j <= i.
                        if (Causal && key >= context_count && key - context_count > token)
                            return false;
                        const int kp = key < context_count
                                           ? start + key
                                           : positions[b * width + key - context_count];
                        return std::abs(static_cast<std::int64_t>(kp) - p) < cache.window;
                    },
                    [&](int d, int h, int, double value) {
                        out[((static_cast<std::size_t>(b) * width + token) * Hq + h) * D + d] =
                            value;
                    });
            }
        });
    for (auto& worker : workers) worker.join();
    return out;
}

enum class Prefix { Full, Mixed, Zero };

int run_case(Cache& cache, int width, int batch, int base_context, int envelope_max, Prefix prefix,
             bool replay, std::size_t* observed = nullptr) {
    const std::size_t q_count  = static_cast<std::size_t>(D) * Hq * width * batch;
    const std::size_t kv_count = static_cast<std::size_t>(D) * Hkv * width * batch;
    std::vector<float> q(q_count), qk(kv_count), qv(kv_count);
    if (!cache.boundary) {
        fill_uniform(q, 101U + width * 131 + batch, -0.35f, 0.35f);
        fill_uniform(qk, 211U + width * 137 + batch, -0.4f, 0.4f);
        fill_uniform(qv, 307U + width * 139 + batch, -0.8f, 0.8f);
    } else {
        for (int b = 0; b < batch; ++b)
            for (int h = 0; h < Hkv; ++h)
                for (int d = 0; d < D; ++d)
                    qv[((static_cast<std::size_t>(b) * width + width - 1) * Hkv + h) * D + d] =
                        64.0f;
    }
    round_to_bf16(q);
    round_to_bf16(qk);
    round_to_bf16(qv);
    const auto q_base = bf16_bits(q), k_base = bf16_bits(qk), v_base = bf16_bits(qv);
    std::vector<int> lengths(batch), positions(width * batch), valid(batch), lanes(batch);
    constexpr std::array<int, 8> small_lengths{0, 1, 31, 32, 63, 64, 95, 96};
    for (int b = 0; b < batch; ++b) {
        lengths[b] = base_context < 0 ? small_lengths[(b + width) % 8]
                                      : (cache.boundary || batch == 1 || b % 3 == 0 ? base_context
                                         : b % 3 == 1 ? std::max(0, base_context - 63)
                                                      : std::min(128, base_context));
        valid[b]   = prefix == Prefix::Zero   ? 0
                     : prefix == Prefix::Full ? width
                     : b % 4 == 0             ? width
                     : b % 4 == 1             ? std::max(1, width - 1)
                     : b % 4 == 2             ? 1
                                              : 0;
        lanes[b]   = LaneOrder[b];
    }
    const ops::SlidingWindowAttentionExecutionEnvelope envelope{
        0, static_cast<std::uint32_t>(envelope_max)};
    const auto capacity = ops::sliding_window_attention_workspace_capacity_bytes(
        Geometry, cache.window, envelope, width, width, batch);
    GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 1));
    DeviceArena workspace(DeviceSpan{scratch.data(), std::max<std::size_t>(capacity, 1)});
    GuardedDeviceBuffer dq(q_count * 2), dk(kv_count * 2), dv(kv_count * 2),
        dp(positions.size() * 4), dvalid(batch * 4), dlane(batch * 4), output(q_count * 2);
    Tensor tq(dq.data(), DType::BF16, {D, Hq, width, batch}),
        tk(dk.data(), DType::BF16, {D, Hkv, width, batch}),
        tv(dv.data(), DType::BF16, {D, Hkv, width, batch});
    Tensor tp(dp.data(), DType::I32, {width, batch}), tvalid(dvalid.data(), DType::I32, {batch}),
        tlane(dlane.data(), DType::I32, {batch}),
        to(output.data(), DType::BF16, {D, Hq, width, batch});
    auto context = cache.view();
    DeviceContext device;
    const auto launch = [&] {
        ops::sliding_window_attention(tq, tk, tv, tp, tvalid, tlane, Geometry, cache.window, Scale,
                                      context, envelope, workspace, to, device.stream, Causal);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    int failures = 0;
    for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
        if (phase)
            for (int b = 0; b < batch; ++b) {
                lengths[b] = (b % 2 == 0 ? 17 : lengths[b] + 17) % (envelope_max + 1);
                lanes[b]   = LaneOrder[(b + 3) % 8];
                if (prefix != Prefix::Zero) valid[b] = valid[b] == 0 ? width : valid[b] - 1;
            }
        for (int b = 0; b < batch; ++b)
            for (int t = 0; t < width; ++t)
                positions[b * width + t] = t < valid[b] ? lengths[b] + t : -1234567;
        auto q_bits = q_base, k_bits = k_base, v_bits = v_base;
        auto value = qv;
        if (phase) {
            for (auto& bits : v_bits) bits ^= 0x8000;
            for (auto& x : value) x = -x;
        }
        // Inert physical tails may contain arbitrary bits, including NaNs.
        for (int b = 0; b < batch; ++b)
            for (int t = valid[b]; t < width; ++t) {
                std::fill_n(q_bits.begin() + (static_cast<std::size_t>(b) * width + t) * Hq * D,
                            Hq * D, 0x7fc1);
                std::fill_n(k_bits.begin() + (static_cast<std::size_t>(b) * width + t) * Hkv * D,
                            Hkv * D, 0x7fc1);
                std::fill_n(v_bits.begin() + (static_cast<std::size_t>(b) * width + t) * Hkv * D,
                            Hkv * D, 0x7fc1);
            }
        dq.copy_from_host(q_bits.data(), q_bits.size() * 2);
        dk.copy_from_host(k_bits.data(), k_bits.size() * 2);
        dv.copy_from_host(v_bits.data(), v_bits.size() * 2);
        dp.copy_from_host(positions.data(), positions.size() * 4);
        dvalid.copy_from_host(valid.data(), batch * 4);
        dlane.copy_from_host(lanes.data(), batch * 4);
        output.fill(0xff);
        scratch.fill(0xa7);
        cuda_synchronize();
        if (replay && phase == 0) {
            definition.capture(device.stream, launch);
            graph.instantiate(definition);
        }
        if (replay)
            graph.launch(device.stream);
        else
            launch();
        cuda_synchronize(device.stream);
        const auto expected = oracle(cache, width, batch, q, qk, value, positions, valid, lanes);
        const std::string label =
            std::string(cache.int8 ? "SWA int8" : "SWA") + " D" + std::to_string(D) + " " +
            std::to_string(Hq) + "/" + std::to_string(Hkv) + (Causal ? " causal" : "") +
            " window=" + std::to_string(cache.window) + " W=" + std::to_string(width) +
            " B=" + std::to_string(batch) + " L=" + std::to_string(base_context) +
            " envelope=" + std::to_string(envelope_max) + (replay ? " graph " : " eager ") +
            std::to_string(phase);
        const auto magnitude =
            oracle(cache, width, batch, q, qk, value, positions, valid, lanes, true);
        const double score_error = static_cast<double>(Scale) * D * std::ldexp(1.0, -24) *
                                   max_row_norm(q) *
                                   std::max(max_row_norm(qk), max_row_norm(cache.k));
        failures += verify_bound(label, from_device_bf16(output.data(), q_count), expected,
                                 magnitude, score_error);
        const auto out_bits = from_device<std::uint16_t>(output.data(), q_count);
        bool zero           = true;
        for (int b = 0; b < batch; ++b)
            for (int t = valid[b]; t < width; ++t)
                for (int i = 0; i < Hq * D; ++i)
                    zero = zero &&
                           out_bits[(static_cast<std::size_t>(b) * width + t) * Hq * D + i] == 0;
        if (!zero) {
            std::cerr << label << ": inert tail is not exact zero\n";
            ++failures;
        }
        failures += output.verify_guards(label) + scratch.verify_guards(label + " scratch");
        if (workspace.used() != 0 || workspace.peak_used() != capacity) {
            std::cerr << label << ": workspace query/scope mismatch\n";
            ++failures;
        }
        if (observed) *observed = std::max(*observed, workspace.peak_used());
        failures += verify_exact((label + " q unchanged").c_str(),
                                 from_device<std::uint16_t>(dq.data(), q_count), q_bits);
        failures += verify_exact((label + " query K unchanged").c_str(),
                                 from_device<std::uint16_t>(dk.data(), kv_count), k_bits);
        failures += verify_exact((label + " query V unchanged").c_str(),
                                 from_device<std::uint16_t>(dv.data(), kv_count), v_bits);
        failures += verify_exact((label + " positions unchanged").c_str(),
                                 from_device<int>(dp.data(), positions.size()), positions);
        failures += verify_exact((label + " valid unchanged").c_str(),
                                 from_device<int>(dvalid.data(), batch), valid);
        failures += verify_exact((label + " lanes unchanged").c_str(),
                                 from_device<int>(dlane.data(), batch), lanes);
    }
    failures += dq.verify_guards("Q guards") + dk.verify_guards("query K guards") +
                dv.verify_guards("query V guards") + dp.verify_guards("positions guards") +
                dvalid.verify_guards("valid guards") + dlane.verify_guards("lanes guards");
    return failures;
}

// kv_cache_append_prefix into an int8 ring: codes and scales equal the host encoding exactly,
// including a write that wraps the ring and lanes the call does not name staying untouched.
int append_int8_case(int window, int width, int batch, int first) {
    const int padded       = window + 8;
    const std::size_t rows = static_cast<std::size_t>(padded) * Hkv;
    std::vector<float> ring(static_cast<std::size_t>(D) * rows * Lanes, 0.0f);
    std::vector<float> ring_v(ring.size(), 0.0f);
    std::vector<std::uint8_t> expect_k(Lanes * rows * Int8Row, 0x5a), expect_v(expect_k);
    const std::size_t kv_count = static_cast<std::size_t>(D) * Hkv * width * batch;
    std::vector<float> k(kv_count), v(kv_count);
    fill_uniform(k, 900U + width, -2.0f, 2.0f);
    fill_uniform(v, 901U + width, -3.0f, 3.0f);
    round_to_bf16(k);
    round_to_bf16(v);
    std::vector<int> positions(width * batch), counts(batch), lanes(batch);
    for (int b = 0; b < batch; ++b) {
        counts[b] = width - (b % 2);
        lanes[b]  = LaneOrder[b];
        for (int t = 0; t < width; ++t) positions[b * width + t] = first + 37 * b + t;
    }
    for (int b = 0; b < batch; ++b)
        for (int t = 0; t < counts[b]; ++t)
            for (int h = 0; h < Hkv; ++h) {
                const int slot        = positions[b * width + t] & (window - 1);
                const std::size_t row = static_cast<std::size_t>(h) * padded + slot;
                std::uint8_t* lk      = expect_k.data() + lanes[b] * rows * Int8Row;
                std::uint8_t* lv      = expect_v.data() + lanes[b] * rows * Int8Row;
                for (int g = 0; g < D / 64; ++g) {
                    std::array<float, 64> xk{}, xv{};
                    for (int i = 0; i < 64; ++i) {
                        const std::size_t src =
                            ((static_cast<std::size_t>(b) * width + t) * Hkv + h) * D + g * 64 + i;
                        xk[i] = k[src];
                        xv[i] = v[src];
                    }
                    const __half sk = quantize_group(
                        xk.data(), reinterpret_cast<std::int8_t*>(lk + row * D + g * 64));
                    const __half sv = quantize_group(
                        xv.data(), reinterpret_cast<std::int8_t*>(lv + row * D + g * 64));
                    std::memcpy(lk + rows * D + (row * 2 + g) * 2, &sk, 2);
                    std::memcpy(lv + rows * D + (row * 2 + g) * 2, &sv, 2);
                }
            }
    GuardedDeviceBuffer ck(expect_k.size()), cv(expect_v.size()), dk(kv_count * 2),
        dv(kv_count * 2), dp(positions.size() * 4), dc(batch * 4), dl(batch * 4);
    ck.fill(0x5a);
    cv.fill(0x5a);
    const auto kb = bf16_bits(k), vb = bf16_bits(v);
    dk.copy_from_host(kb.data(), kb.size() * 2);
    dv.copy_from_host(vb.data(), vb.size() * 2);
    dp.copy_from_host(positions.data(), positions.size() * 4);
    dc.copy_from_host(counts.data(), batch * 4);
    dl.copy_from_host(lanes.data(), batch * 4);
    const CyclicKVCacheLayerView view{
        .k               = Tensor(ck.data(), DType::I8, {Int8Row, padded, Hkv, Lanes}),
        .v               = Tensor(cv.data(), DType::I8, {Int8Row, padded, Hkv, Lanes}),
        .capacity        = static_cast<std::uint32_t>(window),
        .padded_capacity = static_cast<std::uint32_t>(padded),
        .num_kv_heads    = Hkv,
        .head_dim        = D,
        .lane_capacity   = Lanes,
        .int8            = true};
    DeviceContext device;
    ops::kv_cache_append_prefix(
        Tensor(dk.data(), DType::BF16, {D, Hkv, width, batch}),
        Tensor(dv.data(), DType::BF16, {D, Hkv, width, batch}),
        Tensor(dp.data(), DType::I32, {width, batch}), Tensor(dc.data(), DType::I32, {batch}),
        Tensor(dl.data(), DType::I32, {batch}),
        {static_cast<std::uint32_t>(width - 1), static_cast<std::uint32_t>(width)}, view,
        device.stream);
    cuda_synchronize(device.stream);
    const std::string label = "int8 ring append window=" + std::to_string(window) +
                              " W=" + std::to_string(width) + " B=" + std::to_string(batch);
    int failures = verify_exact((label + " K").c_str(),
                                from_device<std::uint8_t>(ck.data(), expect_k.size()), expect_k);
    failures += verify_exact((label + " V").c_str(),
                             from_device<std::uint8_t>(cv.data(), expect_v.size()), expect_v);
    failures += ck.verify_guards(label + " K guards") + cv.verify_guards(label + " V guards");
    return failures;
}

// kv_cache_append_prefix into a BF16 ring at the profile under test: K bit for bit and V as
// FP16_RNE(BF16) at slot p mod window, every other byte untouched (#564: the D64 ring).
int append_bf16_case(int window, int width, int batch, int first) {
    const int padded       = window + 8;
    const std::size_t rows = static_cast<std::size_t>(padded) * Hkv;
    const std::size_t ring = static_cast<std::size_t>(D) * rows * Lanes;
    std::vector<std::uint16_t> expect_k(ring, 0x5a5a), expect_v(ring, 0x5a5a);
    const std::size_t kv_count = static_cast<std::size_t>(D) * Hkv * width * batch;
    std::vector<float> k(kv_count), v(kv_count);
    fill_uniform(k, 700U + width, -2.0f, 2.0f);
    fill_uniform(v, 701U + width, -3.0f, 3.0f);
    round_to_bf16(k);
    round_to_bf16(v);
    std::vector<int> positions(width * batch), counts(batch), lanes(batch);
    for (int b = 0; b < batch; ++b) {
        counts[b] = width - (b % 2);
        lanes[b]  = LaneOrder[b];
        for (int t = 0; t < width; ++t) positions[b * width + t] = first + 37 * b + t;
    }
    const auto kb = bf16_bits(k);
    auto v_copy   = v;
    const auto vh = fp16_bits(v_copy);
    for (int b = 0; b < batch; ++b)
        for (int t = 0; t < counts[b]; ++t)
            for (int h = 0; h < Hkv; ++h) {
                const int slot = positions[b * width + t] & (window - 1);
                for (int d = 0; d < D; ++d) {
                    const std::size_t src =
                        ((static_cast<std::size_t>(b) * width + t) * Hkv + h) * D + d;
                    const std::size_t dst = static_cast<std::size_t>(lanes[b]) * rows * D +
                                            (static_cast<std::size_t>(h) * padded + slot) * D + d;
                    expect_k[dst] = kb[src];
                    expect_v[dst] = vh[src];
                }
            }
    GuardedDeviceBuffer ck(ring * 2), cv(ring * 2), dk(kv_count * 2), dv(kv_count * 2),
        dp(positions.size() * 4), dc(batch * 4), dl(batch * 4);
    ck.fill(0x5a);
    cv.fill(0x5a);
    const auto vb = bf16_bits(v);
    dk.copy_from_host(kb.data(), kb.size() * 2);
    dv.copy_from_host(vb.data(), vb.size() * 2);
    dp.copy_from_host(positions.data(), positions.size() * 4);
    dc.copy_from_host(counts.data(), batch * 4);
    dl.copy_from_host(lanes.data(), batch * 4);
    const CyclicKVCacheLayerView view{.k = Tensor(ck.data(), DType::BF16, {D, padded, Hkv, Lanes}),
                                      .v = Tensor(cv.data(), DType::FP16, {D, padded, Hkv, Lanes}),
                                      .capacity        = static_cast<std::uint32_t>(window),
                                      .padded_capacity = static_cast<std::uint32_t>(padded),
                                      .num_kv_heads    = Hkv,
                                      .head_dim        = D,
                                      .lane_capacity   = Lanes};
    DeviceContext device;
    ops::kv_cache_append_prefix(
        Tensor(dk.data(), DType::BF16, {D, Hkv, width, batch}),
        Tensor(dv.data(), DType::BF16, {D, Hkv, width, batch}),
        Tensor(dp.data(), DType::I32, {width, batch}), Tensor(dc.data(), DType::I32, {batch}),
        Tensor(dl.data(), DType::I32, {batch}),
        {static_cast<std::uint32_t>(width - 1), static_cast<std::uint32_t>(width)}, view,
        device.stream);
    cuda_synchronize(device.stream);
    const std::string label = "bf16 ring append D=" + std::to_string(D) +
                              " window=" + std::to_string(window) + " W=" + std::to_string(width) +
                              " B=" + std::to_string(batch);
    int failures =
        verify_exact((label + " K").c_str(), from_device<std::uint16_t>(ck.data(), ring), expect_k);
    failures +=
        verify_exact((label + " V").c_str(), from_device<std::uint16_t>(cv.data(), ring), expect_v);
    failures += ck.verify_guards(label + " K guards") + cv.verify_guards(label + " V guards");
    return failures;
}

int qualify() {
    int failures = 0;
    Cache cache(2048);
    for (int batch = 1; batch <= 8; ++batch) {
        const int maximum = batch % 2 ? 96 : 2048;
        std::array<std::size_t, 17> peaks{};
        for (int width = 1; width <= 16; ++width) {
            failures += run_case(cache, width, batch, -1, maximum, Prefix::Mixed,
                                 batch == 1 || batch == 8, &peaks[width]);
        }
        for (const auto [lo, hi] : {std::pair{1, 16}, std::pair{4, 5}, std::pair{8, 9}}) {
            const auto peak = *std::max_element(peaks.begin() + lo, peaks.begin() + hi + 1);
            if (peak !=
                ops::sliding_window_attention_workspace_capacity_bytes(
                    Geometry, 2048, {0, static_cast<std::uint32_t>(maximum)}, lo, hi, batch)) {
                std::cerr << "SWA interval capacity differs from observed peak\n";
                ++failures;
            }
        }
    }

    for (int width : {2, 3, 8, 16}) {
        failures += run_case(cache, width, 8, -1, 96, Prefix::Mixed, true);
        failures += run_case(cache, width, 1, -1, 2048, Prefix::Mixed, true);
    }
    for (int length : {64, 96, 97, 128})
        for (int batch : {1, 8})
            failures += run_case(cache, 3, batch, length, length, Prefix::Mixed, false);
    for (int width : {2, 8, 16})
        for (int batch : {1, 8}) {
            const int length = width == 16 ? 262144 : width == 8 ? 4103 : 2048;
            failures += run_case(cache, width, batch, length, 262144, Prefix::Mixed, true);
        }
    for (int width : {1, 3, 16})
        for (int batch : {1, 8})
            failures += run_case(cache, width, batch, 2048, 262144, Prefix::Zero, true);
    // Every width/CTA and batch dispatch boundary with full active split work.
    for (int width : {4, 5, 8, 9, 16})
        for (int batch = 1; batch <= 8; ++batch)
            failures += run_case(cache, width, batch, 2048, 2048, Prefix::Mixed, false);
    for (int width : {8, 9, 16})
        for (int batch : {1, 5, 6, 8})
            for (int length : {96, 97, 128, 129})
                failures += run_case(cache, width, batch, length, length, Prefix::Mixed, false);
    for (int width : {8, 9, 16})
        for (int batch : {2, 4, 6})
            for (int length : {511, 512, 513, 1024})
                failures += run_case(cache, width, batch, length, length, Prefix::Mixed, false);
    failures += cache.verify();
    Cache boundary(2048, true);
    for (int width : {2, 3, 16})
        failures += run_case(boundary, width, width == 3 ? 8 : 1, 2048, 2048, Prefix::Full, true);
    failures += boundary.verify();
    {
        Cache legacy(4096);
        failures += run_case(legacy, 1, 1, 0, 0, Prefix::Full, false);
        failures += run_case(legacy, 16, 1, 1, 1, Prefix::Full, false);
        failures += run_case(legacy, 8, 1, 96, 4096, Prefix::Full, true);
        failures += run_case(legacy, 16, 1, 4096, 4096, Prefix::Full, true);
        failures += run_case(legacy, 2, 2, 8194, 8194, Prefix::Mixed, true);
        failures += run_case(legacy, 8, 1, 65, 96, Prefix::Zero, true);
        failures += run_case(legacy, 8, 1, 4096, 4096, Prefix::Zero, true);
        // Below, at and above 512 output rows on a 32-head ring.
        for (int width : {7, 8, 9})
            for (int live : {127, 255, 256, 257, 991, 1023, 1024})
                failures += run_case(legacy, width, 2, live, 4096, Prefix::Full, true);
        failures += legacy.verify();
        Cache edge(4096, true);
        failures += run_case(edge, 2, 1, 4096, 4096, Prefix::Full, true);
        failures += edge.verify();
    }
    // The Int8Group64 ring (a DFlash drafter's sliding layers): the same cases against the decoded
    // values, every token count, the direct and split routes, both windows, and the append.
    {
        Cache ring(2048, false, true);
        for (int width = 1; width <= 16; ++width)
            failures += run_case(ring, width, width % 8 + 1, -1, width % 2 ? 96 : 2048,
                                 Prefix::Mixed, width == 1 || width == 16);
        for (int width : {2, 8, 16})
            for (int batch : {1, 8})
                failures += run_case(ring, width, batch, 4103, 262144, Prefix::Mixed, true);
        failures += ring.verify();
        Cache wide(4096, false, true);
        for (int width : {1, 5, 12, 16}) {
            failures += run_case(wide, width, 3, 4097, 8192, Prefix::Mixed, true);
        }
        failures += run_case(wide, 8, 1, 96, 4096, Prefix::Full, true);
        failures += run_case(wide, 16, 2, 8194, 8194, Prefix::Mixed, true);
        failures += wide.verify();
        Cache edge(2048, true, true);
        failures += run_case(edge, 3, 8, 2048, 2048, Prefix::Full, true);
        failures += edge.verify();
        // Same physical wrap on both sides of the short-prefix limit.
        for (const int width : {31, 32, 33}) {
            failures += append_int8_case(2048, width, 4, 2040);
            failures += append_int8_case(4096, width, 4, 4088);
        }
        // The last two-token CTA can be half live on either plane.
        for (int width : {1, 3, 7, 9, 41, 42, 43}) {
            failures += append_int8_case(2048, width, 3, 2046);
            failures += append_int8_case(4096, width, 3, 4085);
        }
        failures += append_int8_case(2048, 16, 3, 2040);
        failures += append_int8_case(4096, 7, 8, 0);
        failures += append_int8_case(2048, 1, 2, 5);
    }
    // #564: the D64 profile (gpt-oss's drafter, 64/8 heads, BF16 rings) over both windows, the
    // direct and split routes, every width, a wrapped ring and a full window.
    use_profile(64, 64);
    {
        Cache ring(4096);
        for (int width = 1; width <= 16; ++width)
            failures += run_case(ring, width, width % 8 + 1, -1, width % 2 ? 96 : 4096,
                                 Prefix::Mixed, width == 1 || width == 16);
        failures += run_case(ring, 16, 2, 8194, 8194, Prefix::Mixed, true);
        failures += run_case(ring, 8, 1, 4096, 4096, Prefix::Full, true);
        failures += run_case(ring, 16, 8, 4096, 262144, Prefix::Zero, true);
        failures += ring.verify();
        Cache narrow(2048);
        for (int batch : {1, 6, 8})
            failures += run_case(narrow, 16, batch, 2048, 2048, Prefix::Mixed, false);
        failures += run_case(narrow, 3, 1, -1, 96, Prefix::Mixed, true);
        // Two D64 rows per warp. Check full and partial validity, along
        // with replay using fewer live splits than the envelope reserves.
        failures += run_case(narrow, 7, 3, 97, 128, Prefix::Mixed, true);
        failures += run_case(narrow, 11, 5, 337, 511, Prefix::Full, true);
        failures += narrow.verify();
        failures += append_bf16_case(4096, 16, 3, 4090);
        failures += append_bf16_case(2048, 7, 8, 0);
        failures += append_bf16_case(4096, 1, 2, 5);
        failures += append_bf16_case(2048, 16, 1, 1);
    }
    // Qwen4-35B-A3B's DFlash2 drafter: D128, 16/2 heads (group 8: key tile 64 above 8 columns),
    // BF16 rings, its causal block and the symmetric one, both windows, the direct and split
    // routes, every width, wrapped rings, a full window, inert tails and graph replay.
    use_profile(128, 16, 2);
    for (const bool causal : {true, false}) {
        Causal = causal;
        Cache ring(2048);
        for (int width = 1; width <= 16; ++width)
            failures += run_case(ring, width, width % 8 + 1, -1, width % 2 ? 96 : 2048,
                                 Prefix::Mixed, width == 1 || width == 8 || width == 16);
        // Two warps of query rows at width four. The fifth uses staged Q.
        for (int width : {4, 5}) {
            failures += run_case(ring, width, 3, 97, 97, Prefix::Mixed, true);
            failures += run_case(ring, width, 3, 4103, 8192, Prefix::Full, true);
        }
        // Direct query tails consume one 16-key operand, even at width 16.
        for (int width : {1, 8, 9, 16}) {
            failures += run_case(ring, width, 1, 0, 96, Prefix::Full, true);
            failures += run_case(ring, width, 2, 63, 96, Prefix::Mixed, true);
        }
        for (int width : {8, 9, 16})
            for (int batch : {1, 4, 8}) {
                failures += run_case(ring, width, batch, 2048, 2048, Prefix::Mixed, false);
                failures += run_case(ring, width, batch, 4103, 262144, Prefix::Mixed, true);
            }
        failures += run_case(ring, 8, 8, 2048, 262144, Prefix::Zero, true);
        failures += run_case(ring, 8, 1, 2048, 2048, Prefix::Full, true);
        failures += ring.verify();
        Cache wide(4096);
        failures += run_case(wide, 8, 2, 8194, 8194, Prefix::Mixed, true);
        failures += run_case(wide, 16, 1, 96, 4096, Prefix::Full, true);
        failures += wide.verify();
        // The FP16 range edge: large V at the window's far end and in the last query row.
        Cache edge(2048, true);
        for (int width : {3, 8, 16})
            failures += run_case(edge, width, width == 3 ? 8 : 1, 2048, 2048, Prefix::Full, true);
        failures += edge.verify();
    }
    Causal = false;
    failures += append_bf16_case(2048, 8, 3, 2040);
    failures += append_bf16_case(2048, 16, 8, 0);
    use_profile(128, 32);
    failures += append_bf16_case(2048, 16, 3, 2040);
    failures += append_bf16_case(4096, 1, 8, 4095);
    return failures;
}
} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: CUDA device unavailable\n";
        return 77;
    }
    try {
        const int failures = qualify();
        std::cout << (failures == 0 ? "PASS" : "FAIL") << " sliding_window_attention\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "sliding_window_attention: " << error.what() << '\n';
        return 1;
    }
}
