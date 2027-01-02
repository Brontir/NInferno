#include "core/device.h"
#include "ninferno/ops/embedding.h"
#include "ninferno/ops/gemma4_fused.h"
#include "ninferno/ops/gemma4_ple_gate.h"
#include "ninferno/ops/gemma4_ple_output.h"
#include "ninferno/ops/residual_add.h"
#include "ninferno/ops/rmsnorm.h"
#include "ninferno/ops/embedding.h"
#include "ops/gemma4_fused/vec_input.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"
#include "ops/oracle.h"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

// BF16 carries eight significand bits (2^-8 = 3.9e-3). Every output here is rounded once from
// an FP32 interior; the relative term carries that rounding and the FP32 reduction, the absolute
// floor carries values that cancel toward zero inside a rotation or a sum of two branches.
const PointwiseCriterion kCriterion{1.0e-2, 8.0e-3};

std::vector<std::uint16_t> bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> out(values.size());
    std::transform(values.begin(), values.end(), out.begin(), f32_to_bf16);
    return out;
}

template <class T>
GuardedDeviceBuffer upload(const std::vector<T>& host) {
    GuardedDeviceBuffer device(host.size() * sizeof(T));
    device.copy_from_host(host.data(), device.bytes());
    return device;
}

std::vector<double> download_bf16(const GuardedDeviceBuffer& device, std::size_t count) {
    const auto raw = from_device<std::uint16_t>(device.data(), count);
    std::vector<double> out(count);
    std::transform(raw.begin(), raw.end(), out.begin(),
                   [](std::uint16_t w) { return static_cast<double>(bf16_to_f32(w)); });
    return out;
}

// The cache-writing form of a prepare against its dense form run on the same positions: the
// queries must be bit-identical, every cache slot a token addresses must hold that token's dense
// K/V row bit for bit, and every other slot must keep its prior bytes. Positions start two slots
// before the ring's end, so the rows wrap. With `beside` the tokens past the first two are rotated
// at other places than they are stored at (gemma4_qkv_prepare's places, `cached`'s last argument),
// and the dense form runs at those.
template <class Dense, class Cached>
int verify_cached_prepare(const std::string& label, int d, int q_heads, int kv_heads, int t_count,
                          Dense dense, Cached cached, bool beside = false) {
    const int capacity = t_count + 3;
    std::vector<std::int32_t> ring(t_count);
    for (int t = 0; t < t_count; ++t) { ring[t] = capacity - 2 + t; }
    auto rotated = ring;
    for (int t = 2; beside && t < t_count; ++t) { rotated[t] = ring[1 + t % 2]; }
    auto d_ring       = upload(ring);
    auto d_places     = upload(rotated);
    const auto plane  = std::size_t(d) * capacity * kv_heads;
    const auto fill_k = bits(random_bf16_values(plane, 71, -1.0f, 1.0f));
    const auto fill_v = bits(random_bf16_values(plane, 73, -1.0f, 1.0f));
    auto d_ck         = upload(fill_k);
    auto d_cv         = upload(fill_v);
    // A context-only form has no queries; its q tensors are placeholders the Op never sees.
    const int q_shape = std::max(q_heads, 1);
    GuardedDeviceBuffer d_q1(std::size_t(q_shape) * d * t_count * 2);
    GuardedDeviceBuffer d_q2(std::size_t(q_shape) * d * t_count * 2);
    GuardedDeviceBuffer d_k(std::size_t(kv_heads) * d * t_count * 2);
    GuardedDeviceBuffer d_v(std::size_t(kv_heads) * d * t_count * 2);
    Tensor pos(d_ring.data(), DType::I32, {t_count});
    Tensor q1(d_q1.data(), DType::BF16, {d, q_shape, t_count});
    Tensor q2(d_q2.data(), DType::BF16, {d, q_shape, t_count});
    Tensor k(d_k.data(), DType::BF16, {d, kv_heads, t_count});
    Tensor v(d_v.data(), DType::BF16, {d, kv_heads, t_count});
    ops::Gemma4KvLayer cache;
    cache.k = Tensor(d_ck.data(), DType::BF16, {d, capacity, kv_heads});
    cache.v = Tensor(d_cv.data(), DType::BF16, {d, capacity, kv_heads});
    const Tensor places(d_places.data(), DType::I32, {t_count});
    dense(places, q1, k, v);
    if constexpr (std::is_invocable_v<Cached, const Tensor&, Tensor&, const ops::Gemma4KvLayer&,
                                      const Tensor*>) {
        cached(pos, q2, cache, beside ? &places : nullptr);
    } else {
        cached(pos, q2, cache);
    }
    cuda_synchronize();
    int failures       = 0;
    const auto q_count = std::size_t(q_heads) * d * t_count;
    if (q_heads > 0 && from_device<std::uint16_t>(d_q1.data(), q_count) !=
                           from_device<std::uint16_t>(d_q2.data(), q_count)) {
        std::cerr << label << " cached: queries differ from the dense form\n";
        ++failures;
    }
    const auto dk = from_device<std::uint16_t>(d_k.data(), std::size_t(kv_heads) * d * t_count);
    const auto dv = from_device<std::uint16_t>(d_v.data(), std::size_t(kv_heads) * d * t_count);
    auto want_k   = fill_k;
    auto want_v   = fill_v;
    for (int t = 0; t < t_count; ++t) {
        const int slot = ring[t] % capacity;
        for (int g = 0; g < kv_heads; ++g) {
            const auto src = (std::size_t(t) * kv_heads + g) * d;
            const auto dst = (std::size_t(g) * capacity + slot) * d;
            std::copy_n(dk.begin() + src, d, want_k.begin() + dst);
            std::copy_n(dv.begin() + src, d, want_v.begin() + dst);
        }
    }
    if (from_device<std::uint16_t>(d_ck.data(), plane) != want_k ||
        from_device<std::uint16_t>(d_cv.data(), plane) != want_v) {
        std::cerr << label << " cached: cache planes differ from dense rows + untouched slots\n";
        ++failures;
    }
    for (auto* buffer : {&d_ck, &d_cv, &d_q2}) {
        failures += buffer->verify_guards(label + " cached guards");
    }
    return failures;
}

// One code of the build's one-byte row codec (row_codec.h), unscaled: int8 on sm_75..88 builds,
// E4M3FN elsewhere.
double row_code_value(std::uint8_t code) {
    if constexpr (ops::kGemma4RowInt8) {
        return static_cast<double>(static_cast<std::int8_t>(code));
    }
    const int sign = code >> 7, exponent = (code >> 3) & 15, mantissa = code & 7;
    if (exponent == 15 && mantissa == 7) { return std::nan(""); }
    const double m = exponent == 0 ? mantissa / 8.0 : 1.0 + mantissa / 8.0;
    const double v = std::ldexp(m, exponent == 0 ? -6 : exponent - 7);
    return sign ? -v : v;
}

// Rows of `d` values in the Walsh-Hadamard basis over sqrt(d) (Gemma4KvLayer::turned), and how far
// half a BF16 step of every value takes one of a row's.
void turn_rows(std::vector<double>& rows, int d, std::vector<double>& moved) {
    const double norm = 1.0 / std::sqrt(static_cast<double>(d));
    for (std::size_t row = 0; row * d < rows.size(); ++row) {
        double* const x = rows.data() + row * d;
        double sizes    = 0.0;
        for (int i = 0; i < d; ++i) { sizes += std::fabs(x[i]); }
        moved[row] = sizes * norm / 256.0;
        for (int h = 1; h < d; h *= 2) {
            for (int i = 0; i < d; ++i) {
                if ((i & h) != 0) { continue; }
                const double a = x[i], b = x[i + h];
                x[i]     = a + b;
                x[i + h] = a - b;
            }
        }
        for (int i = 0; i < d; ++i) { x[i] *= norm; }
    }
}

// The cache-writing form into one-byte rows (the build's codec, a row scale each) against the
// dense form on the same positions: every slot a token addresses holds that token's dense K/V row
// as scale * code, the scale its row's absolute maximum over the codec's largest code, each value
// within half a code step (int8) or the E4M3 rounding; every other slot keeps its prior bytes.
// `turned`: the cache is in the Walsh-Hadamard basis, so Q and K are the dense form's in it.
template <class Dense, class Cached>
int verify_cached_rows(const std::string& label, int d, int q_heads, int kv_heads, int t_count,
                       Dense dense, Cached cached, bool turned = false) {
    const int capacity = t_count + 3;
    std::vector<std::int32_t> ring(t_count);
    for (int t = 0; t < t_count; ++t) { ring[t] = capacity - 2 + t; }
    auto d_ring      = upload(ring);
    const auto rows  = std::size_t(capacity) * kv_heads;
    const auto plane = std::size_t(d) * rows;
    std::vector<std::uint8_t> fill_k(plane), fill_v(plane);
    std::mt19937 rng(79);
    for (auto& b : fill_k) { b = static_cast<std::uint8_t>(rng() & 0x77U); }
    for (auto& b : fill_v) { b = static_cast<std::uint8_t>(rng() & 0x77U); }
    const std::vector<float> fill_scale(rows, 0.5f);
    auto d_ck         = upload(fill_k);
    auto d_cv         = upload(fill_v);
    auto d_sk         = upload(fill_scale);
    auto d_sv         = upload(fill_scale);
    const int q_shape = std::max(q_heads, 1);
    GuardedDeviceBuffer d_q1(std::size_t(q_shape) * d * t_count * 2);
    GuardedDeviceBuffer d_q2(std::size_t(q_shape) * d * t_count * 2);
    GuardedDeviceBuffer d_k(std::size_t(kv_heads) * d * t_count * 2);
    GuardedDeviceBuffer d_v(std::size_t(kv_heads) * d * t_count * 2);
    Tensor pos(d_ring.data(), DType::I32, {t_count});
    Tensor q1(d_q1.data(), DType::BF16, {d, q_shape, t_count});
    Tensor q2(d_q2.data(), DType::BF16, {d, q_shape, t_count});
    Tensor k(d_k.data(), DType::BF16, {d, kv_heads, t_count});
    Tensor v(d_v.data(), DType::BF16, {d, kv_heads, t_count});
    ops::Gemma4KvLayer cache;
    cache.k       = Tensor(d_ck.data(), ops::kGemma4RowDtype, {d, capacity, kv_heads});
    cache.v       = Tensor(d_cv.data(), ops::kGemma4RowDtype, {d, capacity, kv_heads});
    cache.k_scale = Tensor(d_sk.data(), DType::FP32, {capacity, kv_heads});
    cache.v_scale = Tensor(d_sv.data(), DType::FP32, {capacity, kv_heads});
    cache.turned  = turned;
    dense(pos, q1, k, v);
    cached(pos, q2, cache);
    cuda_synchronize();
    int failures       = 0;
    const auto q_count = std::size_t(q_heads) * d * t_count;
    if (!turned && q_heads > 0 &&
        from_device<std::uint16_t>(d_q1.data(), q_count) !=
            from_device<std::uint16_t>(d_q2.data(), q_count)) {
        std::cerr << label << " rows: queries differ from the dense form\n";
        ++failures;
    }
    auto dk = download_bf16(d_k, std::size_t(kv_heads) * d * t_count);
    // How far the dense rows' own rounding, half a BF16 step a value, moves a turned one.
    std::vector<double> moved(turned ? dk.size() / d : 0);
    if (turned) {
        turn_rows(dk, d, moved);
        auto want = download_bf16(d_q1, q_count);
        std::vector<double> off(q_count / d);
        turn_rows(want, d, off);
        const auto got = download_bf16(d_q2, q_count);
        for (std::size_t i = 0; i < q_count && failures == 0; ++i) {
            if (!(std::fabs(got[i] - want[i]) <= off[i / d] + std::fabs(want[i]) / 256.0 + 1e-6)) {
                std::cerr << label << " turned rows: query value " << i << " is " << got[i]
                          << ", want " << want[i] << '\n';
                ++failures;
            }
        }
    }
    const auto dv = download_bf16(d_v, std::size_t(kv_heads) * d * t_count);
    const auto ck = from_device<std::uint8_t>(d_ck.data(), plane);
    const auto cv = from_device<std::uint8_t>(d_cv.data(), plane);
    const auto sk = from_device<float>(d_sk.data(), rows);
    const auto sv = from_device<float>(d_sv.data(), rows);
    std::vector<char> written(rows, 0);
    double worst         = 0.0;
    const auto check_row = [&](const std::vector<double>& dense_rows, std::size_t src,
                               const std::vector<std::uint8_t>& codes,
                               const std::vector<float>& scales, std::size_t row, const char* what,
                               double slack = 0.0) {
        double absmax = 0.0;
        for (int i = 0; i < d; ++i) { absmax = std::max(absmax, std::fabs(dense_rows[src + i])); }
        const double scale = scales[row];
        // A row of zeros has the scale of a maximum of 1 and zeros for codes.
        const double want =
            (absmax > 0.0 ? absmax : 1.0) / static_cast<double>(ops::kGemma4RowCodeMax);
        if (std::fabs(scale - want) > 0.01 * want + 1e-30) {
            std::cerr << label << " rows: " << what << " scale " << scale << ", want " << want
                      << '\n';
            ++failures;
            return;
        }
        for (int i = 0; i < d; ++i) {
            const double x   = dense_rows[src + i];
            const double got = scale * row_code_value(codes[row * d + i]);
            // Half a code step, the dense row's BF16 rounding, and for E4M3 its relative rounding.
            const double bound =
                (ops::kGemma4RowInt8 ? 0.5 * scale : std::fabs(x) / 16.0 + scale / 512.0) +
                std::fabs(x) / 128.0 + 1e-6 + slack;
            worst = std::max(worst, std::fabs(got - x) / (bound > 0 ? bound : 1.0));
            if (!(std::fabs(got - x) <= (absmax > 0.0 ? bound : 0.0))) {
                std::cerr << label << " rows: " << what << " row " << row << " dim " << i << " got "
                          << got << ", dense " << x << '\n';
                ++failures;
                return;
            }
        }
    };
    for (int t = 0; t < t_count && failures == 0; ++t) {
        const int slot = ring[t] % capacity;
        for (int g = 0; g < kv_heads; ++g) {
            const auto src = (std::size_t(t) * kv_heads + g) * d;
            const auto row = std::size_t(g) * capacity + slot;
            written[row]   = 1;
            check_row(dk, src, ck, sk, row, "k", turned ? moved[src / d] : 0.0);
            check_row(dv, src, cv, sv, row, "v");
        }
    }
    for (std::size_t row = 0; row < rows; ++row) {
        if (written[row]) { continue; }
        if (!std::equal(ck.begin() + row * d, ck.begin() + (row + 1) * d,
                        fill_k.begin() + row * d) ||
            !std::equal(cv.begin() + row * d, cv.begin() + (row + 1) * d,
                        fill_v.begin() + row * d) ||
            sk[row] != fill_scale[row] || sv[row] != fill_scale[row]) {
            std::cerr << label << " rows: slot row " << row << " not addressed but changed\n";
            ++failures;
            break;
        }
    }
    std::cout << label << (turned ? " turned" : "") << " one-byte rows ("
              << (ops::kGemma4RowInt8 ? "int8" : "e4m3") << "): worst error " << worst
              << " of the bound\n";
    for (auto* buffer : {&d_ck, &d_cv, &d_sk, &d_sv, &d_q2}) {
        failures += buffer->verify_guards(label + " rows guards");
    }
    return failures;
}

// ---- Q/K/V preparation ------------------------------------------------------------------------

struct QkvCase {
    std::string label;
    int head_dim;
    int q_heads;
    int kv_heads;
    int tokens;
    int base_position;
    double theta;
    int rotary_pairs;
    bool value_from_key; // Gemma's attention_k_eq_v
};

enum class Ladder { Gemma, OverRotated };

// Normalizes, scales and rotates one head row in FP64. `ladder` selects the frequency base: Gemma
// takes it over D; the control takes it over the rotated width, the convention the engine's
// existing `rope` uses and the one a naive port would carry over.
std::vector<double> reference_row(const float* x, const float* weight, int d, double eps,
                                  bool rotate, double position, double theta, int pairs,
                                  Ladder ladder) {
    std::vector<double> n = rms_normalize(x, d, eps, weight);
    if (!rotate) { return n; }
    std::vector<double> out = n;
    const double base       = ladder == Ladder::Gemma ? d : 2.0 * pairs;
    for (int i = 0; i < pairs; ++i) {
        const double phi = position * std::pow(theta, -2.0 * i / base);
        out[i]           = n[i] * std::cos(phi) - n[i + d / 2] * std::sin(phi);
        out[i + d / 2]   = n[i + d / 2] * std::cos(phi) + n[i] * std::sin(phi);
    }
    return out;
}

int run_qkv(const QkvCase& c, bool report_controls) {
    const int d = c.head_dim, t_count = c.tokens;
    const int q_width = c.q_heads * d, kv_width = c.kv_heads * d;
    const int packed = q_width + kv_width + (c.value_from_key ? 0 : kv_width);
    // A padded token stride, as a row slice of a wider projection output has.
    const int stride = packed + 64;
    const auto source =
        random_bf16_values(static_cast<std::size_t>(stride) * t_count, 11 + d, -3.0f, 3.0f);
    const auto q_weight = random_bf16_values(d, 21 + d, 0.2f, 1.8f);
    const auto k_weight = random_bf16_values(d, 31 + d, 0.2f, 1.8f);
    const double eps    = 1e-6;
    std::vector<std::int32_t> positions(t_count);
    for (int t = 0; t < t_count; ++t) { positions[t] = c.base_position + t; }

    auto d_source    = upload(bits(source));
    auto d_q_weight  = upload(bits(q_weight));
    auto d_k_weight  = upload(bits(k_weight));
    auto d_positions = upload(positions);
    GuardedDeviceBuffer d_q(std::size_t(q_width) * t_count * 2);
    GuardedDeviceBuffer d_k(std::size_t(kv_width) * t_count * 2);
    GuardedDeviceBuffer d_v(std::size_t(kv_width) * t_count * 2);

    auto* base       = static_cast<std::uint16_t*>(d_source.data());
    const auto slice = [&](int offset, int width) {
        Tensor t(base + offset, DType::BF16, {width, t_count});
        t.nb[1] = static_cast<std::int64_t>(stride) * 2;
        return t;
    };
    const Tensor q_src = slice(0, q_width);
    const Tensor k_src = slice(q_width, kv_width);
    const Tensor v_src = c.value_from_key ? k_src : slice(q_width + kv_width, kv_width);
    Tensor q_w(d_q_weight.data(), DType::BF16, {d});
    Tensor k_w(d_k_weight.data(), DType::BF16, {d});
    Tensor pos(d_positions.data(), DType::I32, {t_count});
    Tensor q_out(d_q.data(), DType::BF16, {d, c.q_heads, t_count});
    Tensor k_out(d_k.data(), DType::BF16, {d, c.kv_heads, t_count});
    Tensor v_out(d_v.data(), DType::BF16, {d, c.kv_heads, t_count});
    ops::gemma4_qkv_prepare(q_src, k_src, v_src, d, q_w, k_w, float(eps), pos, float(c.theta),
                            c.rotary_pairs, q_out, k_out, v_out, nullptr);
    cuda_synchronize();

    std::vector<double> ref_q, ref_k, ref_v, wrong_q;
    for (int t = 0; t < t_count; ++t) {
        const float* row = source.data() + std::size_t(t) * stride;
        for (int h = 0; h < c.q_heads; ++h) {
            auto r = reference_row(row + h * d, q_weight.data(), d, eps, true, positions[t],
                                   c.theta, c.rotary_pairs, Ladder::Gemma);
            ref_q.insert(ref_q.end(), r.begin(), r.end());
            auto w = reference_row(row + h * d, q_weight.data(), d, eps, true, positions[t],
                                   c.theta, c.rotary_pairs, Ladder::OverRotated);
            wrong_q.insert(wrong_q.end(), w.begin(), w.end());
        }
        for (int g = 0; g < c.kv_heads; ++g) {
            auto r = reference_row(row + q_width + g * d, k_weight.data(), d, eps, true,
                                   positions[t], c.theta, c.rotary_pairs, Ladder::Gemma);
            ref_k.insert(ref_k.end(), r.begin(), r.end());
            const float* v_row = row + (c.value_from_key ? q_width : q_width + kv_width) + g * d;
            auto v = reference_row(v_row, nullptr, d, eps, false, 0, 1, 1, Ladder::Gemma);
            ref_v.insert(ref_v.end(), v.begin(), v.end());
        }
    }
    const auto got_q = download_bf16(d_q, ref_q.size());
    const auto got_k = download_bf16(d_k, ref_k.size());
    const auto got_v = download_bf16(d_v, ref_v.size());
    int failures     = 0;
    if (d == 512 && t_count <= 17) {
        // The public contract allows BF16 offsets on either gain. They must
        // use scalar reads and produce the same rounded rows as aligned gains.
        auto q_bits = bits(q_weight), k_bits = bits(k_weight);
        q_bits.insert(q_bits.begin(), 0);
        k_bits.insert(k_bits.begin(), 0);
        auto q_shifted = upload(q_bits), k_shifted = upload(k_bits);
        Tensor qs(static_cast<std::uint16_t*>(q_shifted.data()) + 1, DType::BF16, {d});
        Tensor ks(static_cast<std::uint16_t*>(k_shifted.data()) + 1, DType::BF16, {d});
        for (bool offset_query : {false, true}) {
            ops::gemma4_qkv_prepare(q_src, k_src, v_src, d, offset_query ? qs : q_w,
                                    offset_query ? k_w : ks, float(eps), pos, float(c.theta),
                                    c.rotary_pairs, q_out, k_out, v_out, nullptr);
            cuda_synchronize();
            if (download_bf16(d_q, ref_q.size()) != got_q ||
                download_bf16(d_k, ref_k.size()) != got_k ||
                download_bf16(d_v, ref_v.size()) != got_v) {
                std::cerr << c.label << ": shifted gain mismatch\n";
                ++failures;
            }
        }
    }
    {
        // The query-only form can use a separate kernel. It must reproduce
        // the query half bit for bit.
        GuardedDeviceBuffer d_q_only(std::size_t(q_width) * t_count * 2);
        Tensor q_only(d_q_only.data(), DType::BF16, {d, c.q_heads, t_count});
        ops::gemma4_q_prepare(q_src, d, q_w, float(eps), pos, float(c.theta), c.rotary_pairs,
                              q_only, nullptr);
        cuda_synchronize();
        const auto a = from_device<std::uint16_t>(d_q.data(), ref_q.size());
        const auto b = from_device<std::uint16_t>(d_q_only.data(), ref_q.size());
        if (a != b) {
            std::cerr << c.label << ": query-only preparation differs from the query half\n";
            ++failures;
        }
        failures += d_q_only.verify_guards(c.label + " q-only guards");
    }
    failures += verify_pointwise(c.label + " q", got_q, ref_q, kCriterion);
    failures += verify_pointwise(c.label + " k", got_k, ref_k, kCriterion);
    failures += verify_pointwise(c.label + " v", got_v, ref_v, kCriterion);
    for (const bool beside : {false, true}) {
        failures += verify_cached_prepare(
            c.label + (beside ? " beside" : ""), d, c.q_heads, c.kv_heads, t_count,
            [&](const Tensor& p, Tensor& q, Tensor& k, Tensor& v) {
                ops::gemma4_qkv_prepare(q_src, k_src, v_src, d, q_w, k_w, float(eps), p,
                                        float(c.theta), c.rotary_pairs, q, k, v, nullptr);
            },
            [&](const Tensor& p, Tensor& q, const ops::Gemma4KvLayer& cache, const Tensor* places) {
                // Joined (a programmatic dependent of the kernel before): the plain form's bytes.
                ops::gemma4_qkv_prepare(q_src, k_src, v_src, d, q_w, k_w, float(eps), p,
                                        float(c.theta), c.rotary_pairs, q, cache, nullptr, true,
                                        places);
            },
            beside);
    }
    // The same writer into one-byte rows, in the build's codec (#619 steps 9-10, #991), plain and
    // turned.
    for (const bool turned : {false, true}) {
        failures += verify_cached_rows(
            c.label, d, c.q_heads, c.kv_heads, t_count,
            [&](const Tensor& p, Tensor& q, Tensor& k, Tensor& v) {
                ops::gemma4_qkv_prepare(q_src, k_src, v_src, d, q_w, k_w, float(eps), p,
                                        float(c.theta), c.rotary_pairs, q, k, v, nullptr);
            },
            [&](const Tensor& p, Tensor& q, const ops::Gemma4KvLayer& cache) {
                ops::gemma4_qkv_prepare(q_src, k_src, v_src, d, q_w, k_w, float(eps), p,
                                        float(c.theta), c.rotary_pairs, q, cache, nullptr, true);
                // The queries alone, of a layer that reads another's keys, in the same basis.
                GuardedDeviceBuffer alone(std::size_t(q_width) * t_count * 2);
                Tensor q_only(alone.data(), DType::BF16, {d, c.q_heads, t_count});
                ops::gemma4_q_prepare(q_src, d, q_w, float(eps), p, float(c.theta), c.rotary_pairs,
                                      q_only, nullptr, cache.turned);
                cuda_synchronize();
                if (from_device<std::uint16_t>(q.data, ref_q.size()) !=
                    from_device<std::uint16_t>(q_only.data, ref_q.size())) {
                    std::cerr << c.label << " rows: query-only preparation differs\n";
                    ++failures;
                }
            },
            turned);
    }
    failures += d_q.verify_guards(c.label + " q guards");
    failures += d_k.verify_guards(c.label + " k guards");
    failures += d_v.verify_guards(c.label + " v guards");

    if (report_controls) {
        // The control arm: the kernel's output against the other frequency ladder must be far
        // outside the criterion, or this suite could not tell the two conventions apart. With
        // every pair rotated the two ladders are the same formula, so the arm exists only for
        // the partial rotation of the full layers.
        if (c.rotary_pairs < d / 2) {
            const double distance = max_abs_difference(got_q, wrong_q);
            std::cout << c.label << " control: output vs over-rotated ladder max_abs=" << distance
                      << '\n';
            if (distance < 0.25) {
                std::cerr << c.label << " control: ladders indistinguishable on this input\n";
                ++failures;
            }
        }
        // And the value stream must not have been normalized with the key weight.
        std::vector<double> v_with_weight;
        for (int t = 0; t < t_count; ++t) {
            const float* row   = source.data() + std::size_t(t) * stride;
            const float* v_row = row + (c.value_from_key ? q_width : q_width + kv_width);
            for (int g = 0; g < c.kv_heads; ++g) {
                auto v = reference_row(v_row + g * d, k_weight.data(), d, eps, false, 0, 1, 1,
                                       Ladder::Gemma);
                v_with_weight.insert(v_with_weight.end(), v.begin(), v.end());
            }
        }
        const double v_distance = max_abs_difference(got_v, v_with_weight);
        std::cout << c.label << " control: v vs weighted v max_abs=" << v_distance << '\n';
        if (v_distance < 0.25) {
            std::cerr << c.label << " control: weighted and unweighted v indistinguishable\n";
            ++failures;
        }
    }
    return failures;
}

// DFlash drafter layers (Qwen3 style, D = 128): weighted q/k norm, whole-head RoPE, raw V. The
// context-only form (no queries) must reproduce the K/V halves bit for bit.
int run_dflash_qkv(const std::string& label, int q_heads, int kv_heads, int t_count,
                   int base_position) {
    constexpr int d    = 128;
    const double theta = 1.0e6;
    const int q_width = q_heads * d, kv_width = kv_heads * d;
    const int stride    = q_width + 2 * kv_width + 64;
    const auto source   = random_bf16_values(std::size_t(stride) * t_count, 41, -3.0f, 3.0f);
    const auto q_weight = random_bf16_values(d, 43, 0.2f, 1.8f);
    const auto k_weight = random_bf16_values(d, 47, 0.2f, 1.8f);
    const double eps    = 1e-6;
    std::vector<std::int32_t> positions(t_count);
    for (int t = 0; t < t_count; ++t) { positions[t] = base_position + t; }

    auto d_source    = upload(bits(source));
    auto d_q_weight  = upload(bits(q_weight));
    auto d_k_weight  = upload(bits(k_weight));
    auto d_positions = upload(positions);
    GuardedDeviceBuffer d_q(std::size_t(q_width) * t_count * 2);
    GuardedDeviceBuffer d_k(std::size_t(kv_width) * t_count * 2);
    GuardedDeviceBuffer d_v(std::size_t(kv_width) * t_count * 2);
    GuardedDeviceBuffer d_k2(std::size_t(kv_width) * t_count * 2);
    GuardedDeviceBuffer d_v2(std::size_t(kv_width) * t_count * 2);
    auto* base       = static_cast<std::uint16_t*>(d_source.data());
    const auto slice = [&](int offset, int width) {
        Tensor t(base + offset, DType::BF16, {width, t_count});
        t.nb[1] = static_cast<std::int64_t>(stride) * 2;
        return t;
    };
    const Tensor q_src = slice(0, q_width);
    const Tensor k_src = slice(q_width, kv_width);
    const Tensor v_src = slice(q_width + kv_width, kv_width);
    Tensor q_w(d_q_weight.data(), DType::BF16, {d});
    Tensor k_w(d_k_weight.data(), DType::BF16, {d});
    Tensor pos(d_positions.data(), DType::I32, {t_count});
    Tensor q_out(d_q.data(), DType::BF16, {d, q_heads, t_count});
    Tensor k_out(d_k.data(), DType::BF16, {d, kv_heads, t_count});
    Tensor v_out(d_v.data(), DType::BF16, {d, kv_heads, t_count});
    Tensor k_ctx(d_k2.data(), DType::BF16, {d, kv_heads, t_count});
    Tensor v_ctx(d_v2.data(), DType::BF16, {d, kv_heads, t_count});
    ops::gemma4_dflash_qkv_prepare(&q_src, k_src, v_src, &q_w, k_w, float(eps), pos, float(theta),
                                   &q_out, k_out, v_out, nullptr);
    ops::gemma4_dflash_qkv_prepare(nullptr, k_src, v_src, nullptr, k_w, float(eps), pos,
                                   float(theta), nullptr, k_ctx, v_ctx, nullptr);
    cuda_synchronize();

    std::vector<double> ref_q, ref_k, ref_v, normed_v;
    std::vector<std::uint16_t> raw_v;
    for (int t = 0; t < t_count; ++t) {
        const float* row = source.data() + std::size_t(t) * stride;
        for (int h = 0; h < q_heads; ++h) {
            auto r = reference_row(row + h * d, q_weight.data(), d, eps, true, positions[t], theta,
                                   d / 2, Ladder::Gemma);
            ref_q.insert(ref_q.end(), r.begin(), r.end());
        }
        for (int g = 0; g < kv_heads; ++g) {
            auto r = reference_row(row + q_width + g * d, k_weight.data(), d, eps, true,
                                   positions[t], theta, d / 2, Ladder::Gemma);
            ref_k.insert(ref_k.end(), r.begin(), r.end());
            const float* v_row = row + q_width + kv_width + g * d;
            for (int i = 0; i < d; ++i) { ref_v.push_back(v_row[i]); }
            const auto v_bits = bits(std::vector<float>(v_row, v_row + d));
            raw_v.insert(raw_v.end(), v_bits.begin(), v_bits.end());
            auto n = reference_row(v_row, nullptr, d, eps, false, 0, 1, 1, Ladder::Gemma);
            normed_v.insert(normed_v.end(), n.begin(), n.end());
        }
    }
    int failures     = 0;
    const auto got_q = download_bf16(d_q, ref_q.size());
    const auto got_k = download_bf16(d_k, ref_k.size());
    const auto got_v = download_bf16(d_v, ref_v.size());
    failures += verify_pointwise(label + " q", got_q, ref_q, kCriterion);
    failures += verify_pointwise(label + " k", got_k, ref_k, kCriterion);
    if (from_device<std::uint16_t>(d_v.data(), raw_v.size()) != raw_v) {
        std::cerr << label << ": v is not a bit-exact copy of v_src\n";
        ++failures;
    }
    if (from_device<std::uint16_t>(d_k2.data(), ref_k.size()) !=
            from_device<std::uint16_t>(d_k.data(), ref_k.size()) ||
        from_device<std::uint16_t>(d_v2.data(), raw_v.size()) != raw_v) {
        std::cerr << label << ": the context-only form differs from the full form's K/V\n";
        ++failures;
    }
    failures += verify_cached_prepare(
        label + " block", d, q_heads, kv_heads, t_count,
        [&](const Tensor& p, Tensor& q, Tensor& k, Tensor& v) {
            ops::gemma4_dflash_qkv_prepare(&q_src, k_src, v_src, &q_w, k_w, float(eps), p,
                                           float(theta), &q, k, v, nullptr);
        },
        [&](const Tensor& p, Tensor& q, const ops::Gemma4KvLayer& cache) {
            ops::gemma4_dflash_qkv_prepare(&q_src, k_src, v_src, &q_w, k_w, float(eps), p,
                                           float(theta), &q, cache, nullptr);
        });
    failures += verify_cached_prepare(
        label + " context", d, 0, kv_heads, t_count,
        [&](const Tensor& p, Tensor&, Tensor& k, Tensor& v) {
            ops::gemma4_dflash_qkv_prepare(nullptr, k_src, v_src, nullptr, k_w, float(eps), p,
                                           float(theta), nullptr, k, v, nullptr);
        },
        [&](const Tensor& p, Tensor&, const ops::Gemma4KvLayer& cache) {
            ops::gemma4_dflash_qkv_prepare(nullptr, k_src, v_src, nullptr, k_w, float(eps), p,
                                           float(theta), nullptr, cache, nullptr);
        });
    // Control: a Gemma-style normalized V must be far from what this op writes.
    const double v_distance = max_abs_difference(got_v, normed_v);
    std::cout << label << " control: raw v vs normalized v max_abs=" << v_distance << '\n';
    if (v_distance < 0.25) {
        std::cerr << label << " control: raw and normalized v indistinguishable\n";
        ++failures;
    }
    for (auto* buffer : {&d_q, &d_k, &d_v, &d_k2, &d_v2}) {
        failures += buffer->verify_guards(label + " guards");
    }
    return failures;
}

// ---- GeGLU ------------------------------------------------------------------------------------

int run_geglu(const std::string& label, int width, int tokens) {
    const auto gate_up =
        random_bf16_values(std::size_t(2) * width * tokens, 41 + width, -4.0f, 4.0f);
    auto d_in = upload(bits(gate_up));
    GuardedDeviceBuffer d_out(std::size_t(width) * tokens * 2);
    Tensor in(d_in.data(), DType::BF16, {2 * width, tokens});
    Tensor out(d_out.data(), DType::BF16, {width, tokens});
    ops::gelu_tanh_mul(in, out, nullptr);
    cuda_synchronize();
    std::vector<double> ref(std::size_t(width) * tokens), swapped(ref.size());
    for (int t = 0; t < tokens; ++t) {
        for (int i = 0; i < width; ++i) {
            const double g                      = gate_up[std::size_t(t) * 2 * width + i];
            const double u                      = gate_up[std::size_t(t) * 2 * width + width + i];
            ref[std::size_t(t) * width + i]     = gelu_tanh_oracle(g) * u;
            swapped[std::size_t(t) * width + i] = gelu_tanh_oracle(u) * g;
        }
    }
    const auto got = download_bf16(d_out, ref.size());
    int failures   = verify_pointwise(label, got, ref, kCriterion);
    failures += d_out.verify_guards(label + " guards");
    const double distance = max_abs_difference(got, swapped);
    std::cout << label << " control: output vs gelu-on-up max_abs=" << distance << '\n';
    if (distance < 0.25) {
        std::cerr << label << " control: gate/up roles indistinguishable\n";
        ++failures;
    }
    return failures;
}

// GeGLU over separate planes, the multiplier one layer's rows of a wider per-layer plane (a
// padded token stride), as the per-layer embedding block reads it.
int run_geglu_planes(const std::string& label, int width, int slices, int slice, int tokens) {
    const auto gate = random_bf16_values(std::size_t(width) * tokens, 43 + width, -4.0f, 4.0f);
    const auto wide =
        random_bf16_values(std::size_t(width) * slices * tokens, 47 + width, -4.0f, 4.0f);
    auto d_gate = upload(bits(gate)), d_wide = upload(bits(wide));
    GuardedDeviceBuffer d_out(std::size_t(width) * tokens * 2);
    Tensor tgate(d_gate.data(), DType::BF16, {width, tokens});
    Tensor twide(d_wide.data(), DType::BF16, {width * slices, tokens});
    Tensor out(d_out.data(), DType::BF16, {width, tokens});
    ops::gelu_tanh_mul(tgate, twide.slice(0, slice * width, width), out, nullptr);
    cuda_synchronize();
    std::vector<double> ref(std::size_t(width) * tokens), other(ref.size());
    for (int t = 0; t < tokens; ++t) {
        for (int i = 0; i < width; ++i) {
            const double g  = gate[std::size_t(t) * width + i];
            const auto row  = std::size_t(t) * width * slices + i;
            const double u  = wide[row + std::size_t(slice) * width];
            const double u0 = wide[row + std::size_t((slice + 1) % slices) * width];
            ref[std::size_t(t) * width + i]   = gelu_tanh_oracle(g) * u;
            other[std::size_t(t) * width + i] = gelu_tanh_oracle(g) * u0;
        }
    }
    const auto got = download_bf16(d_out, ref.size());
    int failures   = verify_pointwise(label, got, ref, kCriterion);
    failures += d_out.verify_guards(label + " guards");
    const double distance = max_abs_difference(got, other);
    std::cout << label << " control: output vs another layer's rows max_abs=" << distance << '\n';
    if (distance < 0.25) {
        std::cerr << label << " control: the layer slice is not what was read\n";
        ++failures;
    }
    return failures;
}

// ---- per-layer embedding inputs ---------------------------------------------------------------

double round_bf16(double value) { return bf16_to_f32(f32_to_bf16(static_cast<float>(value))); }

int run_ple_gate(int k, int tokens) {
    constexpr int n = 256, pitch = 3 * n + 12;
    const auto input   = random_bf16_values(k * tokens, 315, -0.25f, 0.25f);
    const auto weights = random_bf16_values(k * n, 316, -0.25f, 0.25f);
    const auto wide    = random_bf16_values(pitch * tokens, 317, -1.f, 1.f);
    auto dx = upload(bits(input)), dw = upload(bits(weights)), du = upload(bits(wide));
    GuardedDeviceBuffer tmp(2 * n * tokens), result(2 * n * tokens), reference(2 * n * tokens);
    Tensor x(dx.data(), DType::BF16, {k, tokens});
    Tensor plane(du.data(), DType::BF16, {pitch, tokens});
    auto up = plane.slice(0, n, n);
    Tensor gate(tmp.data(), DType::BF16, {n, tokens});
    Tensor out(result.data(), DType::BF16, {n, tokens});
    Tensor ref(reference.data(), DType::BF16, {n, tokens});
    Weight w{};
    w.qtype  = QType::BF16;
    w.layout = QuantLayout::Contiguous;
    w.qdata = w.payload = dw.data();
    w.payload_bytes     = dw.bytes();
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.ndim                               = 2;
    DeviceArena work(4U << 20);
    constexpr auto policy = ops::LinearPolicy::A16Only;
    ops::linear(x, w, gate, policy, work, nullptr);
    ops::gelu_tanh_mul(gate, up, ref, nullptr);
    if (ops::try_gemma4_ple_gate(x, w, up, up, policy, work, nullptr)) return 1;
    auto bad_stride = up;
    bad_stride.nb[1] += 2;
    if (ops::try_gemma4_ple_gate(x, w, bad_stride, out, policy, work, nullptr)) return 1;
    const bool fused = ops::try_gemma4_ple_gate(x, w, up, out, policy, work, nullptr);
    if ((tokens > 64 || k % 512) && fused) return 1;
    cuda_synchronize();
    const auto label = "ple_gate K" + std::to_string(k) + " T" + std::to_string(tokens) +
                       (fused ? " fused" : " fallback");
    const auto got = download_bf16(fused ? result : reference, n * tokens);
    std::cout << label << "\n";
    int failures = 0;
    if (fused && from_device<std::uint16_t>(result.data(), n * tokens) !=
                     from_device<std::uint16_t>(reference.data(), n * tokens)) {
        std::cerr << label << " differs from the selected projection\n";
        ++failures;
    }
    std::vector<double> oracle(n * tokens);
    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < n; ++r) {
            double v = 0;
            for (int j = 0; j < k; ++j) v += double(weights[r * k + j]) * input[t * k + j];
            oracle[t * n + r] = gelu_tanh_oracle(round_bf16(v)) * wide[t * pitch + n + r];
        }
    }
    failures += verify_pointwise(label, got, oracle, kCriterion);
    failures += result.verify_guards(label + " guards");
    return failures;
}

// The embedding normalizer on gathered rows: bf16(x * s) for a BF16 s is one correctly rounded
// product (both factors have 8-bit significands, so the FP32 product is exact), bit for bit.
int run_scale(const std::string& label, int width, int tokens) {
    const auto x     = random_bf16_values(std::size_t(width) * tokens, 239 + width, -3.0f, 3.0f);
    const float root = bf16_to_f32(f32_to_bf16(std::sqrt(float(width))));
    GuardedDeviceBuffer d_x(x.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.data(), bits(x).data(), x.size() * 2, cudaMemcpyHostToDevice));
    Tensor tx(d_x.data(), DType::BF16, {width, tokens});
    ops::scale_bf16(tx, root, nullptr);
    cuda_synchronize();
    const auto got = download_bf16(d_x, x.size());
    int failures   = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double want = round_bf16(double(x[i]) * double(root));
        if (got[i] != want) {
            if (failures < 4) {
                std::cerr << label << ": [" << i << "] " << got[i] << " != " << want << '\n';
            }
            ++failures;
        }
    }
    failures += d_x.verify_guards(label + " guards");
    std::cout << label << ": scale " << root << ", " << x.size() << " values, " << failures
              << " mismatches\n";
    return failures ? 1 : 0;
}

int run_ple_output(int n, int tokens) {
    constexpr int k    = 256;
    const auto input   = random_bf16_values(k * tokens, 411, -0.25f, 0.25f);
    const auto weights = random_bf16_values(k * n, 412, -0.25f, 0.25f);
    auto dx = upload(bits(input)), dw = upload(bits(weights));
    GuardedDeviceBuffer result(2 * n * tokens), reference(2 * n * tokens);
    Tensor x(dx.data(), DType::BF16, {k, tokens});
    Tensor out(result.data(), DType::BF16, {n, tokens});
    Tensor ref(reference.data(), DType::BF16, {n, tokens});
    Weight w{};
    w.qtype  = QType::BF16;
    w.layout = QuantLayout::Contiguous;
    w.qdata = w.payload = dw.data();
    w.payload_bytes     = dw.bytes();
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.ndim                               = 2;
    DeviceArena work(4U << 20);
    constexpr auto policy = ops::LinearPolicy::A16Only;
    ops::linear(x, w, ref, policy, work, nullptr);
    if (ops::try_gemma4_ple_output(x, w, x, policy, work, nullptr)) return 1;
    Tensor weight_alias(dw.data(), DType::BF16, {k, tokens});
    if (ops::try_gemma4_ple_output(weight_alias, w, out, policy, work, nullptr)) return 1;
    const bool used = ops::try_gemma4_ple_output(x, w, out, policy, work, nullptr);
    if ((n % 32 || tokens > 64) && used) return 1;
    cuda_synchronize();
    auto label = "ple_return N" + std::to_string(n) + " T" + std::to_string(tokens) +
                 (used ? " split" : " fallback");
    std::cout << label << "\n";
    const auto got = download_bf16(used ? result : reference, n * tokens);
    int failures   = 0;
    if (used && from_device<std::uint16_t>(result.data(), n * tokens) !=
                    from_device<std::uint16_t>(reference.data(), n * tokens)) {
        std::cerr << label << " differs from the selected projection\n";
        ++failures;
    }
    std::vector<double> oracle(n * tokens);
    for (int t = 0; t < tokens; ++t)
        for (int r = 0; r < n; ++r) {
            double v = 0;
            for (int j = 0; j < k; ++j) v += double(weights[r * k + j]) * input[t * k + j];
            oracle[t * n + r] = v;
        }
    failures += verify_pointwise(label, got, oracle, kCriterion);
    failures += result.verify_guards(label + " guards");
    return failures;
}

int run_ple_inputs(const std::string& label, int width, int slices, int tokens, int hidden,
                   bool lookup = false, bool q8 = false) {
    const auto rows       = std::size_t(width) * slices;
    const auto projection = random_bf16_values(rows * tokens, 211 + width, -40.0f, 40.0f);
    auto table            = random_bf16_values(rows * tokens, 223 + width, -0.5f, 0.5f);
    const auto weight     = random_bf16_values(width, 227 + width, 0.1f, 2.0f);
    auto d_proj = upload(bits(projection)), d_table = upload(bits(table));
    auto d_weight = upload(bits(weight));
    Tensor tproj(d_proj.data(), DType::BF16, {int(rows), tokens});
    Tensor ttable(d_table.data(), DType::BF16, {int(rows), tokens});
    Tensor tweight(d_weight.data(), DType::BF16, {width});
    const double eps = 1e-6;
    const float projection_scale = static_cast<float>(1.0 / std::sqrt(double(hidden)));
    const float embedding_scale  = bf16_to_f32(f32_to_bf16(std::sqrt(float(width))));
    const float input_scale      = static_cast<float>(1.0 / std::sqrt(2.0));
    // In place, as the forward pass calls it.
    if (lookup) {
        // Decode the stored planes independently and feed their rounded values
        // to the same FP64 oracle used for a pre-gathered table.
        constexpr int vocab = 17;
        const std::vector<std::int32_t> ids{16, 0, 16, 5};
        auto d_ids = upload(ids);
        Tensor tid(d_ids.data(), DType::I32, {tokens});
        const auto dense = random_bf16_values(rows * vocab, 912, -0.5f, 0.5f);
        std::vector<std::int8_t> codes(rows * vocab);
        std::vector<std::uint16_t> scales(codes.size() / 32);
        for (std::size_t k = 0; k < codes.size(); ++k) codes[k] = int((k * 127 + 11) % 255) - 127;
        for (std::size_t k = 0; k < scales.size(); ++k) scales[k] = (k % 2 ? 0x1c00 : 0x1800);
        auto d_codes = upload(codes), d_scales = upload(scales), d_dense = upload(bits(dense));
        Weight w{};
        w.qtype    = q8 ? QType::Q8_G32_FP16 : QType::BF16;
        w.layout   = q8 ? QuantLayout::RowSplit : QuantLayout::Contiguous;
        w.ndim     = 2;
        w.shape[0] = w.padded_shape[0] = vocab;
        w.shape[1] = w.padded_shape[1] = int(rows);
        w.qdata                        = q8 ? d_codes.data() : d_dense.data();
        if (q8) {
            w.scales      = d_scales.data();
            w.scale_dtype = DType::FP16;
            w.group = w.group_size = 32;
        }
        for (std::size_t i = 0; i < table.size(); ++i) {
            const auto k = rows * ids[i / rows] + i % rows;
            table[i] =
                q8 ? codes[k] * (scales[k / 32] == 0x1c00 ? 1.f / 256 : 1.f / 512) : dense[k];
        }
        if (!ops::try_gemma4_ple_lookup(tid, w, tweight, float(eps), projection_scale,
                                        embedding_scale, input_scale, tproj, nullptr)) {
            std::cerr << label << " did not run\n";
            return 1;
        }
        cuda_synchronize();
    } else {
        ops::gemma4_ple_inputs(tproj, ttable, tweight, float(eps), projection_scale,
                               embedding_scale, input_scale, tproj, nullptr);
    }
    cuda_synchronize();
    std::vector<double> ref(rows * tokens), unscaled(ref.size());
    for (int t = 0; t < tokens; ++t) {
        for (int s = 0; s < slices; ++s) {
            const std::size_t base = std::size_t(t) * rows + std::size_t(s) * width;
            std::vector<double> a(width);
            double sum = 0;
            for (int i = 0; i < width; ++i) {
                a[i] = round_bf16(double(projection[base + i]) * projection_scale);
                sum += a[i] * a[i];
            }
            const double inverse = 1.0 / std::sqrt(sum / width + eps);
            for (int i = 0; i < width; ++i) {
                const double n = round_bf16(a[i] * inverse * weight[i]);
                const double e = round_bf16(double(table[base + i]) * embedding_scale);
                ref[base + i]      = round_bf16(n + e) * input_scale;
                unscaled[base + i] = round_bf16(n + double(table[base + i])) * input_scale;
            }
        }
    }
    const auto got = download_bf16(d_proj, ref.size());
    int failures   = verify_pointwise(label, got, ref, kCriterion);
    failures += d_proj.verify_guards(label + " guards");
    // Control: the table rows without their sqrt(P) scale must be far outside the criterion.
    const double distance = max_abs_difference(got, unscaled);
    std::cout << label << " control: output vs unscaled table rows max_abs=" << distance << '\n';
    if (distance < 0.5) {
        std::cerr << label << " control: the table scale is not observable\n";
        ++failures;
    }
    return failures;
}

// ---- sandwich norms ---------------------------------------------------------------------------

std::vector<double> normed(const float* x, const float* w, int width, double eps) {
    return rms_normalize(x, width, eps, w);
}

// Independent planar q8_1 reference from the stored, rounded BF16 input.
std::vector<std::uint8_t> vec_input_reference(const std::vector<std::uint16_t>& input) {
    std::vector<std::uint8_t> bytes(input.size() + input.size() / 8);
    auto cursor = input.size();
    auto half   = [&](float f) {
        const auto h    = quantized_weight::detail::f32_to_f16(f);
        bytes[cursor++] = static_cast<std::uint8_t>(h);
        bytes[cursor++] = static_cast<std::uint8_t>(h >> 8);
    };
    for (std::size_t i = 0; i < input.size(); i += 32) {
        float peak = 0.f;
        for (int j = 0; j < 32; ++j) peak = std::max(peak, std::abs(bf16_to_f32(input[i + j])));
        const float inv = peak > 0.f ? 127.f / peak : 0.f;
        int sum         = 0;
        for (int j = 0; j < 32; ++j) {
            const int q  = static_cast<int>(std::round(bf16_to_f32(input[i + j]) * inv));
            bytes[i + j] = static_cast<std::uint8_t>(q);
            sum += q;
        }
        const float scale = peak / 127.f;
        half(std::min(scale, 65504.f));
        half(std::clamp(scale * static_cast<float>(sum), -65504.f, 65504.f));
    }
    return bytes;
}

int run_residual_norm(const std::string& label, int width, int tokens, bool two_branches,
                      float scale, bool two_outputs, bool update_only = false,
                      bool three_outputs = false) {
    const auto x  = random_bf16_values(std::size_t(width) * tokens, 121 + width, -6.0f, 6.0f);
    const auto a  = random_bf16_values(std::size_t(width) * tokens, 131 + width, -30.0f, 30.0f);
    const auto b  = random_bf16_values(std::size_t(width) * tokens, 141 + width, -0.5f, 0.5f);
    const auto wa = random_bf16_values(width, 151 + width, 0.1f, 2.0f);
    const auto wb = random_bf16_values(width, 161 + width, 0.1f, 2.0f);
    const auto wp = random_bf16_values(width, 171 + width, 0.1f, 2.0f);
    const auto w1 = random_bf16_values(width, 181 + width, 0.1f, 20.0f);
    const auto w2 = random_bf16_values(width, 191 + width, 0.1f, 2.0f);
    const auto w3 = random_bf16_values(width, 197 + width, 0.01f, 0.2f);
    auto d_x = upload(bits(x)), d_a = upload(bits(a)), d_b = upload(bits(b));
    auto d_wa = upload(bits(wa)), d_wb = upload(bits(wb)), d_wp = upload(bits(wp));
    auto d_w1 = upload(bits(w1)), d_w2 = upload(bits(w2)), d_w3 = upload(bits(w3));
    GuardedDeviceBuffer d_o1(std::size_t(width) * tokens * 2),
        d_o2(std::size_t(width) * tokens * 2), d_o3(std::size_t(width) * tokens * 2);
    Tensor tx(d_x.data(), DType::BF16, {width, tokens});
    Tensor ta(d_a.data(), DType::BF16, {width, tokens});
    Tensor tb(d_b.data(), DType::BF16, {width, tokens});
    Tensor twa(d_wa.data(), DType::BF16, {width}), twb(d_wb.data(), DType::BF16, {width});
    Tensor twp(d_wp.data(), DType::BF16, {width});
    Tensor tw1(d_w1.data(), DType::BF16, {width}), tw2(d_w2.data(), DType::BF16, {width});
    Tensor tw3(d_w3.data(), DType::BF16, {width});
    Tensor to1(d_o1.data(), DType::BF16, {width, tokens}),
        to2(d_o2.data(), DType::BF16, {width, tokens}),
        to3(d_o3.data(), DType::BF16, {width, tokens});
    const double eps = 1e-6;
    const ops::ResidualBranch branch =
        two_branches ? ops::ResidualBranch{ta, &twa, &tb, &twb} : ops::ResidualBranch{ta};
    const ops::ResidualNormOutput outputs[] = {{tw1, to1}, {tw2, to2}, {tw3, to3}};
    const std::size_t used = update_only ? 0 : three_outputs ? 3 : two_outputs ? 2 : 1;
    // The same update launched joined (join_previous: a programmatic dependent of the kernel
    // before it, here the plain call) on a copy of x, into outputs of its own.
    auto d_jx = upload(bits(x));
    GuardedDeviceBuffer d_j1(std::size_t(width) * tokens * 2),
        d_j2(std::size_t(width) * tokens * 2), d_j3(std::size_t(width) * tokens * 2);
    Tensor tjx(d_jx.data(), DType::BF16, {width, tokens});
    Tensor tj1(d_j1.data(), DType::BF16, {width, tokens}),
        tj2(d_j2.data(), DType::BF16, {width, tokens}),
        tj3(d_j3.data(), DType::BF16, {width, tokens});
    const ops::ResidualNormOutput joined_outputs[] = {{tw1, tj1}, {tw2, tj2}, {tw3, tj3}};
    // Place a middle layer without changing the joined update, including
    // cases that take the original scalar or wide fallback.
    int failures               = 0;
    const std::size_t features = 3ULL * width * tokens;
    GuardedDeviceBuffer d_tap(features * 2);
    d_tap.fill(0x55);
    Tensor tap = Tensor(d_tap.data(), DType::BF16, {3 * width, tokens}).slice(0, width, width);
    ops::gemma4_residual_norm(tx, branch, twp, float(eps), scale, std::span(outputs, used),
                              nullptr);
    ops::gemma4_residual_norm(tjx, branch, twp, float(eps), scale, std::span(joined_outputs, used),
                              nullptr, true, used == 1 ? &tap : nullptr);
    cuda_synchronize();

    if (used == 1 && !two_branches && scale == 1.f && width % 32 == 0) {
        const std::size_t count = std::size_t(width) * tokens;
        const auto bytes        = count + count / 8;
        const bool eligible     = width % 256 == 0 && width <= 3072 && tokens <= 8;
        for (bool join : {false, true}) {
            auto ax = upload(bits(x));
            GuardedDeviceBuffer norm(2 * count), packed(bytes);
            Tensor residual(ax.data(), DType::BF16, {width, tokens});
            Tensor input(norm.data(), DType::BF16, {width, tokens});
            const auto issue = [&](void* data, std::size_t size) {
                return ops::detail::try_gemma4_vec_input(residual, ta, twp, float(eps),
                                                         {tw1, input}, {data, size}, nullptr, join);
            };
            if (issue(packed.data(), bytes - 1) || issue(input.data, bytes) ||
                issue(static_cast<std::uint8_t*>(packed.data()) + 1, bytes)) {
                std::cerr << label << " accepted invalid q8_1 span\n";
                ++failures;
                continue;
            }
            const auto ok = issue(packed.data(), bytes);
            cuda_synchronize();
            if (ok != eligible) {
                std::cerr << label << " wrong q8_1 guard\n";
                ++failures;
            }
            failures += verify_exact((label + " q8_1 residual").c_str(),
                                     from_device<std::uint16_t>(ax.data(), count),
                                     ok ? from_device<std::uint16_t>(d_x.data(), count) : bits(x));
            if (ok) {
                const auto ref = from_device<std::uint16_t>(d_o1.data(), count);
                failures += verify_exact((label + " q8_1 input").c_str(),
                                         from_device<std::uint16_t>(norm.data(), count), ref);
                failures += verify_exact((label + " q8_1 bytes").c_str(),
                                         from_device<std::uint8_t>(packed.data(), bytes),
                                         vec_input_reference(ref));
            }
            failures += packed.verify_guards(label + " q8_1 guards");
            failures += norm.verify_guards(label + " q8_1 input guards");
        }
    }

    if (used == 1) {
        std::vector<std::uint16_t> expected(features, 0x5555);
        const auto raw = from_device<std::uint16_t>(d_x.data(), std::size_t(width) * tokens);
        for (int c = 0; c < tokens; ++c) {
            std::copy_n(raw.begin() + c * width, width, expected.begin() + (3 * c + 1) * width);
        }
        failures += verify_exact((label + " tapped stream").c_str(),
                                 from_device<std::uint16_t>(d_tap.data(), features), expected);
        failures += d_tap.verify_guards(label + " tap guards");
        try {
            ops::gemma4_residual_norm(tx, branch, twp, float(eps), scale, std::span(outputs, used),
                                      nullptr, false, &tx);
            std::cerr << label << " accepted overlapping feature storage\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
    }

    std::vector<double> ref_x, ref_o1, ref_o2, ref_o3, stale_o1;
    for (int t = 0; t < tokens; ++t) {
        const std::size_t off = std::size_t(t) * width;
        std::vector<double> branch(width);
        if (two_branches) {
            const auto na = normed(a.data() + off, wa.data(), width, eps);
            const auto nb = normed(b.data() + off, wb.data(), width, eps);
            for (int i = 0; i < width; ++i) { branch[i] = na[i] + nb[i]; }
        } else {
            for (int i = 0; i < width; ++i) { branch[i] = a[off + i]; }
        }
        double sb = 0;
        for (const double v : branch) { sb += v * v; }
        const double ib = 1.0 / std::sqrt(sb / width + eps);
        std::vector<float> updated(width);
        for (int i = 0; i < width; ++i) {
            const double value = (x[off + i] + branch[i] * ib * wp[i]) * scale;
            // x' crosses its BF16 storage boundary before anything reads it again.
            updated[i] = bf16_to_f32(f32_to_bf16(static_cast<float>(value)));
            ref_x.push_back(value);
        }
        const auto o1 = normed(updated.data(), w1.data(), width, eps);
        const auto o2 = normed(updated.data(), w2.data(), width, eps);
        const auto o3 = normed(updated.data(), w3.data(), width, eps);
        const auto s1 = normed(x.data() + off, w1.data(), width, eps);
        ref_o1.insert(ref_o1.end(), o1.begin(), o1.end());
        ref_o2.insert(ref_o2.end(), o2.begin(), o2.end());
        ref_o3.insert(ref_o3.end(), o3.begin(), o3.end());
        stale_o1.insert(stale_o1.end(), s1.begin(), s1.end());
    }
    const auto got_x  = download_bf16(d_x, ref_x.size());
    const auto got_o1 = download_bf16(d_o1, ref_o1.size());
    failures += verify_pointwise(label + " x", got_x, ref_x, kCriterion);
    if (update_only) {
        // No normalized output was asked for: out1 keeps the allocation's 0xa5 fill.
        const auto untouched = from_device<std::uint16_t>(d_o1.data(), ref_o1.size());
        if (std::any_of(untouched.begin(), untouched.end(),
                        [](std::uint16_t w) { return w != 0xa5a5; })) {
            std::cerr << label << ": the update-only form wrote a normalized output\n";
            ++failures;
        }
        return failures + d_o1.verify_guards(label + " out1 guards");
    }
    // Output 1 carries a weight up to 20, so its absolute floor scales with it.
    failures += verify_pointwise(label + " out1", got_o1, ref_o1, PointwiseCriterion{0.2, 8.0e-3});
    if (two_outputs) {
        failures += verify_pointwise(label + " out2", download_bf16(d_o2, ref_o2.size()), ref_o2,
                                     kCriterion);
    }
    if (three_outputs) {
        // The router's weight (router_scale * H^-0.5) is small: its values sit far below 1.
        failures += verify_pointwise(label + " out3", download_bf16(d_o3, ref_o3.size()), ref_o3,
                                     kCriterion);
    }
    failures += d_o1.verify_guards(label + " out1 guards");
    failures += d_o2.verify_guards(label + " out2 guards");
    failures += d_o3.verify_guards(label + " out3 guards");
    {
        const std::size_t count = std::size_t(width) * tokens;
        bool same               = from_device<std::uint16_t>(d_x.data(), count) ==
                    from_device<std::uint16_t>(d_jx.data(), count);
        GuardedDeviceBuffer* plain[]  = {&d_o1, &d_o2, &d_o3};
        GuardedDeviceBuffer* joined[] = {&d_j1, &d_j2, &d_j3};
        for (std::size_t i = 0; i < used; ++i) {
            same = same && from_device<std::uint16_t>(plain[i]->data(), count) ==
                               from_device<std::uint16_t>(joined[i]->data(), count);
        }
        if (!same) {
            std::cerr << label << ": the joined launch differs from the plain one\n";
            ++failures;
        }
        failures += d_j1.verify_guards(label + " joined out1 guards");
    }
    // Control: a norm of the stream *before* this update — the order a fusion is most likely to
    // get wrong — must be far outside the criterion.
    const double distance = max_abs_difference(got_o1, stale_o1);
    std::cout << label << " control: out1 vs norm of the pre-update stream max_abs=" << distance
              << '\n';
    if (distance < 1.0) {
        std::cerr << label << " control: pre- and post-update norms indistinguishable\n";
        ++failures;
    }
    return failures;
}

int check_token_norm(int d, bool q8, bool scaled) {
    constexpr int vocab = 19, tokens = 4;
    const auto n = std::size_t(d) * tokens;
    const std::vector<std::int32_t> ids{18, 1, 0, 18};
    auto ids_dev      = upload(ids);
    const auto dense  = random_bf16_values(d * vocab, 340, -1.f, 1.f);
    const auto weight = random_bf16_values(d, 123, .25f, 1.5f);
    auto dense_dev = upload(bits(dense)), weight_dev = upload(bits(weight));
    std::vector<std::int8_t> codes(d * vocab);
    std::vector<std::uint16_t> scales(codes.size() / 32);
    for (std::size_t i = 0; i < codes.size(); ++i) codes[i] = int((i * 93 + 17) % 251) - 125;
    for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = (i % 2 ? 0x1c01 : 0x1800);
    auto code_dev = upload(codes), scale_dev = upload(scales);
    Weight table{};
    table.ndim     = 2;
    table.shape[0] = table.padded_shape[0] = vocab;
    table.shape[1] = table.padded_shape[1] = d;
    table.qtype                            = q8 ? QType::Q8_G32_FP16 : QType::BF16;
    table.layout                           = q8 ? QuantLayout::RowSplit : QuantLayout::Contiguous;
    table.qdata                            = q8 ? code_dev.data() : dense_dev.data();
    if (q8) {
        table.group = table.group_size = 32;
        table.scale_dtype              = DType::FP16;
        table.scales                   = scale_dev.data();
    }
    GuardedDeviceBuffer x(n * 2), y(n * 2);
    Tensor tx(x.data(), DType::BF16, {d, tokens}), ty(y.data(), DType::BF16, {d, tokens});
    Tensor tid(ids_dev.data(), DType::I32, {tokens}), tw(weight_dev.data(), DType::BF16, {d});
    constexpr float eps = 1.e-6f;
    const auto scale    = scaled ? bf16_to_f32(f32_to_bf16(std::sqrt(float(d)))) : 1.f;
    if (ops::try_embedding_norm(tid, table, scale, tw, eps, tx, tx, nullptr) ||
        !ops::try_embedding_norm(tid, table, scale, tw, eps, tx, ty, nullptr))
        return 1;
    cuda_synchronize();
    std::vector<double> residual(n), norm(n);
    for (int t = 0; t < tokens; ++t) {
        double sum = 0;
        for (int i = 0; i < d; ++i) {
            const int k = ids[t] * d + i;
            // Decode the two binary16 words exactly and round the gather
            // separately from the optional multiplier.
            const double f      = scales[k / 32] == 0x1c01 ? 1025. / 262144 : 1. / 512;
            const double v      = q8 ? round_bf16(codes[k] * f) : dense[k];
            const double r      = round_bf16(v * scale);
            residual[t * d + i] = r;
            sum += r * r;
        }
        const double inv = 1. / std::sqrt(sum / d + eps);
        for (int i = 0; i < d; ++i) norm[t * d + i] = residual[t * d + i] * inv * weight[i];
    }
    if (download_bf16(x, n) != residual) return 1;
    return verify_pointwise("token norm", download_bf16(y, n), norm, kCriterion) +
           x.verify_guards("token residual") + y.verify_guards("token norm");
}

int check_scale_norm(int d, int tokens) {
    const auto n    = std::size_t(d) * tokens;
    const auto seed = bits(random_bf16_values(n, 241 + d, -3.f, 3.f));
    auto x = upload(seed), expected = upload(seed);
    auto w = upload(bits(random_bf16_values(d, 311 + d, .5f, 1.5f)));
    GuardedDeviceBuffer y(n * 2), ref(n * 2);
    Tensor tx(x.data(), DType::BF16, {d, tokens}), te(expected.data(), DType::BF16, {d, tokens});
    Tensor ty(y.data(), DType::BF16, {d, tokens}), tr(ref.data(), DType::BF16, {d, tokens});
    Tensor tw(w.data(), DType::BF16, {d});
    constexpr float eps = 1.e-6f;
    const auto scale    = bf16_to_f32(f32_to_bf16(std::sqrt(float(d))));
    if (ops::try_gemma4_scale_norm(tx, scale, tw, eps, tx, nullptr)) return 1;
    ops::scale_bf16(te, scale, nullptr);
    ops::rmsnorm(te, tw, eps, false, tr, nullptr);
    if (!ops::try_gemma4_scale_norm(tx, scale, tw, eps, ty, nullptr)) return 1;
    cuda_synchronize();
    if (from_device<std::uint16_t>(x.data(), n) != from_device<std::uint16_t>(expected.data(), n) ||
        from_device<std::uint16_t>(y.data(), n) != from_device<std::uint16_t>(ref.data(), n)) {
        std::cerr << "scale + norm mismatch at width " << d << '\n';
        return 1;
    }
    return x.verify_guards("scaled residual") + y.verify_guards("scaled norm");
}

int check_vision_norm(int d, int tokens, bool last) {
    const auto n    = std::size_t(d) * tokens;
    const auto seed = bits(random_bf16_values(n, 413 + d, -2.f, 2.f));
    auto x = upload(seed), expected = upload(seed);
    auto p    = upload(bits(random_bf16_values(n, 441 + d, -3.f, 3.f)));
    auto w    = upload(bits(random_bf16_values(d, 451 + d, .5f, 1.5f)));
    auto gain = upload(bits(random_bf16_values(d, 463 + d, .1f, 2.f)));
    auto y    = upload(seed);
    GuardedDeviceBuffer ref(n * 2);
    Tensor tx(x.data(), DType::BF16, {d, tokens}), te(expected.data(), DType::BF16, {d, tokens});
    Tensor ty(y.data(), DType::BF16, {d, tokens}), tr(ref.data(), DType::BF16, {d, tokens});
    Tensor tp(p.data(), DType::BF16, {d, tokens});
    Tensor tw(w.data(), DType::BF16, {d}), tn(gain.data(), DType::BF16, {d});
    constexpr float eps = 1.e-6f;
    if (ops::try_gemma4_vision_norm(tx, tx, tw, &tn, eps, ty, nullptr)) return 1;
    ops::rmsnorm(tp, tw, eps, false, tr, nullptr);
    ops::residual_add(tr, te, nullptr);
    if (!last) ops::rmsnorm(te, tn, eps, false, tr, nullptr);
    if (!ops::try_gemma4_vision_norm(tx, tp, tw, last ? nullptr : &tn, eps, ty, nullptr)) return 1;
    cuda_synchronize();
    if (from_device<std::uint16_t>(x.data(), n) != from_device<std::uint16_t>(expected.data(), n) ||
        from_device<std::uint16_t>(y.data(), n) !=
            (last ? seed : from_device<std::uint16_t>(ref.data(), n))) {
        std::cerr << "vision postnorm mismatch at width " << d << " last=" << last << '\n';
        return 1;
    }
    return x.verify_guards("vision residual") + y.verify_guards("vision norm");
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    for (int d : {512, 514, 766, 768, 770, 1022, 1024, 1026, 1152, 1278, 1280, 1282, 1534, 1536,
                  1538, 2048, 2816, 5120, 5376})
        for (bool last : {false, true}) failures += check_vision_norm(d, 9, last);
    failures += check_vision_norm(1152, 576, false);
    for (int t : {910, 911}) failures += check_vision_norm(1152, t, false);
    // Every whole-stripe width plus partial rows in the adjacent dispatch classes.
    for (int d : {512,  514,  1024, 1026, 1536, 1538, 2048, 2050, 2558, 2560, 2562, 2816,
                  3072, 3074, 4096, 4098, 5120, 5376, 6144, 6146, 7168, 7170, 8192})
        failures += check_scale_norm(d, 5);
    for (int d : {1536, 1664, 2048, 2560, 2816, 4096, 4608, 5120, 5376}) {
        failures += check_token_norm(d, false, false);
        failures += check_token_norm(d, true, false);
        failures += check_token_norm(d, true, true);
    }
    // The four shipped geometries: 26B sliding/full, 31B sliding/full.
    // Cover both edges of an angle-table row as well as a completely
    // populated final row. Long positions keep angle and identity slots distinct.
    for (int pairs : {15, 16, 17, 63, 65, 255, 256}) {
        failures += run_qkv(
            {"D512 RoPE bank boundaries", 512, 16, 2, 7, 229351, 1.0e6, pairs, false}, false);
    }
    for (int pairs : {31, 32, 127, 128}) {
        failures +=
            run_qkv({"D256 complete head groups", 256, 8, 8, 1, 200719, 1.0e4, pairs, true}, true);
    }
    // Shared KV uses only the queries. run_qkv checks their bytes
    // against jointly prepared QKV in both the ordinary and turned bases.
    // Two query rows per warp once the prompt receives one CTA per
    // token. Compare the shared queries against both KV bases.
    failures +=
        run_qkv({"shared multi-head D256", 256, 16, 4, 277, 131083, 1.0e4, 128, false}, false);
    failures +=
        run_qkv({"shared multi-head D512", 512, 16, 1, 273, 131083, 1.0e6, 64, true}, false);
    failures += run_qkv({"shared sliding D256", 256, 8, 2, 17, 200719, 1.0e4, 128, false}, true);
    failures += run_qkv({"shared global D512", 512, 8, 1, 13, 236841, 1.0e6, 64, true}, true);
    failures += run_qkv({"shared D256 prompt", 256, 8, 2, 129, 3011, 1.0e4, 128, false}, false);
    failures += run_qkv({"shared D512 prompt", 512, 8, 1, 129, 3011, 1.0e6, 64, true}, false);
    failures += run_qkv({"D256 mixed rows", 256, 16, 4, 1, 203859, 1.0e4, 128, false}, true);
    // Complete K and V warp groups, two or four Q rows per warp.
    // The cached checks wrap slot zero and also pass separate places.
    failures += run_qkv({"D256 grouped prompt", 256, 16, 8, 289, 172003, 1.0e4, 128, false}, false);
    failures += run_qkv({"26B sliding D256 16/8", 256, 16, 8, 5, 0, 1.0e4, 128, false}, true);
    failures += run_qkv({"26B full D512 16/2 k=v", 512, 16, 2, 5, 3000, 1.0e6, 64, true}, true);
    failures +=
        run_qkv({"31B sliding D256 32/16", 256, 32, 16, 3, 262000, 1.0e4, 128, false}, false);
    failures += run_qkv({"31B full D512 32/4 k=v", 512, 32, 4, 17, 70000, 1.0e6, 64, true}, true);
    // 12B's: a verify that shares a token's rows among blocks, and a chunk of one block a token.
    failures += run_qkv({"12B sliding D256 16/4", 256, 16, 4, 40, 90000, 1.0e4, 128, false}, false);
    failures += run_qkv({"12B full D512 16/1 k=v", 512, 16, 1, 520, 0, 1.0e6, 64, true}, false);
    // DFlash drafters: the 16-token block of 26B (32/8) and 31B (64/8), and a context append.
    failures += run_dflash_qkv("dflash 26B block D128 32/8", 32, 8, 16, 1000);
    failures += run_dflash_qkv("dflash 31B block D128 64/8", 64, 8, 16, 250000);
    failures += run_dflash_qkv("dflash context D128 32/8", 32, 8, 37, 0);
    failures += run_geglu("geglu 26B dense", 2112, 7);
    failures += run_geglu("geglu 31B dense", 21504, 3);
    failures += run_geglu("geglu single", 704, 1);
    failures += run_geglu("geglu partial pack", 516, 19);
    failures += run_geglu("geglu long slice", 8, 65536);
    // The thin plane switches to four adjacent values at T65, including the
    // real E2B and E4B strides. A non-power-of-two width stays on the pair path.
    failures += run_geglu_planes("geglu last short slice", 256, 3, 1, 64);
    failures += run_geglu_planes("geglu E2B prompt slice", 256, 35, 17, 65);
    failures += run_geglu_planes("geglu E4B prompt slice", 256, 42, 41, 257);
    failures += run_geglu_planes("geglu thin 64", 64, 3, 1, 65);
    failures += run_geglu_planes("geglu thin 128", 128, 3, 1, 127);
    failures += run_geglu_planes("geglu thin pairs", 258, 3, 1, 129);
    failures += run_geglu_planes("geglu narrow slice", 384, 3, 1, 257);
    failures += run_geglu_planes("geglu pair-aligned slice", 514, 3, 1, 23);
    failures += run_geglu_planes("geglu packed slice", 1024, 3, 1, 23);
    for (const int width : {2048, 2056, 3072, 3080}) {
        failures +=
            run_residual_norm("residual_norm short update", width, 3, false, .5f, false, true);
        failures += run_residual_norm("residual_norm short output", width, 1, false, .5f, false);
        failures += run_residual_norm("residual_norm short pair", width, 8, false, 1.f, true);
        failures += run_residual_norm("residual_norm short triple", width, 5, false, 1.f, true,
                                      false, true);
    }
    for (int width : {256, 1536, 2048, 2304, 2560, 3072, 3104}) {
        for (int tokens : {1, 4, 8}) {
            failures += run_residual_norm("residual_norm q8_1 " + std::to_string(width) + " x " +
                                              std::to_string(tokens),
                                          width, tokens, false, 1.f, false);
        }
    }
    failures += run_residual_norm("residual_norm q8_1 outside width", 3328, 4, false, 1.f, false);
    failures += run_residual_norm("residual_norm q8_1 outside tokens", 2560, 9, false, 1.f, false);
    failures += run_residual_norm("residual_norm full single-vector boundary", 4096, 8, false, 1.f,
                                  true, false, true);
    failures +=
        run_residual_norm("residual_norm two-branch update", 2560, 4, true, .25f, false, true);
    failures += run_residual_norm("residual_norm 26B after attention", 2816, 5, false, 1.0f, true);
    failures += run_residual_norm("residual_norm 26B GGUF router norm", 2816, 5, false, 1.0f, true,
                                  false, true);
    failures += run_residual_norm("residual_norm decode router norm", 2816, 1, false, 1.0f, true,
                                  false, true);
    failures += run_residual_norm("residual_norm scalar width router norm", 2820, 3, false, 1.0f,
                                  true, false, true);
    failures += run_residual_norm("residual_norm 26B MoE join", 2816, 3, true, 0.0703125f, false);
    failures += run_residual_norm("residual_norm tap boundary", 2816, 32, true, 0.5f, false);
    failures += run_residual_norm("residual_norm wide tap", 2816, 33, false, 0.5f, false);
    failures += run_residual_norm("residual_norm scalar tap", 2820, 3, true, 0.5f, false);
    failures += run_residual_norm("residual_norm 31B dense join", 5376, 2, false, 0.8125f, false);
    failures += run_residual_norm("residual_norm decode column", 2816, 1, true, 0.5f, true);
    // A width that is not whole 16-byte vectors takes the scalar schedule.
    failures += run_residual_norm("residual_norm scalar width", 2820, 3, true, 0.5f, true);
    // Gemma 4 E2B/E4B: the update alone before the per-layer embedding block (both schedules),
    // the block's GeGLU over one layer's rows of the per-layer inputs, and those inputs.
    failures += run_residual_norm("residual_norm E2B update only", 1536, 4, false, 1.0f, false,
                                  true);
    failures += run_residual_norm("residual_norm update only scalar width", 1540, 2, false, 1.0f,
                                  false, true);
    for (int k : {1024, 1536, 2048, 2560, 3072}) {
        for (int t : {1, 3, 8, 9, 16, 23, 33, 64}) failures += run_ple_gate(k, t);
    }
    failures += run_ple_gate(1792, 1);
    failures += run_ple_gate(1536, 65);
    failures += run_geglu_planes("geglu E2B per-layer slice", 256, 35, 17, 5);
    failures += run_geglu_planes("geglu E4B per-layer slice decode", 256, 42, 41, 1);
    failures += run_ple_inputs("ple_inputs dense lookup", 256, 35, 3, 1536, true);
    failures += run_ple_inputs("ple_inputs Q8 lookup", 256, 42, 3, 2560, true, true);
    failures += run_ple_inputs("ple_inputs E2B", 256, 35, 3, 1536);
    failures += run_ple_inputs("ple_inputs E4B decode", 256, 42, 1, 2560);
    failures += run_ple_inputs("ple_inputs 2 pairs", 128, 33, 8, 1536);
    failures += run_ple_inputs("ple_inputs 1 pair", 64, 31, 9, 1536);
    failures += run_ple_inputs("ple_inputs 8 pairs", 512, 35, 3, 2560);
    failures += run_ple_inputs("ple_inputs narrow", 18, 4, 7, 288);
    for (int n : {256, 1536, 2560, 3072}) {
        for (int t : {1, 3, 7, 8, 9, 15, 16, 17, 23, 32, 33, 63, 64}) {
            failures += run_ple_output(n, t);
        }
    }
    failures += run_ple_output(240, 1);
    failures += run_ple_output(256, 65);
    failures += run_scale("scale E2B embedding rows", 1536, 5);
    failures += run_scale("scale E4B embedding decode", 2560, 1);

    if (failures != 0) {
        std::cerr << "gemma4_fused: " << failures << " checks failed\n";
        return 1;
    }
    std::cout << "gemma4_fused: all checks passed\n";
    return 0;
}
