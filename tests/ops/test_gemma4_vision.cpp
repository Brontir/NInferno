#include "core/device.h"
#include "ninferno/ops/gemma4_vision.h"
#include "ops/op_tester.h"
#include "ops/oracle.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

// One BF16 output rounding from an FP32 interior (8-bit significand: 3.9e-3 relative); the
// absolute floor covers rotated values that cancel toward zero.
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

double round_bf16(double value) { return bf16_to_f32(f32_to_bf16(static_cast<float>(value))); }

// A distinct row for each x and y catches the former corner-major upload:
// patch p must add rows px and S+py, even on a non-square grid.
int run_axial(const std::string& label, int hidden, int width, int rows, int offset = 0,
              bool normalize = false) {
    const int patches     = width * rows;
    const int side        = std::max(width, rows) + 1;
    const std::size_t n   = std::size_t(patches) * hidden;
    const auto table      = random_bf16_values(std::size_t(2) * side * hidden, 103u, -2.0f, 2.0f);
    const auto x          = random_bf16_values(n + offset, 104u, -4.0f, 4.0f);
    const auto table_bits = bits(table);
    const auto xb         = bits(x);
    auto dt = upload(table_bits), dx = upload(xb);
    GuardedDeviceBuffer dp(2 * std::size_t(patches) * sizeof(std::int32_t));
    Tensor t(dt.data(), DType::BF16, {hidden, 2 * side});
    Tensor ids(dp.data(), DType::I32, {2, patches});
    auto* out = static_cast<std::uint16_t*>(dx.data()) + offset;
    Tensor values(out, DType::BF16, {hidden, patches});
    const auto gain = random_bf16_values(hidden, 123u, .25f, 1.5f);
    auto dg         = upload(bits(gain));
    GuardedDeviceBuffer dy(n * 2);
    Tensor w(dg.data(), DType::BF16, {hidden}), y(dy.data(), DType::BF16, {hidden, patches});
    constexpr float eps = 1.e-6f;
    if (normalize) {
        if (ops::try_gemma4_vision_position_norm(t, width, ids, values, w, eps, values, nullptr) ||
            !ops::try_gemma4_vision_position_norm(t, width, ids, values, w, eps, y, nullptr))
            return 1;
    } else
        ops::gemma4_vision_add_position(t, width, ids, values, nullptr);
    cuda_synchronize();
    std::vector<std::int32_t> coordinates(std::size_t(patches) * 2);
    std::vector<double> reference(n);
    for (int py = 0; py < rows; ++py) {
        for (int px = 0; px < width; ++px) {
            const auto patch           = std::size_t(py) * width + px;
            coordinates[2 * patch]     = px;
            coordinates[2 * patch + 1] = py;
            for (int d = 0; d < hidden; ++d) {
                const auto i = patch * hidden + d;
                reference[i] = static_cast<double>(x[offset + i]) +
                               table[std::size_t(px) * hidden + d] +
                               table[std::size_t(side + py) * hidden + d];
            }
        }
    }
    int failures = verify_pointwise(label, from_device_bf16(out, n), reference,
                                    PointwiseCriterion{1.0e-5, 3.95e-3});
    if (normalize) {
        std::vector<double> expected(n);
        for (int p = 0; p < patches; ++p) {
            double sum      = 0;
            const auto base = std::size_t(p) * hidden;
            for (int i = 0; i < hidden; ++i) {
                auto v             = round_bf16(reference[base + i]);
                expected[base + i] = v;
                sum += v * v;
            }
            const double inv = 1. / std::sqrt(sum / hidden + eps);
            for (int i = 0; i < hidden; ++i) expected[base + i] *= inv * gain[i];
        }
        failures += verify_pointwise(label + " RMSNorm", download_bf16(dy, n), expected,
                                     PointwiseCriterion{1.e-3, 8.e-3});
        failures += dy.verify_guards(label + " norm guards");
    }
    failures += verify_exact((label + " xy").c_str(),
                             from_device<std::int32_t>(dp.data(), coordinates.size()), coordinates);
    failures += verify_exact((label + " table").c_str(),
                             from_device<std::uint16_t>(dt.data(), table_bits.size()), table_bits);
    if (offset && from_device<std::uint16_t>(dx.data(), 1)[0] != xb[0]) { ++failures; }
    failures += dt.verify_guards(label + " table guards");
    failures += dp.verify_guards(label + " positions guards");
    failures += dx.verify_guards(label + " patches guards");
    return failures;
}

// The tower's 31B geometry (D72, 16 heads) and a small one, on one packed [q; k; v] projection
// output whose token stride is the three planes; positions on a patch grid.
int run_qkv(const std::string& label, int d, int heads, int tokens, int grid_width,
            float q_scale) {
    const int rows    = d * heads;
    const auto packed = random_bf16_values(std::size_t(3) * rows * tokens, 11 + d, -3.0f, 3.0f);
    const auto qw     = random_bf16_values(d, 13 + d, 0.5f, 1.5f);
    const auto kw     = random_bf16_values(d, 17 + d, 0.5f, 1.5f);
    std::vector<std::int32_t> pos(std::size_t(2) * tokens);
    for (int t = 0; t < tokens; ++t) {
        pos[2 * t]     = t % grid_width;
        pos[2 * t + 1] = t / grid_width;
    }
    auto d_packed = upload(bits(packed));
    auto d_qw = upload(bits(qw)), d_kw = upload(bits(kw));
    auto d_pos = upload(pos);
    const auto plane = std::size_t(rows) * tokens;
    GuardedDeviceBuffer d_q(plane * 2), d_k(plane * 2), d_v(plane * 2);
    Tensor all(d_packed.data(), DType::BF16, {3 * rows, tokens});
    const Tensor q_src = all.slice(0, 0, rows), k_src = all.slice(0, rows, rows),
                 v_src = all.slice(0, 2 * rows, rows);
    Tensor tpos(d_pos.data(), DType::I32, {2, tokens});
    Tensor tqw(d_qw.data(), DType::BF16, {d}), tkw(d_kw.data(), DType::BF16, {d});
    Tensor q(d_q.data(), DType::BF16, {d, heads, tokens}), k(d_k.data(), DType::BF16, {d, heads, tokens}),
        v(d_v.data(), DType::BF16, {d, heads, tokens});
    const double eps = 1.0e-6, theta = 100.0;
    ops::gemma4_vision_qkv_prepare(q_src, k_src, v_src, d, tpos, tqw, tkw, float(eps),
                                   float(theta), q_scale, q, k, v, nullptr);
    cuda_synchronize();
    std::vector<double> ref_q(plane), ref_k(plane), ref_v(plane), swapped_k(plane);
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            for (int which = 0; which < 3; ++which) {
                const float* x = packed.data() + std::size_t(t) * 3 * rows +
                                 std::size_t(which) * rows + std::size_t(h) * d;
                double ss = 0;
                for (int i = 0; i < d; ++i) { ss += double(x[i]) * x[i]; }
                const double inv = 1.0 / std::sqrt(ss / d + eps);
                const auto at    = std::size_t(t) * rows + std::size_t(h) * d;
                if (which == 2) {
                    for (int i = 0; i < d; ++i) { ref_v[at + i] = x[i] * inv; }
                    continue;
                }
                const auto& w = which == 0 ? qw : kw;
                for (int axes = 0; axes < 2; ++axes) {
                    auto& dst = which == 0 ? ref_q : (axes == 0 ? ref_k : swapped_k);
                    if (which == 0 && axes == 1) { continue; }
                    for (int i = 0; i < d / 2; ++i) {
                        const double a = x[i] * inv * w[i];
                        const double b = x[i + d / 2] * inv * w[i + d / 2];
                        int axis       = i < d / 4 ? 0 : 1;
                        if (axes == 1) { axis = 1 - axis; }
                        const int j      = i < d / 4 ? i : i - d / 4;
                        const double phi = pos[2 * t + axis] * std::pow(theta, -4.0 * j / d);
                        const double s = which == 0 ? q_scale : 1.0;
                        dst[at + i]         = (a * std::cos(phi) - b * std::sin(phi)) * s;
                        dst[at + i + d / 2] = (b * std::cos(phi) + a * std::sin(phi)) * s;
                    }
                }
            }
        }
    }
    int failures = verify_pointwise(label + " q", download_bf16(d_q, plane), ref_q, kCriterion);
    const auto got_k = download_bf16(d_k, plane);
    failures += verify_pointwise(label + " k", got_k, ref_k, kCriterion);
    failures += verify_pointwise(label + " v", download_bf16(d_v, plane), ref_v, kCriterion);
    GuardedDeviceBuffer tmp(std::size_t(d) * tokens * sizeof(float));
    Tensor phases(tmp.data(), DType::FP32, {d, tokens});
    if (ops::try_gemma4_vision_phases(tpos, heads, float(theta), phases, nullptr)) {
        const auto rq = from_device<std::uint16_t>(d_q.data(), plane);
        const auto rk = from_device<std::uint16_t>(d_k.data(), plane);
        const auto rv = from_device<std::uint16_t>(d_v.data(), plane);
        ops::gemma4_vision_qkv_prepare(q_src, k_src, v_src, d, tpos, tqw, tkw, float(eps),
                                       float(theta), q_scale, q, k, v, nullptr, &phases);
        cuda_synchronize();
        if (from_device<std::uint16_t>(d_q.data(), plane) != rq ||
            from_device<std::uint16_t>(d_k.data(), plane) != rk ||
            from_device<std::uint16_t>(d_v.data(), plane) != rv) {
            std::cerr << label << " cached phases changed Q/K/V\n";
            ++failures;
        }
    }
    failures += tmp.verify_guards(label + " phase guards");
    failures += d_q.verify_guards(label + " q guards") + d_k.verify_guards(label + " k guards") +
                d_v.verify_guards(label + " v guards");
    const double distance = max_abs_difference(got_k, swapped_k);
    std::cout << label << " control: k vs the axes swapped max_abs=" << distance << '\n';
    // One token sits at (0, 0): both axes rotate by zero, nothing to tell apart.
    if (tokens > 1 && distance < 0.25) {
        std::cerr << label << " control: the x and y axes are indistinguishable\n";
        ++failures;
    }
    return failures;
}

int run_pool(const std::string& label, int hidden, int width, int rows, int kernel) {
    const int patches = width * rows;
    const int out_w = width / kernel, tokens = out_w * (rows / kernel);
    const auto x     = random_bf16_values(std::size_t(hidden) * patches, 31 + width, -2.0f, 2.0f);
    const auto bias  = random_bf16_values(hidden, 37, -5.0f, 5.0f);
    const auto scale = random_bf16_values(hidden, 41, 0.05f, 0.5f);
    auto d_x = upload(bits(x)), d_b = upload(bits(bias)), d_s = upload(bits(scale));
    GuardedDeviceBuffer d_out(std::size_t(hidden) * tokens * 2);
    Tensor tx(d_x.data(), DType::BF16, {hidden, patches});
    Tensor tb(d_b.data(), DType::BF16, {hidden}), ts(d_s.data(), DType::BF16, {hidden});
    Tensor out(d_out.data(), DType::BF16, {hidden, tokens});
    const double root = std::sqrt(double(hidden)), eps = 1.0e-6;
    ops::gemma4_vision_pool(tx, width, kernel, tb, ts, float(root), float(eps), out, nullptr);
    cuda_synchronize();
    std::vector<double> ref(std::size_t(hidden) * tokens), transposed(ref.size());
    for (int pass = 0; pass < 2; ++pass) {
        auto& dst = pass == 0 ? ref : transposed;
        for (int n = 0; n < tokens; ++n) {
            // pass 1: the grid read column-major (a wrong raster order)
            const int ny = pass == 0 ? n / out_w : n % (rows / kernel);
            const int nx = pass == 0 ? n % out_w : n / (rows / kernel);
            std::vector<double> s(hidden);
            double ss = 0;
            for (int dd = 0; dd < hidden; ++dd) {
                double acc = 0;
                for (int dy = 0; dy < kernel; ++dy) {
                    for (int dx = 0; dx < kernel; ++dx) {
                        const auto p = std::size_t(kernel * ny + dy) * width + kernel * nx + dx;
                        acc += x[p * hidden + dd];
                    }
                }
                const double m = round_bf16(acc / (kernel * kernel));
                s[dd]          = round_bf16((m * float(root) - bias[dd]) * scale[dd]);
                ss += s[dd] * s[dd];
            }
            const double inv = 1.0 / std::sqrt(ss / hidden + eps);
            for (int dd = 0; dd < hidden; ++dd) {
                dst[std::size_t(n) * hidden + dd] = s[dd] * inv;
            }
        }
    }
    const auto got = download_bf16(d_out, ref.size());
    int failures   = verify_pointwise(label, got, ref, kCriterion);
    failures += d_out.verify_guards(label + " guards");
    if (width != rows) {
        const double distance = max_abs_difference(got, transposed);
        std::cout << label << " control: output vs a column-major grid max_abs=" << distance
                  << '\n';
        if (distance < 0.25) {
            std::cerr << label << " control: the raster order is not what was read\n";
            ++failures;
        }
    }
    return failures;
}

template <class F>
int expect_invalid(const std::string& label, F f) {
    try {
        f();
    } catch (const std::invalid_argument&) { return 0; }
    std::cerr << label << ": no invalid_argument\n";
    return 1;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    failures += run_axial("axial norm 31B", 1152, 48, 48, 0, true);
    failures += run_axial("axial norm rectangular", 896, 18, 9, 0, true);
    failures += run_axial("axial 31B tower", 1152, 48, 48);
    failures += run_axial("axial wide", 1024, 72, 48);
    failures += run_axial("axial multiple tiles", 3072, 12, 9);
    failures += run_axial("axial partial tile", 1032, 3, 5);
    failures += run_axial("axial odd", 17, 7, 3);
    failures += run_axial("axial pair tile", 72, 11, 3);
    failures += run_axial("axial even unpaired pack", 1026, 9, 3);
    failures += run_axial("axial misaligned", 72, 11, 3, 1);
    failures += run_axial("axial long row", 1, 65536, 1);
    failures += run_axial("axial tall column", 1, 1, 65536);
    failures += run_qkv("qkv D72 phase reuse", 72, 16, 144, 12, std::sqrt(72.f));
    failures += run_qkv("qkv D64 tail head", 64, 5, 121, 11, 8.f);
    failures += run_qkv("qkv D64 12 heads", 64, 12, 324, 18, 8.f);
    failures += run_qkv("qkv D72 tail head", 72, 15, 576, 24, std::sqrt(72.f));
    failures += run_qkv("qkv D72 patch grid", 72, 16, 576, 24, std::sqrt(72.f));
    failures += run_qkv("qkv D80", 80, 13, 121, 11, 1.f);
    failures += run_qkv("qkv D96", 96, 9, 121, 11, 1.f);
    failures += run_qkv("qkv D128", 128, 12, 121, 11, 1.f);
    failures += run_qkv("qkv D68 nonuniform tail", 68, 13, 121, 11, std::sqrt(68.f));
    failures += run_qkv("qkv D256", 256, 3, 121, 11, 16.f);
    failures += run_qkv("qkv 31B tower D72 16 heads", 72, 16, 37, 9, std::sqrt(72.0f));
    failures += run_qkv("qkv D72 one token", 72, 16, 1, 1, 1.0f);
    failures += run_qkv("qkv D64 4 heads", 64, 4, 130, 13, 1.0f);
    failures += run_pool("pool 31B 1152 12x9", 1152, 12, 9, 3);
    failures += run_pool("pool 1152 48x48", 1152, 48, 48, 3);
    failures += run_pool("pool final lane 769", 769, 15, 12, 3);
    failures += run_pool("pool four full stripes", 1024, 15, 12, 3);
    failures += run_pool("pool final lane 1025", 1025, 24, 12, 3);
    failures += run_pool("pool final lane 1281", 1281, 36, 12, 3);
    failures += run_pool("pool six full stripes", 1536, 36, 12, 3);
    failures += run_pool("pool wider fallback", 1537, 15, 12, 3);
    failures += run_pool("pool window fallback", 1152, 16, 12, 2);
    failures += run_pool("pool odd width 33x6 k3", 72, 33, 6, 3);
    failures += run_pool("pool k2", 1152, 18, 12, 2);
    failures += run_pool("pool k1", 64, 4, 2, 1);
    {
        GuardedDeviceBuffer buf(1 << 16);
        GuardedDeviceBuffer db(4096);
        Tensor table(buf.data(), DType::BF16, {8, 8});
        Tensor image(db.data(), DType::BF16, {8, 6});
        Tensor coords(static_cast<unsigned char*>(db.data()) + 256, DType::I32, {2, 6});
        for (int width : {0, 1, 4, 6}) {
            failures += expect_invalid("invalid raster grid", [&] {
                ops::gemma4_vision_add_position(table, width, coords, image, nullptr);
            });
        }
        Tensor aliased(image.data, DType::I32, {2, 6});
        failures += expect_invalid("positions overlap patches", [&] {
            ops::gemma4_vision_add_position(table, 3, aliased, image, nullptr);
        });
        Tensor x(buf.data(), DType::BF16, {72, 9});
        Tensor o(buf.data(), DType::BF16, {72, 1});
        failures += expect_invalid("pool width not a multiple of k", [&] {
            ops::gemma4_vision_pool(x, 2, 3, o, o, 1.0f, 1e-6f, o, nullptr);
        });
        Tensor src(buf.data(), DType::BF16, {70, 2});
        Tensor out(buf.data(), DType::BF16, {70, 1, 2});
        Tensor pos(buf.data(), DType::I32, {2, 2});
        failures += expect_invalid("qkv D70", [&] {
            ops::gemma4_vision_qkv_prepare(src, src, src, 70, pos, out, out, 1e-6f, 100.0f, 1.0f,
                                           out, out, out, nullptr);
        });
    }
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "gemma4_vision: ok\n";
    return 0;
}
