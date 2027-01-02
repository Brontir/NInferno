#include "models/nemotron_h/pass_nemochonk.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace ninferno;
using namespace ninferno::models::nemotron_h;
using namespace ninferno::test;

namespace {
double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

// Include every BF16 payload four times, also comparing the sign of
// zeros, NaN handling and values near the underflow boundaries.
bool check_rectifier() {
    constexpr int n = 4 * 65536;
    std::vector<std::uint16_t> input(n + 1);
    for (int i = 0; i < n; ++i) input[i] = static_cast<std::uint16_t>(i);
    input[n] = 0x5a5a;
    auto a = to_device(input), b = to_device(input);
    Tensor packed(a.p, DType::BF16, {n}), scalar(b.p, DType::BF16, {n + 1});
    relu2_inplace(packed, 0.f, nullptr);
    relu2_inplace(scalar, 0.f, nullptr);
    cuda_synchronize();
    auto p       = from_device<std::uint16_t>(a, n + 1);
    const auto r = from_device<std::uint16_t>(b, n);
    return p[n] == input[n] && std::equal(r.begin(), r.end(), p.begin());
}

// Compute every write, stream mixture and RMS gain in FP64 from represented inputs.
bool check(int h, int k, bool update, bool dual) {
    constexpr int t     = 3;
    constexpr float eps = 1.e-6F, max_forget = .25F;
    std::vector<float> state(h * k * t), input(h * t), wa(h), wb(h);
    for (int i = 0; i < h * k * t; ++i) state[i] = float((i * 71) % 257 - 127) / 128;
    for (int i = 0; i < h * t; ++i) input[i] = float((i * 59) % 157 - 78) / 64;
    for (int i = 0; i < h; ++i) {
        wa[i] = float((i * 7) % 89 - 44) / 32;
        wb[i] = float((i * 13) % 127 - 63) / 32;
    }
    const std::vector<float> write{.2F, -.4F, .1F, .9F}, retention{.4F, .3F, -.2F, -.7F},
        a{.6F, -.1F, .3F, .8F}, b{-.6F, .2F, .5F, -.3F};
    auto x = to_device(state), u = to_device_bf16(input), ga = to_device_bf16(wa),
         gb = to_device_bf16(wb);
    auto w = to_device(write), r = to_device(retention), la = to_device(a), lb = to_device(b);
    DeviceBuffer oa(h * t * 2), ob(h * t * 2);
    ob.fill(0);
    Tensor streams(x.p, DType::FP32, {h, k, t}), values(u.p, DType::BF16, {h, t});
    Tensor na(ga.p, DType::BF16, {h}), nb(gb.p, DType::BF16, {h});
    Tensor out_a(oa.p, DType::BF16, {h, t}), out_b(ob.p, DType::BF16, {h, t});
    Tensor logit_a(la.p, DType::FP32, {k}), logit_b(lb.p, DType::FP32, {k});
    WidePort port{{}, Tensor(w.p, DType::FP32, {k}), Tensor(r.p, DType::FP32, {k})};
    const WideRead first{&logit_a, &na, &out_a}, second{&logit_b, &nb, &out_b};
    wide_step(streams, update ? &port : nullptr, update ? &values : nullptr, max_forget, first,
              dual ? &second : nullptr, eps, nullptr);
    cuda_synchronize();
    const auto got = from_device<float>(x, state.size());
    const auto va = from_device_bf16(oa, h * t), vb = from_device_bf16(ob, h * t);
    if (!update && got != state) return false;
    for (int row = 0; row < t; ++row) {
        std::vector<double> ma(h), mb(h);
        double sa = 0, sb = 0;
        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < k; ++j) {
                int pos  = (row * k + j) * h + i;
                double v = state[pos];
                if (update) {
                    v = (1 - max_forget * sigmoid(-retention[j])) * v +
                        2 * sigmoid(write[j]) * input[row * h + i];
                }
                if (!(std::abs(v - got[pos]) < 1.e-6)) return false;
                ma[i] += sigmoid(a[j]) * v;
                mb[i] += sigmoid(b[j]) * v;
            }
            sa += ma[i] * ma[i];
            sb += mb[i] * mb[i];
        }
        for (int i = 0; i < h; ++i) {
            const double ra = ma[i] * wa[i] / std::sqrt(sa / h + eps);
            const double rb = dual ? mb[i] * wb[i] / std::sqrt(sb / h + eps) : 0;
            if (!(std::abs(ra - va[row * h + i]) <= 0.004 * std::abs(ra) + 1.e-5 &&
                  std::abs(rb - vb[row * h + i]) <= 0.004 * std::abs(rb) + 1.e-5))
                return false;
        }
    }
    return true;
}

bool check_init(int h, int k) {
    constexpr int t = 7;
    std::vector<float> input(h * t);
    for (int i = 0; i < h * t; ++i) input[i] = static_cast<float>(i % 251 - 125);
    auto src = to_device_bf16(input);
    DeviceBuffer dest(h * k * t * sizeof(float));
    Tensor streams(dest.p, DType::FP32, {h, k, t});
    wide_init(Tensor(src.p, DType::BF16, {h, t}), streams, nullptr);
    cuda_synchronize();
    auto got = from_device<float>(dest, h * k * t);
    for (int i = 0; i < h * k * t; ++i)
        if (got[i] != input[(i / (h * k)) * h + i % h]) return false;
    return true;
}
} // namespace

int main() {
    if (!check_rectifier()) {
        std::cerr << "packed rectifier changed BF16 output\n";
        return 1;
    }
    for (int h : {769, 1024, 1025, 2048, 2049, 3071, 3072, 3073, 5113, 8192}) {
        for (int k : {1, 2, 3, 4}) {
            if (!check_init(h, k)) return 1;
            for (int mode = 0; mode < 4; ++mode) {
                if (!check(h, k, mode & 1, mode & 2)) {
                    std::cerr << "wide residual failed at h=" << h << " streams=" << k
                              << " mode=" << mode << '\n';
                    return 1;
                }
            }
        }
    }
    return 0;
}
