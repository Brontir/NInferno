#include "models/nemotron_h/pass_nemochonk.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

using namespace ninferno;
using namespace ninferno::models::nemotron_h;
using namespace ninferno::test;

namespace {
bool check(int e, int k, bool tied) {
    constexpr int t     = 5;
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> logits(e * t), bias(e);
    for (int i = 0; i < e; ++i) {
        bias[i]           = tied ? 0.0F : ((i * 73) % 29 - 14) * 0.125F;
        logits[e + i]     = i == e - 1 ? inf : nan;
        logits[2 * e + i] = nan;
        logits[3 * e + i] = i % 2 ? -inf : 0.0F;
        logits[4 * e + i] = i % 31 ? 0.0F : inf;
    }
    auto input = to_device_bf16(logits), b = to_device(bias);
    GuardedDeviceBuffer ids(sizeof(int) * k * t);
    route_topk(Tensor(input.p, DType::BF16, {e, t}), Tensor(b.p, DType::FP32, {e}), k,
               static_cast<int*>(ids.data()), nullptr);
    cuda_synchronize();
    if (ids.verify_guards("prediction ids")) return false;
    const auto got = from_device<int>(ids.data(), k * t);
    for (int row = 0; row < t; ++row) {
        // Sigmoid at the three represented numeric inputs is exactly 0, 0.5 or 1.
        std::vector<float> rank(e);
        for (int i = 0; i < e; ++i) {
            const float x = logits[row * e + i];
            rank[i] = std::isnan(x) ? -inf : (x > 0.0F ? 1.0F : x < 0.0F ? 0.0F : 0.5F) + bias[i];
        }
        for (int j = 0; j < k; ++j) {
            const int id =
                static_cast<int>(std::max_element(rank.begin(), rank.end()) - rank.begin());
            if (got[row * k + j] != id) return false;
            rank[id] = -inf;
        }
    }
    return true;
}
} // namespace

int main() {
    for (int e : {1, 15, 16, 17, 31, 32, 33, 255, 256, 257, 383, 384, 511, 512, 513, 1025, 2048}) {
        for (int k : {1, 2, 6, 15, 16, 17}) {
            if (k <= e && (!check(e, k, true) || !check(e, k, false))) {
                std::cerr << "route_topk failed for E=" << e << " k=" << k << '\n';
                return 1;
            }
        }
    }
}
