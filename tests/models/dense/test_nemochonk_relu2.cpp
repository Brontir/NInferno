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

int main() {
    for (int n : {2048, 32768, 262143, 262144, 262146}) {
        for (int offset : {0, 1}) {
            std::vector<std::uint16_t> host(n + 2);
            for (int i = 0; i < n + 2; ++i) {
                host[i] = f32_to_bf16(static_cast<float>((i * 31) % 997 - 498) / 32.0F);
            }
            for (float clamp : {0.0F, 6.0F}) {
                auto buf = to_device(host);
                Tensor x(static_cast<std::uint16_t*>(buf.p) + offset, DType::BF16, {n});
                relu2_inplace(x, clamp, nullptr);
                cuda_synchronize();
                const auto result = from_device<std::uint16_t>(buf, host.size());
                for (int i = 0; i < n + 2; ++i) {
                    if (i < offset || i >= n + offset) {
                        if (result[i] != host[i]) return 1;
                        continue;
                    }
                    double v = std::max(0.0, double(bf16_to_f32(host[i])));
                    if (clamp > 0) v = clamp * std::tanh(v / clamp);
                    if (!(std::abs(bf16_to_f32(result[i]) - v * v) <= 0.004 * v * v)) {
                        std::cerr << "squared ReLU failed at " << i << " of " << n << " cap "
                                  << clamp << '\n';
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}
