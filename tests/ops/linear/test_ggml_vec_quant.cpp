// GGML vector activation. Independently compute the signed codes, each block's
// scale and its sum of quantized values before the vector product reads them.
#include "ops/generic/ggml_mmq/ggml_mmq.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
namespace ggml = ninferno::ops::ggml_mmq;

namespace {

int check(int k, int tokens, int pitch) {
    constexpr float max_half = 65504.0F;
    const int ld             = k + pitch;
    std::mt19937 rng(554U);
    std::vector<std::uint16_t> x(ld * tokens, f32_to_bf16(12.0F));
    const auto offset = ggml::vec_scales_offset(k, tokens);
    std::vector<std::uint8_t> reference(ggml::vec_activation_bytes(k, tokens), 0x51);
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < k; j += 32) {
            float maximum = 0.0F;
            for (int i = 0; i < 32; ++i) {
                float a = static_cast<float>(static_cast<int>(rng() % 65537) - 32768) * 0x1p-10F;
                switch ((j / 32 + t) % 11) {
                case 0:
                    a = 0.0F;
                    break;
                case 1:
                    a = 4000.0F;
                    break;
                case 2:
                    a = -4000.0F;
                    break;
                case 3:
                    a = i == 0 ? 127.0F : static_cast<float>(i) - 15.5F;
                    break;
                case 4:
                    a *= 0x1p-20F;
                    break;
                case 5:
                    a *= 0x1p20F;
                    break;
                default:
                    break;
                }
                const auto bits   = f32_to_bf16(a);
                x[t * ld + j + i] = bits;
                maximum           = std::max(maximum, std::abs(bf16_to_f32(bits)));
            }
            const float scale = maximum / 127.0F;
            const float inv   = maximum == 0.0F ? 0.0F : 127.0F / maximum;
            int sum           = 0;
            for (int i = 0; i < 32; ++i) {
                const int code = static_cast<int>(std::round(bf16_to_f32(x[t * ld + j + i]) * inv));
                sum += code;
                reference[t * k + j + i] = static_cast<std::uint8_t>(code);
            }
            const std::uint16_t pair[2] = {
                quantized_weight::detail::f32_to_f16(std::min(scale, max_half)),
                quantized_weight::detail::f32_to_f16(std::clamp(scale * sum, -max_half, max_half))};
            std::memcpy(reference.data() + offset + ((t * k + j) / 32) * sizeof(pair), pair,
                        sizeof(pair));
        }
    }
    GuardedDeviceBuffer input(x.size() * sizeof(std::uint16_t));
    input.copy_from_host(x.data(), input.bytes());
    GuardedDeviceBuffer output(reference.size());
    output.fill(0x51);
    ggml::vec_quantize_activation(static_cast<const __nv_bfloat16*>(input.data()), ld, k, tokens,
                                  output.data(), nullptr);
    cuda_synchronize();
    const auto label = std::string("q8_1 K") + std::to_string(k) + " T" + std::to_string(tokens);
    return verify_exact(label.c_str(), from_device<std::uint8_t>(output.data(), reference.size()),
                        reference) +
           input.verify_guards(label) + output.verify_guards(label);
}

} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    int errors = 0;
    for (int k : {32, 96, 544, 2816, 3840, 5120, 11008, 16384}) {
        for (int t : {1, 3, 8}) {
            errors += check(k, t, 0);
            errors += check(k, t, 2);
        }
    }
    std::cout << (errors ? "FAIL" : "OK") << " GGML vector activation\n";
    return errors ? 1 : 0;
}