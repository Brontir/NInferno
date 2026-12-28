// The MMQ plane feeds several independent BF16 projections. Their leading
// dimensions and offsets can differ, including views of a larger tensor.
#include "ops/generic/generic_gemm_internal.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
namespace g = ninferno::ops::detail::generic;

namespace {

int scatter(std::vector<int> rows, int tokens, int pad, int offset, bool relu2) {
    g::GemmArgs a;
    a.segments = static_cast<int>(rows.size());
    a.tokens   = tokens;
    a.relu2    = relu2;
    std::vector<std::size_t> starts;
    std::size_t size = 0;
    for (int s = 0; s < a.segments; ++s) {
        starts.push_back(size + offset);
        a.rows += rows[s];
        a.segment_end[s] = a.rows;
        a.ld[s]          = rows[s] + pad * (s + 1);
        size += a.ld[s] * tokens + offset + 8;
    }
    const int plane_rows = a.rows + 4;
    std::vector<float> plane(plane_rows * tokens);
    for (std::size_t i = 0; i < plane.size(); ++i) {
        plane[i] = static_cast<float>(static_cast<int>((i * 16381) % 65537) - 32768) * 0x1p-10F;
    }
    std::vector<std::uint16_t> ref(size, 0x7171);
    GuardedDeviceBuffer input(plane.size() * sizeof(float));
    input.copy_from_host(plane.data(), input.bytes());
    GuardedDeviceBuffer out(ref.size() * sizeof(std::uint16_t));
    out.fill(0x71);
    for (int s = 0; s < a.segments; ++s) {
        a.out[s]        = static_cast<std::uint16_t*>(out.data()) + starts[s];
        const int begin = a.segment_end[s] - rows[s];
        for (int t = 0; t < tokens; ++t) {
            for (int i = 0; i < rows[s]; ++i) {
                float v = plane[t * plane_rows + begin + i];
                if (relu2) v = v > 0 ? v * v : 0;
                ref[starts[s] + t * a.ld[s] + i] = f32_to_bf16(v);
            }
        }
    }
    g::launch_mmq_epilogue(g::Epilogue::Store, a, static_cast<const float*>(input.data()),
                           plane_rows, nullptr);
    cuda_synchronize();
    const auto name =
        std::string("MMQ segments ") + std::to_string(rows.size()) + " T" + std::to_string(tokens);
    return verify_exact(name.c_str(), from_device<std::uint16_t>(out.data(), ref.size()), ref) +
           input.verify_guards(name) + out.verify_guards(name);
}

} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    int errors = 0;
    for (int t : {1, 5, 8, 16, 17, 31, 32, 33, 64, 65}) {
        errors += scatter({768, 1280}, t, 0, 0, false);
        errors += scatter({2816, 512, 512}, t, 12, 0, false);
        errors += scatter({2816, 768, 768, 2816}, t, 4, 0, false);
        errors += scatter({124, 260, 516, 128}, t, 12, 0, false);
    }
    errors += scatter({3840, 512, 512}, 9, 0, 0, true);
    errors += scatter({2816, 512, 512}, 9, 16, 1, false);
    errors += scatter({97, 143, 128}, 9, 8, 0, false);
    std::cout << (errors ? "FAIL" : "OK") << " MMQ scatter\n";
    return errors ? 1 : 0;
}