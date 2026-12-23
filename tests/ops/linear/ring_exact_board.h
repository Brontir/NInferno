#pragma once

#include <cstdint>
#include <vector>

// The board's part of test_ring_exact.cpp: kernels of the engine's that the test calls by
// themselves.
namespace ninferno::test::ring_exact {

// SwiGLU's epilogue of factors computed elsewhere: generic_silu(gate) * up in BF16.
[[nodiscard]] std::vector<std::uint16_t> swiglu(const std::vector<float>& gate,
                                                const std::vector<float>& up);

// What ring::ring_quantize_exact_kernel writes (ring::Activation) for the BF16 x [tokens, ldx] and
// a codec of that kPair, kOrder and kMins.
struct Planes {
    std::vector<std::uint8_t> codes;
    std::vector<float> scales;
    std::vector<std::uint16_t> sums;
    std::vector<std::uint32_t> parts;
};

[[nodiscard]] Planes quantized(const std::vector<std::uint16_t>& x, int ldx, int k, int tokens,
                               int columns, int pair, int order, int mins, int parts);

} // namespace ninferno::test::ring_exact
