#pragma once

#include <cstdint>
#include <vector>

// The board's part of test_ring_exact.cpp: kernels of the engine's that the test calls by
// themselves.
namespace ninferno::test::ring_exact {

// SwiGLU's epilogue of factors computed elsewhere: generic_silu(gate) * up in BF16.
[[nodiscard]] std::vector<std::uint16_t> swiglu(const std::vector<float>& gate,
                                                const std::vector<float>& up);

// What the ring's quantizers write (ring::Activation) for the BF16 x [tokens, ldx] and a codec of
// that kPair, kOrder and kMins: int8 of one plane, 16 bits of two.
struct Planes {
    std::vector<std::uint8_t> codes;
    std::vector<float> scales;
    std::vector<std::uint16_t> sums;
    std::vector<std::uint32_t> parts;
};

[[nodiscard]] Planes quantized(int planes, const std::vector<std::uint16_t>& x, int ldx, int k,
                               int tokens, int columns, int pair, int order, int mins, int parts);

} // namespace ninferno::test::ring_exact
