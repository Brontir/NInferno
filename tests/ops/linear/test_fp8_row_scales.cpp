// The FP8 kernels read a row's multiplier as a BF16 or as an FP32 word. Each op of a registered
// shape is checked at both, over the widths where its schedules change:
//   - the same multipliers in either word give the same bytes, where both run on the kernels of
//     the shape (fp8_shape_kernels, fp8_narrow_generic);
//   - an FP32 multiplier no BF16 word holds is applied whole. The other tests' bounds are wider
//     than the error of rounding it to BF16, so here every token has one nonzero value: its output
//     is one product, which has to be the BF16 value nearest to the exact one. A prompt's tile of
//     FP16 products (generic_wide.h) may be off by that format's roundings besides, which are
//     finer than a BF16 multiplier's;
//   - the largest sums the codes can make come out exact.
#include "core/device_class.h"
#include "core/weight.h"
#include "core/weight_peak.h"
#include "core/weight_view.h"
#include "ninferno/ops/attn_input_proj.h"
#include "ninferno/ops/gdn_input_proj.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/linear_add.h"
#include "ninferno/ops/linear_swiglu.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_wide.h"
#include "ops/linear/fp8/fp8_policy.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ninferno;
using namespace ninferno::test;
namespace qw = ninferno::test::quantized_weight;

constexpr QType kBf16Scales = QType::FP8_E4M3FN_ROW_BF16;
constexpr QType kF32Scales  = QType::FP8_E4M3FN_ROW_F32;

enum class Op : std::uint8_t { Store, Add, SwiGlu, AttnInput, GdnInput };

struct Case {
    const char* name;
    Op op;
    std::int32_t n, k;
};

constexpr Case kCases[] = {
    {"linear", Op::Store, 14336, 5120},
    {"linear", Op::Store, 16384, 5120},
    {"linear", Op::Store, 34816, 5120},
    {"linear", Op::Store, 5120, 6144},
    {"linear", Op::Store, 5120, 17408},
    {"linear_add", Op::Add, 5120, 6144},
    {"linear_add", Op::Add, 5120, 17408},
    {"linear_swiglu", Op::SwiGlu, 34816, 5120},
    {"attn_input_proj", Op::AttnInput, 14336, 5120},
    {"gdn_input_proj", Op::GdnInput, 16384, 5120},
};

constexpr std::array kTokens{1,   2,   3,   4,   5,   8,   16,  17,   24,  32,  33,
                             48,  64,  65,  96,  128, 129, 192, 193,  256, 257, 288,
                             289, 384, 385, 512, 513, 768, 769, 1024, 1025};
constexpr std::int32_t kWidest = 1025;

// Codes of one value a column, positive so that a gate stays positive: 1, 1.5, 1.25 and 2.
constexpr std::uint8_t kCodes[] = {0x38, 0x3c, 0x3a, 0x40};
constexpr double kValues[]      = {1.0, 1.5, 1.25, 2.0};

std::int32_t hot_column(std::int32_t token, std::int32_t k) { return (token * 37 + 5) % k; }

float hot_value(std::int32_t token) { return 1.0F + static_cast<float>(token % 128) / 128.0F; }

// Rows of a gate are large enough for silu(gate) to be the gate to FP32.
std::vector<float> scales(const Case& c, bool bf16_values) {
    std::vector<float> out(static_cast<std::size_t>(c.n));
    for (std::int32_t row = 0; row < c.n; ++row) {
        const auto h = qw::detail::mix64(static_cast<std::uint64_t>(row) ^ 0x5ca1eULL);
        const std::uint32_t mantissa = static_cast<std::uint32_t>(h) & 0x7fffffU;
        const std::uint32_t exponent = c.op == Op::SwiGlu && row < c.n / 2
                                           ? 133U
                                           : 124U + static_cast<std::uint32_t>(h >> 60) % 4U;
        std::uint32_t bits           = (exponent << 23) | mantissa;
        if (bf16_values) bits &= 0xffff0000U;
        std::memcpy(&out[static_cast<std::size_t>(row)], &bits, 4);
    }
    return out;
}

struct Stored {
    qw::PackedWeight host;
    DeviceBuffer payload;
    Weight weight;
};

Stored store(const Case& c, QType qtype, const std::vector<float>& row_scales) {
    qw::PatternedWeightOptions options;
    Stored out{qw::make_patterned_weight(qtype, c.n, c.k, 1U, options), {}, {}};
    std::uint8_t* codes = out.host.payload.data();
    for (std::int32_t column = 0; column < c.k; ++column) codes[column] = kCodes[column % 4];
    for (std::int32_t row = 1; row < c.n; ++row)
        std::memcpy(codes + static_cast<std::size_t>(row) * c.k, codes,
                    static_cast<std::size_t>(c.k));
    std::uint8_t* plane = codes + out.host.scale_plane_offset;
    for (std::int32_t row = 0; row < c.n; ++row) {
        const float scale = row_scales[static_cast<std::size_t>(row)];
        if (qtype == kF32Scales) {
            std::memcpy(plane + 4 * static_cast<std::size_t>(row), &scale, 4);
        } else {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &scale, 4);
            const auto word = static_cast<std::uint16_t>(bits >> 16);
            std::memcpy(plane + 2 * static_cast<std::size_t>(row), &word, 2);
        }
    }
    out.payload = DeviceBuffer(out.host.payload.size());
    out.payload.copy_from_host(out.host.payload.data(), out.host.payload.size());
    out.weight = out.host.device_weight(out.payload.p);
    return out;
}

// The op's output, the parts of a fused projection one after another in the order of the parent's
// rows.
std::vector<std::uint16_t> run(const Case& c, const Weight& w, const DeviceBuffer& input,
                               std::int32_t tokens, ops::LinearPolicy policy) {
    const std::int32_t rows = c.op == Op::SwiGlu ? c.n / 2 : c.n;
    const Tensor x(input.p, DType::BF16, {c.k, tokens});
    const std::size_t words = static_cast<std::size_t>(rows) * tokens;
    const DeviceBuffer out  = to_device(std::vector<std::uint16_t>(words, 0));
    const auto part         = [&](std::int32_t first, std::int32_t count) {
        return Tensor(static_cast<std::uint16_t*>(out.p) + static_cast<std::size_t>(first) * tokens,
                              DType::BF16, {count, tokens});
    };
    const auto arena = [](std::size_t bytes) {
        return DeviceArena(std::max<std::size_t>(bytes, 256));
    };
    Tensor whole = part(0, rows);
    switch (c.op) {
    case Op::Store: {
        auto ws =
            arena(ops::linear_workspace_capacity_bytes(w.qtype, c.n, c.k, policy, tokens, tokens));
        ops::linear(x, w, whole, policy, ws, nullptr);
        break;
    }
    case Op::Add: {
        auto ws = arena(
            ops::linear_add_workspace_capacity_bytes(w.qtype, c.n, c.k, policy, tokens, tokens));
        ops::linear_add(x, w, whole, policy, ws, nullptr);
        break;
    }
    case Op::SwiGlu: {
        auto ws = arena(
            ops::linear_swiglu_workspace_capacity_bytes(w.qtype, c.n, c.k, policy, tokens, tokens));
        ops::linear_swiglu(x, w, whole, policy, ws, nullptr);
        break;
    }
    case Op::AttnInput: {
        Tensor q = part(0, 6144), k = part(6144, 1024), gate = part(7168, 6144),
               v = part(13312, 1024);
        auto ws  = arena(ops::attn_input_proj_workspace_capacity_bytes(w.qtype, c.n, c.k, policy,
                                                                       tokens, tokens));
        ops::attn_input_proj(x, w, q, gate, k, v, policy, ws, nullptr);
        break;
    }
    case Op::GdnInput: {
        Tensor qkv = part(0, 10240), z = part(10240, 6144);
        auto ws = arena(ops::gdn_input_proj_workspace_capacity_bytes(w.qtype, c.n, c.k, policy,
                                                                     tokens, tokens));
        ops::gdn_input_proj(x, w, qkv, z, policy, ws, nullptr);
        break;
    }
    }
    cuda_synchronize();
    std::vector<std::uint16_t> host(words);
    out.copy_to_host(host.data(), words * 2);
    return host;
}

// (first row, rows) of each part of the output.
std::vector<std::array<std::int32_t, 2>> parts(const Case& c) {
    if (c.op == Op::AttnInput) return {{0, 6144}, {6144, 1024}, {7168, 6144}, {13312, 1024}};
    if (c.op == Op::GdnInput) return {{0, 10240}, {10240, 6144}};
    return {{0, c.op == Op::SwiGlu ? c.n / 2 : c.n}};
}

double half_unit(double value) { return std::ldexp(1.0, std::ilogb(value) - 8); }

float to_bf16_value(float value) { return bf16_to_f32(f32_to_bf16(value)); }

struct Exactness {
    std::int64_t wrong   = 0; // farther from the exact product than half a unit
    std::int64_t telling = 0; // where the product of a rounded multiplier would be
    std::string first;
};

Exactness check_exact(const Case& c, const std::vector<float>& row_scales,
                      const std::vector<std::uint16_t>& got, std::int32_t tokens, bool halves) {
    Exactness out;
    // A few FP32 roundings lie between the sum and the output. In FP16 three more do, of the
    // multiplier, the weight and the product, for a gate and for its up half.
    const double slack =
        std::ldexp(1.0, -19) + (halves ? std::ldexp(c.op == Op::SwiGlu ? 6.0 : 3.0, -11) : 0.0);
    for (const auto [first, count] : parts(c)) {
        for (std::int32_t token = 0; token < tokens; ++token) {
            const double input =
                kValues[hot_column(token, c.k) % 4] * static_cast<double>(hot_value(token));
            const std::uint16_t* column = got.data() + static_cast<std::size_t>(first) * tokens +
                                          static_cast<std::size_t>(token) * count;
            for (std::int32_t row = 0; row < count; ++row) {
                const float scale = row_scales[static_cast<std::size_t>(first + row)];
                double exact      = scale * input;
                double rounded    = to_bf16_value(scale) * input;
                if (c.op == Op::SwiGlu) {
                    const float up = row_scales[static_cast<std::size_t>(c.n / 2 + row)];
                    exact *= up * input;
                    rounded *= to_bf16_value(up) * input;
                }
                const double bound = half_unit(exact) + slack * exact;
                out.telling += std::abs(to_bf16_value(static_cast<float>(rounded)) - exact) > bound;
                const double value = bf16_to_f32(column[row]);
                if (std::abs(value - exact) <= bound) continue;
                if (out.wrong++ == 0) {
                    out.first = "row " + std::to_string(first + row) + " token " +
                                std::to_string(token) + ": " + std::to_string(value) +
                                " for the exact " + std::to_string(exact);
                }
            }
        }
    }
    return out;
}

int check(const Case& c) {
    const std::vector<float> plain = scales(c, true);
    const std::vector<float> full  = scales(c, false);
    const Stored bf16              = store(c, kBf16Scales, plain);
    const Stored same              = store(c, kF32Scales, plain);
    const Stored f32               = store(c, kF32Scales, full);
    std::vector<std::uint16_t> hot(static_cast<std::size_t>(c.k) * kWidest, 0);
    for (std::int32_t token = 0; token < kWidest; ++token)
        hot[static_cast<std::size_t>(token) * c.k + hot_column(token, c.k)] =
            f32_to_bf16(hot_value(token));
    const DeviceBuffer one_value = to_device(hot);
    const DeviceBuffer dense     = to_device(
        qw::patterned_input(c.k, kWidest, 7U, qw::detail::PatternPlane::Activation, 1.0F / 256.0F));

    int failures = 0;
    for (const bool prefill : {false, true}) {
        const ops::ScopedPrefillRoutes routes(prefill);
        for (const ops::LinearPolicy policy :
             {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8}) {
            for (const std::int32_t tokens : kTokens) {
                const std::string label =
                    std::string(c.name) + " [" + std::to_string(c.n) + "," + std::to_string(c.k) +
                    "] " + (policy == ops::LinearPolicy::A16Only ? "a16" : "a8") +
                    (prefill ? " prefill" : "") + " T=" + std::to_string(tokens);
                try {
                    const bool one_kernel =
                        ops::detail::fp8_shape_kernels(kF32Scales) &&
                        !ops::detail::fp8_narrow_generic(kF32Scales, c.k, tokens);
                    if (one_kernel && run(c, bf16.weight, dense, tokens, policy) !=
                                          run(c, same.weight, dense, tokens, policy)) {
                        std::cerr << label
                                  << ": FP32 words of BF16 multipliers change the output\n";
                        ++failures;
                    }
                    namespace generic = ops::detail::generic;
                    const bool gated  = c.op == Op::SwiGlu;
                    const bool halves =
                        prefill && !one_kernel &&
                        generic::wide_capacity_bytes(
                            {kF32Scales, policy, gated ? c.n / 2 : c.n, c.k,
                             gated ? generic::Epilogue::SwiGlu : generic::Epilogue::Store},
                            &f32.weight, tokens, tokens) > 0;
                    const auto exact = check_exact(
                        c, full, run(c, f32.weight, one_value, tokens, policy), tokens, halves);
                    if (exact.wrong != 0) {
                        std::cerr << label << ": " << exact.wrong
                                  << " outputs are not the nearest, " << exact.first << '\n';
                        ++failures;
                    }
                    if (exact.telling == 0) {
                        std::cerr << label << ": no output tells a rounded multiplier apart\n";
                        ++failures;
                    }
                } catch (const std::exception& e) {
                    std::cerr << label << ": " << e.what() << '\n';
                    ++failures;
                }
            }
        }
    }
    // A prompt's tile goes by the SMs of the board (fp8_block_rows): every choice on any board.
    for (const int sms : {24, 60, 66, 128}) {
        DeviceClass board = device_class();
        board.sms         = sms;
        const ScopedDeviceClass other(board);
        for (const std::int32_t tokens : {129, 193, 256, 512, 768, 1025}) {
            const auto exact = check_exact(
                c, full, run(c, f32.weight, one_value, tokens, ops::LinearPolicy::AllowA8), tokens,
                false);
            if (exact.wrong == 0) continue;
            std::cerr << c.name << " [" << c.n << "," << c.k << "] T=" << tokens << " as on " << sms
                      << " SMs: " << exact.wrong << " outputs are not the nearest, " << exact.first
                      << '\n';
            ++failures;
        }
    }
    return failures;
}

// The largest sum of 128 codes (launch_weight_reach) against the host's, NaNs apart.
int check_reach() {
    int failures = 0;
    // The bound an upload finds is the one the matrix's operand carries.
    for (const QType qtype : {kBf16Scales, kF32Scales}) {
        const std::uint64_t shape[] = {64, 256};
        const auto parent =
            described_weight_parent(weight_geometry(qtype, default_weight_layout(qtype), shape));
        const WeightView view{{64, 256}, {WeightRegion{&parent, 0, 64 * 256}}};
        if (weight_has_peak(parent.geometry) != (native_weight(view).peak != nullptr)) {
            std::cerr << "a row-scaled FP8 matrix's operand loses its bound\n";
            ++failures;
        }
    }
    for (const auto [rows, k] : {std::array{3, 5120}, std::array{1030, 6144}, std::array{7, 300}}) {
        std::vector<std::uint8_t> codes(static_cast<std::size_t>(rows) * k);
        for (std::size_t i = 0; i < codes.size(); ++i)
            codes[i] = static_cast<std::uint8_t>(qw::detail::mix64(i + k));
        float want = 0.0F;
        for (std::int32_t row = 0; row < rows; ++row) {
            for (std::int32_t begin = 0; begin < k; begin += kWeightReachValues) {
                float sum = 0.0F;
                bool nan  = false;
                for (std::int32_t c = begin; c < std::min(begin + kWeightReachValues, k); ++c) {
                    auto& code = codes[static_cast<std::size_t>(row) * k + c];
                    if ((code & 0x7f) == 0x7f) code = begin % 256 == 0 ? 0x7e : code;
                    const int e = (code >> 3) & 15, m = code & 7;
                    nan |= (code & 0x7f) == 0x7f;
                    sum += e == 0 ? std::ldexp(static_cast<float>(m), -9)
                                  : std::ldexp(static_cast<float>(8 + m), e - 10);
                }
                if (!nan) want = std::max(want, sum);
            }
        }
        const DeviceBuffer device = to_device(codes);
        DeviceBuffer reach(sizeof(float));
        launch_weight_reach(device.p, rows, k, static_cast<float*>(reach.p), nullptr);
        cuda_synchronize();
        float got = 0.0F;
        reach.copy_to_host(&got, sizeof got);
        if (got == want) continue;
        std::cerr << "the largest sum of 128 codes of [" << rows << "," << k << "]: " << got
                  << " for " << want << '\n';
        ++failures;
    }
    return failures;
}

// The largest sums there are: every code 448 and every activation its token's largest. A tile that
// adds in FP16 on the way (kFp8HalfSteps) is at the edge of that format here, and the output is
// exact: K x code x 2^-9 x 1. Once with no bound given (Weight::peak), and with the matrix's own
// for codes of 448, 104 and 1, whose activations take other codes.
int check_sums_of(const Case& c, std::uint8_t code, float value, bool bound) {
    if (c.op == Op::SwiGlu) return 0; // the same tile; its output is a product of two sums
    Stored full = store(c, kF32Scales, std::vector<float>(static_cast<std::size_t>(c.n), 0x1p-9F));
    std::memset(full.host.payload.data(), code, static_cast<std::size_t>(c.n) * c.k);
    full.payload.copy_from_host(full.host.payload.data(), full.host.payload.size());
    DeviceBuffer reach(sizeof(float));
    if (bound) {
        launch_weight_reach(full.payload.p, c.n, c.k, static_cast<float*>(reach.p), nullptr);
        full.weight.peak = static_cast<const float*>(reach.p);
    }
    const DeviceBuffer ones = to_device(
        std::vector<std::uint16_t>(static_cast<std::size_t>(c.k) * kWidest, f32_to_bf16(1.0F)));
    const std::uint16_t want = f32_to_bf16(static_cast<float>(c.k) * value / 512.0F);
    int failures             = 0;
    for (const std::int32_t tokens : {17, 64, 128, 192, 256, 512, 1024, 1025}) {
        const auto got = run(c, full.weight, ones, tokens, ops::LinearPolicy::AllowA8);
        const auto off = std::count_if(got.begin(), got.end(), [&](auto v) { return v != want; });
        if (off == 0) continue;
        std::cerr << c.name << " [" << c.n << "," << c.k << "] T=" << tokens << ": " << off
                  << " of the largest sums of " << value << " are not exact, the first "
                  << bf16_to_f32(
                         *std::find_if(got.begin(), got.end(), [&](auto v) { return v != want; }))
                  << " for " << bf16_to_f32(want) << '\n';
        ++failures;
    }
    return failures;
}

int check_largest_sums(const Case& c) {
    int failures = check_sums_of(c, 0x7e, 448.0F, false);
    failures += check_sums_of(c, 0x7e, 448.0F, true);
    failures += check_sums_of(c, 0x6d, 104.0F, true);
    return failures + check_sums_of(c, 0x38, 1.0F, true);
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        int failures = check_reach();
        for (const Case& c : kCases) failures += check(c) + check_largest_sums(c);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " FP8 row multipliers\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FP8 row multipliers: " << error.what() << '\n';
        return 1;
    }
}
