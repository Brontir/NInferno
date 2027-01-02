// The generic projection path (ops/generic): every weight format at random and awkward shapes
// (N and K off the multiples of 64/128, small N and K, K the register MMA cannot tile), through
// the public linear / linear_add / linear_swiglu entry points and through every compiled route,
// against an FP64 reference GEMM of the exactly decoded weight. Then the route contract: every
// route the prefill profile may select at T >= 17 gives a token the same bytes whatever the call's
// size, start or route. W4A8 (AllowA8, int8 activations with a scale per 32 values) against the
// same oracle under the A8 criterion, per format, entry point and compiled schedule.
#include "ops/linear/linear_test_common.h"
#include "ops/linear/sm_hold.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/format_facts.h"
#include "core/kernel_occupancy.h"
#include "core/weight.h"
#include "core/weight_peak.h"
#include "core/weight_view.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/linear_add.h"
#include "ninferno/ops/linear_swiglu.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/common/native_nvfp4.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/route_authorities.h"
#include "ops/generic/generic_fp8_block.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_wide.h"
#include "ops/generic/r8_decode_table.h"
#include "ops/generic/route_analyzer.h"
#include "ops/linear/linear_registry.h"
#include "ops/linear_add/q8/q8_linear_add_plan.h"
#include "ops/linear_swiglu/q8/q8_linear_swiglu_plan.h"
#include "ops/op_tester.h"
#include "ops/route_pins.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <compare>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <deque>
#include <memory>
#include <vector>

namespace {

using namespace ninferno;
using namespace ninferno::test;
using namespace ninferno::test::linear;
namespace generic = ninferno::ops::detail::generic;

struct HostWeight {
    quantized_weight::PackedWeight packed; // unused for BF16
    std::vector<std::uint16_t> bf16;       // BF16 only
    QType qtype;
    std::int32_t n, k;
};

struct Format {
    const char* name;
    QType qtype;
    int n_multiple; // layout requirement
    int k_multiple;
};

// check_mmq_code_sums: ggml's matrix kernel against the FP64 oracle of the int8 activation, relative
// L2. RTX 5070 Ti: 0.0024 with the block sums from the codes (Q4_K and Q5_K alike), 0.056 with the
// raw values' sum.
constexpr double kMmqCodeSumAgreement = 0.01;

const Format kFormats[] = {
    {"q4", QType::Q4_G64_FP16, 1, 1},
    {"q5", QType::Q5_G64_FP16, 1, 1},
    {"q6", QType::Q6_G64_FP16, 1, 1},
    {"q8", QType::Q8_G32_FP16, 1, 1},
    {"q3g128", QType::Q3_G128_FP16, 1, 1},
    {"q3g64", QType::Q3_G64_FP16, 1, 1},
    {"fp8", QType::FP8_E4M3FN_ROW_BF16, 1, 1},
    {"nvfp4", QType::NVFP4, 1, 64},
    {"bf16", QType::BF16, 1, 1},
    {"mxfp4", QType::MXFP4, 1, 32},
    {"fp8r32", QType::FP8_E4M3FN_ROW_F32, 1, 1},
    {"fp8b128", QType::FP8_E4M3FN_B128_F32, 1, 1},
    {"u4zp", QType::U4_G128_ZP_FP16, 1, 128},
    {"u4zp32", QType::U4_G32_ZP_FP16, 1, 32},
    {"u4zp64", QType::U4_G64_ZP_FP16, 1, 64},
    {"q4k", QType::GGML_Q4_K, 1, 256},
    {"q5k", QType::GGML_Q5_K, 1, 256},
    {"q6k", QType::GGML_Q6_K, 1, 256},
    {"q3k", QType::GGML_Q3_K, 1, 256},
    {"q2k", QType::GGML_Q2_K, 1, 256},
    {"iq4xs", QType::GGML_IQ4_XS, 1, 256},
    {"iq3xxs", QType::GGML_IQ3_XXS, 1, 256},
    {"iq3s", QType::GGML_IQ3_S, 1, 256},
    {"q40", QType::GGML_Q4_0, 1, 32},
    {"q41", QType::GGML_Q4_1, 1, 32},
    {"q50", QType::GGML_Q5_0, 1, 32},
    {"q51", QType::GGML_Q5_1, 1, 32},
    {"iq4nl", QType::GGML_IQ4_NL, 1, 32},
    {"iq2xxs", QType::GGML_IQ2_XXS, 1, 256},
    {"iq2xs", QType::GGML_IQ2_XS, 1, 256},
    {"iq2s", QType::GGML_IQ2_S, 1, 256},
    {"iq1s", QType::GGML_IQ1_S, 1, 256},
    {"iq1m", QType::GGML_IQ1_M, 1, 256},
    {"tq10", QType::GGML_TQ1_0, 1, 256},
    {"tq20", QType::GGML_TQ2_0, 1, 256},
    {"q10", QType::GGML_Q1_0, 1, 128},
    {"q20", QType::GGML_Q2_0, 1, 64},
};

// The test's entry for `qtype` (sections that need one format look it up, not its position).
const Format& format_of(QType qtype) {
    for (const Format& f : kFormats) {
        if (f.qtype == qtype) return f;
    }
    throw std::logic_error("generic linear test: no format entry for this qtype");
}

// NVFP4 weights run on every build (the register-MMA and scalar routes); the W4A4 and tiled NVFP4
// routes only where the native NVFP4 kernels are built.
constexpr bool kNativeNvfp4 = ops::detail::kNativeNvfp4;
// NINFERNO_TEST_FORMATS=iq3xxs,q6k,...: only those formats' cases (a quick check of the formats a
// change touches); unset, every format.
bool selected(const Format& f) {
    static const std::string list = [] {
        const char* v = std::getenv("NINFERNO_TEST_FORMATS");
        return v == nullptr ? std::string() : "," + std::string(v) + ",";
    }();
    return list.empty() || list.find("," + std::string(f.name) + ",") != std::string::npos;
}

bool on_build(const Format& f) { return selected(f); }

bool ggml_kquant(QType q) { return is_ggml_block(q); }
// ggml's 32-value block formats (Q4_0 .. IQ4_NL).
bool ggml_block32(QType q) { return is_ggml_block(q) && ggml_block_values(q) == 32; }

// One awkward K per format for the route sweeps: not a multiple of 64 where the layout allows.
std::int32_t awkward_k(const Format& f) {
    return f.qtype == QType::NVFP4             ? 1088
           : f.qtype == QType::MXFP4           ? 1056
           : f.qtype == QType::U4_G128_ZP_FP16 ? 1152
           : f.qtype == QType::U4_G64_ZP_FP16  ? 1088
           : f.qtype == QType::U4_G32_ZP_FP16  ? 1088
           : ggml_block32(f.qtype)             ? 1152
           : ggml_kquant(f.qtype)              ? 1280
                                               : 1040;
}

// Spreads a weight's scales as a tensor with a few large values leaves them. A superblock's (256
// values of a row) are all times one power of two: one superblock of the row stays as it was, the
// others go up to twelve binades below it, one in eight of them to zero, and one row in sixteen is
// zeros. Where a quantizer gives a scale the sign of the block's largest value, half are negative.
// The patterned scales are positive and within a few binades, whatever the superblock: a kernel
// that takes another superblock's unit, or never raises a row's unit on the way along K, passes on
// them. Formats without a binary16 scale a block (FP8, NVFP4, MXFP4) stay as they are.
void spread_scales(quantized_weight::PackedWeight& packed, std::uint32_t seed) {
    namespace bits  = quantized_weight::detail;
    const Weight& w = packed.weight;
    if (packed.payload.empty()) return;
    // The blocks in the payload: where the first one's scales are, the bytes from block to block,
    // the scales and the values of each.
    std::uint64_t first = packed.scale_plane_offset, step = 2;
    int scales = 1, values = static_cast<int>(w.group);
    if (w.layout == QuantLayout::GgmlBlocks) {
        first  = 0;
        step   = w.qtype == QType::GGML_Q4_K ? 144 : 176;
        scales = 2; // d and dmin
    } else if (w.layout == QuantLayout::GgmlPlanes) {
        step   = ggml_plane_bytes(w.qtype).scale;
        scales = w.qtype == QType::GGML_IQ4_XS ? 1 : static_cast<int>(step / 2); // d, then scales_h
    } else if (w.layout != QuantLayout::RowSplit && w.layout != QuantLayout::RowGroupZp) {
        return;
    }
    const bool negative = w.qtype == QType::GGML_Q4_0 || w.qtype == QType::GGML_Q5_0 ||
                          w.qtype == QType::GGML_Q3_K || w.qtype == QType::GGML_Q6_K ||
                          w.qtype == QType::GGML_IQ4_NL || w.qtype == QType::GGML_IQ4_XS;
    const std::int32_t blocks      = w.padded_shape[1] / values;
    const std::int32_t superblocks = (w.padded_shape[1] + 255) / 256;
    for (std::int32_t row = 0; row < w.n; ++row) {
        const std::uint64_t of_row = bits::mix64((static_cast<std::uint64_t>(seed) << 32) ^
                                                 static_cast<std::uint64_t>(row) ^ (1ULL << 56));
        const bool zeros           = of_row % 16 == 5;
        const auto largest =
            static_cast<std::int32_t>((of_row >> 8) % static_cast<unsigned>(superblocks));
        for (std::int32_t block = 0; block < blocks; ++block) {
            const std::int32_t superblock = block * values / 256;
            const std::uint64_t h = bits::mix64(of_row ^ static_cast<std::uint64_t>(superblock));
            float times           = superblock == largest ? 1.0F
                                    : h % 8 == 3          ? 0.0F
                                                 : std::ldexp(1.0F, -static_cast<int>((h >> 8) % 13));
            if (zeros) times = 0.0F;
            if (negative &&
                (bits::mix64(of_row ^ (1ULL << 40) ^ static_cast<std::uint64_t>(block)) & 1U) !=
                    0) {
                times = -times;
            }
            const std::uint64_t at =
                first + (static_cast<std::uint64_t>(row) * blocks + block) * step;
            for (int i = 0; i < scales; ++i) {
                const float v = bits::f16_to_f32(bits::load_u16_le(packed.payload, at + 2 * i));
                bits::store_u16_le(packed.payload, at + 2 * i, bits::f32_to_f16(v * times));
            }
        }
    }
}

HostWeight make_weight(QType qtype, std::int32_t n, std::int32_t k, std::uint32_t seed) {
    HostWeight w{{}, {}, qtype, n, k};
    switch (qtype) {
    case QType::Q4_G64_FP16:
        w.packed = make_q4_g64_fp16_weight(n, k, seed);
        break;
    case QType::Q5_G64_FP16:
        w.packed = make_q5_g64_fp16_weight(n, k, seed);
        break;
    case QType::Q6_G64_FP16:
        w.packed = make_q6_g64_fp16_weight(n, k, seed);
        break;
    case QType::Q8_G32_FP16:
        w.packed = make_q8_g32_fp16_weight(n, k, seed);
        break;
    case QType::Q3_G128_FP16:
    case QType::Q3_G64_FP16:
        w.packed = quantized_weight::make_patterned_weight(qtype, n, k, seed);
        break;
    case QType::FP8_E4M3FN_ROW_BF16:
        w.packed = make_fp8_weight(n, k, seed);
        break;
    case QType::NVFP4:
        w.packed = make_nvfp4_weight(n, k, seed);
        break;
    case QType::MXFP4:
    case QType::FP8_E4M3FN_ROW_F32:
    case QType::FP8_E4M3FN_B128_F32:
    case QType::U4_G128_ZP_FP16:
    case QType::U4_G32_ZP_FP16:
    case QType::U4_G64_ZP_FP16:
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
    case QType::GGML_Q6_K:
    case QType::GGML_Q3_K:
    case QType::GGML_Q2_K:
    case QType::GGML_IQ4_XS:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_Q4_0:
    case QType::GGML_Q4_1:
    case QType::GGML_Q5_0:
    case QType::GGML_Q5_1:
    case QType::GGML_IQ4_NL:
    case QType::GGML_IQ2_XXS:
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ2_S:
    case QType::GGML_IQ1_S:
    case QType::GGML_IQ1_M:
    case QType::GGML_TQ1_0:
    case QType::GGML_TQ2_0:
    case QType::GGML_Q1_0:
    case QType::GGML_Q2_0:
        w.packed = quantized_weight::make_patterned_weight(qtype, n, k, seed);
        break;
    case QType::BF16: {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0.0F, 0.05F);
        w.bf16.resize(static_cast<std::size_t>(n) * k);
        for (auto& v : w.bf16) v = f32_to_bf16(normal(rng));
        break;
    }
    default:
        throw std::invalid_argument("unsupported format");
    }
    if (qtype != QType::BF16) spread_scales(w.packed, seed);
    return w;
}

std::vector<float> weight_rows(const HostWeight& w, const std::vector<std::int32_t>& rows) {
    if (w.qtype != QType::BF16) return decoded_rows(w.packed, rows);
    std::vector<float> out(rows.size() * static_cast<std::size_t>(w.k));
    for (std::size_t i = 0; i < rows.size(); ++i)
        for (std::int32_t c = 0; c < w.k; ++c)
            out[i * w.k + c] = bf16_to_f32(w.bf16[static_cast<std::size_t>(rows[i]) * w.k + c]);
    return out;
}

struct DeviceWeight {
    DeviceBuffer buffer;
    Weight weight;
};

DeviceWeight upload_weight(const HostWeight& w) {
    if (w.qtype == QType::BF16) {
        // The matrix, then its largest magnitude (Weight::peak).
        const std::size_t bytes = w.bf16.size() * 2, at = (bytes + 15) / 16 * 16;
        DeviceBuffer b(at + sizeof(float));
        cuda_check(cudaMemcpy(b.p, w.bf16.data(), bytes, cudaMemcpyHostToDevice), "upload");
        auto* const peak = reinterpret_cast<float*>(static_cast<std::byte*>(b.p) + at);
        launch_weight_peak(b.p, w.bf16.size(), peak, nullptr);
        Weight wt{};
        wt.peak          = peak;
        wt.qtype  = QType::BF16;
        wt.layout = QuantLayout::Contiguous;
        wt.qdata  = b.p;
        wt.payload = b.p;
        wt.payload_bytes = bytes;
        wt.n = wt.shape[0] = wt.padded_shape[0] = w.n;
        wt.k = wt.shape[1] = wt.padded_shape[1] = w.k;
        wt.ndim = 2;
        return {std::move(b), wt};
    }
    DeviceBuffer b(w.packed.payload.size());
    b.copy_from_host(w.packed.payload.data(), b.bytes);
    const Weight wt = w.packed.device_weight(b.p);
    return {std::move(b), wt};
}

std::vector<std::int32_t> pick_rows(std::int32_t extent, std::int32_t limit) {
    std::vector<std::int32_t> rows;
    if (extent <= limit) {
        for (std::int32_t i = 0; i < extent; ++i) rows.push_back(i);
        return rows;
    }
    for (std::int32_t i = 0; i < limit; ++i) {
        rows.push_back(static_cast<std::int32_t>((static_cast<std::int64_t>(extent - 1) * i) / (limit - 1)));
    }
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

std::vector<std::uint16_t> download_bf16(const void* p, std::size_t count) {
    std::vector<std::uint16_t> out(count);
    cuda_check(cudaMemcpy(out.data(), p, count * 2, cudaMemcpyDeviceToHost), "download");
    return out;
}

// ggml's q8_1 activation error enters the projections (gate and up, or relu's v), and the epilogue
// carries it to f with the sensitivity |g df/dg| + |u df/du|, not with |f|: where GELU flattens, a
// gate near -5 gives f near 1e-5 while the gate keeps its projection's error, and that error
// relative to f is unbounded. The criterion is the route's A8 allowance with that sensitivity as
// the reference scale (for relu^2 it is 2|f|; for a product near its regular range, 2..3 |f|).
int verify_propagated(std::string_view label, const std::vector<double>& got,
                      const std::vector<double>& ref, const std::vector<double>& scale,
                      const ReductionCriterion& criterion) {
    double squared_error = 0.0, squared_scale = 0.0, largest_error = 0.0, largest_scale = 0.0;
    std::size_t at = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::cerr << label << ": non-finite value at index " << i << '\n';
            return 1;
        }
        const double error = std::fabs(got[i] - ref[i]);
        squared_error += error * error;
        squared_scale += scale[i] * scale[i];
        largest_scale = std::max(largest_scale, scale[i]);
        if (error > largest_error) {
            largest_error = error;
            at            = i;
        }
    }
    const double relative_l2 = std::sqrt(squared_error) / std::max(std::sqrt(squared_scale), 1e-30);
    const double gross_limit =
        criterion.gross_absolute + criterion.gross_relative_to_max_reference * largest_scale;
    if (error_stats_enabled()) {
        std::cout << "PROPAGATED_STATS rel_l2_ratio=" << relative_l2 / criterion.relative_l2
                  << " gross_ratio=" << largest_error / gross_limit << " case=" << label << '\n';
    }
    if (relative_l2 <= criterion.relative_l2 && largest_error <= gross_limit) return 0;
    std::cerr << label << ": propagated criterion failed at index " << at << " actual=" << got[at]
              << " reference=" << ref[at] << " relative_l2=" << relative_l2 << " of "
              << criterion.relative_l2 << " max_error=" << largest_error << " of " << gross_limit
              << '\n';
    return 1;
}

// Which of a weight's sums of products with an activation: check_case compares its calls with them.
struct DotsKey {
    bool gated, ordered; // the op's rows and the weight's column order
    std::int32_t t;
    ActivationCompute compute; // what the activation was made for
    int group;                 // its int8 quantization: values a scale (0: none) and `fused`
    bool fused;
    auto operator<=>(const DotsKey&) const = default;
};

// The last few weights check_case built, by (format, rows, K, seed): one shape's calls at every
// T and op share its weight instead of quantizing, uploading and freeing it per call (host
// quantization and cudaMalloc/cudaFree were most of the test's 126 s). A call copies the
// Weight view, so an ordered call's layout and k_order stay its own.
struct CachedWeight {
    QType qtype;
    std::int32_t rows, k;
    std::uint32_t seed;
    bool centred;
    std::shared_ptr<const HostWeight> host;
    std::shared_ptr<const DeviceWeight> device;
    // What its calls are compared with: the rows picked of it, decoded, by the list of them, and
    // their FP64 sums of products with an activation.
    mutable std::map<std::vector<std::int32_t>, std::vector<float>> decoded;
    mutable std::map<DotsKey, std::vector<double>> dots;
};

// `centred`: a K-quant's mins and codes as a quantizer leaves them for weights about zero
// (quantized_weight::centre_k_quant).
const CachedWeight& cached_weight(QType qtype, std::int32_t rows, std::int32_t k,
                                  std::uint32_t seed, bool centred = false) {
    // Never destroyed: its device buffers must not be freed after the CUDA runtime shut down.
    static auto& cache = *new std::deque<CachedWeight>;
    for (const auto& c : cache) {
        if (c.qtype == qtype && c.rows == rows && c.k == k && c.seed == seed &&
            c.centred == centred) {
            return c;
        }
    }
    HostWeight made = make_weight(qtype, rows, k, seed);
    if (centred) quantized_weight::centre_k_quant(made.packed);
    auto host   = std::make_shared<const HostWeight>(std::move(made));
    auto device = std::make_shared<const DeviceWeight>(upload_weight(*host));
    if (cache.size() == 4) cache.pop_front();
    cache.push_back({qtype, rows, k, seed, centred, std::move(host), std::move(device), {}, {}});
    return cache.back();
}

// check_case's last few activations, likewise: the ops and the routes of a shape share them.
struct CachedActivation {
    std::int32_t k, t;
    std::uint32_t seed;
    ActivationCompute compute;
    std::vector<float> values; // [K, T], and the same in BF16 on the device
    std::vector<double> sizes; // token_sizes
    DeviceBuffer bits;
};

const CachedActivation& cached_activation(std::int32_t k, std::int32_t t, std::uint32_t seed,
                                          ActivationCompute compute) {
    static auto& cache = *new std::deque<CachedActivation>;
    for (const auto& c : cache) {
        if (c.k == k && c.t == t && c.seed == seed && c.compute == compute) return c;
    }
    const auto bits = make_linear_activation(k, t, seed, compute);
    std::vector<float> values(bits.size());
    std::transform(bits.begin(), bits.end(), values.begin(),
                   [](std::uint16_t v) { return bf16_to_f32(v); });
    std::vector<double> sizes = token_sizes(values, k);
    DeviceBuffer device(bits.size() * 2);
    device.copy_from_host(bits.data(), device.bytes);
    if (cache.size() == 8) cache.pop_front();
    cache.push_back({k, t, seed, compute, std::move(values), std::move(sizes), std::move(device)});
    return cache.back();
}

enum class Op { Linear, Add, SwiGlu, GeGlu, Relu2 };

const char* op_name(Op op) {
    return op == Op::Linear   ? "linear"
           : op == Op::Add    ? "add"
           : op == Op::SwiGlu ? "swiglu"
           : op == Op::GeGlu  ? "geglu"
                              : "relu2";
}

// SwiGLU and GeGLU: a gate/up weight of twice the output rows, the SwiGlu epilogue.
bool gated(Op op) { return op == Op::SwiGlu || op == Op::GeGlu; }

// Whether a route's MMAs add into FP16, which rounds a sum thirty-two times a superblock (sixteen
// on RTX 50). The other families' accumulators are FP32 or integers.
bool sums_in_fp16(generic::Route route) { return route.family == generic::Family::WideMma; }

// Whether the wide tile's call of a matrix of `rows` rows reads its activation as two FP4 rows
// (ops/fp4_pairs): about what int8 keeps of it.
bool as_fp4_pairs(generic::Route route, QType qtype, std::int32_t rows) {
    return route.family == generic::Family::WideMma && qtype == QType::NVFP4 &&
           generic::fp4_pairs_take(generic::WeightCodec::Nvfp4, generic::Epilogue::Store, rows);
}

// Runs one call (public entry point, or an explicit route when `route` is set) and compares the
// selected output rows of every token with the FP64 oracle. `ordered`: the weight's K values are
// stored in a random column order (RowGroupZpOrdered, act-order), so the op must gather its input
// x[order[j]] for stored column j.
int check_case(const Format& f, Op op, std::int32_t out_rows, std::int32_t k, std::int32_t t,
               ops::LinearPolicy policy, std::uint32_t seed, const generic::Route* route,
               ActivationCompute compute, bool ordered = false, bool centred = false) {
    const std::int32_t weight_rows_n = gated(op) ? 2 * out_rows : out_rows;
    const CachedWeight& cached       = cached_weight(f.qtype, weight_rows_n, k, seed, centred);
    Weight weight                    = cached.device->weight;
    std::vector<std::int32_t> order;
    DeviceBuffer order_buffer(ordered ? static_cast<std::size_t>(k) * 4 : 4);
    if (ordered) {
        order.resize(static_cast<std::size_t>(k));
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), std::mt19937(seed + 13U));
        order_buffer.copy_from_host(order.data(), order_buffer.bytes);
        weight.layout  = QuantLayout::RowGroupZpOrdered;
        weight.k_order = order_buffer.p;
    }
    // Without tensor mma.sync (Volta) the activation route of an AllowA8 call follows the device:
    // from 17 tokens a tiled format takes the tiled tensor-core route, an HMMA format the HMMA
    // kernel through 32 tokens, both with f16 activations (volta_generic_owns). A pinned route
    // keeps the compute its caller states.
    if (route == nullptr && policy == ops::LinearPolicy::AllowA8 &&
        compute == ActivationCompute::A8 && generic::volta_generic_owns(weight, policy, t)) {
        compute = ActivationCompute::A16;
    }
    const CachedActivation& activation = cached_activation(k, t, seed + 7U, compute);
    std::vector<std::uint16_t> residual(static_cast<std::size_t>(out_rows) * t);
    {
        std::mt19937 rng(seed + 11U);
        std::uniform_real_distribution<float> u(-0.5F, 0.5F);
        for (std::int32_t token = 0; token < t; ++token) {
            const float scale = linear_token_scale(token, seed + 7U, compute);
            for (std::int32_t row = 0; row < out_rows; ++row) {
                residual[static_cast<std::size_t>(token) * out_rows + row] =
                    f32_to_bf16(u(rng) * scale);
            }
        }
    }
    DeviceBuffer out(residual.size() * 2);
    if (op == Op::Add) {
        out.copy_from_host(residual.data(), out.bytes);
    } else {
        cuda_check(cudaMemset(out.p, 0xff, out.bytes), "poison");
    }
    Tensor tx(activation.bits.p, DType::BF16, {k, t});
    Tensor tout(out.p, DType::BF16, {out_rows, t});

    std::size_t capacity = 0;
    if (op == Op::Linear || op == Op::Relu2)
        capacity = ops::linear_workspace_capacity_bytes(f.qtype, out_rows, k, policy, t, t);
    else if (op == Op::Add)
        capacity = ops::linear_add_workspace_capacity_bytes(f.qtype, out_rows, k, policy, t, t);
    else if (op == Op::SwiGlu)
        capacity = ops::linear_swiglu_workspace_capacity_bytes(f.qtype, 2 * out_rows, k, policy, t, t);
    else
        capacity =
            ops::linear_geglu_workspace_capacity_bytes(f.qtype, 2 * out_rows, k, policy, t, t);
    if (route != nullptr) capacity = std::max(capacity, generic::route_workspace_bytes(*route, k, t));
    if (route != nullptr && route->family == generic::Family::GgmlMmq) {
        capacity = std::max(capacity, generic::ggml_mmq_workspace_bytes(k, weight_rows_n, t));
    }
    if (route != nullptr && route->family == generic::Family::RingMma) {
        const auto epilogue = gated(op) ? generic::Epilogue::SwiGlu : generic::Epilogue::Store;
        capacity            = std::max(capacity, generic::ring_workspace_bytes(route->schedule,
                                                                               generic::codec_of(weight), k,
                                                                               out_rows, epilogue, t));
    }
    if (route != nullptr && route->family == generic::Family::WideMma) {
        capacity = std::max(
            capacity,
            generic::wide_workspace_bytes(
                k, out_rows, gated(op) ? generic::Epilogue::SwiGlu : generic::Epilogue::Store, t));
    }
    DeviceArena workspace(std::max<std::size_t>(capacity, 256));

    const std::string label = std::string(f.name) + " " + op_name(op) + " [" +
                              std::to_string(weight_rows_n) + "," + std::to_string(k) +
                              "] T=" + std::to_string(t) +
                              (route ? " route=" + generic::route_name(*route) : std::string()) +
                              (policy == ops::LinearPolicy::AllowA4   ? " A4"
                               : policy == ops::LinearPolicy::AllowA8 ? " A8"
                                                                      : "") +
                              (ordered ? " ordered" : "") + (centred ? " centred" : "");
    try {
        if (route != nullptr) {
            generic::Call call;
            call.x               = &tx;
            call.weight          = &weight;
            call.rows            = out_rows;
            call.up_offset       = gated(op) ? out_rows : 0;
            call.gelu_gate       = op == Op::GeGlu;
            call.relu2           = op == Op::Relu2;
            call.epilogue        = (op == Op::Linear || op == Op::Relu2) ? generic::Epilogue::Store
                                   : op == Op::Add ? generic::Epilogue::AddResidual
                                                   : generic::Epilogue::SwiGlu;
            call.out[0]          = &tout;
            call.segment_rows[0] = out_rows;
            const std::uint64_t fallbacks = generic::ggml_mmq_fallback_count();
            const std::uint64_t demotions = generic::route_demotion_count();
            generic::run_route(*route, call, &workspace, nullptr);
            if (route->family == generic::Family::GgmlMmq &&
                generic::ggml_mmq_fallback_count() != fallbacks) {
                std::cerr << label << ": ggml_mmq ran A16 in a workspace sized for it\n";
                return 1;
            }
            // The route asked for ran (or one of the same bytes): a call sized and aligned for it
            // is never demoted.
            if (generic::route_demotion_count() != demotions) {
                std::cerr << label << ": " << generic::route_name(*route)
                          << " ran another route in a call sized for it\n";
                return 1;
            }
        } else if (op == Op::Linear) {
            ops::linear(tx, weight, tout, policy, workspace, nullptr);
        } else if (op == Op::Relu2) {
            generic::linear_relu2(tx, weight, tout, policy, &workspace, nullptr);
        } else if (op == Op::Add) {
            ops::linear_add(tx, weight, tout, policy, workspace, nullptr);
        } else if (op == Op::SwiGlu) {
            ops::linear_swiglu(tx, weight, tout, policy, workspace, nullptr);
        } else {
            ops::linear_geglu(tx, weight, tout, policy, workspace, nullptr);
        }
        cuda_check(cudaDeviceSynchronize(), "run");
    } catch (const std::exception& e) {
        std::cerr << label << ": unexpected exception: " << e.what() << '\n';
        return 1;
    }
    if (workspace.peak_used() > capacity) {
        std::cerr << label << ": workspace capacity " << capacity << " below use "
                  << workspace.peak_used() << '\n';
        return 1;
    }

    const auto rows = pick_rows(out_rows, 40);
    std::vector<std::int32_t> source_rows = rows;
    if (gated(op))
        for (auto r : rows) source_rows.push_back(r + out_rows);
    // The rows' sums of products [T, rows] with the activation, or with its int8 quantization per
    // `group` values: computed once for the calls that share the weight and the activation.
    const auto dots_of = [&](int group, bool fused = false) -> const std::vector<double>& {
        std::vector<double>& dots =
            cached.dots[{gated(op), ordered, t, activation.compute, group, fused}];
        if (!dots.empty()) return dots;
        std::vector<float> xa = activation.values;
        if (ordered) {
            // Stored column j multiplies input column order[j].
            for (std::int32_t token = 0; token < t; ++token)
                for (std::int32_t j = 0; j < k; ++j)
                    xa[static_cast<std::size_t>(token) * k + j] =
                        activation.values[static_cast<std::size_t>(token) * k +
                                          order[static_cast<std::size_t>(j)]];
        }
        if (group != 0) quantize_a8(xa, k, group, fused);
        std::vector<float>& w = cached.decoded[source_rows];
        if (w.empty()) w = weight_rows(*cached.host, source_rows);
        dots.resize(source_rows.size() * static_cast<std::size_t>(t));
        cpu_linear_gemm_fp64(w.data(), xa.data(), dots.data(),
                             static_cast<std::int32_t>(source_rows.size()), k, t);
        return dots;
    };
    // The W4A8 route computes sum(w * x_q) up to FP32 accumulation, x_q its int8 quantization per
    // 32 values: the oracle takes x_q, emulated bit for bit, and the route answers under the A16
    // criterion (the quantization error itself is not the kernel's to bound).
    // ggml's matrix kernel quantizes to its own q8_1 (a K-quant's min term from the sum of the
    // unquantized values, Q2_K a scale per 64): the oracle keeps x and the route answers under the
    // A8 allowance.
    // So does ggml's vector kernel, which the dispatch itself takes at verify widths (route null).
    const generic::Problem problem{f.qtype, policy, out_rows, k,
                                   op == Op::Add ? generic::Epilogue::AddResidual
                                   : gated(op)   ? generic::Epilogue::SwiGlu
                                                 : generic::Epilogue::Store};
    // The dispatch's profile: inside a ScopedPrefillRoutes (the owned NVFP4 shapes' prefill
    // cases) the call takes the prefill route, which a speed-profile query does not give at
    // 17..32 columns since the W4A8 verify rule (#1253: W4A8 under the prefill profile, the
    // register MMA under the speed one where the BF16 MMA is native).
    const generic::Route taken =
        route != nullptr ? *route
                         : generic::select_route(problem, weight, t, ops::prefill_routes_active());
    const bool mmq_route =
        taken.family == generic::Family::GgmlMmq || taken.family == generic::Family::GgmlVec;
    // The dispatch's route decides what it computes in: where it takes an int8 route the section
    // expected A16 of, x is quantized all the same. That is ggml's kernels (the R8 and W4A8 rules
    // they model) and any int8 route of the engine's predicting authorities: the analyzer, which
    // answers any A16 shape at T 1-8 off the held boards and T 9-16 on kVerifyChips
    // (route_analyzer.h device_routes, #1227), the release's ranking, which answers every
    // format and width its races hold (relative_selector.h), and the ring tile's rule, which takes
    // a verify whole (ring_verify_schedule). Elsewhere an A16 section
    // that lands on an int8 route stays a failure: the tables and rules it models changed.
    // Where the dispatch weighs an A16 tile faster than the int8 ones the section expected
    // (AllowA8 permits int8, it does not require it), x stays BF16.
    const bool a8_route =
        mmq_route || taken.family == generic::Family::W4a8Mma ||
        taken.family == generic::Family::R8Mma || taken.family == generic::Family::I8Mma ||
        (taken.family == generic::Family::RingMma && taken.schedule != generic::kRingExact);
    const bool predicted =
        route == nullptr &&
        (taken.family == generic::Family::RingMma ||
         !ops::route_analyzer::device_routes(problem, t).empty() ||
         generic::select_answer(problem, weight, t, ops::prefill_routes_active()).evidence.source ==
             "relative");
    if (route == nullptr && compute == ActivationCompute::A16 &&
        (mmq_route || (a8_route && predicted)) && policy != ops::LinearPolicy::A16Only) {
        compute = ActivationCompute::A8;
    }
    if (route == nullptr && compute == ActivationCompute::A8 && !a8_route) {
        compute = ActivationCompute::A16;
    }
    // A product of projections (gate and up, relu^2) on ggml's q8_1 kernels compounds the
    // activation error past the A8 allowance of x at long K (q4k K 12288 T 2: 1.6 % of x, 0.28 % of
    // x's int8), while formats with a min term (q4_1, q5_1, K-quants) take that term from the sum
    // of the unquantized x, which the int8 oracle misses: those ops pass against either oracle.
    const bool product_on_q8 =
        compute == ActivationCompute::A8 && mmq_route && (gated(op) || op == Op::Relu2);
    const std::vector<double>& dots =
        compute == ActivationCompute::A8 && !mmq_route
            ? dots_of(taken.family == generic::Family::I8Mma ? 64 : 32,
                      taken.family == generic::Family::RingMma)
            : dots_of(0);
    const auto got_bits = download_bf16(out.p, residual.size());
    std::vector<double> got, ref, ref_q, scale;
    const auto epilogue = [&](const std::vector<double>& d, std::int32_t token, std::size_t i) {
        const std::size_t n_sel = source_rows.size();
        double value            = d[static_cast<std::size_t>(token) * n_sel + i];
        if (op == Op::Relu2) value = value > 0.0 ? value * value : 0.0;
        if (gated(op)) {
            const double up = d[static_cast<std::size_t>(token) * n_sel + rows.size() + i];
            value           = op == Op::GeGlu
                                  ? 0.5 * value *
                              (1.0 + std::tanh(0.79788456080286535588 *
                                                         (value + 0.044715 * value * value * value))) *
                              up
                                  : value / (1.0 + std::exp(-value)) * up;
        }
        return value;
    };
    if (product_on_q8) {
        const std::vector<double>& dots_q = dots_of(32);
        for (std::int32_t token = 0; token < t; ++token) {
            for (std::size_t i = 0; i < rows.size(); ++i)
                ref_q.push_back(epilogue(dots_q, token, i));
        }
    }
    for (std::int32_t token = 0; token < t; ++token) {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const std::size_t n_sel = source_rows.size();
            double value            = dots[static_cast<std::size_t>(token) * n_sel + i];
            if (gated(op)) {
                const double g  = value;
                const double up = dots[static_cast<std::size_t>(token) * n_sel + rows.size() + i];
                double act = 0.0, slope = 0.0;
                if (op == Op::GeGlu) {
                    constexpr double c = 0.79788456080286535588;
                    const double th    = std::tanh(c * (g + 0.044715 * g * g * g));
                    act                = 0.5 * g * (1.0 + th);
                    slope =
                        0.5 * (1.0 + th) + 0.5 * g * (1.0 - th * th) * c * (1.0 + 0.134145 * g * g);
                } else {
                    const double sigma = 1.0 / (1.0 + std::exp(-g));
                    act                = g * sigma;
                    slope              = sigma + g * sigma * (1.0 - sigma);
                }
                scale.push_back(std::fabs(act * up) + std::fabs(g * slope * up));
            } else if (op == Op::Relu2) {
                scale.push_back(value > 0.0 ? 2.0 * value * value : 0.0);
            }
            if (op == Op::Relu2) value = value > 0.0 ? value * value : 0.0;
            if (op == Op::Add) value += bf16_to_f32(residual[static_cast<std::size_t>(token) * out_rows + rows[i]]);
            if (gated(op)) {
                const double up = dots[static_cast<std::size_t>(token) * n_sel + rows.size() + i];
                value           = op == Op::GeGlu
                                      ? 0.5 * value *
                                  (1.0 + std::tanh(0.79788456080286535588 *
                                                             (value + 0.044715 * value * value * value))) *
                                  up
                                      : value / (1.0 + std::exp(-value)) * up;
            }
            ref.push_back(value);
            got.push_back(bf16_to_f32(got_bits[static_cast<std::size_t>(token) * out_rows + rows[i]]));
        }
    }
    // Poison check: every output element written.
    for (const auto bits : got_bits) {
        if (bits == 0xffffU) {
            std::cerr << label << ": output retains poison\n";
            return 1;
        }
    }
    ReductionCriterion criterion =
        linear_criterion(as_fp4_pairs(taken, f.qtype, weight_rows_n)      ? ActivationCompute::A8
                         : compute == ActivationCompute::A8 && !mmq_route ? ActivationCompute::A16
                                                                          : compute);
    // A projection with an error of its own beside its output's rounding: an activation quantized
    // to four bits or to ggml's q8_1, or sums in FP16.
    const bool own_error = compute == ActivationCompute::A4 ||
                           (compute == ActivationCompute::A8 && mmq_route) || sums_in_fp16(taken);
    if (gated(op) && own_error) {
        // Two such projections feed the product, so the gross tail is twice Linear's; the
        // relative-L2 allowance is Linear's, as in the LinearSwiGLU suite.
        criterion.gross_relative_to_max_reference *= 2.0;
    }
    if (op == Op::Relu2 && own_error) {
        // relu(v)^2 doubles the relative error of v (d(v^2) = 2 v dv): the projection's own is
        // Linear's, squared through the epilogue.
        criterion.relative_l2 *= 2.0;
        criterion.gross_relative_to_max_reference *= 2.0;
    }
    if (mmq_route && op == Op::Linear) {
        // Diagnostic: relative L2 to the oracle of the unquantized x and to that of W4A8's q8.
        const std::vector<double>& dq = dots_of(32);
        double ex = 0.0, eq = 0.0, rr = 0.0;
        for (std::int32_t token = 0; token < t; ++token) {
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const std::size_t at = static_cast<std::size_t>(token) * rows.size() + i;
                const std::size_t d  = static_cast<std::size_t>(token) * source_rows.size() + i;
                ex += (got[at] - dots[d]) * (got[at] - dots[d]);
                eq += (got[at] - dq[d]) * (got[at] - dq[d]);
                rr += dots[d] * dots[d];
            }
        }
        std::cout << label << " mmq rel_l2 to x " << std::sqrt(ex / rr) << ", to W4A8's q8 "
                  << std::sqrt(eq / rr) << "\n";
    }
    // Each token in units of its activation: the criterion weighs a small one as a large one.
    for (auto* outputs : {&got, &ref, &ref_q, &scale}) {
        divide_by_token(*outputs, activation.sizes, gated(op) || op == Op::Relu2);
    }
    if (product_on_q8) {
        const ReductionCriterion a8 = linear_criterion(ActivationCompute::A8);
        const ReductionStats q      = compute_reduction_stats(got.data(), ref_q.data(),
                                                              static_cast<std::int64_t>(got.size()));
        if (reduction_passes(q, static_cast<std::int64_t>(got.size()), a8)) {
            return verify_reduction(label + " (int8 x)", got, ref_q, a8);
        }
    }
    // The dispatch's own case names the route it judged.
    const std::string judged =
        route != nullptr ? label : label + " (" + generic::route_name(taken) + ")";
    if (mmq_route && (gated(op) || op == Op::Relu2)) {
        return verify_propagated(judged, got, ref, scale, criterion);
    }
    return verify_reduction(judged, got, ref, criterion);
}

bool tiled_format(QType qtype) {
    Weight probe;
    probe.qtype = qtype;
    return generic::tiled_supports(generic::codec_of(probe));
}

// Whether the register-MMA schedule is compiled for the format at K (not a 2 x 8 tile of a
// decoder that reads 32-value blocks: u4 G32/G64 take one at K % 128 == 0).
bool rmma_compiled(QType qtype, int schedule, std::int32_t k = 0) {
    Weight probe;
    probe.qtype  = qtype;
    const auto s = generic::rmma_schedule_info(schedule);
    return generic::rmma_schedule_launchable(schedule) &&
           generic::rmma_tile_compiled(generic::codec_of(probe), s.m_tiles, s.n_tiles, k);
}

// Every T >= 17 column must be byte-identical across routes admitted to the prefill profile and
// across call sizes and starts. Op::Add adds into a residual that every call starts from (the
// window's columns of one residual).
// `windows` (offset, tokens) replace the default ones and `wide` the reference call's width: the
// prefill profile's min-term register MMA sums one way at every width (all its tiles from the
// group-sums plane where the device's facts admit it, #619, else all with the MMA with ones), so
// its calls below 17 tokens join the wide call's bytes, and outside the profiles each width band
// keeps its own order (the MMA with ones, or the adds in a tile of four or more token tiles).
using Windows = std::vector<std::pair<std::int32_t, std::int32_t>>;

int check_invariance(const Format& f, Op op, std::int32_t out_rows, std::int32_t k,
                     ops::LinearPolicy policy, std::uint32_t seed,
                     const std::vector<generic::Route>* only = nullptr, bool in_prefill = true,
                     const Windows* windows_in = nullptr, std::int32_t wide_in = 300) {
    // The prefill profile's promise, so its summation order (no FP32 min-term sums in the wide
    // register-MMA tiles: rmma_add_sums; the group-sums plane at every width: rmma_group_sums);
    // `in_prefill` false checks one route's own invariance outside it, where those tiles add
    // below 17 tokens and read the plane from there.
    const ops::ScopedPrefillRoutes prefill(in_prefill);
    const std::int32_t wide   = wide_in;
    const std::int32_t rows_n = gated(op) ? 2 * out_rows : out_rows;
    const HostWeight host    = make_weight(f.qtype, rows_n, k, seed);
    DeviceWeight device      = upload_weight(host);
    const auto activation    = make_linear_activation(k, wide, seed + 3U, ActivationCompute::A4);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    const auto residual = make_linear_activation(out_rows, wide, seed + 5U, ActivationCompute::A16);
    DeviceArena workspace(std::max<std::size_t>(
        {generic::route_workspace_bytes(generic::Route{generic::Family::W4a4Mma, 0}, k, wide),
         generic::route_workspace_bytes(generic::Route{generic::Family::W4a8Mma, 0}, k, wide),
         generic::route_workspace_bytes(generic::Route{generic::Family::I8Mma, 0}, k, wide),
         generic::route_workspace_bytes({generic::Family::Fp8BlockMma, generic::kFp8PairSchedules},
                                        k, wide),
         generic::rmma_group_sums_bytes(generic::codec_of(device.weight), k, wide),
         std::size_t{256}}));
    const std::uint64_t demotions = generic::route_demotion_count();
    const bool a4 = f.qtype == QType::NVFP4 && policy == ops::LinearPolicy::AllowA4;
    const bool a8 = generic::w4a8_supports(f.qtype) && policy == ops::LinearPolicy::AllowA8;

    std::vector<generic::Route> routes;
    if (only != nullptr) {
        routes = *only;
    } else if (a4) {
        for (int i = 0; i < generic::w4a4_schedule_count(); ++i)
            routes.push_back({generic::Family::W4a4Mma, static_cast<std::uint8_t>(i)});
    } else if (a8) {
        // The schedules the weight is admitted to (the producer-warp tile: five formats).
        for (int i = 0; i < generic::w4a8_schedule_count(); ++i) {
            const generic::Route r{generic::Family::W4a8Mma, static_cast<std::uint8_t>(i)};
            if (generic::route_admits(r, device.weight, policy)) routes.push_back(r);
        }
    } else if (tiled_format(f.qtype) && (k % 64) == 0) {
        // A format with a tiled codec takes only tiled routes under the prefill profile (whole
        // 64-value K tiles; q4/q5/q6_g64 at an awkward K stay on the register MMA).
        for (int i = 0; i < generic::tiled_schedule_count(); ++i) {
            if (!generic::tiled_fits(i, generic::codec_of(device.weight))) continue;
            routes.push_back({generic::Family::TiledMma, static_cast<std::uint8_t>(i)});
        }
    } else {
        for (int i = 0; i < generic::rmma_schedule_count(); ++i) {
            const generic::Route r{generic::Family::RegisterMma, static_cast<std::uint8_t>(i)};
            if (generic::route_is_token_invariant(r) && rmma_compiled(f.qtype, i, k)) {
                routes.push_back(r);
            }
        }
        // The staged register MMA sums in the WarpsK == 1 order: the same bytes as those routes.
        for (int i = 0; i < generic::staged_schedule_count(); ++i) {
            const generic::Route r{generic::Family::StagedMma, static_cast<std::uint8_t>(i)};
            if (generic::route_admits(r, device.weight, policy)) routes.push_back(r);
        }
        if (f.qtype == QType::NVFP4) {
            for (int i = 0; kNativeNvfp4 && i < generic::nvfp4_tiled_schedule_count(); ++i) {
                const generic::Route r{generic::Family::Nvfp4TiledMma, static_cast<std::uint8_t>(i)};
                if (generic::route_is_token_invariant(r)) routes.push_back(r);
            }
        }
    }
    // Volta's short prefill calls leave these routes outside the invariant profile
    // (volta_hmma_max_tokens).
    const ops::ScopedInvariantRoutes invariant(ops::invariant_routes_active() ||
                                               (in_prefill && !device_class().features.mma_tensor));
    const auto run = [&](generic::Route route, std::int32_t offset, std::int32_t t,
                         std::vector<std::uint16_t>& bits) {
        DeviceBuffer out(static_cast<std::size_t>(out_rows) * t * 2);
        if (op == Op::Add) {
            out.copy_from_host(residual.data() + static_cast<std::size_t>(offset) * out_rows,
                               out.bytes);
        } else {
            cuda_check(cudaMemset(out.p, 0, out.bytes), "zero");
        }
        Tensor tx(static_cast<std::uint16_t*>(x.p) + static_cast<std::size_t>(offset) * k,
                  DType::BF16, {k, t});
        Tensor tout(out.p, DType::BF16, {out_rows, t});
        generic::Call call;
        call.x               = &tx;
        call.weight          = &device.weight;
        call.rows            = out_rows;
        call.up_offset       = gated(op) ? out_rows : 0;
        call.gelu_gate       = op == Op::GeGlu;
        call.relu2           = op == Op::Relu2;
        call.epilogue        = gated(op)       ? generic::Epilogue::SwiGlu
                               : op == Op::Add ? generic::Epilogue::AddResidual
                                               : generic::Epilogue::Store;
        call.out[0]          = &tout;
        call.segment_rows[0] = out_rows;
        generic::run_route(route, call, &workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "run");
        bits = download_bf16(out.p, static_cast<std::size_t>(out_rows) * t);
    };
    std::vector<std::uint16_t> reference;
    run(routes.front(), 0, wide, reference);
    int failures = 0;
    const Windows windows = windows_in != nullptr
                                ? *windows_in
                                : Windows{{0, 17},  {0, 31}, {0, 33},    {0, 64},   {0, 65},
                                          {0, 129}, {5, 17}, {100, 200}, {283, 17}, {1, 299}};
    for (const auto route : routes) {
        for (const auto [offset, t] : windows) {
            std::vector<std::uint16_t> bits;
            run(route, offset, t, bits);
            for (std::int32_t token = 0; token < t; ++token) {
                if (std::memcmp(bits.data() + static_cast<std::size_t>(token) * out_rows,
                                reference.data() + static_cast<std::size_t>(offset + token) * out_rows,
                                static_cast<std::size_t>(out_rows) * 2) != 0) {
                    std::cerr << f.name << " " << op_name(op) << " invariance: route "
                              << generic::route_name(route) << " window " << offset << "+" << t
                              << " token " << token << " differs from the wide call\n";
                    ++failures;
                    break;
                }
            }
        }
    }
    // Every call had the workspace of its group-sums plane: none ran the MMA with ones instead.
    if (generic::route_demotion_count() != demotions) {
        std::cerr << f.name << " " << op_name(op) << " invariance: a call was demoted\n";
        ++failures;
    }
    if (failures == 0) {
        std::cout << f.name << " " << op_name(op)
                  << (a4   ? " A4"
                      : a8 ? " A8"
                           : "")
                  << " [" << rows_n << "," << k << "]: " << routes.size() << " routes x "
                  << windows.size() << " windows byte-identical"
                  << (in_prefill ? "" : " (speed profile)") << "\n";
    }
    return failures;
}

// The group-sums plane's kernel instance (#619) of a min-term format's `route` in the prefill
// profile (the only one that reads it) against the same route without the plane (run_route given
// no workspace: the MMA with ones, said as a demotion), both against the FP64 oracle of the
// sampled rows: the plane's largest error is not above the other's by more than one BF16 unit in
// the last place of the largest output (the two differ in the rounding of the sums only), every
// output is written, and the call with the plane's workspace is not demoted. Where the device's
// facts do not admit the plane (rmma_plane_taken) both calls run the MMA with ones and neither is
// demoted. `taken` counts the calls that read the plane.
int check_plane_sums(const Format& f, Op op, std::int32_t out_rows, std::int32_t k, std::int32_t t,
                     generic::Route route, std::uint32_t seed, int& taken) {
    const ops::ScopedPrefillRoutes prefill(true);
    const std::int32_t rows_n        = gated(op) ? 2 * out_rows : out_rows;
    const HostWeight host            = make_weight(f.qtype, rows_n, k, seed);
    DeviceWeight device              = upload_weight(host);
    const generic::Epilogue epilogue = gated(op)       ? generic::Epilogue::SwiGlu
                                       : op == Op::Add ? generic::Epilogue::AddResidual
                                                       : generic::Epilogue::Store;
    const bool takes =
        generic::rmma_plane_taken(route.schedule, device.weight, epilogue, t, out_rows);
    taken += takes ? 1 : 0;
    const auto activation = make_linear_activation(k, t, seed + 3U, ActivationCompute::A16);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    std::vector<std::uint16_t> residual(static_cast<std::size_t>(out_rows) * t);
    {
        std::mt19937 rng(seed + 11U);
        std::uniform_real_distribution<float> u(-0.5F, 0.5F);
        for (auto& v : residual) v = f32_to_bf16(u(rng));
    }
    const std::string label = std::string(f.name) + " " + op_name(op) + " [" +
                              std::to_string(rows_n) + "," + std::to_string(k) +
                              "] T=" + std::to_string(t) + " " + generic::route_name(route);
    const auto run = [&](bool plane, std::vector<std::uint16_t>& bits) {
        DeviceBuffer out(residual.size() * 2);
        if (op == Op::Add) {
            out.copy_from_host(residual.data(), out.bytes);
        } else {
            cuda_check(cudaMemset(out.p, 0xff, out.bytes), "poison");
        }
        DeviceArena workspace(std::max<std::size_t>(
            generic::rmma_group_sums_bytes(generic::codec_of(device.weight), k, t), 256));
        Tensor tx(x.p, DType::BF16, {k, t});
        Tensor tout(out.p, DType::BF16, {out_rows, t});
        generic::Call call;
        call.x                        = &tx;
        call.weight                   = &device.weight;
        call.rows                     = out_rows;
        call.up_offset                = gated(op) ? out_rows : 0;
        call.epilogue                 = epilogue;
        call.out[0]                   = &tout;
        call.segment_rows[0]          = out_rows;
        const std::uint64_t demotions = generic::route_demotion_count();
        generic::run_route(route, call, plane ? &workspace : nullptr, nullptr);
        cuda_check(cudaDeviceSynchronize(), "run");
        bits                        = download_bf16(out.p, residual.size());
        const std::uint64_t demoted = generic::route_demotion_count() - demotions;
        if (demoted != (plane || !takes ? 0U : 1U)) {
            std::cerr << label
                      << (plane ? ": the plane's call was demoted\n"
                                : ": the call without workspace was not demoted\n");
            return false;
        }
        return true;
    };
    std::vector<std::uint16_t> with_plane, without;
    if (!run(true, with_plane) || !run(false, without)) return 1;
    if (!takes && with_plane != without) {
        std::cerr << label << ": without the plane the workspace changed the bytes\n";
        return 1;
    }
    const auto rows                       = pick_rows(out_rows, 40);
    std::vector<std::int32_t> source_rows = rows;
    if (gated(op))
        for (auto r : rows) source_rows.push_back(r + out_rows);
    const auto w = weight_rows(host, source_rows);
    std::vector<float> xa(activation.size());
    for (std::size_t i = 0; i < activation.size(); ++i) xa[i] = bf16_to_f32(activation[i]);
    std::vector<double> dots(source_rows.size() * static_cast<std::size_t>(t));
    cpu_linear_gemm_fp64(w.data(), xa.data(), dots.data(),
                         static_cast<std::int32_t>(source_rows.size()), k, t);
    const std::size_t n_sel = source_rows.size();
    for (std::int32_t token = 0; token < t; ++token) {
        double err_plane = 0.0, err_ones = 0.0, largest = 0.0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            double value = dots[static_cast<std::size_t>(token) * n_sel + i];
            if (op == Op::Add) {
                value +=
                    bf16_to_f32(residual[static_cast<std::size_t>(token) * out_rows + rows[i]]);
            }
            if (gated(op)) {
                const double up = dots[static_cast<std::size_t>(token) * n_sel + rows.size() + i];
                value           = value / (1.0 + std::exp(-value)) * up;
            }
            const std::size_t at = static_cast<std::size_t>(token) * out_rows + rows[i];
            if (with_plane[at] == 0xffffU || without[at] == 0xffffU) {
                std::cerr << label << ": output retains poison\n";
                return 1;
            }
            err_plane = std::max(err_plane, std::fabs(bf16_to_f32(with_plane[at]) - value));
            err_ones  = std::max(err_ones, std::fabs(bf16_to_f32(without[at]) - value));
            largest   = std::max(largest, std::fabs(value));
        }
        // One BF16 unit in the last place at the token's largest output: 2^(e - 7) for
        // 2^e <= |v| < 2^(e+1).
        const double ulp = largest > 0.0 ? std::ldexp(1.0, std::ilogb(largest) - 7) : 0.0;
        if (!(err_plane <= err_ones + ulp)) {
            std::cerr << label << ": token " << token << ": the plane's largest error " << err_plane
                      << " exceeds the MMA with ones' " << err_ones
                      << " by more than one BF16 ulp (" << ulp << ")\n";
            return 1;
        }
    }
    return 0;
}

// Whether the call passes volta_hmma_takes, the HMMA gate in run_route's RegisterMma case, with the
// args the dispatch builds; a necessary condition for Volta's HMMA kernel over the emulated
// register-MMA tile (it does not repeat resolve_route's demotions, which keep this test's shapes on
// RegisterMma). That tile is also accurate, token-invariant and applies both divisors, so the
// checks below alone cannot tell the two apart (#1216).
bool volta_hmma_runs(const Weight& w, const void* x, std::int32_t tokens) {
    generic::GemmArgs args = generic::weight_args(w);
    args.x                 = x;
    args.ldx               = w.k;
    args.tokens            = tokens;
    args.lane_local        = ops::invariant_routes_active() ? 0 : 1;
    return generic::volta_hmma_takes(generic::codec_of(w), args);
}

// Volta's tensor-core verify route (volta_hmma_route, generic_volta_hmma.cu): the dispatch takes it
// for its formats up to kVoltaHmmaMaxTokens tokens (from five with an int8 route), and a token's
// output bytes equal those of the same token in a call of any other width there (at any start),
// repeated run to run and with or without workspace for the staged activation
// (volta_hmma_room_bytes): whatever the tile and the launch of a wide call, its sums read the
// token's own activation in one order.
int check_volta_hmma_invariance(const Format& f, Op op, std::int32_t out_rows, std::int32_t k,
                                ops::LinearPolicy policy, std::uint32_t seed) {
    const std::int32_t wide   = generic::kVoltaHmmaMaxTokens;
    const std::int32_t rows_n = gated(op) ? 2 * out_rows : out_rows;
    const HostWeight host     = make_weight(f.qtype, rows_n, k, seed);
    DeviceWeight device       = upload_weight(host);
    const auto activation     = make_linear_activation(k, wide, seed + 3U, ActivationCompute::A16);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    const auto residual = make_linear_activation(out_rows, wide, seed + 5U, ActivationCompute::A16);
    DeviceArena roomy(generic::volta_hmma_room_bytes(k, wide) + 256), bare(256);
    const generic::Problem problem{f.qtype, policy, out_rows, k,
                                   gated(op)       ? generic::Epilogue::SwiGlu
                                   : op == Op::Add ? generic::Epilogue::AddResidual
                                                   : generic::Epilogue::Store};
    const auto run = [&](std::int32_t offset, std::int32_t t, std::vector<std::uint16_t>& bits,
                         bool room = true) {
        const generic::Route route = generic::select_route(problem, device.weight, t, false);
        const auto* at = static_cast<std::uint16_t*>(x.p) + static_cast<std::size_t>(offset) * k;
        if (route.family != generic::Family::RegisterMma ||
            !volta_hmma_runs(device.weight, at, t)) {
            return false;
        }
        DeviceBuffer out(static_cast<std::size_t>(out_rows) * t * 2);
        if (op == Op::Add) {
            out.copy_from_host(residual.data() + static_cast<std::size_t>(offset) * out_rows,
                               out.bytes);
        } else {
            cuda_check(cudaMemset(out.p, 0, out.bytes), "zero");
        }
        Tensor tx(static_cast<std::uint16_t*>(x.p) + static_cast<std::size_t>(offset) * k,
                  DType::BF16, {k, t});
        Tensor tout(out.p, DType::BF16, {out_rows, t});
        generic::Call call;
        call.x               = &tx;
        call.weight          = &device.weight;
        call.rows            = out_rows;
        call.up_offset       = gated(op) ? out_rows : 0;
        call.gelu_gate       = op == Op::GeGlu;
        call.relu2           = op == Op::Relu2;
        call.epilogue        = problem.epilogue;
        call.out[0]          = &tout;
        call.segment_rows[0] = out_rows;
        generic::run_route(route, call, room ? &roomy : &bare, nullptr);
        cuda_check(cudaDeviceSynchronize(), "run");
        bits = download_bf16(out.p, static_cast<std::size_t>(out_rows) * t);
        return true;
    };
    // The reference is the widest call (launches of the tile of 32 columns): its first 16 tokens
    // equal the T = 16 call's (that of 16), every window's tokens the reference's.
    std::vector<std::uint16_t> reference, again, sixteen;
    int failures = 0;
    if (!run(0, wide, reference) || !run(0, wide, again) || reference != again ||
        !run(0, 16, sixteen) ||
        std::memcmp(sixteen.data(), reference.data(), sixteen.size() * 2) != 0) {
        std::cerr << f.name << " " << op_name(op) << " Volta HMMA: T=" << wide
                  << " not Volta's HMMA kernel, not repeatable or its first 16 tokens not the T=16"
                  << " call's\n";
        return 1;
    }
    const std::pair<std::int32_t, std::int32_t> windows[] = {
        {0, 1},  {6, 1},  {0, 2},  {3, 2},  {0, 3},  {5, 4},  {0, 7},  {9, 8},   {0, 9},  {1, 13},
        {7, 15}, {0, 16}, {3, 17}, {5, 24}, {8, 31}, {0, 32}, {8, 32}, {40, 33}, {7, 48}, {30, 71}};
    for (const auto [offset, t] : windows) {
        // A call with an int8 route keeps it through four tokens (volta_hmma_route).
        if (policy == ops::LinearPolicy::AllowA8 && t <= 4) continue;
        for (const bool room : {true, false}) {
            std::vector<std::uint16_t> bits;
            if (!run(offset, t, bits, room)) {
                std::cerr << f.name << " " << op_name(op) << " Volta HMMA: T=" << t
                          << " not Volta's HMMA kernel\n";
                ++failures;
                continue;
            }
            for (std::int32_t token = 0; token < t; ++token) {
                if (std::memcmp(bits.data() + static_cast<std::size_t>(token) * out_rows,
                                reference.data() +
                                    static_cast<std::size_t>(offset + token) * out_rows,
                                static_cast<std::size_t>(out_rows) * 2) != 0) {
                    std::cerr << f.name << " " << op_name(op) << " Volta HMMA: window " << offset
                              << "+" << t << (room ? "" : " without workspace") << " token "
                              << token << " differs from the T=" << wide << " call\n";
                    ++failures;
                    break;
                }
            }
        }
    }
    if (failures == 0) {
        std::cout << f.name << " " << op_name(op) << " Volta HMMA [" << rows_n << "," << k
                  << "]: " << std::size(windows)
                  << " windows byte-identical, with and without workspace\n";
    }
    return failures;
}

// Volta's tensor-core verify route against an FP64 reference: the HMMA accumulator truncates
// (Volta: products exact, sums aligned to the largest operand and cut), and Q4_K / Q5_K carry
// 1024 under every code there (HK45::kBias). Activations of one sign over all of K (mean 1, sd
// 0.5) keep that bias's error from cancelling, the worst case for it. The error of each output,
// over the sum of |w x| it reduces, stays within one bf16 ulp (2^-8); STATS prints it.
int check_volta_hmma_accuracy(const Format& f, std::int32_t k, float mean, std::uint32_t seed) {
    const std::int32_t rows = 128, t = 8;
    const HostWeight host   = make_weight(f.qtype, rows, k, seed);
    DeviceWeight device     = upload_weight(host);
    std::mt19937 rng(seed + 7U);
    std::normal_distribution<float> normal(mean, mean != 0.0F ? 0.5F * mean : 1.0F);
    std::vector<std::uint16_t> activation(static_cast<std::size_t>(k) * t);
    for (auto& v : activation) v = f32_to_bf16(normal(rng));
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    DeviceBuffer out(static_cast<std::size_t>(rows) * t * 2);
    cuda_check(cudaMemset(out.p, 0, out.bytes), "zero");
    DeviceArena workspace(generic::volta_hmma_room_bytes(k, t) + 256);
    const generic::Problem problem{f.qtype, ops::LinearPolicy::A16Only, rows, k,
                                   generic::Epilogue::Store};
    const generic::Route route = generic::select_route(problem, device.weight, t, false);
    if (route.family != generic::Family::RegisterMma || !volta_hmma_runs(device.weight, x.p, t)) {
        std::cerr << f.name << " Volta HMMA accuracy: T=8 not Volta's HMMA kernel\n";
        return 1;
    }
    Tensor tx(x.p, DType::BF16, {k, t});
    Tensor tout(out.p, DType::BF16, {rows, t});
    generic::Call call;
    call.x               = &tx;
    call.weight          = &device.weight;
    call.rows            = rows;
    call.epilogue        = problem.epilogue;
    call.out[0]          = &tout;
    call.segment_rows[0] = rows;
    generic::run_route(route, call, &workspace, nullptr);
    cuda_check(cudaDeviceSynchronize(), "run");
    const auto bits = download_bf16(out.p, static_cast<std::size_t>(rows) * t);
    std::vector<std::int32_t> all(rows);
    std::iota(all.begin(), all.end(), 0);
    const std::vector<float> w = weight_rows(host, all);
    double worst = 0.0, total = 0.0;
    for (std::int32_t token = 0; token < t; ++token)
        for (std::int32_t r = 0; r < rows; ++r) {
            double ref = 0.0, scale = 0.0;
            for (std::int32_t c = 0; c < k; ++c) {
                const double wx = static_cast<double>(w[static_cast<std::size_t>(r) * k + c]) *
                                  bf16_to_f32(activation[static_cast<std::size_t>(token) * k + c]);
                ref += wx;
                scale += std::fabs(wx);
            }
            const double got =
                bf16_to_f32(bits[static_cast<std::size_t>(token) * rows + r]);
            const double e = std::fabs(got - ref) / std::max(scale, 1e-30);
            worst          = std::max(worst, e);
            total += e;
        }
    const double average = total / (static_cast<double>(rows) * t);
    std::cout << "VOLTA_HMMA_ACCURACY " << f.name << " k=" << k << " mean=" << mean
              << " max=" << worst << " avg=" << average << '\n';
    if (worst <= 1.0 / 256.0) return 0;
    std::cerr << f.name << " Volta HMMA accuracy k=" << k << ": error " << worst
              << " of the reduced |w x| above one bf16 ulp\n";
    return 1;
}

// NVFP4 gate/up stacked from two separately quantized matrices (a checkpoint's weight_scale_2 per
// projection): the HMMA epilogue scales each set by its own row's divisor (Decoder::row_scale),
// the gate by the gate's and the up by the up's. Against FP64, each output's error stays within
// one bf16 ulp of what it reduces (the gate's |w x| through SiLU's slope, the up's |w x|, the
// output itself); the same check of the up taken with the gate's divisor fails on most outputs,
// so the two divisors are told apart.
int check_volta_hmma_two_divisors(std::int32_t k, std::uint32_t seed) {
    const Format& f         = format_of(QType::NVFP4);
    const std::int32_t rows = 128, t = 8;
    const float divisor[2] = {12.0F, 28.0F};
    const HostWeight host  = make_weight(f.qtype, 2 * rows, k, seed);
    auto bytes             = host.packed.payload;
    const std::size_t at   = (bytes.size() + 3) / 4 * 4;
    bytes.resize(at + sizeof(divisor));
    std::memcpy(bytes.data() + at, divisor, sizeof(divisor));
    DeviceBuffer payload(bytes.size());
    payload.copy_from_host(bytes.data(), bytes.size());
    Weight weight              = host.packed.device_weight(payload.p);
    weight.payload_bytes       = bytes.size();
    weight.weight_divisors     = static_cast<const std::uint8_t*>(payload.p) + at;
    weight.weight_divisor_rows = rows;
    std::mt19937 rng(seed + 7U);
    std::normal_distribution<float> normal(1.0F, 0.5F);
    std::vector<std::uint16_t> activation(static_cast<std::size_t>(k) * t);
    for (auto& v : activation) v = f32_to_bf16(normal(rng));
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    DeviceBuffer out(static_cast<std::size_t>(rows) * t * 2);
    cuda_check(cudaMemset(out.p, 0, out.bytes), "zero");
    DeviceArena workspace(256);
    const generic::Problem problem{f.qtype, ops::LinearPolicy::A16Only, rows, k,
                                   generic::Epilogue::SwiGlu};
    const generic::Route route = generic::select_route(problem, weight, t, false);
    if (route.family != generic::Family::RegisterMma || !volta_hmma_runs(weight, x.p, t)) {
        std::cerr << "nvfp4 Volta HMMA two divisors: T=8 not Volta's HMMA kernel\n";
        return 1;
    }
    Tensor tx(x.p, DType::BF16, {k, t});
    Tensor tout(out.p, DType::BF16, {rows, t});
    generic::Call call;
    call.x               = &tx;
    call.weight          = &weight;
    call.rows            = rows;
    call.up_offset       = rows;
    call.epilogue        = problem.epilogue;
    call.out[0]          = &tout;
    call.segment_rows[0] = rows;
    generic::run_route(route, call, &workspace, nullptr);
    cuda_check(cudaDeviceSynchronize(), "run");
    const auto bits = download_bf16(out.p, static_cast<std::size_t>(rows) * t);
    std::vector<std::int32_t> all(2 * rows);
    std::iota(all.begin(), all.end(), 0);
    // The fixture's rows carry its one tensor divisor: each set's own in its place.
    const std::vector<float> w = weight_rows(host, all);
    const double tensor        = host.packed.weight.weight_scale_divisor;
    const auto silu            = [](double v) { return v / (1.0 + std::exp(-v)); };
    double worst               = 0.0;
    int wrong_fails            = 0;
    for (std::int32_t token = 0; token < t; ++token)
        for (std::int32_t r = 0; r < rows; ++r) {
            double dot[2] = {0.0, 0.0}, reduced[2] = {0.0, 0.0};
            for (int s = 0; s < 2; ++s) {
                const std::size_t row = static_cast<std::size_t>(s * rows + r);
                for (std::int32_t c = 0; c < k; ++c) {
                    const double wx =
                        static_cast<double>(w[row * k + c]) *
                        bf16_to_f32(activation[static_cast<std::size_t>(token) * k + c]);
                    dot[s] += wx;
                    reduced[s] += std::fabs(wx);
                }
                dot[s] *= tensor / divisor[s];
                reduced[s] *= tensor / divisor[s];
            }
            const double ref   = silu(dot[0]) * dot[1];
            const double wrong = silu(dot[0]) * dot[1] * divisor[1] / divisor[0];
            const double bound = (1.1 * reduced[0] * std::fabs(dot[1]) +
                                  std::fabs(silu(dot[0])) * reduced[1] + std::fabs(ref)) /
                                 256.0;
            const double got = bf16_to_f32(bits[static_cast<std::size_t>(token) * rows + r]);
            worst            = std::max(worst, std::fabs(got - ref) / std::max(bound, 1e-30));
            wrong_fails += std::fabs(wrong - ref) > bound ? 1 : 0;
        }
    std::cout << "VOLTA_HMMA_TWO_DIVISORS k=" << k << " max=" << worst << " (of the bound), the "
              << "gate's divisor on the up fails " << wrong_fails << " of " << rows * t << '\n';
    int failures = 0;
    if (worst > 1.0) {
        std::cerr << "nvfp4 Volta HMMA two divisors k=" << k << ": error " << worst
                  << " of the bound\n";
        ++failures;
    }
    if (2 * wrong_fails < rows * t) {
        std::cerr << "nvfp4 Volta HMMA two divisors k=" << k << ": the gate's divisor on the up "
                  << "fails only " << wrong_fails << " of " << rows * t
                  << ": the check is vacuous\n";
        ++failures;
    }
    return failures;
}

// An R8 route: every token's output bytes equal those of the same token in a call of any other
// T <= kR8MaxTokens (at any start), since a token's sums read only its own activation; with the
// workspace the verify widths of r8_verify_compiled formats read the activation quantized once
// per call, which holds the same bytes as the CTA's own quantization.
int check_r8_invariance(const Format& f, Op op, std::int32_t out_rows, std::int32_t k,
                        generic::Route route, std::uint32_t seed) {
    const std::int32_t wide   = generic::kR8MaxTokens;
    const std::int32_t rows_n = gated(op) ? 2 * out_rows : out_rows;
    const HostWeight host     = make_weight(f.qtype, rows_n, k, seed);
    DeviceWeight device       = upload_weight(host);
    const auto activation     = make_linear_activation(k, wide, seed + 3U, ActivationCompute::A16);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    DeviceArena workspace(
        generic::route_workspace_bytes(generic::Route{generic::Family::W4a8Mma, 0}, k, wide));
    const auto run = [&](std::int32_t offset, std::int32_t t, std::vector<std::uint16_t>& bits) {
        DeviceBuffer out(static_cast<std::size_t>(out_rows) * t * 2);
        cuda_check(cudaMemset(out.p, 0, out.bytes), "zero");
        Tensor tx(static_cast<std::uint16_t*>(x.p) + static_cast<std::size_t>(offset) * k,
                  DType::BF16, {k, t});
        Tensor tout(out.p, DType::BF16, {out_rows, t});
        generic::Call call;
        call.x               = &tx;
        call.weight          = &device.weight;
        call.rows            = out_rows;
        call.up_offset       = gated(op) ? out_rows : 0;
        call.gelu_gate       = op == Op::GeGlu;
        call.relu2           = op == Op::Relu2;
        call.epilogue        = gated(op) ? generic::Epilogue::SwiGlu : generic::Epilogue::Store;
        call.out[0]          = &tout;
        call.segment_rows[0] = out_rows;
        generic::run_route(route, call, &workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "run");
        bits = download_bf16(out.p, static_cast<std::size_t>(out_rows) * t);
    };
    std::vector<std::uint16_t> reference;
    run(0, wide, reference);
    int failures = 0;
    const std::pair<std::int32_t, std::int32_t> windows[] = {{0, 1}, {3, 1}, {1, 1}, {0, 2},
                                                             {1, 3}, {2, 2}, {0, 3}, {1, 2}};
    for (const auto [offset, t] : windows) {
        std::vector<std::uint16_t> bits;
        run(offset, t, bits);
        for (std::int32_t token = 0; token < t; ++token) {
            if (std::memcmp(bits.data() + static_cast<std::size_t>(token) * out_rows,
                            reference.data() + static_cast<std::size_t>(offset + token) * out_rows,
                            static_cast<std::size_t>(out_rows) * 2) != 0) {
                std::cerr << f.name << " " << op_name(op) << " R8 invariance: route "
                          << generic::route_name(route) << " window " << offset << "+" << t
                          << " token " << token << " differs from T=" << wide << "\n";
                ++failures;
                break;
            }
        }
    }
    return failures;
}

// Every R8 schedule gives the same bytes: a lane sums the block groups lane, lane + 32, ... of its
// row in one order whatever the warps per CTA and rows per warp, so heuristic_r8 may pick any of
// them. K spans more than 64 groups (both ring slots, several loop trips); N is no multiple of
// any schedule's rows per CTA; T = 2..4 takes the pre-quantized form where the format has one.
int check_r8_schedules_agree(const Format& f, Op op, std::int32_t out_rows, std::int32_t k,
                             std::uint32_t seed) {
    const std::int32_t wide   = generic::kR8MaxTokens;
    const std::int32_t rows_n = gated(op) ? 2 * out_rows : out_rows;
    const HostWeight host     = make_weight(f.qtype, rows_n, k, seed);
    DeviceWeight device       = upload_weight(host);
    const auto activation     = make_linear_activation(k, wide, seed + 3U, ActivationCompute::A16);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    DeviceArena workspace(
        generic::route_workspace_bytes(generic::Route{generic::Family::W4a8Mma, 0}, k, wide));
    // The add epilogue reads a residual: the same one for every schedule.
    std::vector<std::uint16_t> residual(static_cast<std::size_t>(out_rows) * wide);
    {
        std::mt19937 rng(seed + 11U);
        std::uniform_real_distribution<float> u(-0.5F, 0.5F);
        for (auto& v : residual) v = f32_to_bf16(u(rng));
    }
    const auto run = [&](generic::Route route, std::int32_t t) {
        DeviceBuffer out(static_cast<std::size_t>(out_rows) * t * 2);
        out.copy_from_host(residual.data(), out.bytes);
        Tensor tx(x.p, DType::BF16, {k, t});
        Tensor tout(out.p, DType::BF16, {out_rows, t});
        generic::Call call;
        call.x               = &tx;
        call.weight          = &device.weight;
        call.rows            = out_rows;
        call.up_offset       = gated(op) ? out_rows : 0;
        call.gelu_gate       = op == Op::GeGlu;
        call.relu2           = op == Op::Relu2;
        call.epilogue        = gated(op)       ? generic::Epilogue::SwiGlu
                               : op == Op::Add ? generic::Epilogue::AddResidual
                                               : generic::Epilogue::Store;
        call.out[0]          = &tout;
        call.segment_rows[0] = out_rows;
        generic::run_route(route, call, &workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "run");
        return download_bf16(out.p, static_cast<std::size_t>(out_rows) * t);
    };
    int failures = 0;
    for (std::int32_t t = 1; t <= wide; ++t) {
        const bool pre =
            t >= 2 && t <= generic::kR8VerifyTokens && generic::r8_verify_compiled(f.qtype);
        if (!pre && !generic::r8_fits(f.qtype, k, t)) continue;
        const auto reference = run(generic::Route{generic::Family::R8Mma, 0}, t);
        for (int i = 1; i < generic::r8_schedule_count(); ++i) {
            const generic::Route r{generic::Family::R8Mma, static_cast<std::uint8_t>(i)};
            if (run(r, t) != reference) {
                std::cerr << f.name << " " << op_name(op) << " [" << rows_n << "," << k
                          << "] T=" << t << ": R8 route " << generic::route_name(r)
                          << " differs from " << generic::route_name({generic::Family::R8Mma, 0})
                          << "\n";
                ++failures;
            }
        }
    }
    if (failures == 0) {
        std::cout << f.name << " " << op_name(op) << " [" << rows_n << "," << k << "]: "
                  << generic::r8_schedule_count() << " R8 schedules byte-identical\n";
    }
    return failures;
}

// Two kernels that take the same int8 activation of a call and the same integer dot products of
// each 32-value block; only the float sums of the block terms run in another order. So they match
// to a few bf16 rounding steps, far tighter than the A8 oracle's tolerance: a wrong sub-block scale
// or min term that the oracle passes fails here. Each value may differ by 2^-7 of the larger of the
// two (one to two bf16 steps), and by 2^-10 of the output's largest magnitude where the terms
// cancel, `times` over, in calls of up to `widest` tokens.
// The vector family's two schedules are such a pair (#1189): the dp4a kernel (Route{GgmlVec, 0})
// and the few-row MMA tile (Route{GgmlVec, 1}, #1162). So are R8 and the int8 ring tile below its
// rule's first width, where a start's rounds choose between them: 1.2 of the bound at most over
// every format (RTX 4070 Ti SUPER).
int check_routes_agree(const Format& f, Op op, std::int32_t out_rows, std::int32_t k,
                       std::uint32_t seed, generic::Route first, generic::Route second,
                       std::int32_t widest, float times, int& compared) {
    const std::int32_t rows_n  = gated(op) ? 2 * out_rows : out_rows;
    const CachedWeight& cached = cached_weight(f.qtype, rows_n, k, seed);
    const Weight& weight       = cached.device->weight;
    if (!generic::route_admits(first, weight, ops::LinearPolicy::AllowA8) ||
        !generic::route_admits(second, weight, ops::LinearPolicy::AllowA8)) {
        return 0;
    }
    ++compared;
    const auto activation = make_linear_activation(k, widest, seed + 3U, ActivationCompute::A8);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    const auto epilogue  = gated(op)       ? generic::Epilogue::SwiGlu
                           : op == Op::Add ? generic::Epilogue::AddResidual
                                           : generic::Epilogue::Store;
    std::size_t capacity = 256;
    for (const generic::Route route : {first, second}) {
        const bool ring = route.family == generic::Family::RingMma;
        for (std::int32_t t = 1; t <= widest; ++t) {
            const std::size_t bytes =
                ring ? generic::ring_workspace_bytes(route.schedule, generic::codec_of(weight), k,
                                                     out_rows, epilogue, t)
                     : generic::route_workspace_bytes(route, k, t);
            capacity = std::max(capacity, bytes);
        }
    }
    DeviceArena workspace(capacity);
    // The add epilogue reads a residual: the same one for both schedules.
    std::vector<std::uint16_t> residual(static_cast<std::size_t>(out_rows) * widest);
    {
        std::mt19937 rng(seed + 11U);
        std::uniform_real_distribution<float> u(-0.5F, 0.5F);
        for (auto& v : residual) v = f32_to_bf16(u(rng));
    }
    const auto run = [&](generic::Route route, std::int32_t t) {
        DeviceBuffer out(static_cast<std::size_t>(out_rows) * t * 2);
        out.copy_from_host(residual.data(), out.bytes);
        Tensor tx(x.p, DType::BF16, {k, t});
        Tensor tout(out.p, DType::BF16, {out_rows, t});
        generic::Call call;
        call.x               = &tx;
        call.weight          = &weight;
        call.rows            = out_rows;
        call.up_offset       = gated(op) ? out_rows : 0;
        call.gelu_gate       = op == Op::GeGlu;
        call.relu2           = op == Op::Relu2;
        call.epilogue        = epilogue;
        call.out[0]          = &tout;
        call.segment_rows[0] = out_rows;
        generic::run_route(route, call, &workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "run");
        return download_bf16(out.p, static_cast<std::size_t>(out_rows) * t);
    };
    int failures = 0;
    double worst = 0.0; // the largest difference over its bound
    for (std::int32_t t = 1; t <= widest; ++t) {
        const auto a = run(first, t);
        const auto b = run(second, t);
        float scale  = 0.0F;
        for (const std::uint16_t v : a) scale = std::max(scale, std::fabs(bf16_to_f32(v)));
        int bad = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const float x0 = bf16_to_f32(a[i]), x1 = bf16_to_f32(b[i]);
            const float bound = times * (std::ldexp(std::max(std::fabs(x0), std::fabs(x1)), -7) +
                                         std::ldexp(scale, -10));
            const double d = std::fabs(static_cast<double>(x0) - x1);
            if (!(d <= bound)) {
                if (++bad <= 3) {
                    std::cerr << f.name << " " << op_name(op) << " [" << rows_n << "," << k
                              << "] T=" << t << " value " << i << ": " << generic::route_name(first)
                              << " " << x0 << ", " << generic::route_name(second) << " " << x1
                              << " (bound " << bound << ")\n";
                }
            }
            if (bound > 0.0F) worst = std::max(worst, d / bound);
        }
        failures += bad > 0 ? 1 : 0;
    }
    if (failures == 0) {
        std::cout << f.name << " " << op_name(op) << " [" << rows_n << "," << k
                  << "]: " << generic::route_name(second) << " within " << worst
                  << " of its bound of " << generic::route_name(first) << ", T 1-" << widest
                  << "\n";
    }
    return failures;
}

// A BF16 matrix on the wide tile: its bound (weight_peak.h) whatever the count of values, NaNs
// apart; and a matrix 2^-14 or 2^14 times another gives those times its outputs, to the bit.
int check_wide_bf16_bound() {
    int failures = 0;
    std::mt19937 rng(90U);
    for (const std::int32_t count : {1, 7, 8, 9, 2047, 2055, 70003}) {
        std::vector<std::uint16_t> values(static_cast<std::size_t>(count));
        std::normal_distribution<float> normal(0.0F, 0.05F);
        for (auto& v : values) v = f32_to_bf16(normal(rng));
        values[rng() % values.size()] = f32_to_bf16(-3.0F);
        if (count > 7) values[values.back() == f32_to_bf16(-3.0F) ? 0 : count - 1] = 0xffc0U;
        DeviceBuffer buffer(static_cast<std::size_t>(count) * 2), peak(sizeof(float));
        buffer.copy_from_host(values.data(), buffer.bytes);
        launch_weight_peak(buffer.p, values.size(), static_cast<float*>(peak.p), nullptr);
        cuda_check(cudaDeviceSynchronize(), "peak");
        float found = 0.0F;
        cuda_check(cudaMemcpy(&found, peak.p, sizeof found, cudaMemcpyDeviceToHost), "peak");
        if (found != 3.0F) {
            std::cerr << "FAIL the bound of " << count << " BF16 values: " << found << '\n';
            ++failures;
        }
    }
    constexpr std::int32_t kRows = 1040, kK = 2880, kTokens = 130;
    HostWeight host = make_weight(QType::BF16, kRows, kK, 91U);
    // A plan's weight, which has no bytes, reserves the tile's workspace as the loaded one does,
    // and an answer for a weight without a bound is not handed to one that has it.
    {
        const ops::ScopedPrefillRoutes prefill(true);
        const std::uint64_t shape[] = {kRows, kK};
        const auto parent           = described_weight_parent(
            weight_geometry(QType::BF16, default_weight_layout(QType::BF16), shape));
        const WeightView view{{kRows, kK}, {WeightRegion{&parent, 0, std::uint64_t{kRows} * kK}}};
        const Weight bound = native_weight(view);
        Weight unbound     = bound;
        unbound.peak       = nullptr;
        const auto room    = [&](const Weight& w) {
            return generic::workspace_capacity_bytes(
                {QType::BF16, ops::LinearPolicy::A16Only, kRows, kK, generic::Epilogue::Store}, &w,
                1, kTokens);
        };
        const std::size_t without = room(unbound), with = room(bound);
        const std::size_t tile =
            generic::wide_refusal(0, bound) == generic::ScheduleRefusal::None
                ? generic::wide_workspace_bytes(kK, kRows, generic::Epilogue::Store, kTokens)
                : 0;
        if (with < tile || (tile > 0 && without >= tile)) {
            std::cerr << "FAIL the plan of a BF16 matrix reserves " << with
                      << " bytes, without a bound " << without << ", its tile takes " << tile
                      << '\n';
            ++failures;
        }
    }
    const auto activation = make_linear_activation(kK, kTokens, 92U, ActivationCompute::A16);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    const auto run = [&](int power) {
        HostWeight scaled = host;
        for (auto& v : scaled.bf16) v = f32_to_bf16(std::ldexp(bf16_to_f32(v), power));
        const DeviceWeight w = upload_weight(scaled);
        if (generic::wide_refusal(0, w.weight) != generic::ScheduleRefusal::None) {
            return std::vector<std::uint16_t>{}; // no FP16 MMA of this shape here
        }
        Tensor tx(x.p, DType::BF16, {kK, kTokens});
        DeviceBuffer out(static_cast<std::size_t>(kRows) * kTokens * 2);
        Tensor tout(out.p, DType::BF16, {kRows, kTokens});
        const generic::Call call = generic::store_call(tx, w.weight, tout);
        DeviceBuffer memory(
            generic::wide_workspace_bytes(kK, kRows, generic::Epilogue::Store, kTokens));
        DeviceArena workspace(DeviceSpan{memory.p, memory.bytes});
        generic::run_route({generic::Family::WideMma, 0}, call, &workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "run");
        return download_bf16(out.p, static_cast<std::size_t>(kRows) * kTokens);
    };
    const auto plain = run(0);
    for (const int power : {-14, 14}) {
        const auto other = run(power);
        for (std::size_t i = 0; i < plain.size(); ++i) {
            if (bf16_to_f32(other[i]) != std::ldexp(bf16_to_f32(plain[i]), power)) {
                std::cerr << "FAIL wide BF16 at 2^" << power << ": output " << i << '\n';
                ++failures;
                break;
            }
        }
    }
    return failures;
}

// The wide tile (Family::WideMma) at other widths and places and on other boards. The parts of K
// are the weight's alone, so a token has the same bytes in a call of any width, at any place in it,
// by units of 64 or of 96 tokens and however the SMs share the last units; and in two output
// segments, off 16 bytes. With other kernels on every SM but one the CTAs run one after another and
// the grid still ends: a CTA waits for ones that started before it alone.
int check_wide_widths(const Format& f, Op op, std::int32_t out_rows, std::int32_t k, std::int32_t t,
                      std::uint32_t seed) {
    const generic::Epilogue epilogue = gated(op)       ? generic::Epilogue::SwiGlu
                                       : op == Op::Add ? generic::Epilogue::AddResidual
                                                       : generic::Epilogue::Store;
    const Weight& weight =
        cached_weight(f.qtype, gated(op) ? 2 * out_rows : out_rows, k, seed).device->weight;
    const auto activation = make_linear_activation(k, t, seed + 3U, ActivationCompute::A16);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    std::vector<std::uint16_t> residual(static_cast<std::size_t>(out_rows) * t);
    {
        std::mt19937 rng(seed + 11U);
        std::uniform_real_distribution<float> u(-0.5F, 0.5F);
        for (auto& v : residual) v = f32_to_bf16(u(rng));
    }

    // Tokens [first, first + count) of the call, its rows in `segments` tensors one after another.
    // Empty when it does not end while others hold the board (`crowded`).
    const auto run = [&](std::int32_t first, std::int32_t count,
                         const std::vector<std::int32_t>& segments, bool crowded = false) {
        Tensor tx(static_cast<std::uint16_t*>(x.p) + static_cast<std::ptrdiff_t>(first) * k,
                  DType::BF16, {k, count});
        generic::Call call;
        call.x         = &tx;
        call.weight    = &weight;
        call.rows      = out_rows;
        call.up_offset = gated(op) ? out_rows : 0;
        call.gelu_gate = op == Op::GeGlu;
        call.relu2     = op == Op::Relu2;
        call.epilogue  = epilogue;
        call.segments  = static_cast<int>(segments.size());
        // The outputs in one buffer, each segment a row range of a wider tensor.
        const std::int32_t ld = out_rows + 3;
        std::vector<std::uint16_t> host(static_cast<std::size_t>(ld) * count, 0x7fc0U);
        for (std::int32_t token = 0; token < count; ++token) {
            std::copy_n(residual.begin() + static_cast<std::ptrdiff_t>(first + token) * out_rows,
                        out_rows, host.begin() + static_cast<std::ptrdiff_t>(token) * ld);
        }
        DeviceBuffer out(host.size() * 2);
        out.copy_from_host(host.data(), out.bytes);
        Tensor tout(out.p, DType::BF16, {ld, count});
        std::int32_t begin = 0;
        for (std::size_t s = 0; s < segments.size(); ++s) {
            call.out[s]            = &tout;
            call.out_row_offset[s] = begin;
            call.segment_rows[s]   = segments[s];
            begin += segments[s];
        }
        // The workspace full of a NaN that no activation holds, and 256 bytes more of it behind.
        const bool pairs = generic::fp4_pairs_take(generic::codec_of(weight), epilogue, out_rows);
        const std::size_t room = generic::wide_workspace_bytes(k, out_rows, epilogue, count);
        if (pairs && generic::fp4_pair_workspace_bytes(k, count) > room) {
            throw std::runtime_error("wide holds less than the FP4 pairs take");
        }
        DeviceBuffer memory(room + 256);
        cuda_check(cudaMemset(memory.p, 0xff, memory.bytes), "mark");
        DeviceArena workspace(DeviceSpan{memory.p, room});
        const std::uint64_t demotions = generic::route_demotion_count();
        bool ended                    = true;
        {
            std::optional<SmHold> others;
            if (crowded) others.emplace(1);
            generic::run_route({generic::Family::WideMma, 0}, call, &workspace, nullptr);
            if (crowded) ended = SmHold::ends(nullptr, std::chrono::seconds(5));
        }
        cuda_check(cudaDeviceSynchronize(), "run");
        if (generic::route_demotion_count() != demotions) throw std::runtime_error("wide demoted");
        std::vector<std::uint16_t> rows;
        if (!ended) return rows;
        // The units' activation is prepared whole, the tokens past the call's last one too: the
        // tile asks for all of it, and what nobody wrote it would wait for the DRAM for.
        const generic::WideGrid grid = generic::wide_launch_grid(k, out_rows, epilogue, count);
        const auto prepared = static_cast<std::ptrdiff_t>(grid.column_units) * grid.superblocks *
                              16 * generic::wide_step_bytes(grid.columns) / 2;
        const auto marks = download_bf16(memory.p, memory.bytes / 2);
        if (!pairs && std::find(marks.begin(), marks.begin() + prepared, 0xffffU) !=
                          marks.begin() + prepared) {
            throw std::runtime_error("wide left tokens of its units unprepared");
        }
        // A step has 16 values per token. For the last, partial unit check all four
        // chunks, including a token paired with one outside the call.
        const auto step = generic::wide_step_bytes(grid.columns) / 2;
        for (int token = count; !pairs && token < grid.column_units * grid.columns; ++token) {
            const int c = token % grid.columns;
            const auto begin_padding =
                prepared - grid.columns * k + c / 16 * 256 + c % 8 * 32 + (c & 8) / 2;
            for (auto at = begin_padding; at < prepared; at += step) {
                for (int j = 0; j < 4; ++j) {
                    const auto value = marks.begin() + at + 8 * j;
                    if (!std::all_of(value, value + 4, [](std::uint16_t v) { return v == 0; })) {
                        throw std::runtime_error("wide padding is not positive zero");
                    }
                }
            }
        }
        // The extra four steps are available to loads only.
        if (!pairs && !std::all_of(marks.begin() + prepared, marks.begin() + prepared + 4 * step,
                                   [](std::uint16_t v) { return v == 0xffffU; })) {
            throw std::runtime_error("wide wrote into the lookahead steps");
        }
        if (!std::all_of(marks.end() - 128, marks.end(),
                         [](std::uint16_t v) { return v == 0xffffU; })) {
            throw std::runtime_error("wide wrote past its workspace");
        }
        const auto bits = download_bf16(out.p, host.size());
        for (std::int32_t token = 0; token < count; ++token) {
            const auto at = bits.begin() + static_cast<std::ptrdiff_t>(token) * ld;
            rows.insert(rows.end(), at, at + out_rows);
            if (!std::all_of(at + out_rows, at + ld,
                             [](std::uint16_t v) { return v == 0x7fc0U; })) {
                throw std::runtime_error("wide wrote past its rows");
            }
        }
        return rows;
    };

    int failures = 0;
    std::vector<std::uint16_t> whole;                 // this board's
    for (const int sms : {0, 1, 3, 7, 24, 70, 170}) { // 0: this board
        DeviceClass board = current_device_class();
        if (sms != 0) board.sms = sms;
        const ScopedDeviceClass substitute(board);
        const std::string label = std::string(f.name) + " wide " + op_name(op) + " [" +
                                  std::to_string(out_rows) + "," + std::to_string(k) + "] of " +
                                  std::to_string(board.sms) + " SMs";
        if (whole.empty()) whole = run(0, t, {out_rows});
        const auto same = [&](const std::string& what, std::int32_t first,
                              const std::vector<std::uint16_t>& part) {
            if (!part.empty() &&
                std::equal(part.begin(), part.end(),
                           whole.begin() + static_cast<std::ptrdiff_t>(first) * out_rows)) {
                return;
            }
            std::cerr << label << ": " << what << (part.empty() ? " does not end" : " differs")
                      << '\n';
            ++failures;
        };
        same("the call", 0, run(0, t, {out_rows}));
        same("the first 17 tokens", 0, run(0, 17, {out_rows}));
        same("96 tokens from the 18th on", 17, run(17, 96, {out_rows}));
        same("the rest", 113, run(113, t - 113, {out_rows}));
        same("one token", 40, run(40, 1, {out_rows}));
        same("two segments", 0, run(0, t, {203, out_rows - 203}));
        if (sms == 0) same("a crowded board", 0, run(0, t, {out_rows}, true));
    }
    return failures;
}

// Every ring tile of the format and schedule as the compiler made it: a thread has no more
// registers than the law says it has (ring_registers), and the CTAs an SM of this board runs leave
// the companion its own where the tile promises it (ring_marks). The launch counts an SM's CTAs by
// that law and asks no kernel. `kernels`: how many it looked at.
int check_ring_registers(const Format& f, generic::Route ring, int& kernels) {
    const DeviceClass own   = current_device_class();
    const auto board_of_own = generic::ring_board(own);
    int failures            = 0;
    // A K of either form of the 16-bit tiles (RingExactForm::k).
    for (const std::int32_t k : {512, 12544}) {
        const Weight& weight         = cached_weight(f.qtype, 256, k, 5U).device->weight;
        const generic::RingWork work = generic::ring_work(generic::codec_of(weight));
        const int planes             = generic::ring_planes_of(ring.schedule);
        for (int columns = 8; columns <= generic::ring_max_columns(ring.schedule); columns += 8) {
            const std::int32_t t = columns / planes;
            if (!generic::ring_schedule_runs(ring.schedule, f.qtype, t)) continue;
            // An int8 tile of eight columns has two kernels, and the board's memory says which one
            // runs (RingLaunch::direct): a slow one hides the tile's own quantizer, a fast one not.
            for (const double share : {1.0 / 16, 16.0}) {
                DeviceClass board = own;
                board.facts.memory_share *= share;
                const ScopedDeviceClass substitute(board);
                for (const auto epilogue : {generic::Epilogue::Store, generic::Epilogue::SwiGlu}) {
                    const int rows     = epilogue == generic::Epilogue::SwiGlu ? 128 : 256;
                    const auto planned = generic::ring_launch(
                        ring.schedule, generic::codec_of(weight), k, rows, epilogue, t);
                    const auto made  = generic::route_resources(ring, weight, epilogue, t);
                    const int most   = generic::ring_registers(planned.codec, work, planned.tile);
                    const int each   = made ? (made->registers + 7) / 8 * 8 : 256;
                    const int beside = generic::ring_marks(planned.codec, work, planned.tile)
                                           ? generic::kRingCompanionRegisters
                                           : 0;
                    const int taken  = generic::ring_running_ctas(planned.codec, work, planned.tile,
                                                                  board_of_own) *
                                      planned.tile.threads() * each;
                    ++kernels;
                    if (made && made->registers <= most &&
                        taken + beside <= static_cast<int>(own.registers_per_sm)) {
                        continue;
                    }
                    std::cerr << f.name << " " << generic::route_name(ring) << " K=" << k
                              << " T=" << t << (planned.direct ? " own" : " launched") << ": "
                              << (made ? made->registers : 0) << " registers of " << most
                              << " a thread, " << taken << " of an SM's with " << beside
                              << " beside them\n";
                    ++failures;
                }
            }
        }
    }
    return failures;
}

// The int8 ring tile (Family::RingMma) cut at other places. A launch cuts its units evenly over the
// CTAs the board holds (ring_grid), so a substituted class of a few SMs of one CTA each moves the
// cuts: tiles left whole, cut once, and cut into CTAs of one unit. Each cut launches the CTAs it
// says, gives the same bytes twice (a tile's sums are added in K order, whichever CTA ended first)
// and in two, three and four output segments, and the whole tiles' outputs: to the bit of 16-bit
// activations, whose superblocks add up as integers, a neighbour of theirs of int8, where a cut
// groups the FP32 sum otherwise. With other kernels on every SM but one the CTAs run one after
// another, or as many at a time as that SM holds, and the grid still ends, on the same bytes: a CTA
// waits for ones that started before it alone. (Waiting for the next one, the tiles of which an SM
// holds one stop there.) A tile that quantizes its activation itself, in an arena with the signals
// for it, gives the bytes of the one that does not, takes no workspace and leaves the signals as it
// found them.
int check_ring_cuts(const Format& f, generic::Route ring, Op op, std::int32_t out_rows,
                    std::int32_t k, std::int32_t t, std::uint32_t seed) {
    const generic::Epilogue epilogue = gated(op)       ? generic::Epilogue::SwiGlu
                                       : op == Op::Add ? generic::Epilogue::AddResidual
                                                       : generic::Epilogue::Store;
    const Weight& weight =
        cached_weight(f.qtype, gated(op) ? 2 * out_rows : out_rows, k, seed).device->weight;
    const auto activation = make_linear_activation(k, t, seed + 3U, ActivationCompute::A8);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    std::vector<std::uint16_t> residual(static_cast<std::size_t>(out_rows) * t);
    {
        std::mt19937 rng(seed + 11U);
        std::uniform_real_distribution<float> u(-0.5F, 0.5F);
        for (auto& v : residual) v = f32_to_bf16(u(rng));
    }
    const auto planned =
        generic::ring_launch(ring.schedule, generic::codec_of(weight), k, out_rows, epilogue, t);
    const int units = planned.grid.tiles * planned.grid.steps;
    // The sums of the most CTAs, and a workspace with room for them.
    const std::size_t parts =
        static_cast<std::size_t>(units) * planned.tile.rows * planned.tile.columns * sizeof(float);
    const std::size_t scratch =
        parts + generic::ring_workspace_bytes(ring.schedule, generic::codec_of(weight), k, out_rows,
                                              epilogue, t);
    // The outputs [rows, T] of the call whose rows go to `segments` tensors, one after another;
    // none when it does not end while others hold the board (`crowded`).
    const auto run = [&](const std::vector<std::int32_t>& segments, bool crowded = false,
                         DeviceArena* own = nullptr) {
        Tensor tx(x.p, DType::BF16, {k, t});
        generic::Call call;
        call.x         = &tx;
        call.weight    = &weight;
        call.rows      = out_rows;
        call.up_offset = gated(op) ? out_rows : 0;
        call.gelu_gate = op == Op::GeGlu;
        call.relu2     = op == Op::Relu2;
        call.epilogue  = epilogue;
        call.segments  = static_cast<int>(segments.size());
        std::deque<DeviceBuffer> buffers;
        std::deque<Tensor> tensors;
        // Copies rows [begin, begin + n) of every token between the contiguous array and a segment.
        const auto each_token = [&](std::int32_t begin, std::int32_t n, const auto& copy) {
            for (std::int32_t token = 0; token < t; ++token) {
                copy(static_cast<std::ptrdiff_t>(token) * out_rows + begin,
                     static_cast<std::ptrdiff_t>(token) * n);
            }
        };
        std::int32_t begin = 0;
        for (std::size_t s = 0; s < segments.size(); ++s) {
            const std::int32_t n = segments[s];
            std::vector<std::uint16_t> part(static_cast<std::size_t>(n) * t);
            each_token(begin, n, [&](std::ptrdiff_t whole, std::ptrdiff_t own) {
                std::copy_n(residual.begin() + whole, n, part.begin() + own);
            });
            buffers.emplace_back(part.size() * 2);
            buffers.back().copy_from_host(part.data(), buffers.back().bytes);
            tensors.emplace_back(buffers.back().p, DType::BF16,
                                 std::initializer_list<std::int32_t>{n, t});
            call.out[s]          = &tensors.back();
            call.segment_rows[s] = n;
            begin += n;
        }
        DeviceArena workspace(scratch);
        const std::uint64_t demotions = generic::route_demotion_count();
        bool ended                    = true;
        {
            std::optional<SmHold> others;
            if (crowded) others.emplace(1);
            generic::run_route(ring, call, own != nullptr ? own : &workspace, nullptr);
            if (crowded) ended = SmHold::ends(nullptr, std::chrono::seconds(5));
        }
        cuda_check(cudaDeviceSynchronize(), "run");
        if (generic::route_demotion_count() != demotions) throw std::runtime_error("ring demoted");
        std::vector<std::uint16_t> out(residual.size());
        if (!ended) return std::vector<std::uint16_t>{};
        begin = 0;
        for (std::size_t s = 0; s < segments.size(); ++s) {
            const std::int32_t n = segments[s];
            const auto part      = download_bf16(buffers[s].p, static_cast<std::size_t>(n) * t);
            each_token(begin, n, [&](std::ptrdiff_t whole, std::ptrdiff_t own) {
                std::copy_n(part.begin() + own, n, out.begin() + whole);
            });
            begin += n;
        }
        return out;
    };
    int failures = 0;
    std::optional<DeviceArena> signalled;
    if (generic::ring_direct(planned.codec, planned.tile)) signalled.emplace(scratch, parts);
    std::vector<std::uint16_t> whole;

    // The boards: SMs of one CTA each, then one and two SMs of this board as it is, a slice of it
    // (its DRAM in the measure of its SMs). A call has as many CTAs as the board runs at once, each
    // asking for the shared memory that leaves room for those alone (ring_running_ctas), or, on a
    // slice, a whole number a tile (ring_best_ctas).
    struct Board {
        int sms;
        bool slice;
    };

    std::vector<Board> boards;
    for (const int ctas : {1, 2, 3, planned.grid.tiles + 1, units - 1, units}) {
        boards.push_back({ctas, false});
    }
    boards.push_back({1, true});
    boards.push_back({2, true});
    for (const Board& of : boards) {
        DeviceClass board = current_device_class();
        if (of.slice) {
            board.facts.memory_share *= static_cast<double>(of.sms) / board.sms;
        } else {
            board.smem_per_sm =
                static_cast<std::size_t>(generic::ring_shared_bytes(planned.codec, planned.tile)) +
                1024;
            // Without the memory's facts a tile that can quantizes its activation itself.
            board.facts = {};
        }
        board.sms = of.sms;
        const ScopedDeviceClass substitute(board);
        const generic::RingWork work   = generic::ring_work(generic::codec_of(weight));
        const generic::RingBoard taken = generic::ring_board(board);
        const int running = of.slice ? generic::ring_running_ctas(planned.codec, work, planned.tile,
                                                                  taken, planned.grid.tiles)
                                     : 1;
        const int most = std::min(units, of.sms * running);
        const int ctas =
            generic::ring_launch(ring.schedule, generic::codec_of(weight), k, out_rows, epilogue, t)
                .grid.ctas;
        if (ctas != most && !(of.slice && ctas < most && ctas % planned.grid.tiles == 0)) {
            std::cerr << f.name << " " << generic::route_name(ring) << ": " << ctas << " CTAs on "
                      << of.sms << " SMs, " << most << " at most\n";
            ++failures;
        }
        const std::string label = std::string(f.name) + " " + generic::route_name(ring) + " " +
                                  op_name(op) + " [" + std::to_string(out_rows) + "," +
                                  std::to_string(k) + "] T=" + std::to_string(t) + " on " +
                                  std::to_string(ctas) + " CTAs";
        const auto launched = generic::route_resources(ring, weight, epilogue, t);
        if (!launched || launched->grid_x != static_cast<unsigned>(ctas)) {
            std::cerr << label << ": launches " << (launched ? launched->grid_x : 0U) << "\n";
            ++failures;
        }
        // An SM of the board as it is holds the CTAs the law runs on it, or of a grid of fewer
        // its even share, no more and no fewer, by the kernel as it is built: its registers and
        // threads and the block's bytes, counted as the driver counts them (kernel_occupancy.h).
        if (of.slice && launched) {
            const int each = std::min(running, (ctas + of.sms - 1) / of.sms);
            const int held =
                resident_ctas_per_sm(board, {.registers             = launched->registers,
                                             .static_shared_bytes   = launched->static_smem,
                                             .threads               = launched->threads,
                                             .dynamic_shared_bytes  = launched->dynamic_smem,
                                             .dynamic_shared_opt_in = true});
            if (held != each) {
                std::cerr << label << ": an SM holds " << held << " CTAs of " << launched->registers
                          << " registers and " << launched->dynamic_smem << " bytes, it is to have "
                          << each << "\n";
                ++failures;
            }
            // The CTAs that run leave the registers of a kernel beside the tile where it has the
            // marks for one (ring_companion_registers): the driver gives a thread its registers in
            // whole eights.
            const int registers = running * launched->threads * ((launched->registers + 7) / 8 * 8);
            const int beside = generic::ring_companion_registers(planned.codec, work, planned.tile);
            if (registers > board.registers_per_sm - beside) {
                std::cerr << label << ": " << running << " CTAs of " << launched->registers
                          << " registers leave a kernel beside them "
                          << board.registers_per_sm - registers << " of an SM's\n";
                ++failures;
            }
            // Bytes past the tile's own (ring_block_bytes) keep one CTA more off the SM, not that
            // kernel (kRingCompanionBytes).
            const int own   = generic::ring_shared_bytes(planned.codec, planned.tile);
            const int bytes = static_cast<int>(launched->static_smem + launched->dynamic_smem);
            const int left  = static_cast<int>(board.smem_per_sm) - each * (bytes + 1024);
            if (bytes > own && left < generic::kRingCompanionBytes) {
                std::cerr << label << ": " << each << " CTAs of " << bytes
                          << " bytes of shared memory leave a kernel beside them " << left << "\n";
                ++failures;
            }
        }
        const auto got = run({out_rows});
        // The third and the fourth segment begin inside a warp's rows.
        const std::int32_t third = out_rows / 3;
        for (const std::vector<std::int32_t>& segments : {std::vector<std::int32_t>{out_rows},
                                                          {third, out_rows - third},
                                                          {third, 5, out_rows - third - 5},
                                                          {third, 5, 9, out_rows - third - 14}}) {
            if (run(segments) == got) continue;
            std::cerr << label << ": another run, of " << segments.size()
                      << " output segments, gives other bytes\n";
            ++failures;
        }
        if (const auto crowded = run({out_rows}, true); crowded != got) {
            std::cerr << label << (crowded.empty() ? ": stops" : ": gives other bytes")
                      << " while other kernels hold every SM but one\n";
            ++failures;
        }
        // The board decides whether an int8 tile that can quantizes its activation itself
        // (RingLaunch::direct); it takes nothing of the workspace then.
        const bool direct =
            generic::ring_launch(ring.schedule, generic::codec_of(weight), k, out_rows, epilogue, t)
                .direct;
        if (direct && (run({out_rows}, false, &*signalled) != got ||
                       run({out_rows}, true, &*signalled) != got || signalled->peak_used() != 0)) {
            std::cerr << label << ": quantizing its own activation gives other bytes\n";
            ++failures;
        }
        if (ctas == 1 && !of.slice) whole = got;
        float largest = 0.0F;
        for (const std::uint16_t v : whole) largest = std::max(largest, std::fabs(bf16_to_f32(v)));
        std::size_t off = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            const float a = bf16_to_f32(whole[i]), b = bf16_to_f32(got[i]);
            const float bound =
                std::ldexp(std::max(std::fabs(a), std::fabs(b)), -7) + std::ldexp(largest, -16);
            off += ring.schedule == generic::kRingExact ? got[i] != whole[i]
                                                        : !(std::fabs(a - b) <= bound);
        }
        if (off > 0) {
            std::cerr << label << ": " << off << " of " << got.size()
                      << " outputs are not the whole tiles'\n";
            ++failures;
        }
    }
    if (signalled) {
        std::vector<std::uint8_t> left(signalled->page().signal_bytes);
        cuda_check(
            cudaMemcpy(left.data(), signalled->page().signals, left.size(), cudaMemcpyDeviceToHost),
            "signals");
        if (std::any_of(left.begin(), left.end(), [](std::uint8_t b) { return b != 0xFF; })) {
            std::cerr << f.name << " " << generic::route_name(ring) << " " << op_name(op)
                      << " T=" << t << ": signals not set back\n";
            ++failures;
        }
    }
    return failures;
}

// The invariant route profile (--activations exact): every call through select_route, a single
// token included and whatever the policy allows, gives a token the bytes of the wide call.
int check_invariant_profile(const Format& f, Op op, std::int32_t out_rows, std::int32_t k,
                            std::uint32_t seed) {
    const std::int32_t wide   = 300;
    const std::int32_t rows_n = gated(op) ? 2 * out_rows : out_rows;
    const HostWeight host     = make_weight(f.qtype, rows_n, k, seed);
    DeviceWeight device       = upload_weight(host);
    const auto activation     = make_linear_activation(k, wide, seed + 3U, ActivationCompute::A16);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    const ops::LinearPolicy policy = f.qtype == QType::NVFP4 ? ops::LinearPolicy::AllowA4
                                     : generic::w4a8_supports(f.qtype) ? ops::LinearPolicy::AllowA8
                                                                       : ops::LinearPolicy::A16Only;
    const generic::Epilogue epilogue =
        gated(op) ? generic::Epilogue::SwiGlu : generic::Epilogue::Store;
    const std::size_t capacity = [&] {
        const ops::ScopedInvariantRoutes invariant(true);
        return generic::workspace_capacity_bytes({f.qtype, policy, out_rows, k, epilogue},
                                                 &device.weight, 1, wide);
    }();
    DeviceArena workspace(std::max<std::size_t>(capacity, 256));
    const auto run = [&](std::int32_t offset, std::int32_t t, DeviceArena* arena,
                         std::vector<std::uint16_t>& bits) {
        DeviceBuffer out(static_cast<std::size_t>(out_rows) * t * 2);
        cuda_check(cudaMemset(out.p, 0, out.bytes), "zero");
        Tensor tx(static_cast<std::uint16_t*>(x.p) + static_cast<std::size_t>(offset) * k,
                  DType::BF16, {k, t});
        Tensor tout(out.p, DType::BF16, {out_rows, t});
        generic::Call call;
        call.x               = &tx;
        call.weight          = &device.weight;
        call.rows            = out_rows;
        call.up_offset       = gated(op) ? out_rows : 0;
        call.gelu_gate       = op == Op::GeGlu;
        call.relu2           = op == Op::Relu2;
        call.epilogue        = epilogue;
        call.out[0]          = &tout;
        call.segment_rows[0] = out_rows;
        generic::run(call, policy, arena, nullptr);
        cuda_check(cudaDeviceSynchronize(), "run");
        bits = download_bf16(out.p, static_cast<std::size_t>(out_rows) * t);
    };
    int failures                  = 0;
    const std::uint64_t demotions = generic::route_demotion_count();
    // A caller without workspace (a drafter's q/k/v projection) as well: another kernel, one too.
    for (const auto& [prefill, arena] : {std::pair<bool, DeviceArena*>{false, &workspace},
                                         {true, &workspace},
                                         {false, nullptr},
                                         {true, nullptr}}) {
        const ops::ScopedPrefillRoutes profile(prefill);
        const ops::ScopedInvariantRoutes invariant(true);
        std::vector<std::uint16_t> reference;
        run(0, wide, arena, reference);
        const std::pair<std::int32_t, std::int32_t> windows[] = {
            {0, 1}, {7, 1}, {299, 1}, {0, 2}, {3, 4}, {0, 8}, {1, 9},
            {5, 16}, {0, 17}, {40, 33}, {0, 64}, {100, 200}, {283, 17}};
        for (const auto [offset, t] : windows) {
            std::vector<std::uint16_t> bits;
            run(offset, t, arena, bits);
            if (std::memcmp(bits.data(),
                            reference.data() + static_cast<std::size_t>(offset) * out_rows,
                            bits.size() * 2) != 0) {
                std::cerr << f.name << " " << op_name(op) << " K=" << k << " invariant profile"
                          << (prefill ? " (prefill)" : "")
                          << (arena != nullptr ? "" : " without workspace") << ": window " << offset
                          << "+" << t << " differs from the wide call\n";
                ++failures;
            }
        }
    }
    if (generic::route_demotion_count() != demotions) {
        std::cerr << f.name << " " << op_name(op) << " K=" << k
                  << " invariant profile: a call short of its workspace took another route\n";
        ++failures;
    }
    if (failures == 0) {
        std::cout << f.name << " " << op_name(op) << " [" << rows_n << "," << k
                  << "]: invariant profile, 13 windows x 4 byte-identical\n";
    }
    return failures;
}

// The NVFP4 tiled route of each class count against the register MMA with that K split: the same
// bytes for every epilogue, on a row range that starts inside a 128-row scale tile and is not a
// whole number of tiles, at widths from one token to several token tiles.
int check_nvfp4_tiled_order(const Format& f, Op op, std::int32_t k, std::uint32_t seed) {
    const std::int32_t weight_n  = 512;
    const std::int32_t row_begin = gated(op) ? 40 : 64;
    const std::int32_t rows      = 200;
    const std::int32_t up_offset = gated(op) ? 256 : 0;
    const std::int32_t wide      = 200;
    const HostWeight host        = make_weight(f.qtype, weight_n, k, seed);
    DeviceWeight device          = upload_weight(host);
    const auto activation = make_linear_activation(k, wide, seed + 5U, ActivationCompute::A16);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    std::vector<std::uint16_t> residual(static_cast<std::size_t>(rows) * wide);
    {
        std::mt19937 rng(seed + 13U);
        std::uniform_real_distribution<float> u(-0.5F, 0.5F);
        for (auto& v : residual) v = f32_to_bf16(u(rng));
    }
    const auto rmma_route = [](int warps_m, int warps_k, int m_tiles, int n_tiles) {
        for (int i = 0; i < generic::rmma_schedule_count(); ++i) {
            const auto s = generic::rmma_schedule_info(i);
            if (s.warps_m == warps_m && s.warps_k == warps_k && s.m_tiles == m_tiles &&
                s.n_tiles == n_tiles) {
                return generic::Route{generic::Family::RegisterMma, static_cast<std::uint8_t>(i)};
            }
        }
        throw std::logic_error("no such register MMA schedule");
    };
    const auto run = [&](generic::Route route, std::int32_t t, std::vector<std::uint16_t>& bits) {
        DeviceBuffer out(static_cast<std::size_t>(rows) * t * 2);
        out.copy_from_host(residual.data(), out.bytes);
        Tensor tx(x.p, DType::BF16, {k, t});
        Tensor tout(out.p, DType::BF16, {rows, t});
        generic::Call call;
        call.x               = &tx;
        call.weight          = &device.weight;
        call.row_begin       = row_begin;
        call.rows            = rows;
        call.up_offset       = up_offset;
        call.gelu_gate       = op == Op::GeGlu;
        call.relu2           = op == Op::Relu2;
        call.epilogue        = (op == Op::Linear || op == Op::Relu2) ? generic::Epilogue::Store
                               : op == Op::Add ? generic::Epilogue::AddResidual
                                               : generic::Epilogue::SwiGlu;
        call.out[0]          = &tout;
        call.segment_rows[0] = rows;
        generic::run_route(route, call, nullptr, nullptr);
        cuda_check(cudaDeviceSynchronize(), "run");
        bits = download_bf16(out.p, static_cast<std::size_t>(rows) * t);
    };
    int failures = 0;
    for (int i = 0; kNativeNvfp4 && i < generic::nvfp4_tiled_schedule_count(); ++i) {
        const generic::Route tiled{generic::Family::Nvfp4TiledMma, static_cast<std::uint8_t>(i)};
        const int classes = generic::nvfp4_tiled_schedule_info(i).classes;
        const generic::Route rmma =
            classes == 1 ? rmma_route(4, 1, 1, 8) : rmma_route(1, classes, 1, 4);
        for (const std::int32_t t : {1, 17, 64, 65, 200}) {
            std::vector<std::uint16_t> want, got;
            run(rmma, t, want);
            run(tiled, t, got);
            if (want != got) {
                std::cerr << f.name << " " << op_name(op) << " K=" << k << " route "
                          << generic::route_name(tiled) << " T=" << t << " differs from "
                          << generic::route_name(rmma) << '\n';
                ++failures;
            }
        }
    }
    if (failures == 0) {
        std::cout << f.name << " " << op_name(op) << " K=" << k << ": "
                  << generic::nvfp4_tiled_schedule_count()
                  << " tiled routes x 5 widths byte-identical to the register MMA\n";
    }
    return failures;
}

// A W4A4 call on rows that start and end inside the 128-row tiles of weight scales, its outputs in
// two segments split off the eight a store writes, against the call on every row: the same bytes.
int check_w4a4_row_range(const Format& f, Op op, std::int32_t k, std::uint32_t seed,
                         generic::Route route) {
    constexpr std::int32_t kRows = 512, kTokens = 300, kBegin = 100, kCount = 333, kSplit = 75;
    const HostWeight host = make_weight(f.qtype, gated(op) ? 2 * kRows : kRows, k, seed);
    DeviceWeight device   = upload_weight(host);
    const auto activation = make_linear_activation(k, kTokens, seed + 5U, ActivationCompute::A4);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    const auto residual = make_linear_activation(kRows, kTokens, seed + 7U, ActivationCompute::A16);
    DeviceArena workspace(generic::route_workspace_bytes(route, k, kTokens));
    const auto run = [&](std::int32_t begin, std::int32_t rows, std::int32_t split) {
        DeviceBuffer out(residual.size() * 2);
        out.copy_from_host(residual.data(), out.bytes);
        Tensor tx(x.p, DType::BF16, {k, kTokens});
        Tensor whole(out.p, DType::BF16, {kRows, kTokens});
        generic::Call call;
        call.x         = &tx;
        call.weight    = &device.weight;
        call.row_begin = begin;
        call.rows      = rows;
        call.up_offset = gated(op) ? kRows : 0;
        call.gelu_gate = op == Op::GeGlu;
        call.relu2     = op == Op::Relu2;
        call.epilogue  = gated(op)       ? generic::Epilogue::SwiGlu
                         : op == Op::Add ? generic::Epilogue::AddResidual
                                         : generic::Epilogue::Store;
        call.segments  = split < rows ? 2 : 1;
        for (int s = 0; s < call.segments; ++s) {
            call.out[s]            = &whole;
            call.out_row_offset[s] = begin + (s == 0 ? 0 : split);
            call.segment_rows[s]   = s == 0 ? std::min(split, rows) : rows - split;
        }
        generic::run_route(route, call, &workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "run");
        return download_bf16(out.p, residual.size());
    };
    auto want      = run(0, kRows, kRows);
    const auto got = run(kBegin, kCount, kSplit);
    for (std::size_t i = 0; i < want.size(); ++i) {
        const auto row = static_cast<std::int32_t>(i % kRows);
        if (row < kBegin || row >= kBegin + kCount) want[i] = residual[i];
    }
    if (want == got) return 0;
    std::cerr << "FAIL " << f.name << ' ' << op_name(op) << " K=" << k << ' '
              << generic::route_name(route) << ": rows " << kBegin << '+' << kCount
              << " differ from the call on every row\n";
    return 1;
}

} // namespace

// IQ3_XXS with its sign plane 4 bytes off an 8-byte boundary: route admission refuses the
// producer-warp tile (it reads the plane 8 bytes at a time), the picker takes a route that admits it
// tile (on a grid that fills the GPU), and a producer-warp route named anyway runs that classic
// tile; every one of them writes the bytes of the aligned weight on the producer-warp tile. A
// build without the producer-warp ring (sm_75) compares with the classic tile on the aligned plane
// and forces no producer route.
int check_w4a8_misaligned_signs(const Format& f) {
    const std::int32_t n = 136, k = 1280, t = 200;
    const HostWeight host = make_weight(f.qtype, n, k, 81U);
    DeviceWeight device   = upload_weight(host);
    const std::size_t high_bytes =
        static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 256) * 32U;
    DeviceBuffer shifted(high_bytes + 16);
    auto* high = static_cast<std::uint8_t*>(shifted.p) + 4; // cudaMalloc: 256-byte aligned
    cuda_check(cudaMemcpy(high, device.weight.qhigh, high_bytes, cudaMemcpyDeviceToDevice),
               "shift the sign plane");
    Weight moved = device.weight;
    moved.qhigh  = high;

    generic::Route ws{generic::Family::W4a8Mma, 0}, classic{generic::Family::W4a8Mma, 0};
    for (int i = 0; i < generic::w4a8_schedule_count(); ++i) {
        const auto s = generic::w4a8_schedule_info(i);
        if (s.block_m == 128 && s.block_n == 64) {
            (s.producers > 0 ? ws : classic).schedule = static_cast<std::uint8_t>(i);
        }
    }
    const auto policy = ops::LinearPolicy::AllowA8;
    int failures      = 0;
    const auto expect = [&](bool ok, const char* what) {
        if (!ok) {
            std::cerr << f.name << " misaligned sign plane: " << what << "\n";
            ++failures;
        }
    };
    // The producer-warp tile exists only where its ring fits (not in the sm_75 build).
    if (generic::w4a8_fits(ws.schedule, f.qtype)) {
        expect(generic::route_admits(ws, device.weight, policy), "aligned weight refused");
    }
    expect(!generic::route_admits(ws, moved, policy), "misaligned weight admitted");
    expect(generic::route_admits(classic, moved, policy), "classic 128x64 refused");
    // The pick at a row count whose 128-token grid gives every SM a CTA (at 136 rows the grid's
    // 6 CTAs take 64x64 on any GPU); the weight's sign plane is what it judges. The problem's
    // rows need not match the uploaded weight's: admission reads the weight's planes only.
    const std::int32_t pick_rows = static_cast<std::int32_t>(64 * device_class().sms);
    const generic::Problem problem{f.qtype, policy, pick_rows, k, generic::Epilogue::Store};
    const generic::Route picked = generic::heuristic_route(problem, moved, t, false);
    expect(generic::route_admits(picked, moved, policy), "the picker takes a route that refuses it");
    std::cout << f.name << " misaligned sign plane: picked " << generic::route_name(picked) << std::endl;
    expect(!(picked == ws) || !generic::w4a8_fits(ws.schedule, f.qtype),
           "the picker takes the producer-warp tile");

    const auto activation = make_linear_activation(k, t, 83U, ActivationCompute::A8);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    DeviceArena workspace(std::max<std::size_t>(
        generic::route_workspace_bytes(generic::Route{generic::Family::W4a8Mma, 0}, k, t), 256));
    const auto run = [&](generic::Route route, const Weight& weight) {
        DeviceBuffer out(static_cast<std::size_t>(n) * t * 2);
        cuda_check(cudaMemset(out.p, 0, out.bytes), "zero");
        Tensor tx(x.p, DType::BF16, {k, t});
        Tensor tout(out.p, DType::BF16, {n, t});
        generic::Call call;
        call.x               = &tx;
        call.weight          = &weight;
        call.rows            = n;
        call.epilogue        = generic::Epilogue::Store;
        call.out[0]          = &tout;
        call.segment_rows[0] = n;
        generic::run_route(route, call, &workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "run");
        return download_bf16(out.p, static_cast<std::size_t>(n) * t);
    };
    const bool ring      = generic::w4a8_fits(ws.schedule, f.qtype);
    const auto aligned   = ring ? ws : classic;
    const auto reference = run(aligned, device.weight);
    // A W4A8 pick writes the bytes of every W4A8 tile; another family its own on the aligned plane.
    const bool picked_w4a8 = picked.family == generic::Family::W4a8Mma;
    expect(run(picked, moved) == (picked_w4a8 ? reference : run(picked, device.weight)),
           "the picked route writes other bytes");
    if (ring) {
        expect(run(ws, moved) == reference, "a forced producer-warp route writes other bytes");
    }
    if (failures == 0) {
        std::cout << f.name << " misaligned sign plane: " << generic::route_name(picked)
                  << ", byte-identical to " << generic::route_name(aligned)
                  << " on the aligned plane\n";
    }
    return failures;
}

// A q8_1 block of large activations (SwiGLU outputs reach thousands) sums past fp16's range: its
// (scale, sum) halves must stay finite, or every format whose dot reads the sum (a minimum or an
// offset: Q4_1, Q5_1, Q2_K, Q4_K, Q5_K) turns the token's whole output into NaN.
int check_mmq_outlier_block(const Format& f) {
    const std::int32_t n = 128;
    const std::int32_t k = 512;
    const std::int32_t t = 8;
    const generic::Route mmq{generic::Family::GgmlMmq, 0};
    Weight weight = cached_weight(f.qtype, n, k, 5U).device->weight;
    if (!generic::route_admits(mmq, weight, ops::LinearPolicy::AllowA8)) {
        std::cout << f.name << " ggml_mmq outlier block: not admitted on this device\n";
        return 0;
    }
    std::vector<std::uint16_t> activation(static_cast<std::size_t>(k) * t);
    std::mt19937 rng(41U);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    for (auto& v : activation) { v = f32_to_bf16(u(rng)); }
    // Token 3: one block of 32 values at 4000, a sum of 128000 (fp16 ends at 65504).
    for (std::int32_t j = 64; j < 96; ++j) {
        activation[static_cast<std::size_t>(3) * k + j] = f32_to_bf16(4000.0F);
    }
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    DeviceBuffer out(static_cast<std::size_t>(n) * t * 2);
    Tensor tx(x.p, DType::BF16, {k, t});
    Tensor tout(out.p, DType::BF16, {n, t});
    DeviceArena workspace(std::max<std::size_t>({generic::route_workspace_bytes(mmq, k, t),
                                                 generic::ggml_mmq_workspace_bytes(k, n, t), 256}));
    generic::Call call;
    call.x                        = &tx;
    call.weight                   = &weight;
    call.rows                     = n;
    call.epilogue                 = generic::Epilogue::Store;
    call.out[0]                   = &tout;
    call.segment_rows[0]          = n;
    const std::uint64_t fallbacks = generic::ggml_mmq_fallback_count();
    try {
        generic::run_route(mmq, call, &workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "outlier run");
    } catch (const std::exception& e) {
        std::cerr << f.name << " ggml_mmq outlier block: unexpected exception: " << e.what()
                  << '\n';
        return 1;
    }
    if (generic::ggml_mmq_fallback_count() != fallbacks) {
        std::cerr << f.name << " ggml_mmq outlier block: ran A16, not ggml_mmq\n";
        return 1;
    }
    int non_finite = 0;
    float largest  = 0.0F;
    for (const std::uint16_t bits : download_bf16(out.p, static_cast<std::size_t>(n) * t)) {
        if ((bits & 0x7f80U) == 0x7f80U) {
            ++non_finite;
        } else {
            largest = std::max(largest, std::fabs(bf16_to_f32(bits)));
        }
    }
    std::cout << f.name << " ggml_mmq outlier block: max |y| " << largest << ", non-finite "
              << non_finite << "\n";
    if (non_finite != 0) {
        std::cerr << f.name << " ggml_mmq: a q8_1 block summing past fp16 made " << non_finite
                  << " non-finite outputs\n";
        return 1;
    }
    return 0;
}

// ggml's matrix kernel on Q4_K / Q5_K where the offset term carries the product: centred weights
// (m = sc and dmin = 7.5 d, so w = d sc (q - 7.5)) against activation blocks of one outlier (60)
// among values of 2 +- 1, as a layer's input with a few large channels. The codes' dot and the
// offset term are then both large and only their difference is the product, so both must see the
// int8 activation: the oracle is the FP64 product of the independently decoded weights and the
// activation quantized per 32 values (quantize_a8). With the block sum of the raw values (ggml's own
// quantizer) the quantization noise of the dot stayed in the product.
int check_mmq_code_sums(const Format& f) {
    const std::int32_t n = 256, k = 2048, t = 64;
    const generic::Route mmq{generic::Family::GgmlMmq, 0};
    HostWeight host               = make_weight(f.qtype, n, k, 61U);
    const std::size_t block_bytes = f.qtype == QType::GGML_Q4_K ? 144 : 176;
    auto& bytes                   = host.packed.payload;
    for (std::size_t b = 0; b + block_bytes <= bytes.size(); b += block_bytes) {
        // The 12 scale bytes after d and dmin: m_j = sc_j for every sub-block.
        std::uint8_t* sc = bytes.data() + b + 4;
        for (int j = 0; j < 4; ++j) { sc[4 + j] = sc[j]; }
        for (int j = 8; j < 12; ++j) { sc[j] = static_cast<std::uint8_t>((sc[j] & 0x0FU) * 0x11U); }
        const float d = quantized_weight::detail::f16_to_f32(quantized_weight::detail::load_u16_le(bytes, b));
        quantized_weight::detail::store_u16_le(bytes, b + 2,
                                               quantized_weight::detail::f32_to_f16(
                                                   (f.qtype == QType::GGML_Q4_K ? 7.5F : 15.5F) * d));
    }
    DeviceWeight device = upload_weight(host);
    const Weight& weight = device.weight;
    const auto policy    = ops::LinearPolicy::AllowA8;
    if (!generic::route_admits(mmq, weight, policy)) {
        std::cout << f.name << " ggml_mmq code sums: not admitted on this device\n";
        return 0;
    }
    std::vector<std::uint16_t> activation(static_cast<std::size_t>(k) * t);
    std::mt19937 rng(67U);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    for (std::size_t i = 0; i < activation.size(); ++i) {
        activation[i] = f32_to_bf16(i % 32 == 5 ? 60.0F : 2.0F + u(rng));
    }
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    DeviceArena workspace(std::max<std::size_t>({generic::route_workspace_bytes(mmq, k, t),
                                                 generic::ggml_mmq_workspace_bytes(k, n, t), 256}));
    const auto run = [&](generic::Route route) {
        DeviceBuffer out(static_cast<std::size_t>(n) * t * 2);
        Tensor tx(x.p, DType::BF16, {k, t});
        Tensor tout(out.p, DType::BF16, {n, t});
        generic::Call call;
        call.x               = &tx;
        call.weight          = &weight;
        call.rows            = n;
        call.epilogue        = generic::Epilogue::Store;
        call.out[0]          = &tout;
        call.segment_rows[0] = n;
        workspace.reset();
        generic::run_route(route, call, &workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "code-sum run");
        return download_bf16(out.p, static_cast<std::size_t>(n) * t);
    };
    const std::uint64_t fallbacks = generic::ggml_mmq_fallback_count();
    const auto got                = run(mmq);
    if (generic::ggml_mmq_fallback_count() != fallbacks) {
        std::cerr << f.name << " ggml_mmq code sums: ran A16, not ggml_mmq\n";
        return 1;
    }
    std::vector<std::int32_t> rows(static_cast<std::size_t>(n));
    for (std::int32_t i = 0; i < n; ++i) { rows[static_cast<std::size_t>(i)] = i; }
    const std::vector<float> w = weight_rows(host, rows);
    std::vector<float> xq(activation.size());
    for (std::size_t i = 0; i < xq.size(); ++i) { xq[i] = bf16_to_f32(activation[i]); }
    quantize_a8(xq, k);
    std::vector<double> oracle(static_cast<std::size_t>(n) * t);
    cpu_linear_gemm_fp64(w.data(), xq.data(), oracle.data(), n, k, t);
    double err = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double a = bf16_to_f32(got[i]);
        err += (a - oracle[i]) * (a - oracle[i]);
        norm += oracle[i] * oracle[i];
    }
    const double rel = std::sqrt(err / norm);
    std::cout << f.name << " ggml_mmq code sums: rel_l2 to the int8 activation's FP64 oracle " << rel
              << "\n";
    if (!(rel < kMmqCodeSumAgreement)) {
        std::cerr << f.name << " ggml_mmq on centred weights: rel_l2 " << rel << " to the oracle (at most "
                  << kMmqCodeSumAgreement << ")\n";
        return 1;
    }
    return 0;
}

// NVFP4 under a policy that allows A8 but not A4 (a W4A16 checkpoint under --activations int8):
// the generic W4A8 from 17 tokens on every build under the prefill profile, under the speed profile
// (a verify of 17 columns or more) past its 32-token tile or where the BF16 MMA is emulated
// (route_authorities.cpp w4a8_speed_narrow_tile, #1253), or what the ranking takes for a verify it
// scores (relative_selector.h), the tiled route there without tensor mma.sync (Volta:
// volta_tiled_route), decode and verify widths below 17 unchanged; the same weight
// under AllowA4 (it carries its activation divisor) keeps W4A4 where the build has it and is never
// W4A8's there, nor is it without a divisor (A16 then, as before). Through the public entry points
// the shapes the native NVFP4 plans own (sm_120a: linear 1024x2816, linear_add 5120x6144,
// linear_swiglu 34816x5120) leave their plans for it inside a prefill only: the call quantizes x
// into the W4A8 planes of the workspace the capacity query sized, and answers against the oracle of
// the int8 x; outside one (a verify of 17 columns or more) the plan runs and reads no planes.
int check_nvfp4_a8_routes() {
    int failures          = 0;
    const Format& nvfp4   = format_of(QType::NVFP4);
    const auto a8         = ops::LinearPolicy::AllowA8;
    const auto a4         = ops::LinearPolicy::AllowA4;
    const HostWeight host = make_weight(QType::NVFP4, 384, 1024, 43U);
    const DeviceWeight dw = upload_weight(host);
    Weight no_divisor              = dw.weight;
    no_divisor.input_scale_divisor = 0.0F;
    const generic::Problem p8{QType::NVFP4, a8, 384, 1024, generic::Epilogue::Store};
    const generic::Problem p4{QType::NVFP4, a4, 384, 1024, generic::Epilogue::Store};
    for (const std::int32_t t : {1, 4, 16, 17, 32, 33, 64, 200}) {
        const auto speed         = generic::select_answer(p8, dw.weight, t, false);
        const generic::Route r8  = speed.route;
        const bool ranked        = speed.evidence.source == "relative";
        const generic::Route r8p = generic::select_route(p8, dw.weight, t, true);
        const generic::Route r4  = generic::select_route(p4, dw.weight, t, false);
        const generic::Route r0  = generic::select_route(p4, no_divisor, t, false);
        // Volta's fixed route of each profile: the speed profile's from 17 tokens (NVFP4 at 17..32
        // the HMMA kernel), and the prefill profile's, the tiled one, which a narrower call takes
        // too (ops::prefill_route_tokens).
        const auto fixed =
            t >= 17 ? generic::volta_fixed_route(p8, dw.weight, t, true) : std::nullopt;
        const auto fixed_prefill =
            generic::volta_fixed_route(p8, dw.weight, std::max(t, 17), false);
        const bool tiled = fixed_prefill.has_value();
        const bool wide  = t >= 17 && !tiled;
        // A speed-profile call leaves W4A8's 32-token tile (T <= 32) where the BF16 MMA is
        // native (#1253).
        const bool speed_w4a8 =
            wide && (t > 32 || !ninferno::device_class().features.mma_bf16_native);
        // A prompt's is the wide tile's where FP16 products have FP16 sums (decision 446).
        const auto prompt = generic::wide_refusal(0, dw.weight) == generic::ScheduleRefusal::None
                                ? generic::Family::WideMma
                                : generic::Family::W4a8Mma;
        const ops::ScopedPrefillRoutes prefill(true);
        if ((!ranked && (r8.family == generic::Family::W4a8Mma) != speed_w4a8) ||
            (!tiled && r8p.family != prompt) ||
            (tiled &&
             ((fixed.has_value() && !ranked && !(r8 == *fixed)) || !(r8p == *fixed_prefill))) ||
            generic::owned_prefill_w4a8(dw.weight, a8, t) == tiled) {
            std::cerr << "nvfp4 A8 T=" << t << ": speed " << generic::route_name(r8) << ", prefill "
                      << generic::route_name(r8p) << "\n";
            ++failures;
        }
        if (kNativeNvfp4 && (r4.family == generic::Family::W4a8Mma ||
                             generic::owned_prefill_w4a8(dw.weight, a4, t) ||
                             (wide && r4.family != generic::Family::W4a4Mma))) {
            std::cerr << "nvfp4 A4 T=" << t << ": " << generic::route_name(r4) << "\n";
            ++failures;
        }
        if (kNativeNvfp4 &&
            (r0.family == generic::Family::W4a8Mma || r0.family == generic::Family::W4a4Mma ||
             generic::owned_prefill_w4a8(no_divisor, a4, t))) {
            std::cerr << "nvfp4 A4 without divisor T=" << t << ": " << generic::route_name(r0)
                      << "\n";
            ++failures;
        }
    }
    {
        const ops::ScopedPrefillRoutes speed(false);
        if (generic::owned_prefill_w4a8(dw.weight, a8, 64)) {
            std::cerr << "nvfp4 A8: owned_prefill_w4a8 outside a prefill\n";
            ++failures;
        }
    }
    for (int i = 0; kNativeNvfp4 && i < generic::w4a8_schedule_count(); ++i) {
        const generic::Route r{generic::Family::W4a8Mma, static_cast<std::uint8_t>(i)};
        if (generic::route_admits(r, dw.weight, a4) || generic::route_admits(r, no_divisor, a4)) {
            std::cerr << "nvfp4 A4: admitted to " << generic::route_name(r) << "\n";
            ++failures;
        }
    }
    if (!kNativeNvfp4) return failures;

    struct Owned {
        Op op;
        std::int32_t n, k;
    };

    for (const Owned o : {Owned{Op::Linear, 1024, 2816}, Owned{Op::Add, 5120, 6144},
                          Owned{Op::SwiGlu, 17408, 5120}}) {
        const std::int32_t rows = gated(o.op) ? 2 * o.n : o.n;
        for (const auto& [t, in_prefill] :
             {std::pair{16, true}, std::pair{17, true}, std::pair{64, true}, std::pair{17, false},
              std::pair{33, false}}) {
            const ops::ScopedPrefillRoutes profile(in_prefill);
            const bool expect_generic = in_prefill;
            if (expect_generic) {
                failures +=
                    check_case(nvfp4, o.op, o.n, o.k, t, a8, 47U, nullptr, ActivationCompute::A8);
            }
            const Weight& w       = cached_weight(QType::NVFP4, rows, o.k, 47U).device->weight;
            const auto activation = make_linear_activation(o.k, t, 53U, ActivationCompute::A16);
            DeviceBuffer x(activation.size() * 2);
            x.copy_from_host(activation.data(), x.bytes);
            DeviceBuffer out(static_cast<std::size_t>(o.n) * t * 2);
            out.fill(0); // settles before the launch
            Tensor tx(x.p, DType::BF16, {o.k, t});
            Tensor tout(out.p, DType::BF16, {o.n, t});
            const std::size_t capacity =
                o.op == Op::Linear
                    ? ops::linear_workspace_capacity_bytes(QType::NVFP4, o.n, o.k, a8, t, t)
                : o.op == Op::Add
                    ? ops::linear_add_workspace_capacity_bytes(QType::NVFP4, o.n, o.k, a8, t, t)
                    : ops::linear_swiglu_workspace_capacity_bytes(QType::NVFP4, rows, o.k, a8, t,
                                                                  t);
            DeviceArena workspace(std::max<std::size_t>(capacity, 256));
            if (o.op == Op::Linear) {
                ops::linear(tx, w, tout, a8, workspace, nullptr);
            } else if (o.op == Op::Add) {
                ops::linear_add(tx, w, tout, a8, workspace, nullptr);
            } else {
                ops::linear_swiglu(tx, w, tout, a8, workspace, nullptr);
            }
            cuda_check(cudaDeviceSynchronize(), "nvfp4 A8 owned shape");
            // The generic path's call takes exactly its route's planes, the wide tile's or W4A8's;
            // the plan none (linear, linear_add) or its projected gate/up plane (linear_swiglu past
            // 16 columns).
            const bool on_wide = generic::wide_refusal(0, w) == generic::ScheduleRefusal::None;
            const generic::Epilogue epilogue = gated(o.op)       ? generic::Epilogue::SwiGlu
                                               : o.op == Op::Add ? generic::Epilogue::AddResidual
                                                                 : generic::Epilogue::Store;
            const std::size_t planes =
                !on_wide ? generic::route_workspace_bytes(
                               generic::Route{generic::Family::W4a8Mma, 0}, o.k, t)
                : generic::fp4_pairs_take(generic::WeightCodec::Nvfp4, epilogue, o.n)
                    ? generic::fp4_pair_workspace_bytes(o.k, t)
                    : generic::wide_workspace_bytes(o.k, o.n, epilogue, t);
            const bool took_generic = workspace.peak_used() == planes;
            if (took_generic != expect_generic) {
                std::cerr << "nvfp4 A8 " << op_name(o.op) << " [" << rows << "," << o.k
                          << "] T=" << t << (in_prefill ? " prefill" : " speed")
                          << ": workspace use " << workspace.peak_used()
                          << " against the route's planes' " << planes << "\n";
                ++failures;
            }
        }
    }
    if (failures == 0) {
        std::cout << "nvfp4 A8 (no A4): the generic path in a prefill, the native plans elsewhere; "
                     "A4 keeps "
                     "W4A4 (A16 without a divisor)\n";
    }
    return failures;
}

// A prefill call of a block-scaled FP8 weight under AllowA8 on a chip with the E4M3 MMA, and of a
// row-scaled one under AllowA4 where W4A4 runs, takes the FP8 tile (generic_fp8_block.cu, #1254;
// generic_fp8_row.cu): its output against the same call under A16Only (the register MMA on the
// decoded codes) is within the E4M3 activation's rounding, every output is written, and the route
// ran (fp8_block_a8_call_count). Outside the prefill profile, and on a chip without the MMA, the
// call keeps the A16 route. Under a prefill pin
// (`pin`): A16 keeps the A16 route; a family this format has no kernel of leaves the call to the
// tile, and the pin ledger notes the band as one that pin could not take, the A16 route the one it
// could. `two_terms`: a row-scaled weight under a policy of 16 bits, whose activations are two E4M3
// rows that hold the BF16 value itself (decision 441).
int check_fp8_a8(QType qtype, Op op, std::int32_t out_rows, std::int32_t k, std::int32_t t,
                 bool in_prefill, std::uint32_t seed,
                 ninferno::PrefillRoute pin = ninferno::PrefillRoute::Auto,
                 bool two_terms             = false) {
    const ops::ScopedPrefillRoutes prefill(in_prefill);

    struct PinScope {
        explicit PinScope(ninferno::PrefillRoute p) {
            ops::RoutePins pins;
            pins.prefill = p;
            ops::set_route_pins(pins);
        }

        ~PinScope() { ops::set_route_pins(ops::RoutePins{}); }

        PinScope(const PinScope&)            = delete;
        PinScope& operator=(const PinScope&) = delete;
    } const pin_scope(pin);

    const std::int32_t rows_n        = gated(op) ? 2 * out_rows : out_rows;
    const HostWeight host            = make_weight(qtype, rows_n, k, seed);
    DeviceWeight device              = upload_weight(host);
    const generic::Epilogue epilogue = gated(op)       ? generic::Epilogue::SwiGlu
                                       : op == Op::Add ? generic::Epilogue::AddResidual
                                                       : generic::Epilogue::Store;
    // Each (token, 128-value block) its own magnitude, 2^-4 .. 2^4: a token scale or K block
    // read at the wrong index moves the output by far more than the E4M3 rounding.
    auto activation = make_linear_activation(k, t, seed + 3U, ActivationCompute::A16);
    {
        std::mt19937 rng(seed + 5U);
        std::uniform_int_distribution<int> e(-4, 4);
        for (std::int32_t tok = 0; tok < t; ++tok) {
            for (std::int32_t blk = 0; blk < k / 128; ++blk) {
                const float m = std::ldexp(1.0F, e(rng));
                for (std::int32_t c = 0; c < 128; ++c) {
                    auto& v = activation[static_cast<std::size_t>(tok) * k + blk * 128 + c];
                    v       = f32_to_bf16(bf16_to_f32(v) * m);
                }
            }
        }
    }
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    std::vector<std::uint16_t> residual(static_cast<std::size_t>(out_rows) * t);
    {
        std::mt19937 rng(seed + 11U);
        std::uniform_real_distribution<float> u(-0.5F, 0.5F);
        for (auto& v : residual) v = f32_to_bf16(u(rng));
    }
    const std::string label = std::string(format_of(qtype).name) + " A8 " + op_name(op) + " [" +
                              std::to_string(rows_n) + "," + std::to_string(k) +
                              "] T=" + std::to_string(t) + (in_prefill ? " prefill" : " speed") +
                              (pin == ninferno::PrefillRoute::Auto ? "" : " pinned") +
                              (two_terms ? " two terms" : "");
    const auto run = [&](ops::LinearPolicy policy, std::vector<std::uint16_t>& bits) {
        DeviceBuffer out(residual.size() * 2);
        if (op == Op::Add) {
            out.copy_from_host(residual.data(), out.bytes);
        } else {
            cuda_check(cudaMemset(out.p, 0xff, out.bytes), "poison");
        }
        const generic::Problem problem{qtype, policy, out_rows, k, epilogue};
        DeviceArena workspace(std::max<std::size_t>(
            generic::workspace_capacity_bytes(problem, &device.weight, t, t), 256));
        Tensor tx(x.p, DType::BF16, {k, t});
        Tensor tout(out.p, DType::BF16, {out_rows, t});
        generic::Call call;
        call.x               = &tx;
        call.weight          = &device.weight;
        call.rows            = out_rows;
        call.up_offset       = gated(op) ? out_rows : 0;
        call.epilogue        = epilogue;
        call.out[0]          = &tout;
        call.segment_rows[0] = out_rows;
        generic::run(call, policy, &workspace, nullptr);
        cuda_check(cudaDeviceSynchronize(), "run");
        bits = download_bf16(out.p, residual.size());
    };
    std::vector<std::uint16_t> a16, a8;
    {
        // A prompt's call of a row-scaled weight is the tile's under this policy too.
        const ops::ScopedPrefillRoutes speed(in_prefill && !generic::fp8_row_scaled(qtype));
        run(ops::LinearPolicy::A16Only, a16);
    }
    ops::clear_route_pin_ledger();
    const std::uint64_t before = generic::fp8_block_a8_call_count();
    // A weight with a multiplier a row takes it where the policy and the board run W4A4.
    const auto policy = two_terms                        ? ops::LinearPolicy::A16Only
                        : generic::fp8_row_scaled(qtype) ? ops::LinearPolicy::AllowA4
                                                         : ops::LinearPolicy::AllowA8;
    run(policy, a8);
    const bool took   = generic::fp8_block_a8_call_count() != before;
    const bool expect = (!generic::fp8_row_scaled(qtype) ||
                         generic::fp8_row_terms(policy) == (two_terms ? 2 : 1)) &&
                        in_prefill && t >= generic::kPrefillBandMinTokens &&
                        current_device_class().features.mma_fp8 &&
                        pin != ninferno::PrefillRoute::A16;
    int failures = 0;
    if (took != expect) {
        std::cerr << label << ": FP8 tile " << (took ? "ran" : "did not run") << ", expected "
                  << (expect ? "to run" : "not to") << "\n";
        ++failures;
    }
    if (took && pin != ninferno::PrefillRoute::Auto) {
        const ops::PinBand band = ops::route_pin_ledger().prefill;
        if (!band.seen || band.took || band.could != ops::family_bit(ninferno::PrefillRoute::A16)) {
            std::cerr << label << ": pin ledger seen " << band.seen << " took " << band.took
                      << " could " << band.could << ", expected a band the pin could not take\n";
            ++failures;
        }
    }
    double peak = 0.0, worst = 0.0, sq_ref = 0.0, sq_diff = 0.0;
    for (std::size_t i = 0; i < a16.size(); ++i) {
        if (a8[i] == 0xffffU) {
            std::cerr << label << ": output " << i << " not written\n";
            return failures + 1;
        }
        const double r = bf16_to_f32(a16[i]);
        const double d = bf16_to_f32(a8[i]) - r;
        peak           = std::max(peak, std::fabs(r));
        worst          = std::max(worst, std::fabs(d));
        sq_ref += r * r;
        sq_diff += d * d;
    }
    // E4M3 keeps 3 mantissa bits: an activation value is off by up to 1/16 of itself, a sum of K
    // products by a few percent of its size (A16 itself rounds the codes' BF16 products).
    const double rel_rms = sq_ref > 0.0 ? std::sqrt(sq_diff / sq_ref) : 0.0;
    // SwiGLU adds the gate's and the up's errors and SiLU's slope: 0.05 * sqrt(2) there (a numpy
    // model of the fixture: Store 2.6 % mean, SwiGLU 3.6 % mean, 4.9 % worst of 300 draws).
    // Two terms are the BF16 value: a few outputs fall on the other side of their rounding.
    const double bound = two_terms ? 0.0005 : op == Op::SwiGlu ? 0.07 : 0.05;
    if (two_terms) std::cout << label << ": relative rms " << rel_rms << "\n";
    if (!std::isfinite(worst) || rel_rms > bound || worst > (two_terms ? 0.008 : 0.2) * peak) {
        std::cerr << label << ": A8 vs A16 relative rms " << rel_rms << ", largest difference "
                  << worst << " of peak " << peak << "\n";
        ++failures;
    }
    return failures;
}

// Prompt calls of a row-scaled FP8 weight that its tile of two terms cannot take, each on the
// 16-bit route --prefill-route a16 names: a workspace too small, none, and gate rows that end
// inside a tile.
int check_fp8_pair_stand_ins(QType qtype) {
    constexpr std::int32_t kK = 1024, kTokens = 75;
    const auto activation = make_linear_activation(kK, kTokens, 431U, ActivationCompute::A16);
    DeviceBuffer x(activation.size() * 2);
    x.copy_from_host(activation.data(), x.bytes);
    int failures = 0;
    for (const bool gate : {false, true}) {
        const std::int32_t rows = gate ? 2600 : 2688;
        const Weight& weight =
            cached_weight(qtype, gate ? 2 * rows : rows, kK, 433U).device->weight;
        const auto run = [&](std::optional<std::size_t> room) {
            Tensor tx(x.p, DType::BF16, {kK, kTokens});
            DeviceBuffer out(static_cast<std::size_t>(rows) * kTokens * 2);
            Tensor tout(out.p, DType::BF16, {rows, kTokens});
            generic::Call call = generic::store_call(tx, weight, tout);
            if (gate) {
                call.rows = call.segment_rows[0] = call.up_offset = rows;
                call.epilogue                                     = generic::Epilogue::SwiGlu;
            }
            DeviceArena workspace(room.value_or(256));
            const ops::ScopedPrefillRoutes prefill(true);
            generic::run(call, ops::LinearPolicy::A16Only, room ? &workspace : nullptr, nullptr);
            cuda_check(cudaDeviceSynchronize(), "run");
            return download_bf16(out.p, static_cast<std::size_t>(rows) * kTokens);
        };
        ops::RoutePins pins;
        pins.prefill = ninferno::PrefillRoute::A16;
        ops::set_route_pins(pins);
        const auto pinned = run(256);
        ops::set_route_pins(ops::RoutePins{});
        const std::size_t whole = generic::workspace_capacity_bytes(
            {qtype, ops::LinearPolicy::A16Only, rows, kK,
             gate ? generic::Epilogue::SwiGlu : generic::Epilogue::Store},
            &weight, kTokens, kTokens);
        std::vector<std::optional<std::size_t>> rooms = {std::size_t{256}, std::nullopt};
        if (gate) rooms.push_back(std::max<std::size_t>(whole, 256)); // the rows alone refuse it
        for (const auto& room : rooms) {
            if (run(room) == pinned) continue;
            std::cerr << format_of(qtype).name << (gate ? " gate" : "") << " with "
                      << (room ? std::to_string(*room) + " bytes" : std::string("no workspace"))
                      << ": not the 16-bit route's bytes\n";
            ++failures;
        }
    }
    return failures;
}

int main() {
    if (!cuda_available()) {
        std::cout << "CUDA unavailable; skipping generic linear test\n";
        return 77;
    }
    if (const char* v = std::getenv("NINFERNO_TEST_FORMATS"); v != nullptr) {
        int matched = 0;
        for (const Format& f : kFormats) matched += on_build(f) ? 1 : 0;
        std::cout << "generic linear: NINFERNO_TEST_FORMATS=" << v << " (" << matched
                  << " format(s) on this build)\n";
        if (matched == 0) {
            std::cerr << "generic linear: NINFERNO_TEST_FORMATS matches no format\n";
            return 1;
        }
    }
    // The group-sums plane is off by default (#709's A/B); its checks below run it (#619). The
    // switch is process-wide, so the plane is on for this whole binary: the default-off path is
    // the other binaries' (the selector goldens, the route and description tests), and
    // ninferno_group_sums_test checks the default before it turns the plane on.
    ops::detail::generic::set_group_sums_plane_enabled(true);
    int failures = 0;
    std::mt19937 rng(20260924U);

    // A prepared activation serves a call only made by its rule from the very x the call reads, at
    // its stride and extent (#308): another source (a column-gathered x), stride, K or T is not it.
    {
        namespace g = ops::detail::generic;
        int x_storage = 0, gathered = 0, bytes = 0;
        const g::PreparedActivation p{.representation = g::PreparedRepresentation::GgmlQ8_1,
                                      .data           = &bytes,
                                      .source         = &x_storage,
                                      .ldx            = 4096,
                                      .k              = 4096,
                                      .tokens         = 3};
        const auto serves = [&](const g::PreparedActivation* q, const void* x, int ldx, int k, int t) {
            return g::prepared_serves(q, g::PreparedRepresentation::GgmlQ8_1, x, ldx, k, t);
        };
        g::PreparedActivation no_data = p;
        no_data.data                  = nullptr;
        const bool ok = serves(&p, &x_storage, 4096, 4096, 3) && !serves(nullptr, &x_storage, 4096, 4096, 3) &&
                        !serves(&no_data, &x_storage, 4096, 4096, 3) &&
                        !serves(&p, &gathered, 4096, 4096, 3) && !serves(&p, &x_storage, 4104, 4096, 3) &&
                        !serves(&p, &x_storage, 4096, 2048, 3) && !serves(&p, &x_storage, 4096, 4096, 2) &&
                        !serves(&p, &x_storage, 4096, 4096, 4);
        if (!ok) {
            std::cerr << "generic linear: a prepared activation serves a call it was not made for\n";
            ++failures;
        }
    }

    // 0. The wide-load Q6_K's choice (rmma_wide_rule) on the boards' facts: DRAM bytes per SM
    // cycle and compute capability; as many CTAs and as much local memory as the plain kernel.
    {
        namespace g = ops::detail::generic;

        struct Board {
            const char* name;
            double bytes;
            int cc;
            bool wide;
        };

        const Board boards[] = {{"RTX 4090", 3.1, 89, true},     {"RTX 4070 Ti", 3.2, 89, true},
                                {"RTX 5090", 4.4, 120, true},    {"RTX 5070 Ti", 5.2, 120, true},
                                {"RTX 2080 Ti", 5.9, 75, false}, {"RTX 3060", 7.2, 86, false},
                                {"Tesla V100", 3.4, 70, false},  {"facts unknown", 0.0, 89, false}};
        for (const Board& b : boards) {
            if (g::rmma_wide_rule(b.bytes, b.cc, true, 0, 0) != b.wide) {
                std::cerr << "rmma_wide_rule: " << b.name << " expected " << b.wide << "\n";
                ++failures;
            }
        }
        // Occupancy lost (rmma_variant_occupancy_rule), or a spill the plain kernel lacks: plain,
        // on any board.
        if (g::rmma_wide_rule(3.1, 89, false, 0, 0) || g::rmma_wide_rule(3.1, 89, true, 64, 0)) {
            std::cerr << "rmma_wide_rule: took the wide kernel at lower occupancy or a spill\n";
            ++failures;
        }
        if (!g::rmma_wide_rule(3.1, 89, true, 16, 16) || !g::rmma_wide_rule(3.1, 89, true, 8, 0) ||
            g::rmma_wide_rule(3.1, 89, true, 160, 0)) {
            std::cerr << "rmma_wide_rule: refused a spill within the slack or took a large one\n";
            ++failures;
        }
    }

    // 0b. A variant kernel's occupancy (rmma_variant_occupancy_rule): fewer resident CTAs per SM
    // than the plain kernel's cost only where the call's grid takes another wave at them.
    {
        namespace g = ops::detail::generic;

        struct Case {
            std::int64_t grid;
            int sms;
            int variant;
            int plain;
            bool kept;
        };

        const Case cases[] = {
            {256, 70, 4, 4, true},    // as many CTAs: always
            {256, 70, 3, 4, false},   // 70 SMs, 256 CTAs: one wave at 4 (280), two at 3 (210)
            {192, 70, 3, 4, true},    // 192 CTAs: one wave at either
            {600, 70, 3, 4, true},    // three waves at either (280 and 210 a wave)
            {768, 70, 3, 4, false},   // three waves at 4, four at 3
            {1088, 128, 2, 3, false}, // 128 SMs, 1088 CTAs: three waves at 3, five at 2
            {60, 68, 1, 2, true},     // fewer CTAs than SMs: one wave at either
            {80, 68, 1, 2, false},    // 80 CTAs on 68 SMs: two waves at 1, one at 2
            {80, 68, 0, 2, false},    // the variant fits no CTA
            {80, 68, 2, 0, false},    // counts unknown
            {80, 0, 2, 2, false},     // SMs unknown
        };
        for (const Case& c : cases) {
            if (g::rmma_variant_occupancy_rule(c.grid, c.sms, c.variant, c.plain) != c.kept) {
                std::cerr << "rmma_variant_occupancy_rule: grid " << c.grid << " on " << c.sms
                          << " SMs at " << c.variant << " against " << c.plain << " expected "
                          << c.kept << "\n";
                ++failures;
            }
        }
    }

    // 1. Public entry points at random and curated awkward shapes, every format and op.
    for (const Format& f : kFormats) {
        if (!on_build(f)) continue;
        std::vector<std::pair<std::int32_t, std::int32_t>> shapes;
        if (f.qtype == QType::NVFP4) {
            // Any N (200, 1000, 72: a last 128-row scale tile the rows do not fill, as a vocabulary
            // of 202048 rows ends); K whole 64-value tiles.
            shapes = {{128, 64}, {384, 1088}, {1152, 960}, {256, 3840}, {200, 1088}, {1000, 960},
                      {72, 256}};
            for (int i = 0; i < 3; ++i) {
                shapes.push_back({128 * static_cast<std::int32_t>(1 + rng() % 12),
                                  64 * static_cast<std::int32_t>(1 + rng() % 40)});
                shapes.push_back({static_cast<std::int32_t>(1 + rng() % 1500),
                                  64 * static_cast<std::int32_t>(1 + rng() % 40)});
            }
        } else if (f.qtype == QType::MXFP4) {
            // Any N; K a whole number of 32-value exponent groups (2880: gpt-oss's hidden).
            shapes = {{7, 32}, {24, 96}, {100, 2880}, {333, 1056}, {1, 64}, {1000, 160}};
            for (int i = 0; i < 3; ++i) {
                shapes.push_back({static_cast<std::int32_t>(1 + rng() % 1500),
                                  32 * static_cast<std::int32_t>(1 + rng() % 100)});
            }
        } else if (ggml_block32(f.qtype)) {
            // Any N; K whole 32-value blocks (5376: Gemma 4 31B's hidden; 1856: Nemotron-H's
            // expert FFN). 96, 1056, 2880 and 1856 end in a part step: blocks read block by block.
            shapes = {{7, 128}, {24, 96}, {100, 1024}, {333, 1056}, {1, 128}, {40, 2880},
                      {64, 5376}, {48, 1856}, {5, 32}};
            for (int i = 0; i < 3; ++i) {
                shapes.push_back({static_cast<std::int32_t>(1 + rng() % 1500),
                                  32 * static_cast<std::int32_t>(1 + rng() % 128)});
            }
        } else if (ggml_kquant(f.qtype)) {
            // Any N; K whole 256-value superblocks (1024: Qwen3.5-0.8B's hidden, 3584 its FFN).
            shapes = {{7, 256}, {24, 512}, {100, 1024}, {333, 1280}, {1, 256}, {40, 3584}};
            for (int i = 0; i < 3; ++i) {
                shapes.push_back({static_cast<std::int32_t>(1 + rng() % 1500),
                                  256 * static_cast<std::int32_t>(1 + rng() % 16)});
            }
        } else if (u4_zp_group(f.qtype)) {
            // Any N; K a whole number of groups (2560, 9728: Qwen3-4B's projections; 3840: Gemma 4
            // 12B's hidden; G32/G64 also K that the tiled route's 64-value tiles do not divide).
            const auto g = static_cast<std::int32_t>(u4_zp_group(f.qtype));
            shapes = {{7, 128}, {24, 256}, {100, 2560}, {333, 1152}, {1, 128}, {1000, 384},
                      {40, 9728}, {17, 3840}};
            if (g < 128) shapes.push_back({65, g == 32 ? 96 : 192});
            if (g == 32) shapes.push_back({9, 32});
            for (int i = 0; i < 3; ++i) {
                shapes.push_back({static_cast<std::int32_t>(1 + rng() % 1500),
                                  g * static_cast<std::int32_t>(1 + rng() % (3840 / g))});
            }
        } else {
            shapes = {{7, 40}, {24, 200}, {100, 1000}, {136, 1152}, {1, 64}, {1000, 72}, {333, 3072}};
            for (int i = 0; i < 4; ++i) {
                shapes.push_back({static_cast<std::int32_t>(1 + rng() % 1500),
                                  static_cast<std::int32_t>(8 + 8 * (rng() % 400))});
            }
            shapes.push_back({64, 100}); // K the register MMA cannot tile: scalar fallback
        }
        for (const auto& [n, k] : shapes) {
            for (const std::int32_t t : {1, 3, 8, 13, 17, 40, 130}) {
                for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                    failures += check_case(f, op, n, k, t, ops::LinearPolicy::A16Only,
                                           static_cast<std::uint32_t>(n * 131 + k * 7), nullptr,
                                           ActivationCompute::A16);
                }
            }
        }
    }

    // 2. NVFP4 W4A4 through the public entry points (AllowA4, T >= 17 takes it).
    const Format& nvfp4 = format_of(QType::NVFP4);
    std::vector<std::pair<std::int32_t, std::int32_t>> w4a4_shapes;
    if (kNativeNvfp4) {
        w4a4_shapes = {{384, 1088}, {1152, 960}, {256, 3840}, {200, 1088}, {40, 64}};
    }
    for (const auto& [n, k] : w4a4_shapes) {
        for (const std::int32_t t : {1, 16, 17, 64, 200}) {
            for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                failures += check_case(nvfp4, op, n, k, t, ops::LinearPolicy::AllowA4, 17U + t,
                                       nullptr,
                                       t >= 17 ? ActivationCompute::A4 : ActivationCompute::A16);
            }
        }
    }
    // 1c. A drafter's A16Only projection takes A8 exactly where R8 verifies an eight-token block
    // of its format (Q8 on every chip); another recorded policy stays.
    for (const Format& f : kFormats) {
        if (!on_build(f)) continue;
        const Weight w   = cached_weight(f.qtype, 333, 2560, 29U).device->weight;
        // The drafter lift is Q8's alone (linear.cpp drafter_linear_policy).
        const bool block             = f.qtype == QType::Q8_G32_FP16 && generic::r8_takes_block(w);
        const ops::LinearPolicy want = block ? ops::LinearPolicy::AllowA8 : ops::LinearPolicy::A16Only;
        if (ops::drafter_linear_policy(w, ops::LinearPolicy::A16Only, ops::DrafterOp::Linear) != want ||
            ops::drafter_linear_policy(w, ops::LinearPolicy::AllowA4, ops::DrafterOp::Linear) !=
                ops::LinearPolicy::AllowA4 ||
            (f.qtype == QType::Q8_G32_FP16 && !block)) {
            std::cout << "FAIL " << f.name << " drafter_linear_policy" << std::endl;
            ++failures;
        }
    }
    // A Q8 shape the table of the op that runs it owns keeps its A16 kernels, since that
    // dispatcher sends only its one-token calls to R8; the segmented projection reads no table.
    // Gemma 4 31B DFlash's 5376 x 10752 (plain table), the Qwen DFlash down 2048 x 6144 (fused
    // add table only: lifted through plain linear), unowned shapes.
    for (const auto& [n, k] : std::initializer_list<std::pair<std::int32_t, std::int32_t>>{
             {5376, 10752}, {2048, 6144}, {4096, 4096}, {333, 2560}}) {
        const Weight w   = cached_weight(QType::Q8_G32_FP16, n, k, 31U).device->weight;
        const bool block = generic::r8_takes_block(w);
        const auto want  = [&](bool owned) {
            return !owned && block ? ops::LinearPolicy::AllowA8 : ops::LinearPolicy::A16Only;
        };
        const auto got = [&](ops::DrafterOp op) {
            return ops::drafter_linear_policy(w, ops::LinearPolicy::A16Only, op);
        };
        if (got(ops::DrafterOp::Linear) !=
                want(ops::detail::linear_shape_registered(QType::Q8_G32_FP16, n, k)) ||
            got(ops::DrafterOp::LinearAdd) != want(ops::detail::q8_linear_add_registered(n, k)) ||
            got(ops::DrafterOp::LinearSwiGlu) !=
                want(ops::detail::q8_linear_swiglu_registered(n, k)) ||
            got(ops::DrafterOp::Generic) != want(false) ||
            (n == 5376 && got(ops::DrafterOp::Linear) != ops::LinearPolicy::A16Only)) {
            std::cout << "FAIL Q8 " << n << " x " << k << " drafter_linear_policy" << std::endl;
            ++failures;
        }
    }

    // 2a. NVFP4 with A8 allowed and A4 not: W4A8 from 17 tokens, W4A4 kept under AllowA4.
    if (on_build(nvfp4)) failures += check_nvfp4_a8_routes();

    // 2b. W4A8 through the public entry points (AllowA8, T >= 17 takes it; K w4a8_k_admits: whole
    // tiles, or whole 32-value blocks for those formats, 2112 and 2880 among them), and R8
    // for the formats with an R8 codec at decode widths (kR8DecodeTokens) when the activation
    // fits the CTA, and at verify widths (r8_verify_widest) for r8_verify_takes formats. R8 needs
    // K only in whole load groups (r8_k_values): 2112 (Gemma 4 26B's dense down projection) and
    // 2880 (gpt-oss's hidden) take it where the layout allows them.
    // A format with an R8 codec alone (Q3_K) stays A16 from 17 tokens.
    for (const Format& f : kFormats) {
        if (!on_build(f)) continue;
        const bool w4a8 = generic::w4a8_supports(f.qtype);
        const bool r8   = generic::r8_supports(f.qtype);
        if (!w4a8 && !r8) continue;
        for (const auto& [n, k] : std::vector<std::pair<std::int32_t, std::int32_t>>{
                 {200, 1280}, {333, 2560}, {64, 5376}, {40, 12288}, {176, 2112}, {96, 2880}}) {
            if (k % f.k_multiple != 0) continue;
            const bool w4a8_k = w4a8 && generic::w4a8_k_admits(f.qtype, k);
            const bool r8_k   = r8 && k % generic::r8_k_values(f.qtype) == 0;
            for (const std::int32_t t : {1, 2, 3, 4, 8, 9, 16, 17, 64, 200}) {
                for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                    // The verify widths ask about the matrix itself (a gated op's weight holds
                    // both halves): a small Q4_0 one keeps A16 where the BF16 MMA is native.
                    const std::int64_t weight_rows = gated(op) ? 2 * n : n;
                    const bool verify              = t >= 2 && t <= generic::r8_verify_widest(f.qtype) &&
                                        generic::r8_verify_takes_shape(f.qtype, weight_rows, k);
                    const bool a8 =
                        (w4a8_k && t >= 17) ||
                        (r8_k &&
                         ((t <= generic::kR8DecodeTokens && generic::r8_fits(f.qtype, k, t)) ||
                          verify));
                    failures += check_case(f, op, n, k, t, ops::LinearPolicy::AllowA8,
                                           static_cast<std::uint32_t>(19U + t + k),
                                           nullptr,
                                           a8 ? ActivationCompute::A8 : ActivationCompute::A16);
                }
            }
        }
        // ggml's matrix kernel at a K of an odd number of 256-value steps (Gemma 4 31B 5376, 26B
        // 2816), forced: the quantizer's last CTA covers half a 512-value group.
        {
            const generic::Route mmq{generic::Family::GgmlMmq, 0};
            for (const std::int32_t k : {2816, 5376}) {
                if (k % f.k_multiple != 0) continue;
                const Weight probe = cached_weight(f.qtype, 128, k, 23U).device->weight;
                if (!generic::route_admits(mmq, probe, ops::LinearPolicy::AllowA8)) continue;
                for (const std::int32_t t : {9, 16, 33}) {
                    failures += check_case(f, Op::Linear, 128, k, t, ops::LinearPolicy::AllowA8,
                                           23U, &mmq, ActivationCompute::A8);
                }
            }
        }
        // Every R8 schedule, every epilogue, every token-slot width; then a token's bytes do not
        // depend on T.
        for (int i = 0; r8 && i < generic::r8_schedule_count(); ++i) {
            const generic::Route r{generic::Family::R8Mma, static_cast<std::uint8_t>(i)};
            for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                for (const std::int32_t t : {1, 2, 3, 4}) {
                    failures += check_case(f, op, 333, 2560, t, ops::LinearPolicy::AllowA8,
                                           13U + i, &r, ActivationCompute::A8);
                }
            }
            failures += check_r8_invariance(f, Op::Linear, 136, 2560, r, 67U);
            failures += check_r8_invariance(f, Op::SwiGlu, 136, 2560, r, 71U);
            if (2112 % f.k_multiple == 0 && 2112 % generic::r8_k_values(f.qtype) == 0) {
                failures += check_r8_invariance(f, Op::Linear, 176, 2112, r, 73U);
            }
        }
        if (r8) {
            failures += check_r8_schedules_agree(f, Op::Linear, 141, 12288, 89U);
            failures += check_r8_schedules_agree(f, Op::Add, 141, 5376, 93U);
            failures += check_r8_schedules_agree(f, Op::SwiGlu, 141, 5376, 97U);
        }
        // The automatic W4A8 pick on a grid of 128-token tiles that fills the GPU (T = 1024, 1536
        // rows: 96 CTAs of 128x128, the RTX 4090's 3/4-of-the-SMs threshold, 192 for SwiGLU):
        // where the RTX 4090 takes Q4_K's 128x128 tile (w4a8_wide_q4k) and every format's 128-token
        // tile runs the token-major grid, through the public entry points against the oracle.
        // The pick's own bounds follow the device's SM count: at T = 1024 (8 token tiles) the
        // smallest row count whose CTAs reach 3/4 of the SMs takes 128x128, one 128-row block
        // fewer does not (the RTX 4090's 1536 and 1408; an 80-SM RTX 4080 SUPER's 1024 and 896).
        const auto wide_rows = [](bool under) {
            const std::int64_t sms    = device_class().sms;
            const std::int64_t blocks = (3 * sms + 31) / 32 - (under ? 1 : 0);
            return static_cast<std::int32_t>(128 * std::max<std::int64_t>(blocks, 1));
        };
        // A 16-block row crosses the single-CTA boundary at token 17.
        if (w4a8 && f.qtype == QType::GGML_Q4_K && generic::w4a8_fits(0, f.qtype)) {
            const ops::ScopedPrefillRoutes prefill;
            const generic::Route route{generic::Family::W4a8Mma, 0};
            for (const int tokens : {16, 17}) {
                failures += check_case(f, Op::Linear, 256, 512, tokens, ops::LinearPolicy::AllowA8,
                                       193U, &route, ActivationCompute::A8);
            }
        }
        if (w4a8) {
            const auto& d  = device_class();
            const bool ada = d.major == 8 && d.minor == 9;
            for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                failures += check_case(f, op, 1536, 256, 1024, ops::LinearPolicy::AllowA8, 29U,
                                       nullptr, ActivationCompute::A8);
            }
            if (ada && f.qtype == QType::GGML_Q4_K) {
                const HostWeight host = make_weight(f.qtype, 1536, 256, 29U);
                DeviceWeight dw       = upload_weight(host);
                const generic::Route wide{generic::Family::W4a8Mma, 2}; // 128x128
                for (const auto epi : {generic::Epilogue::Store, generic::Epilogue::AddResidual,
                                       generic::Epilogue::SwiGlu}) {
                    const auto a8 = ops::LinearPolicy::AllowA8;
                    // 1536 rows at T = 1024 (96 CTAs on the RTX 4090) take it; 256 rows at
                    // T = 200 (4) do not.
                    const generic::Problem p{f.qtype, a8, wide_rows(false), 256, epi};
                    const generic::Route big = generic::w4a8_route(p, dw.weight, 1024).value();
                    const generic::Problem small{f.qtype, a8, 256, 256, epi};
                    const generic::Route few = generic::w4a8_route(small, dw.weight, 200).value();
                    if (!(big == wide) || few == wide) {
                        std::cerr << "q4k W4A8 pick: " << generic::route_name(big) << " at "
                                  << wide_rows(false) << " x T 1024, " << generic::route_name(few)
                                  << " at 256 x T 200\n";
                        ++failures;
                    }
                }
                std::cout << "q4k W4A8 pick on sm_89 (" << d.sms << " SMs): 128x128 from "
                          << wide_rows(false) / 16 << " CTAs, not below\n";
            }
        }
        // Pick only (the W4A8 rule a device without clocks runs, w4a8_route; the cost model's picks
        // are the selector golden test's), at the bounds of the sm_89
        // gates: Q4_0 takes the producer-warp 128x64 tile (5) on sm_89 from 5376 x 5376 and from
        // 128 tokens, on Ampere (sm_80/86) at every shape from 128 tokens, and 64x64
        // (4) below either bound and on every other GPU; Q4_K one 128-row
        // block under the device's 3/4-of-the-SMs grid at T = 1024 (1408 rows, 88 CTAs, on the
        // RTX 4090) does not take 128x128 (2).
        if (w4a8 && (f.qtype == QType::GGML_Q4_0 || f.qtype == QType::GGML_Q4_K)) {
            const auto& d  = device_class();
            const bool ada    = d.major == 8 && d.minor == 9;
            const bool ampere = d.major == 8 && d.minor < 9;
            const auto a8     = ops::LinearPolicy::AllowA8;
            const auto pick = [&](std::int32_t n, std::int32_t k, std::int32_t t,
                                  generic::Epilogue epi) {
                const DeviceWeight dw = upload_weight(make_weight(f.qtype, n, k, 31U));
                return generic::w4a8_route(generic::Problem{f.qtype, a8, n, k, epi}, dw.weight, t)
                    .value();
            };
            const auto expect = [&](bool ok, const char* what, generic::Route got) {
                if (ok) return;
                std::cerr << f.name << " W4A8 pick " << what << ": " << generic::route_name(got)
                          << "\n";
                ++failures;
            };
            const generic::Route ws{generic::Family::W4a8Mma, 5};
            const generic::Route small{generic::Family::W4a8Mma, 4};
            const generic::Route wide{generic::Family::W4a8Mma, 2};
            if (f.qtype == QType::GGML_Q4_0) {
                for (const auto epi : {generic::Epilogue::Store, generic::Epilogue::AddResidual,
                                       generic::Epilogue::SwiGlu}) {
                    const generic::Route at = pick(5376, 5376, 1024, epi);
                    expect(at == (ada || ampere ? ws : small), "5376 x 5376, T 1024", at);
                    const generic::Route short_k = pick(5376, 2816, 1024, epi);
                    expect(short_k == (ampere ? ws : small), "5376 x 2816, T 1024", short_k);
                    const generic::Route few_rows = pick(2816, 5376, 1024, epi);
                    expect(few_rows == (ampere ? ws : small), "2816 x 5376, T 1024", few_rows);
                    const generic::Route narrow = pick(5376, 5376, 127, epi);
                    expect(narrow == small, "5376 x 5376, T 127", narrow);
                }
            } else {
                const generic::Route under =
                    pick(wide_rows(true), 256, 1024, generic::Epilogue::Store);
                expect(!(under == wide), "one block under 3/4 of the SMs, T 1024", under);
            }
            std::cout << f.name << " W4A8 pick bounds checked" << (ada ? " on sm_89" : "")
                      << "\n";
        }
        // Every W4A8 schedule this build's shared memory holds, every epilogue.
        for (int i = 0; w4a8 && i < generic::w4a8_schedule_count(); ++i) {
            if (!generic::w4a8_fits(i, f.qtype)) continue;
            const generic::Route r{generic::Family::W4a8Mma, static_cast<std::uint8_t>(i)};
            for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                for (const std::int32_t t : {1, 37, 200}) {
                    failures += check_case(f, op, 200, 1280, t, ops::LinearPolicy::AllowA8,
                                           11U + i, &r, ActivationCompute::A8);
                }
            }
        }
    }

    // 2b'. I8 (Q4 / Q5 / Q6 G64, one activation scale per 64 values): every schedule, every epilogue, a row
    // count that is no tile multiple and T across tile edges, against the oracle of x quantized
    // per 64; and every token byte-identical across schedules, call widths and starts.
    for (const Format& f : kFormats) {
        const bool g64 = f.qtype == QType::Q4_G64_FP16 || f.qtype == QType::Q5_G64_FP16 ||
                         f.qtype == QType::Q6_G64_FP16;
        if (!on_build(f) || !g64 || !ninferno::device_class().features.mma_bf16_native) {
            continue;
        }
        std::vector<generic::Route> i8;
        for (int i = 0; i < generic::i8_schedule_count(); ++i) {
            if (generic::i8_fits(i, f.qtype)) {
                i8.push_back({generic::Family::I8Mma, static_cast<std::uint8_t>(i)});
            }
        }
        // A wide row, a partial slab and one complete scale group at the tail.
        if (!i8.empty() && f.qtype == QType::Q4_G64_FP16) {
            failures += check_case(f, Op::Linear, 64, 12288, 257, ops::LinearPolicy::AllowA8, 177U,
                                   &i8.front(), ActivationCompute::A8);
        }
        for (const generic::Route& r : i8) {
            for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                for (const std::int32_t t : {17, 200, 300}) {
                    failures += check_case(f, op, 200, 1536, t, ops::LinearPolicy::AllowA8,
                                           91U + r.schedule, &r, ActivationCompute::A8);
                }
            }
        }
        for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
            failures += check_invariance(f, op, 136, 1536, ops::LinearPolicy::AllowA8, 97U, &i8);
        }
    }

    // 2c. The per-GPU R8 decode entries name compiled schedules of formats with an R8 codec at
    // problems R8 takes at T = 1 (whose schedules agree byte for byte, above), one table per GPU
    // class id and one entry per problem in it.
    std::set<std::string_view> gpus;
    for (const generic::R8DecodeTable& table : generic::kR8DecodeTables) {
        if (!gpus.insert(table.gpu).second) {
            std::cerr << "R8 decode tables: two for " << table.gpu << "\n";
            ++failures;
        }
        std::set<std::tuple<int, int, std::int32_t, std::int32_t>> problems;
        for (const generic::R8DecodeEntry& e : table.entries) {
            if (!problems
                     .insert({static_cast<int>(e.qtype), static_cast<int>(e.epilogue), e.n, e.k})
                     .second) {
                std::cerr << "R8 decode table " << table.gpu << ": two entries for n=" << e.n
                          << " k=" << e.k << "\n";
                ++failures;
            }
            bool compiled = false;
            for (int i = 0; i < generic::r8_schedule_count(); ++i) {
                const auto s = generic::r8_schedule_info(i);
                compiled     = compiled || (s.warps == e.warps && s.rows == e.rows);
            }
            if (!compiled || !generic::r8_supports(e.qtype) || (e.k % 128) != 0 ||
                !generic::r8_fits(e.qtype, e.k, 1) ||
                (e.epilogue != generic::Epilogue::Store && e.epilogue != generic::Epilogue::SwiGlu)) {
                std::cerr << "R8 decode table " << table.gpu << ": bad entry n=" << e.n
                          << " k=" << e.k << "\n";
                ++failures;
            }
        }
    }

    // 2c. ggml's matrix kernel (Family::GgmlMmq) for the formats it reads, every epilogue, at
    // decode, verify and prefill widths, under the A8 allowance against the unquantized oracle.
    {
        const generic::Route mmq{generic::Family::GgmlMmq, 0};
        for (const Format& f : kFormats) {
            if (!on_build(f)) continue;
            if (!generic::ggml_mmq_format(f.qtype)) continue;
            for (const auto& [n, k] : std::vector<std::pair<std::int32_t, std::int32_t>>{
                     {128, 512}, {384, 2560}, {640, 5120}}) {
                if (!generic::route_admits(mmq, cached_weight(f.qtype, n, k, 5U).device->weight,
                                           ops::LinearPolicy::AllowA8)) {
                    std::cout << f.name << " ggml_mmq: not admitted on this device\n";
                    break;
                }
                // 600: a prefill call in two slices of the route's 512 tokens, the second short.
                for (const std::int32_t t : {1, 2, 4, 5, 8, 16, 17, 24, 64, 130, 600}) {
                    for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                        failures += check_case(f, op, n, k, t, ops::LinearPolicy::AllowA8,
                                               static_cast<std::uint32_t>(29U + t + k), &mmq,
                                               ActivationCompute::A8);
                    }
                }
            }
        }
    }

    // 2d. ggml's vector kernel (Family::GgmlVec) likewise at 1..8 tokens.
    {
        const generic::Route vec{generic::Family::GgmlVec, 0};
        for (const Format& f : kFormats) {
            if (!on_build(f)) continue;
            if (!generic::ggml_vec_format(f.qtype)) continue;
            std::vector<std::pair<std::int32_t, std::int32_t>> shapes{
                {128, 512}, {200, 2560}, {640, 5120}};
            // K 2880 (gpt-oss): whole blocks of the 32-value formats, the slice loop's tail.
            if (ggml_block_values(f.qtype) < 256) shapes.push_back({96, 2880});
            for (const auto& [n, k] : shapes) {
                if (!generic::route_admits(vec, cached_weight(f.qtype, n, k, 5U).device->weight,
                                           ops::LinearPolicy::AllowA8)) {
                    std::cout << f.name << " ggml_vec: not admitted\n";
                    break;
                }
                for (const std::int32_t t : {1, 2, 3, 4, 5, 8}) {
                    for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                        failures += check_case(f, op, n, k, t, ops::LinearPolicy::AllowA8,
                                               static_cast<std::uint32_t>(31U + t + k), &vec,
                                               ActivationCompute::A8);
                    }
                }
            }
        }
    }

    // 2d'. The vector family's few-row MMA tile (Route{GgmlVec, 1}, #1162) on the same cases where
    // it admits them (sm_80 on, Q4_K / Q5_K / Q6_K): 200 rows leave a 16-row CTA its first 8 rows
    // (the second 8, r1, dead), 196 rows only 4 of them (r0 dead from lane group 4 on, r1 dead),
    // and 196 output rows a gated CTA of 4 of its 8.
    {
        const generic::Route mma{generic::Family::GgmlVec, 1};
        for (const Format& f : kFormats) {
            if (!on_build(f)) continue;
            if (!generic::route_admits(mma, cached_weight(f.qtype, 128, 512, 5U).device->weight,
                                       ops::LinearPolicy::AllowA8)) {
                continue;
            }
            for (const auto& [n, k] : std::vector<std::pair<std::int32_t, std::int32_t>>{
                     {128, 512}, {200, 2560}, {196, 2560}, {640, 5120}}) {
                for (const std::int32_t t : {1, 2, 3, 4, 5, 6, 7, 8}) {
                    for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                        failures += check_case(f, op, n, k, t, ops::LinearPolicy::AllowA8,
                                               static_cast<std::uint32_t>(37U + t + k), &mma,
                                               ActivationCompute::A8);
                    }
                }
            }
        }
    }

    // 2d''. The few-row MMA tile against the dp4a kernel on the same calls, T 1-8 (#1189): 200
    // rows leave the last 16-row CTA half full, 196 rows the last CTA part full in both forms (4 of
    // 16 rows, 4 of a gated CTA's 8); K 2560 and 5120 several superblocks a warp. Where the tile is
    // compiled, the device has the native bf16 MMA and a format the tile reads (Q4_K, Q5_K, Q6_K)
    // is selected, some call must be compared: a change that makes route_admits refuse them all
    // would otherwise pass silently.
    {
        int compared = 0, tile_formats = 0;
        for (const Format& f : kFormats) {
            if (!on_build(f) || !generic::ggml_vec_format(f.qtype)) continue;
            tile_formats += f.qtype == QType::GGML_Q4_K || f.qtype == QType::GGML_Q5_K ||
                            f.qtype == QType::GGML_Q6_K;
            for (const auto& [n, k] :
                 std::vector<std::pair<std::int32_t, std::int32_t>>{{200, 2560}, {196, 5120}}) {
                for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                    failures +=
                        check_routes_agree(f, op, n, k, 43U + static_cast<std::uint32_t>(k),
                                           {generic::Family::GgmlVec, 0},
                                           {generic::Family::GgmlVec, 1}, 8, 1.0F, compared);
                }
            }
        }
        const bool tile_built = NINFERNO_BUILD_ARCH == 0 || NINFERNO_BUILD_ARCH >= 80;
        if (tile_built && tile_formats > 0 && ninferno::device_class().features.mma_bf16_native &&
            compared == 0) {
            std::cerr
                << "ggml_vec.mma: no call compared with ggml_vec on a native bf16 MMA device\n";
            ++failures;
        }
        std::cout << "ggml_vec.mma against ggml_vec: " << compared << " calls compared\n";
    }

    // 2e. The ring tile (Family::RingMma) for the formats it has a codec of, against the oracle:
    // its int8 schedules on W4A8's int8 activation, the 16-bit one in A16. Every width of tile,
    // whole and short of its last columns, and a call of three passes; rows that fill no tile, K of
    // odd and even superblocks. Every epilogue on one of the shapes.
    int ring_calls = 0, ring_kernels = 0;
    for (const Format& f : kFormats) {
        if (!on_build(f) || !generic::ring_supports(f.qtype)) continue;
        for (int schedule = 0; schedule < generic::ring_schedule_count(); ++schedule) {
            const bool exact = schedule == generic::kRingExact;
            const generic::Route ring{generic::Family::RingMma,
                                      static_cast<std::uint8_t>(schedule)};
            const auto policy  = exact ? ops::LinearPolicy::A16Only : ops::LinearPolicy::AllowA8;
            const auto compute = exact ? ActivationCompute::A16 : ActivationCompute::A8;
            if (!generic::route_admits(ring, cached_weight(f.qtype, 128, 512, 5U).device->weight,
                                       policy)) {
                std::cout << f.name << " " << generic::route_name(ring)
                          << ": not admitted on this device\n";
                continue;
            }
            const auto check = [&](Op op, std::int32_t n, std::int32_t k, std::int32_t t) {
                failures += check_case(f, op, n, k, t, policy,
                                       static_cast<std::uint32_t>(47U + t + k), &ring, compute);
                ++ring_calls;
            };
            for (const std::int32_t columns : {1,  3,  5,  8,  13, 16, 24, 30, 32, 39, 40, 47,
                                               48, 55, 56, 63, 64, 66, 72, 79, 88, 96, 130}) {
                // Past kRingMaxColumns the 16-bit tiles alone: 33 to 48 tokens in a pass.
                if (columns > generic::kRingMaxColumns && columns < 130 && !exact) continue;
                const std::int32_t t = (columns + generic::ring_planes_of(schedule) - 1) /
                                       generic::ring_planes_of(schedule);
                if (!generic::ring_schedule_runs(schedule, f.qtype, t)) continue;
                for (const auto& [n, k] : std::vector<std::pair<std::int32_t, std::int32_t>>{
                         {60, 512}, {128, 768}, {640, 5120}}) {
                    check(Op::Linear, n, k, t);
                }
                for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                    check(op, 196, 2816, t);
                }
            }
            failures += check_ring_registers(f, ring, ring_kernels);
            for (const std::int32_t columns : {5, 8, 13, 16, 24, 40, 48, 56, 72, 88, 96}) {
                // Past kRingMaxColumns the 16-bit tiles alone.
                if (columns > generic::kRingMaxColumns && !exact) continue;
                const std::int32_t t = (columns + generic::ring_planes_of(schedule) - 1) /
                                       generic::ring_planes_of(schedule);
                if (!generic::ring_schedule_runs(schedule, f.qtype, t)) continue;
                for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                    if (op != Op::Linear && columns != 13 && columns != 24 && columns != 88) {
                        continue;
                    }
                    failures += check_ring_cuts(f, ring, op, 200, 2816, t, 53U);
                }
            }
            // A K-quant's weights about zero: its min term is then two to three times the output,
            // not the patterned weight's 0.1 to 0.6 of it, and what the term loses shows (a BF16 an
            // operand of it: 0.5 % of the output, over the allowance; on the patterned weight
            // 0.03 % and unseen).
            const bool mins = f.qtype == QType::GGML_Q4_K || f.qtype == QType::GGML_Q5_K ||
                              f.qtype == QType::GGML_Q2_K;
            if (!mins) continue;
            for (const std::int32_t columns : {8, 16, 32, 64}) {
                const std::int32_t t = columns / generic::ring_planes_of(schedule);
                if (!generic::ring_schedule_runs(schedule, f.qtype, t)) continue;
                for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                    for (const auto& [n, k] : std::vector<std::pair<std::int32_t, std::int32_t>>{
                             {196, 2816}, {640, 5120}}) {
                        if (op != Op::Linear && k != 2816) continue;
                        failures += check_case(f, op, n, k, t, policy,
                                               static_cast<std::uint32_t>(59U + t + k), &ring,
                                               compute, false, true);
                        ++ring_calls;
                    }
                }
            }
        }
    }
    std::cout << "ring tile: " << ring_calls << " calls against the oracle, " << ring_kernels
              << " kernels within their registers\n";
    // A start's rounds may give the int8 tile a call its rule leaves to R8.
    int ring_against_r8 = 0;
    for (const Format& f : kFormats) {
        if (!on_build(f) || !generic::ring_supports(f.qtype)) continue;
        for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
            failures += check_routes_agree(f, op, 196, 2560, 59U, {generic::Family::R8Mma, 0},
                                           {generic::Family::RingMma, 0}, 4, 1.5F, ring_against_r8);
        }
    }
    std::cout << "ring tile against R8: " << ring_against_r8 << " calls compared\n";

    // 2g. The wide tile (Family::WideMma) for the formats it has a codec of, against the oracle in
    // A16: units of columns whole and short, a call of two passes; rows that fill no unit, K of one
    // superblock, of an odd number, and of parts of two (5120), where a row's unit has to grow with
    // its second superblock's scales (spread_scales). Every epilogue on one of the shapes, and a
    // K-quant's weights about zero, whose min term is then larger than the output.
    int wide_calls = 0;
    for (const Format& f : kFormats) {
        if (!on_build(f) || !generic::wide_supports(f.qtype)) continue;
        const generic::Route wide{generic::Family::WideMma, 0};
        if (!generic::route_admits(wide, cached_weight(f.qtype, 128, 512, 5U).device->weight,
                                   ops::LinearPolicy::A16Only)) {
            std::cout << f.name << " wide: not admitted on this device\n";
            continue;
        }
        const bool mins = f.qtype == QType::GGML_Q4_K || f.qtype == QType::GGML_Q5_K ||
                          f.qtype == QType::GGML_Q2_K;
        const auto check = [&](Op op, std::int32_t n, std::int32_t k, std::int32_t t,
                               bool centred = false) {
            failures += check_case(f, op, n, k, t, ops::LinearPolicy::A16Only,
                                   static_cast<std::uint32_t>(61U + t + k), &wide,
                                   ActivationCompute::A16, false, centred);
            ++wide_calls;
        };
        for (const std::int32_t t : {17, 96, 97, 200}) {
            check(Op::Linear, 60, 256, t);
            check(Op::Linear, 128, 768, t);
            check(Op::Linear, 640, 5120, t);
            for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                check(op, 196, 2816, t);
                if (mins) check(op, 196, 2816, t, true);
            }
        }
        // Packet preparation, both register bands and the return to shared rows.
        for (const int k : {1024, 2048, 2112, 2304, 4032, 4096, 4352}) {
            if (generic::wide_takes_k(f.qtype, k)) check(Op::Linear, 64, k, 39);
        }
        check(Op::SwiGlu, 196, 2816, generic::kWidePassTokens + 40);
        for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
            failures += check_wide_widths(f, op, 520, 2816, 230, 67U);
        }
        if (f.qtype == QType::NVFP4) {
            // Nemotron's shared Up and Down both end on half a superblock.
            check(Op::Relu2, 3712, 2688, 17);
            failures += check_wide_widths(f, Op::Relu2, 3712, 2688, 256, 79U);
            failures += check_wide_widths(f, Op::Linear, 2688, 3712, 256, 83U);
        }
        // Rows that end inside a superblock, after one, two and three of its quarters; of parts of
        // two superblocks too; fewer rows than a unit, whose last one ends the plane.
        for (const std::int32_t k : {320, 2688, 2880, 5056}) {
            if (!generic::wide_takes_k(f.qtype, k)) continue;
            for (const std::int32_t t : {17, 97, 200}) {
                check(Op::Linear, 60, k, t);
                for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu}) check(op, 520, k, t);
            }
            failures += check_wide_widths(f, Op::Linear, 520, k, 230, 73U);
        }
        // Rows enough for the FP4 pairs where the build has them: a last tile of rows part empty,
        // up rows off a tile of scales, calls of less than a tile of tokens, of some and of two
        // passes.
        if (f.qtype == QType::NVFP4) {
            // The first row requiring a ninth warp and the last row fitting twelve.
            check(Op::Linear, 1060, 4160, 65);
            check(Op::Add, 1060, 6144, 129);
            check(Op::Linear, 1060, 6208, 63);
            for (const std::int32_t k : {512, 2688, 2880, 4096}) {
                for (const std::int32_t t : {17, 64, 97, 200, generic::kWidePassTokens + 9}) {
                    check(Op::Linear, 1060, k, t);
                    for (const Op op : {Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                        check(op, op == Op::Add || op == Op::Relu2 ? 1060 : 520, k, t);
                    }
                }
                failures += check_wide_widths(f, Op::Add, 1060, k, 230, 73U);
            }
        }
        // Parts of two superblocks, the last of one.
        failures += check_wide_widths(f, Op::Linear, 264, 4864, 230, 71U);
        if (f.qtype == QType::GGML_IQ2_XXS || f.qtype == QType::GGML_IQ2_XS ||
            f.qtype == QType::GGML_IQ2_S) {
            // A full pass and a 31-token last pass exercise both activation schedules.
            check(Op::Add, 264, 512, generic::kWidePassTokens + 31);
        }
    }
    std::cout << "wide tile: " << wide_calls << " calls against the oracle\n";
    if (selected(format_of(QType::BF16))) failures += check_wide_bf16_bound();

    // 2c'. A prefill chunk past the 65535 tokens of a grid's y extent: every token's epilogue runs.
    // Each SwiGLU half is a whole 128-row tile, as the kernel takes it (a 64-row half runs A16).
    {
        const generic::Route mmq{generic::Family::GgmlMmq, 0};
        for (const Format& f : kFormats) {
            if (f.qtype != QType::GGML_Q4_K || !on_build(f)) continue;
            if (!generic::route_admits(mmq, cached_weight(f.qtype, 128, 256, 41U).device->weight,
                                       ops::LinearPolicy::AllowA8)) {
                continue;
            }
            failures += check_case(f, Op::SwiGlu, 128, 256, 65600, ops::LinearPolicy::AllowA8, 41U,
                                   &mmq, ActivationCompute::A8);
        }
    }

    // 2e. A q8_1 block whose sum passes fp16's range stays finite through ggml's matrix kernel.
    for (const Format& f : kFormats) {
        if (!on_build(f) || !generic::ggml_mmq_format(f.qtype)) continue;
        failures += check_mmq_outlier_block(f);
    }
    // 2f. The q8_1 block sums from the codes: ggml's matrix kernel on the K-quants against the int8
    // activation's oracle.
    for (const Format& f : kFormats) {
        const bool k_quant = f.qtype == QType::GGML_Q4_K || f.qtype == QType::GGML_Q5_K;
        if (!on_build(f) || !k_quant || !generic::ggml_mmq_format(f.qtype)) continue;
        failures += check_mmq_code_sums(f);
    }

    // IQ1_S: a partial final row tile and one 256-value block leave empty K
    // warps. Exercise both sides of the one-tile latency boundary and a
    // full 5120-value reduction, including a non-default gate.
    {
        const auto& f = format_of(QType::GGML_IQ1_S);
        for (const int index : {0, 1}) {
            if (!on_build(f) || !rmma_compiled(f.qtype, index, 256)) continue;
            const generic::Route route{generic::Family::RegisterMma,
                                       static_cast<std::uint8_t>(index)};
            for (const int tokens : {1, 7, 8, 9}) {
                for (const Op op : {Op::Linear, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                    failures += check_case(f, op, 65, 256, tokens, ops::LinearPolicy::A16Only, 107U,
                                           &route, ActivationCompute::A16);
                }
            }
            failures += check_case(f, Op::SwiGlu, 144, 5120, 6, ops::LinearPolicy::A16Only, 109U,
                                   &route, ActivationCompute::A16);
        }
    }

    // Q3_K Store, four-way reduction. The complete tile needs two m16
    // fragments and at least one full four-warp K step. Also force its
    // neighboring fallback shapes through the same public route.
    {
        const auto& f = format_of(QType::GGML_Q3_K);
        const generic::Route route{generic::Family::RegisterMma, 0};
        if (on_build(f) && rmma_compiled(f.qtype, 0, 512)) {
            for (const int tokens : {1, 2, 6, 7, 8, 9}) {
                for (const int rows : {31, 32, 48, 64}) {
                    for (const int k : {256, 512, 768, 1536}) {
                        failures +=
                            check_case(f, Op::Linear, rows, k, tokens, ops::LinearPolicy::A16Only,
                                       127U, &route, ActivationCompute::A16);
                    }
                }
            }
            failures += check_case(f, Op::Linear, 96, 5120, 6, ops::LinearPolicy::A16Only, 131U,
                                   &route, ActivationCompute::A16);
        }
    }

    // FP8 row-F32, one 16-row tile split over four K warps and four token tiles.
    // Peel a partial K step on each possible warp, including an empty full-step loop.
    // Exercise both latency widths, the real 5120x6144 Add and a 16384x5120 Store.
    {
        const auto& f = format_of(QType::FP8_E4M3FN_ROW_F32);
        const generic::Route route{generic::Family::RegisterMma, 15};
        if (on_build(f) && rmma_compiled(f.qtype, route.schedule, 16)) {
            for (const int k : {16, 80, 160, 240, 512, 6160}) {
                failures += check_case(f, Op::Add, 65, k, 31, ops::LinearPolicy::A16Only, 89U,
                                       &route, ActivationCompute::A16);
                failures += check_case(f, Op::Linear, 65, k, 23, ops::LinearPolicy::A16Only, 91U,
                                       &route, ActivationCompute::A16);
            }
            for (const int tokens : {16, 17, 32, 33}) {
                failures += check_case(f, Op::Add, 65, 6160, tokens, ops::LinearPolicy::A16Only,
                                       95U, &route, ActivationCompute::A16);
            }
            for (const int tokens : {16, 17, 24, 25}) {
                for (const auto op : {Op::Linear, Op::Relu2}) {
                    failures += check_case(f, op, 65, 6160, tokens, ops::LinearPolicy::A16Only, 99U,
                                           &route, ActivationCompute::A16);
                }
            }
            failures += check_case(f, Op::Linear, 16384, 5120, 24, ops::LinearPolicy::A16Only, 101U,
                                   &route, ActivationCompute::A16);
            failures += check_case(f, Op::Add, 5120, 6144, 24, ops::LinearPolicy::A16Only, 97U,
                                   &route, ActivationCompute::A16);
        }
    }

    // Q4_K / Q5_K Store, the eight- and sixteen-way K orders. Force
    // both sides of each complete-tile, wave, width and K boundary.
    for (const QType qtype : {QType::GGML_Q4_K, QType::GGML_Q5_K}) {
        const auto& f = format_of(qtype);
        if (!on_build(f)) continue;
        const int sms = ninferno::device_class().sms;
        for (const int schedule : {1, 19}) {
            const auto info = generic::rmma_schedule_info(schedule);
            const int rows  = 16 * (info.warps_k == 16 ? sms : sms + 1);
            const int k     = 256 * info.warps_k;
            if (!rmma_compiled(qtype, schedule, k)) continue;
            const generic::Route route{generic::Family::RegisterMma,
                                       static_cast<std::uint8_t>(schedule)};
            for (const int tokens : {1, 2, 3, 4, 5}) {
                failures += check_case(f, Op::Linear, rows, k, tokens, ops::LinearPolicy::A16Only,
                                       137U, &route, ActivationCompute::A16);
            }
            for (const int n : {rows - 16, rows - 1, rows + 16}) {
                failures += check_case(f, Op::Linear, n, k, 4, ops::LinearPolicy::A16Only, 139U,
                                       &route, ActivationCompute::A16);
            }
            for (const int cols : {k - 256, k + 256, 2 * k, 4 * k, 4 * k + k / 2}) {
                failures += check_case(f, Op::Linear, rows, cols, 3, ops::LinearPolicy::A16Only,
                                       149U, &route, ActivationCompute::A16);
            }
        }
    }

    // 3. Every compiled route qualified on one awkward shape per format and epilogue.
    for (const Format& f : kFormats) {
        if (!on_build(f)) continue;
        const std::int32_t n = 200; // NVFP4 too: a last scale tile its rows do not fill
        const std::int32_t k = awkward_k(f);
        for (int i = 0; i < generic::rmma_schedule_count(); ++i) {
            const generic::Route r{generic::Family::RegisterMma, static_cast<std::uint8_t>(i)};
            if (!rmma_compiled(f.qtype, i, k)) continue;
            for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                for (const std::int32_t t : {1, 37}) {
                    failures += check_case(f, op, n, k, t, ops::LinearPolicy::A16Only, 5U + i, &r,
                                           ActivationCompute::A16);
                }
            }
        }
        const generic::Route scalar{generic::Family::Scalar, 0};
        failures += check_case(f, Op::SwiGlu, n, k, 9, ops::LinearPolicy::A16Only, 3U, &scalar,
                               ActivationCompute::A16);
        if (!tiled_format(f.qtype) || (k % 64) != 0) continue;
        Weight format{};
        format.qtype = f.qtype;
        for (int i = 0; i < generic::tiled_schedule_count(); ++i) {
            // The schedules this build's shared memory holds (not the 128x128 tile on sm_75).
            if (!generic::tiled_fits(i, generic::codec_of(format))) continue;
            const generic::Route r{generic::Family::TiledMma, static_cast<std::uint8_t>(i)};
            for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                for (const std::int32_t t : {1, 37, 200}) {
                    failures += check_case(f, op, n, k, t, ops::LinearPolicy::A16Only, 7U + i, &r,
                                           ActivationCompute::A16);
                }
            }
        }
    }
    for (int i = 0; kNativeNvfp4 && i < generic::w4a4_schedule_count(); ++i) {
        const generic::Route r{generic::Family::W4a4Mma, static_cast<std::uint8_t>(i)};
        for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
            for (const std::int32_t n : {384, 200}) {
                for (const std::int32_t t : {77, 300}) {
                    failures += check_case(nvfp4, op, n, 1088, t, ops::LinearPolicy::AllowA4,
                                           9U + i, &r, ActivationCompute::A4);
                }
            }
            for (const std::int32_t k : {1088, 128, 64}) {
                failures += check_w4a4_row_range(nvfp4, op, k, 87U + k, r);
            }
        }
    }
    // W4A4 route names parse on every build (a shipped Blackwell table names them); a build without
    // the NVFP4 MMA refuses them in admission and on the explicit-route path.
    {
        const auto route = generic::parse_route("w4a4.128x128");
        if (!route || route->family != generic::Family::W4a4Mma) {
            std::cerr << "FAIL w4a4.128x128 does not parse as a W4A4 route\n";
            ++failures;
        } else {
            const HostWeight host = make_weight(QType::NVFP4, 256, 1024, 41U);
            DeviceWeight device   = upload_weight(host);
            const bool admitted =
                generic::route_admits(*route, device.weight, ops::LinearPolicy::AllowA4);
            if (admitted != kNativeNvfp4) {
                std::cerr << "FAIL w4a4.128x128 admitted=" << admitted << " on a build with"
                          << (kNativeNvfp4 ? "" : "out") << " the NVFP4 MMA\n";
                ++failures;
            }
            if (!kNativeNvfp4) {
                DeviceBuffer x(1024 * 2), out(256 * 2);
                Tensor tx(x.p, DType::BF16, {1024, 1});
                Tensor tout(out.p, DType::BF16, {256, 1});
                DeviceArena workspace(1U << 20);
                generic::Call call;
                call.x               = &tx;
                call.weight          = &device.weight;
                call.rows            = 256;
                call.epilogue        = generic::Epilogue::Store;
                call.out[0]          = &tout;
                call.segment_rows[0] = 256;
                bool refused         = false;
                try {
                    generic::run_route(*route, call, &workspace, nullptr);
                } catch (const std::invalid_argument&) { refused = true; }
                if (!refused) {
                    std::cerr << "FAIL an explicit W4A4 route ran on a build without it\n";
                    ++failures;
                }
            }
        }
    }
    // Every staged schedule (BF16, K a multiple of 64), with partial row and token tiles.
    const Format& bf16 = format_of(QType::BF16);
    for (int i = 0; i < generic::staged_schedule_count(); ++i) {
        // The schedules this build's shared memory holds (not the 128x128 tile on sm_75).
        if (!generic::staged_fits(i)) continue;
        const generic::Route r{generic::Family::StagedMma, static_cast<std::uint8_t>(i)};
        for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
            for (const std::int32_t t : {1, 37, 200}) {
                failures += check_case(bf16, op, 200, 1088, t, ops::LinearPolicy::A16Only, 11U + i,
                                       &r, ActivationCompute::A16);
            }
        }
    }
    for (int i = 0; kNativeNvfp4 && i < generic::nvfp4_tiled_schedule_count(); ++i) {
        const generic::Route r{generic::Family::Nvfp4TiledMma, static_cast<std::uint8_t>(i)};
        for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
            for (const std::int32_t t : {1, 37, 200}) {
                for (const std::int32_t n : {384, 200}) {
                    failures += check_case(nvfp4, op, n, 1088, t, ops::LinearPolicy::A16Only,
                                           13U + i, &r, ActivationCompute::A16);
                }
            }
        }
    }

    // 3a. u4 G32/G64 at K in whole 128-value steps take the quad-run spread decoder (awkward_k
    // above takes the one-group-per-step one): every register-MMA schedule.
    for (const Format& f : kFormats) {
        if (!on_build(f)) continue;
        if (u4_zp_group(f.qtype) != 32 && u4_zp_group(f.qtype) != 64) continue;
        for (int i = 0; i < generic::rmma_schedule_count(); ++i) {
            const generic::Route r{generic::Family::RegisterMma, static_cast<std::uint8_t>(i)};
            if (!rmma_compiled(f.qtype, i, 1152)) continue;
            for (const Op op : {Op::Linear, Op::SwiGlu, Op::GeGlu}) {
                for (const std::int32_t t : {1, 37}) {
                    failures += check_case(f, op, 200, 1152, t, ops::LinearPolicy::A16Only, 71U + i,
                                           &r, ActivationCompute::A16);
                }
            }
        }
    }

    // Whole CTA rows and a partial final packet group in the act-order gather.
    failures += check_case(format_of(QType::U4_G128_ZP_FP16), Op::Linear, 128, 2176, 1025,
                           ops::LinearPolicy::A16Only, 177U, nullptr, ActivationCompute::A16, true);

    // 3b. Act-order u4 weights (RowGroupZpOrdered): the public entry points and every route family
    // gather the input into the stored column order first.
    for (const Format& f : kFormats) {
        if (!on_build(f)) continue;
        if (!u4_zp_group(f.qtype)) continue;
        const std::int32_t k = awkward_k(f);
        for (const std::int32_t t : {1, 5, 40, 300}) {
            for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                failures += check_case(f, op, 200, k, t, ops::LinearPolicy::A16Only, 61U + t,
                                       nullptr, ActivationCompute::A16, true);
            }
        }
        const generic::Route routes[] = {{generic::Family::Scalar, 0},
                                         {generic::Family::RegisterMma, 0},
                                         {generic::Family::TiledMma, 0}};
        for (const auto& r : routes) {
            failures += check_case(f, Op::SwiGlu, 136, k, 37, ops::LinearPolicy::A16Only, 67U, &r,
                                   ActivationCompute::A16, true);
        }
    }
    // 3c. The NVFP4 tiled routes sum in the register MMA's order: K of 17 steps (uneven classes),
    // 4 steps (empty classes) and one step.
    for (const std::int32_t k : {1088, 256, 64}) {
        for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
            if (!kNativeNvfp4) break;
            failures += check_nvfp4_tiled_order(nvfp4, op, k, 83U + k);
        }
    }

    // 4. Token invariance of the prefill-admissible routes.
    for (const Format& f : kFormats) {
        if (!on_build(f)) continue;
        const std::int32_t n = f.qtype == QType::NVFP4 ? 256 : 136;
        const std::int32_t k = f.qtype == QType::NVFP4 ? 1024 : awkward_k(f);
        failures += check_invariance(f, Op::Linear, n, k, ops::LinearPolicy::A16Only, 41U);
        failures += check_invariance(f, Op::SwiGlu, n, k, ops::LinearPolicy::A16Only, 43U);
    }
    // The min-term formats' register MMA in the prefill profile sums one way at every width (the
    // group-sums plane where the device's facts admit it, #619, else the MMA with ones), so a call
    // below 17 tokens (a whole segment that short: prefill_call_end and ungridded_call_tokens leave
    // no last chunk of 1..16) gives a token the wide call's bytes on every admitted route, except
    // on Volta (below); outside the profiles each route still gives a token the same bytes at every
    // call size and start in each width band (the MMA with ones, or the adds in a tile of four or
    // more token tiles, rmma_add_sums), as route_is_token_invariant claims.
    const auto min_term = [](const Format& f) {
        return f.qtype == QType::GGML_Q4_K || f.qtype == QType::GGML_Q5_K ||
               f.qtype == QType::GGML_Q2_K || f.qtype == QType::GGML_Q4_1 ||
               f.qtype == QType::GGML_Q5_1;
    };
    for (const Format& f : kFormats) {
        if (!on_build(f) || !min_term(f)) continue;
        const std::int32_t k = awkward_k(f);
        // Every register-MMA route the prefill profile admits (Q4_K and Q5_K's own prefill check
        // above takes their tiled routes).
        std::vector<generic::Route> rmma_routes;
        for (int i = 0; i < generic::rmma_schedule_count(); ++i) {
            const generic::Route r{generic::Family::RegisterMma, static_cast<std::uint8_t>(i)};
            if (rmma_compiled(f.qtype, i, k) && generic::route_is_token_invariant(r)) {
                rmma_routes.push_back(r);
            }
        }
        // Without tensor-core MMA (Volta) the formats of its verify kernels (volta_hmma_codec: the
        // HMMA kernel takes a call of 1..16 tokens and the FP32 GEMV one of 1..4, volta_gemv_takes,
        // in place of the register MMA's tiles) keep the profile's promise from 17 tokens only, as
        // prefill_routes.h states; there the windows below 17 are not checked, and every other
        // format keeps them.
        // The format's codec from its facts row (format_facts), never a mapping of the test's own.
        const WeightCodec codec = format_facts(f.qtype).codec.value();
        const bool volta_verify =
            !device_class().features.mma_tensor && generic::volta_hmma_codec(codec);
        const Windows narrow =
            volta_verify ? Windows{{0, 17}, {100, 200}, {1, 299}}
                         : Windows{{0, 5}, {7, 12}, {290, 1}, {0, 17}, {100, 200}, {1, 299}};
        failures += check_invariance(f, Op::Linear, 136, k, ops::LinearPolicy::A16Only, 79U,
                                     &rmma_routes, true, &narrow);
        failures += check_invariance(f, Op::SwiGlu, 136, k, ops::LinearPolicy::A16Only, 81U,
                                     &rmma_routes, true, &narrow);
        const Windows decode{{0, 1}, {3, 5}, {0, 8}, {8, 8}, {2, 13}};
        // Outside the profiles Volta's HMMA kernel takes a verify format's call of up to
        // volta_hmma_max_tokens() tokens in place of the register MMA's tiles, so there a route's
        // own invariance is checked past them.
        const Windows outside{{0, 129}, {0, 192}, {0, 193}, {100, 200}, {1, 299}};
        static_assert(generic::kVoltaHmmaMaxTokens < 129);
        for (const generic::Route r : rmma_routes) {
            const std::vector<generic::Route> one{r};
            failures += check_invariance(f, Op::Linear, 136, k, ops::LinearPolicy::A16Only, 71U,
                                         &one, false, volta_verify ? &outside : nullptr);
            failures += check_invariance(f, Op::Linear, 136, k, ops::LinearPolicy::A16Only, 73U,
                                         &one, false, &decode, 16);
        }
    }
    // The plane's instance against the MMA with ones of the same route, for every min-term format,
    // compiled schedule and epilogue (check_plane_sums), at prefill widths below and above 17.
    int plane_calls = 0, plane_taken = 0;
    for (const Format& f : kFormats) {
        if (!on_build(f) || !min_term(f)) continue;
        // A K of whole 128-value steps and, for the 32-value block formats, one whose last step
        // stops inside (kGroupTail): the plane's rows hold whole steps, the groups past K zero.
        std::vector<std::int32_t> ks{awkward_k(f)};
        if (ggml_block32(f.qtype)) ks.push_back(1120);
        for (const std::int32_t k : ks) {
            for (int i = 0; i < generic::rmma_schedule_count(); ++i) {
                if (!rmma_compiled(f.qtype, i, k)) continue;
                const generic::Route r{generic::Family::RegisterMma, static_cast<std::uint8_t>(i)};
                for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu}) {
                    for (const std::int32_t t : {5, 17, 24, 32, 64}) {
                        if (op != Op::Linear && (t == 17 || t == 32)) continue;
                        failures += check_plane_sums(f, op, 136, k, t, r, 91U + i, plane_taken);
                        ++plane_calls;
                    }
                }
            }
        }
    }
    if (plane_calls > 0) {
        std::cout << "group-sums plane: " << plane_taken << " of " << plane_calls
                  << " prefill calls read it, each within one BF16 ulp of the MMA with ones\n";
    }
    // Three blocks in the last CTA and a complete row far wider than one CTA.
    failures += check_fp8_a8(QType::FP8_E4M3FN_B128_F32, Op::Linear, 256, 1408, 17, true, 318U);
    failures += check_fp8_a8(QType::FP8_E4M3FN_B128_F32, Op::Add, 256, 5120, 33, true, 319U);
    // FP8 at prefill widths on the E4M3 MMA (block scales: #1254): every epilogue, a partial token
    // tile, two K blocks and more, and the speed profile keeping A16.
    for (const QType fp8 :
         {QType::FP8_E4M3FN_B128_F32, QType::FP8_E4M3FN_ROW_F32, QType::FP8_E4M3FN_ROW_BF16}) {
        for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu}) {
            failures += check_fp8_a8(fp8, op, 256, 512, 200, true, 301U);
            failures += check_fp8_a8(fp8, op, 128, 384, 17, true, 307U);
            failures += check_fp8_a8(fp8, op, 256, 512, 32, false, 311U);
        }
    }
    // Generic FP8 row packing at the first partial packet of each wider band.
    for (const int k : {2176, 4224, 8320, 16512}) {
        failures += check_fp8_a8(QType::FP8_E4M3FN_ROW_F32, Op::Linear, 256, k, 17, true, 320U);
    }
    // Two terms: a width that ends inside eight tokens, and rows that end inside a tile.
    for (const QType fp8 : {QType::FP8_E4M3FN_ROW_F32, QType::FP8_E4M3FN_ROW_BF16}) {
        if (generic::fp8_row_terms(ops::LinearPolicy::A16Only) != 2) continue;
        constexpr auto kAuto = ninferno::PrefillRoute::Auto;
        for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu}) {
            failures += check_fp8_a8(fp8, op, 4096, 1024, 203, true, 401U, kAuto, true);
            failures += check_fp8_a8(fp8, op, 2048, 2048, 17, true, 407U, kAuto, true);
            failures += check_fp8_a8(fp8, op, 128, 384, 17, true, 409U, kAuto, true);
            if (gated(op)) continue;
            failures += check_fp8_a8(fp8, op, 2600, 1664, 75, true, 411U, kAuto, true);
        }
        failures += check_fp8_a8(fp8, Op::Linear, 2688, 1024, 64, true, 413U,
                                 ninferno::PrefillRoute::A16, true);
        // A partial last load, the register limit and the first streaming width.
        for (const int k : {2688, 4096, 4224}) {
            failures += check_fp8_a8(fp8, Op::Linear, 256, k, 65, true, 417U, kAuto, true);
        }
        failures += check_fp8_pair_stand_ins(fp8);
        const std::vector<generic::Route> tiles = {{generic::Family::Fp8BlockMma, 4},
                                                   {generic::Family::Fp8BlockMma, 5},
                                                   {generic::Family::Fp8BlockMma, 6}};
        for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu}) {
            failures += check_invariance(format_of(fp8), op, 256, 640, ops::LinearPolicy::A16Only,
                                         419U, &tiles);
        }
    }
    // Every depth of the row-scaled tile gives a token the same bytes, whatever the call's width.
    if (generic::fp8_row_a8_policy(ops::LinearPolicy::AllowA4)) {
        const std::vector<generic::Route> tiles = {{generic::Family::Fp8BlockMma, 0},
                                                   {generic::Family::Fp8BlockMma, 1},
                                                   {generic::Family::Fp8BlockMma, 2},
                                                   {generic::Family::Fp8BlockMma, 3}};
        for (const QType fp8 : {QType::FP8_E4M3FN_ROW_F32, QType::FP8_E4M3FN_ROW_BF16}) {
            for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu}) {
                failures += check_invariance(format_of(fp8), op, 256, 640,
                                             ops::LinearPolicy::AllowA4, 319U, &tiles);
            }
        }
    }
    // Under a pin: W4A8 has no kernel of the format (the tile runs, the ledger notes the band), A16
    // keeps the A16 route.
    failures += check_fp8_a8(QType::FP8_E4M3FN_B128_F32, Op::Linear, 256, 512, 200, true, 313U,
                             ninferno::PrefillRoute::W4a8);
    failures += check_fp8_a8(QType::FP8_E4M3FN_B128_F32, Op::Linear, 256, 512, 200, true, 317U,
                             ninferno::PrefillRoute::A16);
    // BF16 at a K the staged schedules admit: they join the register-MMA routes' bytes.
    failures += check_invariance(bf16, Op::Linear, 136, 1088, ops::LinearPolicy::A16Only, 59U);
    failures += check_invariance(bf16, Op::SwiGlu, 136, 1088, ops::LinearPolicy::A16Only, 61U);
    if (kNativeNvfp4) {
        failures += check_invariance(nvfp4, Op::Linear, 256, 1024, ops::LinearPolicy::AllowA4, 47U);
        failures += check_invariance(nvfp4, Op::SwiGlu, 256, 1024, ops::LinearPolicy::AllowA4, 53U);
        // K = 1088 (17 K tiles): the 128x128 tile's last stage holds one K tile of two (#1262),
        // and 200 rows end inside a 128-row tile.
        failures += check_invariance(nvfp4, Op::Linear, 200, 1088, ops::LinearPolicy::AllowA4, 67U);
        failures += check_invariance(nvfp4, Op::SwiGlu, 200, 1088, ops::LinearPolicy::AllowA4, 71U);
    }
    // W4A8: every schedule each format is admitted to (the classic tiles and, for five formats,
    // the producer-warp ring of three stages) at K of ten 128-value tiles and at K of six, four,
    // three, two and one: twice the ring, one more tile than stages, as many (three and one only
    // for 32/128-value block formats, the ring's Q4_0 among them), fewer; with each epilogue.
    for (const Format& f : kFormats) {
        if (!on_build(f)) continue;
        if (!generic::w4a8_supports(f.qtype)) continue;
        failures += check_invariance(f, Op::Linear, 136, 1280, ops::LinearPolicy::AllowA8, 59U);
        failures += check_invariance(f, Op::SwiGlu, 136, 1280, ops::LinearPolicy::AllowA8, 61U);
        failures += check_invariance(f, Op::Add, 136, 1280, ops::LinearPolicy::AllowA8, 63U);
        for (const std::int32_t k : {768, 512, 384, 256, 128}) {
            if (k % f.k_multiple != 0) continue;
            for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                failures += check_invariance(f, op, 136, k, ops::LinearPolicy::AllowA8, 73U + k);
            }
        }
    }

    for (const Format& f : kFormats) {
        if (on_build(f) && f.qtype == QType::GGML_IQ3_XXS) {
            failures += check_w4a8_misaligned_signs(f);
        }
    }

    // 4b. Volta's tensor-core route: token invariance over 1..32 (sm_70 only).
    if (!device_class().features.mma_tensor) {
        for (const Format& f : kFormats) {
            const auto codec = format_facts(f.qtype).codec;
            if (!on_build(f) || !codec || !generic::volta_hmma_codec(*codec)) continue;
            for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu, Op::GeGlu, Op::Relu2}) {
                failures +=
                    check_volta_hmma_invariance(f, op, 72, 512, ops::LinearPolicy::A16Only, 79U);
            }
            failures +=
                check_volta_hmma_invariance(f, Op::Add, 72, 512, ops::LinearPolicy::AllowA8, 81U);
            failures += check_volta_hmma_invariance(f, Op::SwiGlu, 40, 768,
                                                    ops::LinearPolicy::A16Only, 83U);
            // The forms of a narrow call (volta_hmma_form): one superblock, which one team of
            // warps takes, and a K long enough for a launch that converts the activation, of halves
            // that differ by a superblock.
            for (const Op op : {Op::Linear, Op::Add, Op::SwiGlu})
                failures +=
                    check_volta_hmma_invariance(f, op, 72, 256, ops::LinearPolicy::A16Only, 101U);
            for (const Op op : {Op::Linear, Op::SwiGlu})
                failures +=
                    check_volta_hmma_invariance(f, op, 72, 5376, ops::LinearPolicy::A16Only, 103U);
            for (const std::int32_t k : {4096, 17408}) {
                failures += check_volta_hmma_accuracy(f, k, 1.0F, 87U);
                failures += check_volta_hmma_accuracy(f, k, 0.0F, 89U);
            }
            // Rows of K % 256 != 0 (gpt-oss's 2880) of the formats that have them: the last
            // superblock's quad-pairs past K.
            if (2880 % generic::volta_hmma_k_multiple(*codec) == 0) {
                failures += check_volta_hmma_invariance(f, Op::Linear, 72, 2880,
                                                        ops::LinearPolicy::A16Only, 91U);
                failures += check_volta_hmma_invariance(f, Op::SwiGlu, 40, 2880,
                                                        ops::LinearPolicy::A16Only, 93U);
                failures += check_volta_hmma_accuracy(f, 2880, 1.0F, 95U);
                failures += check_volta_hmma_accuracy(f, 2880, 0.0F, 97U);
            }
            // NVFP4 gate/up of two divisors: each set's own on its rows.
            if (f.qtype == QType::NVFP4) failures += check_volta_hmma_two_divisors(4096, 99U);
        }
    }

    // 5. The invariant route profile: each K split (8, 4 and 1 warps) on every format.
    for (const Format& f : kFormats) {
        if (!on_build(f)) continue;
        const std::int32_t n = f.qtype == QType::NVFP4 ? 256 : 136;
        for (const std::int32_t k : {awkward_k(f), 768, 256}) {
            failures += check_invariant_profile(f, Op::Linear, n, k, 67U);
            failures += check_invariant_profile(f, Op::SwiGlu, n, k, 71U);
        }
    }

    if (failures != 0) {
        std::cerr << "generic linear: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "generic linear: all cases passed\n";
    return 0;
}
