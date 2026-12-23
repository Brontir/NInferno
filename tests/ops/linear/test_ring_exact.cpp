// The 16-bit schedule of the int8 ring tile (generic_ring.cuh, kRingExact) against its arithmetic
// on the host (ring_exact_reference.h), byte for byte. The engine promises the same outputs at any
// width of a call, so a plain decode and a speculative round agree; here every call is compared
// with one reference, whatever its width (1 to 64 tokens), epilogue (Store, AddResidual, SwiGLU),
// first token, and the CTAs and SMs its work is cut for (a substituted device class). Every codec
// of the family, K of an odd number of superblocks among them, the codes at their largest, and
// tokens of zeros, denormals, near the largest numbers, with an infinity or a NaN.
//
// The quantizers' codes, scales and sums are compared by themselves first, the int8 one's too: the
// rounding of a code is one rule for the tile that quantizes its activation itself, for both
// quantizers and for the host.
//
// A sample of the cases with a fixed seed, seconds on a board. NINFERNO_RING_EXACT_ALL=1: every
// width with every epilogue.
#include "ops/linear/ring_exact_board.h"
#include "ops/linear/ring_exact_reference.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/tensor.h"
#include "ops/generic/compiled_codecs.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninferno;
using namespace ninferno::test;
namespace generic = ninferno::ops::detail::generic;
namespace qw      = ninferno::test::quantized_weight;

constexpr int kStage = generic::kRingStageK;

int failures = 0;

void fail(const std::string& what) {
    if (++failures <= 20) std::cerr << "FAIL: " << what << '\n';
}

using Bits = std::vector<std::uint16_t>;

int pick(std::mt19937& rng, int low, int high) {
    return low + static_cast<int>(rng() % static_cast<unsigned>(high - low + 1));
}

// Tokens [tokens, row] of heavy-tailed values, `k` of each row the call's. Every fourth token is a
// special one.
Bits activation(std::mt19937& rng, int tokens, int k, int row) {
    std::student_t_distribution<float> values(3.0F);
    Bits x(static_cast<std::size_t>(tokens) * row);
    for (int t = 0; t < tokens; ++t) {
        std::uint16_t* v = &x[static_cast<std::size_t>(t) * row];
        for (int i = 0; i < row; ++i) v[i] = f32_to_bf16(values(rng));
        const auto scale = [&](int from, int count, int exponent) {
            for (int i = from; i < from + count; ++i) {
                v[i] = f32_to_bf16(std::ldexp(bf16_to_f32(v[i]), exponent));
            }
        };
        switch (t % 4 == 1 ? t / 4 % 8 : -1) {
        case 0: // zeros
            std::fill_n(v, k, std::uint16_t{0});
            break;
        case 1: // superblocks of zeros and near them
            for (int s = 0; s < k; s += 2 * kStage) scale(s, kStage, -pick(rng, 90, 140));
            break;
        case 2: // denormals
            for (int i = 0; i < k; ++i) v[i] = static_cast<std::uint16_t>(rng() & 0x807FU);
            break;
        case 3:
            v[pick(rng, 0, k - 1)] = pick(rng, 0, 1) != 0 ? 0x7F80 : 0xFF80; // an infinity
            break;
        case 4:
            v[pick(rng, 0, k - 1)] = 0x7FC1; // a NaN
            break;
        case 5:
            scale(0, k, 118);
            break;
        case 6:
            scale(0, k, -100);
            break;
        case 7: // one value above all
            v[pick(rng, 0, k - 1)] = f32_to_bf16(1000.0F);
            break;
        default:
            break;
        }
    }
    return x;
}

// The outputs that differ; two NaNs are equal.
std::size_t differing(const Bits& got, const Bits& want) {
    const auto nan  = [](std::uint16_t v) { return (v & 0x7FFFU) > 0x7F80U; };
    std::size_t out = got.size() == want.size() ? 0 : std::max(got.size(), want.size());
    for (std::size_t i = 0; out == 0 && i < got.size(); ++i) {
        if (got[i] != want[i] && !(nan(got[i]) && nan(want[i]))) {
            out = static_cast<std::size_t>(std::count_if(
                got.begin(), got.end(), [&, at = std::size_t{0}](std::uint16_t v) mutable {
                    const std::uint16_t w = want[at++];
                    return v != w && !(nan(v) && nan(w));
                }));
        }
    }
    return out;
}

// ---- the quantizer -----------------------------------------------------------------------------

// The byte of a column's stage that holds value i of the superblock (generic_ring_quantize.cuh
// Activation).
std::size_t place(int i, int pair, int order) {
    const int b = i / 32, word = i % 32 / 4;
    const int chunk  = pair == 1 ? b / 2 * 4 : (b / 4 * 2 + b % 2) * 4;
    const int second = pair == 1 ? b % 2 : b / 2 % 2;
    const int lane   = order == 1 ? word / 2 : word % 4;
    const int at     = order == 1 ? word % 2 : word / 4;
    return static_cast<std::size_t>((chunk + lane) * 16 + second * 8 + at * 4 + i % 4);
}

// Both quantizers against the host: of 16 bits ring_exact::quantize, and the int8 one, whose block
// rule (quantize_block) the tile that quantizes its activation itself shares.
void check_quantizers(std::mt19937& rng) {
    std::size_t codes = 0;
    for (int c = 0; c < 96; ++c) {
        const int planes = 1 + c % 2;
        const int k      = kStage * (c % 16 >= 14 ? pick(rng, 60, 90) : pick(rng, 2, 24));
        const int tokens = pick(rng, 1, 64 / planes), columns = (planes * tokens + 7) / 8 * 8;
        const int row = k + 16 * pick(rng, 0, 4), parts = pick(rng, 0, 20000);
        const int pair = 1 + c / 2 % 2, order = pair == 1 ? c / 4 % 2 : 0, mins = 8 * (c / 8 % 3);
        const Bits x = activation(rng, tokens, k, row);
        const ring_exact::Planes got =
            ring_exact::quantized(planes, x, row, k, tokens, columns, pair, order, mins, parts);
        std::size_t off_codes = 0, off_scales = 0, off_sums = 0, off_parts = 0;
        const int stages = k / kStage;
        // Compares a column's superblock: its codes, and its group sums once of(group, sum) has
        // them in the parts the tile reads.
        const auto compare = [&](int column, int stage, const std::array<int, kStage>& want,
                                 int terms, const auto& of) {
            const std::uint8_t* from =
                &got.codes[static_cast<std::size_t>(column) * k + stage * kStage];
            for (int i = 0; i < kStage; ++i) {
                off_codes += from[place(i, pair, order)] != static_cast<std::uint8_t>(want[i]);
            }
            const std::size_t at =
                (static_cast<std::size_t>(stage) * columns + column) * terms * mins;
            for (int g = 0; g < mins; ++g) {
                int sum = 0;
                for (int i = 0; i < kStage / mins; ++i) sum += want[g * kStage / mins + i];
                const std::array<float, 2> parts_of = of(g, sum);
                for (int i = 0; i < terms; ++i) {
                    off_sums += got.sums[at + i * mins + g] != f32_to_bf16(parts_of[i]);
                }
            }
            codes += kStage;
        };
        Bits dense(static_cast<std::size_t>(tokens) * k);
        for (int t = 0; t < tokens; ++t) {
            std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(t) * row, k,
                        dense.begin() + static_cast<std::ptrdiff_t>(t) * k);
        }
        const ring_exact::Activation wide = ring_exact::quantize(dense, k, tokens);
        for (int t = 0; t < tokens; ++t) {
            for (int s = 0; s < stages; ++s) {
                const std::size_t from = (static_cast<std::size_t>(t) * stages + s) * kStage;
                std::array<int, kStage> want{};
                if (planes == 2) {
                    const float scale = wide.scales[static_cast<std::size_t>(t) * stages + s];
                    const float board = got.scales[static_cast<std::size_t>(s) * (columns / 2) + t];
                    off_scales += std::isnan(scale) ? !std::isnan(board) : board != scale;
                    if (std::isnan(scale)) continue;
                    for (int plane = 0; plane < 2; ++plane) {
                        const auto& codes_of = plane == 0 ? wide.high : wide.low;
                        std::copy_n(codes_of.begin() + static_cast<std::ptrdiff_t>(from), kStage,
                                    want.begin());
                        compare(2 * t + plane, s, want, 2, [](int, int sum) {
                            const int rest = ((sum + 32) & 63) - 32;
                            return std::array<float, 2>{static_cast<float>(sum - rest),
                                                        static_cast<float>(rest)};
                        });
                    }
                    continue;
                }
                std::array<float, 8> scales{};
                bool finite = true;
                for (int b = 0; b < 8; ++b) {
                    float most = 0.0F;
                    for (int i = 0; i < 32; ++i) {
                        const float v = bf16_to_f32(dense[from + 32 * b + i]);
                        most          = std::max(most, std::fabs(v));
                        finite        = finite && std::isfinite(v);
                    }
                    const float inverse = most > 0.0F ? 127.0F / most : 0.0F;
                    finite              = finite && std::isfinite(inverse);
                    scales[b]           = most / 127.0F;
                    for (int i = 32 * b; i < 32 * b + 32; ++i) {
                        want[i] = static_cast<std::int8_t>(
                            qw::detail::float_bits(std::fma(bf16_to_f32(dense[from + i]), inverse,
                                                            ring_exact::kRound)) &
                            255U);
                    }
                }
                if (!finite) continue; // no rule for them
                for (int b = 0; b < 8; ++b) {
                    off_scales +=
                        got.scales[static_cast<std::size_t>(s * 8 + b) * columns + t] != scales[b];
                }
                compare(t, s, want, 1, [&](int group, int sum) {
                    return std::array<float, 2>{
                        scales[mins == 16 ? group / 2 : group] * static_cast<float>(sum), 0.0F};
                });
            }
        }
        for (std::size_t i = 0; i < got.parts.size(); ++i) {
            off_parts += got.parts[i] !=
                         (i < 4 * static_cast<std::size_t>(parts) ? 0xFFFFFFFFU : 0x55555555U);
        }
        if (off_codes + off_scales + off_sums + off_parts > 0) {
            fail("quantizer of " + std::to_string(8 * planes) + " bits, K=" + std::to_string(k) +
                 " T=" + std::to_string(tokens) + " pair " + std::to_string(pair) + " order " +
                 std::to_string(order) + " mins " + std::to_string(mins) + ": " +
                 std::to_string(off_codes) + " codes, " + std::to_string(off_scales) + " scales, " +
                 std::to_string(off_sums) + " sums, " + std::to_string(off_parts) +
                 " parts differ from the host's");
        }
    }
    std::cout << "quantizers: " << codes << " codes compared\n";
}

// ---- the calls ---------------------------------------------------------------------------------

enum class Op { Store, Add, SwiGlu };

const char* name_of(Op op) { return op == Op::Store ? "store" : op == Op::Add ? "add" : "swiglu"; }

// The board a call is cut for: `sms` SMs, of one CTA each where `lone`.
struct Cut {
    int sms;
    bool lone;
};

struct Sample {
    std::string label;
    const qw::PackedWeight* packed;
    Weight weight; // on the board
    int k, tokens;
    DeviceBuffer x;
    std::vector<float> values; // the reference's [tokens, rows], before an epilogue
};

// Tokens [first, first + t) of the sample through the schedule, against the reference.
void check_call(const Sample& s, Op op, int first, int t, Cut cut, std::mt19937& rng) {
    constexpr generic::Route kRoute{generic::Family::RingMma, generic::kRingExact};
    const int all = s.packed->weight.n, rows = op == Op::SwiGlu ? all / 2 : all;
    const auto epilogue = op == Op::SwiGlu ? generic::Epilogue::SwiGlu
                          : op == Op::Add  ? generic::Epilogue::AddResidual
                                           : generic::Epilogue::Store;
    const auto count    = static_cast<std::size_t>(rows) * t;
    const auto value    = [&](std::size_t i, int row) { // of output i, `row` rows on
        return s.values[(first + i / rows) * all + i % rows + row];
    };
    Bits residual(count), want(count);
    for (auto& v : residual) v = f32_to_bf16(static_cast<float>(pick(rng, -999, 999)) / 512.0F);
    if (op == Op::SwiGlu) {
        std::vector<float> gate(count), up(count);
        for (std::size_t i = 0; i < count; ++i) {
            gate[i] = value(i, 0);
            up[i]   = value(i, rows);
        }
        want = ring_exact::swiglu(gate, up);
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            want[i] =
                f32_to_bf16(op == Op::Add ? value(i, 0) + bf16_to_f32(residual[i]) : value(i, 0));
        }
    }

    DeviceClass board = device_class();
    board.sms         = cut.sms;
    if (cut.lone) {
        const auto planned = generic::ring_launch(generic::kRingExact, generic::codec_of(s.weight),
                                                  s.k, rows, epilogue, std::min(t, 32));
        board.smem_per_sm =
            static_cast<std::size_t>(generic::ring_shared_bytes(planned.codec, planned.tile)) +
            1024;
    }
    const ScopedDeviceClass substitute(board);
    DeviceArena workspace(generic::ring_workspace_bytes(
        generic::kRingExact, generic::codec_of(s.weight), s.k, rows, epilogue, t));
    DeviceBuffer out(count * sizeof(std::uint16_t));
    out.copy_from_host(residual.data(), out.bytes);
    Tensor tx(static_cast<std::uint16_t*>(s.x.p) + static_cast<std::size_t>(first) * s.k,
              DType::BF16, {s.k, t});
    Tensor tout(out.p, DType::BF16, {rows, t});
    generic::Call call;
    call.x                        = &tx;
    call.weight                   = &s.weight;
    call.rows                     = rows;
    call.up_offset                = op == Op::SwiGlu ? rows : 0;
    call.epilogue                 = epilogue;
    call.out[0]                   = &tout;
    call.segment_rows[0]          = rows;
    const std::uint64_t demotions = generic::route_demotion_count();
    generic::run_route(kRoute, call, &workspace, nullptr);
    cuda_check(cudaDeviceSynchronize(), "run");
    Bits got(count);
    out.copy_to_host(got.data(), out.bytes);

    const std::string label = s.label + " " + name_of(op) + " tokens " + std::to_string(first) +
                              " + " + std::to_string(t) + ", cut for " + std::to_string(cut.sms) +
                              " SMs" + (cut.lone ? " of one CTA" : "");
    if (generic::route_demotion_count() != demotions) fail(label + ": another route ran");
    if (const std::size_t off = differing(got, want); off > 0) {
        fail(label + ": " + std::to_string(off) + " of " + std::to_string(count) +
             " outputs are not the reference's");
    }
}

// A weight whose codes, scales and d are at their largest together: |W| about 8000, which the sums
// have to hold. The bytes of the codes and of the high plane that give the largest are looked for.
qw::PackedWeight loudest(QType qtype, int n, int k) {
    qw::PackedWeight best;
    double most       = 0.0;
    const auto filled = [&](int codes, int high, float d) {
        qw::PackedWeight w  = qw::make_patterned_weight(qtype, n, k, 1U);
        const bool heads    = qtype == QType::GGML_Q4_K || qtype == QType::GGML_Q5_K;
        const auto set_half = [&](std::size_t at, float v) {
            qw::detail::store_u16_le(w.payload, at, qw::detail::f32_to_f16(v));
        };
        if (heads) { // d and dmin before the codes; dmin negative adds up
            std::fill(w.payload.begin(), w.payload.end(), static_cast<std::uint8_t>(codes));
            const std::size_t block = qtype == QType::GGML_Q5_K ? 176 : 144;
            for (std::size_t at = 0; at < w.payload.size(); at += block) {
                set_half(at, d);
                set_half(at + 2, -d);
            }
            return w;
        }
        const auto high_at = static_cast<std::ptrdiff_t>(w.high_plane_offset);
        std::fill_n(w.payload.begin(), w.code_plane_bytes, static_cast<std::uint8_t>(codes));
        std::fill_n(w.payload.begin() + high_at, w.high_plane_bytes,
                    static_cast<std::uint8_t>(high));
        const bool second  = qtype == QType::GGML_IQ4_XS; // the scales' high bits beside d
        const bool nibbles = qtype == QType::GGML_IQ1_M;  // d a nibble a word, over the scales
        for (std::size_t i = 0; i < w.scale_plane_bytes; i += 2) {
            const std::size_t at = w.scale_plane_offset + i;
            if (second && i % 4 == 2) {
                qw::detail::store_u16_le(w.payload, at, static_cast<std::uint16_t>(high * 0x0101));
            } else if (nibbles) {
                const int nibble = (qw::detail::f32_to_f16(d) >> (4 * (i / 2 % 4))) & 15;
                qw::detail::store_u16_le(
                    w.payload, at,
                    static_cast<std::uint16_t>(((high * 0x0101) & 0x0fff) | (nibble << 12)));
            } else {
                set_half(at, d);
            }
        }
        return w;
    };
    int best_codes = 0, best_high = 0;
    for (const int codes : {0x00, 0x7F, 0x80, 0xFF}) {
        for (const int high : {0x00, 0x7F, 0x80, 0xFF}) {
            const qw::PackedWeight w = filled(codes, high, 1.0F);
            double sum               = 0.0;
            for (int i = 0; i < kStage; ++i) sum += std::fabs(qw::logical_weight_fp64(w, 0, i));
            if (sum <= most) continue;
            most       = sum;
            best_codes = codes;
            best_high  = high;
        }
    }
    // Below 8192 in the mean, with a mantissa of ones where the format's d can have it.
    return filled(best_codes, best_high, static_cast<float>(8160.0 * kStage / most));
}

void check_weight(const std::string& name, const qw::PackedWeight& packed, const Bits& x,
                  int tokens, int turn, bool all, std::mt19937& rng) {
    const int n = packed.weight.n, k = packed.weight.k;
    DeviceBuffer payload(packed.payload.size());
    payload.copy_from_host(packed.payload.data(), payload.bytes);
    std::array<std::int64_t, 2> most{};
    Sample s{.label  = name + " [" + std::to_string(n) + "," + std::to_string(k) + "]",
             .packed = &packed,
             .weight = packed.device_weight(payload.p),
             .k      = k,
             .tokens = tokens,
             .x      = DeviceBuffer(x.size() * sizeof(std::uint16_t)),
             .values = ring_exact::values(packed, ring_exact::quantize(x, k, tokens), &most)};
    s.x.copy_from_host(x.data(), s.x.bytes);
    // What two int32 hold, whatever the order: the sums of magnitudes.
    if (std::max(most[0], most[1]) >= (std::int64_t{1} << 30)) {
        fail(s.label + ": the reference's sums reach 2^30");
    }
    constexpr int kWidths[]     = {1, 8, 5, 32, 2, 17, 6, 56, 4, 12, 33, 7, 16, 3, 24, 9, 64, 28};
    constexpr int kRuns         = static_cast<int>(std::size(kWidths));
    const std::vector<Cut> cuts = {{device_class().sms, false},
                                   {1, true},
                                   {3, true},
                                   {28, false},
                                   {7, true},
                                   {66, false},
                                   {170, false}};
    const int runs              = all ? tokens * 3 : kRuns;
    for (int i = 0; i < runs; ++i) {
        const int t     = std::min(all ? i / 3 + 1 : kWidths[i], tokens);
        const auto op   = static_cast<Op>((i + turn) % 3);
        const int first = pick(rng, 0, tokens - t);
        check_call(s, op, first, t, cuts[(i + 2 * turn) % cuts.size()], rng);
    }
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "ring exact: no GPU\n";
        return 77;
    }
    constexpr QType kFormats[] = {QType::GGML_Q4_K,    QType::GGML_Q5_K,    QType::GGML_Q6_K,
                                  QType::GGML_Q3_K,    QType::GGML_Q2_K,    QType::GGML_IQ4_XS,
                                  QType::GGML_IQ4_NL,  QType::GGML_IQ3_XXS, QType::GGML_IQ3_S,
                                  QType::GGML_IQ2_XXS, QType::GGML_IQ2_XS,  QType::GGML_IQ2_S,
                                  QType::GGML_IQ1_S,   QType::GGML_IQ1_M,   QType::Q8_G32_FP16};
    int codecs                 = 0;
    for (const QType q : kFormats) codecs += generic::ring_supports(q);
    if (codecs != static_cast<int>(generic::kCompiledRingCodecs.size())) {
        fail("a codec of the ring is not in this test (ring_exact_reference.h superblock)");
    }
    {
        const qw::PackedWeight w = qw::make_patterned_weight(QType::GGML_Q4_K, 64, 512, 1U);
        if (generic::ring_refusal(generic::kRingExact, w.weight, ops::LinearPolicy::A16Only) ==
            generic::ScheduleRefusal::Instruction) {
            std::cout << "ring exact: no kernels of it for this board\n";
            return failures == 0 ? 77 : 1;
        }
    }
    const bool all = std::getenv("NINFERNO_RING_EXACT_ALL") != nullptr;
    std::mt19937 rng(20261223U);
    check_quantizers(rng);
    int turn = 0;
    for (const QType q : kFormats) {
        if (!generic::ring_supports(q)) continue;
        const std::string name(format_facts(q).name);
        constexpr int kTokens = 72;
        for (const int least : {3, 4, 11}) { // odd, even, odd; one tile of rows first
            const int k              = (least + 2 * pick(rng, 0, 4)) * kStage;
            const int n              = 2 * pick(rng, 20, least == 3 ? 32 : 130);
            const qw::PackedWeight w = qw::make_patterned_weight(q, n, k, rng());
            const Bits x             = activation(rng, kTokens, k, k);
            check_weight(name, w, x, kTokens, turn++, all, rng);
        }
        // The largest sums: activations at plus or minus their largest value, with one sign over
        // whole superblocks or a sign a value.
        constexpr int kLoud = 33, kLoudK = 17 * kStage;
        Bits x(static_cast<std::size_t>(kLoud) * kLoudK);
        for (std::size_t i = 0; i < x.size(); ++i) {
            const int kind      = static_cast<int>(i / kLoudK) % 3;
            const bool negative = kind == 0   ? false
                                  : kind == 1 ? (i / kStage) % 2 != 0
                                              : rng() % 2 != 0;
            x[i]                = f32_to_bf16(negative ? -1.984375F : 1.984375F);
        }
        check_weight(name + " at its largest", loudest(q, 48, kLoudK), x, kLoud, turn++, false,
                     rng);
        std::cout << name << ": " << (failures == 0 ? "the reference's bytes" : "FAILED") << '\n';
    }
    if (failures > 0) std::cerr << "ring exact: " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
