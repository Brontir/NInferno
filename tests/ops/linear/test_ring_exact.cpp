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
// width with every epilogue. NINFERNO_RING_EXACT_SEED=<n>: another sample.
#include "ops/linear/ring_exact_board.h"
#include "ops/linear/ring_exact_reference.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/kernel_occupancy.h"
#include "core/tensor.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_ring_compiled.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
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
        case 5: { // the largest value the schedule holds, the next, or far past them
            const std::uint32_t limit = qw::detail::float_bits(ring_exact::kValueLimit) - 1U;
            const int kind            = pick(rng, 0, 2);
            if (kind == 2) scale(0, k, 118);
            v[pick(rng, 0, k - 1)] = static_cast<std::uint16_t>((limit >> 16) + (kind == 1));
            break;
        }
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

// The outputs that differ; two NaNs are equal, and a NaN is any loose output's.
std::size_t differing(const Bits& got, const Bits& want, const std::vector<bool>& loose) {
    const auto nan  = [](std::uint16_t v) { return (v & 0x7FFFU) > 0x7F80U; };
    std::size_t out = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        out += got[i] != want[i] && !(nan(got[i]) && (nan(want[i]) || loose[i]));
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
void check_quantizers(std::mt19937& original) {
    std::mt19937 edges(501473U);
    std::size_t codes = 0;
    for (int c = 0; c < 172; ++c) {
        // Keep the original stream of test inputs. Additional one-plane
        // launches exercise both sides of the signal budget and equality.
        // Add 16-bit packets on the 33-48 token tiles. Supply one
        // signal per packet, and the lengths on either side of it.
        const bool wide_tail = c >= 148, extra = c >= 96;
        auto& rng         = extra ? edges : original;
        const int planes  = wide_tail ? 2 : extra ? 1 : 1 + c % 2;
        const int k       = kStage * (c % 16 >= 14 ? pick(rng, 60, 90) : pick(rng, 2, 24));
        const int tokens  = wide_tail ? 33 + (c - 148) % 16 : pick(rng, 1, 64 / planes),
                  columns = (planes * tokens + 7) / 8 * 8;
        // Cases 132-147 keep the input dense and vary the number of
        // signal words on either side of one thread per eight inputs.
        const bool contiguous = c >= 132 && !wide_tail;
        const int row         = contiguous ? k : k + 16 * pick(rng, 0, 4),
                  parts       = wide_tail    ? k * tokens / 8 + c % 3 - 1
                                : contiguous ? k * tokens / 2 + c % 3 - 1
                                             : (extra ? k * tokens + c % 3 - 1 : pick(rng, 0, 20000));
        const int pair        = contiguous ? 1 : 1 + c / 2 % 2,
                  order       = contiguous ? 1 : (pair == 1 ? c / 4 % 2 : 0),
                  mins        = contiguous ? 0 : 8 * (c / 8 % 3);
        const Bits x          = activation(rng, tokens, k, row);
        const ring_exact::Planes got =
            ring_exact::quantized(planes, x, row, k, tokens, columns, pair, order, mins, parts);
        std::size_t off_codes = 0, off_scales = 0, off_sums = 0, off_parts = 0;
        const int stages = k / kStage;
        // Compares a column's superblock: its codes, and its group sums once of(group, sum) has
        // them in the parts the tile reads.
        const auto compare = [&](int column, int stage, const std::array<int, kStage>& want,
                                 const auto& of) {
            const std::uint8_t* from =
                &got.codes[static_cast<std::size_t>(column) * k + stage * kStage];
            for (int i = 0; i < kStage; ++i) {
                off_codes += from[place(i, pair, order)] != static_cast<std::uint8_t>(want[i]);
            }
            const std::size_t at = (static_cast<std::size_t>(stage) * columns + column) * 2 * mins;
            for (int g = 0; g < mins; ++g) {
                int sum = 0;
                for (int i = 0; i < kStage / mins; ++i) sum += want[g * kStage / mins + i];
                const std::array<float, 2> parts_of = of(g, sum);
                for (int i = 0; i < 2; ++i) {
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
                    const std::int32_t scale =
                        wide.scales[static_cast<std::size_t>(t) * stages + s];
                    const float board = got.scales[static_cast<std::size_t>(s) * (columns / 2) + t];
                    off_scales +=
                        qw::detail::float_bits(board) != static_cast<std::uint32_t>(scale);
                    if (scale < 0) continue; // codes of nothing
                    for (int plane = 0; plane < 2; ++plane) {
                        const auto& codes_of = plane == 0 ? wide.high : wide.low;
                        std::copy_n(codes_of.begin() + static_cast<std::ptrdiff_t>(from), kStage,
                                    want.begin());
                        compare(2 * t + plane, s, want, [](int, int sum) {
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
                compare(t, s, want, [&](int group, int sum) {
                    const float value =
                        scales[mins == 16 ? group / 2 : group] * static_cast<float>(sum);
                    return std::array<float, 2>{value, value - bf16_to_f32(f32_to_bf16(value))};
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

// The board a call is cut for: its SMs, and what decides the CTAs of each (ring_running_ctas), the
// bytes of weight its DRAM brings an SM a clock; 0 where an SM has room for one.
struct Cut {
    int sms;
    double bytes_a_clock;
};

// This board, one of SMs with one CTA each, or one that runs as many as few or many bytes feed.
Cut cut_of(int turn, std::mt19937& rng) {
    const DeviceClass& own = device_class();
    if (turn % 4 == 0) return {own.sms, generic::ring_board(own).bytes_a_clock};
    return {pick(rng, 1, turn % 4 == 1 ? 9 : 200), 4.0 * (turn % 4 - 1)};
}

struct Sample {
    std::string label;
    const qw::PackedWeight* packed;
    Weight weight; // on the board
    int k, tokens;
    DeviceBuffer x;
    ring_exact::Values values; // the reference's [tokens, rows], before an epilogue
};

// Tokens [first, first + t) of the sample through the schedule, against the reference: in an arena
// of the call's own, or in `kept`, which other calls have run in.
void check_call(const Sample& s, Op op, int first, int t, Cut cut, std::mt19937& rng,
                DeviceArena* kept = nullptr) {
    constexpr generic::Route kRoute{generic::Family::RingMma, generic::kRingExact};
    const int all = s.packed->weight.n, rows = op == Op::SwiGlu ? all / 2 : all;
    const auto epilogue = op == Op::SwiGlu ? generic::Epilogue::SwiGlu
                          : op == Op::Add  ? generic::Epilogue::AddResidual
                                           : generic::Epilogue::Store;
    const auto count    = static_cast<std::size_t>(rows) * t;
    const auto index    = [&](std::size_t i, int row) { // of output i, `row` rows on
        return (first + i / rows) * all + i % rows + row;
    };
    const auto value = [&](std::size_t i, int row) { return s.values.at[index(i, row)]; };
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
    if (cut.bytes_a_clock > 0) {
        board.facts.memory_share *= cut.bytes_a_clock / generic::ring_board(board).bytes_a_clock;
    }
    const auto planned = [&] {
        return generic::ring_launch(generic::kRingExact, generic::codec_of(s.weight), s.k, rows,
                                    epilogue, std::min(t, 32));
    };
    if (cut.bytes_a_clock <= 0) {
        const generic::RingLaunch l = planned();
        board.smem_per_sm =
            static_cast<std::size_t>(generic::ring_shared_bytes(l.codec, l.tile)) + 1024;
    }
    const ScopedDeviceClass substitute(board);
    // The outputs that may be NaNs. A tile that no CTA shares gives a loose one for what it is.
    const bool cuts       = planned().grid.ctas > 1;
    const auto may_be_nan = [&](std::size_t at) {
        return s.values.bounded[at] || (cuts && s.values.loose[at]);
    };
    std::vector<bool> loose(count);
    for (std::size_t i = 0; i < count; ++i) {
        loose[i] = may_be_nan(index(i, 0)) || (op == Op::SwiGlu && may_be_nan(index(i, rows)));
    }
    // A tile that quantizes its activation itself (ring_direct) takes the arena's signals, or sets
    // its own.
    std::optional<DeviceArena> own;
    if (kept == nullptr) {
        own.emplace(generic::ring_workspace_bytes(generic::kRingExact, generic::codec_of(s.weight),
                                                  s.k, rows, epilogue, t),
                    pick(rng, 0, 1) != 0 ? generic::ring_signal_bytes() : 0);
    }
    DeviceArena& workspace = kept != nullptr ? *kept : *own;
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
                              " + " + std::to_string(t) + ", " +
                              std::to_string(planned().grid.ctas) + " CTAs for " +
                              std::to_string(cut.sms) + " SMs" +
                              (workspace.page().signal_bytes > 0 ? ", with signals" : "");
    std::vector<std::uint32_t> signals(workspace.page().signal_bytes / sizeof(std::uint32_t));
    if (!signals.empty()) {
        cuda_check(cudaMemcpy(signals.data(), workspace.page().signals,
                              workspace.page().signal_bytes, cudaMemcpyDeviceToHost),
                   "signals");
    }
    if (std::any_of(signals.begin(), signals.end(), [](std::uint32_t v) { return v != ~0U; })) {
        fail(label + ": signals not set back");
    }
    if (generic::route_demotion_count() != demotions) fail(label + ": another route ran");
    if (const std::size_t off = differing(got, want, loose); off > 0) {
        fail(label + ": " + std::to_string(off) + " of " + std::to_string(count) +
             " outputs are not the reference's");
    }
}

// The fixture's weight; of Q8 a quarter, which the sums hold.
// NVFP4 over a divisor of the weight.
qw::PackedWeight nvfp4_weight(int n, int k, std::uint32_t seed, float divisor) {
    qw::PatternedWeightOptions options;
    options.weight_scale_divisor = divisor;
    options.input_scale_divisor  = 1.0F;
    return qw::make_patterned_weight(QType::NVFP4, n, k, seed, options);
}

qw::PackedWeight weight_of(QType qtype, int n, int k, std::uint32_t seed) {
    if (qtype == QType::NVFP4) return nvfp4_weight(n, k, seed, 0.15F);
    qw::PackedWeight w = qw::make_patterned_weight(qtype, n, k, seed);
    if (qtype == QType::Q8_G32_FP16) { qw::scale_values(w, 0.25F); }
    return w;
}

// A weight whose codes, scales and d are at their largest together: |W| is `mean`. The bytes of the
// codes and of the high plane that give the largest are looked for.
qw::PackedWeight loudest(QType qtype, int n, int k, double mean) {
    if (qtype == QType::NVFP4) { // codes of 6 and scales of 448
        qw::PackedWeight w = nvfp4_weight(n, k, 1U, static_cast<float>(6.0 * 448.0 / mean));
        std::fill_n(w.payload.begin(), w.code_plane_bytes, std::uint8_t{0x77});
        std::fill_n(w.payload.begin() + static_cast<std::ptrdiff_t>(w.scale_plane_offset),
                    w.scale_plane_bytes, std::uint8_t{0x7E});
        return w;
    }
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
            if (high > 0x7F && format_facts(qtype).u4_zp_group != 0) continue; // a zero's most
            const qw::PackedWeight w = filled(codes, high, 1.0F);
            double sum               = 0.0;
            for (int i = 0; i < kStage; ++i) sum += std::fabs(qw::logical_weight_fp64(w, 0, i));
            if (sum <= most) continue;
            most       = sum;
            best_codes = codes;
            best_high  = high;
        }
    }
    return filled(best_codes, best_high, static_cast<float>(mean * kStage / most));
}

// The reference against the product in FP64, of the first tokens that are no special ones: the
// calls say only that the board computes the same. Off by a thousandth of the outputs at most, or,
// where a row's products cancel, to nothing where as many values of one size have either sign, by a
// millionth of what they are without their signs.
void check_reference(const Sample& s, const Bits& x) {
    const int n = s.packed->weight.n;
    for (const int t : {0, 2, 3}) {
        double error = 0.0, size = 0.0, unsigned_size = 0.0;
        for (int r = 0; r < n; ++r) {
            const std::size_t at = static_cast<std::size_t>(t) * n + r;
            if (s.values.loose[at] || s.values.bounded[at]) continue;
            double y = 0.0, parts = 0.0;
            for (int i = 0; i < s.k; ++i) {
                const double part =
                    qw::logical_weight_fp64(*s.packed, r, i) *
                    static_cast<double>(bf16_to_f32(x[static_cast<std::size_t>(t) * s.k + i]));
                y += part;
                parts += std::fabs(part);
            }
            const double off = s.values.at[at] - y;
            error += off * off;
            size += y * y;
            unsigned_size += parts * parts;
        }
        if (!(error <= std::max(1e-6 * size, 1e-12 * unsigned_size))) {
            fail(s.label + ": the reference is off by " + std::to_string(std::sqrt(error)) +
                 " of token " + std::to_string(t) + ", whose outputs are " +
                 std::to_string(std::sqrt(size)) + " and " +
                 std::to_string(std::sqrt(unsigned_size)) + " without the products' signs");
        }
    }
}

void check_weight(const std::string& name, const qw::PackedWeight& packed, const Bits& x,
                  int tokens, int turn, bool all, std::mt19937& rng) {
    const int n = packed.weight.n, k = packed.weight.k;
    DeviceBuffer payload(packed.payload.size());
    payload.copy_from_host(packed.payload.data(), payload.bytes);
    Sample s{.label  = name + " [" + std::to_string(n) + "," + std::to_string(k) + "]",
             .packed = &packed,
             .weight = packed.device_weight(payload.p),
             .k      = k,
             .tokens = tokens,
             .x      = DeviceBuffer(x.size() * sizeof(std::uint16_t)),
             .values = ring_exact::values(packed, ring_exact::quantize(x, k, tokens))};
    s.x.copy_from_host(x.data(), s.x.bytes);
    check_reference(s, x);
    // 33, 37, 44 and 48: the tiles of 72, 80, 88 and 96 columns, a pass each.
    constexpr int kWidths[] = {1, 8,  5, 32, 2, 17, 6,  56, 4,  12, 33,
                               7, 16, 3, 24, 9, 64, 28, 48, 37, 44};
    constexpr int kRuns     = static_cast<int>(std::size(kWidths));
    const int runs          = all ? tokens * 3 : kRuns;
    for (int i = 0; i < runs; ++i) {
        const int t     = std::min(all ? i / 3 + 1 : kWidths[i], tokens);
        const auto op   = static_cast<Op>((i + turn) % 3);
        const int first = pick(rng, 0, tokens - t);
        check_call(s, op, first, t, cut_of(i + turn, rng), rng);
    }
}

// Calls of many passes, several to a launch (RingLaunch::passes): the reference's bytes too, so
// those of the calls of one pass. Of each kind of the last pass and of the passes before it: a
// launch cut short, whole ones, one pass between two launches.
void check_long_calls(const std::string& name, const qw::PackedWeight& packed, const Bits& x,
                      int tokens, int turn, std::mt19937& rng) {
    const int n = packed.weight.n, k = packed.weight.k;
    DeviceBuffer payload(packed.payload.size());
    payload.copy_from_host(packed.payload.data(), payload.bytes);
    Sample s{.label  = name + " [" + std::to_string(n) + "," + std::to_string(k) + "]",
             .packed = &packed,
             .weight = packed.device_weight(payload.p),
             .k      = k,
             .tokens = tokens,
             .x      = DeviceBuffer(x.size() * sizeof(std::uint16_t)),
             .values = ring_exact::values(packed, ring_exact::quantize(x, k, tokens))};
    s.x.copy_from_host(x.data(), s.x.bytes);
    for (const int t : {63, 64, 65, 95, 96, 97, 128, 256, 305, 500, tokens}) {
        if (t > tokens) break;
        check_call(s, static_cast<Op>(turn % 3), pick(rng, 0, tokens - t), t, cut_of(turn, rng),
                   rng);
        ++turn;
    }
}

// Calls that follow one another in one arena, whose signals each tile must leave missing for the
// next (generic_ring.cuh, "Who quantizes"): of more CTAs and of fewer. A call that is given up
// ends between two launches, never inside a tile, which runs to its end; what it leaves is then
// what a call of its first tokens leaves: 64 of the 160 here, 32 of the 80. check_call looks at
// the signals after each.
void check_arena_kept(const std::string& name, const qw::PackedWeight& packed, const Bits& x,
                      int tokens, std::mt19937& rng) {
    const int n = packed.weight.n, k = packed.weight.k;
    DeviceBuffer payload(packed.payload.size());
    payload.copy_from_host(packed.payload.data(), payload.bytes);
    Sample s{.label  = name + " in one arena [" + std::to_string(n) + "," + std::to_string(k) + "]",
             .packed = &packed,
             .weight = packed.device_weight(payload.p),
             .k      = k,
             .tokens = tokens,
             .x      = DeviceBuffer(x.size() * sizeof(std::uint16_t)),
             .values = ring_exact::values(packed, ring_exact::quantize(x, k, tokens))};
    s.x.copy_from_host(x.data(), s.x.bytes);
    const Cut whole = cut_of(0, rng);
    // An arena for one token more also holds the whole passes of these calls, which go together.
    for (const int t : {64, 96, 128}) {
        const auto capacity =
            generic::ring_workspace_bytes(generic::kRingExact, generic::codec_of(s.weight), k, n,
                                          generic::Epilogue::Store, t + 1);
        DeviceArena held(capacity);
        check_call(s, Op::Store, 0, t, whole, rng, &held);
    }
    const int widths[] = {tokens, 5, 96, 40, 80, 1, 64, tokens, 32, 17, 80, tokens};
    std::size_t bytes  = 0; // the last pass's tile may ask for more than a longer call's
    for (const int t : widths) {
        bytes = std::max(bytes, generic::ring_workspace_bytes(generic::kRingExact,
                                                              generic::codec_of(s.weight), k, n,
                                                              generic::Epilogue::Store, t));
    }
    DeviceArena arena(bytes, generic::ring_signal_bytes());
    for (const int t : widths) {
        check_call(s, Op::Store, pick(rng, 0, tokens - t), t, whole, rng, &arena);
    }
}

// The CTAs of every tile of the codec, of all schedules: an SM holds the registers and the shared
// memory of as many as a full grid gives it. One left over would start as another ends.
// And the sums of one that sets its memory back are in the arena's signals, or each call sets it
// all.
void check_resident(const std::string& name, const qw::PackedWeight& packed) {
    DeviceBuffer payload(packed.payload.size());
    const Weight w        = packed.device_weight(payload.p);
    const std::int32_t n  = 1 << 17;
    const DeviceClass& sm = device_class();
    for (int schedule = 0; schedule < generic::kRingSchedules; ++schedule) {
        const int step = 8 / generic::ring_planes_of(schedule);
        for (int t = step; t <= generic::ring_pass_tokens(schedule); t += step) {
            if (!generic::ring_schedule_runs(schedule, w.qtype, t)) continue;
            const generic::Route route{generic::Family::RingMma,
                                       static_cast<std::uint8_t>(schedule)};
            const auto r = generic::route_resources(route, w, generic::Epilogue::Store, t, n);
            if (!r) {
                fail(name + " " + generic::route_name(route) + " T=" + std::to_string(t) +
                     ": no kernel described");
                continue;
            }
            const generic::RingLaunch l = generic::ring_launch(
                schedule, generic::codec_of(w), 2 * kStage, n, generic::Epilogue::Store, t);
            if (generic::ring_sets_back(l.tile, l.direct) &&
                generic::ring_planes(l, 2 * kStage).parts > generic::ring_signal_bytes()) {
                fail(name + " " + generic::route_name(route) + " T=" + std::to_string(t) +
                     ": more sums than signals");
            }
            const int ctas = (static_cast<int>(r->grid_x) + sm.sms - 1) / sm.sms;
            const int held = resident_ctas_per_sm(sm, {.registers             = r->registers,
                                                       .static_shared_bytes   = r->static_smem,
                                                       .threads               = r->threads,
                                                       .dynamic_shared_bytes  = r->dynamic_smem,
                                                       .dynamic_shared_opt_in = true});
            if (ctas > held) {
                fail(name + " " + generic::route_name(route) + " T=" + std::to_string(t) + ": " +
                     std::to_string(ctas) + " CTAs an SM, which holds " + std::to_string(held) +
                     " of " + std::to_string(r->registers) + " registers");
            }
        }
    }
}

constexpr QType kFormats[] = {
    QType::GGML_Q4_K,  QType::GGML_Q5_K,    QType::GGML_Q6_K,      QType::GGML_Q3_K,
    QType::GGML_Q2_K,  QType::GGML_IQ4_XS,  QType::GGML_IQ4_NL,    QType::GGML_IQ3_XXS,
    QType::GGML_IQ3_S, QType::GGML_IQ2_XXS, QType::GGML_IQ2_XS,    QType::GGML_IQ2_S,
    QType::GGML_IQ1_S, QType::GGML_IQ1_M,   QType::GGML_Q4_0,      QType::Q8_G32_FP16,
    QType::NVFP4,      QType::Q4_G64_FP16,  QType::U4_G32_ZP_FP16, QType::U4_G128_ZP_FP16};

// The bytes themselves, held from one release to the next: every format's values of a fixed weight
// and activation, as one number. Another number is another arithmetic, and other answers of
// --activations exact: a change to be made knowingly.
constexpr std::uint64_t kPromised = 0xD09FEDCAB21C7A4DU;
// NVFP4's, and those of the formats before it.
constexpr std::uint64_t kPromisedNvfp4 = 0x41E1DDB9E08EECA3U;
// Q4_G64's, and those of the formats before it.
constexpr std::uint64_t kPromisedQ4 = 0x35E0FD91527C0D5BU;
// The two of U4 with zero points, and those of the formats before them.
constexpr std::uint64_t kPromisedU4Zp = 0xDCE3B95E880B3393U;

void check_promise() {
    constexpr int kTokens = 4, kRows = 48, kWidth = 5 * kStage;
    std::uint64_t digest = 14695981039346656037U; // FNV-1a, a value at a time
    std::mt19937 rng(20261224U);
    const auto held = [&](std::uint64_t promised) {
        if (digest == promised) return;
        std::ostringstream text;
        text << "the arithmetic's values are 0x" << std::hex << digest << ", not the promised 0x"
             << promised;
        fail(text.str());
    };
    for (const QType q : kFormats) {
        if (q == QType::NVFP4) held(kPromised);
        if (q == QType::Q4_G64_FP16) held(kPromisedNvfp4);
        if (q == QType::U4_G32_ZP_FP16) held(kPromisedQ4);
        Bits x(static_cast<std::size_t>(kTokens) * kWidth);
        for (std::uint16_t& v : x) {
            const unsigned exponent = 120U + rng() % 11U;
            v                       = static_cast<std::uint16_t>((rng() & 0x807FU) | exponent << 7);
        }
        const ring_exact::Values values = ring_exact::values(
            weight_of(q, kRows, kWidth, 7U), ring_exact::quantize(x, kWidth, kTokens));
        for (const float v : values.at) {
            digest = (digest ^ qw::detail::float_bits(v)) * 1099511628211U;
        }
    }
    held(kPromisedU4Zp);
}

} // namespace

int main() {
    check_promise();
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "ring exact: no GPU\n";
        return failures == 0 ? 77 : 1;
    }
    int codecs = 0;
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
    const char* const asked = std::getenv("NINFERNO_RING_EXACT_SEED");
    const unsigned seed =
        asked != nullptr ? static_cast<unsigned>(std::strtoul(asked, nullptr, 10)) : 20261223U;
    std::mt19937 rng(seed);
    check_quantizers(rng);
    int turn = 0;
    for (const QType q : kFormats) {
        if (!generic::ring_supports(q)) continue;
        const std::string name(format_facts(q).name);
        check_resident(name, weight_of(q, 64, 2 * kStage, 1U));
        constexpr int kTokens = 72;
        for (const int least : {3, 4, 11}) { // odd, even, odd; one tile of rows first
            const int k              = (least + 2 * pick(rng, 0, 4)) * kStage;
            const int n              = 2 * pick(rng, 20, least == 3 ? 32 : 130);
            const qw::PackedWeight w = weight_of(q, n, k, rng());
            const Bits x             = activation(rng, kTokens, k, k);
            check_weight(name, w, x, kTokens, turn++, all, rng);
        }
        {
            constexpr int kLong = 1024, kLongK = 3 * kStage;
            const Bits x = activation(rng, kLong, kLongK, kLongK);
            check_long_calls(name, weight_of(q, 2 * pick(rng, 20, 60), kLongK, rng()), x, kLong,
                             turn, rng);
            // And of a K past 12288, whose passes quantize their activation themselves on an
            // RTX 40.
            if (q == QType::GGML_Q4_K || q == QType::Q8_G32_FP16) {
                constexpr int kWideTokens = 305, kWideK = 49 * kStage;
                std::mt19937 wide(20270101U);
                check_long_calls(name, weight_of(q, 2 * pick(wide, 70, 130), kWideK, wide()),
                                 activation(wide, kWideTokens, kWideK, kWideK), kWideTokens, turn,
                                 wide);
            }
            // Whole groups of 128 rows, whose tiles take NVFP4's rows in another order on an RTX 30
            // (ring::LineArgs): of both halves of a gate and an up matrix, and with rows behind the
            // last group.
            if (q == QType::NVFP4) {
                std::mt19937 groups(20270102U);
                for (const int n : {512, 576}) {
                    constexpr int kGroupK = 4 * kStage;
                    check_weight(name + " in groups", weight_of(q, n, kGroupK, groups()),
                                 activation(groups, kTokens, kGroupK, kGroupK), kTokens, turn++,
                                 all, groups);
                }
            }
            // Rows enough for tiles that CTAs share on every board.
            check_arena_kept(name, weight_of(q, 1024, kLongK, rng()),
                             activation(rng, 160, kLongK, kLongK), 160, rng);
        }
        // The largest sums: every value the same but for its sign, which is one over all of K, over
        // whole superblocks or a value's own. An output just below the 2^21 it may reach; the
        // largest values there are, by small weights and by the largest, whose sum wraps 64 bits;
        // and weights of which a superblock with one sign is past its 2^31 places.
        constexpr int kLoud = 33, kLoudK = 17 * kStage;
        const std::uint32_t limit = qw::detail::float_bits(ring_exact::kValueLimit) - 1U;
        const std::pair<double, float> sizes[] = {{3.99, 0x1.F8p20F / (4 * kLoudK)},
                                                  {0.001, qw::detail::bits_float(limit)},
                                                  {3.99, qw::detail::bits_float(limit)},
                                                  {8.0, 1.0F}};
        for (const auto [mean, v] : sizes) {
            const qw::PackedWeight loud = loudest(q, 48, kLoudK, mean);
            const auto size =
                static_cast<std::uint16_t>(qw::detail::float_bits(v) >> 16); // toward zero
            Bits x(static_cast<std::size_t>(kLoud) * kLoudK, size);
            for (std::size_t i = 0; i < x.size(); ++i) {
                const std::size_t kind = i / kLoudK % 3;
                if (kind == 1 ? (i / kStage) % 2 != 0 : kind == 2 && rng() % 2 != 0) {
                    x[i] |= 0x8000U;
                }
            }
            check_weight(name + " of " + std::to_string(mean) + " by " + std::to_string(v), loud, x,
                         kLoud, turn++, false, rng);
        }
        std::cout << name << ": " << (failures == 0 ? "the reference's bytes" : "FAILED") << '\n';
    }
    if (failures > 0) {
        std::cerr << "ring exact: " << failures
                  << " failures; the same sample again: NINFERNO_RING_EXACT_SEED=" << seed
                  << (all ? " NINFERNO_RING_EXACT_ALL=1" : "") << '\n';
    }
    return failures == 0 ? 0 : 1;
}
