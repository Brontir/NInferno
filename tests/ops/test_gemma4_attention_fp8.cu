// gemma4_attention and gemma4_kv_append over one-byte row planes (Gemma4KvLayer's row storage:
// a code a value with an FP32 scale per row; the codes are the build's, row_codec.h: E4M3, or
// int8 on sm_75 to sm_88 builds, #619 steps 9-10).
//
// Every call appends its history and its own rows through gemma4_kv_append, attends, and reads
// the planes back. Two checks:
//   - the codec: every stored row against the BF16 row it came from (scale = absmax / 448, of a
//     row of zeros 1 / 448, and each value within half an E4M3 step of the code times the scale;
//     int8: absmax / 127 and within half a step, scale / 2);
//   - the attention: against the FP64 formula of include/ninferno/ops/gemma4_attention.h over the
//     values the kernel stages, BF16(FP32(code) * scale) from the codes and scales read back,
//     under the BF16 op criterion (a BF16 cache is checked over its BF16 rows the same way).
//     The prompt kernels weigh the values by codes, so their outputs answer to the spread of the
//     row's values around its ideal: no value further than every weight's largest rounding takes
//     it, and the errors of a call together within what independent roundings leave (weight_error).
//     Over int8 rows the bytes are the same on every board: a sum of all such calls is checked.
//     The tiles that sum in FP16 (fp16_prompt.h) are given the roundings of their sums besides.
// Geometries cover the four head widths, full and sliding layers, power-of-two and runtime GQA
// groups; T covers the decode route (T <= 16) and the prefill route, calls on and off the
// position grid, rows of zeros and rows shorter and longer than the others, and an image's block.

#include "core/device.h"
#include "ninferno/ops/gemma4_attention.h"
#include "ops/op_tester.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/softmax_attention/gemma4/fp16_prompt.h"
#include "ops/softmax_attention/gemma4/kernel.cuh"
#include "ops/softmax_attention/gemma4/launch.h"
#include "ops/softmax_attention/gemma4/prompt.h"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

// Every BF16 bit pattern in both halves, including infinities and neighboring finite
// values. Compare the packed row conversion to the old scalar saturation. Also take
// the small-scale branch on every code and straddle its boundary within each warp.
__global__ void check_prompt_halves(int* errors) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned w = i | (((i * 49581u + 1157u) & 0xffffu) << 16);
    const auto check = [&](uint2 x, float scale) {
        uint2 a = x, b = make_uint2(x.y, x.x), c = x, e = b;
        ops::gemma4_prompt_halves(a, b, c, e, scale);
        const unsigned u = ops::bf16x2_to_f16x2(x.x);
        const unsigned v = ops::bf16x2_to_f16x2(x.y);
        if (a.x != u || a.y != v || b.x != v || b.y != u || c.x != u || c.y != v || e.x != v ||
            e.y != u) {
            atomicAdd(errors, 1);
        }
    };
    check(make_uint2(w, ~w), 512.f);
    const float scales[] = {0.f,
                            -0.f,
                            0x1p-22f,
                            1.f,
                            -128.f,
                            128.f,
                            128.01f,
                            512.f,
                            CUDART_INF_F,
                            CUDART_NAN_F,
                            (i & 1u) ? 128.f : 129.f};
    for (float scale : scales) { check(ops::detail::gemma4_fp8x4_to_bf16(w, scale), scale); }
}

constexpr double kUnit     = 1.0 / 256.0;
constexpr double kSlack    = 17.0 / 16.0;
constexpr double kRelL2Max = kUnit;
constexpr double kHalfUnit = 1.0 / 2048.0; // of a sum rounded to FP16
// Half a step of an E4M3 code is a sixteenth of the weight at most, 0.0255 of it in the mean
// square; the scores' FP16 sums take the rest.
constexpr double kCodeStep = 1.0 / 12.0;
constexpr double kCodeRms  = 0.032;
// The int8 kernel's roundings are uniform: nothing but chance comes on top.
constexpr double kInt8Slack = 1.15;
constexpr int kInt8TileKeys = 32;
constexpr std::uint64_t kInt8PromptBytes =
    0x4a2a8255079936a7u; // of every coded call of this test, in order

struct Geometry {
    const char* label;
    int head_dim;
    int q_heads;
    int kv_heads;
    int window;
};

constexpr Geometry kGeometries[] = {
    {"D512 16q/2kv full", 512, 16, 2, 0},
    {"D512 12q/2kv full (group 6)", 512, 12, 2, 0},
    {"D512 16q/1kv full (group 16, Gemma 4 12B)", 512, 16, 1, 0},
    {"D256 16q/8kv W1024", 256, 16, 8, 1024},
    {"D256 12q/4kv W1024 (group 3)", 256, 12, 4, 1024},
    {"D128 32q/8kv full", 128, 32, 8, 0},
    {"D128 24q/8kv W512 (group 3)", 128, 24, 8, 512},
    {"D64 64q/8kv W128", 64, 64, 8, 128},
    {"D64 32q/8kv full", 64, 32, 8, 0},
};

struct Call {
    int tokens;
    int base;

    enum {
        Unit,   // V rows of about one length
        Short,  // some of zeros, some 2^-3 and 2^-6 of it, some with all of it in one value
        Uneven, // from 2^-8 to 2^4 of it: no caller's promise of unit length
    } values = Unit;

    bool block = false; // Gemma4AttentionMask::Block: a D256 sliding layer's image
};

// 1100 tokens: the D512 layers of groups 8 and 16 take the wide prefill tile (64 rows) from 1024.
constexpr Call kCalls[] = {{1, 0},
                           {1, 777},
                           {5, 1234},
                           {16, 2000},
                           {37, 0},
                           {300, 1100},
                           {129, 3001},
                           {1100, 2560},
                           {129, 700, Call::Short},
                           {129, 300, Call::Uneven},
                           {280, 1500, Call::Unit, true},
                           {280, 90, Call::Short, true}};

constexpr const char* kValues[] = {"", " short", " uneven"}; // Call::values

float bf16_round(float value) { return bf16_to_f32(f32_to_bf16(value)); }

// One stored code's value before the row scale, in the build's codec.
double e4m3_value(std::uint8_t code) {
    if constexpr (ops::kGemma4RowInt8) {
        return static_cast<double>(static_cast<std::int8_t>(code));
    }
    __nv_fp8_e4m3 v;
    v.__x = code;
    return static_cast<double>(static_cast<float>(v));
}

constexpr double kRowMax = ops::kGemma4RowCodeMax;

// How far a coded call's rounding may take a key's weight, and its root mean square.
struct WeightError {
    double most;
    double rms;
};

// Of a K row's values: their sizes added up, and their squares.
struct KeySums {
    double sizes   = 0.0;
    double squares = 0.0;
};

// Of the keys a row sees, `weights` (not normalized): E4M3 rounds a weight by a share of it. Int8
// codes are of one unit in a tile of 32 keys, its largest weight times V scale on 255, and Q's
// codes of the row's largest value on 127 take every score off by up to half a step of each K
// value.
std::vector<WeightError> weight_error(const std::vector<double>& weights, int first_key,
                                      const auto& value_scale, const auto& key_sums, const float* q,
                                      int D) {
    std::vector<WeightError> out(weights.size());
    if constexpr (!ops::kGemma4RowInt8) {
        for (std::size_t i = 0; i < weights.size(); ++i) {
            out[i] = {kCodeStep * weights[i], kCodeRms * weights[i]};
        }
        return out;
    }
    double most = 0.0;
    for (int d = 0; d < D; ++d) { most = std::max(most, std::abs(double(q[d]))); }
    const double step = most / 127.0;
    for (std::size_t begin = 0; begin < weights.size();) {
        const int tile  = (first_key + static_cast<int>(begin)) / kInt8TileKeys;
        std::size_t end = begin;
        double unit     = 0.0;
        while (end < weights.size() &&
               (first_key + static_cast<int>(end)) / kInt8TileKeys == tile) {
            unit = std::max(unit, weights[end] * value_scale(first_key + static_cast<int>(end)));
            ++end;
        }
        unit /= 255.0;
        for (; begin < end; ++begin) {
            const int key      = first_key + static_cast<int>(begin);
            const KeySums& k   = key_sums(key);
            const double code  = unit / value_scale(key);
            const double score = step * std::sqrt(k.squares / 12.0);
            out[begin]         = {0.5 * code + weights[begin] * std::expm1(0.5 * step * k.sizes),
                                  kInt8Slack * std::hypot(code / std::sqrt(12.0), weights[begin] * score)};
        }
    }
    return out;
}

// `body(i)` for i below `count`, on every core of the host: the formula over 4000 keys, 512 values
// each, takes minutes on one.
template <typename Body>
void on_every_core(int count, const Body& body) {
    std::atomic<int> next{0};
    std::vector<std::thread> workers;
    for (unsigned n = std::max(1U, std::thread::hardware_concurrency()); n > 0; --n) {
        workers.emplace_back([&] {
            for (int i = next++; i < count; i = next++) { body(i); }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
}

// What the outputs of one token are off by.
struct TokenCheck {
    std::int64_t bad = 0, non_finite = 0;
    long double err_sq = 0.0L, ideal_sq = 0.0L, coded_sq = 0.0L;
    double worst = 0.0;
};

// FNV-1a over the outputs of the coded calls, a call's own and all of them.
constexpr std::uint64_t kSumStart = 14695981039346656037u, kSumStep = 1099511628211u;
int coded_calls           = 0;
std::uint64_t coded_bytes = kSumStart; // of the prompt kernels' calls

int run(const Geometry& g, const Call& call) {
    const int D = g.head_dim, Hq = g.q_heads, Hkv = g.kv_heads, W = g.window, T = call.tokens;
    const int p0 = call.base, top = p0 + T;
    const ops::Gemma4AttentionEnvelope envelope{static_cast<std::uint32_t>(top), T,
                                                call.values != Call::Uneven};
    const int capacity = W > 0 ? W + T - 1 : top;
    const int pos_lo   = W > 0 ? std::max(0, p0 - capacity) : 0;
    const int G        = Hq / Hkv;
    const auto mask =
        call.block ? ops::Gemma4AttentionMask::Block : ops::Gemma4AttentionMask::Causal;
    std::mt19937 rng(static_cast<std::uint32_t>(D * 131 + Hq * 17 + T * 7 + p0));
    std::uniform_real_distribution<float> unit(-1.0F, 1.0F);

    // Rows of positions [pos_lo, top): K near unit scale with an occasional outlier feature, V
    // with a per-(head, feature) bias.
    const int rows = top - pos_lo;
    std::vector<float> k(static_cast<std::size_t>(rows) * Hkv * D), v(k.size());
    std::vector<float> bias(static_cast<std::size_t>(Hkv) * D);
    for (float& b : bias) { b = 0.5F * unit(rng); }
    for (std::size_t i = 0; i < k.size(); ++i) {
        const float outlier = (i % 97 == 5) ? 12.0F : 1.0F;
        k[i] = bf16_round(outlier * unit(rng));
        v[i] = bf16_round(bias[i % bias.size()] + unit(rng));
        if (call.values != Call::Unit) {
            const bool any            = call.values == Call::Uneven;
            const std::size_t row     = i / static_cast<std::size_t>(D);
            constexpr float kShort[]  = {0.0F, 0x1p-3F, 0x1p-6F};
            constexpr float kUneven[] = {0.0F, 0x1p-8F, 0x1p4F};
            if (row % 11 < 3) { v[i] *= (any ? kUneven : kShort)[row % 11]; }
            if (row % 11 == 3 && !any) {
                v[i] = i % D == row % D ? bf16_round(std::sqrt(static_cast<float>(D))) : 0.0F;
            }
            if (row % 13 == 6) { k[i] = 0.0F; }
        }
    }
    std::vector<float> q(static_cast<std::size_t>(T) * Hq * D);
    const float q_amp = 6.0F / std::sqrt(static_cast<float>(D));
    for (float& x : q) { x = bf16_round(q_amp * unit(rng)); }

    DeviceBuffer ck(static_cast<std::size_t>(D) * capacity * Hkv);
    DeviceBuffer cv(ck.bytes);
    DeviceBuffer ks(sizeof(float) * capacity * Hkv), vs(ks.bytes);
    CUDA_CHECK(cudaMemset(ck.p, 0, ck.bytes));
    CUDA_CHECK(cudaMemset(cv.p, 0, cv.bytes));
    CUDA_CHECK(cudaMemset(ks.p, 0, ks.bytes));
    CUDA_CHECK(cudaMemset(vs.p, 0, vs.bytes));
    const ops::Gemma4KvLayer layer{
        .k       = Tensor(ck.p, ops::kGemma4RowDtype, {D, capacity, Hkv}),
        .v       = Tensor(cv.p, ops::kGemma4RowDtype, {D, capacity, Hkv}),
        .window  = W,
        .k_scale = Tensor(ks.p, DType::FP32, {capacity, Hkv}),
        .v_scale = Tensor(vs.p, DType::FP32, {capacity, Hkv}),
        .turned  = ops::kGemma4RowInt8, // random rows are the same in any basis
    };
    // Appends positions [from, to) in chunks the ring holds.
    const auto append = [&](int from, int to) {
        const int chunk = std::min(capacity, 256);
        for (int a = from; a < to; a += chunk) {
            const int n = std::min(chunk, to - a);
            std::vector<std::uint16_t> kb(static_cast<std::size_t>(n) * Hkv * D), vb(kb.size());
            std::vector<int> pos(static_cast<std::size_t>(n));
            for (int t = 0; t < n; ++t) {
                pos[static_cast<std::size_t>(t)] = a + t;
                for (std::size_t i = 0; i < static_cast<std::size_t>(Hkv) * D; ++i) {
                    const std::size_t src = static_cast<std::size_t>(a + t - pos_lo) * Hkv * D + i;
                    kb[static_cast<std::size_t>(t) * Hkv * D + i] = f32_to_bf16(k[src]);
                    vb[static_cast<std::size_t>(t) * Hkv * D + i] = f32_to_bf16(v[src]);
                }
            }
            DeviceBuffer dk = to_device(kb), dv = to_device(vb), dp = to_device(pos);
            ops::gemma4_kv_append(Tensor(dk.p, DType::BF16, {D, Hkv, n}),
                                  Tensor(dv.p, DType::BF16, {D, Hkv, n}),
                                  Tensor(dp.p, DType::I32, {n}), layer, nullptr);
            cuda_synchronize();
        }
    };
    append(pos_lo, p0);
    append(p0, top); // the call's own rows (one append of T <= capacity rows)

    std::vector<std::uint16_t> qb(q.size());
    for (std::size_t i = 0; i < q.size(); ++i) { qb[i] = f32_to_bf16(q[i]); }
    std::vector<int> positions(static_cast<std::size_t>(T));
    for (int t = 0; t < T; ++t) { positions[static_cast<std::size_t>(t)] = p0 + t; }
    DeviceBuffer dq = to_device(qb), dpos = to_device(positions);
    DeviceBuffer dout(static_cast<std::size_t>(T) * Hq * D * 2);
    WorkspaceArena workspace(
        std::max<std::size_t>(1, ops::gemma4_attention_workspace_bytes(D, Hq, Hkv, envelope)));
    Tensor out(dout.p, DType::BF16, {D, Hq, T});
    ops::gemma4_attention(Tensor(dq.p, DType::BF16, {D, Hq, T}), Tensor(dpos.p, DType::I32, {T}),
                          layer, 1.0F, envelope, workspace, out, nullptr, mask);
    cuda_synchronize();
    const bool one_length = layer.turned || envelope.unit_values;
    const bool prompt     = ops::detail::gemma4_prompt_takes(NINFERNO_BUILD_ARCH, D, Hq, Hkv, W, T,
                                                             one_length, /*sinks=*/false);
    const bool step       = T <= ops::detail::kGemma4DecodeMaxTokens &&
                      ops::detail::gemma4_step_takes(NINFERNO_BUILD_ARCH, D, Hq, Hkv, W, one_length,
                                                     /*sinks=*/false);
    const bool coded = prompt || step;
    // A prompt tile whose products are summed in FP16.
    const bool half =
        !coded && T > ops::detail::kGemma4DecodeMaxTokens && !ops::invariant_routes_active() &&
        ops::detail::gemma4_fp16_sums(NINFERNO_BUILD_ARCH, D, ops::detail::gemma4_tall_window(W));
    // A D512 prefill call: the 32-row and the 64-row (wide) tile must give the same bytes, and a
    // tall tile of 128 rows (outside the invariant routes) those of the one of 256 (the
    // appended rows are already in the planes; the attention alone runs again under each). Only
    // where this build runs the wide tile for the call (FP8 hardware, a tile that fits, group 8 or
    // 16, a full layer): elsewhere both runs would be the narrow tile, and the row says so.
    std::int64_t slices_differ = 0;
    const char* slices_note    = "";
    if ((D == 512 || half) && T > 16) {
        using ops::detail::Gemma4PrefillSlices;

        // The override back to Auto on every exit, an exception's too.
        struct SlicesOverride {
            explicit SlicesOverride(Gemma4PrefillSlices slices) {
                ops::detail::gemma4_attention_set_prefill_slices(slices);
            }

            ~SlicesOverride() {
                ops::detail::gemma4_attention_set_prefill_slices(Gemma4PrefillSlices::Auto);
            }

            SlicesOverride(const SlicesOverride&)            = delete;
            SlicesOverride& operator=(const SlicesOverride&) = delete;
        };

        const auto wide_runs = [&](Gemma4PrefillSlices slices) {
            const SlicesOverride scope(slices);
            return ops::detail::gemma4_attention_prefill_wide(D, Hq, Hkv, W, T, true);
        };
        const auto under = [&](Gemma4PrefillSlices slices) {
            const SlicesOverride scope(slices);
            // D = 512: the profile where these tiles take the call everywhere.
            std::optional<ops::ScopedInvariantRoutes> profile;
            if (D == 512) { profile.emplace(); }
            DeviceBuffer o(dout.bytes);
            Tensor ot(o.p, DType::BF16, {D, Hq, T});
            ops::gemma4_attention(Tensor(dq.p, DType::BF16, {D, Hq, T}),
                                  Tensor(dpos.p, DType::I32, {T}), layer, 1.0F, envelope, workspace,
                                  ot, nullptr);
            cuda_synchronize();
            return from_device<std::uint16_t>(o, o.bytes / 2);
        };
        if (wide_runs(Gemma4PrefillSlices::Narrow)) {
            slices_differ = -1; // the Narrow override ran the wide tile: a failure of its own
            slices_note   = " (Narrow ran the wide tile)";
        } else if (!wide_runs(Gemma4PrefillSlices::Wide)) {
            slices_note = " (skipped: no wide tile for this call in this build)";
        } else {
            const auto narrow = under(Gemma4PrefillSlices::Narrow);
            const auto wide   = under(Gemma4PrefillSlices::Wide);
            for (std::size_t i = 0; i < narrow.size(); ++i) {
                slices_differ += narrow[i] != wide[i];
                if (narrow[i] != wide[i] && slices_differ <= 8) {
                    const std::size_t at = i / D;
                    std::printf("    token %zu head %zu dim %zu: %04x narrow, %04x wide\n", at / Hq,
                                at % Hq, i % D, narrow[i], wide[i]);
                }
            }
            if (half) { // and the wide one's work in spans
                ops::detail::gemma4_attention_set_prefill_chain(
                    ops::detail::Gemma4PrefillChain::On);
                const auto spans = under(Gemma4PrefillSlices::Wide);
                ops::detail::gemma4_attention_set_prefill_chain(
                    ops::detail::Gemma4PrefillChain::Auto);
                for (std::size_t i = 0; i < narrow.size(); ++i) {
                    slices_differ += narrow[i] != spans[i];
                }
            }
            slices_note = " (wide tile ran)";
        }
    }

    // Represented rows of the positions the ring holds, and the codec check against the source.
    const auto codes_k  = from_device<std::uint8_t>(ck, ck.bytes);
    const auto codes_v  = from_device<std::uint8_t>(cv, cv.bytes);
    const auto scales_k = from_device<float>(ks, static_cast<std::size_t>(capacity) * Hkv);
    const auto scales_v = from_device<float>(vs, static_cast<std::size_t>(capacity) * Hkv);
    const int held_lo   = std::max(pos_lo, top - capacity);
    std::vector<double> rk(static_cast<std::size_t>(rows) * Hkv * D), rv(rk.size());
    int codec_bad = 0;
    for (int p = held_lo; p < top; ++p) {
        for (int h = 0; h < Hkv; ++h) {
            const std::size_t row  = static_cast<std::size_t>(h) * capacity + p % capacity;
            const std::size_t src  = (static_cast<std::size_t>(p - pos_lo) * Hkv + h) * D;
            for (int plane = 0; plane < 2; ++plane) {
                const auto& codes  = plane == 0 ? codes_k : codes_v;
                const float scale  = (plane == 0 ? scales_k : scales_v)[row];
                const auto& orig   = plane == 0 ? k : v;
                auto& represented  = plane == 0 ? rk : rv;
                double absmax      = 0.0;
                for (int d = 0; d < D; ++d) { absmax = std::max(absmax, std::abs(double(orig[src + d]))); }
                if (absmax == 0.0) { absmax = 1.0; }
                if (std::abs(double(scale) - absmax / kRowMax) > 1e-6 * absmax / kRowMax + 1e-30) {
                    if (codec_bad++ < 4) {
                        std::printf("    scale of p=%d h=%d plane %d: %.9g, expected %.9g\n", p, h,
                                    plane, double(scale), absmax / kRowMax);
                    }
                }
                for (int d = 0; d < D; ++d) {
                    const double value = double(scale) * e4m3_value(codes[row * D + d]);
                    // The kernel stages BF16(FP32(code) * scale) into its BF16 tile, as the BF16
                    // cache holds BF16 rows: the oracle attends over exactly those values, and
                    // the BF16 profile's criterion applies unchanged.
                    represented[src + d] =
                        bf16_round(static_cast<float>(e4m3_value(codes[row * D + d])) * scale);
                    const double x       = orig[src + d];
                    // E4M3: half a step (3 mantissa bits) of x, or of the smallest normal; int8:
                    // half a code step, scale / 2.
                    const double limit =
                        ops::kGemma4RowInt8
                            ? double(scale) * 0.5 * 1.0001 + 1e-30
                            : std::max(std::abs(x) * 0x1p-4, double(scale) * 0x1p-9) * 1.0001;
                    if (!(std::abs(value - x) <= limit)) {
                        if (codec_bad++ < 4) {
                            std::printf("    code of p=%d h=%d d=%d plane %d: %.6g for %.6g\n", p,
                                        h, d, plane, value, x);
                        }
                    }
                }
            }
        }
    }

    // FP64 oracle over the staged values.
    const auto got   = from_device_bf16(dout, static_cast<std::size_t>(T) * Hq * D);
    double v_max     = 0.0;
    for (const double x : rv) { v_max = std::max(v_max, std::abs(x)); }
    std::vector<KeySums> k_sums(coded ? rk.size() / D : 0);
    for (std::size_t i = 0; i < k_sums.size() * D; ++i) {
        k_sums[i / D].sizes += std::abs(rk[i]);
        k_sums[i / D].squares += rk[i] * rk[i];
    }
    // Of a long coded call every eighth token: its check goes over the keys twice.
    const int stride = coded && T > 300 ? 8 : 1;
    std::vector<TokenCheck> checks(static_cast<std::size_t>((T + stride - 1) / stride));
    on_every_core(static_cast<int>(checks.size()), [&](int n) {
        TokenCheck& of = checks[static_cast<std::size_t>(n)];
        std::vector<double> weights, sum(static_cast<std::size_t>(D)), distance(sum.size());
        std::vector<double> rounded; // half: what a score's roundings take it off by, at most
        const int t    = n * stride;
        const int p    = p0 + t;
        const int j_lo = W > 0 ? std::max(0, p - W + 1) : 0;
        const int j_hi = call.block ? top - 1 : p;
        for (int head = 0; head < Hq; ++head) {
            const int kvh = head / G;
            const float* qr = q.data() + (static_cast<std::size_t>(t) * Hq + head) * D;
            weights.assign(static_cast<std::size_t>(j_hi - j_lo + 1), 0.0);
            rounded.assign(weights.size(), 0.0);
            double maximum = -1e300;
            for (int j = j_lo; j <= j_hi; ++j) {
                const double* kr = rk.data() + (static_cast<std::size_t>(j - pos_lo) * Hkv + kvh) * D;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += double(qr[d]) * kr[d];
                    if (half && d % 16 == 15) {
                        rounded[static_cast<std::size_t>(j - j_lo)] += kHalfUnit * std::abs(dot);
                    }
                }
                weights[static_cast<std::size_t>(j - j_lo)] = dot;
                maximum = std::max(maximum, dot);
            }
            double denominator = 0.0;
            for (double& w : weights) {
                w = std::exp(w - maximum);
                denominator += w;
            }
            std::fill(sum.begin(), sum.end(), 0.0);
            for (int j = j_lo; j <= j_hi; ++j) {
                const double* vr = rv.data() + (static_cast<std::size_t>(j - pos_lo) * Hkv + kvh) * D;
                const double w   = weights[static_cast<std::size_t>(j - j_lo)];
                for (int d = 0; d < D; ++d) { sum[static_cast<std::size_t>(d)] += w * vr[d]; }
            }
            for (double& x : sum) { x /= denominator; }
            // How far the weights' roundings may take a row's values.
            if (half) {
                std::fill(distance.begin(), distance.end(), 0.0);
                for (int j = j_lo; j <= j_hi; ++j) {
                    const auto at = static_cast<std::size_t>(j - j_lo);
                    const double* vr =
                        rv.data() + (static_cast<std::size_t>(j - pos_lo) * Hkv + kvh) * D;
                    for (int d = 0; d < D; ++d) {
                        distance[static_cast<std::size_t>(d)] +=
                            std::expm1(rounded[at]) * weights[at] / denominator *
                            std::abs(vr[d] - sum[static_cast<std::size_t>(d)]);
                    }
                }
                // The weight itself, and an output's sum after each of a tile's steps of 16 keys.
                for (double& x : distance) {
                    x += (1 + ops::detail::kGemma4TallKeys / 16) * kHalfUnit * v_max;
                }
            } else if (coded) {
                const auto key_sums = [&](int j) -> const KeySums& {
                    return k_sums[static_cast<std::size_t>(j - pos_lo) * Hkv + kvh];
                };
                const auto value_scale = [&](int j) {
                    return double(
                        scales_v[static_cast<std::size_t>(kvh) * capacity + j % capacity]);
                };
                const auto off = weight_error(weights, j_lo, value_scale, key_sums, qr, D);
                std::fill(distance.begin(), distance.end(), 0.0);
                for (int j = j_lo; j <= j_hi; ++j) {
                    const double* vr =
                        rv.data() + (static_cast<std::size_t>(j - pos_lo) * Hkv + kvh) * D;
                    const WeightError& w = off[static_cast<std::size_t>(j - j_lo)];
                    for (int d = 0; d < D; ++d) {
                        const double away =
                            std::abs(vr[d] - sum[static_cast<std::size_t>(d)]) / denominator;
                        distance[static_cast<std::size_t>(d)] += w.most * away;
                        of.coded_sq += static_cast<long double>(w.rms * away) * (w.rms * away);
                    }
                }
            }
            for (int d = 0; d < D; ++d) {
                const double ideal = sum[static_cast<std::size_t>(d)];
                const double value = got[(static_cast<std::size_t>(t) * Hq + head) * D + d];
                if (!std::isfinite(value)) {
                    ++of.non_finite;
                    continue;
                }
                const double error = std::abs(value - ideal);
                double limit       = kSlack * kUnit * (v_max + std::abs(ideal));
                if (coded || half) { limit += distance[static_cast<std::size_t>(d)]; }
                of.worst = std::max(of.worst, error / limit);
                of.bad += error > limit ? 1 : 0;
                of.err_sq += static_cast<long double>(error) * error;
                of.ideal_sq += static_cast<long double>(ideal) * ideal;
            }
        }
    });
    std::int64_t bad = 0, non_finite = 0;
    long double err_sq = 0.0L, ideal_sq = 0.0L, coded_sq = 0.0L;
    double worst = 0.0;
    for (const TokenCheck& of : checks) {
        bad += of.bad;
        non_finite += of.non_finite;
        err_sq += of.err_sq;
        ideal_sq += of.ideal_sq;
        coded_sq += of.coded_sq;
        worst = std::max(worst, of.worst);
    }
    // The codes' part of the errors: without what BF16 outputs round.
    const long double coded_err_sq =
        std::max(0.0L, err_sq - ideal_sq * (0.25L * kUnit * kUnit / 3.0L));
    const double code_rms =
        coded ? std::sqrt(double(coded_err_sq)) / std::max(std::sqrt(double(coded_sq)), 1e-300)
              : 0.0;
    const double rel_l2 = std::sqrt(double(err_sq)) / std::max(std::sqrt(double(ideal_sq)), 1e-300);
    const bool pass     = bad == 0 && non_finite == 0 &&
                      (coded ? code_rms <= 1.0 : rel_l2 <= kRelL2Max) && codec_bad == 0 &&
                      slices_differ == 0;
    std::printf("  %-32s T=%-4d base=%-5d C=%-5d%s%s worst=%.3f rel_l2=%.2e codec_bad=%d "
                "narrow_vs_wide_differ=%lld%s%s",
                g.label, T, p0, capacity, kValues[call.values], call.block ? " block" : "", worst,
                rel_l2, codec_bad, static_cast<long long>(slices_differ), slices_note,
                pass ? "" : "  FAIL");
    if (step) {
        std::printf(" (a decode call, weights in codes: %.2f of the rms allowed)", code_rms);
    }
    if (prompt) {
        std::uint64_t own = kSumStart;
        for (const auto x :
             from_device<std::uint16_t>(dout, static_cast<std::size_t>(T) * Hq * D)) {
            coded_bytes = (coded_bytes ^ x) * kSumStep;
            own         = (own ^ x) * kSumStep;
        }
        std::printf(" (weights in codes: %.2f of the rms allowed; bytes %016llx)", code_rms,
                    static_cast<unsigned long long>(own));
        ++coded_calls;
    }
    std::printf("\n");
    return pass ? 0 : 1;
}

} // namespace

int main() {
    if (ninferno::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    try {
        if constexpr (ops::kGemma4BuildArch >= 80) {
            DeviceBuffer errors = to_device(std::vector<int>{0});
            check_prompt_halves<<<256, 256>>>(static_cast<int*>(errors.p));
            CUDA_CHECK(cudaGetLastError());
            const int different = from_device<int>(errors, 1)[0];
            std::printf("  FP16 prompt cache conversion: %d mismatches\n", different);
            failures += different != 0;
        }
        for (const Geometry& g : kGeometries) {
            for (const Call& c : kCalls) {
                if (c.block && (g.head_dim != 256 || g.window == 0)) { continue; }
                failures += run(g, c);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "exception: " << e.what() << '\n';
        return 1;
    }
    if (ops::kGemma4RowInt8 && coded_calls > 0) {
        const bool same = coded_bytes == kInt8PromptBytes;
        std::printf("  %d coded calls, their bytes 0x%016llx%s\n", coded_calls,
                    static_cast<unsigned long long>(coded_bytes),
                    same ? "" : "  FAIL: other than on every other board");
        failures += same ? 0 : 1;
    }
    std::printf("gemma4_attention fp8: %s (%d failures)\n", failures == 0 ? "passed" : "FAILED",
                failures);
    return failures == 0 ? 0 : 1;
}
