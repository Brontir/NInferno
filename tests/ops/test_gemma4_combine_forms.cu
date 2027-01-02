// The decode combine of Gemma 4's attention (gemma4/kernel.cuh) in every form (kGemma4CombineForms)
// against the kernel the forms replaced, bit for bit: one CTA of eight warps with 24 splits a warp,
// master's code at 3378c6172, renamed. The forms spread the eight chains of splits over four or
// eight warps and load a split's maximum and sum once a warp; none of it may change an output's
// bytes. Split counts of one to 300 (past the last form's 192, and its lanes' 256), short contexts
// whose splits past the live count hold NaN, splits without a visible key (maximum -inf), several
// tokens and batch rows, runtime and compiled groups, a 64-wide head, attention sinks.

#include "core/arena.h"
#include "core/device.h"
#include "ops/softmax_attention/gemma4/kernel.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace ninferno::ops {

inline constexpr int kLegacyWarps = 8;
inline constexpr int kLegacyBatch = 24;

template <class Geo, int Bc>
__launch_bounds__(kLegacyWarps * 32) __global__
    void legacy_combine_kernel(const Gemma4AttentionArgs args) {
    // A programmatic dependent (a decode projection of the output) may launch now: it waits for
    // this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // Launched as the attention grid's dependent (where the device has PDL): the partials are
    // its output.
    pdl::wait_for_dependencies();
    constexpr int D     = Geo::D;
    constexpr int Warps = kLegacyWarps;
    constexpr int Batch = kLegacyBatch;
    const float NegInf  = -CUDART_INF_F;

    __shared__ float max_s[Warps];
    __shared__ float4 acc_s[Warps][32];
    __shared__ float l_s[Warps];

    const int tid             = static_cast<int>(threadIdx.x);
    const int warp            = tid >> 5;
    const int lane            = tid & 31;
    const int head            = static_cast<int>(blockIdx.y);
    const int tokens          = args.tokens;
    const int batch_row       = static_cast<int>(blockIdx.z) / tokens;
    const int token           = static_cast<int>(blockIdx.z) - batch_row * tokens;
    const Gemma4BatchRow row_ = gemma4_batch_row(args, batch_row, Geo::D);
    const Gemma4Group<Geo> group{args.q_heads / args.kv_heads};
    const int G          = group.size();
    const int kv_head    = group.token(head);
    const int rows_total = tokens * G;
    const int row        = token * G + group.member(head);
    const int feature    = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    const bool in_head   = feature < D; // a 64-wide head leaves half the lanes idle

    // Partial row of split s: (s * Hkv + kv_head) * rows_total + row.
    const std::int64_t split_stride = static_cast<std::int64_t>(args.kv_heads) * rows_total;
    const std::int64_t first_row    = static_cast<std::int64_t>(kv_head) * rows_total + row;

    int lo = 0, hi = 0, begin = 0, end = 0, active = 0;
    gemma4_union_range(row_.positions, tokens, args.window, lo, hi);
    gemma4_split_range(lo, hi, args.splits, Bc, 0, begin, end, active);

    // This warp's first Batch splits: every load in flight together.
    float m_b[Batch];
    float l_b[Batch];
    float4 x_b[Batch];
#pragma unroll
    for (int i = 0; i < Batch; ++i) {
        const int split = warp + i * Warps;
        if (split >= active) { break; }
        const std::int64_t index = first_row + split * split_stride;
        m_b[i]                   = row_.partial_m[index];
        l_b[i]                   = row_.partial_l[index];
        x_b[i] = in_head ? *reinterpret_cast<const float4*>(row_.partial_acc + index * D + feature)
                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m_max = NegInf;
#pragma unroll
    for (int i = 0; i < Batch; ++i) {
        if (warp + i * Warps >= active) { break; }
        m_max = fmaxf(m_max, m_b[i]);
    }
    // Splits past the batch, if any: the block's threads stride over them.
    if (active > Warps * Batch) {
        for (int split = Warps * Batch + tid; split < active; split += Warps * 32) {
            m_max = fmaxf(m_max, row_.partial_m[first_row + split * split_stride]);
        }
        m_max = warp_max(m_max);
    }
    if (lane == 0) { max_s[warp] = m_max; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < Warps; ++w) { m_max = fmaxf(m_max, max_s[w]); }

    float4 acc      = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float l_sum     = 0.0f;
    const auto fold = [&](float m, float l, const float4& x) {
        const float w = m == NegInf ? 0.0f : exp2_approx(m - m_max);
        l_sum         = __fmaf_rn(w, l, l_sum);
        acc.x         = __fmaf_rn(w, x.x, acc.x);
        acc.y         = __fmaf_rn(w, x.y, acc.y);
        acc.z         = __fmaf_rn(w, x.z, acc.z);
        acc.w         = __fmaf_rn(w, x.w, acc.w);
    };
#pragma unroll
    for (int i = 0; i < Batch; ++i) {
        if (warp + i * Warps >= active) { break; }
        fold(m_b[i], l_b[i], x_b[i]);
    }
#pragma unroll 4
    for (int split = warp + Warps * Batch; split < active; split += Warps) {
        const std::int64_t index = first_row + split * split_stride;
        fold(row_.partial_m[index], row_.partial_l[index],
             in_head ? *reinterpret_cast<const float4*>(row_.partial_acc + index * D + feature)
                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
    acc_s[warp][lane] = acc;
    if (lane == 0) { l_s[warp] = l_sum; }
    __syncthreads();
    if (warp != 0) { return; }
    float total_l = 0.0f;
#pragma unroll
    for (int w = 0; w < Warps; ++w) {
        const float4 x = acc_s[w][lane];
        if (w != 0) {
            acc.x += x.x;
            acc.y += x.y;
            acc.z += x.z;
            acc.w += x.w;
        }
        total_l += l_s[w];
    }
    if (args.sinks != nullptr) {
        total_l += exp2_approx(args.sinks[head] * 1.4426950408889634074f - m_max);
    }
    const float inv = 1.0f / total_l;
    if (!in_head) { return; }
    __nv_bfloat16* dst =
        row_.out + (static_cast<std::int64_t>(token) * args.q_heads + head) * D + feature;
    store_vec(dst, make_uint2(pack_bf16x2(acc.x * inv, acc.y * inv),
                              pack_bf16x2(acc.z * inv, acc.w * inv)));
}

} // namespace ninferno::ops

namespace {

using namespace ninferno;
using namespace ninferno::ops;

// Check the shortcut against the producer's rounded key counts in 64 bits.
template <int Bc>
int check_live_counts() {
    constexpr auto limit = std::numeric_limits<int>::max();
    static_assert(!gemma4_bounded_window<Bc>(64, 1, 0));
    static_assert(!gemma4_bounded_window<Bc>(64, 2, 1));
    static_assert(!gemma4_bounded_window<Bc>(1, 1, limit));
    static_assert(gemma4_bounded_window<Bc>(limit, 1, limit));
    const auto check = [](int position, int window, int splits) {
        const auto up     = [](std::int64_t n, int d) { return (n + d - 1) / d; };
        const auto length = std::min<std::int64_t>(static_cast<std::int64_t>(position) + 1, window);
        const auto chunk  = up(std::max<std::int64_t>(1, up(length, splits)), Bc) * Bc;
        const auto want   = (length + chunk - 1) / chunk;
        const int got     = gemma4_bounded_count<Bc>(position, window, splits);
        if (got == want) { return 0; }
        std::printf("FAIL Bc %d, position %d, window %d, splits %d: got %d, expected %d\n", Bc,
                    position, window, splits, got, static_cast<int>(want));
        return 1;
    };
    for (int splits = 1; splits <= 300; ++splits) {
        const int bound = Bc * splits * 2;
        if (!gemma4_bounded_window<Bc>(splits, 1, bound) ||
            gemma4_bounded_window<Bc>(splits, 1, bound + 1)) {
            std::printf("FAIL window bound Bc %d, splits %d\n", Bc, splits);
            return 1;
        }
        for (int tiles = 0; tiles < 2 * splits; ++tiles) {
            if (check(Bc * tiles, bound, splits) || check(Bc * (tiles + 1) - 1, bound, splits) ||
                check(limit, Bc * tiles + 1, splits)) {
                return 1;
            }
        }
    }
    return check(limit, limit, limit);
}

constexpr int kBc = 32; // the keys a split's range is a multiple of

struct Case {
    int q_heads, kv_heads, tokens, rows, splits;
    int position; // of the first row's first token; the next rows' lie 37 before it each
    int window;
};

using Kernel = void (*)(Gemma4AttentionArgs);

struct Form {
    std::string name;
    Kernel kernel = nullptr;
    int threads   = 0;
    int splits    = 0; // that it takes in one round trip
};

template <class Geo>
std::vector<Form> forms(const Gemma4AttentionArgs& args) {
    return [&]<int... I>(std::integer_sequence<int, I...>) {
        const auto form = [&]<int Index>() {
            constexpr Gemma4CombineForm f = kGemma4CombineForms[Index];
            return Form{std::to_string(f.warps) + " warps of " + std::to_string(f.batch),
                        gemma4_combine_for<Geo, kBc, f.warps, f.batch, f.registers>(
                            args.splits, args.tokens, args.window),
                        f.warps * 32, f.splits()};
        };
        auto result = std::vector<Form> { form.template operator()<I>()... };
        result.push_back(
            {"feature stripes",
             gemma4_combine_for<Geo, kBc, 4, 4, 88>(args.splits, args.tokens, args.window), 128,
             16});
        return result;
    }(std::make_integer_sequence<int, kGemma4CombineFormCount>{});
}

template <class T>
DeviceBuffer on_device(const std::vector<T>& host) {
    DeviceBuffer buffer(host.size() * sizeof(T));
    buffer.copy_from_host(host.data(), buffer.bytes);
    return buffer;
}

template <class Geo>
int check(const Case& c, std::uint32_t seed) {
    constexpr int D         = Geo::D;
    const std::string label = "D " + std::to_string(D) + ", " + std::to_string(c.q_heads) + "/" +
                              std::to_string(c.kv_heads) + " heads, " + std::to_string(c.rows) +
                              " x " + std::to_string(c.tokens) + " tokens, " +
                              std::to_string(c.splits) + " splits at " + std::to_string(c.position);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::uniform_real_distribution<float> uniform;
    std::vector<int> positions;
    for (int r = 0; r < c.rows; ++r) {
        for (int t = 0; t < c.tokens; ++t) {
            positions.push_back(std::max(0, c.position - 37 * r) + t);
        }
    }
    // The partials, [rows][splits][q_heads * tokens]: the splits past a row's live ones are NaN.
    const int lines = c.q_heads * c.tokens;
    std::vector<float> acc, m, l;
    for (int r = 0; r < c.rows; ++r) {
        const int first = positions[r * c.tokens], keys_end = first + c.tokens;
        const int keys  = keys_end - (c.window > 0 ? std::max(0, first - c.window + 1) : 0);
        const int chunk = ((keys + c.splits - 1) / c.splits + kBc - 1) / kBc * kBc;
        const int live  = (keys + chunk - 1) / chunk;
        for (int line = 0; line < c.splits * lines; ++line) {
            const bool past      = line >= live * lines;
            constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
            const bool blind     = uniform(rng) < 0.05F; // no visible key
            m.push_back(past    ? kNan
                        : blind ? -std::numeric_limits<float>::infinity()
                                : 20.0F + 6.0F * normal(rng));
            l.push_back(past ? kNan : 0.1F + 4.0F * uniform(rng));
            for (int d = 0; d < D; ++d) acc.push_back(past ? kNan : 3.0F * normal(rng));
        }
    }
    std::vector<float> sinks(static_cast<std::size_t>(c.q_heads));
    for (float& v : sinks) v = normal(rng);

    const DeviceBuffer d_acc = on_device(acc), d_m = on_device(m), d_l = on_device(l),
                       d_positions = on_device(positions), d_sinks = on_device(sinks);
    std::vector<std::uint16_t> host(static_cast<std::size_t>(c.rows) * lines * D);
    DeviceBuffer out(host.size() * sizeof(std::uint16_t));
    Gemma4AttentionArgs args{};
    args.positions   = static_cast<const std::int32_t*>(d_positions.p);
    args.out         = static_cast<__nv_bfloat16*>(out.p);
    args.partial_acc = static_cast<float*>(d_acc.p);
    args.partial_m   = static_cast<float*>(d_m.p);
    args.partial_l   = static_cast<float*>(d_l.p);
    args.tokens      = c.tokens;
    args.window      = c.window;
    args.splits      = c.splits;
    args.q_heads     = c.q_heads;
    args.kv_heads    = c.kv_heads;
    const auto run   = [&](Kernel kernel, int threads) {
        CUDA_CHECK(cudaMemsetAsync(out.p, 0x5a, out.bytes, nullptr));
        kernel<<<dim3((D + 127) / 128, c.q_heads, c.tokens * c.rows), threads>>>(args);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        out.copy_to_host(host.data(), out.bytes);
        return host;
    };
    int failures = 0;
    for (const bool sinks_on : {false, true}) {
        args.sinks      = sinks_on ? static_cast<const float*>(d_sinks.p) : nullptr;
        const auto want = run(legacy_combine_kernel<Geo, kBc>, kLegacyWarps * 32);
        for (const Form& form : forms<Geo>(args)) {
            if (form.splits < c.splits && form.splits != kGemma4CombineMostSplits) { continue; }
            if (run(form.kernel, form.threads) == want) { continue; }
            std::printf("FAIL %s%s: %s\n", label.c_str(), sinks_on ? ", sinks" : "",
                        form.name.c_str());
            ++failures;
        }
    }
    return failures;
}

} // namespace

int main() {
    if (check_live_counts<8>() || check_live_counts<16>() || check_live_counts<32>()) { return 1; }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    int failures       = 0;
    std::uint32_t seed = 1;
    // The first window no longer bounded by two tiles must select the general path.
    for (int splits : {8, 9, 48, 49, 64, 65, 128, 129, 193, 257}) {
        for (int delta : {0, 1}) {
            const int window = 2 * kBc * splits + delta;
            failures +=
                check<Gemma4Geometry<256, 2>>({16, 8, 1, 3, splits, window + 100, window}, seed++);
        }
    }
    // Every short chain count including the transition to the first shared form.
    for (int splits : {1, 2, 3, 4, 5, 6, 7, 8, 9}) {
        failures += check<Gemma4Geometry<256, 2>>({16, 8, 4, 2, splits, 9000, 1024}, seed++);
        failures += check<Gemma4Geometry<512, 16>>({16, 1, 1, 2, splits, 75, 0}, seed++);
        failures += check<Gemma4Geometry<64, 8>>({64, 8, 3, 2, splits, 2000, 128}, seed++);
        failures += check<Gemma4Geometry<128, 4>>({32, 8, 6, 2, splits, 90, 128}, seed++);
        failures += check<Gemma4Geometry<256, 0>>({24, 8, 3, 3, splits, 11, 0}, seed++);
    }
    // Two terms per chain, with and without a short live prefix.
    for (int splits : {9, 10, 11, 12, 13, 14, 15, 16, 17}) {
        failures += check<Gemma4Geometry<64, 8>>({64, 8, 2, 2, splits, 203, 128}, seed++);
        failures += check<Gemma4Geometry<128, 4>>({32, 8, 1, 1, splits, 632, 384}, seed++);
        failures += check<Gemma4Geometry<256, 2>>({16, 8, 4, 2, splits, 1082, 1024}, seed++);
        failures += check<Gemma4Geometry<512, 16>>({16, 1, 1, 2, splits, 7127, 0}, seed++);
    }
    // A sliding layer of 1024 keys, 33 splits: whole, and with fewer live splits near the start.
    for (const Case& c : {Case{16, 8, 1, 1, 33, 5000, 1024}, Case{16, 8, 6, 1, 33, 5000, 1024},
                          Case{16, 8, 4, 8, 33, 5000, 1024}, Case{16, 8, 5, 1, 33, 300, 1024},
                          Case{16, 8, 3, 3, 33, 90, 1024}, Case{16, 8, 1, 1, 33, 0, 1024}}) {
        failures += check<Gemma4Geometry<256, 2>>(c, seed++);
    }
    // A full layer: the splits of the resident wave on boards of 28 to 188 SMs, and fewer live.
    for (const int splits : {1, 7, 8, 17, 28, 56, 64, 65, 85, 128, 129, 170, 188, 192}) {
        failures += check<Gemma4Geometry<512, 16>>({16, 1, 2, 1, splits, 9000, 0}, seed++);
        failures += check<Gemma4Geometry<512, 16>>({16, 1, 1, 2, splits, 700, 0}, seed++);
    }
    // Other shapes; more splits than the last form's round trip, and than its lanes' own.
    failures += check<Gemma4Geometry<128, 0>>({6, 2, 4, 2, 24, 3000, 0}, seed++);
    failures += check<Gemma4Geometry<64, 8>>({64, 8, 3, 2, 16, 2000, 0}, seed++);
    for (const int splits : {193, 230, 256, 257, 300}) {
        failures += check<Gemma4Geometry<128, 1>>({8, 8, 2, 1, splits, 12000, 0}, seed++);
    }
    std::printf("%s gemma4 combine forms\n", failures == 0 ? "OK" : "FAIL");
    return failures == 0 ? 0 : 1;
}
