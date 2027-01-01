#include "generic_ring_shape.h"
#include <array>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <stdexcept>
using namespace ninferno::ops::detail::generic;

void verify(bool ok) {
    if (!ok) throw std::runtime_error("invalid ring schedule");
}

int previous_last(int schedule, int t) {
    while (t > ring_pass_tokens(schedule)) t -= ring_next_pass(schedule, t);
    return t;
}

struct Geometry {
    RingCodec codec;
    RingWork work;
};

constexpr Geometry formats[] = {
#include "formats.inc"
};

struct Device {
    RingBoard b;
    size_t l2;
};

constexpr Device cases[]  = {{kRingRtx3060, 3U << 20},
                             {kRingRtx3090, 6U << 20},
                             {{60, 102400, 3.8, 192, 89}, 48U << 20},
                             {kRingRtx4090, 72U << 20},
                             {{84, 102400, 4.7, 512, 120}, 64U << 20},
                             {kRingRtx5090, 96U << 20},
                             {{2, 102400, 3.9, 256, 89}, 0},
                             {{7, 102400, 3.9, 256, 89}, 512U << 10}};
constexpr int shapes[][2] = {{17, 512},     {257, 768},    {129, 2048},   {2048, 2048},
                             {24576, 4096}, {34816, 5120}, {4096, 12288}, {5120, 17408}};

struct Launch {
    int take, passes;
    size_t bytes;
};

size_t aligned(size_t v) { return (v + 255) & ~size_t{255}; }

Launch next(const Geometry& z, const Device& d, int n, int k, int t) {
    const int first = ring_next_pass(kRingExact, t);
    const auto tile =
        ring_schedule_tile(z.codec, kRingExact, ring_columns(kRingExact, first), k, d.b.arch);
    auto grid       = ring_grid(z.codec, z.work, tile, n, k, d.b);
    const auto pass = ring_pass_bytes(z.codec, tile, k, d.b.arch);
    auto allowed    = ring_batch_passes(kRingExact, t, pass, d.l2);
    auto pack =
        ring_passes_together(grid, ring_most_ctas(z.codec, z.work, tile, d.b, grid.tiles), allowed);
    verify(pack.passes >= 1 && pack.passes <= 8 && pack.ctas > 0 && pack.ctas % pack.passes == 0);
    verify(pack.passes == 1 || first == 32);
    const int live = std::min(t, pack.passes * first);
    verify(live > (pack.passes - 1) * first);
    if (live < pack.passes * first) verify(pack.passes * first - live <= 3);
    for (int lane = 0; lane < pack.passes; ++lane) {
        const int offset = lane * first;
        const int valid  = std::min(first, live - offset);
        verify(ring_columns(kRingExact, valid) == tile.columns);
        verify(valid > 0 && valid <= first && (lane + 1 == pack.passes || valid == first));
    }
    verify(pack.passes == 1 || pack.passes * pass <= d.l2);
    size_t u     = pass > 0 ? size_t(k / 256) * tile.columns * pack.passes : 0;
    size_t total = aligned(u * 256) + aligned(u * ring_scale_bytes(2)) +
                   aligned(u * ring_sum_bytes(z.codec)) +
                   aligned(size_t(pack.ctas) * tile.rows * tile.columns * 4);
    return {live, pack.passes, total};
}

// Match the direct harness, which takes just the CUDA SM count and SM
// capacity, to a board with rates, including launch-local CTA padding.
void check_q4_plans() {
    constexpr auto z = formats[0];
    static_assert(z.codec == RingCodec{144, 8, 0} && z.work.group == 32 && z.work.decode == 450);
    for (const Device& x : cases) {
        const auto d = x.b;
        if (d.sms < 20) continue;
        RingBoard reduced{d.sms, d.shared_per_sm, 0.0, 0, d.arch};
        constexpr int matrices[][2] = {{24576, 4096}, {34816, 5120}, {4096, 12288},
                                       {5120, 17408}, {12288, 4096}, {17408, 5120},
                                       {4096, 4096},  {6144, 5120},  {16384, 5120}};
        for (auto& shape : matrices) {
            const int n = shape[0], k = shape[1];
            const auto tile = ring_schedule_tile(z.codec, kRingExact, 64, k, d.arch);
            const auto full = ring_grid(z.codec, z.work, tile, n, k, d);
            const auto test = ring_grid(z.codec, z.work, tile, n, k, reduced);
            verify(full.ctas == test.ctas && full.ahead == test.ahead);
            verify(ring_most_ctas(z.codec, z.work, tile, d, full.tiles) == d.sms);
            verify(ring_most_ctas(z.codec, z.work, tile, reduced, test.tiles) == d.sms);
            for (int i = 1; i <= 8; ++i) {
                const int ctas = ring_passes_together(full, d.sms, i).ctas;
                verify(ring_block_bytes(z.codec, z.work, tile, d, ctas) ==
                       ring_block_bytes(z.codec, z.work, tile, reduced, ctas));
            }
        }
    }
}

int main() {
    check_q4_plans();
    for (int s : {kRingExact, kRingA8, kRingSplit}) {
        for (int t = 1; t <= 32768; ++t) {
            int last = previous_last(s, t), each = ring_next_pass(s, t);
            verify(last == ring_last_pass(s, t));
            for (int limit = 0; limit <= 9; ++limit) {
                int full = (t - last) / each + (last >= 29 && last <= 32);
                int expect =
                    s == kRingExact ? std::max(1, std::min({full, limit, kRingBatchPasses})) : 1;
                verify(ring_batch_passes(s, t, 1, limit) == expect);
            }
        }
        for (int t : {1000000, INT_MAX - 1, INT_MAX}) {
            const int last = ring_last_pass(s, t), each = ring_next_pass(s, t),
                      cap = ring_pass_tokens(s);
            verify(last > cap - each && last <= cap && (t - last) % each == 0);
        }
    }
    int total = 0, joined = 0;
    for (const auto& z : formats)
        for (const auto& d : cases)
            for (const auto& shape : shapes) {
                constexpr int max = 1024;
                std::array<Launch, max + 1> launches{};
                std::array<size_t, max + 1> peak{};
                size_t used = 0, cap = 0;
                const int n = shape[0], k = shape[1];
                for (int t = 1; t <= max; ++t) launches[t] = next(z, d, n, k, t);
                for (int t = 1; t <= max; ++t) {
                    const auto o   = launches[t];
                    peak[t]        = std::max(o.bytes, peak[t - o.take]);
                    const int last = ring_last_pass(kRingExact, t);
                    size_t exact   = launches[last].bytes;
                    if (t > 48)
                        for (int i = 1; i <= std::min(t / 32 + (t % 32 >= 29), 8); ++i)
                            exact = std::max(exact, launches[i * 32].bytes);
                    verify(exact >= peak[t]);
                    used = std::max(used, peak[t]);
                    if (t <= 48) cap = std::max(cap, exact);
                    verify(std::max(cap, exact) >= used);
                    ++total;
                    if (o.passes > 1) ++joined;
                }
            }
    std::printf(
        "%d shape-width checks, %d multipass launches, covered exact and interval workspace\n",
        total, joined);
}
