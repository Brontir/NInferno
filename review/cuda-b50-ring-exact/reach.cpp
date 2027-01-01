#include "generic_ring_shape.h"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
using namespace ninferno::ops::detail::generic;

struct Bank {
    const char* name;
    int pair, order;
    RingCodec codec;
    RingWork work;
};

constexpr Bank banks[] = {
#include "geometry.inc"
};
static_assert(sizeof(banks) / sizeof(*banks) == 17);

struct Board {
    const char* name;
    RingBoard spec;
    std::size_t cache;
};

constexpr Board boards[] = {{"RTX_3090", kRingRtx3090, 6U << 20},
                            {"RTX_4090", kRingRtx4090, 72U << 20},
                            {"RTX_5080", {84, 102400, 4.7, 512, 120}, 64U << 20},
                            {"RTX_4070_Ti", {60, 102400, 3.8, 192, 89}, 48U << 20},
                            {"RTX_5070_Ti", {70, 102400, 5.2, 512, 120}, 48U << 20},
                            {"RTX_3080", {68, 102400, 6.7, 320, 86}, 5U << 20},
                            {"RTX_5090", kRingRtx5090, 96U << 20},
                            {"RTX_3060", kRingRtx3060, 3U << 20}};

void verify(bool ok) {
    if (!ok) throw std::runtime_error("launch or shape mismatch");
}

int main() {
    // All lengths the old host could pass to the separate quantizer.
    for (int k : {512, 768, 2048, 3072, 4096, 5120, 12288, 17408, 32768, 131072}) {
        for (int t = 1; t <= 256; ++t) {
            for (int n : {0, 1, 7, 63, 255, 256, 257, 32768, k * t / 8 - 1, k * t / 8,
                          k * t / 8 + 1, 430951}) {
                int ctas = ring_quantizer_ctas(k, t, n);
                verify(ctas * 256 >= n && ctas * 256 >= k / 8 * t);
                verify((ctas - 1) * 256 < n || (ctas - 1) * 256 < k / 8 * t);
            }
        }
    }
    puts("gpu,codec,pair,order,mins,k,tokens,parts,live,available,direct");
    for (const Board& device : boards) {
        const RingBoard& board = device.spec;
        const RingBoard measured{board.sms, board.shared_per_sm, 0, 0, board.arch};
        for (const Bank& b : banks)
            for (int k : {768, 2048, 3072, 4096, 5120, 12288, 17408})
                for (int t :
                     {13, 17, 25, 28, 32, 33, 40, 47, 48, 64, 96, 128, 160, 192, 224, 256}) {
                    const int width = t > 48 ? 32 : t, cols = ring_columns(kRingExact, width);
                    const auto tile = ring_schedule_tile(b.codec, kRingExact, cols, k, board.arch);
                    const bool direct = ring_direct(tile, board.arch);
                    const int n       = 24576;
                    const auto grid   = ring_grid(b.codec, b.work, tile, n, k, board);
                    const auto bytes  = ring_pass_bytes(b.codec, tile, k, board.arch);
                    // The pinned master batches the whole passes before the last.
                    // A width t+32 can therefore admit the selected t.
                    int available =
                        ring_batch_passes(kRingExact, t > 48 ? t + 32 : t, bytes, device.cache);
                    int parts =
                        ring_sets_back(tile, direct) ? 0 : grid.ctas * tile.columns * tile.rows / 4;
                    int wanted = cols > 64 ? board.sms * 128 * cols / 4 : 0;
                    bool live  = !direct && available * width == t && parts == wanted;
                    std::printf("%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", device.name, b.name, b.pair,
                                b.order, b.codec.mins, k, t, parts, live, available, direct);
                    if (b.codec == RingCodec{144, 8, 0} &&
                        (cols == 56 || cols == 64 || cols == 96)) {
                        for (int rows : {4096, 5120, 6144, 24576, 34816}) {
                            auto real = ring_grid(b.codec, b.work, tile, rows, k, board);
                            auto run  = ring_grid(b.codec, b.work, tile, rows, k, measured);
                            verify(real.ctas == run.ctas && real.ahead == run.ahead &&
                                   ring_block_bytes(b.codec, b.work, tile, board, real.ctas) ==
                                       ring_block_bytes(b.codec, b.work, tile, measured, run.ctas));
                        }
                    }
                }
    }
}
