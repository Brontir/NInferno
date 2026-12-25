// What a timed row's filler reads between two launches (core/filler_step.h). No GPU.

#include "core/filler_step.h"

#include <cstddef>
#include <iostream>

namespace {

using ninferno::BufferPart;
using ninferno::filler_step;

int failures = 0;

void expect(bool ok, const char* what, std::size_t buffer, std::size_t projection, std::size_t turn,
            int i) {
    if (ok) return;
    ++failures;
    std::cerr << what << ": a buffer of " << buffer << " bytes, a projection of " << projection
              << " in turns of " << turn << ", step " << i << '\n';
}

constexpr bool apart(BufferPart a, BufferPart b) {
    return a.bytes == 0 || b.bytes == 0 || a.at + a.bytes <= b.at || b.at + b.bytes <= a.at;
}

constexpr std::size_t kKiB = 1024, kMiB = 1024 * kKiB;

} // namespace

int main() {
    // The buffers of a GT 710, an RTX 3060, a 2080 Ti, a 3090, a 4090 and a 5090 (two L2s, 256 MiB
    // at most), none, and one that no reader's word divides.
    const std::size_t buffers[] = {kMiB / 2,   6 * kMiB,   11 * kMiB,      12 * kMiB,
                                   144 * kMiB, 192 * kMiB, std::size_t{0}, 6 * kMiB + 40};
    // The weight of the call before: none (a graph's first call), a small one, one of an L2's size
    // and a model's head.
    const std::size_t projections[] = {0, 17, 3 * kMiB, 11 * kMiB, 72 * kMiB, 800 * kMiB};
    // What the projection's kernel reads at a time: a word, and the turns of one, 28, 68 and 128
    // multiprocessors, which divide no half of a buffer.
    const std::size_t turns[] = {16, 32 * kKiB, 28 * 32 * kKiB, 68 * 32 * kKiB, 128 * 32 * kKiB};
    for (const std::size_t buffer : buffers) {
        for (const std::size_t projection : projections) {
            for (int n = 0; n < 6 * 5; ++n) {
                const int i            = n % 6;
                const std::size_t turn = turns[n / 6];
                const auto a           = filler_step(buffer, projection, turn, i);
                const auto b           = filler_step(buffer, projection, turn, i + 1);
                const auto say         = [&](bool ok, const char* what) {
                    expect(ok, what, buffer, projection, turn, i);
                };
                say(a.evicted.bytes + a.projected.bytes == buffer / 2 / 16 * 16,
                    "a step reads one L2");
                say(a.projected.bytes <= projection, "a projection reads no more than its weight");
                say(a.projected.bytes % turn == 0, "a projection leaves a part of its bytes");
                say(apart(a.evicted, a.projected), "a projection reads what was just read");
                for (const BufferPart now : {a.evicted, a.projected}) {
                    say(now.at + now.bytes <= buffer && now.at % 16 == 0 && now.bytes % 16 == 0,
                        "a part lies in the buffer by whole words");
                    say(apart(now, b.evicted) && apart(now, b.projected),
                        "a step reads what the one before it read");
                }
            }
        }
    }
    if (failures == 0) std::cout << "every step's bytes are out of the L2 when it reads them\n";
    return failures == 0 ? 0 : 1;
}
