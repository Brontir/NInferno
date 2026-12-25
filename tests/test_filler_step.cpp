// What a timed row's filler reads between two launches (core/filler_step.h). No GPU.

#include "core/filler_step.h"

#include <cstddef>
#include <iostream>

namespace {

using ninferno::BufferPart;
using ninferno::filler_step;

int failures = 0;

void expect(bool ok, const char* what, std::size_t buffer, std::size_t projection, int i) {
    if (ok) return;
    ++failures;
    std::cerr << what << ": a buffer of " << buffer << " bytes, a projection of " << projection
              << ", step " << i << '\n';
}

constexpr bool apart(BufferPart a, BufferPart b) {
    return a.bytes == 0 || b.bytes == 0 || a.at + a.bytes <= b.at || b.at + b.bytes <= a.at;
}

constexpr std::size_t kMiB = std::size_t{1} << 20;

} // namespace

int main() {
    // The buffers of a GT 710, an RTX 3060, a 3090, a 4090 and a 5090 (two L2s, 256 MiB at most),
    // none, and one that no reader's word divides.
    for (const std::size_t buffer :
         {kMiB / 2, 6 * kMiB, 12 * kMiB, 144 * kMiB, 192 * kMiB, std::size_t{0}, 6 * kMiB + 40}) {
        // The weight of the call before: none (a graph's first call), a small one, one of an L2's
        // size and a model's head.
        for (const std::size_t projection :
             {std::size_t{0}, std::size_t{17}, 3 * kMiB, 11 * kMiB, 72 * kMiB, 800 * kMiB}) {
            for (int i = 0; i < 6; ++i) {
                const auto a   = filler_step(buffer, projection, i);
                const auto b   = filler_step(buffer, projection, i + 1);
                const auto say = [&](bool ok, const char* what) {
                    expect(ok, what, buffer, projection, i);
                };
                say(a.evicted.bytes + a.projected.bytes == buffer / 2 / 16 * 16,
                    "a step reads one L2");
                say(a.projected.bytes <= projection, "a projection reads no more than its weight");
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
