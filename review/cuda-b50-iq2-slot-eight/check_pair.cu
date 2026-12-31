// Standalone host check. Compile against the PR tree, not the measurement archive.
#include "ops/moe/moe_r8.cuh"

#include <cstdio>

int main() {
    using namespace ninferno::ops::detail::moe;
    using Codec = W4a8Iq2SFrag;
    static_assert(kR8NearSlots == 4 && kR8JobColumns == 8);
    static_assert(moe_r8_grid_offset<Codec>(4, 2048) == 9216);
    static_assert(moe_r8_grid_offset<Codec>(4, 9984) + 4096 == 49024);
    static_assert(moe_r8_grid_offset<Codec>(4, 10240) + 4096 == 50176);
    static_assert(max_jobs(48 * 8, 256, 8) == 304);
    static_assert(max_jobs(64 * 8, 256, 8) == 320);
    static_assert(max_jobs(80 * 8, 256, 8) == 336);
    GemmArgs a{};
    int checked = 0;
    for (int lanes : {8, 16, 32}) {
        for (int ld = 256; ld <= 10752; ld += 256) {
            a.x_ld     = ld;
            a.r8_lanes = lanes;
            const bool expected = lanes == 32 && ld <= 9984;
            if (can_pair_moe_r8<Codec>(a) != expected) {
                std::fprintf(stderr, "mismatch with x_ld=%d and lanes=%d\n", ld, lanes);
                return 1;
            }
            ++checked;
        }
    }
    std::printf("PASS IQ2_S shared-memory and lane guard, %d cases\n", checked);
    return 0;
}
