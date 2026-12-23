// The host part of the generic selector (ops/generic/generic_routes.cpp, kernel_facts.cpp), linked
// without the CUDA runtime (#620 step 11): every route name parses back to its route and no two
// routes share a name, the register-MMA variant rules decide as their comments say, and every
// committed kernel-facts snapshot is readable. CPU, no toolkit.

#include "core/machine_facts.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_ring_compiled.h"
#include "ops/generic/generic_ring_shape.h"
#include "ops/generic/generic_variant_rules.h"
#include "ops/generic/kernel_facts.h"
#include "ops/generic/route_analyzer.h"

#include <cmath>

#include <iostream>
#include <set>
#include <string>

namespace gen = ninferno::ops::detail::generic;
namespace kf  = ninferno::ops::detail::generic::kernel_facts;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

struct FamilyCount {
    gen::Family family;
    int count;
};

// The ring tile's CTAs an SM (generic_ring_shape.h ring_running_ctas) on every board of the facts
// table, each as the price takes it (route_analyzer card_of). The memory a row names moves one
// board from the count its pin rate alone gave: the RTX PRO 4000 Blackwell SFF Edition, GDDR7
// clocked at 18 Gbit/s, runs three CTAs of a light tile for two.
void ring_ctas_by_memory() {
    struct Tile {
        const char* name;
        gen::RingCodec codec;
        gen::RingWork work;
        gen::RingTile tile;
        bool light;
    };

    const Tile tiles[] = {{"Q4_K, int8", {144, 8, 0}, {32, 450}, {8, 32, 2, 1}, true},
                          {"Q4_K, 16-bit", {144, 8, 0}, {32, 450}, {8, 32, 2, 2}, true},
                          {"Q3_K, int8", {112, 0, 0}, {16, 630}, {8, 32, 2, 1}, false}};
    int boards = 0, moved = 0;
    for (const ninferno::GpuFactsRow& row : ninferno::gpu_facts_table()) {
        const auto card = ninferno::ops::route_analyzer::card_of(row);
        if (!card) continue;
        ++boards;
        const int clock_khz = static_cast<int>(std::lround(row.gbps * 5e5));
        const int by_rate   = gen::ring_dram_banks(
            row.bus_bits, ninferno::dram_channel_bits(ninferno::MemoryType::Unknown, clock_khz));
        for (const Tile& t : tiles) {
            const auto ctas = [&](int banks) {
                return gen::ring_running_ctas(t.codec, t.work, t.tile,
                                              {static_cast<int>(card->sms),
                                               static_cast<int>(card->smem_sm), card->bpc, banks});
            };
            const int now = ctas(card->banks), before = ctas(by_rate);
            const std::string what = row.name + ", " + t.name + ": " + std::to_string(now) +
                                     " CTAs an SM, " + std::to_string(before) +
                                     " by its pin rate alone";
            if (row.pci_device_id == 0x2C33 && t.light) {
                check(now == 3 && before == 2, what + " (three and two expected)");
                ++moved;
            } else {
                check(now == before, what);
            }
        }
    }
    check(boards >= 60 && moved == 2,
          "the ring's CTAs were counted on " + std::to_string(boards) +
              " boards, the RTX PRO 4000 Blackwell SFF Edition among them");
}

// The shared memory a ring CTA asks for (ring_block_bytes), of every format and width on every
// board of the facts table and at every count of CTAs an SM is to have: where it is more than the
// tile's own, those CTAs leave the weight walk's companion its bytes (kRingCompanionBytes), one CTA
// an SM too, and one CTA more finds no room, but where a block's most is less than half an SM.
void ring_ctas_leave_the_companion_room() {
    int padded = 0, alone = 0;
    for (const ninferno::GpuFactsRow& row : ninferno::gpu_facts_table()) {
        const auto card = ninferno::ops::route_analyzer::card_of(row);
        if (!card) continue;
        const gen::RingBoard board{static_cast<int>(card->sms), static_cast<int>(card->smem_sm),
                                   card->bpc, card->banks, card->cc};
        for (const gen::RingCompiledCodec& c : gen::kCompiledRingCodecs) {
            const gen::RingCodec codec{c.row_bytes, c.mins, c.table_bytes};
            const gen::RingWork work{c.group, c.decode};
            for (const int schedule : {gen::kRingA8, gen::kRingSplit, gen::kRingExact}) {
                for (int columns = 8; columns <= gen::kRingMaxColumns; columns += 8) {
                    const gen::RingTile tile =
                        gen::ring_schedule_tile(codec, schedule, columns, 5120, card->cc);
                    const int own     = gen::ring_shared_bytes(codec, tile, card->cc);
                    const int running = gen::ring_running_ctas(codec, work, tile, board);
                    for (int each = 1; each <= running; ++each) {
                        const int bytes =
                            gen::ring_block_bytes(codec, work, tile, board, each * board.sms);
                        if (bytes == own) continue;
                        ++padded;
                        alone += each == 1;
                        const int left = board.shared_per_sm - each * (bytes + 1024);
                        const int room = gen::ring_room(board.shared_per_sm, bytes);
                        check(bytes > own && left >= gen::kRingCompanionBytes &&
                                  (room == each || bytes == gen::kRingBlockBytes),
                              std::string(row.name) + ", codec " +
                                  std::to_string(static_cast<int>(c.codec)) + ", schedule " +
                                  std::to_string(schedule) + ", " + std::to_string(columns) +
                                  " columns: " + std::to_string(each) + " CTAs of " +
                                  std::to_string(bytes) + " bytes (the tile's " +
                                  std::to_string(own) + ") leave " + std::to_string(left) +
                                  ", room for " + std::to_string(room));
                    }
                }
            }
        }
    }
    check(padded > 1000 && alone > 100 && alone < padded,
          "ring CTAs padded " + std::to_string(padded) + " times, one an SM " +
              std::to_string(alone) + " times");
}

} // namespace

int main() {
    // Route names: one name a route, parsed back to it.
    const FamilyCount families[] = {
        {gen::Family::RegisterMma, gen::rmma_schedule_count()},
        {gen::Family::W4a4Mma, gen::w4a4_schedule_names()},
        {gen::Family::TiledMma, gen::tiled_schedule_count()},
        {gen::Family::W4a8Mma, gen::w4a8_schedule_count()},
        {gen::Family::StagedMma, gen::staged_schedule_count()},
        {gen::Family::Nvfp4TiledMma, gen::nvfp4_tiled_schedule_count()},
        {gen::Family::R8Mma, gen::r8_schedule_count()},
        {gen::Family::I8Mma, gen::i8_schedule_count()},
    };
    std::set<std::string> names;
    int routes = 0;
    for (const FamilyCount& f : families) {
        for (int i = 0; i < f.count; ++i) {
            const gen::Route route{f.family, static_cast<std::uint8_t>(i)};
            const std::string name = gen::route_name(route);
            ++routes;
            check(names.insert(name).second, "route name unique: " + name);
            const auto parsed = gen::parse_route(name);
            check(parsed && *parsed == route, "route name parses back: " + name);
        }
    }
    for (const gen::Route fixed :
         {gen::Route{gen::Family::Scalar, 0}, gen::Route{gen::Family::GgmlMmq, 0},
          gen::Route{gen::Family::GgmlVec, 0}, gen::Route{gen::Family::RingMma, 0},
          gen::Route{gen::Family::RingMma, 1}, gen::Route{gen::Family::RingMma, 2}}) {
        const auto parsed = gen::parse_route(gen::route_name(fixed));
        check(parsed && *parsed == fixed, "fixed route parses back: " + gen::route_name(fixed));
    }
    check(!gen::parse_route("no_such_route").has_value(), "an unknown name parses to nothing");
    std::set<std::string> family_names;
    for (const FamilyCount& f : families) {
        family_names.insert(std::string(gen::family_name(f.family)));
    }
    check(family_names.size() == std::size(families), "each family has its own name");
    check(routes > 20, "the schedule tables are not empty");

    // The register-MMA variant rules (generic_routes.cpp).
    check(gen::rmma_variant_occupancy_rule(1000, 100, 2, 2), "equal residency: the variant stays");
    check(gen::rmma_variant_occupancy_rule(1000, 100, 3, 2), "more residency: the variant stays");
    check(!gen::rmma_variant_occupancy_rule(1000, 100, 1, 2),
          "fewer waves lost: the plain tile (10 waves against 5)");
    check(gen::rmma_variant_occupancy_rule(100, 100, 1, 2),
          "one wave either way: the variant stays");
    check(!gen::rmma_variant_occupancy_rule(1000, 0, 1, 1) &&
              !gen::rmma_variant_occupancy_rule(1000, 100, 0, 1),
          "no residency or no SMs: no variant");
    check(!gen::rmma_wide_rule(0.0, 89, true, 0, 0), "no DRAM rate: not wide");
    check(!gen::rmma_wide_rule(1e9, 89, true, 0, 0), "a rate above the wide threshold: not wide");
    // The group-sums plane against its twin: no more spill, at least as many CTAs an SM.
    check(gen::rmma_plane_rule(8, 8, 2, 2) && gen::rmma_plane_rule(0, 8, 3, 2),
          "the plane when it spills no more and keeps the residency");
    check(!gen::rmma_plane_rule(16, 8, 2, 2) && !gen::rmma_plane_rule(0, 0, 1, 2) &&
              !gen::rmma_plane_rule(0, 0, 0, 0),
          "the twin on more spill, fewer CTAs or unknown facts");

    // Every committed kernel-facts snapshot is readable.
    const auto archs = kf::snapshot_archs();
    check(!archs.empty(), "a kernel-facts snapshot is committed");
    for (const std::string_view arch : archs) {
        const auto header = kf::snapshot_header(arch);
        check(header && header->kernels > 0, "snapshot readable: " + std::string(arch));
    }

    ring_ctas_by_memory();
    ring_ctas_leave_the_companion_room();

    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "generic routes (host): " << routes << " routes, " << archs.size()
              << " snapshots: ok\n";
    return 0;
}
