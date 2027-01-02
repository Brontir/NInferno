// The host part of the generic selector (ops/generic/generic_routes.cpp, kernel_facts.cpp), linked
// without the CUDA runtime (#620 step 11): every route name parses back to its route and no two
// routes share a name, the register-MMA variant rules decide as their comments say, and every
// committed kernel-facts snapshot is readable. CPU, no toolkit.

#include "core/machine_facts.h"
#include "ops/generic/compiled_codecs.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring_compiled.h"
#include "ops/generic/generic_ring_shape.h"
#include "ops/generic/generic_variant_rules.h"
#include "ops/generic/generic_wide_shape.h"
#include "ops/generic/kernel_facts.h"
#include "ops/generic/route_analyzer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace gen = ninferno::ops::detail::generic;
namespace kf  = ninferno::ops::detail::generic::kernel_facts;

namespace {

using ninferno::WeightCodec;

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

// What the ring CTAs of an SM take of it, of every format and width on every board of the facts
// table. Their registers, by the law the kernels are compiled to (ring_registers), leave the weight
// walk's companion its own, on the boards that bring an SM more weight a clock than the kernel's
// architecture does as a rule too: an RTX 4060 Laptop, an RTX 5050 and the laptops of its series.
// And their shared memory (ring_block_bytes), at every count of CTAs an SM is to have: where it is
// more than the tile's own, those CTAs leave the companion its bytes (kRingCompanionBytes), one CTA
// more finds no room, and it would with a KiB less each.
void ring_ctas_leave_the_companion_room() {
    int padded = 0, alone = 0, capped = 0;
    std::map<int, std::array<int, 2>> boards; // of an architecture: those of at most, and of more
    for (const ninferno::GpuFactsRow& row : ninferno::gpu_facts_table()) {
        const auto card = ninferno::ops::route_analyzer::card_of(row);
        if (!card) continue;
        const gen::RingBoard board{static_cast<int>(card->sms), static_cast<int>(card->smem_sm),
                                   card->bpc, card->banks, card->cc};
        const bool rich = card->bpc > gen::kRingRichBytes;
        ++boards[card->cc][rich];
        capped += rich && !gen::ring_rich_boards(card->cc);
        for (const gen::RingCompiledCodec& c : gen::kCompiledRingCodecs) {
            const gen::RingCodec codec{c.row_bytes, c.mins, c.table_bytes, {c.group, c.decode}};
            const gen::RingWork work{c.group, c.decode};
            for (const int schedule : {gen::kRingA8, gen::kRingSplit, gen::kRingExact}) {
                for (int columns = 8; columns <= gen::ring_max_columns(schedule); columns += 8) {
                    const gen::RingTile tile =
                        gen::ring_schedule_tile(codec, schedule, columns, 5120, card->cc);
                    const int own     = gen::ring_shared_bytes(codec, tile, card->cc);
                    const int running = gen::ring_running_ctas(codec, work, tile, board);
                    const int each_thread = gen::ring_registers(codec, work, tile, card->cc);
                    const int registers =
                        running * tile.threads() * each_thread +
                        gen::ring_companion_registers(codec, work, tile, card->cc);
                    check(registers <= gen::kRingSmRegisters,
                          std::string(row.name) + ", codec " +
                              std::to_string(static_cast<int>(c.codec)) + ", schedule " +
                              std::to_string(schedule) + ", " + std::to_string(columns) +
                              " columns: " + std::to_string(running) + " CTAs of " +
                              std::to_string(each_thread) + " registers a thread take " +
                              std::to_string(registers) + " of an SM's");
                    for (int each = 1; each <= running; ++each) {
                        const int bytes =
                            gen::ring_block_bytes(codec, work, tile, board, each * board.sms);
                        if (bytes == own) continue;
                        ++padded;
                        alone += each == 1;
                        const int left = board.shared_per_sm - each * (bytes + 1024);
                        const int room = gen::ring_room(board.shared_per_sm, bytes);
                        check(bytes > own && left >= gen::kRingCompanionBytes && room == each &&
                                  gen::ring_room(board.shared_per_sm, bytes - 1024) > each,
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
    check(capped >= 8, std::to_string(capped) + " boards bring more than the rest of their kind");
    for (const auto& [arch, of] : boards) {
        if (arch < 80) continue; // no ring tile
        check(gen::ring_rich_boards(arch) == (of[1] > of[0]),
              "sm_" + std::to_string(arch) + ": " + std::to_string(of[1]) + " boards bring an SM " +
                  "more than six bytes a clock, " + std::to_string(of[0]) + " do not");
    }
}

// The wide tile's launches (generic_wide_shape.h wide_grid): the CTAs of every one sum each part of
// each unit once, a part handed over has a place of its own among those its CTA is given, the CTAs
// that wait for others start last, and after its whole waves a launch is one wave more at most. The
// parts are the same for every board and width, which is what makes a token's bytes so.
void wide_grids() {
    int launches = 0, waits = 0, collected = 0, uncut = 0, under = 0;
    std::set<int> widths;
    // An RTX 3060 and a 3090 with their L2 and memory, the other counts of SMs without.
    constexpr gen::WideBoard kBoards[] = {{1},  {3},  {7},   {24},  {28, 3 << 20, 202}, {34}, {66},
                                          {70}, {82}, {128}, {170}, {82, 6 << 20, 552}};
    for (const gen::WideBoard& board : kBoards) {
        const int sms = board.sms;
        for (const int rows : {256, 520, 2048, 3840, 15360}) {
            for (const int superblocks : {1, 2, 11, 15, 19, 60}) {
                for (const int tokens : {1, 17, 32, 33, 97, 230, 641, 1024}) {
                    const gen::WideGrid g  = gen::wide_grid(rows, superblocks, tokens, board);
                    const std::string what = "wide grid of " + std::to_string(rows) + " rows, " +
                                             std::to_string(superblocks) + " superblocks, " +
                                             std::to_string(tokens) + " tokens on " +
                                             std::to_string(sms) + " SMs";
                    ++launches;
                    widths.insert(g.columns);
                    // One CTA an SM of each kernel, at most, where the tile begins under the
                    // preparation: a pass of more tokens than two an SM never does.
                    const bool begins = gen::wide_begins_under(g, tokens, sms);
                    under += begins;
                    check(!begins || (g.ctas() <= sms && tokens <= 2 * sms),
                          what + ": under the preparation with a CTA an SM of each");
                    check(begins || g.ctas() > sms || tokens > 2 * sms - 8,
                          what + ": behind it only with more CTAs than SMs");
                    // Together with the preparation's CTAs, a CTA an SM: the ones that ask early.
                    const int early = gen::wide_early_ctas(tokens, sms);
                    check(!begins || (early >= 0 && early + gen::wide_prepare_ctas(tokens) == sms),
                          what + ": the tile's first CTAs have the SMs the preparation leaves");
                    check(g.part == gen::wide_part(superblocks) && g.parts <= gen::kWideMostParts &&
                              (g.parts - 1) * g.part < superblocks &&
                              g.parts * g.part >= superblocks,
                          what + ": the parts are K's alone");
                    check(g.row_units * gen::kWideRows >= rows &&
                              g.column_units * g.columns >= tokens &&
                              (g.column_units - 1) * g.columns < tokens,
                          what + ": the units cover the call");
                    // What the tile reads of its activation the preparation has written.
                    const int read = g.column_units * g.columns;
                    std::vector<int> written(static_cast<std::size_t>(read), 0);
                    bool inside = gen::wide_unit_tokens(tokens, g.columns) == read;
                    for (int cta = 0; inside && cta < gen::wide_prepare_ctas(read); ++cta) {
                        const int token = gen::wide_prepared_token(cta);
                        inside          = token + 8 < read;
                        if (!inside) break;
                        ++written[static_cast<std::size_t>(token)];
                        ++written[static_cast<std::size_t>(token + 8)];
                    }
                    check(inside && std::ranges::all_of(written, [](int n) { return n == 1; }),
                          what + ": every token of the units is prepared, once");
                    std::vector<int> summed(static_cast<std::size_t>(g.units() * g.parts), 0);
                    std::vector<int> handed(static_cast<std::size_t>(g.handed()), 0);
                    bool own_place = true;
                    for (int cta = 0; cta < g.ctas(); ++cta) {
                        for (gen::WidePiece piece = g.piece(cta);;) {
                            const int first = piece.next - (piece.last - piece.first);
                            for (int part = piece.first; part < piece.last; ++part) {
                                ++summed[static_cast<std::size_t>(piece.unit * g.parts + part)];
                                if (piece.next == 0) continue;
                                const int at = g.handed_at(piece.unit, part);
                                own_place    = own_place && at == first + part - piece.first &&
                                            at < g.handed();
                                if (at < g.handed()) ++handed[static_cast<std::size_t>(at)];
                            }
                            if (piece.next == piece.end) break;
                            piece = g.rest(piece.next, piece.end);
                        }
                    }
                    const auto once = [](const std::vector<int>& counts) {
                        return std::all_of(counts.begin(), counts.end(),
                                           [](int n) { return n == 1; });
                    };
                    check(once(summed), what + ": every part once");
                    check(own_place && once(handed), what + ": every handed part in its place");
                    if (g.shared() == 0) {
                        ++uncut;
                        check(g.helpers == 0 && g.collectors() == 0, what + ": nothing shared");
                        continue;
                    }
                    check(g.whole % sms == 0 && g.ctas() - g.whole <= sms,
                          what + ": one wave after the whole ones");
                    if (g.own > 0) {
                        ++waits;
                        check(g.piece(g.ctas() - g.shared()).next == 0 &&
                                  g.piece(g.ctas() - g.shared() - 1).next > 0,
                              what + ": the CTAs that wait start last");
                    } else {
                        ++collected;
                        const auto launch = gen::wide_collect_launch(g, sms);
                        const int readers = g.collectors() * launch.groups;
                        check(launch.warps >= 1 && launch.warps <= gen::kWideWarps &&
                                  launch.ctas <= sms && launch.ctas * launch.warps >= readers &&
                                  (launch.ctas - 1) * launch.warps < readers,
                              what + ": the second kernel is one wave");
                        const int groups  = gen::wide_collect_groups(g.columns);
                        const int stripes = g.columns / 16;
                        const int full    = sms * gen::kWideWarps;
                        const bool narrow =
                            stripes > groups && g.collectors() * stripes <= full / 2;
                        const int want = narrow                            ? stripes
                                         : g.collectors() * groups <= full ? groups
                                                                           : 1;
                        check(g.columns % (16 * launch.groups) == 0 && launch.groups == want,
                              what + ": each reader gets whole groups of sixteen");
                        if (narrow) {
                            check(launch.warps <= gen::kWideWarps / 2 &&
                                      g.columns / launch.groups == 16,
                                  what + ": one stripe per warp on light collector grids");
                        }
                    }
                }
            }
        }
    }
    check(waits > 100 && collected > 100 && uncut > 100 && widths.size() == 3 && under > 100 &&
              launches - under > 100,
          "wide grids of every kind: " + std::to_string(waits) + " whose CTAs wait, " +
              std::to_string(collected) + " collected after, " + std::to_string(uncut) +
              " uncut, " + std::to_string(under) + " under the preparation of " +
              std::to_string(launches));
}

// Volta's tile of up to eight columns (volta_hmma_form.cpp) on a Quadro GV100's 80 SMs.
void volta_forms() {
    const auto rows = kf::section_rows("70", "vhmma");
    const auto form = [](WeightCodec codec, gen::Epilogue epilogue, int n, int k, int tokens) {
        return gen::volta_hmma_form(codec, epilogue, n, k, tokens, 80);
    };
    // Every form has its facts: without them the law would not know it.
    for (const WeightCodec codec : gen::kCompiledVoltaHmmaCodecs) {
        for (const char* tile :
             {" 0 1 0 0 ", " 0 1 1 0 ", " 1 1 0 0 ", " 1 1 1 0 ", " 2 1 0 0 ", " 2 1 1 0 "}) {
            for (const char* own : {"0", "1"}) {
                const std::string key = std::string(gen::volta_hmma_format(codec)) + tile + own;
                check(std::ranges::any_of(rows, [&](const auto& row) { return row.first == key; }),
                      "facts of vhmma " + key);
            }
        }
    }
    const auto head = form(WeightCodec::GgmlQ6K, gen::Epilogue::Store, 248320, 2048, 1);
    check(!head.halves && !head.own, "a head: one team, x converted once");
    check(form(WeightCodec::GgmlIq2Xxs, gen::Epilogue::AddResidual, 5120, 14336, 8).halves,
          "two CTAs an SM of a long row: two teams");
    check(form(WeightCodec::GgmlQ3K, gen::Epilogue::Store, 2048, 1024, 1).own,
          "a short row of few: the CTAs convert x");
    check(
        gen::volta_hmma_form(WeightCodec::GgmlQ6K, gen::Epilogue::Store, 248320, 2048, 1, 80, false)
            .own,
        "no room for x converted: the CTAs convert it");
}

// What a call of that tile is priced by (volta_hmma_steps): a grid of few CTAs waits the same at
// nine columns as at sixteen, and at 32 for the tile's own chain (raced on a Quadro GV100, Q8_0 of
// 260 x 8192: 35.1, 35.1 and 50.7 us, DECISIONS 337).
void volta_steps() {
    const auto steps = [](int rows, int k, int tokens, bool chain) {
        return gen::volta_hmma_steps(WeightCodec::Q8, gen::Epilogue::Store, rows, k, tokens, 80, {},
                                     chain)
            .value_or(0);
    };
    const double at9 = steps(260, 8192, 9, true), at16 = steps(260, 8192, 16, true),
                 at32 = steps(260, 8192, 32, true);
    check(at9 > 0 && at9 == at16, "a lone CTA's steps are the same at 9 and 16 columns");
    check(at32 > 1.4 * at16 && at32 < 1.7 * at16, "at 32 columns the tile's own chain is longer");
    check(steps(260, 8192, 32, false) == at16, "which the choice of a form leaves out");
}

// What a plan reserves for a prompt's decoded weights on Volta (generic_volta_cutlass_sizes.cpp)
// holds the widest chunk of rows, and no less does: the launch takes its chunk by the same layout.
void volta_copy() {
    int calls = 0;
    for (const int k : {1024, 4096, 5120, 12288, 17408}) {
        for (const int rows : {2048, 8192, 34816}) {
            for (const int tokens : {17, 33, 2048}) {
                for (const bool swiglu : {false, true}) {
                    const std::size_t planned =
                        gen::volta_cutlass_workspace_bytes(rows, k, tokens, swiglu);
                    if (planned == 0) continue; // built without the route
                    const auto taken = [&](std::size_t room) {
                        return gen::volta_cutlass_chunk_bytes(rows, k, tokens, swiglu, room);
                    };
                    const std::string what = std::to_string(rows) + " x " + std::to_string(k) +
                                             " T " + std::to_string(tokens);
                    check(taken(planned) == planned, what + ": the planned room holds the chunk");
                    check(taken(planned - 1) < planned, what + ": and no less does");
                    ++calls;
                }
            }
        }
    }
    check(calls == 0 || calls == 90, "every call of the decoded copy has its room");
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
          gen::Route{gen::Family::RingMma, 1}, gen::Route{gen::Family::RingMma, 2},
          gen::Route{gen::Family::WideMma, 0}}) {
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
    wide_grids();
    volta_forms();
    volta_steps();
    volta_copy();

    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "generic routes (host): " << routes << " routes, " << archs.size()
              << " snapshots: ok\n";
    return 0;
}
