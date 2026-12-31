// Which form of its tile Volta's HMMA kernel runs up to eight columns (generic_volta_hmma.cu): one
// team of four warps for a CTA's 32 rows, or two that take a half of K each; and x converted by a
// launch ahead of it, or by each CTA for itself. The bytes are the same.
//
// The law counts steps of a sub-core, which issues one instruction a clock: an instruction is one.
// An SM takes its share of a call's CTAs in waves, as many at a time as its registers and shared
// memory hold. A wave lasts as long as one of its warps: for each superblock of K the
// instructions of all warps of the sub-core or, if those are fewer, what the warp waits for by
// itself (its loads, its lookups, the MMAs of a chain, the CTA's other warps); and once what stands
// around the loop. Two teams halve the superblocks and double the warps: they win where the grid
// leaves an SM's registers unused, and lose on a head, whose thousands of CTAs do not.
//
// The price of a call (route_analyzer.cpp) counts the same steps and adds the weights' time in the
// DRAM (DECISIONS 337).
//
// The three constants: tools/fits/volta_hmma/fit_form.py, 592 calls of twelve formats on a Quadro
// GV100. The form it picks is 1.4 % slower than a call's best one in the mean. A rule by format was
// 4.7 % slower, on heads of 248320 rows by 2048 8 to 40 %; the law finds the best form of each.
#include "core/arch_registry.h"
#include "ops/generic/compiled_codecs.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/kernel_facts.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>

namespace ninferno::ops::detail::generic {
namespace {

constexpr int kWarps = 4; // a team (generic_volta_hmma.cuh)

constexpr double kVoltaAloneSteps   = 1300; // a warp by itself, a superblock
constexpr double kVoltaAroundSteps  = 7000; // a warp, around its loop
constexpr double kVoltaConvertSteps = 1300; // a launch that converts x

// What the facts say of a tile: how many of its CTAs an SM holds, and of a warp's superblock the
// instructions and the clocks they stall.
struct Tile {
    int resident        = 0;
    double instructions = 0;
    double stalls       = 0;
};

// `key`: the row's format, epilogue, column groups, halves, sides and own (kernel_facts.py).
std::optional<Tile> tile_facts(const std::string& key, int teams) {
    static const auto rows = [] {
        std::map<std::string, kernel_facts::KernelFacts> out;
        for (auto& [name, facts] : kernel_facts::section_rows("70", "vhmma")) {
            out.emplace(name, facts);
        }
        return out;
    }();
    const auto row = rows.find(key);
    if (row == rows.end() || !row->second.loop || !row->second.loop->schedule) return std::nullopt;
    const auto& facts = row->second;
    const auto& sm    = arch_registry::find(70);
    const int warps   = teams * kWarps;
    // Registers come eight at a time.
    const int by_registers = sm.registers_per_sm / ((facts.registers + 7) / 8 * 8 * 32 * warps);
    const auto by_shared   = sm.smem_per_sm / std::max<std::size_t>(facts.static_shared_bytes, 1);
    const int resident     = std::min({by_registers, static_cast<int>(by_shared),
                                       sm.max_threads_per_sm / (32 * warps), sm.max_blocks_per_sm});
    return Tile{std::max(resident, 1), static_cast<double>(facts.loop->total),
                static_cast<double>(facts.loop->schedule->stall_sum)};
}

} // namespace

std::string_view volta_hmma_format(WeightCodec codec) {
    switch (codec) {
#define NINFERNO_VOLTA_NAME(CODEC, TYPE)                                                           \
    case WeightCodec::CODEC:                                                                       \
        return #TYPE;
        NINFERNO_VOLTA_HMMA_CODECS(NINFERNO_VOLTA_NAME)
#undef NINFERNO_VOLTA_NAME
    default:
        return "";
    }
}

std::optional<VoltaHmmaSteps> volta_hmma_steps(WeightCodec codec, Epilogue epilogue, int rows,
                                               int k, int tokens, int sms, VoltaHmmaForm form,
                                               bool chain) {
    const int groups = volta_hmma_groups(tokens);
    const bool sides = volta_hmma_sides(codec, epilogue, groups);
    const int teams  = (form.halves ? 2 : 1) * (sides ? 2 : 1);
    const std::string tile =
        std::string(volta_hmma_format(codec)) + ' ' + std::to_string(static_cast<int>(epilogue)) +
        ' ' + std::to_string(groups) + (form.halves ? " 1" : " 0") + (sides ? " 1 " : " 0 ");
    const auto staged = tile_facts(tile + '0', teams);
    const auto own    = form.own ? tile_facts(tile + '1', teams) : staged;
    if (!staged || !own) return std::nullopt;
    // The conversion's instructions are for eight columns.
    const auto at = [&](double Tile::* count) {
        return (*staged).*count + ((*own).*count - (*staged).*count) * tokens / 8;
    };
    const double instructions = at(&Tile::instructions);
    const double alone =
        chain ? std::max(kVoltaAloneSteps, instructions + at(&Tile::stalls)) : kVoltaAloneSteps;
    const double loops = std::ceil(std::ceil(k / 256.0) / (form.halves ? 2 : 1));
    const auto wave    = [&](double ctas) {
        return loops * std::max(alone, ctas * teams * instructions) + kVoltaAroundSteps;
    };
    const double share = rows / (32.0 * std::max(sms, 1)); // CTAs an SM
    const double held = own->resident, most = std::ceil(share);
    VoltaHmmaSteps out{.steps = form.own ? 0.0 : kVoltaConvertSteps, .together = true};
    // Past some eight waves they no longer stand in step.
    if (share > 8 * held) {
        out.steps += share / held * wave(held);
        out.together = false;
        return out;
    }
    const double rest = std::fmod(most, held);
    out.steps += std::floor(most / held) * wave(held) + (rest > 0 ? wave(rest) : 0);
    return out;
}

VoltaHmmaForm volta_hmma_form(WeightCodec codec, Epilogue epilogue, int rows, int k, int tokens,
                              int sms, bool room) {
    VoltaHmmaForm best{.halves = false, .own = !room};
    double least = std::numeric_limits<double>::max();
    for (const bool halves : {false, true}) {
        for (const bool own : {false, true}) {
            if (!own && !room) continue;
            const VoltaHmmaForm form{.halves = halves, .own = own};
            const auto count = volta_hmma_steps(codec, epilogue, rows, k, tokens, sms, form, false);
            if (count && count->steps < least) {
                least = count->steps;
                best  = form;
            }
        }
    }
    return best;
}

} // namespace ninferno::ops::detail::generic
