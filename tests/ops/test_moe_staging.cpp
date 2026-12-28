// Exercise both offload launches through the actual copy, including missing planes, slot
// padding and more experts than the staging area can hold. The oracle assigns slots on host.
#include "core/device.h"
#include "ops/moe/moe_internal.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
namespace moe = ninferno::ops::detail::moe;

namespace {

using Byte          = std::uint8_t;
using Entry         = const Byte*;
constexpr int kSlot = 64;

void check(DeviceContext& device, int experts, bool pre) {
    const int slots = experts / 3;
    std::vector<Byte> source(kSlot * experts);
    for (std::size_t i = 0; i < source.size(); ++i) { source[i] = (i * 13 + i / kSlot) & 255; }
    DeviceBuffer bank = to_device(source), held = to_device(source);
    DeviceBuffer staging(slots * kSlot), scratch(moe::kStagePlanBytes);
    staging.fill(0xcc);
    const auto* resident = static_cast<Entry>(held.p);
    auto* copies         = static_cast<Byte*>(staging.p);
    std::vector<Entry> tables(6 * experts);
    std::vector<int> ids, count(experts);
    for (int e = 0; e < experts; ++e) {
        const auto* base        = (e % 3 == 0 ? resident : static_cast<Entry>(bank.p)) + kSlot * e;
        tables[e]               = base;
        tables[3 * experts + e] = base + 32;
        count[e]                = (7 * e + 2) % 5;
        ids.insert(ids.end(), count[e], e);
    }
    DeviceBuffer input = to_device(ids), table = to_device(tables);
    DeviceBuffer output(6 * experts * sizeof(Entry)), map(experts * sizeof(int));
    output.fill();
    moe::StageArgs a;
    a.ids           = static_cast<int*>(input.p);
    a.assignments   = static_cast<int>(ids.size());
    a.experts       = experts;
    a.arena_begin   = resident;
    a.arena_end     = resident + source.size();
    a.staging       = copies;
    a.staging_slots = slots;
    a.plan          = scratch.p;
    a.slot_bytes    = kSlot;
    a.at[3]         = 32;
    a.chunks[0] = a.chunks[3] = 1;
    a.chunks_per_expert       = 2;
    for (int b = 0; b < 2; ++b) {
        a.tables[b] = static_cast<const Entry*>(table.p) + 3 * b * experts;
        a.out[b]    = static_cast<Entry*>(output.p) + 3 * b * experts;
    }
    if (pre) {
        moe::launch_prestage(a, static_cast<int*>(map.p), 4, device.stream);
    } else {
        moe::launch_stage(a, 4, false, device.stream);
    }
    device.synchronize();

    std::vector<int> misses, slot(experts, -1);
    for (int e = 0; e < experts; ++e) {
        if (e % 3 != 0 && (pre || count[e])) { misses.push_back(e); }
    }
    if (!pre) {
        std::stable_sort(misses.begin(), misses.end(),
                         [&](int a, int b) { return count[a] > count[b]; });
    }
    std::vector<Byte> expected(slots * kSlot, 0xcc);
    for (int i = 0; i < std::min(slots, static_cast<int>(misses.size())); ++i) {
        const int e = misses[i];
        slot[e]     = i;
        for (int offset : {0, 32}) {
            std::copy_n(source.begin() + e * kSlot + offset, 16,
                        expected.begin() + i * kSlot + offset);
        }
    }
    if (from_device<Byte>(staging, expected.size()) != expected) {
        throw std::runtime_error("incorrect staged planes or overwritten padding");
    }
    if (pre) {
        if (from_device_i32(map, experts) != slot) {
            throw std::runtime_error("incorrect slot map");
        }
        return;
    }
    for (int e = 0; e < experts; ++e) {
        if (!count[e]) {
            tables[e] = tables[3 * experts + e] = nullptr;
        } else if (slot[e] >= 0) {
            tables[e]               = copies + slot[e] * kSlot;
            tables[3 * experts + e] = tables[e] + 32;
        }
    }
    if (from_device<Entry>(output, tables.size()) != tables) {
        throw std::runtime_error("incorrect routed table");
    }
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        DeviceContext device;
        for (int e : {31, 128, 255, 256, 257, 384, 513, 1024}) {
            check(device, e, false);
            check(device, e, true);
        }
    } catch (const std::exception& e) {
        std::cerr << "MoE staging: " << e.what() << '\n';
        return 1;
    }
}
