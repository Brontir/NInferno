// Exercise both offload launches through the actual copy, including missing planes, slot
// padding and more experts than the staging area can hold. The oracle assigns slots on host.
#include "core/device.h"
#include "ops/moe/moe_internal.h"
#include "ops/host_moe/host_moe.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
namespace moe = ninferno::ops::detail::moe;

namespace {

using Byte          = std::uint8_t;
using Entry         = const Byte*;
constexpr int kSlot = 64;

void check(DeviceContext& device, int experts, bool pre, bool cached = false) {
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
    DeviceBuffer refs, locations;
    std::vector<Byte> expected_refs(experts);
    if (cached) {
        // An existing cache can stage a wide call without admitting new residents.
        std::vector<int> location(experts, -1);
        for (int e = 0; e < experts; e += 3) {
            location[e] = e;
            if (count[e]) { expected_refs[e] = 1; }
        }
        refs = DeviceBuffer(experts);
        refs.fill();
        locations        = to_device_i32(location);
        a.cache.slots    = experts;
        a.cache.slot_of  = static_cast<int*>(locations.p);
        a.cache.ref      = static_cast<Byte*>(refs.p);
        a.cache.bank[0]  = static_cast<Entry>(bank.p);
        a.cache.bank[3]  = a.cache.bank[0] + 32;
        a.cache.plane[0] = a.cache.plane[3] = kSlot;
        a.cache.admit_assignments           = 0;
    }
    if (pre) {
        moe::launch_prestage(a, static_cast<int*>(map.p), 4, device.stream);
    } else {
        moe::launch_stage(a, 4, false, device.stream);
    }
    device.synchronize();

    if (cached && from_device<Byte>(refs, experts) != expected_refs) {
        throw std::runtime_error("incorrect reference state after wide call");
    }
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
        // A wide successor consumes this partially populated bank. No regular
        // staging space is available. Uncovered experts must stay in place.
        std::vector<int> wide;
        for (int i = 0; i < 6; ++i) wide.insert(wide.end(), ids.begin(), ids.end());
        DeviceBuffer routes = to_device_i32(wide), stats(8 * sizeof(unsigned long long));
        stats.fill();
        a.ids              = static_cast<int*>(routes.p);
        a.assignments      = static_cast<int>(wide.size());
        a.staging_slots    = 0;
        a.prestage         = copies;
        a.prestage_slot_of = static_cast<int*>(map.p);
        a.stats            = static_cast<unsigned long long*>(stats.p);
        moe::launch_stage(a, 4, false, device.stream);
        device.synchronize();
        std::vector<unsigned long long> counters(8);
        const int offset = a.assignments <= a.cache.admit_assignments ? 0 : 4;
        ++counters[offset];
        for (int e = 0; e < experts; ++e) {
            if (!count[e]) continue;
            ++counters[offset + 1];
            if (e % 3 != 0) ++counters[offset + 2];
        }
        if (from_device<unsigned long long>(stats, 8) != counters ||
            from_device<Byte>(staging, expected.size()) != expected) {
            throw std::runtime_error("incorrect prestaged counters or modified bank");
        }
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

// Fixed expert frequencies make the mailbox cutoff exact. The assignment permutation
// forces a compacted range to span several warps, including holes and a partial warp.
void check_mailbox(DeviceContext& device, int tokens, int top_k) {
    constexpr int experts = 64, hidden = 256;
    const int count = tokens * top_k;
    std::vector<int> ids(count);
    std::vector<float> weights(count);
    std::vector<std::uint16_t> x(tokens * hidden);
    std::iota(x.begin(), x.end(), 0);
    for (int i = 0; i < count; ++i) {
        ids[i]     = (i * 17 + 3) % experts;
        weights[i] = (i + 1) * 0.001F;
    }
    DeviceBuffer input = to_device_i32(ids), gain = to_device(weights), hidden_data = to_device(x);
    DeviceBuffer storage(128), state(2 * sizeof(unsigned)), scratch(moe::kStagePlanBytes);
    state.fill();
    auto* p            = static_cast<Entry>(storage.p);
    DeviceBuffer table = to_device(std::vector<Entry>(6 * experts, p)),
                 call(6 * experts * sizeof(Entry));
    using Box = ops::host_moe::Mailbox;
    PinnedHostBuffer box(sizeof(Box) + hidden_data.bytes);
    std::memset(box.data(), 0, box.size());
    void* mapped = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&mapped, box.data(), 0));
    moe::StageArgs a;
    a.ids         = static_cast<int*>(input.p);
    a.assignments = count;
    a.experts     = experts;
    a.arena_begin = a.arena_end = p;
    a.plan                      = scratch.p;
    a.layer                     = 5;
    a.mailbox                   = mapped;
    a.x_offset                  = sizeof(Box);
    a.state                     = static_cast<unsigned*>(state.p);
    a.zero                      = p + 64;
    a.pcie_share256             = 0;
    a.top_k                     = top_k;
    a.tokens                    = tokens;
    a.hidden                    = hidden;
    a.weights                   = static_cast<float*>(gain.p);
    a.x                         = static_cast<std::uint16_t*>(hidden_data.p);
    for (int b = 0; b < 2; ++b) {
        a.tables[b] = static_cast<const Entry*>(table.p) + 3 * b * experts;
        a.out[b]    = static_cast<Entry*>(call.p) + 3 * b * experts;
    }
    for (unsigned seq = 1; seq <= 2; ++seq) {
        moe::launch_stage(a, 4, false, device.stream);
        device.synchronize();
        const auto* header = static_cast<const Box*>(box.data());
        if (header->seq != seq || header->layer != a.layer || header->tokens != tokens ||
            header->entries != std::min(count, ops::host_moe::kMaxEntries) ||
            std::memcmp(static_cast<Byte*>(box.data()) + a.x_offset, x.data(), hidden_data.bytes) !=
                0) {
            throw std::runtime_error("incorrect CPU notification or activation");
        }
        int rank = 0;
        for (int i = 0; i < count; ++i) {
            if (count > experts && ids[i] >= experts / (count / experts)) continue;
            if (rank >= header->entries || header->expert[rank] != ids[i] ||
                header->token[rank] != i / top_k || header->weight[rank] != weights[i]) {
                throw std::runtime_error("incorrect CPU assignment list");
            }
            ++rank;
        }
        if (rank != header->entries) throw std::runtime_error("CPU assignment count");
    }
}

// A real mapped mailbox, including the no-work path and the first tail
// after a complete grid. Keep guard values after the actual BF16 output.
void check_response(DeviceContext& device, int count) {
    using Box = ops::host_moe::Mailbox;
    PinnedHostBuffer box(sizeof(Box) + count * sizeof(float));
    auto* header = static_cast<Box*>(box.data());
    auto* sums   = reinterpret_cast<float*>(header + 1);
    void* mapped = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&mapped, box.data(), 0));
    std::vector<std::uint16_t> input(count + 3, 0xbeef), expected(input);
    for (int i = 0; i < count; ++i) {
        input[i]    = f32_to_bf16(static_cast<float>(i % 71 - 35) / 16);
        sums[i]     = static_cast<float>(i % 83 - 41) / 1024;
        expected[i] = f32_to_bf16(bf16_to_f32(input[i]) + sums[i]);
    }
    for (unsigned seq : {0U, 7U}) {
        header->done        = seq;
        DeviceBuffer output = to_device(input);
        DeviceBuffer state  = to_device(std::vector<unsigned>{7U, seq});
        cuda_synchronize();
        moe::launch_cpu_merge(mapped, sizeof(Box), static_cast<unsigned*>(state.p),
                              static_cast<std::uint16_t*>(output.p), 1, count, device.stream);
        device.synchronize();
        if (from_device<std::uint16_t>(output, input.size()) != (seq ? expected : input)) {
            throw std::runtime_error("incorrect mapped expert response");
        }
    }
}

// Three slots, one routed hit, and two more misses than can fit. Each unsuccessful
// search still advances the hand once around the CLOCK plus one slot modulo its size.
void check_clock(DeviceContext& device) {
    constexpr int experts = 8, slots = 3;
    std::vector<Byte> planes(experts * 16);
    for (int e = 0; e < experts; ++e)
        std::fill_n(planes.begin() + 16 * e, 16, static_cast<Byte>(e));
    DeviceBuffer bank  = to_device(planes);
    DeviceBuffer cache = to_device(std::vector<Byte>(planes.begin(), planes.begin() + 16 * slots));
    auto* cached       = static_cast<Byte*>(cache.p);
    std::vector<Entry> tables(6 * experts);
    for (int e = 0; e < experts; ++e)
        tables[e] = (e < slots ? cached : static_cast<Entry>(bank.p)) + 16 * e;
    DeviceBuffer table     = to_device(tables), scratch(moe::kStagePlanBytes);
    DeviceBuffer slot_of   = to_device_i32({0, 1, 2, -1, -1, -1, -1, -1}),
                 expert_of = to_device_i32({0, 1, 2});
    DeviceBuffer ref = to_device(std::vector<Byte>{1, 0, 1}), hand = to_device_i32({0});
    moe::StageArgs a;
    a.experts     = experts;
    a.arena_begin = cached;
    a.arena_end   = cached + cache.bytes;
    a.plan        = scratch.p;
    a.chunks[0] = a.chunks_per_expert = 1;
    a.tables[0]                       = static_cast<const Entry*>(table.p);
    a.tables[1]                       = a.tables[0] + 3 * experts;
    a.cache.slots                     = slots;
    a.cache.bank[0]                   = static_cast<Entry>(bank.p);
    a.cache.plane[0] = a.cache.slot_bytes = 16;
    a.cache.slot_base                     = cached;
    a.cache.slot_of                       = static_cast<int*>(slot_of.p);
    a.cache.expert_of                     = static_cast<int*>(expert_of.p);
    a.cache.ref                           = static_cast<Byte*>(ref.p);
    a.cache.hand                          = static_cast<int*>(hand.p);
    const auto step = [&](std::vector<int> ids, std::vector<int> owners, int cursor,
                          std::vector<Byte> refs) {
        DeviceBuffer input = to_device_i32(ids);
        a.ids              = static_cast<int*>(input.p);
        a.assignments      = static_cast<int>(ids.size());
        moe::launch_prefetch(a, 4, device.stream);
        device.synchronize();
        std::vector<int> location(experts, -1);
        for (int e = 0; e < experts; ++e) tables[e] = static_cast<Entry>(bank.p) + 16 * e;
        std::vector<Byte> contents(slots * 16);
        for (int s = 0; s < slots; ++s) {
            location[owners[s]] = s;
            tables[owners[s]]   = cached + 16 * s;
            std::fill_n(contents.begin() + 16 * s, 16, static_cast<Byte>(owners[s]));
        }
        if (from_device_i32(hand, 1)[0] != cursor ||
            from_device_i32(slot_of, experts) != location ||
            from_device_i32(expert_of, slots) != owners || from_device<Byte>(ref, slots) != refs ||
            from_device<Byte>(cache, contents.size()) != contents ||
            from_device<Entry>(table, tables.size()) != tables) {
            throw std::runtime_error("incorrect CLOCK state or planes");
        }
    };
    step({0, 3, 4, 5, 6}, {0, 3, 4}, 2, {1, 1, 1});
    step({1, 7}, {7, 3, 1}, 1, {1, 0, 1});
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        DeviceContext device;
        for (int n : {1023, 1024, 1025, 8192, 8193, 32768}) check_response(device, n);
        check_clock(device);
        check_mailbox(device, 1, 8);
        check_mailbox(device, 5, 8);
        check_mailbox(device, 16, 8);
        check_mailbox(device, 16, 32);
        for (int e : {31, 128, 255, 256, 257, 384, 513, 1024}) {
            check(device, e, false);
            check(device, e, false, true);
            check(device, e, true);
        }
    } catch (const std::exception& e) {
        std::cerr << "MoE staging: " << e.what() << '\n';
        return 1;
    }
}
