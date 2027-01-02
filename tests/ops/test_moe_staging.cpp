// Exercise both offload launches through the actual copy, including missing planes, slot
// padding and more experts than the staging area can hold. The oracle assigns slots on host.
#include "core/device.h"
#include "ops/moe/moe_internal.h"
#include "ops/host_moe/host_moe.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
namespace moe = ninferno::ops::detail::moe;

namespace {

using Byte          = std::uint8_t;
using Entry         = const Byte*;
constexpr int kSlot = 64;

void check(DeviceContext& device, int experts, bool pre, bool cached = false,
           bool with_jobs = false) {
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
        // Mix distinct and equal priorities around the saturated
        // bucket. The full copy order still comes from the CPU sort.
        if (cached && !pre && experts >= 512) {
            count[e] = e < 12 ? 126 + (e % 4) : (7 * e + 2) % 17;
        }
        ids.insert(ids.end(), count[e], e);
    }
    if (with_jobs) {
        const auto pattern = ids;
        while (ids.size() < 32768 || ids.size() <= 64U * experts) {
            ids.insert(ids.end(), pattern.begin(), pattern.end());
        }
        std::fill(count.begin(), count.end(), 0);
        for (int id : ids) ++count[id];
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
    DeviceBuffer heat, calls, locations;
    const std::vector<float> heats(experts, 2.5F);
    if (cached) {
        // An existing cache can stage a wide call without admitting new residents.
        std::vector<int> location(experts, -1);
        for (int e = 0; e < experts; e += 3) { location[e] = e; }
        heat             = to_device(heats);
        calls            = to_device_i32({9});
        locations        = to_device_i32(location);
        a.cache.slots    = experts;
        a.cache.slot_of  = static_cast<int*>(locations.p);
        a.cache.heat     = static_cast<float*>(heat.p);
        a.cache.routed   = static_cast<int*>(calls.p);
        a.cache.bank[0]  = static_cast<Entry>(bank.p);
        a.cache.bank[3]  = a.cache.bank[0] + 32;
        a.cache.plane[0] = a.cache.plane[3] = kSlot;
    }
    if (pre) {
        moe::launch_prestage(a, static_cast<int*>(map.p), 4, device.stream);
    } else if (with_jobs) {
        // Publish the job list on the same stream as a real untiled call.
        const int n = a.assignments;
        DeviceBuffer scratch_jobs((5 * n + 1) * sizeof(int));
        auto* p = static_cast<int*>(scratch_jobs.p);
        moe::PlanArgs jobs;
        jobs.ids          = a.ids;
        jobs.experts      = experts;
        jobs.top_k        = 1;
        jobs.assignments  = n;
        jobs.packed_token = p;
        jobs.slot_of      = p + n;
        jobs.job_expert   = p + 2 * n;
        jobs.job_begin    = p + 3 * n;
        jobs.job_count    = p + 4 * n;
        jobs.job_total    = p + 5 * n;
        moe::launch_plan(jobs, device.stream);
        moe::launch_stage(a, 4, false, device.stream, &jobs);
        device.synchronize();
    } else {
        moe::launch_stage(a, 4, false, device.stream);
    }
    device.synchronize();

    if (cached &&
        (from_device<float>(heat, experts) != heats || from_device_i32(calls, 1)[0] != 9)) {
        throw std::runtime_error("a wide call, which admits nothing, heats its experts");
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
        // Long, incomplete routes must leave inactive entries untouched.
        const bool prompt = experts == 128 || experts == 512;
        do {
            wide.insert(wide.end(), ids.begin(), ids.end());
        } while (wide.size() < (prompt ? 131073u : 6 * ids.size()));
        if (experts == 256) {
            // Existing and missing experts, including several jobs of a hot expert.
            while (wide.size() < 32768) wide.insert(wide.end(), ids.begin(), ids.end());
            wide.resize(32768);
        }

        DeviceBuffer routes = to_device_i32(wide), stats(8 * sizeof(unsigned long long));
        stats.fill();
        a.ids              = static_cast<int*>(routes.p);
        a.assignments      = static_cast<int>(wide.size());
        a.staging_slots    = 0;
        a.prestage         = copies;
        a.prestage_slot_of = static_cast<int*>(map.p);
        a.stats            = static_cast<unsigned long long*>(stats.p);
        if (experts == 256) {
            const int n = a.assignments;
            DeviceBuffer scratch_jobs((5 * n + 1) * sizeof(int));
            auto* p = static_cast<int*>(scratch_jobs.p);
            moe::PlanArgs jobs;
            jobs.ids          = a.ids;
            jobs.experts      = experts;
            jobs.top_k        = 8;
            jobs.assignments  = n;
            jobs.packed_token = p;
            jobs.slot_of      = p + n;
            jobs.job_expert   = p + 2 * n;
            jobs.job_begin    = p + 3 * n;
            jobs.job_count    = p + 4 * n;
            jobs.job_total    = p + 5 * n;
            moe::launch_plan(jobs, device.stream);
            moe::launch_stage(a, 4, false, device.stream, &jobs);
            device.synchronize();
        } else {
            moe::launch_stage(a, 4, false, device.stream);
            device.synchronize();
        }
        std::vector<unsigned long long> counters(8);
        const int offset = a.admits ? 0 : 4;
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

// An incomplete distinct set split across several offload tiles, with
// ties for the last staging slot and a missing plane in each bank.
void check_tiled_copy(DeviceContext& device, int tokens) {
    constexpr int experts = 256, slots = 13;
    std::vector<int> ids(tokens * 8), counts(experts);
    for (int i = 0; i < tokens; ++i) {
        for (int j = 0; j < 8; ++j) {
            const int e    = ((i & 1 ? i * 19 : 0) + j) % 191;
            ids[i * 8 + j] = e;
            ++counts[e];
        }
    }
    std::vector<Byte> source(experts * kSlot);
    for (int i = 0; i < experts * kSlot; ++i) source[i] = (i / kSlot + i) & 255;
    auto input = to_device(ids), original = to_device(source);
    auto* bytes = static_cast<Entry>(original.p);
    std::vector<Entry> tables(6 * experts), expected(6 * experts);
    std::vector<int> order;
    for (int e = 0; e < experts; ++e) {
        if (counts[e]) order.push_back(e);
        for (int row : {0, 3}) {
            const int at = row * experts + e;
            tables[at]   = bytes + e * kSlot + row / 3 * 32;
            if (counts[e]) expected[at] = tables[at];
        }
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return counts[a] > counts[b]; });
    auto table = to_device(tables);
    DeviceBuffer output(6 * experts * sizeof(Entry)), staging(slots * kSlot);
    DeviceBuffer scratch(moe::kStagePlanBytes), stats(8 * sizeof(unsigned long long));
    output.fill();
    stats.fill();
    staging.fill(0xcc);
    moe::StageArgs a;
    a.ids           = static_cast<const int*>(input.p);
    a.experts       = experts;
    a.top_k         = 8;
    a.assignments   = int(ids.size());
    a.plan          = scratch.p;
    a.stats         = static_cast<unsigned long long*>(stats.p);
    a.staging       = static_cast<Byte*>(staging.p);
    a.staging_slots = slots;
    a.slot_bytes    = kSlot;
    a.at[3]         = 32;
    a.chunks[0] = a.chunks[3] = 1;
    a.chunks_per_expert       = 2;
    for (int b = 0; b < 2; ++b) {
        a.tables[b] = static_cast<const Entry*>(table.p) + 3 * b * experts;
        a.out[b]    = static_cast<Entry*>(output.p) + 3 * b * experts;
    }
    moe::launch_stage(a, 4, false, device.stream);
    device.synchronize();
    std::vector<Byte> copied(slots * kSlot, 0xcc);
    for (int i = 0; i < slots; ++i) {
        const int e = order[i];
        for (int offset : {0, 32}) {
            const int dst = i * kSlot + offset;
            std::copy_n(source.begin() + e * kSlot + offset, 16, copied.begin() + dst);
            expected[(offset ? 3 * experts : 0) + e] = a.staging + dst;
        }
    }
    std::vector<unsigned long long> counters(8);
    counters[4] = 1;
    counters[5] = counters[6] = order.size();
    if (from_device<Byte>(staging, copied.size()) != copied ||
        from_device<Entry>(output, expected.size()) != expected ||
        from_device<unsigned long long>(stats, 8) != counters) {
        throw std::runtime_error("tiled expert slots, copied planes or counters");
    }
}

// Fixed expert frequencies make the mailbox cutoff exact. The assignment permutation
// forces a compacted range to span several warps, including holes and a partial warp.
void check_mailbox(DeviceContext& device, int tokens, int top_k, bool skew = false) {
    constexpr int experts = 64, hidden = 256;
    const int count = tokens * top_k;
    std::vector<int> ids(count);
    std::vector<float> weights(count);
    std::vector<std::uint16_t> x(tokens * hidden);
    std::iota(x.begin(), x.end(), 0);
    for (int i = 0; i < count; ++i) {
        const int lane = i % top_k;
        ids[i]         = skew ? (lane < 6 ? lane : 2 * (i / top_k) + lane) : (i * 17 + 3) % experts;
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
            // Six experts each have 13 assignments. Four fit. Skip
            // two and use the final 12 entries for singletons.
            if (skew) {
                if (ids[i] == 4 || ids[i] == 5 || ids[i] >= 18) continue;
            } else if (count > experts && ids[i] >= experts / (count / experts)) {
                continue;
            }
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
// Count a long prompt with a short last stripe. A late vote sets
// the top priority. The runners-up stay tied by expert ID.
void check_prompt_tiles(DeviceContext& device) {
    constexpr int experts = 512, slots = 4;
    std::vector<int> ids;
    for (int t = 0; t < 16384; ++t)
        for (int e = experts - 1; e >= experts - 8; --e) ids.push_back(e);
    ids.push_back(experts - 1);
    auto routes = to_device_i32(ids);
    std::vector<Byte> source(experts * kSlot);
    for (int i = 0; i < experts * kSlot; ++i) source[i] = static_cast<Byte>(i / kSlot + i);
    auto bank  = to_device(source);
    auto start = static_cast<Entry>(bank.p);
    std::vector<Entry> tables(6 * experts);
    for (int e = 0; e < experts; ++e) {
        tables[e]               = start + e * kSlot;
        tables[e + 3 * experts] = tables[e] + 32;
    }
    auto table = to_device(tables);
    DeviceBuffer scratch(moe::kStagePlanBytes), staging(slots * kSlot),
        out(tables.size() * sizeof(Entry));
    staging.fill(0xcc);
    moe::StageArgs a;
    a.ids           = static_cast<int*>(routes.p);
    a.assignments   = static_cast<int>(ids.size());
    a.experts       = experts;
    a.staging       = static_cast<Byte*>(staging.p);
    a.arena_begin   = a.staging;
    a.arena_end     = a.staging + slots * kSlot;
    a.staging_slots = slots;
    a.slot_bytes    = kSlot;
    a.plan          = scratch.p;
    a.at[3]         = 32;
    a.chunks[0] = a.chunks[3] = 1;
    a.chunks_per_expert       = 2;
    for (int b = 0; b < 2; ++b) {
        a.tables[b] = static_cast<const Entry*>(table.p) + b * 3 * experts;
        a.out[b]    = static_cast<Entry*>(out.p) + b * 3 * experts;
    }
    moe::launch_stage(a, 4, false, device.stream);
    device.synchronize();
    std::vector<Byte> expected(slots * kSlot, 0xcc);
    for (int slot = 0; slot < slots; ++slot) {
        const int e = slot ? experts - 9 + slot : experts - 1;
        for (int offset : {0, 32})
            std::copy_n(source.begin() + e * kSlot + offset, 16,
                        expected.begin() + slot * kSlot + offset);
    }
    if (from_device<Byte>(staging, expected.size()) != expected)
        throw std::runtime_error("incorrect prompt-tile staging order");
}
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

// 400 calls of a layer of 40 experts with 9 slots against the cache's rule on the host: a missed
// expert takes the slot of the coldest one the call does not route. Every seventh is a prefetch,
// which heats none. The count of the assignments begins where the heats are scaled down after 261
// calls: 29 of the 40 then are of experts that call does not route.
void check_heat(DeviceContext& device, int slots = 9) {
    constexpr int begin = 4500;
    const bool boundary = slots != 9;
    const int experts   = boundary ? slots + 120 : 40;
    std::vector<Byte> planes(experts * 16);
    for (int e = 0; e < experts; ++e)
        std::fill_n(planes.begin() + 16 * e, 16, static_cast<Byte>(e));
    DeviceBuffer bank = to_device(planes), cache(slots * 16), staging(experts * 16);
    cache.fill();
    auto* const cached = static_cast<Byte*>(cache.p);
    const auto* banked = static_cast<Entry>(bank.p);
    std::vector<Entry> tables(6 * experts);
    std::vector<int> owner(slots, -1), location(experts, -1);
    std::vector<float> heats(experts);
    // Cold slots on both sides of tile boundaries. Prefetch leaves the ties
    // intact, including signed zeros and two adjacent positive floats.
    if (boundary) {
        for (int e = 0; e < slots; ++e) {
            heats[e] = e % 9 == 0 ? -0.0F : e % 9 == 1 ? 0.0F : e % 2 ? 0x1.000002p0F : 1.0F;
        }
    }
    for (int e = 0; e < experts; ++e) { tables[e] = banked + 16 * e; }
    DeviceBuffer table = to_device(tables), output(6 * experts * sizeof(Entry)),
                 scratch(moe::kStagePlanBytes), slot_of = to_device_i32(location),
                 expert_of = to_device_i32(owner), heat = to_device(heats),
                 calls = to_device_i32({begin});
    moe::StageArgs a;
    a.experts     = experts;
    a.arena_begin = cached;
    a.arena_end   = cached + cache.bytes;
    a.plan        = scratch.p;
    a.slot_bytes  = 16;
    a.chunks[0] = a.chunks_per_expert = 1;
    a.tables[0]                       = static_cast<const Entry*>(table.p);
    a.tables[1]                       = a.tables[0] + 3 * experts;
    a.admits                          = true;
    a.cache.slots                     = slots;
    a.cache.bank[0]                   = banked;
    a.cache.plane[0] = a.cache.slot_bytes = 16;
    a.cache.slot_base                     = cached;
    a.cache.slot_of                       = static_cast<int*>(slot_of.p);
    a.cache.expert_of                     = static_cast<int*>(expert_of.p);
    a.cache.heat                          = static_cast<float*>(heat.p);
    a.cache.routed                        = static_cast<int*>(calls.p);
    std::mt19937 random(7);
    int counted = begin;
    const int fills = (slots + 255) / 256;
    for (int call = 0; call < (boundary ? fills + 2 : 400); ++call) {
        const bool prefetch = boundary || call % 7 == 6;
        std::vector<int> ids(1 + random() % 12), count(experts);
        for (int& e : ids) { // few experts often, all sometimes, and others often later
            e = static_cast<int>(std::min(random() % experts, random() % experts) + call / 20) %
                experts;
            ++count[e];
        }
        // Tied priorities across warps, some experts repeated. Fill the cache and a
        // short staging bank, leaving the last misses in place.
        const bool crowded = call == 301;
        if (boundary) {
            ids.clear();
            std::ranges::fill(count, 0);
            if (call < fills) {
                for (int e = call * 256; e < std::min(slots, (call + 1) * 256); ++e) {
                    if (e % 47 != 11) { ids.push_back(e); }
                }
            } else {
                for (int e = 0; e < slots; e += 13) {
                    if (call != fills || location[e] >= 0) { ids.push_back(e); }
                }
                // First merge exactly sixteen misses over the stripes.
                // The next call exercises the full-ranking fallback.
                const int start = call == fills ? experts - 16 : slots;
                for (int e = experts - 1; e >= start; --e) { ids.push_back(e); }
            }
            for (int e : ids) { ++count[e]; }
        } else if (crowded) {
            ids.clear();
            std::ranges::fill(count, 0);
            for (int e = experts - 1; e >= 0; --e) {
                count[e] = 1 + e % 4;
                ids.insert(ids.end(), count[e], e);
            }
        }
        DeviceBuffer input = to_device_i32(ids);
        a.ids              = static_cast<int*>(input.p);
        a.assignments      = static_cast<int>(ids.size());
        a.staging          = prefetch ? nullptr : static_cast<Byte*>(staging.p);
        a.staging_slots    = prefetch ? 0 : crowded ? 5 : experts;
        a.out[0]           = prefetch ? nullptr : static_cast<Entry*>(output.p);
        a.out[1]           = prefetch ? nullptr : a.out[0] + 3 * experts;
        if (prefetch) {
            moe::launch_prefetch(a, 4, device.stream);
        } else {
            moe::launch_stage(a, 4, false, device.stream);
        }
        device.synchronize();
        // The rule on the host.
        std::vector<int> misses, cold;
        for (int e = 0; e < experts; ++e) {
            if (count[e] == 0) { continue; }
            if (!prefetch) {
                heats[e] += std::exp2(static_cast<float>(counted) / ops::kExpertHeatHalf);
            }
            if (location[e] < 0) { misses.push_back(e); }
        }
        std::ranges::stable_sort(misses, [&](int x, int y) { return count[x] > count[y]; });
        for (int s = 0; s < slots; ++s) {
            if (owner[s] < 0 || count[owner[s]] == 0) { cold.push_back(s); }
        }
        const auto heat_of = [&](int s) { return owner[s] < 0 ? -1.0F : heats[owner[s]]; };
        std::ranges::stable_sort(cold, [&](int x, int y) { return heat_of(x) < heat_of(y); });
        std::vector<Entry> read(experts);
        for (std::size_t i = 0; i < misses.size(); ++i) {
            if (i >= cold.size()) {
                const auto stage = i - cold.size();
                read[misses[i]]  = stage < static_cast<std::size_t>(a.staging_slots)
                                       ? static_cast<Entry>(staging.p) + 16 * stage
                                       : tables[misses[i]];
                continue;
            }
            const int s = cold[i];
            if (owner[s] >= 0) {
                location[owner[s]] = -1;
                tables[owner[s]]   = banked + 16 * owner[s];
            }
            owner[s]            = misses[i];
            location[misses[i]] = s;
            tables[misses[i]]   = cached + 16 * s;
        }
        if (!prefetch) {
            const float unit = std::exp2(static_cast<float>(counted) / ops::kExpertHeatHalf);
            if (2 * unit > 0x1p32F) {
                for (float& h : heats) { h /= unit; }
                counted = 0;
            }
            counted += static_cast<int>(ids.size());
        }
        const auto bytes = from_device<Byte>(cache, slots * 16);
        for (int s = 0; s < slots; ++s) {
            if (owner[s] >= 0 && bytes[16 * s + 5] != static_cast<Byte>(owner[s])) {
                throw std::runtime_error("a slot has another expert's bytes");
            }
        }
        if (from_device_i32(slot_of, experts) != location ||
            from_device_i32(expert_of, slots) != owner || from_device_i32(calls, 1)[0] != counted ||
            from_device<Entry>(table, tables.size()) != tables) {
            throw std::runtime_error("call " + std::to_string(call) +
                                     ": another slot than the coldest was taken");
        }
        const auto out = from_device<Entry>(output, experts);
        for (int e = 0; e < experts && !prefetch; ++e) {
            if (count[e] != 0 && out[e] != (location[e] >= 0 ? tables[e] : read[e])) {
                throw std::runtime_error("a call reads an expert from the wrong place");
            }
        }
    }
    if (!boundary && counted >= begin) {
        throw std::runtime_error("the heats were never scaled down");
    }
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        DeviceContext device;
        for (int n : {4096, 4097, 8191, 16384, 16385}) check_tiled_copy(device, n);
        for (int n : {1023, 1024, 1025, 8192, 8193, 32768}) check_response(device, n);
        // Publish the partially prestaged bank after a real copy.
        // Include both sides of the larger one-owner CTA boundary.
        for (int e : {257, 511, 512, 513, 1023, 1024}) check(device, e, true, true);
        for (int e : {128, 256, 511, 512}) {
            check(device, e, false, false, true);
            check(device, e, false, true, true);
        }
        check_heat(device);
        for (int slots : {127, 255, 256, 257, 319, 511, 513, 896}) { check_heat(device, slots); }
        check_mailbox(device, 1, 8);
        check_prompt_tiles(device);
        check_mailbox(device, 5, 8);
        check_mailbox(device, 16, 8);
        check_mailbox(device, 13, 8, true);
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
