// The expert offload's file readers (#1574, models/common/expert_fetch.h): a call's experts land
// in the bounce slot of their copy index, at the layer's own slot stride and plane offsets, read
// from the right place in the file. Two layers of different slot sizes: the copy kernel strides
// the bounce by the call's slot (ops::moe_expert_slot), so a reader striding by the largest
// layer's put a smaller layer's experts where the kernel did not read them (Qwen4 UD-Q4_K_M, its
// banks in mixed formats: every file-resident start computed NaN). Reads cross continuation parts
// (codex on #1586: an artifact may split an object between its files).
#include "core/device.h"
#include "models/common/expert_fetch.h"
#include "ops/host_moe/expert_fetch.h"
#include "ops/moe/moe_internal.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace ninferno;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

// The byte at `offset` of the test file.
std::uint8_t pattern(std::uint64_t offset) {
    return static_cast<std::uint8_t>((offset * 2654435761ULL) >> 13);
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("expert fetch: no CUDA device, skipped\n");
        return 0;
    }
    const auto path = std::filesystem::temp_directory_path() / "ninferno_expert_fetch_test.bin";
    constexpr std::uint64_t kFile = 4u << 20;
    {
        std::vector<char> bytes(kFile);
        for (std::uint64_t i = 0; i < kFile; ++i) { bytes[i] = static_cast<char>(pattern(i)); }
        std::ofstream(path, std::ios::binary).write(bytes.data(), std::streamsize(kFile));
    }
    // Layer 0 pinned (never fetched); layer 1 of 2 planes (slot 1024); layer 2 of 6 planes, its
    // slot 3584 the bounce's.
    std::vector<models::FetchLayer> layers(4);
    layers[1].offset[0]      = 4096;
    layers[1].plane_bytes[0] = 300;
    layers[1].offset[3]      = 200000;
    layers[1].plane_bytes[3] = 500;
    layers[1].at[3]          = 512;
    layers[1].slot           = 1024;
    std::size_t at           = 0;
    for (int q = 0; q < 6; ++q) {
        layers[2].offset[q]      = 1000000 + 100000 * std::uint64_t(q);
        layers[2].plane_bytes[q] = 256 + 64 * std::size_t(q);
        layers[2].at[q]          = at;
        at += 512;
    }
    layers[2].slot = at + 512;
    // A gate plane that crosses both a range and a file boundary, a
    // short scale, no high bits and a down plane with a partial last range.
    constexpr std::size_t range = ops::host_moe::kFetchRange;
    auto& routed                = layers[3];
    routed.offset[0]            = 0;
    routed.plane_bytes[0]       = range + 16;
    routed.offset[2]            = 1800000;
    routed.plane_bytes[2]       = 80;
    routed.at[2]                = range + 256;
    routed.offset[3]            = 2u << 20;
    routed.plane_bytes[3]       = range + 128;
    routed.at[3]                = range + 512;
    routed.slot                 = 2 * range + 768;

    // The artifact as two continuation parts split inside one read (layer 2, expert 1, plane 0):
    // pieces map artifact offsets to (file, offset). Both "files" are the test file; part 2's
    // offsets are past the split.
    constexpr std::uint64_t kSplit = 1000300; // inside expert 1's plane 0 of layer 2
    const std::vector<models::FetchPiece> pieces{{0, kSplit, 0, 0},
                                                 {kSplit, kFile - kSplit, 1, kSplit}};
    models::ExpertFetch fetch({path, path}, pieces, layers, 8, routed.slot, 4);
    auto* box       = fetch.box();
    auto check_call = [&](int layer, std::vector<int> experts) {
        box->layer = layer;
        box->count = static_cast<int>(experts.size());
        for (std::size_t i = 0; i < experts.size(); ++i) { box->expert[i] = experts[i]; }
        fetch.fetch_now();
        const auto& l = layers[static_cast<std::size_t>(layer)];
        bool ok       = true;
        for (std::size_t i = 0; i < experts.size(); ++i) {
            for (int q = 0; q < 6; ++q) {
                if (l.plane_bytes[q] == 0) { continue; }
                const std::uint8_t* got = fetch.bounce() + i * l.slot + l.at[q];
                const std::uint64_t from =
                    l.offset[q] + std::uint64_t(experts[i]) * l.plane_bytes[q];
                for (std::size_t b = 0; b < l.plane_bytes[q]; ++b) {
                    ok = ok && got[b] == pattern(from + b);
                }
            }
        }
        return ok;
    };
    check(check_call(1, {3, 0, 7}), "a small layer's experts at its own slot stride");
    check(check_call(2, {1, 5}), "a full layer's six planes at their offsets");
    check(fetch.experts_read() == 5, "five experts read");
    // Drive the actual planner, mapped reader team and copy kernel. Force
    // sequence rollover and stale ticket stamps. Each call changes the
    // requested IDs, so a stale bounce read cannot pass by reuse.
    namespace moe         = ops::detail::moe;
    constexpr int experts = 6;
    DeviceBuffer ids(65536 * sizeof(int)), plan(moe::kStagePlanBytes);
    DeviceBuffer empty(6 * experts * sizeof(void*)), out(empty.bytes);
    DeviceBuffer state(2 * sizeof(unsigned)), arena((experts + 2) * routed.slot);
    empty.fill();
    state.fill(0xff);
    for (auto& ticket : box->ready) {
        ticket.index = 0;
        ticket.seq   = 1;
    }
    moe::StageArgs a;
    a.ids             = static_cast<const int*>(ids.p);
    a.experts         = experts;
    a.tables[0]       = static_cast<const std::uint8_t* const*>(empty.p);
    a.tables[1]       = a.tables[0] + 3 * experts;
    a.out[0]          = static_cast<const std::uint8_t**>(out.p);
    a.out[1]          = a.out[0] + 3 * experts;
    a.arena_begin     = static_cast<std::uint8_t*>(arena.p);
    a.arena_end       = a.arena_begin + arena.bytes;
    a.staging         = static_cast<std::uint8_t*>(arena.p) + routed.slot;
    a.staging_slots   = experts;
    a.plan            = plan.p;
    a.fetch           = fetch.device_box();
    a.fetch_state     = static_cast<unsigned*>(state.p);
    a.fetch_bounce    = fetch.device_bounce();
    unsigned previous = 0;
    auto stage        = [&](int layer, std::vector<int> which, int sms, bool long_call = false) {
        const auto& l       = layers[static_cast<std::size_t>(layer)];
        a.slot_bytes        = l.slot;
        a.layer             = layer;
        a.chunks_per_expert = 0;
        for (int q = 0; q < 6; ++q) {
            a.at[q]     = l.at[q];
            a.chunks[q] = static_cast<std::int64_t>(l.plane_bytes[q] / 16);
            a.chunks_per_expert += a.chunks[q];
        }
        auto request = which;
        if (long_call) { request.resize(65536, which.front()); }
        a.assignments = static_cast<int>(request.size());
        if (!request.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(ids.p, request.data(), request.size() * sizeof(int),
                                              cudaMemcpyHostToDevice, nullptr));
        }
        arena.fill(0x35);
        const auto before = fetch.experts_read(), bytes = fetch.bytes_read();
        moe::launch_stage(a, sms, false, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        std::vector<std::uint8_t> got(arena.bytes), want(arena.bytes, 0x35);
        arena.copy_to_host(got.data(), got.size());
        std::sort(which.begin() + (long_call ? 1 : 0), which.end());
        for (std::size_t m = 0; m < which.size(); ++m) {
            for (int q = 0; q < 6; ++q) {
                const auto from =
                    l.offset[q] + static_cast<std::uint64_t>(which[m]) * l.plane_bytes[q];
                const auto to = routed.slot + m * l.slot + l.at[q];
                for (std::size_t i = 0; i < l.plane_bytes[q]; ++i) want[to + i] = pattern(from + i);
            }
        }
        check(got == want, "staged planes, guard slots and untouched padding");
        check(fetch.experts_read() - before == which.size(), "one fetch per expert");
        check(fetch.bytes_read() - bytes ==
                         which.size() * static_cast<std::size_t>(a.chunks_per_expert) * 16,
                     "only the requested planes were read");
        std::array<unsigned, 2> seq{};
        state.copy_to_host(seq.data(), state.bytes);
        if (!which.empty()) {
            if (++previous == 0) { previous = 1; }
            check(box->done == previous, "reader completion");
            check(box->parts == (layer == 3 ? 3 : 1), "number of parts");
            if (layer == 3) {
                // Publication order is arbitrary. Every requested part
                // must occur exactly once for this sequence.
                const std::size_t jobs = which.size() * 3;
                std::vector<int> work(jobs);
                for (std::size_t i = 0; i < jobs; ++i) {
                    const auto& ticket = box->ready[i];
                    check(ticket.seq == previous, "ticket sequence");
                    work[i] = ticket.index;
                }
                std::sort(work.begin(), work.end());
                for (std::size_t i = 0; i < jobs; ++i) {
                    check(work[i] == static_cast<int>(i), "one ticket for every range");
                }
            }
        }
        check(seq[0] == previous && seq[1] == (which.empty() ? 0 : previous),
                     "sequence and empty fetch");
    };
    stage(3, {5, 0, 3, 2, 4, 1}, 32);
    stage(2, {0, 2, 4}, 3);
    stage(3, {}, 7);
    stage(3, {1}, 1);
    stage(3, {5, 2, 0}, 11);
    // Reuse the same mailbox and bounce addresses. Leave dormant
    // sequence-one tickets after a large call, approach wrap with a
    // small call and a whole-slot call, then wrap to one again.
    previous = ~0U - 2U;
    const std::array<unsigned, 2> near_wrap{previous, 0};
    state.copy_from_host(near_wrap.data(), state.bytes);
    stage(3, {2}, 11);
    stage(2, {5, 1}, 3);
    stage(3, {}, 7);
    check(box->ready[17].seq == 1, "dormant ticket before wrap");
    stage(3, {5, 3}, 11);
    check(previous == 1, "wrapped sequence skips zero");
    for (int i = 6; i < ops::host_moe::kFetchTickets; ++i) {
        check(box->ready[i].seq == 0, "wrap cleared every unused ticket");
    }
    stage(3, {4, 0, 1, 3}, 1);
    // The first ID dominates each prompt. It must keep slot zero
    // while all remaining misses tie in ascending expert ID order.
    stage(3, {5, 0, 3, 2, 4, 1}, 32, true);
    stage(2, {4, 1, 0}, 3, true);
    std::filesystem::remove(path);
    if (failures == 0) { std::printf("expert fetch: all passed\n"); }
    return failures == 0 ? 0 : 1;
}
