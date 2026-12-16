// The expert offload's file readers (#1574, models/common/expert_fetch.h): a call's experts land
// in the bounce slot of their copy index, at the layer's own slot stride and plane offsets, read
// from the right place in the file. Two layers of different slot sizes: the copy kernel strides
// the bounce by the call's slot (ops::moe_expert_slot_bytes), so a reader striding by the largest
// layer's put a smaller layer's experts where the kernel did not read them (Qwen4 UD-Q4_K_M, its
// banks in mixed formats: every file-resident start computed NaN). Reads cross continuation parts
// (codex on #1586: an artifact may split an object between its files).
#include "models/common/expert_fetch.h"
#include "ops/host_moe/expert_fetch.h"

#include <cuda_runtime.h>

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
    std::vector<models::FetchLayer> layers(3);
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
    // The artifact as two continuation parts split inside one read (layer 2, expert 1, plane 0):
    // pieces map artifact offsets to (file, offset). Both "files" are the test file; part 2's
    // offsets are past the split.
    constexpr std::uint64_t kSplit = 1000300; // inside expert 1's plane 0 of layer 2
    const std::vector<models::FetchPiece> pieces{{0, kSplit, 0, 0},
                                                 {kSplit, kFile - kSplit, 1, kSplit}};
    models::ExpertFetch fetch({path, path}, pieces, layers, 8, layers[2].slot, 2);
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
    std::filesystem::remove(path);
    if (failures == 0) { std::printf("expert fetch: all passed\n"); }
    return failures == 0 ? 0 : 1;
}
