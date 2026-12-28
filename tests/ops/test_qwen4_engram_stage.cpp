// Qwen4EngramStage (--host-table disk): the engram rows the host stages from the table's file,
// copied to the Device and decoded in order, equal the fused embed over the whole table in Device
// memory, bit for bit, for prefill chunks (alternating tables), decode calls and repeats (the RAM
// row cache), in two encodings with the planes at unaligned file offsets.

#include "core/device.h"
#include "models/qwen3_5/execution/qwen4_engram.h"
#include "ninferno/ops/qwen4_ple.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninferno;
using namespace ninferno::test;
using namespace ninferno::test::quantized_weight;
namespace ex = ninferno::models::qwen3_5::execution;

constexpr std::int32_t kRows = 17000;

ops::Qwen4PleHash small_hash() {
    ops::Qwen4PleHash h;
    h.ngram                            = 3;
    h.heads_per_ngram                  = 8;
    h.eos                              = 248044;
    const std::uint64_t multipliers[3] = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    for (int i = 0; i < 3; ++i) { h.multipliers[i] = multipliers[i]; }
    for (int i = 0; i < 16; ++i) {
        h.head_offsets[i] = std::uint32_t(i) * 1000;
        h.head_vocab[i]   = 991 + std::uint32_t(i);
    }
    return h;
}

int stage_case(QType qtype, std::uint32_t seed) {
    const PackedWeight packed = make_patterned_weight(qtype, kRows, 128, seed);
    const std::vector<std::uint64_t> shape{std::uint64_t(kRows), 128};
    const WeightGeometry g  = weight_geometry(qtype, default_weight_layout(qtype), shape);
    const std::string label = std::string("engram stage q") + std::to_string(int(qtype));
    if (g.bytes != packed.payload_size ||
        (g.scale_bytes_per_row != 0 && g.scale_offset != packed.scale_plane_offset) ||
        (g.high_bytes_per_row != 0 && g.high_offset != packed.high_plane_offset)) {
        std::cout << "FAIL " << label << ": the packed payload is not the geometry's\n";
        return 1;
    }
    // The file: the payload after 1000 bytes, so every plane starts off a page.
    const std::filesystem::path path = std::filesystem::temp_directory_path() /
                                       ("ninferno_engram_stage_" + std::to_string(seed) + ".bin");
    constexpr std::uint64_t kLead = 1000;
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        const std::vector<char> lead(kLead, 7);
        out.write(lead.data(), std::streamsize(lead.size()));
        out.write(reinterpret_cast<const char*>(packed.payload.data()),
                  std::streamsize(packed.payload_size));
        out.write(lead.data(), std::streamsize(lead.size()));
    }
    artifact::TableRowsLayout layout;
    layout.path = path;
    layout.rows = kRows;
    layout.planes.push_back({kLead, std::uint32_t(g.code_bytes_per_row)});
    if (g.high_bytes_per_row != 0) {
        layout.planes.push_back({kLead + g.high_offset, std::uint32_t(g.high_bytes_per_row)});
    }
    if (g.scale_bytes_per_row != 0) {
        layout.planes.push_back({kLead + g.scale_offset, std::uint32_t(g.scale_bytes_per_row)});
    }

    const ops::Qwen4PleHash hash        = small_hash();
    constexpr std::uint32_t kMaxColumns = 96;
    int failures                        = 0;
    {
        ex::Qwen4EngramStage stage(layout, g, hash, kMaxColumns, 8000, 4);
        DeviceBuffer table(packed.payload_size);
        table.copy_from_host(packed.payload.data(), packed.payload_size);
        const Weight whole = packed.device_weight(table.p);
        const float scale  = 0.75F;
        std::mt19937 rng(seed + 1);
        // Calls: prefill chunks (tables 1, 2, 1), decode calls (table 0), then the first chunk
        // again (every row from the RAM cache).
        const std::vector<std::pair<int, bool>> calls{{96, true}, {40, true}, {64, true},
                                                      {1, false}, {4, false}, {96, true}};
        std::vector<std::int32_t> first;
        for (std::size_t c = 0; c < calls.size(); ++c) {
            const auto [columns, prefill] = calls[c];
            std::vector<std::int32_t> context(std::size_t(columns) * 3);
            if (c + 1 == calls.size()) {
                context = first;
            } else {
                for (auto& t : context) {
                    t = rng() % 11 == 0  ? -1
                        : rng() % 9 == 0 ? hash.eos
                                         : std::int32_t(rng() % 248320);
                }
            }
            if (c == 0) { first = context; }
            if (prefill) {
                stage.stage_prefill(context, columns);
            } else {
                stage.stage_decode(context, columns);
            }
            const int which = prefill ? stage.prefill_table() : 0;
            auto dctx       = to_device_i32(context);
            DeviceBuffer staged(std::size_t(columns) * 2048 * 2),
                fused(std::size_t(columns) * 2048 * 2);
            Tensor tstaged(staged.p, DType::BF16, {2048, columns});
            Tensor tfused(fused.p, DType::BF16, {2048, columns});
            if (prefill) {
                stage.copy(columns, nullptr, which);
                ops::qwen4_ple_gather_staged(stage.table(), stage.heads(), scale, tstaged, nullptr);
            } else {
                // As a decode graph runs it: the copy (its host node and its event's external
                // record node) and the gather captured, then replayed; the next decode staging
                // waits for that event.
                cudaStream_t stream  = nullptr;
                cudaGraph_t graph    = nullptr;
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                stage.copy(columns, stream, which);
                ops::qwen4_ple_gather_staged(stage.table(), stage.heads(), scale, tstaged, stream);
                CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
                CUDA_CHECK(cudaGraphLaunch(exec, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaGraphExecDestroy(exec));
                CUDA_CHECK(cudaGraphDestroy(graph));
                CUDA_CHECK(cudaStreamDestroy(stream));
            }
            ops::Qwen4PleTokens tk;
            tk.context = static_cast<const std::int32_t*>(dctx.p);
            ops::qwen4_ple_embed(hash, tk, columns, whole, scale, tfused, nullptr);
            cuda_synchronize();
            failures +=
                verify_exact((label + " call " + std::to_string(c) + " staged == embed").c_str(),
                             from_device<std::uint16_t>(staged, std::size_t(columns) * 2048),
                             from_device<std::uint16_t>(fused, std::size_t(columns) * 2048));
        }
        const artifact::TableRowsStats stats = stage.stats();
        if (stats.cache_hits < 96 * 16) {
            std::cout << "FAIL " << label << ": the repeated chunk read " << stats.cache_hits
                      << " rows from the cache\n";
            ++failures;
        }
    }
    std::filesystem::remove(path);
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    failures += stage_case(QType::GGML_IQ4_NL, 11u);
    failures += stage_case(QType::Q8_G32_FP16, 13u);
    std::cout << (failures ? "FAIL" : "OK") << " qwen4_engram_stage\n";
    return failures ? 1 : 0;
}
