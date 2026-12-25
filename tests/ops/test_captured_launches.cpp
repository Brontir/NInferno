// The kernels a captured gemma4_attention call launches are the ones the plan counts for it
// (ops/softmax_attention/captured_launches.h): a start keeps memory for a graph of every count
// along the context, and CUDA updates a graph in place to one of the same nodes alone. Calls of a
// decode, a verify and a copy window of 64 columns, for one sequence and three, over the widest
// keys of every range a start captures, under both route profiles. Nothing runs: the calls are
// captured, their graphs counted. (causal_softmax_attention launches by the plan the count reads.)

#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_class.h"
#include "ninferno/ops/gemma4_attention.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/captured_launches.h"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

struct Layer {
    const char* name;
    int head_dim, query_heads, kv_heads, window;
};

// Gemma 4's full and sliding layers and a decoder's of the Llama lineage.
constexpr Layer kLayers[] = {{"26B full", 512, 16, 2, 0},
                             {"12B full", 512, 16, 1, 0},
                             {"31B full", 512, 32, 4, 0},
                             {"26B sliding", 256, 16, 8, 1024},
                             {"dense full", 128, 32, 8, 0}};

constexpr int kKeys[]      = {3, 128, 129, 450, 1986, 2048, 2049, 4034, 8136, 16328, 32706};
constexpr int kSlots       = 32768;
constexpr int kMaxTokens   = 64;
constexpr int kMaxBatch    = 3;
constexpr std::size_t kMiB = std::size_t{1} << 20;

int check(const Layer& layer, bool one_byte, DeviceContext& device) {
    const std::int32_t slots = layer.window > 0 ? layer.window + kMaxTokens - 1 : kSlots;
    const std::size_t values =
        std::size_t(layer.head_dim) * slots * layer.kv_heads * kMaxBatch * (one_byte ? 1 : 2);
    const std::size_t scales = std::size_t(slots) * layer.kv_heads * kMaxBatch * 4;
    const std::size_t rows =
        std::size_t(layer.head_dim) * layer.query_heads * kMaxTokens * kMaxBatch * 2;
    DeviceArena arena(2 * (values + scales + rows) + 576 * kMiB);
    const auto dtype = one_byte ? ops::kGemma4RowDtype : DType::BF16;
    int failures     = 0;
    for (const bool exact : {false, true}) {
        const ops::ScopedInvariantRoutes routes(exact);
        for (const int batch : {1, kMaxBatch}) {
            arena.reset();
            const std::vector<std::int32_t> planes{layer.head_dim, slots, layer.kv_heads, batch};
            ops::Gemma4KvLayer cache;
            cache.k      = arena.alloc(dtype, {planes[0], planes[1], planes[2], planes[3]});
            cache.v      = arena.alloc(dtype, {planes[0], planes[1], planes[2], planes[3]});
            cache.window = layer.window;
            cache.rows   = arena.alloc(DType::I32, {batch});
            if (one_byte) {
                cache.k_scale = arena.alloc(DType::FP32, {slots, layer.kv_heads, batch});
                cache.v_scale = arena.alloc(DType::FP32, {slots, layer.kv_heads, batch});
                cache.turned  = ops::kGemma4RowsTurned && !exact;
            }
            const std::int32_t rows_of = layer.query_heads * kMaxTokens * batch;
            const Tensor queries       = arena.alloc(DType::BF16, {layer.head_dim, rows_of});
            const Tensor context       = arena.alloc(DType::BF16, {layer.head_dim, rows_of});
            const Tensor places        = arena.alloc(DType::I32, {kMaxTokens * batch});
            WorkspaceArena work(arena.alloc_bytes(256 * kMiB));
            for (const int tokens : {1, 4, 8, 16, kMaxTokens}) {
                if (batch * tokens > 128) { continue; } // no round has as many columns
                const Tensor q(queries.data, DType::BF16,
                               {layer.head_dim, layer.query_heads, tokens, batch});
                Tensor out(context.data, DType::BF16,
                           {layer.head_dim, layer.query_heads, tokens, batch});
                const Tensor positions(places.data, DType::I32, {tokens, batch});
                for (const int keys : kKeys) {
                    if (keys < tokens) { continue; }
                    DecodeGraphDefinition graph;
                    graph.capture(device.stream, [&] {
                        ops::gemma4_attention(q, positions, cache, 1.0F,
                                              {static_cast<std::uint32_t>(keys), tokens,
                                               /*unit_values=*/one_byte},
                                              work, out, device.stream);
                    });
                    const DeviceClass& card = device_class();
                    const int planned       = ops::gemma4_captured_launches(
                        {.compute_capability = card.compute_capability(),
                               .sms                = card.sms,
                               .query_heads        = layer.query_heads,
                               .kv_heads           = layer.kv_heads,
                               .head_dim           = layer.head_dim,
                               .window             = layer.window,
                               .batch              = batch,
                               .tokens             = tokens,
                               .keys               = keys,
                               .exact              = exact},
                        one_byte);
                    if (static_cast<int>(graph.kernel_nodes()) == planned) { continue; }
                    std::cerr << "FAIL: " << layer.name << (one_byte ? " one byte" : " bf16")
                              << (exact ? " exact" : "") << " B=" << batch << " T=" << tokens
                              << " keys " << keys << ": " << graph.kernel_nodes()
                              << " kernels captured, " << planned << " counted\n";
                    ++failures;
                }
            }
        }
    }
    return failures;
}

} // namespace

int main() {
    DeviceContext device;
    int failures = 0;
    for (const Layer& layer : kLayers) {
        for (const bool one_byte : {false, true}) { failures += check(layer, one_byte, device); }
    }
    std::cout << (failures ? "FAIL" : "OK") << " captured launches\n";
    return failures ? 1 : 0;
}
