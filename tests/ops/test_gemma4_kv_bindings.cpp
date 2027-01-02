// Gemma 4 KV bindings: a batched call over ring images or a paged pool computes, for every batch
// row, the same bits as the single-sequence call over that row's own contiguous slot storage.
// The single-sequence Ops are checked against the FP64 oracle in test_gemma4_attention; this test
// only proves the layouts are one computation: attention (decode and prefill routes), the K/V
// append and the fused Q/K/V preparation write and read the same rows whichever layout holds them,
// and write none past a batch row's stored count; a prompt cut anywhere gives one call's bytes; and
// a verify row padded at the end of the context reads nothing past it.

#include "core/decode_graph.h"
#include "core/device.h"
#include "ninferno/ops/gemma4_attention.h"
#include "ninferno/ops/gemma4_fused.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/gemma4/launch.h"
#include "ops/softmax_attention/gemma4/prompt.h"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

constexpr int kPage = 64;

struct Geometry {
    const char* name;
    int D, Hq, Hkv, window;
    bool sinks = false; // a learned sink logit per query head (gpt-oss)
};

// Points of the shipped profiles: the 26B-A4B full and sliding layers, the 12B and 31B full layers,
// a DFlash drafter full layer (also the Llama 3.1 / Qwen3 8B geometry), and gpt-oss-20b's full and
// sliding layers with their attention sinks.
constexpr Geometry kGeometries[] = {
    {"full 512/16/2", 512, 16, 2, 0},
    {"sliding 256/16/8/1024", 256, 16, 8, 1024},
    {"full 512/16/1", 512, 16, 1, 0},
    {"full 512/32/4", 512, 32, 4, 0},
    {"draft full 128/32/8", 128, 32, 8, 0},
    {"gpt-oss full 64/64/8 sinks", 64, 64, 8, 0, true},
    {"gpt-oss sliding 64/64/8/128 sinks", 64, 64, 8, 128, true},
};

std::uint16_t random_bf16(std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0F, 1.0F);
    const float value = dist(rng);
    std::uint32_t bits;
    std::memcpy(&bits, &value, 4);
    return static_cast<std::uint16_t>(bits >> 16);
}

std::vector<std::uint16_t> random_bits(std::size_t count, std::mt19937& rng) {
    std::vector<std::uint16_t> out(count);
    for (auto& v : out) { v = random_bf16(rng); }
    return out;
}

template <class T>
GuardedDeviceBuffer upload(const std::vector<T>& host) {
    GuardedDeviceBuffer buffer(std::max<std::size_t>(host.size() * sizeof(T), 4));
    buffer.copy_from_host(host.data(), host.size() * sizeof(T));
    return buffer;
}

template <class T>
std::vector<T> download(const GuardedDeviceBuffer& buffer, std::size_t count) {
    std::vector<T> out(count);
    buffer.copy_to_host(out.data(), count * sizeof(T));
    return out;
}

// One batch row's history: every K/V row of positions [0, context + T) of every KV head, and
// the T queries at positions [context, context + T).
struct Row {
    int context = 0;
    std::vector<std::uint16_t> k, v; // [positions][Hkv][D]
    std::vector<std::uint16_t> q;    // [T][Hq][D]
};

// The planes of a layer of `rows` rows of D values, every byte 0xff: of BF16, or of the build's
// one-byte codes with their scales, the keys turned where its engine turns them.
struct Planes {
    bool codes;
    GuardedDeviceBuffer k, v, k_scale, v_scale;

    Planes(int D, std::size_t rows, bool one_byte)
        : codes(one_byte), k(rows * D * (one_byte ? 1 : 2)), v(rows * D * (one_byte ? 1 : 2)),
          k_scale(rows * 4), v_scale(rows * 4) {
        for (GuardedDeviceBuffer* x : {&k, &v, &k_scale, &v_scale}) { x->fill(0xff); }
    }

    // In rows [a, b, c] of D values.
    [[nodiscard]] ops::Gemma4KvLayer layer(const Geometry& g, int a, int b, int c = 1) {
        const DType dtype = codes ? ops::kGemma4RowDtype : DType::BF16;
        ops::Gemma4KvLayer of{.k      = Tensor(k.data(), dtype, {g.D, a, b, c}),
                              .v      = Tensor(v.data(), dtype, {g.D, a, b, c}),
                              .window = g.window};
        if (codes) {
            of.k_scale = Tensor(k_scale.data(), DType::FP32, {a, b, c});
            of.v_scale = Tensor(v_scale.data(), DType::FP32, {a, b, c});
            of.turned  = ops::kGemma4RowsTurned;
        }
        return of;
    }

    [[nodiscard]] int verify(const char* what) const {
        return k.verify_guards(what) + v.verify_guards(what);
    }
};

// Appends positions [begin, end) of `row` to `layer` in calls of at most `chunk` tokens.
void fill(const Geometry& g, const Row& row, int begin, int end, int chunk,
          const ops::Gemma4KvLayer& layer) {
    for (int p = begin; p < end; p += chunk) {
        const int t          = std::min(chunk, end - p);
        const std::size_t at = static_cast<std::size_t>(p) * g.Hkv * g.D;
        const std::size_t n  = static_cast<std::size_t>(t) * g.Hkv * g.D;
        std::vector<std::uint16_t> k(row.k.begin() + at, row.k.begin() + at + n);
        std::vector<std::uint16_t> v(row.v.begin() + at, row.v.begin() + at + n);
        std::vector<int> positions(t);
        std::iota(positions.begin(), positions.end(), p);
        auto dk = upload(k), dv = upload(v), dp = upload(positions);
        ops::gemma4_kv_append(Tensor(dk.data(), DType::BF16, {g.D, g.Hkv, t}),
                              Tensor(dv.data(), DType::BF16, {g.D, g.Hkv, t}),
                              Tensor(dp.data(), DType::I32, {t}), layer, nullptr);
    }
}

int compare(const std::string& label, const std::vector<std::uint16_t>& got,
            const std::vector<std::uint16_t>& want) {
    if (got.size() != want.size()) {
        std::cerr << label << ": size " << got.size() << " vs " << want.size() << "\n";
        return 1;
    }
    std::size_t diff = 0;
    for (std::size_t i = 0; i < got.size(); ++i) { diff += got[i] != want[i]; }
    if (diff != 0) {
        std::cerr << label << ": " << diff << " of " << got.size() << " values differ\n";
        return 1;
    }
    return 0;
}

// The SMs the prompt kernels' cuts count with, while it lives (0: the board's).
struct PromptSlots {
    explicit PromptSlots(int slots) { ops::detail::gemma4_prompt_set_slots(slots); }

    ~PromptSlots() { ops::detail::gemma4_prompt_set_slots(0); }

    PromptSlots(const PromptSlots&)            = delete;
    PromptSlots& operator=(const PromptSlots&) = delete;
};

// The places of a call's columns at `first`, the last `sides` of its `real` ones beside the chain
// of the others at parents 0, 1, .. in turn; the padding after them repeats the last real column's.
std::vector<int> column_places(int first, int tokens, int real, int sides) {
    std::vector<int> places;
    for (int t = 0; t < tokens; ++t) {
        const int side = std::min(t, real - 1) - (real - sides);
        places.push_back(first + (side < 0 ? std::min(t, real - 1) : 1 + side % (real - sides)));
    }
    return places;
}

// Batched attention over images and over a paged pool against per-row single-sequence calls. With
// `beside` row b's last b * tokens / 4 columns stand beside its chain (gemma4_attention's places).
//
// The workspace has room for the partials of `launch_rows` rows (0: of all): a batched call with
// fewer than its own runs in as many launches as it takes. `codes`: over one-byte rows. A decode
// call over int8 ones is cut by the SMs it has a batch row, so the batched calls get as many times
// the single row's as they have rows.
int run_attention(const Geometry& g, int tokens, const std::vector<int>& contexts,
                  std::uint32_t seed, bool beside = false, int launch_rows = 0,
                  bool codes = false) {
    std::mt19937 rng(seed);
    const int batch         = static_cast<int>(contexts.size());
    const int max_positions = *std::max_element(contexts.begin(), contexts.end()) + tokens;
    const int chunk         = 256; // history appends; also the ring's call width
    const int max_tokens    = std::max(tokens, chunk);
    // A ring holds window + widest call - 1 rows; a full layer every position.
    const int capacity = g.window > 0 ? g.window + max_tokens - 1 : max_positions;
    const ops::Gemma4AttentionEnvelope envelope{static_cast<std::uint32_t>(max_positions), tokens,
                                                /*unit_values=*/true};
    const std::size_t head_rows = static_cast<std::size_t>(g.Hkv) * g.D;

    std::vector<Row> rows(batch);
    for (int b = 0; b < batch; ++b) {
        rows[b].context = contexts[b];
        rows[b].k = random_bits(static_cast<std::size_t>(contexts[b] + tokens) * head_rows, rng);
        rows[b].v = random_bits(static_cast<std::size_t>(contexts[b] + tokens) * head_rows, rng);
        rows[b].q = random_bits(static_cast<std::size_t>(tokens) * g.Hq * g.D, rng);
    }
    std::vector<float> sink_values(g.sinks ? g.Hq : 0);
    std::normal_distribution<float> sink_dist(0.0F, 2.0F);
    for (float& value : sink_values) { value = sink_dist(rng); }
    GuardedDeviceBuffer sink_buffer = upload(sink_values);
    const Tensor sink_tensor(sink_buffer.data(), DType::FP32, {g.Hq});
    const Tensor* sinks = g.sinks ? &sink_tensor : nullptr;
    // With room for every row the batched call runs its rows in one launch (the per-row reference
    // calls in one each).
    WorkspaceArena workspace(std::max<std::size_t>(
        1, ops::gemma4_attention_workspace_bytes(g.D, g.Hq, g.Hkv, envelope, g.window) *
                   static_cast<std::size_t>(launch_rows > 0 ? launch_rows : batch) +
               4096));
    const std::size_t out_count = static_cast<std::size_t>(tokens) * g.Hq * g.D;
    const char* const kind      = codes ? " of codes" : "";
    constexpr int kRowSlots     = 28; // an RTX 3060's
    const PromptSlots slots(codes ? kRowSlots : 0);

    // Reference: one sequence at a time in its own contiguous slot storage.
    std::vector<std::uint16_t> reference;
    for (int b = 0; b < batch; ++b) {
        Planes planes(g.D, static_cast<std::size_t>(capacity) * g.Hkv, codes);
        const auto layer = planes.layer(g, capacity, g.Hkv);
        fill(g, rows[b], 0, contexts[b] + tokens, chunk, layer);
        std::vector<int> positions(tokens);
        std::iota(positions.begin(), positions.end(), contexts[b]);
        auto dq = upload(rows[b].q), dp = upload(positions);
        auto dplaces = upload(column_places(contexts[b], tokens, tokens, b * tokens / 4));
        const Tensor places(dplaces.data(), DType::I32, {tokens});
        GuardedDeviceBuffer out(out_count * 2);
        Tensor o(out.data(), DType::BF16, {g.D, g.Hq, tokens});
        ops::gemma4_attention(Tensor(dq.data(), DType::BF16, {g.D, g.Hq, tokens}),
                              Tensor(dp.data(), DType::I32, {tokens}), layer, 1.0F, envelope,
                              workspace, o, nullptr, ops::Gemma4AttentionMask::Causal, sinks,
                              beside ? &places : nullptr);
        const auto got = download<std::uint16_t>(out, out_count);
        reference.insert(reference.end(), got.begin(), got.end());
    }

    if (codes) { ops::detail::gemma4_prompt_set_slots(kRowSlots * batch); }
    std::vector<std::uint16_t> q_all;
    std::vector<int> positions_all;
    std::vector<int> places_all;
    for (int b = 0; b < batch; ++b) {
        q_all.insert(q_all.end(), rows[b].q.begin(), rows[b].q.end());
        for (int t = 0; t < tokens; ++t) { positions_all.push_back(contexts[b] + t); }
        const auto places = column_places(contexts[b], tokens, tokens, b * tokens / 4);
        places_all.insert(places_all.end(), places.begin(), places.end());
    }
    auto dq = upload(q_all), dp = upload(positions_all), dplaces = upload(places_all);
    const Tensor places_tensor(dplaces.data(), DType::I32, {tokens, batch});
    const Tensor* places = beside ? &places_tensor : nullptr;
    const Tensor q(dq.data(), DType::BF16, {g.D, g.Hq, tokens, batch});
    const Tensor positions(dp.data(), DType::I32, {tokens, batch});
    int failures = 0;

    // Ring images, bound in an order that is not the batch order and with one spare image.
    {
        const int images = batch + 1;
        std::vector<int> bindings(batch);
        // A rotation, so no two rows share an image (b * 2 + 1 collides for an even count).
        for (int b = 0; b < batch; ++b) { bindings[b] = (b + 2) % images; }
        Planes planes(g.D, static_cast<std::size_t>(capacity) * g.Hkv * images, codes);
        auto layer = planes.layer(g, capacity, g.Hkv, images);
        for (int b = 0; b < batch; ++b) {
            auto one   = upload(std::vector<int>{bindings[b]});
            layer.rows = Tensor(one.data(), DType::I32, {1});
            fill(g, rows[b], 0, contexts[b], chunk, layer);
        }
        // The call's own rows through one batched append, then one batched attention.
        std::vector<std::uint16_t> k_new, v_new;
        for (int b = 0; b < batch; ++b) {
            const std::size_t at = static_cast<std::size_t>(contexts[b]) * head_rows;
            k_new.insert(k_new.end(), rows[b].k.begin() + at,
                         rows[b].k.begin() + at + tokens * head_rows);
            v_new.insert(v_new.end(), rows[b].v.begin() + at,
                         rows[b].v.begin() + at + tokens * head_rows);
        }
        auto dk = upload(k_new), dv = upload(v_new), drows = upload(bindings);
        layer.rows = Tensor(drows.data(), DType::I32, {batch});
        if (tokens <= capacity) {
            ops::gemma4_kv_append(Tensor(dk.data(), DType::BF16, {g.D, g.Hkv, tokens, batch}),
                                  Tensor(dv.data(), DType::BF16, {g.D, g.Hkv, tokens, batch}),
                                  positions, layer, nullptr);
        }
        GuardedDeviceBuffer out(out_count * batch * 2);
        Tensor o(out.data(), DType::BF16, {g.D, g.Hq, tokens, batch});
        ops::gemma4_attention(q, positions, layer, 1.0F, envelope, workspace, o, nullptr,
                              ops::Gemma4AttentionMask::Causal, sinks, places);
        failures += compare(std::string(g.name) + " images T=" + std::to_string(tokens) + kind,
                            download<std::uint16_t>(out, out_count * batch), reference);
        failures += out.verify_guards("images out") + planes.verify("images k, v");
    }

    // A paged pool: every row's logical pages scattered over the pool in a shuffled order, the
    // rows bound to table rows out of batch order.
    {
        const int pages_per_row = (max_positions + kPage - 1) / kPage;
        const int table_rows    = batch + 1;
        const int pages         = pages_per_row * table_rows + 3;
        std::vector<int> physical(pages);
        std::iota(physical.begin(), physical.end(), 0);
        std::shuffle(physical.begin(), physical.end(), rng);
        std::vector<int> tables(static_cast<std::size_t>(pages_per_row) * table_rows);
        for (std::size_t i = 0; i < tables.size(); ++i) { tables[i] = physical[i]; }
        std::vector<int> bindings(batch);
        for (int b = 0; b < batch; ++b) { bindings[b] = table_rows - 1 - b; }
        Planes planes(g.D, static_cast<std::size_t>(pages) * kPage * g.Hkv, codes);
        auto dtables       = upload(tables);
        auto layer         = planes.layer(g, kPage, pages, g.Hkv);
        layer.block_tables = Tensor(dtables.data(), DType::I32, {pages_per_row, table_rows});
        for (int b = 0; b < batch; ++b) {
            auto one   = upload(std::vector<int>{bindings[b]});
            layer.rows = Tensor(one.data(), DType::I32, {1});
            fill(g, rows[b], 0, contexts[b] + tokens, chunk, layer);
        }
        auto drows = upload(bindings);
        layer.rows = Tensor(drows.data(), DType::I32, {batch});
        GuardedDeviceBuffer out(out_count * batch * 2);
        Tensor o(out.data(), DType::BF16, {g.D, g.Hq, tokens, batch});
        ops::gemma4_attention(q, positions, layer, 1.0F, envelope, workspace, o, nullptr,
                              ops::Gemma4AttentionMask::Causal, sinks, places);
        failures += compare(std::string(g.name) + " paged T=" + std::to_string(tokens) + kind,
                            download<std::uint16_t>(out, out_count * batch), reference);
        failures += out.verify_guards("paged out") + planes.verify("paged k, v");
    }
    return failures;
}

// Calls of 17 to 40 tokens a lane (wide verify rounds) over one-byte rows of a full layer whose
// keys go over several blocks, lanes of different lengths: over images and over a page pool in any
// order, under an envelope far past the keys that are there, against each lane alone under its own.
int run_code_lanes(const Geometry& g, int tokens, const std::vector<int>& contexts, int bound,
                   std::uint32_t seed) {
    std::mt19937 rng(seed);
    const int batch = static_cast<int>(contexts.size()), chunk = 256, capacity = bound;
    const std::size_t head_rows = static_cast<std::size_t>(g.Hkv) * g.D,
                      out_count = static_cast<std::size_t>(tokens) * g.Hq * g.D;
    const DType dtype           = ops::kGemma4RowDtype;
    std::vector<Row> rows(batch);
    for (int b = 0; b < batch; ++b) {
        rows[b].context = contexts[b];
        rows[b].k       = random_bits((contexts[b] + tokens) * head_rows, rng);
        rows[b].v       = random_bits((contexts[b] + tokens) * head_rows, rng);
        // Weights spread over many keys of every block: the queries are short.
        rows[b].q = random_bits(out_count, rng);
        for (auto& x : rows[b].q) { x = f32_to_bf16(bf16_to_f32(x) * 0.08F); }
    }
    std::vector<std::uint16_t> reference, q_all;
    std::vector<int> positions_all;
    for (int b = 0; b < batch; ++b) {
        const int mine = contexts[b] + tokens;
        GuardedDeviceBuffer k(mine * head_rows), v(mine * head_rows),
            ks(static_cast<std::size_t>(mine) * g.Hkv * 4),
            vs(static_cast<std::size_t>(mine) * g.Hkv * 4);
        const ops::Gemma4KvLayer layer{.k       = Tensor(k.data(), dtype, {g.D, mine, g.Hkv}),
                                       .v       = Tensor(v.data(), dtype, {g.D, mine, g.Hkv}),
                                       .window  = 0,
                                       .k_scale = Tensor(ks.data(), DType::FP32, {mine, g.Hkv}),
                                       .v_scale = Tensor(vs.data(), DType::FP32, {mine, g.Hkv})};
        fill(g, rows[b], 0, mine, chunk, layer);
        std::vector<int> positions(tokens);
        std::iota(positions.begin(), positions.end(), contexts[b]);
        const ops::Gemma4AttentionEnvelope own{static_cast<std::uint32_t>(mine), tokens, true};
        WorkspaceArena workspace(std::max<std::size_t>(
            1, ops::gemma4_attention_workspace_bytes(g.D, g.Hq, g.Hkv, own, 0)));
        auto dq = upload(rows[b].q), dp = upload(positions);
        GuardedDeviceBuffer out(out_count * 2);
        Tensor o(out.data(), DType::BF16, {g.D, g.Hq, tokens});
        ops::gemma4_attention(Tensor(dq.data(), DType::BF16, {g.D, g.Hq, tokens}),
                              Tensor(dp.data(), DType::I32, {tokens}), layer, 1.0F, own, workspace,
                              o, nullptr);
        const auto got = download<std::uint16_t>(out, out_count);
        reference.insert(reference.end(), got.begin(), got.end());
        q_all.insert(q_all.end(), rows[b].q.begin(), rows[b].q.end());
        positions_all.insert(positions_all.end(), positions.begin(), positions.end());
    }
    const ops::Gemma4AttentionEnvelope envelope{static_cast<std::uint32_t>(bound), tokens, true};
    WorkspaceArena workspace(ops::gemma4_attention_workspace_bytes(g.D, g.Hq, g.Hkv, envelope, 0));
    auto dq = upload(q_all), dp = upload(positions_all);
    const Tensor q(dq.data(), DType::BF16, {g.D, g.Hq, tokens, batch}),
        positions(dp.data(), DType::I32, {tokens, batch});
    const std::string label = std::string("coded lanes ") + g.name +
                              " T=" + std::to_string(tokens) + " bound " + std::to_string(bound);
    int failures      = 0;
    const auto attend = [&](const ops::Gemma4KvLayer& layer, const char* what) {
        GuardedDeviceBuffer out(out_count * batch * 2);
        Tensor o(out.data(), DType::BF16, {g.D, g.Hq, tokens, batch});
        ops::gemma4_attention(q, positions, layer, 1.0F, envelope, workspace, o, nullptr);
        failures +=
            compare(label + what, download<std::uint16_t>(out, out_count * batch), reference) +
            out.verify_guards("lanes out");
    };
    {
        const int images      = batch + 1;
        const std::size_t all = static_cast<std::size_t>(capacity) * g.Hkv * images;
        std::vector<int> bindings(batch);
        for (int b = 0; b < batch; ++b) { bindings[b] = (b + 2) % images; }
        GuardedDeviceBuffer k(all * g.D), v(all * g.D), ks(all * 4), vs(all * 4);
        for (GuardedDeviceBuffer* x : {&k, &v, &ks, &vs}) { x->fill(0xff); }
        ops::Gemma4KvLayer layer{
            .k       = Tensor(k.data(), dtype, {g.D, capacity, g.Hkv, images}),
            .v       = Tensor(v.data(), dtype, {g.D, capacity, g.Hkv, images}),
            .window  = 0,
            .k_scale = Tensor(ks.data(), DType::FP32, {capacity, g.Hkv, images}),
            .v_scale = Tensor(vs.data(), DType::FP32, {capacity, g.Hkv, images})};
        for (int b = 0; b < batch; ++b) {
            auto one   = upload(std::vector<int>{bindings[b]});
            layer.rows = Tensor(one.data(), DType::I32, {1});
            fill(g, rows[b], 0, contexts[b] + tokens, chunk, layer);
        }
        auto drows = upload(bindings);
        layer.rows = Tensor(drows.data(), DType::I32, {batch});
        attend(layer, " images");
    }
    {
        const int pages_per_row = (bound + kPage - 1) / kPage, table_rows = batch + 1,
                  pages = pages_per_row * table_rows + 3;
        std::vector<int> physical(pages);
        std::iota(physical.begin(), physical.end(), 0);
        std::shuffle(physical.begin(), physical.end(), rng);
        std::vector<int> tables(physical.begin(),
                                physical.begin() +
                                    static_cast<std::ptrdiff_t>(pages_per_row) * table_rows),
            bindings(batch);
        for (int b = 0; b < batch; ++b) { bindings[b] = table_rows - 1 - b; }
        const std::size_t all = static_cast<std::size_t>(pages) * kPage * g.Hkv;
        GuardedDeviceBuffer k(all * g.D), v(all * g.D), ks(all * 4), vs(all * 4);
        for (GuardedDeviceBuffer* x : {&k, &v, &ks, &vs}) { x->fill(0xff); }
        auto dtables = upload(tables);
        ops::Gemma4KvLayer layer{
            .k            = Tensor(k.data(), dtype, {g.D, kPage, pages, g.Hkv}),
            .v            = Tensor(v.data(), dtype, {g.D, kPage, pages, g.Hkv}),
            .window       = 0,
            .block_tables = Tensor(dtables.data(), DType::I32, {pages_per_row, table_rows}),
            .k_scale      = Tensor(ks.data(), DType::FP32, {kPage, pages, g.Hkv}),
            .v_scale      = Tensor(vs.data(), DType::FP32, {kPage, pages, g.Hkv})};
        for (int b = 0; b < batch; ++b) {
            auto one   = upload(std::vector<int>{bindings[b]});
            layer.rows = Tensor(one.data(), DType::I32, {1});
            fill(g, rows[b], 0, contexts[b] + tokens, chunk, layer);
        }
        auto drows = upload(bindings);
        layer.rows = Tensor(drows.data(), DType::I32, {batch});
        attend(layer, " paged");
    }
    if (failures == 0) { std::cout << label << ": same bytes\n"; }
    return failures;
}

// The fused preparation writes each column's K/V where gemma4_kv_append would: into its batch
// row's page through the table.
int run_prepare(std::uint32_t seed) {
    std::mt19937 rng(seed);
    const int D = 512, Hq = 16, Hkv = 2, batch = 3, tokens = 2;
    const int pages_per_row = 4, table_rows = 3, pages = 14;
    std::vector<int> physical(pages);
    std::iota(physical.begin(), physical.end(), 0);
    std::shuffle(physical.begin(), physical.end(), rng);
    std::vector<int> tables(physical.begin(), physical.begin() + pages_per_row * table_rows);
    const std::vector<int> bindings  = {2, 0, 1};
    const std::vector<int> positions = {70, 71, 3, 4, 200, 201}; // [T, B]
    const int columns                = tokens * batch;
    auto q_src                       = random_bits(static_cast<std::size_t>(Hq) * D * columns, rng);
    auto k_src = random_bits(static_cast<std::size_t>(Hkv) * D * columns, rng);
    auto v_src = random_bits(static_cast<std::size_t>(Hkv) * D * columns, rng);
    auto q_w = random_bits(D, rng), k_w = random_bits(D, rng);
    auto dq = upload(q_src), dk = upload(k_src), dv = upload(v_src), dqw = upload(q_w),
         dkw = upload(k_w), dp = upload(positions), dt = upload(tables), dr = upload(bindings);
    const Tensor tq(dq.data(), DType::BF16, {Hq * D, columns});
    const Tensor tk(dk.data(), DType::BF16, {Hkv * D, columns});
    const Tensor tv(dv.data(), DType::BF16, {Hkv * D, columns});
    const Tensor tqw(dqw.data(), DType::BF16, {D});
    const Tensor tkw(dkw.data(), DType::BF16, {D});
    const Tensor tp(dp.data(), DType::I32, {columns});

    // Reference: the unfused outputs [D, heads, columns].
    GuardedDeviceBuffer q_ref(static_cast<std::size_t>(Hq) * D * columns * 2);
    GuardedDeviceBuffer k_ref(static_cast<std::size_t>(Hkv) * D * columns * 2);
    GuardedDeviceBuffer v_ref(static_cast<std::size_t>(Hkv) * D * columns * 2);
    Tensor q_out(q_ref.data(), DType::BF16, {D, Hq, columns});
    Tensor k_out(k_ref.data(), DType::BF16, {D, Hkv, columns});
    Tensor v_out(v_ref.data(), DType::BF16, {D, Hkv, columns});
    ops::gemma4_qkv_prepare(tq, tk, tv, D, tqw, tkw, 1e-6F, tp, 1e6F, D / 8, q_out, k_out, v_out,
                            nullptr);

    GuardedDeviceBuffer pool_k(static_cast<std::size_t>(pages) * kPage * Hkv * D * 2);
    GuardedDeviceBuffer pool_v(static_cast<std::size_t>(pages) * kPage * Hkv * D * 2);
    pool_k.fill(0);
    pool_v.fill(0);
    GuardedDeviceBuffer q_fused(static_cast<std::size_t>(Hq) * D * columns * 2);
    Tensor q_fused_out(q_fused.data(), DType::BF16, {D, Hq, columns});
    const ops::Gemma4KvLayer layer{
        .k            = Tensor(pool_k.data(), DType::BF16, {D, kPage, pages, Hkv}),
        .v            = Tensor(pool_v.data(), DType::BF16, {D, kPage, pages, Hkv}),
        .window       = 0,
        .block_tables = Tensor(dt.data(), DType::I32, {pages_per_row, table_rows}),
        .rows         = Tensor(dr.data(), DType::I32, {batch}),
    };
    ops::gemma4_qkv_prepare(tq, tk, tv, D, tqw, tkw, 1e-6F, tp, 1e6F, D / 8, q_fused_out, layer,
                            nullptr);

    int failures  = compare("prepare q", download<std::uint16_t>(q_fused, q_ref.bytes() / 2),
                            download<std::uint16_t>(q_ref, q_ref.bytes() / 2));
    const auto kr = download<std::uint16_t>(k_ref, k_ref.bytes() / 2);
    const auto vr = download<std::uint16_t>(v_ref, v_ref.bytes() / 2);
    const auto pk = download<std::uint16_t>(pool_k, pool_k.bytes() / 2);
    const auto pv = download<std::uint16_t>(pool_v, pool_v.bytes() / 2);
    std::vector<std::uint16_t> got_k, got_v, want_k, want_v;
    const std::size_t head_plane = static_cast<std::size_t>(pages) * kPage * D;
    for (int c = 0; c < columns; ++c) {
        const int b = c / tokens;
        const int p = positions[c];
        const int slot =
            tables[static_cast<std::size_t>(bindings[b]) * pages_per_row + p / kPage] * kPage +
            p % kPage;
        for (int h = 0; h < Hkv; ++h) {
            const std::size_t at   = h * head_plane + static_cast<std::size_t>(slot) * D;
            const std::size_t from = (static_cast<std::size_t>(c) * Hkv + h) * D;
            got_k.insert(got_k.end(), pk.begin() + at, pk.begin() + at + D);
            got_v.insert(got_v.end(), pv.begin() + at, pv.begin() + at + D);
            want_k.insert(want_k.end(), kr.begin() + from, kr.begin() + from + D);
            want_v.insert(want_v.end(), vr.begin() + from, vr.begin() + from + D);
        }
    }
    failures += compare("prepare paged k", got_k, want_k);
    failures += compare("prepare paged v", got_v, want_v);
    // Nothing else in the pool was written.
    std::size_t written = 0;
    for (const auto x : pk) { written += x != 0; }
    std::size_t expected = 0;
    for (const auto x : want_k) { expected += x != 0; }
    if (written != expected) {
        std::cerr << "prepare paged: " << written << " nonzero pool values, expected " << expected
                  << "\n";
        ++failures;
    }
    return failures;
}

// A verify call pads a row with fewer drafts than the launch's width by repeating its last
// position. With Gemma4KvLayer::stored, only a row's first stored[b] tokens write: the fused
// preparation and the append leave the padding's bytes out of the cache, both where the padding
// repeats the last real position (row 0: it would race that token for its slot) and where it
// does not (row 1: its own slots stay zero).
int run_stored(std::uint32_t seed) {
    std::mt19937 rng(seed);
    const int D = 512, Hq = 16, Hkv = 2, batch = 2, tokens = 4;
    const int pages_per_row = 4, table_rows = 2, pages = 9;
    std::vector<int> physical(pages);
    std::iota(physical.begin(), physical.end(), 0);
    std::shuffle(physical.begin(), physical.end(), rng);
    std::vector<int> tables(physical.begin(), physical.begin() + pages_per_row * table_rows);
    const std::vector<int> bindings  = {1, 0};
    const std::vector<int> positions = {70, 71, 71, 71, 3, 4, 5, 6}; // row-major [B][T]
    const std::vector<int> stored    = {2, 1};
    const int columns                = tokens * batch;
    auto q_src                       = random_bits(static_cast<std::size_t>(Hq) * D * columns, rng);
    auto k_src = random_bits(static_cast<std::size_t>(Hkv) * D * columns, rng);
    auto v_src = random_bits(static_cast<std::size_t>(Hkv) * D * columns, rng);
    auto q_w = random_bits(D, rng), k_w = random_bits(D, rng);
    auto dq = upload(q_src), dk = upload(k_src), dv = upload(v_src), dqw = upload(q_w),
         dkw = upload(k_w), dp = upload(positions), dt = upload(tables), dr = upload(bindings),
         ds = upload(stored);
    const Tensor tq(dq.data(), DType::BF16, {Hq * D, columns});
    const Tensor tk(dk.data(), DType::BF16, {Hkv * D, columns});
    const Tensor tv(dv.data(), DType::BF16, {Hkv * D, columns});
    const Tensor tqw(dqw.data(), DType::BF16, {D});
    const Tensor tkw(dkw.data(), DType::BF16, {D});
    const Tensor tp(dp.data(), DType::I32, {columns});

    GuardedDeviceBuffer q_ref(static_cast<std::size_t>(Hq) * D * columns * 2);
    GuardedDeviceBuffer k_ref(static_cast<std::size_t>(Hkv) * D * columns * 2);
    GuardedDeviceBuffer v_ref(static_cast<std::size_t>(Hkv) * D * columns * 2);
    Tensor q_out(q_ref.data(), DType::BF16, {D, Hq, columns});
    Tensor k_out(k_ref.data(), DType::BF16, {D, Hkv, columns});
    Tensor v_out(v_ref.data(), DType::BF16, {D, Hkv, columns});
    ops::gemma4_qkv_prepare(tq, tk, tv, D, tqw, tkw, 1e-6F, tp, 1e6F, D / 8, q_out, k_out, v_out,
                            nullptr);
    const auto kr = download<std::uint16_t>(k_ref, k_ref.bytes() / 2);
    const auto vr = download<std::uint16_t>(v_ref, v_ref.bytes() / 2);

    int failures = 0;
    for (const bool fused : {true, false}) {
        const std::string label = fused ? "stored prepare" : "stored append";
        GuardedDeviceBuffer pool_k(static_cast<std::size_t>(pages) * kPage * Hkv * D * 2);
        GuardedDeviceBuffer pool_v(static_cast<std::size_t>(pages) * kPage * Hkv * D * 2);
        pool_k.fill(0);
        pool_v.fill(0);
        const ops::Gemma4KvLayer layer{
            .k            = Tensor(pool_k.data(), DType::BF16, {D, kPage, pages, Hkv}),
            .v            = Tensor(pool_v.data(), DType::BF16, {D, kPage, pages, Hkv}),
            .window       = 0,
            .block_tables = Tensor(dt.data(), DType::I32, {pages_per_row, table_rows}),
            .rows         = Tensor(dr.data(), DType::I32, {batch}),
            .stored       = Tensor(ds.data(), DType::I32, {batch}),
        };
        if (fused) {
            GuardedDeviceBuffer q_fused(static_cast<std::size_t>(Hq) * D * columns * 2);
            Tensor q_fused_out(q_fused.data(), DType::BF16, {D, Hq, columns});
            ops::gemma4_qkv_prepare(tq, tk, tv, D, tqw, tkw, 1e-6F, tp, 1e6F, D / 8, q_fused_out,
                                    layer, nullptr);
            // Every column's queries are prepared; only the cache writes follow `stored`.
            failures +=
                compare(label + " q", download<std::uint16_t>(q_fused, q_ref.bytes() / 2),
                        download<std::uint16_t>(q_ref, q_ref.bytes() / 2));
        } else {
            ops::gemma4_kv_append(Tensor(k_ref.data(), DType::BF16, {D, Hkv, tokens, batch}),
                                  Tensor(v_ref.data(), DType::BF16, {D, Hkv, tokens, batch}),
                                  Tensor(dp.data(), DType::I32, {tokens, batch}), layer, nullptr);
        }
        const auto pk = download<std::uint16_t>(pool_k, pool_k.bytes() / 2);
        const auto pv = download<std::uint16_t>(pool_v, pool_v.bytes() / 2);
        std::vector<std::uint16_t> got_k, got_v, want_k, want_v;
        const std::size_t head_plane = static_cast<std::size_t>(pages) * kPage * D;
        for (int b = 0; b < batch; ++b) {
            for (int j = 0; j < stored[b]; ++j) {
                const int c = b * tokens + j;
                const int p = positions[c];
                const int slot =
                    tables[static_cast<std::size_t>(bindings[b]) * pages_per_row + p / kPage] *
                        kPage +
                    p % kPage;
                for (int h = 0; h < Hkv; ++h) {
                    const std::size_t at   = h * head_plane + static_cast<std::size_t>(slot) * D;
                    const std::size_t from = (static_cast<std::size_t>(c) * Hkv + h) * D;
                    got_k.insert(got_k.end(), pk.begin() + at, pk.begin() + at + D);
                    got_v.insert(got_v.end(), pv.begin() + at, pv.begin() + at + D);
                    want_k.insert(want_k.end(), kr.begin() + from, kr.begin() + from + D);
                    want_v.insert(want_v.end(), vr.begin() + from, vr.begin() + from + D);
                }
            }
        }
        failures += compare(label + " k", got_k, want_k);
        failures += compare(label + " v", got_v, want_v);
        std::size_t written = 0, expected = 0;
        for (const auto x : pk) { written += x != 0; }
        for (const auto x : want_k) { expected += x != 0; }
        if (written != expected) {
            std::cerr << label << ": " << written << " nonzero pool values, expected " << expected
                      << "\n";
            ++failures;
        }
        failures += pool_k.verify_guards(label + " pool k") + pool_v.verify_guards(label + " pool v");
    }
    return failures;
}

// gemma4_kv_move over layers of every storage at once (ring images and a page pool, BF16 and
// one-byte rows with their scales, more layers than one launch takes): the planes afterwards are
// the planes before with exactly the rows of from[b] copied to to[b], and nothing for the batch row
// whose from is -1. Run twice from one graph, the second time with other rows.
int run_move(std::uint32_t seed) {
    struct Layer {
        int D, Hkv;
        bool paged, bytes;
        std::vector<std::uint8_t> planes[2];
        std::vector<float> scales[2];
        std::vector<GuardedDeviceBuffer> buffers; // k, v, then their scales
    };

    std::mt19937 rng(seed);
    constexpr int kBatch = 3, kImages = 4, kRing = 70, kPages = 13, kPagesPerRow = 3;
    std::vector<int> physical(kPages);
    std::iota(physical.begin(), physical.end(), 0);
    std::shuffle(physical.begin(), physical.end(), rng);
    const std::vector<int> tables(physical.begin(), physical.begin() + kPagesPerRow * kImages);
    const std::vector<int> bindings = {2, 0, 3};
    auto dtables = upload(tables), drows = upload(bindings);
    std::vector<Layer> layers;
    for (int i = 0; i < 70; ++i) {
        constexpr int kWidths[] = {256, 512, 128, 64};
        layers.push_back({kWidths[i % 4], 1 + i % 3 * 3, i % 5 == 1, i % 2 == 1, {}, {}, {}});
    }
    // Cross the 128-packet boundary with an odd number of heads.
    // The ninth head's codes and scales appear on the second loop turn.
    layers.push_back({256, 9, true, true, {}, {}, {}});
    layers.push_back({512, 3, false, false, {}, {}, {}});
    std::vector<ops::Gemma4KvLayer> bound;
    for (Layer& layer : layers) {
        const int rows           = layer.paged ? kPage * kPages : kRing * kImages;
        const std::size_t scales = static_cast<std::size_t>(rows) * layer.Hkv;
        const std::size_t bytes  = scales * layer.D * (layer.bytes ? 1 : 2);
        for (int plane = 0; plane < 2; ++plane) {
            layer.planes[plane].resize(bytes);
            for (auto& x : layer.planes[plane]) { x = static_cast<std::uint8_t>(rng()); }
            layer.scales[plane].resize(layer.bytes ? scales : 0);
            for (float& x : layer.scales[plane]) { x = static_cast<float>(rng() % 100000); }
            layer.buffers.push_back(upload(layer.planes[plane]));
        }
        for (int plane = 0; layer.bytes && plane < 2; ++plane) {
            layer.buffers.push_back(upload(layer.scales[plane]));
        }
        const DType dtype = layer.bytes ? ops::kGemma4RowDtype : DType::BF16;
        const auto plane  = [&](int i) {
            return layer.paged
                        ? Tensor(layer.buffers[i].data(), dtype, {layer.D, kPage, kPages, layer.Hkv})
                        : Tensor(layer.buffers[i].data(), dtype,
                                 {layer.D, kRing, layer.Hkv, kImages});
        };
        const auto scale = [&](int i) {
            if (!layer.bytes) { return Tensor{}; }
            return layer.paged
                       ? Tensor(layer.buffers[i].data(), DType::FP32, {kPage, kPages, layer.Hkv})
                       : Tensor(layer.buffers[i].data(), DType::FP32, {kRing, layer.Hkv, kImages});
        };
        bound.push_back({.k            = plane(0),
                         .v            = plane(1),
                         .window       = layer.paged ? 0 : 60,
                         .block_tables = layer.paged ? Tensor(dtables.data(), DType::I32,
                                                              {kPagesPerRow, kImages})
                                                     : Tensor{},
                         .rows         = Tensor(drows.data(), DType::I32, {kBatch}),
                         .k_scale      = scale(2),
                         .v_scale      = scale(3),
                         .turned       = ops::kGemma4RowInt8});
    }
    GuardedDeviceBuffer dfrom(kBatch * 4), dto(kBatch * 4);
    DeviceContext context;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(context.stream, [&] {
        ops::gemma4_kv_move(bound, Tensor(dfrom.data(), DType::I32, {kBatch}),
                            Tensor(dto.data(), DType::I32, {kBatch}), context.stream);
    });
    graph.instantiate(definition);
    int failures = 0;
    for (int pass = 0; pass < 3; ++pass) {
        // Across a page's edge and a ring's wrap, a row that moves nothing, a neighbour.
        const std::vector<int> from = pass == 2   ? std::vector<int>(kBatch, -1)
                                      : pass == 0 ? std::vector<int>{139, -1, 66}
                                                  : std::vector<int>{-1, 72, 130};
        const std::vector<int> to   = pass == 2   ? std::vector<int>(kBatch, -1)
                                      : pass == 0 ? std::vector<int>{127, -1, 63}
                                                  : std::vector<int>{-1, 69, 129};
        dfrom.copy_from_host(from.data(), dfrom.bytes());
        dto.copy_from_host(to.data(), dto.bytes());
        graph.launch(context.stream);
        context.synchronize();
        for (std::size_t i = 0; i < layers.size(); ++i) {
            Layer& layer = layers[i];
            for (int b = 0; b < kBatch; ++b) {
                if (from[b] < 0) { continue; }
                const auto row_of = [&](int position, int head) { // of a plane
                    if (layer.paged) {
                        const int page = tables[bindings[b] * kPagesPerRow + position / kPage];
                        return static_cast<std::size_t>(head) * kPages * kPage + page * kPage +
                               position % kPage;
                    }
                    return (static_cast<std::size_t>(bindings[b]) * layer.Hkv + head) * kRing +
                           position % kRing;
                };
                const std::size_t row_bytes =
                    static_cast<std::size_t>(layer.D) * (layer.bytes ? 1 : 2);
                for (int head = 0; head < layer.Hkv; ++head) {
                    const std::size_t source = row_of(from[b], head), target = row_of(to[b], head);
                    for (int plane = 0; plane < 2; ++plane) {
                        std::copy_n(layer.planes[plane].begin() + source * row_bytes, row_bytes,
                                    layer.planes[plane].begin() + target * row_bytes);
                        if (layer.bytes) {
                            layer.scales[plane][target] = layer.scales[plane][source];
                        }
                    }
                }
            }
            const std::string label =
                "move pass " + std::to_string(pass) + " layer " + std::to_string(i);
            for (int plane = 0; plane < 2; ++plane) {
                if (download<std::uint8_t>(layer.buffers[plane], layer.planes[plane].size()) !=
                    layer.planes[plane]) {
                    std::cerr << label << ": plane " << plane << " differs\n";
                    ++failures;
                }
                if (layer.bytes &&
                    download<float>(layer.buffers[2 + plane], layer.scales[plane].size()) !=
                        layer.scales[plane]) {
                    std::cerr << label << ": scales " << plane << " differ\n";
                    ++failures;
                }
            }
            for (GuardedDeviceBuffer& buffer : layer.buffers) {
                failures += buffer.verify_guards(label);
            }
        }
    }
    try {
        ops::gemma4_kv_move(bound, Tensor(dfrom.data(), DType::I32, {kBatch - 1}),
                            Tensor(dto.data(), DType::I32, {kBatch - 1}), nullptr);
        std::cerr << "move: accepted fewer positions than batch rows\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    return failures;
}

// A call wider than a lane's sliding ring has room for (Gemma 4's prefill): its rows apart from the
// ring (gemma4_attention's call_rows) until gemma4_kv_copy takes the last ones there, against calls
// the ring holds. The outputs must be the same bytes, and so must the lane's planes afterwards; the
// images of the other lanes and the bytes around the planes stay as they were. `block`: an image's
// soft tokens, one call that sees all of itself, against the same call over a ring with room for it
// (the outputs alone: the two rings differ in size). The calls of heads of 256 over FP8 rows go
// both ways, as on a board of one SM, in items of 64 rows, and as on one of 4,096, in items of 16.
// The same over a ring of pages (Gemma4KvLayer::ring_rows), scattered in a pool; and then decode
// calls over what each storage was left, their rows written past its turn. Those are always cut by
// the board's own SMs: over int8 rows the number of a decode call's splits is in its bits.
int run_call_rows(const Geometry& g, int context, int tokens, bool codes, bool block,
                  std::uint32_t seed) {
    constexpr int kImages = 3, kImage = 1, kStep = 256;
    std::mt19937 rng(seed);
    const std::size_t column_kv = static_cast<std::size_t>(g.Hkv) * g.D;
    const std::size_t column_q  = static_cast<std::size_t>(g.Hq) * g.D;
    const std::vector<int> steps_after{1, 6, 16};
    const int after = 23; // the tokens of those calls
    Row row{context, random_bits((context + tokens + after) * column_kv, rng),
            random_bits((context + tokens + after) * column_kv, rng),
            random_bits((tokens + after) * column_q, rng)};

    struct Rows { // k, v, then their scales
        std::vector<GuardedDeviceBuffer> buffers;
        ops::Gemma4KvLayer layer;
    };

    const auto storage = [&](int capacity, int images) {
        Rows out;
        const DType dtype     = codes ? ops::kGemma4RowDtype : DType::BF16;
        const std::size_t all = static_cast<std::size_t>(capacity) * g.Hkv * images;
        for (int i = 0; i < 4; ++i) {
            // A plane never written holds NaNs, and so do its scales.
            out.buffers.push_back(
                upload(std::vector<std::uint8_t>(i < 2   ? all * g.D * (codes ? 1 : 2)
                                                 : codes ? all * 4
                                                         : 4,
                                                 0xff)));
        }
        const auto plane = [&](int i) {
            return Tensor(out.buffers[i].data(), dtype, {g.D, capacity, g.Hkv, images});
        };
        const auto scale = [&](int i) {
            return codes ? Tensor(out.buffers[i].data(), DType::FP32, {capacity, g.Hkv, images})
                         : Tensor{};
        };
        out.layer = {.k       = plane(0),
                     .v       = plane(1),
                     .window  = g.window,
                     .k_scale = scale(2),
                     .v_scale = scale(3),
                     .turned  = ops::kGemma4RowInt8 && scale(2).data != nullptr};
        return out;
    };
    auto dimage = upload(std::vector<int>{kImage});
    std::vector<int> positions(tokens + after);
    std::iota(positions.begin(), positions.end(), context);
    auto dq = upload(row.q), dp = upload(positions);
    const Tensor q(dq.data(), DType::BF16, {g.D, g.Hq, tokens + after});
    const Tensor p(dp.data(), DType::I32, {tokens + after});
    WorkspaceArena workspace(std::size_t(64) << 20);
    // The ring of pages: 65 rows beside the window, in any order among the pool's.
    const int pages = (g.window + 64 + 63) / 64, pool = pages * kImages + 2;
    std::vector<int> shuffled(pool);
    std::iota(shuffled.begin(), shuffled.end(), 0);
    std::shuffle(shuffled.begin(), shuffled.end(), rng);
    const int blocks = (context + tokens + after + 63) / 64;
    std::vector<int> tables(static_cast<std::size_t>(blocks) * kImages);
    for (int i = 0; i < kImages; ++i) {
        for (int b = 0; b < blocks; ++b) {
            tables[i * blocks + b] = shuffled[i * pages + b % pages];
        }
    }
    auto dtables = upload(tables);
    enum class Kind { Ring, Apart, Pages };
    const auto run = [&](Kind kind, std::vector<std::vector<std::uint8_t>>& planes,
                         std::vector<std::uint16_t>& output) {
        const bool apart  = kind != Kind::Ring;
        const int step    = block && !apart ? tokens : kStep; // the widest call the ring holds
        Rows ring         = storage(g.window + step - 1, kImages);
        if (kind == Kind::Pages) {
            ring                  = storage(64 * pool, 1);
            const auto head_major = [&](const Tensor& plane) {
                return Tensor(plane.data, plane.dtype, {g.D, 64, pool, g.Hkv});
            };
            ring.layer.k = head_major(ring.layer.k);
            ring.layer.v = head_major(ring.layer.v);
            for (Tensor* scale : {&ring.layer.k_scale, &ring.layer.v_scale}) {
                if (scale->data != nullptr) { *scale = scale->view({64, pool, g.Hkv}); }
            }
            ring.layer.block_tables = Tensor(dtables.data(), DType::I32, {blocks, kImages});
            ring.layer.ring_rows    = 64 * pages;
        }
        ring.layer.rows   = Tensor(dimage.data(), DType::I32, {1});
        bool causal       = false; // the calls after a block are
        const auto attend = [&](int first, int count, const ops::Gemma4KvLayer* call_rows,
                                Tensor out) {
            ops::gemma4_attention(
                q.slice(2, first, count), p.slice(0, first, count), ring.layer, 1.0F,
                {static_cast<std::uint32_t>(context + first + count), count, true}, workspace, out,
                nullptr,
                block && !causal ? ops::Gemma4AttentionMask::Block
                                 : ops::Gemma4AttentionMask::Causal,
                nullptr, nullptr, call_rows);
        };
        GuardedDeviceBuffer out((tokens + after) * column_q * 2);
        Tensor o(out.data(), DType::BF16, {g.D, g.Hq, tokens + after});
        fill(g, row, 0, context, kStep, ring.layer);
        if (apart) {
            Rows own = storage(tokens + context % 3, 1);
            fill(g, row, context, context + tokens, tokens, own.layer);
            attend(0, tokens, &own.layer, o.slice(2, 0, tokens));
            ops::gemma4_kv_copy(own.layer, ring.layer, p.slice(0, 0, tokens), nullptr);
            cuda_synchronize();
        } else {
            const int steps = (tokens + step - 1) / step;
            for (int i = 0, at = 0; i < steps; ++i) {
                const int n = tokens / steps + (i < tokens % steps ? 1 : 0);
                fill(g, row, context + at, context + at + n, n, ring.layer);
                attend(at, n, nullptr, o.slice(2, at, n));
                at += n;
            }
        }
        int failures = 0;
        for (const GuardedDeviceBuffer& buffer : ring.buffers) {
            planes.push_back(download<std::uint8_t>(buffer, buffer.bytes()));
        }
        ops::detail::gemma4_prompt_set_slots(0);
        int at = tokens;
        for (const int n : steps_after) {
            fill(g, row, context + at, context + at + n, n, ring.layer);
            const auto mask = std::exchange(causal, true);
            attend(at, n, nullptr, o.slice(2, at, n));
            causal = mask;
            at += n;
        }
        output = download<std::uint16_t>(out, (tokens + after) * column_q);
        failures += out.verify_guards("call rows out");
        for (const GuardedDeviceBuffer& buffer : ring.buffers) {
            failures += buffer.verify_guards("call rows planes");
        }
        return failures;
    };
    const std::string label = std::string("call rows ") + g.name + (codes ? " codes" : " BF16") +
                              (block ? " block" : "") + " T=" + std::to_string(tokens) + " after " +
                              std::to_string(context);
    const bool both = codes && g.D == 256 && !ops::invariant_routes_active();
    std::vector<std::vector<std::uint8_t>> first_planes;
    std::vector<std::uint16_t> first;
    int failures = 0;
    for (const int slots : both ? std::vector<int>{1, 4096} : std::vector<int>{0}) {
        for (const Kind kind : {Kind::Ring, Kind::Apart, Kind::Pages}) {
            ops::detail::gemma4_prompt_set_slots(slots);
            std::vector<std::vector<std::uint8_t>> planes;
            std::vector<std::uint16_t> output;
            failures += run(kind, planes, output);
            if (first.empty()) {
                first        = std::move(output);
                first_planes = std::move(planes);
                continue;
            }
            const std::string which = label +
                                      (kind == Kind::Apart   ? ", its rows apart"
                                       : kind == Kind::Pages ? ", over pages"
                                                             : "") +
                                      (both ? ", on " + std::to_string(slots) + " SMs" : "");
            failures += compare(which, output, first);
            // (the pages' order is their own: the calls after read what they hold)
            if (!block && kind != Kind::Pages && planes != first_planes) {
                std::cerr << which << ": the lane's planes differ\n";
                ++failures;
            }
        }
        ops::detail::gemma4_prompt_set_slots(0);
    }
    return failures;
}

// A prompt of 1,024 tokens after `context` others, cut anywhere into calls of more than the 16
// tokens of a decode call: its outputs are one call's, bit for bit. A call's later rows are not
// there yet. Then a verify of 20 of its tokens in a call of 32, whose other columns repeat the last
// one: the 20 keep their bits, and the others are numbers.
//
// In the prefill profile the calls of heads of 256 and 512 over one-byte rows may be of any width,
// 1 included, and however the board's SMs share them (`any_width`: how many a call counts on, 0 for
// the board's, and calls): a full layer's 4,096 tokens go over several blocks of keys.
int run_cuts(const Geometry& g, int context, bool codes, std::uint32_t seed, int total = 1024,
             const std::vector<std::pair<int, std::vector<int>>>& any_width = {}) {
    std::mt19937 rng(seed);
    const std::size_t column_kv = static_cast<std::size_t>(g.Hkv) * g.D;
    const std::size_t column_q  = static_cast<std::size_t>(g.Hq) * g.D;
    const Row row{context, random_bits((context + total) * column_kv, rng),
                  random_bits((context + total) * column_kv, rng),
                  random_bits(total * column_q, rng)};
    const int capacity = std::max(context, g.window) + total;
    std::vector<int> positions(total);
    std::iota(positions.begin(), positions.end(), context);
    auto dq = upload(row.q), dp = upload(positions);
    const Tensor q(dq.data(), DType::BF16, {g.D, g.Hq, total});
    const Tensor p(dp.data(), DType::I32, {total});
    const DType dtype       = codes ? ops::kGemma4RowDtype : DType::BF16;
    const std::size_t rows  = static_cast<std::size_t>(capacity) * g.Hkv;
    const std::string label = std::string("cuts ") + g.name + (codes ? " codes" : " BF16") +
                              " after " + std::to_string(context) + ": ";
    int failures   = 0;
    const auto run = [&](const std::vector<int>& cut, const Tensor& queries, const Tensor& places,
                         int real) {
        GuardedDeviceBuffer k(rows * g.D * (codes ? 1 : 2)), v(k.bytes()), ks(rows * 4),
            vs(rows * 4);
        for (GuardedDeviceBuffer* buffer : {&k, &v, &ks, &vs}) { buffer->fill(0xff); }
        const auto scale = [&](GuardedDeviceBuffer& of) {
            return codes ? Tensor(of.data(), DType::FP32, {capacity, g.Hkv}) : Tensor{};
        };
        const ops::Gemma4KvLayer layer{.k       = Tensor(k.data(), dtype, {g.D, capacity, g.Hkv}),
                                       .v       = Tensor(v.data(), dtype, {g.D, capacity, g.Hkv}),
                                       .window  = g.window,
                                       .k_scale = scale(ks),
                                       .v_scale = scale(vs),
                                       .turned  = ops::kGemma4RowInt8 && codes};
        const int all = queries.ne[2];
        // Of a call as a prompt's program gives it: the keys it reaches.
        const auto reach = [&](int end, int tokens) {
            return ops::Gemma4AttentionEnvelope{static_cast<std::uint32_t>(context + end), tokens,
                                                /*unit_values=*/true};
        };
        WorkspaceArena workspace(
            std::max<std::size_t>(1, ops::gemma4_attention_workspace_bytes(
                                         g.D, g.Hq, g.Hkv, reach(total, total), g.window)));
        GuardedDeviceBuffer out(all * column_q * 2);
        const Tensor o(out.data(), DType::BF16, {g.D, g.Hq, all});
        fill(g, row, 0, context, 256, layer);
        int at = 0;
        for (const int n : cut) {
            fill(g, row, context + at, context + std::min(at + n, real), n, layer);
            Tensor part = o.slice(2, at, n);
            ops::gemma4_attention(queries.slice(2, at, n), places.slice(0, at, n), layer, 1.0F,
                                  reach(at + n, n), workspace, part, nullptr);
            at += n;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        return download<std::uint16_t>(out, all * column_q);
    };
    const std::vector<std::uint16_t> whole = run({total}, q, p, total);
    for (const auto& [slots, cut] : any_width) {
        const ops::ScopedPrefillRoutes prefill(true);
        ops::detail::gemma4_prompt_set_slots(slots);
        failures +=
            compare(label + std::to_string(cut.size()) + " calls, the first of " +
                        std::to_string(cut.front()) + ", on " + std::to_string(slots) + " SMs",
                    run(cut, q, p, total), whole);
        ops::detail::gemma4_prompt_set_slots(0);
    }
    if (!any_width.empty()) { return failures; }
    for (const std::vector<int>& cut : std::vector<std::vector<int>>{{17, 1007},
                                                                     {1007, 17},
                                                                     {500, 524},
                                                                     {100, 31, 256, 20, 17, 600},
                                                                     {256, 256, 256, 256},
                                                                     std::vector<int>(32, 32)}) {
        failures += compare(label + std::to_string(cut.size()) + " calls, the first of " +
                                std::to_string(cut.front()),
                            run(cut, q, p, total), whole);
    }
    constexpr int kWide = 32, kReal = 20;
    std::vector<std::uint16_t> wide_q(row.q.begin(), row.q.begin() + kWide * column_q);
    std::vector<int> wide_p(positions.begin(), positions.begin() + kWide);
    for (int t = kReal; t < kWide; ++t) {
        std::copy_n(row.q.begin() + (kReal - 1) * column_q, column_q,
                    wide_q.begin() + t * column_q);
        wide_p[t] = positions[kReal - 1];
    }
    auto dwq = upload(wide_q), dwp = upload(wide_p);
    const auto padded = run({kWide}, Tensor(dwq.data(), DType::BF16, {g.D, g.Hq, kWide}),
                            Tensor(dwp.data(), DType::I32, {kWide}), kReal);
    failures += compare(label + "20 tokens in a call of 32",
                        {padded.begin(), padded.begin() + kReal * column_q},
                        {whole.begin(), whole.begin() + kReal * column_q});
    failures += std::any_of(padded.begin(), padded.end(),
                            [](std::uint16_t x) { return (x & 0x7f80) == 0x7f80; });
    return failures;
}

// A verify call at the end of the context (Gemma 4 26B MTP read a garbage page there): a row with
// fewer drafts than the call's width repeats its last real position, the binding's last slot. The
// table row after the sequence's holds page numbers far outside the pool, so a read past the
// capacity faults. The real columns must be the bits the same call computes with a page of
// headroom, and a padding column is the last real column again: here its query is a copy of that
// column's (a verify pads with the anchor's), so the two must agree bitwise. Under the invariant
// route profile (every call on the prefill kernel) a padding row folds its tiles on its own row
// block, so it is only finite there. The last `sides` real columns stand beside the chain.
int run_padded_tail(const Geometry& g, int tokens, int real, bool invariant, std::uint32_t seed,
                    int sides = 0, bool codes = false) {
    std::mt19937 rng(seed);
    const int capacity          = 2048;
    const int first             = capacity - real; // the real columns end on the last slot
    const std::size_t head_rows = static_cast<std::size_t>(g.Hkv) * g.D;
    const std::size_t column_q  = static_cast<std::size_t>(g.Hq) * g.D;
    Row row;
    row.context = first;
    row.k       = random_bits(static_cast<std::size_t>(capacity) * head_rows, rng);
    row.v       = random_bits(static_cast<std::size_t>(capacity) * head_rows, rng);
    row.q       = random_bits(static_cast<std::size_t>(real) * column_q, rng);
    for (int t = real; t < tokens; ++t) {
        row.q.insert(row.q.end(), row.q.begin() + (real - 1) * column_q,
                     row.q.begin() + real * column_q);
    }
    std::vector<int> positions(tokens);
    for (int t = 0; t < tokens; ++t) { positions[t] = first + std::min(t, real - 1); }
    const ops::Gemma4AttentionEnvelope envelope{static_cast<std::uint32_t>(capacity), tokens, true};
    const std::size_t out_count = static_cast<std::size_t>(tokens) * column_q;
    auto dq = upload(row.q), dp = upload(positions), drow = upload(std::vector<int>{0});
    auto dplaces = upload(column_places(first, tokens, real, sides));
    const Tensor places(dplaces.data(), DType::I32, {tokens});
    std::optional<ops::ScopedInvariantRoutes> profile;
    if (invariant) { profile.emplace(); }

    // headroom 0: the sequence fills its table row; 1: one more page, never written (NaN).
    std::vector<std::uint16_t> outputs[2];
    for (const int headroom : {0, 1}) {
        const int pages_per_row = capacity / kPage + headroom;
        const int pages         = pages_per_row + 1;
        // The next row's entries: page numbers far outside the pool, so a read through them faults.
        std::vector<int> tables(static_cast<std::size_t>(pages_per_row) * 2, 1 << 24);
        std::iota(tables.begin(), tables.begin() + pages_per_row, 0);
        std::shuffle(tables.begin(), tables.begin() + pages_per_row, rng);
        Planes planes(g.D, static_cast<std::size_t>(pages) * kPage * g.Hkv, codes);
        auto dtables       = upload(tables);
        auto layer         = planes.layer(g, kPage, pages, g.Hkv);
        layer.block_tables = Tensor(dtables.data(), DType::I32, {pages_per_row, 2});
        layer.rows         = Tensor(drow.data(), DType::I32, {1});
        fill(g, row, 0, capacity, 256, layer);
        WorkspaceArena workspace(std::max<std::size_t>(
            1, ops::gemma4_attention_workspace_bytes(g.D, g.Hq, g.Hkv, envelope, g.window)));
        GuardedDeviceBuffer out(out_count * 2);
        Tensor o(out.data(), DType::BF16, {g.D, g.Hq, tokens});
        ops::gemma4_attention(Tensor(dq.data(), DType::BF16, {g.D, g.Hq, tokens}),
                              Tensor(dp.data(), DType::I32, {tokens}), layer, 1.0F, envelope,
                              workspace, o, nullptr, ops::Gemma4AttentionMask::Causal, nullptr,
                              sides > 0 ? &places : nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        outputs[headroom] = download<std::uint16_t>(out, out_count);
    }

    const std::string label = std::string(g.name) + " padded tail T=" + std::to_string(tokens) +
                              " real=" + std::to_string(real) + (invariant ? " invariant" : "") +
                              (sides > 0 ? " beside=" + std::to_string(sides) : "") +
                              (codes ? " of codes" : "");
    int failures      = compare(label + " vs headroom", outputs[0], outputs[1]);
    const auto column = [&](int t) {
        return std::vector<std::uint16_t>(outputs[0].begin() + t * column_q,
                                          outputs[0].begin() + (t + 1) * column_q);
    };
    for (int t = real; t < tokens; ++t) {
        if (!invariant) {
            failures +=
                compare(label + " padding " + std::to_string(t), column(t), column(real - 1));
            continue;
        }
        // The prefill kernel folds a padding row's tiles on its own row block, so only finite.
        const auto bits       = column(t);
        const auto non_finite = std::count_if(
            bits.begin(), bits.end(), [](std::uint16_t x) { return (x & 0x7f80) == 0x7f80; });
        if (non_finite != 0) {
            std::cerr << label << " padding " << t << ": " << non_finite << " non-finite values\n";
            ++failures;
        }
    }
    return failures;
}

} // namespace

// The workspace a pass carves for a batched call from an arena with room to spare holds every row's
// partials: one attention launch a layer, whatever the batch.
int run_batch_workspace() {
    constexpr int kRows = 8;
    int failures        = 0;
    for (const Geometry& g : kGeometries) {
        for (const int tokens : {1, 2, 4, 6}) {
            const ops::Gemma4AttentionEnvelope envelope{8192, tokens};
            const bool line = ops::detail::gemma4_step_takes(
                NINFERNO_BUILD_ARCH, g.D, g.Hq, g.Hkv, g.window, ops::kGemma4RowsTurned, g.sinks);
            WorkspaceArena arena(
                ops::gemma4_attention_workspace_bytes(g.D, g.Hq, g.Hkv, envelope, g.window) *
                    kRows +
                65536);
            for (int batch = 1; batch <= kRows; ++batch) {
                auto scope = arena.scope();
                const WorkspaceArena carved(
                    arena.alloc_bytes(ops::gemma4_attention_batch_workspace_bytes(
                        arena, batch, g.D, g.Hq, g.Hkv, envelope, g.window)));
                const auto plan =
                    line ? ops::detail::gemma4_step_plan(g.Hq, g.Hkv, g.window, tokens, batch)
                         : ops::detail::gemma4_attention_decode_plan(g.D, g.Hq, g.Hkv, g.window,
                                                                     tokens);
                const int rows =
                    ops::detail::gemma4_rows_per_launch(carved, plan, g.D, g.Hkv, batch);
                if (rows == batch) { continue; }
                ++failures;
                std::cerr << g.name << " T=" << tokens << " batch " << batch << ": a launch takes "
                          << rows << " row(s)\n";
            }
        }
    }
    return failures;
}

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    try {
        std::uint32_t seed = 11;
        for (const Geometry& g : kGeometries) {
            // Decode (1), verify (16) and prefill (17, 100) widths, contexts that start on and off
            // page boundaries; a sliding layer's longest context wraps its ring.
            for (const int tokens : {1, 16, 17, 100}) {
                failures += run_attention(g, tokens, {700, 64, 1500 + tokens % 7}, seed++);
            }
            for (const int tokens : {8, 16}) {
                if (g.D < 256) { continue; } // no columns beside the chain
                failures += run_attention(g, tokens, {700, 64, 1500 + tokens % 7}, seed++, true);
            }
            for (const int tokens : {1, 6, 16}) {
                if (g.D < 256) { continue; } // no such model keeps one-byte rows
                const std::vector<int> contexts{700, 61, 1500 + tokens % 7};
                failures += run_attention(g, tokens, contexts, seed++, false, 0, true);
                failures += run_attention(g, tokens, contexts, seed++, tokens > 1, 2, true);
            }
            if (g.D == 256) {
                // Exercise both sides of the physical-tile occupancy fence.
                failures += run_attention(g, 2, {17, 129, 700}, seed++, false, 3, true);
                failures += run_attention(g, 2, {17, 129, 700, 1100}, seed++, false, 4, true);
                failures += run_attention(g, 5, {64, 62, 511, 1021}, seed++, true, 4, true);
            }
            // The invariant profile's narrow calls: the rows of one launch, off the page grid too.
            const ops::ScopedInvariantRoutes invariant(true);
            for (const int tokens : {1, 6, 16}) {
                failures += run_attention(g, tokens, {700, 61, 1500 + tokens % 7}, seed++);
                failures +=
                    run_attention(g, tokens, {700, 61, 1500 + tokens % 7}, seed++, false, 2);
            }
        }
        for (const Geometry& g : kGeometries) {
            if (g.window == 0) { continue; }
            for (const bool invariant : {false, true}) {
                std::optional<ops::ScopedInvariantRoutes> profile;
                if (invariant) { profile.emplace(); }
                // First and last rows on different sides of a page and a
                // partial final copy block. Check both kinds of destination.
                failures += run_call_rows(g, 63, 321, false, false, seed++);
                failures += run_call_rows(g, 65, 319, true, false, seed++);
                for (const int context : {0, 5, 700, 3001}) {
                    for (const int tokens : {257, 383, 1000, 1279, 2100}) {
                        const bool codes = tokens % 2 == context % 2;
                        failures += run_call_rows(g, context, tokens, codes, false, seed++);
                        if (g.D < 128) { continue; } // no block mask there
                        failures += run_call_rows(g, context, tokens, codes, true, seed++);
                    }
                }
            }
        }
        for (const Geometry& g : kGeometries) {
            for (const bool invariant : {false, true}) {
                std::optional<ops::ScopedInvariantRoutes> profile;
                if (invariant) { profile.emplace(); }
                failures += run_cuts(g, 0, true, seed++);
                failures += run_cuts(g, 2017, true, seed++);
                failures += run_cuts(g, 700, false, seed++);
            }
        }
        if (NINFERNO_BUILD_ARCH >= ops::kGemma4PromptCapability) {
            for (const Geometry& g : kGeometries) {
                if (g.D != 512) { continue; }
                for (const int tokens : {17, 24, 40}) {
                    failures +=
                        run_code_lanes(g, tokens, {5000, 64, 2048 - tokens, 2047}, 8192, seed++);
                    failures += run_code_lanes(g, tokens, {300, 1000}, 16384, seed++);
                }
            }
            std::vector<int> narrow(240, 17), single(40, 1);
            narrow.push_back(16);
            single.push_back(4056);
            for (const Geometry& g : kGeometries) {
                if (g.D == 256) { // items of 64 rows and of 16, of a whole call too
                    failures += run_cuts(g, 2017, true, seed++, 1024,
                                         {{0, {1, 2, 5, 16, 1000}},
                                          {0, std::vector<int>(128, 8)},
                                          {0, std::vector<int>(16, 64)},
                                          {0, {1008, 16}},
                                          {0, {1023, 1}},
                                          {1, std::vector<int>(16, 64)},
                                          {4000, {1024}},
                                          {4000, {300, 724}}});
                }
                if (g.D != 512) { continue; }
                failures += run_cuts(g, 4903, true, seed++, 4096,
                                     {{0, {1024, 1024, 1024, 1024}},
                                      {0, std::vector<int>(64, 64)},
                                      {0, narrow},
                                      {0, single},
                                      {1, {4096}},
                                      {7, {4096}},
                                      {7, std::vector<int>(64, 64)},
                                      {50, {1000, 3096}},
                                      {1000, {4096}}});
            }
        }
        failures += run_batch_workspace();
        failures += run_prepare(seed++);
        failures += run_stored(seed++);
        failures += run_move(seed++);
        // MTP verify widths at the end of the context: depth 4 with one draft, depth 1 with none.
        for (const Geometry& g : kGeometries) {
            if (g.window != 0) { continue; } // a sliding layer's ring has no table to run off
            for (const bool invariant : {false, true}) {
                failures += run_padded_tail(g, 5, 2, invariant, seed++);
                failures += run_padded_tail(g, 2, 1, invariant, seed++);
            }
            if (g.D == 128) {
                failures += run_padded_tail(g, 3, 2, false, seed++, 0, true);
                failures += run_padded_tail(g, 5, 4, false, seed++, 0, true);
            }
            if (g.D == 128 || g.D == 256) {
                failures += run_padded_tail(g, 1, 1, false, seed++, 0, true);
                failures += run_padded_tail(g, 2, 2, false, seed++, 0, true);
            }
            // Both the physically padded and the partial final query tile.
            failures += run_padded_tail(g, 7, 1, false, seed++);
            failures += run_padded_tail(g, 7, 1, false, seed++, 0, true);
            // The final page is occupied exactly through its last row.
            failures += run_padded_tail(g, 4, 3, false, seed++);
            failures += run_padded_tail(g, 4, 3, false, seed++, 0, true);
            if (g.D < 256) { continue; }
            failures += run_padded_tail(g, 8, 5, false, seed++, 2);
            failures += run_padded_tail(g, 5, 2, false, seed++, 0, true);
            failures += run_padded_tail(g, 2, 1, false, seed++, 0, true);
            failures += run_padded_tail(g, 8, 5, false, seed++, 2, true);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " gemma4 kv bindings (" << failures
              << " failures)\n";
    return failures == 0 ? 0 : 1;
}
