// Columns beside a chain in the GDN layers of a verify (gated_delta_net.h GdnSideColumns): the
// convolution, the recorded recurrence and the fold of a side column that ends its row give, bit
// for bit, what the same tokens give as a chain.
#include "ninferno/ops/gated_delta_net.h"
#include "ninferno/ops/gdn_input_proj.h"
#include "ninferno/ops/gdn_replay.h"

#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "ops/gdn_input_proj/gdn_projected_conv.h"
#include "ops/linear_attention/gated_delta_net/launch.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

namespace gdn = ops::detail::gated_delta_net;

using Bf16 = std::vector<std::uint16_t>;

constexpr std::int32_t kDim = 128, kQkHeads = 16;
constexpr std::uint16_t kUnwritten = 0xffffU;
constexpr float kScale             = 0.08838834764831845F; // 1 / sqrt(128)

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

Bf16 random_bf16(std::size_t count, std::uint32_t seed, float reach) {
    std::vector<float> values(count);
    fill_uniform(values, seed, -reach, reach);
    Bf16 out(count);
    std::transform(values.begin(), values.end(), out.begin(), f32_to_bf16);
    return out;
}

// The columns of a verify: rows of a chain and of other tokens for its places.
struct Window {
    std::int32_t width, batch;
    std::vector<std::int32_t> valid, chain, places;

    Window(std::int32_t width_, std::int32_t batch_, std::uint32_t seed)
        : width(width_), batch(batch_), places(static_cast<std::size_t>(width_) * batch_, -9999) {
        std::mt19937 random(seed);
        const auto from = [&](std::int32_t low, std::int32_t high) {
            return std::uniform_int_distribution<std::int32_t>(low, high)(random);
        };
        for (std::int32_t b = 0; b < batch; ++b) {
            chain.push_back(from(1, width));
            valid.push_back(b == 0 ? width : from(chain[b], width));
            const std::int32_t origin = from(0, 5000);
            for (std::int32_t c = 0; c < valid[b]; ++c) {
                places[at(b, c)] = origin + (c < chain[b] ? c : from(0, chain[b] - 1) + 1);
            }
        }
    }

    [[nodiscard]] std::size_t at(std::int32_t row, std::int32_t column) const {
        return static_cast<std::size_t>(row) * width + column;
    }

    // The columns of the text a column ends: the chain's up to its parent, and itself.
    [[nodiscard]] std::vector<std::int32_t> path(std::int32_t row, std::int32_t column) const {
        std::vector<std::int32_t> out;
        const std::int32_t place = places[at(row, column)] - places[at(row, 0)];
        for (std::int32_t c = 0; c < place; ++c) out.push_back(c);
        out.push_back(column);
        return out;
    }

    [[nodiscard]] std::string name() const {
        return " T=" + std::to_string(width) + " B=" + std::to_string(batch);
    }
};

struct SidesOnDevice {
    DeviceBuffer valid, chain, places;
    Tensor valid_columns;
    ops::GdnSideColumns sides;

    explicit SidesOnDevice(const Window& w)
        : valid(to_device(w.valid)), chain(to_device(w.chain)), places(to_device(w.places)),
          valid_columns(valid.p, DType::I32, {w.batch}),
          sides{Tensor(places.p, DType::I32, {w.width, w.batch}),
                Tensor(chain.p, DType::I32, {w.batch})} {}
};

// The columns `take` of row `row`, side by side.
template <class T>
std::vector<T> gather(const std::vector<T>& from, const Window& w, std::int32_t row,
                      std::span<const std::int32_t> take, std::size_t size) {
    std::vector<T> out;
    for (const std::int32_t c : take) {
        const auto first = from.begin() + static_cast<std::ptrdiff_t>(w.at(row, c) * size);
        out.insert(out.end(), first, first + static_cast<std::ptrdiff_t>(size));
    }
    return out;
}

template <class T>
bool column_is(const std::vector<T>& all, std::size_t column, std::size_t size, const T& value) {
    const auto first = all.begin() + static_cast<std::ptrdiff_t>(column * size);
    return std::all_of(first, first + static_cast<std::ptrdiff_t>(size),
                       [&](const T& v) { return v == value; });
}

template <class T>
bool same_column(const std::vector<T>& got, std::size_t column, const std::vector<T>& want,
                 std::size_t want_column, std::size_t size) {
    const auto first = got.begin() + static_cast<std::ptrdiff_t>(column * size);
    return std::equal(first, first + static_cast<std::ptrdiff_t>(size),
                      want.begin() + static_cast<std::ptrdiff_t>(want_column * size));
}

void check_conv(std::int32_t value_heads, const Window& w, std::uint32_t seed) {
    const std::int32_t qk = kQkHeads * kDim, values = value_heads * kDim,
                       channels = 2 * qk + values, slots = w.batch + 2;
    const std::size_t columns = static_cast<std::size_t>(w.width) * w.batch;
    const Bf16 record         = random_bf16(columns * channels, seed, 4.0F);
    const Bf16 weight         = random_bf16(static_cast<std::size_t>(channels) * 4, seed + 1, 1.0F);
    const Bf16 states = random_bf16(static_cast<std::size_t>(channels) * 3 * slots, seed + 2, 4.0F);
    std::vector<std::int32_t> slot(w.batch);
    for (std::int32_t b = 0; b < w.batch; ++b) slot[b] = slots - 1 - b;

    const DeviceBuffer weight_d = to_device(weight), states_d = to_device(states);
    const Tensor weight_t(weight_d.p, DType::BF16, {channels, 4});
    const Tensor states_t(states_d.p, DType::BF16, {channels, 3, slots});

    struct Out {
        DeviceBuffer q, k, v;
        Tensor query, key, value;

        Out(std::int32_t qk_rows, std::int32_t value_rows, std::int32_t width, std::int32_t batch)
            : q(static_cast<std::size_t>(qk_rows) * width * batch * 2), k(q.bytes),
              v(static_cast<std::size_t>(value_rows) * width * batch * 2),
              query(q.p, DType::BF16, {qk_rows, width, batch}),
              key(k.p, DType::BF16, {qk_rows, width, batch}),
              value(v.p, DType::BF16, {value_rows, width, batch}) {
            for (DeviceBuffer* b : {&q, &k, &v}) b->fill(0xff);
        }
    };

    const SidesOnDevice on(w);
    const DeviceBuffer record_d = to_device(record), slot_d = to_device(slot);
    const Tensor record_t(record_d.p, DType::BF16, {channels, w.width, w.batch});
    const Tensor slot_t(slot_d.p, DType::I32, {w.batch});
    Out all(qk, values, w.width, w.batch), beside(qk, values, w.width, w.batch);
    ops::detail::gdn_projected_conv_sides_launch(record_t, weight_t, states_t, on.valid_columns,
                                                 on.sides, slot_t, all.query, all.key, all.value,
                                                 true, nullptr);
    ops::gdn_side_columns_conv(record_t, weight_t, states_t, on.valid_columns, on.sides, slot_t,
                               beside.query, beside.key, beside.value, nullptr);
    cuda_synchronize();

    const std::string at = " conv Hv=" + std::to_string(value_heads) + w.name();
    for (const auto& [name, a, s, rows] :
         {std::tuple{"query", &all.q, &beside.q, qk}, std::tuple{"key", &all.k, &beside.k, qk},
          std::tuple{"value", &all.v, &beside.v, values}}) {
        const std::size_t size = rows;
        const Bf16 got         = from_device<std::uint16_t>(*a, columns * size);
        const Bf16 sides       = from_device<std::uint16_t>(*s, columns * size);
        for (std::int32_t b = 0; b < w.batch; ++b) {
            const DeviceBuffer one_slot = to_device(std::vector<std::int32_t>{slot[b]});
            const Tensor one_slot_t(one_slot.p, DType::I32, {1});
            for (std::int32_t c = 0; c < w.width; ++c) {
                const std::string where = std::string(name) + at + " row " + std::to_string(b) +
                                          " column " + std::to_string(c);
                if (c >= w.valid[b]) {
                    check(column_is<std::uint16_t>(got, w.at(b, c), size, 0), where + " is not 0");
                }
                if (c < w.chain[b] || c >= w.valid[b]) {
                    check(column_is<std::uint16_t>(sides, w.at(b, c), size, kUnwritten),
                          where + " is no side column and was written");
                }
                if (c >= w.valid[b]) continue;
                const auto path         = w.path(b, c);
                const auto length       = static_cast<std::int32_t>(path.size());
                const DeviceBuffer text = to_device(gather(record, w, b, path, channels));
                Out one(qk, values, length, 1);
                ops::detail::gdn_projected_conv_record_launch(
                    Tensor(text.p, DType::BF16, {channels, length, 1}), weight_t, states_t,
                    Tensor{}, one_slot_t, one.query, one.key, one.value, nullptr);
                cuda_synchronize();
                const DeviceBuffer& plane = a == &all.q ? one.q : a == &all.k ? one.k : one.v;
                const Bf16 want           = from_device<std::uint16_t>(plane, path.size() * size);
                check(same_column(got, w.at(b, c), want, path.size() - 1, size),
                      where + " differs from its text's");
                if (c >= w.chain[b]) {
                    check(same_column(sides, w.at(b, c), want, path.size() - 1, size),
                          where + " alone differs from its text's");
                }
            }
        }
    }
}

// The recorded recurrence, and the fold of every row up to each of its columns, on the second layer
// of two (the fold takes a stack of layers).
void check_recurrence(std::int32_t value_heads, const Window& w, DType state_type,
                      std::uint32_t seed) {
    const std::int32_t channels = (2 * kQkHeads + value_heads) * kDim, slots = 2 * w.batch + 1;
    const std::size_t columns = static_cast<std::size_t>(w.width) * w.batch;
    const std::size_t qk = kQkHeads * kDim, values = static_cast<std::size_t>(value_heads) * kDim;
    const Bf16 q = random_bf16(columns * qk, seed, 1.0F),
               k = random_bf16(columns * qk, seed + 1, 1.0F),
               v = random_bf16(columns * values, seed + 2, 1.0F);
    std::vector<float> g(columns * value_heads), beta(g.size());
    fill_uniform(g, seed + 3, -1.2F, -0.02F);
    fill_uniform(beta, seed + 4, 0.02F, 0.98F);

    LayoutBuilder plan;
    const auto layout = plan_gdn_replay_records(plan, {.layers          = 2,
                                                       .record_capacity = w.batch,
                                                       .width           = w.width,
                                                       .conv_channels   = channels,
                                                       .qk_heads        = kQkHeads,
                                                       .value_heads     = value_heads,
                                                       .key_dim         = kDim,
                                                       .value_dim       = kDim});
    DeviceBuffer storage(plan.finish(256));
    storage.fill(0xff);
    GdnReplayRecords records({storage.p, storage.bytes}, layout);
    auto layer      = records.layer(1, w.batch);
    const Bf16 conv = random_bf16(columns * channels, seed + 5, 1.0F);
    cuda_check(cudaMemcpyAsync(layer.conv.data, conv.data(), conv.size() * 2,
                               cudaMemcpyHostToDevice, nullptr),
               "conv record");
    cuda_synchronize();

    LayoutBuilder state_plan;
    const auto state_layout =
        plan_linear_attention_state_pool(state_plan, {.layers          = 2,
                                                      .conv_channels   = channels,
                                                      .conv_width      = 3,
                                                      .value_heads     = value_heads,
                                                      .value_head_dim  = kDim,
                                                      .key_head_dim    = kDim,
                                                      .slot_count      = slots,
                                                      .recurrent_dtype = state_type});
    DeviceBuffer state_storage(state_plan.finish(256));
    LinearAttentionStatePool pool({state_storage.p, state_storage.bytes}, state_layout);
    // Small numbers in every place of either type.
    const Bf16 noise = random_bf16(state_storage.bytes / 2, seed + 6, 0.03F);
    state_storage.copy_from_host(noise.data(), noise.size() * 2);
    const Tensor states = pool.layer_view(1).recurrent;

    std::vector<std::int32_t> slot(w.batch);
    for (std::int32_t b = 0; b < w.batch; ++b) slot[b] = b;
    const SidesOnDevice on(w);
    const DeviceBuffer q_d = to_device(q), k_d = to_device(k), v_d = to_device(v),
                       g_d = to_device(g), beta_d = to_device(beta), slot_d = to_device(slot);
    DeviceBuffer out(columns * values * 2);
    out.fill(0xff);
    Tensor out_t(out.p, DType::BF16, {kDim, value_heads, w.width, w.batch});
    ops::gated_delta_net_replay_record(
        Tensor(q_d.p, DType::BF16, {kDim, kQkHeads, w.width, w.batch}),
        Tensor(k_d.p, DType::BF16, {kDim, kQkHeads, w.width, w.batch}),
        Tensor(v_d.p, DType::BF16, {kDim, value_heads, w.width, w.batch}),
        Tensor(g_d.p, DType::FP32, {value_heads, w.width, w.batch}),
        Tensor(beta_d.p, DType::FP32, {value_heads, w.width, w.batch}), kScale, states,
        on.valid_columns, Tensor(slot_d.p, DType::I32, {w.batch}), layer.key, layer.value,
        layer.gate, out_t, nullptr, &on.sides);
    cuda_synchronize();

    const std::string at = " Hv=" + std::to_string(value_heads) + w.name();
    const Bf16 got       = from_device<std::uint16_t>(out, columns * values);
    const Bf16 keys      = from_device<std::uint16_t>(layer.key.data, columns * qk);
    const Bf16 vals      = from_device<std::uint16_t>(layer.value.data, columns * values);
    const auto gates     = from_device<float>(layer.gate.data, columns * value_heads * 2);
    const std::size_t state_bytes =
        static_cast<std::size_t>(kDim) * kDim * value_heads * (state_type == DType::FP32 ? 4 : 2);
    for (std::int32_t b = 0; b < w.batch; ++b) {
        for (std::int32_t c = 0; c < w.width; ++c) {
            const std::string where =
                at + " row " + std::to_string(b) + " column " + std::to_string(c);
            const std::size_t column = w.at(b, c);
            if (c >= w.valid[b]) {
                check(column_is<std::uint16_t>(got, column, values, 0), "output is not 0" + where);
                check(column_is(keys, column, qk, kUnwritten) &&
                          column_is(vals, column, values, kUnwritten),
                      "a record past the row's columns" + where);
                continue;
            }
            bool kept = same_column(keys, column, k, column, qk) &&
                        same_column(vals, column, v, column, values);
            for (std::int32_t h = 0; h < value_heads; ++h) {
                const std::size_t gate = column * value_heads + h;
                kept = kept && gates[2 * gate] == g[gate] && gates[2 * gate + 1] == beta[gate];
            }
            check(kept, "record" + where);

            // The column's text as a chain, and the state it leaves.
            const auto path       = w.path(b, c);
            const auto length     = static_cast<std::int32_t>(path.size());
            const DeviceBuffer q1 = to_device(gather(q, w, b, path, qk)),
                               k1 = to_device(gather(k, w, b, path, qk)),
                               v1 = to_device(gather(v, w, b, path, values)),
                               g1 = to_device(gather(g, w, b, path, value_heads)),
                               b1 = to_device(gather(beta, w, b, path, value_heads));
            DeviceBuffer out1(path.size() * values * 2), left(state_bytes);
            Tensor out1_t(out1.p, DType::BF16, {kDim, value_heads, length});
            Tensor left_t(left.p, state_type, {kDim, kDim, value_heads});
            gdn::launch_recurrent_inout(Tensor(q1.p, DType::BF16, {kDim, kQkHeads, length}),
                                        Tensor(k1.p, DType::BF16, {kDim, kQkHeads, length}),
                                        Tensor(v1.p, DType::BF16, {kDim, value_heads, length}),
                                        Tensor(g1.p, DType::FP32, {value_heads, length}),
                                        Tensor(b1.p, DType::FP32, {value_heads, length}), kScale,
                                        true, pool.recurrent_slot(1, slot[b]), left_t, out1_t,
                                        nullptr);
            cuda_synchronize();
            check(same_column(got, column, from_device<std::uint16_t>(out1, path.size() * values),
                              path.size() - 1, values),
                  "output differs from its text's" + where);

            // The fold of the row up to this column, into a slot of its own.
            std::vector<ops::GdnReplayFoldRow> rows;
            for (std::int32_t r = 0; r <= b; ++r) rows.push_back({r, w.batch + 1 + r, 0});
            rows[b].commit_columns = length;
            rows[b].last_column    = c < w.chain[b] ? 0 : c;
            const std::int32_t to  = w.batch + 1 + b;
            if (to >= slots) continue;
            ops::GdnReplayFoldPlan(records, pool.all_layers_view()).execute(rows, nullptr);
            cuda_synchronize();
            check(from_device<std::uint8_t>(pool.recurrent_slot(1, to).data, state_bytes) ==
                      from_device<std::uint8_t>(left, state_bytes),
                  "folded state differs from its text's" + where);
            const Tensor before = pool.conv_slot(1, slot[b]), after = pool.conv_slot(1, to);
            const auto old_history = from_device<std::uint16_t>(before.data, 3UL * channels);
            const auto history     = from_device<std::uint16_t>(after.data, 3UL * channels);
            for (std::int32_t back = 0; back < 3; ++back) {
                const std::int32_t from = length - 3 + back; // of the text; below 0, before it
                check(from < 0 ? same_column(history, back, old_history, 3 + from, channels)
                               : same_column(history, back, conv, w.at(b, path[from]), channels),
                      "folded history" + where);
            }
        }
    }
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::uint32_t seed = 4100U;
    for (const std::int32_t value_heads : {32, 48}) {
        for (const auto& [width, batch] :
             {std::pair{2, 1}, {6, 1}, {9, 3}, {12, 2}, {16, 1}, {16, 8}}) {
            const Window w(width, batch, seed += 10);
            check_conv(value_heads, w, seed);
            check_recurrence(value_heads, w, width == 9 ? DType::FP16 : DType::FP32, seed);
        }
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " gdn side columns\n";
    return failures == 0 ? 0 : 1;
}
