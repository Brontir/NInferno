// A verify's GDN layer past its input projection (gated_delta_net_mix_record) and the fold of what
// it recorded: each column's output and records, and the state folded up to it, are bit for bit
// what the prefill's convolution, recurrence (a token at a time, as under --activations exact) and
// gated norm give over the column's text alone. For every state type, row lengths, columns beside
// the chain and head orders, on an arena with a page of tickets and on one without. In a CUDA graph
// behind the kernel that writes its rows (on RTX 50 it starts beside that one), each replay takes
// the inputs it finds.
#include "ninferno/ops/causal_conv1d_silu.h"
#include "ninferno/ops/gated_delta_net.h"
#include "ninferno/ops/gated_rmsnorm.h"
#include "ninferno/ops/gdn_replay.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/prefill_routes.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

using Bf16 = std::vector<std::uint16_t>;

constexpr std::int32_t kDim        = 128;
constexpr std::uint16_t kUnwritten = 0xffffU;
constexpr float kScale             = 0.08838834764831845F; // 1 / sqrt(128)
constexpr float kEps               = 1.0e-6F;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

Bf16 random_bf16(std::size_t count, std::uint32_t seed, float low, float high) {
    std::vector<float> values(count);
    fill_uniform(values, seed, low, high);
    Bf16 out(count);
    std::transform(values.begin(), values.end(), out.begin(), f32_to_bf16);
    return out;
}

std::vector<float> random_f32(std::size_t count, std::uint32_t seed, float low, float high) {
    std::vector<float> values(count);
    fill_uniform(values, seed, low, high);
    return values;
}

struct Case {
    std::int32_t qk_heads, value_heads, width, batch, groups;
    DType state;
    std::int32_t
        beside; // columns beside each row's chain, as many as the row has room for; 0: none
    bool dense; // every column of every row, without a valid_columns tensor
    ops::GateActivation gate = ops::GateActivation::Silu;

    [[nodiscard]] std::int32_t channels() const { return (2 * qk_heads + value_heads) * kDim; }

    [[nodiscard]] std::string name() const {
        return std::to_string(qk_heads) + "x" + std::to_string(value_heads) +
               " T=" + std::to_string(width) + " B=" + std::to_string(batch) +
               " groups=" + std::to_string(groups) + " state=" +
               (state == DType::FP32   ? "fp32"
                : state == DType::FP16 ? "fp16"
                                       : "bf16") +
               " beside=" + std::to_string(beside) + (dense ? " dense" : "") +
               (gate == ops::GateActivation::Sigmoid ? " sigmoid" : "");
    }
};

// `take` of the columns of `size` numbers that begin at `first`, side by side.
template <class T>
std::vector<T> gather(const std::vector<T>& from, std::size_t first,
                      const std::vector<std::int32_t>& take, std::size_t size) {
    std::vector<T> out;
    for (const std::int32_t column : take) {
        const auto begin = from.begin() + static_cast<std::ptrdiff_t>((first + column) * size);
        out.insert(out.end(), begin, begin + static_cast<std::ptrdiff_t>(size));
    }
    return out;
}

template <class T>
bool same_column(const std::vector<T>& got, std::size_t column, const std::vector<T>& want,
                 std::size_t want_column, std::size_t size) {
    const auto first = got.begin() + static_cast<std::ptrdiff_t>(column * size);
    return std::equal(first, first + static_cast<std::ptrdiff_t>(size),
                      want.begin() + static_cast<std::ptrdiff_t>(want_column * size));
}

DeviceExecutionView execution() {
    return {.stream = nullptr, .multiprocessor_count = current_device_class().sms};
}

void norm_rows(const Case& c, const Tensor& x, const Tensor& weight, const Tensor& z, Tensor& out) {
    if (c.groups > 0) {
        ops::gated_rmsnorm_regrouped(x, weight, z, kEps, c.groups, out, execution(), c.gate);
    } else {
        ops::gated_rmsnorm(x, weight, z, kEps, out, execution(), c.gate);
    }
}

// The layer: its weights, two layers' records and states (the fold takes a stack; the second is the
// one under test) and the inputs of a call.
struct Layer {
    Case c;
    std::vector<std::int32_t> valid, chain, places, slot;
    Bf16 projected, z;
    std::vector<float> g, beta;
    DeviceBuffer weight, norm, z_d, g_d, beta_d, valid_d, chain_d, places_d, slot_d;
    DeviceBuffer record_storage, state_storage;
    GdnReplayRecords records;
    std::unique_ptr<LinearAttentionStatePool> states;

    Layer(const Case& c_, std::uint32_t seed) : c(c_) {
        draw(seed, 0);
        for (std::int32_t b = 0; b < c.batch; ++b) slot.push_back(c.batch - 1 - b);
        weight   = to_device(random_bf16(std::size_t(c.channels()) * 4, seed + 4, -1.0F, 1.0F));
        norm     = to_device(random_bf16(kDim, seed + 5, 0.5F, 1.5F));
        z_d      = to_device(z);
        g_d      = to_device(g);
        beta_d   = to_device(beta);
        valid_d  = to_device(valid);
        chain_d  = to_device(chain);
        places_d = to_device(places);
        slot_d   = to_device(slot);

        LayoutBuilder records_plan;
        const auto records_layout =
            plan_gdn_replay_records(records_plan, {.layers          = 2,
                                                   .record_capacity = c.batch,
                                                   .width           = c.width,
                                                   .conv_channels   = c.channels(),
                                                   .qk_heads        = c.qk_heads,
                                                   .value_heads     = c.value_heads,
                                                   .key_dim         = kDim,
                                                   .value_dim       = kDim});
        record_storage = DeviceBuffer(records_plan.finish(256));
        records        = GdnReplayRecords({record_storage.p, record_storage.bytes}, records_layout);

        LayoutBuilder states_plan;
        const auto states_layout =
            plan_linear_attention_state_pool(states_plan, {.layers          = 2,
                                                           .conv_channels   = c.channels(),
                                                           .conv_width      = 3,
                                                           .value_heads     = c.value_heads,
                                                           .value_head_dim  = kDim,
                                                           .key_head_dim    = kDim,
                                                           .slot_count      = 2 * c.batch,
                                                           .recurrent_dtype = c.state});
        state_storage = DeviceBuffer(states_plan.finish(256));
        states        = std::make_unique<LinearAttentionStatePool>(
            DeviceSpan{state_storage.p, state_storage.bytes}, states_layout);
        // Small numbers in every place of any type.
        const Bf16 noise = random_bf16(state_storage.bytes / 2, seed + 6, -0.03F, 0.03F);
        state_storage.copy_from_host(noise.data(), noise.size() * 2);
    }

    // The inputs of a call; `shift` changes the rows' lengths.
    void draw(std::uint32_t seed, std::int32_t shift) {
        valid.clear();
        chain.clear();
        places.assign(columns(), -99999999);
        for (std::int32_t b = 0; b < c.batch; ++b) {
            const std::int32_t left = c.width > 16 ? 5 + 9 * shift : (3 * b + shift) % c.width;
            valid.push_back(c.dense ? c.width : c.width - left);
            chain.push_back(std::max(1, valid[b] - c.beside));
            for (std::int32_t t = 0; t < valid[b]; ++t) {
                places[at(b, t)] = 1000 * b + (t < chain[b] ? t : 1 + (7 * t + b) % chain[b]);
            }
        }
        const std::size_t heads = c.value_heads;
        projected               = random_bf16(columns() * c.channels(), seed, -2.0F, 2.0F);
        z                       = random_bf16(columns() * heads * kDim, seed + 1, -3.0F, 3.0F);
        g                       = random_f32(columns() * heads, seed + 2, -1.5F, -0.02F);
        beta                    = random_f32(columns() * heads, seed + 3, 0.02F, 0.98F);
    }

    // Other inputs at the addresses of these.
    void redraw(std::uint32_t seed, std::int32_t shift) {
        draw(seed, shift);
        const auto put = [](DeviceBuffer& to, const auto& from) {
            to.copy_from_host(from.data(), from.size() * sizeof(from[0]));
        };
        put(z_d, z);
        put(g_d, g);
        put(beta_d, beta);
        put(valid_d, valid);
        put(chain_d, chain);
        put(places_d, places);
    }

    [[nodiscard]] std::size_t columns() const {
        return static_cast<std::size_t>(c.width) * c.batch;
    }

    [[nodiscard]] std::size_t at(std::int32_t row, std::int32_t column) const {
        return static_cast<std::size_t>(row) * c.width + column;
    }

    // The columns of the text a column ends: the chain's up to its parent, and itself.
    [[nodiscard]] std::vector<std::int32_t> text(std::int32_t row, std::int32_t column) const {
        std::vector<std::int32_t> out;
        const std::int32_t place =
            column < chain[row] ? column : places[at(row, column)] - places[at(row, 0)];
        for (std::int32_t t = 0; t < place; ++t) out.push_back(t);
        out.push_back(column);
        return out;
    }

    [[nodiscard]] Tensor heads(const DeviceBuffer& b, std::int32_t count) const {
        return {b.p, DType::BF16, {kDim, count, c.width, c.batch}};
    }

    [[nodiscard]] Tensor control(const DeviceBuffer& b) const {
        return {b.p, DType::FP32, {c.value_heads, c.width, c.batch}};
    }

    [[nodiscard]] ops::GdnSideColumns sides() const {
        return {Tensor(places_d.p, DType::I32, {c.width, c.batch}),
                Tensor(chain_d.p, DType::I32, {c.batch})};
    }
};

// A call's own memory and its output.
struct Call {
    DeviceBuffer q, k, v, raw, out;
    ops::GdnMixRecord record;

    // Every record of the layer unwritten but its projected rows.
    Call(Layer& l, const ops::GdnSideColumns* sides)
        : q(l.columns() * l.c.qk_heads * kDim * 2), k(q.bytes),
          v(l.columns() * l.c.value_heads * kDim * 2), raw(v.bytes), out(v.bytes) {
        for (DeviceBuffer* b : {&q, &k, &v, &raw, &out, &l.record_storage}) b->fill(0xff);
        const Case& c                = l.c;
        const GdnReplayRecordLayer r = l.records.layer(1, c.batch);
        CUDA_CHECK(cudaMemcpy(r.conv.data, l.projected.data(), l.projected.size() * 2,
                              cudaMemcpyHostToDevice));
        const auto states  = l.states->layer_view(1);
        record.projected   = r.conv;
        record.conv_weight = Tensor(l.weight.p, DType::BF16, {c.channels(), 4});
        record.conv_states = states.conv;
        record.g           = l.control(l.g_d);
        record.beta        = l.control(l.beta_d);
        record.ssm_states  = states.recurrent;
        if (!c.dense) record.valid_columns = Tensor(l.valid_d.p, DType::I32, {c.batch});
        record.initial_state_slots = Tensor(l.slot_d.p, DType::I32, {c.batch});
        record.sides               = sides;
        record.norm                = Tensor(l.norm.p, DType::BF16, {kDim});
        record.gate                = l.heads(l.z_d, c.value_heads);
        record.scale               = kScale;
        record.eps                 = kEps;
        record.groups              = c.groups;
        record.activation          = c.gate;
        record.key_record          = r.key;
        record.value_record        = r.value;
        record.gate_record         = r.gate;
        record.out                 = l.heads(out, c.value_heads);
        record.query               = l.heads(q, c.qk_heads);
        record.key                 = l.heads(k, c.qk_heads);
        record.value               = l.heads(v, c.value_heads);
        record.recurrent           = l.heads(raw, c.value_heads);
    }
};

// A text through the prefill's three ops, from the row's state.
struct TextRun {
    Bf16 key, value, out;                     // of its last column
    std::vector<std::uint8_t> state, history; // after it

    TextRun(const Layer& l, std::int32_t row, const std::vector<std::int32_t>& text) {
        const Case& c           = l.c;
        const auto length       = static_cast<std::int32_t>(text.size());
        const std::size_t first = l.at(row, 0), channels = c.channels(), last = text.size() - 1,
                          qk     = static_cast<std::size_t>(c.qk_heads) * kDim,
                          values = static_cast<std::size_t>(c.value_heads) * kDim;
        const DeviceBuffer x     = to_device(gather(l.projected, first, text, channels)),
                           z     = to_device(gather(l.z, first, text, values)),
                           g     = to_device(gather(l.g, first, text, c.value_heads)),
                           b     = to_device(gather(l.beta, first, text, c.value_heads));
        const Tensor conv_state  = l.states->conv_slot(1, l.slot[row]),
                     state_in    = l.states->recurrent_slot(1, l.slot[row]);
        DeviceBuffer convolved(x.bytes), after(conv_state.bytes()), left(state_in.bytes()),
            raw(z.bytes), normed(z.bytes);
        Tensor convolved_t(convolved.p, DType::BF16, {c.channels(), length}),
            after_t(after.p, DType::BF16, {c.channels(), 3}),
            left_t(left.p, c.state, {kDim, kDim, c.value_heads}),
            raw_t(raw.p, DType::BF16, {kDim, c.value_heads, length}),
            normed_t(normed.p, DType::BF16, {kDim, c.value_heads, length});
        ops::causal_conv1d_silu(Tensor(x.p, DType::BF16, {c.channels(), length}),
                                Tensor(l.weight.p, DType::BF16, {c.channels(), 4}), conv_state,
                                after_t, convolved_t, nullptr);
        cuda_synchronize();
        // The rows of q, k and v of each column, one after another, as the recurrence takes them.
        const Bf16 rows = from_device<std::uint16_t>(convolved, text.size() * channels);
        Bf16 q, k, v;
        for (std::size_t t = 0; t < text.size(); ++t) {
            const auto column = rows.begin() + static_cast<std::ptrdiff_t>(t * channels);
            const auto keys   = column + static_cast<std::ptrdiff_t>(qk),
                       held   = keys + static_cast<std::ptrdiff_t>(qk);
            q.insert(q.end(), column, keys);
            k.insert(k.end(), keys, held);
            v.insert(v.end(), held, held + static_cast<std::ptrdiff_t>(values));
        }
        const DeviceBuffer q_d = to_device(q), k_d = to_device(k), v_d = to_device(v);
        WorkspaceArena workspace(256);
        const ops::ScopedInvariantRoutes a_token_at_a_time;
        ops::gated_delta_net(Tensor(q_d.p, DType::BF16, {kDim, c.qk_heads, length}),
                             Tensor(k_d.p, DType::BF16, {kDim, c.qk_heads, length}),
                             Tensor(v_d.p, DType::BF16, {kDim, c.value_heads, length}),
                             Tensor(g.p, DType::FP32, {c.value_heads, length}),
                             Tensor(b.p, DType::FP32, {c.value_heads, length}), kScale, true,
                             workspace, state_in, left_t, raw_t, execution());
        norm_rows(c, raw_t, Tensor(l.norm.p, DType::BF16, {kDim}),
                  Tensor(z.p, DType::BF16, {kDim, c.value_heads, length}), normed_t);
        cuda_synchronize();
        const auto tail = [&](const Bf16& all, std::size_t size) {
            return Bf16(all.begin() + static_cast<std::ptrdiff_t>(last * size), all.end());
        };
        key     = tail(k, qk);
        value   = tail(v, values);
        out     = tail(from_device<std::uint16_t>(normed, text.size() * values), values);
        state   = from_device<std::uint8_t>(left, left.bytes);
        history = from_device<std::uint8_t>(after, after.bytes);
    }
};

// What the call left of a column against its text's, and the fold up to it.
void check_column(Layer& l, const Call& call, std::int32_t row, std::int32_t column,
                  const Bf16& out, const Bf16& keys, const Bf16& values,
                  const std::vector<float>& gates) {
    const Case& c = l.c;
    const std::string where =
        c.name() + " row " + std::to_string(row) + " column " + std::to_string(column);
    const std::size_t here = l.at(row, column), qk = static_cast<std::size_t>(c.qk_heads) * kDim,
                      vals = static_cast<std::size_t>(c.value_heads) * kDim;
    const auto text        = l.text(row, column);
    const TextRun want(l, row, text);
    check(same_column(out, here, want.out, 0, vals), where + ": the output is not its text's");
    check(same_column(keys, here, want.key, 0, qk), where + ": the key record");
    check(same_column(values, here, want.value, 0, vals), where + ": the value record");
    for (std::int32_t h = 0; h < c.value_heads; ++h) {
        const std::size_t gate = here * c.value_heads + h;
        check(gates[2 * gate] == l.g[gate] && gates[2 * gate + 1] == l.beta[gate],
              where + ": the gate record");
    }

    std::vector<ops::GdnReplayFoldRow> rows;
    for (std::int32_t b = 0; b <= row; ++b) rows.push_back({l.slot[b], c.batch + b, 0});
    rows[row].commit_columns = static_cast<std::int32_t>(text.size());
    rows[row].last_column    = column < l.chain[row] ? 0 : column;
    ops::GdnReplayFoldPlan(l.records, l.states->all_layers_view()).execute(rows, nullptr);
    cuda_synchronize();
    const Tensor state   = l.states->recurrent_slot(1, c.batch + row),
                 history = l.states->conv_slot(1, c.batch + row);
    check(from_device<std::uint8_t>(state.data, state.bytes()) == want.state,
          where + ": the folded state is not its text's");
    check(from_device<std::uint8_t>(history.data, history.bytes()) == want.history,
          where + ": the folded history is not its text's");
}

void compare(const Case& c, std::uint32_t seed) {
    Layer l(c, seed);
    const ops::GdnSideColumns sides = l.sides();
    const auto* const beside        = c.beside > 0 ? &sides : nullptr;
    const std::size_t qk            = l.columns() * c.qk_heads * kDim,
                      vals          = l.columns() * c.value_heads * kDim;
    DeviceArena paged(256);
    DeviceBuffer foreign(256);
    DeviceArena bare(DeviceSpan{foreign.p, foreign.bytes});
    // Twice on the page, whose counters a call leaves as it found them; the last run is folded.
    Bf16 out;
    for (DeviceArena* arena : {&bare, &paged, &paged}) {
        const Call call(l, beside);
        ops::gated_delta_net_mix_record(call.record, *arena, nullptr);
        cuda_synchronize();
        const Bf16 got = from_device<std::uint16_t>(call.out, vals);
        check(out.empty() || got == out, c.name() + ": the calls differ");
        out = got;
        if (arena == &bare) continue;
        const auto counters = from_device<int>(paged.ticket_page(), kArenaTicketInts);
        check(std::all_of(counters.begin(), counters.end(), [](int n) { return n == 0; }),
              c.name() + " leaves a counter behind");
    }

    const Call call(l, beside);
    ops::gated_delta_net_mix_record(call.record, paged, nullptr);
    // What the norm makes of nothing, for the columns past the valid ones.
    DeviceBuffer nothing(vals * 2), empty(vals * 2);
    nothing.fill(0);
    Tensor empty_t = l.heads(empty, c.value_heads);
    norm_rows(c, l.heads(nothing, c.value_heads), Tensor(l.norm.p, DType::BF16, {kDim}),
              l.heads(l.z_d, c.value_heads), empty_t);
    cuda_synchronize();
    const Bf16 none   = from_device<std::uint16_t>(empty, vals),
               keys   = from_device<std::uint16_t>(call.record.key_record.data, qk),
               values = from_device<std::uint16_t>(call.record.value_record.data, vals);
    const auto gates =
        from_device<float>(call.record.gate_record.data, l.columns() * c.value_heads * 2);
    const Bf16 gate_bits =
        from_device<std::uint16_t>(call.record.gate_record.data, l.columns() * c.value_heads * 4);
    for (std::int32_t b = 0; b < c.batch; ++b) {
        for (std::int32_t t = 0; t < l.valid[b]; ++t) {
            check_column(l, call, b, t, out, keys, values, gates);
        }
        for (std::int32_t t = l.valid[b]; t < c.width; ++t) {
            const std::string where = c.name() + " row " + std::to_string(b) + " past its columns";
            const std::size_t here = l.at(b, t), heads = c.value_heads, size = heads * kDim;
            check(same_column(out, here, none, here, size), where + ": the output");
            const auto unwritten = [&](const Bf16& record, std::size_t column) {
                const auto first = record.begin() + static_cast<std::ptrdiff_t>(here * column);
                return std::all_of(first, first + static_cast<std::ptrdiff_t>(column),
                                   [](std::uint16_t v) { return v == kUnwritten; });
            };
            check(unwritten(values, size), where + ": the value record is written");
            check(unwritten(keys, static_cast<std::size_t>(c.qk_heads) * kDim),
                  where + ": the key record is written");
            check(unwritten(gate_bits, heads * 4), where + ": the gate record is written");
        }
    }
}

// The projection before a call, on RTX 50 one the call starts beside.
struct Projection {
    static constexpr std::int32_t kHidden = 4096;

    std::int32_t channels, columns;
    DeviceBuffer x, matrix, scratch;
    Weight weight{};

    explicit Projection(const Case& c)
        : channels(c.channels()), columns(c.width * c.batch),
          x(static_cast<std::size_t>(columns) * kHidden * 2),
          matrix(to_device(
              random_bf16(static_cast<std::size_t>(channels) * kHidden, 5U, -0.04F, 0.04F))),
          scratch(std::max<std::size_t>(
              256, ops::linear_workspace_capacity_bytes(QType::BF16, channels, kHidden, kPolicy,
                                                        columns, columns))) {
        weight.qtype  = QType::BF16;
        weight.layout = QuantLayout::Contiguous;
        weight.qdata = weight.payload = matrix.p;
        weight.payload_bytes          = matrix.bytes;
        weight.ndim                   = 2;
        weight.n = weight.shape[0] = weight.padded_shape[0] = channels;
        weight.k = weight.shape[1] = weight.padded_shape[1] = kHidden;
    }

    void redraw(std::uint32_t seed) {
        const Bf16 numbers = random_bf16(x.bytes / 2, seed, -1.0F, 1.0F);
        x.copy_from_host(numbers.data(), x.bytes);
    }

    // Whether the next kernel on the stream may start beside it.
    bool write(const Tensor& projected, cudaStream_t stream) {
        Tensor out(projected.data, DType::BF16, {channels, columns});
        WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
        return ops::linear_release_next(Tensor(x.p, DType::BF16, {kHidden, columns}), weight, out,
                                        kPolicy, workspace, stream);
    }

private:
    static constexpr ops::LinearPolicy kPolicy = ops::LinearPolicy::A16Only;
};

// All a call writes for good: its output and, among the layer's records, the rows it was given.
std::pair<Bf16, Bf16> written_by(const Layer& l, const Call& call) {
    return {from_device<std::uint16_t>(call.out, call.out.bytes / 2),
            from_device<std::uint16_t>(l.record_storage, l.record_storage.bytes / 2)};
}

// The call in a graph behind its projection: a replay gives the bytes of a call that finds the rows
// written, for the inputs and row lengths at the captured addresses then, and leaves the counters
// at zero.
void replay(const Case& c, std::uint32_t seed) {
    Layer l(c, seed);
    const ops::GdnSideColumns sides = l.sides();
    Call call(l, c.beside > 0 ? &sides : nullptr);
    const Tensor& rows = call.record.projected;
    Projection projection(c);
    DeviceArena paged(256);
    cudaStream_t stream  = nullptr;
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const bool beside = projection.write(rows, stream);
    ops::gated_delta_net_mix_record(call.record, paged, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    const bool wide = l.columns() > 32; // its projection's route lets nothing start beside it
    check(beside || wide || !current_device_class().features.pdl,
          c.name() + ": nothing starts beside the projection");
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    const auto forget = [&] { // the rows before the call too
        call.out.fill(0xff);
        l.record_storage.fill(0xff);
        cuda_synchronize();
    };
    for (int pass = 1; pass <= 4; ++pass) {
        const std::string where = c.name() + " replay " + std::to_string(pass);
        l.redraw(seed + 100U * static_cast<std::uint32_t>(pass), pass);
        projection.redraw(seed + 100U * static_cast<std::uint32_t>(pass) + 50U);
        forget();
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto replayed = written_by(l, call);
        const auto counters = from_device<int>(paged.ticket_page(), kArenaTicketInts);
        check(std::all_of(counters.begin(), counters.end(), [](int n) { return n == 0; }),
              where + " leaves a counter behind");
        forget();
        (void)projection.write(rows, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        ops::gated_delta_net_mix_record(call.record, paged, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check(replayed == written_by(l, call), where + " differs from the call");
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// Rounds whose folds are left to the next call (GdnOwedFolds) beside rounds folded at once: the
// outputs, records, states and histories are the same bytes after every one. The last round's are
// settled. Rows that accept nothing, a side column, several places and a slot that owes nothing.
void owed(const Case& c, std::uint32_t seed) {
    constexpr std::int32_t kMost = 8, kPlaces = 8;
    Layer now(c, seed), later(c, seed);
    LayoutBuilder plan;
    const auto layout = plan_gdn_owed_records(plan,
                                              {.layers          = 2,
                                               .record_capacity = kPlaces,
                                               .width           = kMost,
                                               .conv_channels   = c.channels(),
                                               .qk_heads        = c.qk_heads,
                                               .value_heads     = c.value_heads,
                                               .key_dim         = kDim,
                                               .value_dim       = kDim},
                                              2 * c.batch);
    DeviceBuffer storage(plan.finish(256));
    storage.fill(0xff);
    ops::GdnOwedFolds folds({storage.p, storage.bytes}, layout, later.states->all_layers_view(),
                            nullptr);
    const ops::GdnOwedLayer owes = folds.layer(1);
    const ops::GdnReplayFoldPlan at_once(now.records, now.states->all_layers_view());
    DeviceArena paged(256);
    const auto same_states = [&](const std::string& where) {
        cuda_synchronize();
        for (const std::int32_t slot : now.slot) {
            const auto bytes = [&](const Layer& l, bool history) {
                const Tensor t =
                    history ? l.states->conv_slot(1, slot) : l.states->recurrent_slot(1, slot);
                return from_device<std::uint8_t>(t.data, t.bytes());
            };
            check(bytes(now, false) == bytes(later, false), where + ": the state");
            check(bytes(now, true) == bytes(later, true), where + ": the history");
        }
    };
    constexpr int kRounds = 4;
    for (int round = 0; round < kRounds; ++round) {
        const std::string where = c.name() + " owed, round " + std::to_string(round);
        if (round > 0) {
            for (Layer* l : {&now, &later}) { l->redraw(seed + 50U * round, round); }
        }
        const ops::GdnSideColumns sides[] = {now.sides(), later.sides()};
        const Call a(now, c.beside > 0 ? &sides[0] : nullptr);
        Call b(later, c.beside > 0 ? &sides[1] : nullptr);
        b.record.owed = &owes;
        for (const std::int32_t slot : later.slot) { folds.prepare(slot, nullptr); }
        ops::gated_delta_net_mix_record(a.record, paged, nullptr);
        ops::gated_delta_net_mix_record(b.record, paged, nullptr);
        for (const std::int32_t slot : later.slot) { folds.folded(slot); }
        cuda_synchronize();
        check(written_by(now, a) == written_by(later, b), where + ": what the call writes");
        // Before the folds of this round every state is whole.
        for (const std::int32_t slot : now.slot) {
            const Tensor x = now.states->recurrent_slot(1, slot),
                         y = later.states->recurrent_slot(1, slot);
            check(from_device<std::uint8_t>(x.data, x.bytes()) ==
                      from_device<std::uint8_t>(y.data, y.bytes()),
                  where + ": the state after the call");
        }

        std::vector<ops::GdnReplayFoldRow> rows;
        std::vector<std::int32_t> places;
        for (std::int32_t row = 0; row < c.batch; ++row) {
            ops::GdnReplayFoldRow fold{now.slot[row], now.slot[row], 0};
            const std::int32_t last = now.valid[row] - 1;
            const auto side         = static_cast<std::int32_t>(now.text(row, last).size());
            if (last >= now.chain[row] && side >= 2 && side <= kMost && (row + round) % 2 == 0) {
                fold.commit_columns = side;
                fold.last_column    = last;
            } else if ((row + round) % 4 != 3) {
                fold.commit_columns =
                    std::min({1 + (row + 2 * round) % kMost, now.chain[row], kMost});
            }
            rows.push_back(fold);
            places.push_back((row + 3 * round) % kPlaces);
        }
        at_once.execute(rows, nullptr);
        folds.owe(later.records, rows, places, nullptr);
        if (round + 1 == kRounds || round == 1) { // one goes on from whole states
            for (const std::int32_t slot : later.slot) { folds.settle(slot, nullptr); }
            same_states(where);
        }
    }
}

void check_refusals() {
    Layer l({16, 32, 4, 2, 16, DType::FP32, 0, false}, 9000U);
    const Call call(l, nullptr);
    const ops::GdnSideColumns sides = l.sides();
    DeviceArena arena(256);
    const auto refused = [&](const std::string& what,
                             const std::function<void(ops::GdnMixRecord&)>& change) {
        ops::GdnMixRecord record = call.record;
        change(record);
        bool threw = false;
        try {
            ops::gated_delta_net_mix_record(record, arena, nullptr);
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "accepted " + what);
    };
    refused("groups that do not divide the heads", [](auto& r) { r.groups = 5; });
    refused("an epsilon of 0", [](auto& r) { r.eps = 0.0F; });
    refused("a scale of 1", [](auto& r) { r.scale = 1.0F; });
    refused("an I32 state", [](auto& r) { r.ssm_states.dtype = DType::I32; });
    refused("an output on the gate", [](auto& r) { r.out.data = r.gate.data; });
    refused("scratch on the projected rows", [](auto& r) { r.query.data = r.projected.data; });
    refused("a record of other heads", [](auto& r) { r.key_record.ne[1] = 8; });
    refused("side columns without the rows' lengths", [&](auto& r) {
        r.sides         = &sides;
        r.valid_columns = Tensor{};
    });
    Layer wide({16, 32, 17, 1, 16, DType::FP32, 0, false}, 9010U);
    const Call one(wide, nullptr);
    refused("two rows of 17 columns", [&](auto& r) {
        r                           = one.record;
        r.initial_state_slots.ne[0] = r.valid_columns.ne[0] = 2;
        for (Tensor* t : {&r.projected, &r.g, &r.beta}) { t->ne[2] = 2; }
        for (Tensor* t : {&r.gate, &r.key_record, &r.value_record, &r.gate_record, &r.out, &r.query,
                          &r.key, &r.value, &r.recurrent}) {
            t->ne[3] = 2;
        }
    });
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const auto f32 = DType::FP32, f16 = DType::FP16, b16 = DType::BF16;
    std::uint32_t seed = 7300U;
    for (const std::int32_t width : {2, 3, 5, 8, 9, 13, 16}) {
        compare({16, 48, width, 1, 16, f32, 0, true}, seed += 10);
        compare({16, 32, width, 3, 0, f16, 0, false}, seed += 10);
        compare({16, 48, width, 2, 16, b16, 0, false}, seed += 10);
        compare({16, 48, width, 2, 16, f32, width / 2, false}, seed += 10);
        compare({16, 32, width, 1, 0, f16, 1, false}, seed += 10);
    }
    compare({16, 32, 8, 8, 0, f32, 0, false}, seed += 10);
    compare({16, 48, 16, 8, 16, f32, 3, false}, seed += 10);
    compare({16, 32, 7, 1, 16, f32, 0, true, ops::GateActivation::Sigmoid}, seed += 10);
    // Several waves of value CTAs, short chains, sides and repeated ticket reuse.
    compare({16, 32, 3, 8, 0, f16, 0, false, ops::GateActivation::Sigmoid}, seed += 10);
    compare({16, 48, 4, 8, 16, f16, 3, false}, seed += 10);
    replay({16, 48, 11, 8, 16, f16, 5, false}, seed += 1000);
    replay({16, 32, 12, 8, 0, f16, 0, false}, seed += 1000);
    // One row's copy alone.
    for (const std::int32_t width : {17, 32, 64}) {
        compare({16, 48, width, 1, 16, f32, 0, true}, seed += 10);
        compare({16, 48, width, 1, 16, b16, 0, false}, seed += 10);
        compare({16, 32, width, 1, 0, f16, 3, false}, seed += 10);
    }
    replay({16, 48, 2, 4, 16, f32, 0, false}, seed += 1000);
    replay({16, 32, 9, 3, 0, f16, 0, false}, seed += 1000);
    replay({16, 48, 16, 2, 16, f32, 4, false}, seed += 1000);
    replay({16, 48, 64, 1, 16, b16, 3, false}, seed += 1000);
    // Side columns on both sides of the warp boundary, including the
    // case where many children share one parent.
    compare({16, 32, 12, 4, 0, f16, 7, false}, seed += 10);
    compare({16, 48, 39, 1, 16, b16, 33, false, ops::GateActivation::Sigmoid}, seed += 10);
    compare({16, 32, 31, 1, 16, f32, 5, false}, seed += 1000);
    replay({16, 48, 48, 1, 16, b16, 7, false}, seed += 1000);
    // Short sigmoid normalization starts at 128 reader groups. Cover both
    // sides of the threshold, an odd width, distinct Q/K sharing ratios,
    // a gated norm with output groups, and replays on the arena ticket page.
    compare({16, 32, 3, 3, 0, f16, 0, false}, seed += 10);
    compare({16, 32, 3, 4, 0, f16, 0, false, ops::GateActivation::Sigmoid}, seed += 10);
    compare({16, 48, 2, 4, 16, f16, 0, true}, seed += 10);
    compare({16, 32, 3, 6, 0, f16, 0, false}, seed += 10);
    compare({16, 32, 3, 6, 0, f16, 0, false, ops::GateActivation::Sigmoid}, seed += 10);
    compare({16, 48, 4, 4, 16, f16, 0, false}, seed += 10);
    compare({16, 32, 5, 4, 0, f16, 0, false}, seed += 10);
    replay({16, 32, 3, 4, 0, f16, 0, false, ops::GateActivation::Sigmoid}, seed += 1000);
    replay({16, 32, 3, 8, 0, f16, 0, false, ops::GateActivation::Sigmoid}, seed += 1000);
    replay({16, 48, 4, 4, 16, f16, 0, false}, seed += 1000);
    // Deeper grids stay packed even at short widths.
    compare({16, 48, 2, 8, 16, f16, 0, false}, seed += 10);
    replay({16, 48, 3, 8, 0, f16, 0, false, ops::GateActivation::Sigmoid}, seed += 1000);
    // Each batch doubles the grid, so a device with 32 to 256 SMs sees a
    // half to full wave of complete heads. Exercise the longest admitted
    // chain and replay a tiled sigmoid output behind its input producer.
    for (const int batch : {1, 2, 4}) {
        compare({16, 32, 8, batch, 16, f16, 0, false}, seed += 10);
        replay({16, 32, 4, batch, 16, f16, 0, false, ops::GateActivation::Sigmoid}, seed += 1000);
    }
    for (const DType state : {f16, b16, f32}) {
        owed({16, 48, 3, 8, 16, state, 0, false}, seed += 1000);
        owed({16, 32, 8, 2, 0, state, 3, false}, seed += 1000);
        owed({16, 48, 14, 1, 16, state, 0, true, ops::GateActivation::Sigmoid}, seed += 1000);
    }
    owed({16, 32, 4, 8, 0, f16, 1, false}, seed += 1000);
    owed({16, 32, 13, 4, 0, f16, 7, false}, seed += 1000);   // parents in one word a lane
    owed({16, 48, 40, 1, 16, f16, 34, false}, seed += 1000); // in two
    check_refusals();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " gated delta net mix record\n";
    return failures == 0 ? 0 : 1;
}
