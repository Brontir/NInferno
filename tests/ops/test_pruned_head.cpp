// ops::pruned_head against the whole head: every logit it computes has the bits of ops::linear's,
// and the rows it leaves out are none that greedy or sampled tokens are taken from.
#include "core/weight_walk.h"
#include "ninferno/ops/argmax.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/logit_softcap.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/pruned_head.h"
#include "ninferno/ops/sampling.h"
#include "ops/direct_bf16_weight.h"
#include "ops/generic/generic_gemm.h"
#include "ops/op_tester.h"
#include "ops/pruned_head/pruned_head_launch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
namespace generic = ninferno::ops::detail::generic;

namespace {

using Bits = std::vector<std::uint16_t>;

constexpr std::uint16_t kLeftOut = 0xff7f; // the lowest finite BF16
constexpr int kRows              = 32840;  // no whole number of the kernels' tiles
constexpr int kDomain            = 32771;  // rows above it are never read
// Eighteen groups of 64 cover a group of four steps per warp on the wide
// copy, then a tail step in two of the four warps. Keep the BF16 head eligible.
// The second width is an odd number of groups, as gpt-oss's 2,880: the copy's rows are padded.
constexpr int kWidths[] = {1152, 1216};
int kWidth              = kWidths[0];
static_assert(kRows % 8 == 0 && kWidths[0] % 128 == 0 && kWidths[1] % 128 == 64);

Bits normal_values(std::size_t count, std::uint32_t seed, float scale) {
    std::mt19937 random(seed);
    std::normal_distribution<float> normal(0.0F, scale);
    Bits out(count);
    for (auto& v : out) { v = f32_to_bf16(normal(random)); }
    return out;
}

struct Head {
    Bits bits;
    const int rows = static_cast<int>(bits.size() / kWidth);
    DeviceBuffer device{static_cast<std::size_t>(rows) * kWidth * 2};
    DeviceBuffer storage{ops::head_bound_bytes(rows, kWidth).total()};
    Weight weight;
    ops::HeadBound bound;

    explicit Head(Bits values) : bits(std::move(values)) { make(); }

    void make() {
        device.copy_from_host(bits.data(), device.bytes);
        direct_bf16_weight::HostWeight host{.n = rows, .k = kWidth, .bits = bits};
        weight = host.device_weight(device.p);
        bound  = ops::head_bound_view(rows, kWidth, {storage.p, storage.bytes});
        ops::fill_head_bound(weight, bound, nullptr);
        cuda_synchronize();
    }

    std::uint16_t* row(int r) { return bits.data() + static_cast<std::size_t>(r) * kWidth; }
};

Bits full_logits(const Head& head, const Bits& hidden, std::optional<generic::Route> route = {}) {
    const int columns = static_cast<int>(hidden.size() / kWidth);
    DeviceBuffer x    = to_device(hidden);
    DeviceBuffer out(static_cast<std::size_t>(head.rows) * columns * 2);
    Tensor tx(x.p, DType::BF16, {kWidth, columns});
    Tensor tout(out.p, DType::BF16, {head.rows, columns});
    WorkspaceArena workspace(1 << 20);
    if (route) {
        generic::Call call;
        call.x               = &tx;
        call.weight          = &head.weight;
        call.rows            = head.rows;
        call.out[0]          = &tout;
        call.segment_rows[0] = head.rows;
        generic::run_route(*route, call, &workspace, nullptr);
    } else {
        ops::linear(tx, head.weight, tout, ops::LinearPolicy::A16Only, workspace, nullptr);
    }
    cuda_synchronize();
    return from_device<std::uint16_t>(out, static_cast<std::size_t>(head.rows) * columns);
}

// All rows in the order pruned_head() sums them in: ops::linear's, or past 16 columns, where it may
// take eight warps in place of one (head_order), the register-MMA schedule's with that order.
Bits own_logits(const Head& head, const Bits& hidden) {
    const int columns = static_cast<int>(hidden.size() / kWidth);
    const WorkspaceArena workspace(1 << 20);
    const auto order = ops::detail::head_order(head.weight, columns, workspace);
    if (columns <= 16 || !order || ops::invariant_routes_active()) {
        return full_logits(head, hidden);
    }
    for (int index = 0; index < generic::rmma_schedule_count(); ++index) {
        const generic::Route route{generic::Family::RegisterMma, static_cast<std::uint8_t>(index)};
        const auto schedule = generic::rmma_schedule_info(index);
        if (schedule.warps_k == order->k_warps && schedule.cluster == order->ranks &&
            generic::rmma_schedule_launchable(index) &&
            generic::route_admits(route, head.weight, ops::LinearPolicy::A16Only)) {
            return full_logits(head, hidden, route);
        }
    }
    return full_logits(head, hidden);
}

struct Reading {
    std::vector<ops::SamplingConfig> lanes; // empty: greedy
    int lane_columns = 1;
    std::vector<int> ids;
    float softcap = 0.0F;
    std::vector<TokenId> suppressed;
    int domain = kDomain;
};

Bits pruned_logits(const Head& head, const Bits& hidden, const Reading& reading,
                   std::optional<ops::detail::SumOrder> order = {}, bool fresh = true,
                   std::optional<ops::HeadCopyTile> copy = {}) {
    const int columns = static_cast<int>(hidden.size() / kWidth);
    DeviceBuffer x    = to_device(hidden);
    DeviceBuffer out(static_cast<std::size_t>(head.rows) * columns * 2);
    Tensor tx(x.p, DType::BF16, {kWidth, columns});
    Tensor tout(out.p, DType::BF16, {head.rows, columns});
    std::vector<int> ids = reading.ids;
    ids.resize(columns, -1);
    DeviceBuffer device_ids = to_device_i32(ids);
    DeviceBuffer lanes(std::max<std::size_t>(1, reading.lanes.size()) *
                       sizeof(ops::SamplingConfig));
    if (!reading.lanes.empty()) {
        lanes.copy_from_host(reading.lanes.data(),
                             reading.lanes.size() * sizeof(ops::SamplingConfig));
    }
    ops::HeadReading read{.token_domain = reading.domain,
                          .configs      = reading.lanes.empty()
                                              ? nullptr
                                              : static_cast<const ops::SamplingConfig*>(lanes.p),
                          .lane_columns = reading.lane_columns,
                          .ids          = static_cast<const std::int32_t*>(device_ids.p),
                          .softcap      = reading.softcap};
    if (!read.suppress(reading.suppressed)) { return {}; }
    // The rounds to sit out are the bound's: a case starts with none.
    if (fresh) {
        cuda_check(cudaMemsetAsync(head.bound.scratch.data, 0, 2 * sizeof(std::int32_t), nullptr),
                   "rest");
    }
    WorkspaceArena workspace(1 << 20);
    if (order) {
        ops::detail::pruned_head_in_order(tx, head.weight, head.bound, tout, read, *order, nullptr,
                                          copy);
    } else if (!ops::pruned_head(tx, head.weight, head.bound, tout, read, workspace, nullptr)) {
        return {};
    }
    cuda_synchronize();
    return from_device<std::uint16_t>(out, static_cast<std::size_t>(head.rows) * columns);
}

// The rows of `logits` that hold a column's `count` largest `adjusted` values, ties by row.
std::vector<int> best_rows(const std::vector<float>& adjusted, int count) {
    std::vector<int> order(kDomain);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + count, order.end(), [&](int a, int b) {
        return adjusted[a] > adjusted[b] || (adjusted[a] == adjusted[b] && a < b);
    });
    order.resize(count);
    return order;
}

struct Outcome {
    int kept  = 0; // rows computed in column 0
    int wrong = 0;
};

// Every computed logit has the whole head's bits, a row is left out of all columns or of none, and
// of a column's best `count` rows, all of whose logits are numbers, none is left out.
Outcome compare(const Bits& full, const Bits& pruned, int count, int rows = kRows) {
    Outcome out;
    if (pruned.size() != full.size()) { return {.kept = 0, .wrong = 1}; }
    const int columns = static_cast<int>(full.size() / rows);
    for (int r = 0; r < rows; ++r) {
        const bool kept = pruned[r] != kLeftOut;
        out.kept += kept;
        for (int t = 0; t < columns; ++t) {
            const std::size_t at = static_cast<std::size_t>(t) * rows + r;
            if (kept ? pruned[at] != full[at] : pruned[at] != kLeftOut) { ++out.wrong; }
        }
    }
    for (int t = 0; t < columns; ++t) {
        std::vector<float> logits(kDomain);
        bool numbers = true;
        for (int r = 0; r < kDomain; ++r) {
            logits[r] = bf16_to_f32(full[static_cast<std::size_t>(t) * rows + r]);
            numbers   = numbers && !std::isnan(logits[r]);
        }
        if (!numbers) { continue; }
        for (const int r : best_rows(logits, count)) {
            out.wrong += pruned[static_cast<std::size_t>(t) * rows + r] !=
                         full[static_cast<std::size_t>(t) * rows + r];
        }
    }
    return out;
}

int report(const std::string& label, const Outcome& got, int least_kept, int most_kept) {
    const bool ok = got.wrong == 0 && got.kept >= least_kept && got.kept <= most_kept;
    if (!ok) {
        std::cerr << label << ": " << got.wrong << " wrong, " << got.kept << " rows kept of "
                  << least_kept << " to " << most_kept << '\n';
    }
    return ok ? 0 : 1;
}

// Columns near rows of the head, as hidden states are near their next token's. `alike`: they have
// most of the rest in common, as a round's do, so that few rows are among the best 64 of any;
// else every fifth is noise alone.
Bits near_rows(const Head& head, int columns, std::uint32_t seed, bool alike = false) {
    Bits out = normal_values(static_cast<std::size_t>(columns) * kWidth, seed, alike ? 0.2F : 1.0F);
    const Bits common = normal_values(kWidth, seed + 1, alike ? 1.0F : 0.0F);
    std::mt19937 random(seed);
    for (int t = 0; t < columns; ++t) {
        const int r       = static_cast<int>(random() % kDomain);
        const float scale = alike || t % 5 != 4 ? 20.0F : 0.0F;
        for (int i = 0; i < kWidth; ++i) {
            const float w = bf16_to_f32(head.bits[static_cast<std::size_t>(r) * kWidth + i]);
            auto& v       = out[static_cast<std::size_t>(t) * kWidth + i];
            v             = f32_to_bf16(bf16_to_f32(v) + bf16_to_f32(common[i]) + scale * w);
        }
    }
    return out;
}

ops::SamplingConfig lane(float temperature, int top_k) {
    ops::SamplingConfig out;
    out.temperature = temperature;
    out.top_k       = top_k;
    return out;
}

// Each order of sums a register-MMA schedule has, against that schedule itself.
int orders(const Head& head) {
    int failures = 0, tried = 0;
    for (int index = 0; index < generic::rmma_schedule_count(); ++index) {
        const generic::Route route{generic::Family::RegisterMma, static_cast<std::uint8_t>(index)};
        if (!generic::rmma_schedule_launchable(index) ||
            !generic::route_admits(route, head.weight, ops::LinearPolicy::A16Only)) {
            continue;
        }
        const auto schedule = generic::rmma_schedule_info(index);
        for (const int columns : {1, 7, 16, 31}) {
            const Bits hidden = near_rows(head, columns, 100 + columns);
            const Bits full   = full_logits(head, hidden, route);
            const Bits pruned = pruned_logits(
                head, hidden, {}, ops::detail::SumOrder{schedule.warps_k, schedule.cluster});
            failures +=
                report("order of " + generic::route_name(route) + " at " + std::to_string(columns),
                       compare(full, pruned, 1), 1, kRows / 2);
        }
        ++tried;
    }
    if (tried < 4) {
        std::cerr << "orders: only " << tried << " schedules\n";
        ++failures;
    }
    return failures;
}

// The copy in every form it has, at every number of columns: whichever a board takes, the rows it
// leaves out are none of the best, and the others have the head's bits.
int forms(const Head& head) {
    constexpr ops::HeadCopyTile kForms[] = {
        {8, 1, false}, {8, 2, false}, {4, 4, false}, {4, 4, true}, {2, 4, true}};
    int index = 0;
    while (!generic::rmma_schedule_launchable(index) ||
           !generic::route_admits({generic::Family::RegisterMma, static_cast<std::uint8_t>(index)},
                                  head.weight, ops::LinearPolicy::A16Only)) {
        ++index;
    }
    const generic::Route route{generic::Family::RegisterMma, static_cast<std::uint8_t>(index)};
    const auto schedule = generic::rmma_schedule_info(index);
    int failures        = 0;
    for (int columns = 1; columns <= ops::kPrunedHeadColumns; ++columns) {
        const Bits hidden = near_rows(head, columns, 200 + columns, true);
        const Bits full   = full_logits(head, hidden, route);
        const Reading reading{.lanes = std::vector<ops::SamplingConfig>(columns, lane(1.0F, 20))};
        for (const ops::HeadCopyTile& form : kForms) {
            // Whole turns run at any width; of the others each has its own.
            const int tiles = columns <= 8 ? 1 : columns <= 16 ? 2 : 4;
            if (!form.whole_turns && form.token_tiles != tiles) { continue; }
            const Bits pruned = pruned_logits(
                head, hidden, reading, ops::detail::SumOrder{schedule.warps_k, schedule.cluster},
                true, form);
            failures += report("copy by " + std::to_string(form.warps) + " warps" +
                                   (form.whole_turns ? ", whole turns, " : ", ") +
                                   std::to_string(columns) + " columns",
                               compare(full, pruned, 20, head.rows), 20, head.rows / 8 * 3);
        }
    }
    return failures;
}

// The form by the call and the board.
int form_rule() {
    using ops::head_copy_tile;
    using Tile      = ops::HeadCopyTile;
    const bool good = head_copy_tile(8, 1024, 4096, 7) == Tile{8, 1, false} &&
                      head_copy_tile(9, 1024, 4096, 7) == Tile{8, 2, false} &&
                      head_copy_tile(17, 1024, 4096, 7) == Tile{4, 4, true} &&
                      head_copy_tile(25, 1024, 4096, 7) == Tile{2, 4, true} &&
                      head_copy_tile(25, 1024, 2880, 7) == Tile{4, 4, true} &&
                      head_copy_tile(32, 1024, 4096, 4.4) == Tile{4, 4, true} &&
                      head_copy_tile(32, 1024, 4096, 0) == Tile{4, 4, true} &&
                      head_copy_tile(32, 1032, 4096, 7) == Tile{4, 4, false};
    if (!good) { std::cerr << "the form of the copy is another\n"; }
    return good ? 0 : 1;
}

// The op as served: its own order at every width, greedy and sampled columns. With `exact` the
// invariant profile, where that is ops::linear's at every width.
int widths(const Head& head, bool exact) {
    const ops::ScopedInvariantRoutes profile(exact);
    const int kFew     = head.rows / 8 * 3; // past them all rows are computed
    int failures       = 0;
    for (int columns = 1; columns <= ops::kPrunedHeadColumns; ++columns) {
        for (const bool alike : {false, true}) {
            const Bits hidden = near_rows(head, columns, columns, alike);
            const Bits full   = own_logits(head, hidden);
            for (const int count : {1, 20, 64}) {
                const Reading reading{.lanes = std::vector<ops::SamplingConfig>(
                                          columns, lane(count == 1 ? 0.0F : 1.0F, count))};
                const Bits pruned = pruned_logits(head, hidden, reading);
                if (pruned.empty()) {
                    std::cerr << "widths: no order for " << columns << " columns\n";
                    ++failures;
                    continue;
                }
                failures += report(
                    std::string(exact ? "exact, " : "") + std::to_string(columns) +
                        (alike ? " alike" : "") + " columns, best " + std::to_string(count),
                    compare(full, pruned, count, head.rows), count, alike ? kFew : head.rows);
            }
        }
    }
    const Bits wide = near_rows(head, ops::kPrunedHeadColumns + 1, 3);
    if (!pruned_logits(head, wide, {}).empty()) {
        std::cerr << "a call wider than kPrunedHeadColumns ran\n";
        ++failures;
    }
    return failures;
}

// Rows built against the bound: equal rows, huge ones, one far above all, values that are no
// number.
int adversaries() {
    int failures      = 0;
    const Bits plain  = normal_values(static_cast<std::size_t>(kRows) * kWidth, 7, 0.02F);
    const Bits hidden = [&] {
        Bits out(static_cast<std::size_t>(4) * kWidth);
        for (int t = 0; t < 4; ++t) {
            std::copy_n(plain.begin() + static_cast<std::ptrdiff_t>(10 + t) * kWidth, kWidth,
                        out.begin() + static_cast<std::ptrdiff_t>(t) * kWidth);
        }
        return out;
    }();
    const auto run = [&](const std::string& label, const Head& head, const Bits& x, int count,
                         int least, int most) {
        const Reading reading{.lanes = std::vector<ops::SamplingConfig>(
                                  x.size() / kWidth, lane(count == 1 ? 0.0F : 1.0F, count))};
        failures +=
            report(label, compare(full_logits(head, x), pruned_logits(head, x, reading), count),
                   least, most);
    };
    {
        // Only thread 255 has a positive turn. An unsigned comparison of the
        // original keys would set a negative bar and let all the other rows in.
        Bits weights(static_cast<std::size_t>(kRows) * kWidth);
        for (int r = 0; r < kRows; ++r) weights[r * kWidth] = f32_to_bf16(-1.0F);
        weights[(255 * 64 + 63) * kWidth] = f32_to_bf16(1.0F);
        Head head(weights);
        head.make();
        Bits x(kWidth);
        x[0] = f32_to_bf16(1.0F);
        run("greedy, last warp across zero", head, x, 1, 1, 1);
    }
    // Few logits above zero or none, the others below it and a hundredth apart: the best below zero
    // are those nearest to it, and a bar from others would keep every row. Values near each other
    // lie far apart, since sixteen rows in a row offer one of them.
    for (const int above : {0, 3}) {
        Bits weights(static_cast<std::size_t>(kRows) * kWidth);
        for (int r = 0; r < kRows; ++r) {
            const float below   = -0.5F - 0.01F * static_cast<float>(r * 7919 % kRows);
            weights[r * kWidth] = f32_to_bf16(r % 1000 == 500 && r < above * 1000 ? 1.0F : below);
        }
        Head head(weights);
        head.make();
        Bits x(kWidth);
        x[0] = f32_to_bf16(1.0F);
        // A partial first warp, its last slot and both sides of the second warp.
        for (const int count : {1, 2, 20, 31, 32, 33, 63, 64}) {
            run(std::to_string(above) + " above zero, best " + std::to_string(count), head, x,
                count, count, count + 100);
        }
    }
    {
        // A hundred rows equal to the best one, which come before and after it: all tie.
        Head head(plain);
        for (int i = 0; i < 100; ++i) {
            std::copy_n(head.row(10), kWidth, head.row(1 + 41 * i == 10 ? 2 : 1 + 41 * i));
        }
        head.make();
        run("equal rows", head, hidden, 1, 101, 140);
        run("equal rows, best 64", head, hidden, 64, 101, kRows);
        run("equal rows, best 20", head, hidden, 20, 101, kRows);
    }
    {
        Head head(plain);
        for (const int r : {0, 77, kDomain - 1}) {
            for (int i = 0; i < kWidth; ++i) {
                head.row(r)[i] = f32_to_bf16(bf16_to_f32(head.row(r)[i]) * 1.0e6F);
            }
        }
        head.make();
        run("huge rows", head, hidden, 1, 1, 40);
        run("huge rows, best 20", head, hidden, 20, 20, kRows);
    }
    {
        // One value of a row far above its others: the group's scale loses all of them.
        Head head(plain);
        for (int r = 0; r < kRows; r += 3) { head.row(r)[r % kWidth] = f32_to_bf16(5.0F); }
        head.make();
        run("outliers", head, hidden, 1, 1, kRows);
    }
    {
        Head head(plain);
        for (int i = 0; i < kWidth; ++i) {
            head.row(500)[i] = f32_to_bf16(30.0F * bf16_to_f32(plain[10 * kWidth + i]));
        }
        head.make();
        Bits x = hidden;
        x.resize(kWidth);
        run("a dominating row", head, x, 1, 1, 1);
    }
    {
        Head head(plain);
        head.row(900)[3] = 0x7fc0; // NaN
        head.row(901)[3] = 0x7f80; // inf
        head.make();
        run("rows of no number", head, hidden, 1, 2, 40);
        for (const std::uint16_t value : {0x7fc0, 0x7f80, 0xff80}) {
            Head clean(plain);
            Bits x        = hidden;
            x[kWidth + 5] = value;
            run("a column of no number", clean, x, 1, kRows, kRows);
        }
        Head clean(plain);
        run("a column of zeros", clean, Bits(kWidth, 0), 1, kRows, kRows);
    }
    return failures;
}

// A column along a row's own quantization error, where the bound has nothing to spare: the row's
// copy says about nothing of its logit |e| |h|. A row the copy holds well stands just below it.
// With errors a tenth smaller the best row is lost, so the case does test the bound.
int tight(std::uint32_t seed, float share, bool expect_loss) {
    constexpr int kVictim = 100, kRival = 2000;
    Head head(normal_values(static_cast<std::size_t>(kRows) * kWidth, seed, 0.0001F));
    const Bits victim = normal_values(kWidth, seed + 1, 0.02F);
    std::copy_n(victim.begin(), kWidth, head.row(kVictim));
    head.make();
    // The copy's values: its product with the unit columns.
    Bits unit(static_cast<std::size_t>(kWidth) * kWidth, 0);
    for (int i = 0; i < kWidth; ++i) {
        unit[static_cast<std::size_t>(i) * kWidth + i] = f32_to_bf16(1.0F);
    }
    DeviceBuffer x = to_device(unit);
    DeviceBuffer out(static_cast<std::size_t>(kRows) * kWidth * 2);
    Tensor tx(x.p, DType::BF16, {kWidth, kWidth});
    Tensor tout(out.p, DType::BF16, {kRows, kWidth});
    WorkspaceArena workspace(64 << 20);
    ops::linear(tx, head.bound.copy, tout, ops::LinearPolicy::A16Only, workspace, nullptr);
    cuda_synchronize();
    const Bits copy = from_device<std::uint16_t>(out, static_cast<std::size_t>(kRows) * kWidth);
    // The error without its part along the copy, which would show in the copy's product.
    std::vector<double> q(kWidth), e(kWidth);
    double along = 0.0, square = 0.0;
    for (int i = 0; i < kWidth; ++i) {
        q[i] = bf16_to_f32(copy[static_cast<std::size_t>(i) * kRows + kVictim]);
        e[i] = bf16_to_f32(victim[i]) - q[i];
        along += q[i] * e[i];
        square += q[i] * q[i];
    }
    double own = 0.0, reach = 0.0;
    for (int i = 0; i < kWidth; ++i) {
        e[i] -= along / square * q[i];
        own += bf16_to_f32(victim[i]) * e[i];
        reach += e[i] * e[i];
    }
    Bits hidden(kWidth);
    for (int i = 0; i < kWidth; ++i) {
        hidden[i]           = f32_to_bf16(static_cast<float>(e[i] * 1000.0));
        head.row(kRival)[i] = f32_to_bf16(static_cast<float>(0.97 * own / reach * e[i]));
    }
    head.make();
    std::vector<float> errors = from_device<float>(head.bound.errors.data, kRows);
    for (float& error : errors) { error *= share; }
    cuda_check(cudaMemcpyAsync(head.bound.errors.data, errors.data(), errors.size() * sizeof(float),
                               cudaMemcpyHostToDevice, nullptr),
               "errors");
    cuda_synchronize();
    const Outcome got = compare(full_logits(head, hidden), pruned_logits(head, hidden, {}), 1);
    if ((got.wrong > 0) != expect_loss) {
        std::cerr << "tight bound times " << share << ": " << got.wrong << " wrong, " << got.kept
                  << " kept\n";
        return 1;
    }
    return 0;
}

std::vector<int> greedy(const Bits& logits, float softcap) {
    const int columns = static_cast<int>(logits.size() / kRows);
    DeviceBuffer x    = to_device(logits);
    DeviceBuffer out(static_cast<std::size_t>(columns) * sizeof(int));
    Tensor tx(x.p, DType::BF16, {kRows, columns});
    Tensor tout(out.p, DType::I32, {columns});
    if (softcap > 0.0F) { ops::logit_softcap(tx, softcap, nullptr); }
    ops::argmax(tx, tout, kDomain, nullptr);
    cuda_synchronize();
    return from_device_i32(out, columns);
}

// The cap makes one value of many logits near it, and the least row of them wins.
int softcaps() {
    constexpr float kCap = 30.0F;
    int failures         = 0;
    Head head(normal_values(static_cast<std::size_t>(kRows) * kWidth, 21, 0.02F));
    // Rows that rise slowly along one direction: the best is the last, its rivals come before.
    for (int r = 0; r < 200; ++r) {
        for (int i = 0; i < kWidth; ++i) {
            head.row(r)[i] = f32_to_bf16(bf16_to_f32(head.row(4000)[i]) *
                                         (1.0F + 0.0025F * static_cast<float>(r)));
        }
    }
    head.make();
    for (const float reach : {5.0F, 25.0F, 60.0F, 90.0F, 130.0F, 400.0F}) {
        Bits hidden(static_cast<std::size_t>(3) * kWidth);
        double square = 0.0;
        for (int i = 0; i < kWidth; ++i) {
            const double w = bf16_to_f32(head.row(4000)[i]);
            square += w * w;
        }
        for (int t = 0; t < 3; ++t) {
            for (int i = 0; i < kWidth; ++i) {
                hidden[static_cast<std::size_t>(t) * kWidth + i] = f32_to_bf16(static_cast<float>(
                    bf16_to_f32(head.row(4000)[i]) * reach * (1.0 + 0.1 * t) / square));
            }
        }
        const Bits full   = full_logits(head, hidden);
        const Bits pruned = pruned_logits(head, hidden, {.softcap = kCap});
        failures +=
            report("softcap at " + std::to_string(reach), compare(full, pruned, 1), 1, kRows);
        failures += verify_exact("softcapped tokens", greedy(pruned, kCap), greedy(full, kCap));
    }
    return failures;
}

// The rows suppress_tokens() will overwrite, here the best of every column: what is best without
// them is computed, and would not be had they set the bars.
int suppressed_rows(const Head& head) {
    int failures = 0, lost = 0;
    for (const int columns : {1, 4, 8}) {
        const Bits hidden = near_rows(head, columns, 300 + columns);
        Bits full         = full_logits(head, hidden);
        std::vector<TokenId> listed;
        for (int t = 0; t < columns; ++t) {
            std::vector<float> logits(kDomain);
            for (int r = 0; r < kDomain; ++r) {
                logits[r] = bf16_to_f32(full[static_cast<std::size_t>(t) * kRows + r]);
            }
            const TokenId best = best_rows(logits, 1)[0];
            if (std::find(listed.begin(), listed.end(), best) == listed.end()) {
                listed.push_back(best);
            }
        }
        const auto overwrite = [&](Bits& logits) {
            for (int t = 0; t < columns; ++t) {
                for (const TokenId r : listed) {
                    logits[static_cast<std::size_t>(t) * kRows + r] = f32_to_bf16(-1.0e20F);
                }
            }
        };
        overwrite(full);
        const auto left_out = [&](const std::vector<TokenId>& told, int count) {
            Bits pruned = pruned_logits(head, hidden,
                                        {.lanes = std::vector<ops::SamplingConfig>(
                                             columns, lane(count == 1 ? 0.0F : 1.0F, count)),
                                         .suppressed = told});
            overwrite(pruned);
            int wrong = 0;
            for (int t = 0; t < columns; ++t) {
                const auto at = static_cast<std::size_t>(t) * kRows;
                std::vector<float> logits(kDomain);
                for (int r = 0; r < kDomain; ++r) { logits[r] = bf16_to_f32(full[at + r]); }
                for (const int r : best_rows(logits, count)) {
                    wrong += pruned[at + r] != full[at + r];
                }
            }
            return wrong;
        };
        for (const int count : {1, 20, 64}) {
            const int wrong = left_out(listed, count);
            if (wrong != 0) {
                std::cerr << "suppressed rows, " << columns << " columns, best " << count << ": "
                          << wrong << " left out\n";
                ++failures;
            }
        }
        lost += left_out({}, 1);
    }
    if (lost == 0) {
        std::cerr << "suppressed rows: a bar they set left nothing out, so this says nothing\n";
        ++failures;
    }
    if (!pruned_logits(head, near_rows(head, 1, 9), {.suppressed = std::vector<TokenId>(9)})
             .empty()) {
        std::cerr << "more suppressed rows than a reading holds were taken\n";
        ++failures;
    }
    return failures;
}

// Penalties and biases move the best rows; a round's own drafts count from their column on.
int adjusted(const Head& head) {
    constexpr int kLanes = 4, kColumns = 4;
    int failures      = 0;
    const Bits hidden = near_rows(head, kLanes * kColumns, 55, true);
    const Bits full   = full_logits(head, hidden);
    // The best rows themselves carry the counts, the bans and the drafts.
    std::vector<int> best(kLanes * kColumns);
    std::vector<std::vector<int>> counts(kLanes, std::vector<int>(kDomain, 0));
    std::vector<std::vector<float>> bias(kLanes, std::vector<float>(kDomain, 0.0F));
    for (int t = 0; t < kLanes * kColumns; ++t) {
        std::vector<float> logits(kDomain);
        for (int r = 0; r < kDomain; ++r) {
            logits[r] = bf16_to_f32(full[static_cast<std::size_t>(t) * kRows + r]);
        }
        const auto rows = best_rows(logits, 40);
        best[t]         = rows[0];
        for (int i = 0; i < 40; i += 2) { counts[t / kColumns][rows[i]] = 1 + i % 3; }
        for (int i = 1; i < 40; i += 4) {
            bias[t / kColumns][rows[i]] = i % 8 == 1 ? -100.0F : -1.5F;
        }
    }
    std::vector<DeviceBuffer> held;
    for (const int count : {1, 20, 64}) {
        Reading reading{.lane_columns = kColumns, .ids = best};
        for (int l = 0; l < kLanes; ++l) {
            auto config = lane(count == 1 ? 0.0F : 0.8F, count);
            if (l != 0) {
                held.push_back(to_device_i32(counts[l]));
                config.token_counts       = static_cast<std::int32_t*>(held.back().p);
                config.repetition_penalty = l == 1 ? 1.3F : 1.0F;
                config.presence_penalty   = l == 2 ? 2.0F : 0.0F;
                config.frequency_penalty  = l == 3 ? 0.7F : 0.0F;
            }
            if (l % 2 == 0) {
                held.push_back(to_device_f32(bias[l]));
                config.logit_bias = static_cast<const float*>(held.back().p);
            }
            reading.lanes.push_back(config);
        }
        const Bits pruned = pruned_logits(head, hidden, reading);
        failures += report("adjusted, best " + std::to_string(count), compare(full, pruned, 0),
                           count, kRows / 8 * 3);
        for (int t = 0; t < kLanes * kColumns; ++t) {
            const auto& config = reading.lanes[t / kColumns];
            std::vector<float> logits(kDomain);
            for (int r = 0; r < kDomain; ++r) {
                float v = bf16_to_f32(full[static_cast<std::size_t>(t) * kRows + r]);
                if (config.logit_bias != nullptr) { v += bias[t / kColumns][r]; }
                if (config.token_counts != nullptr) {
                    int seen = counts[t / kColumns][r];
                    for (int c = t - t % kColumns + 1; c <= t; ++c) { seen += best[c] == r; }
                    if (seen > 0) {
                        v = v > 0.0F ? v / config.repetition_penalty
                                     : v * config.repetition_penalty;
                        v -= config.presence_penalty +
                             config.frequency_penalty * static_cast<float>(seen);
                    }
                }
                logits[r] = v;
            }
            for (const int r : best_rows(logits, count)) {
                if (pruned[static_cast<std::size_t>(t) * kRows + r] == kLeftOut) {
                    std::cerr << "adjusted: column " << t << " lost row " << r << '\n';
                    ++failures;
                }
            }
        }
    }
    // What the bound does not hold for, or a reader of all rows: nothing is left out below the
    // domain.
    const std::vector<std::uint32_t> mask((kDomain + 255) / 256 * 8 * kColumns, ~0U);
    held.push_back(to_device(mask));
    const auto* device_mask = static_cast<const std::uint32_t*>(held.back().p);
    std::vector<float> raised(kDomain, 0.0F);
    raised[1234] = 0.5F;
    held.push_back(to_device_f32(raised));
    for (int which = 0; which < 6; ++which) {
        auto config = lane(0.0F, 1);
        if (which == 0) { config.logprobs = 0; }
        if (which == 1) { config.token_mask = device_mask; }
        if (which == 2) { config.logit_bias = static_cast<const float*>(held.back().p); }
        if (which == 3) { config.repetition_penalty = 0.9F; }
        if (which == 4) { config.presence_penalty = -0.5F; }
        if (which == 5) { config.frequency_penalty = -0.5F; }
        Reading reading{.lanes        = std::vector<ops::SamplingConfig>(kLanes, lane(0.0F, 1)),
                        .lane_columns = kColumns,
                        .ids          = best};
        reading.lanes[2] = config;
        failures += report("whole lane " + std::to_string(which),
                           compare(full, pruned_logits(head, hidden, reading), 1), kRows, kRows);
    }
    // A positive bias anywhere in the visible domain invalidates
    // this column's lower bound, even with no other adjustment.
    // Test all displacements around the vector and 32768-token edges.
    for (int skip : {0, 1, 2, 3}) {
        for (int pos : {0, kDomain / 2, kDomain - 1}) {
            std::vector<float> table(kDomain + skip, -0.0F);
            table[skip + 1234] = std::numeric_limits<float>::quiet_NaN();
            table[skip + pos]  = 1.0F;
            auto stored        = to_device_f32(table);
            Reading reading{.lanes = std::vector<ops::SamplingConfig>(kLanes, lane(0.7F, 20)),
                            .lane_columns = kColumns,
                            .ids          = best};
            reading.lanes.back().logit_bias = static_cast<const float*>(stored.p) + skip;
            failures +=
                report("offset positive bias " + std::to_string(skip) + "/" + std::to_string(pos),
                       compare(full, pruned_logits(head, hidden, reading), 1), kRows, kRows);
        }
    }

    // A single unbounded first lane forces the union, even with greedy
    // neighbors. Below the full-product cutoff the kept list is still used.
    constexpr int edge = 2 * kRows / 3;
    for (const int domain : {edge, edge + 1, kDomain}) {
        for (const bool mask_first : {false, true}) {
            Reading reading{.lanes        = std::vector<ops::SamplingConfig>(kLanes, lane(0.0F, 1)),
                            .lane_columns = kColumns,
                            .ids          = best,
                            .domain       = domain};
            if (mask_first)
                reading.lanes.front().token_mask = device_mask;
            else
                reading.lanes.front().logprobs = 0;
            // Each width has its own rest, pause and credit.
            cuda_check(
                cudaMemsetAsync(head.bound.scratch.data, 0, 9 * sizeof(std::int32_t), nullptr),
                "reset full-product test");
            const int expected = domain == edge ? domain : kRows;
            failures +=
                report("mandatory union " + std::to_string(domain),
                       compare(full, pruned_logits(head, hidden, reading), 0), expected, expected);
        }
    }
    return failures;
}

// The tokens ops::sample draws of the two are the same.
int sampled(const Head& head) {
    constexpr int kColumns = 16;
    const Bits hidden      = near_rows(head, kColumns, 77, true);
    Reading reading{.lanes = {}};
    for (int t = 0; t < kColumns; ++t) {
        auto config =
            lane(t % 4 == 0 ? 0.0F : 0.5F * static_cast<float>(t % 4), t % 3 == 0 ? 64 : 20);
        config.top_p = 0.98F;
        config.seed  = 1000 + t;
        reading.lanes.push_back(config);
    }
    const Bits full = full_logits(head, hidden), pruned = pruned_logits(head, hidden, reading);
    if (pruned.empty()) { return 1; }
    DeviceBuffer configs = to_device(reading.lanes);
    int failures         = 0;
    for (int draw = 0; draw < 8; ++draw) {
        std::vector<int> tokens[2];
        for (int which = 0; which < 2; ++which) {
            DeviceBuffer logits    = to_device(which == 0 ? full : pruned);
            DeviceBuffer positions = to_device_i32(std::vector<int>(kColumns, 50 + draw));
            DeviceBuffer out(kColumns * sizeof(int));
            Tensor tlogits(logits.p, DType::BF16, {kRows, kColumns});
            Tensor tpositions(positions.p, DType::I32, {kColumns});
            Tensor tout(out.p, DType::I32, {kColumns});
            WorkspaceArena workspace(std::max<std::size_t>(
                256, ops::sampling_workspace_capacity_bytes(kDomain, kColumns, kColumns)));
            ops::sample(tlogits, tout, kDomain, static_cast<const ops::SamplingConfig*>(configs.p),
                        tpositions, 0, workspace, nullptr);
            cuda_synchronize();
            tokens[which] = from_device_i32(out, kColumns);
        }
        failures += verify_exact("sampled tokens", tokens[1], tokens[0]);
    }
    return failures;
}

// Rounds in a row that keep nearly every row make ever more of the next ones compute all, up to
// kRestRounds; then the bound is tried again, and one round it serves starts the count anew.
int rests(const Head& head) {
    const Bits peaked = near_rows(head, 4, 5), flat(static_cast<std::size_t>(4) * kWidth, 0);
    const Bits full   = full_logits(head, peaked);
    int failures      = 0;
    const auto round  = [&](const Bits& hidden, bool fresh = false) {
        return pruned_logits(head, hidden, {}, {}, fresh);
    };
    const auto served = [&](const std::string& label, bool fresh = false) {
        failures += report(label, compare(full, round(peaked, fresh), 1), 1, kDomain / 2);
    };
    served("before a rest", true);
    (void)round(flat);
    served("after one wide round");
    (void)round(flat);
    for (int rest = 1; rest <= ops::detail::kRestRounds; rest = 2 * rest + 1) {
        (void)round(flat);
        for (int i = 0; i < rest; ++i) {
            failures += verify_exact("a resting round", round(peaked), full);
        }
    }
    (void)round(flat); // no longer than kRestRounds
    for (int i = 0; i < ops::detail::kRestRounds; ++i) { (void)round(flat); }
    // Each round that gains halves the next rest: 31, 15, 7, 3, 1, none.
    served("after the longest rest");
    (void)round(flat);
    for (int i = 0; i < ops::detail::kRestRounds / 2; ++i) {
        failures += verify_exact("a shorter rest", round(peaked), full);
    }
    for (int rest = ops::detail::kRestRounds; rest > 0; rest /= 2) { served("after the rest"); }
    (void)round(flat);
    served("one wide round after good ones");
    return failures;
}

// The companion of a round's graph (core/weight_walk.h) hears what the head reads.
int heard(const Head& head) {
    WeightWalk walk(WeightWalkShape{.blocks = 1, .warps = 1, .ahead_bytes = 1});
    walk.begin(nullptr);
    (void)pruned_logits(head, normal_values(static_cast<std::size_t>(kWidth) * 2, 71, 1.0F),
                        {.lane_columns = 2}, ops::detail::SumOrder{});
    const auto bytes = WeightWalk::passed(nullptr);
    walk.abandon();
    if (bytes >= ops::head_bound_bytes(kRows, kWidth).copy / 2) { return 0; }
    std::cout << "pruned_head: the companion heard of " << bytes << " bytes only\n";
    return 1;
}

// What the price of a round counts for a call (ops::head_call) is what the op keeps and reads.
int rule() {
    int failures = 0;
    for (const auto& [rows, k] :
         {std::pair{248320, 4096}, std::pair{262144, 2816}, std::pair{201088, 2880}}) {
        const auto kept = ops::head_bound_bytes(rows, k);
        const auto read = ops::head_call(ops::HeadPhase::Verify, QType::BF16, rows, k,
                                         ops::kPrunedHeadColumns, true);
        if (read.bound && read.bytes == kept.copy + kept.errors) { continue; }
        std::cout << "pruned_head: a call over " << rows << " x " << k << " reads "
                  << kept.copy + kept.errors << " bytes, the rule says " << read.bytes << "\n";
        ++failures;
    }
    return failures;
}

int every_case() {
    const Head head(normal_values(static_cast<std::size_t>(kRows) * kWidth, 1, 0.02F));
    int failures = 0;
    failures += orders(head);
    failures += widths(head, false);
    failures += widths(head, true);
    // The head above ends in half a turn, which the forms of whole turns do not take.
    constexpr int kWholeRows = kRows - kRows % 16;
    static_assert(kWholeRows >= kDomain);
    const Head whole(normal_values(std::size_t{kWholeRows} * kWidth, 12, 0.02F));
    failures += widths(whole, false);
    failures += forms(whole);
    failures += adversaries();
    for (const std::uint32_t seed : {31U, 41U, 51U, 61U}) {
        failures += tight(seed, 1.0F, false);
        failures += tight(seed, 0.9F, true);
    }
    failures += softcaps();
    failures += suppressed_rows(head);
    failures += adjusted(head);
    failures += sampled(head);
    failures += rests(head);
    failures += heard(head);
    return failures;
}

} // namespace

int main() {
    if (rule() + form_rule() != 0) { return 1; }
    if (cuda_unavailable()) { return 0; }
    if (!ops::head_bound_supports(QType::BF16, kRows, kWidth)) {
        std::cout << "pruned_head: no BF16 tensor cores here\n";
        return 0;
    }
    int failures = 0;
    for (const int width : kWidths) {
        kWidth = width;
        failures += every_case();
    }
    if (failures == 0) { std::cout << "pruned_head: PASS\n"; }
    return failures == 0 ? 0 : 1;
}
