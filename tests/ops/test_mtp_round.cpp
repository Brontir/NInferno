#include "ninferno/ops/mtp_round.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

// first: row 0's frontier before its licensed tokens; row b's is stride * b later. Rows before
// the last have a budget of 12 - b tokens (row0_budget, when given, for row 0); the last row's
// ends with its licensed tokens.
int run_case(int k, const std::vector<std::int32_t>& accepted, int first = 20, int row0_budget = 0,
             int stride = 17, int draft_depth = 0, int padding = 0, int hidden = 0) {
    const int batch           = static_cast<int>(accepted.size());
    const int T               = k + 1;
    constexpr int max_context = 128;

    std::vector<std::int32_t> verify(static_cast<std::size_t>(T * batch));
    std::vector<std::int32_t> anchors(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> frontiers(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> budgets(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> licensed(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> rope_deltas(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> expected_alignment(static_cast<std::size_t>(T * batch));
    std::vector<std::int32_t> expected_extents(static_cast<std::size_t>(batch));
    const int depth          = draft_depth > 0 ? draft_depth : k;
    const int steps          = std::max(depth - 1, 1);
    const int pitch          = batch + padding;
    constexpr auto untouched = static_cast<std::int32_t>(0xcdcdcdcdU);
    std::vector<std::int32_t> expected_positions(static_cast<std::size_t>(pitch * steps),
                                                 untouched);
    std::vector<std::int32_t> expected_rope_positions(static_cast<std::size_t>(pitch * steps),
                                                      untouched);
    std::vector<std::int32_t> expected_valid(static_cast<std::size_t>(pitch * steps), untouched);
    for (int b = 0; b < batch; ++b) {
        anchors[static_cast<std::size_t>(b)]  = 90000 + 31 * b;
        licensed[static_cast<std::size_t>(b)] = accepted[static_cast<std::size_t>(b)] + 1;
        frontiers[static_cast<std::size_t>(b)] =
            first + stride * b + licensed[static_cast<std::size_t>(b)];
        budgets[static_cast<std::size_t>(b)] = b == 0 && row0_budget > 0 ? row0_budget : 12 - b;
        if (b == batch - 1)
            budgets[static_cast<std::size_t>(b)] = licensed[static_cast<std::size_t>(b)];
        rope_deltas[static_cast<std::size_t>(b)] = 3 * b - 2;
        for (int j = 0; j < T; ++j) {
            verify[static_cast<std::size_t>(b * T + j)] = 1000 + 101 * b + 7 * j;
        }
        for (int j = 0; j < T; ++j) {
            expected_alignment[static_cast<std::size_t>(b * T + j)] =
                j < accepted[static_cast<std::size_t>(b)]
                    ? verify[static_cast<std::size_t>(b * T + j + 1)]
                    : anchors[static_cast<std::size_t>(b)];
        }
        const int budget_extent = std::max(
            budgets[static_cast<std::size_t>(b)] - licensed[static_cast<std::size_t>(b)] - 1, 0);
        const int context_extent =
            std::max(max_context - frontiers[static_cast<std::size_t>(b)] - 1, 0);
        expected_extents[static_cast<std::size_t>(b)] =
            std::min({depth, budget_extent, context_extent});
        for (int s = 0; s < steps; ++s) {
            const std::size_t offset = static_cast<std::size_t>(s * pitch + b);
            expected_positions[offset] =
                std::min(frontiers[static_cast<std::size_t>(b)] + s, max_context - 1);
            expected_rope_positions[offset] =
                expected_positions[offset] + rope_deltas[static_cast<std::size_t>(b)];
            expected_valid[offset] = s + 1 < expected_extents[static_cast<std::size_t>(b)] ? 1 : 0;
        }
    }

    DeviceBuffer d_verify      = to_device(verify);
    DeviceBuffer d_anchors     = to_device(anchors);
    DeviceBuffer d_accepted    = to_device(accepted);
    DeviceBuffer d_frontiers   = to_device(frontiers);
    DeviceBuffer d_budgets     = to_device(budgets);
    DeviceBuffer d_licensed    = to_device(licensed);
    DeviceBuffer d_rope_deltas = to_device(rope_deltas);
    GuardedDeviceBuffer d_alignment(expected_alignment.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer d_extents(expected_extents.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer d_positions(expected_positions.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer d_rope_positions(expected_rope_positions.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer d_valid(expected_valid.size() * sizeof(std::int32_t));
    d_alignment.fill(0xcd);
    d_extents.fill(0xcd);
    d_positions.fill(0xcd);
    d_rope_positions.fill(0xcd);
    d_valid.fill(0xcd);

    Tensor t_verify(d_verify.p, DType::I32, {T, batch});
    Tensor t_anchors(d_anchors.p, DType::I32, {batch});
    Tensor t_accepted(d_accepted.p, DType::I32, {batch});
    Tensor t_frontiers(d_frontiers.p, DType::I32, {batch});
    Tensor t_budgets(d_budgets.p, DType::I32, {batch});
    Tensor t_licensed(d_licensed.p, DType::I32, {batch});
    Tensor t_rope_deltas(d_rope_deltas.p, DType::I32, {batch});
    Tensor t_alignment(d_alignment.data(), DType::I32, {T, batch});
    Tensor t_extents(d_extents.data(), DType::I32, {batch});
    Tensor t_positions(d_positions.data(), DType::I32, {pitch, steps});
    Tensor t_rope_positions(d_rope_positions.data(), DType::I32, {pitch, steps});
    Tensor t_valid(d_valid.data(), DType::I32, {pitch, steps});
    int failures = 0;
    if (draft_depth > 0) {
        Tensor pos   = t_positions.slice(0, 0, batch);
        Tensor rope  = t_rope_positions.slice(0, 0, batch);
        Tensor flags = t_valid.slice(0, 0, batch);
        auto launch  = [&](const ops::MtpContinuation* continuation) {
            ops::mtp_prepare_next_round(t_verify, t_anchors, t_accepted, t_frontiers, t_budgets,
                                         t_licensed, t_rope_deltas, t_alignment, t_extents, pos,
                                         rope, flags, max_context, draft_depth, continuation,
                                         nullptr);
        };
        if (hidden == 0) {
            launch(nullptr);
        } else {
            // A side draft can select a different hidden column from the chain length.
            const int capacity = 2 * batch + 1;
            std::vector<std::int32_t> selectors(batch), slots(batch);
            std::vector<std::uint16_t> h(hidden * T * batch), y(hidden * batch),
                store(hidden * capacity, 0x3535);
            for (std::size_t i = 0; i < h.size(); ++i)
                h[i] = static_cast<std::uint16_t>(i * 31 + 17);
            for (int r = 0; r < batch; ++r) {
                selectors[r] = (accepted[r] + 1) % T;
                slots[r]     = 2 * (batch - r) - 1;
                for (int j = 0; j < hidden; ++j) {
                    const auto value             = h[(r * T + selectors[r]) * hidden + j];
                    y[r * hidden + j]            = value;
                    store[slots[r] * hidden + j] = value;
                }
            }
            DeviceBuffer source = to_device(h), indices = to_device(selectors),
                         dest = to_device(slots);
            GuardedDeviceBuffer selected(y.size() * 2), state(store.size() * 2);
            state.fill(0x35);
            Tensor t_hidden(source.p, DType::BF16, {hidden, T, batch});
            Tensor t_indices(indices.p, DType::I32, {batch});
            Tensor t_dest(dest.p, DType::I32, {batch});
            Tensor t_selected(selected.data(), DType::BF16, {hidden, batch});
            Tensor t_store(state.data(), DType::BF16, {hidden, capacity});
            const ops::MtpContinuation continuation{t_hidden, t_indices, t_dest, t_selected,
                                                    t_store};
            launch(&continuation);
            cuda_synchronize();
            failures +=
                verify_exact("selected", from_device<std::uint16_t>(selected.data(), y.size()), y);
            failures += verify_exact("store",
                                     from_device<std::uint16_t>(state.data(), store.size()), store);
            failures += selected.verify_guards("selected") + state.verify_guards("store");
        }
    } else {
        ops::mtp_prepare_next_round(t_verify, t_anchors, t_accepted, t_frontiers, t_budgets,
                                    t_licensed, t_rope_deltas, t_alignment, t_extents, t_positions,
                                    t_rope_positions, t_valid, max_context, nullptr);
    }
    cuda_synchronize();

    const std::string label = "mtp next round K=" + std::to_string(k) +
                              " B=" + std::to_string(batch) + " first=" + std::to_string(first);
    failures +=
        verify_exact((label + " alignment").c_str(),
                     from_device<std::int32_t>(d_alignment.data(), expected_alignment.size()),
                     expected_alignment);
    failures += verify_exact((label + " next extents").c_str(),
                             from_device<std::int32_t>(d_extents.data(), expected_extents.size()),
                             expected_extents);
    failures +=
        verify_exact((label + " AR positions").c_str(),
                     from_device<std::int32_t>(d_positions.data(), expected_positions.size()),
                     expected_positions);
    failures += verify_exact(
        (label + " AR rope positions").c_str(),
        from_device<std::int32_t>(d_rope_positions.data(), expected_rope_positions.size()),
        expected_rope_positions);
    failures += verify_exact((label + " AR valid columns").c_str(),
                             from_device<std::int32_t>(d_valid.data(), expected_valid.size()),
                             expected_valid);
    failures += d_alignment.verify_guards((label + " alignment guards").c_str());
    failures += d_extents.verify_guards((label + " extent guards").c_str());
    failures += d_positions.verify_guards((label + " position guards").c_str());
    failures += d_rope_positions.verify_guards((label + " rope position guards").c_str());
    failures += d_valid.verify_guards((label + " valid guards").c_str());
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "mtp_round: SKIP (CUDA unavailable)\n";
        return 77;
    }

    int failures = 0;
    failures += run_case(1, {0});
    failures += run_case(5, {0, 2, 5});
    // The Program's MTP round domain reaches 15 drafts (a Gemma 4 assistant round, 16 columns).
    failures += run_case(8, {0, 3, 8});
    failures += run_case(15, {0, 7, 15, 11});
    // One row's copy alone: up to 63 drafts.
    failures += run_case(31, {31});
    failures += run_case(63, {63});
    failures += run_case(63, {5});
    // Check pitched AR outputs across warp boundaries and shorter copy rounds.
    for (int d : {1, 2, 4, 31, 32, 33, 34, 63}) {
        failures += run_case(63, {63, 31, 0}, 5, 120, 10, d, 7);
    }
    for (int rows : {1023, 4096}) {
        failures += run_case(15, {0, 7, 15}, 5, 120, 10, 4, 5, rows);
        failures += run_case(63, {63, 31, 0}, 5, 120, 10, 63, 7, rows);
    }
    // Rounds ending on and past the context's last slots: the AR steps stay on the last slot
    // (Nemotron 3.5 MTP read a page past its table at the context's end).
    failures += run_case(2, {1}, 126);
    failures += run_case(4, {4}, 121);
    failures += run_case(4, {2}, 124);
    // A row at the context's end with budget left, batched with a row far from it: the context,
    // not the budget, ends its round, and the other row's steps keep their own positions.
    failures += run_case(4, {2, 0}, 124, 64, -60);
    failures += run_case(5, {0, 3}, 124, 64, -50);

    if (failures != 0) {
        std::cerr << "mtp_round failures=" << failures << '\n';
        return 1;
    }
    std::cout << "mtp_round: PASS\n";
    return 0;
}
