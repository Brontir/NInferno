// ops::suppress_tokens: the rows it writes and no others, and that nothing which reads the logits
// takes such a token although all of the model's weight lies on it: the argmax, a greedy and a
// sampled draw, one with a logit_bias in its favour, one whose constraint allows it, the top log
// probabilities, and the verify of a round that drafted it.

#include "core/arena.h"
#include "core/device.h"
#include "ninferno/ops/argmax.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/ops/speculative_round.h"
#include "ninferno/ops/suppress_tokens.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

// Gemma 4's vocabulary and the two markers its 12B lists.
constexpr int kRows = 262144;
const std::vector<std::int32_t> kListed{258883, 258882};
// The best tokens that are not listed.
constexpr int kFirst = 7919, kSecond = 200003;

std::vector<std::uint16_t> column_bits() {
    std::vector<std::uint16_t> out(kRows);
    for (int v = 0; v < kRows; ++v) {
        out[v] = f32_to_bf16(static_cast<float>(v * 7 % 64) / 8.0F - 24.0F);
    }
    for (const std::int32_t id : kListed) { out[id] = f32_to_bf16(90.0F); }
    out[kFirst]  = f32_to_bf16(6.0F);
    out[kSecond] = f32_to_bf16(2.0F);
    return out;
}

std::vector<std::uint16_t> repeated(int columns) {
    const auto one = column_bits();
    std::vector<std::uint16_t> out;
    for (int c = 0; c < columns; ++c) { out.insert(out.end(), one.begin(), one.end()); }
    return out;
}

void rows_written() {
    const std::uint16_t banned = f32_to_bf16(-1.0e20F);
    std::vector<std::int32_t> many;
    for (int i = 0; i < 37; ++i) { many.push_back(i * 7001 + 3); }
    many.push_back(kRows - 1);
    // Cross both packet widths and end with one more column
    // than a CTA can cover. Duplicate an id in a later packet.
    const std::vector<std::int32_t> four{0, 3, 7, kRows - 1};
    const std::vector<std::int32_t> five{0, 3, 7, kRows - 2, kRows - 1};
    many.push_back(many.front());
    for (const auto& listed : {std::vector<std::int32_t>{}, kListed, four, five, many}) {
        for (const int columns : {1, 5, 9, 32, 33, 64}) {
            auto want = repeated(columns);
            GuardedDeviceBuffer device(want.size() * 2);
            device.copy_from_host(want.data(), device.bytes());
            Tensor logits(device.data(), DType::BF16, {kRows, columns});
            ops::suppress_tokens(logits, listed, nullptr);
            cuda_synchronize();
            for (int c = 0; c < columns; ++c) {
                for (const std::int32_t id : listed) {
                    want[static_cast<std::size_t>(c) * kRows + id] = banned;
                }
            }
            std::vector<std::uint16_t> got(want.size());
            device.copy_to_host(got.data(), device.bytes());
            check(got == want, std::to_string(listed.size()) + " tokens in " +
                                   std::to_string(columns) + " columns");
        }
    }
    DeviceBuffer small(64);
    Tensor logits(small.p, DType::BF16, {32, 1});
    for (const std::int32_t outside : {-1, 32}) {
        bool refused = false;
        try {
            ops::suppress_tokens(logits, std::vector<std::int32_t>{1, outside}, nullptr);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "token " + std::to_string(outside) + " of 32 rows was taken");
    }
}

void readers() {
    constexpr int kBatch = 6;
    DeviceBuffer device  = to_device(repeated(kBatch));
    Tensor logits(device.p, DType::BF16, {kRows, kBatch});
    ops::suppress_tokens(logits, kListed, nullptr);
    WorkspaceArena workspace(256U << 20);

    DeviceBuffer ids(kBatch * 4);
    Tensor out(ids.p, DType::I32, {kBatch});
    ops::argmax(logits, out, kRows, nullptr);
    cuda_synchronize();
    check(from_device<std::int32_t>(ids, kBatch) == std::vector<std::int32_t>(kBatch, kFirst),
          "the argmax");

    // Greedy, sampled, both again with a request's logit_bias of +100 for a listed token, and
    // both under a constraint that allows one listed token and the second best other one.
    std::vector<float> bias(kRows, 0.0F);
    bias[kListed[0]]    = 100.0F;
    DeviceBuffer d_bias = to_device(bias);
    std::vector<std::uint32_t> mask(kRows / 32, 0U);
    for (const int id : {static_cast<int>(kListed[0]), kSecond}) { mask[id / 32] |= 1U << id % 32; }
    DeviceBuffer d_mask = to_device(mask), d_release = to_device(std::vector<std::uint32_t>{1});
    std::vector<ops::SamplingConfig> configs(kBatch);
    for (int row = 0; row < kBatch; ++row) {
        auto& c       = configs[row];
        c.temperature = row % 2 == 0 ? 0.0F : 1.0F;
        c.top_k       = 64;
        c.seed        = 40 + row;
        c.logprobs    = ops::kMaximumTopLogprobs;
        if (row / 2 == 1) { c.logit_bias = static_cast<const float*>(d_bias.p); }
        if (row / 2 == 2) {
            c.token_mask         = static_cast<const std::uint32_t*>(d_mask.p);
            c.token_mask_release = static_cast<const std::uint32_t*>(d_release.p);
            c.token_mask_epoch   = 1;
            c.token_mask_words   = kRows / 32;
        }
    }
    DeviceBuffer d_configs = to_device(configs);
    const auto* rows       = static_cast<const ops::SamplingConfig*>(d_configs.p);
    DeviceBuffer places(kBatch * 4), d_logprobs(kBatch * sizeof(ops::TokenLogprobs));
    for (int draw = 0; draw < 64; ++draw) {
        const std::vector<std::int32_t> at(kBatch, 100 + draw);
        places.copy_from_host(at.data(), at.size() * 4);
        ops::sample(logits, out, kRows, rows, Tensor(places.p, DType::I32, {kBatch}),
                    ops::kSamplePurposeDecode, workspace, nullptr);
        ops::token_logprobs(logits, out, kRows, rows,
                            static_cast<ops::TokenLogprobs*>(d_logprobs.p), nullptr);
        cuda_synchronize();
        const auto got = from_device<std::int32_t>(ids, kBatch);
        const auto top = from_device<ops::TokenLogprobs>(d_logprobs, kBatch);
        for (int row = 0; row < kBatch; ++row) {
            const std::string where =
                "row " + std::to_string(row) + ", draw " + std::to_string(draw);
            check(std::find(kListed.begin(), kListed.end(), got[row]) == kListed.end(),
                  where + ": a listed token was drawn");
            if (row / 2 == 2) { check(got[row] == kSecond, where + ": not the allowed token"); }
            if (row == 0 || row == 2) { check(got[row] == kFirst, where + ": not the best token"); }
            check(top[row].count == ops::kMaximumTopLogprobs && top[row].ids[0] == kFirst &&
                      top[row].values[0] > -0.1F,
                  where + ": the best token's log probability is not first or not near 0");
            for (int i = 0; i < top[row].count; ++i) {
                check(std::find(kListed.begin(), kListed.end(), top[row].ids[i]) == kListed.end(),
                      where + ": a listed token among the top log probabilities");
            }
        }
    }
}

// Rounds whose second draft is a listed token: the first is accepted, the second refused, and the
// target's own token stands in its place.
void verify() {
    constexpr int kBatch = 2, kDrafts = 3, kColumns = kDrafts + 1;
    DeviceBuffer device = to_device(repeated(kColumns * kBatch));
    Tensor flat(device.p, DType::BF16, {kRows, kColumns * kBatch});
    ops::suppress_tokens(flat, kListed, nullptr);
    std::vector<ops::SamplingConfig> configs(kBatch);
    configs[1].temperature = 1.0F; // the best token has 0.98 of what top_p leaves: all of it
    configs[1].top_p       = 0.5F;
    DeviceBuffer d_configs = to_device(configs), d_targets(kBatch * kColumns * 4),
                 d_drafts  = to_device(std::vector<std::int32_t>{kFirst, kListed[0], kFirst, kFirst,
                                                                 kListed[1], kFirst}),
                 d_extents = to_device(std::vector<std::int32_t>(kBatch, kDrafts)),
                 d_lengths = to_device(std::vector<std::int32_t>(kBatch, 100)),
                 d_anchors(kBatch * 4), d_tokens(kBatch * kColumns * 4), d_counts(kBatch * 4),
                 d_accepted(kBatch * 4);
    Tensor targets(d_targets.p, DType::I32, {kColumns * kBatch});
    ops::argmax(flat, targets, kRows, nullptr);
    Tensor lengths(d_lengths.p, DType::I32, {kBatch}), anchors(d_anchors.p, DType::I32, {kBatch}),
        tokens(d_tokens.p, DType::I32, {kColumns, kBatch}),
        counts(d_counts.p, DType::I32, {kBatch}), accepted(d_accepted.p, DType::I32, {kBatch});
    WorkspaceArena workspace(256U << 20);
    ops::speculative_accept_greedy_drafts(
        targets.view({kColumns, kBatch}), flat.view({kRows, kColumns, kBatch}),
        Tensor(d_drafts.p, DType::I32, {kDrafts, kBatch}),
        Tensor(d_extents.p, DType::I32, {kBatch}), lengths, anchors, tokens, counts, accepted,
        kRows, static_cast<const ops::SamplingConfig*>(d_configs.p), workspace, nullptr);
    cuda_synchronize();
    const auto got = from_device<std::int32_t>(d_tokens, kColumns * kBatch);
    for (int row = 0; row < kBatch; ++row) {
        const std::string where = row == 0 ? "a greedy round" : "a sampled round";
        check(from_device<std::int32_t>(d_accepted, kBatch)[row] == 1 &&
                  from_device<std::int32_t>(d_counts, kBatch)[row] == 2,
              where + " did not end at the listed draft");
        check(got[row * kColumns] == kFirst && got[row * kColumns + 1] == kFirst,
              where + " gave another token than the target's");
    }
}

} // namespace

int main() {
    try {
        DeviceContext context;
        rows_written();
        readers();
        verify();
    } catch (const std::exception& error) { check(false, error.what()); }
    std::cout << (failures == 0 ? "ok" : std::to_string(failures) + " failures") << '\n';
    return failures == 0 ? 0 : 1;
}
