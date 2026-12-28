// Feed prescribed drafts and logits through the real captured decoder. Each replay must emit
// exactly the longest matching prefix and the target bonus, then carry that column's state.
#include "models/speculation/decoder.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace ninferno;
using namespace ninferno::models::speculation;
using namespace ninferno::test;

namespace {

struct Fixture final : DraftTarget, DraftRound {
    static constexpr int vocab = 128;
    int width;
    cudaStream_t stream;
    DeviceBuffer tokens, hidden, scores, carried;

    Fixture(cudaStream_t s, int k, int matches, int h, bool keep) : width(h), stream(s) {
        std::vector<int> draft(k + 1);
        std::iota(draft.begin(), draft.end(), 0);
        if (matches < k) { ++draft[matches + 1]; }
        tokens = to_device_i32(draft);
        std::vector<float> logits(vocab * (k + 1));
        std::vector<std::uint16_t> columns(width * (k + 1));
        for (int i = 0; i <= k; ++i) {
            logits[vocab * i + i + 1] = 1.0F;
            for (int j = 0; j < width; ++j) { columns[i * width + j] = i * 131 + j; }
        }
        scores = to_device_bf16(logits);
        hidden = to_device(columns);
        if (keep) { carried = DeviceBuffer(width * sizeof(std::uint16_t)); }
    }

    TargetShape shape() const noexcept override { return {width, vocab, 1}; }

    Tensor draft_forward(const Tensor& ids, const Tensor&, ops::Gemma4AttentionEnvelope, bool,
                         const FeatureTap*) override {
        return Tensor(hidden.p, DType::BF16, {width, ids.ne[0]});
    }

    void greedy_logits(const Tensor&, Tensor& out, bool) override {
        CUDA_CHECK(
            cudaMemcpyAsync(out.data, scores.p, scores.bytes, cudaMemcpyDeviceToDevice, stream));
    }

    void draft_embedding(const Tensor&, Tensor&) override {
        throw std::logic_error("unexpected lookup");
    }

    void draft(const int*, const int*, int*, int) override {}

    Tensor ids(int columns) const override { return Tensor(tokens.p, DType::I32, {columns}); }

    Tensor carry() const override {
        return carried.p ? Tensor(carried.p, DType::BF16, {width, 1}) : Tensor{};
    }
};

void check(DeviceContext& device, DeviceArena& work, int k, int matches, int width, bool keep) {
    Fixture round(device.stream, k, matches, width, keep);
    DeviceBuffer scalars = to_device_i32({72, 0, 0});
    DeviceBuffer output((2 * (k + 1) + 1) * sizeof(int));
    auto* p = static_cast<int*>(scalars.p);
    Decoder decoder(round, device, work, {1024, k}, {p, p + 1, static_cast<int*>(output.p), p + 2},
                    round);
    int position = 17;
    auto actual  = decoder.speculate(2, position);
    std::vector<int> expected{72};
    for (int r = 0; r < 2; ++r) {
        for (int i = 1; i <= matches + 1; ++i) { expected.push_back(i); }
    }
    expected.pop_back();
    auto stats = decoder.stats();
    if (actual != expected || position != 17 + 2 * (matches + 1) ||
        from_device_i32(scalars, 3)[0] != matches + 1 || stats.rounds != 2 ||
        stats.drafted != 2 * k || stats.accepted != 2 * matches) {
        throw std::runtime_error("incorrect tokens, pending state or stats");
    }
    if (keep) {
        auto column = from_device<std::uint16_t>(round.carried, width);
        for (int j = 0; j < width; ++j) {
            if (column[j] != matches * 131 + j) { throw std::runtime_error("incorrect carry"); }
        }
    }
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        DeviceContext device;
        DeviceArena work(1 << 20);
        for (int k : {1, 8, 31, 32, 33, 65}) {
            for (int n : {0, k / 2, k}) {
                check(device, work, k, n, 2816, true);
                check(device, work, k, n, 1025, true);
                check(device, work, k, n, 4096, false);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "speculation acceptance: " << e.what() << '\n';
        return 1;
    }
}
