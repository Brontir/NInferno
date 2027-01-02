#include "models/qwen3_5/program/long_bias.h"
#include "core/device.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstring>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

int main() {
    if (cuda_unavailable()) return 77;
    constexpr int domain = 248077;
    DeviceContext context;
    WorkspaceArena ws(8 * (domain / 8) + 256);
    (void)ws.alloc_bytes(1);
    std::vector<float> expected(domain * 3, 11.0f);
    auto device    = to_device_f32(expected);
    const auto run = [&](const std::vector<LogitBias>& entries) {
        return models::qwen3_5::try_long_bias(static_cast<float*>(device.p) + domain, domain,
                                              entries, ws, context.stream);
    };
    std::vector<LogitBias> items(256, {77, -100.0f});
    if (run(items)) return 1;
    items.resize(domain / 8 + 1, {77, 13.0f});
    if (run(items)) return 1;
    items.pop_back();
    items[0]     = {0, -100.0f};
    items[20]    = {domain - 1, 100.0f};
    items[114]   = {0, -0.0f};
    items[4096]  = {domain - 1, -1.25f};
    items.back() = {77, -0.0f};
    std::fill_n(expected.begin() + domain, domain, 0.0f);
    for (const auto& item : items) expected[domain + item.token] = item.bias;
    if (!run(items) || ws.used() != 1) return 1;
    context.synchronize();
    const auto got = from_device<float>(device, expected.size());
    if (std::memcmp(got.data(), expected.data(), expected.size() * sizeof(float))) return 1;
    std::fill(items.begin(), items.end(), LogitBias{37, -100.0F});
    items.back().bias = -0.0F;
    std::fill_n(expected.begin() + domain, domain, 0.0f);
    expected[domain + 37] = -0.0F;
    if (!run(items)) return 1;
    context.synchronize();
    const auto one = from_device<float>(device, expected.size());
    return std::memcmp(one.data(), expected.data(), expected.size() * sizeof(float)) != 0;
}
