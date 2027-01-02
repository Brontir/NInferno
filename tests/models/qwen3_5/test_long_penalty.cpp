#include "models/qwen3_5/program/long_penalty.h"
#include "core/device.h"
#include "ninferno/ops/sampling.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

int main() {
    if (cuda_unavailable()) return 77;
    constexpr int domain = 248077;
    DeviceContext context;
    WorkspaceArena ws(4 * (domain / 4) + 256);
    (void)ws.alloc_bytes(1);
    std::vector<std::int32_t> expected(domain * 3, 11);
    auto device    = to_device_i32(expected);
    const auto run = [&](const std::vector<TokenId>& ids, std::size_t prompt) {
        return models::qwen3_5::try_long_penalty_counts(
            static_cast<std::int32_t*>(device.p) + domain, domain, ids, prompt, ws, context.stream);
    };
    std::vector<TokenId> ids(4096, 77);
    if (run(ids, 113)) return 1;
    ids.resize(domain / 4 + 1, 77);
    if (run(ids, 113)) return 1;
    ids.pop_back();
    ids[0]    = -1;
    ids[20]   = domain;
    ids[114]  = 13;
    ids[4096] = 0;
    std::fill_n(expected.begin() + domain, domain, 0);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0 || ids[i] >= domain) continue;
        auto& count = expected[domain + ids[i]];
        if (i < 113)
            count = ops::kPromptTokenSeen;
        else
            ++count;
    }
    if (!run(ids, 113) || ws.used() != 1) return 1;
    context.synchronize();
    return from_device_i32(device, expected.size()) != expected;
}
