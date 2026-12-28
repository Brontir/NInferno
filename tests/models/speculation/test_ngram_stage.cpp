#include "core/decode_graph.h"
#include "models/speculation/ngram_round.h"
#include "ops/op_tester.h"

#include <numeric>
#include <vector>

using namespace ninferno;
using namespace ninferno::models::speculation;
using namespace ninferno::test;

int main() {
    if (cuda_unavailable()) return 77;
    DeviceContext device;
    NgramRound round(device, 33);
    int failures = 0;
    for (int k : {1, 8, 31, 32, 33}) {
        auto token = to_device(std::vector<int>{512668});
        auto start = to_device(std::vector<int>{8917});
        DeviceBuffer positions((k + 1) * sizeof(int));
        DecodeGraphDefinition definition;
        definition.capture(device.stream, [&]() {
            round.draft(static_cast<const int*>(start.p), static_cast<const int*>(token.p),
                        static_cast<int*>(positions.p), k);
        });
        DecodeGraphExecutable graph;
        graph.instantiate(definition);
        for (int first : {41, 137, 8191}) {
            std::vector<int> expected(k);
            std::iota(expected.begin(), expected.end(), first);
            round.stage(expected);
            graph.launch(device.stream);
            device.synchronize();
            expected.insert(expected.begin(), 512668);
            failures += verify_exact("prompt-lookup replay",
                                     from_device<int>(round.ids(k + 1).data, k + 1), expected);
            std::iota(expected.begin(), expected.end(), 8917);
            failures += verify_exact("prompt-lookup positions",
                                     from_device<int>(positions.p, k + 1), expected);
        }
    }
    return failures ? 1 : 0;
}
