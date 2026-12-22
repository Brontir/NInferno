// A start's duels on a device (ops/generic/route_duel_run.h): the calls a graph captures are
// recorded with their layers' weights and an eager or prefill call is not; a duel times the menu
// and keeps one of it; the selection then answers with the winner; a second start reads the file,
// times nothing and selects alike; a call the budget leaves out keeps its route in later starts.
#include "ops/linear/linear_test_common.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/device_class.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/route_table.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/route_duel.h"
#include "ops/generic/route_duel_run.h"
#include "ops/generic/route_query.h"
#include "support/temp_dir.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

using namespace ninferno;
using namespace ninferno::test;
using namespace ninferno::test::linear;
namespace generic = ninferno::ops::detail::generic;
using namespace generic;

constexpr std::int32_t kRows = 1024, kValues = 5120, kTokens = 4;

int failures = 0;

void check(bool ok, std::string_view what) {
    if (ok) return;
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

struct Layer {
    quantized_weight::PackedWeight host;
    DeviceBuffer payload;
    Weight weight;

    explicit Layer(std::uint32_t seed)
        : host(quantized_weight::make_patterned_weight(QType::GGML_Q4_K, kRows, kValues, seed)),
          payload(host.payload.size()) {
        payload.copy_from_host(host.payload.data(), payload.bytes);
        weight = host.device_weight(payload.p);
    }
};

// Captures one launch of each layer into a graph that never runs.
void capture(const std::vector<Layer>& layers, Tensor& x, Tensor& out, WorkspaceArena& workspace,
             cudaStream_t stream) {
    cudaGraph_t graph = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    for (const Layer& layer : layers) {
        workspace.reset();
        generic::linear(x, layer.weight, out, ops::LinearPolicy::AllowA8, &workspace, stream);
    }
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cuda_check(cudaGraphDestroy(graph), "destroy");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    const auto& device = device_class();
    const ops::ScopedRoutePolicy policy(RoutePolicy::Relative);
    const Problem problem{QType::GGML_Q4_K, ops::LinearPolicy::AllowA8, kRows, kValues,
                          Epilogue::Store};
    if (duel_menu_query(device, problem, kTokens, 1, false, 0).routes.size() < 2) {
        std::cout << "the ranking scores nothing on this board: no duel to test\n";
        return 77;
    }
    const auto selected = [&] {
        return *route_answer_query(device, problem.qtype, problem.policy, problem.epilogue,
                                   problem.n, problem.k, kTokens);
    };

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "stream");
    std::vector<Layer> layers;
    for (std::uint32_t seed = 1; seed <= 3; ++seed) layers.emplace_back(seed);
    DeviceBuffer x_values(static_cast<std::size_t>(kValues) * kTokens * 2);
    DeviceBuffer out_values(static_cast<std::size_t>(kRows) * kTokens * 2);
    x_values.fill(0);
    Tensor x(x_values.p, DType::BF16, {kValues, kTokens});
    Tensor out(out_values.p, DType::BF16, {kRows, kTokens});
    DeviceArena workspace(std::max<std::size_t>(
        workspace_capacity_bytes(problem, &layers.front().weight, kTokens, kTokens), 256));

    const TempDir directory("ninferno-route-duel");
    std::vector<RecordedCall> calls;
    {
        DenseCallRecorder recorder;
        generic::linear(x, layers.front().weight, out, problem.policy, &workspace, stream);
        {
            const ops::ScopedPrefillRoutes prefill(true);
            capture(layers, x, out, workspace, stream);
        }
        check(recorder.calls().empty(), "an eager or prefill call is no round's");
        capture(layers, x, out, workspace, stream);
        calls.assign(recorder.calls().begin(), recorder.calls().end());
    }
    check(calls.size() == 1 && calls[0].tokens == kTokens && calls[0].launches == 3 &&
              calls[0].weights.size() == 3,
          "the captured call is recorded once, with its launches and its layers' weights");

    set_route_duel(TuneMode::On, directory.path(), "1.0");
    const auto without = selected();
    auto report        = hold_duels(calls, 10, stream);
    check(report.held == 1 && report.failed == 0 && report.known + report.left == 0,
          "the call is dueled");
    const auto result = duel_result(problem, kTokens);
    const auto menu   = duel_menu_query(device, problem, kTokens, 1, false, 0).routes;
    check(result && result->route && std::ranges::find(menu, *result->route) != menu.end() &&
              menu[0] == without.route,
          "a route of the menu wins, the call's own route first in it");
    check(result &&
              std::ranges::all_of(result->times_us,
                                  [](const auto& t) { return t.second > 0 && t.second < 1000; }),
          "every route of the menu has a launch's time");
    const auto winner = selected();
    check(result && winner.route == result->route && winner.evidence.source == "duel",
          "the selection answers with the winner");

    set_route_duel(TuneMode::On, directory.path(), "1.0"); // the next start
    check(selected().route == winner.route, "the file gives the next start the same route");
    report = hold_duels(calls, 10, stream);
    check(report.known == 1 && report.held == 0, "the next start times nothing");

    set_route_duel(TuneMode::On, directory.path(), "2.0"); // another driver, and no time at all
    report = hold_duels(calls, 0, stream);
    check(report.left == 1 && report.held == 0 && selected().route == without.route,
          "a call past the budget keeps its route");
    set_route_duel(TuneMode::On, directory.path(), "2.0");
    report = hold_duels(calls, 10, stream);
    check(report.known == 1 && report.held == 0, "in later starts too");

    set_route_duel(TuneMode::Off, {}, "");
    cuda_check(cudaStreamDestroy(stream), "destroy stream");
    if (failures == 0) std::cout << "route duel on a device: ok\n";
    return failures == 0 ? 0 : 1;
}
