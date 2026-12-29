// A MoE layer both paths read, by the width of the call (execution::GenericMoeParameters::wide): on
// one set of NVFP4 banks a prompt's call and a round SparseMoe's prompt kernels take give
// SparseMoe's bytes, a narrower round the generic moe Op's, each in the workspace the planner
// reserves for it, eagerly and replayed from a graph. The two paths read the same stored rows:
// their outputs agree within what their activations' bits leave.

#include "core/arena.h"
#include "core/device.h"
#include "core/weight.h"
#include "models/qwen3_5/execution/ffn.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/sparse_moe.h"
#include "ops/common/native_nvfp4.h"
#include "support/cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninferno;
namespace ex = ninferno::models::qwen3_5::execution;

constexpr std::int32_t kHidden = 2048, kExperts = 256, kInter = 512;

int failures = 0;

void check(bool condition, const std::string& what) {
    if (condition) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

std::uint16_t bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

float from_bf16(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float out                = 0;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

DeviceBuffer random_bf16(std::size_t values, float extent, std::uint32_t seed) {
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> uniform(-extent, extent);
    std::vector<std::uint16_t> host(values);
    for (auto& v : host) { v = bf16(uniform(random)); }
    DeviceBuffer out(values * 2);
    out.copy_from_host(host.data(), out.bytes);
    return out;
}

// A stack of matrices of `divisor_rows` rows, each with its own divisor: random codes, scales of a
// narrow range of E4M3's normal values.
struct Bank {
    DeviceBuffer storage;
    Weight weight{};

    Bank(std::int32_t n, std::int32_t k, std::int32_t divisor_rows, std::uint32_t seed)
        : storage(bytes(n, k, divisor_rows)) {
        const std::size_t codes = static_cast<std::size_t>(n) * k / 2, scales = codes / 8;
        std::vector<std::uint8_t> host(storage.bytes);
        std::mt19937_64 random(seed);
        for (std::size_t i = 0; i + 8 <= codes; i += 8) {
            const std::uint64_t word = random();
            std::memcpy(host.data() + i, &word, 8);
        }
        for (std::size_t i = 0; i < scales; ++i) {
            host[codes + i] = static_cast<std::uint8_t>(0x30 + random() % 16);
        }
        std::vector<float> divisors(static_cast<std::size_t>(n / divisor_rows));
        for (std::size_t i = 0; i < divisors.size(); ++i) {
            divisors[i] = 32.0F * (1.0F + 0.25F * static_cast<float>(i % 7));
        }
        std::memcpy(host.data() + codes + scales, divisors.data(), divisors.size() * sizeof(float));
        storage.copy_from_host(host.data(), host.size());

        auto* const base            = static_cast<std::uint8_t*>(storage.p);
        weight.payload              = base;
        weight.payload_bytes        = storage.bytes;
        weight.qtype                = QType::NVFP4;
        weight.layout               = QuantLayout::BlockScaleK16M128x4;
        weight.scale_dtype          = DType::FP8_E4M3FN;
        weight.group_size           = 16;
        weight.group                = 16;
        weight.ndim                 = 2;
        weight.shape[0]             = n;
        weight.shape[1]             = k;
        weight.padded_shape[0]      = n;
        weight.padded_shape[1]      = k;
        weight.qdata                = base;
        weight.scales               = base + codes;
        weight.n                    = n;
        weight.k                    = k;
        weight.weight_scale_divisor = divisors[0];
        weight.input_scale_divisor  = 3.5F;
        weight.weight_divisors      = base + codes + scales;
        weight.weight_divisor_rows  = divisor_rows;
    }

    static std::size_t bytes(std::int32_t n, std::int32_t k, std::int32_t divisor_rows) {
        const std::size_t codes = static_cast<std::size_t>(n) * k / 2;
        return codes + codes / 8 + static_cast<std::size_t>(n / divisor_rows) * sizeof(float);
    }
};

Weight dense(void* data, std::int32_t n, std::int32_t k) {
    Weight w{};
    w.payload = w.qdata = data;
    w.payload_bytes     = static_cast<std::size_t>(n) * k * 2;
    w.qtype             = QType::BF16;
    w.layout            = QuantLayout::Contiguous;
    w.ndim              = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    return w;
}

double relative_l2(const std::vector<std::uint16_t>& got, const std::vector<std::uint16_t>& want) {
    double error = 0, norm = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double w = from_bf16(want[i]), d = from_bf16(got[i]) - w;
        error += d * d;
        norm += w * w;
    }
    return std::sqrt(error / norm);
}

void run(DeviceContext& context) {
    DeviceBuffer router = random_bf16(static_cast<std::size_t>(kExperts + 1) * kHidden, 0.5F, 11);
    const Bank gate_up(kExperts * 2 * kInter, kHidden, kInter, 21);
    const Bank down(kExperts * kHidden, kInter, kHidden, 22);
    const Bank shared_gate_up(2 * kInter, kHidden, 2 * kInter, 23);
    const Bank shared_down(kHidden, kInter, kHidden, 24);

    const ops::SparseMoeWeights sparse{dense(router.p, kExperts + 1, kHidden), gate_up.weight,
                                       down.weight, shared_gate_up.weight, shared_down.weight};
    ops::MoeWeights generic;
    generic.router         = dense(router.p, kExperts, kHidden);
    generic.shared_gate    = dense(static_cast<std::uint8_t*>(router.p) +
                                       static_cast<std::size_t>(kExperts) * kHidden * 2,
                                   1, kHidden);
    generic.gate_up        = gate_up.weight;
    generic.down           = down.weight;
    generic.shared_gate_up = shared_gate_up.weight;
    generic.shared_down    = shared_down.weight;
    generic.expert_policy = generic.shared_policy = ops::LinearPolicy::AllowA4;
    ops::MoeConfig config;
    config.top_k          = 8;
    config.scoring        = ops::MoeScoring::Softmax;
    config.renormalize    = true;
    config.activation     = ops::MoeActivation::SwiGlu;
    config.gate_up_layout = ops::MoeGateUpLayout::Concatenated;
    check(ops::sparse_moe_wide_only(generic), "the NVFP4 layer is not one taken by width");

    const ex::FfnParameters by_width = ex::GenericMoeParameters{generic, config, sparse};
    const ex::FfnParameters narrow   = ex::GenericMoeParameters{generic, config, std::nullopt};
    const ex::FfnParameters fused    = sparse;

    const auto execution      = context.execution_view();
    const cudaStream_t stream = execution.stream;
    for (const bool prefill : {true, false}) {
        const ops::ScopedPrefillRoutes phase(prefill);
        const std::int32_t from = ops::sparse_moe_prompt_kernels_from(QType::NVFP4, QType::NVFP4);
        check(prefill ? from == 1 : from > 8, "the first width of SparseMoe's prompt kernels");
        const auto bytes = [](const ex::FfnParameters& p, std::int32_t first, std::int32_t last) {
            return ex::ffn_workspace_bytes(p, first, last);
        };
        check(bytes(by_width, from, 1024) == bytes(fused, from, 1024),
              "the wide calls' workspace is not SparseMoe's");
        if (!prefill) {
            check(bytes(by_width, 1, from - 1) == bytes(narrow, 1, from - 1),
                  "the narrow calls' workspace is not the generic Op's");
            check(bytes(by_width, 1, 1024) ==
                      std::max(bytes(narrow, 1, from - 1), bytes(fused, from, 1024)),
                  "the workspace of all widths is not the larger of the two paths'");
        }
        for (const std::int32_t tokens : {1, 2, 3, 8, 12, 13, 16, 17, 40, 64, 300}) {
            const bool sparse             = tokens >= from;
            const ex::FfnParameters& path = sparse ? fused : narrow;
            const std::string label =
                std::string(prefill ? "prompt" : "round") + " T=" + std::to_string(tokens);
            const auto values   = static_cast<std::size_t>(tokens) * kHidden;
            DeviceBuffer x_data = random_bf16(values, 1.0F, 100U + tokens);
            DeviceBuffer seed   = random_bf16(values, 0.25F, 200U + tokens);
            DeviceBuffer y_data(values * 2);
            const Tensor x(x_data.p, DType::BF16, {kHidden, tokens});
            Tensor y(y_data.p, DType::BF16, {kHidden, tokens});
            const auto call = [&](const ex::FfnParameters& p, bool store, bool replay) {
                WorkspaceArena arena(ex::ffn_workspace_bytes(p, tokens, tokens));
                CUDA_CHECK(
                    cudaMemcpyAsync(y.data, seed.p, seed.bytes, cudaMemcpyDeviceToDevice, stream));
                if (replay) {
                    cudaGraph_t graph    = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                    ex::ffn(x, p, y, {}, arena, execution, false, store);
                    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphLaunch(exec, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CUDA_CHECK(cudaGraphExecDestroy(exec));
                    CUDA_CHECK(cudaGraphDestroy(graph));
                } else {
                    ex::ffn(x, p, y, {}, arena, execution, false, store);
                }
                std::vector<std::uint16_t> out(values);
                CUDA_CHECK(
                    cudaMemcpyAsync(out.data(), y.data, y.bytes(), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                return out;
            };
            for (const bool store : {false, true}) {
                const auto want = call(path, store, false);
                check(call(by_width, store, false) == want,
                      label + ": the call's bytes are not its path's");
                check(call(by_width, store, true) == want,
                      label + ": a graph's replay differs from the eager call");
                if (!store) { continue; }
                const double apart = relative_l2(call(sparse ? narrow : fused, store, false), want);
                std::printf("  %s: the paths are %.4f apart\n", label.c_str(), apart);
                check(apart < 0.35, label + ": the two paths do not read the same rows");
            }
        }
    }
}

} // namespace

int main() {
    int count = 0;
    if (cuda_unavailable(cudaGetDeviceCount(&count))) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (!ops::detail::kNativeNvfp4) {
        std::cout << "SKIP: this build has no NVFP4 SparseMoe (sm_120a)\n";
        return 77;
    }
    try {
        DeviceContext context;
        run(context);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " moe by width\n";
    return failures == 0 ? 0 : 1;
}
