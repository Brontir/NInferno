#include "ops/sparse_moe/sparse_moe_route.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
constexpr int kRows    = 521;
constexpr int kExperts = 256;
constexpr int kStride  = kExperts + 1;

struct Output {
    int ids[8];
    float alpha[8];
    float gate;
};

__global__ void compare_routes(const float* scores, Output* actual, Output* expected) {
    using namespace ninferno::ops::detail;
    __shared__ float logits[8];
    const int row  = static_cast<int>(blockIdx.x);
    const float* p = scores + row * kStride;
    sparse_moe_select_top8_warp(p, expected[row].ids, expected[row].alpha, &expected[row].gate,
                                logits);
    __syncwarp();
    sparse_moe_select_prefill(p, actual[row].ids, actual[row].alpha, &actual[row].gate, logits);
}

float make_score(int row, int id) {
    const unsigned seed =
        (static_cast<unsigned>(row) * 2654435761U) ^ (static_cast<unsigned>(id) * 2246822519U);
    switch (row % 8) {
    case 0:
        return id % 2 == 0 ? -0.0F : 0.0F;
    case 1:
        return id % 3 == 0 ? NAN : -INFINITY;
    case 2:
        return (id == 31 || id == 32 || id == 224) ? INFINITY : float(id % 7);
    case 3:
        return id % 32 == row % 32 ? 3.0F : -1.0F;
    case 4:
        return id == row % kExperts ? 2.0F : float(id % 17);
    case 5:
        return id < 8 ? std::nextafter(1.0F, 2.0F) : 1.0F;
    case 6:
        return float(seed % 19);
    default:
        return float((seed >> 8) & 65535U) / 8192.0F - 4.0F;
    }
}
} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) {
        std::puts("SKIP sparse prefill selection without CUDA");
        return 0;
    }
    std::vector<float> scores(kRows * kStride);
    for (int row = 0; row < kRows; ++row) {
        for (int id = 0; id < kStride; ++id) { scores[row * kStride + id] = make_score(row, id); }
    }
    std::vector<Output> results(2 * kRows);
    cudaStream_t stream{};
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return 1;
    float* device_scores   = nullptr;
    Output* device_results = nullptr;
    const auto bytes       = scores.size() * sizeof(float);
    bool ok                = cudaMalloc(&device_scores, bytes) == cudaSuccess &&
              cudaMalloc(&device_results, results.size() * sizeof(Output)) == cudaSuccess &&
              cudaMemcpyAsync(device_scores, scores.data(), bytes, cudaMemcpyHostToDevice,
                              stream) == cudaSuccess;
    if (ok) {
        compare_routes<<<kRows, 32, 0, stream>>>(device_scores, device_results,
                                                 device_results + kRows);
        ok = cudaGetLastError() == cudaSuccess &&
             cudaMemcpyAsync(results.data(), device_results, results.size() * sizeof(Output),
                             cudaMemcpyDeviceToHost, stream) == cudaSuccess;
    }
    ok = cudaStreamSynchronize(stream) == cudaSuccess && ok;
    cudaFree(device_scores);
    cudaFree(device_results);
    cudaStreamDestroy(stream);
    if (!ok) return 1;
    for (int row = 0; row < kRows; ++row) {
        std::array<int, kExperts> order;
        std::iota(order.begin(), order.end(), 0);
        const auto score = [&](int id) {
            const float s = scores[row * kStride + id];
            return std::isnan(s) ? -INFINITY : s;
        };
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return score(a) > score(b); });
        const auto& a = results[row];
        const auto& b = results[row + kRows];
        if (!std::equal(a.ids, a.ids + 8, order.begin()) ||
            std::memcmp(a.ids, b.ids, sizeof(a.ids)) ||
            std::memcmp(a.alpha, b.alpha, sizeof(a.alpha)) ||
            std::memcmp(&a.gate, &b.gate, sizeof(a.gate))) {
            std::fprintf(stderr, "sparse prefill selection differs at row %d\n", row);
            return 1;
        }
    }
    std::printf("OK sparse prefill winner order, alpha and gate on %d rows\n", kRows);
}
