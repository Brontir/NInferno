#include "ops/linear/q4/q4_sliced_k_launch.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <initializer_list>

namespace {

using namespace ninferno::ops;
using namespace ninferno::ops::detail;

// Mirror the gate and up row pairing, independently of any model dimensions.
struct PairedRows {
    static constexpr int kOutputRowsPerCta = 16;

    int output_rows(int rows) const { return rows / 2; }
};

bool check_layout() {
    using S = Q4A16SlicedKMmaSchedule<32, 8, 4, 1, Cache::cg, Cache::ca, 4, 0, 8,
                                      Q4SlicedKReduction::Pairwise>;
    alignas(16) __nv_bfloat16 x[8]{};
    alignas(16) std::uint8_t data[32]{};
    for (int rows : {16, 32, 48, 64, 96}) {
        for (int k : {256, 384, 512}) {
            for (int off : {0, 2, 4, 8, 12, 16}) {
                Q4LinearOperands a{x, data, data + off, rows, k, 6, k};
                try {
                    validate_q4_operands(a);
                    if (off % 4 != 0) return false;
                } catch (const std::invalid_argument&) {
                    if (off % 4 == 0) return false;
                    continue;
                }
                const bool expected = rows % 32 == 0 && k % 256 == 0 && off % 8 == 0;
                if (q4_sliced_k_full_layout<S>(a, PairedRows{}) != expected) return false;
                a.padded_k += 128;
                if (q4_sliced_k_full_layout<S>(a, PairedRows{})) return false;
            }
        }
    }
    return true;
}

#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH == 75
// With code 1 throughout a group and X equal to the one-based token,
// the exact output is (row+1)*(token+1). Read the raw fragments before
// any masking or SiLU to check every live and inactive activation.
struct Fixture {
    alignas(16) __nv_bfloat16 x[32 * 256];
    alignas(16) std::uint8_t codes[32 * 128];
    alignas(16) __half scales[32 * 4];
};

__global__ void fill_fixture(Fixture* f) {
    for (int t = 0; t < 32; ++t) f->x[t * 256 + threadIdx.x] = __float2bfloat16_rn(float(t + 1));
    for (int i = threadIdx.x; i < 32 * 128; i += 256) f->codes[i] = 0x11;
    if (threadIdx.x < 32 * 4)
        f->scales[threadIdx.x] = __float2half_rn(float(threadIdx.x / 4 + 1) / 256);
}

template <int R>
struct ProbeRows {
    static constexpr int kOutputRowsPerCta = R / 2;

    __device__ int weight_row(int begin, int local) const { return begin + local; }
};

struct CheckOutput {
    __device__ void store_fragment(unsigned* errors, int row, int token, float4 value, int rows,
                                   int limit) const {
        const auto expected = [=](int r, int t) {
            const int v = t < limit ? t + 1 : limit;
            return float((r + 1) * v);
        };
        if (row + 8 >= rows || value.x != expected(row, token) ||
            value.y != expected(row, token + 1) || value.z != expected(row + 8, token) ||
            value.w != expected(row + 8, token + 1))
            atomicAdd(errors, 1u);
    }
};

template <int T>
void check_tile(Fixture* f, unsigned* errors, cudaStream_t stream) {
    constexpr int R = T == 8 ? 16 : 32;
    using S  = Q4A16SlicedKMmaSchedule<R, T, 4, 1, Cache::cg, Cache::ca, T <= 16 ? 4 : 3, 256, T,
                                       Q4SlicedKReduction::Pairwise>;
    auto run = [&]<bool FullTokens>(int t) {
        q4_a16_sliced_k_mma_kernel<S, true, FullTokens><<<1, S::kThreads, 0, stream>>>(
            f->x, f->codes, reinterpret_cast<const std::uint8_t*>(f->scales), errors, CheckOutput{},
            R, 256, t, 256, 0, ProbeRows<R>{});
    };
    for (int t = T == 8 ? 2 : T - 7; t < T; ++t) run.template operator()<false>(t);
    run.template operator()<true>(T);
}
#endif

// Small signed integers are exact in both formats. Build the expected pair from
// the signed integers, without using the packed decoder or its constants.
__device__ unsigned expected_pair(int x, int y) {
    if constexpr (NINFERNO_SM75_MMA) {
        const auto v = __floats2half2_rn(static_cast<float>(x), static_cast<float>(y));
        return *reinterpret_cast<const unsigned*>(&v);
    } else {
        const auto v = __floats2bfloat162_rn(static_cast<float>(x), static_cast<float>(y));
        return *reinterpret_cast<const unsigned*>(&v);
    }
}

__global__ void compare_packets(unsigned* failures) {
    const unsigned pair = blockDim.x * blockIdx.x + threadIdx.x;
    // Exercise every possible pair of packed bytes, with different neighbors in
    // the other half. Every byte value occurs in each of the four positions.
    const unsigned word = pair | ((pair ^ 0xa55au) << 16);
    unsigned original[4], actual[4];
    Q4MmaDecodeAtom::decode_eight(word, original);
    q4_sliced_k_prepare_a(word, actual);
    for (int i = 0; i < 4; ++i) {
        const auto code = [](unsigned nibble) {
            const int v = static_cast<int>(nibble & 15u);
            return v < 8 ? v : v - 16;
        };
        const unsigned byte = word >> (8 * i);
        const auto expected = expected_pair(code(byte), code(byte >> 4));
        if (actual[i] != expected || mma_a_bf16(original[i]) != expected) atomicAdd(failures, 1u);
    }
}

} // namespace

int main() {
    if (!check_layout()) return 1;
    std::puts("PASS: Q4 paired row geometry, K tails and scale alignment");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::puts("SKIP: no CUDA device");
        return 0;
    }
    unsigned* mismatches = nullptr;
    if (cudaMalloc(&mismatches, sizeof(unsigned)) != cudaSuccess) return 1;
    cudaStream_t stream{};
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaFree(mismatches);
        return 1;
    }
    unsigned count = 0;
    bool success   = cudaMemsetAsync(mismatches, 0, sizeof(unsigned), stream) == cudaSuccess;
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH == 75
    Fixture* fixture = nullptr;
    success          = success && cudaMalloc(&fixture, sizeof(Fixture)) == cudaSuccess;
#endif
    if (success) {
        compare_packets<<<256, 256, 0, stream>>>(mismatches);
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH == 75
        fill_fixture<<<1, 256, 0, stream>>>(fixture);
        check_tile<8>(fixture, mismatches, stream);
        check_tile<16>(fixture, mismatches, stream);
        check_tile<24>(fixture, mismatches, stream);
        check_tile<32>(fixture, mismatches, stream);
#endif
        success = cudaGetLastError() == cudaSuccess &&
                  cudaMemcpyAsync(&count, mismatches, sizeof(unsigned), cudaMemcpyDeviceToHost,
                                  stream) == cudaSuccess;
    }
    success = cudaStreamSynchronize(stream) == cudaSuccess && success;
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH == 75
    if (fixture) cudaFree(fixture);
#endif
    cudaStreamDestroy(stream);
    cudaFree(mismatches);
    if (!success || count) {
        std::printf("FAIL: Q4 prepared A, %u mismatches, launch and copy %s\n", count,
                    success ? "ok" : "failed");
        return 1;
    }
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH == 75
    std::puts("PASS: Q4 activation packets, T2 to T32 with full and partial tiles");
#endif
    std::puts("PASS: Q4 prepared A equals the original decode and conversion for all 65536 pairs");
    return 0;
}
