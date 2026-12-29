#include "ops/linear/ring_exact_board.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/device_class.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_ring_quantize.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace ninferno::test::ring_exact {
namespace {

namespace generic = ninferno::ops::detail::generic;

template <class T>
DeviceBuffer upload(const std::vector<T>& v) {
    DeviceBuffer b(v.size() * sizeof(T));
    b.copy_from_host(v.data(), b.bytes);
    return b;
}

template <class T>
std::vector<T> download(const DeviceBuffer& b) {
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<T> v(b.bytes / sizeof(T));
    b.copy_to_host(v.data(), b.bytes);
    return v;
}

__global__ void swiglu_kernel(const float* gate, const float* up, __nv_bfloat16* out, int count) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) out[i] = __float2bfloat16_rn(generic::generic_silu(gate[i]) * up[i]);
}

} // namespace

std::vector<std::uint16_t> swiglu(const std::vector<float>& gate, const std::vector<float>& up) {
    const DeviceBuffer g = upload(gate), u = upload(up);
    DeviceBuffer out(gate.size() * sizeof(std::uint16_t));
    swiglu_kernel<<<static_cast<unsigned>((gate.size() + 255) / 256), 256>>>(
        static_cast<const float*>(g.p), static_cast<const float*>(u.p),
        static_cast<__nv_bfloat16*>(out.p), static_cast<int>(gate.size()));
    CUDA_CHECK(cudaGetLastError());
    return download<std::uint16_t>(out);
}

Planes quantized(int planes, const std::vector<std::uint16_t>& x, int ldx, int k, int tokens,
                 int columns, int pair, int order, int mins, int parts) {
    const std::size_t stages = static_cast<std::size_t>(k / generic::kRingStageK) * columns;
    const DeviceBuffer in    = upload(x);
    DeviceBuffer codes(stages * generic::kRingStageK);
    DeviceBuffer scales(stages * static_cast<std::size_t>(generic::ring_scale_bytes(planes)));
    DeviceBuffer sums(stages * static_cast<std::size_t>(generic::ring_sum_bytes({.mins = mins})) +
                      sizeof(std::uint16_t));
    DeviceBuffer left(static_cast<std::size_t>(parts + 1) * sizeof(uint4));
    for (DeviceBuffer* b : {&codes, &scales, &sums, &left}) b->fill(0x55);
    const generic::ring::Activation out{.codes  = static_cast<std::uint8_t*>(codes.p),
                                        .scales = static_cast<float*>(scales.p),
                                        .sums   = mins > 0 ? static_cast<std::uint16_t*>(sums.p)
                                                           : nullptr,
                                        .parts  = static_cast<uint4*>(left.p)};
    const auto q      = generic::ring::quantizer(planes, ldx, k, tokens, parts, {pair, order, mins},
                                                 device_class().sms);
    const auto kernel = q.kernel;
    kernel<<<q.ctas, q.threads>>>(static_cast<const __nv_bfloat16*>(in.p), ldx, k, tokens, columns,
                                  {pair, order, mins}, out, parts);
    CUDA_CHECK(cudaGetLastError());
    return {download<std::uint8_t>(codes), download<float>(scales), download<std::uint16_t>(sums),
            download<std::uint32_t>(left)};
}

} // namespace ninferno::test::ring_exact
