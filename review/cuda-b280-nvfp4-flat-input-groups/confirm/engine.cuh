#include "core/weight.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_tma_launch.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail::stock {
namespace {

template <Nvfp4ScaleLayout Layout>
void launch_quantize(const __nv_bfloat16* x, int ldx, int k, int tokens, float input_scale_divisor,
                     Nvfp4A4Workspace workspace, cudaStream_t stream) {
    constexpr int kThreads = 256;
    constexpr bool kTiled  = Layout != Nvfp4ScaleLayout::RowMajor;
    const int groups       = kTiled ? round_up(k, kNvfp4ScaleTileValues) / 16 : k / 16;
    const int rows         = kTiled ? nvfp4_a4_padded_tokens(tokens, Layout) : tokens;
    if (workspace.scale_bytes < static_cast<std::size_t>(rows) * static_cast<std::size_t>(groups))
        throw std::invalid_argument("nvfp4 A4 scales need a plane allocated over whole tiles");
    nvfp4_a4_quantize_kernel<kThreads, Layout>
        <<<div_up(rows * groups, kThreads), kThreads, 0, stream>>>(x, ldx, k, workspace.codes,
                                                                   workspace.scales, tokens, rows,
                                                                   groups, input_scale_divisor);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_nvfp4_a4_quantize(const void* x, int ldx, int k, int tokens, float input_scale_divisor,
                              Nvfp4A4Workspace workspace, Nvfp4ScaleLayout layout,
                              cudaStream_t stream) {
    if (workspace.codes == nullptr || workspace.scales == nullptr)
        throw std::invalid_argument("nvfp4 A4 requires caller workspace");
    const auto run = [&]<Nvfp4ScaleLayout Layout>() {
        launch_quantize<Layout>(static_cast<const __nv_bfloat16*>(x), ldx, k, tokens,
                                input_scale_divisor, workspace, stream);
    };
    switch (layout) {
    case Nvfp4ScaleLayout::RowMajor:
        return run.template operator()<Nvfp4ScaleLayout::RowMajor>();
    case Nvfp4ScaleLayout::Tiled128:
        return run.template operator()<Nvfp4ScaleLayout::Tiled128>();
    case Nvfp4ScaleLayout::Tiled256:
        return run.template operator()<Nvfp4ScaleLayout::Tiled256>();
    }
}

} // namespace ninferno::ops::detail

#include "core/weight.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_tma_launch.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail {
namespace {

// Row-major input, code and scale planes have the same
// linear group index. No row or padded tile coordinates are needed.
constexpr int kFlatGroups = 128;

__global__ __launch_bounds__(kFlatGroups, 4) void flat_a4(const __nv_bfloat16* __restrict__ input,
                                                          std::uint8_t* __restrict__ codes,
                                                          std::uint8_t* __restrict__ scales,
                                                          std::int64_t groups, float divisor) {
    const auto task = static_cast<std::int64_t>(blockIdx.x) * kFlatGroups + threadIdx.x;
    if (task >= groups) return;
    const auto q = pack_a4_group(input + task * 16, divisor);
    store_vec(codes + task * 8, make_uint2(q.codes_lo, q.codes_hi));
    scales[task] = q.scale;
}

template <Nvfp4ScaleLayout Layout>
void launch_quantize(const __nv_bfloat16* x, int ldx, int k, int tokens, float input_scale_divisor,
                     Nvfp4A4Workspace workspace, cudaStream_t stream) {
    constexpr int kThreads = 256;
    constexpr bool kTiled  = Layout != Nvfp4ScaleLayout::RowMajor;
    const int groups       = kTiled ? round_up(k, kNvfp4ScaleTileValues) / 16 : k / 16;
    const int rows         = kTiled ? nvfp4_a4_padded_tokens(tokens, Layout) : tokens;
    if (workspace.scale_bytes < static_cast<std::size_t>(rows) * static_cast<std::size_t>(groups))
        throw std::invalid_argument("nvfp4 A4 scales need a plane allocated over whole tiles");
    if constexpr (!kTiled) {
        if (ldx == k) {
            const auto n      = static_cast<std::int64_t>(rows) * groups;
            const auto blocks = static_cast<unsigned>((n + kFlatGroups - 1) / kFlatGroups);
            flat_a4<<<blocks, kFlatGroups, 0, stream>>>(x, workspace.codes, workspace.scales, n,
                                                        input_scale_divisor);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    nvfp4_a4_quantize_kernel<kThreads, Layout>
        <<<div_up(rows * groups, kThreads), kThreads, 0, stream>>>(x, ldx, k, workspace.codes,
                                                                   workspace.scales, tokens, rows,
                                                                   groups, input_scale_divisor);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_nvfp4_a4_quantize(const void* x, int ldx, int k, int tokens, float input_scale_divisor,
                              Nvfp4A4Workspace workspace, Nvfp4ScaleLayout layout,
                              cudaStream_t stream) {
    if (workspace.codes == nullptr || workspace.scales == nullptr)
        throw std::invalid_argument("nvfp4 A4 requires caller workspace");
    const auto run = [&]<Nvfp4ScaleLayout Layout>() {
        launch_quantize<Layout>(static_cast<const __nv_bfloat16*>(x), ldx, k, tokens,
                                input_scale_divisor, workspace, stream);
    };
    switch (layout) {
    case Nvfp4ScaleLayout::RowMajor:
        return run.template operator()<Nvfp4ScaleLayout::RowMajor>();
    case Nvfp4ScaleLayout::Tiled128:
        return run.template operator()<Nvfp4ScaleLayout::Tiled128>();
    case Nvfp4ScaleLayout::Tiled256:
        return run.template operator()<Nvfp4ScaleLayout::Tiled256>();
    }
}

} // namespace ninferno::ops::detail
