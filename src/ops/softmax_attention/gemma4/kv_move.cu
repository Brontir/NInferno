// Implements: include/ninferno/ops/gemma4_attention.h (gemma4_kv_move)
// One block per layer and batch stripe: its threads copy the row's words of both planes and every
// head. All layers go in one launch, their bindings in the kernel's own parameters, so a graph
// replays it whatever the rows move.
#include "ops/softmax_attention/gemma4/launch.h"

#include "core/device_class.h"
#include "core/device.h" // CUDA_CHECK

#include <algorithm>
#include <cstdint>

namespace ninferno::ops::detail {
namespace {

constexpr int kMoveBlock = 128;

// A layer's binding, packed: the 62 layers of a launch and its other parameters stay within the
// 4 KiB every architecture takes.
struct MoveLayer {
    char* planes[2];  // k, v
    float* scales[2]; // null for BF16 planes
    const std::int32_t* tables;
    const std::int32_t* bindings;
    std::int32_t capacity;
    std::int32_t pages_per_row;
    std::int32_t row_bytes;
    std::uint16_t head_dim;
    std::uint16_t heads;
};

static_assert(sizeof(MoveLayer) == 64);

constexpr int kLayersPerLaunch = 62;

struct MoveArgs {
    MoveLayer layers[kLayersPerLaunch];
    const std::int32_t* from;
    const std::int32_t* to;
    std::int32_t batch;
};

static_assert(sizeof(MoveArgs) <= 4096);

__global__
__launch_bounds__(kMoveBlock) void gemma4_kv_move_kernel(const __grid_constant__ MoveArgs args) {
    const MoveLayer& layer = args.layers[blockIdx.x];
    Gemma4KvAddress address;
    address.capacity      = layer.capacity;
    address.tables        = layer.tables;
    address.pages_per_row = layer.pages_per_row;
    address.bindings      = layer.bindings;
    const int chunks      = layer.row_bytes / static_cast<int>(sizeof(uint4)); // of one row
    const int plane_words = layer.heads * chunks;
    // Row packets are powers of two. Head counts need not be.
    const int shift = __ffs(chunks) - 1;
    for (unsigned row = blockIdx.y; row < static_cast<unsigned>(args.batch); row += gridDim.y) {
        if (args.from[row] < 0) { continue; }
        const int binding = gemma4_kv_binding(address, row);
        const int from    = gemma4_kv_slot(address, binding, args.from[row]);
        const int to      = gemma4_kv_slot(address, binding, args.to[row]);
        // Rows of the planes, as the scale planes count them.
        const std::int64_t first =
            layer.tables ? 0 : static_cast<std::int64_t>(binding) * layer.heads * layer.capacity;
        for (int i = threadIdx.x; i < plane_words; i += blockDim.x) {
            const int head       = i >> shift;
            const int chunk      = i & (chunks - 1);
            const auto rows      = first + static_cast<std::int64_t>(head) * layer.capacity;
            auto* const k        = reinterpret_cast<uint4*>(layer.planes[0]);
            auto* const v        = reinterpret_cast<uint4*>(layer.planes[1]);
            const auto src       = (rows + from) * chunks + chunk;
            const auto dst       = (rows + to) * chunks + chunk;
            const uint4 k_packet = k[src], v_packet = v[src];
            if (chunk == 0 && layer.scales[0] != nullptr) {
                const float sk = layer.scales[0][rows + from], sv = layer.scales[1][rows + from];
                layer.scales[0][rows + to] = sk;
                layer.scales[1][rows + to] = sv;
            }
            k[dst] = k_packet;
            v[dst] = v_packet;
        }
    }
}

} // namespace

void gemma4_kv_move_launch(std::span<const Gemma4KvMove> layers, const Tensor& from,
                           const Tensor& to, cudaStream_t stream) {
    for (std::size_t first = 0; first < layers.size(); first += kLayersPerLaunch) {
        const std::size_t count = std::min<std::size_t>(kLayersPerLaunch, layers.size() - first);
        MoveArgs args{};
        for (std::size_t i = 0; i < count; ++i) {
            const Gemma4KvLayer& cache     = *layers[first + i].cache;
            const Gemma4KvBinding& binding = layers[first + i].binding;
            const std::int32_t head_dim    = cache.k.ne[0];
            args.layers[i] = {{static_cast<char*>(cache.k.data), static_cast<char*>(cache.v.data)},
                              {binding.fp8 ? static_cast<float*>(cache.k_scale.data) : nullptr,
                               binding.fp8 ? static_cast<float*>(cache.v_scale.data) : nullptr},
                              binding.address.tables,
                              binding.address.bindings,
                              binding.address.capacity,
                              binding.address.pages_per_row,
                              binding.fp8 ? head_dim : 2 * head_dim,
                              static_cast<std::uint16_t>(head_dim),
                              static_cast<std::uint16_t>(layers[first + i].kv_heads)};
        }
        args.from  = static_cast<const std::int32_t*>(from.data);
        args.to    = static_cast<const std::int32_t*>(to.data);
        args.batch = from.ne[0];
        // The bindings are independent. Limit the cost of an all-idle replay
        // by keeping at most two waves of stripes over this group of layers.
        const int stripes = std::max(1, 2 * device_class().sms / static_cast<int>(count));
        const dim3 grid(static_cast<unsigned>(count), std::min(args.batch, stripes));
        gemma4_kv_move_kernel<<<grid, kMoveBlock, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninferno::ops::detail
