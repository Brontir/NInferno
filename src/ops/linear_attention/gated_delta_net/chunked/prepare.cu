#include "ops/linear_attention/gated_delta_net/chunked/launch.h"
#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"

namespace ninferno::ops::detail::gated_delta_net::chunked {
namespace {

template <bool Normalize>
__device__ __forceinline__ void stage_qk(const Arguments& args, QkChunk& qk, int tid, int start,
                                         int length, int qh) {
    const int row = tid / 16, col = (tid & 15) * 8;
    const auto qo = (static_cast<std::int64_t>(start + row) * args.qk_heads + qh) * kStateDim;

    float q[8]{}, k[8]{};
    if (row < length) {
        const uint4 qp = load_vec<uint4>(args.q + qo + col);
        const uint4 kp = load_vec<uint4>(args.k + qo + col);
        const auto* qb = reinterpret_cast<const __nv_bfloat16*>(&qp);
        const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&kp);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = __bfloat162float(qb[i]);
            k[i] = __bfloat162float(kb[i]);
        }
    }
    if constexpr (Normalize) {
        float qs = 0, ks = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs = fmaf(q[i], q[i], qs);
            ks = fmaf(k[i], k[i], ks);
        }
        qs             = warp_sum<16>(qs);
        ks             = warp_sum<16>(ks);
        const float qi = rsqrtf(qs + kNormEps), ki = rsqrtf(ks + kNormEps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] *= qi;
            k[i] *= ki;
        }
    }
    // A group of eight stays contiguous under vector_index's row XOR.
    alignas(16) __nv_bfloat162 qbits[4], kbits[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        qbits[p] = __floats2bfloat162_rn(q[2 * p], q[2 * p + 1]);
        kbits[p] = __floats2bfloat162_rn(k[2 * p], k[2 * p + 1]);
    }
    const int qk_offset = vector_index(row, col);
    store_vec(qk.q + qk_offset, load_vec<uint4>(qbits));
    store_vec(qk.k + qk_offset, load_vec<uint4>(kbits));
}

template <class Tile>
__device__ __forceinline__ void gate_prefix(const Arguments& args, Tile& sm, ControlChunk& packet,
                                            int tid, int start, int length, int head) {
    const auto off = static_cast<std::int64_t>(start + tid) * args.value_heads + head;
    float g        = tid < length ? args.g[off] : 0.0F;
    sm.beta[tid]   = tid < length ? args.beta[off] : 0.0F;
#pragma unroll
    for (int offset = 1; offset < kChunkSize; offset <<= 1) {
        const float previous = __shfl_up_sync(0xffffU, g, offset, kChunkSize);
        if (tid >= offset) g += previous;
    }
    sm.prefix[tid]     = g;
    packet.prefix[tid] = exp2_approx(g * kLog2E);
    const float last   = __shfl_sync(0xffffU, g, kChunkSize - 1, kChunkSize);
    packet.suffix[tid] = exp2_approx((last - g) * kLog2E);
}

// Both products consume the same represented Q/K that recurrence will load.
template <class Tile>
__device__ __forceinline__ void score_tile(Tile& sm, const QkChunk& qk, ControlChunk& packet,
                                           int lane, bool lower) {
    const auto* a = lower ? qk.k : qk.q;
    float acc[2][4]{};
#pragma unroll
    for (int offset = 0; offset < kStateDim; offset += 16) {
        unsigned af[4];
        ldmatrix_x4(af[0], af[1], af[2], af[3],
                    smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                               offset + (lane >> 4) * 8)));
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            unsigned bf[2];
            ldmatrix_x2(
                bf[0], bf[1],
                smem_addr(qk.k + vector_index(n * 8 + (lane & 7), offset + ((lane >> 3) & 1) * 8)));
            mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], af[0], af[1], af[2], af[3], bf[0],
                     bf[1]);
        }
    }
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = lane / 4 + (i / 2) * 8;
            const int c = n * 8 + (lane & 3) * 2 + (i & 1);
            // Do not evaluate upper-triangle exponentials: g can be strongly negative.
            const float value =
                r >= c ? acc[n][i] * exp2_approx((sm.prefix[r] - sm.prefix[c]) * kLog2E) : 0.0F;
            if (lower)
                sm.lower[r * kChunkSize + c] = r > c ? sm.beta[r] * value : 0.0F;
            else
                packet.mqk[square_index(r, c)] = value;
        }
    }
}

template <class Tile>
__device__ __forceinline__ void solve_column(const Tile& sm, ControlChunk& packet, int c) {
    // Each lane owns its column. Only the unscaled values feed later rows.
    float column[kChunkSize];
#pragma unroll
    for (int r = 0; r < kChunkSize; ++r) {
        float value = r == c ? 1.0F : 0.0F;
#pragma unroll
        for (int j = 0; j < r; ++j) value = fmaf(-sm.lower[r * kChunkSize + j], column[j], value);
        column[r]                        = value;
        packet.solve[square_index(r, c)] = value * sm.beta[c];
    }
}

struct PrepareShared {
    QkChunk qk;
    ControlChunk control;
    float prefix[kChunkSize];
    float beta[kChunkSize];
    float lower[kChunkSize * kChunkSize];
};

template <bool Normalize, class Inputs = Arguments>
__global__
__launch_bounds__(256, (NINFERNO_FMA_MMA || NINFERNO_SM75_MMA ? 4 : 5)) void prepare_kernel(
    const __grid_constant__ Inputs inputs, QkChunk* __restrict__ qk_workspace,
    ControlChunk* __restrict__ control_workspace) {
    const auto& args = chunk_input(inputs);
    if constexpr (std::is_same_v<Inputs, PromptRows>) {
        qk_workspace += blockIdx.y * args.qk_heads;
        control_workspace += blockIdx.y * args.value_heads;
    }
    __shared__ PrepareShared sm;
    const int tid = threadIdx.x, lane = tid & 31;
    const int head = blockIdx.x % args.value_heads, chunk = blockIdx.x / args.value_heads;
    const int start = chunk * kChunkSize, length = min(kChunkSize, args.tokens - start);
    const int group = args.value_heads / args.qk_heads, qh = head / group;
    stage_qk<Normalize>(args, sm.qk, tid, start, length, qh);
    if (tid < 32) sm.control.padding[tid] = 0;
    if (tid < kChunkSize) gate_prefix(args, sm, sm.control, tid, start, length, head);
    __syncthreads();
    if (tid < 64) score_tile(sm, sm.qk, sm.control, lane, tid < 32);
    __syncthreads();
    const int chunks = chunk_count(args.tokens);
    // Only the first value head in a group publishes Q/K. Other producers never read this
    // workspace; the following kernel supplies the only producer/consumer synchronization.
    if (tid >= 32 && head % group == 0) {
        auto* dst =
            reinterpret_cast<uint4*>(qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
        const auto* data = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
        for (int i = tid - 32; i < sizeof(QkChunk) / 16; i += 224) dst[i] = data[i];
    }
    auto& packet    = control_workspace[static_cast<std::int64_t>(head) * chunks + chunk];
    auto* ctrl      = reinterpret_cast<uint4*>(&packet);
    const auto* src = reinterpret_cast<const uint4*>(&sm.control);
    // The solve occupies the leading vectors. Publish the rest independently.
    constexpr int first = sizeof(ControlChunk::solve) / sizeof(uint4);
    static_assert(offsetof(ControlChunk, solve) == 0);
    if (tid >= first && tid < sizeof(ControlChunk) / sizeof(uint4)) ctrl[tid] = src[tid];
    if (tid < kChunkSize) solve_column(sm, packet, tid);
}

// Four warps stage two half tiles. Publish control fields from
// their producers so only the Q/K and gate inputs cross warps.
struct CompactShared {
    QkChunk qk;
    float prefix[kChunkSize];
    float beta[kChunkSize];
    float lower[kChunkSize * kChunkSize];
};

template <bool Normalize>
__global__
__launch_bounds__(128) void compact_kernel(Arguments args, QkChunk* __restrict__ qk_workspace,
                                           ControlChunk* __restrict__ control_workspace) {
    __shared__ CompactShared sm;
    const int tid = threadIdx.x, lane = tid & 31;
    const int head = blockIdx.x % args.value_heads, chunk = blockIdx.x / args.value_heads;
    const int start = chunk * kChunkSize, length = min(kChunkSize, args.tokens - start);
    const int group = args.value_heads / args.qk_heads, qh = head / group;
    stage_qk<Normalize>(args, sm.qk, tid, start, length, qh);
    stage_qk<Normalize>(args, sm.qk, tid + 128, start, length, qh);
    const int chunks = chunk_count(args.tokens);
    auto& packet     = control_workspace[static_cast<std::int64_t>(head) * chunks + chunk];
    if (tid < 32) packet.padding[tid] = 0;
    if (tid < kChunkSize) gate_prefix(args, sm, packet, tid, start, length, head);
    __syncthreads();
    if (tid < 64) score_tile(sm, sm.qk, packet, lane, tid < 32);
    // The lower triangle is produced and read by warp zero only.
    if (tid < 32) {
        __syncwarp();
        if (tid < kChunkSize) solve_column(sm, packet, tid);
    }
    // The following recurrence is the only consumer of either output.
    if (tid >= 32 && head % group == 0) {
        auto* dst =
            reinterpret_cast<uint4*>(qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
        const auto* data = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
        for (int i = tid - 32; i < sizeof(QkChunk) / 16; i += 96) dst[i] = data[i];
    }
}

struct GateTile {
    float prefix[kChunkSize];
    float beta[kChunkSize];
    float lower[kChunkSize * kChunkSize];
};

template <bool Normalize, int G>
__global__
__launch_bounds__(256, 4) void grouped_kernel(Arguments args, QkChunk* __restrict__ qk_workspace,
                                              ControlChunk* __restrict__ control_workspace) {
    __shared__ QkChunk qk;
    __shared__ GateTile gate[G];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int bundles = args.value_heads / G;
    const int group   = args.value_heads / args.qk_heads;
    const int first   = (blockIdx.x % bundles) * G;
    const int chunk = blockIdx.x / bundles, qh = first / group;
    const int start = chunk * kChunkSize, length = min(kChunkSize, args.tokens - start);
    const int chunks = chunk_count(args.tokens);
    auto* out        = control_workspace + static_cast<std::int64_t>(first) * chunks + chunk;
    static_assert(G == 2 || G == 3);
    stage_qk<Normalize>(args, qk, tid, start, length, qh);
    if (warp < G) {
        auto& packet         = out[static_cast<std::int64_t>(warp) * chunks];
        packet.padding[lane] = 0;
        if (lane < kChunkSize)
            gate_prefix(args, gate[warp], packet, lane, start, length, first + warp);
    }
    __syncthreads();
    // Two warps per value head apply independent gates to one shared Q/K tile.
    if (warp < 2 * G) {
        auto& packet = out[static_cast<std::int64_t>(warp / 2) * chunks];
        score_tile(gate[warp / 2], qk, packet, lane, (warp & 1) == 0);
    }
    if (warp >= 2 * G && first % group == 0) {
        auto* dst =
            reinterpret_cast<uint4*>(qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
        const auto* data = reinterpret_cast<const uint4*>(&qk);
#pragma unroll
        for (int p = tid - 64 * G; p < sizeof(QkChunk) / 16; p += 256 - 64 * G) dst[p] = data[p];
    }
    __syncthreads();
    if (warp < G && lane < kChunkSize) {
        solve_column(gate[warp], out[static_cast<std::int64_t>(warp) * chunks], lane);
    }
}
} // namespace

void launch_prepare(const Arguments& args, QkChunk* qk, ControlChunk* control, bool normalize_qk,
                    DeviceExecutionView execution) {
    const unsigned blocks = static_cast<unsigned>(static_cast<std::int64_t>(args.value_heads) *
                                                  chunk_count(args.tokens));
    const auto launch     = [&]<bool Normalize>() {
        const auto stream = execution.stream;
        const int group   = args.value_heads / args.qk_heads;
        // A divisor keeps every block within a single Q/K group. Retain the single-head
        // schedule unless the smaller grid can still feed more than two full SM waves.
        const auto min_blocks = 2 * static_cast<std::int64_t>(execution.multiprocessor_count);
        // Enough tiles for the four-warp form, without giving up
        // cross-head reuse. Keep the synchronous MMA fallbacks intact.
        if constexpr (NINFERNO_BUILD_ARCH >= 80) {
            if (group == 1 && blocks > min_blocks) {
                compact_kernel<Normalize><<<blocks, 128, 0, stream>>>(args, qk, control);
                return;
            }
        }
        if (group % 3 == 0 && blocks / 3 > min_blocks)
            grouped_kernel<Normalize, 3><<<blocks / 3, 256, 0, stream>>>(args, qk, control);
        else if (group % 2 == 0 && blocks / 2 > min_blocks)
            grouped_kernel<Normalize, 2><<<blocks / 2, 256, 0, stream>>>(args, qk, control);
        else
            prepare_kernel<Normalize><<<blocks, 256, 0, stream>>>(args, qk, control);
    };
    if (normalize_qk)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
}

void prepare_prompts(const PromptRows& batch, int count, QkChunk* qk, ControlChunk* control,
                     cudaStream_t stream) {
    prepare_kernel<true>
        <<<dim3(batch.rows[0].value_heads, count), 256, 0, stream>>>(batch, qk, control);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail::gated_delta_net::chunked
