// ninferno::ops - Qwen4 QSA union-sparse attention (decode and verify, W <= 16).
//
// One CTA per (KV head, split, sequence) streams a contiguous run of the sequence's union of
// attended 4-key blocks, 8 blocks (32 keys) a tile, once for all the sequence's rows: the scores
// of row t at block j are kept when bit t of the block's row mask is set and the key is at or
// before the row's rank. Splits store unnormalized FP32 partials; a merge kernel combines them.
#include "ninferno/ops/qwen4_qsa.h"
#include "ninferno/ops/sigmoid_mul.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/tensor_checks.h"
#include "ops/common/warp.cuh"
#include "ops/kv_cache/append/launch.h"
#include "ops/qwen4_qsa/rows.h"
#include "ops/qwen4_qsa/sparse_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace detail::qsa {
namespace {

constexpr int kHeadDim    = 256;
constexpr int kQueryHeads = 16;
constexpr int kKvHeads    = 2;
constexpr int kGroup      = kQueryHeads / kKvHeads; // 8 query heads a KV head
constexpr int kTileBlocks = 8;
constexpr int kTileKeys   = kTileBlocks * kPool; // 32

struct Partials {
    float* acc;     // [256, 16, W, S, B]
    float* maximum; // [16, W, S, B], log2 units
    float* sum;     // [16, W, S, B]
};

struct UnionView {
    const std::int32_t* blocks; // [blocks, B]
    const std::int32_t* count;  // [B]
    const std::uint32_t* rows;  // [blocks, B]
    int stride;
};

// The split law, shared by the kernel and the merge: at least max(2, V) tiles a split, so the
// partial stores (8 KB per row and split) stay at most a quarter of the KV bytes a split reads.
struct SplitRange {
    int live_splits, begin, end;
};

__device__ __forceinline__ SplitRange split_range(int union_count, int live, int split_cap,
                                                  int split) {
    const int tiles = (union_count + kTileBlocks - 1) / kTileBlocks;
    if (tiles == 0) return {0, 0, 0};
    const int min_tiles = max(2, live);
    const int splits    = min(split_cap, (tiles + min_tiles - 1) / min_tiles);
    const int per       = (tiles + splits - 1) / splits;
    const int begin     = split * per;
    return {splits, begin, min(tiles, begin + per)};
}

// q in the cache's Hadamard basis for FP8 / INT8 K rows: R q = H q / 16 (H the 256-point
// Walsh-Hadamard matrix), rounded to BF16. Grid (16, W, B), 256 threads.
__global__ void __launch_bounds__(kHeadDim)
    qsa_rotate_query_kernel(const __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ out) {
    __shared__ float x[kHeadDim];
    const std::int64_t row =
        (static_cast<std::int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const int d = threadIdx.x;
    x[d]        = __bfloat162float(q[row * kHeadDim + d]);
    __syncthreads();
#pragma unroll
    for (int stride = 1; stride < kHeadDim; stride <<= 1) {
        const float self = x[d], other = x[d ^ stride];
        __syncthreads();
        x[d] = (d & stride) ? other - self : self + other;
        __syncthreads();
    }
    out[row * kHeadDim + d] = __float2bfloat16_rn(x[d] * 0.0625F);
}

template <int RowGroups, int WarpsD, class Codec>
__global__ void __launch_bounds__(RowGroups* WarpsD * 32)
    qsa_sparse_kernel(const __nv_bfloat16* __restrict__ q, Codec codec, RowsView rows,
                      UnionView uni, int split_cap, Partials partials, float scale_log2) {
    constexpr int Warps = RowGroups * WarpsD, Threads = Warps * 32;
    constexpr int DCols = kHeadDim / WarpsD, PVNt = DCols / 8;
    constexpr int QKNt = kTileKeys / 8, QKKs = kHeadDim / 16, PVKs = kTileKeys / 16;
    constexpr bool kQInRegisters = WarpsD >= 2;
    __shared__ __align__(128) __nv_bfloat16 k_s[kTileKeys * kHeadDim];
    __shared__ __align__(128) __half v_s[kTileKeys * kHeadDim];
    __shared__ typename Codec::Shared codec_s;
    __shared__ std::uint32_t mask_s[kTileBlocks];
    __shared__ int block_s[kTileBlocks];
    __shared__ int page_s[kTileBlocks];

    const int kvh = blockIdx.x, split = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, lid = lane & 3;
    const int width = rows.width, live = live_rows(rows, b);
    const int first  = rows.positions[b * width];
    const int count  = uni.count[b];
    const auto range = split_range(count, live, split_cap, split);
    if (range.begin >= range.end) return;

    const int rg = warp / WarpsD, wd = warp % WarpsD, d0 = wd * DCols;
    const int tok[2]       = {2 * rg, 2 * rg + 1};
    const bool tok_live[2] = {tok[0] < live, tok[1] < live};
    const __nv_bfloat16* qrow[2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
        qrow[j] = q + ((static_cast<std::int64_t>(b) * width + tok[j]) * kQueryHeads +
                       kvh * kGroup + gid) *
                          kHeadDim;
    const auto load_qa = [&](int k, unsigned (&a)[4]) {
        const int d = k * 16 + 2 * lid;
        a[0]        = tok_live[0] ? __ldg(reinterpret_cast<const unsigned*>(qrow[0] + d)) : 0U;
        a[1]        = tok_live[1] ? __ldg(reinterpret_cast<const unsigned*>(qrow[1] + d)) : 0U;
        a[2]        = tok_live[0] ? __ldg(reinterpret_cast<const unsigned*>(qrow[0] + d + 8)) : 0U;
        a[3]        = tok_live[1] ? __ldg(reinterpret_cast<const unsigned*>(qrow[1] + d + 8)) : 0U;
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = mma_a_bf16(a[i]);
    };
    [[maybe_unused]] unsigned qf[kQInRegisters ? QKKs : 1][4];
    if constexpr (kQInRegisters) {
#pragma unroll
        for (int k = 0; k < QKKs; ++k) load_qa(k, qf[k]);
    }

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    float row_max[2] = {-INFINITY, -INFINITY}, row_sum[2] = {0.0F, 0.0F};
    const int last_rank[2] = {first + tok[0], first + tok[1]};
    const std::int32_t* table =
        codec.tables + static_cast<std::int64_t>(rows.table_rows[b]) * codec.table_stride;
    const std::int32_t* blocks = uni.blocks + static_cast<std::int64_t>(b) * uni.stride;
    const std::uint32_t* masks = uni.rows + static_cast<std::int64_t>(b) * uni.stride;

    for (int tile = range.begin; tile < range.end; ++tile) {
        if (tid < kTileBlocks) {
            const int e  = tile * kTileBlocks + tid;
            const int j  = e < count ? blocks[e] : -1;
            block_s[tid] = j;
            mask_s[tid]  = j >= 0 ? masks[j] : 0U;
            page_s[tid]  = j >= 0 ? table[j / kPagePools] : 0;
        }
        __syncthreads();
        codec.load_tile(codec_s, k_s, v_s, block_s, page_s, kvh, tid, Threads);
        __syncthreads();

        float s[QKNt][4];
#pragma unroll
        for (int n = 0; n < QKNt; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0F;
#pragma unroll
        for (int k = 0; k < QKKs; ++k) {
            unsigned a[4];
            if constexpr (kQInRegisters) {
                a[0] = qf[k][0];
                a[1] = qf[k][1];
                a[2] = qf[k][2];
                a[3] = qf[k][3];
            } else {
                load_qa(k, a);
            }
#pragma unroll
            for (int n = 0; n < QKNt; ++n) {
                unsigned bf[2];
                const int row = n * 8 + (lane & 7);
                const int d   = k * 16 + ((lane >> 3) & 1) * 8;
                ldmatrix_x2(bf[0], bf[1], smem_addr(k_s + tile_offset(row, d)));
                mma_bf16_prepared(s[n][0], s[n][1], s[n][2], s[n][3], a[0], a[1], a[2], a[3], bf[0],
                                  bf[1]);
            }
        }
        float tile_max[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < QKNt; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = n * 8 + 2 * lid + (e & 1), blk = key / kPool, half = e >> 1;
                const int rank  = block_s[blk] * kPool + (key & (kPool - 1));
                const bool keep = ((mask_s[blk] >> tok[half]) & 1U) && rank <= last_rank[half];
                s[n][e]         = keep ? s[n][e] * codec.score_scale(codec_s, key) : -INFINITY;
                tile_max[half]  = fmaxf(tile_max[half], s[n][e]);
            }
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float m = fmaxf(row_max[h], warp_max<4>(tile_max[h]));
            alpha[h]      = m == -INFINITY ? 1.0F : exp2_approx((row_max[h] - m) * scale_log2);
            row_max[h]    = m;
        }
        unsigned pf[PVKs][4];
        float tile_sum[2] = {0.0F, 0.0F};
#pragma unroll
        for (int n = 0; n < QKNt; ++n) {
            float p[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                p[e] =
                    s[n][e] == -INFINITY ? 0.0F : exp2_approx((s[n][e] - row_max[h]) * scale_log2);
                tile_sum[h] += p[e];
            }
            pf[n / 2][(n % 2) * 2]     = pack_f16x2(p[0], p[1]);
            pf[n / 2][(n % 2) * 2 + 1] = pack_f16x2(p[2], p[3]);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) row_sum[h] = row_sum[h] * alpha[h] + tile_sum[h];
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] *= alpha[0];
            acc[n][1] *= alpha[0];
            acc[n][2] *= alpha[1];
            acc[n][3] *= alpha[1];
        }
#pragma unroll
        for (int n = 0; n < PVNt; ++n)
#pragma unroll
            for (int k = 0; k < PVKs; ++k) {
                unsigned vf[2];
                const int row = k * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                ldmatrix_x2_t(vf[0], vf[1], smem_addr(v_s + tile_offset(row, d0 + n * 8)));
                mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[k][0], pf[k][1], pf[k][2],
                        pf[k][3], vf[0], vf[1]);
            }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        row_sum[h] = warp_sum<4>(row_sum[h]);
        if (tok[h] >= width) continue;
        const std::int64_t pr =
            ((static_cast<std::int64_t>(b) * split_cap + split) * width + tok[h]) * kQueryHeads +
            kvh * kGroup + gid;
        float* out = partials.acc + pr * kHeadDim + d0 + 2 * lid;
#pragma unroll
        for (int n = 0; n < PVNt; ++n)
            *reinterpret_cast<float2*>(out + n * 8) = make_float2(acc[n][2 * h], acc[n][2 * h + 1]);
        if (wd == 0 && lid == 0) {
            partials.maximum[pr] = row_max[h] == -INFINITY ? -INFINITY : row_max[h] * scale_log2;
            partials.sum[pr]     = row_sum[h];
        }
    }
}

// Grid (16, W, B), 256 threads: one output column.
__global__ void __launch_bounds__(kHeadDim)
    qsa_sparse_merge_kernel(Partials partials, RowsView rows, UnionView uni, int split_cap,
                            const __nv_bfloat16* __restrict__ gate,
                            __nv_bfloat16* __restrict__ out) {
    const int h = blockIdx.x, i = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    const int width = rows.width, live = live_rows(rows, b);
    const std::int64_t o =
        ((static_cast<std::int64_t>(b) * width + i) * kQueryHeads + h) * kHeadDim + d;
    if (i >= live) {
        out[o] = __float2bfloat16_rn(0.0F);
        return;
    }
    const int splits = split_range(uni.count[b], live, split_cap, 0).live_splits;
    float m          = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        if (split_range(uni.count[b], live, split_cap, s).begin >=
            split_range(uni.count[b], live, split_cap, s).end)
            continue;
        const std::int64_t pr =
            ((static_cast<std::int64_t>(b) * split_cap + s) * width + i) * kQueryHeads + h;
        if (partials.sum[pr] > 0.0F) m = fmaxf(m, partials.maximum[pr]);
    }
    float num = 0.0F, den = 0.0F;
    for (int s = 0; s < splits; ++s) {
        const auto r = split_range(uni.count[b], live, split_cap, s);
        if (r.begin >= r.end) continue;
        const std::int64_t pr =
            ((static_cast<std::int64_t>(b) * split_cap + s) * width + i) * kQueryHeads + h;
        const float l = partials.sum[pr];
        if (!(l > 0.0F)) continue;
        const float w = exp2f(partials.maximum[pr] - m);
        den += w * l;
        num += w * partials.acc[pr * kHeadDim + d];
    }
    float y = den > 0.0F ? num / den : 0.0F;
    if (gate) y *= 1.0F / (1.0F + expf(-__bfloat162float(gate[o])));
    out[o] = __float2bfloat16_rn(y);
}

int split_capacity(int max_keys, int batch, DeviceExecutionView execution) {
    const auto extent   = selection_extent(max_keys);
    const int max_tiles = (extent.blocks + kTileBlocks - 1) / kTileBlocks;
    const int sms       = std::max(1, execution.multiprocessor_count);
    const int target    = (2 * sms + batch * kKvHeads - 1) / (batch * kKvHeads);
    return std::clamp(target, 1, std::max(1, max_tiles));
}

template <class Codec>
void launch_sparse(const Tensor& q, Codec codec, RowsView rows, UnionView uni, int split_cap,
                   Partials partials, float scale_log2, cudaStream_t stream) {
    const dim3 grid(kKvHeads, split_cap, rows.batch);
    const auto* qp    = static_cast<const __nv_bfloat16*>(q.data);
    const auto launch = [&]<int RowGroups, int WarpsD>() {
        qsa_sparse_kernel<RowGroups, WarpsD, Codec><<<grid, RowGroups * WarpsD * 32, 0, stream>>>(
            qp, codec, rows, uni, split_cap, partials, scale_log2);
    };
    if (rows.width <= 2)
        launch.template operator()<1, 4>();
    else if (rows.width <= 4)
        launch.template operator()<2, 2>();
    else if (rows.width <= 8)
        launch.template operator()<4, 1>();
    else
        launch.template operator()<8, 1>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace
} // namespace detail::qsa

using namespace detail::qsa;

std::size_t qwen4_qsa_sparse_attention_workspace_bytes(std::int32_t max_keys, std::int32_t width,
                                                       std::int32_t batch,
                                                       DeviceExecutionView execution) {
    const std::size_t splits = split_capacity(max_keys, batch, execution);
    const std::size_t rows   = splits * width * batch * kQueryHeads;
    const auto pad           = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
    // The partials, and R q for the quantized caches.
    return pad(rows * kHeadDim * 4) + 2 * pad(rows * 4) +
           pad(std::size_t(width) * batch * kQueryHeads * kHeadDim * 2);
}

void qwen4_qsa_sparse_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                const Qwen4QsaRows& rows, const Qwen4QsaSelection& selection,
                                PagedKVBatchLayerView cache, WorkspaceArena& workspace, Tensor& out,
                                DeviceExecutionView execution, const Tensor* gate) {
    constexpr const char* op = "qwen4_qsa_sparse_attention";
    const int width = q.ne[2], batch = q.ne[3];
    if (q.dtype != DType::BF16 || k.dtype != DType::BF16 || v.dtype != DType::BF16 ||
        out.dtype != DType::BF16 || width <= 0 || width > kQwen4QsaMaxSparseRows || batch <= 0 ||
        cache.head_dim != kHeadDim || cache.num_kv_heads != kKvHeads)
        throw std::invalid_argument(std::string(op) + ": invalid operands");
    require_shape(q, kHeadDim, kQueryHeads, width, batch, op, "q");
    require_shape(out, kHeadDim, kQueryHeads, width, batch, op, "out");
    require_shape(k, kHeadDim, kKvHeads, width, batch, op, "k");
    require_shape(v, kHeadDim, kKvHeads, width, batch, op, "v");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(out, op, "out");
    require_contiguous_nonnull(k, op, "k");
    require_contiguous_nonnull(v, op, "v");
    if (gate) {
        if (gate->dtype != DType::BF16) throw std::invalid_argument(std::string(op) + ": gate");
        require_shape(*gate, kHeadDim, kQueryHeads, width, batch, op, "gate");
        require_contiguous_nonnull(*gate, op, "gate");
    }
    const auto r = rows_view(rows, width, batch, op);
    const auto s = selection_view(selection, width, batch, op);
    const UnionView uni{s.union_blocks, s.union_count, s.block_rows, s.blocks};

    detail::kv_cache_append_batch_launch(k, v, rows.positions, rows.valid_columns, rows.table_rows,
                                         cache, execution.stream);

    const int split_cap   = split_capacity(selection.max_keys, batch, execution);
    auto scope            = workspace.scope();
    const std::int32_t pr = split_cap * width * batch * kQueryHeads;
    Partials partials{static_cast<float*>(workspace.alloc(DType::FP32, {kHeadDim, pr}).data),
                      static_cast<float*>(workspace.alloc(DType::FP32, {pr}).data),
                      static_cast<float*>(workspace.alloc(DType::FP32, {pr}).data)};
    const float scale_log2 = 0.0625F * kLog2E;
    const int stride       = cache.block_tables.ne[0];
    const auto* tables     = static_cast<const std::int32_t*>(cache.block_tables.data);
    // Quantized K rows hold R k: their scores take R q.
    const auto rotated_query = [&]() {
        Tensor rq = workspace.alloc(DType::BF16, {kHeadDim, kQueryHeads, width, batch});
        qsa_rotate_query_kernel<<<dim3(kQueryHeads, width, batch), kHeadDim, 0, execution.stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(rq.data));
        CUDA_CHECK(cudaGetLastError());
        return rq;
    };
    switch (cache.storage) {
    case KvCacheStorage::BFloat16:
        launch_sparse(q,
                      Bf16Codec{tables, stride,
                                static_cast<const __nv_bfloat16*>(cache.k_pages.data),
                                static_cast<const __half*>(cache.v_pages.data)},
                      r, uni, split_cap, partials, scale_log2, execution.stream);
        break;
    case KvCacheStorage::Fp8E4M3Row256:
        launch_sparse(rotated_query(),
                      Fp8Codec{tables, stride, static_cast<const std::uint8_t*>(cache.k_pages.data),
                               static_cast<const std::uint8_t*>(cache.v_pages.data),
                               static_cast<const __half*>(cache.k_scale_pages.data),
                               static_cast<const __half*>(cache.v_scale_pages.data)},
                      r, uni, split_cap, partials, scale_log2, execution.stream);
        break;
    case KvCacheStorage::Int8Group64:
        launch_sparse(rotated_query(),
                      Int8Codec{tables, stride, static_cast<const std::int8_t*>(cache.k_pages.data),
                                static_cast<const std::int8_t*>(cache.v_pages.data),
                                static_cast<const __half*>(cache.k_scale_pages.data),
                                static_cast<const __half*>(cache.v_scale_pages.data)},
                      r, uni, split_cap, partials, scale_log2, execution.stream);
        break;
    default:
        throw std::invalid_argument(std::string(op) +
                                    ": BFloat16, Fp8E4M3Row256 or Int8Group64 KV storage");
    }
    qsa_sparse_merge_kernel<<<dim3(kQueryHeads, width, batch), kHeadDim, 0, execution.stream>>>(
        partials, r, uni, split_cap, gate ? static_cast<const __nv_bfloat16*>(gate->data) : nullptr,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops
