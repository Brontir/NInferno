#include "bench.h"
namespace ac2g {
constexpr int kHeadDim=256;constexpr unsigned kFullWarpMask=0xffffffffu;
template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}
__device__ __forceinline__ float2 bf16x2_to_float2(__nv_bfloat162 value) {
    return __bfloat1622float2(value);
}

__device__ __forceinline__ float2 bf16x2_bits_to_float2(std::uint32_t bits) {
    return bf16x2_to_float2(load_vec<__nv_bfloat162>(&bits));
}

template <int Columns>
__device__ __forceinline__ void hadamard_d32_columns_inplace(float (&values)[Columns], int lane) {
    constexpr unsigned FullMask = 0xffffffffu;

    // (-value) + peer rounds exactly as peer - value, signed zeros included, so the lane's side of
    // the butterfly is a sign rather than a branch: a lane-dependent select around the shuffles
    // made ptxas guard each one with its own divergent branch (a short
    // prompt launch on an RTX 3090 43.7 -> 33.5 us).
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        const float sign = (lane & stride) == 0 ? 1.0f : -1.0f;
#pragma unroll
        for (int column = 0; column < Columns; ++column) {
            const float value = values[column];
            const float peer  = __shfl_xor_sync(FullMask, value, stride);
            values[column]    = __fadd_rn(__fmul_rn(sign, value), peer);
        }
    }
}
template <bool Aligned = false>
__device__ __forceinline__ void load_cache_packet(const __nv_bfloat16* source, int lane,
                                                  float (&values)[8]) {
    if (Aligned || (reinterpret_cast<std::uintptr_t>(source) & 15u) == 0) {
        const uint4 data        = load_vec<uint4>(source + 8 * lane);
        const unsigned words[4] = {data.x, data.y, data.z, data.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto pair   = bf16x2_bits_to_float2(words[j]);
            values[j * 2]     = pair.x;
            values[j * 2 + 1] = pair.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) values[i] = __bfloat162float(source[8 * lane + i]);
    }
}

// Contiguous lanes each own the eight inputs of a local H8. Their five
// cross-lane butterflies are exactly the remaining axes of the same H256.
template <bool Aligned = false>
__device__ __forceinline__ void load_rotated_packet(const __nv_bfloat16* source, int lane,
                                                    float (&values)[8]) {
    load_cache_packet<Aligned>(source, lane, values);
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int j = 0; j < span; ++j) {
                const float lo = values[base + j], hi = values[base + j + span];
                values[base + j]        = __fadd_rn(lo, hi);
                values[base + j + span] = __fsub_rn(lo, hi);
            }
        }
    }
    hadamard_d32_columns_inplace(values, lane);
#pragma unroll
    for (auto& v : values) v = __fmul_rn(v, 0x1p-4f);
}

__global__ void __launch_bounds__(32)
    qsa_rotate_query_kernel(const __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ out) {
    const std::int64_t row =
        (static_cast<std::int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    // Preserve all eight butterfly stages. The first five exchange lanes and
    // the final three exchange the eight registers held by one lane.
    const int lane = threadIdx.x;
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = __bfloat162float(q[row * kHeadDim + i * 32 + lane]);
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = __shfl_xor_sync(kFullWarpMask, x[i], stride);
            x[i]              = (lane & stride) ? other - x[i] : x[i] + other;
        }
    }
#pragma unroll
    for (int step = 1; step < 8; step <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & step) == 0) {
                const float a = x[i], b = x[i + step];
                x[i]        = a + b;
                x[i + step] = a - b;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        out[row * kHeadDim + i * 32 + lane] = __float2bfloat16_rn(x[i] * 0.0625F);
}

// Adjacent packets make the first three butterfly axes local. The other
// five keep their order across lanes. The destination is workspace-aligned.
__global__ void __launch_bounds__(128)
    qsa_packet_query_kernel(const __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ out) {
    const std::int64_t row =
        ((static_cast<std::int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x +
         blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    float x[8];
    load_cache_packet(q + row * kHeadDim, lane, x);
#pragma unroll
    for (int step = 1; step <= 4; step <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & step) == 0) {
                const float a = x[i], b = x[i + step];
                x[i] = __fadd_rn(a, b);
                x[i + step] = __fsub_rn(a, b);
            }
        }
    }
    // A sign flip is exact, so only the sum rounds in either form.
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float side = (lane & step) ? -1.0F : 1.0F;
#pragma unroll
        for (float& a : x) {
            const float peer = __shfl_xor_sync(kFullWarpMask, a, step);
            a = __fmaf_rn(side, a, peer);
        }
    }
#pragma unroll
    for (float& a : x) a = __fmul_rn(a, 0x1p-4f);
    alignas(16) __nv_bfloat162 pairs[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) pairs[j] = __floats2bfloat162_rn(x[2 * j], x[2 * j + 1]);
    store_vec(out + row * kHeadDim + 8 * lane, load_vec<uint4>(pairs));
}





void run() {
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop,0));
    for(int batch:{1,2})for(int H:{16,24})for(int W:{31,32,33,48,63,64,95,128,129,160,192,223,256,319,384,451,512,769,1047,1536,2017})for(int mis:{0,1}) {
        if(mis && W!=33 && W!=128)continue;
        int n=batch*W*H*256;
        Buf<B> q(n+mis),out(n);
        auto x=vals<B>(q.n);
        for(int i=0;i<256;i++)x[i+mis]=B((i%3?-0.f:0.f));
        q.up(x);
        bool take = W>=32 && 4LL*n<=prop.l2CacheSize;
        auto launch=[&](bool b){
            if(b&&take)qsa_packet_query_kernel<<<dim3(H/4,W,batch),128,0,s>>>(q.p+mis,out.p);
            else qsa_rotate_query_kernel<<<dim3(H,W,batch),32,0,s>>>(q.p+mis,out.p);
        };
        std::vector<B> prior;
        check(launch,[&](bool b){
            auto y=out.get();if(b)compare(prior,y);else prior=y;
            for(int j=0;j<batch*W*H;j+=std::max(1,batch*W*H/53)){
                float row[256];
                for(int i=0;i<256;i++)row[i]=float(x[mis+j*256+i]);
                for(int k=1;k<256;k*=2)for(int i=0;i<256;i++)if(!(i&k)){
                    auto l=row[i],r=row[i+k];row[i]=l+r;row[i+k]=l-r;
                }
                for(int i=0;i<256;i++){
                    B a(row[i]/16.f);VALID(!memcmp(&a,&y[j*256+i],2));
                }
            }
            out.reset();
        });
        if(!mis)bench("ac2g",W,batch,H,prop.l2CacheSize,take,(W>=512?10:64),launch);
    }
}

}
namespace ac4g {
constexpr int kPool=4,kQwen4QsaMaxSparseRows=16;
struct RowsView {
    const std::int32_t* positions;
    const std::int32_t* rope;
    const std::int32_t* valid; // null: every row live
    const std::int32_t* table_rows;
    int width;
    int batch;
    int axes;
    int group = 0; // rows a group of the union-sparse attention (0: min(width, 16))
    int first_group = 0; // the group a launch starts at (its grid counts from there)
};

struct SelectionView {
    float* scores;
    std::uint32_t* row_blocks;
    int pools;
    int blocks;
    int words;
    int score_rows; // rows the scores hold: rows [row0, row0 + score_rows) of every sequence
    int row0 = 0;   // the tile the index Op scores and selects (#1577)
};

__device__ __forceinline__ int live_rows(const RowsView& rows, int b) {
    return rows.valid ? max(0, min(rows.width, rows.valid[b])) : rows.width;
}

__host__ __device__ __forceinline__ int row_tile_stride(int width, int group = 0) {
    const int g = group > 0 ? group : kQwen4QsaMaxSparseRows;
    return width < g ? width : g;
}

__host__ __device__ __forceinline__ int row_tiles(int width, int group = 0) {
    const int stride = row_tile_stride(width, group);
    return (width + stride - 1) / stride;
}

inline constexpr int kWarpSize          = 32;
inline constexpr unsigned kFullWarpMask = 0xffffffffu;

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_reduce_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize>
__device__ __forceinline__ float warp_max(float x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(mask, x, offset, Width));
    }
    return x;
}

template <int BlockSize>
__device__ __forceinline__ float block_reduce_sum(float x, float* sums) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int Warps = BlockSize / kWarpSize;

    x = warp_reduce_sum(x);
    if constexpr (Warps == 1) { return x; }

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    if (lane == 0) { sums[warp] = x; }
    __syncthreads();

    x = threadIdx.x < Warps ? sums[lane] : 0.0f;
    if (warp == 0) { x = warp_reduce_sum<Warps>(x); }
    return x;
}

template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}
constexpr int kHeadDim = 256;
constexpr int kKvHeads = 2;

// The query heads a KV head serves: 8 (Qwen4-35B-A3B's 16 heads) or 12 (Qwen3.8-Flash-Next's 24).
// The kernel's MMA rows are a tile's (token, head) pairs in order, row = token * Group + head, 16
// a row group: at Group 8 a row group is two tokens' heads, at 12 the tokens straddle row groups.
constexpr bool supported_group(int group) { return group == 8 || group == 12; }
constexpr int kTileBlocks   = 8;
constexpr int kTileKeys     = kTileBlocks * kPool; // 32
constexpr int kPrefillGroup = 8;                   // rows a group when W > 16
// Under the invariant route profile (--activations exact) a row is a group of its own, its blocks
// in this many splits whatever the call's width, batch, key capacity and card: its tiles, and so
// its bytes, then follow its own selection alone. A launch takes this many rows, so that their
// partials (up to 24 heads x 16 splits x 1 KiB a row) stay within 24 MiB in a prefill chunk of any
// width.
constexpr int kInvariantSplits = 16;
constexpr int kInvariantRows   = 64;

struct Partials {
    float* acc;     // [256, 16, W, S, B]
    float* maximum; // [16, W, S, B], log2 units
    float* sum;     // [16, W, S, B]
};

// The selection's row bitmaps (I32 [words, W, B]); each CTA forms the union of its sequence's rows
// from them, and the CTA of split 0, KV head 0 stores its size for the merge.
struct UnionView {
    const std::uint32_t* row_blocks;
    std::int32_t* count; // [groups]
    int words;
};

struct SplitRange {
    int live_splits, begin, end;
};

__device__ __forceinline__ SplitRange split_range(int union_count, int live, int split_cap,
                                                  int split) {
    const int tiles = (union_count + kTileBlocks - 1) / kTileBlocks;
    if (tiles == 0) return {0, 0, 0};
    const int min_tiles = live <= 2 ? 1 : max(4, live / 2);
    const int splits    = min(split_cap, (tiles + min_tiles - 1) / min_tiles);
    const int per       = (tiles + splits - 1) / splits;
    const int begin     = split * per;
    return {splits, begin, min(tiles, begin + per)};
}

template <bool Short>
__device__ __forceinline__ void
qsa_merge_partials(Partials partials, RowsView rows, UnionView uni, int split_cap,
                   const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ out) {
    const int width = rows.width, row = rows.first_group + blockIdx.z * width + blockIdx.y;
    const int h = blockIdx.x, i = row % width, b = row / width, d = threadIdx.x;
    const int kQueryHeads = gridDim.x, live_all = live_rows(rows, b);
    const int stride = row_tile_stride(width, rows.group), t = i / stride, li = i % stride;
    const int z    = b * row_tiles(width, rows.group) + t - rows.first_group;
    const int live = min(stride, live_all - t * stride);
    const std::int64_t o =
        ((static_cast<std::int64_t>(b) * width + i) * kQueryHeads + h) * kHeadDim + d;
    if (i >= live_all) {
        out[o] = __float2bfloat16_rn(0.0F);
        return;
    }
    // The splits' weights once in shared memory (at most kHeadDim splits), then the columns.
    __shared__ float weight[kHeadDim];
    const int splits = split_range(uni.count[z], live, split_cap, 0).live_splits;
    const std::int64_t row0 =
        (static_cast<std::int64_t>(z) * split_cap * stride + li) * kQueryHeads + h;
    const std::int64_t split_stride = static_cast<std::int64_t>(stride) * kQueryHeads;
    float den, num;
    // Short verification grids can reserve several splits even when the
    // live union has only one. Its sole weight is one for a finite maximum.
    if (Short && splits == 1) {
        const float l = partials.sum[row0];
        den           = isfinite(partials.maximum[row0]) ? l : 0.0F;
        num           = 0.0F + partials.acc[row0 * kHeadDim + d];
    } else {
        float m = -INFINITY, l = 0.0F;
        if (d < splits) {
            const auto r = split_range(uni.count[z], live, split_cap, d);
            if (r.begin < r.end) {
                const auto idx = row0 + d * split_stride;
                if constexpr (Short) {
                    const float m0 = partials.maximum[idx];
                    l              = partials.sum[idx];
                    if (l > 0.0F) m = m0;
                } else {
                    l = partials.sum[idx];
                    if (l > 0.0F) m = partials.maximum[idx];
                }
            }
        }
        // For a short reduction the first warp has every valid term.
        // Larger reductions publish one maximum per warp in separate storage.
        float top = warp_max(m);
        if (splits > 32) {
            __shared__ float maxima[kHeadDim / 32];
            if ((d & 31) == 0) maxima[d >> 5] = top;
            __syncthreads();
            top = -INFINITY;
#pragma unroll
            for (int w = 0; w < kHeadDim / 32; ++w) top = fmaxf(top, maxima[w]);
        }
        const float wgt = l > 0.0F ? exp2f(m - top) : 0.0F;
        __shared__ float den_parts[kHeadDim];
        den_parts[d] = wgt * l;
        weight[d]    = wgt;
        __syncthreads();
        den = 0.0F;
        num = 0.0F;
        // Every thread forms the denominator from the weights' products in split order.
#pragma unroll 8
        for (int sp = 0; sp < splits; ++sp) {
            // Overlap unconditional loads. Empty splits have zero weight.
            const float a = partials.acc[(row0 + sp * split_stride) * kHeadDim + d];
            const float w = weight[sp];
            num += w != 0.0F ? w * a : 0.0F;
        }
        for (int sp = 0; sp < splits; ++sp) den += den_parts[sp];
    }
    float y = den > 0.0F ? num / den : 0.0F;
    if (gate) y *= 1.0F / (1.0F + expf(-__bfloat162float(gate[o])));
    out[o] = __float2bfloat16_rn(y);
}

__global__ void __launch_bounds__(kHeadDim)
    qsa_sparse_merge_kernel(Partials partials, RowsView rows, UnionView uni, int split_cap,
                            const __nv_bfloat16* __restrict__ gate,
                            __nv_bfloat16* __restrict__ out) {
    qsa_merge_partials<false>(partials, rows, uni, split_cap, gate, out);
}

__global__ void __launch_bounds__(kHeadDim, 4)
    qsa_short_merge_kernel(Partials partials, RowsView rows, UnionView uni, int split_cap,
                           const __nv_bfloat16* __restrict__ gate,
                           __nv_bfloat16* __restrict__ out) {
    qsa_merge_partials<true>(partials, rows, uni, split_cap, gate, out);
}

// Invariant calls hold exactly one row per group, at most 16 partials.
// Reproduce both sequential FP32 sums, including the rounding of the
// weighted denominators before addition. Do not fetch an absent split.
__global__ void __launch_bounds__(128)
    qsa_invariant_merge_kernel(Partials partials, RowsView rows, UnionView uni,
                               const __nv_bfloat16* __restrict__ gate,
                               __nv_bfloat16* __restrict__ out) {
    const int z = blockIdx.y, row = rows.first_group + z, h = blockIdx.x;
    const int heads = gridDim.x, lane = threadIdx.x & 31;
    const auto dst = (static_cast<std::int64_t>(row) * heads + h) * kHeadDim + 2 * threadIdx.x;
    if (rows.valid && row % rows.width >= live_rows(rows, row / rows.width)) {
        out[dst] = out[dst + 1] = __float2bfloat16_rn(0.0F);
        return;
    }
    const int tiles  = (uni.count[z] + kTileBlocks - 1) / kTileBlocks;
    const int per    = max(1, (tiles + kInvariantSplits - 1) / kInvariantSplits);
    const auto first = static_cast<std::int64_t>(z) * kInvariantSplits * heads + h;
    float den = 0.0F, x = 0.0F, y = 0.0F;
    // A one-tile row already has its final weight. Preserve the signed-zero
    // addition used in the short kernel.
    if (tiles == 1) {
        const auto v = load_vec<float2>(partials.acc + first * kHeadDim + 2 * threadIdx.x);
        den          = isfinite(partials.maximum[first]) ? partials.sum[first] : 0.0F;
        x            = 0.0F + v.x;
        y            = 0.0F + v.y;
    } else {
        const auto idx  = first + lane * heads;
        const bool live = lane < kInvariantSplits && lane * per < tiles;
        const float l   = live ? partials.sum[idx] : 0.0F;
        const float m   = l > 0.0F ? partials.maximum[idx] : -INFINITY;
        float2 values[kInvariantSplits]{};
#pragma unroll
        for (int sp = 0; sp < kInvariantSplits; ++sp) {
            if (sp * per < tiles) {
                const auto o = (first + sp * heads) * kHeadDim + 2 * threadIdx.x;
                values[sp]   = load_vec<float2>(partials.acc + o);
            }
        }
        const float top  = warp_max(m);
        const float wgt  = l > 0.0F ? exp2f(m - top) : 0.0F;
        const float part = __fmul_rn(wgt, l);
#pragma unroll
        for (int sp = 0; sp < kInvariantSplits; ++sp) {
            const float w = __shfl_sync(kFullWarpMask, wgt, sp);
            den += __shfl_sync(kFullWarpMask, part, sp);
            x += w != 0.0F ? w * values[sp].x : 0.0F;
            y += w != 0.0F ? w * values[sp].y : 0.0F;
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float a = den > 0.0F ? (j ? y : x) / den : 0.0F;
        if (gate) a *= 1.0F / (1.0F + expf(-__bfloat162float(gate[dst + j])));
        out[dst + j] = __float2bfloat16_rn(a);
    }
}




void run() {
    for(int H:{16,24})for(int W:{4,8,9,13,16,19,23,31,32,45,54,64,69,97,128})for(int b:{1,2,4})for(int pools:{1,12,75,135,257,511,513,0}){
        int total=W*b;if(b>1 && total>64)continue;
        if(pools>=9 && pools<509 && (W!=1 && W!=8 && W!=21 && W!=32 && W!=65))continue;
        int stride=std::min(total,64),skip=total-stride,N=stride*16*H;
        Buf<float> acc(size_t(N)*256),mx(N),den(N);
        Buf<int> count(stride),valid(b);
        Buf<B> out(total*H*256),gate(out.n);
        auto a=vals<float>(acc.n),m=vals<float>(N,4),l=vals<float>(N,3);auto g=vals<B>(gate.n,2);
        for(float& x:l)x=std::abs(x)+1.f;
        std::vector<int> cnt(stride,pools?pools:513),v(b,W);
        if(!pools)for(int t=0;t<stride;t++) {
            if(t%13==2)cnt[t]=1;
            if(t%13==3)cnt[t]=80;
            if(t%13==4)cnt[t]=201;
            if(t%13==5)cnt[t]=128;
            if(t%13==6)cnt[t]=0;
            if(t%13==7)cnt[t]=73;
        }
        if(b>1)v[b-1]=pools?W/3:0;
        for(int j=0;j<N;j++)if(j%31==1){m[j]=-INFINITY;l[j]=0;}
        acc.up(a);mx.up(m);den.up(l);count.up(cnt);valid.up(v);gate.up(g);
        Partials partial{acc.p,mx.p,den.p}; RowsView rows{nullptr,nullptr,b==1?nullptr:valid.p,nullptr,W,b,1,1,skip};
        UnionView uni{nullptr,count.p,17};
        auto launch=[&](bool cand){
            dim3 grid(H,stride);
            if(cand&&W>8)qsa_invariant_merge_kernel<<<grid,128,0,s>>>(partial,rows,uni,b==1?gate.p:nullptr,out.p);
            else if(W<=8)qsa_short_merge_kernel<<<grid,256,0,s>>>(partial,rows,uni,16,b==1?gate.p:nullptr,out.p);
            else qsa_sparse_merge_kernel<<<grid,256,0,s>>>(partial,rows,uni,16,b==1?gate.p:nullptr,out.p);
        };
        std::vector<B> prior;
        check(launch,[&](bool cand){
            auto y=out.get();
            if(cand)compare(prior,y);else prior=y;
            for(int r=0;r<stride;r++)for(int h=0;h<H;h++)for(int d=0;d<256;d+=7){
                int tile=(cnt[r]+7)/8,per=std::max(1,(tile+15)/16),row=skip+r;
                int i=(row*H+h)*256+d;
                double num=0,div=0;
                if(row%W<v[row/W])for(int k=0;k*per<tile;k++){
                    int j=(r*16+k)*H+h;double w=std::exp2(double(m[j]));
                    if(l[j]>0){num+=w*a[j*256+d];div+=w*l[j];}
                }
                double gold=div>0?num/div:0;
                if(b==1)gold/=1+std::exp(-double(float(g[i])));
                VALID(std::abs(float(y[i])-gold)<=0.0040*std::abs(gold)+0.000002);
            }
            out.reset();
        });
        bench("ac4g",W,b,H,pools,b==1,total>=32?12:48,launch);
    }
}

}
namespace ac5g {
inline constexpr int kGemma4PageTokensLog2 = 6; // kPagedKVPageSize = 64

struct Gemma4KvAddress {
    std::int32_t capacity        = 0; // rows of one head plane (a page pool: 64 * pages)
    std::int64_t image_elements  = 0; // slot storage: elements of one image, D * capacity * Hkv
    const std::int32_t* tables   = nullptr; // paged: I32 [pages_per_row, table rows]
    std::int32_t pages_per_row   = 0;
    const std::int32_t* bindings = nullptr; // per batch row: its table row or image; null: 0
    const std::int32_t* stored   = nullptr; // per batch row: tokens that write; null: all
};

#ifdef __CUDACC__
// The table row or image of batch row b.
__device__ __forceinline__ int gemma4_kv_binding(const Gemma4KvAddress& a, int b) {
    return a.bindings != nullptr ? a.bindings[b] : 0;
}

// Whether token j of batch row b writes its keys and values (Gemma4KvLayer::stored).
__device__ __forceinline__ bool gemma4_kv_stores(const Gemma4KvAddress& a, int b, int j) {
    return a.stored == nullptr || j < a.stored[b];
}

// Element offset of a binding's planes from the start of the layer's k (or v) tensor.
__device__ __forceinline__ std::int64_t gemma4_kv_plane_offset(const Gemma4KvAddress& a,
                                                               int binding) {
    return a.tables != nullptr ? 0 : static_cast<std::int64_t>(binding) * a.image_elements;
}

// The table row of a paged binding, or null for slot storage.
__device__ __forceinline__ const std::int32_t* gemma4_kv_table(const Gemma4KvAddress& a,
                                                               int binding) {
    return a.tables != nullptr ? a.tables + static_cast<std::int64_t>(binding) * a.pages_per_row
                               : nullptr;
}

// Pool row of absolute position p through one table row.
__device__ __forceinline__ int gemma4_kv_page_slot(const std::int32_t* table, int p) {
    return (table[p >> kGemma4PageTokensLog2] << kGemma4PageTokensLog2) +
           (p & ((1 << kGemma4PageTokensLog2) - 1));
}

// A row's scale sits at (element offset of the row) / D in the scale plane: the scale planes
// are the code planes without their D axis.

// Row of absolute position p inside one head plane of the binding.
__device__ __forceinline__ int gemma4_kv_slot(const Gemma4KvAddress& a, int binding, int p) {
    const std::int32_t* table = gemma4_kv_table(a, binding);
    return table != nullptr ? gemma4_kv_page_slot(table, p) : p % a.capacity;
}
#endif

constexpr int kCopyBlock = 256;

struct CopySide {
    char* planes[2];  // k, v
    float* scales[2]; // null for BF16 planes
    Gemma4KvAddress address;
};

struct CopyArgs {
    CopySide from, to;
    const std::int32_t* positions;
    std::int32_t tokens;
    std::int32_t rows; // the newest first
    std::int32_t row_bytes;
    std::int32_t heads;
};

__global__
__launch_bounds__(kCopyBlock) void old_copy(const __grid_constant__ CopyArgs args) {
    // All supported row widths are powers of two in 16-byte chunks.
    const int chunks = args.row_bytes / static_cast<int>(sizeof(uint4));
    const int shift  = __ffs(chunks) - 1;
    const int head = blockIdx.y, plane = blockIdx.z;
    const int row = static_cast<int>(blockIdx.x) * (kCopyBlock >> shift) + (threadIdx.x >> shift);
    if (row >= args.rows) return;
    const int chunk  = threadIdx.x & (chunks - 1);
    const int newest = args.positions[args.tokens - 1];
    // Where the row lies, in rows from the start of a plane.
    const auto offset = [&](const CopySide& side) {
        const Gemma4KvAddress& at = side.address;
        const int binding         = gemma4_kv_binding(at, 0);
        const std::int64_t image =
            at.tables ? 0 : static_cast<std::int64_t>(binding) * args.heads * at.capacity;
        return image + static_cast<std::int64_t>(head) * at.capacity +
               gemma4_kv_slot(at, binding, newest - row);
    };
    const auto from = offset(args.from), to = offset(args.to);
    reinterpret_cast<uint4*>(args.to.planes[plane])[to * chunks + chunk] =
        reinterpret_cast<const uint4*>(args.from.planes[plane])[from * chunks + chunk];
    if (chunk == 0 && args.from.scales[plane]) {
        args.to.scales[plane][to] = args.from.scales[plane][from];
    }
}

template <bool Fp8Pair>
__global__
__launch_bounds__(kCopyBlock) void gemma4_kv_copy_kernel(const __grid_constant__ CopyArgs args) {
    // All supported row widths are powers of two in 16-byte chunks.
    const int chunks = Fp8Pair ? 16 : args.row_bytes / static_cast<int>(sizeof(uint4));
    const int shift  = __ffs(chunks) - 1;
    const int head = blockIdx.y, plane = blockIdx.z;
    const int row = static_cast<int>(blockIdx.x) * (kCopyBlock >> shift) + (threadIdx.x >> shift);
    if (row >= args.rows) return;
    const int chunk  = threadIdx.x & (chunks - 1);
    const int newest = args.positions[args.tokens - 1];
    // Two adjacent FP8 rows per warp, addressing the same window in ascending order.
    const int p = Fp8Pair ? newest - (args.rows - 1 - row) : newest - row;
    // Where the row lies, in rows from the start of a plane.
    const auto offset = [&](const CopySide& side) {
        const Gemma4KvAddress& at = side.address;
        const int binding         = gemma4_kv_binding(at, 0);
        const std::int64_t image =
            at.tables ? 0 : static_cast<std::int64_t>(binding) * args.heads * at.capacity;
        return image + static_cast<std::int64_t>(head) * at.capacity +
               gemma4_kv_slot(at, binding, p);
    };
    const auto from = offset(args.from), to = offset(args.to);
    if constexpr (Fp8Pair) {
        // Resolve the two addresses once and let both planes' reads overlap.
        const auto src = from * chunks + chunk, dst = to * chunks + chunk;
        const auto k = reinterpret_cast<const uint4*>(args.from.planes[0])[src];
        const auto v = reinterpret_cast<const uint4*>(args.from.planes[1])[src];
        if (chunk == 0) {
            const float k_scale   = args.from.scales[0][from];
            const float v_scale   = args.from.scales[1][from];
            args.to.scales[0][to] = k_scale;
            args.to.scales[1][to] = v_scale;
        }
        reinterpret_cast<uint4*>(args.to.planes[0])[dst] = k;
        reinterpret_cast<uint4*>(args.to.planes[1])[dst] = v;
    } else {
        reinterpret_cast<uint4*>(args.to.planes[plane])[to * chunks + chunk] =
            reinterpret_cast<const uint4*>(args.from.planes[plane])[from * chunks + chunk];
        if (chunk == 0 && args.from.scales[plane]) {
            args.to.scales[plane][to] = args.from.scales[plane][from];
        }
    }
}



void run() {
    for(int H:{1,2,3,4,8})for(int W:{67,256,265,321,455,541,907,1023,1039,1335,1657,2048,4096})for(bool byte:{false,true})for(bool paged:{false,true}){
        if(W==67 && H!=4)continue;
        int ring=paged?1088:1089,C=paged?ring+64:ring,rows=std::min(W,ring),D=256,P=D*(byte?1:2);
        int newest=3219+W-1, pages=newest/64+1;
        Buf<int> pos(W),tab(2*pages),binding(1);std::vector<int> t(tab.n),p(W);
        for(int i=0;i<pages;i++)t[pages+i]=1+(i*7%(ring/64));
        for(int i=0;i<W;i++)p[i]=newest-W+1+i;
        pos.up(p);tab.up(t);binding.up({1});
        size_t inrows=size_t(H)*W,outrows=size_t(H)*C*(paged?1:2);
        Buf<char> input(inrows*P*2),dst(outrows*P*2);
        Buf<float> scales(inrows*2),outscales(outrows*2);
        std::vector<char> src(input.n);
        auto scl=vals<float>(scales.n);
        // Fill distinct packet words without spending GPU time on host random generation.
        for(size_t i=0;i<src.size();i+=8){
            std::uint64_t w=(i+seed)*0x9e3779b97f4a7c15ULL;memcpy(src.data()+i,&w,8);
        }
        input.up(src);scales.up(scl);
        auto gold=blank<char>(dst.n);auto sg=blank<float>(outscales.n);
        for(int side=0;side<2;side++)for(int h=0;h<H;h++)for(int j=0;j<rows;j++){
            int a=newest-j;
            int x=(side*H+h)*W+(a%W),y=side*outrows+h*C+(paged?(t[pages+a/64]*64+(a%64)):H*C+(a%C));
            memcpy(gold.data()+y*P,src.data()+x*P,P);if(byte)sg[y]=scl[x];
        }
        CopyArgs ca{};
        for(int j=0;j<2;j++){
            ca.from.planes[j]=input.p+j*inrows*P;ca.to.planes[j]=dst.p+j*outrows*P;
            if(byte){ca.from.scales[j]=scales.p+j*inrows;ca.to.scales[j]=outscales.p+j*outrows;}
        }
        ca.from.address.capacity=W;ca.to.address.capacity=C;ca.to.address.bindings=binding.p;
        if(paged){ca.to.address.tables=tab.p;ca.to.address.pages_per_row=pages;}
        ca.positions=pos.p;ca.tokens=W;ca.rows=rows;ca.row_bytes=P;ca.heads=H;
        auto launch=[&](bool cand){
            int n=(rows*P+4095)/4096;
            if(cand&&byte&&H<=4)gemma4_kv_copy_kernel<true><<<dim3(n,H),256,0,s>>>(ca);
            else if(cand)gemma4_kv_copy_kernel<false><<<dim3(n,H,2),256,0,s>>>(ca);
            else old_copy<<<dim3(n,H,2),256,0,s>>>(ca);
        };
        check(launch,[&](bool){compare(gold,dst.get());compare(sg,outscales.get());dst.reset();outscales.reset();});
        bench("ac5g",W,1,H,P,paged,16,launch);
    }
}

}
namespace dsa5 {
template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}
struct DsaSelectSplit {
    int chunks = 1; // blocks a column; one: the kernel that walks the column alone
    int keys   = 0; // the scores a chunk takes
};

inline constexpr int kDsaChunkStep       = 1024; // a key a thread
inline constexpr int kDsaMinChunkKeys    = 4 * kDsaChunkStep;
inline constexpr int kDsaSplitPasses     = 5;    // a split's launches: four digits and the set
inline constexpr int kDsaSplitMaxWaves   = 4;    // the most blocks of a split an SM is given
inline constexpr int kDsaSplitLaunchKeys = 8192; // the walk its four further launches cost

// Both forms walk a column's scores five times, so the split wins by the longest walk an SM is
// given: its blocks times their keys, a block's start and its sums over the chunks counted as the
// least chunk.
[[nodiscard]] constexpr DsaSelectSplit dsa_select_split(int max_keys, int columns, int sms) {
    DsaSelectSplit best{1, max_keys};
    if (sms < 1 || columns < 1 || max_keys < 1) return best;
    const auto walk = [&](int chunks, int keys) {
        const std::int64_t blocks = std::int64_t{columns} * chunks;
        return ((blocks - 1) / sms + 1) * (keys + kDsaMinChunkKeys);
    };
    std::int64_t shortest = walk(1, max_keys) - kDsaSplitLaunchKeys;
    for (int waves = 1; waves <= kDsaSplitMaxWaves; ++waves) {
        const int most   = (max_keys - 1) / kDsaMinChunkKeys + 1;
        const int chunks = std::min(waves * sms / columns, most);
        if (chunks < 2) continue;
        const int keys = ((max_keys - 1) / (chunks * kDsaChunkStep) + 1) * kDsaChunkStep;
        if (walk(chunks, keys) < shortest) {
            best     = {(max_keys - 1) / keys + 1, keys};
            shortest = walk(chunks, keys);
        }
    }
    return best;
}

// The kernels of a dsa_select call whose scores fit one tile: the scores, then the selection.
[[nodiscard]] constexpr int dsa_select_launches(int max_keys, int columns, int sms) {
    return 1 + (dsa_select_split(max_keys, columns, sms).chunks > 1 ? kDsaSplitPasses : 1);
}

constexpr int kSelectThreads = kDsaChunkStep;
namespace baseline {
// A float's order as an unsigned key: larger floats, larger keys.
__device__ __forceinline__ std::uint32_t order_key(float f) {
    const std::uint32_t u = __float_as_uint(f);
    return (u & 0x80000000U) != 0 ? ~u : (u | 0x80000000U);
}

// Exclusive scan of one value a thread over the block (kSelectThreads); returns the thread's
// prefix and writes the block's total to *total.
__device__ __forceinline__ int block_exclusive_scan(int v, int* warp_sums, int* total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFU, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();
    if (lane == 31) warp_sums[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < kSelectThreads / 32 ? warp_sums[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFU, w, o);
            if (lane >= o) w += y;
        }
        warp_sums[lane] = w; // inclusive
    }
    __syncthreads();
    const int before = warp == 0 ? 0 : warp_sums[warp - 1];
    *total           = warp_sums[kSelectThreads / 32 - 1];
    return before + x - v;
}

// One warp: the digit (at `shift`) of the *need-th largest key under `prefix`, from the 256 counts
// of that digit. *prefix takes the digit, *need the rank among the keys that share it.
__device__ __forceinline__ void take_digit(const int* hist, int shift, std::uint32_t prefix,
                                           std::uint32_t* s_prefix, int* s_need) {
    // Lane zero owns the largest eight bins. Count an entire
    // lane before selecting the unique lane containing the rank.
    const int lane = threadIdx.x & 31;
    int local[8];
    int count = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        local[j] = hist[255 - 8 * lane - j];
        count += local[j];
    }
    int through = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffU, through, offset);
        if (lane >= offset) through += prev;
    }
    const int rank = *s_need;
    __syncwarp();
    if (rank > through - count && rank <= through) {
        int need = rank - (through - count);
        int bin  = 255 - 8 * lane;
#pragma unroll
        for (int j = 0; j < 7; ++j) {
            if (need <= local[j]) break;
            need -= local[j];
            --bin;
        }
        *s_need   = need;
        *s_prefix = prefix | (static_cast<std::uint32_t>(bin) << shift);
    }
}

// One tile of the set in increasing position, a key a thread: every key above the threshold, and
// the first `ties` equal to it. *written and *ties_seen: the set's size and the equal keys before
// the tile, then after it.
__device__ __forceinline__ void emit_tile(int s, bool valid, std::uint32_t k,
                                          std::uint32_t threshold, int ties, std::int32_t* out,
                                          int* warp_sums, int* written, int* ties_seen) {
    const bool above = valid && k > threshold;
    const bool equal = valid && k == threshold;
    // Count both predicates at once. A tile has at most 1024 keys,
    // so neither field can carry or reach the sign bit. The first
    // remaining ties are the only equal keys admitted into this tile.
    static_assert(kSelectThreads < (1 << 15));
    const int flags  = (int(above) << 16) | int(equal);
    int total        = 0;
    const int before = block_exclusive_scan(flags, warp_sums, &total);
    const int left   = max(0, ties - *ties_seen);
    const int prior  = before & 0xffff;
    const int slot   = (before >> 16) + min(prior, left);
    if (above || (equal && prior < left)) out[*written + slot] = s;
    *written += (total >> 16) + min(total & 0xffff, left);
    *ties_seen += total & 0xffff;
}

// Stream a long row in runs of up to 32 x 1024 keys. A warp owns a consecutive
// segment, with one key per lane in each of up to 32 stripes. Only its totals
// cross warp boundaries. Use absolute key order to break ties as in emit_tile.
__device__ __forceinline__ void emit_runs(int n, const float* row, unsigned threshold, int ties,
                                          std::int32_t* out, int* warp_sums, int& written,
                                          int& ties_seen) {
    constexpr int Stripes   = 32;
    constexpr unsigned full = 0xffffffffu;
    static_assert(kSelectThreads == 1024);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned below = (1u << lane) - 1;
    // Each run contains at most 32768 positions. Both counts therefore fit
    // in the two unsigned 16-bit fields even if every key ties.
    for (int base = 0; base < n;) {
        const int length  = min(n - base, Stripes * kSelectThreads);
        const int stripes = (length + kSelectThreads - 1) / kSelectThreads;
        const int start   = 32 * warp * stripes + lane;
        // A lane remembers the comparison bits of one key per stripe.
        unsigned gt = 0, eq = 0;
#pragma unroll 4
        for (int j = 0; j < stripes; ++j) {
            const int pos = start + 32 * j;
            if (pos < length) {
                const unsigned k = order_key(row[base + pos]);
                gt |= unsigned(k > threshold) << j;
                eq |= unsigned(k == threshold) << j;
            }
        }
        unsigned count = (unsigned(__popc(gt)) << 16) + __popc(eq);
#pragma unroll
        for (int d = 16; d; d >>= 1) count += __shfl_xor_sync(full, count, d);
        __syncthreads(); // all warps have read the preceding run
        if (lane == 0) warp_sums[warp] = int(count);
        __syncthreads();
        // Each warp scans the same 32 counts and takes its own exclusive prefix.
        unsigned through = unsigned(warp_sums[lane]);
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const unsigned v = __shfl_up_sync(full, through, d);
            if (lane >= d) through += v;
        }
        const unsigned total = __shfl_sync(full, through, 31);
        unsigned prior       = __shfl_sync(full, through, warp) - count;
        // Ballots now supply both prefixes inside a stripe, without a block scan.
        const int left = max(0, ties - ties_seen);
#pragma unroll 4
        for (int j = 0; j < stripes; ++j) {
            const unsigned above = __ballot_sync(full, gt & 1);
            const unsigned equal = __ballot_sync(full, eq & 1);
            const int before     = int(prior & 0xffffu) + __popc(equal & below);
            const int larger     = int(prior >> 16) + __popc(above & below);
            if ((gt & 1) || ((eq & 1) && before < left)) {
                out[written + larger + min(before, left)] = base + start + 32 * j;
            }
            prior += (unsigned(__popc(above)) << 16) + __popc(equal);
            gt >>= 1;
            eq >>= 1;
        }
        written += int(total >> 16) + min(int(total & 0xffffu), left);
        ties_seen += int(total & 0xffffu);
        base += length;
    }
}

// One column a block: the exact top_k of its scores by an 8-bit radix select over the order keys
// (most significant byte first), then the set in increasing key position.
template <int Tiles>
__device__ __forceinline__ void select_row(const std::int32_t* positions, int column0, int top_k,
                                           const float* scores, int stride, std::int32_t* indices,
                                           std::int32_t* counts) {
    __shared__ int hist[256];
    __shared__ int warp_sums[32];
    __shared__ std::uint32_t s_prefix;
    __shared__ int s_need;
    const int t       = column0 + blockIdx.x;
    const int tid     = threadIdx.x;
    const int n       = positions[t] + 1;
    std::int32_t* out = indices + static_cast<std::int64_t>(t) * top_k;
    if (n <= top_k) {
        for (int i = tid; i < top_k; i += kSelectThreads) out[i] = i < n ? i : -1;
        if (tid == 0) counts[t] = n;
        return;
    }
    const float* row_scores = scores + static_cast<std::int64_t>(blockIdx.x) * stride;
    // Load each valid score once. The same unsigned key feeds all
    // histogram passes and the final stable scan. Tiles==0 streams a
    // general row without a per-thread score cache.
    std::uint32_t resident[Tiles == 0 ? 1 : Tiles];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        const int i    = tid + tile * kSelectThreads;
        resident[tile] = i < n ? order_key(row_scores[i]) : 0U;
    }
    // Radix select: the key of the top_k-th largest score, and how many keys equal to it to take.
    if (tid == 0) {
        s_prefix = 0;
        s_need   = top_k;
    }
    std::uint32_t mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const std::uint32_t prefix = s_prefix;
        if constexpr (Tiles == 0) {
            for (int s = tid; s < n; s += kSelectThreads) {
                const std::uint32_t k = order_key(row_scores[s]);
                if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255U], 1);
            }
        } else {
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                const std::uint32_t k = resident[tile];
                if (tid + tile * kSelectThreads < n && (k & mask) == prefix)
                    atomicAdd(&hist[(k >> shift) & 255U], 1);
            }
        }
        __syncthreads();
        if (tid < 32) take_digit(hist, shift, prefix, &s_prefix, &s_need);
        mask |= 255U << shift;
        __syncthreads();
    }
    const std::uint32_t threshold = s_prefix;
    const int ties                = s_need; // keys equal to the threshold to take, lowest first
    int written = 0, ties_seen = 0;
    const auto emit = [&](int s, std::uint32_t k) {
        emit_tile(s, s < n, k, threshold, ties, out, warp_sums, &written, &ties_seen);
    };
    if constexpr (Tiles == 0) {
        emit_runs(n, row_scores, threshold, ties, out, warp_sums, written, ties_seen);
    } else {
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int base = tile * kSelectThreads;
            if (base >= n) break;
            emit(base + tid, resident[tile]);
        }
    }
    for (int i = written + tid; i < top_k; i += kSelectThreads) out[i] = -1;
    if (tid == 0) counts[t] = written;
}

template <bool Cache>
__global__
__launch_bounds__(kSelectThreads) void select_kernel(const std::int32_t* positions, int column0,
                                                     int top_k, const float* scores, int stride,
                                                     std::int32_t* indices, std::int32_t* counts) {
    if constexpr (Cache) {
        const int n = positions[column0 + blockIdx.x] + 1;
        if (n <= 4 * kSelectThreads) {
            select_row<4>(positions, column0, top_k, scores, stride, indices, counts);
        } else {
            select_row<8>(positions, column0, top_k, scores, stride, indices, counts);
        }
    } else {
        select_row<0>(positions, column0, top_k, scores, stride, indices, counts);
    }
}

// The same set by many blocks a column: grid (chunks, columns), `chunk` scores a block
// (dsa_select_split), kDsaSplitPasses launches. Launch `pass` adds up the column's counts of the
// digit before (each chunk left its own), takes that digit, and counts the next one in its chunk.
// The last launch knows the threshold and how many keys the chunks before its own put into the set,
// and writes its part. The grid covers the most keys a column may have: a chunk past the column's
// end leaves at once.
struct SplitChunk {
    // Two launches' counts in turn: bin b at (b % 32) * 8 + b / 32, eight bins a lane.
    int hist[2][256];
    std::uint32_t prefix; // the threshold's digits so far
    int need;             // the rank among the keys that share them
    int before;           // the keys above them in the chunks before this one
    int unused;
};

static_assert(sizeof(SplitChunk) % 16 == 0);

__global__ __launch_bounds__(kSelectThreads) void select_split_kernel(
    const std::int32_t* positions, int column0, int top_k, const float* scores, int stride,
    SplitChunk* table, int chunk, int pass, std::int32_t* indices, std::int32_t* counts) {
    __shared__ int hist[256];
    __shared__ int ahead[256]; // the part of hist from the chunks before this one
    __shared__ int warp_sums[32];
    __shared__ std::uint32_t s_prefix;
    __shared__ int s_need, s_before;
    const int t = column0 + blockIdx.y, c = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n       = positions[t] + 1;
    const bool last   = pass == kDsaSplitPasses - 1;
    std::int32_t* out = indices + static_cast<std::int64_t>(t) * top_k;
    if (n <= top_k) {
        if (!last || c != 0) return;
        for (int i = tid; i < top_k; i += kSelectThreads) out[i] = i < n ? i : -1;
        if (tid == 0) counts[t] = n;
        return;
    }
    const int base = c * chunk, end = min(n, base + chunk);
    if (base >= n) return;
    const float* row_scores = scores + static_cast<std::int64_t>(blockIdx.y) * stride;
    SplitChunk* row         = table + static_cast<std::int64_t>(blockIdx.y) * gridDim.x;
    std::uint32_t prefix = 0, mask = 0;
    int need = top_k, before = 0, ties_before = 0;
    if (pass > 0) {
        const int shift  = 32 - 8 * pass;
        const int chunks = (n - 1) / chunk + 1;
        prefix           = row[c].prefix;
        if (tid < 256) hist[tid] = ahead[tid] = 0;
        if (tid == 0) {
            s_need   = row[c].need;
            s_before = row[c].before;
        }
        __syncthreads();
        int all[8] = {}, own[8] = {};
        for (int i = warp; i < chunks; i += kSelectThreads / 32) {
            const int* counted = row[i].hist[(pass - 1) & 1] + lane * 8;
            const int4 lo = load_vec<int4>(counted), hi = load_vec<int4>(counted + 4);
            const int v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                all[j] += v[j];
                if (i < c) own[j] += v[j];
            }
        }
        if (warp < chunks) {
#pragma unroll
            for (int j = 0; j < 8; ++j) atomicAdd(&hist[j * 32 + lane], all[j]);
        }
        if (warp < c) {
#pragma unroll
            for (int j = 0; j < 8; ++j) atomicAdd(&ahead[j * 32 + lane], own[j]);
        }
        __syncthreads();
        if (warp == 0) take_digit(hist, shift, prefix, &s_prefix, &s_need);
        __syncthreads();
        prefix          = s_prefix;
        need            = s_need;
        mask            = ~0U << shift;
        const int digit = (prefix >> shift) & 255U;
        ties_before     = ahead[digit];
        if (tid < 256 && tid > digit) atomicAdd(&s_before, ahead[tid]);
        __syncthreads();
        before = s_before;
    }
    if (!last) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int s = base + tid; s < end; s += kSelectThreads) {
            const std::uint32_t k = order_key(row_scores[s]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255U], 1);
        }
        __syncthreads();
        if (tid < 256) row[c].hist[pass & 1][lane * 8 + warp] = hist[tid];
        if (tid == 0) {
            row[c].prefix = prefix;
            row[c].need   = need;
            row[c].before = before;
        }
        return;
    }
    int written = before + min(ties_before, need), ties_seen = ties_before;
    for (int first = base; first < end; first += kSelectThreads) {
        const int s = first + tid;
        emit_tile(s, s < end, s < end ? order_key(row_scores[s]) : 0U, prefix, need, out, warp_sums,
                  &written, &ties_seen);
    }
    if (c == 0 && tid == 0) counts[t] = top_k;
}


}
namespace ac8 {
// A float's order as an unsigned key: larger floats, larger keys.
__device__ __forceinline__ std::uint32_t order_key(float f) {
    const std::uint32_t u = __float_as_uint(f);
    return (u & 0x80000000U) != 0 ? ~u : (u | 0x80000000U);
}

// Exclusive scan of two packed predicates per thread. The fields count up to 1024 each.
__device__ __forceinline__ int block_exclusive_scan(int v, int* warp_sums, int* total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(kSelectThreads == 1024);
    constexpr unsigned full = 0xffffffffU;
    const unsigned gt       = __ballot_sync(full, v >> 16);
    const unsigned eq       = __ballot_sync(full, v & 1);
    const unsigned lower    = (1U << lane) - 1;
    const int prefix        = (__popc(gt & lower) << 16) + __popc(eq & lower);
    __syncthreads(); // All warps have consumed the previous tile.
    if (lane == 0) warp_sums[warp] = (__popc(gt) << 16) + __popc(eq);
    __syncthreads();
    const int n = warp_sums[lane];
    *total      = __reduce_add_sync(full, n);
    return prefix + __reduce_add_sync(full, lane < warp ? n : 0);
#else
    int x = v;
#    pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFU, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();
    if (lane == 31) warp_sums[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < kSelectThreads / 32 ? warp_sums[lane] : 0;
#    pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFU, w, o);
            if (lane >= o) w += y;
        }
        warp_sums[lane] = w; // inclusive
    }
    __syncthreads();
    const int before = warp == 0 ? 0 : warp_sums[warp - 1];
    *total           = warp_sums[kSelectThreads / 32 - 1];
    return before + x - v;
#endif
}

// One warp: the digit (at `shift`) of the *need-th largest key under `prefix`, from the 256 counts
// of that digit. *prefix takes the digit, *need the rank among the keys that share it.
__device__ __forceinline__ void take_digit(const int* hist, int shift, std::uint32_t prefix,
                                           std::uint32_t* s_prefix, int* s_need) {
    // Lane zero owns the largest eight bins. Count an entire
    // lane before selecting the unique lane containing the rank.
    const int lane = threadIdx.x & 31;
    int local[8];
    int count = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        local[j] = hist[255 - 8 * lane - j];
        count += local[j];
    }
    int through = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffU, through, offset);
        if (lane >= offset) through += prev;
    }
    const int rank = *s_need;
    __syncwarp();
    if (rank > through - count && rank <= through) {
        int need = rank - (through - count);
        int bin  = 255 - 8 * lane;
#pragma unroll
        for (int j = 0; j < 7; ++j) {
            if (need <= local[j]) break;
            need -= local[j];
            --bin;
        }
        *s_need   = need;
        *s_prefix = prefix | (static_cast<std::uint32_t>(bin) << shift);
    }
}

// One tile of the set in increasing position, a key a thread: every key above the threshold, and
// the first `ties` equal to it. *written and *ties_seen: the set's size and the equal keys before
// the tile, then after it.
__device__ __forceinline__ void emit_tile(int s, bool valid, std::uint32_t k,
                                          std::uint32_t threshold, int ties, std::int32_t* out,
                                          int* warp_sums, int* written, int* ties_seen) {
    const bool above = valid && k > threshold;
    const bool equal = valid && k == threshold;
    // Count both predicates at once. A tile has at most 1024 keys,
    // so neither field can carry or reach the sign bit. The first
    // remaining ties are the only equal keys admitted into this tile.
    static_assert(kSelectThreads < (1 << 15));
    const int flags  = (int(above) << 16) | int(equal);
    int total        = 0;
    const int before = block_exclusive_scan(flags, warp_sums, &total);
    const int left   = max(0, ties - *ties_seen);
    const int prior  = before & 0xffff;
    const int slot   = (before >> 16) + min(prior, left);
    if (above || (equal && prior < left)) out[*written + slot] = s;
    *written += (total >> 16) + min(total & 0xffff, left);
    *ties_seen += total & 0xffff;
}

// Stream a long row in runs of up to 32 x 1024 keys. A warp owns a consecutive
// segment, with one key per lane in each of up to 32 stripes. Only its totals
// cross warp boundaries. Use absolute key order to break ties as in emit_tile.
__device__ __forceinline__ void emit_runs(int n, const float* row, unsigned threshold, int ties,
                                          std::int32_t* out, int* warp_sums, int& written,
                                          int& ties_seen) {
    constexpr int Stripes   = 32;
    constexpr unsigned full = 0xffffffffu;
    static_assert(kSelectThreads == 1024);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned below = (1u << lane) - 1;
    // Each run contains at most 32768 positions. Both counts therefore fit
    // in the two unsigned 16-bit fields even if every key ties.
    for (int base = 0; base < n;) {
        const int length  = min(n - base, Stripes * kSelectThreads);
        const int stripes = (length + kSelectThreads - 1) / kSelectThreads;
        const int start   = 32 * warp * stripes + lane;
        // A lane remembers the comparison bits of one key per stripe.
        unsigned gt = 0, eq = 0;
#pragma unroll 4
        for (int j = 0; j < stripes; ++j) {
            const int pos = start + 32 * j;
            if (pos < length) {
                const unsigned k = order_key(row[base + pos]);
                gt |= unsigned(k > threshold) << j;
                eq |= unsigned(k == threshold) << j;
            }
        }
        unsigned count = (unsigned(__popc(gt)) << 16) + __popc(eq);
#pragma unroll
        for (int d = 16; d; d >>= 1) count += __shfl_xor_sync(full, count, d);
        __syncthreads(); // all warps have read the preceding run
        if (lane == 0) warp_sums[warp] = int(count);
        __syncthreads();
        // Each warp scans the same 32 counts and takes its own exclusive prefix.
        unsigned through = unsigned(warp_sums[lane]);
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const unsigned v = __shfl_up_sync(full, through, d);
            if (lane >= d) through += v;
        }
        const unsigned total = __shfl_sync(full, through, 31);
        unsigned prior       = __shfl_sync(full, through, warp) - count;
        // Ballots now supply both prefixes inside a stripe, without a block scan.
        const int left = max(0, ties - ties_seen);
#pragma unroll 4
        for (int j = 0; j < stripes; ++j) {
            const unsigned above = __ballot_sync(full, gt & 1);
            const unsigned equal = __ballot_sync(full, eq & 1);
            const int before     = int(prior & 0xffffu) + __popc(equal & below);
            const int larger     = int(prior >> 16) + __popc(above & below);
            if ((gt & 1) || ((eq & 1) && before < left)) {
                out[written + larger + min(before, left)] = base + start + 32 * j;
            }
            prior += (unsigned(__popc(above)) << 16) + __popc(equal);
            gt >>= 1;
            eq >>= 1;
        }
        written += int(total >> 16) + min(int(total & 0xffffu), left);
        ties_seen += int(total & 0xffffu);
        base += length;
    }
}

// One column a block: the exact top_k of its scores by an 8-bit radix select over the order keys
// (most significant byte first), then the set in increasing key position.
template <int Tiles>
__device__ __forceinline__ void select_row(const std::int32_t* positions, int column0, int top_k,
                                           const float* scores, int stride, std::int32_t* indices,
                                           std::int32_t* counts) {
    __shared__ int hist[256];
    __shared__ int warp_sums[32];
    __shared__ std::uint32_t s_prefix;
    __shared__ int s_need;
    const int t       = column0 + blockIdx.x;
    const int tid     = threadIdx.x;
    const int n       = positions[t] + 1;
    std::int32_t* out = indices + static_cast<std::int64_t>(t) * top_k;
    if (n <= top_k) {
        for (int i = tid; i < top_k; i += kSelectThreads) out[i] = i < n ? i : -1;
        if (tid == 0) counts[t] = n;
        return;
    }
    const float* row_scores = scores + static_cast<std::int64_t>(blockIdx.x) * stride;
    // Load each valid score once. The same unsigned key feeds all
    // histogram passes and the final stable scan. Tiles==0 streams a
    // general row without a per-thread score cache.
    std::uint32_t resident[Tiles == 0 ? 1 : Tiles];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        const int i    = tid + tile * kSelectThreads;
        resident[tile] = i < n ? order_key(row_scores[i]) : 0U;
    }
    // Radix select: the key of the top_k-th largest score, and how many keys equal to it to take.
    if (tid == 0) {
        s_prefix = 0;
        s_need   = top_k;
    }
    std::uint32_t mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const std::uint32_t prefix = s_prefix;
        if constexpr (Tiles == 0) {
            for (int s = tid; s < n; s += kSelectThreads) {
                const std::uint32_t k = order_key(row_scores[s]);
                if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255U], 1);
            }
        } else {
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                const std::uint32_t k = resident[tile];
                if (tid + tile * kSelectThreads < n && (k & mask) == prefix)
                    atomicAdd(&hist[(k >> shift) & 255U], 1);
            }
        }
        __syncthreads();
        if (tid < 32) take_digit(hist, shift, prefix, &s_prefix, &s_need);
        mask |= 255U << shift;
        __syncthreads();
    }
    const std::uint32_t threshold = s_prefix;
    const int ties                = s_need; // keys equal to the threshold to take, lowest first
    int written = 0, ties_seen = 0;
    const auto emit = [&](int s, std::uint32_t k) {
        emit_tile(s, s < n, k, threshold, ties, out, warp_sums, &written, &ties_seen);
    };
    if constexpr (Tiles == 0) {
        emit_runs(n, row_scores, threshold, ties, out, warp_sums, written, ties_seen);
    } else {
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int base = tile * kSelectThreads;
            if (base >= n) break;
            emit(base + tid, resident[tile]);
        }
    }
    for (int i = written + tid; i < top_k; i += kSelectThreads) out[i] = -1;
    if (tid == 0) counts[t] = written;
}

template <bool Cache>
__global__
__launch_bounds__(kSelectThreads) void select_kernel(const std::int32_t* positions, int column0,
                                                     int top_k, const float* scores, int stride,
                                                     std::int32_t* indices, std::int32_t* counts) {
    if constexpr (Cache) {
        const int n = positions[column0 + blockIdx.x] + 1;
        if (n <= 4 * kSelectThreads) {
            select_row<4>(positions, column0, top_k, scores, stride, indices, counts);
        } else {
            select_row<8>(positions, column0, top_k, scores, stride, indices, counts);
        }
    } else {
        select_row<0>(positions, column0, top_k, scores, stride, indices, counts);
    }
}

// The same set by many blocks a column: grid (chunks, columns), `chunk` scores a block
// (dsa_select_split), kDsaSplitPasses launches. Launch `pass` adds up the column's counts of the
// digit before (each chunk left its own), takes that digit, and counts the next one in its chunk.
// The last launch knows the threshold and how many keys the chunks before its own put into the set,
// and writes its part. The grid covers the most keys a column may have: a chunk past the column's
// end leaves at once.
struct SplitChunk {
    // Two launches' counts in turn: bin b at (b % 32) * 8 + b / 32, eight bins a lane.
    int hist[2][256];
    std::uint32_t prefix; // the threshold's digits so far
    int need;             // the rank among the keys that share them
    int before;           // the keys above them in the chunks before this one
    int unused;
};

static_assert(sizeof(SplitChunk) % 16 == 0);

__global__ __launch_bounds__(kSelectThreads) void select_split_kernel(
    const std::int32_t* positions, int column0, int top_k, const float* scores, int stride,
    SplitChunk* table, int chunk, int pass, std::int32_t* indices, std::int32_t* counts) {
    __shared__ int hist[256];
    __shared__ int ahead[256]; // the part of hist from the chunks before this one
    __shared__ int warp_sums[32];
    __shared__ std::uint32_t s_prefix;
    __shared__ int s_need, s_before;
    const int t = column0 + blockIdx.y, c = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n       = positions[t] + 1;
    const bool last   = pass == kDsaSplitPasses - 1;
    std::int32_t* out = indices + static_cast<std::int64_t>(t) * top_k;
    if (n <= top_k) {
        if (!last || c != 0) return;
        for (int i = tid; i < top_k; i += kSelectThreads) out[i] = i < n ? i : -1;
        if (tid == 0) counts[t] = n;
        return;
    }
    const int base = c * chunk, end = min(n, base + chunk);
    if (base >= n) return;
    const float* row_scores = scores + static_cast<std::int64_t>(blockIdx.y) * stride;
    SplitChunk* row         = table + static_cast<std::int64_t>(blockIdx.y) * gridDim.x;
    std::uint32_t prefix = 0, mask = 0;
    int need = top_k, before = 0, ties_before = 0;
    if (pass > 0) {
        const int shift  = 32 - 8 * pass;
        const int chunks = (n - 1) / chunk + 1;
        prefix           = row[c].prefix;
        if (tid < 256) hist[tid] = ahead[tid] = 0;
        if (tid == 0) {
            s_need   = row[c].need;
            s_before = row[c].before;
        }
        __syncthreads();
        int all[8] = {}, own[8] = {};
        for (int i = warp; i < chunks; i += kSelectThreads / 32) {
            const int* counted = row[i].hist[(pass - 1) & 1] + lane * 8;
            const int4 lo = load_vec<int4>(counted), hi = load_vec<int4>(counted + 4);
            const int v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                all[j] += v[j];
                if (i < c) own[j] += v[j];
            }
        }
        if (warp < chunks) {
#pragma unroll
            for (int j = 0; j < 8; ++j) atomicAdd(&hist[j * 32 + lane], all[j]);
        }
        if (warp < c) {
#pragma unroll
            for (int j = 0; j < 8; ++j) atomicAdd(&ahead[j * 32 + lane], own[j]);
        }
        __syncthreads();
        if (warp == 0) take_digit(hist, shift, prefix, &s_prefix, &s_need);
        __syncthreads();
        prefix          = s_prefix;
        need            = s_need;
        mask            = ~0U << shift;
        const int digit = (prefix >> shift) & 255U;
        ties_before     = ahead[digit];
        if (tid < 256 && tid > digit) atomicAdd(&s_before, ahead[tid]);
        __syncthreads();
        before = s_before;
    }
    if (!last) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int s = base + tid; s < end; s += kSelectThreads) {
            const std::uint32_t k = order_key(row_scores[s]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255U], 1);
        }
        __syncthreads();
        if (tid < 256) row[c].hist[pass & 1][lane * 8 + warp] = hist[tid];
        if (tid == 0) {
            row[c].prefix = prefix;
            row[c].need   = need;
            row[c].before = before;
        }
        return;
    }
    int written = before + min(ties_before, need), ties_seen = ties_before;
    for (int first = base; first < end; first += kSelectThreads) {
        const int s = first + tid;
        emit_tile(s, s < end, s < end ? order_key(row_scores[s]) : 0U, prefix, need, out, warp_sums,
                  &written, &ties_seen);
    }
    if (c == 0 && tid == 0) counts[t] = top_k;
}


}

void run(){
    for(int W:{2051,2209,3067,3999,4096,4097,5117,6200,7103,8159,8192,16931,31751,64101,130005})
    for(int T:{1,2,4,7})for(int kind:{0,1,2,3}){
        if(kind>1&&(T!=4 || (W!=4096&&W!=8192&&W!=31751)))continue;
        int K=(T==2 && W>=4097 ? 3072:2048);
        auto split=dsa_select_split(W,T,sms);
        bool single=split.chunks==1;
        if(single&&W>8192)continue;
        Buf<int> pos(T+1),indices((T+1)*K),counts(T+1);
        Buf<float> scores(size_t(W)*T);
        Buf<baseline::SplitChunk> tab(size_t(T)*split.chunks);
        auto p=blank<int>(T+1), ci=blank<int>(indices.n),co=blank<int>(T+1);
        auto x=blank<float>(scores.n);
        for(int t=0;t<T;t++){
            int n=(kind==3&&t==1)?K-7:W-t;p[t+1]=n-1;
            float* row=x.data()+size_t(t)*W;
            std::vector<int> idx(n);
            for(int i=0;i<n;++i){
                idx[i]=i;
                float z=0.f;
                for(int j=0;j<4;++j){
                    float a=float(int(rng()%65535)-32767)/32768.f;
                    z+=std::max(a,0.f)*(j&1?-0.681f:0.73f);
                }
                row[i]=kind==0?z:kind==1?float(int(z*10)):kind==2?7.f:i&1?-0.f:+0.f;
            }
            auto cmp=[&](int a,int b){
                if(row[a]!=row[b])return row[a]>row[b];
                if(std::signbit(row[a])!=std::signbit(row[b]))return !std::signbit(row[a]);
                return a<b;
            };
            if(n>K){std::nth_element(idx.begin(),idx.begin()+K,idx.end(),cmp);idx.resize(K);}
            std::sort(idx.begin(),idx.end());
            idx.resize(K,-1);
            std::copy(idx.begin(),idx.end(),ci.begin()+(t+1)*K);
            co[t+1]=std::min(n,K);
        }
        pos.up(p);scores.up(x);
#define RUN_SEL(NS) do{ \
    if(single)NS::select_kernel<true><<<T,1024,0,s>>>(pos.p,1,K,scores.p,W,indices.p,counts.p); \
    else for(int pass=0;pass<kDsaSplitPasses;pass++)NS::select_split_kernel<<<dim3(split.chunks,T),1024,0,s>>>(pos.p,1,K,scores.p,W,reinterpret_cast<NS::SplitChunk*>(tab.p),split.keys,pass,indices.p,counts.p); \
}while(0)
        {
            auto launch=[&](bool cand){
                if(!cand) RUN_SEL(baseline);
                else RUN_SEL(ac8);
            };
            check(launch,[&](bool){compare(ci,indices.get());compare(co,counts.get());tab.get();indices.reset();counts.reset();tab.reset();});
            bench("ac8",
                  W,T,split.chunks,K,kind,single?24:8,launch);
        }
#undef RUN_SEL
    }
}

}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");if(!only||!strcmp(only,"ac2g"))ac2g::run();if(!only||!strcmp(only,"ac4g"))ac4g::run();if(!only||!strcmp(only,"ac5g"))ac5g::run();if(!only||!strcmp(only,"dsa5"))dsa5::run();CK(cudaStreamDestroy(s));return 0;}
