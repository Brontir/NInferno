#include "bench.h"
namespace ac2f {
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
    for(int H:{16,24})for(int W:{32,33,37,48,59,64,81,120,128,175,241,319,451,513,769,1047,1578,2017})for(int mis:{0,1}) {
        if(mis && W!=33 && W!=128)continue;
        int n=2*W*H*256;
        Buf<B> q(n+mis),out(n);
        auto x=vals<B>(q.n);
        for(int i=0;i<256;i++)x[i+mis]=B((i%3?-0.f:0.f));
        q.up(x);
        auto launch=[&](bool b){
            if(b)qsa_packet_query_kernel<<<dim3(H/4,W,2),128,0,s>>>(q.p+mis,out.p);
            else qsa_rotate_query_kernel<<<dim3(H,W,2),32,0,s>>>(q.p+mis,out.p);
        };
        std::vector<B> prior;
        check(launch,[&](bool b){
            auto y=out.get();if(b)compare(prior,y);else prior=y;
            for(int j=0;j<2*W*H;j+=std::max(1,2*W*H/53)){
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
        if(!mis)bench("ac2f",W,2,H,0,0,(W>=512?10:64),launch);
    }
}

}
namespace ac4f {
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
    for(int H:{16,24})for(int W:{1,2,4,8,11,16,32,63,64,101})for(int b:{1,3})for(int pools:{1,8,9,64,120,512,513,0}){
        int total=W*b;if(b>1 && total>64)continue;
        if(pools>=8 && pools<512 && (W!=1 && W!=8 && W!=32))continue;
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
        if(b>1&&!pools)v[b-1]=W/2;
        for(int j=0;j<N;j++)if(j%31==1){m[j]=-INFINITY;l[j]=0;}
        acc.up(a);mx.up(m);den.up(l);count.up(cnt);valid.up(v);gate.up(g);
        Partials partial{acc.p,mx.p,den.p}; RowsView rows{nullptr,nullptr,b==1?nullptr:valid.p,nullptr,W,b,1,1,skip};
        UnionView uni{nullptr,count.p,17};
        auto launch=[&](bool cand){
            dim3 grid(H,stride);
            if(cand)qsa_invariant_merge_kernel<<<grid,128,0,s>>>(partial,rows,uni,b==1?gate.p:nullptr,out.p);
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
        bench("ac4f",W,b,H,pools,b==1,total>=32?12:48,launch);
    }
}

}
namespace ac5f {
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
    for(int H:{4,8,16})for(int W:{67,256,353,519,783,1024,1088,1321,1680,2048,4096})for(bool byte:{false,true})for(bool paged:{false,true}){
        if(W==67 && H!=4)continue;
        int ring=paged?1088:1089,C=paged?ring+64:ring,rows=std::min(W,ring),D=256,P=D*(byte?1:2);
        int newest=3073+W-1, pages=newest/64+1;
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
            if(cand&&byte)gemma4_kv_copy_kernel<true><<<dim3(n,H),256,0,s>>>(ca);
            else if(cand)gemma4_kv_copy_kernel<false><<<dim3(n,H,2),256,0,s>>>(ca);
            else old_copy<<<dim3(n,H,2),256,0,s>>>(ca);
        };
        check(launch,[&](bool){compare(gold,dst.get());compare(sg,outscales.get());dst.reset();outscales.reset();});
        bench("ac5f",W,1,H,P,paged,16,launch);
    }
}

}
namespace ac6 {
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

constexpr int kMoveBlock = 256;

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
__launch_bounds__(kMoveBlock) void old_move(const __grid_constant__ MoveArgs args) {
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
        for (int i = threadIdx.x; i < 2 * plane_words; i += blockDim.x) {
            const int plane         = i >= plane_words;
            const int head          = (i - plane * plane_words) >> shift;
            const int chunk         = i & (chunks - 1);
            const std::int64_t rows = first + static_cast<std::int64_t>(head) * layer.capacity;
            char* const base        = layer.planes[plane];
            reinterpret_cast<uint4*>(base + (rows + to) * layer.row_bytes)[chunk] =
                reinterpret_cast<const uint4*>(base + (rows + from) * layer.row_bytes)[chunk];
            if (chunk == 0 && layer.scales[plane] != nullptr) {
                layer.scales[plane][rows + to] = layer.scales[plane][rows + from];
            }
        }
    }
}

__global__
__launch_bounds__(128) void gemma4_kv_move_kernel(const __grid_constant__ MoveArgs args) {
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
            const int head = i >> shift;
            const int chunk = i & (chunks - 1);
            const auto rows = first + static_cast<std::int64_t>(head) * layer.capacity;
            auto* const k = reinterpret_cast<uint4*>(layer.planes[0]);
            auto* const v = reinterpret_cast<uint4*>(layer.planes[1]);
            const auto src = (rows + from) * chunks + chunk;
            const auto dst = (rows + to) * chunks + chunk;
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



void run(){
    for(int H:{4,5,8})for(int L:{32,43})for(int batch:{1,4,7})for(int idle:{0,1,2})for(bool byte:{false,true}){
        if(idle==1 && batch==1)continue;
        constexpr int per=2;
        int dim=L==43?512:256,bytes=byte?dim:dim*2,capacity=per*64;
        Buf<int> indices(batch),tab(batch*per),from(batch),to(batch);
        std::vector<int> row(batch),t(tab.n),u(batch),v(batch);
        for(int i=0;i<batch;i++){
            row[i]=batch-1-i;
            for(int j=0;j<per;j++)t[per*i+j]=i*per+1-j;
            u[i]=idle==2 || (idle==1&&i%2)?-1:65+i;
            v[i]=16+i;
        }
        indices.up(row);tab.up(t);from.up(u);to.up(v);
        size_t stride=size_t(capacity)*H*batch;
        size_t n=size_t(L)*2*stride;
        Buf<char> image(n*bytes);
        Buf<float> scale(n);
        auto init=blank<char>(image.n);auto sc=blank<float>(scale.n);
        MoveArgs args{};
        for(int l=0;l<L;l++){
            MoveLayer& a=args.layers[l];
            bool paged=l%3==2;
            a.capacity=paged?capacity*batch:capacity;a.pages_per_row=per;
            a.heads=H;a.head_dim=dim;a.row_bytes=bytes;a.tables=paged?tab.p:nullptr;a.bindings=indices.p;
            for(int j=0;j<2;j++){
                a.planes[j]=image.p+(l*2+j)*stride*bytes;
                a.scales[j]=byte?scale.p+(l*2+j)*stride:nullptr;
                for(int h=0;h<H;h++)for(int b=0;b<batch;b++){
                    int p=65+b;
                    size_t x=(l*2+j)*stride+(paged?h*capacity*batch+t[row[b]*per+p/64]*64+p%64:(row[b]*H+h)*capacity+p);
                    for(int i=0;i<bytes;i+=4){auto w=rng();memcpy(init.data()+x*bytes+i,&w,4);}
                    if(byte)sc[x]=float(rng()%2048);
                }
            }
        }
        args.from=from.p;args.to=to.p;args.batch=batch;
        image.up(init);scale.up(sc);
        auto launch=[&](bool cand){
            dim3 grid(L,std::min(batch,std::max(1,2*sms/L)));
            if(cand)gemma4_kv_move_kernel<<<grid,128,0,s>>>(args);
            else old_move<<<grid,256,0,s>>>(args);
        };
        auto valid=[&](bool cand){
            auto gpu=image.get();auto gs=scale.get();
            for(int l=0;l<L;l++)for(int j=0;j<2;j++)for(int h=0;h<H;h++)for(int b=0;b<batch;b++)if(u[b]>=0){
                auto where=[&](int p)->size_t{
                    return (l*2+j)*stride+(l%3==2?h*capacity*batch+t[row[b]*per+p/64]*64+p%64:(row[b]*H+h)*capacity+p);
                };
                size_t x=where(u[b]),y=where(v[b]);
                VALID(!memcmp(gpu.data()+y*bytes,init.data()+x*bytes,bytes));if(byte)VALID(gs[y]==sc[x]);
                memset(gpu.data()+y*bytes,0x5a,bytes);gs[y]=sc[y];
            }
            compare(gpu,init);compare(gs,sc);
            if(!cand){image.up(init);scale.up(sc);}
        };
        check(launch,valid);
        bench("ac6",L,batch,H,bytes,idle,64,launch);
    }
}

}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");if(!only || !strcmp(only,"ac2f")) ac2f::run();if(!only || !strcmp(only,"ac4f")) ac4f::run();if(!only || !strcmp(only,"ac5f")) ac5f::run();if(!only||!strcmp(only,"ac6"))ac6::run();CK(cudaStreamDestroy(s));return 0;}
