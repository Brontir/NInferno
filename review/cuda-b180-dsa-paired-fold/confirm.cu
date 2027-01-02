#include "bench.h"
namespace ac1 {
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

constexpr int kAttnDim=256;
template <bool Parallel>
__global__ __launch_bounds__(kAttnDim) void combine_kernel(const float* partial, int splits,
                                                           int heads, __nv_bfloat16* out) {
    const int t = blockIdx.x, d = threadIdx.x;
    const float* rec = partial + static_cast<std::int64_t>(t) * splits * heads * (2 + kAttnDim);
    const int begin  = Parallel ? static_cast<int>(blockIdx.y) : 0;
    const int end    = Parallel ? begin + 1 : heads;
    for (int h = begin; h < end; ++h) {
        float m = -INFINITY;
        for (int p = 0; p < splits; ++p) m = fmaxf(m, rec[(p * heads + h) * (2 + kAttnDim)]);
        float l = 0.0F, y = 0.0F;
        if (m != -INFINITY) {
            for (int p = 0; p < splits; ++p) {
                const float* r = rec + (p * heads + h) * (2 + kAttnDim);
                if (r[0] == -INFINITY) continue;
                const float w = __expf(r[0] - m);
                l += r[1] * w;
                y += r[2 + d] * w;
            }
        }
        out[(static_cast<std::int64_t>(t) * heads + h) * kAttnDim + d] =
            __float2bfloat16(l > 0.0F ? y / l : 0.0F);
    }
}

// Sixteen partials fit in half a warp. The producer stores a float pair per
// lane even in an empty split, and both the record and its pitch are pair-aligned.
__global__ __launch_bounds__(128) void combine_sixteen_kernel(const float* partial, int heads,
                                                              __nv_bfloat16* out) {
    constexpr int kSplits = 16;
    constexpr int kPairs  = (2 + kAttnDim) / 2;
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, lane = d & 31;
    const auto* row = reinterpret_cast<const float2*>(partial) +
                      (static_cast<std::int64_t>(t) * kSplits * heads + h) * kPairs;
    const auto stat = row[(lane & 15) * heads * kPairs];
    float2 values[kSplits];
#pragma unroll
    for (int p = 0; p < kSplits; ++p) values[p] = row[p * heads * kPairs + d + 1];
    const float m        = warp_max<kSplits>(fmaxf(stat.x, -INFINITY));
    const bool live      = stat.x != -INFINITY;
    const float w        = live ? __expf(stat.x - m) : 0.0F;
    const unsigned valid = __ballot_sync(0xffffffffU, live);
    float l = 0.0F, x = 0.0F, y = 0.0F;
#pragma unroll
    for (int p = 0; p < kSplits; ++p) {
        const float wp = __shfl_sync(0xffffffffU, w, p);
        const float lp = __shfl_sync(0xffffffffU, stat.y, p);
        if ((valid >> p) & 1U) {
            l += lp * wp;
            x += values[p].x * wp;
            y += values[p].y * wp;
        }
    }
    auto* dst = out + (static_cast<std::int64_t>(t) * heads + h) * kAttnDim + 2 * d;
    dst[0]    = __float2bfloat16(l > 0.0F ? x / l : 0.0F);
    dst[1]    = __float2bfloat16(l > 0.0F ? y / l : 0.0F);
}


void run() {
    for(int H:{8,12,16})for(int W:{1,2,3,4,6,8,10,12,16}){
        if(W>1 && (sms*2+W-1)/W<16)continue;
        constexpr int S=16;
        int A=W*H*256;
        Buf<float> rec(W*S*H*258);Buf<B> out(A);
        auto x=vals<float>(rec.n,2.f);
        for(int t=0;t<W;t++)for(int h=0;h<H;h++)for(int k=0;k<S;k++){
            int i=((t*S+k)*H+h)*258;
            x[i+1]=std::abs(x[i+1])+1.f;
            if(false) {x[i]=-INFINITY;x[i+1]=0.f;}
        }
        rec.up(x);
        auto launch=[&](bool b) {
            if(b)combine_sixteen_kernel<<<dim3(W,H),128,0,s>>>(rec.p,H,out.p);
            else combine_kernel<true><<<dim3(W,H),256,0,s>>>(rec.p,S,H,out.p);
        };
        std::vector<B> prior;
        check(launch,[&](bool b){
            auto y=out.get();
            if(b)compare(prior,y);else prior=y;
            for(int t=0;t<W;t++)for(int h=0;h<H;h++)for(int j=0;j<256;j++){
                double den=0.,num=0.;
                for(int k=0;k<S;k++){
                    int i=((t*S+k)*H+h)*258;
                    double w=std::exp(double(x[i]));den+=w*x[i+1];num+=w*x[i+2+j];
                }
                double gold=den>0?num/den:0;
                VALID(std::abs(gold-float(y[(t*H+h)*256+j]))<=0.0040*std::abs(gold)+0.000002);
            }
            out.reset();
        });
        bench("ac1",W,1,H,S,1,80,launch);
    }
}
}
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
    for(int H:{16,24})for(int W:{32,33,48,64,96,127,128,192,256,384,512,1024,1536,2048})for(int mis:{0,1}) {
        if(mis && W!=33 && W!=128)continue;
        int n=W*H*256;
        Buf<B> q(n+mis),out(n);
        auto x=vals<B>(q.n);
        for(int i=0;i<256;i++)x[i+mis]=B((i%3?-0.f:0.f));
        q.up(x);
        auto launch=[&](bool b){
            if(b)qsa_packet_query_kernel<<<dim3(H/4,W),128,0,s>>>(q.p+mis,out.p);
            else qsa_rotate_query_kernel<<<dim3(H,W),32,0,s>>>(q.p+mis,out.p);
        };
        std::vector<B> prior;
        check(launch,[&](bool b){
            auto y=out.get();if(b)compare(prior,y);else prior=y;
            for(int j=0;j<W*H;j+=std::max(1,W*H/53)){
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
        if(!mis)bench("ac2f",W,1,H,0,0,(W>=512?12:64),launch);
    }
}
}
namespace ac3 {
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

__global__ void old_pools(RowsView rows, SelectionView sel) {
    const int b    = blockIdx.y;
    const int i    = blockIdx.x * 4 + threadIdx.x / 32;
    const int word = threadIdx.x & 31;
    if (i >= rows.width || word >= sel.words) return;
    const int blocks =
        i < live_rows(rows, b) ? (rows.positions[b * rows.width] + i) / kPool + 1 : 0;
    const int n            = min(32, max(0, blocks - 32 * word));
    const auto offset      = (static_cast<std::int64_t>(b) * rows.width + i) * sel.words + word;
    sel.row_blocks[offset] = n == 32 ? 0xffffffffU : (1U << n) - 1U;
}

template <int Lanes>
__global__ void qsa_all_pools_kernel(RowsView rows, SelectionView sel) {
    const int b    = blockIdx.y;
    const int i    = blockIdx.x * (128 / Lanes) + threadIdx.x / Lanes;
    const int word = threadIdx.x & (Lanes - 1);
    if (i >= rows.width || word >= sel.words) return;
    const int blocks =
        i < live_rows(rows, b) ? (rows.positions[b * rows.width] + i) / kPool + 1 : 0;
    const int n            = min(32, max(0, blocks - 32 * word));
    const auto offset      = (static_cast<std::int64_t>(b) * rows.width + i) * sel.words + word;
    sel.row_blocks[offset] = n == 32 ? 0xffffffffU : (1U << n) - 1U;
}


void run() {
    for(int W:{127,128,143,161,256,319,407,490,569,644,790,831,965,1023})for(int batch:{1,2,4,8}) {
        const int base=19;
        int maxkeys=base+W,words=(maxkeys/4+32)/32;
        Buf<int> pos(W*batch),valid(batch);Buf<unsigned> out(batch*W*words);
        std::vector<int> v(batch),p(pos.n);
        std::vector<unsigned> gold(out.n);
        for(int b=0;b<batch;b++){
            v[b]=batch==4?(b==0?W:b==1?0:W-3*b):W;
            for(int j=0;j<W;j++){
                p[b*W+j]=base+j;
                if(j<v[b])for(int k=0;k<=base+j;k+=4)
                    gold[(b*W+j)*words+k/128]|=1U<<((k/4)&31);
            }
        }
        pos.up(p);valid.up(v);
        RowsView rows{pos.p,nullptr,batch==4?valid.p:nullptr,nullptr,W,batch,1};
        SelectionView sel{nullptr,out.p,maxkeys/4,maxkeys/4+1,words,W};
        auto launch=[&](bool b) {
            if(b && W>=128 && words<=8)qsa_all_pools_kernel<8><<<dim3((W+15)/16,batch),128,0,s>>>(rows,sel);
            else if(b)qsa_all_pools_kernel<32><<<dim3((W+3)/4,batch),128,0,s>>>(rows,sel);
            else old_pools<<<dim3((W+3)/4,batch),128,0,s>>>(rows,sel);
        };
        check(launch,[&](bool){compare(gold,out.get());out.reset();});
        bench("ac3",W,batch,0,words,batch==4,96,launch);
    }
}
}
namespace ac4 {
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
    const int tiles = (uni.count[z] + kTileBlocks - 1) / kTileBlocks;
    const int per = max(1, (tiles + kInvariantSplits - 1) / kInvariantSplits);
    const auto first = static_cast<std::int64_t>(z) * kInvariantSplits * heads + h;
    const auto idx = first + lane * heads;
    const bool live = lane < kInvariantSplits && lane * per < tiles;
    const float l = live ? partials.sum[idx] : 0.0F;
    const float m = l > 0.0F ? partials.maximum[idx] : -INFINITY;
    float2 values[kInvariantSplits]{};
#pragma unroll
    for (int sp = 0; sp < kInvariantSplits; ++sp) {
        if (sp * per < tiles) {
            const auto o = (first + sp * heads) * kHeadDim + 2 * threadIdx.x;
            values[sp] = load_vec<float2>(partials.acc + o);
        }
    }
    const float top = warp_max(m);
    const float wgt = l > 0.0F ? exp2f(m - top) : 0.0F;
    const float part = __fmul_rn(wgt, l);
    float den = 0.0F, x = 0.0F, y = 0.0F;
#pragma unroll
    for (int sp = 0; sp < kInvariantSplits; ++sp) {
        const float w = __shfl_sync(kFullWarpMask, wgt, sp);
        den += __shfl_sync(kFullWarpMask, part, sp);
        x += w != 0.0F ? w * values[sp].x : 0.0F;
        y += w != 0.0F ? w * values[sp].y : 0.0F;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float a = den > 0.0F ? (j ? y : x) / den : 0.0F;
        if (gate) a *= 1.0F / (1.0F + expf(-__bfloat162float(gate[dst + j])));
        out[dst + j] = __float2bfloat16_rn(a);
    }
}


void run() {
    for(int H:{16,24})for(int W:{1,3,6,8,11,16,33,64,75})for(int b:{1,3})for(int pools:{1,64,120,512,513}){
        int total=W*b;if(b>1 && total>64)continue;
        if(pools<=120 && (W!=1 && W!=16 && W!=64))continue;
        int stride=std::min(total,64),skip=total-stride,N=stride*16*H;
        Buf<float> acc(size_t(N)*256),mx(N),den(N);
        Buf<int> count(stride),valid(b);
        Buf<B> out(total*H*256),gate(out.n);
        auto a=vals<float>(acc.n),m=vals<float>(N,4),l=vals<float>(N,3);auto g=vals<B>(gate.n,2);
        for(float& x:l)x=std::abs(x)+1.f;
        std::vector<int> cnt(stride,pools),v(b,W);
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
        bench("ac4",W,b,H,pools,b==1,total>=32?12:48,launch);
    }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");if(!only || !strcmp(only,"ac1")) ac1::run();if(!only || !strcmp(only,"ac2f")) ac2f::run();if(!only || !strcmp(only,"ac3")) ac3::run();if(!only || !strcmp(only,"ac4")) ac4::run();CK(cudaStreamDestroy(s));return 0;}
