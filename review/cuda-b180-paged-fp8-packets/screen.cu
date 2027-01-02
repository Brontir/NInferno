#include "bench.h"
namespace ac2i {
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
    for(int batch:{1,2})for(int H:{16,24})for(int W:{31,32,33,40,48,56,63,64,72,76,80,84,86,98,112,118,121,128,149,161,170,174,192,212,256,286,319,397,458,512,697,768,1024,1524,2017})for(int mis:{0,1}) {
        if(mis && W!=33 && W!=128)continue;
        int n=batch*W*H*256;
        Buf<B> q(n+mis),out(n);
        auto x=vals<B>(q.n);
        for(int i=0;i<256;i++)x[i+mis]=B((i%3?-0.f:0.f));
        q.up(x);
        bool take = W>=32 && 4LL*n<=prop.l2CacheSize && 1LL*W*batch*H>=16LL*sms;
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
        if(!mis)bench("ac2i",W,batch,H,prop.l2CacheSize,take,(W>=512?10:64),launch);
    }
}

}
#include <cuda_fp8.h>
namespace kv {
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

constexpr int kPagedKVPageSize=64;
inline constexpr int kPagedKVPageShift = 6;
inline constexpr int kPagedKVPageMask  = kPagedKVPageSize - 1;

static_assert(kPagedKVPageSize == (1 << kPagedKVPageShift));

struct PagedKVDirectMetadata {
    const std::int32_t* table;

    __device__ __forceinline__ std::int32_t valid_tokens(std::int32_t width) const { return width; }

    __device__ __forceinline__ const std::int32_t* block_table() const { return table; }
};

template <bool Masked>
struct PagedKVBatchMetadata {
    const std::int32_t* tables;
    const std::int32_t* valid_columns;
    const std::int32_t* table_rows;
    std::int32_t table_stride;

    __device__ __forceinline__ std::int32_t valid_tokens(std::int32_t width) const {
        if constexpr (Masked) {
            const std::int32_t valid = valid_columns[0];
            return valid <= 0 ? 0 : (valid < width ? valid : width);
        }
        return width;
    }

    __device__ __forceinline__ const std::int32_t* block_table() const {
        return tables + static_cast<std::int64_t>(table_rows[0]) * table_stride;
    }
};

__device__ __forceinline__ std::int32_t paged_kv_physical_page(const std::int32_t* block_table,
                                                               std::int32_t position) {
    return block_table[position >> kPagedKVPageShift];
}

template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t paged_kv_page_head_offset(std::int32_t physical_page,
                                                                  std::int32_t head) {
    return static_cast<std::int64_t>(LeadingExtent) * kPagedKVPageSize *
           (static_cast<std::int64_t>(head) +
            static_cast<std::int64_t>(HeadExtent) * physical_page);
}

template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t
paged_kv_element_offset(std::int32_t physical_page, std::int32_t head, std::int32_t page_offset,
                        std::int32_t leading) {
    return paged_kv_page_head_offset<LeadingExtent, HeadExtent>(physical_page, head) +
           static_cast<std::int64_t>(LeadingExtent) * page_offset + leading;
}

template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t
paged_kv_element_offset(const std::int32_t* block_table, std::int32_t head, std::int32_t position,
                        std::int32_t leading) {
    return paged_kv_element_offset<LeadingExtent, HeadExtent>(
        paged_kv_physical_page(block_table, position), head, position & kPagedKVPageMask, leading);
}

inline constexpr int kKVCacheAppendFullHeadDim = 256;

// Both rotated formats use two or four heads, so each two-warp CTA
// covers whole row pairs. Splitting K and V costs one CTA per input row.
// Bound the split grid to one such CTA per SM warp scheduler.
inline constexpr int kKVRotatedSplitWarps = 2;

constexpr bool kv_split_rotated_planes(std::int64_t rows, int sms) { return rows <= 4LL * sms; }

template <int KVHeadsValue>
struct KVCacheAppendFullGeometry {
    static_assert(KVHeadsValue == 4 || KVHeadsValue == 2);
    static_assert(KVHeadsValue % kKVRotatedSplitWarps == 0);
    static constexpr int KVHeads = KVHeadsValue;
};

using KVCacheAppendD256Kv4 = KVCacheAppendFullGeometry<4>;
using KVCacheAppendD256Kv2 = KVCacheAppendFullGeometry<2>;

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


// The largest of the warp's magnitudes, 0 for a lane whose magnitude is NaN. The bits of numbers
// from +0 up order as unsigned integers do, whose maximum over a warp is one instruction from sm_80
// on.
__device__ __forceinline__ float warp_max_magnitude(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __uint_as_float(__reduce_max_sync(kFullWarpMask, __float_as_uint(fmaxf(x, 0.0f))));
#else
    return warp_max(x);
#endif
}


// Apply the five lane dimensions of a Sylvester transform to independent columns. Keeping the
// column loop inside each stage exposes their independent shuffle instructions while preserving
// the butterfly and rounding order of every column.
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

// Factorized H256 support for latency-oriented kernels that distribute one D256 row across four
// G64 warps. The H64 fragments are intentionally unnormalized; the final H4 leaf applies 2^-4.
__device__ __forceinline__ void hadamard_d64_fragment_inplace(float (&values)[2], int lane) {
    hadamard_d32_columns_inplace(values, lane);
    const float low  = values[0];
    const float high = values[1];
    values[0]        = __fadd_rn(low, high);
    values[1]        = __fsub_rn(low, high);
}

__device__ __forceinline__ float
normalized_hadamard_d256_group_value_from_h64(float x0, float x1, float x2, float x3, int group) {
    const float y0  = (group & 1) == 0 ? __fadd_rn(x0, x1) : __fsub_rn(x0, x1);
    const float y1  = (group & 1) == 0 ? __fadd_rn(x2, x3) : __fsub_rn(x2, x3);
    const float out = (group & 2) == 0 ? __fadd_rn(y0, y1) : __fsub_rn(y0, y1);
    return __fmul_rn(out, 0x1p-4f);
}

// One full warp owns one D256 row. Lane l carries dimensions l+32*r in values[r]. The fixed
// normalized Sylvester transform is shared by persistent K preparation and transient Q
// preparation; it never materializes an intermediate row outside registers.
__device__ __forceinline__ void normalized_hadamard_d256_inplace(float (&values)[8], int lane) {
    hadamard_d32_columns_inplace(values, lane);

#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int offset = 0; offset < span; ++offset) {
                const float low              = values[base + offset];
                const float high             = values[base + offset + span];
                values[base + offset]        = __fadd_rn(low, high);
                values[base + offset + span] = __fsub_rn(low, high);
            }
        }
    }

#pragma unroll
    for (float& value : values) { value = __fmul_rn(value, 0x1p-4f); }
}

// The same transform of several rows, row r's values at 8 r. Stage by stage over all of them: a
// warp issues the shuffles of the other rows while it waits for those of one.
template <int Values>
__device__ __forceinline__ void normalized_hadamard_d256_rows_inplace(float (&values)[Values],
                                                                      int lane) {
    static_assert(Values % 8 == 0);
    hadamard_d32_columns_inplace(values, lane);
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < Values; base += 2 * span) {
#pragma unroll
            for (int offset = 0; offset < span; ++offset) {
                const float low              = values[base + offset];
                const float high             = values[base + offset + span];
                values[base + offset]        = __fadd_rn(low, high);
                values[base + offset + span] = __fsub_rn(low, high);
            }
        }
    }
#pragma unroll
    for (float& value : values) { value = __fmul_rn(value, 0x1p-4f); }
}


// One lane reads eight adjacent BF16 elements. The public append operation
// accepts a contiguous view starting at any element.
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


inline constexpr int kKVCacheInt8HeadDim = 256;
inline constexpr int kKVCacheInt8Group   = 64;
inline constexpr int kKVCacheInt8Groups  = kKVCacheInt8HeadDim / kKVCacheInt8Group;

template <typename Geometry>
__device__ __forceinline__ std::int64_t
kv_cache_int8_quant_code_index(int physical_page, int kv_head, int d, int page_offset) {
    return paged_kv_element_offset<kKVCacheInt8HeadDim, Geometry::KVHeads>(physical_page, kv_head,
                                                                           page_offset, d);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t
kv_cache_int8_quant_scale_index(int physical_page, int kv_head, int group, int page_offset) {
    return paged_kv_element_offset<kKVCacheInt8Groups, Geometry::KVHeads>(physical_page, kv_head,
                                                                          page_offset, group);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_int8_quant_src_index(int kv_head, int d,
                                                                      int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kKVCacheInt8HeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(Geometry::KVHeads) * token);
}

struct KVCacheInt8QuantParams {
    __half scale;
    float inverse_scale;
};

// Exact persistent group-scale boundary shared by standalone and fused append. The stored scale is
// FP16-RNE(absmax/127); codes always use the reciprocal of that represented FP16 value.
__device__ __forceinline__ KVCacheInt8QuantParams kv_cache_int8_quant_params(float absmax) {
    const __half scale            = __float2half_rn(absmax > 0.0f ? absmax / 127.0f : 0.0f);
    const float represented_scale = __half2float(scale);
    return {
        .scale         = scale,
        .inverse_scale = represented_scale > 0.0f ? 1.0f / represented_scale : 0.0f,
    };
}

__device__ __forceinline__ std::int8_t kv_cache_int8_quant_code(float x, float inv_scale) {
    if (inv_scale == 0.0f) { return static_cast<std::int8_t>(0); }
    int q = __float2int_rn(x * inv_scale);
    q     = max(-127, min(127, q));
    return static_cast<std::int8_t>(q);
}

__device__ __forceinline__ std::uint8_t float_to_e4m3(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#else
    const unsigned bits      = __float_as_uint(x);
    const unsigned sign      = (bits >> 24) & 0x80u;
    const unsigned magnitude = bits & 0x7fffffffu;
    // Under 2^-6 codes are multiples of 2^-9, the last place of a float at 2^14: the sum rounds,
    // up to the smallest normal (code 8) too.
    const unsigned tiny = __float_as_uint(__fadd_rn(__uint_as_float(magnitude), 0x1p14f)) & 15u;
    // Else 20 bits of the fraction go, ties to even, and the exponent's bias falls from 127 to 7.
    // Infinity saturates with the rest; a NaN has one code, whatever its sign.
    const unsigned rounded = (magnitude + 0x7ffffu + ((magnitude >> 20) & 1u)) >> 20;
    const unsigned code    = magnitude < 0x3c800000u ? tiny : min(rounded - (127u - 7u) * 8u, 126u);
    return static_cast<std::uint8_t>(magnitude > 0x7f800000u ? 0x7fu : sign | code);
#endif
}
inline constexpr int kKVCacheFp8HeadDim        = 256;
inline constexpr int kKVCacheFp8Groups         = 1;
inline constexpr float kKVCacheFp8MaxFinite    = 448.0F;
inline constexpr float kKVCacheFp8ScaleMinimum = 0x1p-24F;
inline constexpr float kKVCacheFp8ScaleMaximum = 65504.0F;

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_fp8_code_index(int physical_page, int kv_head,
                                                                int d, int page_offset) {
    return paged_kv_element_offset<kKVCacheFp8HeadDim, Geometry::KVHeads>(physical_page, kv_head,
                                                                          page_offset, d);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_fp8_scale_index(int physical_page, int kv_head,
                                                                 int page_offset) {
    return paged_kv_element_offset<kKVCacheFp8Groups, Geometry::KVHeads>(physical_page, kv_head,
                                                                         page_offset, 0);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_fp8_src_index(int kv_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kKVCacheFp8HeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(Geometry::KVHeads) * token);
}

struct KVCacheFp8QuantParams {
    __half scale;
    float inverse_scale;
};

__device__ __forceinline__ KVCacheFp8QuantParams kv_cache_fp8_quant_params(float absmax) {
    if (absmax == 0.0F) { return {.scale = __float2half_rn(0.0F), .inverse_scale = 0.0F}; }
    const float raw_scale = absmax / kKVCacheFp8MaxFinite;
    const float bounded = fminf(kKVCacheFp8ScaleMaximum, fmaxf(kKVCacheFp8ScaleMinimum, raw_scale));
    const __half scale  = __float2half_rn(bounded);
    const float represented_scale = __half2float(scale);
    return {.scale = scale, .inverse_scale = 1.0F / represented_scale};
}

__device__ __forceinline__ std::uint8_t kv_cache_fp8_quant_code(float x, float inverse_scale) {
    if (inverse_scale == 0.0F) { return 0; }
    return float_to_e4m3(x * inverse_scale);
}

__device__ __forceinline__ std::uint32_t bf16x2_bits_to_f16x2_bits(std::uint32_t bits) {
    const auto in_range = [](float v) { return isfinite(v) ? fminf(fmaxf(v, -65504.0F), 65504.0F) : v; };
    const __half2 converted = __floats2half2_rn(in_range(__uint_as_float(bits << 16)),
                                                in_range(__uint_as_float(bits & 0xffff0000U)));
    return load_vec<std::uint32_t>(&converted);
}

__device__ __forceinline__ int4 bf16x8_bits_to_f16x8_bits(int4 bits) {
    return make_int4(
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.x))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.y))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.z))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.w))));
}

namespace before {
template <typename Geometry>
__device__ __forceinline__ void
kv_cache_append_full_fp8_row(const __nv_bfloat16* __restrict__ k,
                             const __nv_bfloat16* __restrict__ v,
                             std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
                             __half* __restrict__ scale_k, __half* __restrict__ scale_v, int token,
                             int kv_head, int physical_page, int page_off, int lane) {
    float values[8];
    float local_absmax = 0.0F;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        values[r]   = __bfloat162float(k[kv_cache_fp8_src_index<Geometry>(kv_head, d, token)]);
    }
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (float value : values) { local_absmax = fmaxf(local_absmax, fabsf(value)); }
    const auto k_quant = kv_cache_fp8_quant_params(warp_max_magnitude(local_absmax));
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        cache_k[kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, d, page_off)] =
            kv_cache_fp8_quant_code(values[r], k_quant.inverse_scale);
    }
    if (lane == 0) {
        scale_k[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_off)] =
            k_quant.scale;
    }

    local_absmax = 0.0F;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d  = lane + 32 * r;
        values[r]    = __bfloat162float(v[kv_cache_fp8_src_index<Geometry>(kv_head, d, token)]);
        local_absmax = fmaxf(local_absmax, fabsf(values[r]));
    }
    const auto v_quant = kv_cache_fp8_quant_params(warp_max_magnitude(local_absmax));
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        cache_v[kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, d, page_off)] =
            kv_cache_fp8_quant_code(values[r], v_quant.inverse_scale);
    }
    if (lane == 0) {
        scale_v[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_off)] =
            v_quant.scale;
    }
}

template <typename Geometry, typename Metadata, bool MultiBatch = false>
__global__ void kv_cache_append_full_bf16_kernel(const __nv_bfloat16* __restrict__ k,
                                                 const __nv_bfloat16* __restrict__ v,
                                                 const std::int32_t* __restrict__ positions,
                                                 Metadata metadata,
                                                 __nv_bfloat16* __restrict__ cache_k,
                                                 __half* __restrict__ cache_v, std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * kKVCacheAppendFullHeadDim *
                            Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int VecElems = 8;
    const int tokens       = metadata.valid_tokens(width);
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n   = static_cast<std::int64_t>(tokens) * Geometry::KVHeads *
                           (kKVCacheAppendFullHeadDim / VecElems);
    if (idx >= n) return;

    const int vec      = static_cast<int>(idx % (kKVCacheAppendFullHeadDim / VecElems));
    const int tmp      = static_cast<int>(idx / (kKVCacheAppendFullHeadDim / VecElems));
    const int kv_head  = tmp % Geometry::KVHeads;
    const int token    = tmp / Geometry::KVHeads;
    const int d        = vec * VecElems;
    const int position = positions[0] + token;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    const std::int64_t src_off =
        static_cast<std::int64_t>(d) + static_cast<std::int64_t>(kKVCacheAppendFullHeadDim) *
                                           (kv_head + Geometry::KVHeads * token);
    const int4 k_value = load_vec<int4>(&k[src_off]);
    const int4 v_value = bf16x8_bits_to_f16x8_bits(load_vec<int4>(&v[src_off]));
    physical_page      = __shfl_sync(0xffffffffu, physical_page, 0);
    const std::int64_t cache_off =
        paged_kv_element_offset<kKVCacheAppendFullHeadDim, Geometry::KVHeads>(
            physical_page, kv_head, position & kPagedKVPageMask, d);
    store_vec(&cache_k[cache_off], k_value);
    store_vec(&cache_v[cache_off], v_value);
}

template <typename Geometry, typename Metadata, int Warps = 8>
__launch_bounds__(256) __global__
    void kv_cache_append_full_fp8_kernel(const __nv_bfloat16* __restrict__ k,
                                         const __nv_bfloat16* __restrict__ v,
                                         const std::int32_t* __restrict__ positions,
                                         Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                         std::uint8_t* __restrict__ cache_v,
                                         __half* __restrict__ scale_k, __half* __restrict__ scale_v,
                                         std::int32_t width) {
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int unit              = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units             = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    kv_cache_append_full_fp8_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token, kv_head,
                                           physical_page, position & kPagedKVPageMask, lane);
}

// Independent request rows share physical planes, but select separate input and table rows.
template <typename Geometry, bool Masked, int Warps = 8>
__launch_bounds__(256) __global__
    void kv_cache_append_full_fp8_batch_kernel(const __nv_bfloat16* k, const __nv_bfloat16* v,
                                               const std::int32_t* positions,
                                               PagedKVBatchMetadata<Masked> metadata,
                                               std::uint8_t* cache_k, std::uint8_t* cache_v,
                                               __half* scale_k, __half* scale_v,
                                               std::int32_t width) {
    const int batch = blockIdx.z;
    metadata.table_rows += batch;
    if constexpr (Masked) metadata.valid_columns += batch;
    const int tokens = metadata.valid_tokens(width);
    const int unit   = blockIdx.x * Warps + (threadIdx.x >> 5);
    if (unit >= tokens * Geometry::KVHeads) return;
    const int token         = unit / Geometry::KVHeads;
    const int kv_head       = unit % Geometry::KVHeads;
    const int lane          = threadIdx.x & 31;
    const auto input_offset = static_cast<std::int64_t>(batch) * width * 256 * Geometry::KVHeads;
    const int position      = positions[batch * width] + token;
    const auto* table       = metadata.block_table();
    int page                = lane == 0 ? paged_kv_physical_page(table, position) : 0;
    page                    = __shfl_sync(0xffffffffU, page, 0);
    kv_cache_append_full_fp8_row<Geometry>(k + input_offset, v + input_offset, cache_k, cache_v,
                                           scale_k, scale_v, token, kv_head, page,
                                           position & kPagedKVPageMask, lane);
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__
    void kv_cache_append_full_fp8_page_kernel(const __nv_bfloat16* __restrict__ k,
                                              const __nv_bfloat16* __restrict__ v,
                                              const std::int32_t* __restrict__ positions,
                                              Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                              std::uint8_t* __restrict__ cache_v,
                                              __half* __restrict__ scale_k,
                                              __half* __restrict__ scale_v, std::int32_t width) {
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int kv_head           = static_cast<int>(blockIdx.y);
    const int tile_delta        = static_cast<int>(blockIdx.x);
    const int base_position     = positions[0];
    const int tile_position     = (base_position / TokensPerTile + tile_delta) * TokensPerTile;
    const int logical_page      = tile_position >> kPagedKVPageShift;
    const int token_begin       = max(0, tile_position - base_position);
    const int token_end         = min(tokens, tile_position + TokensPerTile - base_position);
    if (token_begin >= token_end) return;

    const int token = token_begin + warp;
    if (token >= token_end) return;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? block_table[logical_page] : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    const int position              = base_position + token;
    kv_cache_append_full_fp8_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token, kv_head,
                                           physical_page, position & kPagedKVPageMask, lane);
}


}
template <typename Geometry>
__device__ __forceinline__ void
kv_cache_append_full_fp8_row(const __nv_bfloat16* __restrict__ k,
                             const __nv_bfloat16* __restrict__ v,
                             std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
                             __half* __restrict__ scale_k, __half* __restrict__ scale_v, int token,
                             int kv_head, int physical_page, int page_off, int lane) {
    float values[8];
    float local_absmax = 0.0F;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        values[r]   = __bfloat162float(k[kv_cache_fp8_src_index<Geometry>(kv_head, d, token)]);
    }
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (float value : values) { local_absmax = fmaxf(local_absmax, fabsf(value)); }
    const auto k_quant = kv_cache_fp8_quant_params(warp_max_magnitude(local_absmax));
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        cache_k[kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, d, page_off)] =
            kv_cache_fp8_quant_code(values[r], k_quant.inverse_scale);
    }
    if (lane == 0) {
        scale_k[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_off)] =
            k_quant.scale;
    }

    local_absmax = 0.0F;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d  = lane + 32 * r;
        values[r]    = __bfloat162float(v[kv_cache_fp8_src_index<Geometry>(kv_head, d, token)]);
        local_absmax = fmaxf(local_absmax, fabsf(values[r]));
    }
    const auto v_quant = kv_cache_fp8_quant_params(warp_max_magnitude(local_absmax));
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        cache_v[kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, d, page_off)] =
            kv_cache_fp8_quant_code(values[r], v_quant.inverse_scale);
    }
    if (lane == 0) {
        scale_v[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_off)] =
            v_quant.scale;
    }
}

template <typename Geometry, typename Metadata, bool MultiBatch = false>
__global__ void kv_cache_append_full_bf16_kernel(const __nv_bfloat16* __restrict__ k,
                                                 const __nv_bfloat16* __restrict__ v,
                                                 const std::int32_t* __restrict__ positions,
                                                 Metadata metadata,
                                                 __nv_bfloat16* __restrict__ cache_k,
                                                 __half* __restrict__ cache_v, std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * kKVCacheAppendFullHeadDim *
                            Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int VecElems = 8;
    const int tokens       = metadata.valid_tokens(width);
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n   = static_cast<std::int64_t>(tokens) * Geometry::KVHeads *
                           (kKVCacheAppendFullHeadDim / VecElems);
    if (idx >= n) return;

    const int vec      = static_cast<int>(idx % (kKVCacheAppendFullHeadDim / VecElems));
    const int tmp      = static_cast<int>(idx / (kKVCacheAppendFullHeadDim / VecElems));
    const int kv_head  = tmp % Geometry::KVHeads;
    const int token    = tmp / Geometry::KVHeads;
    const int d        = vec * VecElems;
    const int position = positions[0] + token;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    const std::int64_t src_off =
        static_cast<std::int64_t>(d) + static_cast<std::int64_t>(kKVCacheAppendFullHeadDim) *
                                           (kv_head + Geometry::KVHeads * token);
    const int4 k_value = load_vec<int4>(&k[src_off]);
    const int4 v_value = bf16x8_bits_to_f16x8_bits(load_vec<int4>(&v[src_off]));
    physical_page      = __shfl_sync(0xffffffffu, physical_page, 0);
    const std::int64_t cache_off =
        paged_kv_element_offset<kKVCacheAppendFullHeadDim, Geometry::KVHeads>(
            physical_page, kv_head, position & kPagedKVPageMask, d);
    store_vec(&cache_k[cache_off], k_value);
    store_vec(&cache_v[cache_off], v_value);
}

template <typename Geometry, typename Metadata, int Warps = 8>
__launch_bounds__(256) __global__
    void kv_cache_append_full_fp8_kernel(const __nv_bfloat16* __restrict__ k,
                                         const __nv_bfloat16* __restrict__ v,
                                         const std::int32_t* __restrict__ positions,
                                         Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                         std::uint8_t* __restrict__ cache_v,
                                         __half* __restrict__ scale_k, __half* __restrict__ scale_v,
                                         std::int32_t width) {
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int unit              = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units             = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    kv_cache_append_full_fp8_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token, kv_head,
                                           physical_page, position & kPagedKVPageMask, lane);
}

// Native E4M3 prefill overlaps K and V issue in one warp.
// The caller checks packet alignment and both inputs have a 256-element pitch.
template <typename Geometry>
__device__ __forceinline__ void kv_cache_append_fp8_packet_row(
    const __nv_bfloat16* k, const __nv_bfloat16* v, std::uint8_t* cache_k, std::uint8_t* cache_v,
    __half* scale_k, __half* scale_v, int token, int kv_head, int page, int off, int lane) {
    const auto src   = kv_cache_fp8_src_index<Geometry>(kv_head, 0, token);
    const auto dst   = kv_cache_fp8_code_index<Geometry>(page, kv_head, 8 * lane, off);
    const auto scale = kv_cache_fp8_scale_index<Geometry>(page, kv_head, off);
    float x[8], y[8];
    load_cache_packet<true>(v + src, lane, y);
    load_rotated_packet<true>(k + src, lane, x);
    float mk = 0.0F, mv = 0.0F;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mk = fmaxf(mk, fabsf(x[j]));
        mv = fmaxf(mv, fabsf(y[j]));
    }
    const auto qk   = kv_cache_fp8_quant_params(warp_max_magnitude(mk));
    const auto qv   = kv_cache_fp8_quant_params(warp_max_magnitude(mv));
    const auto pack = [](const float* values, float inv) {
        unsigned words[2] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 pair = make_float2(values[2 * j] * inv, values[2 * j + 1] * inv);
            const auto code   = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
            words[j / 2] |= unsigned(inv == 0.0F ? 0 : code) << (16 * (j & 1));
        }
        return make_uint2(words[0], words[1]);
    };
    store_vec(cache_k + dst, pack(x, qk.inverse_scale));
    store_vec(cache_v + dst, pack(y, qv.inverse_scale));
    if (lane == 0) {
        scale_k[scale] = qk.scale;
        scale_v[scale] = qv.scale;
    }
}

// Independent request rows share physical planes, but select separate input and table rows.
template <typename Geometry, bool Masked, int Warps = 8, bool Packets = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_fp8_batch_kernel(const __nv_bfloat16* k, const __nv_bfloat16* v,
                                               const std::int32_t* positions,
                                               PagedKVBatchMetadata<Masked> metadata,
                                               std::uint8_t* cache_k, std::uint8_t* cache_v,
                                               __half* scale_k, __half* scale_v,
                                               std::int32_t width) {
    const int batch = blockIdx.z;
    metadata.table_rows += batch;
    if constexpr (Masked) metadata.valid_columns += batch;
    const int tokens = metadata.valid_tokens(width);
    const int unit   = blockIdx.x * Warps + (threadIdx.x >> 5);
    if (unit >= tokens * Geometry::KVHeads) return;
    const int token         = unit / Geometry::KVHeads;
    const int kv_head       = unit % Geometry::KVHeads;
    const int lane          = threadIdx.x & 31;
    const auto input_offset = static_cast<std::int64_t>(batch) * width * 256 * Geometry::KVHeads;
    const int position      = positions[batch * width] + token;
    const auto* table       = metadata.block_table();
    int page                = lane == 0 ? paged_kv_physical_page(table, position) : 0;
    page                    = __shfl_sync(0xffffffffU, page, 0);
    if constexpr (Packets) {
        kv_cache_append_fp8_packet_row<Geometry>(k + input_offset, v + input_offset, cache_k,
                                                 cache_v, scale_k, scale_v, token, kv_head, page,
                                                 position & kPagedKVPageMask, lane);
    } else {
        kv_cache_append_full_fp8_row<Geometry>(k + input_offset, v + input_offset, cache_k, cache_v,
                                               scale_k, scale_v, token, kv_head, page,
                                               position & kPagedKVPageMask, lane);
    }
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__
    void kv_cache_append_full_fp8_page_kernel(const __nv_bfloat16* __restrict__ k,
                                              const __nv_bfloat16* __restrict__ v,
                                              const std::int32_t* __restrict__ positions,
                                              Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                              std::uint8_t* __restrict__ cache_v,
                                              __half* __restrict__ scale_k,
                                              __half* __restrict__ scale_v, std::int32_t width) {
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int kv_head           = static_cast<int>(blockIdx.y);
    const int tile_delta        = static_cast<int>(blockIdx.x);
    const int base_position     = positions[0];
    const int tile_position     = (base_position / TokensPerTile + tile_delta) * TokensPerTile;
    const int logical_page      = tile_position >> kPagedKVPageShift;
    const int token_begin       = max(0, tile_position - base_position);
    const int token_end         = min(tokens, tile_position + TokensPerTile - base_position);
    if (token_begin >= token_end) return;

    const int token = token_begin + warp;
    if (token >= token_end) return;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? block_table[logical_page] : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    const int position              = base_position + token;
    kv_cache_append_full_fp8_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token, kv_head,
                                           physical_page, position & kPagedKVPageMask, lane);
}


template<int H,bool masked,bool fp8> void quant(){
    using G=KVCacheAppendFullGeometry<H>;using Meta=PagedKVBatchMetadata<masked>;
    using Code=std::conditional_t<fp8,std::uint8_t,std::int8_t>;
    constexpr int groups=fp8?1:4,len=256/groups;
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop,0));
    const bool native=10*prop.major+prop.minor>=89;
    for(int W:{16,64,127,128,129,152,188,253,347,512,771,1024})for(int batch:{1,2,4,7})for(int off:{0,1}){
        if(!fp8&&off)continue;
        if(off&&(W!=16&&W!=128))continue;
        if(batch>4&&W>512)continue;
        int pages=(W+64+batch+63)/64;
        int n=batch*W*H*256;
        Buf<B> k(n+off),v(n+off);Buf<Code> ok(size_t(batch)*pages*64*H*256+off),ov(ok.n);
        Buf<__half> sk(size_t(batch)*pages*64*H*groups),sv(sk.n);
        Buf<int> table(batch*pages),rows(batch),valid(batch),pos(W*batch);
        auto x=vals<B>(k.n,9.f),y=vals<B>(v.n,11.f);auto gk=blank<Code>(ok.n),gv=blank<Code>(ov.n);
        auto hk=blank<__half>(sk.n),hv=blank<__half>(sv.n);
        for(int i=0;i<256;i++){x[i+off]=B(i%2?-0.f:+0.f);y[i+off]=x[i+off];}
        for(int i=256;i<512;i++){x[i+off]=B((i%3-1)*1.e-7f);y[i+off]=B((i%3-1)*2.e-6f);}
        std::vector<int> t(table.n),r(batch),u(batch),p(pos.n);
        for(int i=0;i<batch*pages;i++)t[i]=batch*pages-1-i;
        for(int b=0;b<batch;b++){
            r[b]=(b+2)%batch;u[b]=masked?(b==0?W:b==1?0:W/2):W;
            for(int j=0;j<W;j++){
                int a=59+b+j;p[W*b+j]=a;
                if(j>=u[b])continue;
                int page=t[r[b]*pages+a/64];
                for(int h=0;h<H;h++)for(int key=0;key<2;key++){
                    int src=((b*W+j)*H+h)*256+off;
                    int dst=((page*H+h)*64+(a%64));
                    float val[256];
                    for(int i=0;i<256;i++)val[i]=float((key?x:y)[src+i]);
                    if(key){
                        for(int k=1;k<256;k*=2)for(int i=0;i<256;i++)if(!(i&k)){
                            float l=val[i],r=val[i+k];val[i]=l+r;val[i+k]=l-r;
                        }
                        for(float& a:val)a*=0.0625f;
                    }
                    for(int g=0;g<groups;g++){
                        float m=0.f;
                        for(int i=g*len;i<(g+1)*len;i++)m=std::max(m,std::abs(val[i]));
                        float raw=m/(fp8?448.f:127.f);
                        if(fp8&&m>0)raw=std::min(65504.f,std::max(0x1p-24f,raw));
                        __half z=__float2half_rn(raw);
                        (key?hk:hv)[dst*groups+g]=z;
                        float inv=float(z)>0.f?1.f/float(z):0.f;
                        for(int i=g*len;i<(g+1)*len;i++){
                            float v=inv?val[i]*inv:0.f;
                            (key?gk:gv)[dst*256+i+off]=fp8?Code(__nv_cvt_float_to_fp8(v,__NV_SATFINITE,__NV_E4M3)):Code(std::min(127,std::max(-127,int(std::nearbyint(v)))));
                        }
                    }
                }
            }
        }
        k.up(x);v.up(y);table.up(t);rows.up(r);valid.up(u);pos.up(p);
        Meta meta{table.p,masked?valid.p:nullptr,rows.p,pages};
        int warps=W*H>=8 && W*H*batch<=2*sms?2:8;
        bool tile=batch==1&&W>=128&&H==2;
        auto launch=[&](bool cand){
            dim3 grid((W*H+warps-1)/warps,1,batch);dim3 tiles((W+14)/8,H);
#define ARGS k.p+off,v.p+off,pos.p,meta,ok.p+off,ov.p+off,sk.p,sv.p,W
            dim3 threads(256);
            if(cand && native && !off && batch>1 && W>=128 && warps==8)
                kv_cache_append_full_fp8_batch_kernel<G,masked,8,true><<<grid,threads,0,s>>>(ARGS);
            else if(tile)before::kv_cache_append_full_fp8_page_kernel<G,Meta><<<tiles,256,0,s>>>(ARGS);
            else if(batch==1){
                if(warps==2)before::kv_cache_append_full_fp8_kernel<G,Meta,2><<<grid,64,0,s>>>(ARGS);
                else before::kv_cache_append_full_fp8_kernel<G,Meta><<<grid,256,0,s>>>(ARGS);
            } else if (warps==2)before::kv_cache_append_full_fp8_batch_kernel<G,masked,2><<<grid,64,0,s>>>(ARGS);
            else before::kv_cache_append_full_fp8_batch_kernel<G,masked><<<grid,256,0,s>>>(ARGS);
#undef ARGS
        };
        check(launch,[&](bool){compare(ok.get(),gk);compare(ov.get(),gv);compare(sk.get(),hk);compare(sv.get(),hv);ok.reset();ov.reset();sk.reset();sv.reset();});
        if(!off)bench("ac11g",W,batch,H,native?(tile?0:warps):-warps,masked,W>=512?12:48,launch);
    }
}
void quant_sweep(){
    quant<2,false,true>(); quant<2,true,true>(); quant<4,false,true>(); quant<4,true,true>();

}

template<int H,bool masked> void cases(){
    for(int W:{1,2,3,4,6,8,11,13,16,19,21,24,32,45,63})for(int batch:{2,3,4,5,7,8}){
        constexpr int pages=3;
        int n=batch*W*H*256;
        Buf<B> k(n),v(n),ok(batch*pages*64*H*256);
        Buf<__half> ov(ok.n);
        Buf<int> table(batch*pages),rows(batch),valid(batch),pos(W*batch);
        auto x=vals<B>(n),y=vals<B>(n);auto gk=blank<B>(ok.n);auto gv=blank<__half>(ov.n);
        std::vector<int> t(table.n),r(batch),u(batch),p(pos.n);
        for(int i=0;i<batch*pages;i++)t[i]=batch*pages-1-i;
        for(int b=0;b<batch;b++){
            r[b]=(b+2)%batch;u[b]=masked?(b==0?W:b==1?0:W/2):W;
            for(int j=0;j<W;j++){
                int a=59+b+j;p[W*b+j]=a;
                if(j>=u[b])continue;
                int page=t[r[b]*pages+a/64];
                for(int h=0;h<H;h++)for(int d=0;d<256;d++){
                    int src=((b*W+j)*H+h)*256+d;
                    int dst=((page*H+h)*64+(a%64))*256+d;
                    if(!d)y[src]=B(b%2?-1.e8f:1.e8f);
                    gk[dst]=x[src];gv[dst]=__float2half_rn(std::min(std::max(float(y[src]),-65504.f),65504.f));
                }
            }
        }
        k.up(x);v.up(y);table.up(t);rows.up(r);valid.up(u);pos.up(p);
        using G=KVCacheAppendFullGeometry<H>;using Meta=PagedKVBatchMetadata<masked>;
        Meta meta{table.p,masked?valid.p:nullptr,rows.p,pages};
        auto launch=[&](bool cand){
            int warps=cand && W*H>=8 && W*H*batch<=2*sms?2:8;
            dim3 grid((W*H+warps-1)/warps,1,batch);
            if(cand)kv_cache_append_full_bf16_kernel<G,Meta,true><<<grid,warps*32,0,s>>>(k.p,v.p,pos.p,meta,ok.p,ov.p,W);
            else kv_cache_append_full_bf16_kernel<G,Meta,true><<<grid,256,0,s>>>(k.p,v.p,pos.p,meta,ok.p,ov.p,W);
        };
        check(launch,[&](bool){compare(ok.get(),gk);compare(ov.get(),gv);ok.reset();ov.reset();});
        bench("ac12f",W,batch,H,(W*H>=8 && W*H*batch<=2*sms?2:8),masked,72,launch);
    }
}
void run(){quant_sweep();cases<2,false>();cases<2,true>();cases<4,false>();cases<4,true>();}

}

#define NINFERNO_BUILD_ARCH 80
namespace qsa {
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

constexpr int kTopPools=512;
namespace before {
constexpr int kSelectThreads = 1024;
constexpr int kSelectWarps   = kSelectThreads / 32;
constexpr int kRadixBins     = 4096;

// The CTA has exactly 32 warps. Each warp scans the same vector of 32 warp totals.
// The callers separate successive uses of warp_totals with a block barrier.
template <bool RegisterRows = false>
__device__ __forceinline__ int block_inclusive_scan(int x, int* warp_totals, int& total) {
    static_assert(kSelectWarps == 32);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int y = __shfl_up_sync(0xffffffffU, x, d);
        if (lane >= d) x += y;
    }
    if (lane == 31) warp_totals[warp] = x;
    __syncthreads();
    int t = warp_totals[lane];
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if constexpr (RegisterRows) {
        total = __reduce_add_sync(0xffffffffU, t);
        return x + __reduce_add_sync(0xffffffffU, lane < warp ? t : 0);
    } else
#endif
    {
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int y = __shfl_up_sync(0xffffffffU, t, d);
            if (lane >= d) t += y;
        }
        total            = __shfl_sync(0xffffffffU, t, 31);
        const int before = __shfl_sync(0xffffffffU, t, (warp + 31) & 31);
        return x + (warp ? before : 0);
    }
}

// Adjacent bins form a single vector load per thread. Only the owner of the
// boundary inspects individual counts. If there are fewer votes than k the
// caller handles zero scores without reading result.
template <bool RegisterRows>
__device__ __forceinline__ int find_bin(const int* hist, int bins, int k, int* warp_totals,
                                        int* result) {
    const int tid = threadIdx.x;
    if (bins == 256) {
        if (tid < 32) {
            const int top   = bins - 8 * tid;
            const int4 a    = *reinterpret_cast<const int4*>(hist + top - 8);
            const int4 b    = *reinterpret_cast<const int4*>(hist + top - 4);
            const int local = (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
            int incl        = local;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const int y = __shfl_up_sync(0xffffffffU, incl, d);
                if (tid >= d) incl += y;
            }
            int above = incl - local;
            if (above < k && k <= incl) {
                for (int e = 1; e <= 8; ++e) {
                    const int c = hist[top - e];
                    if (above + c >= k) {
                        result[0] = top - e;
                        result[1] = k - above;
                        result[2] = c;
                        break;
                    }
                    above += c;
                }
            }
        }
        __syncthreads();
        return 0; // No vote total is needed after the first digit.
    }
    const int per = bins / kSelectThreads;
    const int top = bins - tid * per;
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if constexpr (RegisterRows) {
        int4 v;
        if (per == 4) {
            v = *reinterpret_cast<const int4*>(hist + top - 4);
        } else {
            const int2 z = *reinterpret_cast<const int2*>(hist + top - 2);
            v            = make_int4(0, 0, z.x, z.y);
        }
        const int local = (v.x + v.y) + (v.z + v.w);
        // Only the warp containing the requested rank needs its lane prefixes.
        const int lane = tid & 31, warp = tid >> 5;
        const int group = __reduce_add_sync(0xffffffffU, local);
        if (lane == 0) warp_totals[warp] = group;
        __syncthreads();
        const int votes  = warp_totals[lane];
        const int before = __reduce_add_sync(0xffffffffU, lane < warp ? votes : 0);
        const int total  = __reduce_add_sync(0xffffffffU, votes);
        if (before < k && k <= before + group) {
            int incl = local;
#    pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const int y = __shfl_up_sync(0xffffffffU, incl, d);
                if (lane >= d) incl += y;
            }
            const int above = before + incl - local;
            if (above < k && k <= before + incl) {
                // Counts run from high to low as w, z, y, x.
                // A two-bin load always resolves in the first pair.
                int rem        = k - above;
                const bool low = rem > v.w + v.z;
                rem -= low ? v.w + v.z : 0;
                const int hi_count = low ? v.y : v.w;
                const int lo_count = low ? v.x : v.z;
                const bool tail    = rem > hi_count;
                result[0]          = top - 1 - int(tail) - 2 * int(low);
                result[1]          = rem - (tail ? hi_count : 0);
                result[2]          = tail ? lo_count : hi_count;
            }
        }
        __syncthreads();
        return total;
    }
#endif
    int local = 0;
    if (per == 4) {
        const int4 v = *reinterpret_cast<const int4*>(hist + top - 4);
        local        = (v.x + v.y) + (v.z + v.w);
    } else if (per == 2) {
        const int2 v = *reinterpret_cast<const int2*>(hist + top - 2);
        local        = v.x + v.y;
    } else if (top > 0) {
        local = hist[top - 1];
    }
    int total        = 0;
    const int inclus = block_inclusive_scan(local, warp_totals, total);
    int above        = inclus - local;
    if (above < k && k <= inclus) {
        for (int e = 1; e <= per; ++e) {
            const int c = hist[top - e];
            if (above + c >= k) {
                result[0] = top - e;
                result[1] = k - above;
                result[2] = c;
                break;
            }
            above += c;
        }
    }
    __syncthreads();
    return total;
}

// The histogram is dead. Use its first 1024 words to hold the equality bitmap
// for one chunk of 32768 keys. bits already holds the strict winners.
template <bool RegisterRows>
__device__ __forceinline__ int fill_equal(unsigned* bits, const unsigned* equal, int words, int k,
                                          int* warp_totals) {
    const int tid = threadIdx.x, lane = tid & 31;
    __syncthreads();
    const unsigned mask = tid < words ? equal[tid] : 0U;
    const int count     = __popc(mask);
    int total           = 0;
    const int end       = block_inclusive_scan<RegisterRows>(count, warp_totals, total);
    const int take      = k - (end - count);
    unsigned selected   = take >= count ? mask : 0U;
    // At most one word needs clipping. Its warp ranks that word's bits in parallel.
    const bool split      = take > 0 && take < count;
    const unsigned owners = __ballot_sync(0xffffffffU, split);
    if (owners) {
        const int owner     = __ffs(owners) - 1;
        const unsigned word = __shfl_sync(0xffffffffU, mask, owner);
        const int need      = __shfl_sync(0xffffffffU, take, owner);
        const int before    = __popc(word & ((1U << lane) - 1U));
        const unsigned kept = __ballot_sync(0xffffffffU, before < need);
        if (split) selected = mask & kept;
    }
    if (tid < words) bits[tid] |= selected;
    return k - total;
}

// Scores are finite and >= 0 for visible pools (+0 for none positive), so their bits order them.
__device__ __forceinline__ unsigned score_key(float s) { return __float_as_uint(s); }

// One CTA selects one row. The register capacity bounds the number of keys held by
// a thread. Larger rows use the streaming path when the capacity is exhausted.
// Ties are resolved in pool order, even when the equality bitmap needs several chunks.
template <int kHeld, bool TieBallots = false, bool RegisterRows = (kHeld < 16)>
__global__ void __launch_bounds__(kSelectThreads)
    qsa_select_kernel(RowsView rows, SelectionView sel) {
    extern __shared__ __align__(16) unsigned char select_smem[];
    auto* hist = reinterpret_cast<int*>(select_smem);
    auto* bits = reinterpret_cast<std::uint32_t*>(hist + kRadixBins);
    __shared__ int warp_totals[kSelectWarps];
    __shared__ int found[3];
    const int tid = threadIdx.x, i = sel.row0 + blockIdx.x, b = blockIdx.y;
    const int width = rows.width, live = live_rows(rows, b);
    const int first = rows.positions[b * width];
    std::uint32_t* row_out =
        sel.row_blocks + (static_cast<std::int64_t>(b) * width + i) * sel.words;
    const int end = i < live ? first + i + 1 : 0;
    const int nv  = end / kPool;
    if (nv <= kTopPools) {
        const int visible = nv + (end % kPool != 0);
        for (int w = tid; w < sel.words; w += kSelectThreads) {
            const int count = min(32, max(0, visible - w * 32));
            row_out[w]      = count == 32 ? 0xffffffffU : (1U << count) - 1U;
        }
        return;
    }
    const float* s =
        sel.scores + (static_cast<std::int64_t>(b) * sel.score_rows + i - sel.row0) * sel.pools;
    // Up to three radix passes (12, 11, 8 bits) find T, the 512th largest key, and how many
    // of the keys equal to T the selection takes. Up to kHeld keys per thread, the row's
    // keys stay in registers, loaded once for the passes.
    // A register-only launch is bounded by the selection's full capacity.
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    const bool held = RegisterRows || nv <= kSelectThreads * kHeld;
#else
    const bool held = nv <= kSelectThreads * kHeld;
#endif
    unsigned keys[kHeld];
    if (held) {
#pragma unroll
        for (int e = 0; e < kHeld; ++e) {
            const int j = e * kSelectThreads + tid;
            keys[e]     = j < nv ? score_key(__ldcg(s + j)) : 0U;
        }
    }
    unsigned prefix = 0;
    int k           = kTopPools;
    int equal_total = 0;
    // Scores are >= 0: bit 31 is clear. 12 bits of exponent and mantissa first, so the
    // scores (a few binades) spread over many bins and the shared atomics rarely collide.
    constexpr int kShift[3] = {19, 8, 0};
    constexpr int kBits[3]  = {12, 11, 8};
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int bins = 1 << kBits[pass];
        for (int e = tid; e < bins; e += kSelectThreads) hist[e] = 0;
        __syncthreads();
        const unsigned high_mask = pass == 0 ? 0U : ~0U << (kShift[pass] + kBits[pass]);
        const auto count         = [&](int j, unsigned key) {
            if (j < nv && (pass != 0 || key != 0) && (key & high_mask) == prefix)
                atomicAdd(&hist[(key >> kShift[pass]) & (bins - 1)], 1);
        };
        if (held) {
#pragma unroll
            for (int e = 0; e < kHeld; ++e) {
                if (e * kSelectThreads >= nv) break;
                count(e * kSelectThreads + tid, keys[e]);
            }
        } else {
            // Separate loads from their dependent votes. The last stripe
            // is predicated like the register-resident version.
            for (int base = 0; base < nv; base += 4 * kSelectThreads) {
                unsigned tile[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int j = base + r * kSelectThreads + tid;
                    tile[r]     = j < nv ? score_key(__ldcg(s + j)) : 0U;
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) count(base + r * kSelectThreads + tid, tile[r]);
            }
        }
        __syncthreads();
        const int votes = find_bin<RegisterRows>(hist, bins, k, warp_totals, found);
        if (pass == 0 && votes <= kTopPools) {
            // Exactly k positives means that even subnormals win. Otherwise
            // the zero bucket fills the remaining places in pool order.
            prefix      = votes == kTopPools ? 1U : 0U;
            k           = kTopPools - votes;
            equal_total = votes == kTopPools ? 0 : nv - votes;
            break;
        }
        prefix |= static_cast<unsigned>(found[0]) << kShift[pass];
        k           = found[1];
        equal_total = found[2];
        // The next pass clears only hist. Its barriers precede reuse of found.
        // When the boundary bucket is exhausted its lower bound suffices.
        if (k == equal_total) break;
    }
    if (held && k == equal_total) {
        // Every key equal to T is taken: the selection is the keys >= T, in any order.
#pragma unroll
        for (int e = 0; e < kHeld; ++e) {
            const int j         = e * kSelectThreads + tid;
            const unsigned word = __ballot_sync(0xffffffffU, j < nv && keys[e] >= prefix);
            if ((tid & 31) == 0 && j < nv) bits[j >> 5] = word;
        }
    } else if (k == equal_total) {
        // A long row spills out of the register tile. A warp re-reads one consecutive
        // word of pools, with no first pass to count ties and no per-pool atomics.
        const int lane = tid & 31;
        for (int base = tid - lane; base < nv; base += kSelectThreads) {
            const int j         = base + lane;
            const bool take     = j < nv && score_key(__ldcg(s + j)) >= prefix;
            const unsigned word = __ballot_sync(0xffffffffU, take);
            if (lane == 0) bits[base >> 5] = word;
        }
    } else if (TieBallots && held) {
        // In the small kernels each warp contributes one word per
        // register. Resolve ties in increasing word and lane order.
        const int lane     = tid & 31;
        const int warp     = tid >> 5;
        const unsigned eq0 = __ballot_sync(0xffffffffU, tid < nv && keys[0] == prefix);
        unsigned eq1       = 0;
        if constexpr (kHeld == 2) {
            eq1 = __ballot_sync(0xffffffffU, tid + kSelectThreads < nv && keys[1] == prefix);
        }
        // Two independent counts. Neither can exceed 1024.
        if (lane == 31) warp_totals[warp] = __popc(eq0) | (__popc(eq1) << 16);
        __syncthreads();
        int incl = warp_totals[lane];
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int y = __shfl_up_sync(0xffffffffU, incl, d);
            if (lane >= d) incl += y;
        }
        int prior = __shfl_sync(0xffffffffU, incl, (warp + 31) & 31);
        if (warp == 0) prior = 0;
        const int all = __shfl_sync(0xffffffffU, incl, 31);
#pragma unroll
        for (int e = 0; e < kHeld; ++e) {
            const int j     = e * kSelectThreads + tid;
            const int base  = e == 0 ? prior & 65535 : (all & 65535) + (prior >> 16);
            const int local = __popc((e == 0 ? eq0 : eq1) & ((1U << lane) - 1));
            const bool take =
                j < nv && (keys[e] > prefix || (keys[e] == prefix && base + local < k));
            const unsigned word = __ballot_sync(0xffffffffU, take);
            if (lane == 0 && j < nv) bits[j >> 5] = word;
        }
    } else {
        auto* equal     = reinterpret_cast<unsigned*>(hist);
        const int lane  = tid & 31;
        const int warp  = tid >> 5;
        const int words = (nv + 31) >> 5;
        const auto mark = [&](int w, int j, unsigned key, unsigned* dst) {
            const unsigned gt = __ballot_sync(0xffffffffU, j < nv && key > prefix);
            const unsigned eq = __ballot_sync(0xffffffffU, j < nv && key == prefix);
            if (lane == 0) {
                dst[w]   = gt;
                equal[w] = eq;
            }
        };
        if (held) {
            static_assert(kHeld <= 32);
#pragma unroll
            for (int e = 0; e < kHeld; ++e) {
                const int w = e * kSelectWarps + warp;
                if (w < words) mark(w, e * kSelectThreads + tid, keys[e], bits);
            }
            fill_equal<RegisterRows>(bits, equal, words, k, warp_totals);
        } else {
            for (int base = 0; base < words; base += kSelectThreads) {
                const int len = min(kSelectThreads, words - base);
                for (int w = warp; w < len; w += kSelectWarps) {
                    const int j = (base + w) * 32 + lane;
                    mark(w, j, j < nv ? score_key(__ldcg(s + j)) : 0U, bits + base);
                }
                k = fill_equal<RegisterRows>(bits + base, equal, len, k, warp_totals);
                __syncthreads();
            }
        }
    }
    // Every visible word has one writer. Publish the unfinished pool and the
    // invisible tail here rather than initializing and correcting shared bits.
    __syncthreads();
    for (int w = tid; w < sel.words; w += kSelectThreads) {
        unsigned word = w * 32 < nv ? bits[w] : 0U;
        if (end % kPool != 0 && w == (nv >> 5)) word |= 1U << (nv & 31);
        row_out[w] = word;
    }
}


}
constexpr int kSelectThreads = 1024;
constexpr int kSelectWarps   = kSelectThreads / 32;
constexpr int kRadixBins     = 4096;

// The CTA has exactly 32 warps. Each warp scans the same vector of 32 warp totals.
// The callers separate successive uses of warp_totals with a block barrier.
template <bool RegisterRows = false>
__device__ __forceinline__ int block_inclusive_scan(int x, int* warp_totals, int& total) {
    static_assert(kSelectWarps == 32);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int y = __shfl_up_sync(0xffffffffU, x, d);
        if (lane >= d) x += y;
    }
    if (lane == 31) warp_totals[warp] = x;
    __syncthreads();
    int t = warp_totals[lane];
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if constexpr (RegisterRows) {
        total = __reduce_add_sync(0xffffffffU, t);
        return x + __reduce_add_sync(0xffffffffU, lane < warp ? t : 0);
    } else
#endif
    {
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int y = __shfl_up_sync(0xffffffffU, t, d);
            if (lane >= d) t += y;
        }
        total            = __shfl_sync(0xffffffffU, t, 31);
        const int before = __shfl_sync(0xffffffffU, t, (warp + 31) & 31);
        return x + (warp ? before : 0);
    }
}

// Adjacent bins form a single vector load per thread. Only the owner of the
// boundary inspects individual counts. If there are fewer votes than k the
// caller handles zero scores without reading result.
template <bool RegisterRows>
__device__ __forceinline__ int find_bin(const int* hist, int bins, int k, int* warp_totals,
                                        int* result) {
    const int tid = threadIdx.x;
    if (bins == 256) {
        if (tid < 32) {
            const int top   = bins - 8 * tid;
            const int4 a    = *reinterpret_cast<const int4*>(hist + top - 8);
            const int4 b    = *reinterpret_cast<const int4*>(hist + top - 4);
            const int local = (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
            int incl        = local;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const int y = __shfl_up_sync(0xffffffffU, incl, d);
                if (tid >= d) incl += y;
            }
            int above = incl - local;
            if (above < k && k <= incl) {
                for (int e = 1; e <= 8; ++e) {
                    const int c = hist[top - e];
                    if (above + c >= k) {
                        result[0] = top - e;
                        result[1] = k - above;
                        result[2] = c;
                        break;
                    }
                    above += c;
                }
            }
        }
        __syncthreads();
        return 0; // No vote total is needed after the first digit.
    }
    const int per = bins / kSelectThreads;
    const int top = bins - tid * per;
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if constexpr (RegisterRows) {
        int4 v;
        if (per == 4) {
            v = *reinterpret_cast<const int4*>(hist + top - 4);
        } else {
            const int2 z = *reinterpret_cast<const int2*>(hist + top - 2);
            v            = make_int4(0, 0, z.x, z.y);
        }
        const int local = (v.x + v.y) + (v.z + v.w);
        // Only the warp containing the requested rank needs its lane prefixes.
        const int lane = tid & 31, warp = tid >> 5;
        const int group = __reduce_add_sync(0xffffffffU, local);
        if (lane == 0) warp_totals[warp] = group;
        __syncthreads();
        const int votes  = warp_totals[lane];
        const int before = __reduce_add_sync(0xffffffffU, lane < warp ? votes : 0);
        const int total  = __reduce_add_sync(0xffffffffU, votes);
        if (before < k && k <= before + group) {
            int incl = local;
#    pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const int y = __shfl_up_sync(0xffffffffU, incl, d);
                if (lane >= d) incl += y;
            }
            const int above = before + incl - local;
            if (above < k && k <= before + incl) {
                // Counts run from high to low as w, z, y, x.
                // A two-bin load always resolves in the first pair.
                int rem        = k - above;
                const bool low = rem > v.w + v.z;
                rem -= low ? v.w + v.z : 0;
                const int hi_count = low ? v.y : v.w;
                const int lo_count = low ? v.x : v.z;
                const bool tail    = rem > hi_count;
                result[0]          = top - 1 - int(tail) - 2 * int(low);
                result[1]          = rem - (tail ? hi_count : 0);
                result[2]          = tail ? lo_count : hi_count;
            }
        }
        __syncthreads();
        return total;
    }
#endif
    int local = 0;
    if (per == 4) {
        const int4 v = *reinterpret_cast<const int4*>(hist + top - 4);
        local        = (v.x + v.y) + (v.z + v.w);
    } else if (per == 2) {
        const int2 v = *reinterpret_cast<const int2*>(hist + top - 2);
        local        = v.x + v.y;
    } else if (top > 0) {
        local = hist[top - 1];
    }
    int total        = 0;
    const int inclus = block_inclusive_scan(local, warp_totals, total);
    int above        = inclus - local;
    if (above < k && k <= inclus) {
        for (int e = 1; e <= per; ++e) {
            const int c = hist[top - e];
            if (above + c >= k) {
                result[0] = top - e;
                result[1] = k - above;
                result[2] = c;
                break;
            }
            above += c;
        }
    }
    __syncthreads();
    return total;
}

// The histogram is dead. Use its first 1024 words to hold the equality bitmap
// for one chunk of 32768 keys. bits already holds the strict winners.
template <bool RegisterRows>
__device__ __forceinline__ int fill_equal(unsigned* bits, const unsigned* equal, int words, int k,
                                          int* warp_totals) {
    const int tid = threadIdx.x, lane = tid & 31;
    __syncthreads();
    const unsigned mask = tid < words ? equal[tid] : 0U;
    const int count     = __popc(mask);
    int total           = 0;
    const int end       = block_inclusive_scan<RegisterRows>(count, warp_totals, total);
    const int take      = k - (end - count);
    unsigned selected   = take >= count ? mask : 0U;
    // At most one word needs clipping. Its warp ranks that word's bits in parallel.
    const bool split      = take > 0 && take < count;
    const unsigned owners = __ballot_sync(0xffffffffU, split);
    if (owners) {
        const int owner     = __ffs(owners) - 1;
        const unsigned word = __shfl_sync(0xffffffffU, mask, owner);
        const int need      = __shfl_sync(0xffffffffU, take, owner);
        const int before    = __popc(word & ((1U << lane) - 1U));
        const unsigned kept = __ballot_sync(0xffffffffU, before < need);
        if (split) selected = mask & kept;
    }
    if (tid < words) bits[tid] |= selected;
    return k - total;
}

// Scores are finite and >= 0 for visible pools (+0 for none positive), so their bits order them.
__device__ __forceinline__ unsigned score_key(float s) { return __float_as_uint(s); }

// One CTA selects one row. The register capacity bounds the number of keys held by
// a thread. Larger rows use the streaming path when the capacity is exhausted.
// Ties are resolved in pool order, even when the equality bitmap needs several chunks.
template <int kHeld, bool TieBallots = false, bool RegisterRows = (kHeld < 16)>
__global__ void __launch_bounds__(kSelectThreads)
    qsa_select_kernel(RowsView rows, SelectionView sel) {
    extern __shared__ __align__(16) unsigned char select_smem[];
    auto* hist = reinterpret_cast<int*>(select_smem);
    auto* bits = reinterpret_cast<std::uint32_t*>(hist + kRadixBins);
    __shared__ int warp_totals[kSelectWarps];
    __shared__ int found[3];
    const int tid = threadIdx.x, i = sel.row0 + blockIdx.x, b = blockIdx.y;
    const int width = rows.width, live = live_rows(rows, b);
    const int first = rows.positions[b * width];
    std::uint32_t* row_out =
        sel.row_blocks + (static_cast<std::int64_t>(b) * width + i) * sel.words;
    const int end = i < live ? first + i + 1 : 0;
    const int nv  = end / kPool;
    if (nv <= kTopPools) {
        const int visible = nv + (end % kPool != 0);
        for (int w = tid; w < sel.words; w += kSelectThreads) {
            const int count = min(32, max(0, visible - w * 32));
            row_out[w]      = count == 32 ? 0xffffffffU : (1U << count) - 1U;
        }
        return;
    }
    const float* s =
        sel.scores + (static_cast<std::int64_t>(b) * sel.score_rows + i - sel.row0) * sel.pools;
    // Up to three radix passes (12, 11, 8 bits) find T, the 512th largest key, and how many
    // of the keys equal to T the selection takes. Up to kHeld keys per thread, the row's
    // keys stay in registers, loaded once for the passes.
    // A register-only launch is bounded by the selection's full capacity.
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    const bool held = RegisterRows || nv <= kSelectThreads * kHeld;
#else
    const bool held = nv <= kSelectThreads * kHeld;
#endif
    unsigned keys[kHeld];
    if (held) {
#pragma unroll
        for (int e = 0; e < kHeld; ++e) {
            const int j = e * kSelectThreads + tid;
            keys[e]     = j < nv ? score_key(__ldcg(s + j)) : 0U;
        }
    }
    unsigned prefix = 0;
    int k           = kTopPools;
    int equal_total = 0;
    // Scores are >= 0: bit 31 is clear. 12 bits of exponent and mantissa first, so the
    // scores (a few binades) spread over many bins and the shared atomics rarely collide.
    constexpr int kShift[3] = {19, 8, 0};
    constexpr int kBits[3]  = {12, 11, 8};
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int bins = 1 << kBits[pass];
        for (int e = tid; e < bins; e += kSelectThreads) hist[e] = 0;
        __syncthreads();
        const unsigned high_mask = pass == 0 ? 0U : ~0U << (kShift[pass] + kBits[pass]);
        const auto count         = [&](int j, unsigned key) {
            if (j < nv && (pass != 0 || key != 0) && (key & high_mask) == prefix)
                atomicAdd(&hist[(key >> kShift[pass]) & (bins - 1)], 1);
        };
        if (held) {
#pragma unroll
            for (int e = 0; e < kHeld; ++e) {
                if (e * kSelectThreads >= nv) break;
                count(e * kSelectThreads + tid, keys[e]);
            }
        } else {
            // Separate loads from their dependent votes. The last stripe
            // is predicated like the register-resident version.
            for (int base = 0; base < nv; base += 4 * kSelectThreads) {
                unsigned tile[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int j = base + r * kSelectThreads + tid;
                    tile[r]     = j < nv ? score_key(__ldcg(s + j)) : 0U;
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) count(base + r * kSelectThreads + tid, tile[r]);
            }
        }
        __syncthreads();
        const int votes = find_bin<RegisterRows>(hist, bins, k, warp_totals, found);
        if (pass == 0 && votes <= kTopPools) {
            // Exactly k positives means that even subnormals win. Otherwise
            // the zero bucket fills the remaining places in pool order.
            prefix      = votes == kTopPools ? 1U : 0U;
            k           = kTopPools - votes;
            equal_total = votes == kTopPools ? 0 : nv - votes;
            break;
        }
        prefix |= static_cast<unsigned>(found[0]) << kShift[pass];
        k           = found[1];
        equal_total = found[2];
        // The next pass clears only hist. Its barriers precede reuse of found.
        // When the boundary bucket is exhausted its lower bound suffices.
        if (k == equal_total) break;
    }
    if (held && k == equal_total) {
        // Every key equal to T is taken: the selection is the keys >= T, in any order.
#pragma unroll
        for (int e = 0; e < kHeld; ++e) {
            const int j         = e * kSelectThreads + tid;
            const unsigned word = __ballot_sync(0xffffffffU, j < nv && keys[e] >= prefix);
            if ((tid & 31) == 0 && j < nv) bits[j >> 5] = word;
        }
    } else if (k == equal_total) {
        // A long row spills out of the register tile. A warp re-reads one consecutive
        // word of pools, with no first pass to count ties and no per-pool atomics.
        const int lane = tid & 31;
        for (int base = tid - lane; base < nv; base += kSelectThreads) {
            const int j         = base + lane;
            const bool take     = j < nv && score_key(__ldcg(s + j)) >= prefix;
            const unsigned word = __ballot_sync(0xffffffffU, take);
            if (lane == 0) bits[base >> 5] = word;
        }
    } else if (TieBallots && held) {
        // In the small kernels each warp contributes one word per
        // register. Resolve ties in increasing word and lane order.
        const int lane     = tid & 31;
        const int warp     = tid >> 5;
        const unsigned eq0 = __ballot_sync(0xffffffffU, tid < nv && keys[0] == prefix);
        unsigned eq1       = 0;
        if constexpr (kHeld == 2) {
            eq1 = __ballot_sync(0xffffffffU, tid + kSelectThreads < nv && keys[1] == prefix);
        }
        // Two independent counts. Neither can exceed 1024.
        if (lane == 31) warp_totals[warp] = __popc(eq0) | (__popc(eq1) << 16);
        __syncthreads();
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
        // The packed fields count at most 1024 keys each. No carry can
        // cross the halfword boundary in either reduction.
        const int counts = warp_totals[lane];
        const int prior  = __reduce_add_sync(0xffffffffU, lane < warp ? counts : 0);
        const int all    = __reduce_add_sync(0xffffffffU, counts);
#else
        int incl = warp_totals[lane];
#    pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int y = __shfl_up_sync(0xffffffffU, incl, d);
            if (lane >= d) incl += y;
        }
        int prior = __shfl_sync(0xffffffffU, incl, (warp + 31) & 31);
        if (warp == 0) prior = 0;
        const int all = __shfl_sync(0xffffffffU, incl, 31);
#endif
#pragma unroll
        for (int e = 0; e < kHeld; ++e) {
            const int j     = e * kSelectThreads + tid;
            const int base  = e == 0 ? prior & 65535 : (all & 65535) + (prior >> 16);
            const int local = __popc((e == 0 ? eq0 : eq1) & ((1U << lane) - 1));
            const bool take =
                j < nv && (keys[e] > prefix || (keys[e] == prefix && base + local < k));
            const unsigned word = __ballot_sync(0xffffffffU, take);
            if (lane == 0 && j < nv) bits[j >> 5] = word;
        }
    } else {
        auto* equal     = reinterpret_cast<unsigned*>(hist);
        const int lane  = tid & 31;
        const int warp  = tid >> 5;
        const int words = (nv + 31) >> 5;
        const auto mark = [&](int w, int j, unsigned key, unsigned* dst) {
            const unsigned gt = __ballot_sync(0xffffffffU, j < nv && key > prefix);
            const unsigned eq = __ballot_sync(0xffffffffU, j < nv && key == prefix);
            if (lane == 0) {
                dst[w]   = gt;
                equal[w] = eq;
            }
        };
        if (held) {
            static_assert(kHeld <= 32);
#pragma unroll
            for (int e = 0; e < kHeld; ++e) {
                const int w = e * kSelectWarps + warp;
                if (w < words) mark(w, e * kSelectThreads + tid, keys[e], bits);
            }
            fill_equal<RegisterRows>(bits, equal, words, k, warp_totals);
        } else {
            for (int base = 0; base < words; base += kSelectThreads) {
                const int len = min(kSelectThreads, words - base);
                for (int w = warp; w < len; w += kSelectWarps) {
                    const int j = (base + w) * 32 + lane;
                    mark(w, j, j < nv ? score_key(__ldcg(s + j)) : 0U, bits + base);
                }
                k = fill_equal<RegisterRows>(bits + base, equal, len, k, warp_totals);
                __syncthreads();
            }
        }
    }
    // Every visible word has one writer. Publish the unfinished pool and the
    // invisible tail here rather than initializing and correcting shared bits.
    __syncthreads();
    for (int w = tid; w < sel.words; w += kSelectThreads) {
        unsigned word = w * 32 < nv ? bits[w] : 0U;
        if (end % kPool != 0 && w == (nv >> 5)) word |= 1U << (nv & 31);
        row_out[w] = word;
    }
}


void run() {
    for(int pools:{513,531,641,777,960,1023,1024,1025,1250,1513,2016,2048})
    for(int W:{2,3,7,16})for(int batch:{1,2})for(int kind:{0,1,2,3}){
        int n=W*batch,words=(pools+32)/32;
        Buf<int> pos(n),valid(batch);Buf<float> scores(size_t(n)*pools);Buf<unsigned> out(n*words);
        std::vector<int> p(n),v(batch,W);
        auto x=vals<float>(scores.n);
        std::vector<unsigned> gold(out.n);
        for(int b=0;b<batch;b++){
            if(batch>1&&kind==2&&b==0)v[b]=W/2;
            for(int j=0;j<W;j++){
                int t=W*b+j;
                p[t]=pools*4+1-W+j-b*2;
                if(j>=v[b])continue;
                int nv=(p[t]+1)/4;
                auto row=x.data()+size_t(t)*pools;
                std::vector<int> idx(nv);
                for(int i=0;i<nv;i++){
                    idx[i]=i;
                    if(kind==0)row[i]=std::abs(row[i]);
                    if(kind==1)row[i]=float(int(std::abs(row[i])*69));
                    if(kind==2)row[i]=0.f;
                    if(kind==3)row[i]=1.f;
                }
                std::stable_sort(idx.begin(),idx.end(),[&](int a,int b){return row[a]>row[b];});
                if(nv>512) idx.resize(512);
                if((p[t]+1)%4!=0)idx.push_back(nv);
                for(int i:idx)gold[t*words+i/32]|=1U<<(i&31);
            }
        }
        pos.up(p);valid.up(v);scores.up(x);
        RowsView rows{pos.p,nullptr,batch==1?nullptr:valid.p,nullptr,W,batch,1};
        SelectionView sel{scores.p,out.p,pools,pools+1,words,W};
        auto launch=[&](bool cand){
            dim3 grid(W,batch);size_t shared=(4096+words)*4;
            if(pools<=1024){
                if(cand)qsa_select_kernel<1,true><<<grid,1024,shared,s>>>(rows,sel);
                else before::qsa_select_kernel<1,true><<<grid,1024,shared,s>>>(rows,sel);
            }else{
                if(cand)qsa_select_kernel<2,true><<<grid,1024,shared,s>>>(rows,sel);
                else before::qsa_select_kernel<2,true><<<grid,1024,shared,s>>>(rows,sel);
            }
        };
        check(launch,[&](bool){compare(gold,out.get());out.reset();});
        bench("ac18",W,batch,0,pools,kind,24,launch);
    }
}

}


int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");if(!only||!strcmp(only,"ac2i"))ac2i::run();if(!only||!strcmp(only,"kv"))kv::run();if(!only||!strcmp(only,"qsa"))qsa::run();CK(cudaStreamDestroy(s));return 0;}
