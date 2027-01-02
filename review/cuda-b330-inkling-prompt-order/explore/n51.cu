#include "bench.h"
#include <math_constants.h>
namespace inkl {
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

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
namespace detail{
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

}
namespace pdl {
__device__ __forceinline__ void trigger_dependents() {
#if __CUDA_ARCH__>=900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
}
constexpr int kAttnWarps    = 4;
constexpr int kAttnMaxGroup = 4;  // query heads a KV head
constexpr int kAttnMaxSplit = 16; // key splits a (group, column)
// Columns a launch of the invariant profile, whose every column takes all the splits.
constexpr int kAttnInvariantColumns = 64;

struct AttnParams {
    const __nv_bfloat16 *q, *r, *sink, *k, *v;
    const float* bias;
    const std::int32_t* positions;
    __nv_bfloat16* out;
    float* part; // splits > 1: [column, Hq, split] partials of (m, z, acc[D])
    detail::Gemma4KvAddress kv;
    int q_heads, kv_heads, d, dr, extent, window, tokens, splits;
    int first; // the launch's first column
};

constexpr int kAttnPart = 2 + 128; // m, z, acc[128]

template <int Pairs>
struct alignas(Pairs* static_cast<int>(sizeof(__nv_bfloat162))) Bf16PairPack {
    static_assert(Pairs == 1 || Pairs == 2 || Pairs == 4);
    __nv_bfloat162 pair[Pairs];
};

using Bf16x4Pack = Bf16PairPack<2>;
using Bf16x8Pack = Bf16PairPack<4>;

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
__device__ __forceinline__ __nv_bfloat162 sigmoid_gate_mul_pair(__nv_bfloat162 gate,
                                                                __nv_bfloat162 x) {
    const float r0 = __low2float(x) * sigmoid(__low2float(gate));
    const float r1 = __high2float(x) * sigmoid(__high2float(gate));
    return __floats2bfloat162_rn(r0, r1);
}
__launch_bounds__(256) __global__
    void sigmoid_gate_mul_bf16x8_kernel(const Bf16x8Pack* gate, Bf16x8Pack* x, std::int64_t packs) {
    // A programmatic dependent (the attention output projection at decode) may launch now: it
    // waits for this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < packs; i += stride) {
        const Bf16x8Pack gv = load_vec<Bf16x8Pack>(gate + i);
        Bf16x8Pack xv       = load_vec<Bf16x8Pack>(x + i);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            xv.pair[pair] = sigmoid_gate_mul_pair(gv.pair[pair], xv.pair[pair]);
        }
        store_vec(x + i, xv);
    }
}
#define NINFERNO_FMA_MMA 0
#define NINFERNO_SM75_MMA 0
#define NINFERNO_HAS_CP_ASYNC 1
__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
#if NINFERNO_FMA_MMA
    r0 = ldmatrix_fma(addr, 0);
    r1 = ldmatrix_fma(addr, 1);
    r2 = ldmatrix_fma(addr, 2);
    r3 = ldmatrix_fma(addr, 3);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#endif
}
__device__ __forceinline__ void ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2,
                                              unsigned& r3, unsigned addr) {
#if NINFERNO_FMA_MMA
    r0 = ldmatrix_t_fma(addr, 0);
    r1 = ldmatrix_t_fma(addr, 1);
    r2 = ldmatrix_t_fma(addr, 2);
    r3 = ldmatrix_t_fma(addr, 3);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#endif
}
__device__ __forceinline__ void mma_f16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                        unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1) {
#if NINFERNO_FMA_MMA
    mma_fma_store(c0, c1, c2, c3,
                  mma_f16_fma_call(make_float4(c0, c1, c2, c3), make_uint4(a0, a1, a2, a3),
                                   make_uint2(b0, b1)));
#elif NINFERNO_SM75_MMA
    mma_f16_k8(c0, c1, c2, c3, a0, a1, b0);
    mma_f16_k8(c0, c1, c2, c3, a2, a3, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma_f16_acc16(unsigned& c0, unsigned& c1, unsigned a0, unsigned a1,
                                              unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if NINFERNO_FMA_MMA
    // c0 = C[g][2t..2t+1] and c1 = C[g + 8][2t..2t+1] as f16x2, summed in FP32 and rounded once.
    const float2 top0 = f16x2_pair(c0), bottom0 = f16x2_pair(c1);
    const float4 r   = mma_f16_fma_call(make_float4(top0.x, top0.y, bottom0.x, bottom0.y),
                                        make_uint4(a0, a1, a2, a3), make_uint2(b0, b1));
    const float2 top = make_float2(r.x, r.y), bottom = make_float2(r.z, r.w);
    const __half2 t2 = __floats2half2_rn(top.x, top.y);
    const __half2 b2 = __floats2half2_rn(bottom.x, bottom.y);
    c0               = *reinterpret_cast<const unsigned*>(&t2);
    c1               = *reinterpret_cast<const unsigned*>(&b2);
#elif NINFERNO_SM75_MMA
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
                 : "+r"(c0), "+r"(c1)
                 : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
                 : "+r"(c0), "+r"(c1)
                 : "r"(a2), "r"(a3), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ int swizzle_128(int row, int column) {
    return (((column >> 3) ^ (row & 7)) << 3) | (column & 7);
}
enum class Cache{ca,cg};
__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

// A copy past the L1 asks the L2 for the whole 128-byte line (.L2::128B, here and wherever else a
// kernel writes cp.async.cg itself): its neighbours want the rest of it, and the L2 otherwise
// fetches 64 bytes at a time (DECISIONS 278).
template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async(void* smem_dst, const void* gmem_src) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16, "cp_async supports 4, 8, or 16 bytes");
    if constexpr (Policy == Cache::cg)
        static_assert(Bytes == 16, "cp.async.cg requires a 16-byte copy");
#if !NINFERNO_HAS_CP_ASYNC
    copy_sync<Bytes>(smem_dst, gmem_src);
#else
    if constexpr (Policy == Cache::cg) {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "n"(Bytes));
    }
#endif
}

template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async_zfill(void* smem_dst, const void* gmem_src,
                                               int src_bytes) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16,
                  "cp_async_zfill supports 4, 8, or 16 bytes");
    if constexpr (Policy == Cache::cg)
        static_assert(Bytes == 16, "cp.async.cg requires a 16-byte copy");
#if !NINFERNO_HAS_CP_ASYNC
    copy_sync_zfill<Bytes>(smem_dst, gmem_src, src_bytes);
#else
    if constexpr (Policy == Cache::cg) {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "n"(Bytes), "r"(src_bytes));
    }
#endif
}

__device__ __forceinline__ void cp_commit() {
#if NINFERNO_HAS_CP_ASYNC
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    static_assert(Groups >= 0 && Groups <= 7, "cp_wait group count must fit the PTX immediate");
#if NINFERNO_HAS_CP_ASYNC
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups));
#endif
}

inline constexpr float kLog2E = 1.4426950408889634F;

template <class T>
__host__ __device__ constexpr T div_up(T x, T d) {
    static_assert(std::is_integral_v<T>, "div_up requires an integral type");
    return x / d + static_cast<T>(x % d != 0);
}

template <class T>
__host__ __device__ constexpr T round_up(T x, T multiple) {
    static_assert(std::is_integral_v<T>, "round_up requires an integral type");
    return div_up(x, multiple) * multiple;
}

__device__ __forceinline__ float exp2_approx_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // NINFERNO-SPECIAL(arch:sm75): cvt.rn.bf16x2.f32 is sm_80; the library's round-to-nearest-even
    // conversion gives the same bits.
    const __nv_bfloat162 packed = __floats2bfloat162_rn(lo, hi);
    return load_vec<std::uint32_t>(&packed);
#else
    std::uint32_t out;
    const std::uint32_t lo_bits = __float_as_uint(lo);
    const std::uint32_t hi_bits = __float_as_uint(hi);
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(hi_bits), "r"(lo_bits));
    return out;
#endif
}
using namespace detail;
namespace master {
struct Inkling2PromptArgs {
    const __nv_bfloat16 *q, *r, *sink, *k, *v;
    const float* bias;
    const std::int32_t* positions;
    __nv_bfloat16* out;
    Gemma4KvAddress kv;
    std::int32_t q_heads, kv_heads, extent, window, tokens;
};

constexpr int kDim = 128, kRel = 16;
constexpr int kKeys = 64;

// Half a tile per strip. This leaves room for two CTAs of four warps or two
// pairs of K/V tiles on eight warps (a strip over 64 keys would need 100 KiB).
constexpr int kStripKeys = kKeys / 2;
// The strip's columns: the keys', and as many more as a warp's first and last token are apart.
template <int G>
constexpr int kStrip = (kStripKeys + (15 + G - 1) / G + 7) / 8 * 8;

template <int G, int Warps, bool Ring = Warps == 8>
struct PromptTile {
    using Plane = __nv_bfloat16[kKeys][kDim];
    Plane k[Ring ? 2 : 1], v[Ring ? 2 : 1]; // k holds the queries at first
    float strip[Warps][16][kStrip<G>];
};

// The pieces of 16 bytes that a thread has of 64 rows of 128 values: a row is shared by two threads
// of four warps, by four of eight.
template <int Warps, typename Piece>
__device__ __forceinline__ void each_piece(Piece&& piece) {
    constexpr int kShare = Warps * 32 / kKeys;
    const int j = threadIdx.x / kShare, part = threadIdx.x % kShare;
#pragma unroll
    for (int i = 0; i < kDim / 8 / kShare; ++i) { piece(j, (i * kShare + part) * 8); }
}

// 64 rows of 128 values, zeros where `row` has none (null; `any` is an address to name then).
template <int Warps, typename Row>
__device__ __forceinline__ void load_rows(__nv_bfloat16 (&to)[kKeys][kDim],
                                          const __nv_bfloat16* any, Row&& row) {
    const __nv_bfloat16* source = row(static_cast<int>(threadIdx.x / (Warps * 32 / kKeys)));
    const int bytes             = source != nullptr ? 16 : 0;
    const __nv_bfloat16* from   = source != nullptr ? source : any;
    each_piece<Warps>(
        [&](int j, int i) { cp_async_zfill<16>(&to[j][swizzle_128(j, i)], from + i, bytes); });
}

__device__ __forceinline__ unsigned pack_f16(float low, float high) {
    const __half2 h = __floats2half2_rn(low, high);
    return *reinterpret_cast<const unsigned*>(&h);
}

// A pair of BF16 values as FP16.
__device__ __forceinline__ unsigned as_f16(unsigned v) {
    return pack_f16(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000U));
}

// The pieces this thread loaded (load_rows), as FP16 where they stand.
template <int Warps>
__device__ __forceinline__ void to_f16(__nv_bfloat16 (&tile)[kKeys][kDim]) {
    each_piece<Warps>([&](int j, int i) {
        auto* const at = reinterpret_cast<uint4*>(&tile[j][swizzle_128(j, i)]);
        const uint4 v  = *at;
        *at            = make_uint4(as_f16(v.x), as_f16(v.y), as_f16(v.z), as_f16(v.w));
    });
}

__device__ __forceinline__ float2 halves(unsigned v) {
    return __half22float2(*reinterpret_cast<const __half2*>(&v));
}

// The address an ldmatrix lane names: `row`'s eight values from `column`.
__device__ __forceinline__ unsigned fragment(const __nv_bfloat16 (&tile)[kKeys][kDim], int row,
                                             int column) {
    return smem_addr(&tile[row][swizzle_128(row, column)]);
}

template <int G, int Warps, bool Ring = Warps == 8>
__global__ __launch_bounds__(Warps * 32) void inkling2_prompt_kernel(Inkling2PromptArgs p) {
    constexpr int kRows = Warps * 16;
    extern __shared__ __align__(16) char storage[];
    auto& tile  = *reinterpret_cast<PromptTile<G, Warps, Ring>*>(storage);
    const int g = blockIdx.x, b = blockIdx.z, first = blockIdx.y * kRows;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, quad = lane >> 2, t = lane & 3;
    const int rows                = min(kRows, p.tokens * G - first);
    const std::int32_t* positions = p.positions + static_cast<std::int64_t>(b) * p.tokens;
    const std::int64_t token0     = static_cast<std::int64_t>(b) * p.tokens;
    const auto head_row           = [&](int row) {
        return (token0 + (first + row) / G) * p.q_heads + g * G + (first + row) % G;
    };

    // The queries, 16 rows a warp.
    const auto query = [&](int j) { return j < rows ? p.q + head_row(j) * kDim : nullptr; };
    load_rows<Warps>(tile.k[0], p.q, query);
    if constexpr (kRows > kKeys) {
        load_rows<Warps>(tile.k[1], p.q, [&](int j) { return query(kKeys + j); });
    }
    cp_commit();
    cp_wait<0>();
    to_f16<Warps>(tile.k[0]);
    if constexpr (kRows > kKeys) { to_f16<Warps>(tile.k[1]); }
    __syncthreads();
    // Keep the four-warp tile's addresses and key tests as in its single-buffer loop.
    const auto& query_rows =
        Ring ? tile.k[warp / (kKeys / 16)] : (warp < kKeys / 16 ? tile.k[0] : tile.v[0]);
    unsigned q[kDim / 16][4];
#pragma unroll
    for (int s = 0; s < kDim / 16; ++s) {
        ldmatrix_x4(
            q[s][0], q[s][1], q[s][2], q[s][3],
            fragment(query_rows, warp % (kKeys / 16) * 16 + (lane & 15), s * 16 + (lane >> 4) * 8));
    }

    // This lane's rows, `quad` and `quad` + 8 of the warp's.
    const int top     = warp * 16;
    const int row[2]  = {top + quad, top + quad + 8};
    const bool has[2] = {row[0] < rows, row[1] < rows};
    const int nearest = positions[first / G];
    const int last    = positions[(first + rows - 1) / G];
    const int origin  = positions[min((first + top) / G, p.tokens - 1)];
    int position[2];
    float m[2], z[2];
    unsigned r[4] = {0, 0, 0, 0};
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        position[e]           = has[e] ? positions[(first + row[e]) / G] : origin;
        const std::int64_t at = has[e] ? head_row(row[e]) : 0;
        m[e] = has[e] ? __bfloat162float(p.sink[at]) * kLog2E : 0.0F, z[e] = 1.0F;
        if (has[e]) {
            const auto* source = reinterpret_cast<const unsigned*>(p.r + at * kRel);
            r[e] = as_f16(source[t]), r[2 + e] = as_f16(source[4 + t]);
        }
    }
    float o[kDim / 8][4];
#pragma unroll
    for (int n = 0; n < kDim / 8; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { o[n][i] = 0.0F; }
    }

    const int binding = gemma4_kv_binding(p.kv, b);
    const std::int64_t base =
        gemma4_kv_plane_offset(p.kv, binding) + static_cast<std::int64_t>(g) * p.kv.capacity * kDim;
    const int oldest = p.window ? max(0, nearest - p.window + 1) : 0;
    const auto load  = [&](__nv_bfloat16(&to)[kKeys][kDim], const __nv_bfloat16* plane, int key0) {
        load_rows<Warps>(to, plane, [&](int j) {
            const int key = key0 + j;
            return key >= oldest && key <= last
                        ? plane + base +
                             static_cast<std::int64_t>(gemma4_kv_slot(p.kv, binding, key)) * kDim
                        : nullptr;
        });
        cp_commit();
    };

    // With two buffers a thread prefetches four 16-byte segments
    // on eight warps and eight on four warps.
    constexpr int Share    = Warps / 2;
    constexpr int Segments = 16 / Share;
    const int chunk        = threadIdx.x % Share;
    uint4 held[2][Segments];
    const int row0 = static_cast<int>(threadIdx.x) / Share;
    const auto ask = [&](int start) {
        const int key = start + row0;
        const bool ok = key >= oldest && key <= last;
        const auto offset =
            base + (ok ? static_cast<std::int64_t>(gemma4_kv_slot(p.kv, binding, key)) * kDim : 0);
#pragma unroll
        for (int i = 0; i < Segments; ++i) {
            const auto col = offset + (i * Share + chunk) * 8;
            held[0][i]     = ok ? load_vec<uint4>(p.k + col) : uint4{};
            held[1][i]     = ok ? load_vec<uint4>(p.v + col) : uint4{};
        }
    };
    const auto put = [&](int at) {
#pragma unroll
        for (int i = 0; i < Segments; ++i) {
            const int col = swizzle_128(row0, (i * Share + chunk) * 8);
#pragma unroll
            for (int plane = 0; plane < 2; ++plane) {
                const auto x = held[plane][i];
                store_vec(&(plane ? tile.v[at] : tile.k[at])[row0][col],
                          make_uint4(as_f16(x.x), as_f16(x.y), as_f16(x.z), as_f16(x.w)));
            }
        }
    };

    int key0      = oldest / kKeys * kKeys;
    const int end = last + 1;
    if constexpr (Ring) { ask(key0); }
    __syncthreads();
    if constexpr (Ring) {
        put(0);
        if (end - key0 > kKeys) { ask(key0 + kKeys); }
    } else {
        load(tile.k[0], p.k, key0);
        load(tile.v[0], p.v, key0);
    }
    const float scale = rsqrtf(static_cast<float>(kDim)) * kLog2E; // logits of base two
    for (int step = 0; key0 < end; key0 += kKeys, ++step) {
        const int at    = Ring ? step & 1 : 0;
        const bool more = Ring ? end - key0 > kKeys : key0 + kKeys < end;
        if constexpr (!Ring) {
            cp_wait<1>();
            to_f16<Warps>(tile.k[0]);
        }
        // Every warp can now read this pair, and none still needs the other.
        __syncthreads();
        if constexpr (Ring) {
            if (more) { put(at ^ 1); }
            if (end - key0 > 2 * kKeys) { ask(key0 + 2 * kKeys); }
        }
        float s[kKeys / 8][4];
#pragma unroll
        for (int j = 0; j < kKeys / 8; j += 2) {
            unsigned sum[2][2][2] = {}; // [half of the head][tile of keys][row]
#pragma unroll
            for (int d = 0; d < kDim / 16; ++d) {
                unsigned (&c)[2][2] = sum[d / (kDim / 32)];
                unsigned k0, k1, k2, k3;
                ldmatrix_x4(k0, k1, k2, k3,
                            fragment(tile.k[at], j * 8 + (lane & 7) + (lane >> 4) * 8,
                                     d * 16 + ((lane >> 3) & 1) * 8));
                mma_f16_acc16(c[0][0], c[0][1], q[d][0], q[d][1], q[d][2], q[d][3], k0, k1);
                mma_f16_acc16(c[1][0], c[1][1], q[d][0], q[d][1], q[d][2], q[d][3], k2, k3);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { // tile j + i / 2, row i % 2
                const float2 low                 = halves(sum[0][i >> 1][i & 1]),
                             high                = halves(sum[1][i >> 1][i & 1]);
                s[j + (i >> 1)][2 * (i & 1)]     = low.x + high.x;
                s[j + (i >> 1)][2 * (i & 1) + 1] = low.y + high.y;
            }
        }
        if constexpr (!Ring) {
            __syncthreads();
            if (more) {
                load(tile.k[0], p.k, key0 + kKeys);
            } else {
                cp_commit();
            }
        }

        // The scale, the bias by distance and the mask, which a tile that every row sees whole
        // needs not.
        const bool seen = key0 + kKeys - 1 <= nearest && (p.window == 0 || key0 > last - p.window);
#pragma unroll
        for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { s[j][i] *= scale; }
        }
        constexpr int kSpan = kStripKeys, kColumns = kStrip<G>;
#pragma unroll
        for (int part = 0; part < kKeys / kSpan; ++part) {
            const int key     = key0 + part * kSpan;
            const int nearer  = origin - (key + kSpan - 1); // the strip's first distance
            const bool biased = nearer < p.extent && nearer + kColumns > 0;
            if (seen && !biased) { continue; }
            float (&strip)[16][kColumns] = tile.strip[warp];
            if (biased) {
#pragma unroll
                for (int n = 0; n < kColumns / 8; ++n) {
                    const int distance = nearer + n * 8 + quad;
                    unsigned b[2]      = {0U, 0U};
                    float c[4]         = {0.0F, 0.0F, 0.0F, 0.0F};
                    if (distance >= 0 && distance < p.extent) {
                        const auto* source = reinterpret_cast<const float2*>(
                            p.bias + static_cast<std::int64_t>(distance) * kRel);
                        const float2 low = source[t], high = source[4 + t];
                        b[0] = pack_f16(low.x, low.y), b[1] = pack_f16(high.x, high.y);
                    }
                    mma_f16(c[0], c[1], c[2], c[3], r[0], r[1], r[2], r[3], b[0], b[1]);
                    *reinterpret_cast<float2*>(&strip[quad][n * 8 + 2 * t])     = {c[0], c[1]};
                    *reinterpret_cast<float2*>(&strip[quad + 8][n * 8 + 2 * t]) = {c[2], c[3]};
                }
                __syncwarp();
            }
#pragma unroll
            for (int j = 0; j < kSpan / 8; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e        = i >> 1;
                    const int distance = position[e] - (key + j * 8 + 2 * t + (i & 1));
                    float& x           = s[part * (kSpan / 8) + j][i];
                    if (biased) { x += strip[quad + 8 * e][distance - nearer] * kLog2E; }
                    if (distance < 0 || (p.window != 0 && distance >= p.window) || !has[e]) {
                        x = -INFINITY;
                    }
                }
            }
            __syncwarp();
        }

        unsigned share[kKeys / 8][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float most = m[e];
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
                most = fmaxf(most, fmaxf(s[j][2 * e], s[j][2 * e + 1]));
            }
            most             = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 1));
            most             = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 2));
            const float fade = exp2_approx_ftz(m[e] - most);
            float sum        = 0.0F;
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
                share[j][e] = pack_f16(exp2_approx_ftz(s[j][2 * e] - most),
                                       exp2_approx_ftz(s[j][2 * e + 1] - most));
                // The sum of what multiplies the values, so that a lone key's share stays one.
                const float2 rounded = halves(share[j][e]);
                sum += rounded.x + rounded.y;
            }
            sum += __shfl_xor_sync(0xffffffffU, sum, 1);
            sum += __shfl_xor_sync(0xffffffffU, sum, 2);
            m[e] = most;
            z[e] = z[e] * fade + sum;
#pragma unroll
            for (int n = 0; n < kDim / 8; ++n) { o[n][2 * e] *= fade, o[n][2 * e + 1] *= fade; }
        }
        if constexpr (!Ring) {
            cp_wait<1>();
            to_f16<Warps>(tile.v[0]);
            __syncthreads();
        }
#pragma unroll
        for (int n = 0; n < kDim / 8; n += 2) {
            unsigned sum[2][2] = {};
#pragma unroll
            for (int d = 0; d < kKeys / 16; ++d) {
                unsigned v0, v1, v2, v3;
                ldmatrix_x4_t(v0, v1, v2, v3,
                              fragment(tile.v[at], d * 16 + (lane & 15), n * 8 + (lane >> 4) * 8));
                mma_f16_acc16(sum[0][0], sum[0][1], share[2 * d][0], share[2 * d][1],
                              share[2 * d + 1][0], share[2 * d + 1][1], v0, v1);
                mma_f16_acc16(sum[1][0], sum[1][1], share[2 * d][0], share[2 * d][1],
                              share[2 * d + 1][0], share[2 * d + 1][1], v2, v3);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { // tile n + i / 2, row i % 2
                const float2 part = halves(sum[i >> 1][i & 1]);
                o[n + (i >> 1)][2 * (i & 1)] += part.x;
                o[n + (i >> 1)][2 * (i & 1) + 1] += part.y;
            }
        }
        if constexpr (!Ring) {
            __syncthreads();
            if (more) {
                load(tile.v[0], p.v, key0 + kKeys);
            } else {
                cp_commit();
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        if (!has[e]) { continue; }
        auto* to         = reinterpret_cast<unsigned*>(p.out + head_row(row[e]) * kDim);
        const float part = 1.0F / z[e];
#pragma unroll
        for (int n = 0; n < kDim / 8; ++n) {
            to[n * 4 + t] = pack_bf16x2(o[n][2 * e] * part, o[n][2 * e + 1] * part);
        }
    }
}

}
namespace v75 {
struct Inkling2PromptArgs {
    const __nv_bfloat16 *q, *r, *sink, *k, *v;
    const float* bias;
    const std::int32_t* positions;
    __nv_bfloat16* out;
    Gemma4KvAddress kv;
    std::int32_t q_heads, kv_heads, extent, window, tokens;
};

constexpr int kDim = 128, kRel = 16;
constexpr int kKeys = 64;

// Half a tile per strip. This leaves room for two CTAs of four warps or two
// pairs of K/V tiles on eight warps (a strip over 64 keys would need 100 KiB).
constexpr int kStripKeys = kKeys / 2;
// The strip's columns: the keys', and as many more as a warp's first and last token are apart.
template <int G>
constexpr int kStrip = (kStripKeys + (15 + G - 1) / G + 7) / 8 * 8;

template <int G, int Warps, bool Ring = Warps == 8>
struct PromptTile {
    using Plane = __nv_bfloat16[kKeys][kDim];
    Plane k[Ring ? 2 : 1], v[Ring ? 2 : 1]; // k holds the queries at first
    float strip[Warps][16][kStrip<G>];
};

// The pieces of 16 bytes that a thread has of 64 rows of 128 values: a row is shared by two threads
// of four warps, by four of eight.
template <int Warps, typename Piece>
__device__ __forceinline__ void each_piece(Piece&& piece) {
    constexpr int kShare = Warps * 32 / kKeys;
    const int j = threadIdx.x / kShare, part = threadIdx.x % kShare;
#pragma unroll
    for (int i = 0; i < kDim / 8 / kShare; ++i) { piece(j, (i * kShare + part) * 8); }
}

// 64 rows of 128 values, zeros where `row` has none (null; `any` is an address to name then).
template <int Warps, typename Row>
__device__ __forceinline__ void load_rows(__nv_bfloat16 (&to)[kKeys][kDim],
                                          const __nv_bfloat16* any, Row&& row) {
    const __nv_bfloat16* source = row(static_cast<int>(threadIdx.x / (Warps * 32 / kKeys)));
    const int bytes             = source != nullptr ? 16 : 0;
    const __nv_bfloat16* from   = source != nullptr ? source : any;
    each_piece<Warps>(
        [&](int j, int i) { cp_async_zfill<16>(&to[j][swizzle_128(j, i)], from + i, bytes); });
}

__device__ __forceinline__ unsigned pack_f16(float low, float high) {
    const __half2 h = __floats2half2_rn(low, high);
    return *reinterpret_cast<const unsigned*>(&h);
}

// A pair of BF16 values as FP16.
__device__ __forceinline__ unsigned as_f16(unsigned v) {
    return pack_f16(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000U));
}

// The pieces this thread loaded (load_rows), as FP16 where they stand.
template <int Warps>
__device__ __forceinline__ void to_f16(__nv_bfloat16 (&tile)[kKeys][kDim]) {
    each_piece<Warps>([&](int j, int i) {
        auto* const at = reinterpret_cast<uint4*>(&tile[j][swizzle_128(j, i)]);
        const uint4 v  = *at;
        *at            = make_uint4(as_f16(v.x), as_f16(v.y), as_f16(v.z), as_f16(v.w));
    });
}

__device__ __forceinline__ float2 halves(unsigned v) {
    return __half22float2(*reinterpret_cast<const __half2*>(&v));
}

// The address an ldmatrix lane names: `row`'s eight values from `column`.
__device__ __forceinline__ unsigned fragment(const __nv_bfloat16 (&tile)[kKeys][kDim], int row,
                                             int column) {
    return smem_addr(&tile[row][swizzle_128(row, column)]);
}

template <int G, int Warps, bool Ring = Warps == 8>
__global__ __launch_bounds__(Warps * 32) void inkling2_prompt_kernel(Inkling2PromptArgs p) {
    constexpr int kRows = Warps * 16;
    extern __shared__ __align__(16) char storage[];
    auto& tile  = *reinterpret_cast<PromptTile<G, Warps, Ring>*>(storage);
    const int g = blockIdx.x, b = blockIdx.z, first = (gridDim.y-1-blockIdx.y)*kRows;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, quad = lane >> 2, t = lane & 3;
    const int rows                = min(kRows, p.tokens * G - first);
    const std::int32_t* positions = p.positions + static_cast<std::int64_t>(b) * p.tokens;
    const std::int64_t token0     = static_cast<std::int64_t>(b) * p.tokens;
    const auto head_row           = [&](int row) {
        return (token0 + (first + row) / G) * p.q_heads + g * G + (first + row) % G;
    };

    // The queries, 16 rows a warp.
    const auto query = [&](int j) { return j < rows ? p.q + head_row(j) * kDim : nullptr; };
    load_rows<Warps>(tile.k[0], p.q, query);
    if constexpr (kRows > kKeys) {
        load_rows<Warps>(tile.k[1], p.q, [&](int j) { return query(kKeys + j); });
    }
    cp_commit();
    cp_wait<0>();
    to_f16<Warps>(tile.k[0]);
    if constexpr (kRows > kKeys) { to_f16<Warps>(tile.k[1]); }
    __syncthreads();
    // Keep the four-warp tile's addresses and key tests as in its single-buffer loop.
    const auto& query_rows =
        Ring ? tile.k[warp / (kKeys / 16)] : (warp < kKeys / 16 ? tile.k[0] : tile.v[0]);
    unsigned q[kDim / 16][4];
#pragma unroll
    for (int s = 0; s < kDim / 16; ++s) {
        ldmatrix_x4(
            q[s][0], q[s][1], q[s][2], q[s][3],
            fragment(query_rows, warp % (kKeys / 16) * 16 + (lane & 15), s * 16 + (lane >> 4) * 8));
    }

    // This lane's rows, `quad` and `quad` + 8 of the warp's.
    const int top     = warp * 16;
    const int row[2]  = {top + quad, top + quad + 8};
    const bool has[2] = {row[0] < rows, row[1] < rows};
    const int nearest = positions[first / G];
    const int last    = positions[(first + rows - 1) / G];
    const int origin  = positions[min((first + top) / G, p.tokens - 1)];
    int position[2];
    float m[2], z[2];
    unsigned r[4] = {0, 0, 0, 0};
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        position[e]           = has[e] ? positions[(first + row[e]) / G] : origin;
        const std::int64_t at = has[e] ? head_row(row[e]) : 0;
        m[e] = has[e] ? __bfloat162float(p.sink[at]) * kLog2E : 0.0F, z[e] = 1.0F;
        if (has[e]) {
            const auto* source = reinterpret_cast<const unsigned*>(p.r + at * kRel);
            r[e] = as_f16(source[t]), r[2 + e] = as_f16(source[4 + t]);
        }
    }
    float o[kDim / 8][4];
#pragma unroll
    for (int n = 0; n < kDim / 8; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { o[n][i] = 0.0F; }
    }

    const int binding = gemma4_kv_binding(p.kv, b);
    const std::int64_t base =
        gemma4_kv_plane_offset(p.kv, binding) + static_cast<std::int64_t>(g) * p.kv.capacity * kDim;
    const int oldest = p.window ? max(0, nearest - p.window + 1) : 0;
    const auto load  = [&](__nv_bfloat16(&to)[kKeys][kDim], const __nv_bfloat16* plane, int key0) {
        load_rows<Warps>(to, plane, [&](int j) {
            const int key = key0 + j;
            return key >= oldest && key <= last
                        ? plane + base +
                             static_cast<std::int64_t>(gemma4_kv_slot(p.kv, binding, key)) * kDim
                        : nullptr;
        });
        cp_commit();
    };

    // With two buffers a thread prefetches four 16-byte segments
    // on eight warps and eight on four warps.
    constexpr int Share    = Warps / 2;
    constexpr int Segments = 16 / Share;
    const int chunk        = threadIdx.x % Share;
    uint4 held[2][Segments];
    const int row0 = static_cast<int>(threadIdx.x) / Share;
    const auto ask = [&](int start) {
        const int key = start + row0;
        const bool ok = key >= oldest && key <= last;
        const auto offset =
            base + (ok ? static_cast<std::int64_t>(gemma4_kv_slot(p.kv, binding, key)) * kDim : 0);
#pragma unroll
        for (int i = 0; i < Segments; ++i) {
            const auto col = offset + (i * Share + chunk) * 8;
            held[0][i]     = ok ? load_vec<uint4>(p.k + col) : uint4{};
            held[1][i]     = ok ? load_vec<uint4>(p.v + col) : uint4{};
        }
    };
    const auto put = [&](int at) {
#pragma unroll
        for (int i = 0; i < Segments; ++i) {
            const int col = swizzle_128(row0, (i * Share + chunk) * 8);
#pragma unroll
            for (int plane = 0; plane < 2; ++plane) {
                const auto x = held[plane][i];
                store_vec(&(plane ? tile.v[at] : tile.k[at])[row0][col],
                          make_uint4(as_f16(x.x), as_f16(x.y), as_f16(x.z), as_f16(x.w)));
            }
        }
    };

    int key0      = oldest / kKeys * kKeys;
    const int end = last + 1;
    if constexpr (Ring) { ask(key0); }
    __syncthreads();
    if constexpr (Ring) {
        put(0);
        if (end - key0 > kKeys) { ask(key0 + kKeys); }
    } else {
        load(tile.k[0], p.k, key0);
        load(tile.v[0], p.v, key0);
    }
    const float scale = rsqrtf(static_cast<float>(kDim)) * kLog2E; // logits of base two
    for (int step = 0; key0 < end; key0 += kKeys, ++step) {
        const int at    = Ring ? step & 1 : 0;
        const bool more = Ring ? end - key0 > kKeys : key0 + kKeys < end;
        if constexpr (!Ring) {
            cp_wait<1>();
            to_f16<Warps>(tile.k[0]);
        }
        // Every warp can now read this pair, and none still needs the other.
        __syncthreads();
        if constexpr (Ring) {
            if (more) { put(at ^ 1); }
            if (end - key0 > 2 * kKeys) { ask(key0 + 2 * kKeys); }
        }
        float s[kKeys / 8][4];
#pragma unroll
        for (int j = 0; j < kKeys / 8; j += 2) {
            unsigned sum[2][2][2] = {}; // [half of the head][tile of keys][row]
#pragma unroll
            for (int d = 0; d < kDim / 16; ++d) {
                unsigned (&c)[2][2] = sum[d / (kDim / 32)];
                unsigned k0, k1, k2, k3;
                ldmatrix_x4(k0, k1, k2, k3,
                            fragment(tile.k[at], j * 8 + (lane & 7) + (lane >> 4) * 8,
                                     d * 16 + ((lane >> 3) & 1) * 8));
                mma_f16_acc16(c[0][0], c[0][1], q[d][0], q[d][1], q[d][2], q[d][3], k0, k1);
                mma_f16_acc16(c[1][0], c[1][1], q[d][0], q[d][1], q[d][2], q[d][3], k2, k3);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { // tile j + i / 2, row i % 2
                const float2 low                 = halves(sum[0][i >> 1][i & 1]),
                             high                = halves(sum[1][i >> 1][i & 1]);
                s[j + (i >> 1)][2 * (i & 1)]     = low.x + high.x;
                s[j + (i >> 1)][2 * (i & 1) + 1] = low.y + high.y;
            }
        }
        if constexpr (!Ring) {
            __syncthreads();
            if (more) {
                load(tile.k[0], p.k, key0 + kKeys);
            } else {
                cp_commit();
            }
        }

        // The scale, the bias by distance and the mask, which a tile that every row sees whole
        // needs not.
        const bool seen = key0 + kKeys - 1 <= nearest && (p.window == 0 || key0 > last - p.window);
#pragma unroll
        for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { s[j][i] *= scale; }
        }
        constexpr int kSpan = kStripKeys, kColumns = kStrip<G>;
#pragma unroll
        for (int part = 0; part < kKeys / kSpan; ++part) {
            const int key     = key0 + part * kSpan;
            const int nearer  = origin - (key + kSpan - 1); // the strip's first distance
            const bool biased = nearer < p.extent && nearer + kColumns > 0;
            if (seen && !biased) { continue; }
            float (&strip)[16][kColumns] = tile.strip[warp];
            if (biased) {
#pragma unroll
                for (int n = 0; n < kColumns / 8; ++n) {
                    const int distance = nearer + n * 8 + quad;
                    unsigned b[2]      = {0U, 0U};
                    float c[4]         = {0.0F, 0.0F, 0.0F, 0.0F};
                    if (distance >= 0 && distance < p.extent) {
                        const auto* source = reinterpret_cast<const float2*>(
                            p.bias + static_cast<std::int64_t>(distance) * kRel);
                        const float2 low = source[t], high = source[4 + t];
                        b[0] = pack_f16(low.x, low.y), b[1] = pack_f16(high.x, high.y);
                    }
                    mma_f16(c[0], c[1], c[2], c[3], r[0], r[1], r[2], r[3], b[0], b[1]);
                    *reinterpret_cast<float2*>(&strip[quad][n * 8 + 2 * t])     = {c[0], c[1]};
                    *reinterpret_cast<float2*>(&strip[quad + 8][n * 8 + 2 * t]) = {c[2], c[3]};
                }
                __syncwarp();
            }
#pragma unroll
            for (int j = 0; j < kSpan / 8; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e        = i >> 1;
                    const int distance = position[e] - (key + j * 8 + 2 * t + (i & 1));
                    float& x           = s[part * (kSpan / 8) + j][i];
                    if (biased) { x += strip[quad + 8 * e][distance - nearer] * kLog2E; }
                    if (distance < 0 || (p.window != 0 && distance >= p.window) || !has[e]) {
                        x = -INFINITY;
                    }
                }
            }
            __syncwarp();
        }

        unsigned share[kKeys / 8][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float most = m[e];
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
                most = fmaxf(most, fmaxf(s[j][2 * e], s[j][2 * e + 1]));
            }
            most             = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 1));
            most             = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 2));
            const float fade = exp2_approx_ftz(m[e] - most);
            float sum        = 0.0F;
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
                share[j][e] = pack_f16(exp2_approx_ftz(s[j][2 * e] - most),
                                       exp2_approx_ftz(s[j][2 * e + 1] - most));
                // The sum of what multiplies the values, so that a lone key's share stays one.
                const float2 rounded = halves(share[j][e]);
                sum += rounded.x + rounded.y;
            }
            sum += __shfl_xor_sync(0xffffffffU, sum, 1);
            sum += __shfl_xor_sync(0xffffffffU, sum, 2);
            m[e] = most;
            z[e] = z[e] * fade + sum;
#pragma unroll
            for (int n = 0; n < kDim / 8; ++n) { o[n][2 * e] *= fade, o[n][2 * e + 1] *= fade; }
        }
        if constexpr (!Ring) {
            cp_wait<1>();
            to_f16<Warps>(tile.v[0]);
            __syncthreads();
        }
#pragma unroll
        for (int n = 0; n < kDim / 8; n += 2) {
            unsigned sum[2][2] = {};
#pragma unroll
            for (int d = 0; d < kKeys / 16; ++d) {
                unsigned v0, v1, v2, v3;
                ldmatrix_x4_t(v0, v1, v2, v3,
                              fragment(tile.v[at], d * 16 + (lane & 15), n * 8 + (lane >> 4) * 8));
                mma_f16_acc16(sum[0][0], sum[0][1], share[2 * d][0], share[2 * d][1],
                              share[2 * d + 1][0], share[2 * d + 1][1], v0, v1);
                mma_f16_acc16(sum[1][0], sum[1][1], share[2 * d][0], share[2 * d][1],
                              share[2 * d + 1][0], share[2 * d + 1][1], v2, v3);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { // tile n + i / 2, row i % 2
                const float2 part = halves(sum[i >> 1][i & 1]);
                o[n + (i >> 1)][2 * (i & 1)] += part.x;
                o[n + (i >> 1)][2 * (i & 1) + 1] += part.y;
            }
        }
        if constexpr (!Ring) {
            __syncthreads();
            if (more) {
                load(tile.v[0], p.v, key0 + kKeys);
            } else {
                cp_commit();
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        if (!has[e]) { continue; }
        auto* to         = reinterpret_cast<unsigned*>(p.out + head_row(row[e]) * kDim);
        const float part = 1.0F / z[e];
#pragma unroll
        for (int n = 0; n < kDim / 8; ++n) {
            to[n * 4 + t] = pack_bf16x2(o[n][2 * e] * part, o[n][2 * e + 1] * part);
        }
    }
}

}
namespace v76 {
struct Inkling2PromptArgs {
    const __nv_bfloat16 *q, *r, *sink, *k, *v;
    const float* bias;
    const std::int32_t* positions;
    __nv_bfloat16* out;
    Gemma4KvAddress kv;
    std::int32_t q_heads, kv_heads, extent, window, tokens;
};

constexpr int kDim = 128, kRel = 16;
constexpr int kKeys = 64;

// Half a tile per strip. This leaves room for two CTAs of four warps or two
// pairs of K/V tiles on eight warps (a strip over 64 keys would need 100 KiB).
constexpr int kStripKeys = kKeys / 2;
// The strip's columns: the keys', and as many more as a warp's first and last token are apart.
template <int G>
constexpr int kStrip = (kStripKeys + (15 + G - 1) / G + 7) / 8 * 8;

template <int G, int Warps, bool Ring = Warps == 8>
struct PromptTile {
    using Plane = __nv_bfloat16[kKeys][kDim];
    Plane k[Ring ? 2 : 1], v[Ring ? 2 : 1]; // k holds the queries at first
    float strip[Warps][16][kStrip<G>];
};

// The pieces of 16 bytes that a thread has of 64 rows of 128 values: a row is shared by two threads
// of four warps, by four of eight.
template <int Warps, typename Piece>
__device__ __forceinline__ void each_piece(Piece&& piece) {
    constexpr int kShare = Warps * 32 / kKeys;
    const int j = threadIdx.x / kShare, part = threadIdx.x % kShare;
#pragma unroll
    for (int i = 0; i < kDim / 8 / kShare; ++i) { piece(j, (i * kShare + part) * 8); }
}

// 64 rows of 128 values, zeros where `row` has none (null; `any` is an address to name then).
template <int Warps, typename Row>
__device__ __forceinline__ void load_rows(__nv_bfloat16 (&to)[kKeys][kDim],
                                          const __nv_bfloat16* any, Row&& row) {
    const __nv_bfloat16* source = row(static_cast<int>(threadIdx.x / (Warps * 32 / kKeys)));
    const int bytes             = source != nullptr ? 16 : 0;
    const __nv_bfloat16* from   = source != nullptr ? source : any;
    each_piece<Warps>(
        [&](int j, int i) { cp_async_zfill<16>(&to[j][swizzle_128(j, i)], from + i, bytes); });
}

__device__ __forceinline__ unsigned pack_f16(float low, float high) {
    const __half2 h = __floats2half2_rn(low, high);
    return *reinterpret_cast<const unsigned*>(&h);
}

// A pair of BF16 values as FP16.
__device__ __forceinline__ unsigned as_f16(unsigned v) {
    return pack_f16(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000U));
}

// The pieces this thread loaded (load_rows), as FP16 where they stand.
template <int Warps>
__device__ __forceinline__ void to_f16(__nv_bfloat16 (&tile)[kKeys][kDim]) {
    each_piece<Warps>([&](int j, int i) {
        auto* const at = reinterpret_cast<uint4*>(&tile[j][swizzle_128(j, i)]);
        const uint4 v  = *at;
        *at            = make_uint4(as_f16(v.x), as_f16(v.y), as_f16(v.z), as_f16(v.w));
    });
}

__device__ __forceinline__ float2 halves(unsigned v) {
    return __half22float2(*reinterpret_cast<const __half2*>(&v));
}

// The address an ldmatrix lane names: `row`'s eight values from `column`.
__device__ __forceinline__ unsigned fragment(const __nv_bfloat16 (&tile)[kKeys][kDim], int row,
                                             int column) {
    return smem_addr(&tile[row][swizzle_128(row, column)]);
}

template <int G, int Warps, bool Ring = Warps == 8>
__global__ __launch_bounds__(Warps * 32) void inkling2_prompt_kernel(Inkling2PromptArgs p) {
    constexpr int kRows = Warps * 16;
    extern __shared__ __align__(16) char storage[];
    auto& tile  = *reinterpret_cast<PromptTile<G, Warps, Ring>*>(storage);
    const int g = blockIdx.x, b = blockIdx.y,first=(gridDim.z-1-blockIdx.z)*kRows;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, quad = lane >> 2, t = lane & 3;
    const int rows                = min(kRows, p.tokens * G - first);
    const std::int32_t* positions = p.positions + static_cast<std::int64_t>(b) * p.tokens;
    const std::int64_t token0     = static_cast<std::int64_t>(b) * p.tokens;
    const auto head_row           = [&](int row) {
        return (token0 + (first + row) / G) * p.q_heads + g * G + (first + row) % G;
    };

    // The queries, 16 rows a warp.
    const auto query = [&](int j) { return j < rows ? p.q + head_row(j) * kDim : nullptr; };
    load_rows<Warps>(tile.k[0], p.q, query);
    if constexpr (kRows > kKeys) {
        load_rows<Warps>(tile.k[1], p.q, [&](int j) { return query(kKeys + j); });
    }
    cp_commit();
    cp_wait<0>();
    to_f16<Warps>(tile.k[0]);
    if constexpr (kRows > kKeys) { to_f16<Warps>(tile.k[1]); }
    __syncthreads();
    // Keep the four-warp tile's addresses and key tests as in its single-buffer loop.
    const auto& query_rows =
        Ring ? tile.k[warp / (kKeys / 16)] : (warp < kKeys / 16 ? tile.k[0] : tile.v[0]);
    unsigned q[kDim / 16][4];
#pragma unroll
    for (int s = 0; s < kDim / 16; ++s) {
        ldmatrix_x4(
            q[s][0], q[s][1], q[s][2], q[s][3],
            fragment(query_rows, warp % (kKeys / 16) * 16 + (lane & 15), s * 16 + (lane >> 4) * 8));
    }

    // This lane's rows, `quad` and `quad` + 8 of the warp's.
    const int top     = warp * 16;
    const int row[2]  = {top + quad, top + quad + 8};
    const bool has[2] = {row[0] < rows, row[1] < rows};
    const int nearest = positions[first / G];
    const int last    = positions[(first + rows - 1) / G];
    const int origin  = positions[min((first + top) / G, p.tokens - 1)];
    int position[2];
    float m[2], z[2];
    unsigned r[4] = {0, 0, 0, 0};
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        position[e]           = has[e] ? positions[(first + row[e]) / G] : origin;
        const std::int64_t at = has[e] ? head_row(row[e]) : 0;
        m[e] = has[e] ? __bfloat162float(p.sink[at]) * kLog2E : 0.0F, z[e] = 1.0F;
        if (has[e]) {
            const auto* source = reinterpret_cast<const unsigned*>(p.r + at * kRel);
            r[e] = as_f16(source[t]), r[2 + e] = as_f16(source[4 + t]);
        }
    }
    float o[kDim / 8][4];
#pragma unroll
    for (int n = 0; n < kDim / 8; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { o[n][i] = 0.0F; }
    }

    const int binding = gemma4_kv_binding(p.kv, b);
    const std::int64_t base =
        gemma4_kv_plane_offset(p.kv, binding) + static_cast<std::int64_t>(g) * p.kv.capacity * kDim;
    const int oldest = p.window ? max(0, nearest - p.window + 1) : 0;
    const auto load  = [&](__nv_bfloat16(&to)[kKeys][kDim], const __nv_bfloat16* plane, int key0) {
        load_rows<Warps>(to, plane, [&](int j) {
            const int key = key0 + j;
            return key >= oldest && key <= last
                        ? plane + base +
                             static_cast<std::int64_t>(gemma4_kv_slot(p.kv, binding, key)) * kDim
                        : nullptr;
        });
        cp_commit();
    };

    // With two buffers a thread prefetches four 16-byte segments
    // on eight warps and eight on four warps.
    constexpr int Share    = Warps / 2;
    constexpr int Segments = 16 / Share;
    const int chunk        = threadIdx.x % Share;
    uint4 held[2][Segments];
    const int row0 = static_cast<int>(threadIdx.x) / Share;
    const auto ask = [&](int start) {
        const int key = start + row0;
        const bool ok = key >= oldest && key <= last;
        const auto offset =
            base + (ok ? static_cast<std::int64_t>(gemma4_kv_slot(p.kv, binding, key)) * kDim : 0);
#pragma unroll
        for (int i = 0; i < Segments; ++i) {
            const auto col = offset + (i * Share + chunk) * 8;
            held[0][i]     = ok ? load_vec<uint4>(p.k + col) : uint4{};
            held[1][i]     = ok ? load_vec<uint4>(p.v + col) : uint4{};
        }
    };
    const auto put = [&](int at) {
#pragma unroll
        for (int i = 0; i < Segments; ++i) {
            const int col = swizzle_128(row0, (i * Share + chunk) * 8);
#pragma unroll
            for (int plane = 0; plane < 2; ++plane) {
                const auto x = held[plane][i];
                store_vec(&(plane ? tile.v[at] : tile.k[at])[row0][col],
                          make_uint4(as_f16(x.x), as_f16(x.y), as_f16(x.z), as_f16(x.w)));
            }
        }
    };

    int key0      = oldest / kKeys * kKeys;
    const int end = last + 1;
    if constexpr (Ring) { ask(key0); }
    __syncthreads();
    if constexpr (Ring) {
        put(0);
        if (end - key0 > kKeys) { ask(key0 + kKeys); }
    } else {
        load(tile.k[0], p.k, key0);
        load(tile.v[0], p.v, key0);
    }
    const float scale = rsqrtf(static_cast<float>(kDim)) * kLog2E; // logits of base two
    for (int step = 0; key0 < end; key0 += kKeys, ++step) {
        const int at    = Ring ? step & 1 : 0;
        const bool more = Ring ? end - key0 > kKeys : key0 + kKeys < end;
        if constexpr (!Ring) {
            cp_wait<1>();
            to_f16<Warps>(tile.k[0]);
        }
        // Every warp can now read this pair, and none still needs the other.
        __syncthreads();
        if constexpr (Ring) {
            if (more) { put(at ^ 1); }
            if (end - key0 > 2 * kKeys) { ask(key0 + 2 * kKeys); }
        }
        float s[kKeys / 8][4];
#pragma unroll
        for (int j = 0; j < kKeys / 8; j += 2) {
            unsigned sum[2][2][2] = {}; // [half of the head][tile of keys][row]
#pragma unroll
            for (int d = 0; d < kDim / 16; ++d) {
                unsigned (&c)[2][2] = sum[d / (kDim / 32)];
                unsigned k0, k1, k2, k3;
                ldmatrix_x4(k0, k1, k2, k3,
                            fragment(tile.k[at], j * 8 + (lane & 7) + (lane >> 4) * 8,
                                     d * 16 + ((lane >> 3) & 1) * 8));
                mma_f16_acc16(c[0][0], c[0][1], q[d][0], q[d][1], q[d][2], q[d][3], k0, k1);
                mma_f16_acc16(c[1][0], c[1][1], q[d][0], q[d][1], q[d][2], q[d][3], k2, k3);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { // tile j + i / 2, row i % 2
                const float2 low                 = halves(sum[0][i >> 1][i & 1]),
                             high                = halves(sum[1][i >> 1][i & 1]);
                s[j + (i >> 1)][2 * (i & 1)]     = low.x + high.x;
                s[j + (i >> 1)][2 * (i & 1) + 1] = low.y + high.y;
            }
        }
        if constexpr (!Ring) {
            __syncthreads();
            if (more) {
                load(tile.k[0], p.k, key0 + kKeys);
            } else {
                cp_commit();
            }
        }

        // The scale, the bias by distance and the mask, which a tile that every row sees whole
        // needs not.
        const bool seen = key0 + kKeys - 1 <= nearest && (p.window == 0 || key0 > last - p.window);
#pragma unroll
        for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { s[j][i] *= scale; }
        }
        constexpr int kSpan = kStripKeys, kColumns = kStrip<G>;
#pragma unroll
        for (int part = 0; part < kKeys / kSpan; ++part) {
            const int key     = key0 + part * kSpan;
            const int nearer  = origin - (key + kSpan - 1); // the strip's first distance
            const bool biased = nearer < p.extent && nearer + kColumns > 0;
            if (seen && !biased) { continue; }
            float (&strip)[16][kColumns] = tile.strip[warp];
            if (biased) {
#pragma unroll
                for (int n = 0; n < kColumns / 8; ++n) {
                    const int distance = nearer + n * 8 + quad;
                    unsigned b[2]      = {0U, 0U};
                    float c[4]         = {0.0F, 0.0F, 0.0F, 0.0F};
                    if (distance >= 0 && distance < p.extent) {
                        const auto* source = reinterpret_cast<const float2*>(
                            p.bias + static_cast<std::int64_t>(distance) * kRel);
                        const float2 low = source[t], high = source[4 + t];
                        b[0] = pack_f16(low.x, low.y), b[1] = pack_f16(high.x, high.y);
                    }
                    mma_f16(c[0], c[1], c[2], c[3], r[0], r[1], r[2], r[3], b[0], b[1]);
                    *reinterpret_cast<float2*>(&strip[quad][n * 8 + 2 * t])     = {c[0], c[1]};
                    *reinterpret_cast<float2*>(&strip[quad + 8][n * 8 + 2 * t]) = {c[2], c[3]};
                }
                __syncwarp();
            }
#pragma unroll
            for (int j = 0; j < kSpan / 8; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e        = i >> 1;
                    const int distance = position[e] - (key + j * 8 + 2 * t + (i & 1));
                    float& x           = s[part * (kSpan / 8) + j][i];
                    if (biased) { x += strip[quad + 8 * e][distance - nearer] * kLog2E; }
                    if (distance < 0 || (p.window != 0 && distance >= p.window) || !has[e]) {
                        x = -INFINITY;
                    }
                }
            }
            __syncwarp();
        }

        unsigned share[kKeys / 8][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float most = m[e];
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
                most = fmaxf(most, fmaxf(s[j][2 * e], s[j][2 * e + 1]));
            }
            most             = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 1));
            most             = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 2));
            const float fade = exp2_approx_ftz(m[e] - most);
            float sum        = 0.0F;
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
                share[j][e] = pack_f16(exp2_approx_ftz(s[j][2 * e] - most),
                                       exp2_approx_ftz(s[j][2 * e + 1] - most));
                // The sum of what multiplies the values, so that a lone key's share stays one.
                const float2 rounded = halves(share[j][e]);
                sum += rounded.x + rounded.y;
            }
            sum += __shfl_xor_sync(0xffffffffU, sum, 1);
            sum += __shfl_xor_sync(0xffffffffU, sum, 2);
            m[e] = most;
            z[e] = z[e] * fade + sum;
#pragma unroll
            for (int n = 0; n < kDim / 8; ++n) { o[n][2 * e] *= fade, o[n][2 * e + 1] *= fade; }
        }
        if constexpr (!Ring) {
            cp_wait<1>();
            to_f16<Warps>(tile.v[0]);
            __syncthreads();
        }
#pragma unroll
        for (int n = 0; n < kDim / 8; n += 2) {
            unsigned sum[2][2] = {};
#pragma unroll
            for (int d = 0; d < kKeys / 16; ++d) {
                unsigned v0, v1, v2, v3;
                ldmatrix_x4_t(v0, v1, v2, v3,
                              fragment(tile.v[at], d * 16 + (lane & 15), n * 8 + (lane >> 4) * 8));
                mma_f16_acc16(sum[0][0], sum[0][1], share[2 * d][0], share[2 * d][1],
                              share[2 * d + 1][0], share[2 * d + 1][1], v0, v1);
                mma_f16_acc16(sum[1][0], sum[1][1], share[2 * d][0], share[2 * d][1],
                              share[2 * d + 1][0], share[2 * d + 1][1], v2, v3);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { // tile n + i / 2, row i % 2
                const float2 part = halves(sum[i >> 1][i & 1]);
                o[n + (i >> 1)][2 * (i & 1)] += part.x;
                o[n + (i >> 1)][2 * (i & 1) + 1] += part.y;
            }
        }
        if constexpr (!Ring) {
            __syncthreads();
            if (more) {
                load(tile.v[0], p.v, key0 + kKeys);
            } else {
                cp_commit();
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        if (!has[e]) { continue; }
        auto* to         = reinterpret_cast<unsigned*>(p.out + head_row(row[e]) * kDim);
        const float part = 1.0F / z[e];
#pragma unroll
        for (int n = 0; n < kDim / 8; ++n) {
            to[n * 4 + t] = pack_bf16x2(o[n][2 * e] * part, o[n][2 * e + 1] * part);
        }
    }
}

}
namespace v77 {
struct Inkling2PromptArgs {
    const __nv_bfloat16 *q, *r, *sink, *k, *v;
    const float* bias;
    const std::int32_t* positions;
    __nv_bfloat16* out;
    Gemma4KvAddress kv;
    std::int32_t q_heads, kv_heads, extent, window, tokens;
};

constexpr int kDim = 128, kRel = 16;
constexpr int kKeys = 64;

// Half a tile per strip. This leaves room for two CTAs of four warps or two
// pairs of K/V tiles on eight warps (a strip over 64 keys would need 100 KiB).
constexpr int kStripKeys = kKeys / 2;
// The strip's columns: the keys', and as many more as a warp's first and last token are apart.
template <int G>
constexpr int kStrip = (kStripKeys + (15 + G - 1) / G + 7) / 8 * 8;

template <int G, int Warps, bool Ring = Warps == 8>
struct PromptTile {
    using Plane = __nv_bfloat16[kKeys][kDim];
    Plane k[Ring ? 2 : 1], v[Ring ? 2 : 1]; // k holds the queries at first
    float strip[Warps][16][kStrip<G>];
};

// The pieces of 16 bytes that a thread has of 64 rows of 128 values: a row is shared by two threads
// of four warps, by four of eight.
template <int Warps, typename Piece>
__device__ __forceinline__ void each_piece(Piece&& piece) {
    constexpr int kShare = Warps * 32 / kKeys;
    const int j = threadIdx.x / kShare, part = threadIdx.x % kShare;
#pragma unroll
    for (int i = 0; i < kDim / 8 / kShare; ++i) { piece(j, (i * kShare + part) * 8); }
}

// 64 rows of 128 values, zeros where `row` has none (null; `any` is an address to name then).
template <int Warps, typename Row>
__device__ __forceinline__ void load_rows(__nv_bfloat16 (&to)[kKeys][kDim],
                                          const __nv_bfloat16* any, Row&& row) {
    const __nv_bfloat16* source = row(static_cast<int>(threadIdx.x / (Warps * 32 / kKeys)));
    const int bytes             = source != nullptr ? 16 : 0;
    const __nv_bfloat16* from   = source != nullptr ? source : any;
    each_piece<Warps>(
        [&](int j, int i) { cp_async_zfill<16>(&to[j][swizzle_128(j, i)], from + i, bytes); });
}

__device__ __forceinline__ unsigned pack_f16(float low, float high) {
    const __half2 h = __floats2half2_rn(low, high);
    return *reinterpret_cast<const unsigned*>(&h);
}

// A pair of BF16 values as FP16.
__device__ __forceinline__ unsigned as_f16(unsigned v) {
    return pack_f16(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000U));
}

// The pieces this thread loaded (load_rows), as FP16 where they stand.
template <int Warps>
__device__ __forceinline__ void to_f16(__nv_bfloat16 (&tile)[kKeys][kDim]) {
    each_piece<Warps>([&](int j, int i) {
        auto* const at = reinterpret_cast<uint4*>(&tile[j][swizzle_128(j, i)]);
        const uint4 v  = *at;
        *at            = make_uint4(as_f16(v.x), as_f16(v.y), as_f16(v.z), as_f16(v.w));
    });
}

__device__ __forceinline__ float2 halves(unsigned v) {
    return __half22float2(*reinterpret_cast<const __half2*>(&v));
}

// The address an ldmatrix lane names: `row`'s eight values from `column`.
__device__ __forceinline__ unsigned fragment(const __nv_bfloat16 (&tile)[kKeys][kDim], int row,
                                             int column) {
    return smem_addr(&tile[row][swizzle_128(row, column)]);
}

template <int G, int Warps, bool Ring = Warps == 8>
__global__ __launch_bounds__(Warps * 32) void inkling2_prompt_kernel(Inkling2PromptArgs p) {
    constexpr int kRows = Warps * 16;
    extern __shared__ __align__(16) char storage[];
    auto& tile  = *reinterpret_cast<PromptTile<G, Warps, Ring>*>(storage);
    const int g = blockIdx.x, b = blockIdx.z, first = blockIdx.y * kRows;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, quad = lane >> 2, t = lane & 3;
    const int rows                = min(kRows, p.tokens * G - first);
    const std::int32_t* positions = p.positions + static_cast<std::int64_t>(b) * p.tokens;
    const std::int64_t token0     = static_cast<std::int64_t>(b) * p.tokens;
    const auto head_row           = [&](int row) {
        return (token0 + (first + row) / G) * p.q_heads + g * G + (first + row) % G;
    };

    unsigned q[kDim/16][4];
#pragma unroll
    for(int e=0;e<2;++e){
        const int row=warp*16+quad+8*e;
        const auto* src=row<rows?reinterpret_cast<const unsigned*>(p.q+head_row(row)*kDim):nullptr;
#pragma unroll
        for(int j=0;j<kDim/16;++j){
            q[j][e]=src?as_f16(src[j*8+t]):0;
            q[j][2+e]=src?as_f16(src[j*8+t+4]):0;
        }
    }

    // This lane's rows, `quad` and `quad` + 8 of the warp's.
    const int top     = warp * 16;
    const int row[2]  = {top + quad, top + quad + 8};
    const bool has[2] = {row[0] < rows, row[1] < rows};
    const int nearest = positions[first / G];
    const int last    = positions[(first + rows - 1) / G];
    const int origin  = positions[min((first + top) / G, p.tokens - 1)];
    int position[2];
    float m[2], z[2];
    unsigned r[4] = {0, 0, 0, 0};
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        position[e]           = has[e] ? positions[(first + row[e]) / G] : origin;
        const std::int64_t at = has[e] ? head_row(row[e]) : 0;
        m[e] = has[e] ? __bfloat162float(p.sink[at]) * kLog2E : 0.0F, z[e] = 1.0F;
        if (has[e]) {
            const auto* source = reinterpret_cast<const unsigned*>(p.r + at * kRel);
            r[e] = as_f16(source[t]), r[2 + e] = as_f16(source[4 + t]);
        }
    }
    float o[kDim / 8][4];
#pragma unroll
    for (int n = 0; n < kDim / 8; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { o[n][i] = 0.0F; }
    }

    const int binding = gemma4_kv_binding(p.kv, b);
    const std::int64_t base =
        gemma4_kv_plane_offset(p.kv, binding) + static_cast<std::int64_t>(g) * p.kv.capacity * kDim;
    const int oldest = p.window ? max(0, nearest - p.window + 1) : 0;
    const auto load  = [&](__nv_bfloat16(&to)[kKeys][kDim], const __nv_bfloat16* plane, int key0) {
        load_rows<Warps>(to, plane, [&](int j) {
            const int key = key0 + j;
            return key >= oldest && key <= last
                        ? plane + base +
                             static_cast<std::int64_t>(gemma4_kv_slot(p.kv, binding, key)) * kDim
                        : nullptr;
        });
        cp_commit();
    };

    // With two buffers a thread prefetches four 16-byte segments
    // on eight warps and eight on four warps.
    constexpr int Share    = Warps / 2;
    constexpr int Segments = 16 / Share;
    const int chunk        = threadIdx.x % Share;
    uint4 held[2][Segments];
    const int row0 = static_cast<int>(threadIdx.x) / Share;
    const auto ask = [&](int start) {
        const int key = start + row0;
        const bool ok = key >= oldest && key <= last;
        const auto offset =
            base + (ok ? static_cast<std::int64_t>(gemma4_kv_slot(p.kv, binding, key)) * kDim : 0);
#pragma unroll
        for (int i = 0; i < Segments; ++i) {
            const auto col = offset + (i * Share + chunk) * 8;
            held[0][i]     = ok ? load_vec<uint4>(p.k + col) : uint4{};
            held[1][i]     = ok ? load_vec<uint4>(p.v + col) : uint4{};
        }
    };
    const auto put = [&](int at) {
#pragma unroll
        for (int i = 0; i < Segments; ++i) {
            const int col = swizzle_128(row0, (i * Share + chunk) * 8);
#pragma unroll
            for (int plane = 0; plane < 2; ++plane) {
                const auto x = held[plane][i];
                store_vec(&(plane ? tile.v[at] : tile.k[at])[row0][col],
                          make_uint4(as_f16(x.x), as_f16(x.y), as_f16(x.z), as_f16(x.w)));
            }
        }
    };

    int key0      = oldest / kKeys * kKeys;
    const int end = last + 1;
    if constexpr (Ring) { ask(key0); }
    __syncthreads();
    if constexpr (Ring) {
        put(0);
        if (end - key0 > kKeys) { ask(key0 + kKeys); }
    } else {
        load(tile.k[0], p.k, key0);
        load(tile.v[0], p.v, key0);
    }
    const float scale = rsqrtf(static_cast<float>(kDim)) * kLog2E; // logits of base two
    for (int step = 0; key0 < end; key0 += kKeys, ++step) {
        const int at    = Ring ? step & 1 : 0;
        const bool more = Ring ? end - key0 > kKeys : key0 + kKeys < end;
        if constexpr (!Ring) {
            cp_wait<1>();
            to_f16<Warps>(tile.k[0]);
        }
        // Every warp can now read this pair, and none still needs the other.
        __syncthreads();
        if constexpr (Ring) {
            if (more) { put(at ^ 1); }
            if (end - key0 > 2 * kKeys) { ask(key0 + 2 * kKeys); }
        }
        float s[kKeys / 8][4];
#pragma unroll
        for (int j = 0; j < kKeys / 8; j += 2) {
            unsigned sum[2][2][2] = {}; // [half of the head][tile of keys][row]
#pragma unroll
            for (int d = 0; d < kDim / 16; ++d) {
                unsigned (&c)[2][2] = sum[d / (kDim / 32)];
                unsigned k0, k1, k2, k3;
                ldmatrix_x4(k0, k1, k2, k3,
                            fragment(tile.k[at], j * 8 + (lane & 7) + (lane >> 4) * 8,
                                     d * 16 + ((lane >> 3) & 1) * 8));
                mma_f16_acc16(c[0][0], c[0][1], q[d][0], q[d][1], q[d][2], q[d][3], k0, k1);
                mma_f16_acc16(c[1][0], c[1][1], q[d][0], q[d][1], q[d][2], q[d][3], k2, k3);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { // tile j + i / 2, row i % 2
                const float2 low                 = halves(sum[0][i >> 1][i & 1]),
                             high                = halves(sum[1][i >> 1][i & 1]);
                s[j + (i >> 1)][2 * (i & 1)]     = low.x + high.x;
                s[j + (i >> 1)][2 * (i & 1) + 1] = low.y + high.y;
            }
        }
        if constexpr (!Ring) {
            __syncthreads();
            if (more) {
                load(tile.k[0], p.k, key0 + kKeys);
            } else {
                cp_commit();
            }
        }

        // The scale, the bias by distance and the mask, which a tile that every row sees whole
        // needs not.
        const bool seen = key0 + kKeys - 1 <= nearest && (p.window == 0 || key0 > last - p.window);
#pragma unroll
        for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { s[j][i] *= scale; }
        }
        constexpr int kSpan = kStripKeys, kColumns = kStrip<G>;
#pragma unroll
        for (int part = 0; part < kKeys / kSpan; ++part) {
            const int key     = key0 + part * kSpan;
            const int nearer  = origin - (key + kSpan - 1); // the strip's first distance
            const bool biased = nearer < p.extent && nearer + kColumns > 0;
            if (seen && !biased) { continue; }
            float (&strip)[16][kColumns] = tile.strip[warp];
            if (biased) {
#pragma unroll
                for (int n = 0; n < kColumns / 8; ++n) {
                    const int distance = nearer + n * 8 + quad;
                    unsigned b[2]      = {0U, 0U};
                    float c[4]         = {0.0F, 0.0F, 0.0F, 0.0F};
                    if (distance >= 0 && distance < p.extent) {
                        const auto* source = reinterpret_cast<const float2*>(
                            p.bias + static_cast<std::int64_t>(distance) * kRel);
                        const float2 low = source[t], high = source[4 + t];
                        b[0] = pack_f16(low.x, low.y), b[1] = pack_f16(high.x, high.y);
                    }
                    mma_f16(c[0], c[1], c[2], c[3], r[0], r[1], r[2], r[3], b[0], b[1]);
                    *reinterpret_cast<float2*>(&strip[quad][n * 8 + 2 * t])     = {c[0], c[1]};
                    *reinterpret_cast<float2*>(&strip[quad + 8][n * 8 + 2 * t]) = {c[2], c[3]};
                }
                __syncwarp();
            }
#pragma unroll
            for (int j = 0; j < kSpan / 8; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e        = i >> 1;
                    const int distance = position[e] - (key + j * 8 + 2 * t + (i & 1));
                    float& x           = s[part * (kSpan / 8) + j][i];
                    if (biased) { x += strip[quad + 8 * e][distance - nearer] * kLog2E; }
                    if (distance < 0 || (p.window != 0 && distance >= p.window) || !has[e]) {
                        x = -INFINITY;
                    }
                }
            }
            __syncwarp();
        }

        unsigned share[kKeys / 8][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float most = m[e];
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
                most = fmaxf(most, fmaxf(s[j][2 * e], s[j][2 * e + 1]));
            }
            most             = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 1));
            most             = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 2));
            const float fade = exp2_approx_ftz(m[e] - most);
            float sum        = 0.0F;
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
                share[j][e] = pack_f16(exp2_approx_ftz(s[j][2 * e] - most),
                                       exp2_approx_ftz(s[j][2 * e + 1] - most));
                // The sum of what multiplies the values, so that a lone key's share stays one.
                const float2 rounded = halves(share[j][e]);
                sum += rounded.x + rounded.y;
            }
            sum += __shfl_xor_sync(0xffffffffU, sum, 1);
            sum += __shfl_xor_sync(0xffffffffU, sum, 2);
            m[e] = most;
            z[e] = z[e] * fade + sum;
#pragma unroll
            for (int n = 0; n < kDim / 8; ++n) { o[n][2 * e] *= fade, o[n][2 * e + 1] *= fade; }
        }
        if constexpr (!Ring) {
            cp_wait<1>();
            to_f16<Warps>(tile.v[0]);
            __syncthreads();
        }
#pragma unroll
        for (int n = 0; n < kDim / 8; n += 2) {
            unsigned sum[2][2] = {};
#pragma unroll
            for (int d = 0; d < kKeys / 16; ++d) {
                unsigned v0, v1, v2, v3;
                ldmatrix_x4_t(v0, v1, v2, v3,
                              fragment(tile.v[at], d * 16 + (lane & 15), n * 8 + (lane >> 4) * 8));
                mma_f16_acc16(sum[0][0], sum[0][1], share[2 * d][0], share[2 * d][1],
                              share[2 * d + 1][0], share[2 * d + 1][1], v0, v1);
                mma_f16_acc16(sum[1][0], sum[1][1], share[2 * d][0], share[2 * d][1],
                              share[2 * d + 1][0], share[2 * d + 1][1], v2, v3);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { // tile n + i / 2, row i % 2
                const float2 part = halves(sum[i >> 1][i & 1]);
                o[n + (i >> 1)][2 * (i & 1)] += part.x;
                o[n + (i >> 1)][2 * (i & 1) + 1] += part.y;
            }
        }
        if constexpr (!Ring) {
            __syncthreads();
            if (more) {
                load(tile.v[0], p.v, key0 + kKeys);
            } else {
                cp_commit();
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        if (!has[e]) { continue; }
        auto* to         = reinterpret_cast<unsigned*>(p.out + head_row(row[e]) * kDim);
        const float part = 1.0F / z[e];
#pragma unroll
        for (int n = 0; n < kDim / 8; ++n) {
            to[n * 4 + t] = pack_bf16x2(o[n][2 * e] * part, o[n][2 * e + 1] * part);
        }
    }
}

}
namespace v78 {
struct Inkling2PromptArgs {
    const __nv_bfloat16 *q, *r, *sink, *k, *v;
    const float* bias;
    const std::int32_t* positions;
    __nv_bfloat16* out;
    Gemma4KvAddress kv;
    std::int32_t q_heads, kv_heads, extent, window, tokens;
};

constexpr int kDim = 128, kRel = 16;
constexpr int kKeys = 64;

// Half a tile per strip. This leaves room for two CTAs of four warps or two
// pairs of K/V tiles on eight warps (a strip over 64 keys would need 100 KiB).
constexpr int kStripKeys = kKeys / 2;
// The strip's columns: the keys', and as many more as a warp's first and last token are apart.
template <int G>
constexpr int kStrip = (kStripKeys + (15 + G - 1) / G + 7) / 8 * 8;

template <int G, int Warps, bool Ring = Warps == 8>
struct PromptTile {
    using Plane = __nv_bfloat16[kKeys][kDim];
    Plane k[Ring ? 2 : 1], v[Ring ? 2 : 1]; // k holds the queries at first
    float strip[Warps][16][kStrip<G>];
};

// The pieces of 16 bytes that a thread has of 64 rows of 128 values: a row is shared by two threads
// of four warps, by four of eight.
template <int Warps, typename Piece>
__device__ __forceinline__ void each_piece(Piece&& piece) {
    constexpr int kShare = Warps * 32 / kKeys;
    const int j = threadIdx.x / kShare, part = threadIdx.x % kShare;
#pragma unroll
    for (int i = 0; i < kDim / 8 / kShare; ++i) { piece(j, (i * kShare + part) * 8); }
}

// 64 rows of 128 values, zeros where `row` has none (null; `any` is an address to name then).
template <int Warps, typename Row>
__device__ __forceinline__ void load_rows(__nv_bfloat16 (&to)[kKeys][kDim],
                                          const __nv_bfloat16* any, Row&& row) {
    const __nv_bfloat16* source = row(static_cast<int>(threadIdx.x / (Warps * 32 / kKeys)));
    const int bytes             = source != nullptr ? 16 : 0;
    const __nv_bfloat16* from   = source != nullptr ? source : any;
    each_piece<Warps>(
        [&](int j, int i) { cp_async_zfill<16>(&to[j][swizzle_128(j, i)], from + i, bytes); });
}

__device__ __forceinline__ unsigned pack_f16(float low, float high) {
    const __half2 h = __floats2half2_rn(low, high);
    return *reinterpret_cast<const unsigned*>(&h);
}

// A pair of BF16 values as FP16.
__device__ __forceinline__ unsigned as_f16(unsigned v) {
    return pack_f16(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000U));
}

// The pieces this thread loaded (load_rows), as FP16 where they stand.
template <int Warps>
__device__ __forceinline__ void to_f16(__nv_bfloat16 (&tile)[kKeys][kDim]) {
    each_piece<Warps>([&](int j, int i) {
        auto* const at = reinterpret_cast<uint4*>(&tile[j][swizzle_128(j, i)]);
        const uint4 v  = *at;
        *at            = make_uint4(as_f16(v.x), as_f16(v.y), as_f16(v.z), as_f16(v.w));
    });
}

__device__ __forceinline__ float2 halves(unsigned v) {
    return __half22float2(*reinterpret_cast<const __half2*>(&v));
}

// The address an ldmatrix lane names: `row`'s eight values from `column`.
__device__ __forceinline__ unsigned fragment(const __nv_bfloat16 (&tile)[kKeys][kDim], int row,
                                             int column) {
    return smem_addr(&tile[row][swizzle_128(row, column)]);
}

template <int G, int Warps, bool Ring = Warps == 8>
__global__ __launch_bounds__(Warps * 32) void inkling2_prompt_kernel(Inkling2PromptArgs p) {
    constexpr int kRows = Warps * 16;
    extern __shared__ __align__(16) char storage[];
    auto& tile  = *reinterpret_cast<PromptTile<G, Warps, Ring>*>(storage);
    const int g = blockIdx.x, b = blockIdx.z, first = (blockIdx.y%2?blockIdx.y/2:gridDim.y-1-blockIdx.y/2)*kRows;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, quad = lane >> 2, t = lane & 3;
    const int rows                = min(kRows, p.tokens * G - first);
    const std::int32_t* positions = p.positions + static_cast<std::int64_t>(b) * p.tokens;
    const std::int64_t token0     = static_cast<std::int64_t>(b) * p.tokens;
    const auto head_row           = [&](int row) {
        return (token0 + (first + row) / G) * p.q_heads + g * G + (first + row) % G;
    };

    // The queries, 16 rows a warp.
    const auto query = [&](int j) { return j < rows ? p.q + head_row(j) * kDim : nullptr; };
    load_rows<Warps>(tile.k[0], p.q, query);
    if constexpr (kRows > kKeys) {
        load_rows<Warps>(tile.k[1], p.q, [&](int j) { return query(kKeys + j); });
    }
    cp_commit();
    cp_wait<0>();
    to_f16<Warps>(tile.k[0]);
    if constexpr (kRows > kKeys) { to_f16<Warps>(tile.k[1]); }
    __syncthreads();
    // Keep the four-warp tile's addresses and key tests as in its single-buffer loop.
    const auto& query_rows =
        Ring ? tile.k[warp / (kKeys / 16)] : (warp < kKeys / 16 ? tile.k[0] : tile.v[0]);
    unsigned q[kDim / 16][4];
#pragma unroll
    for (int s = 0; s < kDim / 16; ++s) {
        ldmatrix_x4(
            q[s][0], q[s][1], q[s][2], q[s][3],
            fragment(query_rows, warp % (kKeys / 16) * 16 + (lane & 15), s * 16 + (lane >> 4) * 8));
    }

    // This lane's rows, `quad` and `quad` + 8 of the warp's.
    const int top     = warp * 16;
    const int row[2]  = {top + quad, top + quad + 8};
    const bool has[2] = {row[0] < rows, row[1] < rows};
    const int nearest = positions[first / G];
    const int last    = positions[(first + rows - 1) / G];
    const int origin  = positions[min((first + top) / G, p.tokens - 1)];
    int position[2];
    float m[2], z[2];
    unsigned r[4] = {0, 0, 0, 0};
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        position[e]           = has[e] ? positions[(first + row[e]) / G] : origin;
        const std::int64_t at = has[e] ? head_row(row[e]) : 0;
        m[e] = has[e] ? __bfloat162float(p.sink[at]) * kLog2E : 0.0F, z[e] = 1.0F;
        if (has[e]) {
            const auto* source = reinterpret_cast<const unsigned*>(p.r + at * kRel);
            r[e] = as_f16(source[t]), r[2 + e] = as_f16(source[4 + t]);
        }
    }
    float o[kDim / 8][4];
#pragma unroll
    for (int n = 0; n < kDim / 8; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { o[n][i] = 0.0F; }
    }

    const int binding = gemma4_kv_binding(p.kv, b);
    const std::int64_t base =
        gemma4_kv_plane_offset(p.kv, binding) + static_cast<std::int64_t>(g) * p.kv.capacity * kDim;
    const int oldest = p.window ? max(0, nearest - p.window + 1) : 0;
    const auto load  = [&](__nv_bfloat16(&to)[kKeys][kDim], const __nv_bfloat16* plane, int key0) {
        load_rows<Warps>(to, plane, [&](int j) {
            const int key = key0 + j;
            return key >= oldest && key <= last
                        ? plane + base +
                             static_cast<std::int64_t>(gemma4_kv_slot(p.kv, binding, key)) * kDim
                        : nullptr;
        });
        cp_commit();
    };

    // With two buffers a thread prefetches four 16-byte segments
    // on eight warps and eight on four warps.
    constexpr int Share    = Warps / 2;
    constexpr int Segments = 16 / Share;
    const int chunk        = threadIdx.x % Share;
    uint4 held[2][Segments];
    const int row0 = static_cast<int>(threadIdx.x) / Share;
    const auto ask = [&](int start) {
        const int key = start + row0;
        const bool ok = key >= oldest && key <= last;
        const auto offset =
            base + (ok ? static_cast<std::int64_t>(gemma4_kv_slot(p.kv, binding, key)) * kDim : 0);
#pragma unroll
        for (int i = 0; i < Segments; ++i) {
            const auto col = offset + (i * Share + chunk) * 8;
            held[0][i]     = ok ? load_vec<uint4>(p.k + col) : uint4{};
            held[1][i]     = ok ? load_vec<uint4>(p.v + col) : uint4{};
        }
    };
    const auto put = [&](int at) {
#pragma unroll
        for (int i = 0; i < Segments; ++i) {
            const int col = swizzle_128(row0, (i * Share + chunk) * 8);
#pragma unroll
            for (int plane = 0; plane < 2; ++plane) {
                const auto x = held[plane][i];
                store_vec(&(plane ? tile.v[at] : tile.k[at])[row0][col],
                          make_uint4(as_f16(x.x), as_f16(x.y), as_f16(x.z), as_f16(x.w)));
            }
        }
    };

    int key0      = oldest / kKeys * kKeys;
    const int end = last + 1;
    if constexpr (Ring) { ask(key0); }
    __syncthreads();
    if constexpr (Ring) {
        put(0);
        if (end - key0 > kKeys) { ask(key0 + kKeys); }
    } else {
        load(tile.k[0], p.k, key0);
        load(tile.v[0], p.v, key0);
    }
    const float scale = rsqrtf(static_cast<float>(kDim)) * kLog2E; // logits of base two
    for (int step = 0; key0 < end; key0 += kKeys, ++step) {
        const int at    = Ring ? step & 1 : 0;
        const bool more = Ring ? end - key0 > kKeys : key0 + kKeys < end;
        if constexpr (!Ring) {
            cp_wait<1>();
            to_f16<Warps>(tile.k[0]);
        }
        // Every warp can now read this pair, and none still needs the other.
        __syncthreads();
        if constexpr (Ring) {
            if (more) { put(at ^ 1); }
            if (end - key0 > 2 * kKeys) { ask(key0 + 2 * kKeys); }
        }
        float s[kKeys / 8][4];
#pragma unroll
        for (int j = 0; j < kKeys / 8; j += 2) {
            unsigned sum[2][2][2] = {}; // [half of the head][tile of keys][row]
#pragma unroll
            for (int d = 0; d < kDim / 16; ++d) {
                unsigned (&c)[2][2] = sum[d / (kDim / 32)];
                unsigned k0, k1, k2, k3;
                ldmatrix_x4(k0, k1, k2, k3,
                            fragment(tile.k[at], j * 8 + (lane & 7) + (lane >> 4) * 8,
                                     d * 16 + ((lane >> 3) & 1) * 8));
                mma_f16_acc16(c[0][0], c[0][1], q[d][0], q[d][1], q[d][2], q[d][3], k0, k1);
                mma_f16_acc16(c[1][0], c[1][1], q[d][0], q[d][1], q[d][2], q[d][3], k2, k3);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { // tile j + i / 2, row i % 2
                const float2 low                 = halves(sum[0][i >> 1][i & 1]),
                             high                = halves(sum[1][i >> 1][i & 1]);
                s[j + (i >> 1)][2 * (i & 1)]     = low.x + high.x;
                s[j + (i >> 1)][2 * (i & 1) + 1] = low.y + high.y;
            }
        }
        if constexpr (!Ring) {
            __syncthreads();
            if (more) {
                load(tile.k[0], p.k, key0 + kKeys);
            } else {
                cp_commit();
            }
        }

        // The scale, the bias by distance and the mask, which a tile that every row sees whole
        // needs not.
        const bool seen = key0 + kKeys - 1 <= nearest && (p.window == 0 || key0 > last - p.window);
#pragma unroll
        for (int j = 0; j < kKeys / 8; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { s[j][i] *= scale; }
        }
        constexpr int kSpan = kStripKeys, kColumns = kStrip<G>;
#pragma unroll
        for (int part = 0; part < kKeys / kSpan; ++part) {
            const int key     = key0 + part * kSpan;
            const int nearer  = origin - (key + kSpan - 1); // the strip's first distance
            const bool biased = nearer < p.extent && nearer + kColumns > 0;
            if (seen && !biased) { continue; }
            float (&strip)[16][kColumns] = tile.strip[warp];
            if (biased) {
#pragma unroll
                for (int n = 0; n < kColumns / 8; ++n) {
                    const int distance = nearer + n * 8 + quad;
                    unsigned b[2]      = {0U, 0U};
                    float c[4]         = {0.0F, 0.0F, 0.0F, 0.0F};
                    if (distance >= 0 && distance < p.extent) {
                        const auto* source = reinterpret_cast<const float2*>(
                            p.bias + static_cast<std::int64_t>(distance) * kRel);
                        const float2 low = source[t], high = source[4 + t];
                        b[0] = pack_f16(low.x, low.y), b[1] = pack_f16(high.x, high.y);
                    }
                    mma_f16(c[0], c[1], c[2], c[3], r[0], r[1], r[2], r[3], b[0], b[1]);
                    *reinterpret_cast<float2*>(&strip[quad][n * 8 + 2 * t])     = {c[0], c[1]};
                    *reinterpret_cast<float2*>(&strip[quad + 8][n * 8 + 2 * t]) = {c[2], c[3]};
                }
                __syncwarp();
            }
#pragma unroll
            for (int j = 0; j < kSpan / 8; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e        = i >> 1;
                    const int distance = position[e] - (key + j * 8 + 2 * t + (i & 1));
                    float& x           = s[part * (kSpan / 8) + j][i];
                    if (biased) { x += strip[quad + 8 * e][distance - nearer] * kLog2E; }
                    if (distance < 0 || (p.window != 0 && distance >= p.window) || !has[e]) {
                        x = -INFINITY;
                    }
                }
            }
            __syncwarp();
        }

        unsigned share[kKeys / 8][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float most = m[e];
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
                most = fmaxf(most, fmaxf(s[j][2 * e], s[j][2 * e + 1]));
            }
            most             = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 1));
            most             = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 2));
            const float fade = exp2_approx_ftz(m[e] - most);
            float sum        = 0.0F;
#pragma unroll
            for (int j = 0; j < kKeys / 8; ++j) {
                share[j][e] = pack_f16(exp2_approx_ftz(s[j][2 * e] - most),
                                       exp2_approx_ftz(s[j][2 * e + 1] - most));
                // The sum of what multiplies the values, so that a lone key's share stays one.
                const float2 rounded = halves(share[j][e]);
                sum += rounded.x + rounded.y;
            }
            sum += __shfl_xor_sync(0xffffffffU, sum, 1);
            sum += __shfl_xor_sync(0xffffffffU, sum, 2);
            m[e] = most;
            z[e] = z[e] * fade + sum;
#pragma unroll
            for (int n = 0; n < kDim / 8; ++n) { o[n][2 * e] *= fade, o[n][2 * e + 1] *= fade; }
        }
        if constexpr (!Ring) {
            cp_wait<1>();
            to_f16<Warps>(tile.v[0]);
            __syncthreads();
        }
#pragma unroll
        for (int n = 0; n < kDim / 8; n += 2) {
            unsigned sum[2][2] = {};
#pragma unroll
            for (int d = 0; d < kKeys / 16; ++d) {
                unsigned v0, v1, v2, v3;
                ldmatrix_x4_t(v0, v1, v2, v3,
                              fragment(tile.v[at], d * 16 + (lane & 15), n * 8 + (lane >> 4) * 8));
                mma_f16_acc16(sum[0][0], sum[0][1], share[2 * d][0], share[2 * d][1],
                              share[2 * d + 1][0], share[2 * d + 1][1], v0, v1);
                mma_f16_acc16(sum[1][0], sum[1][1], share[2 * d][0], share[2 * d][1],
                              share[2 * d + 1][0], share[2 * d + 1][1], v2, v3);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { // tile n + i / 2, row i % 2
                const float2 part = halves(sum[i >> 1][i & 1]);
                o[n + (i >> 1)][2 * (i & 1)] += part.x;
                o[n + (i >> 1)][2 * (i & 1) + 1] += part.y;
            }
        }
        if constexpr (!Ring) {
            __syncthreads();
            if (more) {
                load(tile.v[0], p.v, key0 + kKeys);
            } else {
                cp_commit();
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        if (!has[e]) { continue; }
        auto* to         = reinterpret_cast<unsigned*>(p.out + head_row(row[e]) * kDim);
        const float part = 1.0F / z[e];
#pragma unroll
        for (int n = 0; n < kDim / 8; ++n) {
            to[n * 4 + t] = pack_bf16x2(o[n][2 * e] * part, o[n][2 * e + 1] * part);
        }
    }
}

}
void trial(int token,int batch,int splits,int length,int layout){
 constexpr int D=128,R=16,K=8,H=24,X=512;
 const int cols=token*batch;
 int window=layout==1?std::min(length,257):0;
 int pages=(length+63)/64,cap=window?window+token-1:layout==2?pages*batch*64:length;
 Buf<B> q(cols*H*D),r(cols*H*R),g(q.n),o(q.n),sink(cols*H),k(cap*K*D*(layout==2?1:batch)),v(k.n);
 Buf<int> pos(cols),idx(batch),table(pages*batch);
 Buf<float> bias(X*R),part(splits>1?cols*H*splits*130:1);
 auto qa=vals<B>(q.n),ra=vals<B>(r.n),ga=vals<B>(g.n,4.f),ka=vals<B>(k.n),va=vals<B>(v.n),sa=vals<B>(sink.n,1.f);
 auto ba=vals<float>(bias.n);
 auto pp=std::vector<int>(cols),ii=std::vector<int>(batch),tt=std::vector<int>(table.n);
 for(int j=0;j<cols;j++)pp[j]=length-token+j%token;
 for(int j=0;j<batch;j++)ii[j]=batch-1-j;
 for(int j=0;j<table.n;j++)tt[j]=int(table.n)-1-j;
 pos.up(pp);idx.up(ii);table.up(tt);bias.up(ba);
 q.up(qa);r.up(ra);g.up(ga);k.up(ka);v.up(va);sink.up(sa);
 const int wide=K*((3*token+127)/128)*batch;
 const int narrow=K*((3*token+63)/64)*batch;
 bool broad=wide>=sms||(token>64&&token<=128&&narrow>sms);
 bool ring=!broad&&narrow<=sms;
 for(int variant:{75,76,77,78}){
    auto launch_impl=[&](bool cand,bool configure){
       auto fire=[&](auto fn,auto a,int warps,int shared){
           if(configure){
              CK(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,shared));
              return;
           }
           a.q=q.p;a.k=k.p;a.v=v.p;a.r=r.p;a.sink=sink.p;a.out=o.p;
           a.bias=bias.p;a.positions=pos.p;
           a.kv={cap,int64_t(cap)*K*D,layout==2?table.p:nullptr,pages,idx.p,nullptr};
           a.q_heads=H;a.kv_heads=K;a.extent=window?window:X;a.window=window;a.tokens=token;
           const int tiles=(token*3+16*warps-1)/(16*warps);
           dim3 grid=cand&&variant==76?dim3(K,batch,tiles):dim3(K,tiles,batch);
           fn<<<grid,warps*32,shared,s>>>(a);
       };
#define FIRE(ns,W,R) fire(ns::inkling2_prompt_kernel<3,W,R>,ns::Inkling2PromptArgs{},W,sizeof(ns::PromptTile<3,W,R>))
#define TRY(ns) if(broad)FIRE(ns,8,true);else if(ring)FIRE(ns,4,true);else FIRE(ns,4,false)
       if(cand&&variant==75){TRY(v75);}else
       if(cand&&variant==76){TRY(v76);}else
       if(cand&&variant==77){TRY(v77);}else
       if(cand&&variant==78){TRY(v78);}else
       {TRY(master);}
#undef TRY

#undef FIRE
    };
    launch_impl(false,true);launch_impl(true,true);
    auto launch=[&](bool cand){launch_impl(cand,false);};
 std::vector<B> out;
 std::vector<float> partial;
 check(launch,[&](bool cand){
   auto y=o.get();auto z=part.get();
   if(!cand){out=y;partial=z;}else{compare(y,out);compare(z,partial);}
   o.reset();part.reset();
 });
 // Independent checks on three rows including both ends and the last batch row.
 for(int i:{0,H*cols/2+2,H*cols-1}){
    int col=i/H,kv=(i%H)/3,p=pp[col],binding=ii[col/token];
    int low=window?std::max(0,p-window+1):0,span=(p-low+splits)/splits;
    for(int j=0;j<splits;j++){
       int start=low+j*span,end=std::min(p+1,start+span);
       double num[D]{},den=0,peak=-INFINITY;
       for(int t=start;t<end;t++){
         int slot=layout==2?tt[binding*pages+t/64]*64+t%64:t%cap;
         int key=((layout==2?0:binding)*K*cap+kv*cap+slot)*D;
         double w=0,b=0;
         for(int d=0;d<D;d++)w+=double(float(qa[i*D+d]))*float(ka[key+d]);
         if(p-t<(window?window:X))for(int d=0;d<R;d++)b+=double(float(ra[i*R+d]))*ba[(p-t)*R+d];
         double score=w/std::sqrt(double(D))+b;
         peak=std::max(peak,score);w=std::exp(score);den+=w;
         for(int d=0;d<D;d++)num[d]+=w*float(va[key+d]);
       }
       if(splits==1){
          den+=std::exp(double(float(sa[i])));
          for(int d=0;d<D;d++){
             double want=num[d]/den;
             if(variant==9)want/=1.+std::exp(-double(float(ga[i*D+d])));
             VALID(std::abs(want-float(out[i*D+d]))<.02*std::abs(want)+.0002);
          }
       }
    }
 }
 std::string name="v"+std::to_string(variant);
 bench(name.c_str(),token,batch,length,broad?8:ring?5:4,layout,token>1000?1:token>=128?3:6,launch);
 }
}
void run(){
 for(int layout:{0,1,2}) {
   for(int t:{32,64,98,128,165,251,512,777,1024,1537,2048,3061,4096}){
     for(int prior:{0,531})trial(t,1,1,t+prior,layout);
   }
   for(int t:{67,133,271,389,901})trial(t,2,1,t+139,layout);
 }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");inkl::run();CK(cudaStreamDestroy(s));return 0;}
