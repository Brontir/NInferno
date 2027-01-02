#include "bench.h"
#include <cuda_fp8.h>
#include <math_constants.h>
namespace da {
#define NINFERNO_FMA_MMA 0
#define NINFERNO_SM75_MMA 0
#define NINFERNO_HAS_CP_ASYNC 1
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

constexpr int kDim=128;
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
__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                         unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
#if NINFERNO_FMA_MMA
    mma_fma_store(c0, c1, c2, c3,
                  mma_bf16_fma_call(make_float4(c0, c1, c2, c3), make_uint4(a0, a1, a2, a3),
                                    make_uint2(b0, b1)));
#elif NINFERNO_SM75_MMA
    mma_f16(c0, c1, c2, c3, bf16x2_to_f16x2(a0), bf16x2_to_f16x2(a1), bf16x2_to_f16x2(a2),
            bf16x2_to_f16x2(a3), bf16x2_to_f16x2(b0), bf16x2_to_f16x2(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
#if NINFERNO_FMA_MMA
    r0 = ldmatrix_fma(addr, 0);
    r1 = ldmatrix_fma(addr, 1);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
#endif
}
template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
constexpr int kAttnDim        = 256;
constexpr int kAttnThreads    = 128;           // four warps: a quarter of the keys, then of D
constexpr int kAttnMaxHeads   = 16;            // the query heads: one m16 tile
constexpr int kAttnTile       = 32;            // keys a tile
constexpr int kAttnStride     = kAttnDim + 8;  // BF16 a staged row: 132 words, conflict-free
constexpr int kAttnPStride    = kAttnTile + 8; // BF16 a row of P: 20 words, conflict-free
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

template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}
__device__ __forceinline__ void ldmatrix_x2_t(unsigned& r0, unsigned& r1, unsigned addr) {
#if NINFERNO_FMA_MMA
    r0 = ldmatrix_t_fma(addr, 0);
    r1 = ldmatrix_t_fma(addr, 1);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
#endif
}
__device__ __forceinline__ __half2 e4m3x2_to_half2_bits(unsigned pair) {
    const unsigned spread = __byte_perm(pair, 0u, 0x1404u); // high code << 24 | low code << 8
    const unsigned bits   = (spread & 0x80008000u) | ((spread >> 1) & 0x3f803f80u);
    return __hmul2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(256.0f));
}

// The conversion this architecture takes: the hardware's from sm_89, else the bit form.
__device__ __forceinline__ __half2 e4m3x2_to_half2(unsigned pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __half2(
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair & 0xffffu), __NV_E4M3));
#else
    return e4m3x2_to_half2_bits(pair);
#endif
}

__device__ __forceinline__ float e4m3_to_float(unsigned code) {
    return __low2float(e4m3x2_to_half2(code & 0xffu));
}


#if defined(__CUDA_ARCH__) && __CUDA_ARCH__<890
constexpr bool kGemma4RowInt8=true;
#else
constexpr bool kGemma4RowInt8=false;
#endif
__device__ __forceinline__ void gemma4_codes4(unsigned w, float2& a, float2& b) {
    if constexpr (kGemma4RowInt8) {
        a = make_float2(static_cast<float>(static_cast<signed char>(w & 0xffu)),
                        static_cast<float>(static_cast<signed char>((w >> 8) & 0xffu)));
        b = make_float2(static_cast<float>(static_cast<signed char>((w >> 16) & 0xffu)),
                        static_cast<float>(static_cast<signed char>(w >> 24)));
    } else {
        a = __half22float2(e4m3x2_to_half2(w & 0xffffu));
        b = __half22float2(e4m3x2_to_half2(w >> 16));
    }
}

// Four codes (one 32-bit word) times the row scale, as two BF16 pairs.
__device__ __forceinline__ uint2 gemma4_fp8x4_to_bf16(unsigned w, float scale) {
    float2 a, b;
    gemma4_codes4(w, a, b);
    const __nv_bfloat162 p = __floats2bfloat162_rn(a.x * scale, a.y * scale);
    const __nv_bfloat162 q = __floats2bfloat162_rn(b.x * scale, b.y * scale);
    return make_uint2(*reinterpret_cast<const unsigned*>(&p), *reinterpret_cast<const unsigned*>(&q));
}

// Four codes of two key pairs, (lo.x, lo.y) for the low two and (hi.x, hi.y) for the high two,
// widened as gemma4_fp8x4_to_bf16 widens a row (scale * code, rounded to BF16) with each key's
// scale.
__device__ __forceinline__ uint2 gemma4_fp8x4_to_bf16_keys(unsigned w, float2 lo, float2 hi) {
    float2 a, b;
    gemma4_codes4(w, a, b);
    const __nv_bfloat162 p = __floats2bfloat162_rn(a.x * lo.x, a.y * lo.y);
    const __nv_bfloat162 q = __floats2bfloat162_rn(b.x * hi.x, b.y * hi.y);
    return make_uint2(*reinterpret_cast<const unsigned*>(&p),
                      *reinterpret_cast<const unsigned*>(&q));
}

// Synchronous BF16 gather on targets without async copy.
__device__ __forceinline__ uint4 load_bf16_row8(const void* plane, const Gemma4KvAddress& a,
                                                int binding, int p, int lane) {
    const auto row = gemma4_kv_plane_offset(a, binding) +
                     static_cast<std::int64_t>(gemma4_kv_slot(a, binding, p)) * kAttnDim;
    return load_vec<uint4>(static_cast<const __nv_bfloat16*>(plane) + row + lane * 8);
}

// A part of one column a block (grid (splits, T)), four warps, the column's query heads as one
// m16 tile (rows past `heads` zero): per tile of kAttnTile selected keys (keys and values staged
// as BF16), warp w scores keys 8w..8w+7 on tensor cores (m16n8k16 BF16, FP32 sums), a warp per
// four heads runs the online softmax in FP32, and warp w adds P x V (P rounded to BF16) for
// dimensions 64w..64w+63. One part: the output; more: each part's max, sum and unnormalised
// output into `partial` ([T, splits] records of heads x (2 + D) floats), merged by combine_kernel.
template <bool Fp8, bool FullRows>
__global__ __launch_bounds__(kAttnThreads) void sparse_attention_kernel(
    const __nv_bfloat16* q, int heads, int width, Gemma4KvAddress a, const void* k, const void* v,
    const float* k_scale, const float* v_scale, const std::int32_t* indices,
    const std::int32_t* counts, int top_k, float scale, __nv_bfloat16* out, float* partial) {
    __shared__ __align__(16) __nv_bfloat16 sk[kAttnTile * kAttnStride];
    __shared__ __align__(16) __nv_bfloat16 sv[kAttnTile * kAttnStride];
    __shared__ __align__(16) __nv_bfloat16 sp[kAttnMaxHeads * kAttnPStride];
    __shared__ float ss[kAttnMaxHeads][kAttnTile + 1];
    __shared__ float sm[kAttnMaxHeads], sl[kAttnMaxHeads], salpha[kAttnMaxHeads];
    const int t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int splits = gridDim.x, part = blockIdx.x;
    const int b     = t / width;
    const int count = counts[t];
    // The part's keys: [begin, end) of the set, whole tiles.
    const int per           = (count + splits * kAttnTile - 1) / (splits * kAttnTile) * kAttnTile;
    const int begin         = min(count, part * per);
    const int n             = min(count, begin + per);
    const int binding       = gemma4_kv_binding(a, b);
    const std::int32_t* set = indices + static_cast<std::int64_t>(t) * top_k;
    // The queries' A fragments for the 16 steps of K = 256, held for every tile.
    const __nv_bfloat16* qt = q + static_cast<std::int64_t>(t) * heads * kAttnDim;
    const auto qword        = [&](int h, int d) {
        return h < heads ? *reinterpret_cast<const unsigned*>(qt + h * kAttnDim + d) : 0U;
    };
    unsigned qa[kAttnDim / 16][4];
#pragma unroll
    for (int s = 0; s < kAttnDim / 16; ++s) {
        const int d = s * 16 + 2 * t4;
        qa[s][0]    = qword(g, d);
        qa[s][1]    = qword(g + 8, d);
        qa[s][2]    = qword(g, d + 8);
        qa[s][3]    = qword(g + 8, d + 8);
    }
    // When the fourth warp group is used, all rows fit in four
    // independent register pairs per warp. Padded rows are discarded.
    constexpr int kRows = kAttnMaxHeads / (kAttnThreads / 32);
    float maxima[kRows], totals[kRows];
    if constexpr (FullRows) {
#pragma unroll
        for (int i = 0; i < kRows; i++) {
            maxima[i] = -INFINITY;
            totals[i] = 0.f;
        }
    } else {
        for (int i = tid; i < kAttnMaxHeads * kAttnPStride; i += kAttnThreads) {
            sp[i] = __float2bfloat16(0.0F); // the rows past `heads` stay zero
        }
        if (tid < kAttnMaxHeads) {
            sm[tid]     = -INFINITY;
            sl[tid]     = 0.0F;
            salpha[tid] = 1.0F;
        }
    }
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0F;
    // In BF16, let each warp load exactly the K rows it scores and the V columns it
    // multiplies. It can then reuse each plane after its own last read, with only the
    // two CTA exchanges for scores and probabilities left.
    static_assert(kAttnTile == 32 && kAttnDim == 256 && kAttnThreads == 128);
    constexpr bool Pipeline = !Fp8 && NINFERNO_HAS_CP_ASYNC;
    const auto slot_of      = [&](int from) {
        return lane < n - from ? gemma4_kv_slot(a, binding, set[from + lane]) : 0;
    };
    const auto gather = [&](bool values, int slot, int live) {
        const auto start = gemma4_kv_plane_offset(a, binding);
        // K takes a whole row at once. For V, four groups of eight lanes each
        // read this warp's 64 columns in one row.
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r       = values ? i * 4 + (lane >> 3) : warp * 8 + i;
            const int d       = values ? warp * 64 + (lane & 7) * 8 : lane * 8;
            const int address = __shfl_sync(0xffffffffu, slot, r);
            const auto idx    = start + static_cast<std::int64_t>(address) * kAttnDim + d;
            cp_async_zfill<16>((values ? sv : sk) + r * kAttnStride + d,
                               static_cast<const __nv_bfloat16*>(values ? v : k) + idx,
                               r < live ? 16 : 0);
        }
        cp_commit();
    };
    int next_slot = 0;
    if constexpr (Pipeline) {
        if (begin < n) {
            next_slot = slot_of(begin);
            gather(false, next_slot, n - begin);
        }
    }
    for (int base = begin; base < n; base += kAttnTile) {
        const int tile = min(kAttnTile, n - base);
        if constexpr (Pipeline) {
            __syncwarp(); // the previous V has been read
            gather(true, next_slot, tile);
            next_slot = slot_of(base + kAttnTile);
            cp_wait<1>(); // K is ready while V travels
            __syncwarp();
        } else {
            __syncthreads(); // the previous tile's keys, values and P are read
            if constexpr (!Fp8) {
                // The tile's keys and values: a warp a row at a time (32 lanes x 8 values).
                for (int r = warp; r < kAttnTile; r += kAttnThreads / 32) {
                    uint4 kp = make_uint4(0, 0, 0, 0), vp = make_uint4(0, 0, 0, 0);
                    if (r < tile) {
                        const int p = set[base + r];
                        kp          = load_bf16_row8(k, a, binding, p, lane);
                        vp          = load_bf16_row8(v, a, binding, p, lane);
                    }
                    *reinterpret_cast<uint4*>(sk + r * kAttnStride + lane * 8) = kp;
                    *reinterpret_cast<uint4*>(sv + r * kAttnStride + lane * 8) = vp;
                }
            } else {
                // Resolve all 32 slot addresses together, one key per lane.
                const int pos    = lane < tile ? set[base + lane] : 0;
                const int own    = lane < tile ? gemma4_kv_slot(a, binding, pos) : 0;
                const auto start = gemma4_kv_plane_offset(a, binding);
#pragma unroll
                for (int r = warp; r < kAttnTile; r += kAttnThreads / 32) {
                    uint4 kp = make_uint4(0, 0, 0, 0), vp = make_uint4(0, 0, 0, 0);
                    const int slot = __shfl_sync(0xffffffffu, own, r);
                    const auto idx = start + static_cast<std::int64_t>(slot) * kAttnDim + lane * 8;
                    if (r < tile) {
                        const auto widen = [&](const void* plane, const float* scales) {
                            const auto codes = static_cast<const std::uint8_t*>(plane);
                            const uint2 w    = load_vec<uint2>(codes + idx);
                            const float sc   = scales[start / kAttnDim + slot];
                            const uint2 lo   = gemma4_fp8x4_to_bf16(w.x, sc),
                                        hi   = gemma4_fp8x4_to_bf16(w.y, sc);
                            return make_uint4(lo.x, lo.y, hi.x, hi.y);
                        };
                        kp = widen(k, k_scale);
                        vp = widen(v, v_scale);
                    }
                    store_vec(sk + r * kAttnStride + lane * 8, kp);
                    store_vec(sv + r * kAttnStride + lane * 8, vp);
                }
            }
            __syncthreads();
        }
        // Logits of keys 8w..8w+7 for the 16 heads.
        {
            float c0 = 0.0F, c1 = 0.0F, c2 = 0.0F, c3 = 0.0F;
            const __nv_bfloat16* kr = sk + (warp * 8 + g) * kAttnStride + 2 * t4;
#pragma unroll
            for (int s = 0; s < kAttnDim / 16; ++s) {
                const unsigned b0 = *reinterpret_cast<const unsigned*>(kr + s * 16);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(kr + s * 16 + 8);
                mma_bf16(c0, c1, c2, c3, qa[s][0], qa[s][1], qa[s][2], qa[s][3], b0, b1);
            }
            const int key      = warp * 8 + 2 * t4;
            ss[g][key]         = c0;
            ss[g][key + 1]     = c1;
            ss[g + 8][key]     = c2;
            ss[g + 8][key + 1] = c3;
        }
        if constexpr (Pipeline) {
            __syncwarp(); // the current K has been read
            if (n - base > kAttnTile) { gather(false, next_slot, n - base - kAttnTile); }
        }
        __syncthreads();
        if constexpr (FullRows) {
            // A warp owns four heads, with one recurrent pair per head.
#pragma unroll
            for (int i = 0; i < kRows; i++) {
                const int h                 = warp + i * (kAttnThreads / 32);
                const float x               = lane < tile ? ss[h][lane] * scale : -INFINITY;
                const float m_new           = fmaxf(maxima[i], warp_max(x));
                const float p               = lane < tile ? __expf(x - m_new) : 0.0F;
                const float alpha           = __expf(maxima[i] - m_new);
                totals[i]                   = totals[i] * alpha + warp_sum(p);
                maxima[i]                   = m_new;
                sp[h * kAttnPStride + lane] = __float2bfloat16(p);
                if (lane == 0) salpha[h] = alpha;
            }
        } else {
            // Online softmax a head at a time (a warp a head, a lane a key).
            for (int h = warp; h < heads; h += kAttnThreads / 32) {
                const float x = lane < tile ? ss[h][lane] * scale : -INFINITY;
                float mx      = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFU, mx, o));
            const float m_new           = fmaxf(sm[h], mx);
            const float p               = lane < tile ? __expf(x - m_new) : 0.0F;
            const float sum             = warp_sum(p);
            sp[h * kAttnPStride + lane] = __float2bfloat16(p);
            if (lane == 0) {
                const float alpha = __expf(sm[h] - m_new);
                salpha[h]         = alpha;
                sl[h]             = sl[h] * alpha + sum;
                sm[h]             = m_new;
            }
            }
        }
        if constexpr (Pipeline) {
            // Finish V. The following K, when present, stays in flight through PV.
            if (n - base > kAttnTile) {
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();
        // P x V for dimensions 64w..64w+63 (eight n-tiles, two steps of K = 32 keys).
        const float alpha0 = salpha[g], alpha1 = salpha[g + 8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i][0] *= alpha0;
            acc[i][1] *= alpha0;
            acc[i][2] *= alpha1;
            acc[i][3] *= alpha1;
        }
#pragma unroll
        for (int s = 0; s < kAttnTile / 16; ++s) {
            const __nv_bfloat16* pr = sp + g * kAttnPStride + s * 16 + 2 * t4;
            const unsigned a0       = *reinterpret_cast<const unsigned*>(pr);
            const unsigned a1       = *reinterpret_cast<const unsigned*>(pr + 8 * kAttnPStride);
            const unsigned a2       = *reinterpret_cast<const unsigned*>(pr + 8);
            const unsigned a3       = *reinterpret_cast<const unsigned*>(pr + 8 * kAttnPStride + 8);
            const unsigned row      = static_cast<unsigned>(
                __cvta_generic_to_shared(sv + (s * 16 + (lane & 15)) * kAttnStride + warp * 64));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned b0 = 0, b1 = 0;
                ldmatrix_x2_t(b0, b1, row + i * 8 * sizeof(__nv_bfloat16));
                mma_bf16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3, b0, b1);
            }
        }
    }
    if constexpr (FullRows) {
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < kRows; i++) {
                const int h = warp + i * (kAttnThreads / 32);
                sm[h]       = maxima[i];
                sl[h]       = totals[i];
            }
        }
    }
    __syncthreads(); // sm and sl final (also for a part with no keys)
    float* rec = splits == 1 ? nullptr
                             : partial + (static_cast<std::int64_t>(t) * splits + part) * heads *
                                             (2 + kAttnDim);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int h = g + half * 8;
        if (h >= heads) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d   = warp * 64 + i * 8 + 2 * t4;
            const float x = acc[i][half * 2], y = acc[i][half * 2 + 1];
            if (splits == 1) {
                const auto pair =
                    __floats2bfloat162_rn(n > 0 ? x / sl[h] : 0.f, n > 0 ? y / sl[h] : 0.f);
                auto* dst = out + (static_cast<std::int64_t>(t) * heads + h) * kAttnDim + d;
                if ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0) {
                    store_vec(dst, pair);
                } else {
                    dst[0] = pair.x;
                    dst[1] = pair.y;
                }
            } else {
                store_vec(rec + h * (2 + kAttnDim) + 2 + d, make_float2(x, y));
            }
        }
    }
    if (splits > 1 && tid < heads) {
        rec[tid * (2 + kAttnDim)]     = sm[tid]; // -inf for an empty part
        rec[tid * (2 + kAttnDim) + 1] = sl[tid];
    }
}

// Multi-head calls give each head its own block along Y. A single
// head keeps the original loop and its one-dimensional grid.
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

// Multiple heads at intermediate query widths. Each pair of output
// features can issue all of its loads before the coefficient chain.
// The producer writes a full pair even for an empty split. Suppress
// its arithmetic here, retaining the merge order of combine_kernel.
template <int Max>
__global__ __launch_bounds__(128) void combine_local_kernel(const float* partial, int splits,
                                                            int heads, __nv_bfloat16* out) {
    constexpr int pairs = (kAttnDim + 2) / 2;
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const auto* row =
        reinterpret_cast<const float2*>(partial) + (std::int64_t(t) * splits * heads + h) * pairs;
    float2 stats[Max], vals[Max];
    float m = -INFINITY;
#pragma unroll
    for (int r = 0; r < Max; ++r) {
        if (r < splits) {
            stats[r] = row[r * heads * pairs];
            vals[r]  = row[r * heads * pairs + 1 + d];
            m        = fmaxf(m, stats[r].x);
        }
    }
    float l = 0.f, x = 0.f, y = 0.f;
#pragma unroll
    for (int r = 0; r < Max; ++r) {
        if (r < splits && stats[r].x != -INFINITY) {
            const float w = __expf(stats[r].x - m);
            l += stats[r].y * w;
            x += vals[r].x * w;
            y += vals[r].y * w;
        }
    }
    auto* dst = out + (std::int64_t(t) * heads + h) * kAttnDim + 2 * d;
    dst[0]    = __float2bfloat16(l > 0 ? x / l : 0.f);
    dst[1]    = __float2bfloat16(l > 0 ? y / l : 0.f);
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

template <bool Fp8, bool FullRows, bool Packed = false>
__global__ __launch_bounds__(kAttnThreads) void packed_sparse_attention_kernel(
    const __nv_bfloat16* q, int heads, int width, Gemma4KvAddress a, const void* k, const void* v,
    const float* k_scale, const float* v_scale, const std::int32_t* indices,
    const std::int32_t* counts, int top_k, float scale, __nv_bfloat16* out, float* partial) {
    static_assert(!Packed || Fp8);
    using Elem          = std::conditional_t<Packed, std::uint8_t, __nv_bfloat16>;
    constexpr int Pitch = Packed ? kAttnDim + 16 : kAttnStride;
    __shared__ __align__(16) Elem sk[kAttnTile * Pitch], sv[kAttnTile * Pitch];
    __shared__ __align__(16) __nv_bfloat16 sp[kAttnMaxHeads * kAttnPStride];
    __shared__ float ss[kAttnMaxHeads][kAttnTile + 1];
    __shared__ float sm[kAttnMaxHeads], sl[kAttnMaxHeads], salpha[kAttnMaxHeads];
    const int t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int splits = gridDim.x, part = blockIdx.x;
    const int b     = t / width;
    const int count = counts[t];
    // The part's keys: [begin, end) of the set, whole tiles.
    const int per           = (count + splits * kAttnTile - 1) / (splits * kAttnTile) * kAttnTile;
    const int begin         = min(count, part * per);
    const int n             = min(count, begin + per);
    const int binding       = gemma4_kv_binding(a, b);
    const std::int32_t* set = indices + static_cast<std::int64_t>(t) * top_k;
    // The queries' A fragments for the 16 steps of K = 256, held for every tile.
    const __nv_bfloat16* qt = q + static_cast<std::int64_t>(t) * heads * kAttnDim;
    const auto qword        = [&](int h, int d) {
        return h < heads ? *reinterpret_cast<const unsigned*>(qt + h * kAttnDim + d) : 0U;
    };
    unsigned qa[kAttnDim / 16][4];
#pragma unroll
    for (int s = 0; s < kAttnDim / 16; ++s) {
        const int d = s * 16 + 2 * t4;
        qa[s][0]    = qword(g, d);
        qa[s][1]    = qword(g + 8, d);
        qa[s][2]    = qword(g, d + 8);
        qa[s][3]    = qword(g + 8, d + 8);
    }
    // When the fourth warp group is used, all rows fit in four
    // independent register pairs per warp. Padded rows are discarded.
    constexpr int kRows = kAttnMaxHeads / (kAttnThreads / 32);
    float maxima[kRows], totals[kRows];
    if constexpr (FullRows) {
#pragma unroll
        for (int i = 0; i < kRows; i++) {
            maxima[i] = -INFINITY;
            totals[i] = 0.f;
        }
    } else {
        for (int i = tid; i < kAttnMaxHeads * kAttnPStride; i += kAttnThreads) {
            sp[i] = __float2bfloat16(0.0F); // the rows past `heads` stay zero
        }
        if (tid < kAttnMaxHeads) {
            sm[tid]     = -INFINITY;
            sl[tid]     = 0.0F;
            salpha[tid] = 1.0F;
        }
    }
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0F;
    // In BF16 or a packed row gather, let each warp load exactly the K rows it scores and the V
    // columns it multiplies. It can then reuse each plane after its own last read, with only the
    // two CTA exchanges for scores and probabilities left.
    static_assert(kAttnTile == 32 && kAttnDim == 256 && kAttnThreads == 128);
    constexpr bool Pipeline = (!Fp8 || Packed) && NINFERNO_HAS_CP_ASYNC;
    const auto slot_of      = [&](int from) {
        return lane < n - from ? gemma4_kv_slot(a, binding, set[from + lane]) : 0;
    };
    const auto gather = [&](bool values, int slot, int live) {
        const auto start = gemma4_kv_plane_offset(a, binding);
        if constexpr (Packed) {
            // Two rows per K instruction, eight rows of this warp's slice for V.
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int r          = values ? 8 * i + (lane >> 2) : 8 * warp + 2 * i + (lane >> 4);
                int d          = values ? 64 * warp + 16 * (lane & 3) : 16 * (lane & 15);
                int id         = __shfl_sync(0xffffffffU, slot, r);
                const auto idx = start + std::int64_t(id) * kAttnDim + d;
                cp_async_zfill<16>((values ? sv : sk) + r * Pitch + d,
                                   static_cast<const std::uint8_t*>(values ? v : k) + idx,
                                   r < live ? 16 : 0);
            }
        } else {
            // K takes a whole row at once. For V, four groups of eight lanes each
            // read this warp's 64 columns in one row.
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r       = values ? i * 4 + (lane >> 3) : warp * 8 + i;
                const int d       = values ? warp * 64 + (lane & 7) * 8 : lane * 8;
                const int address = __shfl_sync(0xffffffffu, slot, r);
                const auto idx    = start + static_cast<std::int64_t>(address) * kAttnDim + d;
                cp_async_zfill<16>((values ? sv : sk) + r * kAttnStride + d,
                                   static_cast<const __nv_bfloat16*>(values ? v : k) + idx,
                                   r < live ? 16 : 0);
            }
        }
        cp_commit();
    };
    int next_slot = 0;
    if constexpr (Pipeline) {
        if (begin < n) {
            next_slot = slot_of(begin);
            gather(false, next_slot, n - begin);
        }
    }
    for (int base = begin; base < n; base += kAttnTile) {
        const int tile = min(kAttnTile, n - base);
        float k_self = 0.f, v_self = 0.f;
        if constexpr (Packed) {
            // Lane i owns both scales for key i, also for the transposed value reads.
            const auto idx = gemma4_kv_plane_offset(a, binding) / kAttnDim + next_slot;
            if (lane < tile) {
                k_self = k_scale[idx];
                v_self = v_scale[idx];
            }
        }
        if constexpr (Pipeline) {
            __syncwarp(); // the previous V has been read
            gather(true, next_slot, tile);
            next_slot = slot_of(base + kAttnTile);
            cp_wait<1>(); // K is ready while V travels
            __syncwarp();
        } else {
            __syncthreads(); // the previous tile's keys, values and P are read
            if constexpr (!Fp8) {
                // The tile's keys and values: a warp a row at a time (32 lanes x 8 values).
                for (int r = warp; r < kAttnTile; r += kAttnThreads / 32) {
                    uint4 kp = make_uint4(0, 0, 0, 0), vp = make_uint4(0, 0, 0, 0);
                    if (r < tile) {
                        const int p = set[base + r];
                        kp          = load_bf16_row8(k, a, binding, p, lane);
                        vp          = load_bf16_row8(v, a, binding, p, lane);
                    }
                    *reinterpret_cast<uint4*>(sk + r * kAttnStride + lane * 8) = kp;
                    *reinterpret_cast<uint4*>(sv + r * kAttnStride + lane * 8) = vp;
                }
            } else {
                // Resolve all 32 slot addresses together, one key per lane.
                const int pos    = lane < tile ? set[base + lane] : 0;
                const int own    = lane < tile ? gemma4_kv_slot(a, binding, pos) : 0;
                const auto start = gemma4_kv_plane_offset(a, binding);
#pragma unroll
                for (int r = warp; r < kAttnTile; r += kAttnThreads / 32) {
                    uint4 kp = make_uint4(0, 0, 0, 0), vp = make_uint4(0, 0, 0, 0);
                    const int slot = __shfl_sync(0xffffffffu, own, r);
                    const auto idx = start + static_cast<std::int64_t>(slot) * kAttnDim + lane * 8;
                    if (r < tile) {
                        const auto widen = [&](const void* plane, const float* scales) {
                            const auto codes = static_cast<const std::uint8_t*>(plane);
                            const uint2 w    = load_vec<uint2>(codes + idx);
                            const float sc   = scales[start / kAttnDim + slot];
                            const uint2 lo   = gemma4_fp8x4_to_bf16(w.x, sc),
                                        hi   = gemma4_fp8x4_to_bf16(w.y, sc);
                            return make_uint4(lo.x, lo.y, hi.x, hi.y);
                        };
                        kp = widen(k, k_scale);
                        vp = widen(v, v_scale);
                    }
                    store_vec(sk + r * kAttnStride + lane * 8, kp);
                    store_vec(sv + r * kAttnStride + lane * 8, vp);
                }
            }
            __syncthreads();
        }
        // Logits of keys 8w..8w+7 for the 16 heads.
        {
            float c0 = 0.0F, c1 = 0.0F, c2 = 0.0F, c3 = 0.0F;
            if constexpr (Packed) {
                const auto* kr = sk + (warp * 8 + g) * Pitch + 2 * t4;
                const float sc = __shfl_sync(0xffffffffU, k_self, warp * 8 + g);
#pragma unroll
                for (int s = 0; s < kAttnDim / 16; s++) {
                    const unsigned key =
                        unsigned(load_vec<unsigned short>(kr + s * 16)) |
                        (unsigned(load_vec<unsigned short>(kr + s * 16 + 8)) << 16);
                    const uint2 b0 = gemma4_fp8x4_to_bf16(key, sc);
                    mma_bf16(c0, c1, c2, c3, qa[s][0], qa[s][1], qa[s][2], qa[s][3], b0.x, b0.y);
                }
            } else {
                const __nv_bfloat16* kr = sk + (warp * 8 + g) * kAttnStride + 2 * t4;
#pragma unroll
            for (int s = 0; s < kAttnDim / 16; ++s) {
                const unsigned b0 = *reinterpret_cast<const unsigned*>(kr + s * 16);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(kr + s * 16 + 8);
                mma_bf16(c0, c1, c2, c3, qa[s][0], qa[s][1], qa[s][2], qa[s][3], b0, b1);
            }
            }
            const int key      = warp * 8 + 2 * t4;
            ss[g][key]         = c0;
            ss[g][key + 1]     = c1;
            ss[g + 8][key]     = c2;
            ss[g + 8][key + 1] = c3;
        }
        if constexpr (Pipeline) {
            __syncwarp(); // the current K has been read
            if (n - base > kAttnTile) { gather(false, next_slot, n - base - kAttnTile); }
        }
        __syncthreads();
        if constexpr (FullRows) {
            // A warp owns four heads, with one recurrent pair per head.
#pragma unroll
            for (int i = 0; i < kRows; i++) {
                const int h                 = warp + i * (kAttnThreads / 32);
                const float x               = lane < tile ? ss[h][lane] * scale : -INFINITY;
                const float m_new           = fmaxf(maxima[i], warp_max(x));
                const float p               = lane < tile ? __expf(x - m_new) : 0.0F;
                const float alpha           = __expf(maxima[i] - m_new);
                totals[i]                   = totals[i] * alpha + warp_sum(p);
                maxima[i]                   = m_new;
                sp[h * kAttnPStride + lane] = __float2bfloat16(p);
                if (lane == 0) salpha[h] = alpha;
            }
        } else {
            // Online softmax a head at a time (a warp a head, a lane a key).
            for (int h = warp; h < heads; h += kAttnThreads / 32) {
                const float x = lane < tile ? ss[h][lane] * scale : -INFINITY;
                float mx      = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFU, mx, o));
            const float m_new           = fmaxf(sm[h], mx);
            const float p               = lane < tile ? __expf(x - m_new) : 0.0F;
            const float sum             = warp_sum(p);
            sp[h * kAttnPStride + lane] = __float2bfloat16(p);
            if (lane == 0) {
                const float alpha = __expf(sm[h] - m_new);
                salpha[h]         = alpha;
                sl[h]             = sl[h] * alpha + sum;
                sm[h]             = m_new;
            }
            }
        }
        if constexpr (Pipeline) {
            // Finish V. The following K, when present, stays in flight through PV.
            if (n - base > kAttnTile) {
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();
        // P x V for dimensions 64w..64w+63 (eight n-tiles, two steps of K = 32 keys).
        const float alpha0 = salpha[g], alpha1 = salpha[g + 8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i][0] *= alpha0;
            acc[i][1] *= alpha0;
            acc[i][2] *= alpha1;
            acc[i][3] *= alpha1;
        }
#pragma unroll
        for (int s = 0; s < kAttnTile / 16; ++s) {
            const __nv_bfloat16* pr = sp + g * kAttnPStride + s * 16 + 2 * t4;
            const unsigned a0       = *reinterpret_cast<const unsigned*>(pr);
            const unsigned a1       = *reinterpret_cast<const unsigned*>(pr + 8 * kAttnPStride);
            const unsigned a2       = *reinterpret_cast<const unsigned*>(pr + 8);
            const unsigned a3       = *reinterpret_cast<const unsigned*>(pr + 8 * kAttnPStride + 8);
            if constexpr (Packed) {
                // The transpose groups two adjacent features per element. MMA tiles
                // alternate even and odd columns, restored at the paired stores.
                const unsigned row     = smem_addr(sv + (s * 16 + (lane & 15)) * Pitch + warp * 64);
                const int pos          = s * 16 + 2 * t4;
                const auto low_scales  = make_float2(__shfl_sync(0xffffffffU, v_self, pos),
                                                     __shfl_sync(0xffffffffU, v_self, pos + 1));
                const auto high_scales = make_float2(__shfl_sync(0xffffffffU, v_self, pos + 8),
                                                     __shfl_sync(0xffffffffU, v_self, pos + 9));
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    unsigned lo, hi;
                    ldmatrix_x2_t(lo, hi, row + i * 8);
                    const auto even = gemma4_fp8x4_to_bf16_keys(__byte_perm(lo, hi, 0x6420),
                                                                low_scales, high_scales);
                    const auto odd  = gemma4_fp8x4_to_bf16_keys(__byte_perm(lo, hi, 0x7531),
                                                                low_scales, high_scales);
                    mma_bf16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3, even.x,
                             even.y);
                    mma_bf16(acc[i + 1][0], acc[i + 1][1], acc[i + 1][2], acc[i + 1][3], a0, a1, a2,
                             a3, odd.x, odd.y);
                }
            } else {
                const unsigned row = static_cast<unsigned>(__cvta_generic_to_shared(
                    sv + (s * 16 + (lane & 15)) * kAttnStride + warp * 64));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned b0 = 0, b1 = 0;
                ldmatrix_x2_t(b0, b1, row + i * 8 * sizeof(__nv_bfloat16));
                mma_bf16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3, b0, b1);
            }
            }
        }
    }
    if constexpr (FullRows) {
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < kRows; i++) {
                const int h = warp + i * (kAttnThreads / 32);
                sm[h]       = maxima[i];
                sl[h]       = totals[i];
            }
        }
    }
    __syncthreads(); // sm and sl final (also for a part with no keys)
    float* rec = splits == 1 ? nullptr
                             : partial + (static_cast<std::int64_t>(t) * splits + part) * heads *
                                             (2 + kAttnDim);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int h = g + half * 8;
        if (h >= heads) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // Pair adjacent even/odd features back into the original order.
            const int col  = Packed ? (i / 2) * 16 + 4 * t4 + 2 * (i & 1) : i * 8 + 2 * t4;
            const int d    = warp * 64 + col;
            const int pick = half * 2 + (Packed ? (i & 1) : 0);
            const float x  = acc[Packed ? (i & ~1) : i][pick],
                        y  = acc[Packed ? (i | 1) : i][pick + !Packed];
            if (splits == 1) {
                const auto pair =
                    __floats2bfloat162_rn(n > 0 ? x / sl[h] : 0.f, n > 0 ? y / sl[h] : 0.f);
                auto* dst = out + (static_cast<std::int64_t>(t) * heads + h) * kAttnDim + d;
                if ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0) {
                    store_vec(dst, pair);
                } else {
                    dst[0] = pair.x;
                    dst[1] = pair.y;
                }
            } else {
                store_vec(rec + h * (2 + kAttnDim) + 2 + d, make_float2(x, y));
            }
        }
    }
    if (splits > 1 && tid < heads) {
        rec[tid * (2 + kAttnDim)]     = sm[tid]; // -inf for an empty part
        rec[tid * (2 + kAttnDim) + 1] = sl[tid];
    }
}

static float raw_value(unsigned char x,bool isInt){
 if(isInt)return int(static_cast<signed char>(x));
 int exp=(x>>3)&15;
 return std::ldexp(float((x&7)+(exp?8:0)),std::max(1,exp)-10)*(x&128?-1:1);
}
void trial(int W,int H,int topK,int kind){
 const int batch=kind&1?2:1, T=W*batch;
 const int splits=std::clamp((2*sms+T-1)/T,1,16),pages=(topK*3+127)/64,cap=pages*64;
 const bool pg=kind!=0;const int extra=kind==3?8:0;
 cudaDeviceProp props{};CK(cudaGetDeviceProperties(&props,0));
 bool isInt=10*props.major+props.minor<89;
 Buf<B> q(size_t(T)*H*256),out(q.n);
 Buf<unsigned char> k(size_t(batch)*cap*256+extra),v(k.n);
 Buf<int> indices(T*topK),counts(T),tab(batch*pages),binding(batch);
 Buf<float> key_sc(batch*cap),val_sc(key_sc.n),rec(size_t(T)*H*splits*258);
 std::vector<unsigned char> key(k.n),val(k.n);
 std::vector<int> picks(indices.n,-1),n(T,topK),table(tab.n),img(batch);
 auto query=vals<B>(q.n,.65f);
 std::vector<float> ks(key_sc.n),vs(val_sc.n);
 for(auto* a:{&key,&val})for(auto& x:*a)x=isInt?int(rng()%255)-127:(rng()%121)+(rng()%2)*128;
 for(auto* a:{&ks,&vs})for(auto& x:*a)x=(.5f+(rng()&1023)/1024.f)*(isInt?.004f:.002f);
 for(int b=0;b<batch;b++)img[b]=batch-1-b;
 for(int i=0;i<tab.n;i++)table[i]=int(tab.n)-1-i;
 for(int t=0;t<T;t++){
   if(kind==1)n[t]=t%4==3?0:std::max(0,topK-(t%5)*7-1);
   for(int j=0;j<n[t];j++)picks[t*topK+j]=kind==2?j:2*j+rng()%2;
 }
 tab.up(table);indices.up(picks);counts.up(n);binding.up(img);q.up(query);k.up(key);v.up(val);key_sc.up(ks);val_sc.up(vs);
 Gemma4KvAddress a{pg?cap*batch:cap,cap*256,pg?tab.p:nullptr,pages,binding.p,nullptr};
 std::vector<B> reference;
 std::vector<float> records;
 auto launch=[&](bool cand){
   auto fn=H>12?sparse_attention_kernel<true,true>:sparse_attention_kernel<true,false>;
   if(cand&&topK>=512&&extra==0)fn=H>12?packed_sparse_attention_kernel<true,true,true>:packed_sparse_attention_kernel<true,false,true>;
   fn<<<dim3(splits,T),128,0,s>>>(q.p,H,W,a,k.p+extra,v.p+extra,key_sc.p,val_sc.p,indices.p,counts.p,topK,.0625f,out.p,rec.p);
 };
 check(launch,[&](bool cand){
    if(splits>1){
       auto r=rec.get();if(cand)compare(records,r);else records=r;
       dim3 grid(T,H);
       if(splits==16&&H>1)combine_sixteen_kernel<<<grid,128,0,s>>>(rec.p,H,out.p);
       else if(H>1&&splits<16){
           auto reducer=splits<=2?combine_local_kernel<2>:splits<=4?combine_local_kernel<4>:splits<=8?combine_local_kernel<8>:combine_local_kernel<15>;
           reducer<<<grid,128,0,s>>>(rec.p,splits,H,out.p);
       }else combine_kernel<false><<<grid,256,0,s>>>(rec.p,splits,H,out.p);
       CK(cudaGetLastError());CK(cudaStreamSynchronize(s));
    }
    auto y=out.get();if(cand)compare(reference,y);else reference=y;
    rec.reset();out.reset();
 });
 for(int t:{0,T/2,T-1})for(int h:{0,H/2,H-1}){
    int q0=(t*H+h)*256;
    double sum=0,z[256]{};
    for(int j=0;j<n[t];j++){
      int p=picks[t*topK+j],b=img[t/W];
      int slot=pg?table[b*pages+p/64]*64+p%64:b*cap+p;
      double dot=0;
      for(int d=0;d<256;d++){
         float y=float(B(ks[slot]*raw_value(key[extra+slot*256+d],isInt)));
         dot+=double(y)*float(query[q0+d]);
      }
      double e=std::exp(dot/16.);sum+=e;
      for(int d=0;d<256;d++)z[d]+=e*float(B(vs[slot]*raw_value(val[extra+slot*256+d],isInt)));
    }
    for(int d=0;d<256;d++){
       double want=sum?z[d]/sum:0.;
       VALID(std::abs(want-float(reference[q0+d]))<.001+.007*std::abs(want));
    }
 }
 bench("v26f",W,batch,H,topK,kind,T*topK>131072?3:8,launch);
}
void run(){
 for(int W:{2,6,37,173,358})for(int H:{1,9,13,16})for(int K:{321,771,2048})
  for(int kind:{0,1,2,3}){
    if((kind==3||K<512)&&(W!=6&&W!=173))continue;
    trial(W,H,K,kind);
  }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");da::run();CK(cudaStreamDestroy(s));return 0;}
