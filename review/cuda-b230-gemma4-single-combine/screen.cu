#include "bench.h"
#include <math_constants.h>
namespace gem {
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

template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}
__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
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
namespace detail{
struct Gemma4KvAddress {
    std::int32_t capacity        = 0; // rows of one head plane (a page pool: 64 * pages)
    std::int64_t image_elements  = 0; // slot storage: elements of one image, D * capacity * Hkv
    const std::int32_t* tables   = nullptr; // paged: I32 [pages_per_row, table rows]
    std::int32_t pages_per_row   = 0;
    const std::int32_t* bindings = nullptr; // per batch row: its table row or image; null: 0
    const std::int32_t* stored   = nullptr; // per batch row: tokens that write; null: all
};

}
namespace pdl {
__device__ __forceinline__ void trigger_dependents() {
#if __CUDA_ARCH__>=900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
__device__ __forceinline__ void wait_for_dependencies() {
#if __CUDA_ARCH__>=900
    cudaGridDependencySynchronize();
#endif
}
}
inline constexpr int kGemma4Slice=128;
template <int HeadDim, int Group, int SliceWidth = kGemma4Slice>
struct Gemma4Geometry {
    static constexpr int D     = HeadDim;
    static constexpr int G     = Group;      // 0: runtime group
    static constexpr int Width = SliceWidth; // the template's own argument (kernel-facts key)
    static constexpr int Slice = HeadDim < SliceWidth ? HeadDim : SliceWidth;
    static constexpr int WC    = HeadDim / Slice;
    // 128-column score partials: per warp column, and of the head (summed in index order).
    static constexpr int Sub   = Slice > kGemma4Slice ? Slice / kGemma4Slice : 1;
    static constexpr int Parts = WC * Sub;
    static constexpr bool Pow2 = G > 0 && (G & (G - 1)) == 0;
    static constexpr int GLog2 = G == 1 ? 0 : G == 2 ? 1 : G == 4 ? 2 : G == 8 ? 3 : 4;
    static_assert(G == 0 || (1 << GLog2) == G);
    static_assert(HeadDim % Slice == 0 && Slice % 64 == 0);
    static_assert(Sub == 1 || Slice % kGemma4Slice == 0);
};

// The GQA group of one call: a packed row's token (floor division, since a prefill row block that
// starts off the position grid begins below row 0) and its head within the group. A power-of-two
// group keeps its shifts and masks; the runtime group divides.
template <class Geo>
struct Gemma4Group {
    int runtime; // q_heads / kv_heads, used when Geo::G == 0

    __device__ __forceinline__ int size() const {
        if constexpr (Geo::G > 0) {
            return Geo::G;
        } else {
            return runtime;
        }
    }
    __device__ __forceinline__ int token(int row) const {
        if constexpr (Geo::Pow2) {
            return row >> Geo::GLog2;
        } else {
            const int g = size();
            return (row >= 0 ? row : row - (g - 1)) / g;
        }
    }
    __device__ __forceinline__ int member(int row) const {
        if constexpr (Geo::Pow2) {
            return row & (Geo::G - 1);
        } else {
            return row - token(row) * size();
        }
    }
};

struct Gemma4AttentionArgs {
    const __nv_bfloat16* q;
    const void* cache_k; // BF16, or FP8_E4M3FN codes with k_scale / v_scale
    const void* cache_v;
    const float* k_scale;
    const float* v_scale;
    const std::int32_t* positions;
    __nv_bfloat16* out;
    float* partial_acc;
    float* partial_m;
    float* partial_l;
    std::int32_t tokens;
    std::int32_t capacity;
    std::int32_t window;
    std::int32_t block;  // nonzero: Block mask, every row sees keys up to positions[T-1]
    std::int32_t splits; // decode: grid capacity of key chunks per KV head
    float scale_log2;
    std::int32_t q_heads;
    std::int32_t kv_heads;
    detail::Gemma4KvAddress kv; // where the binding of batch_row keeps its rows
    std::int32_t batch_row;
    // Optional per-query-head attention sink logits (FP32 [Hq], gpt-oss): exp(sink) joins every
    // row's softmax denominator and contributes no value.
    const float* sinks;
    // Chained prefill (gemma4_attention_kernel<..., Chain>), null otherwise; zeroed per launch.
    std::int32_t* chain_ticket; // units handed out so far
    std::int32_t* chain_flags;  // [Hkv * chain_blocks]: spans of the row block folded so far
    float4* chain_state;        // [Hkv * chain_blocks][(PVN + 1) * Threads]: the folded state
    std::int32_t chain_blocks;  // row blocks per KV head (the plain launch's grid.x)
    std::int32_t chain_spans;   // spans wanted per row block (a call with fewer keys takes fewer)
    // Decode: the columns' places in their text where some stand beside the chain, else null.
    const std::int32_t* places;
    // Prefill: the rows of the call's own positions where they lie apart from the cache's
    // (gemma4_attention's call_rows), slot storage of call_capacity rows, else null.
    const void* call_k;
    const void* call_v;
    const float* call_k_scale;
    const float* call_v_scale;
    std::int32_t call_capacity;
};

// Batch row b of a decode launch: its tokens' q, positions and out, its binding, and its own
// block of partials (rows_total rows of every split and KV head). Kept beside the arguments,
// never written into them: a kernel that assigns to its by-value argument struct copies it to
// the stack, and every read in the key loop then goes through local memory (184-byte frame,
// Gemma 4 31B decode C=4 several times slower).
struct Gemma4BatchRow {
    const __nv_bfloat16* q;
    const std::int32_t* positions;
    __nv_bfloat16* out;
    std::int32_t batch_row;
    float* partial_acc;
    float* partial_m;
    float* partial_l;
    const std::int32_t* places;
};

__device__ __forceinline__ Gemma4BatchRow gemma4_batch_row(const Gemma4AttentionArgs& args, int b,
                                                           int D) {
    const std::int64_t columns = static_cast<std::int64_t>(b) * args.tokens;
    const std::int64_t q_row   = columns * args.q_heads * D;
    const std::int64_t partial =
        static_cast<std::int64_t>(b) * args.splits * args.q_heads * args.tokens;
    return {args.q + q_row,
            args.positions + columns,
            args.out + q_row,
            args.batch_row + b,
            args.partial_acc + (args.partial_acc != nullptr ? partial * D : 0),
            args.partial_m + (args.partial_m != nullptr ? partial : 0),
            args.partial_l + (args.partial_l != nullptr ? partial : 0),
            args.places != nullptr ? args.places + columns : nullptr};
}

__device__ __forceinline__ void gemma4_split_range(int lo, int hi, int splits, int bc, int split,
                                                   int& begin, int& end, int& active) {
    const int len   = hi - lo;
    const int chunk = round_up(max(div_up(len, splits), 1), bc);
    active          = div_up(len, chunk);
    begin           = lo + split * chunk;
    end             = min(hi, begin + chunk);
}

// One past the call's last position, positions[T-1] + 1. A verify call pads a row with fewer
// drafts than its width by repeating its last real position, so the call ends there and not at
// positions[0] + T: at the end of the context that is past the binding's capacity, where a paged
// binding has no table entry (Gemma 4 26B MTP read a garbage page there).
__device__ __forceinline__ int gemma4_call_end(const std::int32_t* positions, int tokens) {
    return positions[tokens - 1] + 1;
}

__device__ __forceinline__ void gemma4_union_range(const std::int32_t* positions, int tokens,
                                                   int window, int& lo, int& hi) {
    const int p0 = positions[0];
    lo           = window > 0 ? max(0, p0 - window + 1) : 0;
    hi           = gemma4_call_end(positions, tokens);
}

namespace master {
inline constexpr int kGemma4CombineChains = 8;

// A form of the combine: the warps of a CTA, which share the chains, and the splits each of them
// loads in one round trip, four registers a split. A call takes the smallest form that holds its
// splits (gemma4_combine_form). Eight warps of 24 on every call took 248 registers, one CTA an SM:
// the 192 CTAs of a D = 256 layer at six tokens ran in two waves on the RTX 5090's 170 SMs, in
// three on the RTX 5070 Ti's 70, and twice as long beside another kernel.
//
// At 88 to 104 registers an SM holds four or five CTAs of four warps, and four beside a kernel that
// has a warp of up to 96 registers in each quarter of the SM. Fewer registers would shut the grid
// out there. An SM that runs another kernel takes a CTA only if the shared memory of as many CTAs
// as the registers allow on an SM, each with the 1 KB the device keeps of it, fits the SM's present
// split between shared memory and L1: 32 KB beside a kernel that uses none. Five CTAs of these fit,
// six (warps of nine splits in 80 registers) do not: 192 CTAs beside such a kernel on 5/8 of an RTX
// 5070 Ti's SMs took 3.80 us, all of them on the other 27 SMs, against 2.52; alone both 2.50. On
// GPUs before RTX 50 a kernel that does not fit waits until the other one has left the device.
//
// The last form covers the counts the decode plan makes on RTX 50 and RTX PRO 6000 cards (at most
// one D = 512 CTA per SM, so at most the SM count); more splits take extra round trips.
struct Gemma4CombineForm {
    int warps     = 0;
    int batch     = 0;
    int registers = 0; // at most

    [[nodiscard]] constexpr int splits() const { return warps * batch; }
};

inline constexpr Gemma4CombineForm kGemma4CombineForms[] = {
    // A compact merge carries the same eight chains on two warps. Four
    // feature vectors per warp suffice for the entire small grid.
    {2, 4, 80},
    {4, 12, 88},
    {4, 16, 104},
    {8, 16, 104},
    {8, 24, 128}};
inline constexpr int kGemma4CombineFormCount =
    static_cast<int>(sizeof(kGemma4CombineForms) / sizeof(kGemma4CombineForms[0]));
inline constexpr int kGemma4CombineMostSplits =
    kGemma4CombineForms[kGemma4CombineFormCount - 1].splits();

[[nodiscard]] constexpr int gemma4_combine_form(int splits) {
    int form = 0;
    while (form + 1 < kGemma4CombineFormCount && kGemma4CombineForms[form].splits() < splits) {
        ++form;
    }
    return form;
}

// A single token can see at most the window. Prove a one- or two-tile
// split stride from launch metadata alone, with no position read on the host.
template <int Bc>
constexpr bool gemma4_bounded_window(int splits, int tokens, int window) {
    return tokens == 1 && window > 0 && window <= static_cast<std::int64_t>(splits) * Bc * 2;
}

// The visible length is min(position + 1, window). A split owns
// ceil(ceil(length / Bc) / splits) tiles. The owner of the last key
// therefore has index last or last / 2 in the bounded case.
template <int Bc>
__host__ __device__ __forceinline__ int gemma4_bounded_count(int position, int window, int splits) {
    const unsigned last = static_cast<unsigned>(position < window ? position : window - 1) / Bc;
    return static_cast<int>((last < static_cast<unsigned>(splits) ? last : last / 2) + 1);
}

// Merge the live splits of one (token, query head) row over a 128-wide feature chunk. Grid is
// (D / 128, Hq, T * B): the head, the token and the batch row come from the grid, and the head
// counts enter only as the stride between splits, so no head count is divided at run time.
//
// The kernel is latency-bound (a few dozen CTAs of a few KiB each), so its time is the number of
// dependent memory round trips. Warp w owns splits w, w + Warps, ...; its first Batch of them are
// loaded in one round trip, before the running maximum is known, and the call's maximum is taken
// from those same values instead of a separate pass over partial_m. A split's maximum and key sum
// are one value for the whole warp: lane i loads those of the warp's split i, and leaves its weight
// to the others. The arithmetic is the chains' (kGemma4CombineChains), whatever the form.
template <class Geo, int Bc, int Warps, int Batch, int Registers, bool Bounded = false>
__global__
__maxnreg__(Registers) void gemma4_attention_combine_kernel(const Gemma4AttentionArgs args) {
    // A programmatic dependent (a decode projection of the output) may launch now: it waits for
    // this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr int D      = Geo::D;
    constexpr int Chains = kGemma4CombineChains / Warps; // a warp's
    const float NegInf   = -CUDART_INF_F;
    static_assert(Chains * Warps == kGemma4CombineChains && Batch <= 32);

    __shared__ float max_s[Warps];
    __shared__ float4 weight_s[Warps][8]; // [i / 4]: of the warp's split i
    __shared__ float4 keys_s[Warps][8];   // the sum of its keys
    __shared__ float4 acc_s[kGemma4CombineChains][32];
    __shared__ float l_s[kGemma4CombineChains];

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int head       = static_cast<int>(blockIdx.y);
    const int tokens          = Bounded ? 1 : args.tokens;
    const int batch_row  = static_cast<int>(blockIdx.z) / tokens;
    const int token      = static_cast<int>(blockIdx.z) - batch_row * tokens;
    const Gemma4BatchRow row_ = gemma4_batch_row(args, batch_row, Geo::D);
    const Gemma4Group<Geo> group{args.q_heads / args.kv_heads};
    const int G          = group.size();
    const int kv_head    = group.token(head);
    const int rows_total = tokens * G;
    const int row        = token * G + group.member(head);
    const int feature    = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    const bool in_head   = feature < D; // a 64-wide head leaves half the lanes idle

    // Partial row of the batch row's split s: (s * Hkv + kv_head) * rows_total + row, from the
    // call's first partial: the addresses then need this one index and the arguments, no pointer of
    // the batch row's in registers beside the loads.
    const std::int64_t split_stride = static_cast<std::int64_t>(args.kv_heads) * rows_total;
    const std::int64_t first_row    = batch_row * (args.splits * split_stride) +
                                   static_cast<std::int64_t>(kv_head) * rows_total + row;

    int active = 0;
    if constexpr (Bounded) {
        active = gemma4_bounded_count<Bc>(args.positions[batch_row], args.window, args.splits);
    } else {
        int lo = 0, hi = 0, begin = 0, end = 0;
        gemma4_union_range(row_.positions, tokens, args.window, lo, hi);
        gemma4_split_range(lo, hi, args.splits, Bc, 0, begin, end, active);
    }
    // Launched as the attention grid's dependent (where the device has PDL): the partials are its
    // output. What stands above is the call's own input, which that grid has read itself.
    pdl::wait_for_dependencies();

    // This warp's first Batch splits: every load in flight together.
    const std::int64_t warp_row  = first_row + warp * split_stride; // of split i: + i * warp_step
    const std::int64_t warp_step = Warps * split_stride;
    const auto live              = [&](int i) { return warp + i * Warps < active; };
    // Whether the warp is done before its split i. A test keeps the loads on its two sides from
    // leaving together, so it comes every fourth split, and first at twelve, past most calls of the
    // smaller forms; the last form tests from the fourth on, or ptxas spills at its register cap.
    constexpr int kFirstTest = Batch > 16 ? 4 : 12;
    const auto leaves        = [&](int i) { return i >= kFirstTest && i % 4 == 0 && !live(i); };
    const auto load_features = [&](int i) {
        return *reinterpret_cast<const float4*>(args.partial_acc + (warp_row + i * warp_step) * D +
                                                feature);
    };
    float m_own = NegInf;
    float l_own = 0.0f;
    if (live(lane)) {
        m_own = args.partial_m[warp_row + lane * warp_step];
        l_own = args.partial_l[warp_row + lane * warp_step];
    }
    float4 x_b[Batch];
#pragma unroll
    for (int i = 0; i < Batch; ++i) {
        if (leaves(i)) { break; }
        if (live(i) && in_head) { x_b[i] = load_features(i); }
    }

    float m_max = m_own;
    if constexpr (Warps * Batch == kGemma4CombineMostSplits) {
#pragma unroll 1
        for (int i = 32 + lane; live(i); i += 32) { // splits past the lanes' own, if any
            m_max = fmaxf(m_max, args.partial_m[warp_row + i * warp_step]);
        }
    }
    m_max = warp_max(m_max);
    if (lane == 0) { max_s[warp] = m_max; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < Warps; ++w) { m_max = fmaxf(m_max, max_s[w]); }

    const auto weight = [&](float m) { return m == NegInf ? 0.0f : exp2_approx(m - m_max); };
    float4 acc[Chains];
    float l_sum[Chains];
#pragma unroll
    for (int c = 0; c < Chains; ++c) {
        acc[c]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        l_sum[c] = 0.0f;
    }
    const auto fold = [&](int c, float w, float l, const float4 x) {
        l_sum[c] = __fmaf_rn(w, l, l_sum[c]);
        acc[c].x = __fmaf_rn(w, x.x, acc[c].x);
        acc[c].y = __fmaf_rn(w, x.y, acc[c].y);
        acc[c].z = __fmaf_rn(w, x.z, acc[c].z);
        acc[c].w = __fmaf_rn(w, x.w, acc[c].w);
    };
    reinterpret_cast<float*>(weight_s[warp])[lane] = weight(m_own);
    reinterpret_cast<float*>(keys_s[warp])[lane]   = l_own;
    __syncwarp();
    const auto part = [](const float4 v, int i) {
        return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
    };
    float4 w4, l4;
#pragma unroll
    for (int i = 0; i < Batch; ++i) {
        if (leaves(i)) { break; }
        if (i % 4 == 0) {
            w4 = weight_s[warp][i / 4];
            l4 = keys_s[warp][i / 4];
        }
        if (live(i)) { fold(i % Chains, part(w4, i % 4), part(l4, i % 4), x_b[i]); }
    }
    if constexpr (Warps * Batch == kGemma4CombineMostSplits) {
#pragma unroll 1
        for (int i = Batch; live(i); ++i) {
            fold(i % Chains, weight(args.partial_m[warp_row + i * warp_step]),
                 args.partial_l[warp_row + i * warp_step],
                 in_head ? load_features(i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
    }
#pragma unroll
    for (int c = 0; c < Chains; ++c) {
        acc_s[warp + c * Warps][lane] = acc[c];
        if (lane == 0) { l_s[warp + c * Warps] = l_sum[c]; }
    }
    __syncthreads();
    if (warp != 0) { return; }
    float4 sum    = acc_s[0][lane];
    float total_l = l_s[0];
#pragma unroll
    for (int c = 1; c < kGemma4CombineChains; ++c) {
        const float4 x = acc_s[c][lane];
        sum.x += x.x;
        sum.y += x.y;
        sum.z += x.z;
        sum.w += x.w;
        total_l += l_s[c];
    }
    if (args.sinks != nullptr) {
        total_l += exp2_approx(args.sinks[head] * 1.4426950408889634074f - m_max);
    }
    const float inv = 1.0f / total_l;
    if (!in_head) { return; }
    __nv_bfloat16* dst =
        row_.out + (static_cast<std::int64_t>(token) * args.q_heads + head) * D + feature;
    store_vec(dst, make_uint2(pack_bf16x2(sum.x * inv, sum.y * inv),
                              pack_bf16x2(sum.z * inv, sum.w * inv)));
}

template <class Geo, int Bc, int Warps, int Batch, int Registers>
inline auto gemma4_combine_for(int splits, int tokens, int window) {
    // The two fixed-load forms do not leave their first load loop early.
    // Avoid a second instance of the larger, register-limited forms, and of the
    // 512-wide heads: those are the full attention layers, which have no window.
    if constexpr (Batch <= 12 && Geo::D <= 256) {
        if (gemma4_bounded_window<Bc>(splits, tokens, window)) {
            return gemma4_attention_combine_kernel<Geo, Bc, Warps, Batch, Registers, true>;
        }
    }
    return gemma4_attention_combine_kernel<Geo, Bc, Warps, Batch, Registers, false>;
}

}
namespace r2 {
inline constexpr int kGemma4CombineChains = 8;

// A form of the combine: the warps of a CTA, which share the chains, and the splits each of them
// loads in one round trip, four registers a split. A call takes the smallest form that holds its
// splits (gemma4_combine_form). Eight warps of 24 on every call took 248 registers, one CTA an SM:
// the 192 CTAs of a D = 256 layer at six tokens ran in two waves on the RTX 5090's 170 SMs, in
// three on the RTX 5070 Ti's 70, and twice as long beside another kernel.
//
// At 88 to 104 registers an SM holds four or five CTAs of four warps, and four beside a kernel that
// has a warp of up to 96 registers in each quarter of the SM. Fewer registers would shut the grid
// out there. An SM that runs another kernel takes a CTA only if the shared memory of as many CTAs
// as the registers allow on an SM, each with the 1 KB the device keeps of it, fits the SM's present
// split between shared memory and L1: 32 KB beside a kernel that uses none. Five CTAs of these fit,
// six (warps of nine splits in 80 registers) do not: 192 CTAs beside such a kernel on 5/8 of an RTX
// 5070 Ti's SMs took 3.80 us, all of them on the other 27 SMs, against 2.52; alone both 2.50. On
// GPUs before RTX 50 a kernel that does not fit waits until the other one has left the device.
//
// The last form covers the counts the decode plan makes on RTX 50 and RTX PRO 6000 cards (at most
// one D = 512 CTA per SM, so at most the SM count); more splits take extra round trips.
struct Gemma4CombineForm {
    int warps     = 0;
    int batch     = 0;
    int registers = 0; // at most

    [[nodiscard]] constexpr int splits() const { return warps * batch; }
};

inline constexpr Gemma4CombineForm kGemma4CombineForms[] = {
    // The eight one-term chains fit in a warp without shared staging.
    {1, 8, 88},
    {4, 12, 88},
    {4, 16, 104},
    {8, 16, 104},
    {8, 24, 128}};
inline constexpr int kGemma4CombineFormCount =
    static_cast<int>(sizeof(kGemma4CombineForms) / sizeof(kGemma4CombineForms[0]));
inline constexpr int kGemma4CombineMostSplits =
    kGemma4CombineForms[kGemma4CombineFormCount - 1].splits();

[[nodiscard]] constexpr int gemma4_combine_form(int splits) {
    int form = 0;
    while (form + 1 < kGemma4CombineFormCount && kGemma4CombineForms[form].splits() < splits) {
        ++form;
    }
    return form;
}

// A single token can see at most the window. Prove a one- or two-tile
// split stride from launch metadata alone, with no position read on the host.
template <int Bc>
constexpr bool gemma4_bounded_window(int splits, int tokens, int window) {
    return tokens == 1 && window > 0 && window <= static_cast<std::int64_t>(splits) * Bc * 2;
}

// The visible length is min(position + 1, window). A split owns
// ceil(ceil(length / Bc) / splits) tiles. The owner of the last key
// therefore has index last or last / 2 in the bounded case.
template <int Bc>
__host__ __device__ __forceinline__ int gemma4_bounded_count(int position, int window, int splits) {
    const unsigned last = static_cast<unsigned>(position < window ? position : window - 1) / Bc;
    return static_cast<int>((last < static_cast<unsigned>(splits) ? last : last / 2) + 1);
}

// Merge the live splits of one (token, query head) row over a 128-wide feature chunk. Grid is
// (D / 128, Hq, T * B): the head, the token and the batch row come from the grid, and the head
// counts enter only as the stride between splits, so no head count is divided at run time.
//
// The kernel is latency-bound (a few dozen CTAs of a few KiB each), so its time is the number of
// dependent memory round trips. Warp w owns splits w, w + Warps, ...; its first Batch of them are
// loaded in one round trip, before the running maximum is known, and the call's maximum is taken
// from those same values instead of a separate pass over partial_m. A split's maximum and key sum
// are one value for the whole warp: lane i loads those of the warp's split i, and leaves its weight
// to the others. The arithmetic is the chains' (kGemma4CombineChains), whatever the form.
template <class Geo, int Bc, int Warps, int Batch, int Registers, bool Bounded = false>
__global__
__maxnreg__(Registers) void gemma4_attention_combine_kernel(const Gemma4AttentionArgs args) {
    // A programmatic dependent (a decode projection of the output) may launch now: it waits for
    // this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr int D      = Geo::D;
    constexpr int Chains = kGemma4CombineChains / Warps; // a warp's
    const float NegInf   = -CUDART_INF_F;
    static_assert(Chains * Warps == kGemma4CombineChains && Batch <= 32);

    __shared__ float max_s[Warps];
    __shared__ float4 weight_s[Warps][8]; // [i / 4]: of the warp's split i
    __shared__ float4 keys_s[Warps][8];   // the sum of its keys
    __shared__ float4 acc_s[kGemma4CombineChains][32];
    __shared__ float l_s[kGemma4CombineChains];

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int head       = static_cast<int>(blockIdx.y);
    const int tokens          = Bounded ? 1 : args.tokens;
    const int batch_row  = static_cast<int>(blockIdx.z) / tokens;
    const int token      = static_cast<int>(blockIdx.z) - batch_row * tokens;
    const Gemma4BatchRow row_ = gemma4_batch_row(args, batch_row, Geo::D);
    const Gemma4Group<Geo> group{args.q_heads / args.kv_heads};
    const int G          = group.size();
    const int kv_head    = group.token(head);
    const int rows_total = tokens * G;
    const int row        = token * G + group.member(head);
    const int feature    = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    const bool in_head   = feature < D; // a 64-wide head leaves half the lanes idle

    // Partial row of the batch row's split s: (s * Hkv + kv_head) * rows_total + row, from the
    // call's first partial: the addresses then need this one index and the arguments, no pointer of
    // the batch row's in registers beside the loads.
    const std::int64_t split_stride = static_cast<std::int64_t>(args.kv_heads) * rows_total;
    const std::int64_t first_row    = batch_row * (args.splits * split_stride) +
                                   static_cast<std::int64_t>(kv_head) * rows_total + row;

    int active = 0;
    if constexpr (Bounded) {
        active = gemma4_bounded_count<Bc>(args.positions[batch_row], args.window, args.splits);
    } else {
        int lo = 0, hi = 0, begin = 0, end = 0;
        gemma4_union_range(row_.positions, tokens, args.window, lo, hi);
        gemma4_split_range(lo, hi, args.splits, Bc, 0, begin, end, active);
    }
    // Launched as the attention grid's dependent (where the device has PDL): the partials are its
    // output. What stands above is the call's own input, which that grid has read itself.
    pdl::wait_for_dependencies();

    // With at most eight splits each of the eight independent
    // chains has zero or one term. Load and fold the entire stripe
    // in the same warp. Preserve both FP32 roundings per term.
    if constexpr (Warps == 1) {
        static_assert(Batch == 8);
        const auto stat   = first_row + lane * split_stride;
        const float peak  = lane < active ? args.partial_m[stat] : NegInf;
        const float count = lane < active ? args.partial_l[stat] : 0.f;
        float4 x[8]{};
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (j < active && in_head)
                x[j] = *reinterpret_cast<const float4*>(
                    args.partial_acc + (first_row + j * split_stride) * D + feature);
        const float top    = warp_max(peak);
        const float weight = peak == NegInf ? 0.f : exp2_approx(peak - top);
        float4 sum{};
        float total = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float w = __shfl_sync(kFullWarpMask, weight, j);
            const float l = __shfl_sync(kFullWarpMask, count, j);
            total += __fmaf_rn(w, l, 0.f);
            sum.x += __fmaf_rn(w, x[j].x, 0.f);
            sum.y += __fmaf_rn(w, x[j].y, 0.f);
            sum.z += __fmaf_rn(w, x[j].z, 0.f);
            sum.w += __fmaf_rn(w, x[j].w, 0.f);
        }
        if (args.sinks) total += exp2_approx(args.sinks[head] * kLog2E - top);
        const float inv = 1.f / total;
        if (in_head) {
            auto* dst =
                row_.out + (static_cast<std::int64_t>(token) * args.q_heads + head) * D + feature;
            store_vec(dst, make_uint2(pack_bf16x2(sum.x * inv, sum.y * inv),
                                      pack_bf16x2(sum.z * inv, sum.w * inv)));
        }
        return;
    }

    // This warp's first Batch splits: every load in flight together.
    const std::int64_t warp_row  = first_row + warp * split_stride; // of split i: + i * warp_step
    const std::int64_t warp_step = Warps * split_stride;
    const auto live              = [&](int i) { return warp + i * Warps < active; };
    // Whether the warp is done before its split i. A test keeps the loads on its two sides from
    // leaving together, so it comes every fourth split, and first at twelve, past most calls of the
    // smaller forms; the last form tests from the fourth on, or ptxas spills at its register cap.
    constexpr int kFirstTest = Batch > 16 ? 4 : 12;
    const auto leaves        = [&](int i) { return i >= kFirstTest && i % 4 == 0 && !live(i); };
    const auto load_features = [&](int i) {
        return *reinterpret_cast<const float4*>(args.partial_acc + (warp_row + i * warp_step) * D +
                                                feature);
    };
    float m_own = NegInf;
    float l_own = 0.0f;
    if (live(lane)) {
        m_own = args.partial_m[warp_row + lane * warp_step];
        l_own = args.partial_l[warp_row + lane * warp_step];
    }
    float4 x_b[Batch];
#pragma unroll
    for (int i = 0; i < Batch; ++i) {
        if (leaves(i)) { break; }
        if (live(i) && in_head) { x_b[i] = load_features(i); }
    }

    float m_max = m_own;
    if constexpr (Warps * Batch == kGemma4CombineMostSplits) {
#pragma unroll 1
        for (int i = 32 + lane; live(i); i += 32) { // splits past the lanes' own, if any
            m_max = fmaxf(m_max, args.partial_m[warp_row + i * warp_step]);
        }
    }
    m_max = warp_max(m_max);
    if (lane == 0) { max_s[warp] = m_max; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < Warps; ++w) { m_max = fmaxf(m_max, max_s[w]); }

    const auto weight = [&](float m) { return m == NegInf ? 0.0f : exp2_approx(m - m_max); };
    float4 acc[Chains];
    float l_sum[Chains];
#pragma unroll
    for (int c = 0; c < Chains; ++c) {
        acc[c]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        l_sum[c] = 0.0f;
    }
    const auto fold = [&](int c, float w, float l, const float4 x) {
        l_sum[c] = __fmaf_rn(w, l, l_sum[c]);
        acc[c].x = __fmaf_rn(w, x.x, acc[c].x);
        acc[c].y = __fmaf_rn(w, x.y, acc[c].y);
        acc[c].z = __fmaf_rn(w, x.z, acc[c].z);
        acc[c].w = __fmaf_rn(w, x.w, acc[c].w);
    };
    reinterpret_cast<float*>(weight_s[warp])[lane] = weight(m_own);
    reinterpret_cast<float*>(keys_s[warp])[lane]   = l_own;
    __syncwarp();
    const auto part = [](const float4 v, int i) {
        return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
    };
    float4 w4, l4;
#pragma unroll
    for (int i = 0; i < Batch; ++i) {
        if (leaves(i)) { break; }
        if (i % 4 == 0) {
            w4 = weight_s[warp][i / 4];
            l4 = keys_s[warp][i / 4];
        }
        if (live(i)) { fold(i % Chains, part(w4, i % 4), part(l4, i % 4), x_b[i]); }
    }
    if constexpr (Warps * Batch == kGemma4CombineMostSplits) {
#pragma unroll 1
        for (int i = Batch; live(i); ++i) {
            fold(i % Chains, weight(args.partial_m[warp_row + i * warp_step]),
                 args.partial_l[warp_row + i * warp_step],
                 in_head ? load_features(i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
    }
#pragma unroll
    for (int c = 0; c < Chains; ++c) {
        acc_s[warp + c * Warps][lane] = acc[c];
        if (lane == 0) { l_s[warp + c * Warps] = l_sum[c]; }
    }
    __syncthreads();
    if (warp != 0) { return; }
    float4 sum    = acc_s[0][lane];
    float total_l = l_s[0];
#pragma unroll
    for (int c = 1; c < kGemma4CombineChains; ++c) {
        const float4 x = acc_s[c][lane];
        sum.x += x.x;
        sum.y += x.y;
        sum.z += x.z;
        sum.w += x.w;
        total_l += l_s[c];
    }
    if (args.sinks != nullptr) {
        total_l += exp2_approx(args.sinks[head] * 1.4426950408889634074f - m_max);
    }
    const float inv = 1.0f / total_l;
    if (!in_head) { return; }
    __nv_bfloat16* dst =
        row_.out + (static_cast<std::int64_t>(token) * args.q_heads + head) * D + feature;
    store_vec(dst, make_uint2(pack_bf16x2(sum.x * inv, sum.y * inv),
                              pack_bf16x2(sum.z * inv, sum.w * inv)));
}

template <class Geo, int Bc, int Warps, int Batch, int Registers>
inline auto gemma4_combine_for(int splits, int tokens, int window) {
    // The two fixed-load forms do not leave their first load loop early.
    // Avoid a second instance of the larger, register-limited forms, and of the
    // 512-wide heads: those are the full attention layers, which have no window.
    if constexpr (Batch <= 12 && Geo::D <= 256) {
        if (gemma4_bounded_window<Bc>(splits, tokens, window)) {
            return gemma4_attention_combine_kernel<Geo, Bc, Warps, Batch, Registers, true>;
        }
    }
    return gemma4_attention_combine_kernel<Geo, Bc, Warps, Batch, Registers, false>;
}

}
namespace r3 {
inline constexpr int kGemma4CombineChains = 8;

// A form of the combine: the warps of a CTA, which share the chains, and the splits each of them
// loads in one round trip, four registers a split. A call takes the smallest form that holds its
// splits (gemma4_combine_form). Eight warps of 24 on every call took 248 registers, one CTA an SM:
// the 192 CTAs of a D = 256 layer at six tokens ran in two waves on the RTX 5090's 170 SMs, in
// three on the RTX 5070 Ti's 70, and twice as long beside another kernel.
//
// At 88 to 104 registers an SM holds four or five CTAs of four warps, and four beside a kernel that
// has a warp of up to 96 registers in each quarter of the SM. Fewer registers would shut the grid
// out there. An SM that runs another kernel takes a CTA only if the shared memory of as many CTAs
// as the registers allow on an SM, each with the 1 KB the device keeps of it, fits the SM's present
// split between shared memory and L1: 32 KB beside a kernel that uses none. Five CTAs of these fit,
// six (warps of nine splits in 80 registers) do not: 192 CTAs beside such a kernel on 5/8 of an RTX
// 5070 Ti's SMs took 3.80 us, all of them on the other 27 SMs, against 2.52; alone both 2.50. On
// GPUs before RTX 50 a kernel that does not fit waits until the other one has left the device.
//
// The last form covers the counts the decode plan makes on RTX 50 and RTX PRO 6000 cards (at most
// one D = 512 CTA per SM, so at most the SM count); more splits take extra round trips.
struct Gemma4CombineForm {
    int warps     = 0;
    int batch     = 0;
    int registers = 0; // at most

    [[nodiscard]] constexpr int splits() const { return warps * batch; }
};

inline constexpr Gemma4CombineForm kGemma4CombineForms[] = {
    // A compact merge carries the same eight chains on two warps. Four
    // feature vectors per warp suffice for the entire small grid.
    {2, 4, 80},
    {4, 12, 88},
    {4, 16, 104},
    {8, 16, 104},
    {8, 24, 128}};
inline constexpr int kGemma4CombineFormCount =
    static_cast<int>(sizeof(kGemma4CombineForms) / sizeof(kGemma4CombineForms[0]));
inline constexpr int kGemma4CombineMostSplits =
    kGemma4CombineForms[kGemma4CombineFormCount - 1].splits();

[[nodiscard]] constexpr int gemma4_combine_form(int splits) {
    int form = 0;
    while (form + 1 < kGemma4CombineFormCount && kGemma4CombineForms[form].splits() < splits) {
        ++form;
    }
    return form;
}

// A single token can see at most the window. Prove a one- or two-tile
// split stride from launch metadata alone, with no position read on the host.
template <int Bc>
constexpr bool gemma4_bounded_window(int splits, int tokens, int window) {
    return tokens == 1 && window > 0 && window <= static_cast<std::int64_t>(splits) * Bc * 2;
}

// The visible length is min(position + 1, window). A split owns
// ceil(ceil(length / Bc) / splits) tiles. The owner of the last key
// therefore has index last or last / 2 in the bounded case.
template <int Bc>
__host__ __device__ __forceinline__ int gemma4_bounded_count(int position, int window, int splits) {
    const unsigned last = static_cast<unsigned>(position < window ? position : window - 1) / Bc;
    return static_cast<int>((last < static_cast<unsigned>(splits) ? last : last / 2) + 1);
}

// Merge the live splits of one (token, query head) row over a 128-wide feature chunk. Grid is
// (D / 128, Hq, T * B): the head, the token and the batch row come from the grid, and the head
// counts enter only as the stride between splits, so no head count is divided at run time.
//
// The kernel is latency-bound (a few dozen CTAs of a few KiB each), so its time is the number of
// dependent memory round trips. Warp w owns splits w, w + Warps, ...; its first Batch of them are
// loaded in one round trip, before the running maximum is known, and the call's maximum is taken
// from those same values instead of a separate pass over partial_m. A split's maximum and key sum
// are one value for the whole warp: lane i loads those of the warp's split i, and leaves its weight
// to the others. The arithmetic is the chains' (kGemma4CombineChains), whatever the form.
template <class Geo, int Bc, int Warps, int Batch, int Registers, bool Bounded = false>
__global__
__maxnreg__(Registers) void gemma4_attention_combine_kernel(const Gemma4AttentionArgs args) {
    // A programmatic dependent (a decode projection of the output) may launch now: it waits for
    // this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr int D      = Geo::D;
    constexpr int Chains = kGemma4CombineChains / Warps; // a warp's
    const float NegInf   = -CUDART_INF_F;
    static_assert(Chains * Warps == kGemma4CombineChains && Batch <= 32);

    __shared__ float max_s[Warps];
    __shared__ float4 weight_s[Warps][8]; // [i / 4]: of the warp's split i
    __shared__ float4 keys_s[Warps][8];   // the sum of its keys
    __shared__ float4 acc_s[kGemma4CombineChains][32];
    __shared__ float l_s[kGemma4CombineChains];

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int head       = static_cast<int>(blockIdx.y);
    const int tokens          = Bounded ? 1 : args.tokens;
    const int batch_row  = static_cast<int>(blockIdx.z) / tokens;
    const int token      = static_cast<int>(blockIdx.z) - batch_row * tokens;
    const Gemma4BatchRow row_ = gemma4_batch_row(args, batch_row, Geo::D);
    const Gemma4Group<Geo> group{args.q_heads / args.kv_heads};
    const int G          = group.size();
    const int kv_head    = group.token(head);
    const int rows_total = tokens * G;
    const int row        = token * G + group.member(head);
    const int feature    = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    const bool in_head   = feature < D; // a 64-wide head leaves half the lanes idle

    // Partial row of the batch row's split s: (s * Hkv + kv_head) * rows_total + row, from the
    // call's first partial: the addresses then need this one index and the arguments, no pointer of
    // the batch row's in registers beside the loads.
    const std::int64_t split_stride = static_cast<std::int64_t>(args.kv_heads) * rows_total;
    const std::int64_t first_row    = batch_row * (args.splits * split_stride) +
                                   static_cast<std::int64_t>(kv_head) * rows_total + row;

    int active = 0;
    if constexpr (Bounded) {
        active = gemma4_bounded_count<Bc>(args.positions[batch_row], args.window, args.splits);
    } else {
        int lo = 0, hi = 0, begin = 0, end = 0;
        gemma4_union_range(row_.positions, tokens, args.window, lo, hi);
        gemma4_split_range(lo, hi, args.splits, Bc, 0, begin, end, active);
    }
    // Launched as the attention grid's dependent (where the device has PDL): the partials are its
    // output. What stands above is the call's own input, which that grid has read itself.
    pdl::wait_for_dependencies();

    // This warp's first Batch splits: every load in flight together.
    const std::int64_t warp_row  = first_row + warp * split_stride; // of split i: + i * warp_step
    const std::int64_t warp_step = Warps * split_stride;
    const auto live              = [&](int i) { return warp + i * Warps < active; };
    // Whether the warp is done before its split i. A test keeps the loads on its two sides from
    // leaving together, so it comes every fourth split, and first at twelve, past most calls of the
    // smaller forms; the last form tests from the fourth on, or ptxas spills at its register cap.
    constexpr int kFirstTest = Batch > 16 ? 4 : 12;
    const auto leaves        = [&](int i) { return i >= kFirstTest && i % 4 == 0 && !live(i); };
    const auto load_features = [&](int i) {
        return *reinterpret_cast<const float4*>(args.partial_acc + (warp_row + i * warp_step) * D +
                                                feature);
    };
    constexpr bool Local = Warps == 4 && Batch == 12;
    const auto stat      = Local ? first_row + lane * split_stride : warp_row + lane * warp_step;
    const bool present   = Local ? lane < active : live(lane);
    const float m_own    = present ? args.partial_m[stat] : NegInf;
    const float l_own    = present ? args.partial_l[stat] : 0.f;
    float m_tail = NegInf, l_tail = 0.f;
    if constexpr (Local) {
        if (lane + 32 < active) {
            m_tail = args.partial_m[stat + 32 * split_stride];
            l_tail = args.partial_l[stat + 32 * split_stride];
        }
    }
    float4 x_b[Batch];
#pragma unroll
    for (int i = 0; i < Batch; ++i) {
        if (leaves(i)) { break; }
        if (live(i) && in_head) { x_b[i] = load_features(i); }
    }

    // The 48-slot form replicates a statistics warp alongside
    // each stripe's value reads. No CTA exchange before the FMAs.
    float m_max;
    if constexpr (Local) {
        m_max = warp_max(fmaxf(m_own, m_tail));
    } else {
        m_max = m_own;
        if constexpr (Warps * Batch == kGemma4CombineMostSplits) {
#pragma unroll 1
        for (int i = 32 + lane; live(i); i += 32) { // splits past the lanes' own, if any
            m_max = fmaxf(m_max, args.partial_m[warp_row + i * warp_step]);
        }
    }
    m_max = warp_max(m_max);
    if (lane == 0) { max_s[warp] = m_max; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < Warps; ++w) { m_max = fmaxf(m_max, max_s[w]); }
    }
    const auto weight = [&](float m) { return m == NegInf ? 0.0f : exp2_approx(m - m_max); };
    float4 acc[Chains];
    float l_sum[Chains];
#pragma unroll
    for (int c = 0; c < Chains; ++c) {
        acc[c]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        l_sum[c] = 0.0f;
    }
    const auto fold = [&](int c, float w, float l, const float4 x) {
        l_sum[c] = __fmaf_rn(w, l, l_sum[c]);
        acc[c].x = __fmaf_rn(w, x.x, acc[c].x);
        acc[c].y = __fmaf_rn(w, x.y, acc[c].y);
        acc[c].z = __fmaf_rn(w, x.z, acc[c].z);
        acc[c].w = __fmaf_rn(w, x.w, acc[c].w);
    };
    if constexpr (Local) {
        const float wa = weight(m_own), wb = weight(m_tail);
#pragma unroll
        for (int i = 0; i < Batch; ++i) {
            const int j   = warp + i * Warps;
            const float w = __shfl_sync(kFullWarpMask, i < 8 ? wa : wb, j & 31);
            const float l = __shfl_sync(kFullWarpMask, i < 8 ? l_own : l_tail, j & 31);
            if (live(i)) fold(i % Chains, w, l, x_b[i]);
        }
    } else {
        reinterpret_cast<float*>(weight_s[warp])[lane] = weight(m_own);
        reinterpret_cast<float*>(keys_s[warp])[lane]   = l_own;
        __syncwarp();
        const auto part = [](const float4 v, int i) {
            return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
        };
        float4 w4, l4;
#pragma unroll
    for (int i = 0; i < Batch; ++i) {
        if (leaves(i)) { break; }
        if (i % 4 == 0) {
            w4 = weight_s[warp][i / 4];
            l4 = keys_s[warp][i / 4];
        }
        if (live(i)) { fold(i % Chains, part(w4, i % 4), part(l4, i % 4), x_b[i]); }
    }
    }
    if constexpr (Warps * Batch == kGemma4CombineMostSplits) {
#pragma unroll 1
        for (int i = Batch; live(i); ++i) {
            fold(i % Chains, weight(args.partial_m[warp_row + i * warp_step]),
                 args.partial_l[warp_row + i * warp_step],
                 in_head ? load_features(i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
    }
#pragma unroll
    for (int c = 0; c < Chains; ++c) {
        acc_s[warp + c * Warps][lane] = acc[c];
        if (lane == 0) { l_s[warp + c * Warps] = l_sum[c]; }
    }
    __syncthreads();
    if (warp != 0) { return; }
    float4 sum    = acc_s[0][lane];
    float total_l = l_s[0];
#pragma unroll
    for (int c = 1; c < kGemma4CombineChains; ++c) {
        const float4 x = acc_s[c][lane];
        sum.x += x.x;
        sum.y += x.y;
        sum.z += x.z;
        sum.w += x.w;
        total_l += l_s[c];
    }
    if (args.sinks != nullptr) {
        total_l += exp2_approx(args.sinks[head] * 1.4426950408889634074f - m_max);
    }
    const float inv = 1.0f / total_l;
    if (!in_head) { return; }
    __nv_bfloat16* dst =
        row_.out + (static_cast<std::int64_t>(token) * args.q_heads + head) * D + feature;
    store_vec(dst, make_uint2(pack_bf16x2(sum.x * inv, sum.y * inv),
                              pack_bf16x2(sum.z * inv, sum.w * inv)));
}

template <class Geo, int Bc, int Warps, int Batch, int Registers>
inline auto gemma4_combine_for(int splits, int tokens, int window) {
    // The two fixed-load forms do not leave their first load loop early.
    // Avoid a second instance of the larger, register-limited forms, and of the
    // 512-wide heads: those are the full attention layers, which have no window.
    if constexpr (Batch <= 12 && Geo::D <= 256) {
        if (gemma4_bounded_window<Bc>(splits, tokens, window)) {
            return gemma4_attention_combine_kernel<Geo, Bc, Warps, Batch, Registers, true>;
        }
    }
    return gemma4_attention_combine_kernel<Geo, Bc, Warps, Batch, Registers, false>;
}

}
namespace r4 {
inline constexpr int kGemma4CombineChains = 8;

// A form of the combine: the warps of a CTA, which share the chains, and the splits each of them
// loads in one round trip, four registers a split. A call takes the smallest form that holds its
// splits (gemma4_combine_form). Eight warps of 24 on every call took 248 registers, one CTA an SM:
// the 192 CTAs of a D = 256 layer at six tokens ran in two waves on the RTX 5090's 170 SMs, in
// three on the RTX 5070 Ti's 70, and twice as long beside another kernel.
//
// At 88 to 104 registers an SM holds four or five CTAs of four warps, and four beside a kernel that
// has a warp of up to 96 registers in each quarter of the SM. Fewer registers would shut the grid
// out there. An SM that runs another kernel takes a CTA only if the shared memory of as many CTAs
// as the registers allow on an SM, each with the 1 KB the device keeps of it, fits the SM's present
// split between shared memory and L1: 32 KB beside a kernel that uses none. Five CTAs of these fit,
// six (warps of nine splits in 80 registers) do not: 192 CTAs beside such a kernel on 5/8 of an RTX
// 5070 Ti's SMs took 3.80 us, all of them on the other 27 SMs, against 2.52; alone both 2.50. On
// GPUs before RTX 50 a kernel that does not fit waits until the other one has left the device.
//
// The last form covers the counts the decode plan makes on RTX 50 and RTX PRO 6000 cards (at most
// one D = 512 CTA per SM, so at most the SM count); more splits take extra round trips.
struct Gemma4CombineForm {
    int warps     = 0;
    int batch     = 0;
    int registers = 0; // at most

    [[nodiscard]] constexpr int splits() const { return warps * batch; }
};

inline constexpr Gemma4CombineForm kGemma4CombineForms[] = {
    // A compact merge carries the same eight chains on two warps. Four
    // feature vectors per warp suffice for the entire small grid.
    {2, 4, 80},
    {4, 12, 88},
    {4, 16, 104},
    {8, 16, 104},
    {8, 24, 128}};
inline constexpr int kGemma4CombineFormCount =
    static_cast<int>(sizeof(kGemma4CombineForms) / sizeof(kGemma4CombineForms[0]));
inline constexpr int kGemma4CombineMostSplits =
    kGemma4CombineForms[kGemma4CombineFormCount - 1].splits();

[[nodiscard]] constexpr int gemma4_combine_form(int splits) {
    int form = 0;
    while (form + 1 < kGemma4CombineFormCount && kGemma4CombineForms[form].splits() < splits) {
        ++form;
    }
    return form;
}

// A single token can see at most the window. Prove a one- or two-tile
// split stride from launch metadata alone, with no position read on the host.
template <int Bc>
constexpr bool gemma4_bounded_window(int splits, int tokens, int window) {
    return tokens == 1 && window > 0 && window <= static_cast<std::int64_t>(splits) * Bc * 2;
}

// The visible length is min(position + 1, window). A split owns
// ceil(ceil(length / Bc) / splits) tiles. The owner of the last key
// therefore has index last or last / 2 in the bounded case.
template <int Bc>
__host__ __device__ __forceinline__ int gemma4_bounded_count(int position, int window, int splits) {
    const unsigned last = static_cast<unsigned>(position < window ? position : window - 1) / Bc;
    return static_cast<int>((last < static_cast<unsigned>(splits) ? last : last / 2) + 1);
}

// Merge the live splits of one (token, query head) row over a 128-wide feature chunk. Grid is
// (D / 128, Hq, T * B): the head, the token and the batch row come from the grid, and the head
// counts enter only as the stride between splits, so no head count is divided at run time.
//
// The kernel is latency-bound (a few dozen CTAs of a few KiB each), so its time is the number of
// dependent memory round trips. Warp w owns splits w, w + Warps, ...; its first Batch of them are
// loaded in one round trip, before the running maximum is known, and the call's maximum is taken
// from those same values instead of a separate pass over partial_m. A split's maximum and key sum
// are one value for the whole warp: lane i loads those of the warp's split i, and leaves its weight
// to the others. The arithmetic is the chains' (kGemma4CombineChains), whatever the form.
template <class Geo, int Bc, int Warps, int Batch, int Registers, bool Bounded = false>
__global__
__maxnreg__(Registers) void gemma4_attention_combine_kernel(const Gemma4AttentionArgs args) {
    // A programmatic dependent (a decode projection of the output) may launch now: it waits for
    // this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr int D      = Geo::D;
    constexpr int Chains = kGemma4CombineChains / Warps; // a warp's
    const float NegInf   = -CUDART_INF_F;
    static_assert(Chains * Warps == kGemma4CombineChains && Batch <= 32);

    __shared__ float max_s[Warps];
    __shared__ float4 weight_s[Warps][8]; // [i / 4]: of the warp's split i
    __shared__ float4 keys_s[Warps][8];   // the sum of its keys
    __shared__ float4 acc_s[kGemma4CombineChains][32];
    __shared__ float l_s[kGemma4CombineChains];

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int head       = static_cast<int>(blockIdx.y);
    const int tokens          = Bounded ? 1 : args.tokens;
    const int batch_row  = static_cast<int>(blockIdx.z) / tokens;
    const int token      = static_cast<int>(blockIdx.z) - batch_row * tokens;
    const Gemma4BatchRow row_ = gemma4_batch_row(args, batch_row, Geo::D);
    const Gemma4Group<Geo> group{args.q_heads / args.kv_heads};
    const int G          = group.size();
    const int kv_head    = group.token(head);
    const int rows_total = tokens * G;
    const int row        = token * G + group.member(head);
    const int feature    = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    const bool in_head   = feature < D; // a 64-wide head leaves half the lanes idle

    // Partial row of the batch row's split s: (s * Hkv + kv_head) * rows_total + row, from the
    // call's first partial: the addresses then need this one index and the arguments, no pointer of
    // the batch row's in registers beside the loads.
    const std::int64_t split_stride = static_cast<std::int64_t>(args.kv_heads) * rows_total;
    const std::int64_t first_row    = batch_row * (args.splits * split_stride) +
                                   static_cast<std::int64_t>(kv_head) * rows_total + row;

    int active = 0;
    if constexpr (Bounded) {
        active = gemma4_bounded_count<Bc>(args.positions[batch_row], args.window, args.splits);
    } else {
        int lo = 0, hi = 0, begin = 0, end = 0;
        gemma4_union_range(row_.positions, tokens, args.window, lo, hi);
        gemma4_split_range(lo, hi, args.splits, Bc, 0, begin, end, active);
    }
    // Launched as the attention grid's dependent (where the device has PDL): the partials are its
    // output. What stands above is the call's own input, which that grid has read itself.
    pdl::wait_for_dependencies();

    // This warp's first Batch splits: every load in flight together.
    const std::int64_t warp_row  = first_row + warp * split_stride; // of split i: + i * warp_step
    const std::int64_t warp_step = Warps * split_stride;
    const auto live              = [&](int i) { return warp + i * Warps < active; };
    // Whether the warp is done before its split i. A test keeps the loads on its two sides from
    // leaving together, so it comes every fourth split, and first at twelve, past most calls of the
    // smaller forms; the last form tests from the fourth on, or ptxas spills at its register cap.
    constexpr int kFirstTest = Batch > 16 ? 4 : 12;
    const auto leaves        = [&](int i) { return i >= kFirstTest && i % 4 == 0 && !live(i); };
    const auto load_features = [&](int i) {
        return *reinterpret_cast<const float4*>(args.partial_acc + (warp_row + i * warp_step) * D +
                                                feature);
    };
    float m_own = NegInf;
    float l_own = 0.0f;
    if (live(lane)) {
        m_own = args.partial_m[warp_row + lane * warp_step];
        l_own = args.partial_l[warp_row + lane * warp_step];
    }
    float4 x_b[Batch];
#pragma unroll
    for (int i = 0; i < Batch; ++i) {
        if (leaves(i)) { break; }
        if (live(i) && in_head) { x_b[i] = load_features(i); }
    }

    float m_max = m_own;
    if constexpr (Warps * Batch == kGemma4CombineMostSplits) {
#pragma unroll 1
        for (int i = 32 + lane; live(i); i += 32) { // splits past the lanes' own, if any
            m_max = fmaxf(m_max, args.partial_m[warp_row + i * warp_step]);
        }
    }
    m_max = warp_max(m_max);
    if (lane == 0) { max_s[warp] = m_max; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < Warps; ++w) { m_max = fmaxf(m_max, max_s[w]); }

    const auto weight = [&](float m) { return m == NegInf ? 0.0f : exp2_approx(m - m_max); };
    float4 acc[Chains];
    float l_sum[Chains];
#pragma unroll
    for (int c = 0; c < Chains; ++c) {
        acc[c]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        l_sum[c] = 0.0f;
    }
    const auto fold = [&](int c, float w, float l, const float4 x) {
        l_sum[c] = __fmaf_rn(w, l, l_sum[c]);
        acc[c].x = __fmaf_rn(w, x.x, acc[c].x);
        acc[c].y = __fmaf_rn(w, x.y, acc[c].y);
        acc[c].z = __fmaf_rn(w, x.z, acc[c].z);
        acc[c].w = __fmaf_rn(w, x.w, acc[c].w);
    };
    if constexpr (Batch >= 16) {
        // The owner lane has both the weight and the unscaled sum.
        // Leave the two panels in registers on the larger forms.
        const float w = weight(m_own);
#pragma unroll
        for (int i = 0; i < Batch; ++i) {
            if (leaves(i)) break;
            if (live(i))
                fold(i % Chains, __shfl_sync(kFullWarpMask, w, i),
                     __shfl_sync(kFullWarpMask, l_own, i), x_b[i]);
        }
    } else {
        reinterpret_cast<float*>(weight_s[warp])[lane] = weight(m_own);
        reinterpret_cast<float*>(keys_s[warp])[lane]   = l_own;
        __syncwarp();
        const auto part = [](const float4 v, int i) {
            return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
        };
        float4 w4, l4;
#pragma unroll
    for (int i = 0; i < Batch; ++i) {
        if (leaves(i)) { break; }
        if (i % 4 == 0) {
            w4 = weight_s[warp][i / 4];
            l4 = keys_s[warp][i / 4];
        }
        if (live(i)) { fold(i % Chains, part(w4, i % 4), part(l4, i % 4), x_b[i]); }
    }
    }
    if constexpr (Warps * Batch == kGemma4CombineMostSplits) {
#pragma unroll 1
        for (int i = Batch; live(i); ++i) {
            fold(i % Chains, weight(args.partial_m[warp_row + i * warp_step]),
                 args.partial_l[warp_row + i * warp_step],
                 in_head ? load_features(i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
    }
#pragma unroll
    for (int c = 0; c < Chains; ++c) {
        acc_s[warp + c * Warps][lane] = acc[c];
        if (lane == 0) { l_s[warp + c * Warps] = l_sum[c]; }
    }
    __syncthreads();
    if (warp != 0) { return; }
    float4 sum    = acc_s[0][lane];
    float total_l = l_s[0];
#pragma unroll
    for (int c = 1; c < kGemma4CombineChains; ++c) {
        const float4 x = acc_s[c][lane];
        sum.x += x.x;
        sum.y += x.y;
        sum.z += x.z;
        sum.w += x.w;
        total_l += l_s[c];
    }
    if (args.sinks != nullptr) {
        total_l += exp2_approx(args.sinks[head] * 1.4426950408889634074f - m_max);
    }
    const float inv = 1.0f / total_l;
    if (!in_head) { return; }
    __nv_bfloat16* dst =
        row_.out + (static_cast<std::int64_t>(token) * args.q_heads + head) * D + feature;
    store_vec(dst, make_uint2(pack_bf16x2(sum.x * inv, sum.y * inv),
                              pack_bf16x2(sum.z * inv, sum.w * inv)));
}

template <class Geo, int Bc, int Warps, int Batch, int Registers>
inline auto gemma4_combine_for(int splits, int tokens, int window) {
    // The two fixed-load forms do not leave their first load loop early.
    // Avoid a second instance of the larger, register-limited forms, and of the
    // 512-wide heads: those are the full attention layers, which have no window.
    if constexpr (Batch <= 12 && Geo::D <= 256) {
        if (gemma4_bounded_window<Bc>(splits, tokens, window)) {
            return gemma4_attention_combine_kernel<Geo, Bc, Warps, Batch, Registers, true>;
        }
    }
    return gemma4_attention_combine_kernel<Geo, Bc, Warps, Batch, Registers, false>;
}

}
bool use_pdl;
template<int D,int G,int Bc=32>
void trial(int T,int BcCount,int H,int N,int position,int window,bool sink,int test) {
 using Geo=Gemma4Geometry<D,G>;
 const int Hkv=H/G, rows=T*BcCount*H;
 const int stride=T*H;
 Buf<float> m(rows*N),l(m.n),v(m.n*D),extra(H);
 Buf<int> pos(T*BcCount);
 Buf<B> out(rows*D);
 auto maxima=vals<float>(m.n,2.f),count=vals<float>(l.n,1.f),a=vals<float>(v.n,.125f);
 auto sinks=vals<float>(H,1.f);
 extra.up(sinks);
 std::vector<int> p(pos.n),live(BcCount);
 for(int b=0;b<BcCount;++b){
  int first=std::max(0,position-b*43);
  for(int t=0;t<T;t++)p[b*T+t]=first+std::min(t,std::max(T-1-b,0));
  int length=p[(b+1)*T-1]+1-(window?std::max(0,first-window+1):0);
  int tiles=(length+N*Bc-1)/(N*Bc);
  live[b]=(length+tiles*Bc-1)/(tiles*Bc);
  for(int j=0;j<N;j++)for(int r=0;r<stride;r++) {
   int idx=(b*N+j)*stride+r;
   count[idx]=1.f+std::abs(count[idx]);
   if(j>=live[b]){
      maxima[idx]=count[idx]=NAN;
      std::fill_n(a.data()+D*idx,D,NAN);
   } else if(j>0&&(idx%11)==3){
      maxima[idx]=-INFINITY;count[idx]=0.f;
      std::fill_n(a.data()+D*idx,D,0.f);
   }
  }
 }
 m.up(maxima);l.up(count);v.up(a);pos.up(p);
 Gemma4AttentionArgs args{};
 args.out=out.p;args.q=out.p;args.partial_m=m.p;args.partial_l=l.p;args.partial_acc=v.p;args.tokens=T;args.q_heads=H;args.kv_heads=Hkv;args.positions=pos.p;args.window=window;args.splits=N;args.sinks=sink?extra.p:nullptr;
 auto launch=[&](bool cand){
   auto invoke=[&](auto fn,int th){
      dim3 grid((D+127)/128,H,T*BcCount);
      cudaLaunchConfig_t cfg{};
      cfg.gridDim=grid;cfg.blockDim=dim3(th);cfg.stream=s;
      cudaLaunchAttribute attr{};
      if constexpr(true){
        attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed=1;
        cfg.attrs=&attr;cfg.numAttrs=use_pdl?1:0;
      }
      CK(cudaLaunchKernelEx(&cfg,fn,args));
   };
   auto pick=[&]<int I>(){
      constexpr auto f=master::kGemma4CombineForms[I];
      auto before=master::gemma4_combine_for<Geo,Bc,f.warps,f.batch,f.registers>(N,T,window);
      if(!cand)return invoke(before,f.warps*32);
      if constexpr(I==0)invoke(r2::gemma4_combine_for<Geo,Bc,1,8,88>(N,T,window),32);
      else if constexpr(I==1)invoke(r3::gemma4_combine_for<Geo,Bc,f.warps,f.batch,f.registers>(N,T,window),f.warps*32);
      else invoke(r4::gemma4_combine_for<Geo,Bc,f.warps,f.batch,f.registers>(N,T,window),f.warps*32);
   };
   const int form=master::gemma4_combine_form(N);
   if(form==0)pick.template operator()<0>();
   else if(form==1)pick.template operator()<1>();
   else if constexpr(D==512){
     if(form==2)pick.template operator()<2>();
     if(form==3)pick.template operator()<3>();
     if(form==4)pick.template operator()<4>();
   }
 };
 std::vector<B> gold;
 check(launch,[&](bool candidate){
  auto y=out.get();
  if(!candidate)gold=y;else compare(y,gold);
  out.reset();
 });
 for(int b=0;b<BcCount;b++)for(int t=0;t<T;t++)for(int h=0;h<H;h++){
    int dst=(b*T+t)*H+h;
    int src=b*N*stride+(h/G)*G*T+t*G+h%G;
    double den=sink?std::exp(double(sinks[h])):0.;
    double num[D]{};
    for(int j=0;j<live[b];j++){
      int i=src+j*stride;
      double w=std::exp2(double(maxima[i]));
      den+=w*count[i];
      for(int d=0;d<D;d++)num[d]+=w*a[i*D+d];
    }
    for(int d=0;d<D;d++){
       double want=num[d]/den;
       VALID(std::abs(want-float(gold[dst*D+d]))<.005*std::abs(want)+.000001);
    }
 }
 bench(N<=8?"r2":N<=48?"r3":"r4",T,BcCount,H,N,test+(D<<4)+(sink?8:0),rows*N>9000?6:24,launch);
}
template<int D,int G>void sweep(int H,int window){
 for(int T:{1,4,8})for(int count:{1,3}){
  for(int N:{1,3,7,8,9,13,16,24,32,40,48}){
   if(D<=128 && N>16)continue;
   if(D==256&&N>33)continue;
   if(T*count*N*H>20000)continue;
   trial<D,G>(T,count,H,N,5823,window,D==64,0);
   trial<D,G>(T,count,H,N,76,window,D==64,1);
  }
  if constexpr(D==512){
   for(int N:{49,56,64,68,85,128,170}){
      if(T*count*N*H>22500)continue;
      trial<D,G>(T,count,H,N,30137,0,false,0);
      trial<D,G>(T,count,H,N,513,0,false,1);
   }
  }
 }
}
void run(){
 cudaDeviceProp d;CK(cudaGetDeviceProperties(&d,0));
 use_pdl=d.major>=9;
 sweep<64,8>(64,128);sweep<128,4>(32,0);sweep<256,2>(16,1024);sweep<512,16>(16,0);
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");gem::run();CK(cudaStreamDestroy(s));return 0;}
