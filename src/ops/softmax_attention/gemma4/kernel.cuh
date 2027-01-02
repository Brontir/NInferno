#pragma once

// Gemma 4 text attention over head-major slot storage; the contract is
// include/ninferno/ops/gemma4_attention.h.
//
// One kernel body serves both routes. A CTA owns one KV head and a block of rows, where the query
// heads of the GQA group are packed token-major into the MMA M dimension (row = token * G + head
// in group). Every K/V tile staged in shared memory therefore feeds every query head of the group.
//
// Warps form a WR x WC grid. Warp row wr owns 16 rows; warp column wc owns a slice of the head
// dimension (128 columns, or 256 on the wide D=512 prefill tile). Q stays in registers as the A
// fragments of the warp's slice. S = Q K^T is computed per 128-column part, the D / 128 partial
// score tiles are summed through shared memory in one fixed order (the same at every slice
// width), and every warp of a row group then runs the same online softmax on the same scores and
// multiplies its own BF16 P fragments (straight from registers) by the V slice it owns. A 512-wide
// head therefore never needs a full-width accumulator per warp or a resident Q tile.
//
// K and V are single-buffered: V(kb) streams in during QK/softmax of tile kb, K(kb+1) during
// softmax/PV of tile kb. Deeper K+V rings (2-4 stages of 16- or 32-key tiles) measured no faster on
// the decode route, which is bounded by one resident wave of CTAs rather than by the pipeline.
// Rows of a tile outside the CTA's key range are zero-filled instead of loaded, so a ring slot
// holding a dead or never-written row can never feed a NaN to the MMA.
//
// Prefill (Partial=false): grid (row blocks, Hkv). The key range is the union of the visible keys
// of the block's rows, so a sliding layer never stages a key outside its window. Row blocks are
// aligned to absolute positions, so a token's result does not depend on where its call began.
// Decode  (Partial=true):  grid (row groups, splits, Hkv * B). The union key range of the call is
// cut into equal Bc-aligned chunks derived on the device from positions; each live split writes
// FP32 unnormalized partials that gemma4_attention_combine_kernel merges. The B batch rows of one
// launch (gemma4_batch_row) each do exactly the single-row call's work on their own slice
// of q, positions and partials, so a row's bytes do not depend on how many rows share the launch.
//
// The Block mask (DFlash drafter full layer) only moves every row's last visible key to the call's
// last position, positions[T-1]. The union key range of a call, and therefore the decode split
// geometry and the combine, are the same as under the causal mask.
//
// FP8 planes (Fp8): a tile's codes stream in (cp.async) with its row scales beside the score
// exchange, and every code reaches an MMA widened to BF16 as scale * code. At D >= 256 the K codes
// go straight from shared memory into the score MMA's fragments (ldmatrix, widened in registers;
// Q takes the matching contraction order), and at D = 512 the V codes into the value MMA's
// (ldmatrix.trans and a byte permute; output n-tile pairs hold even and odd dims), so the D = 512
// tile holds the codes alone. Elsewhere the codes land in the upper half of the plane's BF16 tile
// and, after a barrier, are written back widened into the swizzled tile the BF16 MMA loop reads.

#include "core/arch_registry.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/math.h"
#include "ops/softmax_attention/common/causal_softmax.cuh"
#include "ops/softmax_attention/common/fp16_rows.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/softmax_attention/gemma4/fp16_prompt.h"
#include "ops/softmax_attention/gemma4/fp8_row.cuh"
#include "ops/softmax_attention/gemma4/kv_address.h"
#include "ops/softmax_attention/gemma4/launch.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>
#include <type_traits>

namespace ninferno::ops {

inline constexpr int kGemma4Slice = 128; // head-dim columns owned by one warp column

// NINFERNO-SPECIAL(arch:sm75): Turing's K and V tiles are staged as f16 (the conversion
// mma_bf16 would make at every MMA, made once per tile), and the MMA loops read them through
// mma_bf16_staged. Every other build stages BF16 (Volta's own route has its own f16 staging).
inline constexpr bool kStagedF16 = NINFERNO_SM75_MMA != 0;

// The compile-time part of a layer's geometry: the head width and the GQA group size. The head
// counts themselves are runtime (Gemma4AttentionArgs), so every model whose group is a power of
// two up to 16 runs on the same instances. Group 0 is the instance for every other group size
// (3, 5, 6, 7, 9..15): the group is then read from the head counts at run time. It enters only
// the row <-> (token, head) mapping and the prefill row-block grid, never the inner loops. A head
// narrower than a slice (D = 64) is one warp column of its own width.
//
// SliceWidth: head-dim columns per warp column, a multiple of kGemma4Slice. A wider slice keeps the
// score partials of its 128-column parts apart, so the exchange sums the same D / 128 partials in
// the same order at every slice width (the bytes do not depend on it).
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

// E4M3 converts in hardware from sm_89 (one cvt per code pair); below it cuda_fp8.h widens each
// code in software. The direct FP8 paths widen a tile once per warp row, so they pay only where the
// conversion is cheap: on sm_86 they halved the FP8 prefill (RTX 3090, 26B full at 32K 8.3 -> 4.4
// TFLOP/s), and that build keeps the shared-memory widening. One tree compiles one architecture
// (NINFERNO_BUILD_ARCH), so host and device code agree.
//
// The tile's shape is a function of the architecture it is compiled for (Gemma4ArchFacts, #912):
// the kernels take the build's (kGemma4BuildArch), and a substituted board of another architecture
// is priced on the tile its release build compiles (gemma4_arch_facts of its arch), whose kernel
// facts its snapshot holds. 0: no architecture (a host-only tree), GA10x-to-Blackwell limits.
#if defined(NINFERNO_BUILD_ARCH)
inline constexpr int kGemma4BuildArch = NINFERNO_BUILD_ARCH;
#else
inline constexpr int kGemma4BuildArch = 0;
#endif

// What the tile reads of its architecture: E4M3 conversion in hardware (sm_89 on), Volta's
// m8n8k4 route (sm_70 to 7.4), and the shared memory the kernels compile against
// (arch_registry's build columns, as ops/common/arch_limits.h reads them).
struct Gemma4ArchFacts {
    bool fp8_hardware        = true;
    bool volta_hmma          = false;
    int max_shared_per_block = 0;
    int shared_per_sm        = 0;
    int reserved_per_block   = 0;
};

constexpr Gemma4ArchFacts gemma4_arch_facts(int arch) {
    const arch_registry::ArchRow& row = arch_registry::find(arch);
    return Gemma4ArchFacts{
        arch == 0 || arch >= 89, arch >= 70 && arch < 75,
        static_cast<int>(row.build_smem_per_block_optin), static_cast<int>(row.build_smem_per_sm),
        arch == 0 ? row.smem_reserved_per_block : arch_registry::shared_reserved_per_block(arch)};
}

inline constexpr bool kGemma4Fp8Hardware = gemma4_arch_facts(kGemma4BuildArch).fp8_hardware;

// NINFERNO-SPECIAL(arch:sm70): Volta has none of the m16n8k16 MMAs the kernel is written in, and
// their FP32-FMA form (ops/common/mma.cuh) held a Gemma 4 12B prefill's attention at 3.7 TFLOP/s
// on the Quadro GV100 (383 ms of a 1913-token prefill's 1277). Its own mma.m8n8k4 takes f16
// operands with FP32 accumulation: K and V are rounded to f16 once as they are staged (bf16's
// 8-bit mantissa fits f16's 10; magnitudes saturate at 65504, as on Turing), Q as it is loaded and
// P as it is made, and each quad-pair computes one 8 x 8 block of a 16 x 16 output pair over the
// whole contraction (four m8n8k4 per 16-wide step), so no partial sums cross quad-pairs. The
// accumulators keep Volta's layout through a tile: the scores reach the softmax through the score
// exchange (scattered to the m16n8 lane layout the exchange holds), P and the rescale factors
// through a per-warp scratch, and the output converts once, through the freed K/V planes. A head
// of one warp column (D = 64, gpt-oss; D = 128) has no exchange: each warp scatters its scores into
// its own scratch instead, and converts its output there when the planes are too small (gpt-oss's
// 32-key sliding tile; D = 128 at any tile). The FP32-FMA form held gpt-oss-20b's attention at 1365 ms of a 7.6K-token
// prefill's 3240 on the GV100 (llama.cpp's f16 flash attention: about 135 ms a request).
inline constexpr bool kGemma4VoltaHmma = gemma4_arch_facts(kGemma4BuildArch).volta_hmma;

// One tile of geometry Geo, WR warp rows and Bc keys, as the build of architecture `Arch` compiles
// it (the kernels: the build's own).
template <class Geo, int WR, int Bc, bool Fp8 = false, int Arch = kGemma4BuildArch,
          bool Compact = false>
struct Gemma4Tile {
    static constexpr Gemma4ArchFacts ArchFacts = gemma4_arch_facts(Arch);
    static constexpr int Warps      = WR * Geo::WC;
    static constexpr int Threads    = Warps * 32;
    static constexpr int Br         = 16 * WR;
    // FP8 rows at D = 512 reach both MMAs straight from their codes (the kernel's KDirect and
    // VDirect): the tile holds the codes alone, half the bytes of a BF16 tile.
    // With a single warp row the D256 partial uses both direct readers.
    // The full tile remains the planner's basis, including its split count.
    static constexpr bool CodesOnly =
        Fp8 && ArchFacts.fp8_hardware && (Geo::D >= 512 || (Compact && WR == 1 && Geo::D == 256));
    // Volta's rows lie a little further apart than they are long (at_key, at_value in the kernel).
    static constexpr int SkewBytes = ArchFacts.volta_hmma ? Bc * 32 : 0;
    static constexpr int PlaneBytes =
        Bc * Geo::D * (CodesOnly ? 1 : 2) + SkewBytes;             // one K or V tile
    static constexpr int CodeOffset = CodesOnly ? 0 : Bc * Geo::D; // FP8 codes in a plane
    // Slice-partial score exchange; a 128-wide head (one warp column) needs none.
    static constexpr int RedBytes   = Geo::Parts > 1 ? WR * Geo::Parts * (Bc / 8) * 32 * 16 : 0;
    static constexpr int ScaleBytes = Fp8 ? 2 * Bc * 4 : 0; // FP32 row scales of K and V
    // Where Volta's output conversion goes: the two planes when they hold every warp's 16 x Slice
    // FP32 accumulators, else each warp's scratch (a head of one warp column only).
    static constexpr bool VoltaPlanes = Warps * 16 * Geo::Slice * 4 <= 2 * PlaneBytes;
    // Volta's m8n8k4 route (not the wide D = 512 tile, which keeps the FMA form).
    static constexpr bool Volta = ArchFacts.volta_hmma && (VoltaPlanes || Geo::Parts == 1);
    // Volta's per-warp scratch: P of its 16 rows (f16, Bc keys) and their 16 rescale factors; for a
    // head without an exchange then its scores in the exchange's layout (Bc / 8 float4 per lane),
    // and room for its output conversion where the planes have none.
    static constexpr int VoltaScoreBytes = Volta && Geo::Parts == 1 ? (Bc / 8) * 32 * 16 : 0;
    static constexpr int VoltaPartBytes  = 16 * Bc * 2 + 16 * 4 + VoltaScoreBytes;
    static constexpr int VoltaOutBytes   = Volta && !VoltaPlanes ? 16 * Geo::Slice * 4 : 0;
    static constexpr int VoltaWarpBytes =
        Volta ? (VoltaPartBytes > VoltaOutBytes ? VoltaPartBytes : VoltaOutBytes) : 0;
    static constexpr int SmemBytes  = 2 * PlaneBytes + RedBytes + ScaleBytes + Warps * VoltaWarpBytes;
    static_assert(Bc % 16 == 0 && (Bc * Geo::D / 8) % Threads == 0);
    // A tile of more threads than chunks of codes leaves the threads past them idle.
    static_assert(!Fp8 || (Bc * Geo::D / 16) % Threads == 0 || Bc * Geo::D / 16 < Threads);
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

// The keys a row sees: [lo, hi], and where a call may have columns beside the chain (Beside) such a
// column's own past them (gemma4_attention's places; -1: none).
template <bool Beside>
struct Gemma4VisibleKeys {
    int lo;
    int hi;
    int own;

    __device__ __forceinline__ bool operator()(int key) const {
        if constexpr (Beside) {
            return (key >= lo && key <= hi) || key == own;
        } else {
            return key >= lo && key <= hi;
        }
    }
};

// Of column `token` of a decode call from position p0 to p_call. A padding column (positions
// repeating the last real one) is the last real column again.
__device__ __forceinline__ Gemma4VisibleKeys<true> gemma4_visible_keys(const Gemma4BatchRow& row,
                                                                       int token, int p0,
                                                                       int p_call, int window,
                                                                       bool block) {
    const int p     = min(p0 + token, p_call);
    const int place = row.places != nullptr ? row.places[p - p0] : p;
    const int lo    = window > 0 ? max(0, place - window + 1) : 0;
    if (place < p) { return {lo, place - 1, p}; }
    return {lo, block ? p_call : p, -1};
}

// The union key range [lo, hi) of a call, cut into `splits` chunks of equal Bc-aligned length
// (a floor above one tile was slower: RTX 4090, Gemma 4 26B -5..-16 %). Chunks past
// `active` are empty. Decode partials and the combine derive
// it identically.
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

__device__ __forceinline__ int gemma4_load_acquire(const std::int32_t* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void gemma4_store_release(std::int32_t* p, int v) {
    asm volatile("st.release.gpu.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// A one-byte cache row, already widened to BF16 with its scale. Convert once, rounding
// subnormals to nearest as bf16x2_to_f16x2 does. Even the largest finite E4M3 code, 448,
// times 128 still fits. Only larger scales can require the finite-overflow correction.
__device__ __forceinline__ void gemma4_prompt_halves(uint2& a, uint2& b, uint2& c, uint2& e,
                                                     float scale) {
    const auto pair = [](unsigned w) {
        return pack_f16x2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
    };
    const auto halves = [&](uint2 w) { return make_uint2(pair(w.x), pair(w.y)); };
    uint2 aa = halves(a), bb = halves(b), cc = halves(c), ee = halves(e);
    if (!(fabsf(scale) <= 128.0f)) {
        // The BF16 magnitudes [0x4780,0x7f80) alone round to FP16 infinity from a
        // finite value. Subtract one from that half's bits to reach signed 65504.
        // Neither test add carries into the other half. Infinities and NaNs stay.
        const auto overflow = [](unsigned w) {
            const unsigned v = w & 0x7fff7fff;
            return (((v + 0x38803880u) & ~(v + 0x00800080u)) & 0x80008000u) >> 15;
        };
        const auto clip = [&](uint2 w, uint2 h) {
            return make_uint2(h.x - overflow(w.x), h.y - overflow(w.y));
        };
        aa = clip(a, aa);
        bb = clip(b, bb);
        cc = clip(c, cc);
        ee = clip(e, ee);
    }
    a = aa;
    b = bb;
    c = cc;
    e = ee;
}

// Chain (prefill of a full causal layer): a persistent grid takes units from a ticket counter. A
// unit is one span of chain_tiles key tiles of one row block. Units are handed out span by span, so
// a unit's predecessor (its row block's previous span) holds a smaller ticket and has started
// before it: waiting for it cannot deadlock. A span continues the online softmax from the state
// its predecessor left in chain_state, and folds its tiles in the order and arithmetic of one CTA
// sweeping them all, so the output bytes are the plain launch's. Only the unit of work changes: one
// CTA per row block left most of a second wave idle (Gemma 4 26B, 2 KV heads, T=1024: 256 CTAs of
// equal work on 170 SMs).
// Fewest key tiles a span folds: a unit's prologue (Q fragments, the first key tile not overlapped,
// the state hand-off) costs about two tiles, and 16-tile spans lost 13-16 % at base 0 (RTX
// 5090, 26B/31B T=1024..2048, where the plain launch's triangle balanced itself).
inline constexpr int kGemma4ChainMinTiles = 64;
// Of the tall tile of 64 keys and 256 rows (fp16_prompt.cu). RTX 5090, gpt-oss, 768 tokens after
// 4,096, us: spans of 64 tiles 409, of 32 335, of 16 304; 2,048 after 4,096: 804, 826, 861.
inline constexpr int kGemma4TallChainMinTiles = 32;

// thin_decode.cu compiles the kernel a second time, under a name and a register bound of its own,
// side_decode.cu the decode tiles of D <= 128, with the columns beside the chain, and
// fp16_prompt.cu the prompt tiles of heads of one warp column, with their products summed in FP16.
#if defined(NINFERNO_GEMMA4_THIN_DECODE)
template <class Geo, int WR, int Bc, bool Partial, bool Fp8 = false, bool Chain = false,
          bool Compact = false>
__global__ __maxnreg__(208) void gemma4_attention_thin_kernel(const Gemma4AttentionArgs args) {
#elif defined(NINFERNO_GEMMA4_SIDE_DECODE)
template <class Geo, int WR, int Bc, bool Partial, bool Fp8 = false, bool Chain = false,
          bool Compact = false>
__launch_bounds__(Gemma4Tile<Geo, WR, Bc, Fp8>::Threads, 1) __global__
    void gemma4_attention_side_kernel(const Gemma4AttentionArgs args) {
#elif defined(NINFERNO_GEMMA4_FP16_SUMS)
template <class Geo, int WR, int Bc, bool Partial, bool Fp8 = false, bool Chain = false,
          bool Compact = false>
__launch_bounds__(Gemma4Tile<Geo, WR, Bc, Fp8>::Threads, 1) __global__
    void gemma4_attention_fp16_kernel(const Gemma4AttentionArgs args) {
#else
template <class Geo, int WR, int Bc, bool Partial, bool Fp8 = false, bool Chain = false,
          bool Compact = false>
__launch_bounds__(Gemma4Tile<Geo, WR, Bc, Fp8>::Threads, 1) __global__
    void gemma4_attention_kernel(const Gemma4AttentionArgs args) {
#endif
    static_assert(!(Chain && Partial), "a chained launch is a prefill launch");
#if defined(NINFERNO_GEMMA4_SIDE_DECODE)
    constexpr bool Beside = true;
#else
    constexpr bool Beside = Partial && Geo::D >= 256;
#endif
    const Gemma4BatchRow row_ =
        gemma4_batch_row(args, Partial ? static_cast<int>(blockIdx.z) / args.kv_heads : 0, Geo::D);
    using Tile               = Gemma4Tile<Geo, WR, Bc, Fp8, kGemma4BuildArch, Compact>;
    constexpr int D          = Geo::D;
    constexpr int WC         = Geo::WC;
    constexpr int Threads    = Tile::Threads;
    constexpr int Br         = Tile::Br;
    constexpr int KS         = Geo::Slice / 16; // QK contraction steps over the slice
    constexpr int QKN        = Bc / 8;            // score n-tiles
    constexpr int PVK        = Bc / 16;           // PV contraction steps over keys
    constexpr int PVN        = Geo::Slice / 8;  // output n-tiles of the slice
    constexpr int RowBytes   = D * 2;
    constexpr int RowChunks  = D / 8;
    constexpr int StageIters = Bc * RowChunks / Threads;
    constexpr int CodeChunks = D / 16; // 16-byte code chunks of an FP8 row
    constexpr int CodeIters                  = Fp8 ? div_up(Bc * CodeChunks, Threads) : 1;
    [[maybe_unused]] constexpr bool CodeIdle = Fp8 && Bc * CodeChunks < Threads;
    // FP8 K reaches the score MMA straight from its codes (score_tile) at D >= 256: every row warp
    // widens its own copy there, which the wide rows pay for (RTX 5090, T=2048 at 32K: 26B full
    // 21.2 -> 19.5 ms, 31B full 39.9 -> 37.2, sliding 272 -> 262 us), while D = 64 (gpt-oss)
    // lost 6 % and keeps the shared-memory widening.
    constexpr bool KDirect =
        Fp8 && kGemma4Fp8Hardware && (D >= 256 || (Partial && WR == 1 && D == 128));
    // A single warp row reuses no V expansion across rows of warps.
    // Decode its D128 and D256 operands in registers as well. Keep the
    // original planner arithmetic so launch plans remain identical.
    // V likewise (value_tile) at D = 512: each pair of output n-tiles takes the even and the odd
    // head dims of a 16-dim chunk, so the epilogue writes four adjacent dims per lane (26B full
    // 19.7 -> 19.0 ms, 31B full 37.2 -> 36.2); the D = 256 sliding layers lost 6 % and keep it.
    constexpr bool VDirect =
        Fp8 && kGemma4Fp8Hardware && (D >= 512 || (Partial && WR == 1 && D >= 128));
    static_assert(!Tile::CodesOnly || (KDirect && VDirect),
                  "a codes-only tile is read only directly");
    constexpr bool Volta = Tile::Volta;
    static_assert(!Volta || (!KDirect && !VDirect));
#if defined(__CUDA_ARCH__)
    static_assert(!Volta || NINFERNO_HMMA884, "the Volta route compiles only where m8n8k4 does");
#endif
    const float NegInf       = -CUDART_INF_F;
    // Rows staged in FP16, and the products of a tile summed in it (fp16_prompt.cu).
#if defined(NINFERNO_GEMMA4_FP16_SUMS)
    constexpr bool Sum16 = true;
    static_assert(!Partial && !Volta && Geo::Parts == 1 && !KDirect && !VDirect);
#else
    constexpr bool Sum16 = false;
#endif

    // More than one tile of keys and values in shared memory: while the warps work on one, each
    // thread writes its chunks of the next, which it asked for a tile earlier, so one barrier a
    // tile is left. Every warp folds its tiles in the same order, so the bytes are the same.
    constexpr int Tiles       = Sum16 ? detail::kGemma4PromptTiles<Geo, Bc, kGemma4BuildArch> : 1;
    constexpr bool Ring       = Tiles > 1;
    constexpr bool BytePrompt = Fp8 && Ring;
    // NINFERNO-SPECIAL(arch:sm100,sm110,sm120): ptxas folds the rescale into the tile add
    // on Blackwell. Keep its one rounding across the scale branch, two on older boards.
    constexpr bool FusedPV = BytePrompt && kGemma4BuildArch >= 100;
    [[maybe_unused]] float factor[2];

    extern __shared__ __align__(128) unsigned char gemma4_smem[];
    float4* red = reinterpret_cast<float4*>(gemma4_smem + 2 * Tile::PlaneBytes);
    float* row_scales =
        reinterpret_cast<float*>(gemma4_smem + 2 * Tile::PlaneBytes + Tile::RedBytes);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // Volta (Tile::Volta): the lane's quad-pair (one 8 x 8 block of a 16 x 16 output pair: rows
    // 8 * (vq & 1), columns 8 * (vq >> 1)), its row of A (vj, as the m8n8k4 fragments index), and
    // the warp's scratch: P [16][Bc] f16, then 16 rescale factors, then (one warp column, Parts
    // == 1) its scores in the exchange layout; or its output where the planes are too small.
    [[maybe_unused]] const int vq = (lane >> 2) & 3;
    [[maybe_unused]] const int vj = (lane & 3) + 4 * (lane >> 4);
    [[maybe_unused]] __half* const vp = reinterpret_cast<__half*>(
        gemma4_smem + 2 * Tile::PlaneBytes + Tile::RedBytes + Tile::ScaleBytes +
        warp * Tile::VoltaWarpBytes);
    [[maybe_unused]] float* const valpha = reinterpret_cast<float*>(vp + 16 * Bc);
    // A head without an exchange: this warp's scores, as `red` would hold them (part 0).
    [[maybe_unused]] float4* const vs = reinterpret_cast<float4*>(valpha + 16);
    // A decode call's combine is its programmatic dependent: it may launch once every CTA here
    // has started (one row's grid is one resident wave, so its CTAs take only the slots left
    // over; a launch of several rows starts its last wave first) and waits for this grid before
    // it reads the partials.
    if constexpr (Partial) {
        if (tid == 0) pdl::trigger_dependents();
    }
    const int wr   = warp / WC;
    const int wc   = warp - wr * WC;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;

    const Gemma4Group<Geo> group{args.q_heads / args.kv_heads};
    const int G          = group.size();
    const int tokens     = args.tokens;
    const int rows_total = tokens * G;
    // tall_same_bytes admits 256 rows only on a full layer. gemma4_attention
    // requires every visible row in this cache and forbids call_rows there.
    // The chained byte tile is faster with the original addressing.
    constexpr bool FullPage = Ring && WR == detail::kGemma4TallerWarpRows && Geo::Pow2 &&
                              (Br >> Geo::GLog2) <= Bc &&
                              Bc == (1 << detail::kGemma4PageTokensLog2) && !(Chain && Fp8);
    const int window     = FullPage ? 0 : args.window;
    const int capacity   = args.capacity;
    // Prefill row blocks hold whole tokens: Br / G of them, Br rows for a power-of-two group, and
    // the rows past block_rows of the CTA (fewer than G) are idle for any other group. Decode row
    // groups are plain Br-row slices of the call's rows.
    const int block_rows = Geo::Pow2 || Partial ? Br : (Br / G) * G;

    [[maybe_unused]] __shared__ int chain_unit;
    for (;;) {
        int kv_head  = 0;
        int row_base = 0;
        int row_end  = rows_total; // rows of this CTA are [row_base, min(row_end, row_base + Br))
        int split    = 0;
        int span     = 0;    // Chain: the unit's span of its row block
        int chain_block = 0; // Chain: KV head * chain_blocks + row block
        int chain_tiles = 0; // Chain: key tiles per span (on the device: it follows the positions)
        if constexpr (Chain) {
            if (tid == 0) { chain_unit = atomicAdd(args.chain_ticket, 1); }
            __syncthreads();
            const int unit = chain_unit;
            __syncthreads(); // read by every thread before thread 0 takes the next ticket
            // Spans that hold a key tile of some row block (the call's last row sees the most
            // keys).
            const int last_tiles = div_up(gemma4_call_end(row_.positions, tokens), Bc);
            const int per_span   = args.chain_blocks * args.kv_heads;
            chain_tiles          = max(Sum16 ? kGemma4TallChainMinTiles : kGemma4ChainMinTiles,
                              div_up(last_tiles, args.chain_spans));
            span                 = unit / per_span;
            if (span >= div_up(last_tiles, chain_tiles)) { break; }
            chain_block = unit - span * per_span;
        }
        if constexpr (Partial) {
            row_base = static_cast<int>(blockIdx.x) * Br;
            split    = static_cast<int>(blockIdx.y);
            kv_head  = static_cast<int>(blockIdx.z) % args.kv_heads;
        } else {
            // Row blocks sit on a grid of absolute positions (Br / G tokens each), not on the
            // call's first token: a block's key range and the order its tiles are folded in then
            // depend only on where its tokens are in the sequence, so a token's output is the same
            // whichever call it arrives in. A call that starts off the grid covers a partial first
            // block; the launch carries one block more than the rows need for it (empty when the
            // call is on the grid).
            int shift = 0;
            if constexpr (Geo::Pow2) {
                shift = (row_.positions[0] & ((Br >> Geo::GLog2) - 1)) << Geo::GLog2;
            } else {
                shift = (row_.positions[0] % (block_rows / G)) * G;
            }
            // Later row blocks see more keys; launch them first.
            int bx     = static_cast<int>(blockIdx.x);
            int blocks = static_cast<int>(gridDim.x);
            kv_head    = static_cast<int>(blockIdx.y);
            if constexpr (Chain) {
                blocks  = args.chain_blocks;
                kv_head = chain_block / blocks;
                bx      = chain_block - kv_head * blocks;
            }
            row_base = (blocks - 1 - bx) * block_rows - shift;
            if constexpr (!Geo::Pow2) { row_end = min(rows_total, row_base + block_rows); }
            if (row_base >= rows_total || row_base + block_rows <= 0) {
                if constexpr (Chain) { continue; }
                return;
            }
        }

        // Q A fragments of this warp's 16 rows over its head-dim slice, as the MMA reads them
        // (mma_a_bf16). They do not depend on the positions, so their loads overlap the positions
        // load.
        const auto a_fragment = [](unsigned v) {
            return Sum16 ? bf16x2_to_f16x2_rz(v) : mma_a_bf16(v);
        };
        unsigned qf[KS][4];
        // Volta: the lane's row of A (8 * (vq & 1) + vj) over each 16-dim step, four m8n8k4
        // fragments of 4 dims (two f16x2 each).
        [[maybe_unused]] unsigned qv[KS][4][2];
        if constexpr (Volta) {
            const int row    = row_base + wr * 16 + 8 * (vq & 1) + vj;
            const bool valid = row >= 0 && row < row_end;
            const __nv_bfloat16* src =
                row_.q +
                (static_cast<std::int64_t>(group.token(row)) * args.q_heads + kv_head * G +
                 group.member(row)) * D +
                wc * Geo::Slice;
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const uint2 v = valid ? __ldg(reinterpret_cast<const uint2*>(src + ks * 16 + kk * 4))
                                          : make_uint2(0u, 0u);
                    qv[ks][kk][0] = bf16x2_to_f16x2(v.x);
                    qv[ks][kk][1] = bf16x2_to_f16x2(v.y);
                }
            }
        }
#pragma unroll
    for (int r = 0; r < 2 && !Volta; ++r) {
        const int row            = row_base + wr * 16 + gid + 8 * r;
        const bool valid         = row >= 0 && row < row_end;
        const int token          = group.token(row);
        const int head           = kv_head * G + group.member(row);
        // Direct FP8 K tiles at D >= 256 reach the MMA as each lane's four consecutive head dims 4
        // * tig .. + 3 of a 16-dim step (one 32-bit word of codes), so the contraction runs over
        // the step's dims in the order (4t, 4t+1 | 4t+2, 4t+3) instead of (2t, 2t+1 | 2t+8, 2t+9):
        // Q takes the same order, and every product of the dot product is the same.
        const __nv_bfloat16* src = row_.q +
                                   (static_cast<std::int64_t>(token) * args.q_heads + head) * D +
                                   wc * Geo::Slice + (KDirect && D >= 256 ? 4 : 2) * tig;
        constexpr int kHi = KDirect && D >= 256 ? 2 : 8;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            qf[ks][r] =
                a_fragment(valid ? __ldg(reinterpret_cast<const unsigned*>(src + ks * 16)) : 0u);
            qf[ks][2 + r] = a_fragment(
                valid ? __ldg(reinterpret_cast<const unsigned*>(src + ks * 16 + kHi)) : 0u);
        }
    }

    // Under the Block mask every row's last visible key is the call's last position (its oldest
    // is still its own window's); otherwise it is the row's own position.
    const bool block  = args.block != 0;
    // A padding column (positions repeating the last real one) is the last real column again.
    const int p0      = row_.positions[0];
    const int p_call  = gemma4_call_end(row_.positions, tokens) - 1;
    const int t_first = group.token(row_base);
    const int t_last  = min(tokens - 1, group.token(row_base + block_rows - 1));
    // A row slice of padding columns only starts at p_call, not past it. Columns beside the chain
    // may stand anywhere along it.
    int range_lo = window > 0
                       ? max(0, min(p0 + (Beside && row_.places != nullptr ? 0 : t_first), p_call) -
                                    window + 1)
                       : 0;
    int range_hi = block ? p_call + 1 : min(p0 + t_last, p_call) + 1;
    if constexpr (Partial) {
        int lo = 0, hi = 0, begin = 0, end = 0, active = 0;
        gemma4_union_range(row_.positions, tokens, window, lo, hi);
        gemma4_split_range(lo, hi, args.splits, Bc, split, begin, end, active);
        if (split >= active) { return; }
        range_lo = max(range_lo, begin);
        range_hi = min(range_hi, end);
    }
    // Key tiles are folded from range_lo in steps of Bc, and folding a tile in which a row sees no
    // key is not an exact no-op (its rescale factor exp2(m*s - round(m*s)) may round above 1). A
    // row block of Br / G tokens that is not a power of two, or wider than a tile (group 1 at
    // D <= 128), can cross a tile boundary, so a call ending inside the block would fold fewer
    // tiles than one running through it. Such blocks span their tiles to the block's last token
    // whatever the call; the keys past the call are zero-filled (range_hi) and masked. On a sliding
    // layer range_lo is B - window + 1 for a block starting at B, so a tile boundary falls between
    // the block's first and second token whatever the block's width: a call ending on a block's
    // first token (a decode step, or a prefill call ending one token into the block) folded one
    // tile fewer than a call running through it. Sliding blocks span their tiles too.
    constexpr bool kWideBlock = Geo::Pow2 && (Br >> Geo::GLog2) > Bc;
    constexpr bool kSpanBlock = !Partial && (!Geo::Pow2 || kWideBlock);
    int tile_hi               = range_hi;
    if (!Partial && !block && (kSpanBlock || window > 0)) {
        tile_hi = p0 + group.token(row_base + block_rows - 1) + 1;
    }
    const int n_tiles = tile_hi > range_lo ? div_up(tile_hi - range_lo, Bc) : 0;
    int t0            = 0; // the key tiles this unit folds
    int t1            = n_tiles;
    if constexpr (Chain) {
        t0 = span * chain_tiles;
        t1 = min(n_tiles, t0 + chain_tiles);
        if (t0 >= t1) { continue; } // past this row block's keys
    }
    // A partial first block (a call that starts off the row grid) reaches back past the oldest key
    // the call may see. Those rows are masked for every live row and may be dead in the ring, so
    // they are zero-filled like the rows past range_hi. They are fewer than Br / G, which is at most
    // Bc except for a wide block (group 1 at D <= 128, or at D = 256 on Turing's 16-key tile),
    // whose second tile may hold some too.
    const int first_dead =
        Partial || window == 0 ? 0 : max(0, max(0, p0 - window + 1) - range_lo);

    // Each row's visible keys, intersected with the CTA's key range.
    Gemma4VisibleKeys<Beside> sees[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = row_base + wr * 16 + gid + 8 * r;
        if constexpr (Beside) {
            const bool live = row >= 0 && row < row_end;
            // Dead rows index no column.
            sees[r] =
                gemma4_visible_keys(row_, live ? group.token(row) : 0, p0, p_call, window, block);
            sees[r].lo  = live ? max(range_lo, sees[r].lo) : 1;
            sees[r].hi  = live ? min(range_hi - 1, sees[r].hi) : 0;
            sees[r].own = live && sees[r].own < range_hi ? sees[r].own : -1;
        } else {
            const int p     = min(p0 + group.token(row), p_call);
            const bool live = row >= 0 && row < row_end;
            sees[r].lo      = live ? max(range_lo, window > 0 ? p - window + 1 : 0) : 1;
            sees[r].hi      = live ? min(range_hi - 1, block ? p_call : p) : 0;
        }
    }

    const int binding        = detail::gemma4_kv_binding(args.kv, row_.batch_row);
    const std::int64_t plane = detail::gemma4_kv_plane_offset(args.kv, binding) +
                               static_cast<std::int64_t>(kv_head) * capacity * D;
    const std::int32_t* table = detail::gemma4_kv_table(args.kv, binding);

    // Stage key rows [k0, k0 + Bc) of one plane. Slot storage reads slot (position % capacity): a
    // tile never exceeds the capacity, so the ring wraps at most once inside it. A paged binding
    // reads each row through its block table. Rows below dead_rows and from range_hi on are
    // zero-filled. The tile's first slot (k0 % capacity) is taken once per stage: computed per row
    // under the row's condition, the compiler kept one integer division per staged chunk (+35 %
    // instructions in the prefill kernel, Gemma 4 26B prefill -6..-10 %, gate round 4, 905).
    // The 16-byte chunk a K code chunk lands in (KDirect): the ldmatrix that reads eight keys'
    // chunk c reads eight rows D bytes apart, so the chunk is XORed with the row.
    [[maybe_unused]] const auto code_swizzle = [](int row, int col) { return col ^ (row & 7); };
    // NINFERNO-SPECIAL(arch:sm70, arch:sm75): Volta and Turing copy nothing to shared memory by
    // themselves, and Volta's warps stood for a third of a prompt's call on the reads of the next
    // tile (DECISIONS 361). So they ask for its chunks before they work on the tile in hand (stage:
    // into `ahead`), and store them once every warp is done with the plane (land). A plane at a
    // time: 32 registers a thread.
    constexpr bool Ahead = (Volta || kStagedF16 || Sum16) && !Fp8 && !Ring;
    [[maybe_unused]] uint4 ahead[Ahead ? StageIters : 1];
    // Where the four values of a row lie that begin at a dim. Volta: the rows of a plane begin 8
    // (K) or 32 bytes (V) further apart than they are long, so that the 16 rows a warp reads of the
    // keys, and the four rows by four fours it reads of the values, lie in banks of their own, and
    // each read's address is the lane's own plus a constant. The other tiles: DECISIONS 144's XOR.
    [[maybe_unused]] constexpr int KeyRow   = D + (Ahead && Volta ? 4 : 0);
    [[maybe_unused]] constexpr int ValueRow = D + (Ahead && Volta ? 16 : 0);
    [[maybe_unused]] const auto at_key      = [](int row, int dim) {
        return Ahead ? row * KeyRow + dim : row * D + ((((dim >> 3) ^ (row & 7))) << 3) + (dim & 7);
    };
    [[maybe_unused]] const auto at_value = [](int row, int dim) {
        return Ahead ? row * ValueRow + dim
                     : row * D + ((((dim >> 3) ^ (row & 7))) << 3) + (dim & 7);
    };
    [[maybe_unused]] const auto land = [&](bool value_plane) {
        if constexpr (Ahead) {
            __half* dst =
                reinterpret_cast<__half*>(gemma4_smem + (value_plane ? Tile::PlaneBytes : 0));
#pragma unroll
            for (int i = 0; i < StageIters; ++i) {
                const int chunk = tid + i * Threads;
                const int row   = chunk / RowChunks;
                const int col   = chunk - row * RowChunks;
                const uint4 v   = ahead[i];
                const uint2 a   = make_uint2(bf16x2_to_f16x2_rz(v.x), bf16x2_to_f16x2_rz(v.y));
                const uint2 b   = make_uint2(bf16x2_to_f16x2_rz(v.z), bf16x2_to_f16x2_rz(v.w));
                if constexpr (Volta) {
                    if (value_plane) {
                        store_vec(dst + row * ValueRow + col * 8, make_uint4(a.x, a.y, b.x, b.y));
                    } else { // its rows begin at 8 bytes
                        store_vec(dst + row * KeyRow + col * 8, a);
                        store_vec(dst + row * KeyRow + col * 8 + 4, b);
                    }
                } else {
                    store_vec(dst + row * D + ((col ^ (row & 7)) << 3),
                              make_uint4(a.x, a.y, b.x, b.y));
                }
            }
        }
    };
    // Ring: this thread's chunks of both planes, asked for ahead, and the scales of their rows.
    constexpr int RingValues = Fp8 ? 16 : 8; // in a chunk of 16 bytes
    constexpr int RingChunks = D / RingValues;
    constexpr int RingIters  = div_up(Bc * RingChunks, Threads);
    [[maybe_unused]] uint4 ring_rows[2][Ring ? RingIters : 1];
    [[maybe_unused]] float ring_scales[2][Ring && Fp8 ? RingIters : 1];
    const auto stage = [&](bool value_plane, int k0, int dead_rows) {
        const int valid_rows = min(Bc, range_hi - k0);
        // Here k0 is an absolute page boundary and the tile fits on this page.
        const int page = FullPage && table != nullptr ? detail::gemma4_kv_page_slot(table, k0) : k0;
        // The tile's rows from this one on are the call's own, in their own storage.
        const int own_from  = !Partial && args.call_k != nullptr ? p0 - k0 : Bc;
        // A decode tile spans at most two pages. Resolve its two
        // origins once, without indexing a page past the live end.
        int slot0 = k0 % capacity, tail = 0;
        constexpr int Page       = 1 << detail::kGemma4PageTokensLog2;
        const int first          = Page - (k0 & (Page - 1));
        constexpr bool TilePages = Partial && Bc <= Page;
        if (TilePages && table != nullptr) {
            slot0 = detail::gemma4_kv_page_slot(table, k0);
            if (first < valid_rows) tail = detail::gemma4_kv_page_slot(table, k0 + first) - first;
        }
        const int own_slot0 = own_from < Bc ? k0 % args.call_capacity : 0;
        // Where a row lies: its slot there, as rows from the start of the KV head's plane.
        const auto slot_of = [&](int row) {
            if (table != nullptr && (Partial || row < own_from)) {
                return TilePages ? row + (row < first ? slot0 : tail)
                                                         : detail::gemma4_kv_page_slot(table, k0 + row);
            }
            const int rows = row >= own_from ? args.call_capacity : capacity;
            const int slot = (row >= own_from ? own_slot0 : slot0) + row;
            return slot >= rows ? slot - rows : slot;
        };
        // A row's elements in the storage it lies in: `ring` and `own` are the two planes' starts.
        const std::int64_t own_plane = static_cast<std::int64_t>(kv_head) * args.call_capacity * D;
        const auto row_at            = [&](const auto* ring, const auto* own, int row, int width) {
            if constexpr (FullPage) {
                return ring + plane / (D / width) + static_cast<std::int64_t>(page + row) * width;
            }
            return (row >= own_from ? own + own_plane / (D / width) : ring + plane / (D / width)) +
                   static_cast<std::int64_t>(slot_of(row)) * width;
        };
        if constexpr (Ring) {
            using Element = std::conditional_t<Fp8, std::uint8_t, __nv_bfloat16>;
            const auto* ring =
                static_cast<const Element*>(value_plane ? args.cache_v : args.cache_k);
            const auto* own = static_cast<const Element*>(value_plane ? args.call_v : args.call_k);
#pragma unroll
            for (int i = 0; i < RingIters; ++i) {
                const int chunk = tid + i * Threads;
                const int row   = chunk / RingChunks;
                uint4& to       = ring_rows[value_plane][i];
                to              = make_uint4(0, 0, 0, 0);
                if constexpr (Fp8) { ring_scales[value_plane][i] = 0.0f; }
                // A chunk past the tile's rows is none of the valid ones.
                if (row < valid_rows && row >= dead_rows) {
                    to = __ldcg(reinterpret_cast<const uint4*>(
                        row_at(ring, own, row, D) + (chunk - row * RingChunks) * RingValues));
                    if constexpr (Fp8) {
                        ring_scales[value_plane][i] = __ldcg(
                            row_at(value_plane ? args.v_scale : args.k_scale,
                                   value_plane ? args.call_v_scale : args.call_k_scale, row, 1));
                    }
                }
            }
        } else if constexpr (!Fp8) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(
                gemma4_smem + (value_plane ? Tile::PlaneBytes : 0));
            const auto* ring =
                static_cast<const __nv_bfloat16*>(value_plane ? args.cache_v : args.cache_k);
            const auto* own =
                static_cast<const __nv_bfloat16*>(value_plane ? args.call_v : args.call_k);
#pragma unroll
            for (int i = 0; i < StageIters; ++i) {
                const int chunk  = tid + i * Threads;
                const int row    = chunk / RowChunks;
                const int col    = chunk - row * RowChunks;
                __nv_bfloat16* d = dst + row * D + ((col ^ (row & 7)) << 3);
                if constexpr (Ahead) {
                    ahead[i] = row < valid_rows && row >= dead_rows
                                   ? __ldcg(reinterpret_cast<const uint4*>(
                                         row_at(ring, own, row, D) + col * 8))
                                   : make_uint4(0, 0, 0, 0);
                } else if constexpr (Partial && NINFERNO_HAS_CP_ASYNC) {
                    const bool live    = row < valid_rows && row >= dead_rows;
                    const auto* source = row_at(ring, own, live ? row : 0, D) + col * 8;
                    cp_async_zfill<16, Cache::cg>(d, source, live ? 16 : 0);
                } else if (row < valid_rows && row >= dead_rows) {
                    const __nv_bfloat16* source = row_at(ring, own, row, D) + col * 8;
                    if constexpr (Volta || kStagedF16) {
                        // Rounded to f16 once here, for every warp's MMA that reads it (Volta's
                        // m8n8k4; Turing's m16n8k8, mma_bf16_staged).
                        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(source));
                        store_vec(d, make_uint4(bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y),
                                                bf16x2_to_f16x2(v.z), bf16x2_to_f16x2(v.w)));
                    } else {
                        cp_async<16, Cache::cg>(d, source);
                    }
                } else {
                    store_vec(d, make_int4(0, 0, 0, 0));
                }
            }
        } else {
            // Codes into the upper half of the plane's tile, row r at r * D; scales beside.
            unsigned char* dst =
                gemma4_smem + (value_plane ? Tile::PlaneBytes : 0) + Tile::CodeOffset;
            const auto* ring =
                static_cast<const std::uint8_t*>(value_plane ? args.cache_v : args.cache_k);
            const auto* own =
                static_cast<const std::uint8_t*>(value_plane ? args.call_v : args.call_k);
            const float* ring_scales = value_plane ? args.v_scale : args.k_scale;
            const float* own_scales  = value_plane ? args.call_v_scale : args.call_k_scale;
            float* scale_dst         = row_scales + (value_plane ? Bc : 0);
#pragma unroll
            for (int i = 0; i < CodeIters; ++i) {
                const int chunk  = tid + i * Threads;
                if (CodeIdle && chunk >= Bc * CodeChunks) { break; }
                const int row    = chunk / CodeChunks;
                const int col    = chunk - row * CodeChunks;
                unsigned char* d =
                    dst + row * D +
                    ((value_plane ? VDirect : KDirect) ? code_swizzle(row, col) : col) * 16;
                if constexpr (Partial && NINFERNO_HAS_CP_ASYNC) {
                    const bool live = row < valid_rows && row >= dead_rows;
                    cp_async_zfill<16, Cache::cg>(
                        d, row_at(ring, own, live ? row : 0, D) + col * 16, live ? 16 : 0);
                } else if (row < valid_rows && row >= dead_rows) {
                    cp_async<16, Cache::cg>(d, row_at(ring, own, row, D) + col * 16);
                } else {
                    store_vec(d, make_int4(0, 0, 0, 0));
                }
            }
            for (int row = tid; row < Bc; row += Threads) {
                if (row < valid_rows && row >= dead_rows) {
                    cp_async<4>(scale_dst + row, row_at(ring_scales, own_scales, row, 1));
                } else {
                    scale_dst[row] = 0.0f;
                }
            }
        }
    };

    // Ring: the chunks of `stage` as FP16 into the tile `at` bytes up, which no warp reads.
    [[maybe_unused]] const auto put = [&](bool value_plane, unsigned at) {
        if constexpr (Ring) {
            __half* dst =
                reinterpret_cast<__half*>(gemma4_smem + at + (value_plane ? Tile::PlaneBytes : 0));
#pragma unroll
            for (int i = 0; i < RingIters; ++i) {
                const int chunk = tid + i * Threads;
                if (chunk >= Bc * RingChunks) { break; }
                const int row = chunk / RingChunks;
                const int col = chunk - row * RingChunks;
                const uint4 v = ring_rows[value_plane][i];
                if constexpr (Fp8) {
                    const float scale = ring_scales[value_plane][i];
                    uint2 a           = detail::gemma4_fp8x4_to_bf16(v.x, scale);
                    uint2 b           = detail::gemma4_fp8x4_to_bf16(v.y, scale);
                    uint2 c           = detail::gemma4_fp8x4_to_bf16(v.z, scale);
                    uint2 e           = detail::gemma4_fp8x4_to_bf16(v.w, scale);
                    gemma4_prompt_halves(a, b, c, e, scale);
                    store_vec(dst + row * D + (((2 * col) ^ (row & 7)) << 3),
                              make_uint4(a.x, a.y, b.x, b.y));
                    store_vec(dst + row * D + (((2 * col + 1) ^ (row & 7)) << 3),
                              make_uint4(c.x, c.y, e.x, e.y));
                } else {
                    store_vec(dst + row * D + ((col ^ (row & 7)) << 3),
                              make_uint4(bf16x2_to_f16x2_rz(v.x), bf16x2_to_f16x2_rz(v.y),
                                         bf16x2_to_f16x2_rz(v.z), bf16x2_to_f16x2_rz(v.w)));
                }
            }
        }
    };

    // FP8: the landed codes of one plane's tile, widened in place to the BF16 tile (scale * code).
    // Every thread first reads its chunks, so no write can overtake another thread's read.
    const auto widen = [&](bool value_plane) {
        if constexpr (Fp8) {
            unsigned char* base      = gemma4_smem + (value_plane ? Tile::PlaneBytes : 0);
            const unsigned char* src = base + Tile::CodeOffset;
            const float* scale_src   = row_scales + (value_plane ? Bc : 0);
            uint4 codes[CodeIters];
#pragma unroll
            for (int i = 0; i < CodeIters; ++i) {
                const int chunk = tid + i * Threads;
                if (CodeIdle && chunk >= Bc * CodeChunks) { break; }
                const int row   = chunk / CodeChunks;
                const int col   = chunk - row * CodeChunks;
                codes[i]        = *reinterpret_cast<const uint4*>(src + row * D + col * 16);
            }
            __syncthreads();
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(base);
#pragma unroll
            for (int i = 0; i < CodeIters; ++i) {
                const int chunk   = tid + i * Threads;
                if (CodeIdle && chunk >= Bc * CodeChunks) { break; }
                const int row     = chunk / CodeChunks;
                const int col     = chunk - row * CodeChunks;
                const float scale = scale_src[row];
                uint2 a           = detail::gemma4_fp8x4_to_bf16(codes[i].x, scale);
                uint2 b           = detail::gemma4_fp8x4_to_bf16(codes[i].y, scale);
                uint2 c           = detail::gemma4_fp8x4_to_bf16(codes[i].z, scale);
                uint2 e           = detail::gemma4_fp8x4_to_bf16(codes[i].w, scale);
                // The BF16 widening, then f16 as a BF16 row is staged.
                if constexpr (Volta || kStagedF16 || Sum16) {
                    const auto f16 = [](uint2 w) {
                        return make_uint2(bf16x2_to_f16x2(w.x), bf16x2_to_f16x2(w.y));
                    };
                    a = f16(a);
                    b = f16(b);
                    c = f16(c);
                    e = f16(e);
                }
                store_vec(dst + row * D + (((2 * col) ^ (row & 7)) << 3),
                          make_uint4(a.x, a.y, b.x, b.y));
                store_vec(dst + row * D + (((2 * col + 1) ^ (row & 7)) << 3),
                          make_uint4(c.x, c.y, e.x, e.y));
            }
            __syncthreads();
        }
    };

    // Per-lane ldmatrix addresses. K is the non-transposed B operand of
    // S = Q K^T (x4 covers two key n-tiles of one 16-wide contraction step); V is the transposed B
    // operand of O = P V (x4 covers two output n-tiles of one 16-key step). Both tiles use the
    // row-XOR 16-byte swizzle.
    const int swz            = lane & 7;
    const unsigned smem_base = smem_addr(gemma4_smem);
    const unsigned k_lane    = smem_base +
                            static_cast<unsigned>((((lane >> 4) & 1) * 8 + swz) * RowBytes) +
                            static_cast<unsigned>(wc * Geo::Slice * 2);
    const int k_hi        = (lane >> 3) & 1;
    const unsigned v_lane = smem_base + static_cast<unsigned>(Tile::PlaneBytes) +
                            static_cast<unsigned>((((lane >> 3) & 1) * 8 + swz) * RowBytes) +
                            static_cast<unsigned>(wc * Geo::Slice * 2);
    const int v_hi         = (lane >> 4) & 1;
    const float scale_log2 = args.scale_log2;
    [[maybe_unused]] unsigned tile_at = 0; // Ring: where the tile in hand lies in shared memory

    float acc[PVN][4];
#pragma unroll
    for (int n = 0; n < PVN; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }
    float m_run[2] = {NegInf, NegInf};
    float l_run[2] = {0.0f, 0.0f};
    [[maybe_unused]] float4* const state =
        Chain ? args.chain_state + static_cast<std::int64_t>(chain_block) * (PVN + 1) * Threads
              : nullptr;
    if constexpr (Chain) {
        if (span > 0) {
            if (tid == 0) {
                while (gemma4_load_acquire(args.chain_flags + chain_block) < span) {
                    __nanosleep(256);
                }
            }
            __syncthreads();
            // L2 reads: this SM may hold an older span's state of the block in L1.
#pragma unroll
            for (int n = 0; n < PVN; ++n) {
                const float4 a = __ldcg(state + n * Threads + tid);
                acc[n][0]      = a.x;
                acc[n][1]      = a.y;
                acc[n][2]      = a.z;
                acc[n][3]      = a.w;
            }
            const float4 ml = __ldcg(state + PVN * Threads + tid);
            m_run[0]        = ml.x;
            m_run[1]        = ml.y;
            l_run[0]        = ml.z;
            l_run[1]        = ml.w;
        }
    }

    // S = Q K^T over this warp's slice, one 128-column part at a time; with more than one part
    // per head each part's tile is published to `red` (part wr * Parts + wc * Sub + j).
    constexpr int Parts    = Geo::Parts;
    constexpr int PartKS   = KS / Geo::Sub; // contraction steps of one part
    const auto score_tile = [&](float (&s)[QKN][4]) {
#if NINFERNO_HMMA884
        if constexpr (Volta) {
            // Each quad-pair: rows 8 * (vq & 1) of the warp's 16 by keys 8 * (vq >> 1) of a 16-key
            // pair; B (K^T, col-major) is the lane's key's four dims, one 8-byte read of the f16
            // tile. The 8 x 8 blocks scatter into the exchange as the m16n8 lanes hold them.
            const __half* kt = reinterpret_cast<const __half*>(gemma4_smem);
            float* redf      = reinterpret_cast<float*>(Parts > 1 ? red : vs);
#pragma unroll
            for (int j = 0; j < Geo::Sub; ++j) {
                const int part = Parts > 1 ? wr * Parts + wc * Geo::Sub + j : 0;
                // The blocks' sums side by side: a sum waits for its last product, and a warp has
                // little else to issue meanwhile.
                float sums[QKN / 2][8] = {};
#pragma unroll
                for (int ks = j * PartKS; ks < (j + 1) * PartKS; ++ks) {
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const int dim = wc * Geo::Slice + ks * 16 + kk * 4;
#pragma unroll
                        for (int nt2 = 0; nt2 < QKN / 2; ++nt2) {
                            const int key = nt2 * 16 + 8 * (vq >> 1) + vj;
                            const uint2 b = *reinterpret_cast<const uint2*>(kt + at_key(key, dim));
                            mma_m8n8k4_f16(sums[nt2], qv[ks][kk][0], qv[ks][kk][1], b.x, b.y);
                        }
                    }
                }
#    pragma unroll
                for (int nt2 = 0; nt2 < QKN / 2; ++nt2) {
                    const float (&c)[8] = sums[nt2];
                    const int nt = 2 * nt2 + (vq >> 1);
#    pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r  = 8 * (vq & 1) + (lane & 1) + (i & 2) + 4 * (lane >> 4);
                        const int cc = (i & 4) + (lane & 2) + (i & 1);
                        redf[((part * QKN + nt) * 32 + 4 * (r & 7) + (cc >> 1)) * 4 + (cc & 1) +
                             2 * (r >> 3)] = c[i];
                    }
                }
            }
            return;
        }
#endif
        const unsigned base = Ring ? k_lane + tile_at : k_lane;
        // FP8: the K codes stay codes in shared memory. One ldmatrix.x4 reads, as 8x8 b16
        // matrices, keys (n-tiles 2*nt2, 2*nt2+1) x (k-steps ks, ks+1); a lane's word of each is
        // four codes of key gid, widened in registers exactly as the shared-memory widening did
        // (scale * code, rounded to BF16).
        [[maybe_unused]] float kscale[QKN];
        [[maybe_unused]] unsigned code_lane = 0;
        if constexpr (KDirect) {
#pragma unroll
            for (int nt = 0; nt < QKN; ++nt) { kscale[nt] = row_scales[nt * 8 + gid]; }
            code_lane = smem_base + static_cast<unsigned>(Tile::CodeOffset);
        }
#pragma unroll
        for (int j = 0; j < Geo::Sub; ++j) {
#pragma unroll
            for (int nt = 0; nt < QKN; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            }
            if constexpr (KDirect) {
                static_assert(PartKS % 2 == 0 && QKN % 2 == 0);
                const int mrow = (lane & 7) + ((lane >> 3) & 1) * 8;
                const int mks  = (lane >> 4) & 1;
#pragma unroll
                for (int ks = j * PartKS; ks < (j + 1) * PartKS; ks += 2) {
                    const int col = wc * (Geo::Slice / 16) + ks + mks;
#pragma unroll
                    for (int nt2 = 0; nt2 < QKN / 2; ++nt2) {
                        const int key = nt2 * 16 + mrow;
                        unsigned w0, w1, w2, w3;
                        ldmatrix_x4(w0, w1, w2, w3,
                                    code_lane + static_cast<unsigned>(key * D +
                                                                      code_swizzle(key, col) * 16));
                        // D128 formerly widened K in shared memory. Keep the
                        // original dimension order inside each MMA, including
                        // its reduction tree. Each four-lane group has words
                        // [0..3], [4..7], [8..11], [12..15]. Lane t needs
                        // pairs starting at 2t and 8+2t.
                        if constexpr (D == 128) {
                            const auto recode = [&](unsigned q) {
                                const unsigned a = __shfl_sync(0xffffffffu, q, tig >> 1, 4);
                                const unsigned b = __shfl_sync(0xffffffffu, q, 2 + (tig >> 1), 4);
                                return __byte_perm(a, b, (tig & 1) ? 0x7632 : 0x5410);
                            };
                            w0 = recode(w0);
                            w1 = recode(w1);
                            w2 = recode(w2);
                            w3 = recode(w3);
                        }
                        const uint2 a = detail::gemma4_fp8x4_to_bf16(w0, kscale[2 * nt2]);
                        const uint2 b = detail::gemma4_fp8x4_to_bf16(w1, kscale[2 * nt2 + 1]);
                        const uint2 c = detail::gemma4_fp8x4_to_bf16(w2, kscale[2 * nt2]);
                        const uint2 e = detail::gemma4_fp8x4_to_bf16(w3, kscale[2 * nt2 + 1]);
                        mma_bf16_prepared(s[2 * nt2][0], s[2 * nt2][1], s[2 * nt2][2],
                                          s[2 * nt2][3], qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                                          a.x, a.y);
                        mma_bf16_prepared(s[2 * nt2 + 1][0], s[2 * nt2 + 1][1], s[2 * nt2 + 1][2],
                                          s[2 * nt2 + 1][3], qf[ks][0], qf[ks][1], qf[ks][2],
                                          qf[ks][3], b.x, b.y);
                        mma_bf16_prepared(s[2 * nt2][0], s[2 * nt2][1], s[2 * nt2][2],
                                          s[2 * nt2][3], qf[ks + 1][0], qf[ks + 1][1],
                                          qf[ks + 1][2], qf[ks + 1][3], c.x, c.y);
                        mma_bf16_prepared(s[2 * nt2 + 1][0], s[2 * nt2 + 1][1], s[2 * nt2 + 1][2],
                                          s[2 * nt2 + 1][3], qf[ks + 1][0], qf[ks + 1][1],
                                          qf[ks + 1][2], qf[ks + 1][3], e.x, e.y);
                    }
                }
            }
            [[maybe_unused]] unsigned half[Sum16 ? QKN : 1][2] = {};
#pragma unroll
            for (int ks = j * PartKS; ks < (j + 1) * PartKS && !KDirect; ++ks) {
                const unsigned col = static_cast<unsigned>(((2 * ks + k_hi) ^ swz) << 4);
#pragma unroll
                for (int nt2 = 0; nt2 < QKN / 2; ++nt2) {
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3,
                                base + static_cast<unsigned>(nt2 * 16 * RowBytes) + col);
                    if constexpr (Sum16) {
                        unsigned (&even)[2] = half[2 * nt2];
                        unsigned (&odd)[2]  = half[2 * nt2 + 1];
                        mma_f16_acc16(even[0], even[1], qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                                      b0, b1);
                        mma_f16_acc16(odd[0], odd[1], qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                                      b2, b3);
                        continue;
                    }
                    mma_bf16_staged(s[2 * nt2][0], s[2 * nt2][1], s[2 * nt2][2], s[2 * nt2][3],
                                    qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
                    mma_bf16_staged(s[2 * nt2 + 1][0], s[2 * nt2 + 1][1], s[2 * nt2 + 1][2],
                                    s[2 * nt2 + 1][3], qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                                    b2, b3);
                }
            }
            if constexpr (Sum16) {
#pragma unroll
                for (int nt = 0; nt < QKN; ++nt) {
                    const float2 top    = f16x2_floats(half[nt][0]);
                    const float2 bottom = f16x2_floats(half[nt][1]);
                    s[nt][0]            = top.x;
                    s[nt][1]            = top.y;
                    s[nt][2]            = bottom.x;
                    s[nt][3]            = bottom.y;
                }
            }
            if constexpr (Parts > 1) {
                const int part = wr * Parts + wc * Geo::Sub + j;
#pragma unroll
                for (int nt = 0; nt < QKN; ++nt) {
                    red[(part * QKN + nt) * 32 + lane] =
                        make_float4(s[nt][0], s[nt][1], s[nt][2], s[nt][3]);
                }
            }
        }
    };

    // Sum the published slice partials, mask, advance the online softmax and return BF16 P.
    const auto softmax_tile = [&](int k0, float (&s)[QKN][4], unsigned (&pa)[PVK][4]) {
        if constexpr (Parts > 1) {
            // One fixed summation order, so every warp of the row group derives bit-identical
            // scores, maxima and normalizers.
#pragma unroll
            for (int nt = 0; nt < QKN; ++nt) {
                float4 total = red[((wr * Parts) * QKN + nt) * 32 + lane];
#pragma unroll
                for (int c = 1; c < Parts; ++c) {
                    const float4 part = red[((wr * Parts + c) * QKN + nt) * 32 + lane];
                    total.x += part.x;
                    total.y += part.y;
                    total.z += part.z;
                    total.w += part.w;
                }
                s[nt][0] = total.x;
                s[nt][1] = total.y;
                s[nt][2] = total.z;
                s[nt][3] = total.w;
            }
        } else if constexpr (Volta) {
            // The warp's own scattered scores (score_tile), in the m16n8 lane layout.
            __syncwarp();
#pragma unroll
            for (int nt = 0; nt < QKN; ++nt) {
                const float4 v = vs[nt * 32 + lane];
                s[nt][0]       = v.x;
                s[nt][1]       = v.y;
                s[nt][2]       = v.z;
                s[nt][3]       = v.w;
            }
        }
        // A whole interior tile is visible to both rows of every lane. At either
        // edge use the individual mask, including inactive and repeated positions.
        const auto mask_pair = [&](int nt) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int key = k0 + nt * 8 + 2 * tig + j;
                s[nt][j]      = sees[0](key) ? s[nt][j] : NegInf;
                s[nt][2 + j]  = sees[1](key) ? s[nt][2 + j] : NegInf;
            }
        };
        if constexpr (FullPage && (Fp8 || Chain)) {
            // The absolute query block divides and aligns within a page. Every
            // preceding page is visible to the entire block. Keep individual tests
            // on its final page and on both incomplete ends of the query grid.
            if (range_hi - k0 <= Bc || row_base < 0 || row_end - row_base < block_rows) {
#pragma unroll
                for (int nt = 0; nt < QKN; ++nt) mask_pair(nt);
            }
        } else if constexpr (Ring) {
            const int low  = max(sees[0].lo, sees[1].lo);
            const int high = min(sees[0].hi, sees[1].hi) - (Bc - 1);
            if (__any_sync(0xffffffffu, k0 < low || k0 > high)) {
#pragma unroll
                for (int nt = 0; nt < QKN; ++nt) mask_pair(nt);
            }
        }
        float bm0 = NegInf;
        float bm1 = NegInf;
#pragma unroll
        for (int nt = 0; nt < QKN; ++nt) {
            if constexpr (!Ring) { mask_pair(nt); }
            bm0 = fmaxf(bm0, fmaxf(s[nt][0], s[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(s[nt][2], s[nt][3]));
        }
        bm0 = warp_max<4>(bm0);
        bm1 = warp_max<4>(bm1);

        // A row with no visible key yet keeps m = -inf; its exponent base is pinned to 0 so that
        // exp2(-inf - base) is an exact zero instead of NaN.
        const float nm0    = fmaxf(m_run[0], bm0);
        const float nm1    = fmaxf(m_run[1], bm1);
        const float base0  = nm0 == NegInf ? 0.0f : __fmul_rn(nm0, scale_log2);
        const float base1  = nm1 == NegInf ? 0.0f : __fmul_rn(nm1, scale_log2);
        const float alpha0 = detail::causal_rescale(m_run[0], base0, scale_log2);
        const float alpha1 = detail::causal_rescale(m_run[1], base1, scale_log2);
        m_run[0]           = nm0;
        m_run[1]           = nm1;

        float bl0 = 0.0f;
        float bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < QKN; ++nt) {
            const float p00 = exp2_approx(__fmaf_rn(s[nt][0], scale_log2, -base0));
            const float p01 = exp2_approx(__fmaf_rn(s[nt][1], scale_log2, -base0));
            const float p10 = exp2_approx(__fmaf_rn(s[nt][2], scale_log2, -base1));
            const float p11 = exp2_approx(__fmaf_rn(s[nt][3], scale_log2, -base1));
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            if constexpr (Volta) {
                // P rows gid, gid + 8 at keys nt * 8 + 2 tig, + 1, as value_tile's A reads them.
                *reinterpret_cast<unsigned*>(vp + gid * Bc + nt * 8 + 2 * tig)       = pack_f16x2(p00, p01);
                *reinterpret_cast<unsigned*>(vp + (gid + 8) * Bc + nt * 8 + 2 * tig) = pack_f16x2(p10, p11);
            } else if constexpr (Sum16) {
                pa[nt >> 1][(nt & 1) * 2]     = pack_f16x2(p00, p01);
                pa[nt >> 1][(nt & 1) * 2 + 1] = pack_f16x2(p10, p11);
            } else {
                pa[nt >> 1][(nt & 1) * 2]     = mma_a_bf16(pack_bf16x2(p00, p01));
                pa[nt >> 1][(nt & 1) * 2 + 1] = mma_a_bf16(pack_bf16x2(p10, p11));
            }
        }
        l_run[0] = __fmaf_rn(l_run[0], alpha0, bl0);
        l_run[1] = __fmaf_rn(l_run[1], alpha1, bl1);
        if constexpr (Volta) { // value_tile rescales its own layout's rows
            if (tig == 0) {
                valpha[gid]     = alpha0;
                valpha[gid + 8] = alpha1;
            }
            __syncwarp();
            return;
        }
        if constexpr (FusedPV) {
            factor[0] = alpha0;
            factor[1] = alpha1;
            return;
        }
        const auto rescale = [](float x, float a) { return BytePrompt ? __fmul_rn(x, a) : x * a; };
#pragma unroll
        for (int n = 0; n < PVN; ++n) {
            acc[n][0] = rescale(acc[n][0], alpha0);
            acc[n][1] = rescale(acc[n][1], alpha0);
            acc[n][2] = rescale(acc[n][2], alpha1);
            acc[n][3] = rescale(acc[n][3], alpha1);
        }
    };

    // O += P V over this warp's slice.
    const auto value_tile = [&](const unsigned (&pa)[PVK][4]) {
#if NINFERNO_HMMA884
        if constexpr (Volta) {
            // acc[2 n2 + h][e] holds the 8 x 8 block's c[4 h + e] of dims pair n2: rows
            // 8 * (vq & 1) + (lane & 1) + (c & 2) + 4 * (lane >> 4), dims 16 n2 + 8 * (vq >> 1) +
            // (c & 4) + (lane & 2) + (c & 1). A is the lane's P row over four keys; B (V,
            // row-major) is key lane % 4 of four, four dims.
            const __half* vt = reinterpret_cast<const __half*>(gemma4_smem + Tile::PlaneBytes);
            const int r0     = 8 * (vq & 1) + (lane & 1) + 4 * (lane >> 4);
            const float al0  = valpha[r0];
            const float al1  = valpha[r0 + 2];
            unsigned pv[PVK][4][2];
#pragma unroll
            for (int pk = 0; pk < PVK; ++pk) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const uint2 a = *reinterpret_cast<const uint2*>(
                        vp + (8 * (vq & 1) + vj) * Bc + pk * 16 + kk * 4);
                    pv[pk][kk][0] = a.x;
                    pv[pk][kk][1] = a.y;
                }
            }
            float sums[PVN / 2][8]; // side by side, as the scores' are
#pragma unroll
            for (int n2 = 0; n2 < PVN / 2; ++n2) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sums[n2][i] = acc[2 * n2 + (i >> 2)][i & 3] * ((i & 2) ? al1 : al0);
                }
            }
#pragma unroll
            for (int pk = 0; pk < PVK; ++pk) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int key = pk * 16 + kk * 4 + (lane & 3);
#    pragma unroll
                    for (int n2 = 0; n2 < PVN / 2; ++n2) {
                        const int dim = wc * Geo::Slice + n2 * 16 + 8 * (vq >> 1) + 4 * (lane >> 4);
                        const uint2 b = *reinterpret_cast<const uint2*>(vt + at_value(key, dim));
                        mma_m8n8k4_f16_row_b(sums[n2], pv[pk][kk][0], pv[pk][kk][1], b.x, b.y);
                    }
                }
            }
#    pragma unroll
            for (int n2 = 0; n2 < PVN / 2; ++n2) {
#    pragma unroll
                for (int i = 0; i < 8; ++i) { acc[2 * n2 + (i >> 2)][i & 3] = sums[n2][i]; }
            }
            return;
        }
#endif
        const unsigned base = Ring ? v_lane + tile_at : v_lane;
        if constexpr (VDirect) {
            // FP8: V stays codes in shared memory. One ldmatrix.x4.trans reads, as 8x8 b16
            // matrices of (key, dim pair), keys (lo 8, hi 8) of the step x dim chunks (c, c+1); a
            // lane's word of each is keys 2t, 2t+1 of dim pair gid, so a byte permute gives the
            // even dim's and the odd dim's codes of keys 2t, 2t+1, 2t+8, 2t+9, widened with each
            // key's scale exactly as the shared-memory widening did.
            static_assert(PVN % 4 == 0);
            const unsigned code_lane =
                smem_base + static_cast<unsigned>(Tile::PlaneBytes + Tile::CodeOffset);
            const float* vscale = row_scales + Bc;
            const int mkey      = (lane & 7) + ((lane >> 3) & 1) * 8;
            const int mchunk    = (lane >> 4) & 1;
#pragma unroll
            for (int pk = 0; pk < PVK; ++pk) {
                const float2 s_lo = *reinterpret_cast<const float2*>(vscale + pk * 16 + 2 * tig);
                const float2 s_hi =
                    *reinterpret_cast<const float2*>(vscale + pk * 16 + 8 + 2 * tig);
                const int key = pk * 16 + mkey;
#pragma unroll
                for (int n4 = 0; n4 < PVN / 4; ++n4) {
                    const int col = wc * (Geo::Slice / 16) + 2 * n4 + mchunk;
                    unsigned lo0, hi0, lo1, hi1;
                    ldmatrix_x4_t(lo0, hi0, lo1, hi1,
                                  code_lane +
                                      static_cast<unsigned>(key * D + code_swizzle(key, col) * 16));
                    const uint2 e0 = detail::gemma4_fp8x4_to_bf16_keys(
                        __byte_perm(lo0, hi0, 0x6420), s_lo, s_hi);
                    const uint2 o0 = detail::gemma4_fp8x4_to_bf16_keys(
                        __byte_perm(lo0, hi0, 0x7531), s_lo, s_hi);
                    const uint2 e1 = detail::gemma4_fp8x4_to_bf16_keys(
                        __byte_perm(lo1, hi1, 0x6420), s_lo, s_hi);
                    const uint2 o1 = detail::gemma4_fp8x4_to_bf16_keys(
                        __byte_perm(lo1, hi1, 0x7531), s_lo, s_hi);
                    float (&a0)[4] = acc[4 * n4];
                    float (&a1)[4] = acc[4 * n4 + 1];
                    float (&a2)[4] = acc[4 * n4 + 2];
                    float (&a3)[4] = acc[4 * n4 + 3];
                    mma_bf16_prepared(a0[0], a0[1], a0[2], a0[3], pa[pk][0], pa[pk][1], pa[pk][2],
                                      pa[pk][3], e0.x, e0.y);
                    mma_bf16_prepared(a1[0], a1[1], a1[2], a1[3], pa[pk][0], pa[pk][1], pa[pk][2],
                                      pa[pk][3], o0.x, o0.y);
                    mma_bf16_prepared(a2[0], a2[1], a2[2], a2[3], pa[pk][0], pa[pk][1], pa[pk][2],
                                      pa[pk][3], e1.x, e1.y);
                    mma_bf16_prepared(a3[0], a3[1], a3[2], a3[3], pa[pk][0], pa[pk][1], pa[pk][2],
                                      pa[pk][3], o1.x, o1.y);
                }
            }
        } else if constexpr (Sum16) {
            unsigned half[PVN][2] = {};
#pragma unroll
            for (int pk = 0; pk < PVK; ++pk) {
#pragma unroll
                for (int n2 = 0; n2 < PVN / 2; ++n2) {
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4_t(b0, b1, b2, b3,
                                  base + static_cast<unsigned>(pk * 16 * RowBytes) +
                                      static_cast<unsigned>(((2 * n2 + v_hi) ^ swz) << 4));
                    mma_f16_acc16(half[2 * n2][0], half[2 * n2][1], pa[pk][0], pa[pk][1], pa[pk][2],
                                  pa[pk][3], b0, b1);
                    mma_f16_acc16(half[2 * n2 + 1][0], half[2 * n2 + 1][1], pa[pk][0], pa[pk][1],
                                  pa[pk][2], pa[pk][3], b2, b3);
                }
            }
#pragma unroll
            for (int n = 0; n < PVN; ++n) {
                const float2 top    = f16x2_floats(half[n][0]);
                const float2 bottom = f16x2_floats(half[n][1]);
                if constexpr (FusedPV) {
                    acc[n][0] = __fmaf_rn(acc[n][0], factor[0], top.x);
                    acc[n][1] = __fmaf_rn(acc[n][1], factor[0], top.y);
                    acc[n][2] = __fmaf_rn(acc[n][2], factor[1], bottom.x);
                    acc[n][3] = __fmaf_rn(acc[n][3], factor[1], bottom.y);
                } else {
                    acc[n][0] += top.x;
                    acc[n][1] += top.y;
                    acc[n][2] += bottom.x;
                    acc[n][3] += bottom.y;
                }
            }
        } else {
            // BF16 V (the other branch of VDirect: an `else`, so FP8's instances hold no
            // unreachable loop, nvcc #128).
#pragma unroll
            for (int pk = 0; pk < PVK; ++pk) {
#pragma unroll
                for (int n2 = 0; n2 < PVN / 2; ++n2) {
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4_t(b0, b1, b2, b3,
                                  base + static_cast<unsigned>(pk * 16 * RowBytes) +
                                      static_cast<unsigned>(((2 * n2 + v_hi) ^ swz) << 4));
                    mma_bf16_staged(acc[2 * n2][0], acc[2 * n2][1], acc[2 * n2][2], acc[2 * n2][3],
                                    pa[pk][0], pa[pk][1], pa[pk][2], pa[pk][3], b0, b1);
                    mma_bf16_staged(acc[2 * n2 + 1][0], acc[2 * n2 + 1][1], acc[2 * n2 + 1][2],
                                    acc[2 * n2 + 1][3], pa[pk][0], pa[pk][1], pa[pk][2], pa[pk][3],
                                    b2, b3);
                }
            }
        }
    };

    if constexpr (Ring) {
        // With three tiles every second warp of a scheduler adds the values of a tile up a step
        // late, before it scores the next: some warps want the tensor cores then while the others
        // work on exponents.
        const bool late     = Tiles > 2 && ((warp >> 2) & 1) != 0;
        const auto place_of = [&](int kb) {
            return static_cast<unsigned>((kb - t0) % Tiles) * Tile::SmemBytes;
        };
        const auto ask = [&](int kb) {
            if (kb >= t1) { return; }
            const int k0   = range_lo + kb * Bc;
            const int dead = kb == t0 || kWideBlock ? max(0, first_dead - (k0 - range_lo)) : 0;
            stage(false, k0, dead);
            stage(true, k0, dead);
        };
        const auto write = [&](int kb) {
            if (kb >= t1) { return; }
            put(false, place_of(kb));
            put(true, place_of(kb));
        };
        unsigned pa[PVK][4];
        ask(t0);
        write(t0);
        ask(t0 + 1);
        __syncthreads();
        for (int kb = t0; kb < t1; ++kb) {
            write(kb + 1); // over a tile that every warp has left
            ask(kb + 2);
            float s[QKN][4];
            if (late && kb > t0) {
                tile_at = place_of(kb - 1);
                value_tile(pa);
            }
            tile_at = place_of(kb);
            score_tile(s);
            softmax_tile(range_lo + kb * Bc, s, pa);
            if (!late) { value_tile(pa); }
            __syncthreads();
        }
        if (late && t1 > t0) { value_tile(pa); }
    } else if (t1 > t0) {
        stage(false, range_lo + t0 * Bc, first_dead);
        if constexpr (Ahead) { land(false); }
        cp_commit();
        stage(true, range_lo + t0 * Bc, first_dead);
        if constexpr (Ahead) { land(true); }
        cp_commit();
    }
    for (int kb = t0; kb < t1 && !Ring; ++kb) {
        const int k0 = range_lo + kb * Bc;
        cp_wait<1>(); // K(kb) landed; V(kb) may still be in flight
        __syncthreads();
        if constexpr (!KDirect) { widen(false); }
        float s[QKN][4];
        if constexpr (Ahead) {
            if (kb + 1 < t1) {
                stage(false, k0 + Bc, kWideBlock ? max(0, first_dead - (k0 + Bc - range_lo)) : 0);
            }
        }
        score_tile(s);
        __syncthreads(); // partial scores published; every warp is done reading K(kb)
        if (kb + 1 < t1) {
            if constexpr (Ahead) {
                land(false);
            } else {
                stage(false, k0 + Bc, kWideBlock ? max(0, first_dead - (k0 + Bc - range_lo)) : 0);
            }
        }
        cp_commit();
        unsigned pa[PVK][4];
        softmax_tile(k0, s, pa);
        cp_wait<1>(); // V(kb) landed; K(kb+1) may still be in flight
        __syncthreads();
        if constexpr (!VDirect) { widen(true); }
        if constexpr (Ahead) {
            if (kb + 1 < t1) {
                stage(true, k0 + Bc, kWideBlock ? max(0, first_dead - (k0 + Bc - range_lo)) : 0);
            }
        }
        value_tile(pa);
        __syncthreads(); // every warp is done reading V(kb)
        if (kb + 1 < t1) {
            if constexpr (Ahead) {
                land(true);
            } else {
                stage(true, k0 + Bc, kWideBlock ? max(0, first_dead - (k0 + Bc - range_lo)) : 0);
            }
        }
        cp_commit();
    }

    if constexpr (Chain) {
        if (t1 < n_tiles) {
#pragma unroll
            for (int n = 0; n < PVN; ++n) {
                __stcg(state + n * Threads + tid,
                       make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]));
            }
            __stcg(state + PVN * Threads + tid,
                   make_float4(m_run[0], m_run[1], l_run[0], l_run[1]));
            __threadfence();
            __syncthreads();
            if (tid == 0) { gemma4_store_release(args.chain_flags + chain_block, span + 1); }
            continue;
        }
    }

    if constexpr (Volta) {
        // The accumulators to the m16n8 lane layout the stores below read, through this warp's
        // 16 x Slice of the freed K/V planes, or of its own scratch where they are too small
        // (Tile::VoltaPlanes).
        __syncthreads();
        float* o = Tile::VoltaPlanes ? reinterpret_cast<float*>(gemma4_smem) + warp * 16 * Geo::Slice
                                     : reinterpret_cast<float*>(vp);
#pragma unroll
        for (int n2 = 0; n2 < PVN / 2; ++n2) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r   = 8 * (vq & 1) + (lane & 1) + (i & 2) + 4 * (lane >> 4);
                const int col = n2 * 16 + 8 * (vq >> 1) + (i & 4) + (lane & 2) + (i & 1);
                o[r * Geo::Slice + col] = acc[2 * n2 + (i >> 2)][i & 3];
            }
        }
        __syncwarp();
#pragma unroll
        for (int n = 0; n < PVN; ++n) {
            const float2 top = *reinterpret_cast<const float2*>(o + gid * Geo::Slice + n * 8 + 2 * tig);
            const float2 bot =
                *reinterpret_cast<const float2*>(o + (gid + 8) * Geo::Slice + n * 8 + 2 * tig);
            acc[n][0] = top.x;
            acc[n][1] = top.y;
            acc[n][2] = bot.x;
            acc[n][3] = bot.y;
        }
    }

    l_run[0] = warp_sum<4>(l_run[0]);
    l_run[1] = warp_sum<4>(l_run[1]);

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = row_base + wr * 16 + gid + 8 * r;
        if (row < 0 || row >= row_end) { continue; }
        if constexpr (!Partial) {
            const int token    = group.token(row);
            const int head     = kv_head * G + group.member(row);
            float total = l_run[r];
            if (args.sinks != nullptr) {
                // The sink's term against the row's exponent base (0 for a row that saw no key).
                const float base = m_run[r] == NegInf ? 0.0f : m_run[r] * scale_log2;
                total += exp2f(args.sinks[head] * 1.4426950408889634074f - base);
            }
            const float inv    = 1.0f / total;
            __nv_bfloat16* dst = row_.out +
                                 (static_cast<std::int64_t>(token) * args.q_heads + head) * D +
                                 wc * Geo::Slice + (VDirect ? 4 : 2) * tig;
            if constexpr (VDirect) {
#pragma unroll
                for (int c = 0; c < PVN / 2; ++c) {
                    store_vec(dst + c * 16,
                              make_uint2(
                                  pack_bf16x2(acc[2 * c][2 * r] * inv, acc[2 * c + 1][2 * r] * inv),
                                  pack_bf16x2(acc[2 * c][2 * r + 1] * inv,
                                              acc[2 * c + 1][2 * r + 1] * inv)));
                }
            } else {
#pragma unroll
                for (int n = 0; n < PVN; ++n) {
                    store_vec(dst + n * 8,
                              pack_bf16x2(acc[n][2 * r] * inv, acc[n][2 * r + 1] * inv));
                }
            }
        } else {
            const std::int64_t index =
                static_cast<std::int64_t>(split * args.kv_heads + kv_head) * rows_total + row;
            float* dst = row_.partial_acc + index * D + wc * Geo::Slice + (VDirect ? 4 : 2) * tig;
            if constexpr (VDirect) {
#pragma unroll
                for (int c = 0; c < PVN / 2; ++c) {
                    store_vec(dst + c * 16,
                              make_float4(acc[2 * c][2 * r], acc[2 * c + 1][2 * r],
                                          acc[2 * c][2 * r + 1], acc[2 * c + 1][2 * r + 1]));
                }
            } else {
#pragma unroll
                for (int n = 0; n < PVN; ++n) {
                    store_vec(dst + n * 8, make_float2(acc[n][2 * r], acc[n][2 * r + 1]));
                }
            }
            if (wc == 0 && tig == 0) {
                row_.partial_m[index] = m_run[r] == NegInf ? NegInf : m_run[r] * scale_log2;
                row_.partial_l[index] = l_run[r];
            }
        }
    }
    if constexpr (!Chain) { break; }
    } // per unit
}

// The partials of one output row fold in eight chains: chain c takes splits c, c + 8, ... in
// ascending order, then the chains add up in ascending order.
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
    if constexpr (Warps == 4 && Batch == 4) {
        // Own a stripe of 32 features across all sixteen splits.
        // The two FMAs in each chain precede the sum over chains.
        const int col     = static_cast<int>(blockIdx.x) * 128 + tid;
        const auto stat   = first_row + lane * split_stride;
        const float peak  = lane < active ? args.partial_m[stat] : NegInf;
        const float count = lane < active ? args.partial_l[stat] : 0.f;
        float x[16]{};
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (i < active && col < D)
                x[i] = args.partial_acc[(first_row + i * split_stride) * D + col];
        const float top    = warp_max(peak);
        const float w      = peak == NegInf ? 0.f : exp2_approx(peak - top);
        const float next_w = __shfl_xor_sync(kFullWarpMask, w, 8);
        const float next_l = __shfl_xor_sync(kFullWarpMask, count, 8);
        const float mass   = __fmaf_rn(next_w, next_l, __fmaf_rn(w, count, 0.f));
        float sum = 0.f, total = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float lo = __shfl_sync(kFullWarpMask, w, i);
            const float hi = __shfl_sync(kFullWarpMask, w, i + 8);
            sum += __fmaf_rn(hi, x[i + 8], __fmaf_rn(lo, x[i], 0.f));
            total += __shfl_sync(kFullWarpMask, mass, i);
        }
        if (args.sinks) total += exp2_approx(args.sinks[head] * kLog2E - top);
        if (col < D)
            row_.out[(static_cast<std::int64_t>(token) * args.q_heads + head) * D + col] =
                __float2bfloat16_rn(sum * (1.f / total));
        return;
    }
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

// Bit-exact row copy into a layer's storage: one thread per 16-byte chunk of K and of V. Column c
// of the call belongs to batch row c / row_tokens; a column past the row's stored count writes
// nothing.
template <int D>
__launch_bounds__(256) __global__
    void gemma4_kv_append_kernel(const __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ v,
                                 const std::int32_t* __restrict__ positions,
                                 __nv_bfloat16* __restrict__ cache_k,
                                 __nv_bfloat16* __restrict__ cache_v, std::int32_t tokens,
                                 std::int32_t kv_heads, std::int32_t row_tokens,
                                 detail::Gemma4KvAddress kv) {
    constexpr int RowChunks = D / 8;
    const std::int64_t chunk =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (chunk >= static_cast<std::int64_t>(tokens) * kv_heads * RowChunks) { return; }
    const std::int64_t row = chunk / RowChunks; // token * Hkv + head
    const int col          = static_cast<int>(chunk - row * RowChunks);
    const int token        = static_cast<int>(row / kv_heads);
    const int head         = static_cast<int>(row - static_cast<std::int64_t>(token) * kv_heads);
    const int batch_row    = token / row_tokens;
    if (!detail::gemma4_kv_stores(kv, batch_row, token - batch_row * row_tokens)) { return; }
    const int binding      = detail::gemma4_kv_binding(kv, batch_row);
    const int slot         = detail::gemma4_kv_slot(kv, binding, positions[token]);
    const std::int64_t dst = detail::gemma4_kv_plane_offset(kv, binding) +
                             (static_cast<std::int64_t>(head) * kv.capacity + slot) * D + col * 8;
    store_vec(cache_k + dst, load_vec<int4>(k + chunk * 8));
    store_vec(cache_v + dst, load_vec<int4>(v + chunk * 8));
}

// BF16 short calls with one column per block.
template <int D>
__launch_bounds__(256) __global__
    void gemma4_kv_column_kernel(const __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ v,
                                 const std::int32_t* __restrict__ positions,
                                 __nv_bfloat16* __restrict__ cache_k,
                                 __nv_bfloat16* __restrict__ cache_v, std::int32_t row_tokens,
                                 detail::Gemma4KvAddress kv) {
    constexpr int RowChunks = D / 8;
    // A CTA is exactly one column. No inputs are touched past stored.
    const int batch_row = blockIdx.y;
    const int token     = batch_row * row_tokens + blockIdx.x;
    const int head      = threadIdx.x / RowChunks;
    const int col       = threadIdx.x % RowChunks;
    const auto chunk    = static_cast<std::int64_t>(token) * blockDim.x + threadIdx.x;
    if (!detail::gemma4_kv_stores(kv, batch_row, static_cast<int>(blockIdx.x))) { return; }
    const int binding      = detail::gemma4_kv_binding(kv, batch_row);
    const int slot         = detail::gemma4_kv_slot(kv, binding, positions[token]);
    const std::int64_t dst = detail::gemma4_kv_plane_offset(kv, binding) +
                             (static_cast<std::int64_t>(head) * kv.capacity + slot) * D + col * 8;
    store_vec(cache_k + dst, load_vec<int4>(k + chunk * 8));
    store_vec(cache_v + dst, load_vec<int4>(v + chunk * 8));
}

// FP8 planes: one warp per row (one column of one KV head), which quantizes it with the row codec
// of fp8_row.cuh. Column c of the call belongs to batch row c / row_tokens; a column past the
// row's stored count writes nothing.
template <int D>
__launch_bounds__(256) __global__
    void gemma4_kv_append_fp8_kernel(const __nv_bfloat16* __restrict__ k,
                                     const __nv_bfloat16* __restrict__ v,
                                     const std::int32_t* __restrict__ positions,
                                     std::uint8_t* __restrict__ cache_k,
                                     std::uint8_t* __restrict__ cache_v,
                                     float* __restrict__ k_scale, float* __restrict__ v_scale,
                                     std::int32_t tokens, std::int32_t kv_heads,
                                     std::int32_t row_tokens, detail::Gemma4KvAddress kv) {
    constexpr int E = D / 32;
    const std::int64_t row =
        (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; // token*Hkv+head
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (row >= static_cast<std::int64_t>(tokens) * kv_heads) { return; } // warp-uniform
    const int token        = static_cast<int>(row / kv_heads);
    const int head         = static_cast<int>(row - static_cast<std::int64_t>(token) * kv_heads);
    const int batch_row    = token / row_tokens;
    if (!detail::gemma4_kv_stores(kv, batch_row, token - batch_row * row_tokens)) { return; }
    const int binding      = detail::gemma4_kv_binding(kv, batch_row);
    const int slot         = detail::gemma4_kv_slot(kv, binding, positions[token]);
    const std::int64_t dst = detail::gemma4_kv_plane_offset(kv, binding) / D +
                             static_cast<std::int64_t>(head) * kv.capacity + slot; // row index
#pragma unroll
    for (int plane = 0; plane < 2; ++plane) {
        const __nv_bfloat16* src = (plane == 0 ? k : v) + row * D + lane * E;
        float x[E];
#pragma unroll
        for (int j = 0; j < E; j += 2) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + j));
            x[j]           = f.x;
            x[j + 1]       = f.y;
        }
        detail::gemma4_fp8_store_row<E>((plane == 0 ? cache_k : cache_v) + dst * D,
                                        (plane == 0 ? k_scale : v_scale) + dst, x, lane);
    }
}

} // namespace ninferno::ops
