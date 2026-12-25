// Volta's decode and speculative-verify widths (T = 1..32) on its tensor cores. sm_70 has no
// mma.sync of the shapes the register-MMA tiles issue (m16n8k16 BF16/F16, m16n8k32 s8): there those
// tiles run on FP32 FMAs over warp shuffles (ops/common/mma.cuh) and ggml's vector kernel re-reads
// the activation for every column on dp4a, so both grow with T and neither streams the weight at
// the DRAM rate (GV100, Qwen3.8-27B UD-IQ2_XXS, MTP 3: a round of 8 columns 66.9 ms, of 32 447).
// Volta's one tensor-core shape is mma.m8n8k4 with f16 operands (HMMA.884): this kernel turns each
// weight code into f16 once, straight from the lane's own loads into an A fragment, and multiplies
// it against eight, sixteen or 32 token columns.
//
// The m8n8k4 fragments (PTX ISA): a warp runs four independent products, one per quad-pair q
// (lanes 4q..4q+3 and 16+4q..16+4q+3). Lane f of a quad-pair (f = lane % 4, + 4 for the high
// lanes) holds row f of A (k 0..3) and column f of B (k 0..3); accumulator i of a lane is row
// (lane & 1) + (i & 2) (+ 4 for the high lanes), column (i & 4) + (lane & 2) + (i & 1). Which four
// K positions the four k slots stand for is free, as long as A and B agree: so each lane takes the
// codes of its own bytes in the order they come out of them, and the activation is staged in that
// order once (bf16 to f16, as the T >= 17 tiled route does).
//
// Layout: a warp holds eight weight rows (fragment row f = weight row f) and splits each 256-value
// superblock over its quad-pairs, 64 values each: two blocks of 32, a block four entries of eight
// values, two MMAs (the formats: generic_volta_hmma.cuh). Four values (v0, v1, v2, v3) are the
// halves (v0, v2) and (v1, v3): what one PRMT or LOP3 makes of a word of four bytes or nibbles.
//
// The staged activation of a superblock is 512 bytes for every entry and column group: the B
// fragments of a warp's 32 lanes side by side, which a load takes without a bank conflict. A CTA
// works on one superblock (or one of each half of K) while it stages the next.
//
// A call of at most eight columns splits K over two sets of four warps. A lone warp waits: for its
// lookups, for each MMA of a chain, for the other warps at the end of a superblock - about 2,000
// clocks a superblock whatever its 360 instructions - and a grid of 5120 rows is two warps a
// scheduler. A second set halves the superblocks each goes through (GV100, IQ2_XXS 5120 x 14336: 83
// -> 63 us; gate and up of 14336 rows, whose grid does fill the SMs, 113 -> 108).
//
// Arithmetic: the A operand is the code itself (less its zero point, or with kBias in it), an
// exact f16 integer, so the tensor cores sum exact products of codes and f16 activations in FP32
// over one scale group (16 or 32 values); the group's scale (and a K-quant's min against the
// group's activation sum) is applied in FP32 after it. Q4_K / Q5_K leave the 1024 the f16 bit
// trick puts under each code in the operand and take 1024 d times the group's activation sum off
// with the min, which already reads that sum (HK45::kBias): one FFMA a group instead of an HSUB2 a
// code pair. The accumulator then holds a sum ~2^7 larger; against FP64 the outputs' error over
// the reduced |w x| stayed as it was without the fold (GV100, K = 4096 / 17408, activations of
// one sign over all of K: max 3.5e-3 / 2.9e-3 both ways; check_volta_hmma_accuracy). No weight
// value is ever rounded to f16, whatever its scale. The groups add in K order within each half of
// K (its superblocks, the first half the longer by one), the quad-pairs' sums meet in a fixed order
// ((q0 + q1) + (q2 + q3)), then the halves': whoever computes the halves, at every width. So a
// token's bytes depend on its own column only, never on the call's T or its other tokens, and
// repeat run to run.
#include "core/device.h"
#include "ops/common/mma.cuh"
#include "ops/generic/compiled_codecs.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_volta_hmma.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail::generic {
namespace {

using namespace volta;

// ---- The staged activation ----
// Superblock by superblock, 16-byte words: entry p (0..7: values 8 p .. 8 p + 7 of a quad-pair's
// 64) of column group g, then for quad-pair q and lane f of it the eight values of token 8 g + f.
// After them, for a format that takes sums (kSumRuns), FP32 sums of each run of 32 values (or of
// each of its halves) of the f16 values the MMAs multiply: of group g, run D, half h: eight tokens.
template <int NG>
inline constexpr int kActWords = 8 * NG * 32;
// How many sums a token's superblock has: none, 8 or 16.
template <class F>
__host__ __device__ constexpr int sum_runs() {
    if constexpr (F::kMin) {
        return F::kGroups == 4 ? 16 : 8;
    } else if constexpr (requires { F::kBias; }) {
        return 8;
    } else {
        return 0;
    }
}
template <int NG, int Sums>
inline constexpr int kStageWords = kActWords<NG> + NG * Sums * 2;

// Eight bf16 values in K order as an entry's two B fragments.
__device__ __forceinline__ uint4 entry_f16(uint4 v) {
    return make_uint4(bf16x2_to_f16x2(__byte_perm(v.x, v.y, 0x5410U)),
                      bf16x2_to_f16x2(__byte_perm(v.x, v.y, 0x7632U)),
                      bf16x2_to_f16x2(__byte_perm(v.z, v.w, 0x5410U)),
                      bf16x2_to_f16x2(__byte_perm(v.z, v.w, 0x7632U)));
}

__device__ __forceinline__ float entry_sum(uint4 e) {
    const float2 a = __half22float2(bits_h2(e.x)), b = __half22float2(bits_h2(e.y));
    const float2 c = __half22float2(bits_h2(e.z)), d = __half22float2(bits_h2(e.w));
    return ((a.x + b.x) + (a.y + b.y)) + ((c.x + d.x) + (c.y + d.y));
}

// A warp stages one run of 32 values of eight tokens: lane 8 e + f takes entry e of token f. `run`
// is where the run goes (quad-pair run / 2, block run % 2 of it); the published run that goes there
// is SourceRun's.
template <bool Quarters>
__device__ __forceinline__ int source_run(int run) {
    // Q6_K (HK6::dest_run, its own inverse).
    return Quarters ? 4 * (run >> 2) + 2 * (run & 1) + ((run >> 1) & 1) : run;
}
template <int NG, int Sums>
__device__ __forceinline__ void stage_run(uint4* to, int g, int run, int lane, uint4 v) {
    const int e = lane >> 3, f = lane & 7, p = 4 * (run & 1) + e;
    to[(p * NG + g) * 32 + 8 * (run >> 1) + f] = v;
    if constexpr (Sums > 0) {
        float* sums = reinterpret_cast<float*>(to + kActWords<NG>);
        float s     = entry_sum(v);
        s += __shfl_xor_sync(0xffffffffU, s, 8);
        if constexpr (Sums == 16) {
            if ((e & 1) == 0) sums[(g * 16 + 2 * run + (e >> 1)) * 8 + f] = s;
        } else {
            s += __shfl_xor_sync(0xffffffffU, s, 16);
            if (e == 0) sums[(g * 8 + run) * 8 + f] = s;
        }
    }
}

// The whole call's activation staged at once, for its CTAs to copy: zeros past its tokens and K.
template <int NG, int Sums, bool Quarters>
__global__ void volta_x_kernel(const __nv_bfloat16* x, int ldx, int k, int tokens, uint4* out) {
    const int lane = static_cast<int>(threadIdx.x) & 31, f = lane & 7;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int total = ((k + 255) >> 8) * NG * 8;
    for (int w = static_cast<int>(blockIdx.x) * warps + (static_cast<int>(threadIdx.x) >> 5);
         w < total; w += static_cast<int>(gridDim.x) * warps) {
        const int run = w & 7, g = (w >> 3) % NG, sb = (w >> 3) / NG;
        const int t = 8 * g + f, k0 = 256 * sb + 32 * source_run<Quarters>(run) + 8 * (lane >> 3);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < tokens && k0 < k) {
            v = entry_f16(*reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * ldx +
                                                          k0));
        }
        stage_run<NG, Sums>(out + static_cast<std::int64_t>(sb) * kStageWords<NG, Sums>, g, run,
                            lane, v);
    }
}

// The formats of the list as the tile takes them: the fragments of generic_volta_hmma.cuh through
// Fragments, the others are its own.
template <class H>
struct TileFormat {
    using type = Fragments<H>;
};
template <class H>
    requires requires { typename H::State; }
struct TileFormat<H> {
    using type = H;
};
template <class H>
inline constexpr bool kQuarters = std::is_same_v<H, HK6>;

// ---- The tile ----
// 32 rows, four warps of eight. NG column groups of eight. Split: four more warps, a set of four a
// half of K (else the CTA goes through both). Self: the CTA converts x itself (GemmArgs::x is the
// call's bf16); else x is volta_x_kernel's.
template <class H, Epilogue E, int NG, bool Split, bool Self>
__global__ __launch_bounds__((Split ? 2 : 1) * kWarps * 32) void volta_hmma_kernel(GemmArgs a) {
#if NINFERNO_HMMA884
    using F                = typename TileFormat<H>::type;
    constexpr int kSets    = E == Epilogue::SwiGlu ? 2 : 1;
    constexpr int kParts   = Split ? 2 : 1;
    constexpr int kHalf    = F::kGroups / 2;   // scale groups a block
    constexpr int kEntries = 4 / kHalf;        // entries a scale group
    constexpr int kSums    = sum_runs<F>();
    constexpr int kStage   = kStageWords<NG, kSums>;
    constexpr int kSetSize = kWarps * 32;      // threads that stage a superblock
    constexpr int kChunks  = kActWords<NG> / kSetSize; // words each of them stages
    // Split CTAs (at most eight columns) keep a second superblock of weights in flight.
    constexpr int kAhead   = Split ? 2 : 1;
    static_assert(NG == 1 || NG == 2 || NG == 4, "volta_hmma_kernel: 8, 16 or 32 columns");
    static_assert(!Self || NG == 1);
    __shared__ __align__(16) uint4 act[2][kParts][kStage];
    // Half 0's sums while the same warps go through half 1; Split: where the sets meet.
    __shared__ __align__(8) float2 first[kSets * NG][kSetSize];

    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread & 31;
    const int warp   = (thread >> 5) & (kWarps - 1);
    const int tid    = thread & (kSetSize - 1);
    const int part   = thread / kSetSize;
    const int q      = (lane >> 2) & 3;
    const int f      = (lane & 3) + ((lane >> 4) << 2);
    const int l      = static_cast<int>(blockIdx.x) * kCtaRows + warp * kWarpRows + f; // A row
    const bool live  = l < a.rows;
    const int sbs    = (a.k + 255) >> 8;
    const int half   = (sbs + 1) >> 1; // superblocks of K's first half
    // The lanes holding the A rows of this lane's accumulators: rows (lane & 1) + 4 (lane / 16)
    // and that + 2, in this quad-pair.
    const int src_a = 4 * q + (lane & 1) + ((lane >> 4) << 4);

    // The word of the sums this thread stages (more threads than words: each word by several).
    constexpr int kSumWords = kSums > 0 ? kStage - kActWords<NG> : 1;
    const int sum_word      = tid % kSumWords;

    const uint2* table = nullptr;
    if constexpr (F::kTableWords > 0) {
        __shared__ __align__(8) uint2 staged[F::kTableWords];
        F::table(staged, thread, kParts * kSetSize);
        table = staged;
    }

    // Superblock `sb` of each set's rows; past the call's rows and past K zeros.
    const auto weights = [&](F(&to)[kSets], int sb) {
#    pragma unroll
        for (int s = 0; s < kSets; ++s) {
            if (live && sb < sbs) {
                to[s].load(a, a.row_begin + l + (s == 1 ? a.up_offset : 0), sb, q);
            } else {
                to[s].clear();
            }
        }
    };
    uint4 xv[kChunks], xs = make_uint4(0, 0, 0, 0);
    const auto stage_load = [&](int sb) {
        const uint4 zero = make_uint4(0, 0, 0, 0);
        if constexpr (Self) {
#    pragma unroll
            for (int j = 0; j < kChunks; ++j) {
                const int run = warp + kWarps * j, t = lane & 7;
                const int k0  = 256 * sb + 32 * source_run<kQuarters<H>>(run) + 8 * (lane >> 3);
                xv[j]         = t < a.tokens && k0 < a.k
                                    ? *reinterpret_cast<const uint4*>(
                                          static_cast<const __nv_bfloat16*>(a.x) +
                                          static_cast<std::int64_t>(t) * a.ldx + k0)
                                    : zero;
            }
        } else {
            // K's own bound also where the loop's end implies it: without it ptxas makes the loop
            // of a CTA that goes through both halves one block, and starts these loads after half
            // of it (GV100, 32 columns: gate and up of 14336 x 5120 252 against 224 us).
            const bool in = Split ? sb < sbs : 256 * sb < a.k;
            const uint4* from =
                static_cast<const uint4*>(a.x) + static_cast<std::int64_t>(sb) * kStage + tid;
#    pragma unroll
            for (int j = 0; j < kChunks; ++j) xv[j] = in ? from[j * kSetSize] : zero;
            if constexpr (kSums > 0) xs = in ? from[kActWords<NG> - tid + sum_word] : zero;
        }
    };
    const auto stage_store = [&](int slot) {
        uint4* to = act[slot][part];
#    pragma unroll
        for (int j = 0; j < kChunks; ++j) {
            if constexpr (Self) {
                stage_run<NG, kSums>(to, 0, warp + kWarps * j, lane, entry_f16(xv[j]));
            } else {
                to[tid + j * kSetSize] = xv[j];
            }
        }
        if constexpr (!Self && kSums > 0) to[kActWords<NG> + sum_word] = xs;
    };

    float acc[kSets][NG][8];
    const auto clear = [&] {
#    pragma unroll
        for (int s = 0; s < kSets; ++s)
#    pragma unroll
            for (int g = 0; g < NG; ++g)
#    pragma unroll
                for (int j = 0; j < 8; ++j) acc[s][g][j] = 0.0F;
    };
    // A half's sums over the quad-pairs, ((q0 + q1) + (q2 + q3)); quad-pair q keeps accumulators 2q
    // and 2q + 1 of them, two outputs of each column group.
    float2 mine[kSets][NG];
    const auto reduce = [&] {
#    pragma unroll
        for (int s = 0; s < kSets; ++s)
#    pragma unroll
            for (int g = 0; g < NG; ++g) {
                float(&c)[8] = acc[s][g];
#    pragma unroll
                for (int j = 0; j < 8; ++j) {
                    c[j] += __shfl_xor_sync(0xffffffffU, c[j], 4);
                    c[j] += __shfl_xor_sync(0xffffffffU, c[j], 8);
                }
                mine[s][g] = q == 0   ? make_float2(c[0], c[1])
                             : q == 1 ? make_float2(c[2], c[3])
                             : q == 2 ? make_float2(c[4], c[5])
                                      : make_float2(c[6], c[7]);
            }
    };
    const auto put_aside = [&] {
#    pragma unroll
        for (int s = 0; s < kSets; ++s)
#    pragma unroll
            for (int g = 0; g < NG; ++g) first[s * NG + g][tid] = mine[s][g];
    };

    // A set of a Split CTA goes through its half (the second one's last superblock may be past K),
    // another CTA through both.
    const int begin = part * half, count = Split ? half : sbs;
    F cur[kSets], next[kSets], after[kSets];
    clear();
    weights(cur, begin);
    if constexpr (kAhead == 2) weights(next, begin + 1);
    stage_load(begin);
    stage_store(0);
    __syncthreads();
#    pragma unroll 1
    for (int i = 0; i < count; ++i) {
        const bool more = i + 1 < count;
        weights(kAhead == 2 ? after : next, begin + i + kAhead);
        if (more) stage_load(begin + i + 1);
        const uint4* staged = act[i & 1][part];
        const uint4* at     = staged + 8 * q + f;
        const float2* sums =
            reinterpret_cast<const float2*>(staged + kActWords<NG>) + (lane & 2) / 2;
#    pragma unroll
        for (int b = 0; b < 2; ++b) {
            typename F::State state[kSets];
#    pragma unroll
            for (int s = 0; s < kSets; ++s) cur[s].begin(q, b, state[s]);
#    pragma unroll
            for (int gr = 0; gr < kHalf; ++gr) {
                float sum[kSets][NG][8];
#    pragma unroll
                for (int s = 0; s < kSets; ++s)
#    pragma unroll
                    for (int g = 0; g < NG; ++g)
#    pragma unroll
                        for (int j = 0; j < 8; ++j) sum[s][g][j] = 0.0F;
#    pragma unroll
                for (int n = 0; n < kEntries; ++n) {
                    const int e = gr * kEntries + n;
                    unsigned v[kSets][4];
#    pragma unroll
                    for (int s = 0; s < kSets; ++s)
                        cur[s].entry(q, b, e, table, state[s], v[s]);
#    pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        const uint4 x = at[((4 * b + e) * NG + g) * 32];
#    pragma unroll
                        for (int s = 0; s < kSets; ++s) {
                            mma_m8n8k4_f16(sum[s][g], v[s][0], v[s][1], x.x, x.y);
                            mma_m8n8k4_f16(sum[s][g], v[s][2], v[s][3], x.z, x.w);
                        }
                    }
                }
#    pragma unroll
                for (int s = 0; s < kSets; ++s) {
                    // The group's scale (and min) of the accumulators' rows, from the lanes holding
                    // those rows.
                    float ds, dm;
                    cur[s].scales(q, b, gr, state[s], ds, dm);
                    if constexpr (requires { F::kBias; }) dm = fmaf(F::kBias, ds, dm);
                    const float ds0 = __shfl_sync(0xffffffffU, ds, src_a);
                    const float ds2 = __shfl_sync(0xffffffffU, ds, src_a + 2);
                    float dm0 = 0.0F, dm2 = 0.0F;
                    if constexpr (kSums > 0) {
                        dm0 = __shfl_sync(0xffffffffU, dm, src_a);
                        dm2 = __shfl_sync(0xffffffffU, dm, src_a + 2);
                    }
#    pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        float2 x0 = make_float2(0.0F, 0.0F), x1 = x0;
                        if constexpr (kSums > 0) {
                            const int run    = kSums == 16 ? 2 * (2 * q + b) + gr : 2 * q + b;
                            const float2* of = sums + (g * kSums + run) * 4;
                            x0               = of[0];
                            x1               = of[2];
                        }
#    pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc[s][g][j] = fmaf((j & 2) ? ds2 : ds0, sum[s][g][j], acc[s][g][j]);
                            if constexpr (kSums > 0) {
                                const float2 x = (j & 4) ? x1 : x0;
                                acc[s][g][j]   = fmaf(-((j & 2) ? dm2 : dm0),
                                                      (j & 1) ? x.y : x.x, acc[s][g][j]);
                            }
                        }
                    }
                }
            }
        }
        if (!Split && i + 1 == half) {
            reduce();
            put_aside();
            clear();
        }
        if (more) stage_store((i + 1) & 1);
        __syncthreads();
#    pragma unroll
        for (int s = 0; s < kSets; ++s) {
            cur[s] = next[s];
            if constexpr (kAhead == 2) next[s] = after[s];
        }
    }
    reduce();
    if constexpr (Split) {
        if (part == 0) put_aside();
        __syncthreads();
        if (part == 0) return;
    }
    const int row = static_cast<int>(blockIdx.x) * kCtaRows + warp * kWarpRows + (lane & 1) +
                    ((q & 1) << 1) + ((lane >> 4) << 2);
    if (row >= a.rows) return;
#    pragma unroll
    for (int g = 0; g < NG; ++g)
#    pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int token = 8 * g + ((q >> 1) << 2) + (lane & 2) + i;
            if (token >= a.tokens) continue;
            float value[kSets];
#    pragma unroll
            for (int s = 0; s < kSets; ++s) {
                const float2 h0 = first[s * NG + g][tid];
                value[s]        = i == 0 ? h0.x + mine[s][g].x : h0.y + mine[s][g].y;
                // A format with a per-tensor scale (NVFP4's divisor): on each set's own row, as
                // the register MMA applies it (Decoder::row_scale).
                if constexpr (requires { F::row_scale(a, 0); })
                    value[s] *= F::row_scale(a, a.row_begin + row + (s == 1 ? a.up_offset : 0));
            }
            float out = value[0];
            if constexpr (E == Epilogue::SwiGlu) out = generic_gate(a, out) * value[kSets - 1];
            store_output<E>(a, row, token, out);
        }
#else
    __trap();
#endif
}

template <class H, Epilogue E, int NG, bool Self>
void launch_tile(const GemmArgs& args, cudaStream_t stream) {
    constexpr bool kSplit = NG == 1;
    volta_hmma_kernel<H, E, NG, kSplit, Self>
        <<<static_cast<unsigned>((args.rows + kCtaRows - 1) / kCtaRows),
           (kSplit ? 2 : 1) * kWarps * 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <class H, int NG, bool Self>
void launch_epilogue(Epilogue epilogue, const GemmArgs& args, cudaStream_t stream) {
    switch (epilogue) {
    case Epilogue::Store:
        launch_tile<H, Epilogue::Store, NG, Self>(args, stream);
        return;
    case Epilogue::AddResidual:
        launch_tile<H, Epilogue::AddResidual, NG, Self>(args, stream);
        return;
    case Epilogue::SwiGlu:
        launch_tile<H, Epilogue::SwiGlu, NG, Self>(args, stream);
        return;
    }
}

template <class H, int NG>
void launch_staged(Epilogue epilogue, GemmArgs args, void* room, cudaStream_t stream) {
    const int runs   = ((args.k + 255) >> 8) * NG * 8; // a warp each, two a CTA
    const int blocks = std::min((runs + 1) / 2, 640);
    volta_x_kernel<NG, sum_runs<typename TileFormat<H>::type>(), kQuarters<H>><<<blocks, 64, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(args.x), args.ldx, args.k, args.tokens,
        static_cast<uint4*>(room));
    CUDA_CHECK(cudaGetLastError());
    args.x = room;
    launch_epilogue<H, NG, false>(epilogue, args, stream);
}

template <class H>
void launch_format(Epilogue epilogue, const GemmArgs& args, void* room, cudaStream_t stream) {
    // A call without room for its activation goes in parts of eight columns, whose CTAs convert
    // their own, and so does a short row of eight columns, whose few superblocks cost less so than
    // a launch does (GV100, IQ2_XXS 2048 x 1024: 9.0 against 10.8 us; 2048 x 5120: 19 to 22 against
    // 19 to 20). The same sums either way.
    if (room == nullptr || (args.tokens <= 8 && args.k <= kVoltaOwnStageMaxK)) {
        for (int t = 0; t < args.tokens; t += 8) {
            GemmArgs of = args;
            of.x        = static_cast<const __nv_bfloat16*>(args.x) +
                   static_cast<std::int64_t>(t) * args.ldx;
            of.tokens   = std::min(args.tokens - t, 8);
            for (int s = 0; s < args.segments; ++s)
                of.out[s] = static_cast<__nv_bfloat16*>(args.out[s]) +
                            static_cast<std::int64_t>(t) * args.ld[s];
            launch_epilogue<H, 1, true>(epilogue, of, stream);
        }
    } else if (args.tokens <= 8) {
        launch_staged<H, 1>(epilogue, args, room, stream);
    } else if (args.tokens <= 16) {
        launch_staged<H, 2>(epilogue, args, room, stream);
    } else {
        launch_staged<H, 4>(epilogue, args, room, stream);
    }
}

} // namespace

std::size_t volta_hmma_room_bytes(int k, int tokens) {
    if (tokens <= 8 && k <= kVoltaOwnStageMaxK) return 0;
    const std::size_t groups = tokens <= 8 ? 1 : tokens <= 16 ? 2 : 4;
    // The widest stage: Q2_K's sixteen sums a token.
    return static_cast<std::size_t>((k + 255) >> 8) * groups * (8 * 32 + 16 * 2) * 16;
}

void launch_volta_hmma(WeightCodec codec, Epilogue epilogue, const GemmArgs& args, void* room,
                       cudaStream_t stream) {
    switch (codec) {
#define NINFERNO_VOLTA_HMMA_CASE(CODEC, TYPE)                                                      \
    case WeightCodec::CODEC:                                                                       \
        launch_format<TYPE>(epilogue, args, room, stream);                                         \
        return;
        NINFERNO_VOLTA_HMMA_CODECS(NINFERNO_VOLTA_HMMA_CASE)
#undef NINFERNO_VOLTA_HMMA_CASE
    default:
        throw std::invalid_argument("volta_hmma: unsupported codec");
    }
}

} // namespace ninferno::ops::detail::generic
