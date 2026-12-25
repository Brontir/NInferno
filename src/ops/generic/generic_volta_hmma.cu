// Volta's decode and speculative-verify widths (T = 1..32) on its tensor cores. sm_70 has no
// mma.sync of the shapes the register-MMA tiles issue (m16n8k16 BF16/F16, m16n8k32 s8): there those
// tiles run on FP32 FMAs over warp shuffles (ops/common/mma.cuh) and ggml's vector kernel re-reads
// the activation for every column on dp4a, so both grow with T and neither streams the weight at
// the DRAM rate (GV100, Qwen3.5-9B Q4_K_M, dflash:7 round: Q6_K LM head 163 GB/s, target verify
// 176-312 GB/s, of 870). Volta's one tensor-core shape is mma.m8n8k4 with f16 operands
// (HMMA.884): this kernel turns each weight code into f16 once, straight from the lane's own loads
// into an A fragment, and multiplies it against eight, sixteen or 32 token columns.
//
// The m8n8k4 fragments (PTX ISA): a warp runs four independent products, one per quad-pair q
// (lanes 4q..4q+3 and 16+4q..16+4q+3). Lane f of a quad-pair (f = lane % 4, + 4 for the high
// lanes) holds row f of A (k 0..3) and column f of B (k 0..3); accumulator i of a lane is row
// (lane & 1) + (i & 2) (+ 4 for the high lanes), column (i & 4) + (lane & 2) + (i & 1). Which four
// K positions the four k slots stand for is free, as long as A and B agree: so each lane takes the
// codes of its own bytes in the order they come out of them, and the CTA stages the activation in
// that order once (bf16 to f16, as the T >= 17 tiled route does).
//
// Layout: a warp holds eight weight rows (fragment row f = weight row f) and splits each 256-value
// superblock over its quad-pairs, 64 values each (the format's own runs of 32: Q4_K / Q5_K
// sub-blocks 2q and 2q+1, Q6_K quarters q % 2 and q % 2 + 2 of half q / 2, Q8 groups 2q and
// 2q+1, MXFP4 blocks 2q and 2q+1, NVFP4 16-value blocks 4q .. 4q+3). One code word (four bytes)
// gives two half2 per run: (byte 0, byte 2) and (byte 1, byte 3), so the staged activation swaps
// the middle two of every four values (the FP4 decoders keep that order: generic_volta_hmma.cuh).
//
// Arithmetic: the A operand is the code itself (less its zero point; Q4_K / Q5_K: plus 1024), an
// exact f16 integer, so the tensor cores sum exact products of codes and f16 activations in FP32
// over one scale group (16 or 32 values); the group's scale (and a K-quant's min against the
// group's activation sum) is applied in FP32 after it. Q4_K / Q5_K leave the 1024 the f16 bit
// trick puts under each code in the operand and take 1024 d times the group's activation sum off
// with the min, which already reads that sum (HK45::kBias): one FFMA a group instead of an HSUB2 a
// code pair. The accumulator then holds a sum ~2^7 larger; against FP64 the outputs' error over
// the reduced |w x| stayed as it was without the fold (GV100, K = 4096 / 17408, activations of
// one sign over all of K: max 3.5e-3 / 2.9e-3 both ways; check_volta_hmma_accuracy). No weight
// value is ever rounded to f16, whatever its scale. The groups add in K order, the quad-pairs'
// sums meet at the end in a fixed order ((q0 + q1) + (q2 + q3)): a token's bytes depend on its
// own column only, never on the call's T or its other tokens, and repeat run to run.
#include "core/device.h"
#include "core/device_class.h"
#include "ops/common/mma.cuh"
#include "ops/generic/compiled_codecs.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_volta_hmma.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninferno::ops::detail::generic {
namespace {

using namespace volta;

// Stage superblock `sb` of the activation as f16 in fragment order: run src of token t goes to
// quad-pair D / 2, half D % 2 of it (D = dest_run(src)), the middle two of every four swapped.
// For a format with a min term, also each staged run's sum over its 32 values (the f16 values the
// MMA multiplies, summed in FP32 in a fixed order) for token t: sums[t * 8 + D].
// Pre: x is volta_x_kernel's copy, f16 in that order already.
template <class F, int NTok>
__device__ __forceinline__ void stage_load(const GemmArgs& a, int sb, uint2 (&v)[NTok / 2]) {
    const auto* x = static_cast<const __nv_bfloat16*>(a.x);
#pragma unroll
    for (int i = 0; i < NTok / 2; ++i) {
        const int task = static_cast<int>(threadIdx.x) + i * kWarps * 32; // NTok * 64 tasks
        const int t    = task >> 6;
        const int g    = task & 63; // four-value group of the superblock
        // Zero past K (a Q8 row ends inside its last superblock; HQ8::load).
        v[i] = t < a.tokens && 256 * sb + 4 * g < a.k
                   ? *reinterpret_cast<const uint2*>(x + static_cast<std::int64_t>(t) * a.ldx +
                                                     256 * sb + 4 * g)
                   : make_uint2(0, 0);
    }
}

// A format whose 32-value blocks are decoded once (VoltaBlock).
template <class F>
inline constexpr bool kBlocks = requires { typename F::Block; };

template <class F, Epilogue E, int NG, int Ahead, bool Pre>
__global__ __launch_bounds__(kWarps * 32) void volta_hmma_kernel(GemmArgs a) {
#if NINFERNO_HMMA884
    constexpr int kSets   = E == Epilogue::SwiGlu ? 2 : 1;
    constexpr int kNTok   = 8 * NG;
    constexpr int kGroups = F::kGroups;
    constexpr int kSteps  = 16 / kGroups; // MMAs a scale group
    // Column groups whose partial sums a pass holds, and the passes over a scale group's MMAs.
    constexpr int kHalfGroups = NG < 2 ? NG : 2;
    constexpr int kHalves     = NG / kHalfGroups;
    static_assert(NG == 1 || NG == 2 || NG == 4, "volta_hmma_kernel: 8, 16 or 32 columns");
    __shared__ __align__(16) __half act[2][4 * kQuadStride<kNTok>];
    __shared__ float sums[2][F::kMin ? kNTok * sum_runs<F>() : 1];

    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int q     = (lane >> 2) & 3;
    const int f     = (lane & 3) + ((lane >> 4) << 2);
    const int l     = static_cast<int>(blockIdx.x) * kCtaRows + warp * kWarpRows + f; // A row
    const bool live = l < a.rows;
    const int sbs   = (a.k + 255) >> 8;
    // The lanes holding the A rows of this lane's accumulators: rows (lane & 1) + 4 (lane / 16)
    // and that + 2, in this quad-pair.
    const int src_a = 4 * q + (lane & 1) + ((lane >> 4) << 4);

    float acc[kSets][NG][8];
#    pragma unroll
    for (int s = 0; s < kSets; ++s)
#    pragma unroll
        for (int g = 0; g < NG; ++g)
#    pragma unroll
            for (int i = 0; i < 8; ++i) acc[s][g][i] = 0.0F;

    // The weight stream Ahead superblocks ahead: cur, then nx1 (and nx2) in flight. Little's law:
    // an SM needs ~5.7 KB in flight for the measured 660 GB/s over ~1000 cycles of latency at the
    // 1.44 GHz it runs under load (GV100), and a CTA keeps 32 rows of a superblock in flight (Q4_K
    // 4.6 KB, SwiGLU 9.2; the other formats' superblocks are larger). With two CTAs or more an SM
    // one superblock ahead covers it; the second one held 23 more registers a lane (gate/up
    // 160 -> 137) and added issue work to a loop that is issue-bound. A grid of fewer CTAs than
    // two an SM keeps the second (launch_format).
    F cur[kSets], nx1[kSets], nx2[kSets];
#    pragma unroll
    for (int s = 0; s < kSets; ++s) {
        const int row = a.row_begin + l + (s == 1 ? a.up_offset : 0);
        cur[s].clear();
        nx1[s].clear();
        nx2[s].clear();
        if (live) {
            cur[s].load(a, row, 0, q);
            if (Ahead == 2 && sbs > 1) nx1[s].load(a, row, 1, q);
        }
    }
    const void* table = nullptr;
    if constexpr (table_bytes<F>() > 0) {
        __shared__ __align__(16) unsigned char staged[table_bytes<F>()];
        F::stage_table(staged, static_cast<int>(threadIdx.x), kWarps * 32);
        table = staged;
    }
    uint2 xv[kNTok / 2];
    stage_load<F, kNTok>(a, 0, xv);
    stage_store<F, kNTok, Pre>(act[0], sums[0], xv);
    __syncthreads();

#    pragma unroll 1
    for (int sb = 0; sb < sbs; ++sb) {
        const bool more = sb + 1 < sbs;
#    pragma unroll
        for (int s = 0; s < kSets; ++s) {
            const int row = a.row_begin + l + (s == 1 ? a.up_offset : 0);
            if (Ahead == 1 && more && live) nx1[s].load(a, row, sb + 1, q);
            if (Ahead == 2 && sb + 2 < sbs && live) nx2[s].load(a, row, sb + 2, q);
        }
        if (more) stage_load<F, kNTok>(a, sb + 1, xv);

        const __half* at = act[sb & 1] + q * kQuadStride<kNTok>;
        VoltaBlock block[kSets];
#    pragma unroll
        for (int gr = 0; gr < kGroups; ++gr) {
            if constexpr (kBlocks<F>) {
                if (gr % (kGroups / 2) == 0) {
#    pragma unroll
                    for (int s = 0; s < kSets; ++s)
                        cur[s].decode(q, gr / (kGroups / 2), table, block[s]);
                }
            }
            // The group's scale (and min) of the accumulators' rows (after the first half's MMAs).
            float ds0[kSets], ds2[kSets], dm0[kSets], dm2[kSets];
            // At most two column groups' partial sums at a time (kHalfGroups): 32 columns run as
            // two halves of sixteen over the same group, the weight fragments decoded once a half.
#    pragma unroll
            for (int h = 0; h < kHalves; ++h) {
                float part[kSets][kHalfGroups][8];
#    pragma unroll
                for (int s = 0; s < kSets; ++s)
#    pragma unroll
                    for (int g = 0; g < kHalfGroups; ++g)
#    pragma unroll
                        for (int i = 0; i < 8; ++i) part[s][g][i] = 0.0F;
#    pragma unroll
                for (int st = 0; st < kSteps; ++st) {
                    const int m = gr * kSteps + st;
                    uint2 bf[kHalfGroups];
#    pragma unroll
                    for (int g = 0; g < kHalfGroups; ++g) {
                        bf[g] = *reinterpret_cast<const uint2*>(
                            at +
                            (m * kNTok + token_slot<kNTok>(m, 8 * (h * kHalfGroups + g) + f)) * 4);
                    }
#    pragma unroll
                    for (int s = 0; s < kSets; ++s) {
                        unsigned a0, a1;
                        if constexpr (kBlocks<F>) {
                            a0 = block[s].a[2 * (m & 7)];
                            a1 = block[s].a[2 * (m & 7) + 1];
                        } else {
                            cur[s].fragment(m, q, a0, a1);
                        }
#    pragma unroll
                        for (int g = 0; g < kHalfGroups; ++g)
                            mma_m8n8k4_f16(part[s][g], a0, a1, bf[g].x, bf[g].y);
                    }
                }
#    pragma unroll
                for (int s = 0; s < kSets; ++s) {
                    if (h == 0) { // from the lanes holding those rows
                        float ds, dm;
                        if constexpr (kBlocks<F>) {
                            ds = block[s].scale[gr % (kGroups / 2)];
                            dm = block[s].min[gr % (kGroups / 2)];
                        } else {
                            cur[s].scale(q, gr, ds, dm);
                        }
                        if constexpr (requires { F::kBias; }) dm = fmaf(F::kBias, ds, dm);
                        ds0[s] = __shfl_sync(0xffffffffU, ds, src_a);
                        ds2[s] = __shfl_sync(0xffffffffU, ds, src_a + 2);
                        dm0[s] = 0.0F;
                        dm2[s] = 0.0F;
                        if constexpr (F::kMin) {
                            dm0[s] = __shfl_sync(0xffffffffU, dm, src_a);
                            dm2[s] = __shfl_sync(0xffffffffU, dm, src_a + 2);
                        }
                    }
#    pragma unroll
                    for (int g = 0; g < kHalfGroups; ++g) {
                        const int cg = h * kHalfGroups + g; // the column group
#    pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float d = (i & 2) ? ds2[s] : ds0[s];
                            acc[s][cg][i] = fmaf(d, part[s][g][i], acc[s][cg][i]);
                            if constexpr (F::kMin) {
                                const int token = 8 * cg + (i & 4) + (lane & 2) + (i & 1);
                                const float xs  = sums[sb & 1][token * sum_runs<F>() +
                                                              kGroups * q + gr];
                                acc[s][cg][i] =
                                    fmaf(-((i & 2) ? dm2[s] : dm0[s]), xs, acc[s][cg][i]);
                            }
                        }
                    }
                }
            }
        }
        if (more) stage_store<F, kNTok, Pre>(act[(sb + 1) & 1], sums[(sb + 1) & 1], xv);
        __syncthreads();
#    pragma unroll
        for (int s = 0; s < kSets; ++s) {
            cur[s] = nx1[s];
            if (Ahead == 2) nx1[s] = nx2[s];
        }
    }

    // The quad-pairs' partial sums: ((q0 + q1) + (q2 + q3)) in every lane of the four.
#    pragma unroll
    for (int s = 0; s < kSets; ++s)
#    pragma unroll
        for (int g = 0; g < NG; ++g)
#    pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[s][g][i] += __shfl_xor_sync(0xffffffffU, acc[s][g][i], 4);
                acc[s][g][i] += __shfl_xor_sync(0xffffffffU, acc[s][g][i], 8);
            }
    // Quad-pair q stores accumulators 2q and 2q + 1.
    const int row0 = static_cast<int>(blockIdx.x) * kCtaRows + warp * kWarpRows;
#    pragma unroll
    for (int i = 0; i < 8; ++i) {
        if ((i >> 1) != q) continue;
        const int row = row0 + (lane & 1) + (i & 2) + ((lane >> 4) << 2);
        if (row >= a.rows) continue;
#    pragma unroll
        for (int g = 0; g < NG; ++g) {
            const int token = 8 * g + (i & 4) + (lane & 2) + (i & 1);
            if (token >= a.tokens) continue;
            // A format with a per-tensor scale (NVFP4's divisor): on each set's own row, as the
            // register MMA applies it (Decoder::row_scale).
            float value = acc[0][g][i];
            if constexpr (requires { F::row_scale(a, 0); })
                value *= F::row_scale(a, a.row_begin + row);
            if constexpr (E == Epilogue::SwiGlu) {
                float up = acc[kSets - 1][g][i];
                if constexpr (requires { F::row_scale(a, 0); })
                    up *= F::row_scale(a, a.row_begin + row + a.up_offset);
                value = generic_gate(a, value) * up;
            }
            store_output<E>(a, row, token, value);
        }
    }
#else
    __trap();
#endif
}

template <class F, Epilogue E, bool Pre>
void launch_format(const GemmArgs& args, cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>((args.rows + kCtaRows - 1) / kCtaRows);
    // Two CTAs an SM or more: one superblock ahead (volta_hmma_kernel). GV100 dflash:7 round:
    // gate/up (384 CTAs) 156.5 -> 152.6 us; a 4096-row add (128 CTAs) 71.1 -> 73.2 one ahead.
    const bool one_ahead = blocks >= 2U * static_cast<unsigned>(device_class().sms);
    if (args.tokens <= 8) {
        if (one_ahead) {
            volta_hmma_kernel<F, E, 1, 1, Pre><<<blocks, kWarps * 32, 0, stream>>>(args);
        } else {
            volta_hmma_kernel<F, E, 1, 2, Pre><<<blocks, kWarps * 32, 0, stream>>>(args);
        }
    } else if (args.tokens > 16) {
        // 32 columns: one superblock ahead whatever the grid (the accumulators of 32 columns hold
        // the registers a second one would take).
        volta_hmma_kernel<F, E, 4, 1, Pre><<<blocks, kWarps * 32, 0, stream>>>(args);
    } else if (one_ahead) {
        volta_hmma_kernel<F, E, 2, 1, Pre><<<blocks, kWarps * 32, 0, stream>>>(args);
    } else {
        volta_hmma_kernel<F, E, 2, 2, Pre><<<blocks, kWarps * 32, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class F, bool Pre>
void launch_epilogue(Epilogue epilogue, const GemmArgs& args, cudaStream_t stream) {
    switch (epilogue) {
    case Epilogue::Store:
        launch_format<F, Epilogue::Store, Pre>(args, stream);
        return;
    case Epilogue::AddResidual:
        launch_format<F, Epilogue::AddResidual, Pre>(args, stream);
        return;
    case Epilogue::SwiGlu:
        launch_format<F, Epilogue::SwiGlu, Pre>(args, stream);
        return;
    }
}

// The activation as every CTA of a call stages it (stage_store): f16, each four values
// (v0, v1, v2, v3) as (v0, v2, v1, v3), [T, K].
__global__ void volta_x_kernel(const __nv_bfloat16* x, int ldx, int k, int tokens, uint2* out) {
    const std::int64_t row   = k >> 2;
    const std::int64_t total = row * tokens;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t t = i / row;
        const uint2 v        = reinterpret_cast<const uint2*>(x + t * ldx)[i - t * row];
        out[i]               = make_uint2(bf16x2_to_f16x2(__byte_perm(v.x, v.y, 0x5410U)),
                                          bf16x2_to_f16x2(__byte_perm(v.x, v.y, 0x7632U)));
    }
}

} // namespace

void launch_volta_x(const GemmArgs& args, void* out, cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(args.k >> 2) * args.tokens;
    const auto blocks = static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 1024));
    volta_x_kernel<<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(args.x), args.ldx,
                                               args.k, args.tokens, static_cast<uint2*>(out));
    CUDA_CHECK(cudaGetLastError());
}

void launch_volta_hmma(WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                       cudaStream_t stream, bool staged_x) {
    switch (codec) {
#define NINFERNO_VOLTA_HMMA_CASE(CODEC, TYPE)                                                      \
    case WeightCodec::CODEC:                                                                       \
        if (staged_x) {                                                                            \
            launch_epilogue<TYPE, true>(epilogue, args, stream);                                   \
        } else {                                                                                   \
            launch_epilogue<TYPE, false>(epilogue, args, stream);                                  \
        }                                                                                          \
        return;
        NINFERNO_VOLTA_HMMA_CODECS(NINFERNO_VOLTA_HMMA_CASE)
#undef NINFERNO_VOLTA_HMMA_CASE
    default:
        throw std::invalid_argument("volta_hmma: unsupported codec");
    }
}

} // namespace ninferno::ops::detail::generic
