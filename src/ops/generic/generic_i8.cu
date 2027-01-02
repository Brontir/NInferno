// Generic I8: Q4 / Q5 / Q6 G64 weights against int8 activations with one scale per 64-value group,
// the 4-bit code fed to the int8 MMA as its unsigned operand.
//
// out[t, n] = sum_g sx[t, g] * sw[n, g] * D[t, n, g], D = sum_{k in g} xq[t, k] * c[n, k], exact in
// int32. The MMA computes sum xq * u with u = c + Z (Z = 8 / 16 / 32: the code's top bit flipped,
// a valid u8; Q5 / Q6 take their high bits from the high plane); the zero point -Z * sum_k
// xq[t, k] (the quantizer's per-group sum) and the bias of the
// float trick sit in the accumulator's initial value, so two k32 MMAs chain one group and
// as_float(D) - 1.5 * 2^23 is the exact integer (|D| < 2^20). Then one FMUL and one FFMA per output
// element and group: two FP32 roundings, K groups ascending, K never split, so a token's bytes do
// not depend on its call's width or tile (route_is_token_invariant); they differ from the W4A8
// tiles' (one activation scale per 32 values).
//
// The quantizer writes each 64-group's int8 values in a k-permutation: position 32j + 16h + 4t + i
// holds value 16t + 8j + 2i + h, so the B fragment of lane (n, t) at k-step j is the low (b0) or
// high (b1) nibbles of word j of the row's eight code bytes at 8t: an AND and a shift of the
// weight's own bytes, no repacking. Tokens are padded to whole 256-token tiles with zero codes,
// scales and sums, so the kernel loads no partial tile.
//
// CTA: WT x WN warps of 64 tokens x 64 weight rows (4 x 8 m16n8k32 tiles), K stage = one group,
// Stages-deep cp.async ring; the weight scales of 8 groups are loaded as one 16-byte run per row
// into a two-chunk ring. 255 registers, no spill (ptxas, sm_86 / 89 / 120a). Measured
// (27B shapes, T 512..4096): RTX 3090 0.49..0.57 of its measured int8 MMA peak
// (140..162 TOP/s against 97 for the best W4A8 tile), RTX 4090 0.53, RTX 5070 Ti 0.51..0.54.
#include "core/per_device.h"
#include "core/device.h"
#include "ops/common/arch_limits.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_i8_schedules.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <stdexcept>

namespace ninferno::ops::detail::generic {
namespace {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define NINFERNO_I8_KERNELS 1
#endif

template <int WT, int WN, int Stages, int Bits>
struct I8Tile {
    static constexpr int kT          = 64 * WT; // tokens per CTA
    static constexpr int kN          = 64 * WN; // weight rows per CTA
    static constexpr int kStages     = Stages;
    static constexpr int kThreads    = 32 * WT * WN;
    static_assert(kThreads % 32 == 0); // whole warps; also keeps nvcc #177 quiet
    static constexpr int kHigh       = Bits == 4 ? 0 : Bits == 5 ? 8 : 16; // high-plane bytes a group
    static constexpr int kAStage     = kT * 64;    // int8 activation, one group per token
    static constexpr int kBStage     = kN * 32;    // low nibbles, 32 bytes per row and group
    static constexpr int kHStage     = kN * kHigh; // Q5 / Q6: the high bits of the codes
    static constexpr int kSxStage    = kT * 4;     // fp32 activation scale per token
    static constexpr int kSumStage   = kT * 4;     // int32 activation sum per token
    static constexpr int kHOffset    = kAStage + kBStage;
    static constexpr int kSxOffset   = kHOffset + kHStage;
    static constexpr int kSumOffset  = kSxOffset + kSxStage;
    static constexpr int kStageBytes = kSumOffset + kSumStage;
    static constexpr int kRingBytes  = 2 * kN * 8 * 2; // fp16 weight scales, 2 chunks of 8 groups
    static constexpr int kSmemBytes  = kStages * kStageBytes + kRingBytes;
    // The family's record (family_facts.h), which the price reads: a stage is one group of
    // stage_k values.
    static_assert(kAStage == kT * kI8MmaFacts.stage_k &&
                  kAStage + kSxStage + kSumStage == kT * kI8MmaFacts.stage_token_bytes &&
                  kBStage == kN * kI8MmaFacts.stage_row_bytes);
};

__device__ __forceinline__ unsigned i8_smem(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void i8_cp16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void i8_cp8(unsigned dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void i8_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void i8_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void i8_ldsm_x4(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void i8_mma(int (&d)[4], const unsigned (&a)[4], unsigned b0,
                                       unsigned b1) {
#ifdef NINFERNO_I8_KERNELS
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// The high bits of a lane's eight values at a k-step (values 16t + 8j + m, m = 0..7) moved to the
// bits above the nibble of the B fragment's bytes: b0 takes the even m (byte i: m = 2i), b1 the
// odd. Q5: one bit per value (bit m of the plane's byte 2t + j) to bit 4; Q6: two (bits 2m, 2m + 1
// of the plane's 16 bits at 4t + 2j) to bits 4..5.
__device__ __forceinline__ unsigned i8_spread_bits(unsigned four) { // bits 0..3 -> bit 4 of bytes
    return ((four * 0x00204081U) & 0x01010101U) << 4;
}
__device__ __forceinline__ unsigned i8_even_bits(unsigned b) { // bits 0, 2, 4, 6 -> 0..3
    b &= 0x55U;
    b = (b | (b >> 1)) & 0x33U;
    return (b | (b >> 2)) & 0x0fU;
}
__device__ __forceinline__ unsigned i8_spread_pairs(unsigned h) { // pairs at 0, 4, 8, 12 -> bits 4..5 of bytes
    h &= 0x3333U;
    h = (h & 0x0033U) | ((h & 0x3300U) << 8);         // 0, 4, 16, 20
    h = (h & 0x00030003U) | ((h & 0x00300030U) << 4); // 0, 8, 16, 24
    return h << 4;
}

// Position of value v of a 64-group in the activation's k-permutation.
__host__ __device__ constexpr int i8_position(int v) {
    return 32 * ((v >> 3) & 1) + 16 * (v & 1) + 4 * (v >> 4) + ((v >> 1) & 3);
}

// One thread per (token, group) of the padded token range: the group's int8 codes rint(x*127/amax)
// in the k-permutation, the scale amax/127 and the codes' integer sum, [groups][padded tokens].
// The group and the CTA are the kernel's own constants below, which its indexing, its launch
// bounds, its launch and the cost model's counts (the asserts after it) all read.
constexpr int kI8QuantGroup   = 64;  // values a thread quantizes: one activation scale group
constexpr int kI8QuantThreads = 256; // threads a CTA
using I8QuantCodes            = unsigned[kI8QuantGroup / 4]; // a group's int8 codes, packed
constexpr int kI8QuantLoads   = kI8QuantGroup * sizeof(__nv_bfloat16) / sizeof(uint4);
constexpr int kI8QuantStores  = sizeof(I8QuantCodes) / sizeof(uint4);

__global__ __launch_bounds__(kI8QuantThreads) void i8_quantize_kernel(
    const __nv_bfloat16* __restrict__ x, int ldx, int k, int tokens, int padded,
    std::int8_t* __restrict__ codes, float* __restrict__ scales, int* __restrict__ sums) {
    const int groups         = k / kI8QuantGroup;
    const std::int64_t task  = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (task >= static_cast<std::int64_t>(padded) * groups) return;
    const int group = static_cast<int>(task / padded);
    const int token = static_cast<int>(task - static_cast<std::int64_t>(group) * padded);
    I8QuantCodes words = {};
    float amax         = 0.0F;
    int qsum           = 0;
    if (token < tokens) {
        float v[kI8QuantGroup];
        const auto* p = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(token) * ldx +
                                                       group * kI8QuantGroup);
#pragma unroll
        for (int i = 0; i < kI8QuantLoads; ++i) {
            const uint4 w       = p[i];
            const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[8 * i + 2 * j]     = __uint_as_float(u[j] << 16);
                v[8 * i + 2 * j + 1] = __uint_as_float(u[j] & 0xffff0000U);
            }
        }
#pragma unroll
        for (int i = 0; i < kI8QuantGroup; ++i) amax = fmaxf(amax, fabsf(v[i]));
        const float inv = amax > 0.0F ? 127.0F / amax : 0.0F;
#pragma unroll
        for (int i = 0; i < kI8QuantGroup; ++i) {
            const int q   = max(-127, min(127, __float2int_rn(v[i] * inv)));
            const int pos = i8_position(i);
            words[pos >> 2] |= (static_cast<unsigned>(q) & 0xffU) << (8 * (pos & 3));
            qsum += q;
        }
    }
    auto* dst = reinterpret_cast<uint4*>(codes + static_cast<std::int64_t>(token) * k +
                                         group * kI8QuantGroup);
#pragma unroll
    for (int i = 0; i < kI8QuantStores; ++i)
        dst[i] = make_uint4(words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]);
    scales[task] = amax / 127.0F;
    sums[task]   = qsum;
}

// Four lanes load a 64-value group. The lane index is the t field
// of the product's byte permutation. Each CTA still quantizes 256 groups.
// The padded token count is a multiple of 256, so every CTA belongs to
// one group and four sweeps cover the slab without a partial warp.
static_assert(i8_padded_tokens(1) == kI8QuantThreads);

__global__ __launch_bounds__(kI8QuantThreads) void i8_group_kernel(
    const __nv_bfloat16* __restrict__ x, int ldx, int k, int tokens, int padded,
    std::int8_t* __restrict__ codes, float* __restrict__ scales, int* __restrict__ sums) {
    constexpr int Width = 4;
    constexpr int per   = kI8QuantGroup / Width;
    static_assert(kI8QuantGroup == Width * 16);
    const auto base = static_cast<std::int64_t>(blockIdx.x) * kI8QuantThreads;
    const int group = static_cast<int>(base / padded);
    const int row   = static_cast<int>(base - static_cast<std::int64_t>(group) * padded);

    const int lane = threadIdx.x & (Width - 1);
#pragma unroll 1
    for (int it = 0; it < Width; ++it) {
        const int token         = row + (threadIdx.x / Width) + it * kI8QuantThreads / Width;
        const auto first        = static_cast<std::int64_t>(token) * ldx + group * 64 + lane * per;
        const auto at           = static_cast<std::int64_t>(token) * k + group * 64;
        float peak              = 0.f;
        unsigned words[per / 4] = {};
        int sum                 = 0;
        if (token < tokens) {
            float v[per];
            float peaks[4] = {};
#pragma unroll
            for (int i = 0; i < per / 8; ++i) {
                const auto p       = reinterpret_cast<const uint4*>(x + first)[i];
                const unsigned w[] = {p.x, p.y, p.z, p.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float lo             = __uint_as_float(w[j] << 16),
                          hi             = __uint_as_float(w[j] & 0xffff0000U);
                    v[8 * i + 2 * j]     = lo;
                    v[8 * i + 2 * j + 1] = hi;
                    peaks[j]             = fmaxf(peaks[j], fmaxf(fabsf(lo), fabsf(hi)));
                }
            }
            peak              = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
            constexpr int one = 0x01010101;
            const auto mask   = 0xfU << (threadIdx.x & 28);
            peak              = fmaxf(peak, __shfl_xor_sync(mask, peak, 2, 4));
            peak              = fmaxf(peak, __shfl_xor_sync(mask, peak, 1, 4));
            const float inv   = peak > 0.f ? 127.f / peak : 0.f;
#pragma unroll
            for (int i = 0; i < per / 4; ++i) {
                unsigned word = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int pos = 8 * (i >> 1) + (i & 1);
                    const int q   = max(-127, min(127, __float2int_rn(v[pos + 2 * j] * inv)));
                    word |= (static_cast<unsigned>(q) & 0xffU) << (8 * j);
                }
                words[i] = word;
                sum      = __dp4a(static_cast<int>(word), one, sum);
            }
            sum += __shfl_xor_sync(mask, sum, 2, 4);
            sum += __shfl_xor_sync(mask, sum, 1, 4);
        }
        auto* p = reinterpret_cast<unsigned*>(codes + at);
#pragma unroll
        for (int i = 0; i < 4; ++i) p[i * 4 + lane] = words[i];
        if (lane == 0) {
            const auto idx = static_cast<std::int64_t>(group) * padded + token;
            scales[idx]    = peak / 127.f;
            sums[idx]      = sum;
        }
    }
}

// Keep both small grids and the widths covered by the relative
// ranking on their original kernel.
auto i8_packer(std::int64_t tasks, int tokens) {
    const auto blocks = tasks / kI8QuantThreads;
    return tokens > 128 && blocks >= 2LL * device_class().sms ? i8_group_kernel
                                                              : i8_quantize_kernel;
}

// Both kernels move the same bytes per group and cover the same
// 256 groups per CTA. The cooperative one splits each 16-byte code
// store into four adjacent words. Counts below use stock packet sizes.
// The quantizer's DRAM bytes and grid, counted from the kernel above for the cost model
// (route_cost::kQuantI8BytesPerValue / kQuantI8PadBytesPerValue / kQuantThreadsPerCta, #613
// PR-8a): a thread's group of a real token reads its kI8QuantGroup BF16 values (kI8QuantLoads
// uint4 loads) and writes its codes (kI8QuantStores uint4 stores of I8QuantCodes), an FP32 scale
// and an int32 sum; a padding token's group writes the same and reads nothing. The group is the
// tiles' activation scale group (i8_position's k-permutation, kI8StageK). A change of the group,
// the loads, the stores or the CTA breaks these.
static_assert(kI8QuantLoads * sizeof(uint4) == kI8QuantGroup * sizeof(__nv_bfloat16));
static_assert(kI8QuantStores * sizeof(uint4) == sizeof(I8QuantCodes));
static_assert(sizeof(I8QuantCodes) == kI8QuantGroup * sizeof(std::int8_t));
static_assert(kI8QuantGroup == route_cost::kI8StageK.value());
static_assert(route_cost::kQuantI8BytesPerValue.value() ==
              (static_cast<double>(kI8QuantLoads * sizeof(uint4)) + sizeof(I8QuantCodes) +
               sizeof(float) + sizeof(int)) /
                  kI8QuantGroup);
static_assert(route_cost::kQuantI8PadBytesPerValue.value() ==
              static_cast<double>(sizeof(I8QuantCodes) + sizeof(float) + sizeof(int)) /
                  kI8QuantGroup);
static_assert(route_cost::kQuantThreadsPerCta.value() == kI8QuantThreads);

template <int WT, int WN, int Stages, int Bits, Epilogue E>
__global__ void __launch_bounds__(32 * WT * WN, 1)
    i8_kernel(GemmArgs a, const std::int8_t* __restrict__ xq, const float* __restrict__ sx_plane,
              const int* __restrict__ sum_plane, int padded) {
#ifdef NINFERNO_I8_KERNELS
    using L                = I8Tile<WT, WN, Stages, Bits>;
    constexpr bool kSwiGlu = E == Epilogue::SwiGlu;
    constexpr int kZero    = 1 << (Bits - 1); // the offset that makes a two's-complement code a u8
    extern __shared__ __align__(128) unsigned char i8_shared[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_t = warp % WT, warp_n = warp / WT;
    const int gid = lane >> 2, tig = lane & 3;
    const int t0        = blockIdx.x * L::kT;
    const int block_row = blockIdx.y;
    const int groups    = a.k / 64;
    unsigned char* ring = i8_shared + L::kStages * L::kStageBytes;
    const auto* scale_plane = reinterpret_cast<const __half*>(a.scales);

    // The parent weight row of tile row r (SwiGLU: gate and up rows interleave by 8, as the W4A8
    // tiles'); rows past the call's end read its last row and are dropped at the store.
    const auto parent_row = [&](int r) {
        const int local = w4a4_local_row<kSwiGlu, L::kN>(block_row, r);
        const int up    = kSwiGlu && ((r >> 3) & 1) ? a.up_offset : 0;
        return static_cast<std::int64_t>(a.row_begin + min(local, a.rows - 1) + up);
    };
    const auto issue = [&](int g) {
        unsigned char* st     = i8_shared + (g % L::kStages) * L::kStageBytes;
        const unsigned a_base = i8_smem(st);
        for (int q = tid; q < L::kT * 4; q += L::kThreads) {
            const int row = q >> 2, c = q & 3;
            i8_cp16(a_base + row * 64 + 16 * (c ^ ((row >> 1) & 3)),
                    xq + static_cast<std::int64_t>(t0 + row) * a.k + g * 64 + 16 * c);
        }
        for (int q = tid; q < L::kN * 2; q += L::kThreads) {
            const int row = q >> 1, half = q & 1;
            i8_cp16(i8_smem(st + L::kAStage) + row * 32 + 16 * half,
                    a.codes + (parent_row(row) * a.groups_per_row + g) * 32 + 16 * half);
        }
        if constexpr (L::kHigh == 8) {
            for (int row = tid; row < L::kN; row += L::kThreads)
                i8_cp8(i8_smem(st + L::kHOffset) + row * 8,
                       a.high + (parent_row(row) * a.groups_per_row + g) * 8);
        } else if constexpr (L::kHigh == 16) {
            for (int row = tid; row < L::kN; row += L::kThreads)
                i8_cp16(i8_smem(st + L::kHOffset) + row * 16,
                        a.high + (parent_row(row) * a.groups_per_row + g) * 16);
        }
        for (int q = tid; q < L::kT / 2; q += L::kThreads) {
            if (q < L::kT / 4) {
                i8_cp16(i8_smem(st + L::kSxOffset) + 16 * q,
                        sx_plane + static_cast<std::int64_t>(g) * padded + t0 + 4 * q);
            } else {
                const int r = q - L::kT / 4;
                i8_cp16(i8_smem(st + L::kSumOffset) + 16 * r,
                        sum_plane + static_cast<std::int64_t>(g) * padded + t0 + 4 * r);
            }
        }
        if (g % 8 == 0) {
            for (int row = tid; row < L::kN; row += L::kThreads)
                i8_cp16(i8_smem(ring + ((g / 8) & 1) * L::kN * 16) + row * 16,
                        scale_plane + parent_row(row) * a.groups_per_row + g);
        }
    };

    float acc[4][8][4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[m][j][e] = 0.0f;

#pragma unroll
    for (int s = 0; s < L::kStages - 1; ++s) {
        if (s < groups) issue(s);
        i8_commit();
    }
#pragma unroll 1
    for (int g = 0; g < groups; ++g) {
        i8_wait<L::kStages - 2>();
        __syncthreads();
        if (g + L::kStages - 1 < groups) issue(g + L::kStages - 1);
        i8_commit();

        const unsigned char* st = i8_shared + (g % L::kStages) * L::kStageBytes;
        const float* sxs = reinterpret_cast<const float*>(st + L::kSxOffset);
        const int* sus   = reinterpret_cast<const int*>(st + L::kSumOffset);
        const __half* sws =
            reinterpret_cast<const __half*>(ring + ((g / 8) & 1) * L::kN * 16) + (g & 7);
        float sx[4][2];
        int init[4][2];
        unsigned af[4][2][4];
        const unsigned a_base = i8_smem(st);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int tok = warp_t * 64 + m * 16 + gid;
            sx[m][0]   = sxs[tok];
            sx[m][1]   = sxs[tok + 8];
            init[m][0] = 0x4B400000 - kZero * sus[tok];
            init[m][1] = 0x4B400000 - kZero * sus[tok + 8];
            const int mat = lane >> 3, r = lane & 7;
            const int row = warp_t * 64 + m * 16 + (mat & 1) * 8 + r;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = 2 * j + (mat >> 1);
                i8_ldsm_x4(af[m][j], a_base + row * 64 + 16 * (c ^ ((row >> 1) & 3)));
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int brow = warp_n * 64 + j * 8 + gid;
            const uint2 w = *reinterpret_cast<const uint2*>(st + L::kAStage + brow * 32 + 8 * tig);
            unsigned b00, b01, b10, b11;
            if constexpr (Bits == 4) {
                const unsigned x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
                b00 = x0 & 0x0F0F0F0Fu, b01 = (x0 >> 4) & 0x0F0F0F0Fu;
                b10 = x1 & 0x0F0F0F0Fu, b11 = (x1 >> 4) & 0x0F0F0F0Fu;
            } else if constexpr (Bits == 5) {
                const unsigned h = *reinterpret_cast<const unsigned short*>(
                    st + L::kHOffset + brow * 8 + 2 * tig);
                b00 = ((w.x & 0x0F0F0F0Fu) | i8_spread_bits(i8_even_bits(h))) ^ 0x10101010u;
                b01 = (((w.x >> 4) & 0x0F0F0F0Fu) | i8_spread_bits(i8_even_bits(h >> 1))) ^ 0x10101010u;
                b10 = ((w.y & 0x0F0F0F0Fu) | i8_spread_bits(i8_even_bits(h >> 8))) ^ 0x10101010u;
                b11 = (((w.y >> 4) & 0x0F0F0F0Fu) | i8_spread_bits(i8_even_bits(h >> 9))) ^ 0x10101010u;
            } else {
                const unsigned h =
                    *reinterpret_cast<const unsigned*>(st + L::kHOffset + brow * 16 + 4 * tig);
                b00 = ((w.x & 0x0F0F0F0Fu) | i8_spread_pairs(h)) ^ 0x20202020u;
                b01 = (((w.x >> 4) & 0x0F0F0F0Fu) | i8_spread_pairs(h >> 2)) ^ 0x20202020u;
                b10 = ((w.y & 0x0F0F0F0Fu) | i8_spread_pairs(h >> 16)) ^ 0x20202020u;
                b11 = (((w.y >> 4) & 0x0F0F0F0Fu) | i8_spread_pairs(h >> 18)) ^ 0x20202020u;
            }
            const int ocol  = warp_n * 64 + j * 8 + 2 * tig;
            const float swa = __half2float(sws[ocol * 8]);
            const float swb = __half2float(sws[(ocol + 1) * 8]);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                int d[4] = {init[m][0], init[m][0], init[m][1], init[m][1]};
                i8_mma(d, af[m][0], b00, b01);
                i8_mma(d, af[m][1], b10, b11);
                acc[m][j][0] = fmaf(__int_as_float(d[0]) - 12582912.0f, sx[m][0] * swa, acc[m][j][0]);
                acc[m][j][1] = fmaf(__int_as_float(d[1]) - 12582912.0f, sx[m][0] * swb, acc[m][j][1]);
                acc[m][j][2] = fmaf(__int_as_float(d[2]) - 12582912.0f, sx[m][1] * swa, acc[m][j][2]);
                acc[m][j][3] = fmaf(__int_as_float(d[3]) - 12582912.0f, sx[m][1] * swb, acc[m][j][3]);
            }
        }
    }
    i8_wait<0>();
    // C fragment: tokens g, g + 8 of each m tile; tile rows 2t, 2t + 1 of each n tile.
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int tok0 = t0 + warp_t * 64 + m * 16 + gid;
#pragma unroll
        for (int j = 0; j < 8; j += (kSwiGlu ? 2 : 1)) {
            const int tile_row = warp_n * 64 + j * 8 + 2 * tig;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int local = w4a4_local_row<kSwiGlu, L::kN>(block_row, tile_row + c);
                if (local >= a.rows) continue;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int token = tok0 + h * 8;
                    if (token >= a.tokens) continue;
                    float value = acc[m][j][h * 2 + c];
                    if constexpr (kSwiGlu) value = generic_gate(a, value) * acc[m][j + 1][h * 2 + c];
                    store_output<E>(a, local, token, value);
                }
            }
        }
    }
#else
    (void)a; (void)xq; (void)sx_plane; (void)sum_plane; (void)padded;
#endif
}

template <int WT, int WN, int Stages, int Bits, Epilogue E>
void launch_tile(const GemmArgs& args, const std::int8_t* codes, const float* scales,
                 const int* sums, int padded, cudaStream_t stream) {
    using L           = I8Tile<WT, WN, Stages, Bits>;
    constexpr int kRowsPerBlock = E == Epilogue::SwiGlu ? L::kN / 2 : L::kN;
    const auto kernel = i8_kernel<WT, WN, Stages, Bits, E>;
    static ::ninferno::PerDevice<bool> sized;
    const dim3 grid(static_cast<unsigned>(padded / L::kT),
                    static_cast<unsigned>((args.rows + kRowsPerBlock - 1) / kRowsPerBlock));
    if (KernelResources* described = kernel_describe_target()) {
        cudaFuncAttributes attributes{};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
        describe_kernel(*described, attributes, grid, L::kThreads, L::kSmemBytes, false);
        return;
    }
    ::ninferno::allow_dynamic_smem(sized, kernel, L::kSmemBytes);
    kernel<<<grid, L::kThreads, L::kSmemBytes, stream>>>(args, codes, scales, sums, padded);
    CUDA_CHECK(cudaGetLastError());
}

// A tile takes four pipeline stages, or three where four do not fit a block's shared memory (Q6's
// high plane at 256x128: 100 KiB against 99): generic_i8_schedules.h i8_stages, the count the
// price and the fit check read too (#761), and the tile's bytes are the ones they count.
template <int WT, int WN, int Bits>
constexpr int kI8Stages = i8_stages(64 * WT, 64 * WN, Bits, kMaxSharedBytesPerBlock);
template <int WT, int WN, int Bits>
constexpr bool kI8Counted =
    I8Tile<WT, WN, kI8Stages<WT, WN, Bits>, Bits>::kSmemBytes ==
    static_cast<int>(i8_smem_bytes(64 * WT, 64 * WN, Bits, kI8Stages<WT, WN, Bits>));
static_assert(kI8Counted<4, 2, 4> && kI8Counted<4, 2, 5> && kI8Counted<4, 2, 6> &&
              kI8Counted<2, 2, 4> && kI8Counted<2, 2, 5> && kI8Counted<2, 2, 6> &&
              kI8Counted<2, 1, 4> && kI8Counted<2, 1, 5> && kI8Counted<2, 1, 6>);

template <int Bits, Epilogue E>
void launch_bits(int schedule, const GemmArgs& args, const std::int8_t* codes, const float* scales,
                 const int* sums, int padded, cudaStream_t stream) {
    switch (schedule) {
    case 0:
        launch_tile<4, 2, kI8Stages<4, 2, Bits>, Bits, E>(args, codes, scales, sums, padded, stream);
        return;
    case 1:
        launch_tile<2, 2, kI8Stages<2, 2, Bits>, Bits, E>(args, codes, scales, sums, padded, stream);
        return;
    case 2:
        launch_tile<2, 1, kI8Stages<2, 1, Bits>, Bits, E>(args, codes, scales, sums, padded, stream);
        return;
    default: break;
    }
    throw std::invalid_argument("generic I8: unknown schedule");
}

template <Epilogue E>
void launch_epilogue(int schedule, int bits, const GemmArgs& args, const std::int8_t* codes,
                     const float* scales, const int* sums, int padded, cudaStream_t stream) {
    switch (bits) {
    case 4: launch_bits<4, E>(schedule, args, codes, scales, sums, padded, stream); return;
    case 5: launch_bits<5, E>(schedule, args, codes, scales, sums, padded, stream); return;
    case 6: launch_bits<6, E>(schedule, args, codes, scales, sums, padded, stream); return;
    default: break;
    }
    throw std::invalid_argument("generic I8: Q4, Q5 or Q6 G64 only");
}

} // namespace

void launch_i8(int schedule, int bits, Epilogue epilogue, const GemmArgs& args,
               std::int8_t* codes, float* scales, int* sums, cudaStream_t stream) {
    const int padded         = i8_padded_tokens(args.tokens);
    const std::int64_t tasks = static_cast<std::int64_t>(padded) * (args.k / kI8QuantGroup);
    // A described launch (i8 route_resources) quantizes nothing.
    if (kernel_describe_target() == nullptr) {
        const auto pack = i8_packer(tasks, args.tokens);
        pack<<<static_cast<unsigned>((tasks + kI8QuantThreads - 1) / kI8QuantThreads),
               kI8QuantThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(args.x), args.ldx,
                                             args.k, args.tokens, padded, codes, scales, sums);
        CUDA_CHECK(cudaGetLastError());
    }
    switch (epilogue) {
    case Epilogue::Store:
        launch_epilogue<Epilogue::Store>(schedule, bits, args, codes, scales, sums, padded, stream);
        return;
    case Epilogue::AddResidual:
        launch_epilogue<Epilogue::AddResidual>(schedule, bits, args, codes, scales, sums, padded, stream);
        return;
    case Epilogue::SwiGlu:
        launch_epilogue<Epilogue::SwiGlu>(schedule, bits, args, codes, scales, sums, padded, stream);
        return;
    default: break;
    }
    throw std::invalid_argument("generic I8: unsupported epilogue");
}

} // namespace ninferno::ops::detail::generic
