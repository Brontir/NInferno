// The grouped experts of an NVFP4 bank on the four-bit tensor cores, the activation as the sum of
// two NVFP4 rows (sm_120a).
//
//   * The quantizer writes a row x as f^-1 (q1 s1 + q2 s2): a power of two f for the whole row, and
//     per sixteen values two E2M1 codes with an E4M3 scale each. The second pair is of what the
//     first left over, and of a few pairs of scales the one with the least error is kept, so an
//     activation keeps about as much as eight bits keep.
//   * A CTA is a job of up to 128 slots against 256 weight rows, on 4 x 4 warps: what bounds the
//     call is the bytes that the SMs take from L2, and a CTA reads its rows and slots once for all
//     their products. The weights of a K step of 128 are staged once and multiplied with both rows
//     of the activation. Of a gated expert the 256 rows are 128 gate and 128 up rows, and a warp
//     has both of its output rows.
//   * A K of an odd number of 64s ends in half a step: its other half is zeros.
//   * Every sum runs over K in one order, first row before second, whatever the job.
#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/generic/generic_w4a8.cuh"
#include "ops/moe/moe_gemm.cuh"

#include <stdexcept>

#ifndef NINFERNO_WITHOUT_NVFP4
#    include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"
#endif

namespace ninferno::ops::detail::moe {

#ifndef NINFERNO_WITHOUT_NVFP4
namespace {

constexpr int kSlots = kMoeA4x2Slots, kTileRows = 256;
constexpr int kWarpsM = 4, kWarpsN = 4, kThreads = kWarpsM * kWarpsN * 32;
constexpr int kMmaM = kSlots / kWarpsM / 16, kMmaN = kTileRows / kWarpsN / 8;
constexpr int kTerms      = 2;
constexpr int kStepK      = 128;
constexpr int kStages     = 2;          // K steps in shared memory: one multiplied, one on its way
constexpr int kCodeBytes  = kStepK / 2; // a row's codes of one K step
constexpr int kPieces     = kCodeBytes / 16;
constexpr int kScaleSteps = 2; // the K steps that 32 bytes of a slot's scales serve

// ---- the activation ----------------------------------------------------------------------------

// E2M1 codes times two, by the code's low three bits.
constexpr unsigned kDoubled0 = 0x03020100U, kDoubled1 = 0x0c080604U;

__device__ __forceinline__ float e2m1_value(unsigned code) {
    const float v = 0.5F * static_cast<float>(__byte_perm(kDoubled0, kDoubled1, code & 7U) & 0xffU);
    return (code & 8U) != 0 ? -v : v;
}

// Sixteen values as codes and a scale, `part` of the largest; `values` keeps what they leave over.
__device__ __forceinline__ Nvfp4QuantizedK16 take_term(float2 (&values)[8], float part) {
    float most = 0.0F;
#    pragma unroll
    for (int p = 0; p < 8; ++p) {
        most = fmaxf(most, fmaxf(fabsf(values[p].x), fabsf(values[p].y)));
    }
    Nvfp4QuantizedK16 out{};
    out.scale = __nv_cvt_float_to_fp8(most * part, __NV_SATFINITE, __NV_E4M3);
    if (out.scale == 0) { return out; }
    const float scale = decode_nvfp4_e4m3(out.scale), inverse = __frcp_rn(scale);
    float2 scaled[8];
#    pragma unroll
    for (int p = 0; p < 8; ++p) { scaled[p] = {values[p].x * inverse, values[p].y * inverse}; }
    pack_nvfp4_e2m1x16(scaled, out.codes_lo, out.codes_hi);
#    pragma unroll
    for (int p = 0; p < 8; ++p) {
        const unsigned codes = (p < 4 ? out.codes_lo : out.codes_hi) >> ((p & 3) * 8);
        values[p].x          = fmaf(-e2m1_value(codes & 15U), scale, values[p].x);
        values[p].y          = fmaf(-e2m1_value((codes >> 4) & 15U), scale, values[p].y);
    }
    return out;
}

// The scales tried for the first term and, for each of them, for the second, as parts of the
// largest value. E2M1 has few codes between 3 and 6, so a coarser first term often leaves values
// that the second one meets better.
constexpr int kFirstScales = 2, kSecondScales = 2;

__device__ __forceinline__ float scale_part(int i) { return i == 0 ? 1.0F / 6.0F : 1.0F / 4.0F; }

// Both terms of sixteen values: of all pairs of scales the one that leaves the least sum of
// squares, the earlier one in a tie.
__device__ __forceinline__ void take_terms(const float2 (&values)[8],
                                           Nvfp4QuantizedK16 (&best)[kTerms]) {
    float least = CUDART_INF_F;
#    pragma unroll 1
    for (int i = 0; i < kFirstScales; ++i) {
        float2 left[8];
#    pragma unroll
        for (int p = 0; p < 8; ++p) { left[p] = values[p]; }
        const Nvfp4QuantizedK16 first = take_term(left, scale_part(i));
#    pragma unroll
        for (int j = 0; j < kSecondScales; ++j) {
            float2 rest[8];
#    pragma unroll
            for (int p = 0; p < 8; ++p) { rest[p] = left[p]; }
            const Nvfp4QuantizedK16 second = take_term(rest, scale_part(j));
            float error                    = 0.0F;
#    pragma unroll
            for (int p = 0; p < 8; ++p) {
                error = fmaf(rest[p].y, rest[p].y, fmaf(rest[p].x, rest[p].x, error));
            }
            if ((i | j) == 0 || error < least) {
                least   = error;
                best[0] = first;
                best[1] = second;
            }
        }
    }
}

// A CTA a row: its largest value first, then a thread a group of sixteen. Past K the plane holds
// zeros up to `ld`.
__global__ __launch_bounds__(256) void moe_a4x2_quantize_kernel(const __nv_bfloat16* __restrict__ x,
                                                                int ldx, int k, int ld,
                                                                std::uint8_t* __restrict__ codes,
                                                                std::uint8_t* __restrict__ scales,
                                                                float* __restrict__ factors) {
    __shared__ float part[8];
    const int tid = threadIdx.x, warp = tid >> 5, groups = k / 16;
    const std::int64_t row = blockIdx.x;
    const auto load        = [&](int group, float2(&v)[8]) {
        const __nv_bfloat16* from = x + row * ldx + group * 16;
        const uint4 a = load_vec<uint4>(from), b = load_vec<uint4>(from + 8);
        const unsigned words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#    pragma unroll
        for (int p = 0; p < 8; ++p) { v[p] = bf16x2_bits_to_float2(words[p]); }
    };
    float most = 0.0F;
    float2 v[8];
#    pragma unroll 1
    for (int g = tid; g < groups; g += 256) {
        load(g, v);
#    pragma unroll
        for (int p = 0; p < 8; ++p) { most = fmaxf(most, fmaxf(fabsf(v[p].x), fabsf(v[p].y))); }
    }
#    pragma unroll
    for (int s = 16; s > 0; s >>= 1) { most = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, s)); }
    if ((tid & 31) == 0) { part[warp] = most; }
    __syncthreads();
#    pragma unroll
    for (int w = 0; w < 8; ++w) { most = fmaxf(most, part[w]); }
    // The largest value to [1024, 2048): its scale, a sixth, stays below E4M3's 448.
    const int exponent  = static_cast<int>(__float_as_uint(most) >> 23);
    const int up        = most > 0.0F ? max(1, min(253, 127 + 10 + 127 - exponent)) : 127;
    const float factor  = __uint_as_float(static_cast<unsigned>(up) << 23);
    const float inverse = __uint_as_float(static_cast<unsigned>(254 - up) << 23);
    const int stride    = ld / 32;
#    pragma unroll 1
    for (int g = tid; g < ld / 16; g += 256) {
        const bool live = g < groups;
        if (live) { load(g, v); }
#    pragma unroll
        for (int p = 0; p < 8; ++p) {
            v[p] = {live ? v[p].x * factor : 0.0F, live ? v[p].y * factor : 0.0F};
        }
        Nvfp4QuantizedK16 terms[kTerms]{};
        if (live) { take_terms(v, terms); }
#    pragma unroll
        for (int term = 0; term < kTerms; ++term) {
            const Nvfp4QuantizedK16& q = terms[term];
            store_vec(codes + row * ld + term * (ld / 2) + g * 8,
                      make_uint2(q.codes_lo, q.codes_hi));
            // The scales of a K step lie together, both rows', for a CTA to fetch whole sectors.
            scales[row * stride * 4 + (g / 4) * 8 + term * 4 + g % 4] = q.scale;
        }
    }
    if (tid == 0) { factors[row * stride] = inverse; }
}

// MXFP4 banks: E4M3 codes with a power of two per 32 values, as moe_mx8_quantize_kernel has them,
// but the values of a block in the order in which the tile's weights leave one four-byte word: a
// lane's word holds the codes of values 8 j to 8 j + 7, the product takes 4 j and 16 + 4 j. The
// scales are the exponents' bytes.
__global__ __launch_bounds__(256) void moe_mx8_wide_quantize_kernel(
    const __nv_bfloat16* __restrict__ x, int ldx, int k, int ld, int rows,
    std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales) {
    const int blocks = ld / 32;
    // Two lanes own a block. Each loads 16 contiguous BF16 values and
    // writes two words of each half of the interleaved code vector.
    constexpr int count = 16;
    const int lane      = threadIdx.x & 1;
    const std::int64_t task =
        (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x)) / 2;
    if (task >= static_cast<std::int64_t>(rows) * blocks) return;
    const auto row            = task / blocks;
    const int block           = static_cast<int>(task - row * blocks);
    unsigned words[count / 4] = {}, e = 0;
    if (block * 32 < k) {
        float v[count];
        float most = 0.0F;
        const auto* from =
            reinterpret_cast<const uint4*>(x + row * ldx + block * 32 + lane * count);
#    pragma unroll
        for (int i = 0; i < count / 8; ++i) {
            const auto v4         = load_vec<uint4>(from + i);
            const unsigned bits[] = {v4.x, v4.y, v4.z, v4.w};
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto p         = bf16x2_bits_to_float2(bits[j]);
                v[i * 8 + 2 * j]     = p.x;
                v[i * 8 + 2 * j + 1] = p.y;
                most                 = fmaxf(most, fmaxf(fabsf(p.x), fabsf(p.y)));
            }
        }
        // The entire pair is live even at the last block of a padded row.
        const unsigned mask = 3U << (threadIdx.x & 30);
        most                = fmaxf(most, __shfl_xor_sync(mask, most, 1, 2));
        if (most > 0.0F) {
            // 2^e >= most / 448, e in [1, 253]: both it and its inverse are normal.
            const unsigned bits = __float_as_uint(most * (1.0F / 448.0F));
            e = max(1U, min(253U, (bits >> 23) + ((bits & 0x7fffffU) != 0 ? 1U : 0U)));
            const float inverse = __uint_as_float((254U - e) << 23);
#    pragma unroll
            for (int i = 0; i < count / 4; ++i) {
                const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[4 * i] * inverse, v[4 * i + 1] * inverse), __NV_SATFINITE,
                    __NV_E4M3);
                const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[4 * i + 2] * inverse, v[4 * i + 3] * inverse), __NV_SATFINITE,
                    __NV_E4M3);
                words[i] = static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16);
            }
        }
    }
    auto* const out = reinterpret_cast<unsigned*>(codes + task * 32);
    store_vec(out + 2 * lane, make_uint2(words[0], words[2]));
    store_vec(out + 4 + 2 * lane, make_uint2(words[1], words[3]));
    if (lane == 0) scales[task] = static_cast<std::uint8_t>(e);
}

// ---- the experts -------------------------------------------------------------------------------

struct Step {
    std::uint8_t a[kTerms][kSlots][kCodeBytes];
    std::uint8_t b[kTileRows][kCodeBytes];
    std::uint32_t b_scale[2][kTileRows];
};

struct Tile {
    Step step[kStages];
    std::uint32_t a_scale[2][kSlots][2 * kScaleSteps][kTerms];
};

__device__ __forceinline__ void ldmatrix_x1(unsigned& r0, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n" : "=r"(r0) : "r"(addr));
}

// Eight neighbouring rows' 16 bytes in different banks.
__device__ __forceinline__ int placed(int row, int segment) {
    return (segment ^ ((row >> 1) & (kPieces - 1))) * 16;
}

// The two arithmetics of the tile. Both hold of a slot 128 bytes a K step: two NVFP4 rows' codes,
// or the E4M3 codes of the step's two halves.
enum class Codes { TwoFp4, Mx };

template <Stage St, bool kRelocated, Codes C>
__global__ __launch_bounds__(kThreads, 1) void moe_a4x2_kernel(GemmArgs a, MoeW4a8Activation act) {
    constexpr bool kMx    = C == Codes::Mx;
    constexpr bool kGated = St == Stage::GateUp, kFirst = St != Stage::Down;
    constexpr int kOut = kGated ? kTileRows / 2 : kTileRows; // output rows of a CTA
    extern __shared__ __align__(16) unsigned char storage[];
    Tile& shared = *reinterpret_cast<Tile*>(storage);

    const int job = blockIdx.y;
    if (job >= *a.job_total) { return; }
    const int expert = a.job_expert[job], col0 = a.job_begin[job], count = a.job_count[job];
    if (count <= 0) { return; }
    const generic::GemmArgs w = [&] {
        if constexpr (kRelocated) {
            return moe_expert_planes<true>(a, expert);
        } else {
            return a.w;
        }
    }();
    const std::int64_t row_base =
        kRelocated ? std::int64_t{0} : static_cast<std::int64_t>(expert) * a.expert_rows;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp / kWarpsN, warp_n = warp % kWarpsN;
    const int first = static_cast<int>(blockIdx.x) * kOut;
    // The tile's rows: of a gated expert 128 gate rows, then the same rows' up.
    const auto local      = [&](int r) { return first + (kGated ? r % kOut : r); };
    const auto weight_row = [&](int r) {
        return static_cast<int>(row_base + static_cast<std::int64_t>(local(r)) * a.row_step +
                                (kGated && r >= kOut ? a.up_offset : 0));
    };
    // The first tile row of a warp's n-tile: half of them in either half of the tile.
    const auto tile_row = [&](int n) {
        return n / (kMmaN / 2) * (kTileRows / 2) + warp_n * (kMmaN / 2) * 8 + n % (kMmaN / 2) * 8;
    };

    // What this thread fetches: 16 bytes of codes of two of the slots' activation rows and of two
    // weight rows, and the four scales of a weight row's 64 values. The copies go past L1, so four
    // neighbours take the 64 bytes of a row together.
    constexpr int kTasks = kTileRows * kPieces / kThreads;
    const int slot       = tid >> 2;
    const bool slot_ok   = slot < count;
    const auto source_of = [&](int at) {
        return at >= count ? std::int64_t{-1}
                           : std::int64_t{kFirst ? a.packed_token[col0 + at] : col0 + at};
    };
    const std::int64_t src = max(source_of(slot), std::int64_t{0});
    const auto* x_scale =
        reinterpret_cast<const std::uint8_t*>(act.scales) + src * (act.ld / (kMx ? 32 : 8));
    const auto weight_of = [&](int r) { return local(r) < a.rows ? weight_row(r) : -1; };
    const int steps      = (w.k + kStepK - 1) / kStepK;

    struct Piece {
        int row, piece;
        const std::uint8_t* from;
    };

    Piece of_a[kTasks], of_b[kTasks];
#    pragma unroll
    for (int i = 0; i < kTasks; ++i) {
        const int row = tid / kPieces + i * (kThreads / kPieces), piece = tid % kPieces;
        const std::int64_t from = source_of(row / kTerms);
        of_a[i]                 = {row, piece,
                   from < 0 ? nullptr
                                            : reinterpret_cast<const std::uint8_t*>(act.codes) + from * act.ld +
                                  row % kTerms * (kMx ? kCodeBytes : act.ld / 2) + piece * 16};
        const int weight        = weight_of(row);
        of_b[i]                 = {row, piece,
                   weight < 0
                                       ? nullptr
                                       : w.codes + static_cast<std::int64_t>(weight) * (w.k / 2) + piece * 16};
    }
    // The four scales: rows r, r + 32, r + 64 and r + 96 lie together in an NVFP4 plane.
    const int s_warp = warp & 7, s_k = warp >> 3;
    const int s_row  = (s_warp >> 2) * 128 + (s_warp & 3) * 8 + (lane & 7) + (lane >> 3) * 32;
    const int s_from = weight_of(s_row);
    // MXFP4: the exponents of a row's four blocks begin at any byte (a relocated expert's plane
    // does too), so they come as the two words they lie in, mx_shift bits apart.
    const auto mx_scales = [&](int row) {
        return reinterpret_cast<std::uintptr_t>(w.scales) +
               static_cast<std::uintptr_t>(row) * static_cast<unsigned>(w.k / 32);
    };
    const std::uintptr_t mx_from = mx_scales(max(s_from, 0));
    const auto stage             = [&](int step) {
        Step& to = shared.step[step % kStages];
#    pragma unroll
        for (int i = 0; i < kTasks; ++i) {
            const auto& u = of_a[i];
            const auto& v = of_b[i];
            cp_async_zfill<16>(
                &to.a[u.row % kTerms][u.row / kTerms][placed(u.row / kTerms, u.piece)],
                (u.from != nullptr ? u.from : w.codes) + step * (kMx ? 2 : 1) * kCodeBytes,
                u.from != nullptr ? 16 : 0);
            const bool live = v.from != nullptr && step * kStepK + v.piece * 32 < w.k;
            cp_async_zfill<16>(&to.b[v.row][placed(v.row, v.piece)],
                               live ? v.from + step * kCodeBytes : w.codes, live ? 16 : 0);
        }
        if constexpr (kMx) {
            const std::uintptr_t word =
                (mx_from & ~std::uintptr_t{3}) + static_cast<unsigned>(step * 4 + s_k * 4);
            cp_async_zfill<4>(
                &to.b_scale[s_k][s_row], reinterpret_cast<const std::uint8_t*>(word),
                s_from >= 0 && (mx_from & 3) + min(4, w.k / 32 - step * 4) > s_k * 4 ? 4 : 0);
        } else {
            cp_async_zfill<4>(
                &to.b_scale[s_k][s_row],
                w.scales + generic::nvfp4_scale_offset(w, max(s_from, 0), step * 8 + s_k * 4),
                s_from >= 0 && step * kStepK + s_k * 64 < w.k ? 4 : 0);
        }
    };
    const auto stage_scales = [&](int part) {
        const int from = part * 4 + (tid & 1) * 2; // in steps of 64
        if constexpr (kMx) {
            const int k = part * kScaleSteps * kStepK + (tid & 1) * kStepK;
            if ((tid & 3) < 2) {
                cp_async_zfill<4>(&shared.a_scale[part & 1][slot][0][tid & 1], x_scale + k / 32,
                                  slot_ok && k < act.ld ? 4 : 0);
            }
        } else if ((tid & 3) < 2) {
            cp_async_zfill<16>(&shared.a_scale[part & 1][slot][(tid & 1) * 2][0],
                               x_scale + from * 8, slot_ok && from < act.ld / 64 ? 16 : 0);
        }
    };

    stage_scales(0);
    stage_scales(1);
#    pragma unroll
    for (int s = 0; s < kStages; ++s) {
        if (s < steps) { stage(s); }
        cp_commit();
    }
    float acc[kMmaM][kMmaN][4] = {};
    const bool busy            = warp_m * (kSlots / kWarpsM) < count;
    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8, a_part = lane >> 4;
    const int a_scale_row = ((lane & 1) << 3) | (lane >> 2);
    const int b_row = lane & 7, b_part = (lane >> 3) & 1, b_scale_row = lane >> 2;
    int mx_shift[kMmaN] = {};
    if constexpr (kMx) {
#    pragma unroll
        for (int n = 0; n < kMmaN; ++n) {
            const int row = max(weight_of(tile_row(n) + b_scale_row), 0);
            mx_shift[n]   = static_cast<int>(mx_scales(row) & 3) * 8;
        }
    }
#    pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        const Step& tile   = shared.step[step % kStages];
        const auto& scales = shared.a_scale[(step / kScaleSteps) & 1];
        cp_wait<kStages - 1>();
        __syncthreads();
        if constexpr (!kMx) {
#    pragma unroll
            for (int k = 0; k < 2; ++k) {
                if (!busy) { break; } // a short job leaves warps without a slot
                unsigned b[kMmaN][2], bs[kMmaN];
#    pragma unroll
                for (int n = 0; n < kMmaN; ++n) {
                    const int r = tile_row(n);
                    ldmatrix_x2(b[n][0], b[n][1],
                                smem_addr(&tile.b[r + b_row][placed(r + b_row, k * 2 + b_part)]));
                    bs[n] = tile.b_scale[k][r + b_scale_row];
                }
#    pragma unroll
                for (int term = 0; term < kTerms; ++term) {
#    pragma unroll
                    for (int m = 0; m < kMmaM; ++m) {
                        const int s = warp_m * (kSlots / kWarpsM) + m * 16;
                        unsigned v[4];
                        ldmatrix_x4(
                            v[0], v[1], v[2], v[3],
                            smem_addr(&tile.a[term][s + a_row][placed(s + a_row, k * 2 + a_part)]));
                        const unsigned as =
                            scales[s + a_scale_row][step % kScaleSteps * 2 + k][term];
#    pragma unroll
                        for (int n = 0; n < kMmaN; ++n) {
                            mma_nvfp4_e4m3(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                                           v[0], v[1], v[2], v[3], b[n][0], b[n][1], as, bs[n]);
                        }
                    }
                }
            }
        } else if (busy) {
            // Of a last step of 64 values the two exponents that are not the row's may be any.
            const unsigned of_row = (step + 1) * kStepK <= w.k ? 0xffffffffU : 0xffffU;
            const auto quarter    = [&]<int K32>() {
                unsigned b[kMmaN][2], bs[kMmaN];
#    pragma unroll
                for (int n = 0; n < kMmaN; ++n) {
                    const int r = tile_row(n);
                    unsigned packed;
                    ldmatrix_x1(packed, smem_addr(&tile.b[r + b_row][placed(r + b_row, K32)]));
                    generic::W4a8Mxfp4Mx::zip(packed, b[n][0], b[n][1]);
                    bs[n] = __funnelshift_rc(tile.b_scale[0][r + b_scale_row],
                                             tile.b_scale[1][r + b_scale_row], mx_shift[n]) &
                            of_row;
                }
#    pragma unroll
                for (int m = 0; m < kMmaM; ++m) {
                    const int at = warp_m * (kSlots / kWarpsM) + m * 16;
                    unsigned v[4];
                    ldmatrix_x4(v[0], v[1], v[2], v[3],
                                smem_addr(&tile.a[K32 / 2][at + a_row]
                                                 [placed(at + a_row, K32 % 2 * 2 + a_part)]));
                    const unsigned as = scales[at + a_scale_row][0][step % kScaleSteps];
#    pragma unroll
                    for (int n = 0; n < kMmaN; ++n) {
                        mma_mxf8_e4m3_e2m1<K32>(acc[m][n][0], acc[m][n][1], acc[m][n][2],
                                                acc[m][n][3], v[0], v[1], v[2], v[3], b[n][0],
                                                b[n][1], as, bs[n]);
                    }
                }
            };
            quarter.template operator()<0>();
            quarter.template operator()<1>();
            quarter.template operator()<2>();
            quarter.template operator()<3>();
        }
        __syncthreads();
        if (step + kStages < steps) { stage(step + kStages); }
        // The last step of a part of the scales makes room for the part after the next one.
        if (step % kScaleSteps == kScaleSteps - 1) { stage_scales(step / kScaleSteps + 2); }
        cp_commit();
    }

    const auto row_scale = [&](int row) {
        if constexpr (kMx) {
            return 1.0F;
        } else {
            return generic::Nvfp4Decoder::row_scale(w, row);
        }
    };
    // Slots g and g + 8 of an m-tile, rows 2t and 2t + 1 of an n-tile.
    const int g = lane >> 2, t = lane & 3;
#    pragma unroll
    for (int m = 0; m < kMmaM; ++m) {
#    pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int slot = warp_m * (kSlots / kWarpsM) + m * 16 + g + h * 8;
            if (slot >= count) { continue; }
            const std::int64_t from = kFirst ? a.packed_token[col0 + slot] : col0 + slot;
            const float inverse     = kMx ? 1.0F : act.sums[from * (act.ld / 32)];
            auto* const out         = static_cast<__nv_bfloat16*>(a.out_bf16) +
                              static_cast<std::int64_t>(col0 + slot) * a.ldo;
#    pragma unroll
            for (int n = 0; n < (kGated ? kMmaN / 2 : kMmaN); ++n) {
#    pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int r = tile_row(n) + 2 * t + c, l = local(r);
                    if (l >= a.rows) { continue; }
                    const int row0 = weight_row(r);
                    const float v0 = acc[m][n][2 * h + c] * inverse * row_scale(row0) +
                                     moe_bias(a, moe_bias_row<kRelocated>(a, expert, row0));
                    float value = v0;
                    if constexpr (kGated) {
                        const int row1 = row0 + a.up_offset;
                        const float v1 =
                            acc[m][n + kMmaN / 2][2 * h + c] * inverse * row_scale(row1) +
                            moe_bias(a, moe_bias_row<kRelocated>(a, expert, row1));
                        value = moe_activation(a, v0, v1);
                    } else if constexpr (St == Stage::Up) {
                        value = moe_up_activation(a, v0);
                    }
                    out[l] = __float2bfloat16_rn(value);
                }
            }
        }
    }
}

template <Stage St, Codes C>
void launch_tile(const GemmArgs& args, const MoeW4a8Activation& act, dim3 grid,
                 cudaStream_t stream) {
    constexpr int kBytes = static_cast<int>(sizeof(Tile));
    static_assert(kBytes <= static_cast<int>(kMaxSharedBytesPerBlock));
    const auto kernel =
        args.expert_codes != nullptr ? moe_a4x2_kernel<St, true, C> : moe_a4x2_kernel<St, false, C>;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes));
    kernel<<<grid, kThreads, kBytes, stream>>>(args, act);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace
#endif

void launch_moe_a4x2_quantize([[maybe_unused]] const void* x, [[maybe_unused]] int ldx,
                              [[maybe_unused]] int k, [[maybe_unused]] int rows,
                              [[maybe_unused]] const MoeW4a8Buffers& out,
                              [[maybe_unused]] cudaStream_t stream) {
#ifndef NINFERNO_WITHOUT_NVFP4
    if (rows <= 0) { return; }
    moe_a4x2_quantize_kernel<<<rows, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), ldx, k, out.ld,
        reinterpret_cast<std::uint8_t*>(out.codes), reinterpret_cast<std::uint8_t*>(out.scales),
        out.sums);
    CUDA_CHECK(cudaGetLastError());
#else
    throw std::invalid_argument("moe: this build has no four-bit tensor cores");
#endif
}

void launch_moe_mx8_wide_quantize([[maybe_unused]] const void* x, [[maybe_unused]] int ldx,
                                  [[maybe_unused]] int k, [[maybe_unused]] int rows,
                                  [[maybe_unused]] const MoeW4a8Buffers& out,
                                  [[maybe_unused]] cudaStream_t stream) {
#ifndef NINFERNO_WITHOUT_NVFP4
    if (rows <= 0) { return; }
    const auto tasks = static_cast<std::int64_t>(rows) * (out.ld / 16);
    moe_mx8_wide_quantize_kernel<<<static_cast<unsigned>((tasks + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x), ldx, k, out.ld, rows,
        reinterpret_cast<std::uint8_t*>(out.codes), reinterpret_cast<std::uint8_t*>(out.scales));
    CUDA_CHECK(cudaGetLastError());
#else
    throw std::invalid_argument("moe: this build has no four-bit tensor cores");
#endif
}

void launch_moe_a4x2([[maybe_unused]] Stage stage, [[maybe_unused]] bool mx,
                     [[maybe_unused]] const GemmArgs& args,
                     [[maybe_unused]] const MoeW4a8Activation& act, [[maybe_unused]] int jobs,
                     [[maybe_unused]] cudaStream_t stream) {
#ifndef NINFERNO_WITHOUT_NVFP4
    const int rows = stage == Stage::GateUp ? kTileRows / 2 : kTileRows;
    const dim3 grid(static_cast<unsigned>((args.rows + rows - 1) / rows),
                    static_cast<unsigned>(jobs));
    switch (stage) {
    case Stage::GateUp:
        return mx ? launch_tile<Stage::GateUp, Codes::Mx>(args, act, grid, stream)
                  : launch_tile<Stage::GateUp, Codes::TwoFp4>(args, act, grid, stream);
    case Stage::Up:
        return mx ? launch_tile<Stage::Up, Codes::Mx>(args, act, grid, stream)
                  : launch_tile<Stage::Up, Codes::TwoFp4>(args, act, grid, stream);
    case Stage::Down:
        return mx ? launch_tile<Stage::Down, Codes::Mx>(args, act, grid, stream)
                  : launch_tile<Stage::Down, Codes::TwoFp4>(args, act, grid, stream);
    default:
        throw std::invalid_argument("moe: no four-bit tile for this stage");
    }
#else
    throw std::invalid_argument("moe: this build has no four-bit tensor cores");
#endif
}

} // namespace ninferno::ops::detail::moe
