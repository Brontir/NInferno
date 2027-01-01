// The grouped experts of an NVFP4 bank on the four-bit tensor cores, the activation as the sum of
// two NVFP4 rows (sm_120a).
//
//   * The quantizer writes a row x as f^-1 (q1 s1 + q2 s2): a power of two f for the whole row, and
//     per sixteen values two E2M1 codes with an E4M3 scale each. The second pair is of what the
//     first left over, so an activation keeps about as much as eight bits keep.
//   * A CTA is a job of up to 64 slots against 128 weight rows, on 2 x 4 warps. The weights of a K
//     step of 128 are staged once and multiplied with both rows. Of a gated expert the 128 rows are
//     64 gate and 64 up rows, and a warp has both of its output rows.
//   * Every sum runs over K in one order, first row before second, whatever the job.
#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/moe/moe_gemm.cuh"

#include <stdexcept>

#ifndef NINFERNO_WITHOUT_NVFP4
#    include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"
#endif

namespace ninferno::ops::detail::moe {

#ifndef NINFERNO_WITHOUT_NVFP4
namespace {

constexpr int kSlots = 64, kTileRows = 128, kStepK = 128;
constexpr int kWarpsM = 2, kWarpsN = 4, kThreads = kWarpsM * kWarpsN * 32;
constexpr int kMmaM = kSlots / kWarpsM / 16, kMmaN = kTileRows / kWarpsN / 8;
constexpr int kCodeBytes = kStepK / 2; // a row's codes of one K step
constexpr int kTerms     = 2;

// ---- the activation ----------------------------------------------------------------------------

// E2M1 codes times two, by the code's low three bits.
constexpr unsigned kDoubled0 = 0x03020100U, kDoubled1 = 0x0c080604U;

__device__ __forceinline__ float e2m1_value(unsigned code) {
    const float v =
        0.5F * static_cast<float>(__byte_perm(kDoubled0, kDoubled1, code & 7U) & 0xffU);
    return (code & 8U) != 0 ? -v : v;
}

// Sixteen values as codes and a scale; `values` keeps what they leave over.
__device__ __forceinline__ Nvfp4QuantizedK16 take_term(float2 (&values)[8]) {
    float most = 0.0F;
#pragma unroll
    for (int p = 0; p < 8; ++p) { most = fmaxf(most, fmaxf(fabsf(values[p].x), fabsf(values[p].y))); }
    Nvfp4QuantizedK16 out{};
    out.scale = __nv_cvt_float_to_fp8(most * (1.0F / 6.0F), __NV_SATFINITE, __NV_E4M3);
    if (out.scale == 0) { return out; }
    const float scale = decode_nvfp4_e4m3(out.scale), inverse = __frcp_rn(scale);
    float2 scaled[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) { scaled[p] = {values[p].x * inverse, values[p].y * inverse}; }
    pack_nvfp4_e2m1x16(scaled, out.codes_lo, out.codes_hi);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const unsigned codes = (p < 4 ? out.codes_lo : out.codes_hi) >> ((p & 3) * 8);
        values[p].x          = fmaf(-e2m1_value(codes & 15U), scale, values[p].x);
        values[p].y          = fmaf(-e2m1_value((codes >> 4) & 15U), scale, values[p].y);
    }
    return out;
}

// A CTA a row: its largest value first, then a thread a group of sixteen.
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
#pragma unroll
        for (int p = 0; p < 8; ++p) { v[p] = bf16x2_bits_to_float2(words[p]); }
    };
    float most = 0.0F;
    float2 v[8];
#pragma unroll 1
    for (int g = tid; g < groups; g += 256) {
        load(g, v);
#pragma unroll
        for (int p = 0; p < 8; ++p) { most = fmaxf(most, fmaxf(fabsf(v[p].x), fabsf(v[p].y))); }
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) { most = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, s)); }
    if ((tid & 31) == 0) { part[warp] = most; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 8; ++w) { most = fmaxf(most, part[w]); }
    // The largest value to [1024, 2048): its scale, a sixth, stays below E4M3's 448.
    const int exponent  = static_cast<int>(__float_as_uint(most) >> 23);
    const int up        = most > 0.0F ? max(1, min(253, 127 + 10 + 127 - exponent)) : 127;
    const float factor  = __uint_as_float(static_cast<unsigned>(up) << 23);
    const float inverse = __uint_as_float(static_cast<unsigned>(254 - up) << 23);
    const int stride    = ld / 32;
#pragma unroll 1
    for (int g = tid; g < groups; g += 256) {
        load(g, v);
#pragma unroll
        for (int p = 0; p < 8; ++p) { v[p] = {v[p].x * factor, v[p].y * factor}; }
#pragma unroll
        for (int term = 0; term < kTerms; ++term) {
            const Nvfp4QuantizedK16 q = take_term(v);
            store_vec(codes + row * ld + term * (ld / 2) + g * 8, make_uint2(q.codes_lo, q.codes_hi));
            scales[row * stride * 4 + term * (ld / 16) + g] = q.scale;
        }
    }
    if (tid == 0) { factors[row * stride] = inverse; }
}

// ---- the experts -------------------------------------------------------------------------------

struct Tile {
    std::uint8_t a[kTerms][kSlots][kCodeBytes];
    std::uint32_t a_scale[kTerms][kSlots][2];
    std::uint8_t b[kTileRows][kCodeBytes];
    std::uint32_t b_scale[kTileRows][2];
};

// Eight neighbouring rows' 16 bytes in different banks.
__device__ __forceinline__ int placed(int row, int segment) {
    return (segment ^ ((row >> 1) & 3)) * 16;
}

template <Stage St, int Stages, int Blocks, bool kRelocated>
__global__ __launch_bounds__(kThreads, Blocks) void moe_a4x2_kernel(GemmArgs a,
                                                                    MoeW4a8Activation act) {
    constexpr bool kGated = St == Stage::GateUp, kFirst = St != Stage::Down;
    constexpr int kOut    = kGated ? kTileRows / 2 : kTileRows; // output rows of a CTA
    extern __shared__ __align__(16) unsigned char storage[];
    Tile* const tiles = reinterpret_cast<Tile*>(storage);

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
    const int warp_m = warp / kWarpsN, warp_n = warp % kWarpsN, line = tid >> 2, part = tid & 3;
    const int first = static_cast<int>(blockIdx.x) * kOut;
    // A warp's four n-tiles of a gated expert: two of gate rows, then the same rows' up.
    const auto local = [&](int r) { return first + (kGated ? (r >> 5) * 16 + (r & 15) : r); };
    const auto weight_row = [&](int r) {
        return static_cast<int>(row_base + static_cast<std::int64_t>(local(r)) * a.row_step +
                                (kGated && ((r >> 4) & 1) != 0 ? a.up_offset : 0));
    };

    // This thread's slot and its two weight rows.
    const bool slot_ok     = line < count;
    const std::int64_t src = !slot_ok ? 0 : kFirst ? a.packed_token[col0 + line] : col0 + line;
    const auto* x          = reinterpret_cast<const std::uint8_t*>(act.codes) + src * act.ld;
    const auto* x_scale    = reinterpret_cast<const std::uint8_t*>(act.scales) + src * (act.ld / 8);
    int row[2];
    bool row_ok[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        row_ok[i] = local(line + i * 64) < a.rows;
        row[i]    = row_ok[i] ? weight_row(line + i * 64) : 0;
    }
    const auto stage = [&](Tile& to, int step) {
#pragma unroll
        for (int term = 0; term < kTerms; ++term) {
            cp_async_zfill<16>(&to.a[term][line][placed(line, part)],
                               x + term * (act.ld / 2) + step * kCodeBytes + part * 16,
                               slot_ok ? 16 : 0);
        }
        if (part < kTerms) {
            cp_async_zfill<8>(&to.a_scale[part][line][0], x_scale + part * (act.ld / 16) + step * 8,
                              slot_ok ? 8 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            cp_async_zfill<16>(&to.b[line + i * 64][placed(line, part)],
                               w.codes + static_cast<std::int64_t>(row[i]) * (w.k / 2) +
                                   step * kCodeBytes + part * 16,
                               row_ok[i] ? 16 : 0);
        }
        const int i = part >> 1, k64 = part & 1;
        cp_async_zfill<4>(&to.b_scale[line + i * 64][k64],
                          w.scales + generic::nvfp4_scale_offset(w, row[i], step * 8 + k64 * 4),
                          row_ok[i] ? 4 : 0);
    };

    const int steps = w.k / kStepK;
#pragma unroll
    for (int s = 0; s < Stages; ++s) {
        if (s < steps) { stage(tiles[s], s); }
        cp_commit();
    }
    float acc[kMmaM][kMmaN][4] = {};
    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8, a_part = lane >> 4;
    const int a_scale_row = ((lane & 1) << 3) | (lane >> 2);
    const int b_row = lane & 7, b_part = (lane >> 3) & 1, b_scale_row = lane >> 2;
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        Tile& tile = tiles[step % Stages];
        cp_wait<Stages - 1>();
        __syncthreads();
#pragma unroll
        for (int k64 = 0; k64 < 2; ++k64) {
            unsigned b[kMmaN][2], bs[kMmaN];
#pragma unroll
            for (int n = 0; n < kMmaN; ++n) {
                const int r = warp_n * (kTileRows / kWarpsN) + n * 8;
                ldmatrix_x2(b[n][0], b[n][1],
                            smem_addr(&tile.b[r + b_row][placed(r + b_row, k64 * 2 + b_part)]));
                bs[n] = tile.b_scale[r + b_scale_row][k64];
            }
#pragma unroll
            for (int term = 0; term < kTerms; ++term) {
#pragma unroll
                for (int m = 0; m < kMmaM; ++m) {
                    const int s = warp_m * (kSlots / kWarpsM) + m * 16;
                    unsigned v[4];
                    ldmatrix_x4(
                        v[0], v[1], v[2], v[3],
                        smem_addr(&tile.a[term][s + a_row][placed(s + a_row, k64 * 2 + a_part)]));
                    const unsigned as = tile.a_scale[term][s + a_scale_row][k64];
#pragma unroll
                    for (int n = 0; n < kMmaN; ++n) {
                        mma_nvfp4_e4m3(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3], v[0],
                                       v[1], v[2], v[3], b[n][0], b[n][1], as, bs[n]);
                    }
                }
            }
        }
        __syncthreads();
        if (step + Stages < steps) { stage(tile, step + Stages); }
        cp_commit();
    }

    // Slots g and g + 8 of an m-tile, rows 2t and 2t + 1 of an n-tile.
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int m = 0; m < kMmaM; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int slot = warp_m * (kSlots / kWarpsM) + m * 16 + g + h * 8;
            if (slot >= count) { continue; }
            const std::int64_t from = kFirst ? a.packed_token[col0 + slot] : col0 + slot;
            const float inverse     = act.sums[from * (act.ld / 32)];
            auto* const out         = static_cast<__nv_bfloat16*>(a.out_bf16) +
                              static_cast<std::int64_t>(col0 + slot) * a.ldo;
#pragma unroll
            for (int n = 0; n < (kGated ? kMmaN / 2 : kMmaN); ++n) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int r = warp_n * (kTileRows / kWarpsN) + n * 8 + 2 * t + c, l = local(r);
                    if (l >= a.rows) { continue; }
                    const int row0 = weight_row(r);
                    const float v0 = acc[m][n][2 * h + c] * inverse *
                                         generic::Nvfp4Decoder::row_scale(w, row0) +
                                     moe_bias(a, moe_bias_row<kRelocated>(a, expert, row0));
                    float value = v0;
                    if constexpr (kGated) {
                        const int row1 = row0 + a.up_offset;
                        const float v1 = acc[m][n + kMmaN / 2][2 * h + c] * inverse *
                                             generic::Nvfp4Decoder::row_scale(w, row1) +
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

// K steps in flight, and the CTAs an SM holds at least.
template <Stage St, int Stages, int Blocks>
void launch_tile(const GemmArgs& args, const MoeW4a8Activation& act, dim3 grid,
                 cudaStream_t stream) {
    constexpr int kBytes = Stages * static_cast<int>(sizeof(Tile));
    const auto kernel    = args.expert_codes != nullptr ? moe_a4x2_kernel<St, Stages, Blocks, true>
                                                        : moe_a4x2_kernel<St, Stages, Blocks, false>;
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

void launch_moe_a4x2([[maybe_unused]] Stage stage, [[maybe_unused]] const GemmArgs& args,
                     [[maybe_unused]] const MoeW4a8Activation& act, [[maybe_unused]] int jobs,
                     [[maybe_unused]] cudaStream_t stream) {
#ifndef NINFERNO_WITHOUT_NVFP4
    const int rows = stage == Stage::GateUp ? kTileRows / 2 : kTileRows;
    const dim3 grid(static_cast<unsigned>((args.rows + rows - 1) / rows), static_cast<unsigned>(jobs));
    switch (stage) {
    case Stage::GateUp:
        return launch_tile<Stage::GateUp, 3, 3>(args, act, grid, stream);
    case Stage::Up:
        return launch_tile<Stage::Up, 3, 3>(args, act, grid, stream);
    case Stage::Down:
        return launch_tile<Stage::Down, 3, 3>(args, act, grid, stream);
    default:
        throw std::invalid_argument("moe: no four-bit tile for this stage");
    }
#else
    throw std::invalid_argument("moe: this build has no four-bit tensor cores");
#endif
}

} // namespace ninferno::ops::detail::moe
