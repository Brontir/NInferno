// The grouped experts of an NVFP4 bank on the four-bit tensor cores, the activation as the sum of
// two NVFP4 rows (sm_120a).
//
//   * The quantizer writes a row x as f^-1 (q1 s1 + q2 s2): a power of two f for the whole row, and
//     per sixteen values two E2M1 codes with an E4M3 scale each. The second pair is of what the
//     first left over, so an activation keeps about as much as eight bits keep.
//   * A CTA is a job of up to 128 slots against 256 weight rows, on 4 x 4 warps: what bounds the
//     call is the bytes that the SMs take from L2, and a CTA reads its rows and slots once for all
//     their products. The weights of a K step of 64 are staged once and multiplied with both rows of
//     the activation. Of a gated expert the 256 rows are 128 gate and 128 up rows, and a warp
//     has both of its output rows.
//   * Every sum runs over K in one order, first row before second, whatever the job.
#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/moe/moe_gemm.cuh"

#include <cstdlib>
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
constexpr int kTerms     = 2;

// LAB: the shape of the pipeline.
template <int StepK, int Stages, bool Split, bool Ahead>
struct Flow {
    static constexpr int kStepK = StepK, kStages = Stages, kSplit = Split, kAhead = Ahead;
    static constexpr int kCodeBytes  = StepK / 2;        // a row's codes of one K step
    static constexpr int kK64        = StepK / 64;
    static constexpr int kPieces     = StepK / 32;       // of 16 bytes
    static constexpr int kScaleSteps = 256 / StepK;      // the steps that a slot's 32 bytes of scales serve
};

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
            // The scales of a K step lie together, both rows', for a CTA to fetch whole sectors.
            scales[row * stride * 4 + (g / 4) * 8 + term * 4 + g % 4] = q.scale;
        }
    }
    if (tid == 0) { factors[row * stride] = inverse; }
}

// ---- the experts -------------------------------------------------------------------------------

template <class F>
struct Step {
    std::uint8_t a[kTerms][kSlots][F::kCodeBytes];
    std::uint8_t b[kTileRows][F::kCodeBytes];
    std::uint32_t b_scale[F::kK64][kTileRows];
};

template <class F>
struct Tile {
    Step<F> step[F::kStages];
    std::uint32_t a_scale[2][kSlots][4][kTerms];
};

// Eight neighbouring rows' 16 bytes in different banks.
template <class F>
__device__ __forceinline__ int placed(int row, int segment) {
    return (segment ^ ((row * F::kPieces >> 3) & (F::kPieces - 1))) * 16;
}

template <Stage St, bool kRelocated, class F>
__global__ __launch_bounds__(kThreads, 1) void moe_a4x2_kernel(GemmArgs a,
                                                                    MoeW4a8Activation act) {
    constexpr bool kGated = St == Stage::GateUp, kFirst = St != Stage::Down;
    constexpr int kOut    = kGated ? kTileRows / 2 : kTileRows; // output rows of a CTA
    extern __shared__ __align__(16) unsigned char storage[];
    Tile<F>& shared = *reinterpret_cast<Tile<F>*>(storage);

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
    const int first  = static_cast<int>(blockIdx.x) * kOut;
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

    // What this thread fetches: of a slot's two activation rows and of weight rows 16 bytes of codes
    // at a time, and the four scales of a weight row's 64 values.
    constexpr int kPieces = F::kPieces, kTasks = kPieces / 2;
    const int slot         = tid >> 2;
    const bool slot_ok     = slot < count;
    const auto source_of   = [&](int at) {
        return at >= count ? std::int64_t{-1}
                           : std::int64_t{kFirst ? a.packed_token[col0 + at] : col0 + at};
    };
    const std::int64_t src = max(source_of(slot), std::int64_t{0});
    const auto* x_scale    = reinterpret_cast<const std::uint8_t*>(act.scales) + src * (act.ld / 8);
    const auto weight_of = [&](int r) { return local(r) < a.rows ? weight_row(r) : -1; };
    const int steps      = w.k / F::kStepK;
    struct Piece {
        int row, piece;
        const std::uint8_t* from;
    };
    Piece of_a[kTasks], of_b[kTasks];
    int a_term[kTasks];
#pragma unroll
    for (int i = 0; i < kTasks; ++i) {
        const int task  = tid + i * kThreads;
        const int line_ = F::kSplit ? tid >> 1 : task / kPieces;
        const int piece = F::kSplit ? (tid & 1) * (kPieces / 2) + i : task % kPieces;
        a_term[i]       = line_ & 1;
        const auto from = source_of(line_ >> 1);
        of_a[i] = {line_ >> 1, piece,
                   from < 0 ? nullptr
                            : reinterpret_cast<const std::uint8_t*>(act.codes) + from * act.ld +
                                  a_term[i] * (act.ld / 2) + piece * 16};
        const int row = weight_of(line_);
        of_b[i]       = {line_, piece,
                         row < 0 ? nullptr
                                 : w.codes + static_cast<std::int64_t>(row) * (w.k / 2) + piece * 16};
    }
    // The four scales: rows r, r + 32, r + 64 and r + 96 lie together in an NVFP4 plane.
    const int s_warp = F::kK64 == 2 ? warp & 7 : warp, s_k = F::kK64 == 2 ? warp >> 3 : 0;
    const int s_row  = (s_warp >> 2) * 128 + (s_warp & 3) * 8 + (lane & 7) + (lane >> 3) * 32;
    const int s_from = s_warp < 8 ? weight_of(s_row) : -1;
    const auto stage = [&](int step) {
        Step<F>& to = shared.step[step % F::kStages];
#pragma unroll
        for (int i = 0; i < kTasks; ++i) {
            const auto& u = of_a[i];
            const auto& v = of_b[i];
            cp_async_zfill<16>(&to.a[a_term[i]][u.row][placed<F>(u.row, u.piece)],
                               (u.from != nullptr ? u.from : w.codes) + step * F::kCodeBytes,
                               u.from != nullptr ? 16 : 0);
            cp_async_zfill<16>(&to.b[v.row][placed<F>(v.row, v.piece)],
                               (v.from != nullptr ? v.from : w.codes) + step * F::kCodeBytes,
                               v.from != nullptr ? 16 : 0);
        }
        if (s_warp < 8) {
            cp_async_zfill<4>(&to.b_scale[s_k][s_row],
                              w.scales + generic::nvfp4_scale_offset(w, max(s_from, 0),
                                                                     step * F::kK64 * 4 + s_k * 4),
                              s_from >= 0 ? 4 : 0);
        }
    };
    const auto stage_scales = [&](int part) {
        const int from = part * 4 + (tid & 1) * 2; // in steps of 64
        if ((tid & 3) < 2) {
            cp_async_zfill<16>(&shared.a_scale[part & 1][slot][(tid & 1) * 2][0], x_scale + from * 8,
                               slot_ok && from < w.k / 64 ? 16 : 0);
        }
    };

    if constexpr (F::kAhead) {
    // All of the CTA's weights are asked into L2 first, in the order they lie in: the steps take 32
    // bytes of each of 256 rows at a time, and memory that is read so gives half its bandwidth.
    {
        constexpr int kLine = 128, kRowsHalf = kTileRows / 2;
        const std::int64_t row_bytes = w.k / 2, block = kRowsHalf * row_bytes;
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int from = weight_of(part * kRowsHalf);
            if (from < 0) { continue; }
            const int rows = min(kRowsHalf, a.rows - local(part * kRowsHalf));
            const std::int64_t bytes = min(block, rows * row_bytes * a.row_step);
            const std::uint8_t* const codes = w.codes + from * row_bytes;
#pragma unroll 1
            for (std::int64_t at = static_cast<std::int64_t>(tid) * kLine; at < bytes;
                 at += static_cast<std::int64_t>(kThreads) * kLine) {
                asm volatile("prefetch.global.L2 [%0];" ::"l"(codes + at));
            }
        }
    }
    }
    stage_scales(0);
    stage_scales(1);
#pragma unroll
    for (int s = 0; s < F::kStages; ++s) {
        if (s < steps) { stage(s); }
        cp_commit();
    }
    float acc[kMmaM][kMmaN][4] = {};
    const bool busy             = warp_m * (kSlots / kWarpsM) < count;
    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8, a_part = lane >> 4;
    const int a_scale_row = ((lane & 1) << 3) | (lane >> 2);
    const int b_row = lane & 7, b_part = (lane >> 3) & 1, b_scale_row = lane >> 2;
#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        const Step<F>& tile = shared.step[step % F::kStages];
        const auto& scales  = shared.a_scale[(step / F::kScaleSteps) & 1];
        cp_wait<F::kStages - 1>();
        __syncthreads();
#pragma unroll
        for (int k = 0; k < F::kK64; ++k) {
            if (!busy) { break; } // a short job leaves warps without a slot
            unsigned b[kMmaN][2], bs[kMmaN];
#pragma unroll
            for (int n = 0; n < kMmaN; ++n) {
                const int r = tile_row(n);
                ldmatrix_x2(b[n][0], b[n][1],
                            smem_addr(&tile.b[r + b_row][placed<F>(r + b_row, k * 2 + b_part)]));
                bs[n] = tile.b_scale[k][r + b_scale_row];
            }
#pragma unroll
            for (int term = 0; term < kTerms; ++term) {
#pragma unroll
                for (int m = 0; m < kMmaM; ++m) {
                    const int s = warp_m * (kSlots / kWarpsM) + m * 16;
                    unsigned v[4];
                    ldmatrix_x4(
                        v[0], v[1], v[2], v[3],
                        smem_addr(&tile.a[term][s + a_row][placed<F>(s + a_row, k * 2 + a_part)]));
                    const unsigned as =
                        scales[s + a_scale_row][step % F::kScaleSteps * F::kK64 + k][term];
#pragma unroll
                    for (int n = 0; n < kMmaN; ++n) {
                        mma_nvfp4_e4m3(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3], v[0],
                                       v[1], v[2], v[3], b[n][0], b[n][1], as, bs[n]);
                    }
                }
            }
        }
        __syncthreads();
        if (step + F::kStages < steps) { stage(step + F::kStages); }
        // The last step of a part of the scales makes room for the part after the next one.
        if (step % F::kScaleSteps == F::kScaleSteps - 1) { stage_scales(step / F::kScaleSteps + 2); }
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
                    const int r = tile_row(n) + 2 * t + c, l = local(r);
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

template <Stage St, class F>
void launch_flow(const GemmArgs& args, const MoeW4a8Activation& act, dim3 grid,
                 cudaStream_t stream) {
    constexpr int kBytes = static_cast<int>(sizeof(Tile<F>));
    static_assert(kBytes <= static_cast<int>(kMaxSharedBytesPerBlock));
    const auto kernel =
        args.expert_codes != nullptr ? moe_a4x2_kernel<St, true, F> : moe_a4x2_kernel<St, false, F>;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes));
    kernel<<<grid, kThreads, kBytes, stream>>>(args, act);
    CUDA_CHECK(cudaGetLastError());
}

template <Stage St>
void launch_tile(const GemmArgs& args, const MoeW4a8Activation& act, dim3 grid,
                 cudaStream_t stream) {
    static const int lab = std::getenv("LAB_A4V") != nullptr ? std::atoi(std::getenv("LAB_A4V")) : 1;
    switch (lab) {
    case 0: return launch_flow<St, Flow<128, 2, false, false>>(args, act, grid, stream);
    case 1: return launch_flow<St, Flow<128, 2, true, false>>(args, act, grid, stream);
    case 2: return launch_flow<St, Flow<128, 2, false, true>>(args, act, grid, stream);
    case 3: return launch_flow<St, Flow<128, 2, true, true>>(args, act, grid, stream);
    case 4: return launch_flow<St, Flow<64, 5, false, true>>(args, act, grid, stream);
    default: return launch_flow<St, Flow<64, 4, false, false>>(args, act, grid, stream);
    }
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
        return launch_tile<Stage::GateUp>(args, act, grid, stream);
    case Stage::Up:
        return launch_tile<Stage::Up>(args, act, grid, stream);
    case Stage::Down:
        return launch_tile<Stage::Down>(args, act, grid, stream);
    default:
        throw std::invalid_argument("moe: no four-bit tile for this stage");
    }
#else
    throw std::invalid_argument("moe: this build has no four-bit tensor cores");
#endif
}

} // namespace ninferno::ops::detail::moe
