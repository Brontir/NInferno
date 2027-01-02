// Volta's grouped expert stages (T >= 17: prefill, wide verify) on its tensor cores (MXFP4, Q8, the
// K-quants Q4_K / Q5_K / Q6_K and ggml's Q4_1 / Q5_0 / Q5_1; Q4_0, whose fragment-order twin
// has no decoder here, keeps the other routes). Without
// mma.sync of the shapes the W4A8 and register-MMA tiles issue, sm_70 runs those on dp4a and FP32
// FMAs over warp shuffles (ops/common/mma.cuh): on the V100, gpt-oss-20b prefill at 26K tokens
// spent two thirds of its GPU time in the grouped W4A8 MXFP4 stages, 996 tok/s against
// llama.cpp's 2888 (which decodes the experts to f16 and multiplies on cuBLAS / CUTLASS sm70),
// before this kernel (DECISIONS 89: 2889 tok/s at 23.7K with it, at about a fifth of the tensor
// peak, #928).
// Here each CTA takes 32 weight rows of one job's expert and 32 of its slots, and multiplies them
// on mma.m8n8k4 as generic_volta_hmma.cu does for a dense call: the weight codes become exact f16
// integers in the lane's own A fragments (generic_volta_hmma.cuh, a fragment per format; Q4_K also
// in its fragment-order layout), the
// slots' activation is staged in shared memory as f16 once a superblock, and each scale group's
// scale is applied in the lane's A fragments (f16) before its MMAs. No weight is decoded to memory:
// a row tile reads its expert's codes once for every 32 slots of the job.
#include "core/device.h"
#include "ops/common/mma.cuh"
#include "ops/generic/generic_volta_hmma.cuh"
#include "ops/moe/moe_gemm.cuh"
#include "ops/moe/moe_internal.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail::moe {
namespace {

using generic::volta::HK45;
using generic::volta::HK4Frag;
using generic::volta::HB16;
using generic::volta::HG32;
using generic::volta::HK6;
using generic::volta::HQ8;
using generic::volta::HX4;
using generic::volta::kCtaRows;
using generic::volta::kQuadStride;
using generic::volta::kWarpRows;
using generic::volta::kWarps;
using generic::volta::stage_store;
using generic::volta::token_slot;

// Slots a CTA multiplies: four token groups of eight (a lane's accumulators: 8 a group and set).
constexpr int kNG   = 4;
constexpr int kNTok = 8 * kNG;
static_assert(kVoltaHmmaSlots == kNTok);

// The activation of superblock `sb` for the CTA's slots: slot t reads row rows[t] of x (gate/up:
// its token; down: the slot itself), zeros past the job's count and past K. Pre: the rows are
// already f16 in the staged order (volta_x_f16_kernel; the gate/up stage's epilogue writes the
// down stage's rows the same way), so the CTA only copies them: converting the bf16 rows here
// (a finite check, two clamps and the pack a value) made every row tile of a job redo the
// same conversion, about 40 % of the loop's instructions.
template <int NTok, bool Pre>
__device__ __forceinline__ void stage_load_rows(const GemmArgs& a, const int* rows, int count,
                                                int sb, uint2 (&v)[NTok / 2]) {
    const auto* x  = static_cast<const __nv_bfloat16*>(a.x);
    const auto* xh = static_cast<const __half*>(a.xh);
    const int k    = a.w.k;
#pragma unroll
    for (int i = 0; i < NTok / 2; ++i) {
        const int task = static_cast<int>(threadIdx.x) + i * kWarps * 32;
        const int t    = task >> 6;
        const int g    = task & 63;
        if constexpr (Pre) {
            v[i] = t < count && 256 * sb + 4 * g < k
                       ? *reinterpret_cast<const uint2*>(
                             xh + static_cast<std::int64_t>(rows[t]) * a.ldxh + 256 * sb + 4 * g)
                       : make_uint2(0, 0);
        } else {
            v[i] = t < count && 256 * sb + 4 * g < k
                       ? *reinterpret_cast<const uint2*>(
                             x + static_cast<std::int64_t>(rows[t]) * a.ldx + 256 * sb + 4 * g)
                       : make_uint2(0, 0);
        }
    }
}

// When both planes are contiguous, consume two adjacent quartets
// per transaction without forming a row index. Their order is unchanged.
__global__ void volta_x_contiguous(const uint4* x, std::int64_t packets, uint4* dst) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < packets; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const uint4 v = x[i];
        dst[i]        = make_uint4(bf16x2_to_f16x2(__byte_perm(v.x, v.y, 0x5410U)),
                                   bf16x2_to_f16x2(__byte_perm(v.x, v.y, 0x7632U)),
                                   bf16x2_to_f16x2(__byte_perm(v.z, v.w, 0x5410U)),
                                   bf16x2_to_f16x2(__byte_perm(v.z, v.w, 0x7632U)));
    }
}

bool contiguous_pairs(const void* x, int ldx, int live, int k, const void* dst) {
    return ldx == k && live == k && k % 8 == 0 &&
           (reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(dst)) % 16 == 0;
}

// x as f16 in the staged order: each four values (v0, v1, v2, v3) become the halves (v0, v2, v1,
// v3), the conversion of generic::volta::stage_store, at row stride k. Columns from `live` to k are
// zeros (a zero-padded bank's K reads x of the model's width, so x needs no padded copy first).
__global__ void volta_x_f16_kernel(const __nv_bfloat16* x, int ldx, int rows, int live, int k,
                                   uint2* dst) {
    const std::int64_t per_row = k >> 2;
    const std::int64_t total   = per_row * rows;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t r = i / per_row;
        const std::int64_t g = i - r * per_row;
        if (4 * g >= live) {
            dst[i] = make_uint2(0, 0);
            continue;
        }
        const uint2 v = *reinterpret_cast<const uint2*>(x + r * ldx + 4 * g);
        dst[i]        = make_uint2(bf16x2_to_f16x2(__byte_perm(v.x, v.y, 0x5410U)),
                                   bf16x2_to_f16x2(__byte_perm(v.x, v.y, 0x7632U)));
    }
}

template <class F, Stage St, bool Pre>
__global__ __launch_bounds__(kWarps * 32) void moe_volta_hmma_kernel(GemmArgs a) {
    constexpr bool kRelocated = false;
#include "ops/moe/moe_volta_body.inc"
}

template <class F, Stage St, bool Pre>
__global__ __launch_bounds__(kWarps * 32) void relocated_moe_volta(GemmArgs a) {
    constexpr bool kRelocated = true;
#include "ops/moe/moe_volta_body.inc"
}

template <class F, Stage St, bool Pre>
void launch_stage(const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    if constexpr (St != Stage::Router) {
        if (args.expert_codes != nullptr) {
            relocated_moe_volta<F, St, Pre><<<grid, kWarps * 32, 0, stream>>>(args);
            return;
        }
    }
    moe_volta_hmma_kernel<F, St, Pre><<<grid, kWarps * 32, 0, stream>>>(args);
}

// The router stage only ever reads BF16 rows and the expert stages never do: each format gets the
// kernels it can be launched with. The expert stages read f16 rows (GemmArgs::xh).
template <class F>
void launch_format(Stage stage, const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    if constexpr (std::is_same_v<F, HB16>) {
        if (stage != Stage::Router) throw std::invalid_argument("moe volta hmma: BF16 rows are the router's");
        launch_stage<F, Stage::Router, false>(args, grid, stream);
    } else {
        if (stage != Stage::Router && args.xh == nullptr) {
            throw std::invalid_argument("moe volta hmma: the expert stages read f16 rows");
        }
        switch (stage) {
        case Stage::GateUp: launch_stage<F, Stage::GateUp, true>(args, grid, stream); break;
        case Stage::Up: launch_stage<F, Stage::Up, true>(args, grid, stream); break;
        case Stage::Half:
            launch_stage<F, Stage::Half, true>(args, grid, stream);
            break;
        case Stage::Down: launch_stage<F, Stage::Down, true>(args, grid, stream); break;
        case Stage::Router: throw std::invalid_argument("moe volta hmma: the router stage reads BF16 rows");
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_volta_x_f16(const void* x, int ldx, int rows, int live, int k, void* dst,
                        cudaStream_t stream) {
    if (live % 4 != 0 || k % 4 != 0 || live > k || ldx < live || ldx % 4 != 0) {
        throw std::invalid_argument("moe volta hmma: x rows are converted four values at a time");
    }
    if (contiguous_pairs(x, ldx, live, k, dst)) {
        const auto n   = static_cast<std::int64_t>(rows) * (k / 8);
        const int grid = static_cast<int>(std::min<std::int64_t>((n + 255) / 256, 4096));
        volta_x_contiguous<<<grid, 256, 0, stream>>>(static_cast<const uint4*>(x), n,
                                                     static_cast<uint4*>(dst));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int64_t total = static_cast<std::int64_t>(rows) * (k >> 2);
    const int blocks = static_cast<int>(std::min<std::int64_t>((total + 255) / 256, 4096));
    volta_x_f16_kernel<<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(x), ldx, rows,
                                                   live, k, static_cast<uint2*>(dst));
    CUDA_CHECK(cudaGetLastError());
}

bool moe_volta_hmma_codec(generic::WeightCodec codec) {
    using generic::WeightCodec;
    return codec == WeightCodec::GgmlQ4K || codec == WeightCodec::GgmlQ5K ||
           codec == WeightCodec::GgmlQ6K || codec == WeightCodec::Q8 ||
           codec == WeightCodec::Mxfp4 || codec == WeightCodec::GgmlQ41 || codec == WeightCodec::GgmlQ50 ||
           codec == WeightCodec::GgmlQ51;
}

int moe_volta_hmma_k_multiple(generic::WeightCodec codec) {
    using generic::WeightCodec;
    switch (codec) {
    case WeightCodec::GgmlQ4K:
    case WeightCodec::GgmlQ5K:
    case WeightCodec::GgmlQ6K: return 256;
    default: return 64; // the 32-value block formats: whole pairs of blocks
    }
}

void launch_moe_volta_hmma(generic::WeightCodec codec, bool frag, Stage stage,
                           const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    using generic::WeightCodec;
    if (frag && codec != WeightCodec::GgmlQ4K) {
        throw std::invalid_argument("moe volta hmma: no fragment-order decoder for this format");
    }
    if (stage == Stage::Router) {
        if (codec != WeightCodec::Bf16) {
            throw std::invalid_argument("moe volta hmma: the router stage reads BF16 rows");
        }
        launch_format<HB16>(stage, args, grid, stream);
        return;
    }
    switch (codec) {
    case WeightCodec::GgmlQ4K:
        if (frag) {
            launch_format<HK4Frag>(stage, args, grid, stream);
        } else {
            launch_format<HK45<4>>(stage, args, grid, stream);
        }
        return;
    case WeightCodec::GgmlQ5K: launch_format<HK45<5>>(stage, args, grid, stream); return;
    case WeightCodec::GgmlQ6K: launch_format<HK6>(stage, args, grid, stream); return;
    case WeightCodec::Q8: launch_format<HQ8>(stage, args, grid, stream); return;
    case WeightCodec::Mxfp4: launch_format<HX4>(stage, args, grid, stream); return;
    case WeightCodec::GgmlQ41: launch_format<HG32<4, true>>(stage, args, grid, stream); return;
    case WeightCodec::GgmlQ50: launch_format<HG32<5, false>>(stage, args, grid, stream); return;
    case WeightCodec::GgmlQ51: launch_format<HG32<5, true>>(stage, args, grid, stream); return;
    default: throw std::invalid_argument("moe volta hmma: unsupported expert format");
    }
}

} // namespace ninferno::ops::detail::moe
