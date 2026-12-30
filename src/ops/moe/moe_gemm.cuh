#pragma once

// The grouped-GEMM kernel of the generic MoE Op (see moe_internal.h for the pipeline).
//
// It is the generic projection path's register MMA (ops/generic/generic_gemm.cuh): the weight is
// the MMA's A operand, read straight from global memory and dequantized in registers by the same
// per-format decoders; the activation is the B operand, eight columns per n-tile. What differs is
// the addressing and the epilogue:
//   Router  one dense call: rows are the E experts, columns the T tokens; FP32 logits (+ bias).
//   GateUp  blockIdx.y is (job, sub-tile): the job's expert selects its 2F rows of the stacked
//           plane, and each column is a slot whose token is gathered through packed_token; the
//           epilogue applies the activation to the gate and up rows (+ biases) and stores BF16.
//   Up      GateUp for a non-gated expert (Relu2): one up row per output, one set of sums.
//   Down    the same jobs; the slot's intermediate row is the activation; + bias, BF16 out.
// As in the generic path, every WarpsK == 1 schedule sums each output element over K in one fixed
// order whatever its tile, job or call width is, so the prefill profile's routes are token-
// invariant.
//
// A router has few rows (E experts: a few 16-row tiles), so its call runs on a few SMs and each
// warp walks its K steps alone; with the two-slot ring every other step waits for its load. The
// Router stage instead loads kRouterBatch of a warp's steps at once and then computes them: the
// same steps in the same order into the same accumulators (the bytes do not change), with one
// load latency per batch instead of one per two steps.

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/generic/generic_gemm.cuh"
#include "ops/moe/moe_internal.h"
#include "ops/moe/moe_route.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail::moe {

__device__ __forceinline__ float moe_bias(const GemmArgs& a, std::int64_t index) {
    if (a.bias == nullptr) return 0.0F;
    if (a.bias_bf16) return __bfloat162float(static_cast<const __nv_bfloat16*>(a.bias)[index]);
    return static_cast<const float*>(a.bias)[index];
}

__device__ __forceinline__ float moe_sigmoid(float v) { return 1.0F / (1.0F + expf(-v)); }

// Situ (Inkling 2): alpha = the gate's soft cap, limit = the up's. Out of line, so the other
// activations' kernels keep their code: every expert kernel holds every case of the switch below
// (#1226). Its own calls pay one call and return an output value, beside two tanhf.
static __device__ __noinline__ float moe_situ(float g, float u, float alpha, float limit) {
    return alpha * tanhf(g / alpha) * (1.0F / (1.0F + expf(-g))) * (limit * tanhf(u / limit));
}

// Mistral 5's soft cap c tanh(u / c) before relu^2, out of line as moe_situ (#1226).
static __device__ __noinline__ float moe_soft_cap(float u, float c) { return c * tanhf(u / c); }

__device__ __forceinline__ float moe_activation(const GemmArgs& a, float g, float u) {
    switch (a.activation) {
    case 1: { // GeGluTanh
        const float inner = 0.7978845608028654F * (g + 0.044715F * g * g * g);
        return 0.5F * g * (1.0F + tanhf(inner)) * u;
    }
    case 2: { // ClampedSwiGlu (gpt-oss)
        const float gc = fminf(g, a.limit);
        const float uc = fminf(fmaxf(u, -a.limit), a.limit);
        return (uc + 1.0F) * gc * moe_sigmoid(a.alpha * gc);
    }
    case 3: { // Relu2 (non-gated, Stage::Up: g is the up sum too)
        const float r = fmaxf(u, 0.0F);
        return r * r;
    }
    case 4: // Situ (Inkling 2)
        return moe_situ(g, u, a.alpha, a.limit);
    default: // SwiGlu
        return g * moe_sigmoid(g) * u;
    }
}

// A non-gated stage's activation (Stage::Up, u the up sum): Relu2 soft-capped where asked
// (Mistral 5, #1608), else moe_activation's. Apart from moe_activation, so the gated stages'
// kernels do not hold it.
__device__ __forceinline__ float moe_up_activation(const GemmArgs& a, float u) {
    if (a.activation == 3 && a.relu2_clamp > 0.0F) {
        const float r = fmaxf(moe_soft_cap(u, a.relu2_clamp), 0.0F);
        return r * r;
    }
    return moe_activation(a, u, u);
}

// One half of a gated activation (Stage::Half), v the row's sum: every one of them is a function of
// the gate times a function of the up. The gate's half runs first; the up's reads what it stored.
__device__ __forceinline__ __nv_bfloat16 moe_half(const GemmArgs& a, float v,
                                                  const __nv_bfloat16* stored) {
    const int kind = a.activation & (kUpHalf - 1);
    float value;
    if ((a.activation & kUpHalf) == 0) {
        switch (kind) {
        case 1: // GeGluTanh
            value = 0.5F * v * (1.0F + tanhf(0.7978845608028654F * (v + 0.044715F * v * v * v)));
            break;
        case 2: { // ClampedSwiGlu
            const float gc = fminf(v, a.limit);
            value          = gc * moe_sigmoid(a.alpha * gc);
            break;
        }
        case 4: // Situ
            value = a.alpha * tanhf(v / a.alpha) * moe_sigmoid(v);
            break;
        default: // SwiGlu
            value = v * moe_sigmoid(v);
        }
    } else {
        if (kind == 2) { v = fminf(fmaxf(v, -a.limit), a.limit) + 1.0F; }
        if (kind == 4) { v = a.limit * tanhf(v / a.limit); }
        value = __bfloat162float(*stored) * v;
    }
    return __float2bfloat16_rn(value);
}

inline constexpr int kRouterBatch = 16;

// As the generic path's rmma_kernel, a one-tile expert stage (the decode shapes: latency-bound)
// keeps two CTAs per SM: without the bound a 256-thread codebook CTA took 208 registers (sm_120a)
// and ran one CTA per SM. The router stage (kRouterBatch loads in flight per warp) spills under
// that bound (BF16, 1 x 8 warps: 144 bytes of stack on sm_89) and keeps one.
template <class Decoder, class Schedule, Stage S>
__global__
__launch_bounds__(Schedule::kThreads,
                  S == Stage::Router ? 1 : Schedule::kMinBlocks) void moe_gemm_kernel(GemmArgs a) {
    constexpr bool kRelocated = false;
    constexpr bool kSingleSubtile = false;
#include "ops/moe/moe_gemm_body.inc"
}

template <class Decoder, class Schedule, Stage S>
__global__ __launch_bounds__(Schedule::kThreads,
                             S == Stage::Router
                                 ? 1
                                 : Schedule::kMinBlocks) void relocated_moe_gemm(GemmArgs a) {
    constexpr bool kRelocated = true;
    constexpr bool kSingleSubtile = false;
#include "ops/moe/moe_gemm_body.inc"
}

template <class Decoder, class Schedule, Stage S>
void launch_moe_schedule(const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    if constexpr (S != Stage::Router) {
        if (args.expert_codes != nullptr) {
            CUDA_CHECK(pdl::launch({grid, dim3(Schedule::kThreads), 0, stream}, args.pdl != 0,
                                   false, relocated_moe_gemm<Decoder, Schedule, S>, args));
            return;
        }
    }
    CUDA_CHECK(pdl::launch({grid, dim3(Schedule::kThreads), 0, stream}, args.pdl != 0, false,
                           moe_gemm_kernel<Decoder, Schedule, S>, args));
}

template <class Decoder, Stage S>
void launch_moe_stage(int schedule, const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    switch (schedule) {
#define NINFERNO_MOE_CASE(I, WM, WK, MT, NT)                                                       \
    case I:                                                                                        \
        if constexpr (generic::rmma_compiled<Decoder, MT, NT>) {                                   \
            launch_moe_schedule<Decoder, generic::RmmaSchedule<WM, WK, MT, NT>, S>(args, grid,     \
                                                                                   stream);        \
            return;                                                                                \
        }                                                                                          \
        break;
        NINFERNO_MOE_SCHEDULES(NINFERNO_MOE_CASE)
#undef NINFERNO_MOE_CASE
    default:
        throw std::invalid_argument("moe: unknown schedule");
    }
    throw std::invalid_argument("moe: schedule not compiled for this format");
}

template <class Decoder>
void launch_moe(Stage stage, int schedule, const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    switch (stage) {
    case Stage::Router:
        launch_moe_stage<Decoder, Stage::Router>(schedule, args, grid, stream);
        return;
    case Stage::GateUp:
        launch_moe_stage<Decoder, Stage::GateUp>(schedule, args, grid, stream);
        return;
    case Stage::Down:
        launch_moe_stage<Decoder, Stage::Down>(schedule, args, grid, stream);
        return;
    case Stage::Up:
        launch_moe_stage<Decoder, Stage::Up>(schedule, args, grid, stream);
        return;
    case Stage::Half:
        // The formats a GGUF mixes tensor by tensor (moe_half_format).
#ifdef NINFERNO_MOE_HALVES
        launch_moe_stage<Decoder, Stage::Half>(schedule, args, grid, stream);
        return;
#else
        throw std::invalid_argument("moe: no half stage for this format");
#endif
    }
}

} // namespace ninferno::ops::detail::moe
