#include "ops/linear_attention/gated_delta_net/chunked/launch.h"
#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"

#include <type_traits>

namespace ninferno::ops::detail::gated_delta_net::chunked {
namespace {

template <int DV, bool Private>
inline constexpr int kThreads = Private || DV < 32 ? 128 : 256;

// A lane owns one key and an adjacent pair of values. The B operand needs the opposite
// mapping. Route one element of each pair through each shuffle, swapping odd keys first.
__device__ __forceinline__ float2 transpose_values(float x, float y, int lane) {
    const int g = lane / 4, t = lane & 3;
    const int odd   = g & 1;
    const int index = t * 8 + g / 2;
    const float a   = __shfl_sync(0xffffffffu, odd ? y : x, index + 4 * odd);
    const float b   = __shfl_sync(0xffffffffu, odd ? x : y, index + 4 * (1 - odd));
    return make_float2(odd ? b : a, odd ? a : b);
}

template <int Width>
__device__ __forceinline__ int value_index(int row, int col) {
    if constexpr (Width == 8) return row * Width + col;
    if constexpr (Width == 16) return row * Width + (col ^ (((row >> 1) & 1) * 8));
    return row * Width + (col ^ ((row & 3) * 8));
}

__device__ __forceinline__ void load_vector_tf32_a(const __nv_bfloat16* p, int k, int lane,
                                                   unsigned (&a)[4]) {
    unsigned low, high;
    ldmatrix_x2(low, high, smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k)));
    unpack_bf16x2_to_fp32_bits(low, a[0], a[2]);
    unpack_bf16x2_to_fp32_bits(high, a[1], a[3]);
}

// Q/K retain their native BF16 coordinates. TF32 A expands adjacent pairs;
// its FP32 B loads follow the corresponding even/odd inner-coordinate order.
__device__ __forceinline__ void load_vector_bf16_a(const __nv_bfloat16* p, int k, int lane,
                                                   unsigned (&a)[4]) {
    ldmatrix_x4(
        a[0], a[1], a[2], a[3],
        smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}

__device__ __forceinline__ void load_transposed_bf16_a(const __nv_bfloat16* p, int key, int lane,
                                                       unsigned (&a)[4]) {
    ldmatrix_x4_t(
        a[0], a[1], a[2], a[3],
        smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}

__device__ __forceinline__ float state_value(const float* state, std::int64_t index) {
    return state[index];
}

__device__ __forceinline__ float state_value(const __nv_bfloat16* state, std::int64_t index) {
    return __bfloat162float(state[index]);
}

__device__ __forceinline__ float state_value(const __half* state, std::int64_t index) {
    return __half2float(state[index]);
}

__device__ __forceinline__ void put_state(float* state, std::int64_t index, float value) {
    state[index] = value;
}

__device__ __forceinline__ void put_state(__nv_bfloat16* state, std::int64_t index, float value) {
    state[index] = __float2bfloat16_rn(value);
}

// FP16 saturates at its largest finite value instead of rounding to infinity: a state entry
// past 65504 (none seen: the decayed state stays within about V/sqrt(1-a^2)) loses its tail,
// not the whole head.
// NaN passes as NaN (fmaxf would turn it into -65504): a poisoned update stays visible to the
// numeric checks instead of becoming a large finite state the sequence carries on.
__device__ __forceinline__ float fp16_saturate(float v) {
    return v != v ? v : fminf(fmaxf(v, -65504.0f), 65504.0f);
}

__device__ __forceinline__ void put_state(__half* state, std::int64_t index, float value) {
    state[index] = __float2half_rn(fp16_saturate(value));
}

// The value a put_state of `value` reads back as.
__device__ __forceinline__ float stored_value(const __nv_bfloat16*, float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

__device__ __forceinline__ float stored_value(const __half*, float value) {
    return __half2float(__float2half_rn(fp16_saturate(value)));
}

// NINFERNO-SPECIAL(arch:sm80): convert two FP32 elements at once, clipping
// overflow and infinities but preserving NaN. PTX packs its first source
// into the high half. The next chunk still sees the widened FP16 values.
template <class StateT>
__device__ __forceinline__ void round_pair(const StateT* state, float& lo, float& hi) {
#if NINFERNO_BUILD_ARCH >= 80
    if constexpr (std::is_same_v<StateT, __half>) {
        unsigned bits;
        asm("cvt.rn.satfinite.f16x2.f32 %0,%1,%2;" : "=r"(bits) : "f"(hi), "f"(lo));
        lo = __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
        hi = __half2float(__ushort_as_half(static_cast<unsigned short>(bits >> 16)));
        return;
    }
#endif
    lo = stored_value(state, lo);
    hi = stored_value(state, hi);
}

template <int DV>
__device__ __forceinline__ void load_bf16_b(const float* p, int k, int n, int lane, unsigned& b0,
                                            unsigned& b1) {
    const int t = lane & 3, col = n * 8 + lane / 4;
    b0 = pack_bf16x2(p[value_index<DV>(k + 2 * t, col)], p[value_index<DV>(k + 2 * t + 1, col)]);
    b1 =
        pack_bf16x2(p[value_index<DV>(k + 2 * t + 8, col)], p[value_index<DV>(k + 2 * t + 9, col)]);
}

template <int DV, bool Private>
struct RecurrenceShared {
    struct alignas(256) Stage {
        QkChunk qk;
        ControlChunk control;
        __nv_bfloat16 value[kChunkSize * DV];
    } stage[2];

    float snapshot[Private ? 4 : kStateDim * DV];
    float delta[Private ? 4 : kChunkSize * DV];
};

template <int DV, bool Private>
__device__ __forceinline__ void load_stage(typename RecurrenceShared<DV, Private>::Stage& stage,
                                           const Arguments& args, const QkChunk* qk_workspace,
                                           const ControlChunk* control_workspace, int head,
                                           int value_start, int chunk, int tid) {
    const int qh       = head / (args.value_heads / args.qk_heads);
    const int chunks   = chunk_count(args.tokens);
    const auto* qk_src = reinterpret_cast<const uint4*>(
        qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
    auto* qk_dst = reinterpret_cast<uint4*>(&stage.qk);
#pragma unroll
    for (int i = tid; i < sizeof(QkChunk) / 16; i += kThreads<DV, Private>)
        cp_async<16, Cache::cg>(qk_dst + i, qk_src + i);
    const auto* ctrl_src = reinterpret_cast<const uint4*>(
        control_workspace + static_cast<std::int64_t>(head) * chunks + chunk);
    auto* ctrl_dst = reinterpret_cast<uint4*>(&stage.control);
#pragma unroll
    for (int i = tid; i < sizeof(ControlChunk) / 16; i += kThreads<DV, Private>)
        cp_async<16, Cache::cg>(ctrl_dst + i, ctrl_src + i);
    constexpr int vectors = kChunkSize * DV / 8;
#pragma unroll
    for (int i = tid; i < vectors; i += kThreads<DV, Private>) {
        const int row = i / (DV / 8), col = i % (DV / 8) * 8;
        const int token       = chunk * kChunkSize + row;
        const int valid_token = token < args.tokens ? token : 0;
        const auto off =
            (static_cast<std::int64_t>(valid_token) * args.value_heads + head) * kStateDim +
            value_start + col;
        cp_async_zfill<16, Cache::cg>(stage.value + row * DV + col, args.v + off,
                                      token < args.tokens ? 16 : 0);
    }
    cp_commit();
}

template <int DV, bool Private = false>
__device__ __forceinline__ void store_residual(float* delta, const __nv_bfloat16* value,
                                               const float (&prediction)[4], const float* prefix,
                                               int n, int lane) {
    const int row = lane / 4, col = n * 8 + (lane & 3) * 2;
    const float2 v0 = __bfloat1622float2(load_vec<__nv_bfloat162>(value + row * DV + col));
    const float2 v1 = __bfloat1622float2(load_vec<__nv_bfloat162>(value + (row + 8) * DV + col));
    if constexpr (Private) {
        delta[0] = v0.x - prefix[row] * prediction[0];
        delta[1] = v0.y - prefix[row] * prediction[1];
        delta[2] = v1.x - prefix[row + 8] * prediction[2];
        delta[3] = v1.y - prefix[row + 8] * prediction[3];
    } else {
        store_vec(
            delta + value_index<DV>(row, col),
            make_float2(v0.x - prefix[row] * prediction[0], v0.y - prefix[row] * prediction[1]));
        store_vec(delta + value_index<DV>(row + 8, col),
                  make_float2(v1.x - prefix[row + 8] * prediction[2],
                              v1.y - prefix[row + 8] * prediction[3]));
    }
}

// As in transpose_values, lane 4*g + t owns row g, columns 2*t and 2*t+1.
// A TF32 B fragment needs rows t and t+4 rather than 2*t and 2*t+1.
// Swap the columns of rows 4 to 7 so each shuffle can carry one of the two.
__device__ __forceinline__ float2 delta_column(float x, float y, int lane) {
    const int row = lane >> 2, t = lane & 3;
    const int first = t * 4 + row / 2;
    const float a   = __shfl_sync(0xffffffffU, lane & 16 ? y : x, first + 16 * (row & 1));
    const float b   = __shfl_sync(0xffffffffU, lane & 16 ? x : y, first + 16 * (1 - (row & 1)));
    return make_float2(row & 1 ? b : a, row & 1 ? a : b);
}

template <int DV, bool Private = false>
__device__ __forceinline__ void matrix_delta(float (&acc)[4], const float* matrix,
                                             const float* delta, int n, int lane) {
    const int g = lane / 4, t = lane & 3;
#pragma unroll
    for (int k = 0; k < kChunkSize; k += 8) {
        unsigned af[4];
        ldmatrix_x4(af[0], af[1], af[2], af[3],
                    smem_addr(matrix + square_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                                    k + (lane >> 4) * 4)));
        if constexpr (Private) {
            const float2 b = delta_column(delta[k / 4], delta[k / 4 + 1], lane);
            mma_tf32_bits(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3],
                          __float_as_uint(b.x), __float_as_uint(b.y));
        } else {
            mma_tf32_bits(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3],
                          __float_as_uint(delta[value_index<DV>(k + t, n * 8 + g)]),
                          __float_as_uint(delta[value_index<DV>(k + t + 4, n * 8 + g)]));
        }
    }
}

__device__ __forceinline__ void store_output(const Arguments& args, float (&acc)[4], int chunk,
                                             int head, int value_start, int n, int lane) {
    const int row = lane / 4, col = value_start + n * 8 + (lane & 3) * 2;
    const int t0  = chunk * kChunkSize + row;
    const auto o0 = (static_cast<std::int64_t>(t0) * args.value_heads + head) * kStateDim + col;
    if (t0 < args.tokens) {
        store_vec(args.out + o0, __floats2bfloat162_rn(acc[0] * args.scale, acc[1] * args.scale));
    }
    if (t0 + 8 < args.tokens) {
        store_vec(args.out + o0 + static_cast<std::int64_t>(8) * args.value_heads * kStateDim,
                  __floats2bfloat162_rn(acc[2] * args.scale, acc[3] * args.scale));
    }
}

template <int DV, class StateT, bool Private, class Inputs = Arguments>
__global__
__launch_bounds__(kThreads<DV, Private>, (DV >= 32 ? 2 : 4)) void chunk_recurrence_kernel(
    const __grid_constant__ Inputs inputs, const QkChunk* __restrict__ qk_workspace,
    const ControlChunk* __restrict__ control_workspace) {
    const auto& args = chunk_input(inputs);
    if constexpr (std::is_same_v<Inputs, PromptRows>) {
        qk_workspace += blockIdx.y * args.qk_heads;
        control_workspace += blockIdx.y * args.value_heads;
    }
    static_assert(!Private || DV >= 32);
    const auto* state_in = static_cast<const StateT*>(args.state_in);
    auto* state_out      = static_cast<StateT*>(args.state_out);
    constexpr int kWarps = kThreads<DV, Private> / 32;
    constexpr int NT     = DV / 8;
    constexpr int MW     = NT < kWarps ? kWarps / NT : 1;
    constexpr int MPW    = (kStateDim / 16) / MW;
    constexpr int NPW    = NT > kWarps ? NT / kWarps : 1;
    extern __shared__ __align__(256) unsigned char backing[];
    auto& sm      = *reinterpret_cast<RecurrenceShared<DV, Private>*>(backing);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int g = lane / 4, t = lane & 3;
    const int head        = blockIdx.x / (kStateDim / DV);
    const int value_start = blockIdx.x % (kStateDim / DV) * DV;
    const int n_start     = warp % NT;
    const int m_start     = NT < kWarps ? warp / NT : 0;
    const int chunks      = chunk_count(args.tokens);
    const auto state_base = static_cast<std::int64_t>(head) * kStateDim * kStateDim;

    // MMA accumulators describe S^T[key,value]. External state remains [value,key].
    float state[NPW][MPW][4];
#pragma unroll
    for (int ni = 0; ni < NPW; ++ni) {
        const int n = n_start + ni * kWarps;
#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key    = (m_start + mi * MW) * 16 + g;
            const int value  = value_start + n * 8 + t * 2;
            state[ni][mi][0] = state_value(state_in, state_base + value * kStateDim + key);
            state[ni][mi][1] = state_value(state_in, state_base + (value + 1) * kStateDim + key);
            state[ni][mi][2] = state_value(state_in, state_base + value * kStateDim + key + 8);
            state[ni][mi][3] =
                state_value(state_in, state_base + (value + 1) * kStateDim + key + 8);
        }
    }
    load_stage<DV, Private>(sm.stage[0], args, qk_workspace, control_workspace, head, value_start,
                            0, tid);
    if (chunks > 1)
        load_stage<DV, Private>(sm.stage[1], args, qk_workspace, control_workspace, head,
                                value_start, 1, tid);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks)
            cp_wait<1>();
        else
            cp_wait<0>();
        if constexpr (!Private) {
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                const int n = n_start + ni * kWarps;
#pragma unroll
                for (int mi = 0; mi < MPW; ++mi) {
                    const int key = (m_start + mi * MW) * 16 + g;
                    const int col = n * 8 + t * 2;
                    store_vec(sm.snapshot + value_index<DV>(key, col),
                              make_float2(state[ni][mi][0], state[ni][mi][1]));
                    store_vec(sm.snapshot + value_index<DV>(key + 8, col),
                              make_float2(state[ni][mi][2], state[ni][mi][3]));
                }
            }
        }
        __syncthreads();
        const auto& stage     = sm.stage[chunk & 1];
        const ControlChunk& p = stage.control;
        const QkChunk& qk     = stage.qk;
        float history[NPW][4]{};

        // A private warp owns every row of its value tiles. R and Delta can
        // stay in the four-register accumulator layout through the solve.
        float local[NPW][4];
        if constexpr (NT >= kWarps) {
            float prediction[NPW][4]{};
#pragma unroll
            for (int k = 0; k < kStateDim; k += 16) {
                unsigned ka0[4], ka1[4], qa[4];
                load_vector_tf32_a(qk.k, k, lane, ka0);
                load_vector_tf32_a(qk.k, k + 8, lane, ka1);
                load_vector_bf16_a(qk.q, k, lane, qa);
#pragma unroll
                for (int ni = 0; ni < NPW; ++ni) {
                    float b0, b1, b2, b3;
                    if constexpr (Private) {
                        static_assert(MW == 1 && MPW == kStateDim / 16);
                        const auto& frag = state[ni][k / 16];
                        const float2 lo  = transpose_values(frag[0], frag[1], lane);
                        const float2 hi  = transpose_values(frag[2], frag[3], lane);
                        b0               = lo.x;
                        b1               = lo.y;
                        b2               = hi.x;
                        b3               = hi.y;
                    } else {
                        const int n = warp + ni * kWarps;
                        b0          = sm.snapshot[value_index<DV>(k + 2 * t, n * 8 + g)];
                        b1          = sm.snapshot[value_index<DV>(k + 2 * t + 1, n * 8 + g)];
                        b2          = sm.snapshot[value_index<DV>(k + 2 * t + 8, n * 8 + g)];
                        b3          = sm.snapshot[value_index<DV>(k + 2 * t + 9, n * 8 + g)];
                    }
                    mma_tf32_bits(prediction[ni][0], prediction[ni][1], prediction[ni][2],
                                  prediction[ni][3], ka0[0], ka0[1], ka0[2], ka0[3],
                                  __float_as_uint(b0), __float_as_uint(b1));
                    mma_tf32_bits(prediction[ni][0], prediction[ni][1], prediction[ni][2],
                                  prediction[ni][3], ka1[0], ka1[1], ka1[2], ka1[3],
                                  __float_as_uint(b2), __float_as_uint(b3));
                    mma_bf16(history[ni][0], history[ni][1], history[ni][2], history[ni][3], qa[0],
                             qa[1], qa[2], qa[3], pack_bf16x2(b0, b1), pack_bf16x2(b2, b3));
                }
            }
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                store_residual<DV, Private>(Private ? local[ni] : sm.delta, stage.value,
                                            prediction[ni], p.prefix, warp + ni * kWarps, lane);
            }
        } else {
            if (warp < 2 * NT) {
                const bool query = warp >= NT;
                const int n      = warp % NT;
                if (query) {
#pragma unroll
                    for (int k = 0; k < kStateDim; k += 16) {
                        unsigned af[4], b0, b1;
                        load_vector_bf16_a(qk.q, k, lane, af);
                        load_bf16_b<DV>(sm.snapshot, k, n, lane, b0, b1);
                        mma_bf16(history[0][0], history[0][1], history[0][2], history[0][3], af[0],
                                 af[1], af[2], af[3], b0, b1);
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < kStateDim; k += 8) {
                        unsigned af[4];
                        load_vector_tf32_a(qk.k, k, lane, af);
                        mma_tf32_bits(
                            history[0][0], history[0][1], history[0][2], history[0][3], af[0],
                            af[1], af[2], af[3],
                            __float_as_uint(sm.snapshot[value_index<DV>(k + 2 * t, n * 8 + g)]),
                            __float_as_uint(
                                sm.snapshot[value_index<DV>(k + 2 * t + 1, n * 8 + g)]));
                    }
                    store_residual<DV>(sm.delta, stage.value, history[0], p.prefix, n, lane);
                }
            }
        }
        if constexpr (Private) {
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                float delta[4]{};
                auto& frag = local[ni];
                matrix_delta<DV, true>(delta, p.solve, frag, warp + ni * kWarps, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) frag[i] = delta[i];
            }
        } else {
            __syncthreads();
            // Each value tile reads only its own R columns, so R can become Delta in place.
#pragma unroll
            for (int n = warp; n < NT; n += kWarps) {
                float delta[4]{};
                matrix_delta<DV>(delta, p.solve, sm.delta, n, lane);
                const int col = n * 8 + t * 2;
                __syncwarp();
                store_vec(sm.delta + value_index<DV>(g, col), make_float2(delta[0], delta[1]));
                store_vec(sm.delta + value_index<DV>(g + 8, col), make_float2(delta[2], delta[3]));
            }
            __syncthreads();
        }

        if constexpr (NT >= kWarps) {
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                const int n = warp + ni * kWarps;
                history[ni][0] *= p.prefix[g];
                history[ni][1] *= p.prefix[g];
                history[ni][2] *= p.prefix[g + 8];
                history[ni][3] *= p.prefix[g + 8];
                matrix_delta<DV, Private>(history[ni], p.mqk, Private ? local[ni] : sm.delta, n,
                                          lane);
                store_output(args, history[ni], chunk, head, value_start, n, lane);
            }
        } else if (warp >= NT && warp < 2 * NT) {
            const int n = warp - NT;
            history[0][0] *= p.prefix[g];
            history[0][1] *= p.prefix[g];
            history[0][2] *= p.prefix[g + 8];
            history[0][3] *= p.prefix[g + 8];
            matrix_delta<DV>(history[0], p.mqk, sm.delta, n, lane);
            store_output(args, history[0], chunk, head, value_start, n, lane);
        }

        // S^T = gamma S^T + K^T diag(suffix) Delta. The master state stays FP32 within the chunk.
        // Convert Delta only for this MMA and reuse its fragment across all key tiles.
        // The output branch above consumes the original FP32 Delta through TF32 MMA.
        unsigned delta_b[NPW][2];
#pragma unroll
        for (int ni = 0; ni < NPW; ++ni) {
            if constexpr (Private) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float2 x = transpose_values(local[ni][2 * r], local[ni][2 * r + 1], lane);
                    const int at   = 2 * t + 8 * r;
                    delta_b[ni][r] = pack_bf16x2(p.suffix[at] * x.x, p.suffix[at + 1] * x.y);
                }
            } else {
                const int col = (n_start + ni * kWarps) * 8 + g;
                delta_b[ni][0] =
                    pack_bf16x2(p.suffix[2 * t] * sm.delta[value_index<DV>(2 * t, col)],
                                p.suffix[2 * t + 1] * sm.delta[value_index<DV>(2 * t + 1, col)]);
                delta_b[ni][1] =
                    pack_bf16x2(p.suffix[2 * t + 8] * sm.delta[value_index<DV>(2 * t + 8, col)],
                                p.suffix[2 * t + 9] * sm.delta[value_index<DV>(2 * t + 9, col)]);
            }
        }
#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key     = (m_start + mi * MW) * 16 + g;
            const float decay = p.prefix[kChunkSize - 1];
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                state[ni][mi][0] *= decay;
                state[ni][mi][1] *= decay;
                state[ni][mi][2] *= decay;
                state[ni][mi][3] *= decay;
            }
            unsigned af[4];
            load_transposed_bf16_a(qk.k, key - g, lane, af);
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                mma_bf16(state[ni][mi][0], state[ni][mi][1], state[ni][mi][2], state[ni][mi][3],
                         af[0], af[1], af[2], af[3], delta_b[ni][0], delta_b[ni][1]);
            }
        }
        // A BF16 or FP16 state is rounded to its storage at every chunk end, not only at the
        // call's end: a call that ends on the chunk grid then hands on exactly the state a longer
        // call carries past that point, so where a prefill cuts its calls cannot move the bytes.
        if constexpr (!std::is_same_v<StateT, float>) {
#pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
#pragma unroll
                for (int mi = 0; mi < MPW; ++mi) {
                    auto& frag = state[ni][mi];
                    round_pair(state_out, frag[0], frag[1]);
                    round_pair(state_out, frag[2], frag[3]);
                }
            }
        }
        __syncthreads();
        if (chunk + 2 < chunks) {
            load_stage<DV, Private>(sm.stage[chunk & 1], args, qk_workspace, control_workspace,
                                    head, value_start, chunk + 2, tid);
        }
    }
#pragma unroll
    for (int ni = 0; ni < NPW; ++ni) {
        const int n = n_start + ni * kWarps;
#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key   = (m_start + mi * MW) * 16 + g;
            const int value = value_start + n * 8 + t * 2;
            put_state(state_out, state_base + value * kStateDim + key, state[ni][mi][0]);
            put_state(state_out, state_base + (value + 1) * kStateDim + key, state[ni][mi][1]);
            put_state(state_out, state_base + value * kStateDim + key + 8, state[ni][mi][2]);
            put_state(state_out, state_base + (value + 1) * kStateDim + key + 8, state[ni][mi][3]);
        }
    }
}

template <int DV, class StateT, bool Private>
void launch_state(const Arguments& args, const QkChunk* qk, const ControlChunk* control,
                  cudaStream_t stream) {
    constexpr int shared_bytes = sizeof(RecurrenceShared<DV, Private>);
    CUDA_CHECK(cudaFuncSetAttribute(chunk_recurrence_kernel<DV, StateT, Private>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    chunk_recurrence_kernel<DV, StateT, Private>
        <<<args.value_heads*(kStateDim / DV), kThreads<DV, Private>, shared_bytes, stream>>>(
            args, qk, control);
    CUDA_CHECK(cudaGetLastError());
}

template <int DV, bool Private = false>
void launch(const Arguments& args, const QkChunk* qk, const ControlChunk* control,
            cudaStream_t stream) {
    if (args.state_dtype == DType::BF16) {
        launch_state<DV, __nv_bfloat16, Private>(args, qk, control, stream);
    } else if (args.state_dtype == DType::FP16) {
        launch_state<DV, __half, Private>(args, qk, control, stream);
    } else {
        launch_state<DV, float, Private>(args, qk, control, stream);
    }
}

} // namespace

int value_tile(int value_heads, int multiprocessor_count) {
    // Small grids need the narrowest stripe. Otherwise use fixed relative tile costs
    // to weight the SM-wave count. These are launch-heuristic weights, not measured latency.
    // Wider stripes reduce replicated packet reads but retain more state per CTA.
    if (static_cast<std::int64_t>(value_heads) * 16 <= multiprocessor_count) return 8;
    int best               = 64;
    std::int64_t best_work = INT64_MAX;

    struct Choice {
        int tile, cost;
    };

    for (const auto [tile, cost] : {Choice{64, 34}, Choice{32, 20}, Choice{16, 13}}) {
        const auto blocks = static_cast<std::int64_t>(value_heads) * (kStateDim / tile);
        const auto waves  = (blocks + multiprocessor_count - 1) / multiprocessor_count;
        const auto work   = waves * cost;
        if (work < best_work) {
            best      = tile;
            best_work = work;
        }
    }
    return best;
}

void launch_recurrence(const Arguments& args, const QkChunk* qk, const ControlChunk* control,
                       DeviceExecutionView execution) {
    // NINFERNO-SPECIAL(arch:sm80): use the build setting for the shared layout and launch.
    // With synchronous stage copies, keep the full loading block. A 32-value tile
    // also keeps that block when the entire grid fits into a single wave.
    constexpr bool async_copy = NINFERNO_BUILD_ARCH >= 80;
    switch (value_tile(args.value_heads, execution.multiprocessor_count)) {
    case 64:
        if constexpr (async_copy) {
            // With a single grid wave, keep full-width staging unless there is
            // another chunk to overlap beyond the initial two-stage fill.
            if (chunk_count(args.tokens) > 2 ||
                static_cast<std::int64_t>(args.value_heads) * (kStateDim / 64) >
                    execution.multiprocessor_count)
                return launch<64, true>(args, qk, control, execution.stream);
        }
        return launch<64>(args, qk, control, execution.stream);
    case 32:
        if constexpr (async_copy) {
            if (static_cast<std::int64_t>(args.value_heads) * (kStateDim / 32) >
                execution.multiprocessor_count)
                return launch<32, true>(args, qk, control, execution.stream);
        }
        return launch<32>(args, qk, control, execution.stream);
    case 16:
        return launch<16>(args, qk, control, execution.stream);
    default:
        return launch<8>(args, qk, control, execution.stream);
    }
}

void advance_prompts(const PromptRows& batch, int count, const QkChunk* qk,
                     const ControlChunk* control, cudaStream_t stream) {
    // Match the single-row full-block path. Keep its arithmetic and state conversion.
    const auto run = [&]<class StateT>() {
        constexpr int bytes = sizeof(RecurrenceShared<32, false>);
        CUDA_CHECK(cudaFuncSetAttribute(chunk_recurrence_kernel<32, StateT, false, PromptRows>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        const dim3 grid(batch.rows[0].value_heads * (kStateDim / 32), count);
        chunk_recurrence_kernel<32, StateT, false, PromptRows>
            <<<grid, kThreads<32, false>, bytes, stream>>>(batch, qk, control);
        CUDA_CHECK(cudaGetLastError());
    };
    if (batch.rows[0].state_dtype == DType::BF16)
        run.template operator()<__nv_bfloat16>();
    else if (batch.rows[0].state_dtype == DType::FP16)
        run.template operator()<__half>();
    else
        run.template operator()<float>();
}

} // namespace ninferno::ops::detail::gated_delta_net::chunked
