#pragma once

#include "ops/moe/moe_w4a8.cuh"

namespace ninferno::ops::detail::moe {

// The 64-slot CTA reserves two 20 KiB stages. IQ3_S reads no sums
// or minima. Keep its two scale planes adjacent to leave 2 KiB free
// per stage. The smaller body fits without changing its layout.
template <class S>
struct Iq3SPromptBuffer {
    using Plain                 = generic::W4a8BufferOf<W4a8Iq3SHeld, S>;
    static constexpr int kBytes = (S::kBlockM + S::kBlockN) * (128 + 4 * sizeof(float));
    static_assert(S::kBlockN == 64 && (S::kBlockM == 32 || S::kBlockM == 64));
    static_assert(!W4a8Iq3SHeld::kMin && !generic::w4a8_halves<W4a8Iq3SHeld>());

    __device__ static __forceinline__ Plain at(unsigned char* base, int index) {
        if constexpr (S::kBlockM == 32) return Plain::at(base, index);
        auto b    = Plain::at(base + index * kBytes, 0);
        b.b_scale = b.a_sum;
        return b;
    }
};

struct Iq3SPrompt : W4a8Iq3SHeld {
    static constexpr int kFlavor = generic::w4a8_classic_flavor<MoeW4a8Tile<64>>();
    static constexpr int kOffset = 2 * Iq3SPromptBuffer<MoeW4a8Tile<64>>::kBytes;
    static constexpr int kBytes  = generic::W4a8BufferOf<W4a8Iq3SHeld, MoeW4a8Tile<64>>::kSmem;
    static_assert(kOffset + kGridWords * sizeof(unsigned) <= kBytes);
    static_assert(generic::W4a8BufferOf<W4a8Iq3SHeld, MoeW4a8Tile<32>>::kSmem <= kOffset);

    __device__ static __forceinline__ unsigned* table() {
        extern __shared__ __align__(16) unsigned char moe_w4a8_shared[];
        return reinterpret_cast<unsigned*>(moe_w4a8_shared + kOffset);
    }

    __device__ static __forceinline__ void stage_grid(int tid) {
#pragma unroll
        for (int i = 0; i < kGridWords; i += 128)
            table()[tid + i] = generic::ggml_iq::kIq3sGrid[tid + i];
    }

    // Every IQ3_S magnitude m is odd. Its byte XOR 254 is -m.
    __device__ static __forceinline__ unsigned mask(unsigned v) {
        return (((v & 15U) * 0x00204081U) & 0x01010101U) * 254U;
    }

    __device__ static __forceinline__ void decode(const generic::W4a8Iq3S::Raw& r, uint4& lo,
                                                  uint4& hi, float& scale, float& min) {
        unsigned w[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned signs = (r.sg >> (8 * j)) & 255U;
            const unsigned idx   = (j < 2 ? r.qs.x : r.qs.y) >> (16 * (j & 1));
            const unsigned h     = r.qh >> (2 * j);
            w[2 * j]             = table()[(idx & 255U) | ((h & 1U) << 8)] ^ mask(signs);
            w[2 * j + 1] = table()[((idx >> 8) & 255U) | ((h & 2U) << 7)] ^ mask(signs >> 4);
        }
        lo = make_uint4(w[0], w[1], w[2], w[3]);
        hi = make_uint4(w[4], w[5], w[6], w[7]);
        scale =
            generic::half_bits(r.dls) * static_cast<float>(1 + 2 * static_cast<int>(r.dls >> 16));
        min = 0.0F;
    }
};

template <int Width, Stage St>
__device__ __forceinline__ void iq3s_prompt_tile(GemmArgs a, MoeW4a8Activation act) {
    using S                   = MoeW4a8Tile<Width>;
    using C = std::conditional_t<St == Stage::Down, MoeW4a8PairStore<Iq3SPrompt>, Iq3SPrompt>;
    using Buf                 = Iq3SPromptBuffer<S>;
    // With only one matrix and paired output stores, decode the next
    // step after the last group of products. Leave the two-bank cut intact.
    constexpr int Flavor      = St == Stage::Down ? generic::kW4a8Scales4 : C::kFlavor;
    constexpr bool Ahead      = false;
    constexpr bool kRelocated = false;
    static_assert(S::kThreads == 128);
#include "ops/moe/moe_w4a8_body.inc"
}

// The CTA chooses once, before the first barrier. Both shapes cover
// the same 32 gated rows. Jobs and the K reduction order are unchanged.
__global__ __launch_bounds__(128) void iq3s_prompt_gate_up(GemmArgs a, MoeW4a8Activation act) {
    if (blockIdx.y >= *a.job_total) return;
    if (a.job_count[blockIdx.y] <= 32)
        iq3s_prompt_tile<32, Stage::GateUp>(a, act);
    else
        iq3s_prompt_tile<64, Stage::GateUp>(a, act);
}

inline bool launch_iq3s_prompt_gate_up(Stage stage, const GemmArgs& a, const MoeW4a8Activation& act,
                                       dim3 grid, cudaStream_t stream) {
    if (stage != Stage::GateUp || a.w4a8_columns != 64 || a.sub_tiles != 1 || a.expert_codes ||
        a.w4a8_ctas > 0 || !build_features().mma_bf16_native)
        return false;
    iq3s_prompt_gate_up<<<grid, 128, Iq3SPrompt::kBytes, stream>>>(a, act);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// A published-order Down job keeps its existing list of up to 64 slots.
// When half-empty it needs only the smaller activation tile.
__global__ __launch_bounds__(128) void iq3s_prompt_down(GemmArgs a, MoeW4a8Activation act) {
    if (blockIdx.y >= *a.job_total) return;
    if (a.job_count[blockIdx.y] <= 32)
        iq3s_prompt_tile<32, Stage::Down>(a, act);
    else
        iq3s_prompt_tile<64, Stage::Down>(a, act);
}

inline bool launch_iq3s_prompt_down(Stage stage, const GemmArgs& a, const MoeW4a8Activation& act,
                                    dim3 grid, cudaStream_t stream) {
    if (!moe_w4a8_can_pair_down(stage, a) || a.sub_tiles != 1 || a.w4a8_ctas > 0 ||
        !build_features().mma_bf16_native)
        return false;
    iq3s_prompt_down<<<grid, 128, Iq3SPrompt::kBytes, stream>>>(a, act);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace ninferno::ops::detail::moe
