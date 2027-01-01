#pragma once

#include "ops/moe/moe_w4a8.cuh"

namespace ninferno::ops::detail::moe {

// The 64-slot CTA reserves two 20 KiB stages. IQ3_S reads no sums
// or minima. Keep its two scale planes adjacent to leave 2 KiB free
// per stage. The smaller body fits without changing its layout.
// Jobs already cut to 16 or 32 columns can put the dictionary
// immediately after their actual tiles. The adaptive 64-slot CTA
// keeps its old offsets even when it takes the 32-slot branch.
template <class S, bool Compact = false>
struct Iq3SPromptBuffer {
    using Plain                 = generic::W4a8BufferOf<W4a8Iq3SHeld, S>;
    static constexpr int kBytes = (S::kBlockM + S::kBlockN) * (128 + 4 * sizeof(float));
    static_assert((S::kBlockN == 64 && (S::kBlockM == 32 || S::kBlockM == 64)) ||
                  (Compact && S::kBlockM == 16 && S::kBlockN == 32));
    static_assert(!W4a8Iq3SHeld::kMin && !generic::w4a8_halves<W4a8Iq3SHeld>());

    __device__ static __forceinline__ Plain at(unsigned char* base, int index) {
        if constexpr (!Compact && S::kBlockM == 32) return Plain::at(base, index);
        auto b    = Plain::at(base + index * kBytes, 0);
        b.b_scale = b.a_sum;
        return b;
    }
};

template <int Columns>
struct Iq3SGrid : W4a8Iq3SHeld {
    using Tile = MoeW4a8Tile<Columns>;
    static constexpr int kFlavor =
        Columns == 64 ? generic::w4a8_classic_flavor<Tile>() : generic::kW4a8Scales4;
    static constexpr int kOffset = 2 * Iq3SPromptBuffer<Tile, true>::kBytes;
    static constexpr int kEnd    = kOffset + kGridWords * sizeof(unsigned);
    static constexpr int kBytes =
        Columns == 64 ? generic::W4a8BufferOf<W4a8Iq3SHeld, Tile>::kSmem : kEnd;
    static_assert(kEnd <= kBytes && kGridWords % Tile::kThreads == 0);
    static_assert(Columns != 64 ||
                  generic::W4a8BufferOf<W4a8Iq3SHeld, MoeW4a8Tile<32>>::kSmem <= kOffset);

    __device__ static __forceinline__ unsigned* table() {
        extern __shared__ __align__(16) unsigned char moe_w4a8_shared[];
        return reinterpret_cast<unsigned*>(moe_w4a8_shared + kOffset);
    }

    __device__ static __forceinline__ void stage_grid(int tid) {
#pragma unroll
        for (int i = 0; i < kGridWords; i += Tile::kThreads)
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

using Iq3SPrompt = Iq3SGrid<64>;

template <int Width, int Columns = 64>
__device__ __forceinline__ void iq3s_gate_up_tile(GemmArgs a, MoeW4a8Activation act) {
    using S                   = MoeW4a8Tile<Width>;
    using C                   = Iq3SGrid<Columns>;
    using Buf                 = Iq3SPromptBuffer<S, Columns != 64>;
    constexpr auto St         = Stage::GateUp;
    constexpr int Flavor      = C::kFlavor;
    constexpr bool Ahead      = false;
    constexpr bool kRelocated = false;
    static_assert(S::kThreads == MoeW4a8Tile<Columns>::kThreads);
#include "ops/moe/moe_w4a8_body.inc"
}

// The CTA chooses once, before the first barrier. Both shapes cover
// the same 32 gated rows. Jobs and the K reduction order are unchanged.
__global__ __launch_bounds__(128) void iq3s_prompt_gate_up(GemmArgs a, MoeW4a8Activation act) {
    if (blockIdx.y >= *a.job_total) return;
    if (a.job_count[blockIdx.y] <= 32)
        iq3s_gate_up_tile<32>(a, act);
    else
        iq3s_gate_up_tile<64>(a, act);
}

template <int Width>
__global__
__launch_bounds__(MoeW4a8Tile<Width>::kThreads) void iq3s_narrow_gate_up(GemmArgs a,
                                                                         MoeW4a8Activation act) {
    iq3s_gate_up_tile<Width, Width>(a, act);
}

inline bool launch_iq3s_prompt_gate_up(Stage stage, const GemmArgs& a, const MoeW4a8Activation& act,
                                       dim3 grid, cudaStream_t stream) {
    if (stage != Stage::GateUp || a.sub_tiles != 1 || a.expert_codes || a.w4a8_ctas > 0 ||
        !build_features().mma_bf16_native)
        return false;
    if (a.w4a8_columns == 64) {
        iq3s_prompt_gate_up<<<grid, 128, Iq3SPrompt::kBytes, stream>>>(a, act);
#if NINFERNO_BUILD_ARCH / 10 == 12
    } else if (a.w4a8_ctas < 0 && a.w4a8_columns == 32) {
        iq3s_narrow_gate_up<32><<<grid, 128, Iq3SGrid<32>::kBytes, stream>>>(a, act);
    } else if (a.w4a8_ctas < 0 && a.w4a8_columns == 16) {
        iq3s_narrow_gate_up<16><<<grid, 64, Iq3SGrid<16>::kBytes, stream>>>(a, act);
#endif
    } else {
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace ninferno::ops::detail::moe
