#pragma once

#include "ops/moe/moe_w4a8.cuh"

namespace ninferno::ops::detail::moe {

// Both formats supply seven signs per grid entry and an implicit
// parity bit. The 128 threads form all 128 sign selectors once.
// OR one with the levels to index the two signed-byte permutes.
template <class Base, bool Borrow>
struct Iq2Parity : Base {
    using Raw               = typename Base::Raw;
    static constexpr int kN = Base::kGridWords;
    static_assert(std::is_same_v<Base, W4a8Iq2XsLevels> || std::is_same_v<Base, W4a8Iq2XxsLevels>);
    static_assert(kN == 512 || kN == 256);

    __device__ static __forceinline__ unsigned* table() {
        __shared__ __align__(16) unsigned words[(Borrow ? 0 : 128) + kN];
        return words;
    }

    __device__ static __forceinline__ unsigned* signs() {
        if constexpr (Borrow) {
            // A 32-slot tile never writes activation sums for IQ2.
            // Reusing its first 128 words keeps total shared memory
            // within 32 KiB before the driver reservation.
            extern __shared__ __align__(16) unsigned char moe_w4a8_shared[];
            using Buf = generic::W4a8BufferOf<Base, MoeW4a8Tile<32>>;
            static_assert(!Base::kMin && Buf::kSmem + sizeof(unsigned) * kN <= 32768);
            return reinterpret_cast<unsigned*>(Buf::at(moe_w4a8_shared, 0).a_sum);
        } else
            return table();
    }

    __device__ static __forceinline__ void stage_grid(int tid) {
        const unsigned bits = generic::ksigns_byte(tid);
        unsigned s          = (bits * 0x1001U) & 0x000f000fU;
        s                   = (s * 0x41U) & 0x03030303U;
        signs()[tid]        = (s * 0x24U) & 0x44444444U;
#pragma unroll
        for (int i = 0; i < kN; i += 128)
            table()[(Borrow ? 0 : 128) + i + tid] = Base::grid()[i + tid];
    }

    __device__ static __forceinline__ void decode(const Raw& r, uint4& lo, uint4& hi, float& scale,
                                                  float& aux) {
        unsigned words[8];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned idx, sg;
            if constexpr (kN == 512) {
                const unsigned u = (i < 2 ? r.q.x : r.q.y) >> (16 * (i & 1));
                idx              = u & 511U;
                sg               = (u >> 9) & 127U;
            } else {
                idx = (r.q.x >> (8 * i)) & 255U;
                sg  = (r.q.y >> (7 * i)) & 127U;
            }
            const unsigned sel = table()[(Borrow ? 0 : 128) + idx] | signs()[sg];
            words[2 * i]       = __byte_perm(0x002b1908U, 0x00d5e7f8U, sel);
            words[2 * i + 1]   = __byte_perm(0x002b1908U, 0x00d5e7f8U, sel >> 16);
        }
        lo = make_uint4(words[0], words[1], words[2], words[3]);
        hi = make_uint4(words[4], words[5], words[6], words[7]);
        if constexpr (kN == 512) {
            scale = generic::half_bits(r.d) * (0.5F + static_cast<float>(r.sc & 15)) * 0.25F;
            aux   = generic::half_bits(r.d) * (0.5F + static_cast<float>((r.sc >> 4) & 15)) * 0.25F;
        } else {
            scale = generic::half_bits(r.d) * (0.5F + static_cast<float>(r.q.y >> 28)) * 0.25F;
            aux   = 0;
        }
    }
};

// For IQ2_XS each result lane needs the two scales of each of two
// adjacent weight rows. Store each row as a float2, read the pair
// as one float4. Toggling the row-pair bit with the upper bit of j
// keeps the 16 simultaneous float2 stores in distinct banks.
template <class C>
struct Iq2PairedScales : C {
    __device__ __forceinline__ static int scale_row(int n, int j) {
        return (n >> 3) * 16 + (j << 2) + (((n >> 1) & 3) ^ (j & 2));
    }
};

template <class C, Stage St, int Width, int Flavor>
__device__ __forceinline__ void iq2_prompt_tile(GemmArgs a, MoeW4a8Activation act) {
    using S                   = MoeW4a8Tile<Width>;
    using Buf                 = generic::W4a8BufferOf<C, S>;
    constexpr bool kRelocated = false;
    constexpr bool Ahead      = false;
    static_assert(S::kThreads == 128);
#include "ops/moe/moe_w4a8_body.inc"
}

// The job's slot count is uniform across the CTA and selects
// a body before its first barrier.
template <class C, Stage St, int Flavor>
__global__ __launch_bounds__(128) void iq2_wide_prompt(GemmArgs a, MoeW4a8Activation act) {
    if (blockIdx.y >= *a.job_total) return;
    if (a.job_count[blockIdx.y] <= 32)
        iq2_prompt_tile<C, St, 32, Flavor>(a, act);
    else
        iq2_prompt_tile<C, St, 64, Flavor>(a, act);
}

template <class Base>
bool launch_iq2_parity(Stage stage, const GemmArgs& a, const MoeW4a8Activation& act, dim3 grid,
                       cudaStream_t stream) {
    constexpr bool xs = std::is_same_v<Base, W4a8Iq2XsLevels>;
    static_assert(xs || std::is_same_v<Base, W4a8Iq2XxsLevels>);
    if ((a.w4a8_columns != 32 && a.w4a8_columns != 64) || a.sub_tiles != 1 || a.expert_codes ||
        a.w4a8_ctas > 0 || a.rows <= 0 || a.w.k <= 0 || !build_features().mma_bf16_native)
        return false;

    using S             = MoeW4a8Tile<64>;
    constexpr int bytes = generic::W4a8BufferOf<Base, S>::kSmem;
    constexpr int mid   = generic::kW4a8DecodeMid;
    using Signed        = Iq2Parity<Base, false>;
    using Wide          = std::conditional_t<xs, Iq2PairedScales<Signed>, Signed>;
    if (stage == Stage::Half) {
        // A mixed bank writes the BF16 gate before Up reads it.
        // Only handle an XXS gate or an XS up projection here.
        if (((a.activation & kUpHalf) != 0) != xs || a.table_experts <= 0) return false;
        constexpr int flavor = mid | generic::kW4a8Scales4;
        // max_jobs bounds a long list by E + ceil(assignments / 64).
        // Until that term reaches E the 32-slot bodies can keep three
        // CTAs resident, even if the planner built 64-slot jobs.
        if (a.w4a8_columns == 32 || grid.y < 2ULL * a.table_experts) {
            auto narrow      = a;
            narrow.sub_tiles = a.w4a8_columns / 32;
            if (grid.y > 65535U / narrow.sub_tiles) return false;
            grid.y *= narrow.sub_tiles;
            using C              = Iq2Parity<Base, true>;
            using Tile           = MoeW4a8Tile<32>;
            constexpr int shared = generic::W4a8BufferOf<C, Tile>::kSmem;
            moe_w4a8_kernel<C, Tile, Stage::Half, flavor, false>
                <<<grid, Tile::kThreads, shared, stream>>>(narrow, act);
        } else {
            iq2_wide_prompt<Wide, Stage::Half, flavor><<<grid, 128, bytes, stream>>>(a, act);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if constexpr (xs) {
        if (stage == Stage::GateUp && a.w4a8_columns == 64) {
            iq2_wide_prompt<Wide, Stage::GateUp, mid><<<grid, 128, bytes, stream>>>(a, act);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (moe_w4a8_can_pair_down(stage, a)) {
            iq2_wide_prompt<MoeW4a8PairStore<Wide>, Stage::Down, mid>
                <<<grid, 128, bytes, stream>>>(a, act);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
    }
    return false;
}


} // namespace ninferno::ops::detail::moe
