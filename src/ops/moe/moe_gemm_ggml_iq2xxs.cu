// Generic MoE grouped GEMM, ggml_iq2_xxs weights: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_iq2_levels.cuh"
#include "ops/moe/moe_step_tile.cuh"
#include "ops/moe/moe_iq_short_down.cuh"

namespace ninferno::ops::detail::moe {

#if NINFERNO_BUILD_ARCH >= 80
namespace {

// For IQ2_XXS the staged magnitude byte is 0x08, 0x19, or 0x2b.
// Convert each to the exact 0x40, 0x41, or 0x52 positive BF16 selector.
struct XxsSigns : generic::GgmlIq2XxsDecoder {
    static constexpr int kTableWords = 768;

    __device__ static __forceinline__ unsigned* table() {
        __shared__ unsigned words[kTableWords];
        return words;
    }

    __device__ static __forceinline__ unsigned signs(unsigned nibble) {
        return ((nibble * 0x00204081U) & 0x01010101U) << 5;
    }

    __device__ static __forceinline__ void stage() {
        const unsigned tid = threadIdx.x;
#    pragma unroll
        for (int i = 0; i < 2; i++) {
            const unsigned v = generic::ggml_iq::kIq2xxsGrid[tid + i * 256];
            table()[tid + i * 256] =
                0x40404040u | ((v >> 4) & 0x03030303u) | ((v & 0x20202020u) >> 1);
        }
        const unsigned bits = tid >> 1;
        const unsigned mask = bits | ((__popc(bits) & 1u) << 7);
        table()[512 + tid]  = signs((mask >> (4 * (tid & 1))) & 15u);
    }

    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        const unsigned side = threadIdx.x & 1u;
        const unsigned idx  = ((j < 4 ? r.idx.x : r.idx.y) >> (8 * (j & 3))) & 255u;
        const unsigned mask = (generic::uint4_word(r.ss, j >> 1) >> (14 * (j & 1))) & 127u;
        const unsigned sel  = table()[2 * idx + side] | table()[512 + 2 * mask + side];
        lo                  = __byte_perm(0x002cc800u, 0xc2c14241u, sel);
        hi                  = __byte_perm(0x002cc800u, 0xc2c14241u, sel >> 16);
    }
};

// IQ2_XXS stores four level indices followed by four seven-bit sign
// indices and a four-bit scale in every 32-value group. The Down CTA
// of 128 threads builds the signs for every possible index once.
struct XxsDown : generic::GgmlIq2XxsDecoder {
    static constexpr int kTableWords = 512;

    __device__ static __forceinline__ unsigned* table() {
        __shared__ unsigned words[kTableWords];
        return words;
    }

    __device__ static __forceinline__ unsigned signs(unsigned nibble) {
        return ((nibble * 0x00204081U) & 0x01010101U) << 5;
    }

    __device__ static __forceinline__ void stage() {
        const unsigned tid  = threadIdx.x;
        const unsigned mask = tid | ((static_cast<unsigned>(__popc(tid)) & 1U) << 7);
#    pragma unroll
        for (int i = 0; i < 2; ++i) { table()[tid + i * 128] = kIq2xxsLevels[tid + i * 128]; }
        table()[256 + 2 * tid] = signs(mask & 15U);
        table()[257 + 2 * tid] = signs(mask >> 4);
    }

    // Every selector nibble is in 0..7, also after signing. No
    // sign-replicating selector (8..15) needs to be masked out.
    __device__ static __forceinline__ unsigned pick(unsigned a, unsigned b, unsigned sel) {
        unsigned v;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(sel));
        return v;
    }

    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        const unsigned mask = (generic::uint4_word(r.ss, j >> 1) >> (14 * (j & 1))) & 127U;
        const unsigned idx  = ((j < 4 ? r.idx.x : r.idx.y) >> (8 * (j & 3))) & 255U;
        const unsigned side = threadIdx.x & 1U;
        // One level word holds both sides. Expand this lane's half to
        // selectors 40, 41 or 52 in hex, then apply the sign in bit 5.
        const unsigned level = pick(0x00524140U, 0, table()[idx] >> (16 * side));
        const unsigned sel   = level | table()[256 + 2 * mask + side];
        lo                   = pick(0x002cc800U, 0xc2c14241U, sel);
        hi                   = pick(0x002cc800U, 0xc2c14241U, sel >> 16);
    }

    // 4 + n/4 minus 3.875 gives (0.5 + n)/4 exactly.
    __device__ static __forceinline__ float sub_scale(const Run& r, int g) {
        const unsigned n = (r.dsc >> (16 + 4 * g)) & 15U;
        return generic::half_bits(r.dsc) * (__uint_as_float(0x40800000U | (n << 19)) - 3.875F);
    }
};

template <bool Relocated>
__global__ __launch_bounds__(128, 4) void iq2xxs_short(GemmArgs a) {
    iq_short_down<XxsDown, Relocated>(a);
}

inline bool launch_iq2xxs_down(Stage stage, int schedule, const GemmArgs& a, dim3 grid,
                               cudaStream_t stream) {
    if (stage != Stage::Down || a.sub_tiles != 1 || a.row_step != 1 || a.w.k != 512 ||
        a.w.groups_per_row != 2 || !build_features().mma_bf16_native)
        return false;
    const auto t = schedule_info(schedule);
    if (t.m_tiles != 1 || t.n_tiles != 1) return false;
    if (t.warps_m == 1 && t.warps_k == 4)
        return launch_step_tile_at<StepDecoder<XxsDown>, 4, Stage::Down, false>(a, grid, stream);
    if (t.warps_m != 4 || t.warps_k != 1 || a.rows % 64) return false;
    const auto kernel = a.expert_codes ? iq2xxs_short<true> : iq2xxs_short<false>;
    CUDA_CHECK(pdl::launch({grid, dim3(128), 0, stream}, a.pdl != 0, false, kernel, a));
    return true;
}

} // namespace
#endif

void launch_gemm_ggml_iq2xxs(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                             cudaStream_t stream) {
#if NINFERNO_BUILD_ARCH >= 80
    if (launch_step_half<XxsSigns, false, false>(stage, schedule, args, grid, stream)) return;
    if (launch_iq2xxs_down(stage, schedule, args, grid, stream)) return;
#endif
    if (launch_step_tile<StepDecoder<generic::GgmlIq2XxsDecoder>,
                         kStepGateUp | kStepUp | kStepDown>(stage, schedule, args, grid, stream))
        return;
    launch_moe<generic::GgmlIq2XxsDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
