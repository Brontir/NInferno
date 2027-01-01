// Generic MoE grouped GEMM, ggml_iq4_nl weights: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {
namespace {

// A step of a row of whole block pairs: two or four blocks are left at its start, and the scales
// load a pair at a time. The published loader reads a row of no whole steps block by block. The
// launch checks the scales' alignment.
struct Iq4NlPairs : generic::GgmlIq4NlDecoder {
    __device__ static __forceinline__ Run load(const generic::GemmArgs& w, int row, int k0) {
        const int first  = (k0 >> 5) & ~3;
        const int quad   = (k0 >> 5) & 3;
        const auto block = static_cast<std::int64_t>(row) * w.groups_per_row + first;
        const auto* c    = reinterpret_cast<const unsigned*>(w.codes + 16 * block + 4 * quad);
        const auto* d    = reinterpret_cast<const unsigned*>(w.scales + 2 * block);
        const bool full  = first + 2 < w.groups_per_row;
        Run r;
        r.qs = make_uint4(c[0], c[4], full ? c[8] : 0U, full ? c[12] : 0U);
        r.qh = make_uint4(0, 0, 0, 0);
        r.dm = make_uint4(d[0], full ? d[1] : 0U, 0, 0);
        return r;
    }
};

#if NINFERNO_BUILD_ARCH >= 80 && NINFERNO_BUILD_ARCH < 89

// NINFERNO-SPECIAL(arch:sm80..sm88): native BF16 and kStepPairs. The long
// prefetch loses on sm89. Revisit when a shorter window beats both schedules.
static_assert(kStepPairs);

// The unsplit Down schedule, four independent row tiles. Group whole pairs of
// blocks, so a row ending in a half step has no inactive group. The launch
// checks both planes' alignment. Each lane loads two adjacent code words in
// one instruction. Within a quad the four lanes read word pairs
// 01, 45, 23, 67, then trade the inner words to recover 04, 15, 26, 37.
struct Iq4NlRows : generic::GgmlIq4NlDecoder {
    static constexpr int kRun        = 16;
    static constexpr int kSplits     = 2;
    static constexpr bool kGroupTail = false;
    static constexpr bool kFinish    = true;
    static constexpr int kBlocks     = 22;

    __device__ static __forceinline__ Run load(const generic::GemmArgs& a, int row, int k0) {
        const int first  = (k0 >> 5) & ~1;
        const int quad   = (k0 >> 4) & 3;
        const auto blk   = static_cast<std::int64_t>(row) * a.groups_per_row + first;
        const auto* v    = reinterpret_cast<const uint2*>(a.codes + 16 * blk);
        const uint2 pair = v[((quad & 1) << 1) | (quad >> 1)];
        Run r{};
        r.qs   = make_uint4(pair.x, pair.y, 0, 0);
        r.dm.x = *reinterpret_cast<const unsigned*>(a.scales + 2 * blk);
        return r;
    }

    // Every active CTA covers whole row tiles. All lanes finish each pair
    // before checking which job columns have a destination.
    __device__ static __forceinline__ Run finish(Run r) {
        const unsigned side  = threadIdx.x & 1U;
        const unsigned other = __shfl_xor_sync(0xffffffffU, side ? r.qs.x : r.qs.y, 1);
        r.qs                 = make_uint4(side ? other : r.qs.x, side ? r.qs.y : other, 0, 0);
        return r;
    }
};

__global__ __launch_bounds__(128, 4) void iq4nl_rows(GemmArgs a) {
    using Tile    = generic::RmmaSchedule<4, 1, 1, 1>;
    using Decoder = Iq4NlRows;
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int job = static_cast<int>(blockIdx.y);
    if (job >= *a.job_total) return;
    const int count = a.job_count[job];
    if (count <= 0) return;
    const int expert            = a.job_expert[job];
    const int col0              = a.job_begin[job];
    const int group             = (threadIdx.x & 31) >> 2;
    const int quad              = threadIdx.x & 3;
    const int local             = blockIdx.x * Tile::kRowsPerCta + (threadIdx.x >> 5) * 16 + group;
    const int row               = local + expert * a.expert_rows;
    const __nv_bfloat16* col[1] = {group < count
                                       ? static_cast<const __nv_bfloat16*>(a.x) +
                                             static_cast<std::int64_t>(col0 + group) * a.ldx
                                       : nullptr};

    // All eleven block pairs fit the warp's load window. Preserve both
    // m16n8k16 instructions per scale and all 22 FP32 FMAs in order.
    constexpr int kPairs = Decoder::kBlocks / 2;
    float acc[1][1][1][4]{};
    Decoder::Run block[kPairs][1][1][2];
#    pragma unroll
    for (int i = 0; i < kPairs; ++i) {
#    pragma unroll
        for (int h = 0; h < 2; ++h)
            block[i][0][0][h] = Decoder::load(a.w, row + 8 * h, 64 * i + 16 * quad);
    }
#    pragma unroll
    for (int i = 0; i < kPairs; ++i)
        generic::mma_step<Decoder, 1, 4, 1, 1>(acc, block[i], col, 64 * i, quad, a.w.k);
#    pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int c = 2 * quad + (e & 1);
        if (c >= count) continue;
        const int offset  = e >= 2 ? 8 : 0;
        const float value = acc[0][0][0][e] + moe_bias(a, row + offset);
        static_cast<__nv_bfloat16*>(
            a.out_bf16)[static_cast<std::int64_t>(col0 + c) * a.ldo + local + offset] =
            __float2bfloat16_rn(value);
    }
}

bool launch_iq4nl_rows(Stage stage, int schedule, const GemmArgs& a, dim3 grid,
                       cudaStream_t stream) {
    if (stage != Stage::Down || a.w.k != 32 * Iq4NlRows::kBlocks ||
        a.w.groups_per_row != Iq4NlRows::kBlocks || a.expert_codes || a.sub_tiles != 1 ||
        a.row_step != 1 || a.rows <= 0 || a.rows % 64 ||
        reinterpret_cast<std::uintptr_t>(a.w.codes) % 8 ||
        reinterpret_cast<std::uintptr_t>(a.w.scales) % 4 || !build_features().mma_bf16_native)
        return false;
    const auto tile = schedule_info(schedule);
    if (tile.warps_m != 4 || tile.warps_k != 1 || tile.m_tiles != 1 || tile.n_tiles != 1)
        return false;
    CUDA_CHECK(pdl::launch({grid, dim3(128), 0, stream}, a.pdl != 0, false, iq4nl_rows, a));
    return true;
}
#endif

} // namespace

void launch_gemm_ggml_iq4nl(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                            cudaStream_t stream) {
#if NINFERNO_BUILD_ARCH >= 80 && NINFERNO_BUILD_ARCH < 89
    if (launch_iq4nl_rows(stage, schedule, args, grid, stream)) return;
#endif
    constexpr unsigned kStages = kStepGateUp | kStepUp | kStepDown;
    // A relocated expert keeps the published loader.
    const bool pairs = args.w.k % 64 == 0 && args.expert_codes == nullptr &&
                       reinterpret_cast<std::uintptr_t>(args.w.scales) % 4 == 0;
    if (pairs ? launch_step_tile<StepDecoder<Iq4NlPairs>, kStages>(stage, schedule, args, grid,
                                                                   stream)
              : launch_step_tile<StepDecoder<generic::GgmlIq4NlDecoder>, kStages>(
                    stage, schedule, args, grid, stream)) {
        return;
    }
    launch_moe<generic::GgmlIq4NlDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
