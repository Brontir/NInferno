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

} // namespace

void launch_gemm_ggml_iq4nl(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                        cudaStream_t stream) {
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
