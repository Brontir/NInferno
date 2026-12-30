// The launch of the int8 ring tile of the verify widths (Family::RingMma): a call's passes, each to
// its codec's kernels (generic_ring_launch.cuh, a translation unit a codec), and the launch that
// quantizes the activation before them.

#include "core/device.h"
#include "core/device_class.h"
#include "core/pdl.cuh"
#include "ops/generic/compiled_codecs.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_ring_quantize.cuh"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace ninferno::ops::detail::generic {

// generic_ring_launch.cuh; generic_ring_q4k.cu and the rest instantiate it.
template <WeightCodec Codec>
void launch_ring_codec(Epilogue epilogue, const GemmArgs& args, const RingLaunch& launch,
                       WorkspaceArena* workspace, cudaStream_t stream);

void launch_ring_quantizer(const GemmArgs& a, const RingLaunch& l,
                           const ring::ActivationLayout& layout, const ring::Activation& x,
                           cudaStream_t stream) {
    const int each = l.tile.columns / l.tile.planes;
    const auto parts =
        static_cast<int>(ring_planes(l, a.k, (a.tokens + each - 1) / each).parts / sizeof(uint4));
    const auto q =
        ring::quantizer(l.tile.planes, a.ldx, a.k, a.tokens, parts, layout, device_class().sms);
    CUDA_CHECK(pdl::launch_dependent({dim3(q.ctas), dim3(q.threads), 0, stream}, q.kernel,
                                     static_cast<const __nv_bfloat16*>(a.x), a.ldx, a.k, a.tokens,
                                     l.tile.columns, layout, x, parts));
}

void launch_ring(int schedule, WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                 WorkspaceArena* workspace, cudaStream_t stream) {
    for (int first = 0, tokens = 0; first < args.tokens; first += tokens) {
        const int left = args.tokens - first, pass_tokens = ring_next_pass(schedule, left);
        tokens              = pass_tokens * ring_batch_passes(schedule, left);
        const GemmArgs pass = token_slice(args, first, tokens);
        const RingLaunch launch =
            ring_launch(schedule, codec, args.k, args.rows, epilogue, pass_tokens);
        switch (codec) {
#define NINFERNO_RING_CASE(CODEC, TYPE, ROW_BYTES, MINS, TABLE_BYTES, GROUP, DECODE)               \
    case WeightCodec::CODEC:                                                                       \
        launch_ring_codec<WeightCodec::CODEC>(epilogue, pass, launch, workspace, stream);          \
        break;
            NINFERNO_RING_CODECS(NINFERNO_RING_CASE)
#undef NINFERNO_RING_CASE
        default:
            throw std::invalid_argument("generic ring: the format has no ring codec");
        }
        if (kernel_describe_target() != nullptr) return;
    }
}

} // namespace ninferno::ops::detail::generic
