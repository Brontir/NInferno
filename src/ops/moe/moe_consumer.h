#pragma once

#include "ops/moe/moe_internal.h"

namespace ninferno::ops::detail::moe {

// Offer a separate combine to one consumer while the GPU workspace is live.
// If the stage has already combined or the consumer declines, out is materialized.
struct CombineConsumer {
    const void* context;
    bool (*launch)(const CombineArgs&, const void*, cudaStream_t);
    bool used = false;
};

void moe_with_consumer(const Tensor& x, const MoeWeights& w, const MoeConfig& c,
                       MoeEpilogue epilogue, Tensor& out, WorkspaceArena& workspace,
                       cudaStream_t stream, const Tensor* router_input, CombineConsumer* consumer);

} // namespace ninferno::ops::detail::moe
