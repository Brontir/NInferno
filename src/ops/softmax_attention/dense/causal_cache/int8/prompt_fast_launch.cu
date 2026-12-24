// The INT8 prompt kernel's instances.

#include "ops/softmax_attention/dense/causal_cache/int8/prompt_fast_launch.h"

#if NINFERNO_BUILD_ARCH >= 80
#    include "ops/softmax_attention/dense/causal_cache/int8/prompt_fast_launch.cuh"

namespace ninferno::ops::detail {

void int8_kv_prompt_fast(const CausalAttentionOperands& p, Int8KvReadView cache,
                         int multiprocessors, WorkspaceArena& workspace, cudaStream_t stream) {
    with_causal_geometry(p.query_heads, p.kv_heads, [&]<class G>() {
        launch_int8_kv_prompt_fast<G>(p, cache, multiprocessors, &workspace, stream);
    });
}

} // namespace ninferno::ops::detail
#endif
