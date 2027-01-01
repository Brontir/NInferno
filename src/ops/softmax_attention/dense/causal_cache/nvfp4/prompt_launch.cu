// The prompt kernel's instances over the NVFP4 cache.

#include "ops/softmax_attention/dense/causal_cache/nvfp4/prompt_launch.h"

#if NINFERNO_BUILD_ARCH >= 80
#    include "ops/softmax_attention/dense/causal_cache/nvfp4/prompt_codec.cuh"
#    include "ops/softmax_attention/dense/causal_cache/prompt/launch.cuh"

namespace ninferno::ops::detail {

void nvfp4_kv_prompt(const CausalAttentionOperands& p, Nvfp4KvReadView cache, int multiprocessors,
                     WorkspaceArena& workspace, cudaStream_t stream) {
    with_causal_geometry(p.query_heads, p.kv_heads, [&]<class G>() {
        launch_causal_prompt<Nvfp4PromptCodec, G>(
            p, {cache.keys, cache.values, cache.key_scales, cache.value_scales},
            {cache.tables, cache.valid_columns, cache.table_rows, cache.table_stride},
            multiprocessors, workspace, stream);
    });
}

} // namespace ninferno::ops::detail
#else
#    include <stdexcept>

namespace ninferno::ops::detail {

void nvfp4_kv_prompt(const CausalAttentionOperands&, Nvfp4KvReadView, int, WorkspaceArena&,
                     cudaStream_t) {
    throw std::logic_error("the prompt kernel needs a build of sm_80 or later");
}

} // namespace ninferno::ops::detail
#endif
