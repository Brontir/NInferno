// The prompt kernel's instances over the FP8 cache.

#include "ops/softmax_attention/dense/causal_cache/fp8/prompt_launch.h"

#if NINFERNO_BUILD_ARCH >= 80
#    include "ops/softmax_attention/dense/causal_cache/fp8/prompt_codec.cuh"
#    include "ops/softmax_attention/dense/causal_cache/prompt/launch.cuh"

namespace ninferno::ops::detail {

void fp8_kv_prompt(const CausalAttentionOperands& p, Fp8KvReadView cache, int multiprocessors,
                   WorkspaceArena& workspace, cudaStream_t stream) {
    with_causal_geometry(p.query_heads, p.kv_heads, [&]<class G>() {
        launch_causal_prompt<Fp8PromptCodec, G>(
            p, {cache.keys, cache.values, cache.key_scales, cache.value_scales},
            {cache.tables, cache.valid_columns, cache.table_rows, cache.table_stride},
            multiprocessors, workspace, stream);
    });
}

} // namespace ninferno::ops::detail
#else
#    include <stdexcept>

namespace ninferno::ops::detail {

void fp8_kv_prompt(const CausalAttentionOperands&, Fp8KvReadView, int, WorkspaceArena&,
                   cudaStream_t) {
    throw std::logic_error("the prompt kernel needs a build of sm_80 or later");
}

} // namespace ninferno::ops::detail
#endif
