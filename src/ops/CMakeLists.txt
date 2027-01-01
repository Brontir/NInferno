# Compile policy is owned here; each semantic family explicitly contributes sources.

# The selector's host objects (ninferno_ops_host), with no CUDA runtime: all of src/ops that a
# decisions-only tree builds (NINFERNO_DECISIONS_ONLY, CMakeLists.txt).
include("${CMAKE_CURRENT_LIST_DIR}/generic/host_sources.cmake")
if(NINFERNO_DECISIONS_ONLY)
  return()
endif()

add_library(ninferno_ops STATIC)
ninferno_internal_includes(ninferno_ops)
ninferno_cuda_archive(ninferno_ops)
# The FP8 and BF16 TMA routes encode their tensor maps through the driver API on every build.
target_link_libraries(ninferno_ops PUBLIC ninferno_core CUDA::cuda_driver)

# The kernels that compile whole-program on every tree:
# - the attention over a KV cache (of Gemma 4's the prompt kernel alone), the recurrent state, the KV
#   append and the small kernels of launcher/: with RDC their shuffles are calls, and the attention,
#   which fills the register file, spills in its loops (ninferno_cuda_archive);
# - the warp-specialized SM120 NVFP4 kernels, which move registers from producer to consumer
#   warpgroups by setmaxnreg: RDC makes ptxas discard that contract.
# Each library calls the other's host code. INTERFACE: neither archive waits for the other.
add_library(ninferno_ops_non_rdc STATIC)
ninferno_internal_includes(ninferno_ops_non_rdc)
ninferno_cuda_non_rdc_archive(ninferno_ops_non_rdc)
target_link_libraries(ninferno_ops_non_rdc PUBLIC ninferno_core CUDA::cuda_driver INTERFACE ninferno_ops)
target_link_libraries(ninferno_ops INTERFACE ninferno_ops_non_rdc)

include(basic_sources.cmake)
include("${CMAKE_CURRENT_LIST_DIR}/attn_input_proj/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/candidate_selector/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/context_kv_materialize/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dynamic_grouped_conv/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/fp4_pairs/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/fp8_pairs/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gdn_gating_proj/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gdn_input_proj/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/generic/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/kv_cache/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_add/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_attention/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_pair/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_topk/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/mamba2/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/pruned_head/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/qwen4_hc/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/qwen4_qsa/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dsa/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/rmsnorm_rope/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/softmax_attention/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gemma4_moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/sparse_moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/host_moe/sources.cmake")
