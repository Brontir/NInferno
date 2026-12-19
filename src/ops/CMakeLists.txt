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
if(NINFERNO_WITH_NVFP4)
  target_link_libraries(ninferno_ops PUBLIC ninferno_core PRIVATE ninferno_nvfp4_non_rdc)
else()
  target_link_libraries(ninferno_ops PUBLIC ninferno_core)
endif()
# The FP8 and BF16 TMA routes encode their tensor maps through the driver API on every build.
target_link_libraries(ninferno_ops PUBLIC CUDA::cuda_driver)

# Warp-specialized SM120 NVFP4 kernels use setmaxnreg to transfer registers from
# producer to consumer warpgroups. RDC makes ptxas discard that contract. These
# self-contained kernels therefore use a non-RDC archive and host launchers.
# Builds without the native NVFP4 family have no sources for it, so the archive is not created
# (sm_80-89 compile the KV4 tiled kernel's 4-producer form, without setmaxnreg, in ninferno_ops).
if(NINFERNO_WITH_NVFP4)
  add_library(ninferno_nvfp4_non_rdc STATIC)
  ninferno_internal_includes(ninferno_nvfp4_non_rdc)
  ninferno_cuda_non_rdc_archive(ninferno_nvfp4_non_rdc)
  target_link_libraries(ninferno_nvfp4_non_rdc PRIVATE ninferno_core ninferno::cudart CUDA::cuda_driver)
endif()

include(basic_sources.cmake)
include("${CMAKE_CURRENT_LIST_DIR}/attn_input_proj/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/candidate_selector/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/context_kv_materialize/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dynamic_grouped_conv/sources.cmake")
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
include("${CMAKE_CURRENT_LIST_DIR}/qwen4_hc/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/qwen4_qsa/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dsa/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/rmsnorm_rope/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/softmax_attention/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gemma4_moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/sparse_moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/host_moe/sources.cmake")
