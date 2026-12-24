ninferno_target_sources(ninferno_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/common/causal_column_chunks.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/causal_softmax_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/bf16/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/bf16/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/fp8/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/fp8/tiled_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/fp8/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/int8/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/int8/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/int8/volta_splitd.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/nvfp4/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/nvfp4/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/k8v4/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/k8v4/tiled_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/k8v4/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/packed/packed_softmax_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/packed/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/context/context_softmax_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/context/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/context/launch_fold.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/context/launch_window.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sliding_window/sliding_window_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/sliding_window/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/gemma4_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/kv_copy.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/kv_move.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/narrow.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/volta_decode.cu"
)

if(NINFERNO_BUILD_ARCH GREATER_EQUAL 89)
  # The decode tiles that run beside the weight walk (gemma4/thin_decode.h, kGemma4ThinDecode).
  ninferno_target_sources(ninferno_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/gemma4/thin_decode.cu"
  )
endif()

if(NINFERNO_WITH_NVFP4)
  ninferno_target_sources(ninferno_nvfp4_non_rdc PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/nvfp4/tiled_launch.cu"
  )
elseif(NINFERNO_BUILD_ARCH GREATER_EQUAL 80)
  # From sm_80 without the NVFP4 family: the tiled KV4 kernel without the register transfer
  # (instances.h), in the ops library (no setmaxnreg contract for RDC to break).
  ninferno_target_sources(ninferno_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/nvfp4/tiled_launch.cu"
  )
endif()

# Volta prefill attention over the INT8 cache on the vendored split-D flash kernel (CuTe), on the
# sm_70 tree alone: its include directory and namespace stay private to this translation unit.
if(NINFERNO_CUTLASS_INCLUDE)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/int8/volta_splitd.cu"
    TARGET_DIRECTORY ninferno_ops
    PROPERTIES INCLUDE_DIRECTORIES "${NINFERNO_CUTLASS_INCLUDE};${PROJECT_SOURCE_DIR}/third_party/sm70_flash_d256"
               COMPILE_DEFINITIONS "NINFERNO_VOLTA_SPLITD;FLASH_NAMESPACE=ninferno_sm70_flash"
               COMPILE_OPTIONS "--expt-relaxed-constexpr")
endif()

# The prompt kernel of Gemma 4 is compiled whole on every build: as relocatable device code ptxas
# keeps half of its loop's state on the stack (RTX 4070 Ti, 1,024 tokens of a sliding layer: 361 us
# against 172 of the same kernel in a file of its own).
if(NINFERNO_WITH_NVFP4) # ninferno_ops itself is
  ninferno_target_sources(ninferno_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/gemma4/prompt.cu")
else()
  add_library(ninferno_ops_whole OBJECT
    "${CMAKE_CURRENT_LIST_DIR}/gemma4/prompt.cu")
  ninferno_internal_includes(ninferno_ops_whole)
  ninferno_cuda_non_rdc_archive(ninferno_ops_whole)
  target_link_libraries(ninferno_ops_whole PRIVATE ninferno_core)
  target_sources(ninferno_ops PRIVATE $<TARGET_OBJECTS:ninferno_ops_whole>)
endif()
