ninferno_target_sources(ninferno_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/causal_softmax_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/bf16/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/fp8/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/int8/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/nvfp4/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/k8v4/plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/packed/packed_softmax_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dense/context/context_softmax_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/sliding_window/sliding_window_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/gemma4_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/kv_copy.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/kv_move.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/narrow.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/side_decode.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/volta_decode.cu"
)
ninferno_target_sources(ninferno_ops_non_rdc PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/common/causal_column_chunks.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/kv_move.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/bf16/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/bf16/prompt_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/int8/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/int8/prompt_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/int8/volta_splitd.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/packed/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/context/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/context/launch_fold.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/context/launch_window.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sliding_window/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gemma4/prompt.cu"
)
# Volta decodes these codecs in software: whole-program, a prompt over them takes 22 to 51 % longer
# there (DECISIONS 140).
set(codec_kernels ninferno_ops_non_rdc)
if(NINFERNO_BUILD_ARCH STREQUAL "70")
  set(codec_kernels ninferno_ops)
endif()
ninferno_target_sources(${codec_kernels} PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/fp8/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/fp8/tiled_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/fp8/prompt_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/nvfp4/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/nvfp4/prompt_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/k8v4/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/k8v4/tiled_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/k8v4/prompt_launch.cu"
)

if(NINFERNO_BUILD_ARCH GREATER_EQUAL 75)
  # Prompt tiles whose products are summed in FP16 (gemma4/fp16_prompt.h, kGemma4Fp16Full).
  ninferno_target_sources(ninferno_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/gemma4/fp16_prompt.cu"
  )
endif()
if(NINFERNO_BUILD_ARCH GREATER_EQUAL 89)
  # The decode tiles that run beside the weight walk (gemma4/thin_decode.h, kGemma4ThinDecode).
  ninferno_target_sources(ninferno_ops PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/gemma4/thin_decode.cu"
  )
endif()

# Volta prefill attention over the INT8 cache on the vendored split-D flash kernel (CuTe), on the
# sm_70 tree alone: its include directory and namespace stay private to this translation unit.
if(NINFERNO_CUTLASS_INCLUDE)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/dense/causal_cache/int8/volta_splitd.cu"
    TARGET_DIRECTORY ninferno_ops_non_rdc
    PROPERTIES INCLUDE_DIRECTORIES "${NINFERNO_CUTLASS_INCLUDE};${PROJECT_SOURCE_DIR}/third_party/sm70_flash_d256"
               COMPILE_DEFINITIONS "NINFERNO_VOLTA_SPLITD;FLASH_NAMESPACE=ninferno_sm70_flash"
               COMPILE_OPTIONS "--expt-relaxed-constexpr")
endif()

# The int8 prompt kernel of Gemma 4 fills the register file. ptxas's default level hoists its loads
# and spills in its loop (112 bytes a lane; 20 % more time on an RTX 3090), level 1 does neither.
if(NINFERNO_BUILD_ARCH GREATER_EQUAL 75 AND NINFERNO_BUILD_ARCH LESS 89)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/gemma4/prompt.cu"
    TARGET_DIRECTORY ninferno_ops_non_rdc PROPERTIES COMPILE_OPTIONS "-Xptxas=-O1")
endif()
