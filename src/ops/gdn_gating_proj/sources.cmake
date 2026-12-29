ninferno_target_sources(ninferno_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/bf16/bf16_gdn_norm_gating_proj_27.cu"
  "${CMAKE_CURRENT_LIST_DIR}/bf16/bf16_gdn_norm_gating_split_k.cu"
  "${CMAKE_CURRENT_LIST_DIR}/bf16/bf16_gdn_gating_proj_kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/bf16/bf16_gdn_gating_proj_plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/../wrapper/gdn_gating_proj.cpp"
)

# This pair has no cross-translation-unit device calls. Keep its shared
# reductions local to the same compilation, outside the global device link.
ninferno_target_sources(ninferno_ops_non_rdc PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/gdn_control_pair.cu"
)
