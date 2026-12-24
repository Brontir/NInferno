ninferno_target_sources(ninferno_ops_non_rdc PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/index.cu"
  "${CMAKE_CURRENT_LIST_DIR}/masked_attention.cu"
  "${CMAKE_CURRENT_LIST_DIR}/row_attention.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sparse_attention.cu"
)
