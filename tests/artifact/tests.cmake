ninferno_add_test(ninferno_artifact_reader_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_reader.cpp"
  LIBRARIES ninferno_artifact)

# STATIC_LINK: the wraps below rewrite the calls of the objects linked into this executable only,
# never those made inside the shared test library.
ninferno_add_test(ninferno_artifact_materialization_test LABELS gpu STATIC_LINK
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_materialization.cpp" "${CMAKE_CURRENT_LIST_DIR}/materialization_cuda_errors.cpp"
  LIBRARIES ninferno_artifact)

target_link_options(ninferno_artifact_materialization_test PRIVATE
  "LINKER:--wrap=cudaMalloc"
  "LINKER:--wrap=cudaMallocHost"
  "LINKER:--wrap=cudaHostRegister"
  "LINKER:--wrap=cudaFree"
  "LINKER:--wrap=cudaFreeHost"
  "LINKER:--wrap=cudaHostUnregister"
  "LINKER:--wrap=cudaEventCreateWithFlags"
  "LINKER:--wrap=cudaEventRecord"
  "LINKER:--wrap=cudaMemcpyAsync"
  "LINKER:--wrap=cudaStreamSynchronize")

add_test(NAME ninferno_artifact_writer_interop_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/writer_interop.py"
    $<TARGET_FILE:ninferno_artifact_materialization_test>)
ninferno_label_tests(ninferno_artifact_writer_interop_test LABELS gpu)

set_tests_properties(
  ninferno_artifact_writer_interop_test
  PROPERTIES SKIP_RETURN_CODE 77)

set_tests_properties(
  ninferno_artifact_materialization_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_artifact_routed_experts_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_routed_experts.cpp"
  LIBRARIES ninferno_artifact)

# The RAM check before a host-placed table is pinned (#1373). No GPU.
ninferno_add_test(ninferno_artifact_mapped_host_fit_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mapped_host_fit.cpp"
  LIBRARIES ninferno_artifact)

# A table's rows read from its file through the row cache (artifact/table_rows.h): the bytes of
# every asked row (page-straddling rows, duplicates, eviction under a small cache, a table cut over
# two files), the cache's hits, refusals of rows outside the table and of a layout past the file's
# end. No GPU.
ninferno_add_test(ninferno_artifact_table_rows_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_table_rows.cpp"
  LIBRARIES ninferno_artifact)
