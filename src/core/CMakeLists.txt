# The PCI-ID reference table of board facts (machine_facts.cpp), a JSON file compiled in.
ninferno_embed_text(${CMAKE_CURRENT_SOURCE_DIR}/data/gpu_facts.json NINFERNO_FACTS
  NINFERNO_GPU_FACTS_JSON)
configure_file(embedded_gpu_facts.h.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/core/embedded_gpu_facts.h @ONLY)
# The ISA facts per architecture (isa_facts.cpp), the probe's table compiled in the same way.
ninferno_embed_text(${CMAKE_CURRENT_SOURCE_DIR}/data/isa_facts.json NINFERNO_ISA
  NINFERNO_ISA_FACTS_JSON)
configure_file(embedded_isa_facts.h.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/core/embedded_isa_facts.h @ONLY)
# The SM DRAM rate facts per architecture (sm_rate_facts.cpp), the bytes-in-flight probe's table.
ninferno_embed_text(${CMAKE_CURRENT_SOURCE_DIR}/data/sm_rate_facts.json NINFERNO_SMRATE
  NINFERNO_SM_RATE_FACTS_JSON)
configure_file(embedded_sm_rate_facts.h.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/core/embedded_sm_rate_facts.h @ONLY)
# The loaded DRAM latency per die (dram_latency_facts.cpp), the latload probe's table (#1291).
ninferno_embed_text(${CMAKE_CURRENT_SOURCE_DIR}/data/dram_latency_facts.json NINFERNO_DRAMLAT
  NINFERNO_DRAM_LATENCY_FACTS_JSON)
configure_file(embedded_dram_latency_facts.h.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/core/embedded_dram_latency_facts.h @ONLY)
# The same table as constexpr rows (core/board_registry.h), for the data that is keyed by a board
# at compile time (core/measured_boards.h). The directory is public: the header reaches every
# target that includes it.
ninferno_generate_board_registry(${CMAKE_CURRENT_SOURCE_DIR}/data/gpu_facts.json
  ${CMAKE_CURRENT_BINARY_DIR}/generated_public/core/board_registry_rows.inc)
# And the "archs" array as constexpr rows (core/arch_registry.h): the SM limits per compute
# capability that the build's limits, the MMQ tile widths and the synthetic device class read.
ninferno_generate_arch_registry(${CMAKE_CURRENT_SOURCE_DIR}/data/gpu_facts.json
  ${CMAKE_CURRENT_BINARY_DIR}/generated_public/core/arch_registry_rows.inc)

# The decision code's part of core, with no CUDA runtime: the headers of the facts it reads
# (generation.h, cost_constants.h, mmq_columns.h, board_registry.h and its generated rows) and the
# sources they need. ninferno_core links it; a target that links only this and no cudart can be
# built and run on a machine with no GPU and no CUDA runtime library (tests/cmake/DecisionTests.cmake
# asserts the closure); one toolkit header is still read (kernel_occupancy.cpp, below).
add_library(ninferno_core_host STATIC
  dtype.cpp
  device_class_host.cpp
  machine_facts.cpp
  isa_facts.cpp
  sm_rate_facts.cpp
  dram_latency_facts.cpp
  gate_atlas.cpp
  layout.cpp
  weight_view.cpp
  ggml_frag.cpp
  ggml_block_layout.cpp
  host_memory.cpp
  sha256.cpp
  tensor.cpp
  kernel_occupancy.cpp
  weight_walk_shape.cpp
)
ninferno_internal_includes(ninferno_core_host)
target_include_directories(ninferno_core_host PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_include_directories(ninferno_core_host PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/generated_public)
target_link_libraries(ninferno_core_host PRIVATE ninferno::json)
# kernel_occupancy.cpp reads the toolkit's cuda_occupancy.h, a header-only calculator: the include
# directory, no library (the toolkit's, or in a decisions-only tree the one found by path,
# cmake/Dependencies.cmake).
target_include_directories(ninferno_core_host SYSTEM PRIVATE ${NINFERNO_CUDA_OCCUPANCY_INCLUDE_DIRS})

# A decisions-only tree (NINFERNO_DECISIONS_ONLY, CMakeLists.txt) builds core's host part alone.
if(NINFERNO_DECISIONS_ONLY)
  return()
endif()

# core/device_class_nodevice.cpp is current_device_class() of a build with no CUDA runtime: it
# always throws. core/per_device_nodevice.cpp is the same for current_device_ordinal() (it throws)
# and current_device_ordinal_or_none() (-1); per_device.cpp holds the real ones. A host-only test
# adds both to its own sources (an object, so no archive order matters); nothing beside
# ninferno_core links them, which defines the real ones.

add_library(ninferno_core STATIC
  arena.cu
  cyclic_kv_copy.cu
  device.cu
  kernel_recording.cpp
  board_heat.cpp
  device_class.cpp
  per_device.cpp
  device_traits.cpp
  device_image_probe.cu
  tune_timer.cu
  host_worker_pool.cpp
  gdn_replay_records.cpp
  cyclic_kv_cache.cpp
  host_kv_arena.cpp
  host_pages.cpp
  paged_kv_cache.cpp
  kv_page_copy.cu
  linear_attention_state.cpp
  decode_graph.cpp
  weight_peak.cu
  weight_walk.cu
  debug_poison.cpp
  debug_fault.cu
)
ninferno_internal_includes(ninferno_core)
target_include_directories(ninferno_core PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_include_directories(ninferno_core PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/generated_public)
ninferno_cuda_archive(ninferno_core)
target_link_libraries(ninferno_core PUBLIC ninferno_core_host ninferno::cudart CUDA::nvtx3 Threads::Threads
  PRIVATE ninferno::json)
