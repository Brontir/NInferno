# The selector, with no CUDA runtime (#620 step 11): everything that decides a route and reads no
# device but through the seams (core/device_class.h, core/per_device.h). Compiled once, as objects
# with NINFERNO_HOST_ONLY, and used twice:
# - ninferno_ops_host, a static library for a host-only target (the selector golden's host twin, the
#   route-name test), which links no CUDA runtime and no ninferno_core: the stubs of the device seams
#   (core/*_nodevice.cpp, generic_nodevice.cpp) take their place in that target's own sources;
# - ninferno_ops (sources.cmake), which holds the same objects, so a product binary resolves the
#   seams against the real ninferno_core and the launch code of ninferno_ops in one archive, with no
#   link order between archives to depend on.
# Everything that shapes these objects is here (sources, kernel-facts snapshots, compile
# definitions and options), so a decisions-only tree (NINFERNO_DECISIONS_ONLY, which includes this
# file alone of src/ops) compiles them exactly as a full tree does.

# The kernel-facts snapshots (#612): data/kernel_facts/sm_<arch>.txt, one per build architecture,
# all compiled into every build (ops/generic/kernel_facts.h reads them; the tool that writes them
# is tools/kernel_facts/kernel_facts.py). A new file is picked up at the next configure.
file(GLOB NINFERNO_KERNEL_FACTS_FILES CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_LIST_DIR}/data/kernel_facts/sm_*.txt")
list(SORT NINFERNO_KERNEL_FACTS_FILES)
set(NINFERNO_KERNEL_FACTS_ARRAYS "")
set(NINFERNO_KERNEL_FACTS_ENTRIES "")
foreach(file IN LISTS NINFERNO_KERNEL_FACTS_FILES)
  get_filename_component(stem "${file}" NAME_WE)
  # A Windows build (nvcc with MSVC as the host compiler) makes other register allocations of some
  # kernels than the Linux build the snapshot was read from (02.12: sm_89 and sm_90 r8 /
  # gemma4 rows). data/kernel_facts/windows/sm_<arch>.txt, read off the Windows engine, then
  # describes the engine that ships there (tools/release/windows/package-native.ps1).
  if(WIN32 AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/data/kernel_facts/windows/${stem}.txt")
    set(file "${CMAKE_CURRENT_LIST_DIR}/data/kernel_facts/windows/${stem}.txt")
  endif()
  # A snapshot older than schema 6 (DECISIONS 317) says nothing of a lone warp's chain.
  file(STRINGS "${file}" chain REGEX "^columns family decoder .* wldg_chain$")
  if(NOT chain)
    message(WARNING "${file} has no wldg_chain column: the steps of models in ggml's blocks are "
      "priced by the older round law on ${stem}. Read it again with tools/kernel_facts.")
  endif()
  string(REGEX REPLACE "^sm_" "" label "${stem}")
  ninferno_embed_text("${file}" NINFERNO_KF "${stem}_text")
  string(APPEND NINFERNO_KERNEL_FACTS_ARRAYS
    "inline constexpr char kKernelFacts_${stem}[] = ${${stem}_text};
")
  string(APPEND NINFERNO_KERNEL_FACTS_ENTRIES
    "    {\"${label}\", std::string_view{kKernelFacts_${stem}, sizeof(kKernelFacts_${stem}) - 1}},
")
endforeach()
configure_file("${CMAKE_CURRENT_LIST_DIR}/embedded_kernel_facts.h.in"
  "${CMAKE_CURRENT_BINARY_DIR}/generated/ops/generic/embedded_kernel_facts.h" @ONLY)

add_library(ninferno_ops_host_objects OBJECT
  "${CMAKE_CURRENT_LIST_DIR}/kernel_facts.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/kernel_facts_device.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/generic_routes.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/generic_select.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/generic_rmma_describe.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/generic_gates.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/generic_cost.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/route_analyzer.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/relative_score.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/relative_selector.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/route_duel.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/shortlist.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/resolved_cost.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/tile_work.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution_analysis.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution_forecast.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/residency_cost.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution_tool.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/route_analyzer_tool.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/generic_fp8_block.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/generic_ring.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/generic_wide.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/generic_workspace.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/generic_volta_cutlass_sizes.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/volta_hmma_form.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/route_query.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/route_authorities.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/../prefill_routes.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/../route_pins.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/../route_table.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/generic_ggml_host.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/ggml_mmq_host.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/mmq_unit.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/w4a8_unit.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/../moe/moe_plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/selector_facts_host.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/generic_facts_sink.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/generic_resolve.cpp")
ninferno_internal_includes(ninferno_ops_host_objects)
target_include_directories(ninferno_ops_host_objects PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_definitions(ninferno_ops_host_objects PRIVATE NINFERNO_HOST_ONLY)
target_link_libraries(ninferno_ops_host_objects PRIVATE ninferno_core_host ninferno::json)
# Invalidate the optional relative fit if its training inputs change.
include("${CMAKE_CURRENT_LIST_DIR}/relative_fit_digest.cmake")
ninferno_relative_fit_digest("${PROJECT_SOURCE_DIR}" relative_digest CONFIGURE_DEPENDS)
set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/relative_score.cpp" APPEND PROPERTY
  COMPILE_DEFINITIONS "NINFERNO_RELATIVE_KERNEL_SHA256=\"${relative_digest}\"")
ninferno_ring_digest("${PROJECT_SOURCE_DIR}" ring_digest CONFIGURE_DEPENDS)
ninferno_relative_fit_reviewed("${PROJECT_SOURCE_DIR}" relative_reviewed)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/relative_fit_aged.txt")
set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/relative_score.cpp" APPEND PROPERTY
  COMPILE_DEFINITIONS "NINFERNO_RING_SHA256=\"${ring_digest}\""
                      "NINFERNO_RELATIVE_REVIEWED=\"${relative_reviewed}\"")
ninferno_duel_digest("${PROJECT_SOURCE_DIR}" duel_digest CONFIGURE_DEPENDS)
set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/route_duel.cpp" APPEND PROPERTY
  COMPILE_DEFINITIONS "NINFERNO_DUEL_SHA256=\"${duel_digest}\"")

add_library(ninferno_ops_host STATIC $<TARGET_OBJECTS:ninferno_ops_host_objects>)
target_link_libraries(ninferno_ops_host PUBLIC ninferno_core_host)

# The per-GPU-class route table (routes/<class key>.json, include/ninferno/ops/route_table.h): a
# build run from its own tree reads the source tree's routes/ when none sits beside the executable.
if(NINFERNO_SOURCE_TREE_PATHS)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/../route_table.cpp"
    TARGET_DIRECTORY ninferno_ops_host_objects
    PROPERTIES COMPILE_DEFINITIONS "NINFERNO_DEFAULT_ROUTE_DIR=\"${PROJECT_SOURCE_DIR}/routes\"")
endif()

# The files that compute the kernel roofline's price on the host (kernel_roofline.h: the selector's
# generic_cost.cpp and the price tool, which ninferno_ops compiles in the same directory): no
# multiply-add is fused there, so the price is the same bits on every host and build set, which the
# golden test (test_kernel_roofline.cpp) compares exactly. (The baseline x86-64 target has no FMA;
# this keeps it so under -march or on aarch64.)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/generic_cost.cpp"
                      "${CMAKE_CURRENT_LIST_DIR}/mmq_unit.cpp"
                      "${CMAKE_CURRENT_LIST_DIR}/w4a8_unit.cpp"
                      "${CMAKE_CURRENT_LIST_DIR}/price_tool.cpp"
                      "${CMAKE_CURRENT_LIST_DIR}/route_analyzer.cpp"
                      "${CMAKE_CURRENT_LIST_DIR}/relative_score.cpp"
                      "${CMAKE_CURRENT_LIST_DIR}/resolved_cost.cpp"
                      "${CMAKE_CURRENT_LIST_DIR}/execution_analysis.cpp"
                      "${CMAKE_CURRENT_LIST_DIR}/execution_forecast.cpp"
                      "${CMAKE_CURRENT_LIST_DIR}/residency_cost.cpp"
    TARGET_DIRECTORY ninferno_ops_host_objects
    APPEND PROPERTY COMPILE_OPTIONS "-ffp-contract=off")
endif()

# The Volta CUTLASS route's sizes (host code) answer for the route an sm_70 tree with CUTLASS
# compiles (generic_volta_cutlass.cu, sources.cmake): NINFERNO_VOLTA_CUTLASS where CMakeLists.txt
# fetched CUTLASS, in a decisions-only tree too.
if(NINFERNO_CUTLASS_INCLUDE)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/generic_volta_cutlass_sizes.cpp"
    TARGET_DIRECTORY ninferno_ops_host_objects
    PROPERTIES COMPILE_DEFINITIONS NINFERNO_VOLTA_CUTLASS)
endif()
