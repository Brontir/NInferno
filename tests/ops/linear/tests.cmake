add_library(ninferno_linear_test_support STATIC
  "${CMAKE_CURRENT_LIST_DIR}/linear_test_common.cpp")
ninferno_test_includes(ninferno_linear_test_support)
ninferno_op_oracle_options(ninferno_linear_test_support)
target_link_libraries(ninferno_linear_test_support PUBLIC ninferno::ops)

ninferno_add_op_test(ninferno_linear_q8_pair_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q8_pair.cpp"
  LIBRARIES ninferno_linear_test_support)

ninferno_add_op_test(ninferno_linear_q4_prepared_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q4_prepared.cu"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_linear_q4_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q4_a16.cpp"
  LIBRARIES ninferno_linear_test_support)

ninferno_add_op_test(ninferno_linear_q5_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q5_a16.cpp"
  LIBRARIES ninferno_linear_test_support)

ninferno_add_op_test(ninferno_linear_q8_multi_tile_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q8_multi_tile.cpp"
  LIBRARIES ninferno_linear_test_support)

ninferno_add_op_test(ninferno_linear_q6_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q6_a16.cpp"
  LIBRARIES ninferno_linear_test_support)

ninferno_add_op_test(ninferno_linear_q8_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q8_a16.cpp"
  LIBRARIES ninferno_linear_test_support)

ninferno_add_op_test(ninferno_linear_q8_decode_scales_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q8_decode_scales.cpp"
  LIBRARIES ninferno_linear_test_support)

# NVFP4 kernels ship only in the 120a build.
if(NINFERNO_WITH_NVFP4)
  ninferno_add_op_test(ninferno_linear_nvfp4_a16_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a16.cpp"
    LIBRARIES ninferno_linear_test_support)

  ninferno_add_op_test(ninferno_linear_nvfp4_a4_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a4.cpp"
    LIBRARIES ninferno_linear_test_support)
endif()

ninferno_add_op_test(ninferno_linear_fp8_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_a16.cpp"
  LIBRARIES ninferno_linear_test_support)

ninferno_add_op_test(ninferno_linear_fp8_a8_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_a8.cpp"
  LIBRARIES ninferno_linear_test_support)

ninferno_add_op_test(ninferno_linear_fp8_row_scales_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_row_scales.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_linear_bf16_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_bf16_a16.cpp"
  LIBRARIES ninferno_ops)

# Gemma 4 26B-A4B / 31B projection shapes, one executable per weight format (NVFP4 in the 120a
# build only).
set(NINFERNO_GEMMA4_LINEAR_FORMATS Q8 Q6)
if(NINFERNO_WITH_NVFP4)
  list(PREPEND NINFERNO_GEMMA4_LINEAR_FORMATS NVFP4)
endif()
foreach(format IN LISTS NINFERNO_GEMMA4_LINEAR_FORMATS)
  string(TOLOWER "${format}" format_name)
  ninferno_add_op_test(ninferno_linear_gemma4_${format_name}_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_gemma4_shapes.cpp"
    LIBRARIES ninferno_linear_test_support)
  target_compile_definitions(ninferno_linear_gemma4_${format_name}_test PRIVATE
    NINFERNO_GEMMA4_FORMAT_${format})
endforeach()

# A Gemma 4 projection's column does not depend on the call's token count.
ninferno_add_op_test(ninferno_linear_gemma4_token_invariance_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_gemma4_token_invariance.cpp"
  LIBRARIES ninferno_linear_test_support)

# A Qwen 3.x prefill op's column does not depend on the call's token count or start.
ninferno_add_op_test(ninferno_qwen_prefill_token_invariance_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen_prefill_token_invariance.cpp"
  LIBRARIES ninferno_linear_test_support)

# A prefill call of 1 to 16 tokens gives each the bytes of the wide call that holds it.
ninferno_add_op_test(ninferno_prefill_narrow_calls_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_narrow_calls.cpp"
  LIBRARIES ninferno_linear_test_support)

# Route tables of the generic projection path: lookup, prefill route, refusals.
ninferno_add_op_test(ninferno_route_table_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_table.cpp"
  LIBRARIES ninferno_linear_test_support ninferno::json)
# Every format and activation path over the scale domain (tensor scale 3e-4..2.5, block
# scales across 2^16 with E4M3 and FP16 subnormals, N and K off the 512 grid, M = 1, 3, 127, 129).
ninferno_add_op_test(ninferno_linear_scale_domain_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_scale_domain.cpp"
  LIBRARIES ninferno_linear_test_support)

add_test(NAME ninferno_route_table_malformed_default_test
  COMMAND ninferno_route_table_test --malformed-default)
ninferno_label_tests(ninferno_route_table_malformed_default_test LABELS gpu)
set_tests_properties(ninferno_route_table_malformed_default_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME ninferno_route_table_similar_default_test
  COMMAND ninferno_route_table_test --similar-default)
ninferno_label_tests(ninferno_route_table_similar_default_test LABELS gpu)
set_tests_properties(ninferno_route_table_similar_default_test PROPERTIES SKIP_RETURN_CODE 77)
# Every shipped table's gpu.pci_id is the board of its class, read on that board (substituted, no
# GPU): the table is its own, at distance 0 (#612 step 9).
add_test(NAME ninferno_route_table_shipped_boards_test
  COMMAND ninferno_route_table_test --shipped-boards)
set_tests_properties(ninferno_route_table_shipped_boards_test PROPERTIES LABELS host)
# The engine analyzer answers T 1-8 on the boards the switch scored it on and nowhere else (GA102,
# an unknown sm_89 board from its driver values; not sm_80, Volta, an A4 call or Legacy). No GPU.
add_test(NAME ninferno_route_table_analyzer_scope_test
  COMMAND ninferno_route_table_test --analyzer-scope)
set_tests_properties(ninferno_route_table_analyzer_scope_test PROPERTIES LABELS host)
ninferno_add_op_test(ninferno_scalar_projection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_scalar_projection.cpp"
  LIBRARIES ninferno_linear_test_support)

# The generic projection path: random and awkward shapes in every format, every op and route,
# against an FP64 reference GEMM, plus the token invariance of the prefill-admissible routes.
ninferno_add_op_test(ninferno_linear_generic_test LABELS gpu slow
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_generic_linear.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/sm_hold.cu"
  LIBRARIES ninferno_linear_test_support)

# The 16-bit ring schedule byte for byte against its arithmetic on the host: every codec, widths of
# 1 to 64 tokens, epilogues and cuts over CTAs.
ninferno_add_op_test(ninferno_linear_ring_exact_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ring_exact.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/ring_exact_board.cu"
  LIBRARIES ninferno_linear_test_support)

# The companion that reads weights ahead of a decode graph (core/weight_walk.h): the same bytes
# beside it, the units it reads, its end, and the boards that get one.
ninferno_add_op_test(ninferno_weight_walk_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_weight_walk.cu"
  LIBRARIES ninferno_linear_test_support)

# A generic launch's overlap with its neighbours (#309): join, release and prefetch with the
# reason each is refused, as run_route applies them (host only).
ninferno_add_op_test(ninferno_launch_overlap_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_launch_overlap.cpp"
  LIBRARIES ninferno_linear_test_support)

# The register MMA's pre-summed activation group plane (#619): which calls take it, its workspace
# and demotion (host), the pre-pass bit for bit against the CPU and the instance the price
# describes (GPU; skipped without one).
ninferno_add_op_test(ninferno_group_sums_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_group_sums.cpp"
  LIBRARIES ninferno_linear_test_support)
set_tests_properties(ninferno_group_sums_test PROPERTIES SKIP_RETURN_CODE 77)

# Scratch read lifetimes of generic launches (#309): which launch reads or writes which workspace
# region until when, and that no launch starting under its predecessor takes a region it still
# uses (host only).
ninferno_add_op_test(ninferno_scratch_lifetime_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_scratch_lifetime.cpp"
  LIBRARIES ninferno_linear_test_support)

# A route's tile and logical traffic (#298): the schedules' declared geometry (host only).
ninferno_add_op_test(ninferno_route_traffic_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_traffic.cpp"
  LIBRARIES ninferno_linear_test_support)

# A slice of a fused weight and a row view are priced, described and routed as a standalone weight
# of their own shape on every golden board, the R8 verify gate included (#640, #704, host only).
ninferno_add_op_test(ninferno_slice_price_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_slice_price.cpp"
  LIBRARIES ninferno_linear_test_support)

# A route's description (#298): the fields agree with the functions the launch and selector ask.
ninferno_add_op_test(ninferno_route_description_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_description.cpp"
  LIBRARIES ninferno_linear_test_support)

set_tests_properties(ninferno_route_description_test PROPERTIES SKIP_RETURN_CODE 77)

# The same on a substituted GV100: a tiled call of a CUTLASS-only format without room for the
# decoded copy runs the A16 register MMA and the description says so (#653, #1407); a MoE layer's
# A16 shared expert has its copy reserved (#1407).
ninferno_add_op_test(ninferno_route_description_volta_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_description_volta.cpp"
  LIBRARIES ninferno_linear_test_support)

set_tests_properties(ninferno_route_description_volta_test PROPERTIES SKIP_RETURN_CODE 77)

# Route selection on the GPU classes this machine lacks (substituted DeviceClass, one process
# per board): every choice admitted, no feature the board lacks, its own route table.
ninferno_add_op_test(ninferno_route_classes_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_classes.cpp"
  LIBRARIES ninferno_linear_test_support)

# The generic path's coverage lint (#619 K2): on the golden boards of this build's architecture,
# every served format, activation mode and width band has a family on the device's own
# instructions, not only the scalar kernel or an emulated MMA; the known holes are listed in the
# test with their reasons. The served modes are convert's kept_policy / head_policy under each
# --activations mode (ninferno_convert). It reads no GPU's timing, but needs one visible: ggml's
# matrix kernel reads the device's properties when it describes a route, as in the selector golden
# test (without a device: cudaErrorNoDevice; host again once #763 is fixed). Skips (77) on an
# architecture the release does not ship.
ninferno_add_op_test(ninferno_coverage_report_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_coverage_report.cpp"
  LIBRARIES ninferno_linear_test_support ninferno_convert)
target_compile_definitions(ninferno_coverage_report_test PRIVATE
  NINFERNO_RELEASE_CUDA_ARCHS="$<JOIN:${NINFERNO_CUDA_ARCHS},$<COMMA>>")

# The format traits table against the predicates it replaced, for every QType.
ninferno_add_op_test(ninferno_format_traits_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_format_traits.cpp"
  LIBRARIES ninferno_linear_test_support)

# The codec traits rows (ops/generic/codec_traits.h, #615 F3; generic_codec_traits.cu proves them
# against the codec structs) against the literals r8_fits, w4a8_fits and mmq_plane_bytes carried
# before, for every QType; no GPU needed.
ninferno_add_op_test(ninferno_codec_traits_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_codec_traits.cpp"
  LIBRARIES ninferno_linear_test_support)
set_tests_properties(ninferno_codec_traits_test PROPERTIES LABELS host)

# The kernel roofline (#613 PR-4): price_routes prices equal the golden table of the formula
# it replaced (fixed outputs from before the move), and
# the selector's priced routes are the roofline's terms (host only).
ninferno_add_op_test(ninferno_kernel_roofline_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernel_roofline.cpp"
  LIBRARIES ninferno_linear_test_support)

# The R8 decode schedule law's terms (ops/generic/r8_law.h, #613 PR-10) on constructed facts, the
# kernel keys the R8 launch names, and the selector's law (law_r8) against the frozen T=1
# predictions of tests/fixtures/r8_law on substituted boards.
ninferno_add_op_test(ninferno_r8_law_test LABELS host NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_r8_law.cpp"
  LIBRARIES ninferno_linear_test_support)

# The law's per-board prediction over a shapes file (tests/ops/linear/r8_law_predict.cpp): built so
# that it keeps compiling, run by hand; its output is committed before a grid is scored (#613 PR-10).
ninferno_add_test(ninferno_r8_law_predict
  NO_DEFAULT_TEST
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/r8_law_predict.cpp"
  LIBRARIES ninferno_linear_test_support)

# The generator of that golden table (tests/ops/linear/gen_kernel_roofline_golden.cpp): built so that
# it keeps compiling, not run by ctest (it is run once, against the code before the move).
ninferno_add_test(ninferno_gen_kernel_roofline_golden
  NO_DEFAULT_TEST
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/gen_kernel_roofline_golden.cpp"
  LIBRARIES ninferno_linear_test_support)

# ops::linear's candidates per call (#306): the owned Q8 kernel's launch and the generic route,
# one selected as dispatch_linear runs.
# The activation each generic route prepares and which preparations serve one another (#308).
ninferno_add_op_test(ninferno_prepared_rules_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prepared_rules.cpp"
  LIBRARIES ninferno_linear_test_support)

ninferno_add_op_test(ninferno_linear_candidates_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_candidates.cpp"
  LIBRARIES ninferno_linear_test_support)

# The generic path's choices on the substituted boards against
# selector_golden/<build set>/<board>/<format>.txt (one file per format, header.txt the board's
# header): a selector change shows line by line; a refactor must leave every file as it was.
ninferno_add_op_test(ninferno_selector_golden_test LABELS gpu golden slow
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_selector_golden.cpp"
  LIBRARIES ninferno_linear_test_support)
target_compile_definitions(ninferno_selector_golden_test PRIVATE
  NINFERNO_SELECTOR_GOLDEN_DIR="${CMAKE_CURRENT_LIST_DIR}/selector_golden")
# It dumps every board twice over (once a process per board, then all in one): minutes of CPU.
set_tests_properties(ninferno_selector_golden_test PROPERTIES TIMEOUT 1800)

# The selector's register-MMA kernel description (rmma_resources: facts, no CUDA) equals the launch's
# own (rmma_resources_by_launch, the real launch run in describe mode), per format, schedule,
# epilogue and width on every board with facts (#620). No GPU.
ninferno_add_op_test(ninferno_rmma_describe_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rmma_describe.cpp"
  LIBRARIES ninferno_linear_test_support)

# The selector on the real device with no substituted board: select_route and w4a8_ws_extra return,
# and the R8 decode table of a board that has one is found (#620). Skips (77) without a GPU.
ninferno_add_op_test(ninferno_selector_real_device_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_selector_real_device.cpp"
  LIBRARIES ninferno_linear_test_support)

# The kernel-facts snapshots the register-MMA price reads (ops/generic/kernel_facts.h, #612).
# Three checks, from the data inwards:
# - ninferno_kernel_facts_test: this build's register-MMA kernels, read off the linked binary with
#   cuobjdump (tools/kernel_facts/kernel_facts.py), equal the committed snapshot of its
#   architecture; no GPU. Skips (77) where this nvcc is not the snapshot's (ptxas then allocates
#   other registers by construction; the price reads the snapshot either way), and then its last
#   line is `KERNEL FACTS NOT CHECKED: build nvcc X, snapshot nvcc Y (sm_NN): resources not
#   compared` (#1509): a skip is not a pass, tools/audit/ctest_skips.sh lists the line after the
#   run and exits 1 on it, so a gate reading it counts the check as not run. A mismatch names
#   the kernels and the command that regenerates the file. Where the snapshot carries loop counts
#   and the nvcc is its own, the check disassembles every register-MMA kernel (about 2400), which
#   takes minutes (560 s in one sm_120a build); a snapshot without loop counts (schema 1: sm_70
#   alone, waived by name in ninferno_kernel_facts_lookup_test, which fails on any other) is
#   compared in seconds, and another nvcc skips. The test checks this build's architecture alone,
#   so a snapshot no stand builds (sm_80, sm_90, sm_100) is checked only by the release's
#   package.sh (#758). The label is slow in every build, so `ctest -L host -LE slow` leaves it out
#   even where it would be quick: a label that depended on the snapshot would make the fast set
#   differ between builds. The snapshot's sections (#785: ggml's matrix kernel and the W4A8 tiles,
#   facts no price reads yet) are compared the same way, each under the nvcc it records: in full
#   where it is this build's, by their kernel set otherwise.
# - ninferno_kernel_facts_lookup_test: every snapshot parses and carries the loop counts (schema
#   4; sm_70 too since #762), the release engine of each lab capability is found, and every facts-priced golden board's
#   price reads facts; the sections' rows are within a kernel's bounds and count the unit #785's
#   launch laws read; no GPU.
# - ninferno_kernel_facts_live_test: on a GPU that runs this build's SASS, the running kernels'
#   attributes and the driver's occupancy equal the snapshot and the pure occupancy.
get_filename_component(ninferno_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
if(NINFERNO_SHARED_OP_TESTS)
  set(ninferno_kernel_facts_binary $<TARGET_FILE:ninferno_ops_shared>)
else()
  set(ninferno_kernel_facts_binary $<TARGET_FILE:ninferno_selector_golden_test>)
endif()
set(ninferno_kernel_facts_snapshot
  "${PROJECT_SOURCE_DIR}/src/ops/generic/data/kernel_facts/sm_${NINFERNO_BUILD_ARCH_LABEL}.txt")
# A Windows build is checked against, and updates, the snapshot it embeds (host_sources.cmake):
# data/kernel_facts/windows/sm_<arch>.txt where one exists, never the Linux build's file.
set(ninferno_kernel_facts_windows_snapshot
  "${PROJECT_SOURCE_DIR}/src/ops/generic/data/kernel_facts/windows/sm_${NINFERNO_BUILD_ARCH_LABEL}.txt")
if(WIN32 AND EXISTS "${ninferno_kernel_facts_windows_snapshot}")
  set(ninferno_kernel_facts_snapshot "${ninferno_kernel_facts_windows_snapshot}")
endif()
string(TOUPPER "${CMAKE_BUILD_TYPE}" ninferno_build_type_upper)
if(NINFERNO_WITH_NVFP4)
  set(ninferno_kernel_facts_rdc OFF)
else()
  set(ninferno_kernel_facts_rdc ON)
endif()
string(STRIP
  "${CMAKE_CUDA_FLAGS} ${CMAKE_CUDA_FLAGS_${ninferno_build_type_upper}} rdc=${ninferno_kernel_facts_rdc} lineinfo=${NINFERNO_CUDA_LINEINFO} ptx=${NINFERNO_CUDA_EMBED_PTX}"
  ninferno_kernel_facts_flags)
# The check reads ninferno-serve where it is built: the shipped binary, and on sm_120a the only
# one that holds the Gemma 4 kernels (that arch's link of the selector golden test holds none, while
# libninferno_ops.a does; #830). Its register-MMA rows are the golden test's, byte for byte.
if(TARGET ninferno-serve AND NOT NINFERNO_SHARED_OP_TESTS)
  set(ninferno_kernel_facts_check_binary $<TARGET_FILE:ninferno-serve>)
  set(ninferno_kernel_facts_check_target ninferno-serve)
else()
  set(ninferno_kernel_facts_check_binary ${ninferno_kernel_facts_binary})
  set(ninferno_kernel_facts_check_target ninferno_selector_golden_test)
endif()
add_test(NAME ninferno_kernel_facts_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/kernel_facts/kernel_facts.py check
    --binary ${ninferno_kernel_facts_check_binary} --expected ${ninferno_kernel_facts_snapshot}
    --nvcc ${CMAKE_CUDA_COMPILER_VERSION} --cuda-bin ${ninferno_cuda_bin})
ninferno_label_tests(ninferno_kernel_facts_test LABELS host slow)
set_tests_properties(ninferno_kernel_facts_test PROPERTIES SKIP_RETURN_CODE 77)
# - ninferno_causal_merge_counts_test: the natural merge's SASS, counted by the rule
#   causal_merge_shape.h states, against the constants its chunk law prices with (fixed work at
#   most kCausalMergeFixedWarpInstructions, a stage within 10 % of
#   kCausalMergeStageWarpInstructions), on the binary the kernel-facts check reads (#872).
#   Only where the binary holds every family's kernels (ninferno-serve, or the shared op
#   library): the selector golden test's link holds no merge (#830).
if(TARGET ninferno-serve OR NINFERNO_SHARED_OP_TESTS)
add_test(NAME ninferno_causal_merge_counts_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/kernel_facts/merge_counts.py check
    --binary ${ninferno_kernel_facts_check_binary} --arch ${NINFERNO_BUILD_ARCH_LABEL}
    --cuda-bin ${ninferno_cuda_bin})
ninferno_label_tests(ninferno_causal_merge_counts_test LABELS host slow)
endif()
# - ninferno_frame_reads_test: no kernel of the families that
#   src/ops/generic/data/frame_reads/families.txt names (the ring's tiles; a family is a line
#   there) reads or writes a thread's frame in its hot loop but those the list of the
#   architecture names, each with the most it may have and why (sm_<arch>.txt beside it;
#   tools/kernel_facts/frame_reads.py says what a read costs and how the loop is found). ptxas
#   keeps a value there once a thread's registers are all named, and only the loop's SASS shows
#   it: an edit of the loop, of what a lane carries or of a codec moves every kernel's
#   allocation. On the binary the kernel-facts check reads, where it holds every family's
#   kernels and a list of the architecture is kept. Under another nvcc than the list's it holds
#   each family to the mean families.txt allows any compiler, and within it skips (77), its last
#   line `FRAME READS NOT CHECKED: ...` then (tools/audit/ctest_skips.sh).
#   `ninja ninferno_frame_reads_update` rewrites the list from the binary; a new line has to be
#   given its reason by hand before the check passes.
if((TARGET ninferno-serve OR NINFERNO_SHARED_OP_TESTS) AND EXISTS
   "${PROJECT_SOURCE_DIR}/src/ops/generic/data/frame_reads/sm_${NINFERNO_BUILD_ARCH_LABEL}.txt")
add_test(NAME ninferno_frame_reads_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/kernel_facts/frame_reads.py check
    --binary ${ninferno_kernel_facts_check_binary} --arch ${NINFERNO_BUILD_ARCH_LABEL}
    --nvcc ${CMAKE_CUDA_COMPILER_VERSION} --cuda-bin ${ninferno_cuda_bin})
ninferno_label_tests(ninferno_frame_reads_test LABELS host slow)
set_tests_properties(ninferno_frame_reads_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
add_custom_target(ninferno_frame_reads_update
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/kernel_facts/frame_reads.py update
    --binary ${ninferno_kernel_facts_check_binary} --arch ${NINFERNO_BUILD_ARCH_LABEL}
    --nvcc ${CMAKE_CUDA_COMPILER_VERSION} --cuda-bin ${ninferno_cuda_bin}
  DEPENDS ${ninferno_kernel_facts_check_target}
  VERBATIM)
# `ninja ninferno_kernel_facts_update`: the snapshot of this build's architecture rewritten from
# the binary the check reads (ninferno-serve where built: every family's kernels) into the source
# tree (then regenerate the selector goldens that move with it).
add_custom_target(ninferno_kernel_facts_update
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/kernel_facts/kernel_facts.py extract
    --binary ${ninferno_kernel_facts_check_binary} --arch ${NINFERNO_BUILD_ARCH_LABEL}
    --nvcc ${CMAKE_CUDA_COMPILER_VERSION} --cuda-bin ${ninferno_cuda_bin}
    --flags "${ninferno_kernel_facts_flags}" --source-root ${PROJECT_SOURCE_DIR}
    -o ${ninferno_kernel_facts_snapshot}
  DEPENDS ${ninferno_kernel_facts_check_target}
  VERBATIM)

ninferno_add_op_test(ninferno_kernel_facts_lookup_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernel_facts.cpp"
  LIBRARIES ninferno_linear_test_support)

# The register MMA's counted terms (ops/generic/rmma_counted_terms.h, #613 PR-7a) on the
# committed snapshots: the min-term MMAs' share equals (sets x m_tiles + 1) / (sets x m_tiles)
# on every min-term kernel that does not add the sums, zero on every other; the iterations cover
# the K range; the terms on a constructed loop. No GPU.
ninferno_add_op_test(ninferno_rmma_counted_terms_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rmma_counted_terms.cpp"
  LIBRARIES ninferno_linear_test_support)

ninferno_add_op_test(ninferno_kernel_facts_live_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernel_facts_live.cpp"
  LIBRARIES ninferno_linear_test_support)
target_compile_definitions(ninferno_kernel_facts_live_test PRIVATE
  NINFERNO_NVCC_VERSION="${CMAKE_CUDA_COMPILER_VERSION}")

# The selector's named authorities (#614): the lists are well formed, on every facts board each
# answer's evidence is consistent with its kind, and known cases name the authority that answers.
ninferno_add_op_test(ninferno_route_authorities_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_authorities.cpp"
  LIBRARIES ninferno_linear_test_support)

# The route catalogue (#614): for every (family, schedule) the summation order, token invariance,
# activation class and workspace need agree, profile_admits says what they say, and every
# routes/*.json passes the filter. No GPU.
ninferno_add_op_test(ninferno_route_catalogue_test LABELS host NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_catalogue.cpp"
  LIBRARIES ninferno_linear_test_support ninferno::json)

# The generic path's dense tuner: tuned at the first eager call, within the activation class, R8
# decode bytes kept, the cache file read back, a demoted table answer timed once (#1024), nothing
# timed inside a graph capture.
ninferno_add_op_test(ninferno_dense_tune_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dense_tune.cpp"
  LIBRARIES ninferno_linear_test_support ninferno::json)

# The duel of the relative ranking's first routes (--start-timing): the captured calls recorded with
# their weights, the menu timed, the winner served, the file read back by the next start. Alone on
# the board: a duel beside other work is no duel, and the test says so.
ninferno_add_op_test(ninferno_route_duel_device_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_duel_device.cpp"
  LIBRARIES ninferno_linear_test_support)
set_tests_properties(ninferno_route_duel_device_test PROPERTIES RUN_SERIAL TRUE)

# The SwiGLU / GeGLU of a gate and an up weight of one or two formats (segmented_swiglu).
ninferno_add_op_test(ninferno_segmented_swiglu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_segmented_swiglu.cpp"
  LIBRARIES ninferno_linear_test_support)

ninferno_add_op_test(ninferno_ggml_vec_quant_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_vec_quant.cpp"
  LIBRARIES ninferno_ops ninferno_ggml_mmq ninferno_core)

# The bounded twin of ggml's 4-column vector kernel: bytes equal the plain instance's, and the launch's
# choice (twin only when it saves a round and does not spill) read from its description.
ninferno_add_op_test(ninferno_ggml_vec_twin_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_vec_twin.cpp"
  LIBRARIES ninferno_linear_test_support ninferno_ggml_mmq ninferno_core)

ninferno_add_op_test(ninferno_mmq_scatter_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mmq_scatter.cpp"
  LIBRARIES ninferno_ops)

# Side-by-side q/k/v and gate projections (segmented, joined, spread) equal the separate ones.
ninferno_add_op_test(ninferno_side_by_side_projection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_side_by_side_projection.cpp"
  LIBRARIES ninferno_linear_test_support)

# The generic path under a route pin (--prefill-route, --decode-route) on substituted boards: the
# pinned family takes every call it can compute, every other call keeps its automatic route, the
# registered shapes' hand-off gates follow, and clearing the pins restores every route.
ninferno_add_op_test(ninferno_route_pin_selector_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_pin_selector.cpp"
  LIBRARIES ninferno_linear_test_support)

# The cost model's price of every route of a route_tune sweep on a substituted board, on the host
# (#781): the prediction a cost-model change is scored with before any stand run. A maintainer's
# tool, not a test (NO_DEFAULT_TEST), with the host-only link of the golden's host twin
# (tests/cmake/DecisionTests.cmake); registered on every tree, as the twin is.
ninferno_add_test(ninferno_route_price_sweep NO_DEFAULT_TEST
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/route_price_sweep.cpp"
  LIBRARIES ninferno_ops_host)
target_sources(ninferno_route_price_sweep PRIVATE
  ${PROJECT_SOURCE_DIR}/src/core/device_class_nodevice.cpp
  ${PROJECT_SOURCE_DIR}/src/core/per_device_nodevice.cpp
  ${PROJECT_SOURCE_DIR}/src/ops/generic/generic_nodevice.cpp)
target_compile_definitions(ninferno_route_price_sweep PRIVATE NINFERNO_HOST_ONLY)
cmake_language(DEFER CALL ninferno_assert_host_only ninferno_route_price_sweep)

# The counted MMQ unit (ops/generic/mmq_unit.h, #613 PR-5) against the chain law's script: the
# committed snapshot's counts and the isa_probe facts give the seconds tools/dev/mmq_chain_law.py
# printed for the RTX 4090. No GPU.
ninferno_add_op_test(ninferno_mmq_unit_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mmq_unit.cpp"
  LIBRARIES ninferno_linear_test_support)

# The counted W4A8 K tile (ops/generic/w4a8_unit.h, #613 PR-6): the snapshot keys of every schedule
# and the law's arithmetic against the frozen figure on #978. No GPU.
ninferno_add_op_test(ninferno_w4a8_unit_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_w4a8_unit.cpp"
  LIBRARIES ninferno_linear_test_support)

ninferno_add_op_test(ninferno_linear_iq1s_half_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_iq1s_half.cu"
  LIBRARIES ninferno_ops)
