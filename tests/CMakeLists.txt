find_package(Python3 REQUIRED COMPONENTS Interpreter)

include(cmake/NInfernoTests.cmake)
# The decision core's host-only tests: the same registrations a decisions-only tree builds
# (tests/decisions/CMakeLists.txt).
include(cmake/DecisionTests.cmake)
include(cmake/CoreTests.cmake)
include(artifact/tests.cmake)
include(cmake/RuntimeTests.cmake)
include(cmake/ProductTests.cmake)
include(cmake/BenchSupportTests.cmake)
include(models/dense/tests.cmake)
include(models/gemma4/tests.cmake)
include(models/qwen3_5/tests.cmake)
include(models/speculation/tests.cmake)
include(ops/tests.cmake)
# The converter's and the oracle's tests run the ninferno-convert executable.
if(NINFERNO_BUILD_APPS)
  include(convert_native/tests.cmake)
  include(oracle/tests.cmake)
  include(cmake/AppRefusalTests.cmake)
  # ninferno-ui's update of a moved hub model against a stand-in hub and ninferno-serve: one
  # restart when idle, one revert when the new conversion does not start. No GPU.
  add_test(NAME ninferno_ui_moved_update_test
    COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/ui_moved_update_test.py
            $<TARGET_FILE:ninferno-ui> ${CMAKE_CURRENT_LIST_DIR}/convert_native)
  ninferno_label_tests(ninferno_ui_moved_update_test LABELS host)
  set_tests_properties(ninferno_ui_moved_update_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# ninferno-connect (#339): a stand-in router dialed over loopback (Upgrade, then HTTP/2 with the
# roles reversed; plain and TLS) and a stand-in engine; registration, concurrent streams, a reset
# that closes the engine's connection (also before any byte of the answer), ping timeout, GOAWAY
# with a replacement while the old session drains, a refused key, the router's certificate checked.
# No GPU.
if(TARGET ninferno_connect)
  ninferno_add_test(ninferno_connect_test LABELS host
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_connect.cpp"
    LIBRARIES ninferno_connect PkgConfig::NGHTTP2 OpenSSL::SSL OpenSSL::Crypto)
endif()

# A tune's measurement that heat slowed is taken again after a rest (core/board_heat.h): no GPU.
ninferno_add_test(ninferno_board_heat_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_board_heat.cpp")

# Speculation support (registry, corpus, fingerprints, profiles, watchdog, manifests): no GPU.
ninferno_add_test(ninferno_spec_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_spec.cpp"
  LIBRARIES ninferno_spec)

# Speculation per measured pair (spec/pairs.h) on the lab's spec-tune measurements: no GPU.
ninferno_add_test(ninferno_spec_pairs_test LABELS host NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_spec_pairs.cpp"
  LIBRARIES ninferno_spec)

# The price of a decode step from facts (spec/round_cost.h): its passes and rows on made-up prices,
# the facts as an artifact states them. No GPU.
ninferno_add_test(ninferno_spec_round_cost_test LABELS host NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_spec_round_cost.cpp"
  LIBRARIES ninferno_spec)

# The load table and the side drafts of a speculation profile (spec/pairs.h, spec/profile.h). No GPU.
ninferno_add_test(ninferno_spec_load_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_spec_load.cpp"
  LIBRARIES ninferno_spec)

# The expert offload's misses in a profile (spec/offload_price.h). No GPU.
ninferno_add_test(ninferno_spec_offload_price_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_spec_offload_price.cpp"
  LIBRARIES ninferno_spec)

# The price of a decode step against the stands (DECISIONS 193): the registry's tunes, further
# tunes and served chats (tests/fixtures/round_cost), the matrices at the route analyzer's price:
# the analyzer's library with the device seams' stubs (ninferno_decisions, which names
# ninferno_core_host in the shared test tree too: STATIC_LINK). No GPU.
ninferno_add_test(ninferno_spec_step_exam_test LABELS host NEEDS_SOURCE_DIR STATIC_LINK
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_spec_step_exam.cpp"
  LIBRARIES ninferno_spec ninferno_spec_analyzer ninferno_decisions)

# The rows a restricted draft head keeps (spec/draft_head.h) on the Qwen ranking: no GPU.
ninferno_add_test(ninferno_spec_draft_head_test LABELS host NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_spec_draft_head.cpp"
  LIBRARIES ninferno_spec)

# DSpine (spec/dspine.h): the published config's refusals and tensor contract, the arithmetic's
# invariants. No GPU.
ninferno_add_test(ninferno_spec_dspine_test LABELS host NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_spec_dspine.cpp"
  LIBRARIES ninferno_spec)

# tools/spec/registry_add.py: the "*" fallback and the load table warnings, no GPU.
add_test(NAME ninferno_registry_add_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_registry_add.py)
ninferno_label_tests(ninferno_registry_add_test LABELS host)

# tools/spec/registry_thinking.py: a record's thinking section over new texts, no GPU.
add_test(NAME ninferno_registry_thinking_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_registry_thinking.py)
ninferno_label_tests(ninferno_registry_thinking_test LABELS host)

# tools/bench/steady_rounds.py: the steps a server's answer reports, no GPU.
add_test(NAME ninferno_steady_rounds_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_steady_rounds.py)
ninferno_label_tests(ninferno_steady_rounds_test LABELS host)
# tools/bench/step_kernels.py: a decode step of an nsys capture, split by its kernels, no GPU.
add_test(NAME ninferno_step_kernels_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_step_kernels.py)
ninferno_label_tests(ninferno_step_kernels_test LABELS host)

# tools/dev/qc.sh: the dyndep early-stop pattern is a real regex.
add_test(NAME ninferno_qc_sh_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_qc_sh.py)
ninferno_label_tests(ninferno_qc_sh_test LABELS host)

# tools/kit/validate.py: the user measurement kit's rejection rules and verdicts, no GPU.
add_test(NAME ninferno_kit_validate_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_kit_validate.py)
ninferno_label_tests(ninferno_kit_validate_test LABELS host)

# tools/bench/accuracy_dial.py (#1482): its rule, corpus slice and committed baselines, no GPU.
add_test(NAME ninferno_accuracy_dial_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_accuracy_dial.py)
ninferno_label_tests(ninferno_accuracy_dial_test LABELS host)

# The accuracy dial on a real artifact (tools/bench/accuracy_dial.py, #1482): the numerics knobs'
# KLD against the exact reference and the NIAH fixtures, against tests/data/accuracy_dial_baselines.json.
# The merge gate (label accuracy, not nightly: ctest -L accuracy -LE nightly --no-tests=error, so a
# build without the test fails instead of passing empty) runs on one Ada stand
# with NINFERNO_TEST_ACCURACY_ARTIFACT (Qwen3.5-9B Q4_K_M), about 7 min on an RTX 4070 Ti; the nightly
# set takes NINFERNO_TEST_ACCURACY_NIGHTLY_ARTIFACTS (several, joined by ':'), each judged. Both skip
# (77) only when the variable is unset or no GPU answers; a named artifact that is missing or has no
# cell for this card fails.
if(TARGET ninferno-perplexity AND TARGET ninferno-serve)
  add_test(NAME ninferno_accuracy_gate_real_test
    COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/bench/accuracy_dial.py --set gate
      --bin $<TARGET_FILE_DIR:ninferno-perplexity>
      --artifact-env NINFERNO_TEST_ACCURACY_ARTIFACT
      --work ${CMAKE_CURRENT_BINARY_DIR}/accuracy_gate)
  ninferno_label_tests(ninferno_accuracy_gate_real_test LABELS real gpu accuracy slow)
  add_test(NAME ninferno_accuracy_nightly_real_test
    COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/bench/accuracy_dial.py --set nightly
      --bin $<TARGET_FILE_DIR:ninferno-perplexity>
      --artifact-env NINFERNO_TEST_ACCURACY_NIGHTLY_ARTIFACTS
      --work ${CMAKE_CURRENT_BINARY_DIR}/accuracy_nightly)
  ninferno_label_tests(ninferno_accuracy_nightly_real_test LABELS real gpu accuracy nightly slow)
  set_tests_properties(ninferno_accuracy_gate_real_test PROPERTIES
    SKIP_RETURN_CODE 77 TIMEOUT 1800 RUN_SERIAL TRUE)
  set_tests_properties(ninferno_accuracy_nightly_real_test PROPERTIES
    SKIP_RETURN_CODE 77 TIMEOUT 7200 RUN_SERIAL TRUE)
endif()

# The tokens a checkpoint holds back (suppress_tokens), set to those the model likes best, on the
# artifact NINFERNO_TEST_SUPPRESS_ARTIFACT names: none comes back, with and without drafts.
ninferno_add_test(ninferno_suppress_tokens_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_suppress_tokens_real.cpp"
  LIBRARIES ninferno_engine)
set_tests_properties(ninferno_suppress_tokens_real_test PROPERTIES SKIP_RETURN_CODE 77)
# The same conversations cold, from the card's cache, back from the host and after a preemption, on
# the artifacts NINFERNO_TEST_CACHE_PATHS_ARTIFACTS names: one answer. GPU + artifacts.
ninferno_add_test(ninferno_cache_paths_real_test LABELS real gpu slow
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cache_paths_real.cpp"
  LIBRARIES ninferno_engine)
set_tests_properties(ninferno_cache_paths_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 7200 RUN_SERIAL TRUE)

# Fast activations with every KV format, as a start pairs them: each token of the answers scored under
# exact, the worst one judged, on the artifacts NINFERNO_TEST_FAST_PAIRS_ARTIFACTS names.
ninferno_add_test(ninferno_fast_against_exact_real_test LABELS real gpu slow
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fast_against_exact_real.cpp"
  LIBRARIES ninferno_engine)
set_tests_properties(ninferno_fast_against_exact_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 7200 RUN_SERIAL TRUE)

# The validation protocol of user measurements (docs/maintainer/validation-protocol.md): the size
# cap, JSON only, known schema versions and keys, the build held to the release manifest, the
# switch-factor and KLD runs, and every file under docs/performance/user-runs/, no GPU.
add_test(NAME ninferno_kit_protocol_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_kit_protocol.py)
ninferno_label_tests(ninferno_kit_protocol_test LABELS host)

# tools/audit/fusion_sites.json against the FUSION-SITE markers in the code: a fusion site missing from
# the registry, or an entry whose site is gone, fails (#617 step A), no GPU.
add_test(NAME ninferno_fusion_sites_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_fusion_sites.py)
set_tests_properties(ninferno_fusion_sites_test PROPERTIES LABELS host)

# The fusion sites' generated manifest table is current, every registry site has a row, and
# tools/bench/site_regret.py validates the regret document against the registry (#617 step H), no GPU.
add_test(NAME ninferno_fusion_site_manifest_py_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_fusion_site_manifest.py)
set_tests_properties(ninferno_fusion_site_manifest_py_test PROPERTIES LABELS host)

# The facts-vs-driver comparison (tools/audit/facts_vs_driver.py) on canned driver output (#612
# step 2), no GPU.
add_test(NAME ninferno_facts_vs_driver_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_facts_vs_driver.py)
set_tests_properties(ninferno_facts_vs_driver_test PROPERTIES LABELS host)

# tools/bench/selection_regret.py: the offline selection regret's statuses, holdouts and exit codes
# (#301), no GPU.
add_test(NAME ninferno_selection_regret_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_selection_regret.py)
ninferno_label_tests(ninferno_selection_regret_test LABELS host)
# tools/bench/regret_collect.py: route sweeps and the production selection into its input, no GPU.
add_test(NAME ninferno_regret_collect_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_regret_collect.py)
ninferno_label_tests(ninferno_regret_collect_test LABELS host)
# tools/bench/policy_moves_predict.py (#614 F1): the A5 ratio of the route policy's moved cells.
add_test(NAME ninferno_policy_moves_predict_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_policy_moves_predict.py)
ninferno_label_tests(ninferno_policy_moves_predict_test LABELS host)

# tools/bench/mmq_width_grid.py (#524): the measurement against a fake server, the grid and A/B readers' refusals, no GPU.
add_test(NAME ninferno_mmq_width_grid_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_mmq_width_grid.py)
ninferno_label_tests(ninferno_mmq_width_grid_test LABELS host)
# tools/kernel_facts/sass_counts.py and the loop columns of kernel_facts.py (#613): the K loop
# found from a small SASS text's control flow, its counts, the snapshot round trip and the check's
# verdicts. No GPU, no CUDA toolkit.
add_test(NAME ninferno_kernel_facts_sass_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_kernel_facts_sass.py)
ninferno_label_tests(ninferno_kernel_facts_sass_test LABELS host)
# tools/kernel_facts/frame_reads.py: the families of kernels and the lists kept beside them
# (src/ops/generic/data/frame_reads) parse and say their reasons, a hot loop's iteration is found
# in a small SASS text, and the check's and the update's verdicts. No GPU, no CUDA toolkit: the
# check of a build's own kernels is ninferno_frame_reads_test (tests/ops/linear/tests.cmake).
add_test(NAME ninferno_frame_reads_tool_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_frame_reads.py)
ninferno_label_tests(ninferno_frame_reads_tool_test LABELS host)

# src/core/data/isa_facts.json and tools/bench/isa_probe/isa_probe.py (#613 PR-2): the ISA facts
# table's schema (every row Measured, every fact present and positive, card and tool named) and the
# probe output's round trip into a row. No GPU, no CUDA toolkit.
add_test(NAME ninferno_isa_facts_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_isa_facts.py)
set_tests_properties(ninferno_isa_facts_test PROPERTIES LABELS host)

# tools/bench/warp_inflight/warp_inflight.py (Refs #690, #735): the per-SM DRAM bytes-in-flight
# probe's parser and its b_w / P derivation; the probe source and the parser agree on variants,
# grid and columns, and odd, incomplete or busy runs are refused. No GPU, no CUDA toolkit.
add_test(NAME ninferno_warp_inflight_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_warp_inflight.py)
set_tests_properties(ninferno_warp_inflight_test PROPERTIES LABELS host)

# tools/bench/mmq_launch_law.py (#785): the launch law of ggml's matrix kernel from the
# microbench's JSON, a generation's row fitted on two cards with each predicted from the other, and
# a card checked against a core/generation.h row, on synthetic cards. No GPU, no CUDA toolkit.
add_test(NAME ninferno_mmq_launch_law_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_mmq_launch_law.py)
set_tests_properties(ninferno_mmq_launch_law_test PROPERTIES LABELS host)

# tools/bench/gap_map.py: measured times against the counted DRAM and tensor laws (#619), on
# synthetic inputs, no GPU.
add_test(NAME ninferno_gap_map_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_gap_map.py)
set_tests_properties(ninferno_gap_map_test PROPERTIES LABELS host)

# tools/bench/regret_bands.py: regret weighted by T band, per board, format and route family
# (#613), no GPU.
add_test(NAME ninferno_regret_bands_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_regret_bands.py)
set_tests_properties(ninferno_regret_bands_test PROPERTIES LABELS host)

# tools/bench/regret_report.py and tools/audit/regret_due.py: the regret job's report, its schema
# checker and delta, and when the job is due on which boards (#620 step 10), synthetic, no GPU.
add_test(NAME ninferno_regret_report_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_regret_report.py)
set_tests_properties(ninferno_regret_report_test PROPERTIES LABELS host)
add_test(NAME ninferno_regret_due_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_regret_due.py)
set_tests_properties(ninferno_regret_due_test PROPERTIES LABELS host)

# tools/audit/cells_due.py: which measured cells of the step exam are old, and a release's sample of
# them; no GPU.
add_test(NAME ninferno_cells_due_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_cells_due.py)
set_tests_properties(ninferno_cells_due_test PROPERTIES LABELS host)
# tools/bench/same_start.py: whether two servers of a comparison started alike, from log lines.
add_test(NAME ninferno_same_start_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_same_start.py)
set_tests_properties(ninferno_same_start_test PROPERTIES LABELS host)

# tools/bench/r8_decode_table.py and r8_sweep_summary.py: the R8 schedule bench's output as it
# prints it, the table's entries and #850's sweep verdicts, synthetic sweeps, no GPU.
add_test(NAME ninferno_r8_sweep_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_r8_sweep.py)
set_tests_properties(ninferno_r8_sweep_test PROPERTIES LABELS host)

# tools/bench/sweep_manifest.py: the route sweep archive's manifest (#613 PR-0), no GPU.
add_test(NAME ninferno_sweep_manifest_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_sweep_manifest.py)
set_tests_properties(ninferno_sweep_manifest_test PROPERTIES LABELS host)

# tools/audit/diff_lint.py: broken string literals, duplicated added blocks, removed definitions
# still called and removed includes still needed, on planted diffs (#611), no GPU.
add_test(NAME ninferno_diff_lint_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_diff_lint.py)
set_tests_properties(ninferno_diff_lint_test PROPERTIES LABELS host)

# tools/dev/kernel_code_diff.py: kernels matched across builds and compared by their code, on
# planted listings, no GPU.
add_test(NAME ninferno_kernel_code_diff_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_kernel_code_diff.py)
set_tests_properties(ninferno_kernel_code_diff_test PROPERTIES LABELS host)

# The release dispatcher's engine choice (apps/dispatch/engine_choice.h): the KV row codec keeps an
# 86 engine off an sm_89 card (#991). No GPU.
ninferno_add_test(ninferno_engine_choice_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_choice.cpp")
target_include_directories(ninferno_engine_choice_test PRIVATE "${PROJECT_SOURCE_DIR}/apps")

# tools/audit/affected_arches.py: a diff to the arches and stands to test, synthetic diffs, no GPU
# (#611).
add_test(NAME ninferno_affected_arches_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_affected_arches.py)
set_tests_properties(ninferno_affected_arches_test PROPERTIES LABELS host)

# tools/wait_sass_audit.py: which pieces of SASS wait for another CTA's word and which look once, no
# GPU and no toolkit.
add_test(NAME ninferno_wait_sass_audit_unit_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_wait_sass_audit.py)
set_tests_properties(ninferno_wait_sass_audit_unit_test PROPERTIES LABELS host)

# tools/route_table_retime.py: one route over a re-timed range, untimed table routes kept (#1073),
# no GPU.
add_test(NAME ninferno_route_table_retime_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_route_table_retime.py)
set_tests_properties(ninferno_route_table_retime_test PROPERTIES LABELS host)

# routes/*.json: evidence_us / tuned_on provenance (#634), no GPU.
add_test(NAME ninferno_route_table_evidence_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_route_table_evidence.py)
ninferno_label_tests(ninferno_route_table_evidence_test LABELS host)

# tools/bench/mmq_transfer_audit.py: same-generation MMQ transfer by workload regime (#373), no GPU.
add_test(NAME ninferno_mmq_transfer_audit_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_mmq_transfer_audit.py)
ninferno_label_tests(ninferno_mmq_transfer_audit_test LABELS host)

# tools/audit/board_literal_lint.py: no hand-written `ninferno::Board` literal or bare five-number
# board tuple outside the registry (roadmap #612 step 9), and the tree is clean. What it does not
# see is listed in the script's docstring. No GPU.
add_test(NAME ninferno_board_literal_lint_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_board_literal_lint.py)
set_tests_properties(ninferno_board_literal_lint_test PROPERTIES LABELS host)

# tools/audit/projection_policy_lint.py: every projection call in src/ hands on the activation
# precision the artifact records for its weight, or stands in the script's list with a reason. No
# GPU.
add_test(NAME ninferno_projection_policy_lint_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_projection_policy_lint.py)
set_tests_properties(ninferno_projection_policy_lint_test PROPERTIES LABELS host)

# tools/audit/golden_diff.py: the compact summary of a selector golden change (#620), no GPU.
add_test(NAME ninferno_golden_diff_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_golden_diff.py)
set_tests_properties(ninferno_golden_diff_test PROPERTIES LABELS host)

# tools/audit/golden_gate.py: the CI gate on decision-path diffs without a golden change (#620), no GPU.
add_test(NAME ninferno_golden_gate_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_golden_gate.py)
set_tests_properties(ninferno_golden_gate_test PROPERTIES LABELS host)

# Repository hygiene, no GPU: only scripts (a #! first line) may be committed executable.
add_test(NAME ninferno_file_modes_test
  COMMAND bash "${PROJECT_SOURCE_DIR}/tools/check_file_modes.sh")
ninferno_label_tests(ninferno_file_modes_test LABELS host)
set_tests_properties(ninferno_file_modes_test PROPERTIES SKIP_RETURN_CODE 77)

# Determinism, no GPU: decision code reads no clock, event timer or NVML (the monitor is
# write-only; docs/maintainer/deterministic-decisions.md, principle 3). A POSIX shell check: on
# native Windows `bash` may be WSL's, which cannot take the Windows source path, so it is
# registered only on UNIX hosts (the Linux builds run it; no CI workflow does).
if(UNIX)
  add_test(NAME ninferno_decision_inputs_test
    COMMAND bash "${PROJECT_SOURCE_DIR}/tools/audit/decision_inputs.sh")
  ninferno_label_tests(ninferno_decision_inputs_test LABELS host)
endif()

# Every test carries a label (host, gpu, real, golden, slow). Reads the build's own test list; needs
# python3, ctest and a POSIX shell, so it is registered on UNIX hosts only. It runs with a Linux
# build's ctest; no CI workflow configures a build, so CI does not run it. The build type goes
# along (a multi-config generator lists no test without ctest -C <config>).
if(UNIX)
  add_test(NAME ninferno_ctest_labels_test
    COMMAND bash "${PROJECT_SOURCE_DIR}/tools/audit/ctest_labels.sh" "${PROJECT_BINARY_DIR}" "$<CONFIG>")
  set_tests_properties(ninferno_ctest_labels_test PROPERTIES
    ENVIRONMENT "CTEST=${CMAKE_CTEST_COMMAND};PYTHON=${Python3_EXECUTABLE}")
  ninferno_label_tests(ninferno_ctest_labels_test LABELS host)
endif()

# tools/bench/route_table_prune.py: the exit tooling for measured route overrides (#614), on
# synthetic regret reports, and the tables' evidence_us check (gaps listed in
# route_evidence_gaps.json, which may only shrink), no GPU.
add_test(NAME ninferno_route_table_prune_test
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_LIST_DIR}/test_route_table_prune.py)
ninferno_label_tests(ninferno_route_table_prune_test LABELS host)

# The measured route tables answer at the exact widths through T = 64 and hold one speed band past
# it (route_table.h width_class_top: the loader reads the class at T = 128, else the band reaching
# widest into 65-128; tools/bench/route_table_classes.py).
add_test(NAME ninferno_route_table_classes_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/bench/route_table_classes.py --check)
ninferno_label_tests(ninferno_route_table_classes_test LABELS host)

# The shared test tree's link modes on the built binaries (NINFERNO_SHARED_OP_TESTS, a Linux-only
# option): every test, app and bench as the configure decided, no second copy of a member archive
# or of the CUDA runtime beside the shared library. No GPU.
if(NINFERNO_SHARED_OP_TESTS)
  add_test(NAME ninferno_link_mode_test
    COMMAND bash "${PROJECT_SOURCE_DIR}/tools/audit/link_mode.sh" "${CMAKE_BINARY_DIR}")
  set_tests_properties(ninferno_link_mode_test PROPERTIES LABELS host)
endif()
