ninferno_add_test(ninferno_media_decode_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_media_decode.cpp"
  LIBRARIES ninferno_media_decode PkgConfig::FFMPEG)

ninferno_add_test(ninferno_pdf_text_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_pdf_text.cpp"
  LIBRARIES ninferno_media_pdf)

ninferno_add_test(ninferno_media_acquire_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_media_acquire.cpp"
  LIBRARIES ninferno_media_acquire ninferno_serve)

ninferno_add_test(ninferno_prompt_input_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_prompt_input.cpp"
  LIBRARIES ninferno_product_prompt_input)

# The drafter an explicit --spec finds in <artifact>.speculation.json (model_drafter), and where
# load bounds move when their own graphs do not fit (snap_load_to_captured): no GPU.
ninferno_add_test(ninferno_product_speculation_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_product_speculation.cpp"
  LIBRARIES ninferno_product_speculation)

# The plan facts a GGUF header, a config.json and an artifact's text config give the plan without
# the weights (each family's layers, KV heads, recurrent state, experts, weight basis), and the
# named boards of gpu_facts.json: no GPU.
ninferno_add_test(ninferno_plan_facts_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_plan_facts.cpp"
  LIBRARIES ninferno_product_plan ninferno_convert ninferno_core)

target_include_directories(ninferno_plan_facts_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

ninferno_add_test(ninferno_pretty_logging_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_pretty_logging.cpp"
  LIBRARIES ninferno_product_logging)

ninferno_add_test(ninferno_perplexity_evaluation_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_perplexity_evaluation.cpp"
          ${PROJECT_SOURCE_DIR}/apps/perplexity/evaluation.cpp
          ${PROJECT_SOURCE_DIR}/apps/perplexity/kld.cpp
  LIBRARIES ninferno_core)

target_include_directories(ninferno_perplexity_evaluation_test PRIVATE
  ${PROJECT_SOURCE_DIR}/apps/perplexity)

ninferno_add_test(ninferno_cli_options_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_cli_options.cpp" ${PROJECT_SOURCE_DIR}/apps/cli/options.cpp
  LIBRARIES ninferno_runtime_support ninferno_product_logging)

target_include_directories(ninferno_cli_options_test PRIVATE ${PROJECT_SOURCE_DIR}/apps/cli)

ninferno_add_test(ninferno_openai_schema_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_schema.cpp"
  LIBRARIES ninferno_serve)

ninferno_add_test(ninferno_openai_responses_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_responses.cpp"
  LIBRARIES ninferno_serve)

ninferno_add_test(ninferno_openai_responses_store_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_responses_store.cpp"
  LIBRARIES ninferno_serve)

ninferno_add_test(ninferno_anthropic_schema_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_anthropic_schema.cpp"
  LIBRARIES ninferno_serve)

ninferno_add_test(ninferno_auto_pool_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_auto_pool.cpp"
  LIBRARIES ninferno_serve)

ninferno_add_test(ninferno_offload_advice_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_offload_advice.cpp"
  LIBRARIES ninferno_serve)

ninferno_add_test(ninferno_serve_options_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_serve_options.cpp"
  LIBRARIES ninferno_serve)

ninferno_add_test(ninferno_request_log_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_request_log.cpp"
  LIBRARIES ninferno_serve)

ninferno_add_test(ninferno_http_error_handler_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_error_handler.cpp"
  LIBRARIES ninferno_serve)

ninferno_add_test(ninferno_http_routes_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_routes.cpp"
  LIBRARIES ninferno_serve)

ninferno_add_test(ninferno_http_transport_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_transport.cpp"
  LIBRARIES ninferno_serve)

# Chat-template parity with transformers for every template NInferno serves (the current lineup and
# every convention of src/chat/data/conventions.json): the prompt ids ninferno-serve prepares equal
# apply_chat_template(..., tokenize=True). CPU; tokenizer files only, fetched by
# tests/chat/hf_chat_template_parity.py (NINFERNO_CHAT_TEMPLATE_PARITY_ROOT names them); skipped without.
ninferno_add_test(ninferno_chat_template_parity_test LABELS real
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../chat/test_chat_template_parity.cpp"
  LIBRARIES ninferno_serve ninferno_engine ninferno_core ninferno::json)
set_tests_properties(ninferno_chat_template_parity_test PROPERTIES SKIP_RETURN_CODE 77)

# ninferno-ui: access checks, launch commands, catalog estimates, process pool, routes. No GPU,
# no network (offline listings, NVML replaced).
ninferno_add_test(ninferno_ui_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_ui.cpp"
  LIBRARIES ninferno_ui ninferno_convert)
target_include_directories(ninferno_ui_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

# ninferno-ui's page: the plan helpers (context text, the /api/plan request, a plan row's state)
# over synthetic ninferno-dry-plan/1 documents, and the page script parses. Needs Node.js; without
# it the test is not registered.
find_program(NINFERNO_NODE node)
if(NINFERNO_NODE)
  add_test(NAME ninferno_ui_page_plan_test
    COMMAND ${NINFERNO_NODE} ${CMAKE_CURRENT_LIST_DIR}/../ui_page/test_page_plan.mjs
            ${PROJECT_SOURCE_DIR}/src/ui/page.html)
  ninferno_label_tests(ninferno_ui_page_plan_test LABELS host)
endif()

# The release check: version order, manifests, the daily cache and its switches, against a
# manifest served on loopback. No network.
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
ninferno_add_test(ninferno_update_check_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_update_check.cpp"
  LIBRARIES ninferno_product_update ninferno::httplib ninferno::json OpenSSL::Crypto Threads::Threads)
target_include_directories(ninferno_update_check_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(ninferno_update_check_test PRIVATE NINFERNO_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# How ninferno-serve ends while its check for a newer release is still at work. No network.
ninferno_add_test(ninferno_leave_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_leave.cpp"
  LIBRARIES ninferno_product_update Threads::Threads)
target_include_directories(ninferno_leave_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

# The installer and the updater act only on a release manifest the release key signed, never
# switch in a release that does not start, and order versions as update_check.cpp does.
add_test(NAME ninferno_signed_install_test
  COMMAND bash ${PROJECT_SOURCE_DIR}/tests/release/signed_install_test.sh ${PROJECT_SOURCE_DIR})
set_tests_properties(ninferno_signed_install_test PROPERTIES SKIP_RETURN_CODE 77 LABELS host)
# The release packer's checks before it builds (Volta's toolkit, glibc) and its reading of the
# live kernel check's exit (no NVIDIA driver = no GPU). Nothing is built.
add_test(NAME ninferno_package_checks_test
  COMMAND bash ${PROJECT_SOURCE_DIR}/tests/release/package_checks_test.sh ${PROJECT_SOURCE_DIR})
set_tests_properties(ninferno_package_checks_test PROPERTIES LABELS host)

# The GitHub release: only the files the signed manifest names, from a tag on origin, never over
# a release that is there (gh and git are stand-ins).
add_test(NAME ninferno_github_release_test
  COMMAND bash ${PROJECT_SOURCE_DIR}/tests/release/github_release_test.sh ${PROJECT_SOURCE_DIR})
set_tests_properties(ninferno_github_release_test PROPERTIES SKIP_RETURN_CODE 77 LABELS host)

# A conversion as an ordinary user against a model directory it cannot write (#975): it lands in
# NInferno's own cache and a second start reuses it. Needs a small dense GGUF (NINFERNO_TEST_GGUF),
# else skipped; no GPU (the start converts before it opens the device).
if(TARGET ninferno-dense)
  add_test(NAME ninferno_readonly_cache_test
    COMMAND bash ${PROJECT_SOURCE_DIR}/tests/release/readonly_cache_test.sh $<TARGET_FILE:ninferno-dense>)
  set_tests_properties(ninferno_readonly_cache_test PROPERTIES SKIP_RETURN_CODE 77 LABELS host)
endif()

ninferno_add_test(ninferno_tool_maintainer_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_tool_maintainer.cpp"
  LIBRARIES ninferno_ops ninferno_core)

# The plan without the weights: the dry run's ladder is a start's (the shared seams), total and
# monotone over synthetic models x cards x contexts x streams x codecs, the largest quantization
# that fits, the family table and ninferno-serve's options agree, the speculation follows the
# start's order. CPU, no network.
ninferno_add_test(ninferno_plan_dry_run_test LABELS host slow NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_plan_dry_run.cpp"
  LIBRARIES ninferno_product_plan ninferno_serve ninferno_engine ninferno_core ninferno::json)
target_include_directories(ninferno_plan_dry_run_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

# The choice's prefill against the generic selector's routes (#613 PR-9): the measured prefill
# points and every registry board priced with and without the registered route query; the moves
# are listed (tests/fixtures/choice/prefill_measured.json). CPU, no GPU.
ninferno_add_test(ninferno_choice_prefill_routes_test LABELS host golden NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_choice_prefill_routes.cpp"
  LIBRARIES ninferno_product_plan ninferno_engine ninferno_core ninferno::json)
target_include_directories(ninferno_choice_prefill_routes_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

# The cross-row quantization ranking is a pure function: pinned cases, and equal to the loop
# plan_quants ran inline before it was lifted out.
ninferno_add_test(ninferno_rank_rows_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_rank_rows.cpp"
  LIBRARIES ninferno_product_plan ninferno_engine ninferno_core)
target_include_directories(ninferno_rank_rows_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

# Every setup docs/performance/data/bench.jsonl measured through ninferno-serve fits the plan
# without the weights on its named board (facts: tests/fixtures/plan/bench_models.json).
ninferno_add_test(ninferno_plan_bench_fits_test LABELS host golden
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_plan_bench_fits.cpp"
  LIBRARIES ninferno_product_plan ninferno_serve ninferno_engine ninferno_core ninferno::json)
target_include_directories(ninferno_plan_bench_fits_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(ninferno_plan_bench_fits_test PRIVATE
  NINFERNO_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# Every drafter a target carries is weighed, each by its own evidence: the shipped registry's pairs
# (spec::ResolvedSpeculation::other_kinds, the drafter axis, subject_of_mode).
ninferno_add_test(ninferno_plan_drafter_kinds_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_plan_drafter_kinds.cpp"
  LIBRARIES ninferno_product_plan ninferno_spec_analyzer ninferno_ops ninferno_core ninferno::json)
target_include_directories(ninferno_plan_drafter_kinds_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(ninferno_plan_drafter_kinds_test PRIVATE
  NINFERNO_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# The plan without the weights takes a start's bytes: every family's state shape from a config.json
# or a GGUF header is the family planner's, and a dry-run rung's bytes are the start planner's
# (sequence_bytes.h) to the byte but for the estimated workspace, over concurrencies, speculation,
# codecs, contexts, chunks and cached states. CPU.
ninferno_add_test(ninferno_plan_bytes_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_plan_bytes.cpp"
  LIBRARIES ninferno_product_plan ninferno_model_runtime ninferno_engine ninferno_core ninferno::json)
target_include_directories(ninferno_plan_bytes_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

# A named board's plan reads no GPU (#615 W4): with every CUDA device hidden, under each target
# board of gpu_facts.json's substituted class, the Gemma 4 workspace query's capacity functions
# (one by one), the registered queries, the rung bytes and the dry run answer, the same in either
# board order; the known escapes (#830, the product path's missing substitute) are checked as they
# are. CPU.
ninferno_add_test(ninferno_plan_device_class_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_plan_device_class.cpp"
  LIBRARIES ninferno_product_plan ninferno_engine ninferno_ops ninferno_core ninferno::json)
target_include_directories(ninferno_plan_device_class_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
set_tests_properties(ninferno_plan_device_class_test PROPERTIES
  ENVIRONMENT CUDA_VISIBLE_DEVICES=-1)

# The one class builder for a named board (core board_class, #612 step 10): for every registry
# board, the plan's, the selector golden boards' and the price tool's class are the ones their own
# builders gave before it. CPU.
ninferno_add_test(ninferno_board_class_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_board_class.cpp"
  LIBRARIES ninferno_engine ninferno_ops ninferno_core)
target_include_directories(ninferno_board_class_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
set_tests_properties(ninferno_board_class_test PROPERTIES
  ENVIRONMENT CUDA_VISIBLE_DEVICES=-1)
