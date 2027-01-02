ninferno_add_test(ninferno_qwen3_5_loading_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading_real.cpp"
  LIBRARIES ninferno_model_loading)

# Also --plan's facts of the fixture's file through the registered queries (#615 W2).
ninferno_add_test(ninferno_qwen3_5_loading_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading.cpp"
  LIBRARIES ninferno_product_plan ninferno_engine ninferno_model_loading)
target_include_directories(ninferno_qwen3_5_loading_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

set_tests_properties(
  ninferno_qwen3_5_loading_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_frontend_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninferno_engine ninferno_core ninferno::json)

# The copies of a request's own context, and the listings of its prompt without their numbers.
ninferno_add_test(ninferno_qwen3_5_copy_finder_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_copy_finder.cpp"
  LIBRARIES ninferno_engine)

# Output presentation is invariant to how generated tokens are cut into rounds.
ninferno_add_test(ninferno_qwen3_5_output_slicing_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_output_slicing.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninferno_engine ninferno_core ninferno::json)

# Parity with transformers on a checkpoint's own tokenizer files (hf_tokenizer_parity.py writes
# them and the expected ids; NINFERNO_TOKENIZER_PARITY_DIR names them). Skipped without them.
ninferno_add_test(ninferno_qwen3_5_tokenizer_parity_test LABELS real
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer_parity.cpp"
  LIBRARIES ninferno_engine ninferno_core ninferno::json)

set_tests_properties(
  ninferno_qwen3_5_tokenizer_parity_test
  PROPERTIES SKIP_RETURN_CODE 77)

# Both Split regexes a Qwen3.5+ tokenizer.json declares (Qwen3.5's, and Qwen2's that transformers 5
# re-saves write) against the `tokenizers` ids of the real files, embedded by
# hf_tokenizer_split_variants.py in tokenizer_split_variants_fixture.h.
ninferno_add_test(ninferno_qwen3_5_tokenizer_split_variants_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer_split_variants.cpp"
  LIBRARIES ninferno_model_loading ninferno::json)

# normalizer null (Qwen4's tokenizer-compat/tokenizer.json) is identity, as Qwen4's reference
# tokenizer (tiktoken through tokenization_qwen4.py) encodes; ids embedded by
# ref_tokenizer_null_normalizer.py in tokenizer_null_normalizer_fixture.h.
ninferno_add_test(ninferno_qwen3_5_tokenizer_null_normalizer_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer_null_normalizer.cpp"
  LIBRARIES ninferno_model_loading ninferno::json)

# Prompts rendered through the serve request path and the Qwen frontend equal
# transformers' apply_chat_template on a checkpoint's own files (hf_chat_template_parity.py
# writes them and the reference; NINFERNO_CHAT_TEMPLATE_PARITY_DIR names them). Skipped without them.
ninferno_add_test(ninferno_qwen3_5_chat_template_parity_test LABELS real
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_chat_template_parity.cpp"
  LIBRARIES ninferno_serve ninferno_engine ninferno_core ninferno::json)

set_tests_properties(
  ninferno_qwen3_5_chat_template_parity_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_runtime_mechanisms_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_runtime_mechanisms.cpp"
  LIBRARIES ninferno_engine ninferno_core)

# What the pressure planner gives up for a request that lacks room, against the best plan there is:
# the pressure-resume scenario and random small caches, every target tried. No GPU, no files.
ninferno_add_test(ninferno_mtp_final_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_final.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
set_tests_properties(ninferno_mtp_final_test PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_pressure_plan_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_pressure_plan.cpp"
  LIBRARIES ninferno_engine ninferno_core)

# The workspace planner over a view of prepared forms (#615 W1): the start's view of its own forms
# and one built over the same forms described at other addresses size the same arenas, for the
# 9B and 35B-A3B geometries on substituted RTX 5090, 4070 Ti, 4060 Ti and 2080 Ti boards; and
# --plan's dry run over the same model as an artifact's directory sizes the start's capacity
# (#615 W2). No GPU, no files.
ninferno_add_test(ninferno_joint_inputs_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_joint_inputs.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
set_tests_properties(ninferno_joint_inputs_test PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_workspace_inputs_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_workspace_inputs.cpp"
  LIBRARIES ninferno_product_plan ninferno_engine ninferno_model_runtime ninferno_core
    ninferno::json)
target_include_directories(ninferno_qwen3_5_workspace_inputs_test PRIVATE
  ${PROJECT_SOURCE_DIR}/src)
# And on every target board of gpu_facts.json with every CUDA device hidden (#615 W4): a device
# read the substitute does not answer throws.
set_tests_properties(ninferno_qwen3_5_workspace_inputs_test PROPERTIES
  ENVIRONMENT CUDA_VISIBLE_DEVICES=-1)

# The MTP layer's packed Q/K/gate/V parent (the unregistered-split check reads the device): fused Op forms, and a BF16 MoE parent
# (nvidia / RedHatAI NVFP4 35B-A3B releases) sized for the generic linear instead of refused.
ninferno_add_test(ninferno_ple_inputs_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ple_inputs.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
set_tests_properties(ninferno_ple_inputs_test PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_mtp_projection_plan_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_projection_plan.cpp"
  LIBRARIES ninferno_engine ninferno_core ninferno::json)

# A MoE layer both paths read, by the width of the call: a prompt and the wide rounds give
# SparseMoe's bytes, the narrow rounds the generic Op's, on one set of random NVFP4 banks. GPU,
# sm_120a build (skipped elsewhere).
ninferno_add_test(ninferno_mask_configs_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mask_configs.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
set_tests_properties(ninferno_mask_configs_test PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_moe_by_width_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_by_width.cpp"
  LIBRARIES ninferno_engine ninferno_ops ninferno_core)
set_tests_properties(ninferno_qwen3_5_moe_by_width_test PROPERTIES SKIP_RETURN_CODE 77)

# Decode round pacing (host only): steps and waits on quiet, lagging and fixed hosts.
ninferno_add_test(ninferno_mtp_prompt_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_prompt.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
set_tests_properties(ninferno_mtp_prompt_test PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_round_pacing_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_round_pacing.cpp")

# Ordinary decode run-ahead through the Engine: eight steps per round emit exactly the tokens of
# one step per round (stops mid-round, stop strings across rounds, limits, two rows, sampling, a
# follow-up past the sliding window, cancellation). NINFERNO_TEST_RUN_AHEAD_ARTIFACTS names the
# artifacts; skipped without it. GPU + artifacts.
ninferno_add_test(ninferno_qwen3_5_ordinary_run_ahead_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ordinary_run_ahead_real.cpp"
  LIBRARIES ninferno_engine)

set_tests_properties(
  ninferno_qwen3_5_ordinary_run_ahead_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

# A speculative engine that blocks on every round's end emits exactly the tokens and rounds of one
# that spins (stops, limits, two rows, sampling, prefix reuse, cancellation) under
# --activations exact. NINFERNO_TEST_SPEC_WAIT_ARTIFACT names the artifact (DFlash K=3 unless
# NINFERNO_TEST_SPEC_WAIT_BACKEND / _K / _DRAFTER say otherwise); skipped without it. GPU + artifact.
ninferno_add_test(ninferno_qwen3_5_speculative_wait_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_wait_real.cpp"
  LIBRARIES ninferno_engine)

set_tests_properties(
  ninferno_qwen3_5_speculative_wait_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

# Who reads a recurrent state between two speculative rounds, whose fold the next one makes.
ninferno_add_test(ninferno_qwen3_5_left_folds_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_left_folds_real.cpp"
  LIBRARIES ninferno_engine ninferno_artifact)

set_tests_properties(
  ninferno_qwen3_5_left_folds_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_retain_prefill_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_retain_prefill.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
set_tests_properties(ninferno_retain_prefill_test PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_state_image_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state_image.cpp"
  LIBRARIES ninferno_engine ninferno_core)

set_tests_properties(
  ninferno_qwen3_5_state_image_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_sparse_bias_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_bias.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
set_tests_properties(ninferno_sparse_bias_test PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_long_penalty_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_long_penalty.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
target_include_directories(ninferno_long_penalty_test PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tests)
set_tests_properties(ninferno_long_penalty_test PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_state_image_layout_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state_image_layout.cpp"
  LIBRARIES ninferno_engine ninferno_core)

ninferno_add_test(ninferno_penalty_counts_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_penalty_counts.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
set_tests_properties(ninferno_penalty_counts_test PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_context_store_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_store.cpp"
  LIBRARIES ninferno_engine ninferno_core)

set_tests_properties(
  ninferno_qwen3_5_context_store_test
  PROPERTIES SKIP_RETURN_CODE 77)

# A prefill call that runs past the captures of a turn: what the engine does with the request before
# it takes the rest (a cancel, a declined capture, another lane at a capture, the late first token).
# The whole engine over a model that is nothing but its state; no artifact.
ninferno_add_test(ninferno_qwen3_5_engine_ahead_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_ahead.cpp"
  LIBRARIES ninferno_engine ninferno_core)

set_tests_properties(
  ninferno_qwen3_5_engine_ahead_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_prompt_columns_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_columns.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
set_tests_properties(ninferno_prompt_columns_test PROPERTIES SKIP_RETURN_CODE 77)

# Prompts of several requests read in one call: who is read with whom, the answers, and a request
# that is dropped while its result waits. The same engine, no artifact.
ninferno_add_test(ninferno_qwen3_5_engine_joint_prompts_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_joint_prompts.cpp"
  LIBRARIES ninferno_engine ninferno_core)

set_tests_properties(
  ninferno_qwen3_5_engine_joint_prompts_test
  PROPERTIES SKIP_RETURN_CODE 77)

# This test and those of the tool output and of the conversations below run alone: a round of theirs
# takes a millisecond, there are tens of thousands, and beside another process each waits for its time
# slice. Side by side they took 151 seconds on an RTX 4070 Ti, one after another 89.
# Requests dropped at any moment, right behind a capture above all, beside others that go on: who
# holds which state, the answers, and what a prompt sent again finds. No artifact.
ninferno_add_test(ninferno_qwen3_5_engine_drops_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dropped_requests.cpp"
  LIBRARIES ninferno_engine ninferno_core)

set_tests_properties(
  ninferno_qwen3_5_engine_drops_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

# Random bytes through every tool-call syntax, and a decoder that throws on them: that request ends
# with an error, those beside it do not notice. The same engine, no artifact.
ninferno_add_test(ninferno_qwen3_5_engine_tool_output_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_tool_output.cpp"
  LIBRARIES ninferno_engine ninferno_core)

set_tests_properties(
  ninferno_qwen3_5_engine_tool_output_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

ninferno_add_test(ninferno_qwen3_5_prefix_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_prefix_real.cpp"
  LIBRARIES ninferno_engine ninferno_artifact)

set_tests_properties(
  ninferno_qwen3_5_prefix_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

# What the turns of a conversation compute on a server with few states: the next turn, the same
# question again, an edited one, two people in turns, a new chat behind a long system prompt. The
# whole engine over a model that is nothing but its state; no artifact.
ninferno_add_test(ninferno_qwen3_5_engine_conversations_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_conversations.cpp"
  LIBRARIES ninferno_engine ninferno_core)

set_tests_properties(
  ninferno_qwen3_5_engine_conversations_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)

ninferno_add_test(ninferno_qwen3_5_score_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_score_real.cpp"
  LIBRARIES ninferno_engine)

set_tests_properties(
  ninferno_qwen3_5_score_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_vision_workspace_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_workspace.cpp"
  LIBRARIES ninferno_model_runtime ninferno_engine ninferno_artifact)

set_tests_properties(
  ninferno_qwen3_5_vision_workspace_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_dflash2_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash2_real.cpp"
  LIBRARIES ninferno_engine ninferno_artifact)

set_tests_properties(
  ninferno_qwen3_5_dflash2_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_dflash_prefill_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash_prefill_real.cpp"
  LIBRARIES ninferno_model_runtime ninferno_model_loading ninferno_core)

set_tests_properties(
  ninferno_qwen3_5_dflash_prefill_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_moe_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_moe_real.cpp"
  LIBRARIES ninferno_engine ninferno_artifact)

set_tests_properties(
  ninferno_qwen3_5_moe_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_dflash_real_test LABELS real gpu slow
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash_real.cpp"
  LIBRARIES ninferno_engine ninferno_artifact)

set_tests_properties(
  ninferno_qwen3_5_dflash_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen3_5_speculative_invariants_real_test LABELS real gpu slow
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_speculative_invariants_real.cpp"
  LIBRARIES ninferno_engine ninferno_artifact)

set_tests_properties(
  ninferno_qwen3_5_speculative_invariants_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

# The same cases in fast activations (the product's default): WARN-only on a width-dependent gap
# (#440).
add_test(NAME ninferno_qwen3_5_speculative_invariants_real_fast_test
  COMMAND ninferno_qwen3_5_speculative_invariants_real_test)
ninferno_label_tests(ninferno_qwen3_5_speculative_invariants_real_fast_test LABELS real gpu slow)
set_tests_properties(
  ninferno_qwen3_5_speculative_invariants_real_fast_test
  PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "NINFERNO_TEST_ACTIVATIONS=fast")

ninferno_add_test(ninferno_tool_call_parser_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../../test_tool_call_parser.cpp"
  LIBRARIES ninferno_engine ninferno_structured ninferno::json)

ninferno_add_test(ninferno_qwen3_5_visual_scatter_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_visual_scatter.cpp"
  LIBRARIES ninferno_engine ninferno_core)

set_tests_properties(
  ninferno_qwen3_5_visual_scatter_test
  PROPERTIES SKIP_RETURN_CODE 77)

# Measurement tool for prefill chunk invariance (not registered as a test).
add_executable(ninferno_qwen3_5_chunk_probe "${CMAKE_CURRENT_LIST_DIR}/chunk_probe.cpp")
ninferno_test_includes(ninferno_qwen3_5_chunk_probe)
target_link_libraries(ninferno_qwen3_5_chunk_probe PRIVATE ninferno_engine)

# Measurement tool for batched speculative verify A/B (not registered as a test).
add_executable(ninferno_qwen3_5_spec_probe "${CMAKE_CURRENT_LIST_DIR}/spec_probe.cpp")
ninferno_test_includes(ninferno_qwen3_5_spec_probe)
target_link_libraries(ninferno_qwen3_5_spec_probe PRIVATE ninferno_engine)

# Measurement tool for prefix-reuse identity (not registered as a test).
add_executable(ninferno_qwen3_5_prefix_probe "${CMAKE_CURRENT_LIST_DIR}/prefix_probe.cpp")
ninferno_test_includes(ninferno_qwen3_5_prefix_probe)
target_link_libraries(ninferno_qwen3_5_prefix_probe PRIVATE ninferno_engine ninferno::json)

# Two Engines (two Programs) of NINFERNO_TEST_ARTIFACT in one process, interleaved: each one's
# greedy output is its own (Programs share no state); skipped without the artifact or room for two.
ninferno_add_test(ninferno_qwen3_5_two_programs_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_two_programs_real.cpp"
  LIBRARIES ninferno_engine)

set_tests_properties(
  ninferno_qwen3_5_two_programs_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

# The kernel warm-up on NINFERNO_TEST_ARTIFACT, of any family: the prompts of a started Engine load
# no kernel it missed.
ninferno_add_test(ninferno_engine_warm_up_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_warm_up_real.cpp"
  LIBRARIES ninferno_engine ninferno_core ninferno::cudart)

set_tests_properties(
  ninferno_engine_warm_up_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

# A long prompt in the memory of the experts' cache, on NINFERNO_TEST_ARTIFACT of any family with
# routed experts.
ninferno_add_test(ninferno_lent_prompt_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lent_prompt_real.cpp"
  LIBRARIES ninferno_engine)

set_tests_properties(
  ninferno_lent_prompt_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

# EngineOptions::plan_gate on NINFERNO_TEST_ARTIFACT (#1480): the gate sees the dry run's plan before
# the warm-up, a declined plan leaves nothing behind, the built memory reads as the plan.
ninferno_add_test(ninferno_qwen3_5_plan_gate_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_plan_gate_real.cpp"
  LIBRARIES ninferno_engine)

set_tests_properties(
  ninferno_qwen3_5_plan_gate_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen4_state_sync_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_state_sync.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
target_include_directories(ninferno_qwen4_state_sync_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

# Determinism contracts (solo, sampling parameters, batch composition, A->B->A with the prefix
# cache, process restarts) on NINFERNO_TEST_ARTIFACT; skipped without it.
ninferno_add_test(ninferno_qwen3_5_determinism_real_test LABELS real gpu slow
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_determinism_real.cpp"
  LIBRARIES ninferno_engine ninferno_artifact ninferno::json ninferno::cudart)

set_tests_properties(
  ninferno_qwen3_5_determinism_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_long_bias_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_long_bias.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
target_include_directories(ninferno_long_bias_test PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tests)
set_tests_properties(ninferno_long_bias_test PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_qwen4_gdn_gating_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_gdn_gating.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
target_include_directories(ninferno_qwen4_gdn_gating_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

ninferno_add_test(ninferno_qwen4_mtp_pack_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_mtp_pack.cpp"
  LIBRARIES ninferno_model_runtime ninferno_core)
target_include_directories(ninferno_qwen4_mtp_pack_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

# The exact mode on a small Qwen4 of random weights made and converted here (#1652): a token's
# log-probabilities are the same bits at every width of its call and beside any other conversation.
ninferno_add_test(ninferno_qwen4_exact_calls_test LABELS gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_exact_calls.cpp"
  LIBRARIES ninferno_engine ninferno_convert)
target_include_directories(ninferno_qwen4_exact_calls_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
