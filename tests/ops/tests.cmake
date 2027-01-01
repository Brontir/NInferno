set(ninferno_op_tests
  add_bias
  gelu
  logit_softcap
  suppress_tokens
  pruned_head
  dense_fused
  moe_projected
  gemma4_fused
  inkling2
  qwen4_hc
  qwen4_ple
  gemma4_vision
  silu_mul
  residual_add
  sigmoid_mul
  rmsnorm
  rmsnorm_fused
  rmsnorm_pack_tail
  gated_rmsnorm
  l2norm
  gated_delta_net
  causal_conv1d_silu
  layer_norm
  embedding
  generic_embedding
  argmax
  logits_top16
  draft_choices
  finite_check
  gdn_gating
  gdn_gating_proj
  rope
  gemma4_attention
  gemma4_kv_bindings
  captured_launches
  vision_pos_embed
  sampling
  scalar
  prepare_ragged_prefix
  scatter
  scatter_bf16_batch
  target_logprobs
  token_distribution
  position
  qwen4_qsa
  dsa)
foreach(op IN LISTS ninferno_op_tests)
  ninferno_add_op_test(ninferno_${op}_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_${op}.cpp"
    LIBRARIES ninferno_ops)
endforeach()
# The GDN control split in K ends while other kernels hold every SM but one.
target_sources(ninferno_gdn_gating_proj_test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/linear/sm_hold.cu")

# --host-table disk: the engram rows staged from the table's file equal the fused embed over the
# whole table (models/qwen3_5/execution/qwen4_engram.h).
ninferno_add_op_test(ninferno_qwen4_engram_stage_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_engram_stage.cpp"
  LIBRARIES ninferno_model_runtime ninferno_ops)
target_include_directories(ninferno_qwen4_engram_stage_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

# The expert offload's file readers (#1574): a call's experts in its bounce slots at the layer's
# own stride.
ninferno_add_op_test(ninferno_expert_fetch_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_fetch.cpp"
  LIBRARIES ninferno_model_common ninferno_ops)
target_include_directories(ninferno_expert_fetch_test PRIVATE ${PROJECT_SOURCE_DIR}/src)

ninferno_add_op_test(ninferno_moe_route_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_route.cpp"
  LIBRARIES ninferno_ops)

# Four runs of one executable (test_moe.cpp --part): the random formats in three shares and the
# shipped layers, plans and refusals took 125 s in one process on the RTX 5090; the runs are
# independent, so ctest -j spreads them. ninferno_moe_test keeps its name for the layers.
ninferno_add_op_test(ninferno_moe_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe.cpp"
  LIBRARIES ninferno_ops ninferno_model_common ninferno::json
  NO_DEFAULT_TEST)
add_test(NAME ninferno_moe_test COMMAND ninferno_moe_test --part layers)
ninferno_label_tests(ninferno_moe_test LABELS gpu slow)
set(ninferno_moe_runs ninferno_moe_test)
foreach(share 0 1 2)
  add_test(NAME ninferno_moe_random${share}_test COMMAND ninferno_moe_test --part random${share})
  ninferno_label_tests(ninferno_moe_random${share}_test LABELS gpu)
  list(APPEND ninferno_moe_runs ninferno_moe_random${share}_test)
endforeach()
# MXFP4 banks on the block-scaled MMA with MXFP8 activations (sm_120a default; skips elsewhere).
add_test(NAME ninferno_moe_mx8_test COMMAND ninferno_moe_test --part mx8)
ninferno_label_tests(ninferno_moe_mx8_test LABELS gpu)
# NVFP4 banks on the FP4 MMA, the activation in two NVFP4 rows (sm_120a; skips elsewhere).
add_test(NAME ninferno_moe_fp4_test COMMAND ninferno_moe_test --part fp4)
ninferno_label_tests(ninferno_moe_fp4_test LABELS gpu)
# A prompt's experts on the FP16 tile (RTX 30 and 40; elsewhere the same layers on what runs there).
add_test(NAME ninferno_moe_fp16_test COMMAND ninferno_moe_test --part fp16)
ninferno_label_tests(ninferno_moe_fp16_test LABELS gpu)
# The int8 W4A8 of MXFP4 banks, which sm_120a builds otherwise leave for the block-scaled MMA.
add_test(NAME ninferno_moe_int8_test COMMAND ninferno_moe_test --part int8)
ninferno_label_tests(ninferno_moe_int8_test LABELS gpu)
# Two layers' calls in flight on two streams, eager and from graphs: each call's own last-block
# tickets (#882).
add_test(NAME ninferno_moe_streams_test COMMAND ninferno_moe_test --part streams)
ninferno_label_tests(ninferno_moe_streams_test LABELS gpu)
# Experts whose gates and ups are two banks of two formats (MoeWeights::up).
add_test(NAME ninferno_moe_halves_test COMMAND ninferno_moe_test --part halves)
ninferno_label_tests(ninferno_moe_halves_test LABELS gpu)
# The copies a prompt's call starts for the next layer, in the experts' cache (#2359).
add_test(NAME ninferno_moe_cache_test COMMAND ninferno_moe_test --part cache)
ninferno_label_tests(ninferno_moe_cache_test LABELS gpu)
list(APPEND ninferno_moe_runs ninferno_moe_mx8_test ninferno_moe_fp4_test ninferno_moe_fp16_test
  ninferno_moe_int8_test ninferno_moe_streams_test
  ninferno_moe_halves_test ninferno_moe_cache_test)
set_tests_properties(${ninferno_moe_runs} PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_op_test(ninferno_linear_topk_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_topk.cu"
  LIBRARIES ninferno_ops)

# gemma4_attention / gemma4_kv_append over FP8 planes with row scales: the codec against the BF16
# rows and the attention against the FP64 formula over the represented values.
ninferno_add_op_test(ninferno_gemma4_attention_fp8_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_attention_fp8.cu"
  LIBRARIES ninferno_ops)

# ggml's 32-value blocks and i-quants on the device (decode_element and the register-MMA
# decoders) bit for bit against the converter's ggml dequantization.
ninferno_add_op_test(ninferno_ggml_decode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_decode.cu"
  LIBRARIES ninferno_ops ninferno_convert)

# E2M1 pair decoding (hardware conversion and the bit form) for all 256 bytes.
ninferno_add_op_test(ninferno_e2m1_decode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_e2m1_decode.cu"
  LIBRARIES ninferno_ops)

# The natural merges' staged split loop and narrowed column chunk against the per-thread loop they
# replaced, bit for bit, at split counts 1-256 (#865).
ninferno_add_op_test(ninferno_causal_merge_order_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_causal_merge_order.cu"
  LIBRARIES ninferno_ops)

# The forms of Gemma 4's decode combine against the kernel they replaced, bit for bit.
ninferno_add_op_test(ninferno_gemma4_combine_forms_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_combine_forms.cu"
  LIBRARIES ninferno_ops)

# E4M3 pair widening (the bit form below sm_89, the hardware's from it) for every finite pair.
ninferno_add_op_test(ninferno_fp8_e4m3_widen_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_e4m3.cu"
  LIBRARIES ninferno_ops)

# The NVFP4 KV slab kernel's register decoders (#849): every code byte times every legal scale
# against the cache codec, folded MMA sums, the movmatrix transpose; and its instances' resources
# on the running GPU (no local memory, the CTAs per SM the plan assumes).
ninferno_add_op_test(ninferno_nvfp4_kv_slab_decode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_kv_slab_decode.cu"
  LIBRARIES ninferno_ops)
ninferno_add_op_test(ninferno_nvfp4_kv_slab_resources_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_kv_slab_resources.cpp"
  LIBRARIES ninferno_ops)

# The register-fragment MMAs and ldmatrix forms (ops/common/mma.cuh) against a host product, bit for
# bit: sm_80 instructions, Turing's composed k8 shapes or the sm_70 FMA / dp4a forms.
ninferno_add_op_test(ninferno_mma_fragments_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mma_fragments.cu"
  LIBRARIES ninferno_ops)

# The weights the op tests multiply by have no period (quantized_weight.h, direct_bf16_weight.h).
# CPU.
ninferno_add_test(ninferno_patterned_weights_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_patterned_weights.cpp"
  LIBRARIES ninferno_ops)

# The SM-count launch rules (ops/common/sm_wave_rules.h): the RTX 5090's decisions unchanged at
# 170 SMs, the other boards' answers printed and pinned. No GPU.
ninferno_add_test(ninferno_sm_wave_rules_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sm_wave_rules.cpp"
  LIBRARIES ninferno_core)

# The fusion sites' manifest lines: a line for every registry site, the evaluated sites' branches
# (#617 step H). No GPU.
ninferno_add_op_test(ninferno_fusion_site_manifest_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fusion_site_manifest.cpp"
  LIBRARIES ninferno_ops)

# Whole-chain pricing and selection of a projection chain's fusion alternatives (#310,
# ops/common/projection_chain.h): lowest seconds, then fewer launches, then canonical order. No GPU.
ninferno_add_test(ninferno_projection_chain_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_projection_chain.cpp"
  LIBRARIES ninferno_core)

# Per-GPU-class route_as overrides of the shape-owned Linear tables: loader and lookup.
ninferno_add_op_test(ninferno_shape_routes_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_shape_routes.cpp"
  LIBRARIES ninferno_ops)

# Fused NVFP4 plans (attention/GDN input, GDN conv, LinearAdd, SwiGLU): A16 at every width under
# the A16Only policy (ActivationMode::Exact), and the route probe's forced routes. A build without
# the NVFP4 family (sm_89, sm_86) has none of these plans.
if(NINFERNO_WITH_NVFP4)
  ninferno_add_op_test(ninferno_nvfp4_fused_activation_routes_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_fused_activation_routes.cpp"
    LIBRARIES ninferno_ops)
endif()

ninferno_add_op_test(ninferno_candidate_selector_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_candidate_selector.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_softmax_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/causal_cache.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/plain_and_packed.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/context.cpp"
  LIBRARIES ninferno_ops
  NO_DEFAULT_TEST)

# One run per causal KV dtype: four geometries of CPU oracles take over 20 minutes in one
# process on the RTX 5090 host, past the timeout, and the runs are independent.
add_test(NAME ninferno_softmax_attention_test
  COMMAND ninferno_softmax_attention_test --other-only)
ninferno_label_tests(ninferno_softmax_attention_test LABELS gpu slow)
set(ninferno_softmax_attention_runs ninferno_softmax_attention_test)
foreach(kv bf16 int8 fp8 nvfp4 k8v4)
  add_test(NAME ninferno_softmax_attention_${kv}_test
    COMMAND ninferno_softmax_attention_test --kv-dtype ${kv})
  ninferno_label_tests(ninferno_softmax_attention_${kv}_test LABELS gpu slow)
  list(APPEND ninferno_softmax_attention_runs ninferno_softmax_attention_${kv}_test)
endforeach()
add_test(NAME ninferno_softmax_attention_unwritten_test
  COMMAND ninferno_softmax_attention_test --unwritten-only)
ninferno_label_tests(ninferno_softmax_attention_unwritten_test LABELS gpu slow)
list(APPEND ninferno_softmax_attention_runs ninferno_softmax_attention_unwritten_test)
set_tests_properties(${ninferno_softmax_attention_runs} PROPERTIES SKIP_RETURN_CODE 77)

# The BF16 KV width-1 decode (GroupedDecode, #856) bit for bit against the instance it replaced,
# both compiled here: output, split partials and the appended cache, every listed geometry.
ninferno_add_op_test(ninferno_bf16_decode_identity_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/test_bf16_decode_identity.cu"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_sliding_window_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sliding_window_attention.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_kv_cache_append_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_cache_append.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_rmsnorm_rope_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rmsnorm_rope.cpp"
  LIBRARIES ninferno_ops)

# The fused text qk-norm + RoPE's width bound on substituted boards (#617 G). No GPU.
ninferno_add_op_test(ninferno_rmsnorm_rope_bound_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rmsnorm_rope_bound.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_context_kv_materialize_test LABELS gpu slow
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_kv_materialize.cpp"
  LIBRARIES ninferno_ops)

add_test(NAME ninferno_kv_cache_append_nvfp4_test
  COMMAND ninferno_kv_cache_append_test --nvfp4-only)
ninferno_label_tests(ninferno_kv_cache_append_nvfp4_test LABELS gpu)

add_test(NAME ninferno_kv_cache_append_k8v4_test
  COMMAND ninferno_kv_cache_append_test --k8v4-only)
ninferno_label_tests(ninferno_kv_cache_append_k8v4_test LABELS gpu)

set_tests_properties(
  ninferno_kv_cache_append_nvfp4_test
  ninferno_kv_cache_append_k8v4_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_op_test(ninferno_prepare_masked_block_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prepare_masked_block.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_moe_staging_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_staging.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_gemma4_moe_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_moe.cpp"
  LIBRARIES ninferno_ops)

# ggml_frag_v1 routed-expert banks in the grouped MoE kernel: byte-identical to the published
# banks at T = 1..64, under both route profiles and on every compiled schedule pair.
ninferno_add_op_test(ninferno_moe_frag_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_frag.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_sparse_prefill_select_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_prefill_select.cu"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_sparse_moe_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_moe.cpp"
  LIBRARIES ninferno_ops)

# SASS audit of programmatic dependent launch: no global load before griddepcontrol.wait
# in the ops library except the (kernel, parameter) pairs tools/pdl_prewait_loads.txt reviews.
# No GPU. The sabotage fixture carries a producer read hoisted above the wait that the audit must
# flag, and a correct twin it must pass.
get_filename_component(NINFERNO_CUDA_BIN "${CMAKE_CUDA_COMPILER}" DIRECTORY)
add_test(NAME ninferno_pdl_sass_audit_test
  COMMAND ${Python3_EXECUTABLE} -B "${PROJECT_SOURCE_DIR}/tools/pdl_sass_audit.py"
    --build "${PROJECT_BINARY_DIR}" --source "${PROJECT_SOURCE_DIR}"
    --allow "${PROJECT_SOURCE_DIR}/tools/pdl_prewait_loads.txt"
    --cuobjdump "${NINFERNO_CUDA_BIN}/cuobjdump")
ninferno_label_tests(ninferno_pdl_sass_audit_test LABELS host slow)
set_tests_properties(ninferno_pdl_sass_audit_test PROPERTIES SKIP_RETURN_CODE 77)
add_library(ninferno_pdl_audit_sabotage OBJECT "${CMAKE_CURRENT_LIST_DIR}/pdl_audit_sabotage.cu")
ninferno_test_includes(ninferno_pdl_audit_sabotage)
add_test(NAME ninferno_pdl_sass_audit_sabotage_test
  COMMAND ${Python3_EXECUTABLE} -B "${PROJECT_SOURCE_DIR}/tools/pdl_sass_audit.py"
    --objects $<TARGET_OBJECTS:ninferno_pdl_audit_sabotage>
    --allow "${CMAKE_CURRENT_LIST_DIR}/pdl_audit_sabotage_allow.txt"
    --expect "pdl_audit_hoisted_consumer:0" --cuobjdump "${NINFERNO_CUDA_BIN}/cuobjdump")
ninferno_label_tests(ninferno_pdl_sass_audit_sabotage_test LABELS host)
set_tests_properties(ninferno_pdl_sass_audit_sabotage_test PROPERTIES SKIP_RETURN_CODE 77)

# The kernels that wait inside for a word another CTA or the host writes (tools/cta_waits.txt) still
# loop over the load in the built SASS: ptxas drops the loop around a weak load, and outputs do not
# show it while the word comes first. No GPU. The sabotage fixture carries a kernel that looks once,
# which the audit must flag, and a twin that waits.
add_test(NAME ninferno_wait_sass_audit_test
  COMMAND ${Python3_EXECUTABLE} -B "${PROJECT_SOURCE_DIR}/tools/wait_sass_audit.py"
    --build "${PROJECT_BINARY_DIR}" --source "${PROJECT_SOURCE_DIR}"
    --cuobjdump "${NINFERNO_CUDA_BIN}/cuobjdump")
ninferno_label_tests(ninferno_wait_sass_audit_test LABELS host slow)
set_tests_properties(ninferno_wait_sass_audit_test PROPERTIES SKIP_RETURN_CODE 77)
add_library(ninferno_wait_audit_sabotage OBJECT "${CMAKE_CURRENT_LIST_DIR}/wait_audit_sabotage.cu")
ninferno_test_includes(ninferno_wait_audit_sabotage)
add_test(NAME ninferno_wait_sass_audit_sabotage_test
  COMMAND ${Python3_EXECUTABLE} -B "${PROJECT_SOURCE_DIR}/tools/wait_sass_audit.py"
    --objects $<TARGET_OBJECTS:ninferno_wait_audit_sabotage>
    --waits "${CMAKE_CURRENT_LIST_DIR}/wait_audit_sabotage_waits.txt"
    --expect wait_audit_one_look --cuobjdump "${NINFERNO_CUDA_BIN}/cuobjdump")
ninferno_label_tests(ninferno_wait_sass_audit_sabotage_test LABELS host)
set_tests_properties(ninferno_wait_sass_audit_sabotage_test PROPERTIES SKIP_RETURN_CODE 77)

# The generic MoE op's plans on the substituted boards of the selector goldens (#616): host only,
# against moe_plan_golden/<build set>/<board>.txt; --update rewrites them.
ninferno_add_op_test(ninferno_moe_plan_golden_test LABELS host golden
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_plan_golden.cpp"
  LIBRARIES ninferno_ops)
target_compile_definitions(ninferno_moe_plan_golden_test PRIVATE
  NINFERNO_MOE_PLAN_GOLDEN_DIR="${CMAKE_CURRENT_LIST_DIR}/moe_plan_golden")

# The MoE stage price (ops/moe/moe_cost.h, #616 step 4): the bytes law and roofline on small cases,
# the candidates of a layer, and the replica against the measured calls of routes/*.json (prefill)
# and moe_decode_times.json (predicted against measured per board). Host only; changes no route.
ninferno_add_op_test(ninferno_moe_cost_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_cost.cpp"
  LIBRARIES ninferno_ops ninferno::json)
target_compile_definitions(ninferno_moe_cost_test PRIVATE
  NINFERNO_ROUTES_DIR="${PROJECT_SOURCE_DIR}/routes"
  NINFERNO_MOE_DECODE_TIMES="${CMAKE_CURRENT_LIST_DIR}/moe_decode_times.json")

# The Qwen3.5 and Gemma 4 warp top-8 selections against FP64: negative logits, exact ties at
# rank 8, equal logits, tiny weights, renormalisation.
ninferno_add_op_test(ninferno_moe_routing_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_routing.cu"
  LIBRARIES ninferno_ops)

# The Mamba2 selective state scan against FP64: NemotronH's mixer and small geometries, slot pools,
# single-token calls against multi-token calls.
ninferno_add_op_test(ninferno_mamba2_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mamba2.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_mtp_pack_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_pack.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_mtp_round_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_round.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_speculative_round_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_round.cpp"
  LIBRARIES ninferno_ops)

# Rows that go on from a side draft (SpeculativeSideDrafts) against an FP64 oracle of the rule.
ninferno_add_op_test(ninferno_speculative_side_drafts_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_side_drafts.cpp"
  LIBRARIES ninferno_ops)

# A round's sampled tokens: plain decoding's, and their frequencies the exact probabilities.
ninferno_add_op_test(ninferno_speculative_draws_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_draws.cpp"
  LIBRARIES ninferno_ops)

# Which places of a row's draft tree its columns hold, against an FP64 oracle and the host's choice.
ninferno_add_op_test(ninferno_speculative_draft_columns_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_draft_columns.cpp"
  LIBRARIES ninferno_ops)

# An accepted side draft's keys and values to its place, against a host copy of the pools.
ninferno_add_op_test(ninferno_causal_kv_move_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_causal_kv_move.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_attn_input_proj_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attn_input_proj.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_gdn_input_proj_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_dynamic_grouped_conv_prepare_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dynamic_grouped_conv_prepare.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_linear_dynamic_grouped_conv_add_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_dynamic_grouped_conv_add.cpp"
  LIBRARIES ninferno_ops)

# DFlash2 outside the fused Q8/BF16 profile (the dflash GGUF's Q4_0, a K-quant or NVFP4 head):
# linear_topk over Linear's logits and the decomposed dynamic grouped convolutions.
ninferno_add_op_test(ninferno_dflash2_generic_routes_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_generic_routes.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_gdn_input_proj_conv_snapshot_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj_conv_snapshot.cpp"
  LIBRARIES ninferno_ops)

# A verify's GDN layer past its projection and the fold of its records: a column's bytes are its
# text's in a prefill.
ninferno_add_op_test(ninferno_gated_delta_net_mix_record_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gated_delta_net_mix_record.cpp"
  LIBRARIES ninferno_ops)

ninferno_add_op_test(ninferno_gdn_replay_fold_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_replay_fold.cpp"
  LIBRARIES ninferno_ops)

include("${CMAKE_CURRENT_LIST_DIR}/linear/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_add/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_pair/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/tests.cmake")

# The causal cache attention's one admitted domain (#312): each refusal named with its kind, the
# plans and the workspace query agreeing at the boundaries for every KV storage. No GPU.
ninferno_add_op_test(ninferno_causal_admission_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/test_causal_admission.cpp"
  LIBRARIES ninferno_ops)

# The position-aligned KV splits of the invariant route profile (CausalKvPartition): a host replica
# of the aligned grouped kernel's split walk gives every token its decode's partials under any
# prompt chunking; prints the split plan per SM count. No GPU.
ninferno_add_test(ninferno_causal_position_partition_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/test_causal_position_partition.cpp"
  LIBRARIES ninferno::cudart)

# What the measured value tables' answers rest on (#616 step 3): the MoE class A8 route and the
# sparse MoE Q4 groupwise frontier per SKU of the reference table, as Measured, Carried, Incomplete
# or None (host only), against table_dispositions/dispositions.txt; --update rewrites it.
ninferno_add_op_test(ninferno_table_dispositions_test LABELS host golden
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_table_dispositions.cpp"
  LIBRARIES ninferno_ops)
target_compile_definitions(ninferno_table_dispositions_test PRIVATE
  NINFERNO_TABLE_DISPOSITIONS_DIR="${CMAKE_CURRENT_LIST_DIR}/table_dispositions")
