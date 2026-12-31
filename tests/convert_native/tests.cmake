ninferno_add_test(ninferno_convert_numerics_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_numerics.cpp"
  LIBRARIES ninferno_convert)

ninferno_add_test(ninferno_convert_ggml_quants_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_quants.cpp"
  LIBRARIES ninferno_convert)
target_compile_options(ninferno_convert_ggml_quants_test PRIVATE -ffp-contract=off)

# ggml_frag_v1: the maps, row round trips, the auto rule and --relayout (in place, resumed,
# --out). With GGUF paths as arguments it also round-trips real routed-expert rows.
ninferno_add_test(ninferno_convert_ggml_frag_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_frag.cpp"
  LIBRARIES ninferno_convert)

# --relayout takes no conversion flag (it only reads and rewrites an artifact); the other argument
# refusals are in tests/cmake/AppRefusalTests.cmake.
add_test(NAME ninferno_convert_relayout_flags_test
  COMMAND $<TARGET_FILE:ninferno-convert> --relayout auto --target-artifact missing.ninferno
    --recipe dense_q8)
ninferno_label_tests(ninferno_convert_relayout_flags_test LABELS host)
set_tests_properties(ninferno_convert_relayout_flags_test PROPERTIES
  PASS_REGULAR_EXPRESSION "--relayout takes only --target-artifact, --out, --max-file-bytes and --quiet, not --recipe")

ninferno_add_test(ninferno_convert_gguf_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf.cpp"
  LIBRARIES ninferno_convert)

ninferno_add_test(ninferno_convert_gguf_headers_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf_headers.cpp"
  LIBRARIES ninferno_convert)

# The parity test runs the Python converter, which needs torch; point this at an interpreter
# that has it (e.g. -DNINFERNO_CONVERT_PYTHON=<venv>/bin/python). Without torch it is skipped.
set(NINFERNO_CONVERT_PYTHON "${Python3_EXECUTABLE}" CACHE FILEPATH
  "Python interpreter with torch for the native/Python converter parity test")
add_test(NAME ninferno_convert_python_parity_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_gemma4.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_python_parity_test LABELS host)
set_tests_properties(ninferno_convert_python_parity_test PROPERTIES SKIP_RETURN_CODE 77)

add_test(NAME ninferno_convert_qwen_parity_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_qwen3_5.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_qwen_parity_test LABELS host)
set_tests_properties(ninferno_convert_qwen_parity_test PROPERTIES SKIP_RETURN_CODE 77)

ninferno_add_test(ninferno_convert_checkpoint_index_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_checkpoint_index.cpp"
  LIBRARIES ninferno_convert)

# The content digests convert() seals into the directory (src/convert/writer.h) and the source
# identity they key (artifact/source_identity.h); the Python writer seals the same. CPU, no torch.
ninferno_add_test(ninferno_convert_content_digests_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_content_digests.cpp"
  LIBRARIES ninferno_convert)
add_test(NAME ninferno_convert_content_digests_interop_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/content_digests_interop.py"
    $<TARGET_FILE:ninferno_convert_content_digests_test>)
ninferno_label_tests(ninferno_convert_content_digests_interop_test LABELS host)

# Which Hub cache entry a conversion is (#553): content options key the kept conversion, default
# then option and option then default. CPU, no hub.
ninferno_add_test(ninferno_convert_acquire_options_key_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_acquire_options_key.cpp"
  LIBRARIES ninferno_convert)

# The writer's hidden temporaries (#552): swept when stale, kept when live, removed on SIGINT/SIGTERM.
# POSIX only (fork, kill, sigaction).
if(NOT WIN32)
  ninferno_add_test(ninferno_convert_writer_temporaries_test LABELS host
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_writer_temporaries.cpp"
    LIBRARIES ninferno_convert)
endif()

ninferno_add_test(ninferno_convert_consume_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_consume.cpp"
  LIBRARIES ninferno_convert)

# Which cached artifacts later conversion revisions convert again (convert/cache.h cache_current).
ninferno_add_test(ninferno_convert_cache_revision_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cache_revision.cpp"
  LIBRARIES ninferno_convert)

# A model converted where the token ranking is not found (DECISIONS 230): said, and mended by the
# first start that finds it. A small checkpoint in a hub cache on disk. CPU, no hub.
ninferno_add_test(ninferno_convert_lost_ranking_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lost_ranking.cpp"
  LIBRARIES ninferno_convert)

# Gemma 4 model properties (attention scale, GELU-tanh, plain-w RMSNorm, k_eq_v, KV sharing,
# the BF16 embedding normalizer, final softcap), each against transformers and the converter.
add_test(NAME ninferno_convert_gemma4_properties_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/gemma4_properties.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_gemma4_properties_test LABELS host)
set_tests_properties(ninferno_convert_gemma4_properties_test PROPERTIES SKIP_RETURN_CODE 77)

# NVFP4 scales through the converter: fused q/k/v and gate/up with differing divisors, stacked
# expert planes, per-expert activation scales and dead experts (0, 1e-23, NaN, inf scales).
add_test(NAME ninferno_convert_scales_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_scales.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_scales_test LABELS host)
set_tests_properties(ninferno_convert_scales_test PROPERTIES SKIP_RETURN_CODE 77)

# Converted NVFP4 artifacts (fused and stacked planes) uploaded into a 0xFF-poisoned arena
# must come back byte for byte, with the poison intact in the gaps (tests/artifact).
if(TARGET ninferno_artifact_materialization_test) # none where nothing loads on a device
  add_test(NAME ninferno_artifact_poisoned_upload_test
    COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${PROJECT_SOURCE_DIR}/tests/artifact/poisoned_upload.py"
      $<TARGET_FILE:ninferno-convert> $<TARGET_FILE:ninferno_artifact_materialization_test>
      "${PROJECT_SOURCE_DIR}")
  ninferno_label_tests(ninferno_artifact_poisoned_upload_test LABELS gpu)
  set_tests_properties(ninferno_artifact_poisoned_upload_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Quantized or not is decided by the tensors: recipe choice without --recipe against checkpoints
# whose quantization_config disagrees with their headers, and per-site formats in a mixed one.
add_test(NAME ninferno_convert_detection_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_detection.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_detection_test LABELS host)
set_tests_properties(ninferno_convert_detection_test PROPERTIES SKIP_RETURN_CODE 77)

add_test(NAME ninferno_convert_formats_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_formats.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_formats_test LABELS host)
set_tests_properties(ninferno_convert_formats_test PROPERTIES SKIP_RETURN_CODE 77)

# A tied output head is one copy of the embedding table (dense and Qwen3.5 adapters); a scaled
# table (Granite's embedding_multiplier) keeps a separate head.
add_test(NAME ninferno_convert_tied_head_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_tied.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_tied_head_test LABELS host)
set_tests_properties(ninferno_convert_tied_head_test PROPERTIES SKIP_RETURN_CODE 77)

# Published NVFP4 without calibrated activations (W4A16, ModelOpt MIXED MLPs) through dense_published:
# fused planes convert A16Only with the same weights as the calibrated (AllowA4) twin.
add_test(NAME ninferno_convert_w4a16_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_w4a16.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_w4a16_test LABELS host)
set_tests_properties(ninferno_convert_w4a16_test PROPERTIES SKIP_RETURN_CODE 77)

# The GGUF reader and ggml decoders against llama.cpp's gguf-py (its writer, reader and numpy
# dequantizers), bit for bit. Skipped when the interpreter lacks the gguf package.
add_executable(ninferno_gguf_dump "${CMAKE_CURRENT_LIST_DIR}/gguf_dump.cpp")
ninferno_test_includes(ninferno_gguf_dump)
target_link_libraries(ninferno_gguf_dump PRIVATE ninferno_convert)
add_test(NAME ninferno_convert_gguf_pyref_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/gguf_pyref.py"
    $<TARGET_FILE:ninferno_gguf_dump>)
ninferno_label_tests(ninferno_convert_gguf_pyref_test LABELS host)
set_tests_properties(ninferno_convert_gguf_pyref_test PROPERTIES SKIP_RETURN_CODE 77)

# GGUF checkpoints (written with gguf-py as llama.cpp's converter writes them) against their
# Hugging Face twins: the native converter's artifacts must match byte for byte.
add_test(NAME ninferno_convert_gguf_synthetic_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_gguf.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_gguf_synthetic_test LABELS host)
set_tests_properties(ninferno_convert_gguf_synthetic_test PROPERTIES SKIP_RETURN_CODE 77)

# A Hugging Face Qwen4 checkpoint (block-scaled FP8 experts, the FP8 n-gram table in shards, the
# tokenizer in tokenizer-compat/): the names, config and folded values of its artifact.
add_test(NAME ninferno_convert_qwen4_synthetic_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_qwen4.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_qwen4_synthetic_test LABELS host)
set_tests_properties(ninferno_convert_qwen4_synthetic_test PROPERTIES SKIP_RETURN_CODE 77)

# llama.cpp's dflash GGUF with DFlash2's convolutions and selector (a Qwen3.5 target's dflash2
# component) against its z-lab twin: BF16 byte for byte, Q4_0 kept as published.
add_test(NAME ninferno_convert_gguf_dflash2_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_dflash2_gguf.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_gguf_dflash2_test LABELS host)
set_tests_properties(ninferno_convert_gguf_dflash2_test PROPERTIES SKIP_RETURN_CODE 77)

# ninferno-convert --fetch against a local stand-in hub: ranges, resume, stalls, digests, auth; and
# a GGUF file's first bytes (fetch_head_probe: fetch_gguf_head).
add_executable(fetch_head_probe "${CMAKE_CURRENT_LIST_DIR}/fetch_head_probe.cpp")
ninferno_test_includes(fetch_head_probe)
target_link_libraries(fetch_head_probe PRIVATE ninferno_convert)
add_test(NAME ninferno_convert_fetch_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/fetch_test.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}" $<TARGET_FILE:fetch_head_probe>)
ninferno_label_tests(ninferno_convert_fetch_test LABELS host)

# The plan of a GGUF's header counts the weights of the file it is converted to, one small model a
# family.
if(TARGET ninferno_product_plan) # none in a build of the converter alone
  add_executable(plan_weights_probe "${CMAKE_CURRENT_LIST_DIR}/plan_weights_probe.cpp")
  ninferno_test_includes(plan_weights_probe)
  target_include_directories(plan_weights_probe PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(plan_weights_probe PRIVATE ninferno_product_plan ninferno_convert ninferno_core)
  add_test(NAME ninferno_plan_weights_test
    COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/plan_weights_test.py"
      $<TARGET_FILE:ninferno-convert> $<TARGET_FILE:plan_weights_probe>)
  ninferno_label_tests(ninferno_plan_weights_test LABELS host)
  set_tests_properties(ninferno_plan_weights_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# ninferno-convert attaching the drafters a model declares or the registry names (stand-in hub,
# synthetic Gemma-shaped checkpoints; skipped without torch).
add_test(NAME ninferno_convert_drafters_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/drafters_test.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_drafters_test LABELS host)
set_tests_properties(ninferno_convert_drafters_test PROPERTIES SKIP_RETURN_CODE 77)

# The drafter plan without a hub: GGUF drafters without num_target_layers, lineage by geometry,
# the dense engine's drafters for validated models only.
add_executable(ninferno_convert_drafter_plan_test "${CMAKE_CURRENT_LIST_DIR}/test_drafter_plan.cpp")
ninferno_test_includes(ninferno_convert_drafter_plan_test)
target_link_libraries(ninferno_convert_drafter_plan_test PRIVATE ninferno_convert)
add_test(NAME ninferno_convert_drafter_plan_test COMMAND ninferno_convert_drafter_plan_test)
ninferno_label_tests(ninferno_convert_drafter_plan_test LABELS host)

# Whether the engine runs a model, from what a repository shows before a download: each rule.
add_executable(ninferno_convert_model_support_test "${CMAKE_CURRENT_LIST_DIR}/test_model_support.cpp")
ninferno_test_includes(ninferno_convert_model_support_test)
target_link_libraries(ninferno_convert_model_support_test PRIVATE ninferno_convert)
add_test(NAME ninferno_convert_model_support_test
  COMMAND ninferno_convert_model_support_test "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_model_support_test LABELS host)

# The dense decoder adapter: rotary tables bit-exact with transformers, resolved conventions.
add_executable(ninferno_convert_dense_config_test "${CMAKE_CURRENT_LIST_DIR}/test_dense_config.cpp")
ninferno_test_includes(ninferno_convert_dense_config_test)
target_link_libraries(ninferno_convert_dense_config_test PRIVATE ninferno_convert)
add_test(NAME ninferno_convert_dense_config_test
  COMMAND ninferno_convert_dense_config_test "${CMAKE_CURRENT_LIST_DIR}/fixtures/dense_rope.json")
ninferno_label_tests(ninferno_convert_dense_config_test LABELS host)

# Gemma 4 as published (gemma4_published): NVFP4 projections and expert banks imported, the table,
# head, router and every other tensor BF16; no q8/q6 object.
add_test(NAME ninferno_convert_gemma4_published_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_gemma4_published.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_gemma4_published_test LABELS host)
set_tests_properties(ninferno_convert_gemma4_published_test PROPERTIES SKIP_RETURN_CODE 77)

# The NemotronH MTP drafter sidecar (a nemotron_h_moe GGUF that carries only the folded NextN
# block): config, bindings and formats of the drafter artifact, Q4_0 kept word for word.
add_test(NAME ninferno_convert_nemotron_mtp_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_nemotron_mtp.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_nemotron_mtp_test LABELS host)
set_tests_properties(ninferno_convert_nemotron_mtp_test PROPERTIES SKIP_RETURN_CODE 77)

# A NemotronH trunk GGUF that carries its MTP block after the trunk (unsloth's block_count 53):
# the converted target has the trunk's layers only, as the same trunk without the block.
add_test(NAME ninferno_convert_nemotron_trunk_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_nemotron_trunk.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_nemotron_trunk_test LABELS host)
set_tests_properties(ninferno_convert_nemotron_trunk_test PROPERTIES SKIP_RETURN_CODE 77)

# A Mistral 5 Nano GGUF (llama.cpp's nemochonk) against the checkpoint it is written from: names,
# row orders and gains undone, and every matrix of a mixed quantization kept in its own format.
add_test(NAME ninferno_convert_nemochonk_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_nemochonk.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_nemochonk_test LABELS host)
set_tests_properties(ninferno_convert_nemochonk_test PROPERTIES SKIP_RETURN_CODE 77)

# A published NVFP4 output head (ModelOpt's lm_head of nvidia/Muse-Glimmer-30B-NVFP4) whose rows
# end inside a 128-row scale tile: kept word for word by the dense recipes under every --vocab.
add_test(NAME ninferno_convert_nvfp4_head_test
  COMMAND ${NINFERNO_CONVERT_PYTHON} -B "${CMAKE_CURRENT_LIST_DIR}/synthetic_nvfp4_head.py"
    $<TARGET_FILE:ninferno-convert> "${PROJECT_SOURCE_DIR}")
ninferno_label_tests(ninferno_convert_nvfp4_head_test LABELS host)
set_tests_properties(ninferno_convert_nvfp4_head_test PROPERTIES SKIP_RETURN_CODE 77)
