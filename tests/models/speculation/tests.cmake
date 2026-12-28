# The speculation rounds shared by every target (models/speculation): host-side pieces.
ninferno_add_test(ninferno_speculation_ngram_lookup_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_lookup.cpp"
  LIBRARIES ninferno_speculation)

# The DFlash feature projection split by tap (split_projection_columns) for BF16, Q4_K, Q6_K and
# Q5_0: each slice's projection against the whole matrix's, and the running sum the dense Program
# keeps against the whole projection. GPU.
ninferno_add_op_test(ninferno_speculation_dflash_split_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash_split.cpp"
  LIBRARIES ninferno_speculation)

# Side drafts through the Engine on a real Gemma 4 with its MTP assistant and a real Qwen 3.5 with its
# MTP layer: greedy texts of chains alone, up to near-ties. GPU + artifacts.
ninferno_add_test(ninferno_speculation_side_drafts_real_test LABELS real gpu
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_side_drafts_real.cpp"
  LIBRARIES ninferno_engine)
set_tests_properties(ninferno_speculation_side_drafts_real_test PROPERTIES SKIP_RETURN_CODE 77)

# The rows a DFlash drafter without a sliding layer reads: recorded, derived from YaRN's attention
# factor, or none; a window a ring holds makes every layer slide over it (#564).
ninferno_add_test(ninferno_speculation_dflash_config_test LABELS host
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash_config.cpp"
  LIBRARIES ninferno_speculation)

# Exact greedy acceptance, carried state and counters across graph replays.
ninferno_add_op_test(ninferno_speculation_accept_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_accept.cpp"
  LIBRARIES ninferno_speculation)

ninferno_add_op_test(ninferno_speculation_ngram_stage_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_stage.cpp"
  LIBRARIES ninferno_speculation)
