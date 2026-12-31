ninferno_directory_warnings()
# Speculation discovery and tuning support shared by the converter and the engines: vocabulary
# fingerprints, the curated drafter registry, the built-in tuning corpus, profiles and the runtime
# acceptance watchdog. The registry and the corpus are JSON files compiled in.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/data/drafter_registry.json
  ${CMAKE_CURRENT_SOURCE_DIR}/data/spec_corpus.json)
ninferno_embed_text(${CMAKE_CURRENT_SOURCE_DIR}/data/drafter_registry.json NINFERNO_SPEC
  NINFERNO_DRAFTER_REGISTRY_JSON)
ninferno_embed_text(${CMAKE_CURRENT_SOURCE_DIR}/data/spec_corpus.json NINFERNO_SPEC NINFERNO_SPEC_CORPUS_JSON)
configure_file(embedded_data.h.in ${CMAKE_CURRENT_BINARY_DIR}/generated/spec/embedded_data.h @ONLY)

add_library(ninferno_spec STATIC
  artifact_round_facts.cpp
  chain_cuts.cpp
  config.cpp
  draft_head.cpp
  dspine.cpp
  corpus.cpp
  fingerprint.cpp
  load_tune.cpp
  manifest.cpp
  menu.cpp
  offload_price.cpp
  pairs.cpp
  profile.cpp
  round_cost.cpp
  registry.cpp
)
ninferno_internal_includes(ninferno_spec)
target_include_directories(ninferno_spec PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(ninferno_spec PUBLIC ninferno_artifact ninferno::json)

# The route analyzer's linear price for the joint verify's curve (analyzer_price.h, #1526): the
# selector's host objects beside the speculation library, apart so that ninferno_spec links none.
add_library(ninferno_spec_analyzer STATIC analyzer_price.cpp)
ninferno_internal_includes(ninferno_spec_analyzer)
target_link_libraries(ninferno_spec_analyzer PUBLIC ninferno_spec PRIVATE ninferno::ops_host ninferno::core_host)
