add_executable(ninferno-convert convert/main.cpp)
ninferno_internal_includes(ninferno-convert)
target_link_libraries(ninferno-convert PRIVATE ninferno_convert)
target_compile_definitions(ninferno-convert PRIVATE NINFERNO_VERSION_STRING="${NINFERNO_VERSION_STRING}")
if(NINFERNO_DECISIONS_ONLY)
  return() # the only app with no device code in it that such a tree builds (NINFERNO_DECISIONS_CONVERTER)
endif()

add_executable(ninferno
  cli/main.cpp
  cli/options.cpp
  cli/spec_tune.cpp)
ninferno_internal_includes(ninferno)
target_link_libraries(ninferno PRIVATE
  ninferno_engine
  ninferno_spec
  ninferno_product_logging
  ninferno_product_prompt_input
  ninferno_product_speculation
  ninferno_product_plan
  ninferno_spec_analyzer
  ninferno::cudart)

add_executable(ninferno-ui ui/main.cpp)
ninferno_internal_includes(ninferno-ui)
# The prefill's tail calls of its plans from the model's own frontend, as serve counts them (#793).
target_link_libraries(ninferno-ui PRIVATE ninferno_ui ninferno_product_update ninferno_prompt_tail
  ninferno_spec_analyzer)

# Also `ninferno-serve spec-tune` / `spec-reselect` (the CLI's own code) and `route-tune`: a
# release's measurement tools run through the dispatcher on the GPU's engine (tools/kit).
add_executable(ninferno-serve serve/main.cpp serve/replay_routes.cpp cli/spec_tune.cpp)
ninferno_internal_includes(ninferno-serve)
target_link_libraries(ninferno-serve PRIVATE ninferno_serve ninferno_spec ninferno_product_logging
  ninferno_product_prompt_input ninferno_product_plan ninferno_product_update ninferno_spec_analyzer
  ninferno::cudart)

add_executable(ninferno-gemma4 gemma4/main.cpp)
ninferno_internal_includes(ninferno-gemma4)
target_link_libraries(ninferno-gemma4 PRIVATE ninferno_gemma4 ninferno_convert)

# What the engine sees of each GPU as JSON, for tools/audit/facts_vs_driver.py (#612 step 2).
add_executable(ninferno-facts-probe facts/main.cpp)
ninferno_internal_includes(ninferno-facts-probe)
target_link_libraries(ninferno-facts-probe PRIVATE ninferno_core ninferno::json ninferno::cudart)

add_executable(ninferno-dense dense/main.cpp)
ninferno_internal_includes(ninferno-dense)
target_link_libraries(ninferno-dense PRIVATE ninferno_dense ninferno_convert)

add_executable(ninferno-inkling2 inkling2/main.cpp)
ninferno_internal_includes(ninferno-inkling2)
target_link_libraries(ninferno-inkling2 PRIVATE ninferno_inkling2)

add_executable(ninferno-gemma4-inspect gemma4/inspect.cpp)
ninferno_internal_includes(ninferno-gemma4-inspect)
target_link_libraries(ninferno-gemma4-inspect PRIVATE ninferno_gemma4)

add_executable(ninferno-perplexity
  perplexity/main.cpp
  perplexity/corpus.cpp
  perplexity/evaluation.cpp
  perplexity/kld.cpp)
ninferno_internal_includes(ninferno-perplexity)
target_link_libraries(ninferno-perplexity PRIVATE
  ninferno_engine ninferno_product_logging ninferno_product_plan ninferno::json)

# The release's entry point: installed as bin/ninferno-serve, it starts bin/ninferno-serve-sm<tag>, the
# engine built for the GPU the command runs on (dispatch/main.cpp). No CUDA code: one for every tree.
add_executable(ninferno-dispatch dispatch/main.cpp)
ninferno_internal_includes(ninferno-dispatch)
target_link_libraries(ninferno-dispatch PRIVATE ninferno::json)

# The worker's reversed connection to a router (src/connect): where its libraries were found.
if(TARGET ninferno_connect)
  add_executable(ninferno-connect connect/main.cpp)
  ninferno_internal_includes(ninferno-connect)
  target_link_libraries(ninferno-connect PRIVATE ninferno_connect)
  target_compile_definitions(ninferno-connect PRIVATE NINFERNO_VERSION_STRING="${NINFERNO_VERSION_STRING}")
endif()

# The programs a user runs answer --version with the version a release names (CMakeLists.txt);
# the family CLIs and the inspector above are maintainer tools.
foreach(program ninferno ninferno-ui ninferno-serve ninferno-perplexity ninferno-dispatch)
  target_compile_definitions(${program} PRIVATE NINFERNO_VERSION_STRING="${NINFERNO_VERSION_STRING}")
endforeach()

