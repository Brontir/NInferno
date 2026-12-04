ninferno_directory_warnings()
# The configuration choice (choice/choice.h): memory, speed and accuracy of every candidate
# configuration from facts, and the one rule that picks among them. Pure: a decisions-only tree
# (NINFERNO_DECISIONS_ONLY, CMakeLists.txt) builds it alone of src/product.
add_library(ninferno_product_choice STATIC
  choice/choice.cpp
  choice/choice_replay.cpp
)
ninferno_internal_includes(ninferno_product_choice)
# The selector's host objects (ninferno::ops_host, its redirect: one copy on a shared-library test):
# the counted MMQ unit the choice prices ggml's matrix kernel by, the same function as the
# selector's (ops/generic/mmq_unit.h, #613 PR-5).
target_link_libraries(ninferno_product_choice PUBLIC ninferno::core_host ninferno::json ninferno::ops_host)

if(NINFERNO_DECISIONS_ONLY)
  return()
endif()

add_library(ninferno_media_acquire STATIC
  media_acquire/acquire.cpp
)
ninferno_internal_includes(ninferno_media_acquire)
target_link_libraries(ninferno_media_acquire PRIVATE PkgConfig::LIBCURL)

add_library(ninferno_product_prompt_input STATIC
  prompt_input/prompt_input.cpp
)
ninferno_internal_includes(ninferno_product_prompt_input)
target_link_libraries(ninferno_product_prompt_input PRIVATE ninferno_media_acquire ninferno::json)

add_library(ninferno_product_logging STATIC
  logging/logging.cpp
  logging/pretty_format.cpp
  logging/startup_log.cpp
)
ninferno_internal_includes(ninferno_product_logging)
target_link_libraries(ninferno_product_logging PUBLIC spdlog::spdlog)

# Whether a newer release is out (one small manifest over https, at most daily).
add_library(ninferno_product_update STATIC
  update/update_check.cpp
)
ninferno_internal_includes(ninferno_product_update)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
target_link_libraries(ninferno_product_update PRIVATE PkgConfig::LIBCURL OpenSSL::Crypto ninferno::json)

# The speculation a Qwen artifact came with (its resolved profile), as the CLI and the server run it.
add_library(ninferno_product_speculation STATIC
  speculation/speculation.cpp
)
ninferno_internal_includes(ninferno_product_speculation)
# The route analyzer prices the joint verify's linears in the rows (product::analyzer_linear_cost,
# #1350): ninferno::ops, which holds the analyzer's host objects and the device seams they reach
# (ninferno::ops_host alone would leave those to every consumer's own stubs).
target_link_libraries(ninferno_product_speculation PUBLIC ninferno_spec
  PRIVATE ninferno::ops ninferno::core)

# The plan without the weights (runtime/engine/plan_dry_run.h) from what a model says about itself
# and what a device is, the speculation a start would serve with, and the largest quantization that
# fits: ninferno-serve --plan --no-load, the quant a hub GGUF is fetched at, ninferno-ui /api/plan.
add_library(ninferno_product_plan STATIC
  plan/plan_cached.cpp
  plan/plan_device.cpp
  plan/plan_facts.cpp
  plan/plan_speculation.cpp
  plan/plan_quants.cpp
  plan/plan_choice.cpp
)
ninferno_internal_includes(ninferno_product_plan)

target_link_libraries(ninferno_product_plan
  PUBLIC ninferno_runtime_support ninferno_product_speculation ninferno_product_choice ninferno_spec ninferno::json
  PRIVATE ninferno_convert ninferno_artifact ninferno::core ninferno::cudart)
