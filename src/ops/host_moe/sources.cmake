# The expert offload's CPU experts (host_moe.h): ggml's AVX2 dot products (third_party/ggml-cpu-dots)
# in their own C archive, built where the compiler targets x86-64 with GCC or Clang.
ninferno_target_sources(ninferno_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/host_moe.cpp")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64" AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang"
   AND NOT MSVC)
  set(_ggml_cpu "${PROJECT_SOURCE_DIR}/third_party/ggml-cpu-dots")
  add_library(ninferno_ggml_cpu STATIC "${_ggml_cpu}/src/ggml_cpu_dots.c" "${_ggml_cpu}/src/ggml_quants.c")
  target_include_directories(ninferno_ggml_cpu SYSTEM PUBLIC "${_ggml_cpu}/include")
  target_compile_options(ninferno_ggml_cpu PRIVATE -O3 -mavx2 -mfma -mf16c -w)
  set_target_properties(ninferno_ggml_cpu PROPERTIES POSITION_INDEPENDENT_CODE ON C_STANDARD 11)
  target_link_libraries(ninferno_ops PRIVATE ninferno_ggml_cpu)
  target_compile_definitions(ninferno_ops PRIVATE NINFERNO_HAVE_GGML_CPU=1)
endif()
