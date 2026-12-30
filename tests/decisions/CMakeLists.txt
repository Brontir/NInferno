# The tests of a decisions-only tree (NINFERNO_DECISIONS_ONLY, CMakeLists.txt): the decision core's
# host-only tests alone, the registrations every test tree includes (tests/cmake/DecisionTests.cmake).
# Added with the build tree's tests/ directory as its binary directory, so the executables and their
# working directory are where a full tree has them.
find_package(Python3 REQUIRED COMPONENTS Interpreter)

include(${PROJECT_SOURCE_DIR}/tests/cmake/NInfernoTests.cmake)
include(${PROJECT_SOURCE_DIR}/tests/cmake/DecisionTests.cmake)
if(NINFERNO_DECISIONS_CONVERTER)
  get_property(decision_tests DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  include(${PROJECT_SOURCE_DIR}/tests/convert_native/tests.cmake)
  get_property(converter_tests DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  list(REMOVE_ITEM converter_tests ${decision_tests})
  # The converter and its tests without the decision core's: `ctest -R '^ninferno_convert_'` runs them.
  add_custom_target(ninferno_converter_suite DEPENDS ninferno-convert ${converter_tests})
  cmake_language(DEFER CALL ninferno_assert_host_only ninferno-convert)
endif()
