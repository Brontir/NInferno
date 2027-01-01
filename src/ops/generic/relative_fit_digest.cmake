# Keep the manifest serialization in sync with tools/bench/relative_fit_digest.py.
function(ninferno_source_digest repository paths result)
  list(REMOVE_DUPLICATES paths)
  list(SORT paths)
  set(manifest "")
  foreach(path IN LISTS paths)
    if(NOT CMAKE_SCRIPT_MODE_FILE)
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${repository}/${path}")
    endif()
    file(READ "${repository}/${path}" content)
    string(REPLACE "\r\n" "\n" content "${content}")
    string(SHA256 digest "${content}")
    string(APPEND manifest "${digest}  ${path}\n")
  endforeach()
  string(SHA256 digest "${manifest}")
  set(${result} "${digest}" PARENT_SCOPE)
endfunction()

# The identity of what a route duel times beside the kernels of the fit: the ring tile, with the
# host's laws of its launch, and the kernels the ops have of their own for a registered shape. The
# duel keeps its winners under it. No duel times the wide tile: it is a prefill's.
function(ninferno_duel_digest repository result)
  file(GLOB paths LIST_DIRECTORIES false ${ARGN}
    RELATIVE "${repository}" "${repository}/src/ops/generic/generic_ring*")
  foreach(op IN ITEMS attn_input_proj gdn_input_proj linear linear_add linear_swiglu)
    file(GLOB_RECURSE own LIST_DIRECTORIES false ${ARGN} RELATIVE "${repository}"
      "${repository}/src/ops/${op}/*.cu" "${repository}/src/ops/${op}/*.cuh"
      "${repository}/src/ops/${op}/*.h")
    # On Windows CMake globbing is case insensitive.
    list(FILTER own INCLUDE REGEX "\\.(cu|cuh|h)$")
    list(APPEND paths ${own})
  endforeach()
  ninferno_source_digest("${repository}" "${paths}" digest)
  set(${result} "${digest}" PARENT_SCOPE)
endfunction()

# The identity of the ring tile alone. The ranking orders the tile and its digest leaves it out, so
# relative_fit_aged.txt names it on a line of its own.
function(ninferno_ring_digest repository result)
  file(GLOB paths LIST_DIRECTORIES false ${ARGN}
    RELATIVE "${repository}" "${repository}/src/ops/generic/generic_ring*")
  ninferno_source_digest("${repository}" "${paths}" digest)
  set(${result} "${digest}" PARENT_SCOPE)
endfunction()

# The identities relative_fit_aged.txt lists, "<build architecture or ring>:<identity>" each.
function(ninferno_relative_fit_reviewed repository result)
  set(reviewed "")
  file(STRINGS "${repository}/src/ops/generic/relative_fit_aged.txt" lines REGEX "^(ring|[0-9]+) ")
  foreach(line IN LISTS lines)
    if(NOT line MATCHES "^(ring|[0-9]+) ([0-9a-f]+)  [^ ]")
      message(FATAL_ERROR "Invalid line of relative_fit_aged.txt: ${line}")
    endif()
    string(APPEND reviewed "${CMAKE_MATCH_1}:${CMAKE_MATCH_2},")
  endforeach()
  set(${result} "${reviewed}" PARENT_SCOPE)
endfunction()

function(ninferno_relative_fit_digest repository result)
  set(rules_file "src/ops/generic/relative_fit_inputs.txt")
  set(paths "${rules_file}")
  file(STRINGS "${repository}/${rules_file}" rules)
  foreach(rule IN LISTS rules)
    if(rule STREQUAL "" OR rule MATCHES "^#")
      continue()
    endif()
    if(rule MATCHES "^[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)*/\\*\\.(cu|cuh|h|txt)$")
      set(suffix "\\.${CMAKE_MATCH_2}$")
      file(GLOB_RECURSE matches LIST_DIRECTORIES false ${ARGN}
        RELATIVE "${repository}" "${repository}/${rule}")
      # On Windows CMake globbing is case insensitive.
      list(FILTER matches INCLUDE REGEX "${suffix}")
      if(NOT matches)
        message(FATAL_ERROR "No relative-fit inputs match ${rule}")
      endif()
      list(APPEND paths ${matches})
    elseif(rule MATCHES "^[A-Za-z0-9_-]+(/[A-Za-z0-9_.-]+)+$"
        AND NOT rule MATCHES "(^|/)\\.\\.?(/|$)"
        AND NOT rule MATCHES "(^|/)relative_model\\.inc$")
      if(NOT EXISTS "${repository}/${rule}" OR IS_DIRECTORY "${repository}/${rule}")
        message(FATAL_ERROR "Missing relative-fit input ${rule}")
      endif()
      list(APPEND paths "${rule}")
    else()
      message(FATAL_ERROR "Invalid relative-fit input ${rule}")
    endif()
  endforeach()
  # The ring tile's sources and the wide tile's, which the rules' globs match too. No input of the
  # ranking describes them, so no race of a fit timed them: a change of either leaves the fit's
  # kernels as they were.
  list(FILTER paths EXCLUDE REGEX "^src/ops/generic/generic_(ring|wide)")
  ninferno_source_digest("${repository}" "${paths}" digest)
  set(${result} "${digest}" PARENT_SCOPE)
endfunction()
