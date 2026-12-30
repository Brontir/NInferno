add_library(ninferno_artifact STATIC
  schema.cpp
  formats.cpp
  layouts.cpp
  file_io.cpp
  reader.cpp
  binder.cpp
  routed_experts.cpp
  source_identity.cpp
  table_rows.cpp
  views.cpp
)
ninferno_internal_includes(ninferno_artifact)
if(NINFERNO_DECISIONS_ONLY)
  # The converter's tree: what reads an artifact, without what loads it on a device.
  target_link_libraries(ninferno_artifact PUBLIC ninferno_core_host ninferno::json)
else()
  target_sources(ninferno_artifact PRIVATE materializer.cpp)
  target_link_libraries(ninferno_artifact PUBLIC ninferno::core ninferno::json)
endif()
