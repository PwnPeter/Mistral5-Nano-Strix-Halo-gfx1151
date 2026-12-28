# CMAKE_PROJECT_INCLUDE of the host test build on macOS: the Linux names that the engine uses.
include_directories(${CMAKE_CURRENT_LIST_DIR}/macos)
add_compile_options("SHELL:-include ${CMAKE_CURRENT_LIST_DIR}/compat.h" -w)
add_compile_definitions(COMPAT_HELPER="${CMAKE_BINARY_DIR}/crucible-grammar-helper")

# These tests use /proc, or a fixed folder in /tmp, which is a link on macOS.
function(use_macos_paths)
  foreach(unit loader trunk session)
    set(source ${CMAKE_SOURCE_DIR}/tests/nemochonk/test_${unit}.cc)
    set(copy ${CMAKE_BINARY_DIR}/macos_paths/test_${unit}.cc)
    file(READ ${source} text)
    string(REPLACE "/proc/self/fd" "/dev/fd" text "${text}")
    string(REPLACE "\"/tmp" "\"/private/tmp" text "${text}")
    string(REPLACE "#include \"../../" "#include \"${CMAKE_SOURCE_DIR}/" text "${text}")
    string(REPLACE "#include \"../" "#include \"${CMAKE_SOURCE_DIR}/tests/" text "${text}")
    file(CONFIGURE OUTPUT ${copy} CONTENT "${text}" @ONLY)
    set_target_properties(nemochonk_${unit}_test PROPERTIES SOURCES ${copy})
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${source})
  endforeach()
endfunction()
cmake_language(DEFER CALL use_macos_paths)

# Apple's linker has no version script. This option exports the same single symbol.
function(add_macos_plugins)
  set(export "-Wl,-exported_symbol,_crucible_plugin_v1")
  set_target_properties(crucible_plugin_nemochonk_host PROPERTIES LINK_OPTIONS "${export}")
  # The production batch-v1 bridge with a synthetic backend: test_serve.cc is NEMOCHONK_MOCK_PLUGIN of the Rust tests,
  # scripted_plugin.cc is the engine of tests/live/test_bench.py.
  add_library(nemochonk_mock_plugin SHARED ${CMAKE_SOURCE_DIR}/tests/nemochonk/test_serve.cc)
  add_library(nemochonk_scripted_plugin SHARED ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../live/scripted_plugin.cc)
  foreach(plugin nemochonk_mock_plugin nemochonk_scripted_plugin)
    target_sources(${plugin} PRIVATE $<TARGET_OBJECTS:nemochonk_entry> $<TARGET_OBJECTS:crucible_c_api>)
    target_include_directories(${plugin} PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(${plugin} PRIVATE -UNDEBUG)
    target_link_libraries(${plugin} PRIVATE crucible_host crucible_constraint Threads::Threads)
    target_link_options(${plugin} PRIVATE "${export}")
  endforeach()
endfunction()
cmake_language(DEFER CALL add_macos_plugins)
