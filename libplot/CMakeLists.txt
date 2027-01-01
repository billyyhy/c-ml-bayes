# libplot -- CMake build (Linux/macOS/MinGW/MSVC).
# Standalone:  cmake -S . -B build && cmake --build build && ctest --test-dir build
# Or via the top-level c-ml-bayes CMakeLists.txt (add_subdirectory).
# Mirrors the Makefile: static + shared library, same tests, OpenMP
# on by default where the Makefile has it (option CML_OPENMP),
# fast-math only on the files the Makefile applies it to.
# Windows/MSVC paths are UNTESTED (no Windows machine in CI yet).
cmake_minimum_required(VERSION 3.16)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  project(libplot C)
endif()

option(CML_OPENMP "Enable OpenMP where the library uses it" ON)
option(CML_BUILD_TESTS "Build and register the C test programs" ON)
option(CML_BUILD_SHARED "Build the shared library (.so/.dylib/.dll)" ON)

set(LIBPLOT_SOURCES
  src/plot.c)

# Object library so static and shared share one compile (with PIC,
# like the Makefile objects).
add_library(plot_obj OBJECT ${LIBPLOT_SOURCES})
target_include_directories(plot_obj PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(plot_obj PUBLIC c_std_11)
set_target_properties(plot_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(plot_obj PRIVATE /W3)
else()
  target_compile_options(plot_obj PRIVATE -Wall -Wextra)
endif()

if(UNIX)
  target_link_libraries(plot_obj PUBLIC m)
endif()

add_library(plot STATIC $<TARGET_OBJECTS:plot_obj>)
target_link_libraries(plot PUBLIC plot_obj)
# Output is libplot.a / libplot.lib on every platform (the
# Makefile name); CMake would drop the "lib" prefix on Windows.
set_target_properties(plot PROPERTIES OUTPUT_NAME plot PREFIX lib)

if(CML_BUILD_SHARED)
  add_library(plot_shared SHARED $<TARGET_OBJECTS:plot_obj>)
  target_link_libraries(plot_shared PUBLIC plot_obj)
  set_target_properties(plot_shared PROPERTIES
    OUTPUT_NAME plot PREFIX lib
    # No __declspec(dllexport) in the headers: export everything on
    # MSVC (MinGW/GCC do this by default for a plain -shared link).
    WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

# Examples program (the Makefile `examples` target); writes SVGs
# into the working directory when run.
if(CML_BUILD_TESTS)
  add_executable(plot_examples examples/examples.c)
  target_link_libraries(plot_examples PRIVATE plot)
  set_target_properties(plot_examples PROPERTIES OUTPUT_NAME examples)
endif()

if(CML_BUILD_TESTS)
  enable_testing()
  add_executable(libplot_test_plot tests/test_plot.c)
  target_link_libraries(libplot_test_plot PRIVATE plot)
  set_target_properties(libplot_test_plot PROPERTIES OUTPUT_NAME test_plot)
  add_test(NAME libplot_test_plot COMMAND libplot_test_plot)
endif()
