# libstats -- CMake build (Linux/macOS/MinGW/MSVC).
# Standalone:  cmake -S . -B build && cmake --build build && ctest --test-dir build
# Or via the top-level c-ml-bayes CMakeLists.txt (add_subdirectory).
# Mirrors the Makefile: static + shared library, same tests, OpenMP
# on by default where the Makefile has it (option CML_OPENMP),
# fast-math only on the files the Makefile applies it to.
# Windows/MSVC paths are UNTESTED (no Windows machine in CI yet).
cmake_minimum_required(VERSION 3.16)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  project(libstats C)
endif()

option(CML_OPENMP "Enable OpenMP where the library uses it" ON)
option(CML_BUILD_TESTS "Build and register the C test programs" ON)
option(CML_BUILD_SHARED "Build the shared library (.so/.dylib/.dll)" ON)

set(LIBSTATS_SOURCES
  src/special.c
  src/km.c
  src/logrank.c
  src/cox.c
  src/parametric.c
  src/bootstrap.c)

# Object library so static and shared share one compile (with PIC,
# like the Makefile objects).
add_library(stats_obj OBJECT ${LIBSTATS_SOURCES})
target_include_directories(stats_obj PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(stats_obj PUBLIC c_std_11)
set_target_properties(stats_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(stats_obj PRIVATE /W3)
else()
  target_compile_options(stats_obj PRIVATE -Wall -Wextra)
endif()

if(CML_OPENMP)
  find_package(OpenMP QUIET COMPONENTS C)
  if(OpenMP_C_FOUND)
    target_link_libraries(stats_obj PUBLIC OpenMP::OpenMP_C)
  else()
    message(WARNING "libstats: OpenMP not found; building serial "
      "(results identical, single-threaded). On MSVC this is the "
      "OpenMP 2.0 runtime; on macOS install libomp via Homebrew.")
  endif()
endif()

if(UNIX)
  target_link_libraries(stats_obj PUBLIC m)
endif()

add_library(stats STATIC $<TARGET_OBJECTS:stats_obj>)
target_link_libraries(stats PUBLIC stats_obj)
# Output is libstats.a / libstats.lib on every platform (the
# Makefile name); CMake would drop the "lib" prefix on Windows.
set_target_properties(stats PROPERTIES OUTPUT_NAME stats PREFIX lib)

if(CML_BUILD_SHARED)
  add_library(stats_shared SHARED $<TARGET_OBJECTS:stats_obj>)
  target_link_libraries(stats_shared PUBLIC stats_obj)
  set_target_properties(stats_shared PROPERTIES
    OUTPUT_NAME stats PREFIX lib
    # No __declspec(dllexport) in the headers: export everything on
    # MSVC (MinGW/GCC do this by default for a plain -shared link).
    WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

if(CML_BUILD_TESTS)
  enable_testing()
  add_executable(libstats_test_libstats tests/test_libstats.c)
  target_link_libraries(libstats_test_libstats PRIVATE stats)
  set_target_properties(libstats_test_libstats PROPERTIES OUTPUT_NAME test_libstats)
  add_test(NAME libstats_test_libstats COMMAND libstats_test_libstats)
  add_executable(libstats_test_bootstrap tests/test_bootstrap.c)
  target_link_libraries(libstats_test_bootstrap PRIVATE stats)
  set_target_properties(libstats_test_bootstrap PROPERTIES OUTPUT_NAME test_bootstrap)
  add_test(NAME libstats_test_bootstrap COMMAND libstats_test_bootstrap)
  # Python binding test (needs NumPy; skipped if no interpreter).
  # The binding searches ../, ../build and ../../build/libstats for the
  # shared library, so both standalone and top-level builds work.
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_FOUND AND CML_BUILD_SHARED)
    add_test(NAME libstats_python
      COMMAND Python3::Interpreter
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python.py)
    set_tests_properties(libstats_python PROPERTIES ENVIRONMENT
      "LIBSTATS_SO=$<TARGET_FILE:stats_shared>")
  endif()

endif()
