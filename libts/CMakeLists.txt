# libts -- CMake build (Linux/macOS/MinGW/MSVC).
# Standalone:  cmake -S . -B build && cmake --build build && ctest --test-dir build
# Or via the top-level c-ml-bayes CMakeLists.txt (add_subdirectory).
# Mirrors the Makefile: static + shared library, same tests, OpenMP
# on by default where the Makefile has it (option CML_OPENMP),
# fast-math only on the files the Makefile applies it to.
# Windows/MSVC paths are UNTESTED (no Windows machine in CI yet).
cmake_minimum_required(VERSION 3.16)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  project(libts C)
endif()

option(CML_OPENMP "Enable OpenMP where the library uses it" ON)
option(CML_BUILD_TESTS "Build and register the C test programs" ON)
option(CML_BUILD_SHARED "Build the shared library (.so/.dylib/.dll)" ON)

set(LIBTS_SOURCES
  src/util.c
  src/acf.c
  src/arma.c
  src/garch.c
  src/kalman.c
  src/adf.c
  src/bootstrap.c
  src/hmm.c
  src/kalman_robust.c
  src/kalman_diff.c)

# Object library so static and shared share one compile (with PIC,
# like the Makefile objects).
add_library(ts_obj OBJECT ${LIBTS_SOURCES})
target_include_directories(ts_obj PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(ts_obj PUBLIC c_std_11)
set_target_properties(ts_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(ts_obj PRIVATE /W3)
else()
  target_compile_options(ts_obj PRIVATE -Wall -Wextra)
endif()

if(CML_OPENMP)
  find_package(OpenMP QUIET COMPONENTS C)
  if(OpenMP_C_FOUND)
    target_link_libraries(ts_obj PUBLIC OpenMP::OpenMP_C)
  else()
    message(WARNING "libts: OpenMP not found; building serial "
      "(results identical, single-threaded). On MSVC this is the "
      "OpenMP 2.0 runtime; on macOS install libomp via Homebrew.")
  endif()
endif()

if(UNIX)
  target_link_libraries(ts_obj PUBLIC m)
endif()

add_library(ts STATIC $<TARGET_OBJECTS:ts_obj>)
target_link_libraries(ts PUBLIC ts_obj)
# Output is libts.a / libts.lib on every platform (the
# Makefile name); CMake would drop the "lib" prefix on Windows.
set_target_properties(ts PROPERTIES OUTPUT_NAME ts PREFIX lib)

if(CML_BUILD_SHARED)
  add_library(ts_shared SHARED $<TARGET_OBJECTS:ts_obj>)
  target_link_libraries(ts_shared PUBLIC ts_obj)
  set_target_properties(ts_shared PROPERTIES
    OUTPUT_NAME ts PREFIX lib
    # No __declspec(dllexport) in the headers: export everything on
    # MSVC (MinGW/GCC do this by default for a plain -shared link).
    WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

if(CML_BUILD_TESTS)
  enable_testing()
  add_executable(libts_test_acf_arma tests/test_acf_arma.c)
  target_link_libraries(libts_test_acf_arma PRIVATE ts)
  set_target_properties(libts_test_acf_arma PROPERTIES OUTPUT_NAME test_acf_arma)
  add_test(NAME libts_test_acf_arma COMMAND libts_test_acf_arma)
  add_executable(libts_test_garch_kalman tests/test_garch_kalman.c)
  target_link_libraries(libts_test_garch_kalman PRIVATE ts)
  set_target_properties(libts_test_garch_kalman PROPERTIES OUTPUT_NAME test_garch_kalman)
  add_test(NAME libts_test_garch_kalman COMMAND libts_test_garch_kalman)
  add_executable(libts_test_adf_forecast tests/test_adf_forecast.c)
  target_link_libraries(libts_test_adf_forecast PRIVATE ts)
  set_target_properties(libts_test_adf_forecast PROPERTIES OUTPUT_NAME test_adf_forecast)
  add_test(NAME libts_test_adf_forecast COMMAND libts_test_adf_forecast)
  add_executable(libts_test_bootstrap tests/test_bootstrap.c)
  target_link_libraries(libts_test_bootstrap PRIVATE ts)
  set_target_properties(libts_test_bootstrap PROPERTIES OUTPUT_NAME test_bootstrap)
  add_test(NAME libts_test_bootstrap COMMAND libts_test_bootstrap)
  add_executable(libts_test_hmm tests/test_hmm.c)
  target_link_libraries(libts_test_hmm PRIVATE ts)
  set_target_properties(libts_test_hmm PROPERTIES OUTPUT_NAME test_hmm)
  add_test(NAME libts_test_hmm COMMAND libts_test_hmm)
  add_executable(libts_test_kalman_robust tests/test_kalman_robust.c)
  target_link_libraries(libts_test_kalman_robust PRIVATE ts)
  set_target_properties(libts_test_kalman_robust PROPERTIES OUTPUT_NAME test_kalman_robust)
  add_test(NAME libts_test_kalman_robust COMMAND libts_test_kalman_robust)
  add_executable(libts_test_kalman_diff tests/test_kalman_diff.c)
  target_link_libraries(libts_test_kalman_diff PRIVATE ts)
  set_target_properties(libts_test_kalman_diff PROPERTIES OUTPUT_NAME test_kalman_diff)
  add_test(NAME libts_test_kalman_diff COMMAND libts_test_kalman_diff)
  # Python binding test (needs NumPy; skipped if no interpreter).
  # The binding searches ../, ../build and ../../build/libts for the
  # shared library, so both standalone and top-level builds work.
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_FOUND AND CML_BUILD_SHARED)
    add_test(NAME libts_python
      COMMAND Python3::Interpreter
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python.py)
    set_tests_properties(libts_python PROPERTIES ENVIRONMENT
      "LIBTS_SO=$<TARGET_FILE:ts_shared>")
  endif()

endif()
