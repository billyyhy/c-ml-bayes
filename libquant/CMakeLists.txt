# libquant -- CMake build (Linux/macOS/MinGW/MSVC).
# Standalone:  cmake -S . -B build && cmake --build build && ctest --test-dir build
# Or via the top-level c-ml-bayes CMakeLists.txt (add_subdirectory).
# Mirrors the Makefile: static + shared library, same tests, OpenMP
# on by default where the Makefile has it (option CML_OPENMP),
# fast-math only on the files the Makefile applies it to.
# Windows/MSVC paths are UNTESTED (no Windows machine in CI yet).
cmake_minimum_required(VERSION 3.16)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  project(libquant C)
endif()

option(CML_OPENMP "Enable OpenMP where the library uses it" ON)
option(CML_BUILD_TESTS "Build and register the C test programs" ON)
option(CML_BUILD_SHARED "Build the shared library (.so/.dylib/.dll)" ON)

set(LIBQUANT_SOURCES
  src/options.c
  src/options_batch.c
  src/options2.c
  src/metrics.c
  src/backtest.c
  src/backtest_multi.c
  src/backtest_batch.c
  src/backtest_multi2.c
  src/portfolio.c
  src/algo.c
  src/fourier.c
  src/stop_policies.c)

# Object library so static and shared share one compile (with PIC,
# like the Makefile objects).
add_library(quant_obj OBJECT ${LIBQUANT_SOURCES})
target_include_directories(quant_obj PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(quant_obj PUBLIC c_std_11)
set_target_properties(quant_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(quant_obj PRIVATE /W3)
else()
  target_compile_options(quant_obj PRIVATE -Wall -Wextra)
endif()

# Fast-math ONLY on src/options_batch.c (as in the Makefile): lets the batch
# loops vectorize; every other file keeps full IEEE semantics.
# MSVC spelling is /fp:fast (no -fno-math-errno equivalent needed).
if(MSVC)
  set_source_files_properties(src/options_batch.c PROPERTIES COMPILE_OPTIONS "/fp:fast")
else()
  set_source_files_properties(src/options_batch.c PROPERTIES
    COMPILE_OPTIONS "-ffast-math;-fno-math-errno")
endif()

if(CML_OPENMP)
  find_package(OpenMP QUIET COMPONENTS C)
  if(OpenMP_C_FOUND)
    target_link_libraries(quant_obj PUBLIC OpenMP::OpenMP_C)
  else()
    message(WARNING "libquant: OpenMP not found; building serial "
      "(results identical, single-threaded). On MSVC this is the "
      "OpenMP 2.0 runtime; on macOS install libomp via Homebrew.")
  endif()
endif()

if(UNIX)
  target_link_libraries(quant_obj PUBLIC m)
endif()

add_library(quant STATIC $<TARGET_OBJECTS:quant_obj>)
target_link_libraries(quant PUBLIC quant_obj)
# Output is libquant.a / libquant.lib on every platform (the
# Makefile name); CMake would drop the "lib" prefix on Windows.
set_target_properties(quant PROPERTIES OUTPUT_NAME quant PREFIX lib)

if(CML_BUILD_SHARED)
  add_library(quant_shared SHARED $<TARGET_OBJECTS:quant_obj>)
  target_link_libraries(quant_shared PUBLIC quant_obj)
  set_target_properties(quant_shared PROPERTIES
    OUTPUT_NAME quant PREFIX lib
    # No __declspec(dllexport) in the headers: export everything on
    # MSVC (MinGW/GCC do this by default for a plain -shared link).
    WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

# Optional tearsheet module: links sibling libplot sources when
# present (same condition as the Makefile); core stays libm-only.
if(CML_BUILD_SHARED AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../libplot/src/plot.c)
  add_library(quant_tearsheet SHARED
    src/tearsheet.c ${CMAKE_CURRENT_SOURCE_DIR}/../libplot/src/plot.c)
  target_include_directories(quant_tearsheet PRIVATE
    include ${CMAKE_CURRENT_SOURCE_DIR}/../libplot/include)
  target_compile_features(quant_tearsheet PRIVATE c_std_11)
  set_target_properties(quant_tearsheet PROPERTIES
    OUTPUT_NAME quant_tearsheet PREFIX lib
    WINDOWS_EXPORT_ALL_SYMBOLS ON)
  if(UNIX)
    target_link_libraries(quant_tearsheet PRIVATE m)
  endif()
  if(CML_BUILD_TESTS)
    add_executable(test_tearsheet tests/test_tearsheet.c)
    target_link_libraries(test_tearsheet PRIVATE quant quant_tearsheet)
    add_test(NAME test_tearsheet COMMAND test_tearsheet)
  endif()
endif()

if(CML_BUILD_TESTS)
  enable_testing()
  add_executable(libquant_test_quant tests/test_quant.c)
  target_link_libraries(libquant_test_quant PRIVATE quant)
  set_target_properties(libquant_test_quant PROPERTIES OUTPUT_NAME test_quant)
  add_test(NAME libquant_test_quant COMMAND libquant_test_quant)
  add_executable(libquant_test_options2 tests/test_options2.c)
  target_link_libraries(libquant_test_options2 PRIVATE quant)
  set_target_properties(libquant_test_options2 PROPERTIES OUTPUT_NAME test_options2)
  add_test(NAME libquant_test_options2 COMMAND libquant_test_options2)
  add_executable(libquant_test_algo tests/test_algo.c)
  target_link_libraries(libquant_test_algo PRIVATE quant)
  set_target_properties(libquant_test_algo PROPERTIES OUTPUT_NAME test_algo)
  add_test(NAME libquant_test_algo COMMAND libquant_test_algo)
  add_executable(libquant_test_multi tests/test_multi.c)
  target_link_libraries(libquant_test_multi PRIVATE quant)
  set_target_properties(libquant_test_multi PROPERTIES OUTPUT_NAME test_multi)
  add_test(NAME libquant_test_multi COMMAND libquant_test_multi)
  add_executable(libquant_test_multi2 tests/test_multi2.c)
  target_link_libraries(libquant_test_multi2 PRIVATE quant)
  set_target_properties(libquant_test_multi2 PROPERTIES OUTPUT_NAME test_multi2)
  add_test(NAME libquant_test_multi2 COMMAND libquant_test_multi2)
  add_executable(libquant_test_fourier tests/test_fourier.c)
  target_link_libraries(libquant_test_fourier PRIVATE quant)
  set_target_properties(libquant_test_fourier PROPERTIES OUTPUT_NAME test_fourier)
  add_test(NAME libquant_test_fourier COMMAND libquant_test_fourier)
  add_executable(libquant_test_batch tests/test_batch.c)
  target_link_libraries(libquant_test_batch PRIVATE quant)
  set_target_properties(libquant_test_batch PROPERTIES OUTPUT_NAME test_batch)
  add_test(NAME libquant_test_batch COMMAND libquant_test_batch)
  add_executable(libquant_test_mt tests/test_mt.c)
  target_link_libraries(libquant_test_mt PRIVATE quant)
  set_target_properties(libquant_test_mt PROPERTIES OUTPUT_NAME test_mt)
  add_test(NAME libquant_test_mt COMMAND libquant_test_mt)
  add_executable(libquant_test_stops tests/test_stops.c)
  target_link_libraries(libquant_test_stops PRIVATE quant)
  set_target_properties(libquant_test_stops PROPERTIES OUTPUT_NAME test_stops)
  add_test(NAME libquant_test_stops COMMAND libquant_test_stops)
  # Python binding test (needs NumPy; skipped if no interpreter).
  # The binding searches ../, ../build and ../../build/libquant for the
  # shared library, so both standalone and top-level builds work.
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_FOUND AND CML_BUILD_SHARED)
    add_test(NAME libquant_python
      COMMAND Python3::Interpreter
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python.py)
    set_tests_properties(libquant_python PROPERTIES ENVIRONMENT
      "LIBQUANT_SO=$<TARGET_FILE:quant_shared>")
    if(TARGET quant_tearsheet)
      set_property(TEST libquant_python APPEND PROPERTY ENVIRONMENT
        "LIBQUANT_TEARSHEET_SO=$<TARGET_FILE:quant_tearsheet>")
    endif()
  endif()

endif()
