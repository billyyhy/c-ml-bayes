# libbayes -- CMake build (Linux/macOS/MinGW/MSVC).
# Standalone:  cmake -S . -B build && cmake --build build && ctest --test-dir build
# Or via the top-level c-ml-bayes CMakeLists.txt (add_subdirectory).
# Mirrors the Makefile: static + shared library, same tests, OpenMP
# on by default where the Makefile has it (option CML_OPENMP),
# fast-math only on the files the Makefile applies it to.
# Windows/MSVC paths are UNTESTED (no Windows machine in CI yet).
cmake_minimum_required(VERSION 3.16)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  project(libbayes C)
endif()

option(CML_OPENMP "Enable OpenMP where the library uses it" ON)
option(CML_BUILD_TESTS "Build and register the C test programs" ON)
option(CML_BUILD_SHARED "Build the shared library (.so/.dylib/.dll)" ON)

set(LIBBAYES_SOURCES
  src/bayes.c
  src/nuts.c
  src/transforms.c
  src/matrix.c
  src/models.c
  src/vi.c
  src/mcmc.c
  src/models2.c
  src/checks.c
  src/sbc.c
  src/models_batch.c
  src/models_hier.c
  src/workflow.c)

# Object library so static and shared share one compile (with PIC,
# like the Makefile objects).
add_library(bayes_obj OBJECT ${LIBBAYES_SOURCES})
target_include_directories(bayes_obj PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(bayes_obj PUBLIC c_std_11)
set_target_properties(bayes_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(bayes_obj PRIVATE /W3)
else()
  target_compile_options(bayes_obj PRIVATE -Wall -Wextra)
endif()

# Fast-math ONLY on src/models_batch.c (as in the Makefile): lets the batch
# loops vectorize; every other file keeps full IEEE semantics.
# MSVC spelling is /fp:fast (no -fno-math-errno equivalent needed).
if(MSVC)
  set_source_files_properties(src/models_batch.c PROPERTIES COMPILE_OPTIONS "/fp:fast")
else()
  set_source_files_properties(src/models_batch.c PROPERTIES
    COMPILE_OPTIONS "-ffast-math;-fno-math-errno")
endif()

if(CML_OPENMP)
  find_package(OpenMP QUIET COMPONENTS C)
  if(OpenMP_C_FOUND)
    target_link_libraries(bayes_obj PUBLIC OpenMP::OpenMP_C)
  else()
    message(WARNING "libbayes: OpenMP not found; building serial "
      "(results identical, single-threaded). On MSVC this is the "
      "OpenMP 2.0 runtime; on macOS install libomp via Homebrew.")
  endif()
endif()

if(UNIX)
  target_link_libraries(bayes_obj PUBLIC m)
endif()

add_library(bayes STATIC $<TARGET_OBJECTS:bayes_obj>)
target_link_libraries(bayes PUBLIC bayes_obj)
# Output is libbayes.a / libbayes.lib on every platform (the
# Makefile name); CMake would drop the "lib" prefix on Windows.
set_target_properties(bayes PROPERTIES OUTPUT_NAME bayes PREFIX lib)

if(CML_BUILD_SHARED)
  add_library(bayes_shared SHARED $<TARGET_OBJECTS:bayes_obj>)
  target_link_libraries(bayes_shared PUBLIC bayes_obj)
  set_target_properties(bayes_shared PROPERTIES
    OUTPUT_NAME bayes PREFIX lib
    # No __declspec(dllexport) in the headers: export everything on
    # MSVC (MinGW/GCC do this by default for a plain -shared link).
    WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

if(CML_BUILD_TESTS)
  enable_testing()
  add_executable(libbayes_test_bayes tests/test_bayes.c)
  target_link_libraries(libbayes_test_bayes PRIVATE bayes)
  set_target_properties(libbayes_test_bayes PROPERTIES OUTPUT_NAME test_bayes)
  add_test(NAME libbayes_test_bayes COMMAND libbayes_test_bayes)
  add_executable(libbayes_test_nuts tests/test_nuts.c)
  target_link_libraries(libbayes_test_nuts PRIVATE bayes)
  set_target_properties(libbayes_test_nuts PROPERTIES OUTPUT_NAME test_nuts)
  add_test(NAME libbayes_test_nuts COMMAND libbayes_test_nuts)
  add_executable(libbayes_test_phase3 tests/test_phase3.c)
  target_link_libraries(libbayes_test_phase3 PRIVATE bayes)
  set_target_properties(libbayes_test_phase3 PROPERTIES OUTPUT_NAME test_phase3)
  add_test(NAME libbayes_test_phase3 COMMAND libbayes_test_phase3)
  add_executable(libbayes_test_phase4 tests/test_phase4.c)
  target_link_libraries(libbayes_test_phase4 PRIVATE bayes)
  set_target_properties(libbayes_test_phase4 PROPERTIES OUTPUT_NAME test_phase4)
  add_test(NAME libbayes_test_phase4 COMMAND libbayes_test_phase4)
  add_executable(libbayes_test_phase6 tests/test_phase6.c)
  target_link_libraries(libbayes_test_phase6 PRIVATE bayes)
  set_target_properties(libbayes_test_phase6 PROPERTIES OUTPUT_NAME test_phase6)
  add_test(NAME libbayes_test_phase6 COMMAND libbayes_test_phase6)
  add_executable(libbayes_test_batch tests/test_batch.c)
  target_link_libraries(libbayes_test_batch PRIVATE bayes)
  set_target_properties(libbayes_test_batch PROPERTIES OUTPUT_NAME test_batch)
  add_test(NAME libbayes_test_batch COMMAND libbayes_test_batch)
  add_executable(libbayes_test_workflow tests/test_workflow.c)
  target_link_libraries(libbayes_test_workflow PRIVATE bayes)
  set_target_properties(libbayes_test_workflow PROPERTIES OUTPUT_NAME test_workflow)
  add_test(NAME libbayes_test_workflow COMMAND libbayes_test_workflow)
  add_executable(libbayes_test_mt tests/test_mt.c)
  target_link_libraries(libbayes_test_mt PRIVATE bayes)
  set_target_properties(libbayes_test_mt PROPERTIES OUTPUT_NAME test_mt)
  add_test(NAME libbayes_test_mt COMMAND libbayes_test_mt)
endif()
