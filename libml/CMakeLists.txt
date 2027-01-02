# libml -- CMake build (Linux/macOS/MinGW/MSVC).
# Standalone:  cmake -S . -B build && cmake --build build && ctest --test-dir build
# Or via the top-level c-ml-bayes CMakeLists.txt (add_subdirectory).
# Mirrors the Makefile: static + shared library, same tests, OpenMP
# on by default where the Makefile has it (option CML_OPENMP),
# fast-math only on the files the Makefile applies it to.
# Windows/MSVC paths are UNTESTED (no Windows machine in CI yet).
cmake_minimum_required(VERSION 3.16)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  project(libml C)
endif()

option(CML_OPENMP "Enable OpenMP where the library uses it" ON)
option(CML_BUILD_TESTS "Build and register the C test programs" ON)
option(CML_BUILD_SHARED "Build the shared library (.so/.dylib/.dll)" ON)

set(LIBML_SOURCES
  src/tensor.c
  src/nn.c
  src/classical.c
  src/trees.c
  src/cv_metrics.c
  src/deep.c
  src/mlp.c
  src/classical2.c
  src/trees2.c
  src/rnn.c
  src/transformer.c
  src/seqmodel.c
  src/serialize.c
  src/preprocess.c
  src/hpo.c
  src/efb.c
  src/onnx.c)

# Object library so static and shared share one compile (with PIC,
# like the Makefile objects).
add_library(ml_obj OBJECT ${LIBML_SOURCES})
target_include_directories(ml_obj PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(ml_obj PUBLIC c_std_11)
set_target_properties(ml_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(ml_obj PRIVATE /W3)
else()
  target_compile_options(ml_obj PRIVATE -Wall -Wextra)
endif()

if(CML_OPENMP)
  find_package(OpenMP QUIET COMPONENTS C)
  if(OpenMP_C_FOUND)
    target_link_libraries(ml_obj PUBLIC OpenMP::OpenMP_C)
  else()
    message(WARNING "libml: OpenMP not found; building serial "
      "(results identical, single-threaded). On MSVC this is the "
      "OpenMP 2.0 runtime; on macOS install libomp via Homebrew.")
  endif()
endif()

if(UNIX)
  target_link_libraries(ml_obj PUBLIC m)
endif()

add_library(ml STATIC $<TARGET_OBJECTS:ml_obj>)
target_link_libraries(ml PUBLIC ml_obj)
# Output is libml.a / libml.lib on every platform (the
# Makefile name); CMake would drop the "lib" prefix on Windows.
set_target_properties(ml PROPERTIES OUTPUT_NAME ml PREFIX lib)

if(CML_BUILD_SHARED)
  add_library(ml_shared SHARED $<TARGET_OBJECTS:ml_obj>)
  target_link_libraries(ml_shared PUBLIC ml_obj)
  set_target_properties(ml_shared PROPERTIES
    OUTPUT_NAME ml PREFIX lib
    # No __declspec(dllexport) in the headers: export everything on
    # MSVC (MinGW/GCC do this by default for a plain -shared link).
    WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

if(CML_BUILD_TESTS)
  enable_testing()
  add_executable(libml_test_libml tests/test_libml.c)
  target_link_libraries(libml_test_libml PRIVATE ml)
  set_target_properties(libml_test_libml PROPERTIES OUTPUT_NAME test_libml)
  add_test(NAME libml_test_libml COMMAND libml_test_libml)
  add_executable(libml_test_phaseb tests/test_phaseb.c)
  target_link_libraries(libml_test_phaseb PRIVATE ml)
  set_target_properties(libml_test_phaseb PROPERTIES OUTPUT_NAME test_phaseb)
  add_test(NAME libml_test_phaseb COMMAND libml_test_phaseb)
  add_executable(libml_test_phasec tests/test_phasec.c)
  target_link_libraries(libml_test_phasec PRIVATE ml)
  set_target_properties(libml_test_phasec PROPERTIES OUTPUT_NAME test_phasec)
  add_test(NAME libml_test_phasec COMMAND libml_test_phasec)
  add_executable(libml_test_tensor2 tests/test_tensor2.c)
  target_link_libraries(libml_test_tensor2 PRIVATE ml)
  set_target_properties(libml_test_tensor2 PROPERTIES OUTPUT_NAME test_tensor2)
  add_test(NAME libml_test_tensor2 COMMAND libml_test_tensor2)
  add_executable(libml_test_classical2 tests/test_classical2.c)
  target_link_libraries(libml_test_classical2 PRIVATE ml)
  set_target_properties(libml_test_classical2 PROPERTIES OUTPUT_NAME test_classical2)
  add_test(NAME libml_test_classical2 COMMAND libml_test_classical2)
  add_executable(libml_test_trees2 tests/test_trees2.c)
  target_link_libraries(libml_test_trees2 PRIVATE ml)
  set_target_properties(libml_test_trees2 PROPERTIES OUTPUT_NAME test_trees2)
  add_test(NAME libml_test_trees2 COMMAND libml_test_trees2)
  add_executable(libml_test_dl2 tests/test_dl2.c)
  target_link_libraries(libml_test_dl2 PRIVATE ml)
  set_target_properties(libml_test_dl2 PROPERTIES OUTPUT_NAME test_dl2)
  add_test(NAME libml_test_dl2 COMMAND libml_test_dl2)
  add_executable(libml_test_eng tests/test_eng.c)
  target_link_libraries(libml_test_eng PRIVATE ml)
  set_target_properties(libml_test_eng PROPERTIES OUTPUT_NAME test_eng)
  add_test(NAME libml_test_eng COMMAND libml_test_eng)
  add_executable(libml_test_gbm2 tests/test_gbm2.c)
  target_link_libraries(libml_test_gbm2 PRIVATE ml)
  set_target_properties(libml_test_gbm2 PROPERTIES OUTPUT_NAME test_gbm2)
  add_test(NAME libml_test_gbm2 COMMAND libml_test_gbm2)
  add_executable(libml_test_gbm3 tests/test_gbm3.c)
  target_link_libraries(libml_test_gbm3 PRIVATE ml)
  set_target_properties(libml_test_gbm3 PROPERTIES OUTPUT_NAME test_gbm3)
  add_test(NAME libml_test_gbm3 COMMAND libml_test_gbm3)
  add_executable(libml_test_mt tests/test_mt.c)
  target_link_libraries(libml_test_mt PRIVATE ml)
  set_target_properties(libml_test_mt PROPERTIES OUTPUT_NAME test_mt)
  add_test(NAME libml_test_mt COMMAND libml_test_mt)
  # Python binding test (needs NumPy; skipped if no interpreter).
  # The binding searches ../, ../build and ../../build/libml for the
  # shared library, so both standalone and top-level builds work.
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_FOUND AND CML_BUILD_SHARED)
    add_test(NAME libml_python
      COMMAND Python3::Interpreter
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python.py)
    set_tests_properties(libml_python PROPERTIES ENVIRONMENT
      "LIBML_SO=$<TARGET_FILE:ml_shared>")
    if(TARGET bayes_shared)
      set_property(TEST libml_python APPEND PROPERTY ENVIRONMENT
        "LIBBAYES_SO=$<TARGET_FILE:bayes_shared>")
    endif()
  endif()

endif()
