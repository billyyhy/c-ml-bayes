# librl -- CMake build (Linux/macOS/MinGW/MSVC).
# Standalone:  cmake -S . -B build && cmake --build build && ctest --test-dir build
# Or via the top-level c-ml-bayes CMakeLists.txt (add_subdirectory).
# Mirrors the Makefile: static + shared library, same tests, OpenMP
# on by default where the Makefile has it (option CML_OPENMP),
# fast-math only on the files the Makefile applies it to.
# Windows/MSVC paths are UNTESTED (no Windows machine in CI yet).
cmake_minimum_required(VERSION 3.16)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  project(librl C)
endif()

option(CML_OPENMP "Enable OpenMP where the library uses it" ON)
option(CML_BUILD_TESTS "Build and register the C test programs" ON)
option(CML_BUILD_SHARED "Build the shared library (.so/.dylib/.dll)" ON)

set(LIBRL_SOURCES
  src/bandit.c
  src/mdp.c
  src/envs.c
  src/td.c
  src/nn.c
  src/dqn.c
  src/a2c.c
  src/ppo.c
  src/policy.c
  src/cenvs.c
  src/ddpg.c
  src/td3.c
  src/sac.c
  src/lints.c)

# Object library so static and shared share one compile (with PIC,
# like the Makefile objects).
add_library(rl_obj OBJECT ${LIBRL_SOURCES})
target_include_directories(rl_obj PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(rl_obj PUBLIC c_std_11)
set_target_properties(rl_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(rl_obj PRIVATE /W3)
else()
  target_compile_options(rl_obj PRIVATE -Wall -Wextra)
endif()

if(UNIX)
  target_link_libraries(rl_obj PUBLIC m)
endif()

add_library(rl STATIC $<TARGET_OBJECTS:rl_obj>)
target_link_libraries(rl PUBLIC rl_obj)
# Output is librl.a / librl.lib on every platform (the
# Makefile name); CMake would drop the "lib" prefix on Windows.
set_target_properties(rl PROPERTIES OUTPUT_NAME rl PREFIX lib)

if(CML_BUILD_SHARED)
  add_library(rl_shared SHARED $<TARGET_OBJECTS:rl_obj>)
  target_link_libraries(rl_shared PUBLIC rl_obj)
  set_target_properties(rl_shared PROPERTIES
    OUTPUT_NAME rl PREFIX lib
    # No __declspec(dllexport) in the headers: export everything on
    # MSVC (MinGW/GCC do this by default for a plain -shared link).
    WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

if(CML_BUILD_TESTS)
  enable_testing()
  add_executable(librl_test_rl tests/test_rl.c)
  target_link_libraries(librl_test_rl PRIVATE rl)
  set_target_properties(librl_test_rl PROPERTIES OUTPUT_NAME test_rl)
  add_test(NAME librl_test_rl COMMAND librl_test_rl)
  add_executable(librl_test_deep tests/test_deep.c)
  target_link_libraries(librl_test_deep PRIVATE rl)
  set_target_properties(librl_test_deep PROPERTIES OUTPUT_NAME test_deep)
  add_test(NAME librl_test_deep COMMAND librl_test_deep)
  add_executable(librl_test_cont tests/test_cont.c)
  target_link_libraries(librl_test_cont PRIVATE rl)
  set_target_properties(librl_test_cont PROPERTIES OUTPUT_NAME test_cont)
  add_test(NAME librl_test_cont COMMAND librl_test_cont)
  add_executable(librl_test_lints tests/test_lints.c)
  target_link_libraries(librl_test_lints PRIVATE rl)
  set_target_properties(librl_test_lints PROPERTIES OUTPUT_NAME test_lints)
  add_test(NAME librl_test_lints COMMAND librl_test_lints)
  # Python binding test (needs NumPy; skipped if no interpreter).
  # The binding searches ../, ../build and ../../build/librl for the
  # shared library, so both standalone and top-level builds work.
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_FOUND AND CML_BUILD_SHARED)
    add_test(NAME librl_python
      COMMAND Python3::Interpreter
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python.py)
    set_tests_properties(librl_python PROPERTIES ENVIRONMENT
      "LIBRL_SO=$<TARGET_FILE:rl_shared>")
  endif()

endif()
