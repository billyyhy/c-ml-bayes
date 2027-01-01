# c-ml-bayes -- top-level CMake build for all seven libraries.
#
#   cmake -S . -B build            # add -DCML_OPENMP=OFF for serial
#   cmake --build build --config Release
#   ctest --test-dir build -C Release
#
# Works on Linux/macOS (GCC/Clang), Windows MinGW (MSYS2) and MSVC
# (Visual Studio generator). Each library also builds standalone
# from its own directory, and the Makefiles remain the reference
# build on Unix. Windows/MSVC paths are UNTESTED (no Windows
# machine in CI yet) -- see README "Windows".
cmake_minimum_required(VERSION 3.16)
project(c-ml-bayes C)

option(CML_OPENMP "Enable OpenMP where a library uses it" ON)
option(CML_BUILD_TESTS "Build and register the C test programs" ON)
option(CML_BUILD_SHARED "Build shared libraries (.so/.dylib/.dll)" ON)

if(CML_BUILD_TESTS)
  enable_testing()
endif()

# libbayes first: libml's Python test loads the libbayes shared lib.
add_subdirectory(libbayes)
add_subdirectory(libml)
add_subdirectory(libquant)
add_subdirectory(librl)
add_subdirectory(libts)
add_subdirectory(libstats)
add_subdirectory(libplot)
