CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude

# --- Platform (Windows/MinGW, macOS, Linux) -------------------------
# Windows: shared lib is .dll, executables get .exe, and MinGW does
# not need (and should not get) -lm; math is in the CRT. macOS:
# .dylib. Linux: .so + -lm, exactly as before this block existed.
# Detection: $(OS)=Windows_NT (set by Windows shells, incl. MSYS2)
# or uname reporting MINGW/MSYS/CYGWIN. GNU make required (MSYS2
# `make`); nmake/MSVC go through CMake instead. Windows paths are
# UNTESTED (no Windows/MinGW machine in CI yet) -- see README.
ifeq ($(OS),Windows_NT)
PLATFORM = windows
else
UNAME_S := $(shell uname -s 2>/dev/null)
ifneq ($(filter MINGW% MSYS% CYGWIN%,$(UNAME_S)),)
PLATFORM = windows
else ifeq ($(UNAME_S),Darwin)
PLATFORM = macos
else
PLATFORM = linux
endif
endif
ifeq ($(PLATFORM),windows)
SHLIB_EXT = dll
EXEEXT = .exe
LDLIBS =
PICFLAGS =
# Import library so `-l<name>` can link the DLL (e.g. tearsheet).
IMPLIB = -Wl,--out-implib,$@.a
else ifeq ($(PLATFORM),macos)
SHLIB_EXT = dylib
EXEEXT =
LDLIBS = -lm
PICFLAGS = -fPIC
IMPLIB =
else
SHLIB_EXT = so
EXEEXT =
LDLIBS = -lm
PICFLAGS = -fPIC
IMPLIB =
endif
PYTHON ?= python3
# OpenMP: parallel bootstrap replications (src/bootstrap.c). Default
# on; build with OPENMP=0 for a pure-libm build with no libgomp
# dependency (results are identical, just single-threaded).
# OMPFLAGS is kept separate from CFLAGS so CI can override CFLAGS
# (generic -O2, no -march=native) without losing -fopenmp.
# NOTE: toggling OPENMP needs `make clean` first (objects are not
# rebuilt on flag changes).
OPENMP ?= 1
ifeq ($(OPENMP),1)
OMPFLAGS = -fopenmp
else
OMPFLAGS =
endif

OBJS = src/special.o src/km.o src/logrank.o src/cox.o src/parametric.o \
       src/bootstrap.o

all: libstats.a libstats.$(SHLIB_EXT) test_libstats$(EXEEXT) test_bootstrap$(EXEEXT)

libstats.a: $(OBJS)
	ar rcs $@ $^

libstats.$(SHLIB_EXT): src/special.c src/km.c src/logrank.c src/cox.c src/parametric.c src/bootstrap.c include/libstats.h src/internal.h
	$(CC) $(CFLAGS) $(OMPFLAGS) $(PICFLAGS) -shared src/special.c src/km.c src/logrank.c src/cox.c src/parametric.c src/bootstrap.c $(LDLIBS) $(IMPLIB) -o $@

src/%.o: src/%.c include/libstats.h src/internal.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -c $< -o $@

test_libstats$(EXEEXT): tests/test_libstats.c libstats.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libstats.a $(LDLIBS) -o $@

test_bootstrap$(EXEEXT): tests/test_bootstrap.c libstats.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libstats.a $(LDLIBS) -o $@

test: test_libstats$(EXEEXT) test_bootstrap$(EXEEXT) libstats.$(SHLIB_EXT)
	./test_libstats$(EXEEXT) && ./test_bootstrap$(EXEEXT) && $(PYTHON) tests/test_python.py

clean:
	rm -f $(OBJS) *.dll.a libstats.a libstats.$(SHLIB_EXT) test_libstats$(EXEEXT) test_bootstrap$(EXEEXT)
