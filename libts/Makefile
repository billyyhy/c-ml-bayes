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
# OpenMP: parallel moving block bootstrap (src/bootstrap.c). Default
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
SRC = src/util.c src/acf.c src/arma.c src/garch.c src/kalman.c src/adf.c \
      src/bootstrap.c src/hmm.c src/kalman_robust.c src/kalman_diff.c
OBJ = $(SRC:.c=.o)

all: libts.a libts.$(SHLIB_EXT) test_acf_arma$(EXEEXT) test_garch_kalman$(EXEEXT) test_adf_forecast$(EXEEXT) test_bootstrap$(EXEEXT) test_hmm$(EXEEXT) test_kalman_robust$(EXEEXT) test_kalman_diff$(EXEEXT)

libts.a: $(OBJ)
	ar rcs $@ $^

src/%.o: src/%.c include/ts.h src/internal.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -c $< -o $@

libts.$(SHLIB_EXT): $(SRC) include/ts.h
	$(CC) $(CFLAGS) $(OMPFLAGS) $(PICFLAGS) -shared $(SRC) $(LDLIBS) $(IMPLIB) -o $@

test_acf_arma$(EXEEXT): tests/test_acf_arma.c libts.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libts.a $(LDLIBS) -o $@

test_garch_kalman$(EXEEXT): tests/test_garch_kalman.c libts.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libts.a $(LDLIBS) -o $@

test_adf_forecast$(EXEEXT): tests/test_adf_forecast.c libts.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libts.a $(LDLIBS) -o $@

test_bootstrap$(EXEEXT): tests/test_bootstrap.c libts.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libts.a $(LDLIBS) -o $@

test_hmm$(EXEEXT): tests/test_hmm.c libts.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libts.a $(LDLIBS) -o $@

test_kalman_robust$(EXEEXT): tests/test_kalman_robust.c libts.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libts.a $(LDLIBS) -o $@

test_kalman_diff$(EXEEXT): tests/test_kalman_diff.c libts.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libts.a $(LDLIBS) -o $@

test: test_acf_arma$(EXEEXT) test_garch_kalman$(EXEEXT) test_adf_forecast$(EXEEXT) test_bootstrap$(EXEEXT) test_hmm$(EXEEXT) test_kalman_robust$(EXEEXT) test_kalman_diff$(EXEEXT) libts.$(SHLIB_EXT)
	./test_acf_arma$(EXEEXT) && ./test_garch_kalman$(EXEEXT) && ./test_adf_forecast$(EXEEXT) && ./test_bootstrap$(EXEEXT) && ./test_hmm$(EXEEXT) && ./test_kalman_robust$(EXEEXT) && $(PYTHON) tests/test_python.py

clean:
	rm -f src/*.o *.dll.a libts.a libts.$(SHLIB_EXT) test_acf_arma$(EXEEXT) test_garch_kalman$(EXEEXT) test_adf_forecast$(EXEEXT) test_bootstrap$(EXEEXT) test_hmm$(EXEEXT) test_kalman_robust$(EXEEXT) test_kalman_diff$(EXEEXT)
