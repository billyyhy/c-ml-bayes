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
ifeq ($(PLATFORM),linux)
RPATH_ORIGIN = -Wl,-rpath,'$$ORIGIN'
else
RPATH_ORIGIN =
endif
# OpenMP: multithreaded BS batch / Monte Carlo / param sweep + walk-forward
# (see README "Multithreading").  Default on; build with OPENMP=0 for a
# pure-libm build with no libgomp dependency (results are identical,
# just single-threaded -- the _mt entry points still exist and honour
# n_threads=1 semantics).  OMPFLAGS is kept separate from CFLAGS so CI
# can override CFLAGS (generic -O2, no -march=native) without losing
# -fopenmp.  NOTE: toggling OPENMP needs `make clean` first (objects
# are not rebuilt on flag changes).
OPENMP ?= 1
ifeq ($(OPENMP),1)
OMPFLAGS = -fopenmp
else
# Pragmas stay in the source (ignored without -fopenmp); silence the
# resulting -Wunknown-pragmas noise in the serial build.
OMPFLAGS = -Wno-unknown-pragmas
endif
SRC = src/options.c src/options_batch.c src/options2.c src/metrics.c src/backtest.c src/backtest_multi.c src/backtest_batch.c src/backtest_multi2.c src/portfolio.c src/algo.c src/fourier.c src/stop_policies.c
OBJ = $(SRC:.c=.o)
TESTS = $(addsuffix $(EXEEXT),test_quant test_options2 test_algo test_multi test_multi2 test_fourier test_batch test_mt test_stops)
# Optional tearsheet module links sibling libplot when present; the core
# library stays libm-only either way.
LIBPLOT_DIR = ../libplot
ifneq ($(wildcard $(LIBPLOT_DIR)/src/plot.c),)
TEARSHEET = libquant_tearsheet.$(SHLIB_EXT) test_tearsheet$(EXEEXT)
else
TEARSHEET =
endif
all: libquant.a libquant.$(SHLIB_EXT) $(TESTS) $(TEARSHEET)
libquant.a: $(OBJ)
	ar rcs $@ $^
# Objects are -fPIC (PICFLAGS) so the same objects serve libquant.a and libquant.$(SHLIB_EXT).
src/%.o: src/%.c include/quant.h include/quant_options2.h include/quant_algo.h include/quant_multi.h include/quant_fourier.h include/quant_stops.h
	$(CC) $(CFLAGS) $(OMPFLAGS) $(PICFLAGS) -c $< -o $@
src/backtest_multi.o src/backtest_batch.o: src/quant_multi_internal.h
# Batch Black-Scholes ONLY: -ffast-math -fno-math-errno lets the pricing
# loops auto-vectorize onto libmvec log/erfc.  Appended after $(CFLAGS)
# so it still applies when CFLAGS is overridden (e.g. CI); every other
# file keeps the caller's flags and full IEEE semantics.  See quant.h
# for the accuracy/NaN trade-off.
src/options_batch.o: src/options_batch.c include/quant.h include/quant_options2.h include/quant_algo.h include/quant_multi.h include/quant_fourier.h include/quant_stops.h
	$(CC) $(CFLAGS) $(OMPFLAGS) $(PICFLAGS) -ffast-math -fno-math-errno -c $< -o $@
libquant.$(SHLIB_EXT): $(OBJ)
	$(CC) $(CFLAGS) $(OMPFLAGS) $(PICFLAGS) -shared $(OBJ) $(LDLIBS) $(IMPLIB) -o $@
# Tearsheet itself uses no OpenMP and does not link libquant, so no
# OMPFLAGS here; test_tearsheet links libquant.a and does need them.
libquant_tearsheet.$(SHLIB_EXT): src/tearsheet.c $(LIBPLOT_DIR)/src/plot.c include/quant_tearsheet.h $(LIBPLOT_DIR)/include/plot.h
	$(CC) $(CFLAGS) -I$(LIBPLOT_DIR)/include $(PICFLAGS) -shared src/tearsheet.c $(LIBPLOT_DIR)/src/plot.c $(LDLIBS) $(IMPLIB) -o $@
test_quant$(EXEEXT): tests/test_quant.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a $(LDLIBS) -o $@
test_options2$(EXEEXT): tests/test_options2.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a $(LDLIBS) -o $@
test_algo$(EXEEXT): tests/test_algo.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a $(LDLIBS) -o $@
test_multi$(EXEEXT): tests/test_multi.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a $(LDLIBS) -o $@
test_multi2$(EXEEXT): tests/test_multi2.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a $(LDLIBS) -o $@
test_fourier$(EXEEXT): tests/test_fourier.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a $(LDLIBS) -o $@
test_batch$(EXEEXT): tests/test_batch.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a $(LDLIBS) -o $@
test_mt$(EXEEXT): tests/test_mt.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a $(LDLIBS) -o $@
test_stops$(EXEEXT): tests/test_stops.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a $(LDLIBS) -o $@
test_tearsheet$(EXEEXT): tests/test_tearsheet.c libquant_tearsheet.$(SHLIB_EXT) libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< -L. -lquant_tearsheet $(RPATH_ORIGIN) libquant.a $(LDLIBS) -o $@
test: $(TESTS) libquant.$(SHLIB_EXT) $(TEARSHEET)
	./test_quant$(EXEEXT) && ./test_options2$(EXEEXT) && ./test_algo$(EXEEXT) && ./test_multi$(EXEEXT) && ./test_multi2$(EXEEXT) && ./test_fourier$(EXEEXT) && ./test_batch$(EXEEXT) && ./test_mt$(EXEEXT) && ./test_stops$(EXEEXT) && $(if $(TEARSHEET),./test_tearsheet$(EXEEXT) &&) $(PYTHON) tests/test_python.py
clean:
	rm -f src/*.o *.dll.a libquant.a libquant.$(SHLIB_EXT) libquant_tearsheet.$(SHLIB_EXT) $(TESTS) test_tearsheet$(EXEEXT)
