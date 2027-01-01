CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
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
SRC = src/options.c src/options_batch.c src/options2.c src/metrics.c src/backtest.c src/backtest_multi.c src/backtest_batch.c src/backtest_multi2.c src/portfolio.c src/algo.c src/fourier.c
OBJ = $(SRC:.c=.o)
TESTS = test_quant test_options2 test_algo test_multi test_multi2 test_fourier test_batch test_mt
# Optional tearsheet module links sibling libplot when present; the core
# library stays libm-only either way.
LIBPLOT_DIR = ../libplot
ifneq ($(wildcard $(LIBPLOT_DIR)/src/plot.c),)
TEARSHEET = libquant_tearsheet.so test_tearsheet
else
TEARSHEET =
endif
all: libquant.a libquant.so $(TESTS) $(TEARSHEET)
libquant.a: $(OBJ)
	ar rcs $@ $^
# Objects are -fPIC so the same objects serve libquant.a and libquant.so.
src/%.o: src/%.c include/quant.h include/quant_options2.h include/quant_algo.h include/quant_multi.h include/quant_fourier.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -fPIC -c $< -o $@
src/backtest_multi.o src/backtest_batch.o: src/quant_multi_internal.h
# Batch Black-Scholes ONLY: -ffast-math -fno-math-errno lets the pricing
# loops auto-vectorize onto libmvec log/erfc.  Appended after $(CFLAGS)
# so it still applies when CFLAGS is overridden (e.g. CI); every other
# file keeps the caller's flags and full IEEE semantics.  See quant.h
# for the accuracy/NaN trade-off.
src/options_batch.o: src/options_batch.c include/quant.h include/quant_options2.h include/quant_algo.h include/quant_multi.h include/quant_fourier.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -fPIC -ffast-math -fno-math-errno -c $< -o $@
libquant.so: $(OBJ)
	$(CC) $(CFLAGS) $(OMPFLAGS) -fPIC -shared $(OBJ) -lm -o $@
# Tearsheet itself uses no OpenMP and does not link libquant, so no
# OMPFLAGS here; test_tearsheet links libquant.a and does need them.
libquant_tearsheet.so: src/tearsheet.c $(LIBPLOT_DIR)/src/plot.c include/quant_tearsheet.h $(LIBPLOT_DIR)/include/plot.h
	$(CC) $(CFLAGS) -I$(LIBPLOT_DIR)/include -fPIC -shared src/tearsheet.c $(LIBPLOT_DIR)/src/plot.c -lm -o $@
test_quant: tests/test_quant.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a -lm -o $@
test_options2: tests/test_options2.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a -lm -o $@
test_algo: tests/test_algo.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a -lm -o $@
test_multi: tests/test_multi.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a -lm -o $@
test_multi2: tests/test_multi2.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a -lm -o $@
test_fourier: tests/test_fourier.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a -lm -o $@
test_batch: tests/test_batch.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a -lm -o $@
test_mt: tests/test_mt.c libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libquant.a -lm -o $@
test_tearsheet: tests/test_tearsheet.c libquant_tearsheet.so libquant.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< -L. -lquant_tearsheet -Wl,-rpath,'$$ORIGIN' libquant.a -lm -o $@
test: $(TESTS) libquant.so $(TEARSHEET)
	./test_quant && ./test_options2 && ./test_algo && ./test_multi && ./test_multi2 && ./test_fourier && ./test_batch && ./test_mt && $(if $(TEARSHEET),./test_tearsheet &&) python3 tests/test_python.py
clean:
	rm -f src/*.o libquant.a libquant.so libquant_tearsheet.so $(TESTS) test_tearsheet
