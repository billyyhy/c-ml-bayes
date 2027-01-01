CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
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
      src/bootstrap.c
OBJ = $(SRC:.c=.o)

all: libts.a libts.so test_acf_arma test_garch_kalman test_adf_forecast test_bootstrap

libts.a: $(OBJ)
	ar rcs $@ $^

src/%.o: src/%.c include/ts.h src/internal.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -c $< -o $@

libts.so: $(SRC) include/ts.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -fPIC -shared $(SRC) -lm -o $@

test_acf_arma: tests/test_acf_arma.c libts.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libts.a -lm -o $@

test_garch_kalman: tests/test_garch_kalman.c libts.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libts.a -lm -o $@

test_adf_forecast: tests/test_adf_forecast.c libts.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libts.a -lm -o $@

test_bootstrap: tests/test_bootstrap.c libts.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libts.a -lm -o $@

test: test_acf_arma test_garch_kalman test_adf_forecast test_bootstrap libts.so
	./test_acf_arma && ./test_garch_kalman && ./test_adf_forecast && ./test_bootstrap

clean:
	rm -f src/*.o libts.a libts.so test_acf_arma test_garch_kalman test_adf_forecast test_bootstrap
