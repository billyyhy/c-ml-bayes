CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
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

all: libstats.a libstats.so test_libstats test_bootstrap

libstats.a: $(OBJS)
	ar rcs $@ $^

libstats.so: src/special.c src/km.c src/logrank.c src/cox.c src/parametric.c src/bootstrap.c include/libstats.h src/internal.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -fPIC -shared src/special.c src/km.c src/logrank.c src/cox.c src/parametric.c src/bootstrap.c -lm -o $@

src/%.o: src/%.c include/libstats.h src/internal.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -c $< -o $@

test_libstats: tests/test_libstats.c libstats.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libstats.a -lm -o $@

test_bootstrap: tests/test_bootstrap.c libstats.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libstats.a -lm -o $@

test: test_libstats test_bootstrap libstats.so
	./test_libstats && ./test_bootstrap

clean:
	rm -f $(OBJS) libstats.a libstats.so test_libstats test_bootstrap
