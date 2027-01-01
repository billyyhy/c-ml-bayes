CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
# OpenMP: parallel chains (NUTS/HMC/batch) and SBC reps. Default on;
# build with OPENMP=0 for a pure-libm build with no libgomp dependency
# (n_threads is then ignored; results are identical, just sequential).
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
# models_batch.c only: fast-math so exp/log + reductions vectorize.
# Appended after $(CFLAGS) in its rule, so a CI CFLAGS override
# (e.g. -O2 -Wall -Wextra -Iinclude) still gets these flags.
BATCH_CFLAGS = -ffast-math -fno-math-errno
SRCS = src/bayes.c src/nuts.c src/transforms.c src/matrix.c src/models.c \
       src/vi.c src/mcmc.c src/models2.c src/checks.c src/sbc.c \
       src/models_batch.c
OBJS = $(SRCS:.c=.o)
TESTS = test_bayes test_nuts test_phase3 test_phase4 test_phase6 test_batch test_mt
all: libbayes.a libbayes.so $(TESTS)
libbayes.a: $(OBJS)
	ar rcs $@ $^
src/%.o: src/%.c include/bayes.h src/bayes_internal.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -c $< -o $@
# -fPIC so the same object serves libbayes.a and libbayes.so.
src/models_batch.o: src/models_batch.c include/bayes.h src/bayes_internal.h
	$(CC) $(CFLAGS) $(BATCH_CFLAGS) $(OMPFLAGS) -fPIC -c $< -o $@
libbayes.so: $(SRCS) src/models_batch.o include/bayes.h src/bayes_internal.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -fPIC -shared $(filter-out src/models_batch.c,$(SRCS)) src/models_batch.o -lm -o $@
test_%: tests/test_%.c libbayes.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libbayes.a -lm -o $@
test: $(TESTS) libbayes.so
	./test_bayes && ./test_nuts && ./test_phase3 && ./test_phase4 && ./test_phase6 && ./test_batch && ./test_mt
clean:
	rm -f src/*.o libbayes.a libbayes.so $(TESTS)
