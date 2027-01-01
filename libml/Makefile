CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
# OpenMP: feature-parallel histogram GBM (src/trees2.c), tree-parallel
# random forest + row-parallel forest predict (src/trees.c), and
# fold-parallel cross-validation (src/cv_metrics.c). Default on;
# build with OPENMP=0 for a pure-libm build with no libgomp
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
SRCS = src/tensor.c src/nn.c src/classical.c src/trees.c src/cv_metrics.c \
       src/deep.c src/mlp.c src/classical2.c src/trees2.c src/rnn.c \
       src/transformer.c src/serialize.c src/preprocess.c src/hpo.c \
       src/efb.c src/onnx.c
OBJS = $(SRCS:.c=.o)
TESTS = test_libml test_phaseb test_phasec test_tensor2 test_classical2 \
        test_trees2 test_dl2 test_eng test_gbm2 test_gbm3 test_mt
all: libml.a libml.so $(TESTS)
libml.a: $(OBJS)
	ar rcs $@ $^
src/%.o: src/%.c include/libml.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -c $< -o $@
libml.so: $(SRCS) include/libml.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -fPIC -shared $(SRCS) -lm -o $@
test_%: tests/test_%.c libml.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libml.a -lm -o $@
test: $(TESTS) libml.so
	./test_libml && ./test_phaseb && ./test_phasec && ./test_tensor2 && \
	./test_classical2 && ./test_trees2 && ./test_dl2 && ./test_eng && \
	./test_gbm2 && ./test_gbm3 && ./test_mt && python3 tests/test_python.py
bench_gbm: benchmarks/bench_gbm.c libml.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libml.a -lm -o $@
clean:
	rm -f src/*.o libml.a libml.so $(TESTS) bench_gbm
