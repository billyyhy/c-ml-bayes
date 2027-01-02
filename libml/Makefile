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
       src/transformer.c src/seqmodel.c src/serialize.c src/preprocess.c src/hpo.c \
       src/efb.c src/onnx.c
OBJS = $(SRCS:.c=.o)
TESTS = $(addsuffix $(EXEEXT),test_libml test_phaseb test_phasec test_tensor2 test_classical2 test_trees2 test_dl2 test_eng test_gbm2 test_gbm3 test_mt)
all: libml.a libml.$(SHLIB_EXT) $(TESTS)
libml.a: $(OBJS)
	ar rcs $@ $^
src/%.o: src/%.c include/libml.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -c $< -o $@
libml.$(SHLIB_EXT): $(SRCS) include/libml.h
	$(CC) $(CFLAGS) $(OMPFLAGS) $(PICFLAGS) -shared $(SRCS) $(LDLIBS) $(IMPLIB) -o $@
test_%$(EXEEXT): tests/test_%.c libml.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libml.a $(LDLIBS) -o $@
test: $(TESTS) libml.$(SHLIB_EXT)
	./test_libml$(EXEEXT) && ./test_phaseb$(EXEEXT) && ./test_phasec$(EXEEXT) && ./test_tensor2$(EXEEXT) && \
	./test_classical2$(EXEEXT) && ./test_trees2$(EXEEXT) && ./test_dl2$(EXEEXT) && ./test_eng$(EXEEXT) && \
	./test_gbm2$(EXEEXT) && ./test_gbm3$(EXEEXT) && ./test_mt$(EXEEXT) && $(PYTHON) tests/test_python.py
bench_gbm$(EXEEXT): benchmarks/bench_gbm.c libml.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libml.a $(LDLIBS) -o $@
clean:
	rm -f src/*.o *.dll.a libml.a libml.$(SHLIB_EXT) $(TESTS) bench_gbm$(EXEEXT)
