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
       src/models_batch.c src/models_hier.c src/workflow.c
OBJS = $(SRCS:.c=.o)
TESTS = $(addsuffix $(EXEEXT),test_bayes test_nuts test_phase3 test_phase4 test_phase6 test_batch test_mt test_workflow)
all: libbayes.a libbayes.$(SHLIB_EXT) $(TESTS)
libbayes.a: $(OBJS)
	ar rcs $@ $^
src/%.o: src/%.c include/bayes.h src/bayes_internal.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -c $< -o $@
# -fPIC (PICFLAGS) so the same object serves libbayes.a and libbayes.$(SHLIB_EXT).
src/models_batch.o: src/models_batch.c include/bayes.h src/bayes_internal.h
	$(CC) $(CFLAGS) $(BATCH_CFLAGS) $(OMPFLAGS) $(PICFLAGS) -c $< -o $@
libbayes.$(SHLIB_EXT): $(SRCS) src/models_batch.o include/bayes.h src/bayes_internal.h
	$(CC) $(CFLAGS) $(OMPFLAGS) $(PICFLAGS) -shared $(filter-out src/models_batch.c,$(SRCS)) src/models_batch.o $(LDLIBS) $(IMPLIB) -o $@
test_%$(EXEEXT): tests/test_%.c libbayes.a
	$(CC) $(CFLAGS) $(OMPFLAGS) $< libbayes.a $(LDLIBS) -o $@
test: $(TESTS) libbayes.$(SHLIB_EXT)
	./test_bayes$(EXEEXT) && ./test_nuts$(EXEEXT) && ./test_phase3$(EXEEXT) && ./test_phase4$(EXEEXT) && ./test_phase6$(EXEEXT) && ./test_batch$(EXEEXT) && ./test_mt$(EXEEXT) && ./test_workflow$(EXEEXT)
clean:
	rm -f src/*.o *.dll.a libbayes.a libbayes.$(SHLIB_EXT) $(TESTS)
