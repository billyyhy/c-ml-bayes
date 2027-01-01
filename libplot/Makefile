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
all: libplot.a test_plot$(EXEEXT) examples
libplot.a: src/plot.o
	ar rcs $@ $^
src/plot.o: src/plot.c include/plot.h
	$(CC) $(CFLAGS) -c $< -o $@
test_plot$(EXEEXT): tests/test_plot.c libplot.a
	$(CC) $(CFLAGS) $< libplot.a $(LDLIBS) -o $@
examples: examples/examples$(EXEEXT)
examples/examples$(EXEEXT): examples/examples.c libplot.a
	$(CC) $(CFLAGS) $< libplot.a $(LDLIBS) -o examples/examples$(EXEEXT)
test: test_plot$(EXEEXT) examples
	./test_plot$(EXEEXT)
	cd examples && ./examples$(EXEEXT)
clean:
	rm -f src/*.o *.dll.a libplot.a libplot.$(SHLIB_EXT) test_plot$(EXEEXT) examples/examples$(EXEEXT) examples/*.svg

# Optional shared library (not part of `all`, as before):
# `make libplot.$(SHLIB_EXT)` -> libplot.so / .dylib / .dll.
libplot.$(SHLIB_EXT): src/plot.c include/plot.h
	$(CC) $(CFLAGS) $(PICFLAGS) -shared src/plot.c $(IMPLIB) $(LDLIBS) -o $@
