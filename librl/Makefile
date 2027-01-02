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
SRC = src/bandit.c src/mdp.c src/envs.c src/td.c src/nn.c src/dqn.c src/a2c.c src/ppo.c src/policy.c src/cenvs.c src/ddpg.c src/td3.c src/sac.c src/lints.c
OBJ = $(SRC:.c=.o)
all: librl.a librl.$(SHLIB_EXT) test_rl$(EXEEXT) test_deep$(EXEEXT) test_cont$(EXEEXT) test_lints$(EXEEXT)
librl.a: $(OBJ)
	ar rcs $@ $^
src/%.o: src/%.c include/rl.h src/nn.h src/deep.h src/cont.h src/policy.h
	$(CC) $(CFLAGS) -c $< -o $@
librl.$(SHLIB_EXT): $(SRC) include/rl.h
	$(CC) $(CFLAGS) $(PICFLAGS) -shared $(SRC) $(LDLIBS) $(IMPLIB) -o $@
test_rl$(EXEEXT): tests/test_rl.c librl.a
	$(CC) $(CFLAGS) $< librl.a $(LDLIBS) -o $@
test_deep$(EXEEXT): tests/test_deep.c librl.a
	$(CC) $(CFLAGS) $< librl.a $(LDLIBS) -o $@
test_cont$(EXEEXT): tests/test_cont.c librl.a
	$(CC) $(CFLAGS) $< librl.a $(LDLIBS) -o $@
test_lints$(EXEEXT): tests/test_lints.c librl.a
	$(CC) $(CFLAGS) $< librl.a $(LDLIBS) -o $@
test: test_rl$(EXEEXT) test_deep$(EXEEXT) test_cont$(EXEEXT) test_lints$(EXEEXT) librl.$(SHLIB_EXT)
	./test_rl$(EXEEXT) && ./test_deep$(EXEEXT) && ./test_cont$(EXEEXT) && ./test_lints$(EXEEXT) && $(PYTHON) tests/test_python.py
clean:
	rm -f src/*.o *.dll.a librl.a librl.$(SHLIB_EXT) test_rl$(EXEEXT) test_deep$(EXEEXT) test_cont$(EXEEXT) test_lints$(EXEEXT)
