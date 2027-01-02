# Cross-library example: links the three libraries it uses by
# compiling their sources directly (no install step). Override
# CFLAGS for CI-style builds, e.g. make CFLAGS="-O2 -Wall -Wextra".
CC = gcc
CFLAGS ?= -O3 -Wall -Wextra
ROOT = ../..
INCLUDES = -I$(ROOT)/libquant/include -I$(ROOT)/librl/include \
           -I$(ROOT)/libplot/include
SRCS = master_stops.c \
       $(ROOT)/libquant/src/stop_policies.c \
       $(ROOT)/librl/src/lints.c $(ROOT)/librl/src/bandit.c \
       $(ROOT)/libplot/src/plot.c
# MinGW does not need (and should not get) -lm.
ifeq ($(OS),Windows_NT)
LDLIBS =
EXEEXT = .exe
else
LDLIBS = -lm
EXEEXT =
endif

all: master_stops$(EXEEXT)

master_stops$(EXEEXT): $(SRCS)
	$(CC) $(CFLAGS) $(INCLUDES) $(SRCS) -o $@ $(LDLIBS)

test: master_stops$(EXEEXT)
	./master_stops$(EXEEXT) 42 8 > /tmp/master_stops_test.txt
	grep -q THOMPSON /tmp/master_stops_test.txt
	grep -q "svg: master_stops.svg" /tmp/master_stops_test.txt
	test -s master_stops.svg
	@echo "master_stops test PASS"

clean:
	rm -f master_stops master_stops.exe master_stops.svg

.PHONY: all test clean
