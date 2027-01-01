CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude

OBJS = src/special.o src/km.o src/logrank.o src/cox.o src/parametric.o

all: libstats.a libstats.so test_libstats

libstats.a: $(OBJS)
	ar rcs $@ $^

libstats.so: src/special.c src/km.c src/logrank.c src/cox.c src/parametric.c include/libstats.h src/internal.h
	$(CC) $(CFLAGS) -fPIC -shared src/special.c src/km.c src/logrank.c src/cox.c src/parametric.c -lm -o $@

src/%.o: src/%.c include/libstats.h src/internal.h
	$(CC) $(CFLAGS) -c $< -o $@

test_libstats: tests/test_libstats.c libstats.a
	$(CC) $(CFLAGS) $< libstats.a -lm -o $@

test: test_libstats
	./test_libstats

clean:
	rm -f $(OBJS) libstats.a libstats.so test_libstats
