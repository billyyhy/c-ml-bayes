CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
all: libquant.a libquant.so test_quant
libquant.a: src/options.o src/metrics.o src/backtest.o src/portfolio.o
	ar rcs $@ $^
src/%.o: src/%.c include/quant.h
	$(CC) $(CFLAGS) -c $< -o $@
libquant.so: src/options.c src/metrics.c src/backtest.c src/portfolio.c include/quant.h
	$(CC) $(CFLAGS) -fPIC -shared src/options.c src/metrics.c src/backtest.c src/portfolio.c -lm -o $@
test_quant: tests/test_quant.c libquant.a
	$(CC) $(CFLAGS) $< libquant.a -lm -o $@
test: test_quant
	./test_quant
clean:
	rm -f src/*.o libquant.a libquant.so test_quant
