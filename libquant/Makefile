CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
SRC = src/options.c src/options2.c src/metrics.c src/backtest.c src/backtest_multi.c src/portfolio.c src/algo.c
OBJ = $(SRC:.c=.o)
TESTS = test_quant test_options2 test_algo test_multi
all: libquant.a libquant.so $(TESTS)
libquant.a: $(OBJ)
	ar rcs $@ $^
src/%.o: src/%.c include/quant.h include/quant_options2.h include/quant_algo.h include/quant_multi.h
	$(CC) $(CFLAGS) -c $< -o $@
libquant.so: $(SRC) include/quant.h include/quant_options2.h include/quant_algo.h include/quant_multi.h
	$(CC) $(CFLAGS) -fPIC -shared $(SRC) -lm -o $@
test_quant: tests/test_quant.c libquant.a
	$(CC) $(CFLAGS) $< libquant.a -lm -o $@
test_options2: tests/test_options2.c libquant.a
	$(CC) $(CFLAGS) $< libquant.a -lm -o $@
test_algo: tests/test_algo.c libquant.a
	$(CC) $(CFLAGS) $< libquant.a -lm -o $@
test_multi: tests/test_multi.c libquant.a
	$(CC) $(CFLAGS) $< libquant.a -lm -o $@
test: $(TESTS) libquant.so
	./test_quant && ./test_options2 && ./test_algo && ./test_multi && python3 tests/test_python.py
clean:
	rm -f src/*.o libquant.a libquant.so $(TESTS)
