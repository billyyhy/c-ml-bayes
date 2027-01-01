CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
SRC = src/options.c src/options2.c src/metrics.c src/backtest.c src/backtest_multi.c src/backtest_multi2.c src/portfolio.c src/algo.c src/fourier.c
OBJ = $(SRC:.c=.o)
TESTS = test_quant test_options2 test_algo test_multi test_multi2 test_fourier
# Optional tearsheet module links sibling libplot when present; the core
# library stays libm-only either way.
LIBPLOT_DIR = ../libplot
ifneq ($(wildcard $(LIBPLOT_DIR)/src/plot.c),)
TEARSHEET = libquant_tearsheet.so test_tearsheet
else
TEARSHEET =
endif
all: libquant.a libquant.so $(TESTS) $(TEARSHEET)
libquant.a: $(OBJ)
	ar rcs $@ $^
src/%.o: src/%.c include/quant.h include/quant_options2.h include/quant_algo.h include/quant_multi.h include/quant_fourier.h
	$(CC) $(CFLAGS) -c $< -o $@
libquant.so: $(SRC) include/quant.h include/quant_options2.h include/quant_algo.h include/quant_multi.h include/quant_fourier.h
	$(CC) $(CFLAGS) -fPIC -shared $(SRC) -lm -o $@
libquant_tearsheet.so: src/tearsheet.c $(LIBPLOT_DIR)/src/plot.c include/quant_tearsheet.h $(LIBPLOT_DIR)/include/plot.h
	$(CC) $(CFLAGS) -I$(LIBPLOT_DIR)/include -fPIC -shared src/tearsheet.c $(LIBPLOT_DIR)/src/plot.c -lm -o $@
test_quant: tests/test_quant.c libquant.a
	$(CC) $(CFLAGS) $< libquant.a -lm -o $@
test_options2: tests/test_options2.c libquant.a
	$(CC) $(CFLAGS) $< libquant.a -lm -o $@
test_algo: tests/test_algo.c libquant.a
	$(CC) $(CFLAGS) $< libquant.a -lm -o $@
test_multi: tests/test_multi.c libquant.a
	$(CC) $(CFLAGS) $< libquant.a -lm -o $@
test_multi2: tests/test_multi2.c libquant.a
	$(CC) $(CFLAGS) $< libquant.a -lm -o $@
test_fourier: tests/test_fourier.c libquant.a
	$(CC) $(CFLAGS) $< libquant.a -lm -o $@
test_tearsheet: tests/test_tearsheet.c libquant_tearsheet.so libquant.a
	$(CC) $(CFLAGS) $< -L. -lquant_tearsheet -Wl,-rpath,'$$ORIGIN' libquant.a -lm -o $@
test: $(TESTS) libquant.so $(TEARSHEET)
	./test_quant && ./test_options2 && ./test_algo && ./test_multi && ./test_multi2 && ./test_fourier && $(if $(TEARSHEET),./test_tearsheet &&) python3 tests/test_python.py
clean:
	rm -f src/*.o libquant.a libquant.so libquant_tearsheet.so $(TESTS) test_tearsheet
