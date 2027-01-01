CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
SRC = src/util.c src/acf.c src/arma.c src/garch.c src/kalman.c src/adf.c
OBJ = $(SRC:.c=.o)

all: libts.a libts.so test_acf_arma test_garch_kalman test_adf_forecast

libts.a: $(OBJ)
	ar rcs $@ $^

src/%.o: src/%.c include/ts.h src/internal.h
	$(CC) $(CFLAGS) -c $< -o $@

libts.so: $(SRC) include/ts.h
	$(CC) $(CFLAGS) -fPIC -shared $(SRC) -lm -o $@

test_acf_arma: tests/test_acf_arma.c libts.a
	$(CC) $(CFLAGS) $< libts.a -lm -o $@

test_garch_kalman: tests/test_garch_kalman.c libts.a
	$(CC) $(CFLAGS) $< libts.a -lm -o $@

test_adf_forecast: tests/test_adf_forecast.c libts.a
	$(CC) $(CFLAGS) $< libts.a -lm -o $@

test: test_acf_arma test_garch_kalman test_adf_forecast libts.so
	./test_acf_arma && ./test_garch_kalman && ./test_adf_forecast

clean:
	rm -f src/*.o libts.a libts.so test_acf_arma test_garch_kalman test_adf_forecast
