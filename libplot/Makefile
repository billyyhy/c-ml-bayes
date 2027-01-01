CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
all: libplot.a test_plot examples
libplot.a: src/plot.o
	ar rcs $@ $^
src/plot.o: src/plot.c include/plot.h
	$(CC) $(CFLAGS) -c $< -o $@
test_plot: tests/test_plot.c libplot.a
	$(CC) $(CFLAGS) $< libplot.a -lm -o $@
examples: examples/examples.c libplot.a
	$(CC) $(CFLAGS) $< libplot.a -lm -o examples/examples
test: test_plot examples
	./test_plot
	cd examples && ./examples
clean:
	rm -f src/*.o libplot.a test_plot examples/examples examples/*.svg
