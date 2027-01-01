CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
all: libml.a libml.so test_libml test_phaseb test_phasec
libml.a: src/tensor.o src/nn.o src/classical.o src/trees.o src/cv_metrics.o src/deep.o src/mlp.o
	ar rcs $@ $^
src/tensor.o: src/tensor.c include/libml.h
	$(CC) $(CFLAGS) -c $< -o $@
src/nn.o: src/nn.c include/libml.h
	$(CC) $(CFLAGS) -c $< -o $@
src/classical.o: src/classical.c include/libml.h
	$(CC) $(CFLAGS) -c $< -o $@
src/trees.o: src/trees.c include/libml.h
	$(CC) $(CFLAGS) -c $< -o $@
src/cv_metrics.o: src/cv_metrics.c include/libml.h
	$(CC) $(CFLAGS) -c $< -o $@
test_libml: tests/test_libml.c libml.a
	$(CC) $(CFLAGS) $< libml.a -lm -o $@
src/deep.o: src/deep.c include/libml.h
	$(CC) $(CFLAGS) -c $< -o $@
src/mlp.o: src/mlp.c include/libml.h
	$(CC) $(CFLAGS) -c $< -o $@
libml.so: src/tensor.c src/nn.c src/classical.c src/trees.c src/cv_metrics.c src/deep.c src/mlp.c include/libml.h
	$(CC) $(CFLAGS) -fPIC -shared src/tensor.c src/nn.c src/classical.c src/trees.c src/cv_metrics.c src/deep.c src/mlp.c -lm -o $@
test_phaseb: tests/test_phaseb.c libml.a
	$(CC) $(CFLAGS) $< libml.a -lm -o $@
test_phasec: tests/test_phasec.c libml.a
	$(CC) $(CFLAGS) $< libml.a -lm -o $@
test: test_libml test_phaseb test_phasec libml.so
	./test_libml && ./test_phaseb && ./test_phasec && python3 tests/test_python.py
clean:
	rm -f src/*.o libml.a libml.so test_libml test_phaseb test_phasec
