CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
SRCS = src/tensor.c src/nn.c src/classical.c src/trees.c src/cv_metrics.c \
       src/deep.c src/mlp.c src/classical2.c src/trees2.c src/rnn.c \
       src/transformer.c src/serialize.c src/preprocess.c src/hpo.c
OBJS = $(SRCS:.c=.o)
TESTS = test_libml test_phaseb test_phasec test_tensor2 test_classical2 \
        test_trees2 test_dl2 test_eng
all: libml.a libml.so $(TESTS)
libml.a: $(OBJS)
	ar rcs $@ $^
src/%.o: src/%.c include/libml.h
	$(CC) $(CFLAGS) -c $< -o $@
libml.so: $(SRCS) include/libml.h
	$(CC) $(CFLAGS) -fPIC -shared $(SRCS) -lm -o $@
test_%: tests/test_%.c libml.a
	$(CC) $(CFLAGS) $< libml.a -lm -o $@
test: $(TESTS) libml.so
	./test_libml && ./test_phaseb && ./test_phasec && ./test_tensor2 && \
	./test_classical2 && ./test_trees2 && ./test_dl2 && ./test_eng && \
	python3 tests/test_python.py
clean:
	rm -f src/*.o libml.a libml.so $(TESTS)
