CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
all: libbayes.a libbayes.so test_bayes test_nuts test_phase3 test_phase4
libbayes.a: src/bayes.o src/nuts.o src/transforms.o src/matrix.o src/models.o
	ar rcs $@ $^
src/bayes.o: src/bayes.c include/bayes.h
	$(CC) $(CFLAGS) -c $< -o $@
src/nuts.o: src/nuts.c include/bayes.h
	$(CC) $(CFLAGS) -c $< -o $@
src/transforms.o: src/transforms.c include/bayes.h
	$(CC) $(CFLAGS) -c $< -o $@
src/matrix.o: src/matrix.c include/bayes.h
	$(CC) $(CFLAGS) -c $< -o $@
src/models.o: src/models.c include/bayes.h
	$(CC) $(CFLAGS) -c $< -o $@
test_bayes: tests/test_bayes.c libbayes.a
	$(CC) $(CFLAGS) $< libbayes.a -lm -o $@
test_nuts: tests/test_nuts.c libbayes.a
	$(CC) $(CFLAGS) $< libbayes.a -lm -o $@
test_phase3: tests/test_phase3.c libbayes.a
	$(CC) $(CFLAGS) $< libbayes.a -lm -o $@
test_phase4: tests/test_phase4.c libbayes.a
	$(CC) $(CFLAGS) $< libbayes.a -lm -o $@
test: test_bayes test_nuts test_phase3 test_phase4 libbayes.so
	./test_bayes && ./test_nuts && ./test_phase3 && ./test_phase4
clean:
	rm -f src/bayes.o src/nuts.o src/transforms.o src/matrix.o src/models.o libbayes.a test_bayes test_nuts test_phase3 test_phase4

libbayes.so: src/bayes.c src/nuts.c src/transforms.c src/matrix.c src/models.c include/bayes.h
	$(CC) $(CFLAGS) -fPIC -shared src/bayes.c src/nuts.c src/transforms.c src/matrix.c src/models.c -lm -o $@
