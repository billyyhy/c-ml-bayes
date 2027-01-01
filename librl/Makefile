CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
all: librl.a librl.so test_rl
librl.a: src/bandit.o src/mdp.o src/envs.o src/td.o
	ar rcs $@ $^
src/%.o: src/%.c include/rl.h
	$(CC) $(CFLAGS) -c $< -o $@
librl.so: src/bandit.c src/mdp.c src/envs.c src/td.c include/rl.h
	$(CC) $(CFLAGS) -fPIC -shared src/bandit.c src/mdp.c src/envs.c src/td.c -lm -o $@
test_rl: tests/test_rl.c librl.a
	$(CC) $(CFLAGS) $< librl.a -lm -o $@
test: test_rl
	./test_rl
clean:
	rm -f src/*.o librl.a librl.so test_rl
