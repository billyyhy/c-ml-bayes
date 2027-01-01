CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -Iinclude
SRC = src/bandit.c src/mdp.c src/envs.c src/td.c src/nn.c src/dqn.c src/a2c.c src/ppo.c src/cenvs.c src/ddpg.c src/td3.c src/sac.c
OBJ = $(SRC:.c=.o)
all: librl.a librl.so test_rl test_deep test_cont
librl.a: $(OBJ)
	ar rcs $@ $^
src/%.o: src/%.c include/rl.h src/nn.h src/deep.h src/cont.h
	$(CC) $(CFLAGS) -c $< -o $@
librl.so: $(SRC) include/rl.h
	$(CC) $(CFLAGS) -fPIC -shared $(SRC) -lm -o $@
test_rl: tests/test_rl.c librl.a
	$(CC) $(CFLAGS) $< librl.a -lm -o $@
test_deep: tests/test_deep.c librl.a
	$(CC) $(CFLAGS) $< librl.a -lm -o $@
test_cont: tests/test_cont.c librl.a
	$(CC) $(CFLAGS) $< librl.a -lm -o $@
test: test_rl test_deep test_cont
	./test_rl && ./test_deep && ./test_cont
clean:
	rm -f src/*.o librl.a librl.so test_rl test_deep test_cont
