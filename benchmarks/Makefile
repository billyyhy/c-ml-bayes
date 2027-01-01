CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra -I../libml/include -I../libbayes/include -I../libquant/include
bench: bench.c ../libml/libml.a ../libbayes/libbayes.a ../libquant/libquant.a
	$(CC) $(CFLAGS) bench.c ../libml/libml.a ../libbayes/libbayes.a ../libquant/libquant.a -lm -o bench
clean:
	rm -f bench
