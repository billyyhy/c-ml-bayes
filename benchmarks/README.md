# Benchmarks

Quick single-thread benchmarks (<2s total). Build the three static
libraries first, then:

```sh
make -C libbayes libbayes.a
make -C libml libml.a
make -C libquant libquant.a
make -C benchmarks bench && ./benchmarks/bench
```

## Recorded baseline

Dev VM (shared vCPU, gcc -O3 -march=native), 2027-01-01:

| Benchmark | Result |
|---|---|
| libml matmul 256x256 | 7.0 GFLOPS |
| libml matmul 512x512 | 5.2 GFLOPS |
| libbayes NUTS 10-dim Gaussian | ~11,600 draws/sec (4 chains x 1000) |
| libquant backtest SMA20 | ~36 M bars/sec |
| libquant Black-Scholes call | ~10.6 M prices/sec |

Caveats: matmul numbers include per-rep graph/context allocation
(the autodiff arena), so they understate raw kernel throughput;
the dev VM's NumPy links reference BLAS (~3 GFLOPS), so these
numbers are not a claim against OpenBLAS/MKL on real hardware.
Re-run on your machine before quoting.
