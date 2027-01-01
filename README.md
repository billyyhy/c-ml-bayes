# c-ml-bayes

[![CI](https://github.com/billyyhy/c-ml-bayes/actions/workflows/ci.yml/badge.svg)](https://github.com/billyyhy/c-ml-bayes/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Seven dependency-free C libraries — Bayesian inference first, then
ML, RL, quant finance, time series, survival analysis, plotting.
Only `libm` + optional OpenMP. Python for glue, C for heavy compute.
No parity claim vs Stan/scikit-learn/PyTorch; correctness evidence
and limits are in each library's README and test suite.

Origin: scalar-autodiff HMC, 133 s in Python vs 0.325 s in C.
[Why C](docs/01-why-c.md).

| Library | Scope | Python |
|---|---|---|
| [`libbayes/`](libbayes/) | Autodiff; NUTS/HMC/MH/slice/Gibbs; ADVI/Laplace/Pathfinder; GLM/robust-t/state-space/GP/mixture; PSIS-LOO/WAIC/PPC; SBC | Yes |
| [`libml/`](libml/) | Tensor autodiff, NN/conv/attention/RNN/transformer; classical ML; histogram GBM (GOSS/EFB/ONNX); HPO | Yes |
| [`librl/`](librl/) | Bandits, DP, TD, DQN/A2C/PPO, DDPG/TD3/SAC | Not yet |
| [`libquant/`](libquant/) | Options (exotic, SVI, Heston/Merton/VG, Fourier COS/Carr-Madan); no-lookahead backtest; algo core (Almgren-Chriss, Avellaneda-Stoikov, Kelly, VaR/ES) | Yes |
| [`libts/`](libts/) | AR/ARMA, GARCH, Kalman, ADF, forecast intervals, block bootstrap | Yes |
| [`libstats/`](libstats/) | Kaplan–Meier, log-rank, Cox PH, censored MLE, bootstrap | Yes |
| [`libplot/`](libplot/) | SVG plots, journal palettes, KDE, heatmaps, multi-panel | C API |

![libplot journal-style panels](libplot/examples/journal_panels.svg)

## Quickstart

Needs a C compiler, `make`; Python bindings need NumPy.

```sh
git clone https://github.com/billyyhy/c-ml-bayes.git
cd c-ml-bayes
make -C libbayes test   # first: libml Python tests load libbayes.so
make -C libquant test && make -C librl test && make -C libts test
make -C libstats test && make -C libplot test && make -C libml test
```

Portable build (as CI): add `CFLAGS="-O2 -Wall -Wextra -Iinclude"`.
Pure-libm build: `make clean && make OPENMP=0 test`.

Multithreading: chains, SBC/bootstrap reps, forest trees, CV folds,
batch pricing, MC blocks, sweeps run in parallel (OpenMP, default
on in libbayes/libml/libquant/libts/libstats) with per-unit seed
splitting — bitwise identical at any thread count. Scheduling is
dynamic, so fast P-cores take more units than slow E-cores on
hybrid CPUs (e.g. 8P+16E); coarse units dispatch one by one, row/
element loops in chunks. `OMP_SCHEDULE` does not override these
explicit schedules; control threads via `n_threads` /
`OMP_NUM_THREADS`. On CPU-quota-limited containers set
`OMP_WAIT_POLICY=PASSIVE` (spin-wait can be slower than serial).
Callback entry points stay single-threaded unless opted in (`_mt`).

```python
import sys; sys.path.insert(0, "libbayes/python")
from bayes import nuts_sample
res = nuts_sample(lambda th: (-0.5 * float(th @ th), -th), dim=3)
print(res["draws"].reshape(-1, 3).mean(axis=0), res["rhat"], res["ess"])
```

## Windows (untested)

**Not yet tested on Windows** — no Windows/MinGW machine in CI; the
build files detect the platform and the steps below are the intended
route, but treat the first run as a porting exercise and report
breakage. Recommended: MSYS2/MinGW-w64 (GCC), which keeps `-fopenmp`
and the Makefiles working as on Linux:

```sh
# MSYS2 UCRT64 shell: pacman -S mingw-w64-ucrt-x86_64-gcc make python numpy
make -C libbayes test PYTHON=python   # .dll + .exe, no -lm
make -C libquant test PYTHON=python   # ... and so on per library
```

CMake (MinGW or MSVC) from the repo root:

```sh
cmake -S . -B build -G "MinGW Makefiles"   # or Visual Studio generator
cmake --build build --config Release
ctest --test-dir build -C Release
```

MSVC caveats: its OpenMP is 2.0 only (the pragmas used here are
2.0-compatible: `parallel for`/`schedule(dynamic)`/`num_threads`/
`if`/`reduction`-free loops), fast-math maps to `/fp:fast` on the
same two batch files, and there is no VLA/POSIX-header use — but
`libquant/src/fourier.c` includes `<complex.h>`, which MSVC lacks,
and the batch files use C99 `restrict`, so MSVC is expected to fail
on libquant (and possibly the batch files) until those are ported;
MinGW is the supported Windows route. Python/ctypes: the bindings
search `.dll`/`.so`/`.dylib` and call `os.add_dll_directory` on the
DLL's folder; an OpenMP build also needs `libgomp-1.dll` findable —
copy it next to the library DLL, put the MSYS2 `mingw64\bin` (or
`ucrt64\bin`) on `PATH`, or build `OPENMP=0` / `-DCML_OPENMP=OFF`
to drop the dependency.

## Evidence (one line each; details in library READMEs)

- **libbayes** — SBC chi-square 8.60 (df=9); wrong sampler scores
  608; PSIS-LOO −43.68 vs exact −43.72. Limits: no modelling
  language, ADVI bias, exact GP O(n³).
- **libml** — gradchecks ~1e-10; GBM leaf-wise 15 leaves R²=0.9825
  beats level-wise 48; ordered encoding 0.9701 vs 0.9249. Limits:
  CPU-only, no BLAS/GPU, UMAP skipped, distributed a non-goal.
- **librl** — all seeds: PPO CartPole 3/3, DQN 1/3; SAC within
  ~4% of analytic LQR optimum. Limits: single-env, fixed 2-layer MLP.
- **libquant** — put-call parity 1e-10; barrier in+out exact; SVI
  recovery RMSE 5.5e-17; COS vs analytic BS 4e-14. Limits:
  bar-based, textbook algo models, research only.
- **libts** — 95% interval coverage 0.943–0.951; ADF size 7.5% at
  nominal 5% (documented). Limits: no seasonal/multivariate.
- **libstats** — hand values to 1e-9–1e-12; Cox HR 2.057 (truth
  2.0); SciPy cross-check 6 decimals. Limits: right censoring only.
- **libplot** — 47 checks; KDE integral ≈ 1. Limits: static SVG,
  no PNG/date/twin axes.

Method: gradients vs finite differences, exact answers, SBC,
measured coverage, parameter recovery, all seeds, failures
documented. [Verification](docs/04-verification.md) ·
[libbayes tour](docs/02-libbayes-tour.md) ·
[libml tour](docs/03-libml-tour.md) · [Roadmap](ROADMAP.md)

## Benchmarks (dev VM, shared vCPU, 2027-01-01; re-run before quoting)

| Benchmark | Result |
|---|---|
| libml matmul 256² / 512² | 7.0 / 5.2 GFLOPS |
| libbayes NUTS 10-dim Gaussian | ~11,600 draws/sec |
| libquant backtest | ~36 M bars/sec |
| libquant Black-Scholes | ~10.6 M prices/sec |

Not a claim vs OpenBLAS/MKL (VM NumPy links reference BLAS).
Details: [benchmarks/README.md](benchmarks/README.md).

MIT license. Issues/PRs welcome: verified layers, documented
failures, no parity claims, CI green.

---

## 中文摘要

七個零依賴 C library（`libm`＋可選 OpenMP），Bayes 招牌：
NUTS/SBC/PSIS-LOO、ML/GBM、RL、量化期權與回測、時間序列、
生存分析、SVG 繪圖。Python 做膠水，C 做重運算；逐層用已知
答案驗證，限制老實寫明，唔聲稱同 Stan/sklearn/PyTorch 平起平坐。
多線程 dynamic scheduling 適應 P/E 混合核，結果同線程數無關
bitwise 一致；容器限 CPU 時 set `OMP_WAIT_POLICY=PASSIVE`。
