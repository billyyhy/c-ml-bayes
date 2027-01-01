# c-ml-bayes

[![CI](https://github.com/billyyhy/c-ml-bayes/actions/workflows/ci.yml/badge.svg)](https://github.com/billyyhy/c-ml-bayes/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Seven dependency-free C libraries — Bayesian inference first, then
ML, RL, quant finance, time series, survival analysis, plotting.
Only `libm` + optional OpenMP. Python for glue, C for heavy compute.
No parity claim vs Stan/scikit-learn/PyTorch; correctness evidence
and limits are in each library's README and test suite.
[Why C](docs/01-why-c.md).

| Library | Scope | Python |
|---|---|---|
| [`libbayes/`](libbayes/) | Autodiff; NUTS/HMC/MH/slice/Gibbs; ADVI/Laplace/Pathfinder; GLM/robust-t/state-space/GP/mixture; non-centered hierarchical templates; diagnostics/autotune; PSIS-LOO/WAIC/PPC; SBC | Yes |
| [`libml/`](libml/) | Tensor autodiff, NN/conv/attention/RNN/transformer; classical ML; histogram GBM (GOSS/EFB/ONNX); HPO | Yes |
| [`librl/`](librl/) | Bandits, DP, TD, DQN/A2C/PPO, DDPG/TD3/SAC | Yes |
| [`libquant/`](libquant/) | Options (exotic, SVI, Heston/Merton/VG, Fourier COS/Carr-Madan); no-lookahead backtest; algo core (Almgren-Chriss, Avellaneda-Stoikov, Kelly, VaR/ES) | Yes |
| [`libts/`](libts/) | AR/ARMA, GARCH, Kalman (robust t, differentiable), HMM, ADF, forecast intervals, block bootstrap | Yes |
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
hybrid CPUs. `OMP_SCHEDULE` does not override these explicit
schedules; control threads via `n_threads` / `OMP_NUM_THREADS`.
On CPU-quota-limited containers set `OMP_WAIT_POLICY=PASSIVE`.
Callback entry points stay single-threaded unless opted in (`_mt`).

```python
import sys; sys.path.insert(0, "libbayes/python")
from bayes import nuts_sample
res = nuts_sample(lambda th: (-0.5 * float(th @ th), -th), dim=3)
print(res["draws"].reshape(-1, 3).mean(axis=0), res["rhat"], res["ess"])
```

## Windows (untested)

**Not yet tested on Windows** — no Windows/MinGW machine in CI.
Recommended route: MSYS2/MinGW-w64 (GCC), which keeps `-fopenmp`
and the Makefiles working as on Linux:

```sh
# MSYS2 UCRT64 shell: pacman -S mingw-w64-ucrt-x86_64-gcc make python numpy
make -C libbayes test PYTHON=python   # .dll + .exe, no -lm
```

CMake (MinGW or MSVC) from the repo root:

```sh
cmake -S . -B build -G "MinGW Makefiles"
cmake --build build --config Release
ctest --test-dir build -C Release
```

MSVC caveats: OpenMP 2.0 only, and `libquant/src/fourier.c`
includes `<complex.h>`, which MSVC lacks — MinGW is the supported
Windows route. Python bindings search `.dll`/`.so`/`.dylib`; an
OpenMP build also needs `libgomp-1.dll` findable, or build
`OPENMP=0` to drop the dependency.

## Verification

Each library is checked against known answers, not just run:
gradients vs finite differences, exact/analytic solutions, SBC,
measured interval coverage, parameter recovery, all seeds
reported, failures documented. Details and limits are in each
library's README and test suite.

[Verification](docs/04-verification.md) ·
[libbayes tour](docs/02-libbayes-tour.md) ·
[libml tour](docs/03-libml-tour.md) · [Roadmap](ROADMAP.md)

MIT license. Issues/PRs welcome: verified layers, documented
failures, no parity claims, CI green.

---

## 中文摘要

七個零依賴 C library（`libm`＋可選 OpenMP），Bayes 招牌：
NUTS/SBC/PSIS-LOO、ML/GBM、RL、量化期權與回測、時間序列、
生存分析、SVG 繪圖。Python 做膠水，C 做重運算；逐層用已知
答案驗證，限制老實寫明，唔聲稱同 Stan/sklearn/PyTorch 平起平坐。
