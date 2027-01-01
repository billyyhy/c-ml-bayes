# c-ml-bayes

[![CI](https://github.com/billyyhy/c-ml-bayes/actions/workflows/ci.yml/badge.svg)](https://github.com/billyyhy/c-ml-bayes/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Seven dependency-free C libraries for Bayesian inference, machine
learning, reinforcement learning, quantitative finance, time series,
survival/reliability analysis, and scientific plotting — built from
scratch, verified layer by layer against known answers, with Python
bindings where they earn their keep.

The name is the priority order: **Bayes first** — `libbayes` is a
complete Bayesian workflow, not just a sampler. Every library
depends only on `libm` plus optional OpenMP (`make OPENMP=0` for a
pure-libm build): no BLAS, no GPU, no build system beyond `make`. Run `make test` in any directory and the suite re-derives
the numbers quoted here.

**Architecture principle:** Python for daily operations and glue; C
for heavy compute. Profile before optimizing. **No claim of parity**
with scikit-learn, PyTorch, or Stan. The claim is narrower and
checkable: the algorithms here are implemented correctly, with the
evidence in the test suites, and their limits are written down.

It started from a measurement: scalar-autodiff HMC took 133 s in
Python, 0.325 s in C (~410×) — interpreter overhead per scalar op,
which bites where graphs are built op by op (MCMC, small models, RL
steps, backtests). Where C is the wrong tool (GPU-scale DL,
dataframes), use PyTorch/pandas and pass buffers to C.
See [docs/01-why-c.md](docs/01-why-c.md).

## The libraries

| Library | What it does | Python |
|---|---|---|
| [`libbayes/`](libbayes/) | **Bayesian inference (flagship).** Autodiff; NUTS/HMC, MH, slice, Gibbs; ADVI, Laplace, simplified Pathfinder; GLM / robust-t / state-space / GP / mixture models; PSIS-LOO, WAIC, PPC, E-BFMI; SBC harness; transforms, MVN/LKJ, R-hat/ESS; parallel chains/SBC (OpenMP) | Yes |
| [`libml/`](libml/) | Tensor autodiff; NN/conv/attention/RNN/LSTM/GRU/transformer; classical ML (SVM, GP, GMM, naive Bayes, LDA/QDA, DBSCAN, isolation forest, t-SNE, k-means, PCA); CART / random forest / histogram GBM (XGBoost/LightGBM/CatBoost-style, native NaN + categorical, GOSS, EFB, OpenMP); preprocessing, pipelines, hyperparameter search; serialization; ONNX export | Yes |
| [`librl/`](librl/) | Bandits, MDP dynamic programming, tabular TD, DQN/A2C/PPO, DDPG/TD3/SAC; gridworld, cliff walking, CartPole, Pendulum, LQR with analytic ground truth | Not yet |
| [`libquant/`](libquant/) | Vanilla + exotic options, SVI vol surface, Heston/Merton/VG, Fourier pricing (COS/Carr-Madan/Lewis); metrics; single/multi-asset no-lookahead backtest; mean-variance + risk parity; algo core (Almgren-Chriss, Avellaneda-Stoikov, Kelly, VaR/ES); parallel batch pricing/MC/sweep (OpenMP) | Yes |
| [`libts/`](libts/) | ACF/PACF, AR/ARMA, GARCH(1,1), Kalman filter/smoother, ADF test, forecasts with prediction intervals, block bootstrap (OpenMP) | Not yet |
| [`libstats/`](libstats/) | Kaplan–Meier + CIs, log-rank, Cox PH (Efron ties, Breslow baseline), Weibull/lognormal censored MLE, R(t)/h(t)/mean life, bootstrap SE/CI (OpenMP) | Not yet |
| [`libplot/`](libplot/) | SVG plotting: line/scatter/bar/diverging/histogram/KDE density/heatmap/error bars/CI bands/box; multi-panel, log axes, sequential + categorical journal palettes, direct labels | C API |

![Six-panel journal-style figure produced by libplot (NPG palette, panel headers, illustrative data)](libplot/examples/journal_panels.svg)

*Figure: `libplot` output — box, scatter, grouped bar, line,
diverging heatmap, and KDE density in one SVG (illustrative data).*

## Quickstart

Requirements: a C compiler and `make`; Python bindings need Python 3
with NumPy. Nothing else.

```sh
git clone https://github.com/billyyhy/c-ml-bayes.git
cd c-ml-bayes

# Order matters once: libml's Python tests load libbayes.so.
make -C libbayes test
make -C libquant test
make -C librl    test
make -C libts    test
make -C libstats test
make -C libplot  test
make -C libml    test
```

CI runs exactly these suites on every push. Makefiles default to
`-O3 -march=native`; for a portable build override `CFLAGS`, as CI
does: `make -C libbayes test CFLAGS="-O2 -Wall -Wextra -Iinclude"`.

Multithreading (OpenMP, on by default in libbayes/libml/libquant/
libts/libstats; `make OPENMP=0` after `make clean` for pure libm):
chains, SBC/bootstrap replications, forest trees, CV folds, batch
pricing, Monte Carlo blocks and parameter sweeps run in parallel
with per-unit seed splitting, so results are bitwise identical at
any thread count. Callback-based entry points stay single-threaded
by default (opt-in `_mt` variants require thread-safe callbacks).
On CPU-quota-limited containers set `OMP_WAIT_POLICY=PASSIVE` —
the default spin-wait can make parallel runs slower than serial.

Python example (build the shared library first — `make -C libbayes
test` does):

```python
import sys
sys.path.insert(0, "libbayes/python")
from bayes import nuts_sample

# Sample a 3-D standard normal: logpost(theta) -> (value, gradient)
res = nuts_sample(lambda th: (-0.5 * float(th @ th), -th), dim=3)
print("mean:", res["draws"].reshape(-1, 3).mean(axis=0))
print("R-hat:", res["rhat"], "ESS:", res["ess"],
      "divergences:", res["divergences"])
```

`libml`'s binding is scikit-learn-shaped (`fit` / `predict` /
`score`, NumPy in and out). Each library has its own README with
method notes, conventions, verification numbers, and limits.

## Libraries in brief

### libbayes — Bayesian inference (flagship)

Define a log-posterior (autodiff tape, analytic C, Python
callback, or a built-in batch model — logistic/linear/Poisson GLM,
hierarchical logistic — with data passed once and logpost+gradient
entirely in C, avoiding per-leapfrog callback overhead), sample or
approximate it, then check the fit. Inference:
NUTS (dual averaging, diagonal **or dense** mass), HMC, adaptive MH,
slice, Gibbs, ADVI (mean-field + full-rank), Laplace, **simplified**
Pathfinder (not Stan's). Building blocks: scalar autodiff,
constraint transforms with log Jacobians, MVN/LKJ, R-hat/ESS/E-BFMI.
Models: hierarchical logistic, GLMs, robust-t, state-space, exact
GP, mixture. Checking: predictive checks, PSIS-LOO, WAIC, SBC.

Evidence: gradients vs finite differences ~1e-10; **SBC of NUTS,
200 replications, chi-square 8.60 (df=9)** — and the harness scores
a deliberately wrong sampler at 608, so it can tell right from
wrong; PSIS-LOO −43.68 vs exact −43.72; dense mass raises min-ESS
137 → 686 on a correlated Gaussian where diagonal mass cannot;
Neal's funnel shows centered parameterisation biased, non-centered
recovered; ADVI mean-field variance underestimation matches theory
(sd 0.64 vs true 1.0 at rho=0.8, theory 0.6).

Limits: no modelling language (not a Stan replacement); ADVI bias
is real; PSIS tail fit uses PWM, so treat k near 0.7 conservatively;
GP is exact O(n³); mixture has label switching; ESS can exceed
sample size on antithetic chains and is not calibrated against
Stan. Details: [`libbayes/README.md`](libbayes/README.md),
[docs/02-libbayes-tour.md](docs/02-libbayes-tour.md).

### libml — machine learning

scikit-learn + PyTorch core toolset in pure C (double, CPU only):
tensor autodiff; NN/conv/attention/RNN/LSTM/GRU/transformer;
classical ML; histogram GBM (L1/L2/gamma, leaf-wise + oblivious,
DART, monotone constraints, ordered encoding, GOSS, EFB, OpenMP);
preprocessing, pipelines, CV/metrics, hyperparameter search;
serialization; ONNX export (GBM + MLP).

Evidence: gradchecks throughout (~1e-10); circles: logistic
0.600/AUC 0.558 vs random forest 0.946/0.995; histogram GBM
R²=0.990, leaf-wise 15 leaves beats level-wise 48; ordered encoding
R²=0.9701 vs native categorical 0.9249; GP 95% coverage 0.98;
Bayesian optimization 0.541 on Branin (optimum 0.398); 100k×20 GBM
fit 8.7 s (old engine) → 4.1 s (leaf-wise, multithread).

Limits: no GPU/mixed precision/BLAS; attention materialises T×T;
SVM binary-only; GP isotropic (no ARD); exact methods O(n²); UMAP
deliberately skipped; million-row GBM still slower than
XGBoost/LightGBM/CatBoost; distributed training is a deliberate
non-goal. Details: [`libml/README.md`](libml/README.md),
[docs/03-libml-tour.md](docs/03-libml-tour.md).

### librl — reinforcement learning

Bandits (UCB, Thompson), MDP dynamic programming, tabular TD
(Q-learning, SARSA, TD(λ)), DQN/A2C/PPO, and DDPG/TD3/SAC, on
gridworld, cliff walking, CartPole, Pendulum, and an LQR
environment with an analytic optimum. **All seeds reported:** PPO
solves CartPole 3/3, DQN 1/3 (classic seed instability, documented
not cherry-picked); SAC solves Pendulum 3/3 and lands within ~4%
of the analytic LQR optimum; Q-learning recovers the DP-optimal Q;
cliff walking reproduces the textbook SARSA > Q-learning online
result. Limits: single-environment (no parallel rollouts),
hyperparameter-sensitive continuous control, fixed 2-layer MLP.
Details: [`librl/README.md`](librl/README.md).

### libquant — quantitative finance

Black-Scholes + Greeks (incl. vanna/volga/charm) + implied vol
(error, not a plausible wrong number, when no solution exists);
exotic options (American binomial, barrier, Asian, lookback,
digital), SVI vol surface with arbitrage checks, Heston/Merton,
Dupire local vol; Fourier pricing for models with no closed form
(characteristic functions for BS/Heston little-trap/Merton/Variance
Gamma inverted by COS, Carr-Madan FFT and the Lewis integral,
cross-checking each other); Sharpe/Sortino/drawdown/Calmar metrics;
single/multi-asset backtest where lookahead is impossible by
construction (signal at close, execution at next open, costs +
slippage, full accounting), v2 engine with corporate actions
(split/dividend/delist), short borrow + margin/cash interest,
weight/gross/net/leverage/turnover caps, drawdown stop, vol
targeting, partial fills, per-asset spread, parameter sweep,
walk-forward with deflated Sharpe, libplot tearsheet; batch entry
points (precomputed target-weights matrix or built-in
equal-weight/momentum/mean-reversion strategies run wholly in C,
and vectorized Black-Scholes batch pricing) so Python callers pay
one boundary crossing per run, not per bar/strike;
mean-variance and risk parity; algo
core mathematics — TWAP/VWAP/POV, Almgren-Chriss optimal execution,
square-root impact, order-book analytics (microprice/OFI),
Avellaneda-Stoikov market making, Kelly, VaR/ES; Python binding.
Evidence: Hull textbook prices, put-call parity to 1e-10, barrier
in+out parity exact, SVI recovery RMSE 5.5e-17, Heston/Merton
degenerating to Black-Scholes, COS vs analytic Black-Scholes
4e-14 and Heston COS vs Fang-Oosterlee literature value,
Almgren-Chriss vs numerical
integration <1e-6, VaR/ES vs known normal values, multi-asset
accounting identity every bar.
Limits: bar-based; borrow/margin/delist models are simplified
(flat rates, next-open liquidation, open-price recovery);
continuous-monitoring exotics, Monte Carlo stderr excludes
discretisation bias, textbook algo models (no venue/latency/feed),
research only — not a production trading system.
Details: [`libquant/README.md`](libquant/README.md).

### libts — time series

ACF/PACF, AR/ARMA (CSS), GARCH(1,1) (Q)MLE, Kalman filter/smoother
+ variance MLE (local level/trend), ADF test, forecasts with
psi-weight prediction intervals. Evidence: ARMA/GARCH parameter
recovery; smoothed latent-state MSE 0.156 vs 1.016 raw; 95%
interval coverage measured at 0.943–0.951; ADF size 7.5% at nominal
5% — slight over-rejection, documented. Limits: no
seasonal/multivariate/exogenous models, Gaussian innovations, ARMA
is CSS not exact MLE, ADF critical values approximate.
Details: [`libts/README.md`](libts/README.md).

### libstats — survival & reliability

Right-censored failure-time analysis: Kaplan–Meier with
Greenwood/log-log CIs, log-rank test, Cox PH (Efron ties, Breslow
baseline, predicted survival), Weibull/lognormal censored MLE,
R(t)/h(t)/mean life. Evidence: 87 checks, hand-derived values
matched to 1e-9–1e-12, Cox HR 2.057 (truth 2.0) under heavy ties,
cross-checked against an independent SciPy implementation to 6
decimals, ASan+UBSan clean. Limits: right censoring only, no
competing risks or time-varying covariates, asymptotic SEs.
Details: [`libstats/README.md`](libstats/README.md).

### libplot — scientific plotting to SVG

Dependency-free SVG output that embeds directly in READMEs (see the
figure above). Line/scatter/grouped + diverging bar/histogram/KDE
density/heatmap (sequential + diverging with colour bar)/error
bars/CI bands/box plots; multi-panel grids with optional journal
panel headers; log axes; direct labels instead of legends. Two
palette families with a strict division: **sequential** 5-step
ramps (Blues default, plus three more) encode continuous magnitude
and stay black-and-white readable; **categorical** journal palettes
(eight 5-colour ggsci sets: NPG, BMJ, JAMA, Frontiers, Lancet
Oncology, NEJM, Science, JCO) distinguish unordered groups and
carry no ordering. Evidence: 47 checks (ticks, transforms, KDE
integral ≈ 1, XML well-formedness). Limits: static SVG, no PNG
(convert with `rsvg-convert`), system fonts, no date/twin axes.
Details: [`libplot/README.md`](libplot/README.md).

## Verification methodology

A fast library that is quietly wrong is worse than a slow correct
one — especially a sampler. Every layer was verified against ground
truth before being called done:

1. **Gradients vs finite differences** for every autodiff op and
   hand-written gradient (typical max error 1e-9–1e-10).
2. **Exact answers where they exist**: conjugate posteriors,
   analytic LQR optimum, Hull option prices, put-call parity,
   hand-computed KM/log-rank, exact LOO vs PSIS-LOO.
3. **Simulation-based calibration** for samplers — and the check
   must also *fail* a deliberately wrong sampler (chi-square 608).
4. **Jacobians vs numeric determinants** (simplex, LKJ) — the most
   common silent-error site in probabilistic programming.
5. **Measured coverage and parameter recovery**, not assumed:
   forecast intervals, GP intervals, GARCH/ARMA/Weibull/Cox recovery
   under censoring.
6. **All seeds reported** (PPO 3/3, DQN 1/3, bandits over 60 seeds,
   ADF size over 200). Cherry-picking would invalidate the numbers.
7. **Failures documented, not hidden**: greedy CART failing XOR at
   shallow depth, UCB1's textbook constant over-exploring, the
   undamped LQR that defeated all three continuous-control
   algorithms, ADVI variance underestimation matching theory.

Details: [docs/04-verification.md](docs/04-verification.md).

## Benchmarks

Recorded baseline, dev VM (shared vCPU, gcc `-O3 -march=native`),
2027-01-01; see [`benchmarks/README.md`](benchmarks/README.md) to
re-run.

| Benchmark | Result |
|---|---|
| libml matmul 256×256 / 512×512 | 7.0 / 5.2 GFLOPS |
| libbayes NUTS, 10-dim Gaussian | ~11,600 draws/sec |
| libquant backtest (SMA20) | ~36 M bars/sec |
| libquant Black-Scholes call | ~10.6 M prices/sec |

Caveats: matmul includes per-repetition graph allocation; the dev
VM's NumPy links reference BLAS, so this is **not** a claim against
OpenBLAS/MKL. Re-run on your machine before quoting.

## Tutorials, roadmap, contributing

- [Why C, and where Python still belongs](docs/01-why-c.md) ·
  [libbayes tour](docs/02-libbayes-tour.md) ·
  [libml tour](docs/03-libml-tour.md) ·
  [Verification methodology](docs/04-verification.md)
- Roadmap and candidates: [ROADMAP.md](ROADMAP.md)
- Issues/PRs welcome. House rules: one layer at a time, verified
  against known answers, failures documented, optimizations
  justified by measurement, no parity claims, CI green.

## License

MIT. See [LICENSE](LICENSE).

---

## 中文摘要

七個零依賴 C library（只用 `libm`，OpenMP 可選，`OPENMP=0` 純 libm），由零砌起、逐層用已知答案驗證：
Python 做日常運作同膠水，C 做重運算；先 profile 後優化；唔聲稱同
scikit-learn／PyTorch／Stan 平起平坐，邊界老實寫明。

- **libbayes（招牌）**：完整 Bayesian 工作流——autodiff、NUTS/HMC、
  MH、slice、Gibbs、ADVI、Laplace、簡化版 Pathfinder；模型庫
  （hierarchical logistic、GLM、robust-t、state-space、GP、mixture）；
  PSIS-LOO、WAIC、PPC、E-BFMI；通用 SBC 框架。驗證：NUTS SBC
  chi-square 8.60（df=9），錯誤 sampler 608 分辨到；PSIS-LOO 對
  exact −43.68 vs −43.72。
- **libml**：tensor autodiff、NN/conv/attention/RNN/LSTM/GRU/
  transformer、classical ML、histogram GBM（native NaN＋categorical、
  GOSS、EFB、OpenMP）、HPO（連 Bayesian optimization）、序列化、
  ONNX export、sklearn 風格 Python binding。限制：CPU-only、無
  BLAS/GPU、UMAP 跳過。
- **librl**：bandits、DP、tabular TD、DQN/A2C/PPO、DDPG/TD3/SAC。
  全部 seed 報告：PPO CartPole 3/3、DQN 1/3；SAC 喺解析 LQR
  最優約 4% 之內。
- **libquant**：vanilla＋exotic 期權（美式/障礙/亞式/lookback）、
  SVI vol surface、Heston/Merton、績效指標、單/多資產 next-bar
  回測、mean-variance＋risk parity、algo 核心（Almgren-Chriss、
  Avellaneda-Stoikov、Kelly、VaR/ES）、Python binding。限制：
  bar 級、教科書模型、研究用途唔係生產交易系統。
- **libts**：AR/ARMA、GARCH、Kalman、ADF、forecast interval
  （coverage 實測 0.943–0.951）。限制：無 seasonal/multivariate、
  Gaussian innovations。
- **libstats**：Kaplan–Meier、log-rank、Cox PH、Weibull/lognormal
  censored MLE。手算對到 1e-9–1e-12，SciPy cross-check 到小數後
  6 位。限制：right censoring only。
- **libplot**：零依賴 SVG 繪圖，sequential 色階＋八套 categorical
  期刊 palette（ggsci 公開色值）、KDE density、diverging heatmap、
  journal panel header、直接標籤。限制：靜態 SVG、無 PNG 輸出。

多線程：chains、SBC/bootstrap reps、forest、CV folds、batch 定價、
MC blocks、param sweep 並行，seed 分流令結果同線程數無關 bitwise
一致；callback 入口預設單線程。容器 CPU quota 受限時 set
`OMP_WAIT_POLICY=PASSIVE`。

驗證文化：gradient 對 finite difference、exact 對照、SBC、coverage
實測、參數回收、全部 seed 報告、失敗唔掩飾。CI 每次 push 跑晒七個
library 測試。MIT license，路線圖見 [ROADMAP.md](ROADMAP.md)。
