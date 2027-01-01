# c-ml-bayes

[![CI](https://github.com/billyyhy/c-ml-bayes/actions/workflows/ci.yml/badge.svg)](https://github.com/billyyhy/c-ml-bayes/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Seven dependency-free C libraries for Bayesian inference, machine
learning, reinforcement learning, quantitative finance, time series,
survival/reliability analysis, and scientific plotting — built from
scratch, verified layer by layer against known answers, with Python
bindings where they earn their keep.

The name is the priority order: **Bayes first**. `libbayes` is the
flagship — a complete Bayesian workflow (autodiff, exact and
approximate inference, a model library, model checking, and
simulation-based calibration) rather than just a sampler. The other
six libraries exist because a research workflow needs them around it:
models to fit (`libml`), policies to learn (`librl`), markets to
backtest (`libquant`), series to forecast (`libts`), failure times to
analyse (`libstats`), and figures to publish (`libplot`).

Every library depends only on `libm`. No BLAS, no GPU, no package
manager, no build system beyond `make`. Clone it, run `make test` in
any directory, and the test suite re-derives the numbers quoted in
this README.

**Architecture principle:** Python for daily operations and glue; C
for heavy compute. Profile before optimizing. **No claim of parity**
with scikit-learn, PyTorch, or Stan — those are mature ecosystems
with hardware and kernel support this project deliberately does not
replicate. What this project does claim is narrower and checkable:
the algorithms implemented here are implemented correctly, with the
evidence in the test suites, and their limits are written down.

## Why this exists

The project started from a measured question: can the heavy compute
in a research workflow run in pure C, fast, without PyTorch /
scikit-learn / Stan? A scalar-autodiff HMC prototype in Python took
133 seconds for a 60-point, 3-parameter logistic regression. The same
algorithm in C took 0.325 seconds (~410×). That gap is not "C is
magic" — it is interpreter overhead per scalar operation, which bites
exactly where computation graphs are built operation by operation:
MCMC leapfrog steps, small-model training loops, environment steps
in RL, bar-by-bar backtests. Matrix-level work in NumPy/PyTorch
already runs compiled code; this project covers the other shape of
work.

The division of labour that follows:

- **Python**: daily operations, data wrangling, glue, pipeline
  orchestration. Fast to write, easy to change, not the bottleneck.
- **C**: autodiff, samplers, tree ensembles, tensor ops, backtests,
  environment stepping — the hot paths. Native compiled, zero
  dependencies beyond `libm`.
- **Profile before optimizing**: every optimization step was
  justified by a measurement. For example, a matmul benchmark showed
  the naive loop already reaching ~10 GFLOPS on the development VM
  in an early test, so cache blocking was deprioritised rather than
  added on speculation.

Where C is the wrong tool, this project says so: large-scale deep
learning on GPUs (hardware parallelism plus the
cuBLAS/cuDNN/FlashAttention kernel ecosystem), and dataframe
wrangling (dynamic types, strings, and missing values make
pandas-style APIs painful in C — use pandas, then pass numeric
buffers to C). See [docs/01-why-c.md](docs/01-why-c.md).

## The libraries

| Library | What it does | Python binding |
|---|---|---|
| [`libbayes/`](libbayes/) | **Bayesian inference (flagship).** Reverse-mode autodiff; NUTS/HMC, adaptive MH, slice, Gibbs; ADVI, Laplace, simplified Pathfinder; GLM / robust-t / state-space / GP / mixture model library; PSIS-LOO, WAIC, PPC, E-BFMI; generic SBC harness; constraint transforms, MVN/LKJ, R-hat/ESS | Yes (ctypes) |
| [`libml/`](libml/) | Tensor autodiff; NN / conv / attention / RNN / LSTM / GRU / transformer layers; classical ML (SVM, GP, GMM, naive Bayes, LDA/QDA, DBSCAN, isolation forest, t-SNE, k-means, PCA); CART / random forest / histogram GBM (XGBoost/LightGBM/CatBoost-style: L1/L2/gamma, leaf-wise + oblivious growth, DART, monotone constraints, ordered target encoding, GOSS, EFB, native NaN, OpenMP); preprocessing, pipelines, hyperparameter search incl. Bayesian optimization; model serialization; ONNX export (GBM TreeEnsemble + MLP) | Yes (ctypes, scikit-learn-style) |
| [`librl/`](librl/) | Reinforcement learning: bandits (UCB, Thompson), MDP dynamic programming, tabular TD (Q-learning, SARSA, TD(λ)), DQN / A2C / PPO, DDPG / TD3 / SAC; gridworld, cliff walking, CartPole, Pendulum, and an LQR environment with analytic ground truth | Not yet |
| [`libquant/`](libquant/) | Black-Scholes + Greeks + implied vol; performance metrics (Sharpe, Sortino, drawdown, Calmar); no-lookahead backtest engine (next-bar execution, costs/slippage); mean-variance + risk parity | Not yet |
| [`libts/`](libts/) | Univariate time series: ACF/PACF, AR/ARMA, GARCH(1,1), Kalman filter/smoother (local level/trend), ADF unit-root test, forecasts with prediction intervals | Not yet |
| [`libstats/`](libstats/) | Survival & reliability: Kaplan–Meier with Greenwood/log-log CIs, log-rank test, Cox PH (Efron ties, Breslow baseline), Weibull/lognormal censored MLE, R(t)/h(t)/mean life | Not yet |
| [`libplot/`](libplot/) | Dependency-free SVG plotting: line/scatter/bar/diverging/histogram/KDE density/heatmap (sequential + diverging)/error bars/CI bands/box plots; multi-panel with optional journal panel headers; log axes; sequential + categorical journal palettes; direct labels | Not yet (C API; SVG embeds anywhere) |

![Six-panel journal-style figure produced by libplot (NPG categorical palette, panel headers, illustrative data)](libplot/examples/journal_panels.svg)

*Figure: `libplot` output — box, scatter, grouped bar, line,
diverging heatmap, and KDE density panels in one SVG, generated by
`libplot/examples/examples.c` from illustrative data.*

## Quickstart

Requirements: a C compiler and `make`. Python bindings additionally
need Python 3 with NumPy. Nothing else.

```sh
git clone https://github.com/billyyhy/c-ml-bayes.git
cd c-ml-bayes

# Run every test suite. Order matters once: libml's Python tests
# load libbayes.so, which libbayes' make test builds.
make -C libbayes test    # autodiff, NUTS, SBC, transforms, MVN/LKJ, VI, checks
make -C libquant test    # options, metrics, backtest, portfolio
make -C librl    test    # bandits, DP, TD, DQN/A2C/PPO, DDPG/TD3/SAC
make -C libts    test    # ACF/ARMA, GARCH, Kalman, ADF, coverage
make -C libstats test    # KM, log-rank, Cox, Weibull/lognormal
make -C libplot  test    # SVG structure, ticks, scales, palettes, KDE
make -C libml    test    # tensor, classical, trees, deep layers, Python
```

CI runs exactly these suites on every push (see the badge above).
The full run takes a few minutes, most of it RL training tests.
Makefiles default to `-O3 -march=native`; CI overrides `CFLAGS`
with a portable `-O2` build, and you can do the same:

```sh
make -C libbayes test CFLAGS="-O2 -Wall -Wextra -Iinclude"
```

### Python: Bayesian inference with libbayes

Build the shared library first (`make -C libbayes test` does), then:

```python
import sys
sys.path.insert(0, "libbayes/python")
import numpy as np
from bayes import nuts_sample

# Sample a 3-D standard normal: logpost(theta) -> (value, gradient)
res = nuts_sample(lambda th: (-0.5 * float(th @ th), -th), dim=3)
print("posterior mean:", res["draws"].reshape(-1, 3).mean(axis=0))
print("R-hat:", res["rhat"], " ESS:", res["ess"],
      " divergences:", res["divergences"])
```

The callback runs once per leapfrog step, which is fine for
ledger-scale models (dim < ~50, thousands of draws). For heavy
models, write the log-posterior in C, or use a built-in model such
as `nuts_sample_hier_logistic`, whose analytic-gradient C logpost
avoids the callback entirely. Approximate inference and model
checking are bound too: `advi`, `laplace`, `pathfinder`,
`mh_sample`, `slice_sample`, `loo_psis`, `waic`.

### Python: machine learning with libml

```python
import sys
sys.path.insert(0, "libml/python")
from libml import RandomForestClassifier

clf = RandomForestClassifier(n_estimators=200).fit(X_train, y_train)
print("test accuracy:", clf.score(X_test, y_test),
      " out-of-bag:", clf.oob_score_)
```

The binding is scikit-learn-shaped (`fit` / `predict` /
`predict_proba` / `score`, NumPy in and out) and covers the
classical models, trees, histogram GBM, SVM, GP, GMM, naive Bayes,
LDA/QDA, DBSCAN, isolation forest, StandardScaler/PCA, CV, and
metrics.
Tensor/deep layers are C-only: per-op ctypes calls would be mostly
overhead, so the MLP is exposed as a single C-level `fit` instead.

### C: options pricing with libquant

```c
#include "quant.h"
#include <stdio.h>

int main(void) {
    /* Hull textbook example: S=42, K=40, T=0.5, r=10%, q=0, sigma=20% */
    double call = quant_bs_call(42, 40, 0.5, 0.10, 0, 0.20);
    QuantGreeks g;
    quant_bs_greeks(42, 40, 0.5, 0.10, 0, 0.20, 1, &g);
    double iv;
    quant_implied_vol(call, 42, 40, 0.5, 0.10, 0, 1, &iv);
    printf("call=%.4f delta=%.4f implied vol=%.4f\n", call, g.delta, iv);
    return 0;
}
/* call=4.7594 delta=0.7791 implied vol=0.2000 */
```

Compile against the static library:
`gcc -O3 -Ilibquant/include example.c libquant/libquant.a -lm`
(after `make -C libquant`). Each library follows the same pattern:
public header in `include/`, sources in `src/`, tests in `tests/`,
its own README with method notes and limits.

---

## libbayes — Bayesian inference (flagship)

A complete Bayesian workflow in pure C: define a log-posterior
(on the autodiff tape, analytically in C, or as a Python callback),
sample or approximate it, then check the fit. It is not a Stan
replacement — there is no modelling language — but every layer is
verified against exact answers or simulation-based calibration.

### Inference methods

| Method | Implementation | Notes |
|---|---|---|
| HMC | Leapfrog + Metropolis, divergence counting | Fixed step size; the verified baseline the rest builds on |
| NUTS | Hoffman & Gelman Algorithm 6, dual-averaging step-size adaptation, diagonal **or dense** mass matrix (Stan-style warmup windows, shrinkage + jitter fallback) | The default sampler |
| Adaptive MH | Haario covariance adaptation | For non-differentiable or awkward targets |
| Slice sampling | Coordinate-wise | Gradient-free |
| Gibbs | Normal-conjugate demonstration | Shows the pattern for conjugate blocks |
| ADVI | Mean-field and full-rank, reparameterization gradient + Adam | Fast approximation; bias documented below |
| Laplace | L-BFGS MAP + numeric Hessian | Exact on Gaussian targets (tested) |
| Pathfinder | **Simplified**: diagonal-Laplace ELBO evaluated along an L-BFGS path, best point kept | Not Stan's Pathfinder — no full inverse-Hessian path estimate, no importance resampling, single path |

### Building blocks

- **Scalar reverse-mode autodiff tape** (dynamically grown, stable
  `log1pexp`), with log densities for normal, Student-t,
  Bernoulli-logit, and Poisson-log as tape expressions.
- **Constraint transforms with log Jacobians**: positive (exp),
  bounded (logit), simplex (stick-breaking), and LKJ correlation
  via partial-correlation Cholesky parameterization.
- **Matrix layer**: Cholesky, triangular solves, MVN logpdf with
  analytic gradients.
- **Diagnostics**: R-hat, ESS (Geyer initial monotone sequence),
  posterior mean/sd, divergence report, E-BFMI.

### Model library

Ready-made log-posteriors with parameter-recovery tests:
hierarchical logistic regression (analytic gradient, non-centered
partial pooling), GLMs (logistic / Poisson / negative binomial),
robust Student-t regression, local-level state-space (Kalman),
exact GP regression (marginal likelihood; hyperparameters can be
sampled with NUTS), and a two-component normal mixture.

### Model checking

- Posterior and prior predictive checks (Bayesian p-values).
- **PSIS-LOO** with Pareto-k diagnostics, and **WAIC**.
- A **generic SBC harness**: supply a prior sampler, a data
  simulator, and a fit callback; it returns the rank-histogram
  chi-square. This is the tool that certifies a sampler, and it is
  itself tested (below).

### Verification evidence

- Gradients vs finite differences: max error 1.9e-10 (tape),
  2.4e-10 (MVN analytic gradients).
- Normal–normal conjugate posterior vs the exact solution;
  logistic-regression parameter recovery.
- **Simulation-based calibration of NUTS**: 200 replications, rank
  histogram chi-square 8.60 on 9 df. The generic SBC harness
  separately scores a correct sampler at chi-square 7.05 (df=9)
  and a deliberately shifted (+0.8) wrong sampler at 608 — it can
  tell right from wrong, which is the point.
- Transform Jacobians vs numeric determinants (simplex error
  < 1e-5; LKJ at n=3 matches).
- Correlated Gaussian stress test (10-dim, scale ratio 28×,
  corr 0.8): zero divergences; diagonal mass leaves min-ESS at 137
  (max R-hat 1.020) because it cannot fix correlation — dense mass
  raises min-ESS to 686 and R-hat to 1.004. Both numbers are in the
  tests, so the boundary is measured, not asserted.
- Neal's funnel: centered parameterization is biased
  (v mean 0.86, sd 2.56; truth 0/3), non-centered recovers it
  (−0.17, 3.04). Parameterization is a correctness issue, and the
  test suite demonstrates it.
- Hierarchical partial pooling (11 groups): group-level mean/scale
  recovered, small-n groups shrink in the correct direction.
- ADVI on a correlated Gaussian (rho=0.8): mean-field sd ≈ 0.64
  underestimates the true 1.0, close to the theoretical
  sqrt(1−rho²) = 0.6 — the expected mean-field bias, reproduced
  rather than hidden; full-rank recovers cov01 = 0.82 (truth 0.8).
  Laplace and simplified Pathfinder match the exact Gaussian
  solution.
- PSIS-LOO vs exact leave-one-out (normal-mean model):
  −43.68 vs −43.72, p_loo = 0.99 (truth 1), max Pareto k = 0.038.
- Robust-t regression under 5% outliers: coefficient error < 0.02.
  All model-library parameters recovered in simulation.

### Limits (honest)

- ADVI bias is real: mean-field underestimates variance, full-rank
  still assumes a Gaussian; neither suits multimodal or strongly
  skewed posteriors. The ELBO is a stochastic estimate — do not
  compare it naively across models.
- Pathfinder here is simplified; do not confuse it with Stan's.
- PSIS fits the generalized Pareto tail by probability-weighted
  moments (the reference implementation uses Zhang–Stephens), so
  interpret k near the 0.7 threshold conservatively; k > 0.7
  observations should be refit or moment-matched (not implemented).
- GP regression is exact O(n³) with no inducing-point
  approximation. The mixture model has label switching —
  post-process by ordering component means.
- Some model-library gradients use finite differences
  (negative-binomial, robust-t, state-space, GP, mixture), which
  is slow in high dimensions; GLM logistic/Poisson are analytic.
- ESS can exceed the total sample size on strongly antithetic
  chains (HMC oscillation). It has not been calibrated against
  Stan's ESS (no Stan on the dev machine), so exaggerated ESS
  values should not be quoted. Hierarchical funnels mix slowly
  even when correct (ESS ~100/2000 draws in the built-in model) —
  report ESS alongside every posterior mean.

Full method notes: [`libbayes/README.md`](libbayes/README.md) and
[docs/02-libbayes-tour.md](docs/02-libbayes-tour.md).

---

## libml — machine learning

The scikit-learn + PyTorch core toolset in pure C (double
precision, CPU only), with a scikit-learn-style Python binding. A
functional subset with a redesigned C API — not a parity rewrite.

**Tensor + autodiff.** Dense tensors (≤4 dims), NumPy-style
broadcasting, matmul, transpose, axis reductions (keepdim, negative
axes), exp/log/sqrt/pow with two-sided broadcast gradients,
gather/scatter-add (repeated-index gradients accumulate),
activations, fused softmax cross-entropy, MSE. Reverse-mode
autodiff at matrix-op granularity with arena-managed graph memory.

**Neural networks.** Linear, conv2d (direct convolution),
max/avg pooling, embedding (sparse gradients), layernorm,
batchnorm (train/eval, running stats), dropout (seed-reproducible),
scaled dot-product and multi-head causal attention, sinusoidal
positional encoding, RNN/LSTM/GRU (BPTT via autodiff unroll),
pre-norm transformer encoder block, SGD+momentum, Adam, and model
serialization (versioned binary format; load validates fully before
writing; round-trip is bit-identical).

**Classical ML.** StandardScaler, train/test split, linear/ridge
(closed form), logistic regression, k-means (k-means++), PCA
(Jacobi eigendecomposition), SVM (simplified Platt SMO,
linear/RBF, binary), GP regression (marginal-likelihood
hyperparameters, predictive variance), GMM (full-covariance EM),
naive Bayes (Gaussian/multinomial), LDA/QDA, DBSCAN, isolation
forest, t-SNE (exact O(n²)).

**Trees.** CART exact-split trees, random forest (bootstrap, OOB
score), gradient boosting (regression + binary log-loss, Newton
leaf values), and a histogram GBM engine upgraded to
XGBoost/LightGBM/CatBoost-style features (≤256 quantile bins,
multiclass softmax, **native NaN direction learning** — no
imputation needed — native categorical one-vs-rest splits up to 128
codes or CatBoost ordered target encoding, L1/L2/gamma/
min_child_weight/max_delta_step regularisation, row + column
subsampling, level-wise and leaf-wise growth, oblivious trees,
DART dropout, monotone constraints, histogram subtraction,
OpenMP multithreading with thread-count-independent results,
early stopping truncated to the best round, impurity +
permutation feature importance).

**Engineering.** Imputer (mean/median), MinMaxScaler,
one-hot/ordinal encoders, pipelines, KFold/stratified CV,
precision/recall/F1/ROC-AUC (rank-based, tie-corrected)/log loss,
grid and random search, and Bayesian optimization (GP + expected
improvement).

**Verification evidence.** Gradients vs finite differences
throughout (tensor composite 1.2e-10; conv 7.1e-10; embedding
6.2e-10; layernorm 1.5e-9; causal attention 1.6e-10; RNN/LSTM/GRU
~1e-10; new tensor ops 76 checks, max 1.8e-8). XOR MLP accuracy
1.00; OLS recovers true coefficients (2, −3, 0.5) with R²=0.99999;
circles data: logistic 0.600/AUC 0.558 vs random forest
0.946/AUC 0.995 with OOB 0.961 tracking test; RF 5-fold CV mean
0.959; GBM R²=0.974, AUC 0.993; histogram GBM R²=0.990, 3-class
accuracy 0.987, NaN-bearing data 0.886 (chance 0.5), categorical
1.0, early stopping at round 19/500; leaf-wise 15 leaves R²=0.9825
beats level-wise depth-6 (48 leaves) 0.9814; ordered target
encoding R²=0.9701 vs native categorical 0.9249 (40 categories,
leakage-free by construction and exact-value tested); monotone
constraint exactly non-decreasing on a dense grid; DART at lr=1
R²=0.9787 (at lr=0.1 it underfits, R²=0.67 — dropout replaces
shrinkage); 100k×20 benchmark fit 8.7s (old engine) → 6.4s
level-wise / 5.2s leaf-wise single-thread, 4.8s/4.1s multithread
with OMP_WAIT_POLICY=PASSIVE (default spin-wait is slower than
one thread on CPU-quota-limited containers — documented); CNN shape classification test
accuracy 1.000; tiny transformer next-token loss 2.214 → 0.142
(random 2.079); LSTM delayed-memory accuracy 1.000; SVM XOR/circles
1.0; GP 95% interval coverage 0.98; GMM means within 0.018; QDA
0.917 vs LDA 0.580 on unequal-covariance data (the expected
ordering); DBSCAN moons purity 1.0; Bayesian optimization finds
0.541 on Branin (global optimum 0.398; 8/8 seeds < 1.0). Python
binding: 25 tests including an end-to-end libml→libbayes pipeline
(random-forest out-of-fold confidence, AUC 0.778, calibrated by
hierarchical logistic NUTS — with an honest warning that the
3-group funnel mixes poorly, R-hat 1.27, ESS 61).

**Limits (honest).** Double precision and CPU only; no GPU, no
mixed precision (no benefit in a double-only CPU design), no BLAS
(matmul is a naive triple loop — large matrices will be much slower
than PyTorch); multithreading only in the histogram GBM (OpenMP,
can be compiled out). No slicing/views (reshape/permute
copy), no concat op yet (RNN output assembly is O(T²) as a
consequence), no sparse tensors, no higher-order gradients, graph
rebuilt each iteration. Attention materialises T×T scores (no
flash); conv is direct (no im2col/GEMM). SVM is binary-only; GP has
a single isotropic lengthscale (no ARD); SVM/GP/t-SNE/DBSCAN are
exact O(n²). UMAP is deliberately skipped (large engineering cost,
weak verification baseline; t-SNE covers small-data visualisation).
The histogram GBM still loses to XGBoost/LightGBM/CatBoost on
million-row data and lacks GPU training, interaction constraints,
custom objectives, and sample weights; distributed training is a
deliberate non-goal at single-machine scale, and ONNX export covers
the GBM (TreeEnsemble) and MLP only, not EFB/ordered-encoding
models (full gap table in libml/README.md). Known failure kept in the tests:
greedy CART splits fail on XOR quadrants at depth 4 (0.725) and
only learn it at depth 6.

Full notes: [`libml/README.md`](libml/README.md) and
[docs/03-libml-tour.md](docs/03-libml-tour.md).

---

## librl — reinforcement learning

The main RL families in pure C, each checked against analytic
ground truth or a classic benchmark with **all seeds reported**.

**Bandits.** Epsilon-greedy, UCB1 (configurable exploration
coefficient — the textbook sqrt(2) over-explores badly at small
reward gaps, measured and documented), Thompson sampling (Beta
posterior), softmax; cumulative-regret tracking.

**Dynamic programming + tabular TD.** Finite MDPs with iterative
and exact (linear-solve) policy evaluation, policy iteration, value
iteration, Bellman residual; Q-learning, SARSA, Expected SARSA,
SARSA(λ) with accumulating traces, TD(0)/n-step/TD(λ) prediction.
Environments (gridworld with slip and walls, Sutton & Barto cliff
walking, chain MDP) exist both as tabular envs and as MDPs, so DP
provides the ground truth the TD methods must recover.

**Deep RL.** DQN (replay buffer, hard/soft target network, Huber
loss, Double DQN switch), A2C (GAE, entropy bonus), PPO (clipped
surrogate, GAE, multi-epoch minibatches, advantage normalisation,
LR annealing, approx-KL and clip-fraction monitoring) on CartPole
and one-hot gridworld. Function approximation is a small internal
MLP with manual backprop — deliberately not linked against libml,
whose tensor API at the time lacked exp/log/gather for PPO's
log-prob losses; ~200 lines buys exact gradient control and keeps
librl dependency-free. (libml has since gained those ops; the
trade-off is documented in the README.)

**Continuous control.** DDPG, TD3 (twin critics, delayed policy
updates, target smoothing), SAC (squashed-Gaussian actor,
reparameterization, twin Q, fixed or auto-tuned entropy
temperature) on Pendulum and a damped LQR double integrator whose
optimal policy is solved analytically via the discrete algebraic
Riccati equation.

**Verification evidence.** Bandit regret over 60 seeds × 2000 pulls:
Thompson 16.0, UCB 18.4, softmax 98.4, epsilon-greedy 115.9 — the
theoretical ordering. Value iteration matches the analytic
solution exactly (V=20); policy iteration = value iteration to
4e-14; Q-learning recovers the DP-optimal Q (max error < 0.001,
greedy action optimal in 15/15 states). Cliff walking reproduces
the textbook result: SARSA online return −28.9 beats Q-learning
−50.2. CartPole (solved = eval ≥ 195/100 episodes, 3 seeds each,
all reported): **PPO solves 3/3** (200.0 / 200.0 / 198.2);
**DQN solves 1/3** (107.7 / 200.0 / 98.1) — classic DQN seed
instability that soft targets, lower LR, and longer training did
not reliably fix, reported rather than cherry-picked. A2C reaches
the optimal gridworld path. SAC solves Pendulum 3/3 seeds
(−153 / −137 / −146 vs random −1257) and lands within ~4% of the
analytic LQR optimum (−5.32 / −5.26 vs −5.14); TD3/DDPG stabilise
but do not match SAC there. Actor gradients vs finite differences
< 1e-6. Honest failure kept on record: an undamped LQR variant
defeated all three continuous-control algorithms (best ≈ −22 vs
optimum −9.1, some runs diverged) — unbounded quadratic cost plus
bootstrapping is genuinely hard at this scale; the shipped damped
configuration is the verified one.

**Limits (honest).** Single-environment throughout (no
parallel/vectorised rollouts), seed variance is real (see DQN),
continuous control is hyperparameter-sensitive (the configs in the
tests are the verified ones) and sample-inefficient by modern
standards (no n-step returns, prioritised replay, or
update-to-data ratio > 1). Fixed 2-hidden-layer ReLU MLP; no
CNN/attention encoders. Tabular methods scale as |S|×|A|.
RL on non-stationary real systems (e.g. markets) violates the MDP
assumptions — research use only, no live-trading claims.

Full notes: [`librl/README.md`](librl/README.md).

---

## libquant — quantitative finance

Options pricing, performance metrics, a backtest engine designed so
lookahead is impossible by construction, and portfolio
optimisation. Research tooling: backtest results are not
live-trading evidence.

**Options.** Black-Scholes call/put with continuous dividend yield,
all five Greeks, implied volatility via Newton with bisection
fallback and arbitrage-bound checking (returns an error when no
solution exists instead of a plausible wrong number).

**Metrics.** Annualised return/volatility, Sharpe, Sortino, max
drawdown with duration, Calmar, hit rate, turnover.

**Backtest.** Single-asset OHLCV bars; the strategy callback
returns a target position at each close and execution happens at
the **next bar's open**, with transaction costs and adverse
slippage in bps, cash/position accounting, equity curve, and trade
log.

**Portfolio.** Sample covariance, diagonal shrinkage
(off-diagonals scaled by 1−alpha; a simplification, not full
Ledoit–Wolf intensity estimation), mean-variance via the KKT system
(equality constraint only), risk parity by multiplicative iteration
(equal risk contributions, long-only).

**Verification evidence.** Hull textbook values (call 4.7594, put
0.8086); put-call parity to 1e-10; Greeks vs finite differences;
implied-vol recovery; hand-computed metrics; exact cost/slippage
arithmetic and the accounting identity; a no-lookahead test proving
mutating future bars cannot change earlier trades; mean-variance vs
the analytic 2-asset solution; risk parity vs inverse-vol weights.

**Limits (honest).** Single-asset, bar-based (no tick/intraday
queue simulation), fractional shares. No corporate actions (adjust
splits/dividends in the input), no margin interest, no short borrow
cost or locate constraints, no partial fills or market impact
beyond flat slippage bps. Mean-variance has no inequality
constraints (weights can go negative/leveraged) and the shrinkage
intensity is user-supplied. European options only; no American
exercise, no vol surface. Python binding is planned, not present.

Full notes: [`libquant/README.md`](libquant/README.md).

---

## libts — time series

Univariate time series in pure C: ACF/PACF (Durbin–Levinson),
AR(p) by Yule–Walker or OLS, ARMA(p,q) by conditional least squares
(hand-written Nelder–Mead, multi-start, root-modulus penalties for
stationarity/invertibility), GARCH(1,1) Gaussian (Q)MLE on
transformed parameters, Kalman filter + RTS smoother + variance MLE
for local-level and local-linear-trend state-space models, ADF
unit-root test (AIC lag selection), and forecasts with psi-weight
prediction intervals. Models are plain structs; the caller owns all
buffers.

**Verification evidence** (fixed-seed simulation, numbers from the
test run): ACF/PACF vs theory at n=20000; AR(2) recovery
(0.494, 0.302) for truth (0.5, 0.3); ARMA(1,1) φ̂=0.621, θ̂=0.377
for truth (0.6, 0.4); GARCH recovery α̂=0.100, β̂=0.831 for truth
(0.10, 0.85), with log-likelihood at the estimate above the truth
as it should be; Kalman local-level latent-state MSE: raw
observations 1.016, filtered 0.264, smoothed 0.156; ADF rejects a
stationary AR(1) 200/200 and a random walk 15/200 = 7.5% at nominal
5% — slight over-rejection, consistent with approximate critical
values plus lag selection, and documented as such; 95%
forecast-interval coverage 0.943–0.951 across AR and Kalman
settings, including with estimated parameters.

**Limits (honest).** No seasonal ARIMA, no multivariate models
(VAR/VECM/cointegration), no exogenous regressors, no
missing-data handling in the Kalman filter, no structural breaks.
Gaussian innovations throughout (GARCH is QMLE; no Student-t
GARCH, no robust standard errors). ARMA is CSS, not exact MLE —
less efficient near MA unit roots or in short samples, and
Nelder–Mead can stall for p+q ≳ 6. GARCH excludes the boundary
(α+β ≤ 0.999, so IGARCH is approached, never reached) and is
(1,1)-only with constant mean. Kalman initialisation is
diffuse-style (P₀ = 1e7·I), not an exact diffuse filter; variance
MLE can pile up at σ²_η ≈ 0 under weak identification. ADF
critical values are MacKinnon-style approximations (±~0.02), not
the 2010 response surface — decide on stat vs crit, not the crude
interpolated p-value. Forecast intervals ignore parameter
uncertainty (plug-in); the coverage tests quantify the effect
rather than assuming it away.

Full notes: [`libts/README.md`](libts/README.md).

---

## libstats — survival & reliability

Failure-time / time-to-event analysis under **right censoring** in
pure C: Kaplan–Meier product-limit estimator with Greenwood
variance and log-log confidence intervals (always inside [0, 1]),
median survival, restricted mean survival time; two-group log-rank
test (hypergeometric variance, hand-written regularised incomplete
gamma for the chi-square p-value); Cox proportional hazards by
Newton–Raphson with step-halving, **Efron** tie handling,
observed-information standard errors, hazard ratios, Wald tests,
**Breslow** baseline cumulative hazard, and predicted survival
S(t | x); Weibull and lognormal maximum likelihood under censoring
(hand-written BFGS, analytic gradients, delta-method SEs, AIC);
reliability R(t), hazard h(t), and mean life for both
distributions. All fits return a status code and zero the result on
error — no silent garbage.

**Verification evidence.** 87 checks: hand-derived Kaplan–Meier /
Greenwood / log-log CI and log-rank values matched to 1e-9–1e-12;
Weibull shape recovery k=1.477 (truth 1.5) under ~30% censoring;
Cox hazard ratio 2.057 (truth 2.0), including a heavily tied
integer-time version exercising the Efron path; Breslow baseline
recovery; error cases. During development, Cox/Weibull/lognormal
estimates and SEs were cross-checked against an independent SciPy
implementation on the same tied data, agreeing to 6 decimal places,
and the suite is clean under ASan+UBSan.

**Limits (honest).** Right censoring only — no left truncation,
interval censoring, or competing risks. Cox: no time-varying
covariates, strata, frailty, or penalisation; the
proportional-hazards assumption is not checked for you; separated
data (monotone likelihood) returns a no-convergence status rather
than a meaningless huge estimate. Log-rank is the standard
unweighted two-group test only. Parametric fits are Weibull and
lognormal only, without covariates (no AFT regression); times must
be strictly positive. Standard errors are asymptotic — with small
samples or heavy censoring, treat intervals as approximate. Note
also that mean life is MTTF for a non-repairable item; calling it
MTBF additionally assumes as-good-as-new repair. The library
computes the mean either way; the interpretation is yours.

Full notes: [`libstats/README.md`](libstats/README.md).

---

## libplot — scientific plotting to SVG

Dependency-free C plotting to **SVG**: vector output that embeds
directly in GitHub READMEs (like the figure at the top of this
file), scales without rasterising, and needs nothing beyond `libm`.

**Chart types.** Line (multi-series), scatter, grouped bar,
diverging bar, histogram, KDE density (Gaussian kernel, Silverman
bandwidth, translucent overlapping groups), heatmap (sequential
with cell values, or diverging blue/teal–white–red with colour bar
for signed values), error bars, CI bands, box plots (1.5 IQR
whiskers, outlier dots). Multi-panel grids with automatic
lettering, linear and log10 axes, nice-number tick selection,
autoscaling with manual override.

**Style system.** White background, bold titles, direct labels
instead of legends (legend optional), minimal axes, thin gridlines.
Two palette families with a strict division of labour:

- **Sequential** 5-step ramps encode continuous magnitude
  (heatmaps, ranked values) and stay readable in black-and-white:
  Blues (default) `#08306B #2171B5 #6BAED6 #C6DBEF #F7FBFF`,
  plus indigo–rose, teal–gold, and purple–pink–green. Series also
  differ by line width and dash pattern, so identity never rests on
  colour alone.
- **Categorical** journal palettes distinguish unordered groups and
  carry no ordering: eight 5-colour sets from the public ggsci
  journal palette values — NPG, BMJ, JAMA, Frontiers, Lancet
  Oncology, NEJM, Science (AAAS), JCO. Do not encode magnitude with
  categorical hues.

Optional journal panel headers (pale header bar, circular letter
badge, bold title) reproduce the multi-panel journal-figure layout;
the default remains minimal `a · title` lettering.

![Equity curve with CI band and drawdown panel, produced by libplot](libplot/examples/equity_curve.svg)

*Figure: two-panel `libplot` output (equity curve with CI band,
drawdown below), illustrative data. More examples:
[`sector_diverging.svg`](libplot/examples/sector_diverging.svg),
[`correlation_heatmap.svg`](libplot/examples/correlation_heatmap.svg),
[`journal_panels.svg`](libplot/examples/journal_panels.svg).*

**Verification evidence.** 47 checks: tick-selection algorithm
(step size, zero crossing, degenerate ranges), coordinate
transforms vs known values, log-decade mapping, XML escaping,
panel lettering/headers, direct labels, KDE integral ≈ 1 and peak
location, and element counts; example SVGs validated as
well-formed XML with a parser. No pixel-level visual check is
claimed — there is no SVG renderer on the dev machine, so structure
and coordinates are what the tests certify.

**Limits (honest).** Static SVG only, no interactivity. No PNG
output (convert with `rsvg-convert`, Inkscape, or a headless
browser). Fonts are system fonts with approximated text metrics, so
very long direct labels can overflow the right margin. No date
axis, twin axes, contour/3D, notches, or violin plots. Categorical
colours are not guaranteed distinguishable in black-and-white
print; direct labels and line styles carry identity.

Full notes: [`libplot/README.md`](libplot/README.md).

---

## Verification methodology

A fast library that is quietly wrong is worse than a slow correct
one — especially a sampler, whose output looks plausible even when
biased. Every layer here was verified against ground truth before
being called done:

1. **Gradients vs finite differences** for every autodiff op and
   hand-written gradient (composite functions, conv, embedding with
   repeated indices, layernorm, causal attention, MVN, SAC/DDPG
   actors). Typical max error 1e-9–1e-10.
2. **Exact answers where they exist**: conjugate posteriors,
   analytic LQR optimum via the Riccati equation, Hull textbook
   option prices, put-call parity, hand-computed Kaplan–Meier and
   log-rank statistics, analytic 2-asset portfolio solution,
   exact leave-one-out vs PSIS-LOO.
3. **Simulation-based calibration** for samplers: simulate
   parameters from the prior, data from the model, fit, and check
   the rank of the true parameter among posterior draws is uniform.
   NUTS: 200 replications, chi-square 8.60 (df=9). The SBC harness
   must also *fail* a deliberately wrong sampler (chi-square 608)
   — a check that cannot fail is not a check.
4. **Jacobians vs numeric determinants** for constraint transforms
   (simplex, LKJ) — the most common silent-error site in
   probabilistic programming.
5. **Estimator theory**: ESS vs iid/AR(1) theory; ACF/PACF vs
   theoretical values; forecast-interval coverage measured over
   thousands of replications (0.943–0.951 at nominal 95%), not
   assumed.
6. **Parameter recovery** on synthetic data throughout: GLM/GP/
   mixture coefficients, GARCH and ARMA parameters, Weibull shape
   and Cox hazard ratios under censoring, hierarchical shrinkage
   direction, funnel parameterisation contrast.
7. **All seeds reported.** Stochastic benchmarks state the seed
   count and every outcome: PPO 3/3 and DQN 1/3 on CartPole, SAC
   3/3 on Pendulum, bandit regret over 60 seeds, ADF size over 200
   seeds. Cherry-picking a seed would invalidate the comparison
   the numbers exist to make.
8. **Failures documented, not hidden.** Each README keeps its
   failures on the record: greedy CART splits failing on XOR at
   shallow depth; diagonal mass matrix limits; ESS exceeding
   sample size under antithetic oscillation; UCB1's textbook
   constant over-exploring; DQN seed instability; the undamped LQR
   that defeated all three continuous-control algorithms; ADF
   slight over-rejection; ADVI variance underestimation matching
   theory. A documented failure is evidence the surrounding numbers
   were measured the same way.

Details: [docs/04-verification.md](docs/04-verification.md).

## Benchmarks

Quick single-thread benchmarks (<2 s total). Build the static
libraries first, then run `benchmarks/bench`
(see [`benchmarks/README.md`](benchmarks/README.md)).

Recorded baseline, dev VM (shared vCPU, gcc `-O3 -march=native`),
2027-01-01:

| Benchmark | Result |
|---|---|
| libml matmul 256×256 | 7.0 GFLOPS |
| libml matmul 512×512 | 5.2 GFLOPS |
| libbayes NUTS, 10-dim Gaussian | ~11,600 draws/sec (4 chains × 1000) |
| libquant backtest (SMA20) | ~36 M bars/sec |
| libquant Black-Scholes call | ~10.6 M prices/sec |

Caveats, stated plainly: matmul numbers include per-repetition
graph/context allocation (the autodiff arena), so they understate
raw kernel throughput; the dev VM's NumPy links reference BLAS
(~3 GFLOPS), so these numbers are **not** a claim against
OpenBLAS/MKL on real hardware. Re-run on your machine before
quoting.

## Tutorials

- [Why C, and where Python still belongs](docs/01-why-c.md)
- [libbayes tour: autodiff → NUTS → diagnostics](docs/02-libbayes-tour.md)
- [libml tour: tensors, classical ML, trees, deep layers](docs/03-libml-tour.md)
- [Verification methodology](docs/04-verification.md)

Each library's own README is the detailed reference: method
choices, conventions, verification numbers, and limits.

## Roadmap

Done, planned candidates, and project principles live in
[ROADMAP.md](ROADMAP.md). Current candidates, by need: Python
bindings for libquant/librl/libts/libstats; libml concat/slice ops,
UMAP, SVM multiclass, GP ARD; libbayes GP inducing-point
approximation, moment-matching LOO, full Stan-style Pathfinder, ESS
calibration against Stan; an examples gallery with checked output.

## Contributing and use

Issues and pull requests are welcome. The house rules are the
project principles: one layer at a time, verified against known
answers before it is called done; failures and limits documented,
not hidden; every optimization justified by a measurement; no
parity claims with scikit-learn / PyTorch / Stan. New algorithms
should arrive with a ground-truth test (exact answer, parameter
recovery, coverage, or SBC) and all seeds reported. CI must pass:
it builds and runs all seven test suites on every push.

Use it as you like under the MIT license — research, teaching,
embedding the C sources in your own project, or reading the
implementations as worked examples of how these algorithms fit
together without a framework in between.

## License

MIT. See [LICENSE](LICENSE).

---

## 中文摘要

七個零依賴 C library（只用 `libm`），由零砌起、逐層用已知答案驗證，
俾研究工作流用：Python 做日常運作同膠水，C 做重運算；先 profile
後優化；唔聲稱同 scikit-learn／PyTorch／Stan 平起平坐，邊界老實寫明。

- **libbayes（招牌）**：完整 Bayesian 工作流——reverse-mode autodiff、
  NUTS/HMC、adaptive MH、slice、Gibbs、ADVI、Laplace、簡化版
  Pathfinder；模型庫（hierarchical logistic、GLM、robust-t、
  state-space、GP、mixture）；模型檢查（PSIS-LOO、WAIC、PPC、
  E-BFMI）；通用 SBC 校準框架；約束變換、MVN/LKJ、R-hat/ESS。
  驗證：NUTS SBC 200 次 chi-square 8.60（df=9），錯誤 sampler
  chi-square 608 分辨到；PSIS-LOO 對 exact LOO −43.68 vs −43.72；
  dense mass 將相關 Gaussian min-ESS 由 137 升到 686。
- **libml**：tensor autodiff、NN/conv/attention/RNN/LSTM/GRU/
  transformer、classical ML（SVM、GP、GMM、naive Bayes、LDA/QDA、
  DBSCAN、isolation forest、t-SNE、k-means、PCA）、CART／random
  forest／histogram GBM（native NaN＋categorical、多分類、early
  stopping、feature importance）、preprocessing／pipeline、
  hyperparameter search（連 Bayesian optimization）、模型序列化、
  sklearn 風格 Python binding。限制：double-only、CPU-only、無
  BLAS/GPU、exact 方法 O(n²)、UMAP 跳過。
- **librl**：bandits（UCB、Thompson）、MDP dynamic programming、
  tabular TD（Q-learning、SARSA、TD(λ)）、DQN/A2C/PPO、
  DDPG/TD3/SAC；gridworld、cliff walking、CartPole、Pendulum、
  LQR（解析最優解做 ground truth）。全部 seed 報告：PPO CartPole
  3/3 solved、DQN 1/3（seed 不穩定，老實記錄）；SAC 成本喺解析
  LQR 最優約 4% 之內。
- **libquant**：Black-Scholes＋Greeks＋implied vol、績效指標、
  next-bar 成交回測引擎（lookahead 設計上不可能、成本＋滑點）、
  mean-variance＋risk parity。限制：單資產、bar 級、無 corporate
  actions／margin／借貨成本、歐式期權 only。
- **libts**：ACF/PACF、AR/ARMA、GARCH(1,1)、Kalman filter/smoother、
  ADF 檢定、forecast interval（coverage 實測 0.943–0.951）。
  限制：無 seasonal/multivariate、Gaussian innovations、ARMA 係
  CSS 唔係 exact MLE、ADF critical value 係近似。
- **libstats**：Kaplan–Meier（Greenwood＋log-log CI）、log-rank、
  Cox PH（Efron ties、Breslow baseline）、Weibull/lognormal
  censored MLE、R(t)/h(t)/mean life。手算對到 1e-9–1e-12，
  SciPy 獨立實作 cross-check 到小數後 6 位。限制：right censoring
  only、無 competing risks／time-varying covariates。
- **libplot**：零依賴 SVG 繪圖——line/scatter/bar/diverging/
  histogram/KDE density/heatmap（sequential＋diverging）/error
  bar/CI band/box、多 panel（可選 journal panel header）、log 軸、
  sequential 色階＋八套 categorical 期刊 palette（NPG、BMJ、JAMA、
  Frontiers、Lancet、NEJM、Science、JCO，ggsci 公開色值）、直接
  標籤。限制：靜態 SVG、無 PNG 輸出、字體靠系統。

驗證文化：gradient 對 finite difference、exact 答案對照、SBC、
Jacobian 對 numeric determinant、coverage 實測、參數回收、全部
seed 報告、失敗記錄唔掩飾。CI 每次 push 跑晒七個 library 測試。
MIT license，詳見 [LICENSE](LICENSE)，路線圖見
[ROADMAP.md](ROADMAP.md)。
