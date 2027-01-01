# c-ml-bayes

Six dependency-free C libraries for machine learning and Bayesian
inference — built from scratch, verified layer by layer, with Python
bindings for everyday use.

**Architecture principle:** Python for daily operations and glue;
C for heavy compute. Profile before optimizing. No claim of parity
with scikit-learn, PyTorch, or Stan — the honest boundaries are
documented in each library's README.

| Library | What it does |
|---|---|
| [`libbayes/`](libbayes/) | Reverse-mode autodiff, NUTS (dual averaging, diagonal/dense mass), ADVI/Laplace/Pathfinder, adaptive MH/slice/Gibbs, GLM/GP/state-space/mixture models, PSIS-LOO/WAIC/PPC/E-BFMI, SBC harness, constraint transforms, MVN/LKJ |
| [`libquant/`](libquant/) | Black-Scholes + Greeks + implied vol, performance metrics, event-driven backtest (next-bar execution, costs/slippage), mean-variance + risk parity |
| [`librl/`](librl/) | Reinforcement learning: bandits (UCB, Thompson), MDP dynamic programming, tabular TD, DQN/A2C/PPO, DDPG/TD3/SAC, CartPole/Pendulum/LQR environments |
| [`libts/`](libts/) | Time series: ACF/PACF, AR/ARMA, GARCH(1,1), Kalman filter/smoother, ADF test, forecasts with intervals |
| [`libstats/`](libstats/) | Survival & reliability: Kaplan-Meier, log-rank, Cox PH (Efron ties), Weibull/lognormal censored MLE, MTBF |
| [`libplot/`](libplot/) | SVG plotting: line/scatter/bar/diverging/histogram/density/heatmap (sequential + diverging)/errorbar/CI band/box, multi-panel with optional journal panel headers, log axes, sequential + categorical journal palettes (NPG/BMJ/JAMA/NEJM/…), direct labels |
| [`libml/`](libml/) | Tensor autodiff (exp/log/gather/scatter, axis reductions), NN/RNN/LSTM/GRU/transformer layers, classical ML (SVM, GP, GMM, naive Bayes, LDA/QDA, DBSCAN, isolation forest, t-SNE, k-means, PCA), CART / random forest / histogram GBM (NaN + categorical native, multiclass, early stopping), preprocessing/pipeline, hyperparameter search incl. Bayesian optimization, model serialization |

Both depend only on `libm`. Python bindings (ctypes, scikit-learn-style
`fit`/`predict`) live in each library's `python/` directory.

## Quickstart

```sh
cd libbayes && make test     # autodiff, NUTS, SBC, transforms, MVN/LKJ
cd ../libquant && make test  # options, metrics, backtest, portfolio
cd ../librl && make test     # bandits, DP, TD, cliff walking
cd ../libts && make test     # ARMA, GARCH, Kalman, ADF
cd ../libstats && make test  # KM, Cox, Weibull
cd ../libplot && make test   # SVG structure, ticks, scales
cd ../libml && make test     # tensor, classical, trees, deep layers, Python
```

## How correctness was established

Every layer ships with tests against ground truth, not vibes:

- Gradients vs finite differences (errors ~1e-9–1e-10)
- Sampler vs exact conjugate posterior
- **Simulation-based calibration**: 200 replications, rank histogram
  chi-square 8.60 (df=9) — the sampler's correctness has statistical
  evidence
- Transform Jacobians vs numeric determinants (simplex, LKJ)
- ESS vs theory for iid and AR(1) chains
- Parameter recovery on synthetic data throughout (XOR, circles,
  hierarchical partial pooling, Neal's funnel)

Known weaknesses are written down, not hidden: e.g. CART greedy
splits fail on XOR quadrants at depth 4; diagonal mass matrix cannot
fix posterior correlation (dense mass improves min-ESS 137 → 686);
exact tree split search will lose to histogram methods (XGBoost /
LightGBM) on large data; no GPU anywhere.

## Tutorials

- [Why C, and where Python still belongs](docs/01-why-c.md)
- [libbayes tour: autodiff → NUTS → diagnostics](docs/02-libbayes-tour.md)
- [libml tour: tensors, classical ML, trees, deep layers](docs/03-libml-tour.md)
- [Verification methodology](docs/04-verification.md)

## License

MIT. See [LICENSE](LICENSE).

---

中文摘要：兩個零依賴 C library——libbayes 做 Bayesian inference
（autodiff、NUTS、SBC 驗證），libml 做 ML/DL（tensor autodiff、
classical、tree 系、conv/attention）。原則：日常運作 Python，
重運算 C；每層用已知答案驗證，限制老實寫明，唔聲稱同
scikit-learn／PyTorch／Stan 平起平坐。
