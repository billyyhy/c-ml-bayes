# Roadmap

Seven libraries are the foundation. Expansion follows research needs,
one layer at a time, each verified against known answers before it
is called done. No parity claims with scikit-learn / PyTorch / Stan.

## Done

- **libbayes** — autodiff, HMC/NUTS (dual averaging, diagonal/dense
  mass), ADVI (mean-field/full-rank), Laplace, simplified Pathfinder,
  adaptive MH/slice/Gibbs, GLM/GP/state-space/mixture model library,
  PSIS-LOO/WAIC/PPC/E-BFMI model checking, generic SBC harness,
  constraint transforms, MVN/LKJ, R-hat/ESS, Python binding.
- **libquant** — vanilla/exotic options, SVI/Heston/Merton/Dupire,
  Fourier pricing (CF + COS/Carr-Madan/Lewis for BS/Heston/Merton/VG),
  performance metrics, single/multi-asset next-bar backtest,
  mean-variance and risk parity, algo core (Almgren-Chriss,
  Avellaneda-Stoikov, Kelly, VaR/ES, order-book analytics),
  backtest v2 (corporate actions, borrow/margin, constraints,
  vol targeting, partial fills, walk-forward + deflated Sharpe,
  tearsheet), Python binding.
- **librl** — bandits, MDP dynamic programming, tabular TD,
  DQN/A2C/PPO (PPO solves CartPole 3/3 seeds; DQN 1/3, documented),
  DDPG/TD3/SAC continuous control (SAC within ~3% of analytic LQR
  optimum; Pendulum solved 3/3 seeds).
- **libts** — ACF/PACF, AR/ARMA (CSS), GARCH(1,1) MLE, Kalman
  local level/trend, ADF test, forecast intervals (coverage-tested).
- **libstats** — Kaplan-Meier/Greenwood, log-rank, Cox PH (Efron),
  Weibull/lognormal censored MLE, reliability/MTBF.
- **Multithreading (OpenMP, optional)** — parallel chains/SBC
  (libbayes), batch pricing/MC blocks/param sweep/walk-forward
  train sweeps (libquant), random forest + CV folds (libml),
  block bootstrap (libts), KM/Cox bootstrap (libstats). Per-unit
  seed splitting: bitwise identical at any thread count;
  `OPENMP=0` pure-libm build; callback entry points single-
  threaded by default with opt-in `_mt` variants.
- **CI + benchmarks** — GitHub Actions runs all six test suites;
  benchmarks/ records baselines.
- **libplot** — dependency-free SVG plotting (line/scatter/bar/
  diverging/histogram/density/heatmap sequential+diverging/
  errorbar/CI band/box, multi-panel with optional journal panel
  headers, log axes, sequential + categorical journal palettes,
  direct labels).
- **libml** — tensor autodiff (incl. exp/log/gather/scatter),
  NN/RNN/LSTM/GRU/transformer, classical ML (SVM/GP/GMM/NB/LDA/QDA/
  DBSCAN/isolation forest/t-SNE), CART/random forest/histogram GBM
  (XGBoost/LightGBM/CatBoost-style: regularisation, leaf-wise +
  oblivious growth, DART, monotone, ordered target encoding,
  GOSS, EFB, histogram subtraction, OpenMP), preprocessing/pipeline,
  Bayesian optimization,
  model serialization, ONNX export (GBM TreeEnsemble + MLP;
  distributed training deliberately not planned at single-machine
  scale), scikit-learn-style Python binding.

## Planned (candidates, by need)

- Python bindings for librl / libts / libstats
- libml: concat/slice tensor ops, UMAP, SVM multiclass, GP ARD
- Examples gallery (each example runnable, output checked)
- libbayes: GP inducing-point approximation, moment-matching LOO,
  full Stan-style Pathfinder, ESS calibration vs Stan

## Principles

- Python for daily operations and glue; C for heavy compute.
- Profile before optimizing; every optimization needs a measurement.
- Failures and limits are documented, not hidden.
- One layer at a time, done properly, beats four half-layers.
