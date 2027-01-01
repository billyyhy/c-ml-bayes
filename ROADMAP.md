# Roadmap

Four libraries are the foundation. Expansion follows research needs,
one layer at a time, each verified against known answers before it
is called done. No parity claims with scikit-learn / PyTorch / Stan.

## Done

- **libbayes** — autodiff, HMC/NUTS (dual averaging, diagonal/dense
  mass), constraint transforms, MVN/LKJ, R-hat/ESS, SBC-validated,
  Python binding, hierarchical logistic calibration model.
- **libquant** — Black-Scholes/Greeks/implied vol, performance
  metrics, next-bar backtest with costs/slippage, mean-variance
  (shrinkage covariance) and risk parity. Python binding pending.
- **librl** — bandits, MDP dynamic programming, tabular TD,
  DQN/A2C/PPO (PPO solves CartPole 3/3 seeds; DQN 1/3, documented),
  DDPG/TD3/SAC continuous control (SAC within ~3% of analytic LQR
  optimum; Pendulum solved 3/3 seeds).
- **libml** — tensor autodiff, NN/conv/attention/embedding/norms,
  classical ML, CART/random forest/gradient boosting, CV/metrics,
  scikit-learn-style Python binding.

## Planned (in order)

### 1. Engineering hardening
- GitHub Actions CI running both test suites on every push
- Benchmark suite with recorded baselines
- Examples gallery (each example runnable, output checked)

### 2. libts — time series
- ARIMA estimation, GARCH(1,1) volatility, Kalman filter /
  state-space models, stationarity tests
- Verification: parameter recovery on simulated series,
  likelihood vs reference values

### 3. libstats — survival & reliability
- Kaplan-Meier, Cox proportional hazards, Weibull/lognormal
  reliability models, censored-data likelihoods
- Verification: textbook datasets, closed-form special cases

## Principles

- Python for daily operations and glue; C for heavy compute.
- Profile before optimizing; every optimization needs a measurement.
- Failures and limits are documented, not hidden.
- One layer at a time, done properly, beats four half-layers.
