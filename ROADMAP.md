# Roadmap

Six libraries are the foundation. Expansion follows research needs,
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
- **libts** — ACF/PACF, AR/ARMA (CSS), GARCH(1,1) MLE, Kalman
  local level/trend, ADF test, forecast intervals (coverage-tested).
- **libstats** — Kaplan-Meier/Greenwood, log-rank, Cox PH (Efron),
  Weibull/lognormal censored MLE, reliability/MTBF.
- **CI + benchmarks** — GitHub Actions runs all six test suites;
  benchmarks/ records baselines.
- **libml** — tensor autodiff, NN/conv/attention/embedding/norms,
  classical ML, CART/random forest/gradient boosting, CV/metrics,
  scikit-learn-style Python binding.

## Planned (candidates, by need)

- Python bindings for libquant / librl / libts / libstats
- libml tensor ops: exp/log/gather (unblocks PPO-style losses)
- Examples gallery (each example runnable, output checked)

## Principles

- Python for daily operations and glue; C for heavy compute.
- Profile before optimizing; every optimization needs a measurement.
- Failures and limits are documented, not hidden.
- One layer at a time, done properly, beats four half-layers.
