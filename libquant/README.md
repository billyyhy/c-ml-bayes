# libquant

Quantitative finance in pure C (libm only): vanilla and exotic
options, volatility surface, performance metrics, no-lookahead
single/multi-asset backtest engines, portfolio optimization, and
the core mathematics of buy-side/sell-side algo trading (execution
schedules, Almgren-Chriss, market impact, order-book analytics,
Avellaneda-Stoikov market making, Kelly sizing, VaR/ES).
Part of the c-ml-bayes project. Research/education only: textbook
models, not a production trading system; no broker connection.

## Modules

- **Options** (`src/options.c`): Black-Scholes call/put with
  continuous dividend yield, Greeks (delta/gamma/vega/theta/rho),
  implied volatility via Newton with bisection fallback and
  arbitrage-bound checking (returns -1 when no solution exists).
- **Metrics** (`src/metrics.c`): annualized return/volatility,
  Sharpe, Sortino, max drawdown with duration, Calmar, hit rate,
  turnover.
- **Backtest** (`src/backtest.c`): single-asset OHLCV bars, strategy
  callback returning target position at each close, execution at
  **next bar's open** (lookahead impossible by construction),
  transaction costs and adverse slippage in bps, cash/position
  accounting, equity curve, trade log.
- **Portfolio** (`src/portfolio.c`): sample covariance, diagonal
  shrinkage (off-diagonals scaled by 1-alpha; simplified, not full
  Ledoit-Wolf intensity estimation), mean-variance via KKT system
  (equality constraint only), risk parity via multiplicative
  iteration (equal risk contributions, long-only).
- **Advanced options** (`src/options2.c`): American options via CRR
  binomial tree, barrier options (Reiner-Rubinstein; knock-in defined
  as vanilla minus knock-out so in+out parity is exact), Asian
  (geometric exact, arithmetic Monte Carlo with antithetic variates),
  lookback (Goldman-Sosin-Gatto), digital, payoff combinations
  (straddle/strangle/spread/butterfly), SVI vol-surface fit with
  butterfly/calendar arbitrage checks, Heston Monte Carlo
  (full-truncation Euler), Merton jump diffusion, Dupire local vol
  from a call grid, second-order Greeks (vanna/volga/charm),
  xoshiro256** RNG (seeded, reproducible).
- **Algo trading core** (`src/algo.c`): TWAP/VWAP/POV schedules,
  Almgren-Chriss optimal execution (closed form; lambda=0 is TWAP),
  square-root market impact, order-book mathematics (microprice,
  book imbalance, order-flow imbalance, queue wait estimate),
  Avellaneda-Stoikov reservation price and optimal spread, Kelly
  (binary/Gaussian/multi-asset, fractional), VaR/ES (historical and
  parametric), portfolio Greeks aggregation.
- **Multi-asset backtest** (`src/backtest_multi.c`): target-weight
  strategy callback at rebalance closes, execution at next bar open,
  costs/slippage, cash accounting, turnover (gross convention),
  optional weight/position history.
- **Python binding** (`python/quant.py`): ctypes, numpy in/out;
  options, metrics, covariance/mean-variance/risk parity,
  single- and multi-asset backtest with Python strategy callbacks
  (history is truncated at bar i, so lookahead is impossible).

## Usage

```c
#include "quant.h"
double call = quant_bs_call(42, 40, 0.5, 0.10, 0, 0.20);  /* 4.76 */
QuantGreeks g; quant_bs_greeks(42,40,0.5,0.10,0,0.20,1,&g);
double iv; quant_implied_vol(call,42,40,0.5,0.10,0,1,&iv); /* 0.20 */
```

```sh
make test
```

## Verification

Textbook Black-Scholes values (Hull: call 4.7594, put 0.8086),
put-call parity to 1e-10, Greeks vs finite differences, IV recovery,
hand-computed metrics, backtest accounting identity and exact
cost/slippage arithmetic, no-lookahead test (mutating future bars
cannot change earlier trades), mean-variance vs analytic 2-asset
solution, risk parity vs inverse-vol weights. Advanced: binomial
convergence to Black-Scholes (error 1e-3 at 2000 steps), American
put early-exercise premium, barrier in+out parity exact and
cross-checked by Brownian-bridge Monte Carlo, geometric Asian exact
vs Monte Carlo, SVI parameter recovery (RMSE 5.5e-17) with arbitrage
checks that detect bad parameters, Heston degenerating to
Black-Scholes as vol-of-vol -> 0, Merton lambda -> 0, Dupire
recovering flat vol from a Black-Scholes grid, Almgren-Chriss
trajectory/cost/variance vs numerical integration (<1e-6),
Avellaneda-Stoikov vs closed form, Kelly vs analytic, VaR/ES vs
known normal values to 1e-9, multi-asset accounting identity every
bar. All seeds reported; Monte Carlo stderr excludes discretisation
bias, which is documented per function.

## Limitations (honest)

- Backtest is bar-based (no tick/intraday queue simulation),
  fractional shares allowed; multi-asset weights may lever/short
  with no margin or borrow model.
- No corporate actions (splits/dividends must be adjusted in input
  data), no margin interest, no short borrow cost or locate
  constraints, no partial fills or market impact beyond flat
  slippage bps.
- Mean-variance has no inequality constraints (weights can go
  negative / leveraged); shrinkage intensity is user-supplied.
- Barrier/lookback assume continuous monitoring; discrete contracts
  need Monte Carlo or continuity correction. Heston/Asian Monte
  Carlo stderr is sampling error only, not Euler/discretisation
  bias. SVI fit is a local optimizer (multi-restart, no global
  guarantee); arbitrage checks are grid-based. Dupire needs a
  smooth arbitrage-free input grid. Binomial is O(steps^2) with
  oscillatory convergence.
- Algo models are textbook forms: Almgren-Chriss is the
  continuous-time solution sampled at slice boundaries, impact
  coefficients need venue calibration, Avellaneda-Stoikov ignores
  tick size/inventory limits, parametric VaR assumes normality
  (understates fat tails), Kelly multi-asset amplifies estimation
  error (use fractional + shrinkage). No real order-book feed,
  venue rules, fees, latency or risk-limit enforcement.
- Research tool: backtest results are not live-trading evidence.
