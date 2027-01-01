# libquant

Quantitative finance in pure C (libm only): options pricing,
performance metrics, a no-lookahead backtest engine, and portfolio
optimization. Part of the c-ml-bayes project; Python binding planned
for Phase 2.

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
solution, risk parity vs inverse-vol weights.

## Limitations (honest)

- Backtest is **single-asset**, bar-based (no tick/intraday queue
  simulation), fractional shares allowed.
- No corporate actions (splits/dividends must be adjusted in input
  data), no margin interest, no short borrow cost or locate
  constraints, no partial fills or market impact beyond flat
  slippage bps.
- Mean-variance has no inequality constraints (weights can go
  negative / leveraged); shrinkage intensity is user-supplied.
- European options only; no American exercise, no vol surface.
- Research tool: backtest results are not live-trading evidence.
