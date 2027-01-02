# libquant

Quantitative finance in pure C (libm only, plus optional OpenMP
multithreading -- see below): vanilla and exotic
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
- **Batch entry points** (`src/backtest_batch.c`, `src/options_batch.c`):
  whole-operation calls with no per-bar/per-strike boundary crossing —
  the fix for callback/ctypes overhead dominating from Python.
  `quant_backtest_multi_weights` takes a precomputed
  `n_bars × n_assets` target-weights matrix (row i decided at close i,
  executes open i+1; `rebalance_every=k>0` uses rows 0,k,2k,…, `k<=0`
  uses every all-finite row and skips NaN rows), with a closes-only
  variant that builds bars in C, and
  `quant_backtest_multi_builtin_closes` runs equal-weight / momentum
  (lookback return, top-k or all-positive) / mean-reversion (lookback
  z-score, lowest first) entirely in C, no lookahead.  All reuse the
  callback engine, so execution/cost/turnover semantics are identical
  (tests check bitwise equality).  `quant_bs_batch_strikes` /
  `quant_bs_batch_arrays` price n options per call; `options_batch.c`
  alone is compiled `-ffast-math -fno-math-errno` (Makefile rule,
  applied even under a CFLAGS override) so loops vectorize onto
  libmvec `log`/`erfc` — results agree with the scalar pricers to
  ~1e-13 but are not IEEE-exact, and NaN/Inf inputs are unspecified
  (T≤0 intrinsic and σ≤0 discounted-intrinsic boundaries are handled
  explicitly; the scalar functions remain the IEEE referee).
- **Multi-asset backtest v2** (`src/backtest_multi2.c`,
  `quant_backtest_multi2`): corporate actions on raw prices (split
  position adjustment, dividend cash at ex-date open — shorts pay,
  delisting liquidation at the delist bar's open with the asset frozen
  thereafter), short borrow cost (per-asset annual rate, daily accrual),
  margin interest on negative cash and cash interest, constraints
  (per-asset weight clip, gross/net caps, daily-enforced leverage cap
  with simplified proportional forced liquidation, per-execution
  turnover cap, drawdown stop with permanent halt, vol targeting with
  unscaled-return vol estimate), execution model (partial fills via
  volume participation cap with remainder carry, per-asset bid-ask
  spread half-cost, extra execution delay bars). Cost breakdown:
  commissions / spread / slippage / dividends / borrow / margin / cash
  interest reported separately; gross/net exposure history always
  recorded. Accounting identity cash + positions = equity holds every
  bar including accruals.
- **Sweep / walk-forward / deflated Sharpe** (same file):
  `quant_param_sweep` over parameterised strategy contexts;
  `quant_walk_forward` selects the best train-Sharpe parameter per fold
  (train window only), evaluates on the following test window and
  stitches out-of-sample equity, reporting train/test Sharpe gap;
  `quant_deflated_sharpe` is the simplified Bailey & Lopez de Prado
  DSR probability adjusting for trial count, skew and kurtosis.
- **Tearsheet** (`src/tearsheet.c`, optional module): SVG report via
  sibling libplot — equity, drawdown, rolling Sharpe, monthly-return
  diverging heatmap (pseudo-month chunks), gross/net exposure, log
  equity, journal panel headers. Kept out of the core library so
  libquant stays libm-only; the Makefile builds
  `libquant_tearsheet.so` only when `../libplot` is present.
- **Fourier pricing** (`src/fourier.c`, `quant_fourier.h`):
  characteristic functions for Black-Scholes / Heston (little
  Heston trap formulation, no branch-cut discontinuities) / Merton
  jump-diffusion / Variance Gamma, inverted three ways that
  cross-check each other: COS method (Fang-Oosterlee cosine series,
  cumulant truncation range, delta/gamma from the series; the
  recommended default), Carr-Madan FFT (hand-written radix-2,
  whole strike curve in one transform, Simpson weights), and the
  Lewis integral (adaptive Simpson quadrature, no damping/grid
  choices; the referee). Deterministic prices for models with no
  closed form -- no Monte Carlo noise, no Euler bias. Bermudan
  early exercise via COS backward induction is not implemented
  (American exercise: binomial tree, Black-Scholes only).
- **Python binding** (`python/quant.py`): ctypes, numpy in/out;
  options, metrics, covariance/mean-variance/risk parity,
  single- and multi-asset backtest (v1 and v2, incl. corporate
  actions/constraints/execution kwargs) with Python strategy callbacks
  (history is truncated at bar i, so lookahead is impossible), batch
  paths `bs_call_batch` (strike array in, ndarray out),
  `backtest_multi_weights` (weights matrix, closes or bars) and
  `backtest_multi_builtin` (equal/momentum/mean_reversion) returning
  the same result dict with no per-bar callback,
  `param_sweep`, `walk_forward`, `deflated_sharpe`, Fourier
  pricing (`fourier_model` + `cos_price`/`cos_greeks`/
  `carr_madan_curve`/`carr_madan_price`/`lewis_price`/`cf_log_return`),
  and `tearsheet`
  (loads the optional tearsheet .so).

- **Stop-loss policies** (`include/quant_stops.h`,
  `src/stop_policies.c`): I implemented ten classic trader rules
  (Minervini split, Kullamagi entry-day low, Brandt three-day
  trailing, Raschke pullback low, PTJ time stop, Kovner technical
  level, Dennis 2xATR, O'Neil -8%, Darvas box, Livermore key level)
  behind one no-lookahead callback: at close of bar t a policy sees
  bars up to t and returns next bar's stop price, sell fraction, or
  a close exit; gap-through fills at the open. I backtested them on
  sector-ETF breakouts (1,740 paired entries): none improved
  expectancy, fixed-percentage stops worsened the 5th percentile by
  crystallising throwbacks, and tight stops whipsawed. The structure
  level (Kovner) was near-free insurance -- CVaR95 -10.49% to -8.71%,
  worst trade -31.57% to -16.83%. Scheduling rules with a Thompson
  bandit also lost to always-Kovner. Full evidence:
  `benchmarks/stop_loss_oos.md`. I keep them as benchmark controls and
  risk-shape tools, not signals.

## Multithreading (OpenMP, optional)

Built with OpenMP by default (`OPENMP ?= 1` in the Makefile;
`OMPFLAGS=-fopenmp` is kept separate from `CFLAGS` so a CI
`CFLAGS="-O2 -Wall -Wextra -Iinclude"` override does not lose it).
`make OPENMP=0` gives a pure-libm build with no libgomp dependency:
the `_mt` entry points still exist and run single-threaded, with
identical results. Toggling `OPENMP` requires `make clean` first
(objects are not rebuilt on flag changes). The optional tearsheet
module does not use OpenMP.

Two policies, by who owns the thread-safety knowledge:

- **Parallel by default** (pure computation, no callbacks):
  `quant_bs_batch_strikes` / `quant_bs_batch_arrays` and the Monte
  Carlo pricers `quant_asian_arithmetic_mc` / `quant_heston_call_mc`.
  Their `_mt` variants take `n_threads` (<= 0 = all cores, honouring
  `OMP_NUM_THREADS`; 1 = single-threaded); the plain functions are
  the `_mt` versions with `n_threads <= 0`. BS batches under 32768
  elements never spawn threads (~0.27 ms of serial work at
  ~8 ns/element; OpenMP wake-up is tens of us on dedicated cores
  but up to ~1 ms on shared/quota VMs, where it would eat the gain).
- **Opt-in only** (strategy callbacks): `quant_param_sweep_mt` /
  `quant_walk_forward_mt` parallelise over parameter sets (for
  walk-forward, each fold's train sweep; folds and test runs stay
  sequential because each fold's test run starts from the stitched
  OOS cash of the previous fold). The plain `quant_param_sweep` /
  `quant_walk_forward` keep their original sequential semantics.
  The `_mt` versions require a thread-safe strategy: one ctx per
  parameter set and no shared mutable state in the callback. From
  Python, `param_sweep` / `walk_forward` stay single-threaded
  (`n_threads` must be 1; anything else raises) because Python
  strategy callbacks are not thread-safe; `bs_call_batch` does take
  `n_threads` (default 0 = all cores) since it is pure C.

Determinism: results are **bitwise identical for any thread count**.
BS batch uses fixed 1024-element blocks (a plain parallel-for would
move the vectoriser's scalar epilogue to chunk boundaries, where
scalar libm `log`/`erfc` differ from libmvec by ~1 ulp); Monte Carlo
splits antithetic pairs into fixed 1024-pair blocks, each with its
own RNG seeded `splitmix64(seed + block_index)`, merging block
partial sums in block order; sweep rows are written by parameter
index. One honest caveat: the MC block seed splitting means the
same seed no longer reproduces the pre-multithreading single-stream
result bit-for-bit -- the estimator and its statistical properties
are unchanged, but the particular draws differ.

Scheduling is dynamic throughout (block/parameter units one by
one, element fills in large chunks), so on hybrid P/E CPUs
(e.g. 8P+16E, 24 threads) fast cores take more blocks than slow
ones instead of stranding work on the slowest static share;
fixed blocks + per-block seeds keep results bitwise identical
regardless of assignment. Schedules are explicit in code, so
`OMP_SCHEDULE` does not override them — use `n_threads` /
`OMP_NUM_THREADS` to control thread count.

Tip: for sporadic calls set `OMP_WAIT_POLICY=PASSIVE` so idle
OpenMP threads sleep instead of spin-waiting on your cores between
calls (the default spin can steal CPU from the calling process,
which matters when e.g. Python/numpy work happens between calls).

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
bar. v2: dividend/split/delist hand calculations (equity continuous
across a 2:1 split, shorts pay dividends), borrow/margin daily accrual
exact (margin compounds), constraint caps exact, forced liquidation
to the leverage cap, drawdown stop, partial-fill carry (10 shares/bar
at 10% participation), half-spread execution price, vol targeting
realising 8.00% against an 8% target on alternating +/-1% bars,
walk-forward future-mutation invariance (first fold bitwise unchanged
when later bars are replaced), DSR decreasing in trial count,
tearsheet SVG structure (panels/heatmap/labels). Batch: BS batch vs
scalar max diff 5.7e-14 (strikes, call+put, 5 parameter sets × 10001
strikes) and 8.5e-14 (per-element arrays incl. T≤0/σ≤0 boundaries),
weights-matrix and built-in-equal backtests bitwise identical to the
callback engine, NaN-row sparse schedule bitwise identical to the
equivalent fixed schedule, momentum/mean-reversion selection on
constructed trends, future-mutation no-lookahead for all built-ins. Fourier: CF anchors
phi(0)=1 and phi(-i)=exp((r-q)T) for all four models, COS vs analytic
Black-Scholes worst error 4e-14 over five strikes (N=256; convergence
5e-2 at N=16 to 7e-15 at N=64), Carr-Madan vs Black-Scholes 2e-7 at
defaults (grid/interpolation-limited, typically 1e-5..1e-4), Lewis vs
Black-Scholes 2e-13, Heston COS 5.785155 vs the Fang-Oosterlee
literature value (err 4e-7) and vs Heston Monte Carlo within
stderr+bias allowance, Merton COS vs analytic series 5e-13, VG
COS/Lewis/Carr-Madan mutually consistent, put-call parity under COS
3e-11 worst across models, COS Greeks vs finite differences and
analytic Black-Scholes Greeks. Multithreading (`tests/test_mt.c`): BS batch, Asian/Heston MC and
param-sweep/walk-forward results bitwise identical at 1 vs 4 threads
vs the sequential/default entry points, in OpenMP, CI-CFLAGS and
OPENMP=0 builds. ASan/UBSan clean. All seeds reported; Monte Carlo stderr excludes discretisation
bias, which is documented per function.

## Limitations (honest)

- Backtest is bar-based (no tick/intraday queue simulation),
  fractional shares allowed. v1 multi-asset weights may lever/short
  with no margin or borrow model; v2 models borrow/margin/cash
  interest but with simplifications: borrow is a flat annual rate
  (no locate/recall/hard-to-borrow spikes), forced liquidation is
  proportional at next open (no intraday margin call, no maintenance
  tiers), delisting recovery is the delist bar's open (no OTC/claim
  value), dividends are gross cash (no withholding tax, no payment-date
  lag), splits assume input bars already quoted post-split.
- Partial fills cap by bar volume only (no queue position, no
  intrabar path); spread/slippage are flat bps (no impact curve in the
  backtest engine; see algo.c for impact models). Vol targeting uses
  an approximate unscaled-return vol estimate. Walk-forward test
  windows start flat with stitched cash (no position carry-over) and
  strategy history restarts per window; DSR is the simplified
  approximation (normality-based trial-max, user/estimated Sharpe
  variance) — a warning indicator, not proof against overfitting.
  Tearsheet monthly heatmap chunks bars into pseudo-months.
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
- Fourier pricers are European only. Carr-Madan needs a damping
  alpha with E[S_T^(alpha+1)] finite -- Heston/VG have a finite
  critical moment (moment explosion), so large alpha is invalid,
  not just inaccurate; alpha/grid guidance is in quant_fourier.h.
  COS accuracy depends on the truncation range (L) and term count
  for very short maturities / extreme parameters; check by doubling
  N and varying L. Lewis quadrature truncates at u_max (default 200).
- Batch BS fast-math: not IEEE-exact (~1e-13 vs scalar at S~100,
  absolute error scales with S), NaN/Inf inputs unspecified; validate
  inputs or use the scalar pricers when exactness matters.  Built-in
  strategies are deliberately simple (equal-weight selection, no
  volatility scaling, no transaction-cost-aware ranking); decisions
  without enough lookback history are skipped, so the first trade can
  be later than the first scheduled rebalance.  From Python, batch
  backtest time is dominated by materialising the trades list of
  dicts (raw C is ~0.22 ms for 5000×10 monthly equal-weight vs ~1.0 ms
  end-to-end with 2390 trades on the benchmark VM).
- Research tool: backtest results are not live-trading evidence.

## Windows / CMake (untested on Windows)

The Makefile detects Windows/MinGW (`$(OS)`/uname) and builds
`libquant.dll` + `.exe` tests without `-lm`; macOS gets `.dylib`,
Linux is unchanged. A `CMakeLists.txt` (standalone or via the
top-level c-ml-bayes one) covers MinGW/MSVC/Linux: C11, optional
OpenMP (`-DCML_OPENMP=OFF` for serial), tests via CTest. Windows
has **not been tested yet** (no Windows CI); MSYS2/MinGW is the
intended route — see the top-level README "Windows" section. Fast-math stays on `src/options_batch.c` only (`/fp:fast` under MSVC). MSVC is expected to fail here: `src/fourier.c` includes `<complex.h>` (absent in MSVC) and `options_batch.c` uses C99 `restrict` — use MinGW. The Python binding searches `.dll`/`.so`/`.dylib` (incl. `libquant_tearsheet`), registers the DLL folder via `os.add_dll_directory`, and an OpenMP build needs `libgomp-1.dll` findable (next to the DLL or MSYS2 bin on `PATH`).
