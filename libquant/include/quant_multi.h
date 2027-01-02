#ifndef QUANT_MULTI_H
#define QUANT_MULTI_H
/* libquant multi-asset backtest (research only).
   Companion to quant.h; coordinator merges declarations/build later. */
#include "quant.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Strategy callback, called at the CLOSE of a rebalance bar i.
   bars is the full n_bars x n_assets row-major matrix, but the contract is
   that the strategy may only read rows 0..i (no lookahead); the engine
   itself never uses future bars for a decision at i.  positions[j] is the
   current holding in shares (signed), equity is marked at close of bar i.
   Fill weights_out[0..n_assets-1] with TARGET weights (fraction of equity):
     sum(w) < 1  -> remainder stays in cash
     sum(w) > 1  -> leverage; cash goes negative (no margin interest modelled)
     w[j] < 0    -> short position (NO borrow cost / recall modelled)
   Fractional shares.  No dividends, corporate actions or cash interest. */
typedef void (*QuantMultiStrategy)(const QuantBar *bars, int i, int n_assets,
                                   double cash, const double *positions,
                                   double equity, void *ctx,
                                   double *weights_out);

typedef struct {
  double initial_cash;
  double cost_bps;       /* commission+fees, bps of traded notional */
  double slippage_bps;   /* adverse slippage vs next-bar open, bps */
  int rebalance_every;   /* call strategy at close of bars i = 0, k, 2k, ...
                            (only when i < n_bars-1, so it can execute) */
  int record_weights;    /* nonzero: fill weights_hist + positions_hist */
} QuantMultiConfig;

typedef struct {
  int bar;               /* execution bar (decision bar + 1) */
  int asset;
  double price;          /* execution price incl. slippage */
  double qty;            /* signed change in shares */
  double cost;           /* commission paid for this trade */
} QuantMultiTrade;

typedef struct {
  int n_bars, n_assets;
  double *equity;        /* n_bars, marked at close: cash + sum(pos*close) */
  double *cash_hist;     /* n_bars, cash after any execution that bar */
  double *weights_hist;  /* n_bars*n_assets actual close weights
                            pos[j]*close[j]/equity (0 if equity==0),
                            or NULL unless record_weights */
  double *positions_hist;/* n_bars*n_assets shares held at close,
                            or NULL unless record_weights */
  QuantMultiTrade *trades; int n_trades;
  int n_rebalances;      /* rebalances actually executed */
  double total_costs;
  double total_traded_notional; /* sum |dq|*exec_price over all trades */
  /* Turnover convention (gross, NOT one-way): per executed rebalance,
     sum_j |dq_j|*exec_price_j / equity_at_open(pre-trade).  A full switch
     from asset A to B therefore counts ~2.0, initial investment ~1.0.
     total_turnover sums that over rebalances; avg divides by n_rebalances. */
  double total_turnover;
  double avg_turnover;
  double final_cash;
  double *final_positions; /* n_assets, signed shares */
} QuantMultiResult;

/* Execution: weights decided at close of bar i execute at OPEN of bar i+1.
   Target shares_j = w_j * equity_open / open_j, where equity_open is
   pre-trade equity marked at bar i+1 opens.  Execution price is
   open_j*(1 +/- slippage_bps/1e4) (adverse sign), commission is
   |dq|*exec_price*cost_bps/1e4, both deducted from cash; hence after a
   rebalance cash = equity_open*(1-sum w) - slippage_cost - commissions
   (slippage_cost = sum dq_j*(exec_price_j-open_j) >= 0).
   If equity_open <= 0 the rebalance is skipped (weights vs non-positive
   equity are meaningless; liquidation is not modelled).
   Returns 0 ok, -1 invalid argument (incl. non-positive/non-finite
   open/close prices), -2 allocation failure, -3 strategy returned a
   non-finite weight.  On error *out is zeroed (nothing to free). */
int quant_backtest_multi(const QuantBar *bars, int n_bars, int n_assets,
                         const QuantMultiConfig *cfg,
                         QuantMultiStrategy strat, void *ctx,
                         QuantMultiResult *out);
void quant_backtest_multi_free(QuantMultiResult *r);

/* ================= batch entry points (no per-bar callback) =============
   Same engine, execution, cost/slippage and turnover semantics as
   quant_backtest_multi; the strategy is supplied as data or chosen from
   built-ins, so a whole backtest crosses the C boundary once.  This is
   the fast path from Python (per-bar callbacks dominate otherwise).
   Return codes match quant_backtest_multi: 0 ok, -1 invalid argument,
   -2 allocation failure, -3 non-finite target weight at a rebalance.
   On error *out is zeroed (nothing to free). */

/* Precomputed target weights: weights is n_bars*n_assets row-major;
   row i is decided at close of bar i and executes at open of bar i+1
   (the last row therefore never executes).
     cfg->rebalance_every = k > 0: only rows i = 0, k, 2k, ... are used;
       other rows are ignored entirely (may contain NaN).  A used row
       with any non-finite entry is an error (-3), as with a callback.
     cfg->rebalance_every <= 0: every row i < n_bars-1 whose entries are
       ALL finite is a rebalance decision; a row with any NaN/Inf entry
       is skipped (no rebalance, positions/cash untouched, not counted
       in n_rebalances).  This is the sparse-signal convention: fill
       non-decision rows with NaN. */
int quant_backtest_multi_weights(const QuantBar *bars, int n_bars,
                                 int n_assets,
                                 const QuantMultiConfig *cfg,
                                 const double *weights,
                                 QuantMultiResult *out);
/* Closes-only variant: closes is n_bars*n_assets row-major; bars are
   built internally with open=high=low=close, volume=0 (execution price
   is then the next bar's close).  Saves callers building a 3-D bar
   array.  Closes must be finite and > 0. */
int quant_backtest_multi_weights_closes(const double *closes, int n_bars,
                                        int n_assets,
                                        const QuantMultiConfig *cfg,
                                        const double *weights,
                                        QuantMultiResult *out);

/* Built-in strategies on closes (open=high=low=close as above), computed
   entirely in C.  Decisions at close of bar i use closes up to and
   including bar i only (no lookahead) and execute at bar i+1.
   cfg->rebalance_every = k > 0 decides at i = 0, k, 2k, ...;
   k <= 0 decides every bar.  A decision bar without enough history is
   skipped (no rebalance, not counted), per strategy below.
     EQUAL_WEIGHT: 1/n_assets in every asset.  lookback/top_k ignored.
     MOMENTUM: score_j = close[i][j]/close[i-lookback][j] - 1
       (lookback >= 1 required; bars i < lookback are skipped).
     MEAN_REVERSION: z_j = (close[i][j] - mean_j)/std_j over the last
       lookback closes including bar i, population std (lookback >= 2
       required; bars i < lookback-1 are skipped; std_j = 0 -> z_j = 0).
       Lowest z (most oversold vs its own window) ranks first.
   Selection (momentum/mean-reversion), ties broken by lower asset index:
     top_k > 0: the top min(top_k, n_assets) ranked assets, equal weight
       1/min(top_k,n_assets) each, fully invested regardless of sign
       (momentum may buy negative-score assets if all scores are < 0).
     top_k <= 0: every asset passing the sign filter -- momentum score
       > 0, mean-reversion z < 0 -- equal weight among those selected;
       if none pass, target is all cash (weights 0), which IS an
       executed rebalance (positions are sold), not a skip. */
typedef enum {
  QUANT_BUILTIN_EQUAL_WEIGHT = 0,
  QUANT_BUILTIN_MOMENTUM = 1,
  QUANT_BUILTIN_MEAN_REVERSION = 2
} QuantBuiltinStrategy;
int quant_backtest_multi_builtin_closes(const double *closes, int n_bars,
                                        int n_assets,
                                        const QuantMultiConfig *cfg,
                                        QuantBuiltinStrategy kind,
                                        int lookback, int top_k,
                                        QuantMultiResult *out);

/* ================= v2 engine =================
   Adds corporate actions, short borrow cost, margin/cash interest,
   constraints, richer execution model.  All limits 0 = off.
   Prices are RAW (unadjusted): on a split ex-date the input bars are
   assumed already quoted post-split and positions are multiplied by
   split_ratio, so equity is continuous.  Dividends are cash per share
   paid at the START of the ex-date bar to holders from the prior close
   (shorts pay: cash += pos*dividend with pos<0).  Delisting at bar i
   liquidates the position at bar i's open (the assumed recovery price)
   and freezes the asset (target weight forced to 0 thereafter); any
   post-delist recovery/OTC value is NOT modelled.
   Daily accrual at each close, periods_per_year bars per year:
     borrow cost  = sum_j max(-pos_j,0)*close_j * borrow_rate_j/ppy
     margin int.  = max(-cash,0) * margin_rate/ppy   (cash<0)
     cash int.    = max( cash,0) * cash_rate/ppy
   all deducted/credited to cash before marking equity that bar.
   Constraints are applied to target weights at decision time, in order:
   per-asset clip -> gross scale -> net scale -> vol-target scale.
   max_leverage is additionally enforced at every close: if
   gross_notional/equity > max_leverage (or equity<=0 with positions),
   a proportional liquidation to the cap is queued for next open
   (simplified forced liquidation; no intraday margin call, no
   maintenance-margin tiers, no borrow recall/locate).
   drawdown_stop>0: if close equity drawdown from peak >= stop, all
   positions liquidate at next open and trading halts permanently.
   Execution: decision at close i executes at open i+1+exec_delay_bars.
   Exec price = open*(1 +/- (slippage_bps + spread_bps_j/2)/1e4).
   participation_cap>0 caps |dq| <= cap*volume of the execution bar;
   the unfilled remainder carries to subsequent opens until filled or
   replaced by a newer decision.  max_turnover caps gross traded
   notional/equity per execution by scaling all dq proportionally. */
typedef struct {
  int bar;          /* ex-date bar index */
  int asset;
  double split_ratio; /* >0, e.g. 2.0 for 2-for-1; 0 or 1 = no split */
  double dividend;    /* cash per share (>=0), 0 = none */
  int delist;         /* nonzero: liquidate at this bar's open, freeze */
} QuantCorpAction;

typedef struct {
  double initial_cash;
  double cost_bps;
  double slippage_bps;
  int rebalance_every;
  int record_weights;
  int periods_per_year;        /* <=0 -> 252 */
  const QuantCorpAction *corp_actions; int n_corp_actions;
  const double *borrow_rates;  /* per-asset annual, or NULL */
  double borrow_rate_annual;   /* scalar fallback if borrow_rates NULL */
  double margin_rate_annual;
  double cash_rate_annual;
  double max_weight_per_asset; /* |w_j| cap, 0=off */
  double max_gross;            /* sum|w| cap at decision, 0=off */
  double max_net;              /* |sum w| cap at decision, 0=off */
  double max_leverage;         /* gross/equity cap enforced daily, 0=off */
  double max_turnover;         /* per-execution gross turnover cap, 0=off */
  double drawdown_stop;        /* fraction, 0=off */
  double vol_target_annual;    /* 0=off; scale>1 borrows: set
                                  margin_rate_annual to your financing
                                  rate or leveraged backtests flatter */
  int vol_lookback;            /* bars of equity returns, <=0 -> 63 */
  double vol_max_scale;        /* cap on vol scale, <=0 -> 3 */
  double participation_cap;    /* fraction of bar volume, 0=off */
  const double *spread_bps;    /* per-asset full bid-ask spread, or NULL */
  int exec_delay_bars;         /* extra bars beyond next open, >=0 */
} QuantMultiConfig2;

typedef struct {
  int n_bars, n_assets;
  double *equity, *cash_hist;
  double *weights_hist, *positions_hist; /* NULL unless record_weights */
  double *gross_hist, *net_hist;         /* always recorded */
  QuantMultiTrade *trades; int n_trades;
  int n_rebalances;
  double total_costs;          /* commissions only */
  double total_spread_cost;    /* half-spread component of exec prices */
  double total_slippage_cost;
  double total_dividends;      /* net cash received (shorts pay, negative) */
  double total_borrow_cost;
  double total_margin_interest;
  double total_cash_interest;
  double total_traded_notional;
  double total_turnover, avg_turnover;
  int n_liquidations;          /* forced-liquidation events */
  int halted_bar;              /* drawdown-stop decision bar, -1 if none */
  double final_cash;
  double *final_positions;
} QuantMultiResult2;

int quant_backtest_multi2(const QuantBar *bars, int n_bars, int n_assets,
                          const QuantMultiConfig2 *cfg,
                          QuantMultiStrategy strat, void *ctx,
                          QuantMultiResult2 *out);
void quant_backtest_multi2_free(QuantMultiResult2 *r);

/* ---- parameter sweep + walk-forward ----
   A parameterised strategy is just QuantMultiStrategy with a different
   ctx per parameter set.  Sweep runs the full sample per ctx and reports
   annualised Sharpe/return/max-drawdown of the equity curve.
   Walk-forward: for each fold, sweep params on bars [s, s+train),
   pick best train Sharpe, run that ctx on test bars [s+train, +test)
   starting from the stitched OOS equity (cash only, flat), stitch OOS
   equity; advance s by step (<=0 -> test_len).  Selection uses train
   data only; the test run's strategy sees only test-window bars
   (history indices restart at 0 within each window run).
   Overfitting diagnostics: train/test Sharpe gap per fold and a
   simplified deflated Sharpe ratio (Bailey & Lopez de Prado): DSR is
   the probability the true Sharpe exceeds the expected maximum Sharpe
   under the null across n_trials, adjusting for skew/kurtosis.
   It is an approximation, not proof against overfitting. */
typedef struct {
  double sharpe, ann_return, max_drawdown, final_equity;
} QuantSweepRow;
int quant_param_sweep(const QuantBar *bars, int n_bars, int n_assets,
                      const QuantMultiConfig2 *cfg,
                      QuantMultiStrategy strat, void *const *ctxs,
                      int n_params, QuantSweepRow *rows_out);
/* Multithreaded variants (OpenMP build; OPENMP=0 runs them serially).
   Unlike the batch/MC pricers these are OPT-IN: the plain functions
   above keep their original sequential semantics, because whether a
   strategy callback is thread-safe is the caller's knowledge, not
   ours.  n_threads <= 0 = all cores, 1 = single-threaded.
   quant_param_sweep_mt parallelises over parameter sets;
   quant_walk_forward_mt parallelises each fold's train-window sweep
   over parameter sets, while folds themselves stay sequential --
   fold f's test run starts from the stitched OOS equity (cash) left
   by fold f-1, so folds cannot run concurrently -- and each fold's
   test run is sequential too.
   THREAD-SAFETY REQUIREMENT: strat and ctxs must be safe to call
   concurrently: each ctxs[p] is used by only one thread at a time
   (give every parameter set its own ctx), but strat itself must
   have no shared mutable state (no globals/statics it writes, no
   shared scratch buffers).  Read-only shared data is fine.
   Each parameter set is an independent backtest and rows are written
   by index, so results are bitwise identical for any thread count.
   On error the _mt sweep returns the lowest-index failing param's
   code; rows for other params may already be filled (the sequential
   version stops at the first failure). */
int quant_param_sweep_mt(const QuantBar *bars, int n_bars, int n_assets,
                         const QuantMultiConfig2 *cfg,
                         QuantMultiStrategy strat, void *const *ctxs,
                         int n_params, QuantSweepRow *rows_out,
                         int n_threads);

typedef struct {
  int n_folds;
  int *best_param;        /* n_folds */
  double *train_sharpe;   /* n_folds, best param on train */
  double *test_sharpe;    /* n_folds, same param on test */
  double *oos_equity;     /* stitched test equity, length oos_len */
  int oos_len;
  double oos_sharpe, oos_ann_return, oos_max_drawdown;
  double mean_train_test_gap; /* mean(train_sharpe - test_sharpe) */
  double deflated_sharpe;     /* DSR of stitched OOS returns vs n_params trials */
} QuantWalkForwardResult;
int quant_walk_forward(const QuantBar *bars, int n_bars, int n_assets,
                       const QuantMultiConfig2 *cfg,
                       QuantMultiStrategy strat, void *const *ctxs,
                       int n_params, int train_len, int test_len, int step,
                       QuantWalkForwardResult *out);
/* See quant_param_sweep_mt for the threading contract (opt-in,
   thread-safe strat/ctxs required, bitwise thread-count invariant;
   folds and test runs sequential due to cash stitching). */
int quant_walk_forward_mt(const QuantBar *bars, int n_bars, int n_assets,
                          const QuantMultiConfig2 *cfg,
                          QuantMultiStrategy strat, void *const *ctxs,
                          int n_params, int train_len, int test_len,
                          int step, QuantWalkForwardResult *out,
                          int n_threads);
void quant_walk_forward_free(QuantWalkForwardResult *r);
/* Simplified deflated Sharpe probability in [0,1].  ret: per-period
   returns (n>=3), n_trials>=1, sharpe_var: variance of Sharpe estimates
   across trials (per-period units); <=0 estimates it as 1/(n-1). */
double quant_deflated_sharpe(const double *ret, int n, int n_trials,
                             double sharpe_var);

#ifdef __cplusplus
}
#endif
#endif
