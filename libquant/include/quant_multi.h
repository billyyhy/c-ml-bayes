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

#ifdef __cplusplus
}
#endif
#endif
