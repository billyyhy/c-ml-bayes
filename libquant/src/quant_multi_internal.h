#ifndef QUANT_MULTI_INTERNAL_H
#define QUANT_MULTI_INTERNAL_H
/* Internal shared engine for backtest_multi.c (public callback API) and
   backtest_batch.c (weights / built-in strategies).  Not installed API. */
#include "quant_multi.h"
#if defined(__GNUC__)
#define QUANT_INTERNAL __attribute__((visibility("hidden")))
#else
#define QUANT_INTERNAL
#endif
/* Identical to quant_backtest_multi, except that when nan_row_skips is
   nonzero a strategy returning ALL-NaN weights at a decision bar means
   "skip this rebalance" (no pending order, not counted in
   n_rebalances) instead of error -3.  A partially non-finite weight
   vector is still -3.  The public quant_backtest_multi always passes 0,
   preserving its documented -3-on-NaN behaviour. */
QUANT_INTERNAL int quant_backtest_multi_internal(
    const QuantBar *bars, int n_bars, int n_assets,
    const QuantMultiConfig *cfg, QuantMultiStrategy strat, void *ctx,
    QuantMultiResult *out, int nan_row_skips);
#endif
