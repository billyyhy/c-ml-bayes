#ifndef QUANT_TEARSHEET_H
#define QUANT_TEARSHEET_H
/* Optional tearsheet module: renders a backtest report SVG via libplot.
   Kept OUT of libquant.a/libquant.so core so libquant stays libm-only;
   build libquant_tearsheet.so (Makefile does this when ../libplot is
   present) or link src/tearsheet.c + libplot's src/plot.c yourself.
   Tradeoff: C linking (this) keeps one code path for C and Python
   (ctypes loads the tearsheet .so); the cost is a sibling-directory
   build dependency for this module only. */
#ifdef __cplusplus
extern "C" {
#endif
/* equity: n_bars close equity. weights: n_bars*n_assets close weights
   or NULL (exposure panel then shows gross/net as zero lines omitted ->
   panel still drawn from gross/net if provided). gross/net may be NULL
   if weights given (computed as sum|w| / sum w). bars_per_month chunks
   returns into pseudo-months for the heatmap (rows = 12 chunks).
   Panels: equity, drawdown, rolling Sharpe, monthly-return diverging
   heatmap, exposure (gross/net). Returns 0 ok, -1 invalid, -2 io. */
int quant_tearsheet_svg(const char *path, const double *equity, int n_bars,
                        const double *weights, int n_assets,
                        const double *gross, const double *net,
                        int periods_per_year, int rolling_window,
                        int bars_per_month, const char *title);
#ifdef __cplusplus
}
#endif
#endif
