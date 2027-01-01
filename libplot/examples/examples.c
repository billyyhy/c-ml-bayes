/* libplot examples: equity curve, sector diverging bar,
 * correlation heatmap. Data is synthetic/illustrative. */
#include "plot.h"
#include <math.h>
#include <stdio.h>

int main(void) {
    /* 1. Equity curve with CI band, two panels */
    Plot *p = plot_create(980, 440, "Sector rotation research (illustrative)");
    PlotPanel *a = plot_add_panel(p, 0, 0, 1, 2, "Equity curve");
    enum { N = 260 };
    double x[N], strat[N], bench[N], lo[N], hi[N], dd[N];
    double peak = 100;
    for (int i = 0; i < N; i++) {
        x[i] = i;
        strat[i] = 100 * exp(0.00055 * i + 0.05 * sin(i * 0.045));
        bench[i] = 100 * exp(0.00042 * i + 0.04 * sin(i * 0.05 + 1.0));
        lo[i] = strat[i] * 0.94; hi[i] = strat[i] * 1.06;
        if (strat[i] > peak) peak = strat[i];
        dd[i] = (strat[i] / peak - 1) * 100;
    }
    plot_ci_band(a, x, lo, hi, N, 3);
    plot_line(a, x, strat, N, "momentum top3", 0);
    plot_line(a, x, bench, N, "SPY", 1);
    plot_set_xlabel(a, "trading days");
    plot_set_ylabel(a, "growth of 100");
    PlotPanel *b = plot_add_panel(p, 0, 1, 1, 2, "Drawdown");
    plot_line(b, x, dd, N, "strategy DD %", 0);
    plot_set_xlabel(b, "trading days");
    plot_set_ylabel(b, "%");
    plot_save(p, "equity_curve.svg");
    plot_free(p);

    /* 2. Sector diverging bar (illustrative daily % moves) */
    p = plot_create(760, 520, "Sector moves, one session (illustrative)");
    a = plot_add_panel(p, 0, 0, 1, 1, "Daily return %");
    const char *secs[] = {"XLK","XLC","XLY","XLF","XLI","XLV",
                          "XLB","XLE","XLRE","XLP","XLU"};
    double mv[] = {1.84, 1.22, 0.86, 0.41, 0.18, -0.05,
                   -0.32, -0.57, -0.74, -0.98, -1.31};
    plot_diverging_bar(a, secs, mv, 11);
    plot_set_xlabel(a, "%");
    plot_save(p, "sector_diverging.svg");
    plot_free(p);

    /* 3. Correlation heatmap (illustrative) */
    p = plot_create(720, 560, "Sector correlation (illustrative)");
    a = plot_add_panel(p, 0, 0, 1, 1, "60-day correlation");
    const char *labs[] = {"XLK","XLF","XLE","XLV","XLU","XLP"};
    double corr[] = {
        1.00, 0.72, 0.38, 0.55, 0.31, 0.42,
        0.72, 1.00, 0.61, 0.58, 0.44, 0.47,
        0.38, 0.61, 1.00, 0.40, 0.36, 0.33,
        0.55, 0.58, 0.40, 1.00, 0.52, 0.60,
        0.31, 0.44, 0.36, 0.52, 1.00, 0.66,
        0.42, 0.47, 0.33, 0.60, 0.66, 1.00
    };
    plot_heatmap(a, corr, 6, 6, labs, labs);
    plot_save(p, "correlation_heatmap.svg");
    plot_free(p);

    printf("wrote equity_curve.svg sector_diverging.svg correlation_heatmap.svg\n");
    return 0;
}
