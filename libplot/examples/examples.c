/* libplot examples: equity curve, sector diverging bar,
 * correlation heatmap. Data is synthetic/illustrative. */
#include "plot.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

/* Deterministic normal samples for illustrative data. */
static unsigned rng_state = 20270101u;
static double randn(void) {
    rng_state = rng_state * 1103515245u + 12345u;
    double u1 = ((rng_state >> 8) & 0xFFFF) / 65536.0 + 1e-9;
    rng_state = rng_state * 1103515245u + 12345u;
    double u2 = ((rng_state >> 8) & 0xFFFF) / 65536.0;
    return sqrt(-2 * log(u1)) * cos(6.283185307 * u2);
}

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

    /* 4. Journal style: NPG categorical palette + panel headers,
     * six panels (illustrative data). */
    p = plot_create(1180, 920, "Journal style panels (illustrative data)");
    plot_set_categorical_palette(p, PLOT_CAT_NPG);
    plot_set_panel_header(p, 1);

    a = plot_add_panel(p, 0, 0, 3, 2, "Box Plot");
    {
        const char *gl[] = {"G1","G2","G3","G4","G5"};
        double gd[400]; int gc[5];
        for (int g = 0; g < 5; g++) {
            gc[g] = 80;
            for (int i = 0; i < 80; i++)
                gd[g*80+i] = 5.2 - 0.3*g + randn() * 1.5;
        }
        plot_box(a, gl, gd, gc, 5);
        plot_set_ylabel(a, "Measurement");
        plot_set_ylim(a, 0, 10);
    }
    b = plot_add_panel(p, 0, 1, 3, 2, "Scatter Plot");
    for (int g = 0; g < 5; g++) {
        double sx[28], sy[28];
        for (int i = 0; i < 28; i++) {
            sx[i] = 1.2 + 1.7*g + randn() * 0.55;
            sy[i] = 1.6 + 1.35*g + randn() * 0.7;
        }
        char lab[8]; snprintf(lab, sizeof lab, "G%d", g+1);
        plot_scatter(b, sx, sy, 28, lab, -1);
    }
    plot_set_xlabel(b, "Variable X"); plot_set_ylabel(b, "Variable Y");
    plot_set_xlim(b, 0, 10); plot_set_ylim(b, 0, 10);

    a = plot_add_panel(p, 1, 0, 3, 2, "Grouped Bar Chart");
    {
        const char *cats[] = {"A","B","C","D"};
        const char *sers[] = {"S1","S2","S3","S4","S5"};
        double gv[20] = {
            0.45,0.62,0.33,0.57,  0.56,0.73,0.42,0.62,
            0.34,0.51,0.24,0.42,  0.39,0.58,0.31,0.47,
            0.41,0.62,0.33,0.53
        };
        plot_grouped_bar(a, cats, 4, sers, gv, 5);
        plot_set_xlabel(a, "Condition"); plot_set_ylabel(a, "Response");
        plot_set_ylim(a, 0, 0.85);
    }
    b = plot_add_panel(p, 1, 1, 3, 2, "Line Graph");
    for (int g = 0; g < 5; g++) {
        double lx[6], ly[6];
        for (int i = 0; i < 6; i++) {
            lx[i] = i;
            ly[i] = 0.5 - 0.09*g + (0.29 - 0.045*g) * i;
        }
        char lab[8]; snprintf(lab, sizeof lab, "S%d", g+1);
        plot_line(b, lx, ly, 6, lab, -1);
    }
    plot_set_xlabel(b, "Time point"); plot_set_ylabel(b, "Response");
    plot_set_ylim(b, 0, 2.1);

    a = plot_add_panel(p, 2, 0, 3, 2, "Heatmap");
    {
        double hm[48];
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 8; j++)
                hm[i*8+j] = 2.0 * cos((i - j) * 0.85);
        const char *hr[] = {"M1","M2","M3","M4","M5","M6"};
        const char *hc[] = {"C1","C2","C3","C4","C5","C6","C7","C8"};
        plot_heatmap_diverging(a, hm, 6, 8, hr, hc, 2.0);
    }
    b = plot_add_panel(p, 2, 1, 3, 2, "Density Plot");
    for (int g = 0; g < 5; g++) {
        double dd[220];
        for (int i = 0; i < 220; i++) dd[i] = -2 + 1.5*g + randn();
        char lab[8]; snprintf(lab, sizeof lab, "G%d", g+1);
        plot_density(b, dd, 220, lab, -1);
    }
    plot_set_xlabel(b, "Value"); plot_set_ylabel(b, "Density");
    plot_save(p, "journal_panels.svg");
    plot_free(p);

    printf("wrote equity_curve.svg sector_diverging.svg "
           "correlation_heatmap.svg journal_panels.svg\n");
    return 0;
}
