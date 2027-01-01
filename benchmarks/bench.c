/* Benchmarks for c-ml-bayes libraries. Quick (<10s), single thread.
 * Build: see Makefile in this directory. Numbers are machine-dependent;
 * recorded baselines live in README.md next to this file. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "libml.h"
#include "bayes.h"
#include "quant.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ---- libml matmul ---- */
static void bench_matmul(int n, int reps) {
    double *a = malloc(sizeof(double) * n * n);
    double *b = malloc(sizeof(double) * n * n);
    for (int i = 0; i < n * n; i++) { a[i] = sin(i * 0.001); b[i] = cos(i * 0.001); }
    int shape[2] = {n, n};
    double sink = 0;
    double t0 = now_s();
    for (int r = 0; r < reps; r++) {
        MlCtx *ctx = ml_ctx_new();
        MlTensor *ta = ml_tensor(ctx, a, shape, 2);
        MlTensor *tb = ml_tensor(ctx, b, shape, 2);
        MlTensor *tc = ml_matmul(ctx, ta, tb);
        sink += ml_data(tc)[0];
        ml_ctx_free(ctx);
    }
    double dt = now_s() - t0;
    double gflops = 2.0 * n * n * n * reps / dt / 1e9;
    printf("libml matmul %dx%d: %.2f GFLOPS (%d reps, %.3fs, sink=%.3f)\n",
           n, n, gflops, reps, dt, sink);
    free(a); free(b);
}

/* ---- libbayes NUTS on 10-dim correlated Gaussian ---- */
static double gauss_logpost(const double *th, double *grad, void *ctx) {
    int d = *(int *)ctx;
    double lp = 0;
    for (int i = 0; i < d; i++) {
        double s = 0.5 + 0.1 * i;          /* varying scales */
        lp += -0.5 * th[i] * th[i] / (s * s);
        grad[i] = -th[i] / (s * s);
    }
    /* mild correlation term */
    lp += -0.3 * th[0] * th[1];
    grad[0] += -0.3 * th[1];
    grad[1] += -0.3 * th[0];
    return lp;
}
static void bench_nuts(void) {
    int d = 10;
    BayesNutsConfig cfg = {d, 4, 500, 1000, 10, 0.8, 42, 0};
    BayesNutsResult r;
    double t0 = now_s();
    int rc = bayes_nuts_sample(gauss_logpost, &d, &cfg, NULL, &r);
    double dt = now_s() - t0;
    if (rc != 0) { printf("libbayes NUTS: FAILED rc=%d\n", rc); return; }
    int total = r.chains * r.n_draws;
    printf("libbayes NUTS 10-dim: %.0f draws/sec (%d draws, %.3fs)\n",
           total / dt, total, dt);
    bayes_nuts_result_free(&r);
}

/* ---- libquant backtest + BS pricing ---- */
static double sma_strat(const QuantBar *bars, int i, double cash,
                        double pos, void *ctx) {
    (void)cash; (void)pos; (void)ctx;
    if (i < 20) return 0;
    double s = 0;
    for (int k = i - 19; k <= i; k++) s += bars[k].close;
    return bars[i].close > s / 20 ? 100.0 : 0.0;
}
static void bench_quant(void) {
    int n = 100000;
    QuantBar *bars = malloc(sizeof(QuantBar) * n);
    double p = 100;
    unsigned long long s = 12345;
    for (int i = 0; i < n; i++) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        double u = ((s >> 11) & ((1ULL << 53) - 1)) / (double)(1ULL << 53);
        double o = p;
        p *= exp((u - 0.495) * 0.02);
        bars[i] = (QuantBar){o, fmax(o, p), fmin(o, p), p, 1e6};
    }
    QuantBacktestResult r;
    double t0 = now_s();
    int rc = quant_backtest(bars, n, 1e6, 5, 2, sma_strat, NULL, &r);
    double dt = now_s() - t0;
    if (rc == 0) {
        printf("libquant backtest SMA20: %.2f M bars/sec (%d bars, %d trades, %.3fs)\n",
               n / dt / 1e6, n, r.n_trades, dt);
        quant_backtest_free(&r);
    } else printf("libquant backtest: FAILED rc=%d\n", rc);
    free(bars);

    int reps = 2000000;
    double sink = 0;
    t0 = now_s();
    for (int i = 0; i < reps; i++)
        sink += quant_bs_call(100 + (i % 50), 100, 0.5, 0.03, 0.01, 0.2);
    dt = now_s() - t0;
    printf("libquant BS call: %.2f M prices/sec (sink=%.1f)\n", reps / dt / 1e6, sink);
}

int main(void) {
    bench_matmul(256, 50);
    bench_matmul(512, 10);
    bench_nuts();
    bench_quant();
    return 0;
}
