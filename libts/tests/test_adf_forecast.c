#include "ts.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); \
                   printf(__VA_ARGS__); printf("\n"); failures++; } \
    else { printf("ok: "); printf(__VA_ARGS__); printf("\n"); } \
} while (0)

int main(void)
{
    ts_rng rng;

    /* --- ADF discrimination: stationary AR(1) vs random walk ---
     * 200 seeds each, n=250, constant, Schwert lags, 5% level. */
    {
        int n = 250, reps = 200, rej_stat = 0, rej_rw = 0;
        double *y = malloc(sizeof(double) * n);
        for (int r = 0; r < reps; r++) {
            ts_rng_seed(&rng, 10000 + (uint64_t)r);
            double v = 0.0;
            for (int t = 0; t < n + 200; t++) {
                v = 0.7 * v + ts_rng_normal(&rng);
                if (t >= 200) y[t-200] = v;
            }
            ts_adf_result res;
            ts_adf(y, n, -1, TS_ADF_CONST, &res);
            if (res.stat < res.crit[1]) rej_stat++;
        }
        for (int r = 0; r < reps; r++) {
            ts_rng_seed(&rng, 20000 + (uint64_t)r);
            double v = 0.0;
            for (int t = 0; t < n; t++) {
                v += ts_rng_normal(&rng);
                y[t] = v;
            }
            ts_adf_result res;
            ts_adf(y, n, -1, TS_ADF_CONST, &res);
            if (res.stat < res.crit[1]) rej_rw++;
        }
        printf("  ADF 5%% rejection: AR(1) phi=0.7: %d/%d = %.3f (power)\n",
               rej_stat, reps, (double)rej_stat/reps);
        printf("  ADF 5%% rejection: random walk : %d/%d = %.3f (size)\n",
               rej_rw, reps, (double)rej_rw/reps);
        CHECK((double)rej_stat/reps > 0.90, "ADF power > 90%%");
        CHECK((double)rej_rw/reps < 0.12, "ADF size < 12%% (nominal 5%%)");
        free(y);
    }
    /* --- ADF crit values sanity (constant, large n) --- */
    {
        int n = 2000;
        double *y = malloc(sizeof(double) * n);
        ts_rng_seed(&rng, 99);
        double v = 0;
        for (int t = 0; t < n; t++) { v += ts_rng_normal(&rng); y[t] = v; }
        ts_adf_result res;
        ts_adf(y, n, 4, TS_ADF_CONST, &res);
        printf("  ADF RW example stat=%.3f crit 1/5/10%% = %.3f/%.3f/%.3f "
               "p~%.3f lags=%d\n",
               res.stat, res.crit[0], res.crit[1], res.crit[2],
               res.pvalue_approx, res.lags);
        CHECK(fabs(res.crit[1] - (-2.86)) < 0.03,
              "ADF 5%% crit near MacKinnon -2.86");
        ts_adf(y, n, 4, TS_ADF_TREND, &res);
        CHECK(fabs(res.crit[1] - (-3.41)) < 0.03,
              "ADF trend 5%% crit near MacKinnon -3.41");
        free(y);
    }

    /* --- Forecast interval coverage: AR(1), estimated params ---
     * 2000 reps, train n=500 phi=0.7, nominal 95% at h=1 and h=5. */
    {
        int n = 500, reps = 2000, cov1 = 0, cov5 = 0;
        double *y = malloc(sizeof(double) * (n + 5));
        for (int r = 0; r < reps; r++) {
            ts_rng_seed(&rng, 30000 + (uint64_t)r);
            double v = 0.0;
            for (int t = 0; t < n + 5 + 200; t++) {
                v = 0.7 * v + ts_rng_normal(&rng);
                if (t >= 200) y[t-200] = v;
            }
            ts_ar_model m;
            ts_ar_ols(y, n, 1, &m);
            double mean[5], var[5], lo[5], hi[5];
            ts_ar_forecast(y, n, &m, 5, mean, var);
            ts_forecast_interval(mean, var, 5, 0.95, lo, hi);
            if (y[n]   >= lo[0] && y[n]   <= hi[0]) cov1++;
            if (y[n+4] >= lo[4] && y[n+4] <= hi[4]) cov5++;
        }
        printf("  AR(1) 95%% interval coverage: h=1 %.3f  h=5 %.3f "
               "(%d reps)\n",
               (double)cov1/reps, (double)cov5/reps, reps);
        CHECK((double)cov1/reps > 0.92 && (double)cov1/reps < 0.98,
              "AR h=1 coverage near 95%%");
        CHECK((double)cov5/reps > 0.91 && (double)cov5/reps < 0.98,
              "AR h=5 coverage near 95%%");
        free(y);
    }

    /* --- Forecast interval coverage: Kalman local level, true params
     *     (tests interval maths) + estimated params subset --- */
    {
        int n = 300, reps = 2000, cov = 0;
        double *y = malloc(sizeof(double) * (n + 3));
        ts_kalman_model mt = {0, 1.0, 0.09, 0.0, 0.0};
        for (int r = 0; r < reps; r++) {
            ts_rng_seed(&rng, 40000 + (uint64_t)r);
            double mu = 0.0;
            for (int t = 0; t < n + 3; t++) {
                y[t] = mu + ts_rng_normal(&rng);
                mu += 0.3 * ts_rng_normal(&rng);
            }
            double mean[3], var[3], lo[3], hi[3];
            ts_kalman_forecast(y, n, &mt, 3, mean, var);
            ts_forecast_interval(mean, var, 3, 0.95, lo, hi);
            if (y[n+2] >= lo[2] && y[n+2] <= hi[2]) cov++;
        }
        printf("  Kalman LL 95%% coverage h=3 (true params): %.3f "
               "(%d reps)\n", (double)cov/reps, reps);
        CHECK((double)cov/reps > 0.92 && (double)cov/reps < 0.98,
              "Kalman coverage near 95%% (true params)");

        int reps2 = 300, cov2 = 0;
        for (int r = 0; r < reps2; r++) {
            ts_rng_seed(&rng, 50000 + (uint64_t)r);
            double mu = 0.0;
            for (int t = 0; t < n + 3; t++) {
                y[t] = mu + ts_rng_normal(&rng);
                mu += 0.3 * ts_rng_normal(&rng);
            }
            ts_kalman_model m;
            ts_kalman_fit(y, n, 0, &m);
            double mean[3], var[3], lo[3], hi[3];
            ts_kalman_forecast(y, n, &m, 3, mean, var);
            ts_forecast_interval(mean, var, 3, 0.95, lo, hi);
            if (y[n+2] >= lo[2] && y[n+2] <= hi[2]) cov2++;
        }
        printf("  Kalman LL 95%% coverage h=3 (estimated params): %.3f "
               "(%d reps)\n", (double)cov2/reps2, reps2);
        CHECK((double)cov2/reps2 > 0.88 && (double)cov2/reps2 < 0.99,
              "Kalman coverage near 95%% (estimated params)");
        free(y);
    }

    printf(failures ? "\n%d FAILURES\n" : "\nALL PASS\n", failures);
    return failures ? 1 : 0;
}
