/* bench_gbm.c - histogram GBM benchmark, 100k x 20 synthetic.
 * Not part of make test. Build: make bench_gbm && ./bench_gbm
 * Compares level/leaf-wise growth and 1 vs all threads.
 * (Pre-upgrade engine, same data/config, measured 2027-01-01 on
 * the dev VM: fit 8.7s single-threaded, R2 0.955.) */
#include "libml.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}
int main(void) {
    int n = 100000, d = 20, nt = 20000;
    double *X = malloc((size_t)n * d * 8), *y = malloc(n * 8);
    double *Xt = malloc((size_t)nt * d * 8), *yt = malloc(nt * 8);
    double *p = malloc(nt * 8);
    MlRng rng; ml_rng_seed(&rng, 42);
    for (int i = 0; i < n + nt; i++) {
        double *x = i < n ? &X[(size_t)i * d] : &Xt[(size_t)(i - n) * d];
        for (int j = 0; j < d; j++) x[j] = ml_rng_normal(&rng);
        double v = 3 * sin(2 * x[0]) + x[1] * x[2] - 2 * (x[3] > 0) +
                   x[4] * x[4] + 0.5 * x[5] * x[6] +
                   0.5 * ml_rng_normal(&rng);
        if (i < n) y[i] = v; else yt[i - n] = v;
    }
    struct { const char *name; int leaf, threads, leaves; } cfgs[] = {
        {"level-wise 1 thread ", 0, 1, 31},
        {"level-wise all thr  ", 0, 0, 31},
        {"leaf-wise31 1 thread", 1, 1, 31},
        {"leaf-wise31 all thr ", 1, 0, 31},
        {"leaf-wise15 all thr ", 1, 0, 15},
    };
    printf("max_threads=%d  n=%d d=%d trees=200 depth=6 bins=255\n",
           ml_hist_gbm_max_threads(), n, d);
    for (int t = 0; t < 5; t++) {
        MlHistGbmConfig cfg = ml_hist_gbm_default_config();
        cfg.n_estimators = 200; cfg.learning_rate = 0.08;
        cfg.max_depth = 6; cfg.min_samples_leaf = 20; cfg.max_bins = 255;
        cfg.growth_policy = cfgs[t].leaf ? ML_GBM_GROW_LEAF
                                         : ML_GBM_GROW_LEVEL;
        cfg.num_leaves = cfgs[t].leaves;
        cfg.n_threads = cfgs[t].threads;
        MlRng r; ml_rng_seed(&r, 1);
        double t0 = now();
        MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                 NULL, NULL, 0, &r);
        double t1 = now();
        ml_hist_gbm_predict(m, Xt, nt, p);
        double t2 = now();
        double mean = 0, sr = 0, st = 0;
        for (int i = 0; i < nt; i++) mean += yt[i];
        mean /= nt;
        for (int i = 0; i < nt; i++) {
            sr += (yt[i] - p[i]) * (yt[i] - p[i]);
            st += (yt[i] - mean) * (yt[i] - mean);
        }
        printf("%s fit %.3fs predict %.3fs R2 %.4f splits %d\n",
               cfgs[t].name, t1 - t0, t2 - t1, 1 - sr / st,
               ml_hist_gbm_n_splits(m));
        ml_hist_gbm_free(m);
    }
    return 0;
}
