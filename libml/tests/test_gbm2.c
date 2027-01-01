/* test_gbm2.c - XGBoost/LightGBM/CatBoost-style GBM upgrade.
 * Fixed seeds throughout. */
#include "libml.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static void check(const char *name, int ok, double value) {
    printf("%s %-52s %.4f\n", ok ? "PASS" : "FAIL", name, value);
    if (!ok) failures++;
}
static double unif(MlRng *r, double lo, double hi) {
    return lo + (hi - lo) * ml_rng_uniform(r);
}
static double local_r2(const double *yt, const double *yp, int n) {
    double mean = 0, sr = 0, st = 0;
    for (int i = 0; i < n; i++) mean += yt[i];
    mean /= n;
    for (int i = 0; i < n; i++) {
        sr += (yt[i] - yp[i]) * (yt[i] - yp[i]);
        st += (yt[i] - mean) * (yt[i] - mean);
    }
    return 1.0 - sr / st;
}
static double local_mse(const double *yt, const double *yp, int n) {
    double se = 0;
    for (int i = 0; i < n; i++) se += (yt[i] - yp[i]) * (yt[i] - yp[i]);
    return se / n;
}
static double max_abs(const double *v, int n) {
    double m = 0;
    for (int i = 0; i < n; i++) if (fabs(v[i]) > m) m = fabs(v[i]);
    return m;
}

/* nonlinear regression data, x0..x2 signal, rest noise */
static void gen_reg(MlRng *rng, double *X, double *y, int n, int d) {
    for (int i = 0; i < n; i++) {
        double *x = &X[(size_t)i * d];
        for (int j = 0; j < d; j++) x[j] = unif(rng, -2, 2);
        y[i] = 4.0 * sin(2.5 * x[0]) + x[1] * x[1] - 0.5 * x[2] +
               0.3 * ml_rng_normal(rng);
    }
}

int main(void) {
    printf("max_threads=%d\n", ml_hist_gbm_max_threads());

    /* ---------- 1. reg_lambda / reg_alpha / max_delta_step shrink -- */
    {
        MlRng rng; ml_rng_seed(&rng, 42);
        int n = 600, d = 5;
        double *X = malloc((size_t)n * d * 8), *y = malloc(n * 8);
        gen_reg(&rng, X, y, n, d);
        double *pred = malloc(n * 8);
        double amp[4];
        const char *names[4] = {"base", "lambda=500", "alpha=200",
                                "max_delta=0.05"};
        for (int t = 0; t < 4; t++) {
            MlHistGbmConfig cfg = ml_hist_gbm_default_config();
            cfg.n_estimators = 10; cfg.learning_rate = 0.3;
            cfg.max_depth = 3; cfg.min_samples_leaf = 5; cfg.n_threads = 1;
            if (t == 1) cfg.reg_lambda = 500.0;
            if (t == 2) cfg.reg_alpha = 200.0;
            if (t == 3) cfg.max_delta_step = 0.05;
            MlRng r; ml_rng_seed(&r, 1);
            MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                     NULL, NULL, 0, &r);
            ml_hist_gbm_predict(m, X, n, pred);
            double mean = 0;
            for (int i = 0; i < n; i++) mean += y[i];
            mean /= n;
            double dev = 0;
            for (int i = 0; i < n; i++)
                if (fabs(pred[i] - mean) > dev) dev = fabs(pred[i] - mean);
            amp[t] = dev;
            printf("     %-14s max|pred-mean|=%.3f splits=%d\n",
                   names[t], dev, ml_hist_gbm_n_splits(m));
            ml_hist_gbm_free(m);
        }
        check("reg_lambda=500 shrinks predictions", amp[1] < 0.5 * amp[0],
              amp[1] / amp[0]);
        check("reg_alpha=200 shrinks predictions", amp[2] < 0.5 * amp[0],
              amp[2] / amp[0]);
        /* 10 trees * lr 0.3 * 0.05 = 0.15 max deviation */
        check("max_delta_step bounds total step", amp[3] <= 0.15 + 1e-9,
              amp[3]);
        free(X); free(y); free(pred);
    }

    /* ---------- 2. gamma / min_child_weight reduce splits ---------- */
    {
        MlRng rng; ml_rng_seed(&rng, 43);
        int n = 600, d = 5;
        double *X = malloc((size_t)n * d * 8), *y = malloc(n * 8);
        gen_reg(&rng, X, y, n, d);
        int splits[3];
        for (int t = 0; t < 3; t++) {
            MlHistGbmConfig cfg = ml_hist_gbm_default_config();
            cfg.n_estimators = 20; cfg.learning_rate = 0.1;
            cfg.max_depth = 4; cfg.min_samples_leaf = 2; cfg.n_threads = 1;
            if (t == 1) cfg.gamma = 5.0;
            if (t == 2) cfg.gamma = 1e9;
            MlRng r; ml_rng_seed(&r, 1);
            MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                     NULL, NULL, 0, &r);
            splits[t] = ml_hist_gbm_n_splits(m);
            ml_hist_gbm_free(m);
        }
        printf("     splits gamma=0:%d gamma=5:%d gamma=1e9:%d\n",
               splits[0], splits[1], splits[2]);
        check("gamma=5 fewer splits than gamma=0", splits[1] < splits[0],
              splits[1]);
        check("gamma huge -> no splits at all", splits[2] == 0, splits[2]);

        /* min_child_weight: regressor h=1, so mcw=200 with n=600
         * forbids splits leaving <200 rows in a child */
        MlHistGbmConfig cfg = ml_hist_gbm_default_config();
        cfg.n_estimators = 5; cfg.max_depth = 6; cfg.min_samples_leaf = 1;
        cfg.min_child_weight = 200.0; cfg.n_threads = 1;
        MlRng r; ml_rng_seed(&r, 1);
        MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                 NULL, NULL, 0, &r);
        int max_leaves = 0;
        for (int t = 0; t < ml_hist_gbm_n_trees(m); t++) {
            int lv = ml_hist_gbm_tree_leaves(m, t);
            if (lv > max_leaves) max_leaves = lv;
        }
        /* each leaf >=200 rows of 600 -> at most 3 leaves */
        check("min_child_weight=200 caps leaves <=3", max_leaves <= 3,
              max_leaves);
        ml_hist_gbm_free(m);
        free(X); free(y);
    }

    /* ---------- 3. leaf-wise growth ------------------------------- */
    {
        MlRng rng; ml_rng_seed(&rng, 44);
        int n = 1500, nt = 750, d = 6;
        double *X = malloc((size_t)n * d * 8), *y = malloc(n * 8);
        double *Xt = malloc((size_t)nt * d * 8), *yt = malloc(nt * 8);
        gen_reg(&rng, X, y, n, d);
        gen_reg(&rng, Xt, yt, nt, d);
        double *pred = malloc(nt * 8);
        double r2_level = 0, r2_leaf = 0;
        for (int t = 0; t < 2; t++) {
            MlHistGbmConfig cfg = ml_hist_gbm_default_config();
            cfg.n_estimators = 150; cfg.learning_rate = 0.08;
            cfg.max_depth = 6; cfg.min_samples_leaf = 10;
            cfg.n_threads = 1;
            if (t == 1) {
                cfg.growth_policy = ML_GBM_GROW_LEAF;
                cfg.num_leaves = 15;
            }
            MlRng r; ml_rng_seed(&r, 2);
            MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                     NULL, NULL, 0, &r);
            ml_hist_gbm_predict(m, Xt, nt, pred);
            double r2 = local_r2(yt, pred, nt);
            int max_leaves = 0;
            for (int tt = 0; tt < ml_hist_gbm_n_trees(m); tt++) {
                int lv = ml_hist_gbm_tree_leaves(m, tt);
                if (lv > max_leaves) max_leaves = lv;
            }
            printf("     %s R2=%.4f max_leaves/tree=%d\n",
                   t ? "leaf-wise(15)" : "level-wise   ", r2, max_leaves);
            if (t == 0) r2_level = r2;
            else {
                r2_leaf = r2;
                check("leaf-wise respects num_leaves=15", max_leaves <= 15,
                      max_leaves);
                check("leaf-wise actually grows to ~15 leaves",
                      max_leaves >= 13, max_leaves);
            }
            ml_hist_gbm_free(m);
        }
        check("leaf-wise R2 competitive with level-wise",
              r2_leaf > r2_level - 0.05 && r2_leaf > 0.9, r2_leaf);
        free(X); free(y); free(Xt); free(yt); free(pred);
    }

    /* ---------- 4. subsample/colsample reproducibility ------------ */
    {
        MlRng rng; ml_rng_seed(&rng, 45);
        int n = 800, d = 8;
        double *X = malloc((size_t)n * d * 8), *y = malloc(n * 8);
        gen_reg(&rng, X, y, n, d);
        double *p1 = malloc(n * 8), *p2 = malloc(n * 8), *p3 = malloc(n * 8);
        for (int t = 0; t < 3; t++) {
            MlHistGbmConfig cfg = ml_hist_gbm_default_config();
            cfg.n_estimators = 60; cfg.learning_rate = 0.1;
            cfg.max_depth = 4; cfg.min_samples_leaf = 5;
            cfg.subsample = 0.6; cfg.colsample_bytree = 0.5;
            cfg.colsample_bylevel = 0.7; cfg.n_threads = 1;
            MlRng r; ml_rng_seed(&r, t == 2 ? 999 : 77);
            MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                     NULL, NULL, 0, &r);
            ml_hist_gbm_predict(m, X, n, t == 0 ? p1 : t == 1 ? p2 : p3);
            ml_hist_gbm_free(m);
        }
        double d_same = 0, d_diff = 0;
        for (int i = 0; i < n; i++) {
            if (fabs(p1[i] - p2[i]) > d_same) d_same = fabs(p1[i] - p2[i]);
            if (fabs(p1[i] - p3[i]) > d_diff) d_diff = fabs(p1[i] - p3[i]);
        }
        check("subsample/colsample same seed identical", d_same == 0, d_same);
        check("different seed -> different model", d_diff > 1e-6, d_diff);
        free(X); free(y); free(p1); free(p2); free(p3);
    }

    /* ---------- 5. multithread identical to single thread --------- */
    {
        MlRng rng; ml_rng_seed(&rng, 46);
        int n = 60000, d = 12; /* > block-histogram threshold */
        double *X = malloc((size_t)n * d * 8), *y = malloc(n * 8);
        gen_reg(&rng, X, y, n, d);
        double *p1 = malloc(n * 8), *p4 = malloc(n * 8);
        for (int t = 0; t < 2; t++) {
            MlHistGbmConfig cfg = ml_hist_gbm_default_config();
            cfg.n_estimators = 40; cfg.learning_rate = 0.1;
            cfg.max_depth = 6; cfg.min_samples_leaf = 10;
            cfg.n_threads = t == 0 ? 1 : 4;
            MlRng r; ml_rng_seed(&r, 3);
            MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                     NULL, NULL, 0, &r);
            ml_hist_gbm_predict(m, X, n, t == 0 ? p1 : p4);
            ml_hist_gbm_free(m);
        }
        double dmax = 0;
        for (int i = 0; i < n; i++)
            if (fabs(p1[i] - p4[i]) > dmax) dmax = fabs(p1[i] - p4[i]);
        check("n_threads=4 predictions identical to 1 thread",
              dmax == 0, dmax);
        free(X); free(y); free(p1); free(p4);
    }

    /* ---------- 6. ordered target encoding: no leakage ------------ */
    {
        /* two rows, same code, y = 0 and 100. Whichever comes first
         * in the permutation gets exactly the prior (50); the second
         * gets (first_y + 1*50)/2 = 25 or 75 - never using its own y
         * (which would give 100/3 or 200/3 with prior weight 1 if
         * own target leaked as (0+100+50)/3=50 both). */
        int codes[2] = {7, 7};
        double y[2] = {0.0, 100.0}, out[2];
        MlRng r; ml_rng_seed(&r, 5);
        int rc = ml_ordered_target_encode(codes, y, 2, 1.0, &r, out);
        check("ordered encode rc=0", rc == 0, rc);
        int one_prior = (out[0] == 50.0) != (out[1] == 50.0);
        double other = out[0] == 50.0 ? out[1] : out[0];
        check("first-in-permutation gets exact prior", one_prior,
              out[0] + out[1]);
        check("second uses only the first row's target",
              other == 25.0 || other == 75.0, other);
        /* many rows: encoding of a code with constant y=c must stay
         * between prior and c, approaching c */
        int n = 2000;
        int *c2 = malloc(n * sizeof(int));
        double *y2 = malloc(n * 8), *o2 = malloc(n * 8);
        for (int i = 0; i < n; i++) {
            c2[i] = i % 2;
            y2[i] = (i % 2) ? 10.0 : -10.0;
        }
        ml_rng_seed(&r, 6);
        ml_ordered_target_encode(c2, y2, n, 1.0, &r, o2);
        double lo = 1e300, hi = -1e300;
        for (int i = 0; i < n; i++) {
            if (c2[i] == 1 && o2[i] < lo) lo = o2[i];
            if (c2[i] == 0 && o2[i] > hi) hi = o2[i];
        }
        check("ordered encodings stay on correct side of prior",
              lo >= 0 && hi <= 0, lo - hi);
        free(c2); free(y2); free(o2);
    }

    /* ---------- 7. categorical: native vs ordered encoding -------- */
    {
        /* 40 categories, each with its own mean; numeric noise.
         * Ordered encoding should learn this with far fewer splits
         * than one-vs-rest, and both should beat chance. */
        MlRng rng; ml_rng_seed(&rng, 47);
        int n = 4000, nt = 2000, d = 3, ncat = 40;
        double *cat_mean = malloc(ncat * 8);
        for (int c = 0; c < ncat; c++) cat_mean[c] = unif(&rng, -3, 3);
        double *X = malloc((size_t)n * d * 8), *y = malloc(n * 8);
        double *Xt = malloc((size_t)nt * d * 8), *yt = malloc(nt * 8);
        for (int i = 0; i < n + nt; i++) {
            int c = ml_rng_int(&rng, ncat);
            double *x = i < n ? &X[(size_t)i * d] : &Xt[(size_t)(i - n) * d];
            x[0] = c; x[1] = ml_rng_normal(&rng); x[2] = ml_rng_normal(&rng);
            double v = cat_mean[c] + 0.3 * ml_rng_normal(&rng);
            if (i < n) y[i] = v; else yt[i - n] = v;
        }
        int categorical[3] = {1, 0, 0};
        double *pred = malloc(nt * 8);
        double r2s[2]; int splits[2];
        for (int t = 0; t < 2; t++) {
            MlHistGbmConfig cfg = ml_hist_gbm_default_config();
            cfg.n_estimators = 100; cfg.learning_rate = 0.1;
            cfg.max_depth = 4; cfg.min_samples_leaf = 10;
            cfg.categorical = categorical; cfg.n_threads = 1;
            cfg.categorical_encoding = t == 0 ? ML_GBM_CAT_NATIVE
                                              : ML_GBM_CAT_ORDERED_TARGET;
            MlRng r; ml_rng_seed(&r, 8);
            MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                     NULL, NULL, 0, &r);
            ml_hist_gbm_predict(m, Xt, nt, pred);
            r2s[t] = local_r2(yt, pred, nt);
            splits[t] = ml_hist_gbm_n_splits(m);
            /* unseen category: finite prediction */
            double unseen[3] = {999, 0, 0}, pu;
            ml_hist_gbm_predict(m, unseen, 1, &pu);
            if (t == 1)
                check("ordered enc unseen category finite", isfinite(pu), pu);
            ml_hist_gbm_free(m);
        }
        printf("     categorical R2 native=%.4f ordered=%.4f splits %d/%d\n",
               r2s[0], r2s[1], splits[0], splits[1]);
        check("ordered encoding R2 > 0.9", r2s[1] > 0.9, r2s[1]);
        check("ordered encoding competitive with native",
              r2s[1] > r2s[0] - 0.05, r2s[1] - r2s[0]);
        free(cat_mean); free(X); free(y); free(Xt); free(yt); free(pred);
    }

    /* ---------- 8. oblivious trees -------------------------------- */
    {
        MlRng rng; ml_rng_seed(&rng, 48);
        int n = 1500, nt = 750, d = 6;
        double *X = malloc((size_t)n * d * 8), *y = malloc(n * 8);
        double *Xt = malloc((size_t)nt * d * 8), *yt = malloc(nt * 8);
        gen_reg(&rng, X, y, n, d);
        gen_reg(&rng, Xt, yt, nt, d);
        MlHistGbmConfig cfg = ml_hist_gbm_default_config();
        cfg.n_estimators = 200; cfg.learning_rate = 0.08;
        cfg.max_depth = 4; cfg.min_samples_leaf = 10;
        cfg.oblivious = 1; cfg.n_threads = 1;
        MlRng r; ml_rng_seed(&r, 9);
        MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                 NULL, NULL, 0, &r);
        double *pred = malloc(nt * 8);
        ml_hist_gbm_predict(m, Xt, nt, pred);
        double r2 = local_r2(yt, pred, nt);
        int leaves0 = ml_hist_gbm_tree_leaves(m, 0);
        printf("     oblivious R2=%.4f leaves/tree0=%d (2^4=16)\n",
               r2, leaves0);
        check("oblivious R2 > 0.85", r2 > 0.85, r2);
        check("oblivious tree is complete (16 leaves)", leaves0 == 16,
              leaves0);
        free(pred); ml_hist_gbm_free(m);
        free(X); free(y); free(Xt); free(yt);
    }

    /* ---------- 9. monotone constraints --------------------------- */
    {
        /* y decreasing in x0 in truth, but training sample has a
         * spurious uptick region; unconstrained model will violate
         * monotonicity somewhere on a dense grid, constrained +1
         * model must be exactly non-decreasing in x0. */
        MlRng rng; ml_rng_seed(&rng, 49);
        int n = 800, d = 3;
        double *X = malloc((size_t)n * d * 8), *y = malloc(n * 8);
        for (int i = 0; i < n; i++) {
            double *x = &X[(size_t)i * d];
            x[0] = unif(&rng, -2, 2);
            x[1] = ml_rng_normal(&rng);
            x[2] = ml_rng_normal(&rng);
            y[i] = 2.0 * x[0] + 0.5 * x[1] + 0.8 * ml_rng_normal(&rng);
        }
        int mono[3] = {1, 0, 0};
        double worst_viol = 0, r2 = 0;
        for (int t = 0; t < 2; t++) {
            MlHistGbmConfig cfg = ml_hist_gbm_default_config();
            cfg.n_estimators = 100; cfg.learning_rate = 0.1;
            cfg.max_depth = 4; cfg.min_samples_leaf = 5;
            cfg.n_threads = 1;
            if (t == 1) cfg.monotone_constraints = mono;
            MlRng r; ml_rng_seed(&r, 10);
            MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                     NULL, NULL, 0, &r);
            /* dense grid over x0, x1=x2=0 */
            int ng = 401;
            double *grid = malloc((size_t)ng * d * 8);
            double *gp = malloc(ng * 8);
            for (int i = 0; i < ng; i++) {
                grid[(size_t)i * d] = -2.5 + 5.0 * i / (ng - 1);
                grid[(size_t)i * d + 1] = 0;
                grid[(size_t)i * d + 2] = 0;
            }
            ml_hist_gbm_predict(m, grid, ng, gp);
            double viol = 0;
            for (int i = 1; i < ng; i++)
                if (gp[i - 1] - gp[i] > viol) viol = gp[i - 1] - gp[i];
            double *pred = malloc(n * 8);
            ml_hist_gbm_predict(m, X, n, pred);
            if (t == 1) { worst_viol = viol; r2 = local_r2(y, pred, n); }
            printf("     monotone %s max decrease on grid=%.2e\n",
                   t ? "on " : "off", viol);
            free(grid); free(gp); free(pred);
            ml_hist_gbm_free(m);
        }
        check("monotone +1: exactly non-decreasing in x0",
              worst_viol <= 1e-12, worst_viol);
        check("monotone model still fits (train R2 > 0.8)", r2 > 0.8, r2);
        free(X); free(y);
    }

    /* ---------- 10. DART ------------------------------------------ */
    {
        MlRng rng; ml_rng_seed(&rng, 50);
        int n = 1200, nt = 600, d = 6;
        double *X = malloc((size_t)n * d * 8), *y = malloc(n * 8);
        double *Xt = malloc((size_t)nt * d * 8), *yt = malloc(nt * 8);
        gen_reg(&rng, X, y, n, d);
        gen_reg(&rng, Xt, yt, nt, d);
        double *pred = malloc(nt * 8);
        double r2s[2];
        for (int t = 0; t < 2; t++) {
            MlHistGbmConfig cfg = ml_hist_gbm_default_config();
            cfg.n_estimators = 200; cfg.learning_rate = 0.1;
            cfg.max_depth = 4; cfg.min_samples_leaf = 5;
            cfg.n_threads = 1;
            /* DART dropout replaces shrinkage: it needs lr ~ 1
             * (at lr=0.1 the rescaled tree weights saturate and the
             * model underfits - verified, R2 0.67). */
            if (t == 1) { cfg.dart = 1; cfg.dart_rate = 0.1;
                          cfg.learning_rate = 1.0; }
            MlRng r; ml_rng_seed(&r, 11);
            MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                     NULL, NULL, 0, &r);
            ml_hist_gbm_predict(m, Xt, nt, pred);
            r2s[t] = local_r2(yt, pred, nt);
            check(t ? "DART predictions finite" : "plain predictions finite",
                  isfinite(max_abs(pred, nt)), max_abs(pred, nt));
            ml_hist_gbm_free(m);
        }
        printf("     R2 plain=%.4f DART=%.4f\n", r2s[0], r2s[1]);
        check("DART R2 > 0.9 and competitive", r2s[1] > 0.9 &&
              r2s[1] > r2s[0] - 0.05, r2s[1]);
        free(X); free(y); free(Xt); free(yt); free(pred);
    }

    /* ---------- 11. regularisation prevents overfit --------------- */
    {
        /* small n, many noise features, deep trees, many rounds:
         * unregularised overfits; lambda+gamma+colsample should
         * generalise better on held-out data. */
        MlRng rng; ml_rng_seed(&rng, 51);
        int n = 400, nt = 2000, d = 20;
        double *X = malloc((size_t)n * d * 8), *y = malloc(n * 8);
        double *Xt = malloc((size_t)nt * d * 8), *yt = malloc(nt * 8);
        for (int i = 0; i < n + nt; i++) {
            double *x = i < n ? &X[(size_t)i * d] : &Xt[(size_t)(i - n) * d];
            for (int j = 0; j < d; j++) x[j] = ml_rng_normal(&rng);
            double v = x[0] + 0.5 * x[1] + ml_rng_normal(&rng);
            if (i < n) y[i] = v; else yt[i - n] = v;
        }
        double *pred = malloc(nt * 8);
        double mses[2];
        for (int t = 0; t < 2; t++) {
            MlHistGbmConfig cfg = ml_hist_gbm_default_config();
            cfg.n_estimators = 300; cfg.learning_rate = 0.1;
            cfg.max_depth = 6; cfg.min_samples_leaf = 1;
            cfg.reg_lambda = 0.0; cfg.n_threads = 1;
            if (t == 1) {
                cfg.reg_lambda = 50.0; cfg.gamma = 2.0;
                cfg.colsample_bytree = 0.3; cfg.subsample = 0.7;
                cfg.min_child_weight = 20.0; cfg.max_depth = 4;
            }
            MlRng r; ml_rng_seed(&r, 12);
            MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                     NULL, NULL, 0, &r);
            ml_hist_gbm_predict(m, Xt, nt, pred);
            mses[t] = local_mse(yt, pred, nt);
            ml_hist_gbm_free(m);
        }
        printf("     overfit setup test MSE unreg=%.4f reg=%.4f\n",
               mses[0], mses[1]);
        check("regularised generalises better", mses[1] < mses[0], mses[1]);
        free(X); free(y); free(Xt); free(yt); free(pred);
    }

    printf("%s (%d failures)\n", failures ? "FAIL" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
