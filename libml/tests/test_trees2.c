/* test_trees2.c - histogram GBM + permutation importance. Fixed seeds. */
#include "libml.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static void check(const char *name, int ok, double value) {
    printf("%s %-42s %.4f\n", ok ? "PASS" : "FAIL", name, value);
    if (!ok) failures++;
}
static double unif(MlRng *r, double lo, double hi) {
    return lo + (hi - lo) * ml_rng_uniform(r);
}


/* local metrics: the prescribed link line only has tensor.c (RNG),
 * ml_r2/ml_accuracy/ml_mse live in other translation units. */
static double local_r2(const double *yt, const double *yp, int n) {
    double mean = 0, ss_res = 0, ss_tot = 0;
    for (int i = 0; i < n; i++) mean += yt[i];
    mean /= n;
    for (int i = 0; i < n; i++) {
        ss_res += (yt[i] - yp[i]) * (yt[i] - yp[i]);
        ss_tot += (yt[i] - mean) * (yt[i] - mean);
    }
    return 1.0 - ss_res / ss_tot;
}
static double local_accuracy(const int *yt, const int *yp, int n) {
    int ok = 0;
    for (int i = 0; i < n; i++) ok += (yt[i] == yp[i]);
    return (double)ok / n;
}
static double local_mse(const double *yt, const double *yp, int n) {
    double se = 0;
    for (int i = 0; i < n; i++) se += (yt[i] - yp[i]) * (yt[i] - yp[i]);
    return se / n;
}

/* score ctx for permutation importance: R2 of a hist-GBM regressor */
typedef struct { const MlHistGbm *m; const double *y; int d; } R2Ctx;
static double r2_score(void *ctx_, const double *X, int n) {
    R2Ctx *c = ctx_;
    double *pred = malloc((size_t)n * sizeof(double));
    ml_hist_gbm_predict(c->m, X, n, pred);
    double s = local_r2(c->y, pred, n);
    free(pred);
    return s;
}

int main(void) {
    /* ---------- 1. regression + impurity/permutation importance ---- */
    {
        MlRng rng; ml_rng_seed(&rng, 42);
        int n = 800, nt = 400, d = 5;
        double *X = malloc((size_t)n * d * sizeof(double));
        double *y = malloc((size_t)n * sizeof(double));
        double *Xt = malloc((size_t)nt * d * sizeof(double));
        double *yt = malloc((size_t)nt * sizeof(double));
        for (int i = 0; i < n + nt; i++) {
            double *x = (i < n) ? &X[(size_t)i * d] : &Xt[(size_t)(i - n) * d];
            for (int j = 0; j < d; j++) x[j] = unif(&rng, -2, 2);
            /* x0 dominant, x1/x2 weaker, x3/x4 pure noise */
            double v = 4.0 * sin(2.5 * x[0]) + x[1] * x[1] - 0.5 * x[2] +
                       0.1 * ml_rng_normal(&rng);
            if (i < n) y[i] = v; else yt[i - n] = v;
        }
        MlHistGbmConfig cfg = ml_hist_gbm_default_config();
        cfg.n_estimators = 300; cfg.learning_rate = 0.08;
        cfg.max_depth = 3; cfg.min_samples_leaf = 5;
        cfg.subsample = 0.8; cfg.max_bins = 64;
        MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                 NULL, NULL, 0, &rng);
        check("regressor fit non-NULL", m != NULL, m ? 1 : 0);
        double *pred = malloc((size_t)nt * sizeof(double));
        ml_hist_gbm_predict(m, Xt, nt, pred);
        double r2 = local_r2(yt, pred, nt);
        check("hist GBM regression R2 > 0.9", r2 > 0.9, r2);
        check("best_iteration == n_estimators (no ES)",
              ml_hist_gbm_best_iteration(m) == 300,
              ml_hist_gbm_best_iteration(m));

        double imp[5];
        ml_hist_gbm_feature_importance(m, imp);
        double sum = 0; int argmax = 0;
        for (int j = 0; j < d; j++) {
            sum += imp[j];
            if (imp[j] > imp[argmax]) argmax = j;
        }
        printf("     impurity importance: %.3f %.3f %.3f %.3f %.3f\n",
               imp[0], imp[1], imp[2], imp[3], imp[4]);
        check("impurity importance sums to 1", fabs(sum - 1.0) < 1e-9, sum);
        check("impurity importance argmax == x0", argmax == 0, argmax);

        R2Ctx ctx = { m, yt, d };
        double pimp[5];
        ml_permutation_importance(r2_score, &ctx, Xt, nt, d, 5, &rng, pimp);
        int pargmax = 0;
        for (int j = 0; j < d; j++)
            if (pimp[j] > pimp[pargmax]) pargmax = j;
        printf("     permutation importance: %.3f %.3f %.3f %.3f %.3f\n",
               pimp[0], pimp[1], pimp[2], pimp[3], pimp[4]);
        check("permutation importance argmax == x0", pargmax == 0, pargmax);
        check("permutation imp x0 >> noise x3",
              pimp[0] > 5.0 * (fabs(pimp[3]) + 0.01), pimp[0]);
        free(pred); ml_hist_gbm_free(m);
        free(X); free(y); free(Xt); free(yt);
    }

    /* ---------- 2. 3-class classification ---------- */
    {
        MlRng rng; ml_rng_seed(&rng, 7);
        int n = 900, nt = 450, d = 4, K = 3;
        double centers[3][2] = {{0, 0}, {3, 0}, {0, 3}};
        double *X = malloc((size_t)n * d * sizeof(double));
        int *y = malloc((size_t)n * sizeof(int));
        double *Xt = malloc((size_t)nt * d * sizeof(double));
        int *yt = malloc((size_t)nt * sizeof(int));
        for (int i = 0; i < n + nt; i++) {
            int c = i % K;
            double *x = (i < n) ? &X[(size_t)i * d] : &Xt[(size_t)(i - n) * d];
            x[0] = centers[c][0] + 0.7 * ml_rng_normal(&rng);
            x[1] = centers[c][1] + 0.7 * ml_rng_normal(&rng);
            x[2] = ml_rng_normal(&rng);
            x[3] = ml_rng_normal(&rng);
            if (i < n) y[i] = c; else yt[i - n] = c;
        }
        MlHistGbmConfig cfg = ml_hist_gbm_default_config();
        cfg.n_estimators = 150; cfg.learning_rate = 0.1;
        cfg.max_depth = 3; cfg.min_samples_leaf = 5; cfg.subsample = 0.9;
        MlHistGbm *m = ml_hist_gbm_classifier_fit(X, y, n, d, K, &cfg,
                                                  NULL, NULL, 0, &rng);
        check("classifier fit non-NULL", m != NULL, m ? 1 : 0);
        int *pred = malloc((size_t)nt * sizeof(int));
        ml_hist_gbm_predict_class(m, Xt, nt, pred);
        double acc = local_accuracy(yt, pred, nt);
        check("3-class accuracy > 0.9", acc > 0.9, acc);
        double *proba = malloc((size_t)nt * K * sizeof(double));
        ml_hist_gbm_predict_proba(m, Xt, nt, proba);
        double max_dev = 0;
        for (int i = 0; i < nt; i++) {
            double s = proba[i * K] + proba[i * K + 1] + proba[i * K + 2];
            if (fabs(s - 1.0) > max_dev) max_dev = fabs(s - 1.0);
        }
        check("proba rows sum to 1", max_dev < 1e-9, max_dev);
        free(pred); free(proba); ml_hist_gbm_free(m);
        free(X); free(y); free(Xt); free(yt);
    }

    /* ---------- 3. NaN missingness carries the label ---------- */
    {
        /* y=1: x0 is NaN 80% of the time; y=0: x0 always present.
         * When present x0 ~ N(0,1) for both classes, other features
         * noise - so only the missingness pattern is informative.
         * Bayes accuracy ~0.9; a model ignoring NaN gets ~0.5. */
        MlRng rng; ml_rng_seed(&rng, 123);
        int n = 1000, nt = 500, d = 3;
        double *X = malloc((size_t)n * d * sizeof(double));
        int *y = malloc((size_t)n * sizeof(int));
        double *Xt = malloc((size_t)nt * d * sizeof(double));
        int *yt = malloc((size_t)nt * sizeof(int));
        for (int i = 0; i < n + nt; i++) {
            int c = (ml_rng_uniform(&rng) < 0.5) ? 1 : 0;
            double *x = (i < n) ? &X[(size_t)i * d] : &Xt[(size_t)(i - n) * d];
            x[0] = (c == 1 && ml_rng_uniform(&rng) < 0.8)
                       ? NAN : ml_rng_normal(&rng);
            x[1] = ml_rng_normal(&rng);
            x[2] = ml_rng_normal(&rng);
            if (i < n) y[i] = c; else yt[i - n] = c;
        }
        MlHistGbmConfig cfg = ml_hist_gbm_default_config();
        cfg.n_estimators = 100; cfg.learning_rate = 0.1;
        cfg.max_depth = 2; cfg.min_samples_leaf = 10;
        MlHistGbm *m = ml_hist_gbm_classifier_fit(X, y, n, d, 2, &cfg,
                                                  NULL, NULL, 0, &rng);
        int *pred = malloc((size_t)nt * sizeof(int));
        ml_hist_gbm_predict_class(m, Xt, nt, pred);
        double acc = local_accuracy(yt, pred, nt);
        check("NaN-informative accuracy > 0.75 (random 0.5)", acc > 0.75, acc);
        /* a fully-NaN row must still produce finite probabilities */
        double nan_row[3] = {NAN, NAN, NAN}, pr[2];
        ml_hist_gbm_predict_proba(m, nan_row, 1, pr);
        check("all-NaN row proba finite, favours class 1",
              isfinite(pr[0]) && isfinite(pr[1]) && pr[1] > pr[0], pr[1]);
        free(pred); ml_hist_gbm_free(m);
        free(X); free(y); free(Xt); free(yt);
    }

    /* ---------- 4. native categorical feature ---------- */
    {
        /* label determined purely by category code in {1,3} vs rest;
         * numeric features are noise. Code order is non-monotonic in
         * the label, so a numeric threshold split cannot solve it. */
        MlRng rng; ml_rng_seed(&rng, 99);
        int n = 1000, nt = 500, d = 3;
        double *X = malloc((size_t)n * d * sizeof(double));
        int *y = malloc((size_t)n * sizeof(int));
        double *Xt = malloc((size_t)nt * d * sizeof(double));
        int *yt = malloc((size_t)nt * sizeof(int));
        for (int i = 0; i < n + nt; i++) {
            int code = ml_rng_int(&rng, 5);
            double *x = (i < n) ? &X[(size_t)i * d] : &Xt[(size_t)(i - n) * d];
            x[0] = code;
            x[1] = ml_rng_normal(&rng);
            x[2] = ml_rng_normal(&rng);
            int c = (code == 1 || code == 3) ? 1 : 0;
            if (i < n) y[i] = c; else yt[i - n] = c;
        }
        int categorical[3] = {1, 0, 0};
        MlHistGbmConfig cfg = ml_hist_gbm_default_config();
        cfg.n_estimators = 100; cfg.learning_rate = 0.1;
        cfg.max_depth = 3; cfg.min_samples_leaf = 5;
        cfg.categorical = categorical;
        MlHistGbm *m = ml_hist_gbm_classifier_fit(X, y, n, d, 2, &cfg,
                                                  NULL, NULL, 0, &rng);
        int *pred = malloc((size_t)nt * sizeof(int));
        ml_hist_gbm_predict_class(m, Xt, nt, pred);
        double acc = local_accuracy(yt, pred, nt);
        check("categorical accuracy > 0.9", acc > 0.9, acc);
        double imp[3];
        ml_hist_gbm_feature_importance(m, imp);
        check("categorical feature importance dominant", imp[0] > 0.9, imp[0]);
        /* unseen category code: must not crash, finite proba */
        double unseen[3] = {42, 0, 0}, pr[2];
        ml_hist_gbm_predict_proba(m, unseen, 1, pr);
        check("unseen category proba finite",
              isfinite(pr[0]) && isfinite(pr[1]), pr[0] + pr[1]);
        free(pred); ml_hist_gbm_free(m);
        free(X); free(y); free(Xt); free(yt);
    }

    /* ---------- 5. early stopping on overfitting setup ---------- */
    {
        MlRng rng; ml_rng_seed(&rng, 2024);
        int n = 150, nv = 400, d = 8;
        double *X = malloc((size_t)n * d * sizeof(double));
        double *y = malloc((size_t)n * sizeof(double));
        double *Xv = malloc((size_t)nv * d * sizeof(double));
        double *yv = malloc((size_t)nv * sizeof(double));
        for (int i = 0; i < n + nv; i++) {
            double *x = (i < n) ? &X[(size_t)i * d] : &Xv[(size_t)(i - n) * d];
            for (int j = 0; j < d; j++) x[j] = ml_rng_normal(&rng);
            double v = x[0] + 1.5 * ml_rng_normal(&rng); /* mostly noise */
            if (i < n) y[i] = v; else yv[i - n] = v;
        }
        MlHistGbmConfig cfg = ml_hist_gbm_default_config();
        cfg.n_estimators = 500; cfg.learning_rate = 0.1;
        cfg.max_depth = 6; cfg.min_samples_leaf = 1;
        cfg.early_stopping_rounds = 20;
        MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                 Xv, yv, nv, &rng);
        int best = ml_hist_gbm_best_iteration(m);
        printf("     early stopping: best_iteration=%d of 500\n", best);
        check("early stopping best_iteration in [1,500)",
              best >= 1 && best < 500, best);
        double *pred = malloc((size_t)nv * sizeof(double));
        ml_hist_gbm_predict(m, Xv, nv, pred);
        double mse = local_mse(yv, pred, nv);
        /* truncated model should beat predicting the train mean by a
         * wide margin on val (noise var 2.25 + signal var 1) */
        check("early-stopped val MSE < 3.0", mse < 3.0, mse);
        free(pred); ml_hist_gbm_free(m);
        free(X); free(y); free(Xv); free(yv);
    }

    printf("%s (%d failures)\n", failures ? "FAIL" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
