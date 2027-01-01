/* HMM tests: parameter recovery, EM monotonicity, Viterbi vs brute
 * force, filtered no-lookahead, Student-t emission. Fixed seeds. */
#include "ts.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { printf("FAIL %s:%d ", __FILE__, __LINE__); \
                   printf(__VA_ARGS__); printf("\n"); fails++; } \
    else { printf("ok   "); printf(__VA_ARGS__); printf("\n"); } \
} while (0)

static double logpdf_gauss(double y, double mu, double var)
{
    return -0.5 * (log(2.0 * 3.14159265358979323846 * var)
                   + (y - mu) * (y - mu) / var);
}

int main(void)
{
    /* --- simulate 2-state Gaussian HMM --- */
    /* state 0: mu=0, sd=0.5; state 1: mu=3, sd=1; A diag .95/.90.
     * Fit sorts states by variance, so order is preserved here. */
    int n = 3000;
    double *y = malloc(sizeof(double) * n);
    int *s_true = malloc(sizeof(int) * n);
    ts_rng rng; ts_rng_seed(&rng, 42);
    int s = 0;
    for (int t = 0; t < n; t++) {
        double u = ts_rng_uniform(&rng);
        if (s == 0 && u > 0.95) s = 1;
        else if (s == 1 && u > 0.90) s = 0;
        s_true[t] = s;
        y[t] = (s ? 3.0 : 0.0) + (s ? 1.0 : 0.5) * ts_rng_normal(&rng);
    }
    ts_hmm_model m;
    double trace[501]; int tl = 0;
    int rc = ts_hmm_fit(y, n, 2, TS_HMM_GAUSSIAN, 0.0, 500, 1e-9, 8, 7,
                        &m, trace, 501, &tl);
    CHECK(rc == 0, "hmm fit rc=%d", rc);
    printf("     mu=(%.3f,%.3f) var=(%.3f,%.3f) A=(%.3f,%.3f) ll=%.2f iters=%d conv=%d\n",
           m.mean[0], m.mean[1], m.var[0], m.var[1],
           m.trans[0], m.trans[TS_HMM_MAX_STATES + 1],
           m.loglik, m.iterations, m.converged);
    CHECK(fabs(m.mean[0]) < 0.15 && fabs(m.mean[1] - 3.0) < 0.2,
          "means recovered");
    CHECK(fabs(m.var[0] - 0.25) < 0.08 && fabs(m.var[1] - 1.0) < 0.25,
          "variances recovered");
    CHECK(m.trans[0] > 0.88 && m.trans[TS_HMM_MAX_STATES + 1] > 0.80,
          "transition persistence recovered");
    CHECK(m.var[0] <= m.var[1], "states sorted by variance");

    /* EM trace monotone (allow fp noise) */
    int mono = 1;
    for (int i = 1; i < tl; i++)
        if (trace[i] < trace[i - 1] - 1e-6 * (fabs(trace[i - 1]) + 1.0))
            mono = 0;
    CHECK(mono && tl > 2, "EM loglik trace monotone (%d points)", tl);
    CHECK(fabs(trace[tl - 1] - m.loglik) < 1e-6, "trace ends at loglik");

    /* fitted loglik at least near truth's */
    ts_hmm_model truth; memset(&truth, 0, sizeof(truth));
    truth.k = 2; truth.emission = TS_HMM_GAUSSIAN;
    truth.pi[0] = 2.0 / 3.0; truth.pi[1] = 1.0 / 3.0;
    truth.trans[0] = 0.95; truth.trans[1] = 0.05;
    truth.trans[TS_HMM_MAX_STATES] = 0.10;
    truth.trans[TS_HMM_MAX_STATES + 1] = 0.90;
    truth.mean[0] = 0.0; truth.mean[1] = 3.0;
    truth.var[0] = 0.25; truth.var[1] = 1.0;
    double ll_truth = ts_hmm_loglik(y, n, &truth, NULL, NULL);
    CHECK(m.loglik > ll_truth - 1.0,
          "fitted ll %.2f >= truth ll %.2f - 1", m.loglik, ll_truth);

    /* filtered / smoothed rows sum to 1; smoothed accuracy vs truth */
    double *filt = malloc(sizeof(double) * n * 2);
    double *smooth = malloc(sizeof(double) * n * 2);
    double ll2 = ts_hmm_loglik(y, n, &m, filt, smooth);
    CHECK(fabs(ll2 - m.loglik) < 1e-6, "loglik reproducible");
    double max_row_err = 0.0; int correct = 0;
    for (int t = 0; t < n; t++) {
        double e1 = fabs(filt[t * 2] + filt[t * 2 + 1] - 1.0);
        double e2 = fabs(smooth[t * 2] + smooth[t * 2 + 1] - 1.0);
        if (e1 > max_row_err) max_row_err = e1;
        if (e2 > max_row_err) max_row_err = e2;
        if ((smooth[t * 2 + 1] > 0.5) == (s_true[t] == 1)) correct++;
    }
    CHECK(max_row_err < 1e-12, "prob rows sum to 1 (err %.2e)", max_row_err);
    printf("     smoothed state accuracy %.3f\n", (double)correct / n);
    CHECK(correct > 0.9 * n, "smoothed states track truth >90%%");

    /* filtered no-lookahead: prefix of full run == truncated run */
    int mlen = 1000;
    double *filt_pre = malloc(sizeof(double) * mlen * 2);
    ts_hmm_loglik(y, mlen, &m, filt_pre, NULL);
    double max_diff = 0.0;
    for (int t = 0; t < mlen * 2; t++) {
        double d = fabs(filt[t] - filt_pre[t]);
        if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff < 1e-12,
          "filtered probs use no future data (max diff %.2e)", max_diff);

    /* --- Viterbi vs brute force, n=12 --- */
    int nb = 12;
    int path[12]; double lp = 0.0;
    rc = ts_hmm_viterbi(y, nb, &truth, path, &lp);
    double best = -1e300; int best_mask = 0;
    for (int mask = 0; mask < (1 << nb); mask++) {
        int st[12];
        for (int t = 0; t < nb; t++) st[t] = (mask >> t) & 1;
        double v = log(truth.pi[st[0]])
                 + logpdf_gauss(y[0], truth.mean[st[0]], truth.var[st[0]]);
        for (int t = 1; t < nb; t++)
            v += log(truth.trans[st[t - 1] * TS_HMM_MAX_STATES + st[t]])
               + logpdf_gauss(y[t], truth.mean[st[t]], truth.var[st[t]]);
        if (v > best) { best = v; best_mask = mask; }
    }
    int path_ok = 1;
    for (int t = 0; t < nb; t++)
        if (path[t] != ((best_mask >> t) & 1)) path_ok = 0;
    CHECK(rc == 0 && fabs(lp - best) < 1e-9 && path_ok,
          "Viterbi matches brute force (lp %.6f vs %.6f)", lp, best);

    /* --- Student-t emission: outlier-contaminated 2-state data --- */
    ts_rng_seed(&rng, 99);
    s = 0;
    for (int t = 0; t < n; t++) {
        double u = ts_rng_uniform(&rng);
        if (s == 0 && u > 0.95) s = 1;
        else if (s == 1 && u > 0.90) s = 0;
        y[t] = (s ? 3.0 : 0.0) + (s ? 1.0 : 0.5) * ts_rng_normal(&rng);
        if (ts_rng_uniform(&rng) < 0.02)   /* 2% gross outliers */
            y[t] += 8.0 * ts_rng_normal(&rng);
    }
    ts_hmm_model mt, mg;
    double trace_t[501]; int tl_t = 0;
    rc = ts_hmm_fit(y, n, 2, TS_HMM_STUDENT_T, 4.0, 500, 1e-9, 8, 7,
                    &mt, trace_t, 501, &tl_t);
    CHECK(rc == 0, "student-t fit rc=%d", rc);
    printf("     t-fit mu=(%.3f,%.3f) scale2=(%.3f,%.3f) ll=%.2f\n",
           mt.mean[0], mt.mean[1], mt.var[0], mt.var[1], mt.loglik);
    CHECK(fabs(mt.mean[0]) < 0.2 && fabs(mt.mean[1] - 3.0) < 0.25,
          "student-t means recovered under outliers");
    int mono_t = 1;
    for (int i = 1; i < tl_t; i++)
        if (trace_t[i] < trace_t[i - 1]
                         - 1e-6 * (fabs(trace_t[i - 1]) + 1.0))
            mono_t = 0;
    CHECK(mono_t, "student-t ECM trace monotone");
    rc = ts_hmm_fit(y, n, 2, TS_HMM_GAUSSIAN, 0.0, 500, 1e-9, 8, 7,
                    &mg, NULL, 0, NULL);
    printf("     gauss-fit var=(%.3f,%.3f) vs t scale2=(%.3f,%.3f)\n",
           mg.var[0], mg.var[1], mt.var[0], mt.var[1]);
    CHECK(rc == 0 && mt.var[1] < mg.var[1],
          "t emission less inflated by outliers than Gaussian");

    /* determinism: same seed, same result bitwise */
    ts_hmm_model m2;
    ts_hmm_fit(y, n, 2, TS_HMM_STUDENT_T, 4.0, 500, 1e-9, 8, 7,
               &m2, NULL, 0, NULL);
    CHECK(m2.loglik == mt.loglik && m2.mean[0] == mt.mean[0],
          "fit deterministic given seed");

    /* bad input */
    CHECK(ts_hmm_fit(y, n, 0, TS_HMM_GAUSSIAN, 0, 10, 1e-6, 1, 1,
                     &m2, NULL, 0, NULL) < 0, "k=0 rejected");
    CHECK(ts_hmm_fit(y, n, 2, TS_HMM_STUDENT_T, -1.0, 10, 1e-6, 1, 1,
                     &m2, NULL, 0, NULL) < 0, "nu<=0 rejected");
    y[5] = NAN;
    CHECK(isnan(ts_hmm_loglik(y, n, &truth, NULL, NULL)),
          "NaN data rejected");

    free(y); free(s_true); free(filt); free(smooth); free(filt_pre);
    printf(fails ? "HMM: %d FAILURES\n" : "HMM: ALL PASS\n", fails);
    return fails ? 1 : 0;
}
