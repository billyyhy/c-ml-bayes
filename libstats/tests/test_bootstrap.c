/*
 * Bootstrap tests: KM RMST bootstrap SE vs Greenwood-based analytic
 * SE, Cox bootstrap SE vs model-based (observed information) SE,
 * bitwise thread-count independence, failed-replication handling
 * on sparse-event data, input validation.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libstats.h"

static int failures = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); \
                   printf(__VA_ARGS__); printf("\n"); failures++; } \
    else { printf("ok: "); printf(__VA_ARGS__); printf("\n"); } \
} while (0)

/* fixed-seed splitmix64 RNG, same style as test_libstats.c */
static unsigned long long rng_state;
static void rng_seed(unsigned long long s) { rng_state = s; }
static double rng_uniform(void) /* (0,1) */
{
    rng_state += 0x9E3779B97F4A7C15ULL;
    unsigned long long z = rng_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return ((double)(z >> 11) + 0.5) / 9007199254740992.0;
}
static double rng_normal(void)
{
    double u1 = rng_uniform(), u2 = rng_uniform();
    return sqrt(-2.0 * log(u1)) * cos(2.0 * 3.141592653589793 * u2);
}
static double rng_exp(double rate) { return -log(rng_uniform()) / rate; }

/* Greenwood-based SE of RMST(tau):
 * Var = sum_k A_k^2 * d_k / (r_k (r_k - d_k)),
 * A_k = integral_{t_k}^{tau} S(u) du  (area after event time t_k). */
static double rmst_greenwood_se(const km_result *km, double tau)
{
    double var = 0.0;
    for (int k = 0; k < km->n_times; k++) {
        if (km->time[k] >= tau) break;
        double area = 0.0, prev_t = km->time[k], prev_s = km->survival[k];
        for (int m = k + 1; m < km->n_times; m++) {
            if (km->time[m] >= tau) break;
            area += prev_s * (km->time[m] - prev_t);
            prev_t = km->time[m];
            prev_s = km->survival[m];
        }
        area += prev_s * (tau - prev_t);
        int r = km->n_risk[k], d = km->n_event[k];
        if (r > d)
            var += area * area * (double)d / ((double)r * (r - d));
    }
    return sqrt(var);
}

static void test_km_rmst(void)
{
    int n = 600, reps = 2000;
    double tau = 10.0;
    double *times = malloc((size_t)n * sizeof(double));
    int *events = malloc((size_t)n * sizeof(int));
    rng_seed(4242);
    int nev = 0;
    for (int i = 0; i < n; i++) {
        double t = rng_exp(0.10);          /* mean life 10 */
        double c = rng_exp(0.03);          /* censoring */
        events[i] = t <= c;
        times[i] = events[i] ? t : c;
        nev += events[i];
    }
    km_result km;
    CHECK(km_fit(times, events, n, 0.95, &km) == LS_OK, "KM fit ok");
    double rmst = km_restricted_mean(&km, tau);
    double gse = rmst_greenwood_se(&km, tau);
    km_free(&km);

    double *r1 = malloc((size_t)reps * sizeof(double));
    double *r4 = malloc((size_t)reps * sizeof(double));
    double se1, lo1, hi1, se4, lo4, hi4;
    int fail1 = -1, fail4 = -1;
    ls_status st = ls_bootstrap_km_rmst(times, events, n, tau, reps,
                                        12345, 1, r1, &se1, &lo1, &hi1,
                                        0.95, &fail1);
    CHECK(st == LS_OK, "KM bootstrap rc LS_OK");
    st = ls_bootstrap_km_rmst(times, events, n, tau, reps,
                              12345, 4, r4, &se4, &lo4, &hi4,
                              0.95, &fail4);
    CHECK(st == LS_OK, "KM bootstrap 4-thread rc LS_OK");
    printf("  KM RMST(tau=10)=%.4f events=%d/%d boot SE=%.4f "
           "Greenwood SE=%.4f ratio=%.3f CI=[%.4f, %.4f] failed=%d\n",
           rmst, nev, n, se1, gse, se1 / gse, lo1, hi1, fail1);
    CHECK(se1 / gse > 0.65 && se1 / gse < 1.5,
          "KM bootstrap SE same magnitude as Greenwood SE");
    CHECK(lo1 < rmst && rmst < hi1, "KM bootstrap CI covers RMST");
    CHECK(fail1 == 0, "KM bootstrap no failed reps on dense data");
    CHECK(memcmp(r1, r4, (size_t)reps * sizeof(double)) == 0 &&
          memcmp(&se1, &se4, sizeof(double)) == 0 &&
          memcmp(&lo1, &lo4, sizeof(double)) == 0 &&
          memcmp(&hi1, &hi4, sizeof(double)) == 0 && fail1 == fail4,
          "KM reps/SE/CI bitwise identical 1 vs 4 threads");
    /* all-cores default + NULL reps_out */
    double se0;
    ls_bootstrap_km_rmst(times, events, n, tau, reps, 12345, 0,
                         NULL, &se0, NULL, NULL, 0.95, NULL);
    CHECK(memcmp(&se1, &se0, sizeof(double)) == 0,
          "KM SE bitwise identical 1 vs all-cores, NULL reps_out");
    free(times); free(events); free(r1); free(r4);
}

static void test_cox(void)
{
    int n = 800, p = 3, reps = 400;
    double beta_true[3] = {0.8, -0.5, 0.0};
    double *times = malloc((size_t)n * sizeof(double));
    int *events = malloc((size_t)n * sizeof(int));
    double *X = malloc((size_t)n * p * sizeof(double));
    rng_seed(31337);
    int nev = 0;
    for (int i = 0; i < n; i++) {
        X[i*p+0] = rng_normal();
        X[i*p+1] = rng_uniform() < 0.5 ? 0.0 : 1.0;
        X[i*p+2] = rng_normal();
        double xb = 0.0;
        for (int j = 0; j < p; j++) xb += X[i*p+j] * beta_true[j];
        double t = rng_exp(0.10 * exp(xb));
        double c = rng_exp(0.04);
        events[i] = t <= c;
        times[i] = events[i] ? t : c;
        nev += events[i];
    }
    cox_result fit;
    CHECK(cox_fit(times, events, X, n, p, &fit) == LS_OK, "Cox fit ok");

    double *b1 = malloc((size_t)reps * p * sizeof(double));
    double *b4 = malloc((size_t)reps * p * sizeof(double));
    double se1[3], lo1[3], hi1[3], se4[3], lo4[3], hi4[3];
    int fail1 = -1, fail4 = -1;
    ls_status st = ls_bootstrap_cox_coef(times, events, X, n, p, reps,
                                         777, 1, b1, se1, lo1, hi1,
                                         0.95, &fail1);
    CHECK(st == LS_OK, "Cox bootstrap rc LS_OK");
    st = ls_bootstrap_cox_coef(times, events, X, n, p, reps,
                               777, 4, b4, se4, lo4, hi4,
                               0.95, &fail4);
    CHECK(st == LS_OK, "Cox bootstrap 4-thread rc LS_OK");
    for (int j = 0; j < p; j++)
        printf("  Cox beta[%d]=%.4f (true %.1f) model SE=%.4f "
               "boot SE=%.4f ratio=%.3f boot CI=[%.4f, %.4f]\n",
               j, fit.beta[j], beta_true[j], fit.std_err[j], se1[j],
               se1[j] / fit.std_err[j], lo1[j], hi1[j]);
    printf("  Cox events=%d/%d failed reps=%d\n", nev, n, fail1);
    for (int j = 0; j < p; j++) {
        double ratio = se1[j] / fit.std_err[j];
        CHECK(ratio > 0.6 && ratio < 1.6,
              "Cox boot SE[%d] same magnitude as model SE", j);
        CHECK(lo1[j] < fit.beta[j] && fit.beta[j] < hi1[j],
              "Cox boot CI[%d] covers point estimate", j);
    }
    CHECK(memcmp(b1, b4, (size_t)reps * p * sizeof(double)) == 0 &&
          memcmp(se1, se4, sizeof se1) == 0 &&
          memcmp(lo1, lo4, sizeof lo1) == 0 &&
          memcmp(hi1, hi4, sizeof hi1) == 0 && fail1 == fail4,
          "Cox reps/SE/CI bitwise identical 1 vs 4 threads");
    cox_free(&fit);
    free(times); free(events); free(X); free(b1); free(b4);
}

static void test_failed_reps(void)
{
    /* 1 event in 20 subjects: P(resample has no event) =
     * (19/20)^20 ~ 0.36, so many reps must fail and be counted,
     * with NaN in reps_out and SE from successes only. */
    int n = 20, reps = 200;
    double times[20];
    int events[20];
    for (int i = 0; i < n; i++) { times[i] = 1.0 + i; events[i] = 0; }
    times[0] = 5.0; events[0] = 1;
    double *r = malloc((size_t)reps * sizeof(double));
    double se, lo, hi;
    int nfail = -1;
    ls_status st = ls_bootstrap_km_rmst(times, events, n, 10.0, reps,
                                        2027, 4, r, &se, &lo, &hi,
                                        0.95, &nfail);
    int nan_count = 0;
    for (int i = 0; i < reps; i++) if (isnan(r[i])) nan_count++;
    printf("  sparse KM: failed=%d/%d NaN reps=%d SE=%.4f CI=[%.4f, %.4f]\n",
           nfail, reps, nan_count, se, lo, hi);
    CHECK(st == LS_OK, "sparse KM bootstrap still LS_OK");
    CHECK(nfail > 20 && nfail < reps - 20,
          "sparse KM failed reps counted (expect ~36%%)");
    CHECK(nan_count == nfail, "failed reps are NaN in reps_out");
    CHECK(isfinite(se) && se > 0 && lo <= hi,
          "SE/CI computed from successful reps only");
    free(r);

    /* no events at all in original data */
    events[0] = 0;
    st = ls_bootstrap_km_rmst(times, events, n, 10.0, reps, 1, 1,
                              NULL, &se, NULL, NULL, 0.95, &nfail);
    CHECK(st == LS_ERR_NO_EVENTS, "no-events original -> LS_ERR_NO_EVENTS");
}

static void test_validation(void)
{
    double times[4] = {1, 2, 3, 4};
    int events[4] = {1, 0, 1, 0};
    double X[4] = {0.1, -0.2, 0.3, 0.0};
    double se;
    CHECK(ls_bootstrap_km_rmst(times, events, 4, -1.0, 100, 1, 1,
                               NULL, &se, NULL, NULL, 0.95, NULL)
          == LS_ERR_INVALID, "tau<=0 rejected");
    CHECK(ls_bootstrap_km_rmst(times, events, 4, 2.0, 1, 1, 1,
                               NULL, &se, NULL, NULL, 0.95, NULL)
          == LS_ERR_INVALID, "reps<2 rejected");
    CHECK(ls_bootstrap_km_rmst(times, events, 4, 2.0, 100, 1, 1,
                               NULL, &se, NULL, NULL, 1.5, NULL)
          == LS_ERR_INVALID, "level outside (0,1) rejected");
    CHECK(ls_bootstrap_cox_coef(times, events, NULL, 4, 1, 100, 1, 1,
                                NULL, &se, NULL, NULL, 0.95, NULL)
          == LS_ERR_INVALID, "NULL X rejected");
    CHECK(ls_bootstrap_cox_coef(times, events, X, 4, 0, 100, 1, 1,
                                NULL, &se, NULL, NULL, 0.95, NULL)
          == LS_ERR_INVALID, "p<1 rejected");
}

int main(void)
{
    test_km_rmst();
    test_cox();
    test_failed_reps();
    test_validation();
    printf(failures ? "test_bootstrap: %d FAILURES\n"
                    : "test_bootstrap: ALL PASS\n", failures);
    return failures ? 1 : 0;
}
