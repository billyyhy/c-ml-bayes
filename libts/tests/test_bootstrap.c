/* Moving block bootstrap: SE vs theory (iid), autocorrelation
 * effect (AR(1): block SE >> iid SE), bitwise thread-count
 * independence, input validation. */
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
    int n = 2000, reps = 4000;
    double *y = malloc((size_t)n * sizeof(double));
    double *r1 = malloc((size_t)reps * sizeof(double));
    double *r4 = malloc((size_t)reps * sizeof(double));

    /* --- iid normal: bootstrap SE ~ sigma/sqrt(n) --- */
    ts_rng_seed(&rng, 2027);
    double sigma = 2.0;
    for (int i = 0; i < n; i++) y[i] = 1.0 + sigma * ts_rng_normal(&rng);
    double se1, lo1, hi1, se4, lo4, hi4;
    int rc = ts_block_bootstrap_mean(y, n, 1, reps, 12345, 1,
                                     r1, &se1, &lo1, &hi1, 0.95);
    CHECK(rc == 0, "iid bootstrap rc=0");
    double theory = sigma / sqrt((double)n);
    printf("  iid: se=%.5f theory sigma/sqrt(n)=%.5f ratio=%.3f "
           "CI=[%.4f, %.4f] mean=%.4f\n",
           se1, theory, se1 / theory, lo1, hi1, ts_mean(y, n));
    CHECK(fabs(se1 / theory - 1.0) < 0.15,
          "iid bootstrap SE within 15%% of sigma/sqrt(n)");
    CHECK(lo1 < ts_mean(y, n) && ts_mean(y, n) < hi1,
          "iid percentile CI covers sample mean");
    double width = hi1 - lo1;
    CHECK(fabs(width / (2 * 1.96 * se1) - 1.0) < 0.15,
          "CI width ~ 2*1.96*SE (width=%.4f)", width);

    /* --- bitwise identical 1 vs 4 threads (and all-cores) --- */
    rc = ts_block_bootstrap_mean(y, n, 1, reps, 12345, 4,
                                 r4, &se4, &lo4, &hi4, 0.95);
    CHECK(rc == 0 && memcmp(r1, r4, (size_t)reps * sizeof(double)) == 0,
          "iid reps bitwise identical 1 vs 4 threads");
    CHECK(memcmp(&se1, &se4, sizeof(double)) == 0 &&
          memcmp(&lo1, &lo4, sizeof(double)) == 0 &&
          memcmp(&hi1, &hi4, sizeof(double)) == 0,
          "iid SE/CI bitwise identical 1 vs 4 threads");
    double se0;
    ts_block_bootstrap_mean(y, n, 1, reps, 12345, 0,
                            r4, &se0, NULL, NULL, 0.95);
    CHECK(memcmp(r1, r4, (size_t)reps * sizeof(double)) == 0 &&
          memcmp(&se1, &se0, sizeof(double)) == 0,
          "iid reps/SE bitwise identical 1 vs all-cores default");
    /* reps_out NULL path gives same SE */
    double se_null;
    ts_block_bootstrap_mean(y, n, 1, reps, 12345, 4,
                            NULL, &se_null, NULL, NULL, 0.95);
    CHECK(memcmp(&se1, &se_null, sizeof(double)) == 0,
          "NULL reps_out path same SE");

    /* --- AR(1) phi=0.8: block bootstrap SE >> iid SE ---
     * Long-run variance factor (1+phi)/(1-phi) = 9, so the true SE
     * of the mean is ~3x the iid formula; block_len=20 should
     * capture most of it. */
    double phi = 0.8;
    ts_rng_seed(&rng, 777);
    double v = 0.0;
    for (int i = 0; i < 1000; i++)  /* burn-in, unit marginal var */
        v = phi * v + sqrt(1 - phi * phi) * ts_rng_normal(&rng);
    for (int i = 0; i < n; i++) {
        v = phi * v + sqrt(1 - phi * phi) * ts_rng_normal(&rng);
        y[i] = v;
    }
    double se_iid, se_blk, se_blk4;
    ts_block_bootstrap_mean(y, n, 1, reps, 999, 1,
                            NULL, &se_iid, NULL, NULL, 0.95);
    ts_block_bootstrap_mean(y, n, 20, reps, 999, 1,
                            r1, &se_blk, &lo1, &hi1, 0.95);
    ts_block_bootstrap_mean(y, n, 20, reps, 999, 4,
                            r4, &se_blk4, &lo4, &hi4, 0.95);
    printf("  AR(1) phi=0.8: iid SE=%.5f block(20) SE=%.5f ratio=%.2f "
           "(theory long-run ratio 3.0) block CI=[%.4f, %.4f]\n",
           se_iid, se_blk, se_blk / se_iid, lo1, hi1);
    CHECK(se_blk > 1.8 * se_iid,
          "AR(1) block bootstrap SE > 1.8x iid SE");
    CHECK(se_blk < 4.5 * se_iid,
          "AR(1) block bootstrap SE not absurd (< 4.5x iid)");
    CHECK(memcmp(r1, r4, (size_t)reps * sizeof(double)) == 0 &&
          memcmp(&se_blk, &se_blk4, sizeof(double)) == 0 &&
          memcmp(&lo1, &lo4, sizeof(double)) == 0 &&
          memcmp(&hi1, &hi4, sizeof(double)) == 0,
          "block reps/SE/CI bitwise identical 1 vs 4 threads");

    /* --- validation --- */
    double se;
    CHECK(ts_block_bootstrap_mean(y, n, 0, reps, 1, 1,
                                  NULL, &se, NULL, NULL, 0.95) < 0,
          "block_len=0 rejected");
    CHECK(ts_block_bootstrap_mean(y, n, n + 1, reps, 1, 1,
                                  NULL, &se, NULL, NULL, 0.95) < 0,
          "block_len>n rejected");
    CHECK(ts_block_bootstrap_mean(y, n, 5, 1, 1, 1,
                                  NULL, &se, NULL, NULL, 0.95) < 0,
          "reps=1 rejected");
    CHECK(ts_block_bootstrap_mean(y, n, 5, reps, 1, 1,
                                  NULL, &se, NULL, NULL, 1.5) < 0,
          "level outside (0,1) rejected");
    CHECK(ts_block_bootstrap_mean(NULL, n, 5, reps, 1, 1,
                                  NULL, &se, NULL, NULL, 0.95) < 0,
          "NULL y rejected");

    free(y); free(r1); free(r4);
    printf(failures ? "test_bootstrap: %d FAILURES\n"
                    : "test_bootstrap: ALL PASS\n", failures);
    return failures ? 1 : 0;
}
