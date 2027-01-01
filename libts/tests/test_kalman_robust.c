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

/* Student-t draw via normal / sqrt(chi2/nu); chi2 via sum of squares
 * is too slow for large nu, use Gamma via Marsaglia-Tsang. */
static double rng_gamma(ts_rng *r, double shape)
{
    if (shape < 1.0) {
        double u = ts_rng_uniform(r);
        return rng_gamma(r, shape + 1.0) * pow(u, 1.0 / shape);
    }
    double d = shape - 1.0/3.0, c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        double x = ts_rng_normal(r);
        double v = 1.0 + c * x;
        if (v <= 0.0) continue;
        v = v * v * v;
        double u = ts_rng_uniform(r);
        if (u < 1.0 - 0.0331 * x * x * x * x) return d * v;
        if (log(u) < 0.5 * x * x + d * (1.0 - v + log(v))) return d * v;
    }
}
static double rng_t(ts_rng *r, double nu)
{
    double g = rng_gamma(r, 0.5 * nu);       /* Gamma(nu/2, 1) */
    return ts_rng_normal(r) / sqrt(2.0 * g / nu);
}

int main(void)
{
    ts_rng rng;

    /* --- outlier injection: spike must not drag the level --- */
    {
        int n = 500;
        double *y = malloc(sizeof(double) * n);
        double *mu_true = malloc(sizeof(double) * n);
        ts_rng_seed(&rng, 777);
        double mu = 0.0;
        for (int t = 0; t < n; t++) {
            mu_true[t] = mu;
            y[t] = mu + 0.5 * ts_rng_normal(&rng);   /* sigma_eps=0.5 */
            mu += 0.1 * ts_rng_normal(&rng);         /* sigma_eta=0.1 */
        }
        int spike_t = 250;
        y[spike_t] += 20.0;                          /* 40-sigma spike */
        y[spike_t+1] -= 15.0;

        ts_kalman_model gm = {0, 0.25, 0.01, 0.0, 0.0};
        ts_kalman_robust_model rm;
        memset(&rm, 0, sizeof(rm));
        rm.trend = 0; rm.sigma_eps2 = 0.25; rm.sigma_eta2 = 0.01;
        rm.nu = 4.0;
        double *a_g = malloc(sizeof(double) * n);
        double *a_r = malloc(sizeof(double) * n);
        double *w = malloc(sizeof(double) * n);
        ts_kalman_filter(y, n, &gm, a_g, NULL, NULL, NULL, NULL);
        CHECK(ts_kalman_robust_filter(y, n, &rm, a_r, NULL, w, NULL) == 0,
              "robust filter runs");
        double err_g = fabs(a_g[spike_t] - mu_true[spike_t]);
        double err_r = fabs(a_r[spike_t] - mu_true[spike_t]);
        printf("  spike t=%d: Gaussian level err=%.3f robust err=%.3f "
               "weight=%.4f (next w=%.4f)\n",
               spike_t, err_g, err_r, w[spike_t], w[spike_t+1]);
        CHECK(err_r < 0.25 * err_g, "robust level barely moves at spike");
        CHECK(w[spike_t] < 0.05, "spike weight near zero");
        /* typical clean weight should be O(1) */
        double wmed = 0.0;
        for (int t = 10; t < 200; t++) wmed += w[t];
        wmed /= 190;
        printf("  mean clean weight=%.3f\n", wmed);
        CHECK(wmed > 0.5, "clean weights O(1)");
        /* causal: truncating must not change the prefix */
        double *a_pre = malloc(sizeof(double) * 300);
        double *w_pre = malloc(sizeof(double) * 300);
        ts_kalman_robust_filter(y, 300, &rm, a_pre, NULL, w_pre, NULL);
        double maxdiff = 0.0;
        for (int t = 0; t < 300; t++)
            if (fabs(a_pre[t] - a_r[t]) > maxdiff)
                maxdiff = fabs(a_pre[t] - a_r[t]);
        printf("  causal prefix max diff=%.3g\n", maxdiff);
        CHECK(maxdiff == 0.0, "robust filter causal (no lookahead)");
        free(y); free(mu_true); free(a_g); free(a_r); free(w);
        free(a_pre); free(w_pre);
    }

    /* --- clean Gaussian data: robust ~ Gaussian; nu->inf exact --- */
    {
        int n = 2000;
        double *y = malloc(sizeof(double) * n);
        double *mu_true = malloc(sizeof(double) * n);
        ts_rng_seed(&rng, 778);
        double mu = 0.0;
        for (int t = 0; t < n; t++) {
            mu_true[t] = mu;
            y[t] = mu + 1.0 * ts_rng_normal(&rng);
            mu += 0.3 * ts_rng_normal(&rng);
        }
        ts_kalman_model gm = {0, 1.0, 0.09, 0.0, 0.0};
        double *a_g = malloc(sizeof(double) * n);
        double *a_r = malloc(sizeof(double) * n);
        ts_kalman_filter(y, n, &gm, a_g, NULL, NULL, NULL, NULL);
        ts_kalman_robust_model rm;
        memset(&rm, 0, sizeof(rm));
        rm.sigma_eps2 = 1.0; rm.sigma_eta2 = 0.09; rm.nu = 5.0;
        ts_kalman_robust_filter(y, n, &rm, a_r, NULL, NULL, NULL);
        double mse_g = 0, mse_r = 0, maxdiff = 0;
        for (int t = 10; t < n; t++) {
            mse_g += (a_g[t]-mu_true[t])*(a_g[t]-mu_true[t]);
            mse_r += (a_r[t]-mu_true[t])*(a_r[t]-mu_true[t]);
            if (fabs(a_g[t]-a_r[t]) > maxdiff) maxdiff = fabs(a_g[t]-a_r[t]);
        }
        mse_g /= (n-10); mse_r /= (n-10);
        printf("  clean data level MSE: Gaussian=%.4f robust(nu=5)=%.4f "
               "max state diff=%.3f\n", mse_g, mse_r, maxdiff);
        CHECK(mse_r < 1.15 * mse_g,
              "robust loses little on clean Gaussian data");
        /* nu -> infinity recovers Gaussian filter */
        rm.nu = 1e7;
        ts_kalman_robust_filter(y, n, &rm, a_r, NULL, NULL, NULL);
        maxdiff = 0;
        for (int t = 0; t < n; t++)
            if (fabs(a_g[t]-a_r[t]) > maxdiff) maxdiff = fabs(a_g[t]-a_r[t]);
        printf("  nu=1e7 max diff vs Gaussian=%.3g\n", maxdiff);
        CHECK(maxdiff < 1e-4, "nu->inf degenerates to Gaussian");
        free(y); free(mu_true); free(a_g); free(a_r);
    }

    /* --- ECM parameter recovery, t innovations + outliers --- */
    {
        int n = 3000;
        double *y = malloc(sizeof(double) * n);
        double *mu_true = malloc(sizeof(double) * n);
        ts_rng_seed(&rng, 779);
        double mu = 0.0;
        /* true: sigma_eps=0.7 (scale), sigma_eta=0.2, nu=4 */
        for (int t = 0; t < n; t++) {
            mu_true[t] = mu;
            y[t] = mu + 0.7 * rng_t(&rng, 4.0);
            mu += 0.2 * ts_rng_normal(&rng);
        }
        ts_kalman_robust_model rm;
        double *w = malloc(sizeof(double) * n);
        CHECK(ts_kalman_robust_fit(y, n, 0, 4.0, 0, 0, 0, &rm, w) == 0,
              "robust fit (nu fixed) runs");
        printf("  true eps2=0.490 eta2=0.040 nu=4\n");
        printf("  ECM : eps2=%.4f eta2=%.4f nu=%.2f iters=%d conv=%d\n",
               rm.sigma_eps2, rm.sigma_eta2, rm.nu,
               rm.iterations, rm.converged);
        CHECK(fabs(rm.sigma_eps2 - 0.49) < 0.15, "robust sigma_eps2 recovery");
        CHECK(rm.sigma_eta2 > 0.02 && rm.sigma_eta2 < 0.08,
              "robust sigma_eta2 recovery (factor 2 band)");
        /* Gaussian fit on same data: eps2 inflated by t tails
         * (Var = 0.49*4/2 = 0.98) */
        ts_kalman_model gm;
        ts_kalman_fit(y, n, 0, &gm);
        printf("  Gaussian MLE on t data: eps2=%.4f eta2=%.4f\n",
               gm.sigma_eps2, gm.sigma_eta2);
        CHECK(gm.sigma_eps2 > 1.4 * rm.sigma_eps2,
              "Gaussian eps2 inflated vs robust scale");
        /* smoothed level MSE robust vs Gaussian */
        double *a_rs = malloc(sizeof(double) * n);
        double *a_gs = malloc(sizeof(double) * n);
        ts_kalman_robust_smooth(y, n, &rm, 0, 0, a_rs, NULL, NULL,
                                NULL, NULL);
        ts_kalman_smooth(y, n, &gm, a_gs, NULL);
        double mse_r = 0, mse_g = 0;
        for (int t = 10; t < n; t++) {
            mse_r += (a_rs[t]-mu_true[t])*(a_rs[t]-mu_true[t]);
            mse_g += (a_gs[t]-mu_true[t])*(a_gs[t]-mu_true[t]);
        }
        mse_r /= (n-10); mse_g /= (n-10);
        printf("  smoothed level MSE: robust=%.4f Gaussian=%.4f\n",
               mse_r, mse_g);
        CHECK(mse_r < mse_g, "robust smoother beats Gaussian on t data");
        /* estimate nu */
        ts_kalman_robust_model rm2;
        CHECK(ts_kalman_robust_fit(y, n, 0, 7.0, 1, 0, 0, &rm2, NULL) == 0,
              "robust fit (estimate nu) runs");
        printf("  ECM estimate-nu: eps2=%.4f eta2=%.4f nu=%.2f "
               "(true nu=4, start 7)\n",
               rm2.sigma_eps2, rm2.sigma_eta2, rm2.nu);
        CHECK(rm2.nu > 2.5 && rm2.nu < 8.0, "nu recovery (wide band)");
        free(y); free(mu_true); free(w); free(a_rs); free(a_gs);
    }

    /* --- local linear trend robust fit runs + spike resistance --- */
    {
        int n = 1000;
        double *y = malloc(sizeof(double) * n);
        ts_rng_seed(&rng, 780);
        double mu = 0.0, nu_slope = 0.05;
        for (int t = 0; t < n; t++) {
            y[t] = mu + 0.5 * rng_t(&rng, 5.0);
            mu += nu_slope + 0.02 * ts_rng_normal(&rng);
            nu_slope += 0.005 * ts_rng_normal(&rng);
        }
        y[500] += 25.0;
        ts_kalman_robust_model rm;
        double *w = malloc(sizeof(double) * n);
        CHECK(ts_kalman_robust_fit(y, n, 1, 5.0, 0, 0, 0, &rm, w) == 0,
              "robust LLT fit runs");
        printf("  LLT true eps2=0.250 eta2=0.0004 zeta2=0.000025; "
               "ECM eps2=%.4f eta2=%.6f zeta2=%.6f w[500]=%.4f\n",
               rm.sigma_eps2, rm.sigma_eta2, rm.sigma_zeta2, w[500]);
        CHECK(fabs(rm.sigma_eps2 - 0.25) < 0.12, "robust LLT eps2 recovery");
        CHECK(w[500] < 0.05, "LLT spike downweighted");
        free(y); free(w);
    }

    /* --- bad input --- */
    {
        double y[30];
        for (int t = 0; t < 30; t++) y[t] = t * 0.1;
        ts_kalman_robust_model rm;
        memset(&rm, 0, sizeof(rm));
        rm.sigma_eps2 = 1.0; rm.sigma_eta2 = 0.1; rm.nu = -1.0;
        CHECK(ts_kalman_robust_filter(y, 30, &rm, NULL, NULL, NULL,
                                      NULL) < 0,
              "negative nu rejected");
        CHECK(ts_kalman_robust_fit(y, 10, 0, 4.0, 0, 0, 0, &rm, NULL) < 0,
              "short series rejected in fit");
    }

    printf(failures ? "\n%d FAILURES\n" : "\nALL PASS\n", failures);
    return failures ? 1 : 0;
}
