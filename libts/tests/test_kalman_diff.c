#include "ts.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int failures = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); \
                   printf(__VA_ARGS__); printf("\n"); failures++; } \
    else { printf("ok: "); printf(__VA_ARGS__); printf("\n"); } \
} while (0)

static double now_s(void) { return (double)clock() / CLOCKS_PER_SEC; }

/* gradient vs central finite differences for one configuration */
static void check_grad(const char *name, const double *y, int n,
                       int trend, int period, double nu, int est_nu,
                       const double *theta)
{
    int dim = ts_kalman_diff_theta_dim(trend, period, est_nu);
    double grad[8];
    double ll = ts_kalman_diff_loglik(y, n, trend, period, nu, est_nu,
                                      theta, dim, grad);
    double worst = 0.0;
    for (int i = 0; i < dim; i++) {
        double th[8]; memcpy(th, theta, sizeof(double) * (size_t)dim);
        double h = 1e-4; /* smaller h drowns in kappa=1e7 cancellation */
        th[i] += h;
        double lp = ts_kalman_diff_loglik(y, n, trend, period, nu,
                                          est_nu, th, dim, NULL);
        th[i] -= 2 * h;
        double lm = ts_kalman_diff_loglik(y, n, trend, period, nu,
                                          est_nu, th, dim, NULL);
        double fd1 = (lp - lm) / (2 * h);
        th[i] = theta[i] + h / 2;
        lp = ts_kalman_diff_loglik(y, n, trend, period, nu,
                                   est_nu, th, dim, NULL);
        th[i] = theta[i] - h / 2;
        lm = ts_kalman_diff_loglik(y, n, trend, period, nu,
                                   est_nu, th, dim, NULL);
        double fd = (4.0 * ((lp - lm) / h) - fd1) / 3.0; /* Richardson */
        double rel = fabs(fd - grad[i]) / (1.0 + fabs(grad[i]));
        if (rel > worst) worst = rel;
        printf("  %s theta[%d]: grad=%.6f fd=%.6f rel=%.3g\n",
               name, i, grad[i], fd, rel);
    }
    /* FD floor: diffuse kappa=1e7 cancellation limits FD to
     * ~1e-4 rel on seasonal configs (h-convergence checked
     * manually); non-seasonal configs reach ~1e-7. */
    double tol = period >= 2 ? 2e-4 : 1e-5;
    CHECK(isfinite(ll) && worst < tol,
          "%s gradient matches FD (worst rel %.3g)", name, worst);
}

int main(void)
{
    ts_rng rng;
    /* ---- synthetic local level, clean ---- */
    int n = 3000;
    double *y = malloc(sizeof(double) * (size_t)n);
    double *level = malloc(sizeof(double) * (size_t)n);
    ts_rng_seed(&rng, 42);
    double mu = 0.0;
    for (int t = 0; t < n; t++) {
        mu += 0.3 * ts_rng_normal(&rng);          /* eta2 = 0.09 */
        level[t] = mu;
        y[t] = mu + 1.0 * ts_rng_normal(&rng);    /* eps2 = 1 */
    }

    /* ---- gradient checks ---- */
    { double th[] = {log(0.8), log(0.05)};
      check_grad("level", y, 500, 0, 0, 0.0, 0, th); }
    { double th[] = {log(0.8), log(0.05), log(0.001)};
      check_grad("trend", y, 500, 1, 0, 0.0, 0, th); }
    { double th[] = {log(0.8), log(0.05), log(0.01)};
      check_grad("seasonal4", y, 300, 0, 4, 0.0, 0, th); }
    { double th[] = {log(0.8), log(0.05), log(0.001), log(0.01)};
      check_grad("trend+seasonal12", y, 300, 1, 12, 0.0, 0, th); }
    { double th[] = {log(0.8), log(0.05)};
      check_grad("robust nu=5", y, 500, 0, 0, 5.0, 0, th); }
    { double th[] = {log(0.8), log(0.05), log(5.0)};
      check_grad("robust est-nu", y, 500, 0, 0, 5.0, 1, th); }

    /* ---- Gaussian loglik matches ts_kalman_filter ---- */
    {
        ts_kalman_model km; memset(&km, 0, sizeof(km));
        km.trend = 1; km.sigma_eps2 = 0.8; km.sigma_eta2 = 0.05;
        km.sigma_zeta2 = 0.001;
        double ll_ref;
        ts_kalman_filter(y, n, &km, NULL, NULL, NULL, NULL, &ll_ref);
        double th[] = {log(0.8), log(0.05), log(0.001)};
        double ll = ts_kalman_diff_loglik(y, n, 1, 0, 0.0, 0, th, 3, NULL);
        printf("  loglik diff vs ts_kalman_filter: %.3g\n",
               fabs(ll - ll_ref));
        CHECK(fabs(ll - ll_ref) < 1e-6, "diff loglik == filter loglik");
    }

    /* ---- Adam generic: quadratic bowl ---- */
    {
        ts_adam a; ts_adam_init(&a, 2, 0.1, 300);
        double x[2] = {3.0, -2.0};
        for (int it = 0; it < 300; it++) {
            double g[2] = {2.0 * (x[0] - 1.0), 20.0 * (x[1] + 0.5)};
            ts_adam_step(&a, x, g);
        }
        printf("  adam quadratic: x=(%.4f, %.4f) target (1, -0.5)\n",
               x[0], x[1]);
        CHECK(fabs(x[0] - 1.0) < 0.05 && fabs(x[1] + 0.5) < 0.05,
              "Adam converges on quadratic");
    }

    /* ---- Adam fit vs Nelder-Mead MLE (Gaussian level) ---- */
    {
        double t0 = now_s();
        ts_kalman_diff_model dm;
        int rc = ts_kalman_adam_fit(y, n, 0, 0, 0.0, 0, 0, 0.0, &dm, NULL);
        double t_adam = now_s() - t0;
        t0 = now_s();
        ts_kalman_model km;
        ts_kalman_fit(y, n, 0, &km);
        double t_nm = now_s() - t0;
        printf("  true eps2=1 eta2=0.09\n");
        printf("  Adam: eps2=%.4f eta2=%.4f ll=%.3f evals=%d "
               "grad=%.3g time=%.3fs\n",
               dm.sigma_eps2, dm.sigma_eta2, dm.loglik, dm.iterations,
               dm.grad_norm, t_adam);
        printf("  NM  : eps2=%.4f eta2=%.4f ll=%.3f time=%.3fs\n",
               km.sigma_eps2, km.sigma_eta2, km.loglik, t_nm);
        CHECK(rc == 0 && fabs(dm.sigma_eps2 - 1.0) < 0.15 &&
              fabs(dm.sigma_eta2 - 0.09) < 0.05,
              "Adam parameter recovery (level)");
        CHECK(dm.loglik >= km.loglik - 0.5,
              "Adam loglik >= Nelder-Mead - 0.5");
    }

    /* ---- seasonal recovery ---- */
    {
        int ns = 1200, period = 12;
        double *ys = malloc(sizeof(double) * (size_t)ns);
        double seas[12] = {2,-1,0.5,1.5,-2,0,1,-0.5,0.8,-1.2,0.3,0.6};
        double ssum = 0; for (int i = 0; i < 12; i++) ssum += seas[i];
        for (int i = 0; i < 12; i++) seas[i] -= ssum / 12;
        ts_rng_seed(&rng, 7);
        double mu2 = 10.0, g[11];
        for (int i = 0; i < 11; i++) g[i] = seas[i];
        for (int t = 0; t < ns; t++) {
            ys[t] = mu2 + g[0] + 0.5 * ts_rng_normal(&rng); /* eps2=.25 */
            double gnew = 0.0;
            for (int i = 0; i < 11; i++) gnew -= g[i];
            gnew += 0.05 * ts_rng_normal(&rng);        /* omega2=.0025 */
            memmove(g, g + 1, sizeof(double) * 10);
            g[10] = gnew;
            mu2 += 0.1 * ts_rng_normal(&rng);          /* eta2=.01 */
        }
        ts_kalman_diff_model dm;
        int rc = ts_kalman_adam_fit(ys, ns, 0, period, 0.0, 0,
                                    0, 0.0, &dm, NULL);
        printf("  seasonal true eps2=0.25 eta2=0.01 omega2=0.0025\n");
        printf("  Adam: eps2=%.4f eta2=%.4f omega2=%.5f ll=%.3f "
               "evals=%d\n", dm.sigma_eps2, dm.sigma_eta2,
               dm.sigma_omega2, dm.loglik, dm.iterations);
        CHECK(rc == 0 && fabs(dm.sigma_eps2 - 0.25) < 0.08 &&
              dm.sigma_omega2 > 0.0005 && dm.sigma_omega2 < 0.01,
              "Adam seasonal recovery");
        free(ys);
    }

    /* ---- robust: t4 data + spikes, Adam vs ECM ---- */
    {
        double *yr = malloc(sizeof(double) * (size_t)n);
        double *w = malloc(sizeof(double) * (size_t)n);
        ts_rng_seed(&rng, 123);
        double mu3 = 0.0;
        for (int t = 0; t < n; t++) {
            mu3 += 0.2 * ts_rng_normal(&rng);          /* eta2=0.04 */
            /* t4 noise, scale 0.7: normal / sqrt(chi2_4/4) */
            double chi2 = 0.0;
            for (int i = 0; i < 4; i++) {
                double z = ts_rng_normal(&rng); chi2 += z * z;
            }
            yr[t] = mu3 + 0.7 * ts_rng_normal(&rng) / sqrt(chi2 / 4.0);
        }
        yr[1500] += 30.0;                              /* gross spike */
        double t0 = now_s();
        ts_kalman_diff_model dm;
        int rc = ts_kalman_adam_fit(yr, n, 0, 0, 4.0, 1, 0, 0.0, &dm, w);
        double t_adam = now_s() - t0;
        t0 = now_s();
        ts_kalman_robust_model rm;
        ts_kalman_robust_fit(yr, n, 0, 4.0, 1, 0, 0, &rm, NULL);
        double t_ecm = now_s() - t0;
        printf("  robust true eps2=0.49 eta2=0.04 nu=4\n");
        printf("  Adam: eps2=%.4f eta2=%.4f nu=%.2f score=%.3f "
               "evals=%d time=%.3fs spike_w=%.4f\n",
               dm.sigma_eps2, dm.sigma_eta2, dm.nu, dm.loglik,
               dm.iterations, t_adam, w[1500]);
        printf("  ECM : eps2=%.4f eta2=%.4f nu=%.2f score=%.3f "
               "iters=%d time=%.3fs\n",
               rm.sigma_eps2, rm.sigma_eta2, rm.nu, rm.loglik,
               rm.iterations, t_ecm);
        CHECK(rc == 0 && fabs(dm.sigma_eps2 - 0.49) < 0.2 &&
              fabs(dm.sigma_eta2 - 0.04) < 0.04,
              "Adam robust parameter recovery");
        CHECK(w[1500] < 0.05, "spike weight near zero (Adam fit)");
        free(yr); free(w);
    }

    free(y); free(level);
    printf(failures ? "FAILURES: %d\n" : "ALL PASS\n", failures);
    return failures ? 1 : 0;
}
