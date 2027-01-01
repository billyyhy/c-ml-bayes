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

/* simulate ARMA(p,q), mean mu, sigma; burn-in discarded */
static void sim_arma(ts_rng *rng, double *y, int n, double mu,
                     const double *phi, int p,
                     const double *theta, int q, double sigma)
{
    int burn = 500, tot = n + burn;
    double *yy = calloc((size_t)tot, sizeof(double));
    double *e = calloc((size_t)tot, sizeof(double));
    for (int t = 0; t < tot; t++) {
        e[t] = sigma * ts_rng_normal(rng);
        double v = mu + e[t];
        for (int i = 1; i <= p; i++)
            if (t - i >= 0) v += phi[i-1] * (yy[t-i] - mu);
        for (int j = 1; j <= q; j++)
            if (t - j >= 0) v += theta[j-1] * e[t-j];
        yy[t] = v;
    }
    memcpy(y, yy + burn, sizeof(double) * n);
    free(yy); free(e);
}

int main(void)
{
    ts_rng rng;

    /* --- ACF vs theory: AR(1) phi=0.7 -> rho_k = 0.7^k --- */
    {
        int n = 20000;
        double *y = malloc(sizeof(double) * n);
        double phi[] = {0.7};
        ts_rng_seed(&rng, 42);
        sim_arma(&rng, y, n, 0.0, phi, 1, NULL, 0, 1.0);
        double acf[6];
        CHECK(ts_acf(y, n, 5, acf, NULL) == 0, "acf runs");
        printf("  AR(1) acf: r1=%.4f (0.70) r2=%.4f (0.49) r3=%.4f (0.343)\n",
               acf[1], acf[2], acf[3]);
        CHECK(fabs(acf[1] - 0.70) < 0.03, "AR(1) r1 near theory");
        CHECK(fabs(acf[2] - 0.49) < 0.04, "AR(1) r2 near theory");
        CHECK(fabs(acf[3] - 0.343) < 0.04, "AR(1) r3 near theory");
        free(y);
    }
    /* --- ACF vs theory: MA(1) theta=0.5 -> rho1=0.4, rho_k>1=0 --- */
    {
        int n = 20000;
        double *y = malloc(sizeof(double) * n);
        double theta[] = {0.5};
        ts_rng_seed(&rng, 43);
        sim_arma(&rng, y, n, 0.0, NULL, 0, theta, 1, 1.0);
        double acf[4];
        ts_acf(y, n, 3, acf, NULL);
        printf("  MA(1) acf: r1=%.4f (0.40) r2=%.4f (0) r3=%.4f (0)\n",
               acf[1], acf[2], acf[3]);
        CHECK(fabs(acf[1] - 0.40) < 0.03, "MA(1) r1 near theory");
        CHECK(fabs(acf[2]) < 0.03, "MA(1) r2 near 0");
        free(y);
    }
    /* --- PACF: AR(2) phi=(0.5,0.3): pacf1=0.5/0.7=0.714, pacf2=0.3,
     *     pacf3 ~ 0 --- */
    {
        int n = 20000;
        double *y = malloc(sizeof(double) * n);
        double phi[] = {0.5, 0.3};
        ts_rng_seed(&rng, 44);
        sim_arma(&rng, y, n, 0.0, phi, 2, NULL, 0, 1.0);
        double pacf[5];
        ts_pacf(y, n, 4, pacf);
        printf("  AR(2) pacf: %.4f (0.714) %.4f (0.30) %.4f (0) %.4f (0)\n",
               pacf[1], pacf[2], pacf[3], pacf[4]);
        CHECK(fabs(pacf[1] - 0.714) < 0.03, "AR(2) pacf1");
        CHECK(fabs(pacf[2] - 0.30) < 0.03, "AR(2) pacf2");
        CHECK(fabs(pacf[3]) < 0.03, "AR(2) pacf3 near 0");
        free(y);
    }
    /* --- AR(2) recovery: Yule-Walker and OLS --- */
    {
        int n = 5000;
        double *y = malloc(sizeof(double) * n);
        double phi[] = {0.5, 0.3};
        ts_rng_seed(&rng, 1234);
        sim_arma(&rng, y, n, 2.0, phi, 2, NULL, 0, 1.0);
        ts_ar_model yw, ols;
        CHECK(ts_ar_yule_walker(y, n, 2, &yw) == 0, "YW runs");
        CHECK(ts_ar_ols(y, n, 2, &ols) == 0, "AR OLS runs");
        printf("  AR(2) true phi=(0.50,0.30) mu=2 sigma2=1\n");
        printf("  YW : phi=(%.4f,%.4f) mu=%.4f sigma2=%.4f\n",
               yw.phi[0], yw.phi[1], yw.mean, yw.sigma2);
        printf("  OLS: phi=(%.4f,%.4f) mu=%.4f sigma2=%.4f\n",
               ols.phi[0], ols.phi[1], ols.mean, ols.sigma2);
        CHECK(fabs(yw.phi[0] - 0.5) < 0.05 && fabs(yw.phi[1] - 0.3) < 0.05,
              "YW phi recovery");
        CHECK(fabs(ols.phi[0] - 0.5) < 0.05 && fabs(ols.phi[1] - 0.3) < 0.05,
              "OLS phi recovery");
        CHECK(fabs(ols.mean - 2.0) < 0.2, "OLS mean recovery");
        CHECK(fabs(ols.sigma2 - 1.0) < 0.08, "OLS sigma2 recovery");
        free(y);
    }
    /* --- ARMA(1,1) CSS recovery: phi=0.6 theta=0.4 --- */
    {
        int n = 5000;
        double *y = malloc(sizeof(double) * n);
        double phi[] = {0.6}, theta[] = {0.4};
        ts_rng_seed(&rng, 777);
        sim_arma(&rng, y, n, 1.0, phi, 1, theta, 1, 1.0);
        ts_arma_model m;
        CHECK(ts_arma_css(y, n, 1, 1, &m) == 0, "ARMA CSS runs");
        printf("  ARMA(1,1) true phi=0.60 theta=0.40 mu=1 sigma2=1\n");
        printf("  CSS: phi=%.4f theta=%.4f mu=%.4f sigma2=%.4f\n",
               m.phi[0], m.theta[0], m.mean, m.sigma2);
        CHECK(fabs(m.phi[0] - 0.6) < 0.08, "ARMA phi recovery");
        CHECK(fabs(m.theta[0] - 0.4) < 0.08, "ARMA theta recovery");
        CHECK(fabs(m.sigma2 - 1.0) < 0.08, "ARMA sigma2 recovery");
        free(y);
    }
    /* --- MA(1) CSS recovery: theta=0.5 (sign convention check) --- */
    {
        int n = 5000;
        double *y = malloc(sizeof(double) * n);
        double theta[] = {0.5};
        ts_rng_seed(&rng, 778);
        sim_arma(&rng, y, n, 0.0, NULL, 0, theta, 1, 1.0);
        ts_arma_model m;
        ts_arma_css(y, n, 0, 1, &m);
        printf("  MA(1) CSS theta=%.4f (true 0.50) sigma2=%.4f\n",
               m.theta[0], m.sigma2);
        CHECK(fabs(m.theta[0] - 0.5) < 0.06, "MA(1) theta recovery");
        free(y);
    }
    /* --- ARMA forecast sanity: mean reverts, var grows to
     *     unconditional variance sigma2/(1-phi^2) for AR(1) --- */
    {
        double y[] = {3.0, 3.0, 3.0, 3.0, 3.0};
        ts_arma_model m;
        memset(&m, 0, sizeof(m));
        m.p = 1; m.q = 0; m.mean = 0.0; m.phi[0] = 0.7; m.sigma2 = 1.0;
        double mean[20], var[20];
        ts_arma_forecast(y, 5, &m, 20, mean, var);
        printf("  AR(1) fc: h1 mean=%.4f (2.10) var=%.4f (1); "
               "h20 mean=%.5f var=%.4f (%.4f)\n",
               mean[0], var[0], mean[19], var[19], 1.0/(1-0.49));
        CHECK(fabs(mean[0] - 2.1) < 1e-9, "AR forecast h1 mean");
        CHECK(fabs(var[0] - 1.0) < 1e-9, "AR forecast h1 var");
        CHECK(fabs(var[19] - 1.0/(1-0.49)) < 0.01,
              "AR forecast var -> unconditional");
        CHECK(fabs(mean[19]) < 0.01, "AR forecast mean reverts");
    }

    printf(failures ? "\n%d FAILURES\n" : "\nALL PASS\n", failures);
    return failures ? 1 : 0;
}
