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

    /* --- GARCH(1,1) recovery: omega=0.05 alpha=0.10 beta=0.85 --- */
    {
        int n = 8000;
        double *y = malloc(sizeof(double) * n);
        ts_rng_seed(&rng, 2027);
        double s2 = 0.05 / (1.0 - 0.10 - 0.85);
        for (int t = 0; t < n + 500; t++) {
            double e = sqrt(s2) * ts_rng_normal(&rng);
            if (t >= 500) y[t-500] = e;
            s2 = 0.05 + 0.10 * e * e + 0.85 * s2;
        }
        ts_garch_model m;
        CHECK(ts_garch_fit(y, n, 1, &m) == 0, "GARCH fit runs");
        printf("  GARCH true omega=0.050 alpha=0.100 beta=0.850\n");
        printf("  MLE : omega=%.4f alpha=%.4f beta=%.4f mu=%.4f ll=%.2f\n",
               m.omega, m.alpha, m.beta, m.mean, m.loglik);
        double ll_true = ts_garch_loglik(y, n, 0.0, 0.05, 0.10, 0.85, NULL);
        printf("  loglik at true params = %.2f\n", ll_true);
        CHECK(fabs(m.alpha - 0.10) < 0.05, "GARCH alpha recovery");
        CHECK(fabs(m.beta - 0.85) < 0.07, "GARCH beta recovery");
        CHECK(fabs(m.omega - 0.05) < 0.04, "GARCH omega recovery");
        CHECK(m.alpha + m.beta < 1.0 && m.omega > 0.0,
              "GARCH constraints hold");
        CHECK(m.loglik >= ll_true - 1.0, "MLE loglik >= true (approx)");
        /* variance forecast mean-reverts */
        double *s2f = malloc(sizeof(double) * n);
        ts_garch_loglik(y, n, m.mean, m.omega, m.alpha, m.beta, s2f);
        double vf[50];
        ts_garch_forecast_var(&m, s2f[n-1], y[n-1] - m.mean, 50, vf);
        double uncond = m.omega / (1.0 - m.alpha - m.beta);
        printf("  var fc h1=%.4f h50=%.4f uncond=%.4f\n",
               vf[0], vf[49], uncond);
        CHECK(fabs(vf[49] - uncond) < 0.05 * uncond + 0.01,
              "GARCH var forecast mean-reverts");
        free(s2f);
        free(y);
    }

    /* --- Kalman local level: recovery + smoother beats raw obs --- */
    {
        int n = 3000;
        double *y = malloc(sizeof(double) * n);
        double *mu_true = malloc(sizeof(double) * n);
        ts_rng_seed(&rng, 555);
        double mu = 0.0;
        for (int t = 0; t < n; t++) {
            mu_true[t] = mu;
            y[t] = mu + 1.0 * ts_rng_normal(&rng);       /* sigma_eps=1 */
            mu += 0.3 * ts_rng_normal(&rng);             /* sigma_eta=0.3 */
        }
        ts_kalman_model m;
        CHECK(ts_kalman_fit(y, n, 0, &m) == 0, "Kalman local-level fit runs");
        printf("  LL true sigma_eps2=1.000 sigma_eta2=0.090 (q=0.090)\n");
        printf("  MLE: sigma_eps2=%.4f sigma_eta2=%.4f (q=%.4f) ll=%.2f\n",
               m.sigma_eps2, m.sigma_eta2,
               m.sigma_eta2 / m.sigma_eps2, m.loglik);
        CHECK(fabs(m.sigma_eps2 - 1.0) < 0.25, "Kalman sigma_eps2 recovery");
        CHECK(m.sigma_eta2 > 0.04 && m.sigma_eta2 < 0.18,
              "Kalman sigma_eta2 recovery (factor ~2 band)");
        /* loglik at estimate >= at true params (approx) */
        ts_kalman_model mt = {0, 1.0, 0.09, 0.0, 0.0};
        double ll_true = 0.0;
        ts_kalman_filter(y, n, &mt, NULL, NULL, NULL, NULL, &ll_true);
        printf("  loglik at true params = %.2f\n", ll_true);
        CHECK(m.loglik >= ll_true - 1.0, "Kalman MLE loglik >= true (approx)");

        /* smoother MSE vs observation MSE for the latent level */
        double *a_s = malloc(sizeof(double) * n);
        double *a_f = malloc(sizeof(double) * n);
        ts_kalman_smooth(y, n, &mt, a_s, NULL);
        ts_kalman_filter(y, n, &mt, a_f, NULL, NULL, NULL, NULL);
        double mse_obs = 0, mse_f = 0, mse_s = 0;
        for (int t = 10; t < n; t++) {   /* skip diffuse start */
            mse_obs += (y[t]-mu_true[t]) * (y[t]-mu_true[t]);
            mse_f   += (a_f[t]-mu_true[t]) * (a_f[t]-mu_true[t]);
            mse_s   += (a_s[t]-mu_true[t]) * (a_s[t]-mu_true[t]);
        }
        mse_obs /= (n-10); mse_f /= (n-10); mse_s /= (n-10);
        printf("  level MSE: obs=%.4f filtered=%.4f smoothed=%.4f\n",
               mse_obs, mse_f, mse_s);
        CHECK(mse_s < mse_f && mse_f < mse_obs,
              "smoother < filter < raw obs MSE");
        free(a_s); free(a_f); free(y); free(mu_true);
    }

    /* --- Kalman local linear trend: fit + forecast slope --- */
    {
        int n = 1000;
        double *y = malloc(sizeof(double) * n);
        ts_rng_seed(&rng, 556);
        double mu = 0.0, nu = 0.05;
        for (int t = 0; t < n; t++) {
            y[t] = mu + 0.5 * ts_rng_normal(&rng);       /* sigma_eps=0.5 */
            mu += nu + 0.02 * ts_rng_normal(&rng);
            nu += 0.005 * ts_rng_normal(&rng);
        }
        double nu_end = nu;   /* slope is a random walk: it drifts */
        ts_kalman_model m;
        CHECK(ts_kalman_fit(y, n, 1, &m) == 0, "Kalman LLT fit runs");
        printf("  LLT true eps2=0.25 eta2=0.0004 zeta2=0.000025\n");
        printf("  MLE: eps2=%.4f eta2=%.6f zeta2=%.6f ll=%.2f\n",
               m.sigma_eps2, m.sigma_eta2, m.sigma_zeta2, m.loglik);
        CHECK(fabs(m.sigma_eps2 - 0.25) < 0.12, "LLT sigma_eps2 recovery");
        double mean[10], var[10];
        ts_kalman_forecast(y, n, &m, 10, mean, var);
        double slope = (mean[9] - mean[0]) / 9.0;
        printf("  LLT fc slope/step=%.4f (true final slope %.4f), "
               "var h1=%.4f h10=%.4f\n", slope, nu_end, var[0], var[9]);
        CHECK(fabs(slope - nu_end) < 0.06,
              "LLT forecast slope tracks true final slope");
        CHECK(var[9] > var[0], "LLT forecast var grows");
        free(y);
    }

    printf(failures ? "\n%d FAILURES\n" : "\nALL PASS\n", failures);
    return failures ? 1 : 0;
}
