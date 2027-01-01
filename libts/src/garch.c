#include "ts.h"
#include "internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

double ts_garch_loglik(const double *y, int n, double mean,
                       double omega, double alpha, double beta,
                       double *sigma2_out)
{
    if (!y || n < 1 || omega <= 0.0 || alpha < 0.0 || beta < 0.0 ||
        alpha + beta >= 1.0)
        return -1e100;
    double s2 = omega / (1.0 - alpha - beta);   /* unconditional start */
    double ll = 0.0;
    for (int t = 0; t < n; t++) {
        if (t > 0) {
            double e_prev = y[t-1] - mean;
            s2 = omega + alpha * e_prev * e_prev + beta * s2;
        }
        if (!(s2 > 0.0) || !isfinite(s2)) return -1e100;
        double e = y[t] - mean;
        ll += -0.5 * (log(2.0 * M_PI) + log(s2) + e * e / s2);
        if (sigma2_out) sigma2_out[t] = s2;
    }
    return ll;
}

typedef struct { const double *y; int n; int estimate_mean; double mu_fixed; }
    garch_ctx;

static double sigmoid(double x)
{
    if (x > 40.0) return 1.0;
    if (x < -40.0) return 0.0;
    return 1.0 / (1.0 + exp(-x));
}

/* x = [log omega, v, w] or [mu, log omega, v, w];
 * alpha+beta = 0.999*sigmoid(v), alpha = (alpha+beta)*sigmoid(w). */
static void unpack(const double *x, const garch_ctx *ctx,
                   double *mu, double *omega, double *alpha, double *beta)
{
    int o = ctx->estimate_mean ? 1 : 0;
    *mu = ctx->estimate_mean ? x[0] : ctx->mu_fixed;
    *omega = exp(x[o]);
    double s = 0.999 * sigmoid(x[o+1]);
    *alpha = s * sigmoid(x[o+2]);
    *beta = s - *alpha;
}

static double garch_obj(const double *x, int dim, void *ctx_)
{
    (void)dim;
    garch_ctx *ctx = ctx_;
    double mu, omega, alpha, beta;
    unpack(x, ctx, &mu, &omega, &alpha, &beta);
    if (!isfinite(omega) || omega <= 0.0) return 1e100;
    double ll = ts_garch_loglik(ctx->y, ctx->n, mu, omega, alpha, beta, NULL);
    return isfinite(ll) ? -ll : 1e100;
}

int ts_garch_fit(const double *y, int n, int estimate_mean,
                 ts_garch_model *out)
{
    if (!y || !out || n < 50) return -1;
    memset(out, 0, sizeof(*out));
    double mu = ts_mean(y, n), var = ts_var(y, n);
    if (!(var > 0.0)) return -2;
    garch_ctx ctx = {y, n, estimate_mean, mu};
    int dim = estimate_mean ? 4 : 3;

    /* starts: (alpha, beta) grid, omega matched to sample variance */
    static const double starts[][2] = {
        {0.10, 0.85}, {0.05, 0.90}, {0.20, 0.70}, {0.08, 0.80}, {0.15, 0.80}
    };
    double best_f = 1e300, best_x[4] = {0};
    for (int s = 0; s < 5; s++) {
        double a = starts[s][0], b = starts[s][1];
        double omega = var * (1.0 - a - b);
        if (omega <= 0.0) omega = 0.01 * var;
        double x[4], step[4];
        int o = estimate_mean ? 1 : 0;
        if (estimate_mean) { x[0] = mu; step[0] = 0.05 * sqrt(var); }
        x[o]   = log(omega);                       step[o]   = 0.3;
        double sv = (a + b) / 0.999;
        x[o+1] = log(sv / (1.0 - sv));             step[o+1] = 0.3;
        double sw = a / (a + b);
        x[o+2] = log(sw / (1.0 - sw));             step[o+2] = 0.3;
        double f = ts_nelder_mead(garch_obj, x, step, dim, 800, &ctx);
        for (int i = 0; i < dim; i++) step[i] *= 0.3;
        f = ts_nelder_mead(garch_obj, x, step, dim, 800, &ctx);
        if (f < best_f) { best_f = f; memcpy(best_x, x, sizeof(x)); }
    }
    unpack(best_x, &ctx, &out->mean, &out->omega, &out->alpha, &out->beta);
    out->loglik = -best_f;
    out->nobs = n;
    return 0;
}

int ts_garch_forecast_var(const ts_garch_model *m, double last_sigma2,
                          double last_resid, int h, double *var_out)
{
    if (!m || !var_out || h < 1) return -1;
    double uncond = m->omega / (1.0 - m->alpha - m->beta);
    double v = m->omega + m->alpha * last_resid * last_resid
             + m->beta * last_sigma2;
    for (int s = 0; s < h; s++) {
        var_out[s] = v;
        v = uncond + (m->alpha + m->beta) * (v - uncond);
    }
    return 0;
}
