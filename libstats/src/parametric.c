/*
 * Weibull and lognormal maximum likelihood under right censoring,
 * plus their reliability / hazard / mean-life functions.
 *
 * Optimisation is our own BFGS (quasi-Newton) with Armijo backtracking
 * line search, run in an unconstrained reparameterisation:
 *   Weibull:   theta = (log k, log lambda)
 *   lognormal: theta = (mu, log sigma)
 * Analytic gradients of the negative log-likelihood are used.
 * Parameter standard errors come from the observed information
 * (Hessian of the negative log-likelihood in theta space, obtained by
 * central differences of the analytic gradient), inverted and mapped
 * back to the original parameters by the delta method.
 *
 * Log-likelihoods (delta = 1 event, 0 right-censored):
 *   Weibull:  event    log k - k log lambda + (k-1) log t - (t/lambda)^k
 *             censored -(t/lambda)^k
 *   lognormal: event   -log t - log sigma - 0.5 log(2 pi) - z^2/2
 *             censored log(1 - Phi(z)),  z = (log t - mu)/sigma
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

static const double LOG_SQRT_2PI = 0.91893853320467274178;

/* ---------------- objective definitions ---------------- */

typedef struct {
    const double *times;
    const int *events;
    int n;
    int kind; /* 0 = Weibull, 1 = lognormal */
} param_obj;

/* log(1 - Phi(z)) stably, including far right tail. */
static double log_norm_sf(double z)
{
    if (z < 8.0)
        return log(0.5 * erfc(z / sqrt(2.0)));
    /* Asymptotic: S(z) ~ phi(z)/z * (1 - 1/z^2 + 3/z^4 - 15/z^6). */
    double iz2 = 1.0 / (z * z);
    double series = 1.0 - iz2 + 3.0 * iz2 * iz2 - 15.0 * iz2 * iz2 * iz2;
    return -0.5 * z * z - LOG_SQRT_2PI - log(z) + log(series);
}

/* Negative log-likelihood and its gradient at theta[2]. */
static double param_nll(const param_obj *obj, const double theta[2],
                        double grad[2])
{
    double nll = 0.0;
    grad[0] = 0.0;
    grad[1] = 0.0;
    if (obj->kind == 0) {
        /* Weibull, theta = (log k, log lambda). With u = k(log t - b),
         * w = exp(u) = (t/lambda)^k:
         *   event ll    = a - log t + u - w
         *   censored ll = -w
         *   d ll/da: event 1 + u - w u;  censored -w u
         *   d ll/db: event k(w - 1);     censored k w            */
        double a = theta[0], b = theta[1];
        double k = exp(a);
        for (int i = 0; i < obj->n; i++) {
            double logt = log(obj->times[i]);
            double u = k * (logt - b);
            double w = exp(u);
            if (obj->events[i] != 0) {
                nll -= a - logt + u - w;
                grad[0] -= 1.0 + u - w * u;
                grad[1] -= k * (w - 1.0);
            } else {
                nll += w;
                grad[0] += w * u;
                grad[1] -= k * w;
            }
        }
    } else {
        /* Lognormal, theta = (mu, log sigma), z = (log t - mu)/sigma,
         * r = phi(z) / (1 - Phi(z)) (inverse Mills ratio):
         *   d ll/dmu:      event z/sigma;      censored r/sigma
         *   d ll/dlog sig: event -1 + z^2;     censored r z       */
        double mu = theta[0];
        double sigma = exp(theta[1]);
        for (int i = 0; i < obj->n; i++) {
            double logt = log(obj->times[i]);
            double z = (logt - mu) / sigma;
            if (obj->events[i] != 0) {
                nll -= -logt - theta[1] - LOG_SQRT_2PI - 0.5 * z * z;
                grad[0] -= z / sigma;
                grad[1] -= -1.0 + z * z;
            } else {
                double log_sf = log_norm_sf(z);
                double r = exp(-0.5 * z * z - LOG_SQRT_2PI - log_sf);
                nll -= log_sf;
                grad[0] -= r / sigma;
                grad[1] -= r * z;
            }
        }
    }
    return nll;
}

/* ---------------- BFGS optimiser (2-D) ---------------- */

typedef struct {
    double theta[2];
    double nll;
    double cov[4]; /* covariance in theta space, row-major */
    int iterations;
    int converged;
} bfgs_result;

static ls_status bfgs_minimise(const param_obj *obj, double theta0[2],
                               bfgs_result *res)
{
    double x[2] = {theta0[0], theta0[1]};
    double g[2];
    double f = param_nll(obj, x, g);
    if (!isfinite(f))
        return LS_ERR_NO_CONVERGE;

    /* Inverse-Hessian approximation; curvature is O(n), so start at
     * I/n rather than I to keep the first step sane. */
    double hinv[4] = {1.0 / obj->n, 0.0, 0.0, 1.0 / obj->n};
    const double grad_tol = 1e-7 * (double)obj->n;
    int converged = 0;
    int iter = 0;
    const int max_iter = 500;

    for (iter = 1; iter <= max_iter; iter++) {
        double gnorm = fmax(fabs(g[0]), fabs(g[1]));
        if (gnorm < grad_tol) {
            converged = 1;
            break;
        }
        double d[2] = {-(hinv[0] * g[0] + hinv[1] * g[1]),
                       -(hinv[2] * g[0] + hinv[3] * g[1])};
        double gd = g[0] * d[0] + g[1] * d[1];
        if (!(gd < 0.0)) {
            /* Not a descent direction (round-off): reset to scaled
             * steepest descent. */
            hinv[0] = hinv[3] = 1.0 / obj->n;
            hinv[1] = hinv[2] = 0.0;
            d[0] = -g[0] / obj->n;
            d[1] = -g[1] / obj->n;
            gd = g[0] * d[0] + g[1] * d[1];
        }
        /* Armijo backtracking. */
        double alpha = 1.0;
        double x_new[2], g_new[2], f_new = INFINITY;
        int accepted = 0;
        for (int ls = 0; ls < 80; ls++) {
            x_new[0] = x[0] + alpha * d[0];
            x_new[1] = x[1] + alpha * d[1];
            f_new = param_nll(obj, x_new, g_new);
            if (isfinite(f_new) && f_new <= f + 1e-4 * alpha * gd) {
                accepted = 1;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted)
            break;

        double s[2] = {x_new[0] - x[0], x_new[1] - x[1]};
        double y[2] = {g_new[0] - g[0], g_new[1] - g[1]};
        double ys = y[0] * s[0] + y[1] * s[1];
        if (ys > 1e-12) {
            /* BFGS inverse-Hessian update:
             * H' = H - (s y' H + H y s')/(y's) + s s' (1 + y'Hy/(y's))/(y's) */
            double hy[2] = {hinv[0] * y[0] + hinv[1] * y[1],
                            hinv[2] * y[0] + hinv[3] * y[1]};
            double yhy = y[0] * hy[0] + y[1] * hy[1];
            double coef = (1.0 + yhy / ys) / ys;
            double h_new[4];
            for (int a = 0; a < 2; a++) {
                for (int b = 0; b < 2; b++) {
                    h_new[a * 2 + b] = hinv[a * 2 + b] -
                                       (s[a] * hy[b] + hy[a] * s[b]) / ys +
                                       coef * s[a] * s[b];
                }
            }
            memcpy(hinv, h_new, sizeof(hinv));
        }
        x[0] = x_new[0];
        x[1] = x_new[1];
        g[0] = g_new[0];
        g[1] = g_new[1];
        f = f_new;
        if (fmax(fabs(s[0]), fabs(s[1])) < 1e-12 &&
            fmax(fabs(g[0]), fabs(g[1])) < 1e-5 * (double)obj->n) {
            converged = 1;
            break;
        }
    }
    if (!converged)
        return LS_ERR_NO_CONVERGE;

    /* Observed information in theta space: central differences of the
     * analytic gradient, symmetrised, then inverted. */
    double hess[4];
    for (int j = 0; j < 2; j++) {
        double h = 1e-5 * (1.0 + fabs(x[j]));
        double xp[2] = {x[0], x[1]};
        double xm[2] = {x[0], x[1]};
        double gp[2], gm[2];
        xp[j] += h;
        xm[j] -= h;
        (void)param_nll(obj, xp, gp);
        (void)param_nll(obj, xm, gm);
        hess[0 * 2 + j] = (gp[0] - gm[0]) / (2.0 * h);
        hess[1 * 2 + j] = (gp[1] - gm[1]) / (2.0 * h);
    }
    double off = 0.5 * (hess[1] + hess[2]);
    hess[1] = off;
    hess[2] = off;
    ls_status st = ls_invert(hess, 2, res->cov);
    if (st != LS_OK)
        return st;
    if (!(res->cov[0] > 0.0) || !(res->cov[3] > 0.0))
        return LS_ERR_SINGULAR;

    res->theta[0] = x[0];
    res->theta[1] = x[1];
    res->nll = f;
    res->iterations = iter;
    res->converged = converged;
    return LS_OK;
}

/* ---------------- fits ---------------- */

ls_status weibull_fit(const double *times, const int *events, int n,
                      weibull_result *out)
{
    if (out == NULL)
        return LS_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    int n_events = 0;
    ls_status st = ls_validate(times, events, n, 1, &n_events);
    if (st != LS_OK)
        return st;
    if (n_events == 0)
        return LS_ERR_NO_EVENTS;

    double mean_t = 0.0;
    for (int i = 0; i < n; i++)
        mean_t += times[i];
    mean_t /= (double)n;

    param_obj obj = {times, events, n, 0};
    double theta0[2] = {0.0, log(mean_t)}; /* k = 1, lambda = mean t */
    bfgs_result res;
    memset(&res, 0, sizeof(res));
    st = bfgs_minimise(&obj, theta0, &res);
    if (st != LS_OK)
        return st;

    out->shape = exp(res.theta[0]);
    out->scale = exp(res.theta[1]);
    /* Delta method: d exp(theta)/d theta = exp(theta). */
    out->se_shape = out->shape * sqrt(res.cov[0]);
    out->se_scale = out->scale * sqrt(res.cov[3]);
    out->loglik = -res.nll;
    out->aic = 4.0 - 2.0 * out->loglik;
    out->n = n;
    out->n_events = n_events;
    out->iterations = res.iterations;
    out->converged = res.converged;
    return LS_OK;
}

ls_status lognormal_fit(const double *times, const int *events, int n,
                        lognormal_result *out)
{
    if (out == NULL)
        return LS_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    int n_events = 0;
    ls_status st = ls_validate(times, events, n, 1, &n_events);
    if (st != LS_OK)
        return st;
    if (n_events == 0)
        return LS_ERR_NO_EVENTS;

    double mean_log = 0.0;
    for (int i = 0; i < n; i++)
        mean_log += log(times[i]);
    mean_log /= (double)n;
    double var_log = 0.0;
    for (int i = 0; i < n; i++) {
        double d = log(times[i]) - mean_log;
        var_log += d * d;
    }
    var_log /= (double)n;
    double sd_log = sqrt(var_log);
    if (sd_log < 0.05)
        sd_log = 0.05;

    param_obj obj = {times, events, n, 1};
    double theta0[2] = {mean_log, log(sd_log)};
    bfgs_result res;
    memset(&res, 0, sizeof(res));
    st = bfgs_minimise(&obj, theta0, &res);
    if (st != LS_OK)
        return st;

    out->mu = res.theta[0];
    out->sigma = exp(res.theta[1]);
    out->se_mu = sqrt(res.cov[0]);
    out->se_sigma = out->sigma * sqrt(res.cov[3]);
    out->loglik = -res.nll;
    out->aic = 4.0 - 2.0 * out->loglik;
    out->n = n;
    out->n_events = n_events;
    out->iterations = res.iterations;
    out->converged = res.converged;
    return LS_OK;
}

/* ---------------- reliability functions ---------------- */

double weibull_reliability(double t, double shape, double scale)
{
    if (!(shape > 0.0) || !(scale > 0.0))
        return NAN;
    if (t <= 0.0)
        return 1.0;
    return exp(-pow(t / scale, shape));
}

double weibull_hazard(double t, double shape, double scale)
{
    if (!(shape > 0.0) || !(scale > 0.0))
        return NAN;
    if (t < 0.0)
        return 0.0;
    if (t == 0.0) {
        if (shape > 1.0)
            return 0.0;
        if (shape == 1.0)
            return 1.0 / scale;
        return INFINITY;
    }
    return (shape / scale) * pow(t / scale, shape - 1.0);
}

double weibull_mean(double shape, double scale)
{
    if (!(shape > 0.0) || !(scale > 0.0))
        return NAN;
    return scale * exp(lgamma(1.0 + 1.0 / shape));
}

double weibull_median(double shape, double scale)
{
    if (!(shape > 0.0) || !(scale > 0.0))
        return NAN;
    return scale * pow(log(2.0), 1.0 / shape);
}

double lognormal_reliability(double t, double mu, double sigma)
{
    if (!(sigma > 0.0))
        return NAN;
    if (t <= 0.0)
        return 1.0;
    double z = (log(t) - mu) / sigma;
    return exp(log_norm_sf(z));
}

double lognormal_hazard(double t, double mu, double sigma)
{
    if (!(sigma > 0.0))
        return NAN;
    if (t <= 0.0)
        return 0.0;
    double z = (log(t) - mu) / sigma;
    double log_pdf = -log(t) - log(sigma) - LOG_SQRT_2PI - 0.5 * z * z;
    return exp(log_pdf - log_norm_sf(z));
}

double lognormal_mean(double mu, double sigma)
{
    if (!(sigma > 0.0))
        return NAN;
    return exp(mu + 0.5 * sigma * sigma);
}

double lognormal_median(double mu, double sigma)
{
    if (!(sigma > 0.0))
        return NAN;
    return exp(mu);
}
