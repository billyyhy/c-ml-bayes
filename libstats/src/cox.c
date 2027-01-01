/*
 * Cox proportional hazards regression.
 *
 * Partial likelihood with the Efron approximation for tied event times.
 * For a distinct event time t with event set D (|D| = d) and risk set R:
 *
 *   l(beta) += sum_{i in D} x_i'beta
 *              - sum_{l=0}^{d-1} log( S0(R) - (l/d) S0(D) )
 *
 * where S0(A) = sum_{i in A} exp(x_i'beta). Gradient and observed
 * information (negative Hessian) follow by differentiating; with
 * S1(A) = sum exp(x'beta) x and S2(A) = sum exp(x'beta) x x':
 *
 *   grad += sum_D x - sum_l S1_adj / S0_adj
 *   info += sum_l [ S2_adj / S0_adj - (S1_adj S1_adj') / S0_adj^2 ]
 *   (adj = R-quantity minus (l/d) times the D-quantity)
 *
 * Maximisation: Newton-Raphson (solve info * delta = grad) with
 * step-halving whenever a full step would decrease the log-likelihood.
 * Standard errors come from the inverse observed information at the MLE.
 *
 * Baseline cumulative hazard: Breslow estimator
 *   dH0(t) = d(t) / S0(R(t)),  H0 = cumsum,  S0(t) = exp(-H0(t)).
 * (Breslow, not Efron-adjusted, for the baseline; the coefficients
 * themselves use Efron. This is the common pairing.)
 *
 * Numerics: exp(x'beta) is computed relative to max(x'beta) so the
 * risk-set sums cannot overflow; the shift is added back in log terms
 * and cancels in gradient/information ratios. Risk-set sums are
 * accumulated in one descending pass over sorted times: O(n p^2).
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

typedef struct {
    const double *times;
    const int *events;
    const double *X;
    int n, p;
    int *idx;     /* subjects sorted by time ascending */
    double *xb;   /* linear predictor per subject */
    double *w;    /* exp(xb - shift) per subject */
    double *s1r, *s2r; /* risk-set sums */
    double *s1d, *s2d; /* event-set sums */
    double *sum_dx;
} cox_ws;

static void cox_ws_free(cox_ws *ws)
{
    free(ws->idx);
    free(ws->xb);
    free(ws->w);
    free(ws->s1r);
    free(ws->s2r);
    free(ws->s1d);
    free(ws->s2d);
    free(ws->sum_dx);
    memset(ws, 0, sizeof(*ws));
}

/* Evaluate partial log-likelihood; if grad/info are non-NULL also fill
 * them (grad length p, info p x p row-major, both zeroed first). */
static double cox_eval(cox_ws *ws, const double *beta, double *grad,
                       double *info)
{
    const int n = ws->n, p = ws->p;
    double shift = -INFINITY;
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int j = 0; j < p; j++)
            s += ws->X[i * p + j] * beta[j];
        ws->xb[i] = s;
        if (s > shift)
            shift = s;
    }
    for (int i = 0; i < n; i++)
        ws->w[i] = exp(ws->xb[i] - shift);

    if (grad != NULL)
        memset(grad, 0, (size_t)p * sizeof(double));
    if (info != NULL)
        memset(info, 0, (size_t)p * (size_t)p * sizeof(double));
    memset(ws->s1r, 0, (size_t)p * sizeof(double));
    memset(ws->s2r, 0, (size_t)p * (size_t)p * sizeof(double));

    double loglik = 0.0;
    double s0r = 0.0;

    /* Descending pass: before handling the block at time t, add the
     * whole block to the risk set (subjects censored at t are still
     * at risk at t). */
    int hi = n;
    while (hi > 0) {
        int lo = hi - 1;
        while (lo > 0 && ws->times[ws->idx[lo - 1]] ==
                              ws->times[ws->idx[hi - 1]])
            lo--;
        /* Add block [lo, hi) to risk-set sums. */
        for (int k = lo; k < hi; k++) {
            int i = ws->idx[k];
            double wi = ws->w[i];
            s0r += wi;
            for (int a = 0; a < p; a++) {
                double wxa = wi * ws->X[i * p + a];
                ws->s1r[a] += wxa;
                for (int b = 0; b < p; b++)
                    ws->s2r[a * p + b] += wxa * ws->X[i * p + b];
            }
        }
        /* Event-set sums for this block. */
        int d = 0;
        double s0d = 0.0;
        memset(ws->s1d, 0, (size_t)p * sizeof(double));
        memset(ws->s2d, 0, (size_t)p * (size_t)p * sizeof(double));
        memset(ws->sum_dx, 0, (size_t)p * sizeof(double));
        for (int k = lo; k < hi; k++) {
            int i = ws->idx[k];
            if (ws->events[i] == 0)
                continue;
            d++;
            loglik += ws->xb[i];
            double wi = ws->w[i];
            s0d += wi;
            for (int a = 0; a < p; a++) {
                double xa = ws->X[i * p + a];
                ws->sum_dx[a] += xa;
                double wxa = wi * xa;
                ws->s1d[a] += wxa;
                for (int b = 0; b < p; b++)
                    ws->s2d[a * p + b] += wxa * ws->X[i * p + b];
            }
        }
        if (d > 0) {
            if (grad != NULL) {
                for (int a = 0; a < p; a++)
                    grad[a] += ws->sum_dx[a];
            }
            for (int l = 0; l < d; l++) {
                double frac = (double)l / (double)d;
                double den = s0r - frac * s0d;
                loglik -= shift + log(den);
                if (grad == NULL && info == NULL)
                    continue;
                for (int a = 0; a < p; a++) {
                    double s1a = ws->s1r[a] - frac * ws->s1d[a];
                    if (grad != NULL)
                        grad[a] -= s1a / den;
                    if (info != NULL) {
                        for (int b = 0; b < p; b++) {
                            double s1b = ws->s1r[b] - frac * ws->s1d[b];
                            double s2ab = ws->s2r[a * p + b] -
                                          frac * ws->s2d[a * p + b];
                            info[a * p + b] +=
                                s2ab / den - s1a * s1b / (den * den);
                        }
                    }
                }
            }
        }
        hi = lo;
    }
    return loglik;
}

void cox_free(cox_result *r)
{
    if (r == NULL)
        return;
    free(r->beta);
    free(r->std_err);
    free(r->hazard_ratio);
    free(r->z);
    free(r->p_value);
    free(r->baseline_time);
    free(r->baseline_cum_hazard);
    free(r->baseline_survival);
    memset(r, 0, sizeof(*r));
}

ls_status cox_fit(const double *times, const int *events, const double *X,
                  int n, int p, cox_result *out)
{
    if (out == NULL)
        return LS_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    if (X == NULL || p <= 0)
        return LS_ERR_INVALID;
    int n_events = 0;
    ls_status st = ls_validate(times, events, n, 0, &n_events);
    if (st != LS_OK)
        return st;
    if (n_events == 0)
        return LS_ERR_NO_EVENTS;
    for (int i = 0; i < n * p; i++) {
        if (!isfinite(X[i]))
            return LS_ERR_INVALID;
    }

    cox_ws ws;
    memset(&ws, 0, sizeof(ws));
    ws.times = times;
    ws.events = events;
    ws.X = X;
    ws.n = n;
    ws.p = p;
    ws.idx = ls_sorted_indices(times, n);
    ws.xb = malloc((size_t)n * sizeof(double));
    ws.w = malloc((size_t)n * sizeof(double));
    ws.s1r = malloc((size_t)p * sizeof(double));
    ws.s2r = malloc((size_t)p * (size_t)p * sizeof(double));
    ws.s1d = malloc((size_t)p * sizeof(double));
    ws.s2d = malloc((size_t)p * (size_t)p * sizeof(double));
    ws.sum_dx = malloc((size_t)p * sizeof(double));

    double *beta = calloc((size_t)p, sizeof(double));
    double *beta_new = malloc((size_t)p * sizeof(double));
    double *grad = malloc((size_t)p * sizeof(double));
    double *info = malloc((size_t)p * (size_t)p * sizeof(double));
    double *delta = malloc((size_t)p * sizeof(double));
    double *cov = malloc((size_t)p * (size_t)p * sizeof(double));

    if (ws.idx == NULL || ws.xb == NULL || ws.w == NULL ||
        ws.s1r == NULL || ws.s2r == NULL || ws.s1d == NULL ||
        ws.s2d == NULL || ws.sum_dx == NULL || beta == NULL ||
        beta_new == NULL || grad == NULL || info == NULL ||
        delta == NULL || cov == NULL) {
        st = LS_ERR_NOMEM;
        goto cleanup;
    }

    {
        double loglik = cox_eval(&ws, beta, grad, info);
        int converged = 0;
        int iter = 0;
        const int max_iter = 100;
        for (iter = 1; iter <= max_iter; iter++) {
            st = ls_solve(info, grad, p, delta);
            if (st != LS_OK)
                goto cleanup;
            /* Step-halving: accept only a non-decreasing loglik. */
            double step = 1.0;
            double loglik_new = -INFINITY;
            int accepted = 0;
            for (int halvings = 0; halvings < 60; halvings++) {
                for (int j = 0; j < p; j++)
                    beta_new[j] = beta[j] + step * delta[j];
                loglik_new = cox_eval(&ws, beta_new, NULL, NULL);
                if (isfinite(loglik_new) &&
                    loglik_new >= loglik - 1e-12) {
                    accepted = 1;
                    break;
                }
                step *= 0.5;
            }
            if (!accepted) {
                st = LS_ERR_NO_CONVERGE;
                goto cleanup;
            }
            double max_step = 0.0, max_beta = 0.0;
            for (int j = 0; j < p; j++) {
                double s = fabs(step * delta[j]);
                if (s > max_step)
                    max_step = s;
                beta[j] = beta_new[j];
                if (fabs(beta[j]) > max_beta)
                    max_beta = fabs(beta[j]);
            }
            loglik = cox_eval(&ws, beta, grad, info);
            (void)loglik_new;
            if (max_beta > 100.0) {
                /* Monotone likelihood / separation: beta runs away. */
                st = LS_ERR_NO_CONVERGE;
                goto cleanup;
            }
            if (max_step < 1e-10 * (1.0 + max_beta)) {
                converged = 1;
                break;
            }
        }
        if (!converged) {
            st = LS_ERR_NO_CONVERGE;
            goto cleanup;
        }

        st = ls_invert(info, p, cov);
        if (st != LS_OK)
            goto cleanup;

        out->beta = malloc((size_t)p * sizeof(double));
        out->std_err = malloc((size_t)p * sizeof(double));
        out->hazard_ratio = malloc((size_t)p * sizeof(double));
        out->z = malloc((size_t)p * sizeof(double));
        out->p_value = malloc((size_t)p * sizeof(double));
        if (out->beta == NULL || out->std_err == NULL ||
            out->hazard_ratio == NULL || out->z == NULL ||
            out->p_value == NULL) {
            st = LS_ERR_NOMEM;
            goto cleanup;
        }
        for (int j = 0; j < p; j++) {
            double var = cov[j * p + j];
            if (!(var > 0.0)) {
                st = LS_ERR_SINGULAR;
                goto cleanup;
            }
            out->beta[j] = beta[j];
            out->std_err[j] = sqrt(var);
            out->hazard_ratio[j] = exp(beta[j]);
            out->z[j] = beta[j] / out->std_err[j];
            out->p_value[j] = erfc(fabs(out->z[j]) / sqrt(2.0));
        }
        out->n = n;
        out->p = p;
        out->n_events = n_events;
        out->iterations = iter;
        out->converged = converged;
        out->loglik = loglik;

        /* Breslow baseline cumulative hazard, ascending event times.
         * ws.xb / ws.w currently hold the final beta's values (from the
         * last cox_eval); recompute shift from xb. */
        int n_baseline = 0;
        for (int i = 0; i < n;) {
            int j = i, d = 0;
            while (j < n && times[ws.idx[j]] == times[ws.idx[i]]) {
                if (events[ws.idx[j]] != 0)
                    d++;
                j++;
            }
            if (d > 0)
                n_baseline++;
            i = j;
        }
        out->baseline_time = malloc((size_t)n_baseline * sizeof(double));
        out->baseline_cum_hazard =
            malloc((size_t)n_baseline * sizeof(double));
        out->baseline_survival =
            malloc((size_t)n_baseline * sizeof(double));
        if (out->baseline_time == NULL ||
            out->baseline_cum_hazard == NULL ||
            out->baseline_survival == NULL) {
            st = LS_ERR_NOMEM;
            goto cleanup;
        }
        out->n_baseline = n_baseline;

        double shift = -INFINITY;
        for (int i = 0; i < n; i++) {
            if (ws.xb[i] > shift)
                shift = ws.xb[i];
        }
        /* Descending pass to get each event time's risk-set sum,
         * filling baseline arrays from the end, then cumulate. */
        double s0r = 0.0;
        int k = n_baseline - 1;
        int hi = n;
        while (hi > 0) {
            int lo = hi - 1;
            while (lo > 0 && times[ws.idx[lo - 1]] ==
                                 times[ws.idx[hi - 1]])
                lo--;
            int d = 0;
            for (int m = lo; m < hi; m++) {
                int i = ws.idx[m];
                s0r += ws.w[i];
                if (events[i] != 0)
                    d++;
            }
            if (d > 0) {
                out->baseline_time[k] = times[ws.idx[lo]];
                /* dH0 = d / (exp(shift) * s0r), computed in log space. */
                out->baseline_cum_hazard[k] =
                    exp(log((double)d) - shift - log(s0r));
                k--;
            }
            hi = lo;
        }
        double cum = 0.0;
        for (int m = 0; m < n_baseline; m++) {
            cum += out->baseline_cum_hazard[m];
            out->baseline_cum_hazard[m] = cum;
            out->baseline_survival[m] = exp(-cum);
        }
        st = LS_OK;
    }

cleanup:
    free(beta);
    free(beta_new);
    free(grad);
    free(info);
    free(delta);
    free(cov);
    cox_ws_free(&ws);
    if (st != LS_OK)
        cox_free(out);
    return st;
}

double cox_predict_survival(const cox_result *r, const double *x, double t)
{
    if (r == NULL || x == NULL || r->beta == NULL)
        return NAN;
    double xb = 0.0;
    for (int j = 0; j < r->p; j++)
        xb += x[j] * r->beta[j];
    double h0 = 0.0;
    for (int k = 0; k < r->n_baseline && r->baseline_time[k] <= t; k++)
        h0 = r->baseline_cum_hazard[k];
    return exp(-h0 * exp(xb));
}
