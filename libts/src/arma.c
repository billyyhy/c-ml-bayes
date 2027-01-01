#include "ts.h"
#include "internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void fill_ic(double sigma2, int nobs, int npar,
                    double *aic, double *bic)
{
    double ll = -0.5 * nobs * (log(2.0 * M_PI * sigma2) + 1.0);
    *aic = -2.0 * ll + 2.0 * (npar + 1);          /* +1 for sigma2 */
    *bic = -2.0 * ll + log((double)nobs) * (npar + 1);
}

/* ---------------- AR: Yule-Walker ---------------- */
int ts_ar_yule_walker(const double *y, int n, int p, ts_ar_model *out)
{
    if (!y || !out || p < 0 || p > TS_MAX_ORDER || n <= p + 2) return -1;
    memset(out, 0, sizeof(*out));
    out->p = p;
    out->mean = ts_mean(y, n);
    out->nobs = n;
    if (p == 0) {
        double mu = out->mean, s = 0.0;
        for (int t = 0; t < n; t++) { double d = y[t]-mu; s += d*d; }
        out->sigma2 = s / n;
        out->intercept = mu;
        fill_ic(out->sigma2, n, 1, &out->aic, &out->bic);
        return 0;
    }
    double *r = malloc(sizeof(double) * (p + 1));
    double *c = malloc(sizeof(double) * (p + 1));
    double *phi = calloc((size_t)(p + 1), sizeof(double));
    double *prev = calloc((size_t)(p + 1), sizeof(double));
    if (!r || !c || !phi || !prev) {
        free(r); free(c); free(phi); free(prev); return -2;
    }
    if (ts_acf(y, n, p, r, c) != 0) {
        free(r); free(c); free(phi); free(prev); return -2;
    }
    /* Durbin-Levinson to order p */
    phi[1] = r[1];
    double v = 1.0 - r[1] * r[1];
    for (int k = 2; k <= p; k++) {
        memcpy(prev, phi, sizeof(double) * (p + 1));
        double num = r[k];
        for (int j = 1; j < k; j++) num -= prev[j] * r[k-j];
        double phikk = (v > 1e-14) ? num / v : 0.0;
        phi[k] = phikk;
        for (int j = 1; j < k; j++) phi[j] = prev[j] - phikk * prev[k-j];
        v *= (1.0 - phikk * phikk);
        if (v < 0.0) v = 0.0;
    }
    double sumphi = 0.0;
    for (int i = 1; i <= p; i++) {
        out->phi[i-1] = phi[i];
        sumphi += phi[i];
    }
    out->sigma2 = c[0] * v;
    out->intercept = out->mean * (1.0 - sumphi);
    fill_ic(out->sigma2, n, p + 1, &out->aic, &out->bic);
    free(r); free(c); free(phi); free(prev);
    return 0;
}

/* ---------------- AR: OLS / conditional LS ---------------- */
int ts_ar_ols(const double *y, int n, int p, ts_ar_model *out)
{
    if (!y || !out || p < 0 || p > TS_MAX_ORDER || n <= 2 * p + 2)
        return -1;
    memset(out, 0, sizeof(*out));
    out->p = p;
    if (p == 0) return ts_ar_yule_walker(y, n, 0, out);
    int nobs = n - p, k = p + 1;
    double *X = malloc(sizeof(double) * (size_t)nobs * k);
    double *resp = malloc(sizeof(double) * nobs);
    double *beta = malloc(sizeof(double) * k);
    if (!X || !resp || !beta) { free(X); free(resp); free(beta); return -2; }
    for (int t = 0; t < nobs; t++) {
        X[t*k] = 1.0;
        for (int i = 1; i <= p; i++) X[t*k+i] = y[p+t-i];
        resp[t] = y[p+t];
    }
    double s2 = 0.0;
    int rc = ts_ols(X, resp, nobs, k, beta, NULL, NULL, &s2);
    free(X); free(resp);
    if (rc != 0) { free(beta); return rc; }
    out->intercept = beta[0];
    double sumphi = 0.0;
    for (int i = 1; i <= p; i++) {
        out->phi[i-1] = beta[i];
        sumphi += beta[i];
    }
    free(beta);
    out->mean = (fabs(1.0 - sumphi) > 1e-12)
              ? out->intercept / (1.0 - sumphi) : ts_mean(y, n);
    out->sigma2 = s2 * (nobs - k) / nobs;   /* ML-style divisor for IC */
    out->nobs = nobs;
    fill_ic(out->sigma2, nobs, p + 1, &out->aic, &out->bic);
    return 0;
}

/* ---------------- ARMA CSS ---------------- */
/* Penalty if AR or MA roots inside/on the unit circle. */
static double root_penalty(const double *phi, int p,
                           const double *theta, int q, double scale)
{
    double pen = 0.0;
    if (p > 0) {
        double c[TS_MAX_ORDER + 1];
        c[0] = 1.0;
        for (int i = 0; i < p; i++) c[i+1] = -phi[i];
        double mn = ts_poly_min_root_modulus(c, p);
        if (mn <= 1.001) pen += (1.05 - mn) * scale;
    }
    if (q > 0) {
        double c[TS_MAX_ORDER + 1];
        c[0] = 1.0;
        for (int i = 0; i < q; i++) c[i+1] = theta[i];
        double mn = ts_poly_min_root_modulus(c, q);
        if (mn <= 1.001) pen += (1.05 - mn) * scale;
    }
    return pen;
}

double ts_arma_css_value(const double *y, int n, const ts_arma_model *m)
{
    int p = m->p, q = m->q;
    double scale = 1e6 * (1.0 + ts_var(y, n)) * n;
    double pen = root_penalty(m->phi, p, m->theta, q, scale);
    if (pen > 0.0) return pen + scale;
    /* residuals, e_t = 0 and y_t = mean before the sample */
    double *e = calloc((size_t)n, sizeof(double));
    if (!e) return 1e300;
    double css = 0.0;
    for (int t = 0; t < n; t++) {
        double pred = m->mean;
        for (int i = 1; i <= p; i++)
            pred += m->phi[i-1] * ((t-i >= 0 ? y[t-i] : m->mean) - m->mean);
        for (int j = 1; j <= q; j++)
            if (t-j >= 0) pred += m->theta[j-1] * e[t-j];
        e[t] = y[t] - pred;
        if (!isfinite(e[t]) || fabs(e[t]) > 1e12) { free(e); return 1e100; }
        css += e[t] * e[t];
    }
    free(e);
    return css;
}

typedef struct { const double *y; int n, p, q; } css_ctx;

static double css_obj(const double *x, int dim, void *ctx_)
{
    (void)dim;
    css_ctx *ctx = ctx_;
    ts_arma_model m;
    memset(&m, 0, sizeof(m));
    m.p = ctx->p; m.q = ctx->q; m.mean = x[0];
    for (int i = 0; i < ctx->p; i++) m.phi[i] = x[1+i];
    for (int j = 0; j < ctx->q; j++) m.theta[j] = x[1+ctx->p+j];
    return ts_arma_css_value(ctx->y, ctx->n, &m);
}

int ts_arma_css(const double *y, int n, int p, int q, ts_arma_model *out)
{
    if (!y || !out || p < 0 || q < 0 || p > TS_MAX_ORDER ||
        q > TS_MAX_ORDER || n < 20) return -1;
    memset(out, 0, sizeof(*out));
    out->p = p; out->q = q; out->nobs = n;
    int dim = 1 + p + q;
    double mu = ts_mean(y, n), sd = sqrt(ts_var(y, n));
    if (!(sd > 0.0)) return -2;

    /* AR start from Yule-Walker */
    double phi0[TS_MAX_ORDER] = {0};
    if (p > 0) {
        ts_ar_model ar;
        if (ts_ar_yule_walker(y, n, p, &ar) == 0)
            memcpy(phi0, ar.phi, sizeof(double) * p);
    }
    /* multi-start over a common theta initial value */
    static const double theta_inits[] = {0.0, 0.3, -0.3, 0.6, -0.6};
    int nstarts = (q > 0) ? 5 : 1;
    double best_f = 1e300;
    double *best_x = malloc(sizeof(double) * dim);
    double *x = malloc(sizeof(double) * dim);
    double *step = malloc(sizeof(double) * dim);
    if (!best_x || !x || !step) {
        free(best_x); free(x); free(step); return -2;
    }
    css_ctx ctx = {y, n, p, q};
    for (int s = 0; s < nstarts; s++) {
        x[0] = mu;
        for (int i = 0; i < p; i++) x[1+i] = phi0[i];
        for (int j = 0; j < q; j++)
            x[1+p+j] = (j == 0) ? theta_inits[s] : 0.0;
        step[0] = 0.1 * sd + 1e-3;
        for (int i = 1; i < dim; i++) step[i] = 0.1;
        double f = ts_nelder_mead(css_obj, x, step, dim,
                                  400 * dim + 400, &ctx);
        /* restart once with a smaller simplex to polish */
        for (int i = 0; i < dim; i++) step[i] *= 0.3;
        f = ts_nelder_mead(css_obj, x, step, dim, 400 * dim + 400, &ctx);
        if (f < best_f) {
            best_f = f;
            memcpy(best_x, x, sizeof(double) * dim);
        }
    }
    out->mean = best_x[0];
    for (int i = 0; i < p; i++) out->phi[i] = best_x[1+i];
    for (int j = 0; j < q; j++) out->theta[j] = best_x[1+p+j];
    out->css = best_f;
    out->sigma2 = best_f / n;
    fill_ic(out->sigma2, n, dim, &out->aic, &out->bic);
    free(best_x); free(x); free(step);
    return 0;
}

/* ---------------- ARMA / AR forecast ---------------- */
int ts_arma_forecast(const double *y, int n, const ts_arma_model *m,
                     int h, double *mean_out, double *var_out)
{
    if (!y || !m || !mean_out || !var_out || n < 1 || h < 1) return -1;
    int p = m->p, q = m->q;
    /* in-sample residuals for the MA part */
    double *e = calloc((size_t)n, sizeof(double));
    double *fc = malloc(sizeof(double) * h);
    double *psi = malloc(sizeof(double) * h);
    if (!e || !fc || !psi) { free(e); free(fc); free(psi); return -2; }
    for (int t = 0; t < n; t++) {
        double pred = m->mean;
        for (int i = 1; i <= p; i++)
            pred += m->phi[i-1] * ((t-i >= 0 ? y[t-i] : m->mean) - m->mean);
        for (int j = 1; j <= q; j++)
            if (t-j >= 0) pred += m->theta[j-1] * e[t-j];
        e[t] = y[t] - pred;
    }
    for (int s = 1; s <= h; s++) {
        double pred = m->mean;
        for (int i = 1; i <= p; i++) {
            int idx = s - i;   /* <=0: observed y[n+idx-1]; >0: forecast */
            double val = (idx <= 0) ? ((n+idx-1 >= 0) ? y[n+idx-1] : m->mean)
                                    : fc[idx-1];
            pred += m->phi[i-1] * (val - m->mean);
        }
        for (int j = 1; j <= q; j++) {
            int idx = s - j;   /* residual at time n+idx; future e = 0 */
            if (idx <= 0 && n+idx-1 >= 0) pred += m->theta[j-1] * e[n+idx-1];
        }
        fc[s-1] = pred;
        mean_out[s-1] = pred;
    }
    /* psi weights: psi_0 = 1, psi_j = theta_j + sum_i phi_i psi_{j-i} */
    double cum = 0.0;
    for (int j = 0; j < h; j++) {
        double v = (j == 0) ? 1.0 : ((j <= q) ? m->theta[j-1] : 0.0);
        if (j > 0)
            for (int i = 1; i <= p && i <= j; i++)
                v += m->phi[i-1] * psi[j-i];
        psi[j] = v;
        cum += v * v;
        var_out[j] = m->sigma2 * cum;
    }
    free(e); free(fc); free(psi);
    return 0;
}

int ts_ar_forecast(const double *y, int n, const ts_ar_model *m,
                   int h, double *mean_out, double *var_out)
{
    if (!m) return -1;
    ts_arma_model am;
    memset(&am, 0, sizeof(am));
    am.p = m->p; am.q = 0; am.mean = m->mean; am.sigma2 = m->sigma2;
    memcpy(am.phi, m->phi, sizeof(double) * m->p);
    return ts_arma_forecast(y, n, &am, h, mean_out, var_out);
}
