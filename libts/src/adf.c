#include "ts.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* MacKinnon asymptotic critical values with a c/T finite-sample
 * adjustment (see header: approximation, not exact MacKinnon 2010
 * response-surface coefficients).
 * rows: trend type; cols: 1%, 5%, 10% */
static const double crit_inf[3][3] = {
    {-2.5658, -1.9393, -1.6156},   /* no constant        */
    {-3.4304, -2.8615, -2.5668},   /* constant           */
    {-3.9588, -3.4105, -3.1270}    /* constant + trend   */
};
static const double crit_c[3][3] = {
    {-2.0, -1.0, -0.5},
    {-8.0, -2.9, -1.3},
    {-8.0, -4.0, -2.0}
};

/* ADF regression with given lags, using observations dy_idx for
 * idx = start..n-1 (start fixed across lag choices so AIC values are
 * comparable). Outputs gamma, its t-stat, RSS, nobs. */
static int adf_regress(const double *y, int n, int lags, int ndet,
                       int trend_type, int start,
                       double *gamma_out, double *stat_out,
                       double *rss_out, int *nobs_out)
{
    int k = ndet + 1 + lags;
    int nobs = n - start;
    if (nobs <= k + 5) return -1;
    double *X = calloc((size_t)nobs * k, sizeof(double));
    double *resp = calloc((size_t)nobs, sizeof(double));
    double *beta = malloc(sizeof(double) * k);
    double *se = malloc(sizeof(double) * k);
    double *resid = malloc(sizeof(double) * nobs);
    if (!X || !resp || !beta || !se || !resid) {
        free(X); free(resp); free(beta); free(se); free(resid);
        return -2;
    }
    for (int t = 0; t < nobs; t++) {
        int idx = start + t;             /* y index of dy_t */
        int col = 0;
        if (trend_type >= TS_ADF_CONST) X[t*k+col++] = 1.0;
        if (trend_type == TS_ADF_TREND) X[t*k+col++] = (double)idx;
        X[t*k+col++] = y[idx-1];
        for (int i = 1; i <= lags; i++)
            X[t*k+col++] = y[idx-i] - y[idx-i-1];
        resp[t] = y[idx] - y[idx-1];
    }
    int rc = ts_ols(X, resp, nobs, k, beta, se, resid, NULL);
    free(X); free(resp);
    if (rc != 0) { free(beta); free(se); free(resid); return rc; }
    double rss = 0.0;
    for (int t = 0; t < nobs; t++) rss += resid[t] * resid[t];
    *gamma_out = beta[ndet];
    *stat_out = (se[ndet] > 0.0) ? beta[ndet] / se[ndet] : NAN;
    *rss_out = rss;
    *nobs_out = nobs;
    free(beta); free(se); free(resid);
    return 0;
}

int ts_adf(const double *y, int n, int lags, int trend_type,
           ts_adf_result *out)
{
    if (!y || !out || trend_type < 0 || trend_type > 2) return -1;
    int ndet = (trend_type == TS_ADF_NONE) ? 0
             : (trend_type == TS_ADF_CONST) ? 1 : 2;
    double gamma = 0.0, stat = 0.0, rss = 0.0;
    int nobs = 0;

    if (lags < 0) {
        /* AIC lag selection up to Schwert's rule as the maximum,
         * all candidates on a common sample (as in statsmodels). */
        int maxlags = (int)floor(12.0 * pow(n / 100.0, 0.25));
        int start = maxlags + 1;
        double best_aic = 1e300;
        int best_lags = -1;
        for (int lag = 0; lag <= maxlags; lag++) {
            double g, s, r;
            int no;
            if (adf_regress(y, n, lag, ndet, trend_type, start,
                            &g, &s, &r, &no) != 0)
                continue;
            double aic = no * log(r / no) + 2.0 * (ndet + 1 + lag);
            if (aic < best_aic) {
                best_aic = aic; best_lags = lag;
                gamma = g; stat = s; rss = r; nobs = no;
            }
        }
        if (best_lags < 0) return -1;
        lags = best_lags;
    } else {
        if (adf_regress(y, n, lags, ndet, trend_type, lags + 1,
                        &gamma, &stat, &rss, &nobs) != 0)
            return -1;
    }
    (void)rss;

    memset(out, 0, sizeof(*out));
    out->gamma = gamma;
    out->stat = stat;
    out->lags = lags;
    out->nobs = nobs;
    out->trend_type = trend_type;
    for (int i = 0; i < 3; i++)
        out->crit[i] = crit_inf[trend_type][i]
                     + crit_c[trend_type][i] / (double)nobs;

    /* Crude p-value: interpolate logit(p) linearly in stat between the
     * (crit, p) anchors (1%, 5%, 10%), extrapolate with the end slopes,
     * clamp to [0.0005, 0.995]. Rough guide only. */
    static const double ps[3] = {0.01, 0.05, 0.10};
    double lg[3];
    for (int i = 0; i < 3; i++) lg[i] = log(ps[i] / (1.0 - ps[i]));
    double s = out->stat, l;
    if (s <= out->crit[1]) {
        double slope = (lg[1] - lg[0]) / (out->crit[1] - out->crit[0]);
        l = lg[0] + slope * (s - out->crit[0]);
    } else {
        double slope = (lg[2] - lg[1]) / (out->crit[2] - out->crit[1]);
        l = lg[1] + slope * (s - out->crit[1]);
    }
    double p = 1.0 / (1.0 + exp(-l));
    if (p < 0.0005) p = 0.0005;
    if (p > 0.995) p = 0.995;
    out->pvalue_approx = p;
    return 0;
}
