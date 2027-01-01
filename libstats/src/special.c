/*
 * Special functions and shared utilities.
 *
 * Regularised incomplete gamma: series expansion when x < a + 1,
 * Lentz continued fraction otherwise (the classic Numerical Recipes
 * split; both converge to ~1e-14 relative accuracy here).
 * Normal quantile: Acklam's rational approximation refined by two
 * Halley steps against the erfc-based CDF, giving ~1e-12 accuracy.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

const char *ls_strerror(ls_status status)
{
    switch (status) {
    case LS_OK: return "ok";
    case LS_ERR_INVALID: return "invalid argument";
    case LS_ERR_NOMEM: return "out of memory";
    case LS_ERR_SINGULAR: return "singular matrix";
    case LS_ERR_NO_CONVERGE: return "optimiser did not converge";
    case LS_ERR_NO_EVENTS: return "no observed events";
    }
    return "unknown error";
}

ls_status ls_validate(const double *times, const int *events, int n,
                      int require_positive, int *n_events_out)
{
    if (times == NULL || events == NULL || n <= 0)
        return LS_ERR_INVALID;
    int n_events = 0;
    for (int i = 0; i < n; i++) {
        if (!isfinite(times[i]))
            return LS_ERR_INVALID;
        if (require_positive ? (times[i] <= 0.0) : (times[i] < 0.0))
            return LS_ERR_INVALID;
        if (events[i] != 0)
            n_events++;
    }
    if (n_events_out != NULL)
        *n_events_out = n_events;
    return LS_OK;
}

/* Stable merge sort of indices by time, O(n log n). */
static void merge_sort_idx(const double *times, int *idx, int *tmp,
                           int lo, int hi)
{
    if (hi - lo <= 1)
        return;
    int mid = lo + (hi - lo) / 2;
    merge_sort_idx(times, idx, tmp, lo, mid);
    merge_sort_idx(times, idx, tmp, mid, hi);
    int i = lo, j = mid, k = lo;
    while (i < mid && j < hi)
        tmp[k++] = (times[idx[i]] <= times[idx[j]]) ? idx[i++] : idx[j++];
    while (i < mid)
        tmp[k++] = idx[i++];
    while (j < hi)
        tmp[k++] = idx[j++];
    for (i = lo; i < hi; i++)
        idx[i] = tmp[i];
}

int *ls_sorted_indices(const double *times, int n)
{
    int *idx = malloc((size_t)n * sizeof(int));
    int *tmp = malloc((size_t)n * sizeof(int));
    if (idx == NULL || tmp == NULL) {
        free(idx);
        free(tmp);
        return NULL;
    }
    for (int i = 0; i < n; i++)
        idx[i] = i;
    merge_sort_idx(times, idx, tmp, 0, n);
    free(tmp);
    return idx;
}

/* Gaussian elimination with partial pivoting on an augmented copy. */
static ls_status gauss_solve(const double *A, const double *b, int p,
                             double *x)
{
    double *aug = malloc((size_t)p * (size_t)(p + 1) * sizeof(double));
    if (aug == NULL)
        return LS_ERR_NOMEM;
    for (int i = 0; i < p; i++) {
        memcpy(&aug[i * (p + 1)], &A[i * p], (size_t)p * sizeof(double));
        aug[i * (p + 1) + p] = b[i];
    }
    for (int col = 0; col < p; col++) {
        int piv = col;
        double best = fabs(aug[col * (p + 1) + col]);
        for (int r = col + 1; r < p; r++) {
            double v = fabs(aug[r * (p + 1) + col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best == 0.0 || !isfinite(best)) {
            free(aug);
            return LS_ERR_SINGULAR;
        }
        if (piv != col) {
            for (int c = col; c <= p; c++) {
                double tmp = aug[col * (p + 1) + c];
                aug[col * (p + 1) + c] = aug[piv * (p + 1) + c];
                aug[piv * (p + 1) + c] = tmp;
            }
        }
        double d = aug[col * (p + 1) + col];
        for (int r = col + 1; r < p; r++) {
            double f = aug[r * (p + 1) + col] / d;
            if (f == 0.0)
                continue;
            for (int c = col; c <= p; c++)
                aug[r * (p + 1) + c] -= f * aug[col * (p + 1) + c];
        }
    }
    for (int i = p - 1; i >= 0; i--) {
        double s = aug[i * (p + 1) + p];
        for (int c = i + 1; c < p; c++)
            s -= aug[i * (p + 1) + c] * x[c];
        x[i] = s / aug[i * (p + 1) + i];
    }
    free(aug);
    return LS_OK;
}

ls_status ls_solve(const double *A, const double *b, int p, double *x)
{
    return gauss_solve(A, b, p, x);
}

ls_status ls_invert(const double *A, int p, double *inv_out)
{
    double *e = calloc((size_t)p, sizeof(double));
    double *col = malloc((size_t)p * sizeof(double));
    if (e == NULL || col == NULL) {
        free(e);
        free(col);
        return LS_ERR_NOMEM;
    }
    for (int j = 0; j < p; j++) {
        memset(e, 0, (size_t)p * sizeof(double));
        e[j] = 1.0;
        ls_status st = gauss_solve(A, e, p, col);
        if (st != LS_OK) {
            free(e);
            free(col);
            return st;
        }
        for (int i = 0; i < p; i++)
            inv_out[i * p + j] = col[i];
    }
    free(e);
    free(col);
    return LS_OK;
}

/* ------------------------------------------------------------------ */

#define GAMMA_EPS 3e-14
#define GAMMA_ITMAX 1000
#define GAMMA_FPMIN 1e-300

/* Series representation of P(a,x); good for x < a + 1. */
static double gamma_p_series(double a, double x)
{
    double ap = a;
    double sum = 1.0 / a;
    double del = sum;
    for (int i = 0; i < GAMMA_ITMAX; i++) {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if (fabs(del) < fabs(sum) * GAMMA_EPS)
            break;
    }
    return sum * exp(-x + a * log(x) - lgamma(a));
}

/* Continued fraction representation of Q(a,x); good for x >= a + 1. */
static double gamma_q_cf(double a, double x)
{
    double b = x + 1.0 - a;
    double c = 1.0 / GAMMA_FPMIN;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= GAMMA_ITMAX; i++) {
        double an = -(double)i * ((double)i - a);
        b += 2.0;
        d = an * d + b;
        if (fabs(d) < GAMMA_FPMIN)
            d = GAMMA_FPMIN;
        c = b + an / c;
        if (fabs(c) < GAMMA_FPMIN)
            c = GAMMA_FPMIN;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (fabs(del - 1.0) < GAMMA_EPS)
            break;
    }
    return exp(-x + a * log(x) - lgamma(a)) * h;
}

double ls_gammainc_p(double a, double x)
{
    if (a <= 0.0 || x < 0.0 || !isfinite(a) || !isfinite(x))
        return NAN;
    if (x == 0.0)
        return 0.0;
    if (x < a + 1.0)
        return gamma_p_series(a, x);
    return 1.0 - gamma_q_cf(a, x);
}

double ls_gammainc_q(double a, double x)
{
    if (a <= 0.0 || x < 0.0 || !isfinite(a) || !isfinite(x))
        return NAN;
    if (x == 0.0)
        return 1.0;
    if (x < a + 1.0)
        return 1.0 - gamma_p_series(a, x);
    return gamma_q_cf(a, x);
}

double ls_chi2_sf(double x, double df)
{
    if (df <= 0.0 || x < 0.0)
        return NAN;
    if (x == 0.0)
        return 1.0;
    return ls_gammainc_q(0.5 * df, 0.5 * x);
}

double ls_norm_cdf(double z)
{
    return 0.5 * erfc(-z / sqrt(2.0));
}

double ls_norm_quantile(double p)
{
    if (!(p > 0.0 && p < 1.0))
        return NAN;
    /* Acklam's coefficients. */
    static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,
                               -2.759285104469687e+02, 1.383577518672690e+02,
                               -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02,
                               -1.556989798598866e+02, 6.680131188771972e+01,
                               -1.328068155288572e+01};
    static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01,
                               -2.400758277161838e+00, -2.549732539343734e+00,
                               4.374664141464968e+00, 2.938163982698783e+00};
    static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01,
                               2.445134137142996e+00, 3.754408661907416e+00};
    const double plow = 0.02425;
    const double phigh = 1.0 - plow;
    double q, r, z;
    if (p < plow) {
        q = sqrt(-2.0 * log(p));
        z = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q +
             c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else if (p <= phigh) {
        q = p - 0.5;
        r = q * q;
        z = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r +
             a[5]) *
            q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r +
             1.0);
    } else {
        q = sqrt(-2.0 * log(1.0 - p));
        z = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q +
              c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    /* Two Halley refinement steps against the erfc-based CDF. */
    for (int i = 0; i < 2; i++) {
        double err = ls_norm_cdf(z) - p;
        double pdf = exp(-0.5 * z * z) / sqrt(2.0 * 3.14159265358979323846);
        if (pdf == 0.0)
            break;
        double u = err / pdf;
        z -= u / (1.0 + 0.5 * z * u);
    }
    return z;
}
