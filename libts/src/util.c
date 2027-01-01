#include "ts.h"
#include "internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- RNG ---------------- */
void ts_rng_seed(ts_rng *r, uint64_t seed)
{
    r->state = seed ? seed : 0x9E3779B97F4A7C15ULL;
    r->spare = 0.0;
    r->has_spare = 0;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double ts_rng_uniform(ts_rng *r)
{
    return (double)(splitmix64(&r->state) >> 11) * (1.0 / 9007199254740992.0);
}

double ts_rng_normal(ts_rng *r)
{
    if (r->has_spare) { r->has_spare = 0; return r->spare; }
    double u1, u2;
    do { u1 = ts_rng_uniform(r); } while (u1 <= 1e-300);
    u2 = ts_rng_uniform(r);
    double rad = sqrt(-2.0 * log(u1));
    double ang = 2.0 * M_PI * u2;
    r->spare = rad * sin(ang);
    r->has_spare = 1;
    return rad * cos(ang);
}

/* ---------------- normal quantile ----------------
 * Acklam's rational approximation as the initial guess, then two
 * Halley refinement steps against Phi(x) = 0.5*erfc(-x/sqrt(2)).
 * The raw Acklam guess alone is only good to ~1.8e-4 in the central
 * region (measured at p=0.975; the tails are ~1e-9), despite the
 * 1e-9 figure often quoted for it. Halley converges cubically, so
 * one step takes 1.8e-4 to ~1e-11 and the second to machine
 * precision; measured |error| < 1e-11 over p in [1e-10, 1-1e-10]
 * against a high-precision reference (tests/test_python.py).
 * Refinement is done in long double so exp(x^2/2) does not overflow
 * for extreme p (|x| up to ~37 at p ~ 1e-300). */
double ts_norm_quantile(double p)
{
    static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,
        -2.759285984469534e+02, 1.383577518672690e+02,
        -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02,
        -1.556989798598866e+02, 6.680131188771972e+01,
        -1.328068155288572e+01};
    static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
        4.374664141464968e+00, 2.938163982698783e+00};
    static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e+00, 3.754408661907416e+00};
    const double plow = 0.02425, phigh = 1.0 - plow;
    double q, r, x;
    if (p <= 0.0 || p >= 1.0) return NAN;
    if (p < plow) {
        q = sqrt(-2.0 * log(p));
        x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
            ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    } else if (p > phigh) {
        q = sqrt(-2.0 * log(1.0 - p));
        x = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
             ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    } else {
        q = p - 0.5;
        r = q * q;
        x = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5]) * q /
            (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
    }
    /* Two Halley steps: u = (Phi(x)-p) / phi(x), x -= u/(1 + x*u/2).
     * erfc form keeps Phi accurate in both tails. */
    {
        long double xl = x;
        const long double sqrt2 = 1.41421356237309504880L;
        const long double sqrt2pi = 2.50662827463100050242L;
        for (int it = 0; it < 2; it++) {
            long double cdf = 0.5L * erfcl(-xl / sqrt2);
            long double u = (cdf - (long double)p) * sqrt2pi *
                            expl(0.5L * xl * xl);
            xl -= u / (1.0L + 0.5L * xl * u);
        }
        x = (double)xl;
    }
    return x;
}

/* ---------------- descriptive ---------------- */
double ts_mean(const double *y, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++) s += y[i];
    return n > 0 ? s / n : NAN;
}

double ts_var(const double *y, int n)
{
    if (n < 2) return NAN;
    double mu = ts_mean(y, n), s = 0.0;
    for (int i = 0; i < n; i++) { double d = y[i] - mu; s += d * d; }
    return s / (n - 1);
}

/* ---------------- OLS via normal equations ---------------- */
int ts_ols(const double *X, const double *y, int n, int k,
           double *beta_out, double *se_out, double *resid_out,
           double *sigma2_out)
{
    if (!X || !y || !beta_out || n <= k || k < 1) return -1;
    /* Augment XtX with Xt y and identity (for the inverse). */
    int w = 2 * k + 1;
    double *A = calloc((size_t)k * w, sizeof(double));
    if (!A) return -2;
    for (int t = 0; t < n; t++) {
        const double *row = X + (size_t)t * k;
        for (int i = 0; i < k; i++) {
            for (int j = 0; j < k; j++) A[i*w+j] += row[i] * row[j];
            A[i*w+k] += row[i] * y[t];
        }
    }
    for (int i = 0; i < k; i++) A[i*w+k+1+i] = 1.0;

    /* Gauss-Jordan with partial pivoting. */
    for (int col = 0; col < k; col++) {
        int piv = col;
        double best = fabs(A[col*w+col]);
        for (int r2 = col + 1; r2 < k; r2++) {
            double v = fabs(A[r2*w+col]);
            if (v > best) { best = v; piv = r2; }
        }
        if (best < 1e-300) { free(A); return -3; }
        if (piv != col)
            for (int j = 0; j < w; j++) {
                double tmp = A[col*w+j]; A[col*w+j] = A[piv*w+j];
                A[piv*w+j] = tmp;
            }
        double d = A[col*w+col];
        for (int j = 0; j < w; j++) A[col*w+j] /= d;
        for (int r2 = 0; r2 < k; r2++) {
            if (r2 == col) continue;
            double f = A[r2*w+col];
            if (f == 0.0) continue;
            for (int j = 0; j < w; j++) A[r2*w+j] -= f * A[col*w+j];
        }
    }

    for (int i = 0; i < k; i++) beta_out[i] = A[i*w+k];
    double rss = 0.0;
    for (int t = 0; t < n; t++) {
        const double *row = X + (size_t)t * k;
        double fit = 0.0;
        for (int i = 0; i < k; i++) fit += row[i] * beta_out[i];
        double e = y[t] - fit;
        rss += e * e;
        if (resid_out) resid_out[t] = e;
    }
    double s2 = rss / (n - k);
    if (sigma2_out) *sigma2_out = s2;
    if (se_out)
        for (int i = 0; i < k; i++) {
            double v = s2 * A[i*w+k+1+i];
            se_out[i] = v > 0.0 ? sqrt(v) : 0.0;
        }
    free(A);
    return 0;
}

/* ---------------- Nelder-Mead ---------------- */
double ts_nelder_mead(double (*f)(const double *, int, void *),
                      double *x, const double *step, int dim,
                      int max_iter, void *ctx)
{
    int m = dim + 1;
    double *simp = malloc(sizeof(double) * (size_t)m * dim);
    double *fv = malloc(sizeof(double) * (size_t)m);
    double *cen = malloc(sizeof(double) * (size_t)dim);
    double *xr = malloc(sizeof(double) * (size_t)dim);
    double *xe = malloc(sizeof(double) * (size_t)dim);
    double *xc = malloc(sizeof(double) * (size_t)dim);
    if (!simp || !fv || !cen || !xr || !xe || !xc) {
        free(simp); free(fv); free(cen); free(xr); free(xe); free(xc);
        return f(x, dim, ctx);
    }
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < dim; j++)
            simp[i*dim+j] = x[j] + (i == j + 1 ? step[j] : 0.0);
        fv[i] = f(simp + i*dim, dim, ctx);
    }
    const double alpha = 1.0, gamma = 2.0, rho = 0.5, sigma = 0.5;
    for (int iter = 0; iter < max_iter; iter++) {
        /* order vertices: best .. worst */
        for (int i = 0; i < m; i++)
            for (int j = i + 1; j < m; j++)
                if (fv[j] < fv[i]) {
                    double tf = fv[i]; fv[i] = fv[j]; fv[j] = tf;
                    for (int t = 0; t < dim; t++) {
                        double tmp = simp[i*dim+t];
                        simp[i*dim+t] = simp[j*dim+t];
                        simp[j*dim+t] = tmp;
                    }
                }
        /* convergence: simplex small in f and x */
        double fspread = fabs(fv[m-1] - fv[0]);
        double xspread = 0.0;
        for (int i = 1; i < m; i++)
            for (int j = 0; j < dim; j++) {
                double d = fabs(simp[i*dim+j] - simp[j]);
                if (d > xspread) xspread = d;
            }
        if (fspread < 1e-10 * (1.0 + fabs(fv[0])) && xspread < 1e-8) break;

        for (int j = 0; j < dim; j++) {
            double s = 0.0;
            for (int i = 0; i < dim; i++) s += simp[i*dim+j];
            cen[j] = s / dim;
        }
        double *worst = simp + (m-1)*dim;
        for (int j = 0; j < dim; j++)
            xr[j] = cen[j] + alpha * (cen[j] - worst[j]);
        double fr = f(xr, dim, ctx);
        if (fr < fv[0]) {
            for (int j = 0; j < dim; j++)
                xe[j] = cen[j] + gamma * (cen[j] - worst[j]);
            double fe = f(xe, dim, ctx);
            if (fe < fr) { memcpy(worst, xe, sizeof(double)*dim); fv[m-1] = fe; }
            else         { memcpy(worst, xr, sizeof(double)*dim); fv[m-1] = fr; }
        } else if (fr < fv[m-2]) {
            memcpy(worst, xr, sizeof(double)*dim); fv[m-1] = fr;
        } else {
            int outside = fr < fv[m-1];
            for (int j = 0; j < dim; j++)
                xc[j] = cen[j] + rho * ((outside ? xr[j] : worst[j]) - cen[j]);
            double fc = f(xc, dim, ctx);
            if (fc < (outside ? fr : fv[m-1])) {
                memcpy(worst, xc, sizeof(double)*dim); fv[m-1] = fc;
            } else {
                for (int i = 1; i < m; i++) {
                    for (int j = 0; j < dim; j++)
                        simp[i*dim+j] = simp[j] + sigma * (simp[i*dim+j] - simp[j]);
                    fv[i] = f(simp + i*dim, dim, ctx);
                }
            }
        }
    }
    int best = 0;
    for (int i = 1; i < m; i++) if (fv[i] < fv[best]) best = i;
    memcpy(x, simp + best*dim, sizeof(double) * dim);
    double out = fv[best];
    free(simp); free(fv); free(cen); free(xr); free(xe); free(xc);
    return out;
}

/* ---------------- polynomial roots (Durand-Kerner) ---------------- */
double ts_poly_min_root_modulus(const double *c, int d)
{
    if (d <= 0) return 1e30;
    while (d > 0 && fabs(c[d]) < 1e-14) d--;
    if (d <= 0) return 1e30;
    if (d == 1) return fabs(c[0] / c[1]);
    double *re = malloc(sizeof(double) * d);
    double *im = malloc(sizeof(double) * d);
    if (!re || !im) { free(re); free(im); return 0.0; }
    /* initial guesses on a circle, radius from Cauchy bound */
    double bound = 1.0;
    for (int i = 0; i < d; i++) {
        double v = 1.0 + fabs(c[i] / c[d]);
        if (v > bound) bound = v;
    }
    for (int i = 0; i < d; i++) {
        double ang = 2.0 * M_PI * i / d + 0.3;
        re[i] = 0.5 * bound * cos(ang);
        im[i] = 0.5 * bound * sin(ang);
    }
    for (int iter = 0; iter < 500; iter++) {
        double maxstep = 0.0;
        for (int i = 0; i < d; i++) {
            /* P(z_i) */
            double pr = c[d], pi = 0.0;
            for (int k = d - 1; k >= 0; k--) {
                double nr = pr * re[i] - pi * im[i] + c[k];
                double ni = pr * im[i] + pi * re[i];
                pr = nr; pi = ni;
            }
            /* prod_{j != i} (z_i - z_j) */
            double dr = c[d], di = 0.0;
            for (int j = 0; j < d; j++) {
                if (j == i) continue;
                double ar = re[i] - re[j], ai = im[i] - im[j];
                double nr = dr * ar - di * ai;
                double ni = dr * ai + di * ar;
                dr = nr; di = ni;
            }
            double den = dr * dr + di * di;
            if (den < 1e-300) continue;
            double sr = (pr * dr + pi * di) / den;
            double si = (pi * dr - pr * di) / den;
            re[i] -= sr; im[i] -= si;
            double st = sqrt(sr*sr + si*si);
            if (st > maxstep) maxstep = st;
        }
        if (maxstep < 1e-12) break;
    }
    double mn = 1e30;
    for (int i = 0; i < d; i++) {
        double mod = sqrt(re[i]*re[i] + im[i]*im[i]);
        if (mod < mn) mn = mod;
    }
    free(re); free(im);
    return mn;
}

/* ---------------- forecast intervals ---------------- */
int ts_forecast_interval(const double *mean, const double *var, int h,
                         double level, double *lo_out, double *hi_out)
{
    if (!mean || !var || !lo_out || !hi_out || h < 1) return -1;
    if (level <= 0.0 || level >= 1.0) return -1;
    double z = ts_norm_quantile(0.5 + 0.5 * level);
    for (int i = 0; i < h; i++) {
        double sd = var[i] > 0.0 ? sqrt(var[i]) : 0.0;
        lo_out[i] = mean[i] - z * sd;
        hi_out[i] = mean[i] + z * sd;
    }
    return 0;
}
