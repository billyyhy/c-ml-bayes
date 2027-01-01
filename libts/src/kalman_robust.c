#include "ts.h"
#include "internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Robust Kalman: local level / local linear trend, Gaussian state
 * disturbances, Student-t observation error via scale mixture
 *   eps_t | w_t ~ N(0, sigma_eps2 / w_t),  w_t ~ Gamma(nu/2, nu/2).
 * Variational/ECM approximation: alternate a Gaussian Kalman
 * filter/smoother with observation variances H_t = sigma_eps2/w_t
 * and w_t = (nu+1)/(nu + E[(y_t-mu_t)^2]/sigma_eps2).
 * Not the exact posterior (no closed form exists); see ts.h. */
#define KAPPA 1e7

typedef struct {
    int m;                       /* state dim 1 or 2 */
    double T[2][2];
    double Q[2][2];
    double se2;                  /* sigma_eps2 (t scale^2) */
    double nu;
} rss;

static int valid_rmodel(const ts_kalman_robust_model *m)
{
    return m && m->sigma_eps2 > 0.0 && m->sigma_eta2 >= 0.0 &&
           m->sigma_zeta2 >= 0.0 && m->nu > 0.0 &&
           isfinite(m->sigma_eps2) && isfinite(m->nu);
}

static void build_rss(const ts_kalman_robust_model *mdl, rss *s)
{
    s->m = mdl->trend ? 2 : 1;
    s->T[0][0] = 1.0; s->T[0][1] = mdl->trend ? 1.0 : 0.0;
    s->T[1][0] = 0.0; s->T[1][1] = 1.0;
    s->Q[0][0] = mdl->sigma_eta2; s->Q[0][1] = 0.0;
    s->Q[1][0] = 0.0;             s->Q[1][1] = mdl->sigma_zeta2;
    s->se2 = mdl->sigma_eps2;
    s->nu = mdl->nu;
}

/* predict step: a,P (filtered at t) -> a,P (predicted for t+1) */
static void predict(const rss *s, double a[2], double P[2][2])
{
    int m = s->m;
    double an[2] = {0.0, 0.0}, tmp[2][2] = {{0,0},{0,0}}, Pn[2][2];
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++) an[i] += s->T[i][j] * a[j];
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++)
            for (int k = 0; k < m; k++)
                tmp[i][j] += s->T[i][k] * P[k][j];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            double sum = 0.0;
            for (int k = 0; k < m; k++) sum += tmp[i][k] * s->T[j][k];
            Pn[i][j] = sum + s->Q[i][j];
        }
    a[0] = an[0]; a[1] = an[1];
    memcpy(P, Pn, sizeof(Pn));
}

/* one Gaussian update with observation variance H.
 * a,P are predicted moments in, filtered moments out (separate
 * buffers af,Pf). Returns innovation v; *F_out gets F = P00+H. */
static double update(const rss *s, double yt, double H,
                     const double a[2], const double P[2][2],
                     double af[2], double Pf[2][2], double *F_out)
{
    int m = s->m;
    double F = P[0][0] + H;
    double v = yt - a[0];
    double K[2] = {P[0][0] / F, (m == 2) ? P[1][0] / F : 0.0};
    for (int i = 0; i < m; i++) af[i] = a[i] + K[i] * v;
    if (m == 1) af[1] = 0.0;
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            Pf[i][j] = P[i][j] - K[i] * P[0][j];
    if (F_out) *F_out = F;
    return v;
}

/* ---------------- causal robust filter ---------------- */
int ts_kalman_robust_filter(const double *y, int n,
                            const ts_kalman_robust_model *mdl,
                            double *a_filt, double *p_filt,
                            double *weights, double *innov)
{
    if (!y || n < 1 || !valid_rmodel(mdl)) return -1;
    for (int t = 0; t < n; t++) if (!isfinite(y[t])) return -1;
    rss s; build_rss(mdl, &s);
    int m = s.m;
    double a[2] = {y[0], 0.0};
    double P[2][2] = {{KAPPA, 0.0}, {0.0, KAPPA}};
    for (int t = 0; t < n; t++) {
        /* fixed-point weight iteration at this t only (causal).
         * t=0 is the diffuse start: level := y_0, weight 1. */
        double w = 1.0, af[2] = {a[0], a[1]}, Pf[2][2];
        memcpy(Pf, P, sizeof(P));
        double v = y[t] - a[0];
        if (t == 0) {
            v = update(&s, y[t], s.se2, a, P, af, Pf, NULL);
        } else {
            for (int it = 0; it < 100; it++) {
                v = update(&s, y[t], s.se2 / w, a, P, af, Pf, NULL);
                double d = ((y[t] - af[0]) * (y[t] - af[0]) + Pf[0][0])
                           / s.se2;
                double w_new = (s.nu + 1.0) / (s.nu + d);
                if (fabs(w_new - w) < 1e-12) { w = w_new; break; }
                w = w_new;
            }
            /* final update at converged weight */
            v = update(&s, y[t], s.se2 / w, a, P, af, Pf, NULL);
        }
        if (a_filt) memcpy(a_filt + (size_t)t*m, af, sizeof(double)*m);
        if (p_filt)
            for (int i = 0; i < m; i++) p_filt[(size_t)t*m+i] = Pf[i][i];
        if (weights) weights[t] = w;
        if (innov) innov[t] = v;
        a[0] = af[0]; a[1] = af[1];
        memcpy(P, Pf, sizeof(P));
        predict(&s, a, P);
    }
    return 0;
}

/* ---------------- batch VB smoother ---------------- */
/* Gaussian filter+smoother with H_t = se2/w_t. Stores smoothed
 * means/covs and (optionally) cross-covs V_t = Cov(alpha_t,
 * alpha_{t-1} | y) for t>=1 (V[0] unused). All buffers caller-owned:
 * a_s n x m, P_s n x 4, V n x 4 (may be NULL). */
static int gauss_smooth_w(const double *y, int n, const rss *s,
                          const double *w,
                          double *a_s, double *P_s, double *V)
{
    int m = s->m;
    double *a_pred = malloc(sizeof(double) * (size_t)n * m);
    double *P_pred = malloc(sizeof(double) * (size_t)n * 4);
    double *a_filt = malloc(sizeof(double) * (size_t)n * m);
    double *P_filt = malloc(sizeof(double) * (size_t)n * 4);
    double *Kgain  = malloc(sizeof(double) * (size_t)n * 2);
    if (!a_pred || !P_pred || !a_filt || !P_filt || !Kgain) {
        free(a_pred); free(P_pred); free(a_filt); free(P_filt);
        free(Kgain);
        return -2;
    }
    double a[2] = {y[0], 0.0};
    double P[2][2] = {{KAPPA, 0.0}, {0.0, KAPPA}};
    for (int t = 0; t < n; t++) {
        memcpy(a_pred + (size_t)t*m, a, sizeof(double)*m);
        memcpy(P_pred + (size_t)t*4, P, sizeof(P));
        double H = s->se2 / w[t];
        double F = P[0][0] + H;
        if (!(F > 0.0) || !isfinite(F)) {
            free(a_pred); free(P_pred); free(a_filt); free(P_filt);
            free(Kgain);
            return -3;
        }
        Kgain[(size_t)t*2+0] = P[0][0] / F;
        Kgain[(size_t)t*2+1] = (m == 2) ? P[1][0] / F : 0.0;
        double af[2], Pf[2][2];
        update(s, y[t], H, a, P, af, Pf, NULL);
        memcpy(a_filt + (size_t)t*m, af, sizeof(double)*m);
        memcpy(P_filt + (size_t)t*4, Pf, sizeof(Pf));
        a[0] = af[0]; a[1] = af[1];
        memcpy(P, Pf, sizeof(P));
        predict(s, a, P);
    }
    /* RTS backward; keep J_t for the cross-covariance recursion */
    double *J = malloc(sizeof(double) * (size_t)(n > 1 ? n-1 : 1) * 4);
    if (!J) {
        free(a_pred); free(P_pred); free(a_filt); free(P_filt);
        free(Kgain);
        return -2;
    }
    double as[2], Ps[2][2];
    memcpy(as, a_filt + (size_t)(n-1)*m, sizeof(double)*m);
    if (m == 1) as[1] = 0.0;
    memcpy(Ps, P_filt + (size_t)(n-1)*4, sizeof(Ps));
    for (int t = n - 1; t >= 0; t--) {
        memcpy(a_s + (size_t)t*m, as, sizeof(double)*m);
        memcpy(P_s + (size_t)t*4, Ps, sizeof(Ps));
        if (t == 0) break;
        double *Pf = P_filt + (size_t)(t-1)*4;
        double *Pp = P_pred + (size_t)t*4;
        double Jt[2][2] = {{0,0},{0,0}};
        if (m == 1) {
            Jt[0][0] = Pf[0] / Pp[0];
        } else {
            double det = Pp[0]*Pp[3] - Pp[1]*Pp[2];
            if (fabs(det) < 1e-300) {
                free(a_pred); free(P_pred); free(a_filt); free(P_filt);
                free(Kgain); free(J);
                return -3;
            }
            double inv[2][2] = {{ Pp[3]/det, -Pp[1]/det},
                                {-Pp[2]/det,  Pp[0]/det}};
            double A[2][2] = {{Pf[0]+Pf[1], Pf[1]},
                              {Pf[2]+Pf[3], Pf[3]}};   /* Pf T' */
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    Jt[i][j] = A[i][0]*inv[0][j] + A[i][1]*inv[1][j];
        }
        memcpy(J + (size_t)(t-1)*4, Jt, sizeof(Jt));
        double af_prev[2] = {a_filt[(size_t)(t-1)*m],
                             (m == 2) ? a_filt[(size_t)(t-1)*m+1] : 0.0};
        double diff_a[2], new_as[2] = {0.0, 0.0};
        for (int i = 0; i < m; i++) diff_a[i] = as[i] - a_pred[(size_t)t*m+i];
        for (int i = 0; i < m; i++) {
            double sum = af_prev[i];
            for (int j = 0; j < m; j++) sum += Jt[i][j] * diff_a[j];
            new_as[i] = sum;
        }
        double D[2][2], JD[2][2] = {{0,0},{0,0}}, new_Ps[2][2];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                D[i][j] = Ps[i][j] - Pp[i*2+j];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++)
                for (int k = 0; k < m; k++)
                    JD[i][j] += Jt[i][k] * D[k][j];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
                double sum = Pf[i*2+j];
                for (int k = 0; k < m; k++) sum += JD[i][k] * Jt[j][k];
                new_Ps[i][j] = sum;
            }
        memcpy(as, new_as, sizeof(as));
        memcpy(Ps, new_Ps, sizeof(Ps));
    }
    if (V && n > 1) {
        /* V_{n-1} = (I - K Z) T P_{n-2|n-2};
         * V_t = P_{t|t} J_{t-1}' + J_t (V_{t+1} - T P_{t|t}) J_{t-1}'
         * (verified against brute-force Gaussian conditioning). */
        memset(V, 0, sizeof(double) * (size_t)n * 4);
        double *Pf = P_filt + (size_t)(n-2)*4;
        double K[2] = {Kgain[(size_t)(n-1)*2], Kgain[(size_t)(n-1)*2+1]};
        /* TP = T Pf ; (I-KZ) TP : row i -= K_i * row 0 of TP */
        double TP[2][2];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
                double sum = 0.0;
                for (int k = 0; k < m; k++) sum += s->T[i][k] * Pf[k*2+j];
                TP[i][j] = sum;
            }
        double Vn[2][2];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                Vn[i][j] = TP[i][j] - K[i] * TP[0][j];
        memcpy(V + (size_t)(n-1)*4, Vn, sizeof(Vn));
        for (int t = n - 2; t >= 1; t--) {
            double *Pft = P_filt + (size_t)t*4;
            double Jt[2][2], Jm[2][2], Vt1[2][2];
            memcpy(Jt, J + (size_t)t*4, sizeof(Jt));
            memcpy(Jm, J + (size_t)(t-1)*4, sizeof(Jm));
            memcpy(Vt1, V + (size_t)(t+1)*4, sizeof(Vt1));
            /* A = V_{t+1} - T P_{t|t} */
            double A[2][2];
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++) {
                    double tp = 0.0;
                    for (int k = 0; k < m; k++)
                        tp += s->T[i][k] * Pft[k*2+j];
                    A[i][j] = Vt1[i][j] - tp;
                }
            /* Vt = Pft Jm' + Jt A Jm' */
            double JA[2][2] = {{0,0},{0,0}}, Vt[2][2];
            for (int i = 0; i < m; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < m; k++)
                        JA[i][j] += Jt[i][k] * A[k][j];
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++) {
                    double sum = 0.0;
                    for (int k = 0; k < m; k++)
                        sum += Pft[i*2+k] * Jm[j][k] + JA[i][k] * Jm[j][k];
                    Vt[i][j] = sum;
                }
            memcpy(V + (size_t)t*4, Vt, sizeof(Vt));
        }
    }
    free(a_pred); free(P_pred); free(a_filt); free(P_filt);
    free(Kgain); free(J);
    return 0;
}

/* VB weight iteration. w in/out (initialised by caller).
 * On success a_s/P_s/V hold smoothed moments at final weights. */
static int vb_smooth(const double *y, int n, const rss *s,
                     int max_iter, double tol, double *w,
                     double *a_s, double *P_s, double *V,
                     int *iters_out, int *converged_out)
{
    int m = s->m, converged = 0, it = 0;
    for (it = 1; it <= max_iter; it++) {
        int rc = gauss_smooth_w(y, n, s, w, a_s, P_s, V);
        if (rc != 0) return rc;
        double maxchg = 0.0;
        for (int t = 0; t < n; t++) {
            double resid = y[t] - a_s[(size_t)t*m];
            double d = (resid * resid + P_s[(size_t)t*4]) / s->se2;
            double w_new = (s->nu + 1.0) / (s->nu + d);
            if (fabs(w_new - w[t]) > maxchg) maxchg = fabs(w_new - w[t]);
            w[t] = w_new;
        }
        if (maxchg < tol) { converged = 1; break; }
    }
    if (it > max_iter) it = max_iter;
    /* final moments at final weights */
    int rc = gauss_smooth_w(y, n, s, w, a_s, P_s, V);
    if (rc != 0) return rc;
    if (iters_out) *iters_out = it;
    if (converged_out) *converged_out = converged;
    return 0;
}

int ts_kalman_robust_smooth(const double *y, int n,
                            const ts_kalman_robust_model *mdl,
                            int max_iter, double tol,
                            double *a_smooth, double *p_smooth,
                            double *weights,
                            int *iters_out, int *converged_out)
{
    if (!y || n < 1 || !valid_rmodel(mdl)) return -1;
    for (int t = 0; t < n; t++) if (!isfinite(y[t])) return -1;
    if (max_iter <= 0) max_iter = 100;
    if (tol <= 0.0) tol = 1e-10;
    rss s; build_rss(mdl, &s);
    int m = s.m;
    double *w = malloc(sizeof(double) * (size_t)n);
    double *a_s = malloc(sizeof(double) * (size_t)n * m);
    double *P_s = malloc(sizeof(double) * (size_t)n * 4);
    if (!w || !a_s || !P_s) { free(w); free(a_s); free(P_s); return -2; }
    for (int t = 0; t < n; t++) w[t] = 1.0;
    int rc = vb_smooth(y, n, &s, max_iter, tol, w, a_s, P_s, NULL,
                       iters_out, converged_out);
    if (rc == 0) {
        if (a_smooth) memcpy(a_smooth, a_s, sizeof(double)*(size_t)n*m);
        if (p_smooth)
            for (int t = 0; t < n; t++)
                for (int i = 0; i < m; i++)
                    p_smooth[(size_t)t*m+i] = P_s[(size_t)t*4 + i*2+i];
        if (weights) memcpy(weights, w, sizeof(double)*(size_t)n);
    }
    free(w); free(a_s); free(P_s);
    return rc;
}

/* ---------------- ECM parameter estimation ---------------- */
static double digamma(double x)
{
    /* recurrence + asymptotic expansion */
    double r = 0.0;
    while (x < 8.0) { r -= 1.0 / x; x += 1.0; }
    double inv = 1.0 / x, inv2 = inv * inv;
    r += log(x) - 0.5 * inv
         - inv2 * (1.0/12.0 - inv2 * (1.0/120.0 - inv2 / 252.0));
    return r;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, yv = *(const double *)b;
    return (x > yv) - (x < yv);
}

static double median_of(double *v, int n)
{
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    return (n % 2) ? v[n/2] : 0.5 * (v[n/2-1] + v[n/2]);
}

/* approx innovation t loglik score at final weights (comparison
 * only; see ts.h) */
static double approx_loglik(const double *y, int n, const rss *s,
                            const double *w)
{
    double a[2] = {y[0], 0.0};
    double P[2][2] = {{KAPPA, 0.0}, {0.0, KAPPA}};
    double ll = 0.0;
    double c = lgamma(0.5*(s->nu+1.0)) - lgamma(0.5*s->nu)
               - 0.5*log(s->nu * M_PI);
    for (int t = 0; t < n; t++) {
        double af[2], Pf[2][2], F;
        double v = update(s, y[t], s->se2 / w[t], a, P, af, Pf, &F);
        if (t > 0)   /* t=0 diffuse: skip, as in Gaussian filter ll
                        it is ~parameter-free */
            ll += c - 0.5*log(F)
                  - 0.5*(s->nu+1.0)*log1p(v*v/(s->nu*F));
        a[0] = af[0]; a[1] = af[1];
        memcpy(P, Pf, sizeof(P));
        predict(s, a, P);
    }
    return ll;
}

int ts_kalman_robust_fit(const double *y, int n, int trend, double nu,
                         int estimate_nu, int max_iter, double tol,
                         ts_kalman_robust_model *out,
                         double *weights_out)
{
    if (!y || !out || n < 20 || !(nu > 0.0) || !isfinite(nu))
        return -1;
    for (int t = 0; t < n; t++) if (!isfinite(y[t])) return -1;
    if (max_iter <= 0) max_iter = 500;
    if (tol <= 0.0) tol = 1e-7;
    int m = trend ? 2 : 1;

    /* robust start from MAD of first differences:
     * Var(dy) ~ 2 sigma_eps2 * nu/(nu-2) + sigma_eta2 (level model);
     * split with q0 = sigma_eta2/sigma_eps2 = 0.1. */
    double *diffs = malloc(sizeof(double) * (size_t)(n-1));
    double *w = malloc(sizeof(double) * (size_t)n);
    double *a_s = malloc(sizeof(double) * (size_t)n * m);
    double *P_s = malloc(sizeof(double) * (size_t)n * 4);
    double *V = malloc(sizeof(double) * (size_t)n * 4);
    if (!diffs || !w || !a_s || !P_s || !V) {
        free(diffs); free(w); free(a_s); free(P_s); free(V);
        return -2;
    }
    for (int t = 1; t < n; t++) diffs[t-1] = y[t] - y[t-1];
    double med = median_of(diffs, n-1);
    for (int t = 0; t < n-1; t++) diffs[t] = fabs(diffs[t] - med);
    double mad = median_of(diffs, n-1);
    free(diffs);
    double sd_dy = mad / 0.6744897501960817;
    double var_dy = sd_dy * sd_dy;
    if (!(var_dy > 0.0)) var_dy = ts_var(y, n);
    if (!(var_dy > 0.0)) { free(w); free(a_s); free(P_s); free(V);
                           return -2; }
    double tfac = (nu > 2.0) ? nu / (nu - 2.0) : 2.0;
    double se2 = var_dy / (2.0 * tfac + 0.1);
    double eta2 = 0.1 * se2;
    double zeta2 = trend ? 0.001 * se2 : 0.0;
    double floor_var = 1e-12 * var_dy;
    for (int t = 0; t < n; t++) w[t] = 1.0;

    int converged = 0, it = 0;
    for (it = 1; it <= max_iter; it++) {
        ts_kalman_robust_model mdl;
        memset(&mdl, 0, sizeof(mdl));
        mdl.trend = trend;
        mdl.sigma_eps2 = se2;
        mdl.sigma_eta2 = eta2;
        mdl.sigma_zeta2 = zeta2;
        mdl.nu = nu;
        rss s; build_rss(&mdl, &s);
        int rc = vb_smooth(y, n, &s, 100, 1e-10, w, a_s, P_s, V,
                           NULL, NULL);
        if (rc != 0) { free(w); free(a_s); free(P_s); free(V);
                       return rc; }
        /* M-step: observation scale */
        double sum_eps = 0.0;
        for (int t = 0; t < n; t++) {
            double resid = y[t] - a_s[(size_t)t*m];
            sum_eps += w[t] * (resid*resid + P_s[(size_t)t*4]);
        }
        double se2_new = sum_eps / n;
        /* M-step: state disturbances from smoothed cross-moments.
         * eta_t = mu_t - mu_{t-1} - slope_{t-1} (slope term trend
         * only); zeta_t = slope_t - slope_{t-1}. */
        double sum_eta = 0.0, sum_zeta = 0.0;
        for (int t = 1; t < n; t++) {
            double mu_t = a_s[(size_t)t*m];
            double mu_p = a_s[(size_t)(t-1)*m];
            double sl_p = trend ? a_s[(size_t)(t-1)*m+1] : 0.0;
            double dmean = mu_t - mu_p - sl_p;
            /* Var(mu_t - mu_{t-1} - slope_{t-1}) */
            double var_d = P_s[(size_t)t*4] + P_s[(size_t)(t-1)*4]
                           - 2.0 * V[(size_t)t*4];
            if (trend) {
                var_d += P_s[(size_t)(t-1)*4+3]
                         + 2.0 * P_s[(size_t)(t-1)*4+1]
                         - 2.0 * V[(size_t)t*4+1];
                double sl_t = a_s[(size_t)t*m+1];
                double dz = sl_t - sl_p;
                double var_z = P_s[(size_t)t*4+3]
                               + P_s[(size_t)(t-1)*4+3]
                               - 2.0 * V[(size_t)t*4+3];
                sum_zeta += dz*dz + var_z;
            }
            sum_eta += dmean*dmean + var_d;
        }
        double eta2_new = sum_eta / (n - 1);
        double zeta2_new = trend ? sum_zeta / (n - 1) : 0.0;
        if (se2_new < floor_var) se2_new = floor_var;
        if (eta2_new < floor_var) eta2_new = floor_var;
        if (trend && zeta2_new < floor_var) zeta2_new = floor_var;

        /* optional nu ECM step:
         * log(nu/2) - digamma(nu/2) + 1 + mean(Elogw - Ew) = 0,
         * q(w_t) = Gamma((nu+1)/2, (nu+d_t)/2) at current nu. */
        double nu_new = nu;
        if (estimate_nu) {
            double mean_term = 0.0;
            for (int t = 0; t < n; t++) {
                double resid = y[t] - a_s[(size_t)t*m];
                double d = (resid*resid + P_s[(size_t)t*4]) / se2;
                double shape = 0.5 * (nu + 1.0);
                double rate = 0.5 * (nu + d);
                double elogw = digamma(shape) - log(rate);
                double ew = shape / rate;   /* = w[t] at VB optimum */
                mean_term += elogw - ew;
            }
            mean_term /= n;
            /* g(nu) decreasing in nu; bisect on [2.1, 200] */
            double lo = 2.1, hi = 200.0;
            double glo = log(0.5*lo) - digamma(0.5*lo) + 1.0 + mean_term;
            double ghi = log(0.5*hi) - digamma(0.5*hi) + 1.0 + mean_term;
            if (glo <= 0.0) nu_new = lo;
            else if (ghi >= 0.0) nu_new = hi;
            else {
                for (int b = 0; b < 80; b++) {
                    double mid = 0.5 * (lo + hi);
                    double g = log(0.5*mid) - digamma(0.5*mid) + 1.0
                               + mean_term;
                    if (g > 0.0) lo = mid; else hi = mid;
                }
                nu_new = 0.5 * (lo + hi);
            }
        }

        double rel = fabs(log(se2_new/se2)) + fabs(log(eta2_new/eta2))
                     + (trend ? fabs(log(zeta2_new/zeta2)) : 0.0)
                     + fabs(log(nu_new/nu));
        se2 = se2_new; eta2 = eta2_new; zeta2 = zeta2_new; nu = nu_new;
        if (rel < tol) { converged = 1; break; }
    }
    if (it > max_iter) it = max_iter;

    memset(out, 0, sizeof(*out));
    out->trend = trend;
    out->sigma_eps2 = se2;
    out->sigma_eta2 = eta2;
    out->sigma_zeta2 = zeta2;
    out->nu = nu;
    out->iterations = it;
    out->converged = converged;
    /* final weights/moments at final parameters */
    {
        rss s; build_rss(out, &s);
        int rc = vb_smooth(y, n, &s, 100, 1e-10, w, a_s, P_s, V,
                           NULL, NULL);
        if (rc != 0) { free(w); free(a_s); free(P_s); free(V);
                       return rc; }
        out->loglik = approx_loglik(y, n, &s, w);
    }
    if (weights_out) memcpy(weights_out, w, sizeof(double)*(size_t)n);
    free(w); free(a_s); free(P_s); free(V);
    return 0;
}
