#include "ts.h"
#include "internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Differentiable Kalman filter + Adam.
 *
 * Forward-mode dual numbers: every scalar in the recursion carries
 * (value, d/dtheta[0..p-1]). p <= 5 hyperparameters, so forward
 * mode's O(p) per-op cost is trivial and we avoid linking any
 * autodiff library (libts stays libm-only / standalone). Gradient
 * is exact for the objective as defined in ts.h, including through
 * the robust Student-t weight fixed-point, which is unrolled for
 * a fixed TS_KALMAN_DIFF_WEIGHT_ITERS iterations.
 *
 * State: [level, slope?, gamma_t, gamma_{t-1}, ..., gamma_{t-s+2}]
 * (dummy seasonal, period s). Transition is applied structurally
 * (sparse T), so prediction is O(m^2), not O(m^3). */
#define KAPPA 1e7
#define MAXP 5   /* max theta dim: eps,eta,zeta,omega,nu */
#define MAXM (2 + TS_KALMAN_MAX_PERIOD - 1)

typedef struct { double v; double d[MAXP]; } dual;
static int P_;                   /* active theta dimension */

static dual dconst(double v) { dual r; r.v = v; memset(r.d, 0, sizeof(r.d)); return r; }
static dual dvar(double v, int i) { dual r = dconst(v); r.d[i] = 1.0; return r; }
static dual dadd(dual a, dual b) { dual r = dconst(0.0); r.v = a.v + b.v; for (int i = 0; i < P_; i++) r.d[i] = a.d[i] + b.d[i]; return r; }
static dual dsub(dual a, dual b) { dual r = dconst(0.0); r.v = a.v - b.v; for (int i = 0; i < P_; i++) r.d[i] = a.d[i] - b.d[i]; return r; }
static dual dmul(dual a, dual b) { dual r = dconst(0.0); r.v = a.v * b.v; for (int i = 0; i < P_; i++) r.d[i] = a.d[i] * b.v + b.d[i] * a.v; return r; }
static dual ddiv(dual a, dual b) { dual r = dconst(0.0); r.v = a.v / b.v; for (int i = 0; i < P_; i++) r.d[i] = (a.d[i] - r.v * b.d[i]) / b.v; return r; }
static dual dscale(dual a, double c) { dual r = dconst(0.0); r.v = a.v * c; for (int i = 0; i < P_; i++) r.d[i] = a.d[i] * c; return r; }
static dual dlog(dual a) { dual r = dconst(0.0); r.v = log(a.v); for (int i = 0; i < P_; i++) r.d[i] = a.d[i] / a.v; return r; }
static dual dexp(dual a) { dual r = dconst(0.0); r.v = exp(a.v); for (int i = 0; i < P_; i++) r.d[i] = a.d[i] * r.v; return r; }
static dual dlog1p(dual a) { dual r = dconst(0.0); r.v = log1p(a.v); for (int i = 0; i < P_; i++) r.d[i] = a.d[i] / (1.0 + a.v); return r; }

static double digamma(double x)
{
    double r = 0.0;
    while (x < 8.0) { r -= 1.0 / x; x += 1.0; }
    double inv = 1.0 / x, inv2 = inv * inv;
    r += log(x) - 0.5 * inv
         - inv2 * (1.0/12.0 - inv2 * (1.0/120.0 - inv2 / 252.0));
    return r;
}
static dual dlgamma(dual a)
{
    dual r = dconst(0.0); r.v = lgamma(a.v);
    double psi = digamma(a.v);
    for (int i = 0; i < P_; i++) r.d[i] = a.d[i] * psi;
    return r;
}

typedef struct {
    int trend, period, estimate_nu, robust;
    int m;                       /* state dim */
    int sidx;                    /* seasonal state index, -1 if none */
    int dim;                     /* theta dim */
} spec;

static int build_spec(int trend, int period, double nu,
                      int estimate_nu, spec *sp)
{
    if (period < 0 || period > TS_KALMAN_MAX_PERIOD) return -1;
    if (estimate_nu && !(nu > 0.0)) return -1;
    sp->trend = trend ? 1 : 0;
    sp->period = (period >= 2) ? period : 0;
    sp->estimate_nu = estimate_nu ? 1 : 0;
    sp->robust = (nu > 0.0);
    sp->m = 1 + sp->trend + (sp->period ? sp->period - 1 : 0);
    sp->sidx = sp->period ? 1 + sp->trend : -1;
    sp->dim = 2 + sp->trend + (sp->period ? 1 : 0) + sp->estimate_nu;
    return 0;
}

int ts_kalman_diff_theta_dim(int trend, int period, int estimate_nu)
{
    spec sp;
    /* nu placeholder: estimate_nu only valid robust; report dim
     * as if robust when estimate_nu is set */
    if (build_spec(trend, period, estimate_nu ? 5.0 : 0.0,
                   estimate_nu, &sp) != 0)
        return -1;
    return sp.dim;
}

/* One update step with observation variance H (dual).
 * a,P predicted in; af,Pf filtered out; returns innovation v,
 * *F_out = innovation variance, *mu_f_out = filtered Z a_f. */
static dual update_step(const spec *sp, double yt, dual H,
                        const dual *a, const dual *P,
                        dual *af, dual *Pf, dual *F_out, dual *resid_f,
                        dual *Pzz_out)
{
    int m = sp->m, si = sp->sidx;
    dual mu = a[0];
    dual Pzz = P[0];
    if (si >= 0) {
        mu = dadd(mu, a[si]);
        Pzz = dadd(Pzz, dadd(dscale(P[si], 2.0), P[si * m + si]));
    }
    dual F = dadd(Pzz, H);
    dual v = dsub(dconst(yt), mu);
    dual K[MAXM];
    for (int i = 0; i < m; i++) {
        dual pz = P[i * m + 0];
        if (si >= 0) pz = dadd(pz, P[i * m + si]);
        K[i] = ddiv(pz, F);
    }
    for (int i = 0; i < m; i++) af[i] = dadd(a[i], dmul(K[i], v));
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++) {
            dual zp = P[j];
            if (si >= 0) zp = dadd(zp, P[si * m + j]);
            Pf[i * m + j] = dsub(P[i * m + j], dmul(K[i], zp));
        }
    /* symmetrise (formula is symmetric in exact arithmetic) */
    for (int i = 0; i < m; i++)
        for (int j = i + 1; j < m; j++) {
            dual avg = dscale(dadd(Pf[i * m + j], Pf[j * m + i]), 0.5);
            Pf[i * m + j] = avg; Pf[j * m + i] = avg;
        }
    if (F_out) *F_out = F;
    if (Pzz_out) *Pzz_out = Pzz;
    if (resid_f) {
        dual muf = af[0];
        if (si >= 0) muf = dadd(muf, af[si]);
        *resid_f = dsub(dconst(yt), muf);
    }
    return v;
}

/* predict: a,P filtered -> predicted next, structural T, Q diag dual */
static void predict_step(const spec *sp, const dual *af, const dual *Pf,
                         const dual *qdiag, dual *a, dual *P)
{
    int m = sp->m, si = sp->sidx;
    for (int i = 0; i < m; i++) a[i] = af[i];
    if (sp->trend) a[0] = dadd(af[0], af[1]);
    if (si >= 0) {
        dual sum = dconst(0.0);
        for (int i = si; i < m; i++) sum = dadd(sum, af[i]);
        a[si] = dscale(sum, -1.0);
        for (int i = si + 1; i < m; i++) a[i] = af[i - 1];
    }
    /* TP = T Pf (rows), then P = TP T' (columns), structurally */
    dual TP[MAXM * MAXM];
    for (int j = 0; j < m; j++) {
        TP[j] = Pf[j];
        if (sp->trend) TP[j] = dadd(TP[j], Pf[m + j]);
        if (sp->trend) TP[m + j] = Pf[m + j];
        if (si >= 0) {
            dual sum = dconst(0.0);
            for (int i = si; i < m; i++) sum = dadd(sum, Pf[i * m + j]);
            TP[si * m + j] = dscale(sum, -1.0);
            for (int i = si + 1; i < m; i++) TP[i * m + j] = Pf[(i - 1) * m + j];
        }
    }
    for (int i = 0; i < m; i++) {
        P[i * m + 0] = TP[i * m + 0];
        if (sp->trend) P[i * m + 0] = dadd(P[i * m + 0], TP[i * m + 1]);
        if (sp->trend) P[i * m + 1] = TP[i * m + 1];
        if (si >= 0) {
            dual sum = dconst(0.0);
            for (int k = si; k < m; k++) sum = dadd(sum, TP[i * m + k]);
            P[i * m + si] = dscale(sum, -1.0);
            for (int j = si + 1; j < m; j++) P[i * m + j] = TP[i * m + (j - 1)];
        }
    }
    for (int i = 0; i < m; i++) P[i * m + i] = dadd(P[i * m + i], qdiag[i]);
}

/* objective evaluation; weights_out (values only) may be NULL */
static dual eval_obj(const double *y, int n, const spec *sp, double nu0,
                     const double *theta, double *weights_out)
{
    P_ = sp->dim;
    int idx = 0;
    dual eps2 = dexp(dvar(theta[idx], idx)); idx++;
    dual eta2 = dexp(dvar(theta[idx], idx)); idx++;
    dual zeta2 = dconst(0.0), omega2 = dconst(0.0);
    if (sp->trend) { zeta2 = dexp(dvar(theta[idx], idx)); idx++; }
    if (sp->period) { omega2 = dexp(dvar(theta[idx], idx)); idx++; }
    dual nu = dconst(nu0);
    if (sp->estimate_nu) { nu = dexp(dvar(theta[idx], idx)); idx++; }

    int m = sp->m, si = sp->sidx;
    dual qdiag[MAXM];
    for (int i = 0; i < m; i++) qdiag[i] = dconst(0.0);
    qdiag[0] = eta2;
    if (sp->trend) qdiag[1] = zeta2;
    if (si >= 0) qdiag[si] = omega2;

    dual a[MAXM], P[MAXM * MAXM];
    for (int i = 0; i < m; i++) {
        a[i] = dconst(i == 0 ? y[0] : 0.0);
        for (int j = 0; j < m; j++)
            P[i * m + j] = dconst(i == j ? KAPPA : 0.0);
    }
    dual ll = dconst(0.0);
    dual tconst = dconst(0.0);
    if (sp->robust) {
        dual half_nu1 = dscale(dadd(nu, dconst(1.0)), 0.5);
        dual half_nu = dscale(nu, 0.5);
        tconst = dsub(dsub(dlgamma(half_nu1), dlgamma(half_nu)),
                      dscale(dlog(dmul(nu, dconst(M_PI))), 0.5));
    }
    for (int t = 0; t < n; t++) {
        dual af[MAXM], Pf[MAXM * MAXM], F, v;
        if (!sp->robust) {
            v = update_step(sp, y[t], eps2, a, P, af, Pf, &F, NULL, NULL);
            if (weights_out) weights_out[t] = 1.0;
            dual term = dadd(dadd(dconst(log(2.0 * M_PI)), dlog(F)),
                             ddiv(dmul(v, v), F));
            ll = dsub(ll, dscale(term, 0.5));
        } else if (t == 0) {
            v = update_step(sp, y[t], eps2, a, P, af, Pf, &F, NULL, NULL);
            if (weights_out) weights_out[t] = 1.0;
            /* diffuse start: skipped in score, as in robust fit */
        } else {
            dual w = dconst(1.0);
            for (int it = 0; it < TS_KALMAN_DIFF_WEIGHT_ITERS; it++) {
                dual resid_f;
                update_step(sp, y[t], ddiv(eps2, w), a, P, af, Pf,
                            NULL, &resid_f, NULL);
                dual pfzz = Pf[0];
                if (si >= 0)
                    pfzz = dadd(pfzz, dadd(dscale(Pf[si], 2.0),
                                           Pf[si * m + si]));
                dual d = ddiv(dadd(dmul(resid_f, resid_f), pfzz), eps2);
                w = ddiv(dadd(nu, dconst(1.0)), dadd(nu, d));
            }
            dual Pzz;
            v = update_step(sp, y[t], ddiv(eps2, w), a, P, af, Pf,
                            &F, NULL, &Pzz);
            /* Predictive t-score at UNWEIGHTED scale sqrt(Pzz+eps2):
             * the weighted-F score reported by the ECM fit is
             * degenerate under direct maximisation (eps2 -> 0
             * inflates it while wrecking the parameters; measured
             * eps2 0.49 -> 0.12). Pzz+eps2 is the scale of the
             * approximate predictive density y_t | past. */
            F = dadd(Pzz, eps2);
            if (weights_out) weights_out[t] = w.v;
            dual ratio = ddiv(dmul(v, v), dmul(nu, F));
            dual term = dsub(dsub(tconst, dscale(dlog(F), 0.5)),
                             dscale(dmul(dadd(nu, dconst(1.0)),
                                         dlog1p(ratio)), 0.5));
            ll = dadd(ll, term);
        }
        dual an[MAXM], Pn[MAXM * MAXM];
        predict_step(sp, af, Pf, qdiag, an, Pn);
        memcpy(a, an, sizeof(dual) * (size_t)m);
        memcpy(P, Pn, sizeof(dual) * (size_t)m * (size_t)m);
    }
    return ll;
}

double ts_kalman_diff_loglik(const double *y, int n, int trend,
                             int period, double nu, int estimate_nu,
                             const double *theta, int dim,
                             double *grad_out)
{
    spec sp;
    if (!y || !theta || n < 1) return NAN;
    if (build_spec(trend, period, nu, estimate_nu, &sp) != 0) return NAN;
    if (dim != sp.dim) return NAN;
    for (int t = 0; t < n; t++) if (!isfinite(y[t])) return NAN;
    for (int i = 0; i < dim; i++) if (!isfinite(theta[i])) return NAN;
    dual ll = eval_obj(y, n, &sp, nu, theta, NULL);
    if (grad_out)
        for (int i = 0; i < dim; i++) grad_out[i] = ll.d[i];
    return ll.v;
}

/* ---------------- Adam ---------------- */
int ts_adam_init(ts_adam *a, int dim, double lr, int horizon)
{
    if (!a || dim < 1 || dim > TS_ADAM_MAX_DIM || !(lr > 0.0))
        return -1;
    memset(a, 0, sizeof(*a));
    a->dim = dim; a->lr = lr; a->horizon = horizon;
    a->beta1 = 0.9; a->beta2 = 0.999; a->eps = 1e-8;
    return 0;
}

int ts_adam_step(ts_adam *a, double *x, const double *grad)
{
    if (!a || !x || !grad || a->dim < 1) return -1;
    a->t++;
    double lr_t = a->lr;
    if (a->horizon > 0) {
        double frac = (double)a->t / (double)a->horizon;
        if (frac > 1.0) frac = 1.0;
        lr_t = a->lr * (0.1 + 0.9 * 0.5 * (1.0 + cos(M_PI * frac)));
    }
    double bc1 = 1.0 - pow(a->beta1, a->t);
    double bc2 = 1.0 - pow(a->beta2, a->t);
    for (int i = 0; i < a->dim; i++) {
        a->m[i] = a->beta1 * a->m[i] + (1.0 - a->beta1) * grad[i];
        a->v[i] = a->beta2 * a->v[i] + (1.0 - a->beta2) * grad[i] * grad[i];
        double mhat = a->m[i] / bc1;
        double vhat = a->v[i] / bc2;
        x[i] -= lr_t * mhat / (sqrt(vhat) + a->eps);
    }
    return 0;
}

/* ---------------- Adam fit ---------------- */
static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, yv = *(const double *)b;
    return (x > yv) - (x < yv);
}

int ts_kalman_adam_fit(const double *y, int n, int trend, int period,
                       double nu, int estimate_nu,
                       int max_iter, double lr,
                       ts_kalman_diff_model *out,
                       double *weights_out)
{
    spec sp;
    if (!y || !out || n < 20) return -1;
    if (build_spec(trend, period, nu, estimate_nu, &sp) != 0) return -1;
    for (int t = 0; t < n; t++) if (!isfinite(y[t])) return -1;
    if (max_iter <= 0) max_iter = 300;
    if (lr <= 0.0) lr = 0.1;

    /* start scale: variance of first differences (MAD if robust) */
    double dvar;
    if (sp.robust) {
        double *diffs = malloc(sizeof(double) * (size_t)(n - 1));
        double *absdev = malloc(sizeof(double) * (size_t)(n - 1));
        if (!diffs || !absdev) { free(diffs); free(absdev); return -2; }
        for (int t = 1; t < n; t++) diffs[t - 1] = y[t] - y[t - 1];
        qsort(diffs, (size_t)(n - 1), sizeof(double), cmp_double);
        double med = diffs[(n - 1) / 2];
        for (int t = 0; t < n - 1; t++) absdev[t] = fabs(diffs[t] - med);
        qsort(absdev, (size_t)(n - 1), sizeof(double), cmp_double);
        double sd = 1.4826 * absdev[(n - 1) / 2];
        dvar = sd * sd;
        free(diffs); free(absdev);
    } else {
        double dmean = 0.0;
        for (int t = 1; t < n; t++) dmean += y[t] - y[t - 1];
        dmean /= (n - 1);
        dvar = 0.0;
        for (int t = 1; t < n; t++) {
            double d = (y[t] - y[t - 1]) - dmean;
            dvar += d * d;
        }
        dvar /= (n - 2);
    }
    if (!(dvar > 0.0) || !isfinite(dvar)) return -2;

    static const double qs[] = {0.1, 0.01, 1.0};
    int dim = sp.dim;
    double best_ll = -1e300, best_theta[MAXP] = {0};
    int total_evals = 0;
    /* Two-phase multi-start: pilot each q-start for a few steps,
     * then spend the remaining budget on the best pilot only.
     * (Full multi-start tripled the cost for starts that lose
     * early; pilot ranking at 60 steps matched final ranking in
     * tests, but this is a heuristic -- a start that is slow to
     * descend could be dropped. lr/max_iter are caller's.) */
    int pilot = max_iter < 60 ? max_iter : 60;
    double pilot_theta[3][MAXP], pilot_ll[3];
    ts_adam pilot_adam[3];
    for (int sidx = 0; sidx < 3; sidx++) {
        double q = qs[sidx];
        /* Var(dy) ~ 2 eps2 (+ t inflation) + eta2 (+ seasonal var) */
        double infl = 2.0;
        if (sp.robust && nu > 2.0) infl = 2.0 * nu / (nu - 2.0);
        double eps2 = dvar / (infl + q);
        double *theta = pilot_theta[sidx];
        memset(theta, 0, sizeof(double) * MAXP);
        int idx = 0;
        theta[idx++] = log(eps2);
        theta[idx++] = log(q * eps2);
        if (sp.trend) theta[idx++] = log(0.01 * eps2);
        if (sp.period) theta[idx++] = log(0.01 * eps2);
        if (sp.estimate_nu) theta[idx++] = log(nu);
        ts_adam_init(&pilot_adam[sidx], dim, lr, max_iter);
        pilot_ll[sidx] = -1e300;
        for (int it = 0; it < pilot; it++) {
            dual ll = eval_obj(y, n, &sp, nu, theta, NULL);
            total_evals++;
            if (isfinite(ll.v)) {
                pilot_ll[sidx] = ll.v;
                if (ll.v > best_ll) {
                    best_ll = ll.v;
                    memcpy(best_theta, theta,
                           sizeof(double) * (size_t)dim);
                }
            }
            double grad[MAXP], gmax = 0.0;
            for (int i = 0; i < dim; i++) {
                grad[i] = -ll.d[i];
                if (fabs(ll.d[i]) > gmax) gmax = fabs(ll.d[i]);
            }
            if (gmax / n < 1e-7) break;
            ts_adam_step(&pilot_adam[sidx], theta, grad);
            for (int i = 0; i < dim; i++) {
                double lo = -40.0, hi = 40.0;
                if (sp.estimate_nu && i == dim - 1) {
                    lo = log(2.1); hi = log(200.0);
                }
                if (theta[i] < lo) theta[i] = lo;
                if (theta[i] > hi) theta[i] = hi;
            }
        }
    }
    int win = 0;
    for (int sidx = 1; sidx < 3; sidx++)
        if (pilot_ll[sidx] > pilot_ll[win]) win = sidx;
    {
        double *theta = pilot_theta[win];
        ts_adam *adam = &pilot_adam[win];
        double prev_best = best_ll;
        int stale = 0;
        for (int it = pilot; it < max_iter; it++) {
            dual ll = eval_obj(y, n, &sp, nu, theta, NULL);
            total_evals++;
            if (isfinite(ll.v) && ll.v > best_ll) {
                best_ll = ll.v;
                memcpy(best_theta, theta, sizeof(double) * (size_t)dim);
            }
            if (best_ll - prev_best < 1e-9 * n) {
                if (++stale >= 60) break;
            } else { stale = 0; prev_best = best_ll; }
            double grad[MAXP], gmax = 0.0;
            for (int i = 0; i < dim; i++) {
                grad[i] = -ll.d[i];
                if (fabs(ll.d[i]) > gmax) gmax = fabs(ll.d[i]);
            }
            if (gmax / n < 1e-7) break;
            ts_adam_step(adam, theta, grad);
            for (int i = 0; i < dim; i++) {
                double lo = -40.0, hi = 40.0;
                if (sp.estimate_nu && i == dim - 1) {
                    lo = log(2.1); hi = log(200.0);
                }
                if (theta[i] < lo) theta[i] = lo;
                if (theta[i] > hi) theta[i] = hi;
            }
        }
        dual ll = eval_obj(y, n, &sp, nu, theta, NULL);
        total_evals++;
        if (isfinite(ll.v) && ll.v > best_ll) {
            best_ll = ll.v;
            memcpy(best_theta, theta, sizeof(double) * (size_t)dim);
        }
    }
    if (!isfinite(best_ll)) return -3;

    dual ll = eval_obj(y, n, &sp, nu, best_theta, weights_out);
    memset(out, 0, sizeof(*out));
    out->trend = sp.trend;
    out->period = sp.period;
    int idx = 0;
    out->sigma_eps2 = exp(best_theta[idx++]);
    out->sigma_eta2 = exp(best_theta[idx++]);
    out->sigma_zeta2 = sp.trend ? exp(best_theta[idx++]) : 0.0;
    out->sigma_omega2 = sp.period ? exp(best_theta[idx++]) : 0.0;
    out->nu = sp.estimate_nu ? exp(best_theta[idx++])
                             : (sp.robust ? nu : 0.0);
    out->loglik = ll.v;
    out->iterations = total_evals;
    double gmax = 0.0;
    for (int i = 0; i < dim; i++)
        if (fabs(ll.d[i]) > gmax) gmax = fabs(ll.d[i]);
    out->grad_norm = gmax;
    out->converged = (gmax / n < 1e-6);
    return 0;
}
