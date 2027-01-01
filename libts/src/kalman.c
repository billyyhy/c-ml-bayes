#include "ts.h"
#include "internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* State dimension m = 1 (local level) or 2 (local linear trend).
 *   y_t = Z alpha_t + eps,  Z = (1, 0)
 *   alpha_{t+1} = T alpha_t + eta,  T = [[1,1],[0,1]] (or [1]),
 *   Var(eta) = diag(sigma_eta2, sigma_zeta2).
 * Matrices are kept as fixed 2x2 arrays; m=1 uses the [0][0] corner. */
#define KAPPA 1e7

typedef struct {
    int m;
    double T[2][2];
    double Q[2][2];
    double H;                    /* sigma_eps2 */
} ss;

static void build_ss(const ts_kalman_model *mdl, ss *s)
{
    s->m = mdl->trend ? 2 : 1;
    s->T[0][0] = 1.0; s->T[0][1] = mdl->trend ? 1.0 : 0.0;
    s->T[1][0] = 0.0; s->T[1][1] = 1.0;
    s->Q[0][0] = mdl->sigma_eta2; s->Q[0][1] = 0.0;
    s->Q[1][0] = 0.0;             s->Q[1][1] = mdl->sigma_zeta2;
    s->H = mdl->sigma_eps2;
}

/* One filter pass. Optionally stores predicted/filtered moments:
 *   a_pred n x m, P_pred n x 4 (row-major 2x2, only m x m used),
 *   a_filt n x m, P_filt n x 4, innov n, innov_var n.
 * Returns log-likelihood (NAN on bad input). */
static double run_filter(const double *y, int n, const ss *s,
                         double *a_pred, double *P_pred,
                         double *a_filt, double *P_filt,
                         double *innov, double *innov_var)
{
    int m = s->m;
    double a[2] = {y[0], 0.0};
    double P[2][2] = {{KAPPA, 0.0}, {0.0, KAPPA}};
    double ll = 0.0;
    for (int t = 0; t < n; t++) {
        if (a_pred) memcpy(a_pred + (size_t)t*m, a, sizeof(double)*m);
        if (P_pred) memcpy(P_pred + (size_t)t*4, P, sizeof(P));
        double F = P[0][0] + s->H;
        if (!(F > 0.0) || !isfinite(F)) return NAN;
        double v = y[t] - a[0];
        ll += -0.5 * (log(2.0 * M_PI) + log(F) + v * v / F);
        if (innov) innov[t] = v;
        if (innov_var) innov_var[t] = F;
        /* Kalman gain K = P Z' / F */
        double K[2] = {P[0][0] / F, (m == 2) ? P[1][0] / F : 0.0};
        double af[2], Pf[2][2];
        for (int i = 0; i < m; i++) af[i] = a[i] + K[i] * v;
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                Pf[i][j] = P[i][j] - K[i] * P[0][j];
        if (a_filt) memcpy(a_filt + (size_t)t*m, af, sizeof(double)*m);
        if (P_filt) memcpy(P_filt + (size_t)t*4, Pf, sizeof(Pf));
        /* predict next: a = T af, P = T Pf T' + Q */
        double an[2] = {0.0, 0.0}, tmp[2][2] = {{0,0},{0,0}}, Pn[2][2];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++) an[i] += s->T[i][j] * af[j];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++)
                for (int k = 0; k < m; k++)
                    tmp[i][j] += s->T[i][k] * Pf[k][j];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
                double sum = 0.0;
                for (int k = 0; k < m; k++) sum += tmp[i][k] * s->T[j][k];
                Pn[i][j] = sum + s->Q[i][j];
            }
        a[0] = an[0]; a[1] = an[1];
        memcpy(P, Pn, sizeof(P));
    }
    return ll;
}

static int valid_model(const ts_kalman_model *m)
{
    return m && m->sigma_eps2 > 0.0 && m->sigma_eta2 >= 0.0 &&
           m->sigma_zeta2 >= 0.0;
}

int ts_kalman_filter(const double *y, int n, const ts_kalman_model *mdl,
                     double *a_filt, double *p_filt,
                     double *innov, double *innov_var,
                     double *loglik_out)
{
    if (!y || n < 1 || !valid_model(mdl)) return -1;
    ss s; build_ss(mdl, &s);
    int m = s.m;
    double *Pf = NULL;
    if (p_filt) {
        Pf = malloc(sizeof(double) * (size_t)n * 4);
        if (!Pf) return -2;
    }
    double ll = run_filter(y, n, &s, NULL, NULL, a_filt, Pf,
                           innov, innov_var);
    if (p_filt) {
        for (int t = 0; t < n; t++)
            for (int i = 0; i < m; i++)
                p_filt[(size_t)t*m+i] = Pf[(size_t)t*4 + i*2 + i];
        free(Pf);
    }
    if (!isfinite(ll)) return -3;
    if (loglik_out) *loglik_out = ll;
    return 0;
}

int ts_kalman_smooth(const double *y, int n, const ts_kalman_model *mdl,
                     double *a_smooth, double *p_smooth)
{
    if (!y || n < 1 || !valid_model(mdl)) return -1;
    ss s; build_ss(mdl, &s);
    int m = s.m;
    double *a_pred = malloc(sizeof(double) * (size_t)n * m);
    double *P_pred = malloc(sizeof(double) * (size_t)n * 4);
    double *a_filt = malloc(sizeof(double) * (size_t)n * m);
    double *P_filt = malloc(sizeof(double) * (size_t)n * 4);
    if (!a_pred || !P_pred || !a_filt || !P_filt) {
        free(a_pred); free(P_pred); free(a_filt); free(P_filt);
        return -2;
    }
    double ll = run_filter(y, n, &s, a_pred, P_pred, a_filt, P_filt,
                           NULL, NULL);
    if (!isfinite(ll)) {
        free(a_pred); free(P_pred); free(a_filt); free(P_filt);
        return -3;
    }
    /* RTS backward pass */
    double as[2], Ps[2][2];
    memcpy(as, a_filt + (size_t)(n-1)*m, sizeof(double)*m);
    memcpy(Ps, P_filt + (size_t)(n-1)*4, sizeof(Ps));
    for (int t = n - 1; t >= 0; t--) {
        if (a_smooth) memcpy(a_smooth + (size_t)t*m, as, sizeof(double)*m);
        if (p_smooth)
            for (int i = 0; i < m; i++)
                p_smooth[(size_t)t*m+i] = Ps[i][i];
        if (t == 0) break;
        /* J = P_filt[t-1] T' P_pred[t]^{-1} */
        double *Pf = P_filt + (size_t)(t-1)*4;
        double *Pp = P_pred + (size_t)t*4;
        double J[2][2] = {{0,0},{0,0}};
        if (m == 1) {
            J[0][0] = Pf[0] / Pp[0];
        } else {
            double det = Pp[0]*Pp[3] - Pp[1]*Pp[2];
            if (fabs(det) < 1e-300) { free(a_pred); free(P_pred);
                                      free(a_filt); free(P_filt); return -3; }
            double inv[2][2] = {{ Pp[3]/det, -Pp[1]/det},
                                {-Pp[2]/det,  Pp[0]/det}};
            /* A = Pf T' : T' = [[1,0],[1,1]] */
            double A[2][2] = {{Pf[0]+Pf[1], Pf[1]},
                              {Pf[2]+Pf[3], Pf[3]}};
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    J[i][j] = A[i][0]*inv[0][j] + A[i][1]*inv[1][j];
        }
        double af_prev[2] = {a_filt[(size_t)(t-1)*m],
                             (m == 2) ? a_filt[(size_t)(t-1)*m+1] : 0.0};
        double diff_a[2], new_as[2];
        for (int i = 0; i < m; i++) diff_a[i] = as[i] - a_pred[(size_t)t*m+i];
        for (int i = 0; i < m; i++) {
            double sum = af_prev[i];
            for (int j = 0; j < m; j++) sum += J[i][j] * diff_a[j];
            new_as[i] = sum;
        }
        /* Ps_new = Pf + J (Ps - Pp) J' */
        double D[2][2], JD[2][2] = {{0,0},{0,0}}, new_Ps[2][2];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                D[i][j] = Ps[i][j] - Pp[i*2+j];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++)
                for (int k = 0; k < m; k++)
                    JD[i][j] += J[i][k] * D[k][j];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
                double sum = Pf[i*2+j];
                for (int k = 0; k < m; k++) sum += JD[i][k] * J[j][k];
                new_Ps[i][j] = sum;
            }
        memcpy(as, new_as, sizeof(as));
        memcpy(Ps, new_Ps, sizeof(Ps));
    }
    free(a_pred); free(P_pred); free(a_filt); free(P_filt);
    return 0;
}

/* ---------------- MLE fit ---------------- */
typedef struct { const double *y; int n, trend; } kal_ctx;

static double kal_obj(const double *x, int dim, void *ctx_)
{
    (void)dim;
    kal_ctx *ctx = ctx_;
    ts_kalman_model mdl;
    memset(&mdl, 0, sizeof(mdl));
    mdl.trend = ctx->trend;
    mdl.sigma_eps2 = exp(x[0]);
    mdl.sigma_eta2 = exp(x[1]);
    mdl.sigma_zeta2 = ctx->trend ? exp(x[2]) : 0.0;
    if (!isfinite(mdl.sigma_eps2) || !isfinite(mdl.sigma_eta2) ||
        !isfinite(mdl.sigma_zeta2))
        return 1e100;
    ss s; build_ss(&mdl, &s);
    double ll = run_filter(ctx->y, ctx->n, &s, NULL, NULL, NULL, NULL,
                           NULL, NULL);
    return isfinite(ll) ? -ll : 1e100;
}

int ts_kalman_fit(const double *y, int n, int trend, ts_kalman_model *out)
{
    if (!y || !out || n < 20) return -1;
    memset(out, 0, sizeof(*out));
    out->trend = trend;
    double var = ts_var(y, n);
    if (!(var > 0.0)) return -2;
    /* scale-free start: variances as fractions of sample variance of
     * first differences (robust-ish for level/trend models) */
    double dmean = 0.0;
    for (int t = 1; t < n; t++) dmean += y[t] - y[t-1];
    dmean /= (n - 1);
    double dvar = 0.0;
    for (int t = 1; t < n; t++) {
        double d = (y[t] - y[t-1]) - dmean;
        dvar += d * d;
    }
    dvar /= (n - 2);
    if (!(dvar > 0.0)) dvar = var;

    kal_ctx ctx = {y, n, trend};
    int dim = trend ? 3 : 2;
    /* starts over q = sigma_eta2 / sigma_eps2 */
    static const double qs[] = {0.01, 0.1, 1.0, 0.001};
    double best_f = 1e300, best_x[3] = {0, 0, 0};
    for (int sidx = 0; sidx < 4; sidx++) {
        double q = qs[sidx];
        double eps2 = dvar / (2.0 + q);       /* Var(dy) = 2 eps2 + eta2 */
        double x[3], step[3] = {0.5, 0.5, 0.5};
        x[0] = log(eps2);
        x[1] = log(q * eps2);
        x[2] = log(0.01 * eps2);
        double f = ts_nelder_mead(kal_obj, x, step, dim, 600, &ctx);
        step[0] = step[1] = step[2] = 0.15;
        f = ts_nelder_mead(kal_obj, x, step, dim, 600, &ctx);
        if (f < best_f) { best_f = f; memcpy(best_x, x, sizeof(x)); }
    }
    out->sigma_eps2 = exp(best_x[0]);
    out->sigma_eta2 = exp(best_x[1]);
    out->sigma_zeta2 = trend ? exp(best_x[2]) : 0.0;
    out->loglik = -best_f;
    return 0;
}

int ts_kalman_forecast(const double *y, int n, const ts_kalman_model *mdl,
                       int h, double *mean_out, double *var_out)
{
    if (!y || n < 1 || !valid_model(mdl) || !mean_out || !var_out || h < 1)
        return -1;
    ss s; build_ss(mdl, &s);
    int m = s.m;
    double *a_filt = malloc(sizeof(double) * (size_t)n * m);
    double *P_filt = malloc(sizeof(double) * (size_t)n * 4);
    if (!a_filt || !P_filt) { free(a_filt); free(P_filt); return -2; }
    double ll = run_filter(y, n, &s, NULL, NULL, a_filt, P_filt, NULL, NULL);
    if (!isfinite(ll)) { free(a_filt); free(P_filt); return -3; }
    double a[2] = {a_filt[(size_t)(n-1)*m],
                   (m == 2) ? a_filt[(size_t)(n-1)*m+1] : 0.0};
    double P[2][2];
    memcpy(P, P_filt + (size_t)(n-1)*4, sizeof(P));
    free(a_filt); free(P_filt);
    for (int step = 0; step < h; step++) {
        double an[2] = {0.0, 0.0}, tmp[2][2] = {{0,0},{0,0}}, Pn[2][2];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++) an[i] += s.T[i][j] * a[j];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++)
                for (int k = 0; k < m; k++)
                    tmp[i][j] += s.T[i][k] * P[k][j];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
                double sum = 0.0;
                for (int k = 0; k < m; k++) sum += tmp[i][k] * s.T[j][k];
                Pn[i][j] = sum + s.Q[i][j];
            }
        a[0] = an[0]; a[1] = an[1];
        memcpy(P, Pn, sizeof(P));
        mean_out[step] = a[0];
        var_out[step] = P[0][0] + s.H;
    }
    return 0;
}
