/* Hidden Markov model: Gaussian / Student-t emissions, log-space
 * forward-backward, Viterbi, Baum-Welch EM (ECM for Student-t).
 * See ts.h for conventions and limitations. */
#include "ts.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double logsumexp(const double *x, int k)
{
    double mx = -INFINITY;
    for (int i = 0; i < k; i++) if (x[i] > mx) mx = x[i];
    if (!isfinite(mx)) return mx;
    double s = 0.0;
    for (int i = 0; i < k; i++) s += exp(x[i] - mx);
    return mx + log(s);
}

static int model_valid(const ts_hmm_model *m)
{
    if (!m || m->k < 1 || m->k > TS_HMM_MAX_STATES) return 0;
    if (m->emission != TS_HMM_GAUSSIAN && m->emission != TS_HMM_STUDENT_T)
        return 0;
    if (m->emission == TS_HMM_STUDENT_T && !(m->nu > 0.0)) return 0;
    for (int i = 0; i < m->k; i++) {
        if (!isfinite(m->mean[i]) || !(m->var[i] > 0.0) ||
            !isfinite(m->var[i]))
            return 0;
        if (!(m->pi[i] >= 0.0) || !isfinite(m->pi[i])) return 0;
        double rs = 0.0;
        for (int j = 0; j < m->k; j++) {
            double a = m->trans[i * TS_HMM_MAX_STATES + j];
            if (!(a >= 0.0) || !isfinite(a)) return 0;
            rs += a;
        }
        if (!(rs > 0.0)) return 0;
    }
    double ps = 0.0;
    for (int i = 0; i < m->k; i++) ps += m->pi[i];
    return ps > 0.0;
}

static int series_valid(const double *y, int n)
{
    if (!y || n < 1) return 0;
    for (int t = 0; t < n; t++) if (!isfinite(y[t])) return 0;
    return 1;
}

/* log emission densities, row-major n x k */
static double *log_emissions(const double *y, int n,
                             const ts_hmm_model *m)
{
    int k = m->k;
    double *le = malloc(sizeof(double) * (size_t)n * k);
    if (!le) return NULL;
    for (int j = 0; j < k; j++) {
        double mu = m->mean[j], var = m->var[j];
        for (int t = 0; t < n; t++) {
            double d = y[t] - mu;
            double v;
            if (m->emission == TS_HMM_GAUSSIAN) {
                v = -0.5 * (log(2.0 * M_PI * var) + d * d / var);
            } else {
                double nu = m->nu;
                v = lgamma(0.5 * (nu + 1.0)) - lgamma(0.5 * nu)
                    - 0.5 * log(nu * M_PI * var)
                    - 0.5 * (nu + 1.0) * log1p(d * d / (nu * var));
            }
            le[t * k + j] = v;
        }
    }
    return le;
}

/* Forward-backward in log space. alpha/beta/gamma are n x k buffers
 * (any may be NULL except as needed internally by caller passing
 * scratch). Returns log-likelihood, or NaN on allocation failure. */
static double forward_backward(const double *y, int n,
                               const ts_hmm_model *m,
                               double *alpha, double *beta,
                               double *gamma)
{
    int k = m->k;
    double *le = log_emissions(y, n, m);
    double *la = alpha, *lb = beta;
    int own_a = 0, own_b = 0;
    if (!la) { la = malloc(sizeof(double) * (size_t)n * k); own_a = 1; }
    if (!lb && gamma) { lb = malloc(sizeof(double) * (size_t)n * k); own_b = 1; }
    if (!le || !la || (gamma && !lb)) {
        free(le); if (own_a) free(la); if (own_b) free(lb);
        return NAN;
    }
    /* normalised log pi / transitions (rows rescaled; a no-op for
     * proper stochastic inputs) */
    double lpi[TS_HMM_MAX_STATES], lA[TS_HMM_MAX_STATES * TS_HMM_MAX_STATES];
    double ps = 0.0;
    for (int i = 0; i < k; i++) ps += m->pi[i];
    for (int i = 0; i < k; i++)
        lpi[i] = m->pi[i] > 0 ? log(m->pi[i] / ps) : -INFINITY;
    for (int i = 0; i < k; i++) {
        double rs = 0.0;
        for (int j = 0; j < k; j++)
            rs += m->trans[i * TS_HMM_MAX_STATES + j];
        for (int j = 0; j < k; j++) {
            double a = m->trans[i * TS_HMM_MAX_STATES + j];
            lA[i * k + j] = a > 0 ? log(a / rs) : -INFINITY;
        }
    }
    for (int j = 0; j < k; j++) la[j] = lpi[j] + le[j];
    double tmp[TS_HMM_MAX_STATES];
    for (int t = 1; t < n; t++) {
        for (int j = 0; j < k; j++) {
            for (int i = 0; i < k; i++)
                tmp[i] = la[(t - 1) * k + i] + lA[i * k + j];
            la[t * k + j] = logsumexp(tmp, k) + le[t * k + j];
        }
    }
    double ll = logsumexp(&la[(n - 1) * k], k);
    if (gamma) {
        for (int j = 0; j < k; j++) lb[(n - 1) * k + j] = 0.0;
        for (int t = n - 2; t >= 0; t--) {
            for (int i = 0; i < k; i++) {
                for (int j = 0; j < k; j++)
                    tmp[j] = lA[i * k + j] + le[(t + 1) * k + j]
                             + lb[(t + 1) * k + j];
                lb[t * k + i] = logsumexp(tmp, k);
            }
        }
        for (int t = 0; t < n; t++) {
            double s = 0.0;
            for (int j = 0; j < k; j++) {
                gamma[t * k + j] = exp(la[t * k + j] + lb[t * k + j] - ll);
                s += gamma[t * k + j];
            }
            if (s > 0.0)
                for (int j = 0; j < k; j++) gamma[t * k + j] /= s;
        }
    }
    free(le);
    if (own_a) free(la);
    if (own_b) free(lb);
    return ll;
}

double ts_hmm_loglik(const double *y, int n, const ts_hmm_model *m,
                     double *filtered_out, double *smoothed_out)
{
    if (!series_valid(y, n) || !model_valid(m)) return NAN;
    int k = m->k;
    double *alpha = NULL;
    if (filtered_out) {
        alpha = malloc(sizeof(double) * (size_t)n * k);
        if (!alpha) return NAN;
    }
    double ll = forward_backward(y, n, m, alpha, NULL, smoothed_out);
    if (filtered_out && isfinite(ll)) {
        for (int t = 0; t < n; t++) {
            double lse = logsumexp(&alpha[t * k], k);
            for (int j = 0; j < k; j++)
                filtered_out[t * k + j] = exp(alpha[t * k + j] - lse);
        }
    }
    free(alpha);
    return ll;
}

int ts_hmm_viterbi(const double *y, int n, const ts_hmm_model *m,
                   int *path_out, double *logprob_out)
{
    if (!series_valid(y, n) || !model_valid(m) || !path_out) return -1;
    int k = m->k;
    double *le = log_emissions(y, n, m);
    double *delta = malloc(sizeof(double) * (size_t)n * k);
    int *psi = malloc(sizeof(int) * (size_t)n * k);
    if (!le || !delta || !psi) { free(le); free(delta); free(psi); return -2; }
    double ps = 0.0;
    for (int i = 0; i < k; i++) ps += m->pi[i];
    for (int j = 0; j < k; j++) {
        delta[j] = (m->pi[j] > 0 ? log(m->pi[j] / ps) : -INFINITY) + le[j];
        psi[j] = 0;
    }
    for (int t = 1; t < n; t++) {
        for (int j = 0; j < k; j++) {
            double best = -INFINITY; int arg = 0;
            for (int i = 0; i < k; i++) {
                double a = m->trans[i * TS_HMM_MAX_STATES + j];
                double rs = 0.0;
                for (int jj = 0; jj < k; jj++)
                    rs += m->trans[i * TS_HMM_MAX_STATES + jj];
                double v = delta[(t - 1) * k + i]
                         + (a > 0 ? log(a / rs) : -INFINITY);
                if (v > best) { best = v; arg = i; }
            }
            delta[t * k + j] = best + le[t * k + j];
            psi[t * k + j] = arg;
        }
    }
    int last = 0;
    for (int j = 1; j < k; j++)
        if (delta[(n - 1) * k + j] > delta[(n - 1) * k + last]) last = j;
    if (logprob_out) *logprob_out = delta[(n - 1) * k + last];
    path_out[n - 1] = last;
    for (int t = n - 1; t > 0; t--)
        path_out[t - 1] = psi[t * k + path_out[t]];
    free(le); free(delta); free(psi);
    return 0;
}

/* ---- Baum-Welch EM ---- */

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void sort_states_by_var(ts_hmm_model *m)
{
    int k = m->k, idx[TS_HMM_MAX_STATES];
    for (int i = 0; i < k; i++) idx[i] = i;
    for (int i = 0; i < k; i++)
        for (int j = i + 1; j < k; j++)
            if (m->var[idx[j]] < m->var[idx[i]] ||
                (m->var[idx[j]] == m->var[idx[i]] &&
                 m->mean[idx[j]] < m->mean[idx[i]])) {
                int t = idx[i]; idx[i] = idx[j]; idx[j] = t;
            }
    ts_hmm_model o = *m;
    for (int i = 0; i < k; i++) {
        m->pi[i] = o.pi[idx[i]];
        m->mean[i] = o.mean[idx[i]];
        m->var[i] = o.var[idx[i]];
        for (int j = 0; j < k; j++)
            m->trans[i * TS_HMM_MAX_STATES + j] =
                o.trans[idx[i] * TS_HMM_MAX_STATES + idx[j]];
    }
}

/* One EM run from the initial model in *m (updated in place).
 * trace (cap max_iter+1) records loglik before each M-step plus the
 * final value; *trace_len set. Returns final loglik or NaN. */
static double em_run(const double *y, int n, ts_hmm_model *m,
                     int max_iter, double tol, double var_floor,
                     double *trace, int *trace_len, int *iters_out,
                     int *converged_out)
{
    int k = m->k;
    double *alpha = malloc(sizeof(double) * (size_t)n * k);
    double *beta  = malloc(sizeof(double) * (size_t)n * k);
    double *gamma = malloc(sizeof(double) * (size_t)n * k);
    double *le    = NULL;
    if (!alpha || !beta || !gamma) {
        free(alpha); free(beta); free(gamma);
        return NAN;
    }
    double ll = forward_backward(y, n, m, alpha, beta, gamma);
    int tl = 0, converged = 0, it = 0;
    if (trace) trace[tl++] = ll;
    for (it = 0; it < max_iter; it++) {
        /* xi sums need log emissions + alpha/beta of current params */
        le = log_emissions(y, n, m);
        if (!le) { ll = NAN; break; }
        double xi_sum[TS_HMM_MAX_STATES * TS_HMM_MAX_STATES] = {0};
        double lA[TS_HMM_MAX_STATES * TS_HMM_MAX_STATES];
        for (int i = 0; i < k; i++) {
            double rs = 0.0;
            for (int j = 0; j < k; j++)
                rs += m->trans[i * TS_HMM_MAX_STATES + j];
            for (int j = 0; j < k; j++) {
                double a = m->trans[i * TS_HMM_MAX_STATES + j];
                lA[i * k + j] = a > 0 ? log(a / rs) : -INFINITY;
            }
        }
        for (int t = 0; t + 1 < n; t++) {
            double cell[TS_HMM_MAX_STATES * TS_HMM_MAX_STATES];
            for (int i = 0; i < k; i++)
                for (int j = 0; j < k; j++)
                    cell[i * k + j] = alpha[t * k + i] + lA[i * k + j]
                        + le[(t + 1) * k + j] + beta[(t + 1) * k + j] - ll;
            double lse = logsumexp(cell, k * k);
            for (int i = 0; i < k; i++)
                for (int j = 0; j < k; j++)
                    xi_sum[i * k + j] += exp(cell[i * k + j] - lse);
        }
        free(le); le = NULL;
        /* M-step */
        for (int j = 0; j < k; j++) m->pi[j] = gamma[j];
        for (int i = 0; i < k; i++) {
            double rs = 0.0;
            for (int j = 0; j < k; j++) rs += xi_sum[i * k + j];
            if (rs > 0.0)
                for (int j = 0; j < k; j++)
                    m->trans[i * TS_HMM_MAX_STATES + j] =
                        xi_sum[i * k + j] / rs;
        }
        for (int j = 0; j < k; j++) {
            double sw = 0.0, mu = m->mean[j], var = m->var[j];
            if (m->emission == TS_HMM_GAUSSIAN) {
                double sm = 0.0;
                for (int t = 0; t < n; t++) {
                    double g = gamma[t * k + j];
                    sw += g; sm += g * y[t];
                }
                if (sw > 1e-12) {
                    mu = sm / sw;
                    double sv = 0.0;
                    for (int t = 0; t < n; t++) {
                        double d = y[t] - mu;
                        sv += gamma[t * k + j] * d * d;
                    }
                    var = sv / sw;
                }
            } else {
                /* ECM: mean given scale, then scale given mean, with
                 * t weights u = (nu+1)/(nu + d^2/var) at current mu */
                double nu = m->nu, sm = 0.0, swu = 0.0;
                for (int t = 0; t < n; t++) {
                    double d = y[t] - mu;
                    double u = (nu + 1.0) / (nu + d * d / var);
                    double g = gamma[t * k + j];
                    sw += g; swu += g * u; sm += g * u * y[t];
                }
                if (sw > 1e-12 && swu > 0.0) {
                    mu = sm / swu;
                    double sv = 0.0;
                    for (int t = 0; t < n; t++) {
                        double d = y[t] - mu;
                        double u = (nu + 1.0) / (nu + d * d / var);
                        sv += gamma[t * k + j] * u * d * d;
                    }
                    var = sv / sw;
                }
            }
            m->mean[j] = mu;
            m->var[j] = var > var_floor ? var : var_floor;
        }
        double ll_new = forward_backward(y, n, m, alpha, beta, gamma);
        if (trace) trace[tl++] = ll_new;
        double rel = fabs(ll_new - ll) / (fabs(ll) + 1.0);
        ll = ll_new;
        if (rel < tol) { converged = 1; it++; break; }
    }
    if (trace_len) *trace_len = tl;
    if (iters_out) *iters_out = it;
    if (converged_out) *converged_out = converged;
    free(alpha); free(beta); free(gamma); free(le);
    return ll;
}

int ts_hmm_fit(const double *y, int n, int k, int emission, double nu,
               int max_iter, double tol, int n_restarts, uint64_t seed,
               ts_hmm_model *out,
               double *trace_out, int trace_cap, int *trace_len_out)
{
    if (!series_valid(y, n) || !out) return -1;
    if (k < 1 || k > TS_HMM_MAX_STATES || n < k) return -1;
    if (emission != TS_HMM_GAUSSIAN && emission != TS_HMM_STUDENT_T)
        return -1;
    if (emission == TS_HMM_STUDENT_T && !(nu > 0.0)) return -1;
    if (max_iter < 1 || !(tol > 0.0) || n_restarts < 1) return -1;
    double mean_all = ts_mean(y, n);
    double var_all = n > 1 ? ts_var(y, n) : 1.0;
    if (!(var_all > 0.0)) var_all = 1.0;
    double var_floor = 1e-10 * var_all;
    double *sorted = malloc(sizeof(double) * n);
    double *trace = malloc(sizeof(double) * (max_iter + 1));
    double *best_trace = malloc(sizeof(double) * (max_iter + 1));
    if (!sorted || !trace || !best_trace) {
        free(sorted); free(trace); free(best_trace);
        return -2;
    }
    memcpy(sorted, y, sizeof(double) * n);
    qsort(sorted, n, sizeof(double), cmp_double);
    ts_rng rng;
    ts_rng_seed(&rng, seed ? seed : 1);
    ts_hmm_model best;
    memset(&best, 0, sizeof(best));
    double best_ll = -INFINITY;
    int best_tl = 0, best_it = 0, best_conv = 0;
    for (int r = 0; r < n_restarts; r++) {
        ts_hmm_model m;
        memset(&m, 0, sizeof(m));
        m.k = k; m.emission = emission;
        m.nu = emission == TS_HMM_STUDENT_T ? nu : 0.0;
        for (int j = 0; j < k; j++) {
            m.pi[j] = 1.0 / k;
            for (int jj = 0; jj < k; jj++)
                m.trans[j * TS_HMM_MAX_STATES + jj] =
                    (jj == j) ? 0.9 : 0.1 / (k > 1 ? k - 1 : 1);
            if (k == 1) m.trans[0] = 1.0;
            if (r == 0) {
                /* quantile-group means/vars (deterministic start) */
                int lo = (int)((long)j * n / k), hi = (int)((long)(j + 1) * n / k);
                if (hi <= lo) hi = lo + 1;
                double sm = 0.0;
                for (int t = lo; t < hi; t++) sm += sorted[t];
                m.mean[j] = sm / (hi - lo);
                double sv = 0.0;
                for (int t = lo; t < hi; t++) {
                    double d = sorted[t] - m.mean[j];
                    sv += d * d;
                }
                m.var[j] = sv / (hi - lo);
            } else {
                /* perturbed quantile start */
                double q = (j + 0.5) / k
                         + 0.1 * (ts_rng_uniform(&rng) - 0.5);
                if (q < 0.01) q = 0.01;
                if (q > 0.99) q = 0.99;
                m.mean[j] = sorted[(int)(q * (n - 1))]
                          + 0.25 * sqrt(var_all) * ts_rng_normal(&rng);
                m.var[j] = var_all * (0.25 + ts_rng_uniform(&rng));
                double diag = 0.7 + 0.29 * ts_rng_uniform(&rng);
                for (int jj = 0; jj < k; jj++)
                    m.trans[j * TS_HMM_MAX_STATES + jj] =
                        (jj == j) ? diag
                                  : (1.0 - diag) / (k > 1 ? k - 1 : 1);
                if (k == 1) m.trans[0] = 1.0;
            }
            if (!(m.var[j] > var_floor)) m.var[j] = var_floor;
            (void)mean_all;
        }
        int tl = 0, iters = 0, conv = 0;
        double ll = em_run(y, n, &m, max_iter, tol, var_floor,
                           trace, &tl, &iters, &conv);
        if (isfinite(ll) && ll > best_ll) {
            best_ll = ll; best = m; best_tl = tl;
            best_it = iters; best_conv = conv;
            memcpy(best_trace, trace, sizeof(double) * tl);
        }
    }
    free(sorted); free(trace);
    if (!isfinite(best_ll)) { free(best_trace); return -3; }
    sort_states_by_var(&best);
    best.loglik = best_ll;
    best.nobs = n;
    best.iterations = best_it;
    best.converged = best_conv;
    *out = best;
    if (trace_out && trace_cap > 0) {
        int c = best_tl < trace_cap ? best_tl : trace_cap;
        memcpy(trace_out, best_trace, sizeof(double) * c);
    }
    if (trace_len_out) *trace_len_out = best_tl;
    free(best_trace);
    return 0;
}
