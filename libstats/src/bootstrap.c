/*
 * Nonparametric bootstrap (resample subjects with replacement) for
 * the Kaplan-Meier restricted mean and for Cox coefficients.
 * See libstats.h for the full contract.
 *
 * libstats has no public RNG, so this file carries its own
 * splitmix64 generator. Determinism across thread counts:
 * replication r uses a stream seeded by a splitmix64-style
 * derivation from (seed, r), writes only its own row of the
 * replicate buffer, and SEs / percentile CIs are merged
 * sequentially in replication order over the successful
 * replications. Failed replications (no events in the resample,
 * singular information, non-convergence) are counted, left as NaN
 * in the replicate output, and excluded from SE/CI.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "internal.h"

/* ---------------- splitmix64 RNG (internal) ---------------- */
typedef struct { uint64_t state; } boot_rng;

static uint64_t splitmix64_next(boot_rng *r)
{
    uint64_t z = (r->state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void boot_rng_seed_rep(boot_rng *r, uint64_t seed, int rep)
{
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (uint64_t)(rep + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    r->state = z ^ (z >> 31);
}

/* Uniform index in [0, n). */
static int boot_rng_index(boot_rng *r, int n)
{
    double u = (double)(splitmix64_next(r) >> 11) *
               (1.0 / 9007199254740992.0);   /* [0,1) */
    int i = (int)(u * n);
    return i < n ? i : n - 1;
}

static int resolve_threads(int want, int cap)
{
    int nt = 1;
#ifdef _OPENMP
    int mx = omp_get_max_threads();
    nt = want <= 0 ? mx : (want < mx ? want : mx);
#else
    (void)want;
#endif
    if (nt > cap) nt = cap;
    if (nt < 1) nt = 1;
    return nt;
}

static int cmp_double(const void *a, const void *b)
{
    double d = *(const double *)a - *(const double *)b;
    return d < 0 ? -1 : d > 0 ? 1 : 0;
}

static double quantile_sorted(const double *s, int m, double q)
{
    if (m == 1) return s[0];
    double pos = q * (m - 1);
    int lo = (int)pos;
    double frac = pos - lo;
    if (lo >= m - 1) return s[m - 1];
    return s[lo] * (1.0 - frac) + s[lo + 1] * frac;
}

/* Summarise a reps x m replicate matrix. ok[r] marks successful
 * replications (failed rows hold NaN and are skipped). Per column:
 * SE = sample sd (ddof=1) over successes, CI = percentile interval.
 * All accumulation is sequential in replication order.
 * Returns the number of successful replications. */
static int summarise(const double *vals, const char *ok, int reps, int m,
                     double *se_out, double *ci_lo, double *ci_hi,
                     double level)
{
    int n_ok = 0;
    for (int r = 0; r < reps; r++) n_ok += ok[r] ? 1 : 0;
    double alpha = 1.0 - level;
    double *col = NULL;
    if ((ci_lo || ci_hi) && n_ok > 0)
        col = malloc((size_t)n_ok * sizeof(double));
    for (int j = 0; j < m; j++) {
        if (n_ok < 2) {
            if (se_out) se_out[j] = NAN;
            if (ci_lo) ci_lo[j] = NAN;
            if (ci_hi) ci_hi[j] = NAN;
            continue;
        }
        if (se_out) {
            double mean = 0.0;
            for (int r = 0; r < reps; r++)
                if (ok[r]) mean += vals[(size_t)r * m + j];
            mean /= n_ok;
            double ss = 0.0;
            for (int r = 0; r < reps; r++)
                if (ok[r]) {
                    double d = vals[(size_t)r * m + j] - mean;
                    ss += d * d;
                }
            se_out[j] = sqrt(ss / (n_ok - 1));
        }
        if (col) {
            int t = 0;
            for (int r = 0; r < reps; r++)
                if (ok[r]) col[t++] = vals[(size_t)r * m + j];
            qsort(col, n_ok, sizeof(double), cmp_double);
            if (ci_lo) ci_lo[j] = quantile_sorted(col, n_ok, alpha / 2.0);
            if (ci_hi) ci_hi[j] = quantile_sorted(col, n_ok, 1.0 - alpha / 2.0);
        } else if (ci_lo || ci_hi) {
            if (ci_lo) ci_lo[j] = NAN;
            if (ci_hi) ci_hi[j] = NAN;
        }
    }
    free(col);
    return n_ok;
}

/* Validate inputs common to both bootstraps. On LS_OK,
 * *n_events_out (if non-NULL) holds the observed event count. */
static ls_status validate_common(const double *times, const int *events,
                                 int n, int reps, double level,
                                 int *n_events_out)
{
    if (times == NULL || events == NULL || n < 2 || reps < 2)
        return LS_ERR_INVALID;
    if (!(level > 0.0 && level < 1.0))
        return LS_ERR_INVALID;
    int n_events = 0;
    ls_status st = ls_validate(times, events, n, 0, &n_events);
    if (st != LS_OK)
        return st;
    if (n_events_out) *n_events_out = n_events;
    if (n_events == 0)
        return LS_ERR_NO_EVENTS;
    return LS_OK;
}

ls_status ls_bootstrap_km_rmst(const double *times, const int *events,
                               int n, double tau, int reps,
                               uint64_t seed, int n_threads,
                               double *reps_out, double *se_out,
                               double *ci_lo, double *ci_hi,
                               double level, int *n_failed_out)
{
    if (!(tau > 0.0) || !isfinite(tau))
        return LS_ERR_INVALID;
    ls_status st = validate_common(times, events, n, reps, level, NULL);
    if (st != LS_OK)
        return st;

    double *vals = reps_out ? reps_out
                            : malloc((size_t)reps * sizeof(double));
    char *ok = calloc((size_t)reps, 1);
    if (!vals || !ok) {
        if (!reps_out) free(vals);
        free(ok);
        return LS_ERR_NOMEM;
    }
    int nt = resolve_threads(n_threads, reps);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
#endif
    for (int r = 0; r < reps; r++) {
        boot_rng rng;
        boot_rng_seed_rep(&rng, seed, r);
        double *tb = malloc((size_t)n * sizeof(double));
        int *eb = malloc((size_t)n * sizeof(int));
        if (!tb || !eb) {
            free(tb); free(eb);
            vals[r] = NAN;
            continue;
        }
        for (int i = 0; i < n; i++) {
            int idx = boot_rng_index(&rng, n);
            tb[i] = times[idx];
            eb[i] = events[idx];
        }
        km_result km;
        ls_status fst = km_fit(tb, eb, n, level, &km);
        if (fst == LS_OK) {
            double rmst = km_restricted_mean(&km, tau);
            km_free(&km);
            if (isfinite(rmst)) {
                vals[r] = rmst;
                ok[r] = 1;
            } else {
                vals[r] = NAN;
            }
        } else {
            vals[r] = NAN;   /* e.g. resample with no events */
        }
        free(tb); free(eb);
    }
    int n_ok = summarise(vals, ok, reps, 1, se_out, ci_lo, ci_hi, level);
    if (n_failed_out) *n_failed_out = reps - n_ok;
    if (!reps_out) free(vals);
    free(ok);
    return n_ok >= 2 ? LS_OK : LS_ERR_NO_CONVERGE;
}

ls_status ls_bootstrap_cox_coef(const double *times, const int *events,
                                const double *X, int n, int p, int reps,
                                uint64_t seed, int n_threads,
                                double *beta_reps_out, double *se_out,
                                double *ci_lo, double *ci_hi,
                                double level, int *n_failed_out)
{
    if (X == NULL || p < 1)
        return LS_ERR_INVALID;
    ls_status st = validate_common(times, events, n, reps, level, NULL);
    if (st != LS_OK)
        return st;
    for (size_t i = 0; i < (size_t)n * (size_t)p; i++)
        if (!isfinite(X[i]))
            return LS_ERR_INVALID;

    double *vals = beta_reps_out
        ? beta_reps_out
        : malloc((size_t)reps * (size_t)p * sizeof(double));
    char *ok = calloc((size_t)reps, 1);
    if (!vals || !ok) {
        if (!beta_reps_out) free(vals);
        free(ok);
        return LS_ERR_NOMEM;
    }
    int nt = resolve_threads(n_threads, reps);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
#endif
    for (int r = 0; r < reps; r++) {
        boot_rng rng;
        boot_rng_seed_rep(&rng, seed, r);
        double *tb = malloc((size_t)n * sizeof(double));
        int *eb = malloc((size_t)n * sizeof(int));
        double *xb = malloc((size_t)n * (size_t)p * sizeof(double));
        double *row = vals + (size_t)r * p;
        if (!tb || !eb || !xb) {
            free(tb); free(eb); free(xb);
            for (int j = 0; j < p; j++) row[j] = NAN;
            continue;
        }
        for (int i = 0; i < n; i++) {
            int idx = boot_rng_index(&rng, n);
            tb[i] = times[idx];
            eb[i] = events[idx];
            memcpy(xb + (size_t)i * p, X + (size_t)idx * p,
                   (size_t)p * sizeof(double));
        }
        cox_result fit;
        ls_status fst = cox_fit(tb, eb, xb, n, p, &fit);
        if (fst == LS_OK && fit.converged) {
            int finite = 1;
            for (int j = 0; j < p; j++)
                if (!isfinite(fit.beta[j])) finite = 0;
            if (finite) {
                memcpy(row, fit.beta, (size_t)p * sizeof(double));
                ok[r] = 1;
            } else {
                for (int j = 0; j < p; j++) row[j] = NAN;
            }
            cox_free(&fit);
        } else {
            /* No events / singular / separated (non-converged)
             * resample: count as failed, leave NaN row. */
            for (int j = 0; j < p; j++) row[j] = NAN;
            if (fst == LS_OK) cox_free(&fit);
        }
        free(tb); free(eb); free(xb);
    }
    int n_ok = summarise(vals, ok, reps, p, se_out, ci_lo, ci_hi, level);
    if (n_failed_out) *n_failed_out = reps - n_ok;
    if (!beta_reps_out) free(vals);
    free(ok);
    return n_ok >= 2 ? LS_OK : LS_ERR_NO_CONVERGE;
}
