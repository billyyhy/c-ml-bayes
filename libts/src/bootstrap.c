/* Moving block bootstrap for the sample mean. See ts.h.
 *
 * Determinism: replication r uses its own ts_rng seeded by
 * splitmix64(seed, r) before any parallel work, writes only
 * reps_out[r], and the SE / percentile CI are merged sequentially
 * in replication order -- so results are bitwise identical for any
 * thread count (and in OPENMP=0 builds). */
#include "ts.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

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

/* splitmix64 finaliser applied to seed material for replication r. */
static uint64_t rep_seed(uint64_t seed, int r)
{
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (uint64_t)(r + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int cmp_double(const void *a, const void *b)
{
    double d = *(const double *)a - *(const double *)b;
    return d < 0 ? -1 : d > 0 ? 1 : 0;
}

/* Type-7 (linear-interpolation) quantile of a sorted array. */
static double quantile_sorted(const double *s, int m, double q)
{
    if (m == 1) return s[0];
    double pos = q * (m - 1);
    int lo = (int)pos;
    double frac = pos - lo;
    if (lo >= m - 1) return s[m - 1];
    return s[lo] * (1.0 - frac) + s[lo + 1] * frac;
}

int ts_block_bootstrap_mean(const double *y, int n, int block_len,
                            int reps, uint64_t seed, int n_threads,
                            double *reps_out, double *se_out,
                            double *ci_lo, double *ci_hi, double level)
{
    if (!y || n < 2 || reps < 2) return -1;
    if (block_len < 1 || block_len > n) return -1;
    if (level <= 0.0 || level >= 1.0) return -1;
    for (int i = 0; i < n; i++)
        if (!isfinite(y[i])) return -1;

    double *vals = reps_out ? reps_out
                            : malloc((size_t)reps * sizeof(double));
    if (!vals) return -2;

    int nt = resolve_threads(n_threads, reps);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,16) num_threads(nt)
#endif
    for (int r = 0; r < reps; r++) {
        ts_rng rng;
        ts_rng_seed(&rng, rep_seed(seed, r));
        /* Concatenate circular blocks (start uniform on 0..n-1,
         * wrapping past the end) until n values are drawn; the
         * final block is truncated. block_len == 1 is exactly the
         * iid bootstrap. Sum in resample order. */
        double sum = 0.0;
        int filled = 0;
        while (filled < n) {
            int start = (int)(ts_rng_uniform(&rng) * n);
            if (start >= n) start = n - 1;
            int take = block_len;
            if (take > n - filled) take = n - filled;
            int idx = start;
            for (int j = 0; j < take; j++) {
                sum += y[idx];
                if (++idx == n) idx = 0;
            }
            filled += take;
        }
        vals[r] = sum / n;
    }

    /* Sequential merge in replication order (fixed summation order). */
    if (se_out) {
        double mean = 0.0;
        for (int r = 0; r < reps; r++) mean += vals[r];
        mean /= reps;
        double ss = 0.0;
        for (int r = 0; r < reps; r++) {
            double d = vals[r] - mean;
            ss += d * d;
        }
        *se_out = sqrt(ss / (reps - 1));
    }
    if (ci_lo || ci_hi) {
        double *sorted = malloc((size_t)reps * sizeof(double));
        if (!sorted) { if (!reps_out) free(vals); return -2; }
        memcpy(sorted, vals, (size_t)reps * sizeof(double));
        qsort(sorted, reps, sizeof(double), cmp_double);
        double alpha = 1.0 - level;
        if (ci_lo) *ci_lo = quantile_sorted(sorted, reps, alpha / 2.0);
        if (ci_hi) *ci_hi = quantile_sorted(sorted, reps, 1.0 - alpha / 2.0);
        free(sorted);
    }
    if (!reps_out) free(vals);
    return 0;
}
