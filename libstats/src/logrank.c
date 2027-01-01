/*
 * Two-group log-rank test.
 *
 * At each distinct event time with r at risk (r1 in group 1) and
 * d events (d1 in group 1):
 *   E1 += d * r1 / r
 *   V  += r1 (r - r1) d (r - d) / (r^2 (r - 1))   [hypergeometric]
 * Test statistic (O1 - E1)^2 / V is chi-square with 1 df under H0
 * (identical survival in both groups); p from ls_chi2_sf.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

ls_status logrank_test(const double *times, const int *events,
                       const int *groups, int n, logrank_result *out)
{
    if (out == NULL || groups == NULL)
        return LS_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    int n_events = 0;
    ls_status st = ls_validate(times, events, n, 0, &n_events);
    if (st != LS_OK)
        return st;
    if (n_events == 0)
        return LS_ERR_NO_EVENTS;

    int n1_total = 0;
    for (int i = 0; i < n; i++) {
        if (groups[i] != 0 && groups[i] != 1)
            return LS_ERR_INVALID;
        if (groups[i] == 1)
            n1_total++;
    }
    if (n1_total == 0 || n1_total == n)
        return LS_ERR_INVALID;

    int *idx = ls_sorted_indices(times, n);
    if (idx == NULL)
        return LS_ERR_NOMEM;

    double observed1 = 0.0, expected1 = 0.0, variance = 0.0;
    int removed1 = 0; /* group-1 subjects with time < current t */
    for (int i = 0; i < n;) {
        int j = i;
        int d = 0, d1 = 0;
        while (j < n && times[idx[j]] == times[idx[i]]) {
            if (events[idx[j]] != 0) {
                d++;
                if (groups[idx[j]] == 1)
                    d1++;
            }
            j++;
        }
        if (d > 0) {
            int r = n - i;
            int r1 = n1_total - removed1;
            observed1 += (double)d1;
            expected1 += (double)d * (double)r1 / (double)r;
            if (r > 1) {
                variance += (double)r1 * (double)(r - r1) * (double)d *
                            (double)(r - d) /
                            ((double)r * (double)r * (double)(r - 1));
            }
        }
        for (int k = i; k < j; k++) {
            if (groups[idx[k]] == 1)
                removed1++;
        }
        i = j;
    }
    free(idx);

    out->observed1 = observed1;
    out->expected1 = expected1;
    out->variance = variance;
    if (variance > 0.0) {
        double diff = observed1 - expected1;
        out->chi2 = diff * diff / variance;
        out->p_value = ls_chi2_sf(out->chi2, 1.0);
    } else {
        out->chi2 = 0.0;
        out->p_value = 1.0;
    }
    return LS_OK;
}
