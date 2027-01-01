/*
 * Kaplan-Meier estimator with Greenwood variance and log-log CI.
 *
 * At each distinct event time t with r at risk and d events:
 *   S(t) = S(t-) * (1 - d/r)
 *   Greenwood: Var(S(t)) = S(t)^2 * sum_{s<=t} d_s / (r_s (r_s - d_s))
 *   log-log CI: theta = log(-log S), se(theta) = sqrt(sum) / |log S|,
 *   CI = [exp(-exp(theta + z se)), exp(-exp(theta - z se))].
 * Subjects censored exactly at t are still counted at risk at t
 * (censoring is assumed to occur just after t), the usual convention.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

void km_free(km_result *r)
{
    if (r == NULL)
        return;
    free(r->time);
    free(r->survival);
    free(r->variance);
    free(r->std_err);
    free(r->ci_lower);
    free(r->ci_upper);
    free(r->n_risk);
    free(r->n_event);
    free(r->n_censored);
    memset(r, 0, sizeof(*r));
}

ls_status km_fit(const double *times, const int *events, int n,
                 double conf_level, km_result *out)
{
    if (out == NULL)
        return LS_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    if (!(conf_level > 0.0 && conf_level < 1.0))
        return LS_ERR_INVALID;
    int n_events = 0;
    ls_status st = ls_validate(times, events, n, 0, &n_events);
    if (st != LS_OK)
        return st;
    if (n_events == 0)
        return LS_ERR_NO_EVENTS;

    int *idx = ls_sorted_indices(times, n);
    if (idx == NULL)
        return LS_ERR_NOMEM;

    /* Count distinct event times first so arrays are exact-sized. */
    int n_times = 0;
    for (int i = 0; i < n;) {
        int j = i;
        int d = 0;
        while (j < n && times[idx[j]] == times[idx[i]]) {
            if (events[idx[j]] != 0)
                d++;
            j++;
        }
        if (d > 0)
            n_times++;
        i = j;
    }

    out->time = malloc((size_t)n_times * sizeof(double));
    out->survival = malloc((size_t)n_times * sizeof(double));
    out->variance = malloc((size_t)n_times * sizeof(double));
    out->std_err = malloc((size_t)n_times * sizeof(double));
    out->ci_lower = malloc((size_t)n_times * sizeof(double));
    out->ci_upper = malloc((size_t)n_times * sizeof(double));
    out->n_risk = malloc((size_t)n_times * sizeof(int));
    out->n_event = malloc((size_t)n_times * sizeof(int));
    out->n_censored = malloc((size_t)n_times * sizeof(int));
    if (out->time == NULL || out->survival == NULL ||
        out->variance == NULL || out->std_err == NULL ||
        out->ci_lower == NULL || out->ci_upper == NULL ||
        out->n_risk == NULL || out->n_event == NULL ||
        out->n_censored == NULL) {
        free(idx);
        km_free(out);
        return LS_ERR_NOMEM;
    }

    const double z = ls_norm_quantile(0.5 + 0.5 * conf_level);
    double surv = 1.0;
    double greenwood_sum = 0.0;
    int k = 0;
    for (int i = 0; i < n;) {
        int j = i;
        int d = 0, cens = 0;
        while (j < n && times[idx[j]] == times[idx[i]]) {
            if (events[idx[j]] != 0)
                d++;
            else
                cens++;
            j++;
        }
        if (d > 0) {
            int r = n - i; /* everyone with time >= t */
            surv *= 1.0 - (double)d / (double)r;
            if (r > d)
                greenwood_sum += (double)d / ((double)r * (double)(r - d));
            /* If r == d then S hits 0; the Greenwood term is undefined
             * (division by zero) and the variance is taken as 0 at S=0,
             * matching the degenerate CI below. */
            double var = surv * surv * greenwood_sum;
            out->time[k] = times[idx[i]];
            out->survival[k] = surv;
            out->variance[k] = var;
            out->std_err[k] = sqrt(var);
            if (surv > 0.0 && surv < 1.0) {
                double theta = log(-log(surv));
                double se_theta = sqrt(greenwood_sum) / fabs(log(surv));
                out->ci_lower[k] = exp(-exp(theta + z * se_theta));
                out->ci_upper[k] = exp(-exp(theta - z * se_theta));
            } else {
                out->ci_lower[k] = surv;
                out->ci_upper[k] = surv;
            }
            out->n_risk[k] = r;
            out->n_event[k] = d;
            out->n_censored[k] = cens;
            k++;
        }
        i = j;
    }
    free(idx);

    out->n = n;
    out->n_events = n_events;
    out->n_times = n_times;
    out->conf_level = conf_level;
    return LS_OK;
}

double km_survival_at(const km_result *r, double t)
{
    if (r == NULL || r->n_times == 0)
        return NAN;
    double s = 1.0;
    for (int k = 0; k < r->n_times && r->time[k] <= t; k++)
        s = r->survival[k];
    return s;
}

double km_restricted_mean(const km_result *r, double tau)
{
    if (r == NULL || r->n_times == 0 || !(tau > 0.0))
        return NAN;
    double area = 0.0;
    double prev_t = 0.0;
    double prev_s = 1.0;
    for (int k = 0; k < r->n_times; k++) {
        if (r->time[k] >= tau)
            break;
        area += prev_s * (r->time[k] - prev_t);
        prev_t = r->time[k];
        prev_s = r->survival[k];
    }
    area += prev_s * (tau - prev_t);
    return area;
}

double km_median(const km_result *r)
{
    if (r == NULL)
        return NAN;
    for (int k = 0; k < r->n_times; k++) {
        if (r->survival[k] <= 0.5)
            return r->time[k];
    }
    return NAN;
}
