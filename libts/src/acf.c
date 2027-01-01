#include "ts.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int ts_acf(const double *y, int n, int max_lag, double *acf_out,
           double *acvf_out)
{
    if (!y || !acf_out || n < 2 || max_lag < 0 || max_lag >= n) return -1;
    double mu = ts_mean(y, n);
    double c0 = 0.0;
    for (int t = 0; t < n; t++) { double d = y[t] - mu; c0 += d * d; }
    c0 /= n;
    if (c0 <= 0.0) return -2;
    for (int k = 0; k <= max_lag; k++) {
        double s = 0.0;
        for (int t = k; t < n; t++) s += (y[t] - mu) * (y[t-k] - mu);
        double ck = s / n;               /* biased divisor, by design */
        acf_out[k] = ck / c0;
        if (acvf_out) acvf_out[k] = ck;
    }
    return 0;
}

int ts_pacf(const double *y, int n, int max_lag, double *pacf_out)
{
    if (!y || !pacf_out || n < 2 || max_lag < 0 || max_lag >= n) return -1;
    double *r = malloc(sizeof(double) * (max_lag + 1));
    double *phi = calloc((size_t)(max_lag + 1), sizeof(double));
    double *prev = calloc((size_t)(max_lag + 1), sizeof(double));
    if (!r || !phi || !prev) { free(r); free(phi); free(prev); return -2; }
    if (ts_acf(y, n, max_lag, r, NULL) != 0) {
        free(r); free(phi); free(prev); return -2;
    }
    pacf_out[0] = 1.0;
    if (max_lag >= 1) {
        /* Durbin-Levinson recursion */
        phi[1] = r[1];
        pacf_out[1] = phi[1];
        double v = 1.0 - r[1] * r[1];
        for (int k = 2; k <= max_lag; k++) {
            memcpy(prev, phi, sizeof(double) * (max_lag + 1));
            double num = r[k];
            for (int j = 1; j < k; j++) num -= prev[j] * r[k-j];
            double phikk = (v > 1e-14) ? num / v : 0.0;
            phi[k] = phikk;
            for (int j = 1; j < k; j++)
                phi[j] = prev[j] - phikk * prev[k-j];
            pacf_out[k] = phikk;
            v *= (1.0 - phikk * phikk);
            if (v < 0.0) v = 0.0;
        }
    }
    free(r); free(phi); free(prev);
    return 0;
}
