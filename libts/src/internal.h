#ifndef TS_INTERNAL_H
#define TS_INTERNAL_H

/* Nelder-Mead minimisation. x is in/out (start -> optimum), step[i] is
 * the initial simplex offset in dimension i. Returns f(optimum).
 * max_iter bounds function evaluations roughly (iterations). */
double ts_nelder_mead(double (*f)(const double *x, int dim, void *ctx),
                      double *x, const double *step, int dim,
                      int max_iter, void *ctx);

/* Smallest root modulus of polynomial c[0] + c[1] z + ... + c[d] z^d
 * via Durand-Kerner. Returns 1e30 for d = 0. Used only as a
 * stationarity/invertibility penalty, so moderate accuracy suffices. */
double ts_poly_min_root_modulus(const double *c, int d);

#endif
