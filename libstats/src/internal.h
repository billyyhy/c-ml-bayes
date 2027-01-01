/* Internal helpers shared across libstats translation units. */
#ifndef LIBSTATS_INTERNAL_H
#define LIBSTATS_INTERNAL_H

#include "libstats.h"

/* Validate times/events arrays. require_positive: times must be > 0
 * (parametric fits); otherwise >= 0. Returns LS_OK or LS_ERR_INVALID,
 * and (if n_events_out != NULL) the number of observed events. */
ls_status ls_validate(const double *times, const int *events, int n,
                      int require_positive, int *n_events_out);

/* Indices of subjects sorted by time ascending (malloc'd, caller frees).
 * Ties keep original order (stable enough for our uses: risk sets and
 * event sets are computed by scanning equal times as a block).
 * Returns NULL on allocation failure. */
int *ls_sorted_indices(const double *times, int n);

/* Solve A x = b for symmetric positive definite-ish A (p x p row-major)
 * by Gaussian elimination with partial pivoting. A and b are copied,
 * not modified. Returns LS_OK or LS_ERR_SINGULAR. */
ls_status ls_solve(const double *A, const double *b, int p, double *x);

/* Invert a p x p matrix (row-major) into inv_out (row-major).
 * Returns LS_OK or LS_ERR_SINGULAR. */
ls_status ls_invert(const double *A, int p, double *inv_out);

#endif /* LIBSTATS_INTERNAL_H */
