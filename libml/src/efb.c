/* efb.c - exclusive feature bundling (LightGBM EFB). See libml.h.
 *
 * Greedy graph-colouring style bundling: sparse features sorted by
 * nonzero count descending, each joins the first bundle whose
 * conflict rate with it stays within tolerance, else starts a new
 * bundle. Conflict of feature j with bundle B = fraction of rows
 * where j and at least one member of B are both nonzero. Dense
 * features (nonzero fraction > 1/2), excluded features, and
 * all-zero features are passthrough singletons.
 */
#include "model_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int j, nnz; } FeatCount;
static int cmp_featcount_desc(const void *a, const void *b) {
    const FeatCount *x = a, *y = b;
    if (x->nnz != y->nnz) return y->nnz - x->nnz;
    return x->j - y->j;
}

MlEfb *ml_efb_fit_excl(const double *X, int n, int d,
                       double max_conflict_rate, const int *exclude) {
    if (!X || n <= 0 || d <= 0) return NULL;
    if (max_conflict_rate < 0) max_conflict_rate = 0;
    MlEfb *e = calloc(1, sizeof(MlEfb));
    if (!e) return NULL;
    e->d = d;
    e->bundle_of = malloc((size_t)d * sizeof(int));
    e->passthrough = malloc((size_t)d * sizeof(int));
    e->offset = calloc((size_t)d, sizeof(double));
    e->vmin = calloc((size_t)d, sizeof(double));
    e->vmax = calloc((size_t)d, sizeof(double));
    int *nnz = calloc((size_t)d, sizeof(int));
    int *candidate = calloc((size_t)d, sizeof(int));
    /* bundle state during greedy assignment */
    int *bundle_members = malloc((size_t)d * sizeof(int)); /* count */
    char *bundle_nonzero = NULL;  /* n_bundles_cap x n row flags */
    FeatCount *order = malloc((size_t)d * sizeof(FeatCount));
    if (!e->bundle_of || !e->passthrough || !e->offset || !e->vmin ||
        !e->vmax || !nnz || !candidate || !bundle_members || !order)
        goto oom;
    bundle_nonzero = calloc((size_t)d * (size_t)n, 1);
    if (!bundle_nonzero) goto oom;

    for (int j = 0; j < d; j++) {
        double lo = 0, hi = 0;
        int seen = 0;
        for (int i = 0; i < n; i++) {
            double v = X[(size_t)i * d + j];
            if (v != 0.0 && !isnan(v)) {
                nnz[j]++;
                if (!seen || v < lo) lo = v;
                if (!seen || v > hi) hi = v;
                seen = 1;
            }
        }
        e->vmin[j] = lo; e->vmax[j] = hi;
        candidate[j] = !(exclude && exclude[j]) && nnz[j] > 0 &&
                       nnz[j] * 2 <= n;
        e->bundle_of[j] = -1;
        e->passthrough[j] = 1;
        order[j].j = j; order[j].nnz = nnz[j];
    }
    qsort(order, (size_t)d, sizeof(FeatCount), cmp_featcount_desc);

    int n_bundles = 0;
    /* candidates first (greedy bundling), then passthrough singletons
     * in feature order so bundle indices are deterministic */
    for (int t = 0; t < d; t++) {
        int j = order[t].j;
        if (!candidate[j]) continue;
        int placed = -1;
        for (int b = 0; b < n_bundles; b++) {
            if (bundle_members[b] == 0) continue; /* passthrough slot */
            int conflicts = 0;
            const char *flags = &bundle_nonzero[(size_t)b * n];
            for (int i = 0; i < n; i++) {
                double v = X[(size_t)i * d + j];
                if (v != 0.0 && !isnan(v) && flags[i]) conflicts++;
            }
            if ((double)conflicts / n <= max_conflict_rate) {
                placed = b;
                break;
            }
        }
        if (placed < 0) {
            placed = n_bundles++;
            bundle_members[placed] = 0;
        }
        e->bundle_of[j] = placed;
        e->offset[j] = bundle_members[placed]; /* unit interval slot */
        bundle_members[placed]++;
        char *flags = &bundle_nonzero[(size_t)placed * n];
        for (int i = 0; i < n; i++) {
            double v = X[(size_t)i * d + j];
            if (v != 0.0 && !isnan(v)) flags[i] = 1;
        }
    }
    for (int j = 0; j < d; j++) {
        if (e->bundle_of[j] >= 0) continue;
        e->bundle_of[j] = n_bundles;
        bundle_members[n_bundles] = 1;
        n_bundles++;
    }
    e->n_bundles = n_bundles;
    e->bundle_size = malloc((size_t)n_bundles * sizeof(int));
    if (!e->bundle_size) goto oom;
    memcpy(e->bundle_size, bundle_members, (size_t)n_bundles * sizeof(int));
    for (int j = 0; j < d; j++)
        e->passthrough[j] =
            !(candidate[j] && e->bundle_size[e->bundle_of[j]] > 1);

    free(nnz); free(candidate); free(bundle_members);
    free(bundle_nonzero); free(order);
    return e;
oom:
    free(nnz); free(candidate); free(bundle_members);
    free(bundle_nonzero); free(order);
    ml_efb_free(e);
    return NULL;
}

MlEfb *ml_efb_fit(const double *X, int n, int d,
                  double max_conflict_rate) {
    return ml_efb_fit_excl(X, n, d, max_conflict_rate, NULL);
}

void ml_efb_transform(const MlEfb *e, const double *X, int n, double *out) {
    if (!e || !X || !out || n <= 0) return;
    int d = e->d, nb = e->n_bundles;
    char *state = malloc((size_t)nb); /* 0 empty, 1 value, 2 NaN */
    if (!state) return;
    for (int i = 0; i < n; i++) {
        double *row = &out[(size_t)i * nb];
        for (int b = 0; b < nb; b++) { row[b] = 0.0; state[b] = 0; }
        for (int j = 0; j < d; j++) {
            double v = X[(size_t)i * d + j];
            int b = e->bundle_of[j];
            if (e->passthrough[j]) { row[b] = v; state[b] = 1; continue; }
            if (isnan(v)) {
                if (state[b] == 0) { row[b] = NAN; state[b] = 2; }
                continue;
            }
            if (v == 0.0) continue;
            if (state[b] == 1) continue; /* conflict: lowest index wins */
            double lo = e->vmin[j], hi = e->vmax[j];
            double t = hi > lo ? (v - lo) / (hi - lo) : 0.5;
            if (t < 0) t = 0;
            if (t > 1) t = 1;
            row[b] = e->offset[j] + 0.001 + 0.998 * t;
            state[b] = 1;
        }
    }
    free(state);
}

int ml_efb_n_bundles(const MlEfb *e) { return e ? e->n_bundles : 0; }
int ml_efb_bundle_of(const MlEfb *e, int j) {
    if (!e || j < 0 || j >= e->d) return -1;
    return e->bundle_of[j];
}
void ml_efb_free(MlEfb *e) {
    if (!e) return;
    free(e->bundle_of); free(e->bundle_size); free(e->passthrough);
    free(e->offset); free(e->vmin); free(e->vmax);
    free(e);
}
