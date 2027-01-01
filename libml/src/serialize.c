/* Parameter serialization, format "LML1" version 1 (see libml.h).
 * Native byte order, raw doubles: simple and exact (round-trip is
 * bit-identical), but not portable across endianness.
 * Load is all-or-nothing: the entire file is read into temporary
 * buffers and validated (magic, version, count, every ndim/shape,
 * no truncation, no trailing bytes) before any param is touched. */
#include "libml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

extern double *ml_param_data(MlTensor*);   /* internal, tensor.c */

/* No public ndim getter: ml_param tensors are calloc'd, so shape
 * entries past ndim are 0 and every real dim is >= 1. Recover ndim
 * as one past the last nonzero dim, then verify the product. */
static int param_ndim(MlTensor *p, int *shape_out){
    int ndim = 0;
    for (int i = 0; i < ML_MAX_DIMS; i++){
        int d = ml_dim(p, i);
        if (d < 0) return -1;
        if (d > 0) ndim = i+1;
        shape_out[i] = d;
    }
    if (ndim == 0) return -1;
    long prod = 1;
    for (int i = 0; i < ndim; i++){
        if (shape_out[i] <= 0) return -1;
        prod *= shape_out[i];
    }
    if (prod != ml_numel(p)) return -1;
    return ndim;
}

static int write_exact(FILE *f, const void *buf, size_t n){
    return fwrite(buf, 1, n, f) == n ? 0 : -1;
}
static int read_exact(FILE *f, void *buf, size_t n){
    return fread(buf, 1, n, f) == n ? 0 : -1;
}

int ml_params_save(const char *path, MlTensor **params, int n_params){
    if (!path || n_params < 0 || (n_params > 0 && !params)) return -1;
    /* validate shapes before creating/truncating the file */
    int (*shapes)[ML_MAX_DIMS] = malloc((n_params ? n_params : 1)*sizeof *shapes);
    int *ndims = malloc((n_params ? n_params : 1)*sizeof(int));
    if (!shapes || !ndims){ free(shapes); free(ndims); return -1; }
    for (int i = 0; i < n_params; i++){
        if (!params[i] || (ndims[i] = param_ndim(params[i], shapes[i])) < 0){
            free(shapes); free(ndims); return -1;
        }
    }
    FILE *f = fopen(path, "wb");
    if (!f){ free(shapes); free(ndims); return -1; }
    int rc = 0;
    uint32_t version = 1;
    int32_t n32 = n_params;
    rc |= write_exact(f, "LML1", 4);
    rc |= write_exact(f, &version, sizeof version);
    rc |= write_exact(f, &n32, sizeof n32);
    for (int i = 0; i < n_params && rc == 0; i++){
        int32_t nd = ndims[i];
        rc |= write_exact(f, &nd, sizeof nd);
        for (int j = 0; j < ndims[i] && rc == 0; j++){
            int32_t d = shapes[i][j];
            rc |= write_exact(f, &d, sizeof d);
        }
        if (rc == 0)
            rc |= write_exact(f, ml_data(params[i]),
                              (size_t)ml_numel(params[i])*sizeof(double));
    }
    if (fclose(f) != 0) rc = -1;
    free(shapes); free(ndims);
    return rc;
}

int ml_params_load(const char *path, MlTensor **params, int n_params){
    if (!path || n_params < 0 || (n_params > 0 && !params)) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    double **bufs = calloc(n_params ? n_params : 1, sizeof(double*));
    if (!bufs){ fclose(f); return -1; }
    int rc = -1;
    char magic[4];
    uint32_t version; int32_t n32;
    if (read_exact(f, magic, 4) != 0 || memcmp(magic, "LML1", 4) != 0) goto done;
    if (read_exact(f, &version, sizeof version) != 0 || version != 1) goto done;
    if (read_exact(f, &n32, sizeof n32) != 0 || n32 != n_params) goto done;
    for (int i = 0; i < n_params; i++){
        if (!params[i]) goto done;
        int want_shape[ML_MAX_DIMS];
        int want_ndim = param_ndim(params[i], want_shape);
        if (want_ndim < 0) goto done;
        int32_t nd;
        if (read_exact(f, &nd, sizeof nd) != 0) goto done;
        if (nd != want_ndim) goto done;      /* also bounds nd to 1..4 */
        for (int j = 0; j < nd; j++){
            int32_t d;
            if (read_exact(f, &d, sizeof d) != 0) goto done;
            if (d != want_shape[j]) goto done;
        }
        bufs[i] = malloc((size_t)ml_numel(params[i])*sizeof(double));
        if (!bufs[i]) goto done;
        if (read_exact(f, bufs[i],
                       (size_t)ml_numel(params[i])*sizeof(double)) != 0)
            goto done;
    }
    if (fgetc(f) != EOF) goto done;          /* trailing garbage */
    /* everything validated: only now write into the params */
    for (int i = 0; i < n_params; i++)
        memcpy(ml_param_data(params[i]), bufs[i],
               (size_t)ml_numel(params[i])*sizeof(double));
    rc = 0;
done:
    for (int i = 0; i < n_params; i++) free(bufs[i]);
    free(bufs);
    fclose(f);
    return rc;
}
