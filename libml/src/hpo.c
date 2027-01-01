/* Hyperparameter search: grid, random, GP Bayesian optimisation.
 * See include/libml.h. Objective is maximised. */
#include "libml.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int valid_common(MlObjectiveFn fn, int dim,
                        const double *best_params, const double *best_score){
    return fn && dim > 0 && best_params && best_score;
}
static int valid_box(const double *lo, const double *hi, int dim){
    if (!lo || !hi) return 0;
    for (int j = 0; j < dim; j++)
        if (!(lo[j] <= hi[j])) return 0; /* also rejects NaN bounds */
    return 1;
}
/* NaN scores never win. Returns 1 if score beats incumbent. */
static int beats(double score, double best){ return !isnan(score) && score > best; }

/* ================= Grid search ================= */
int ml_grid_search(MlObjectiveFn fn, void *ctx,
                   const double *grid_values, int dim, int values_per_dim,
                   double *best_params, double *best_score){
    if (!valid_common(fn, dim, best_params, best_score)) return -1;
    if (!grid_values || values_per_dim <= 0) return -1;
    /* Total combinations, with overflow / sanity cap. */
    double total_d = 1.0;
    for (int j = 0; j < dim; j++) total_d *= values_per_dim;
    if (!(total_d <= 1e8)) return -1;
    long long total = (long long)(total_d + 0.5);

    double *params = malloc((size_t)dim * sizeof(double));
    int *idx = calloc((size_t)dim, sizeof(int));
    if (!params || !idx){ free(params); free(idx); return -1; }

    double best = -INFINITY;
    for (int j = 0; j < dim; j++) best_params[j] = grid_values[0];
    for (long long t = 0; t < total; t++){
        for (int j = 0; j < dim; j++) params[j] = grid_values[idx[j]];
        double s = fn(params, dim, ctx);
        if (beats(s, best)){
            best = s;
            memcpy(best_params, params, (size_t)dim * sizeof(double));
        }
        /* Odometer increment, last dimension fastest. */
        for (int j = dim - 1; j >= 0; j--){
            if (++idx[j] < values_per_dim) break;
            idx[j] = 0;
        }
    }
    *best_score = best;
    free(params); free(idx);
    return 0;
}

/* ================= Random search ================= */
int ml_random_search(MlObjectiveFn fn, void *ctx,
                     const double *lo, const double *hi, int dim, int n_iter,
                     MlRng *rng, double *best_params, double *best_score){
    if (!valid_common(fn, dim, best_params, best_score)) return -1;
    if (!valid_box(lo, hi, dim) || n_iter <= 0 || !rng) return -1;
    double *params = malloc((size_t)dim * sizeof(double));
    if (!params) return -1;
    double best = -INFINITY;
    memcpy(best_params, lo, (size_t)dim * sizeof(double));
    for (int t = 0; t < n_iter; t++){
        for (int j = 0; j < dim; j++)
            params[j] = lo[j] + ml_rng_uniform(rng) * (hi[j] - lo[j]);
        double s = fn(params, dim, ctx);
        if (beats(s, best)){
            best = s;
            memcpy(best_params, params, (size_t)dim * sizeof(double));
        }
    }
    *best_score = best;
    free(params);
    return 0;
}

/* ================= GP Bayesian optimisation ================= */
/* GP on unit cube, y standardised. Isotropic RBF, signal var 1,
 * noise var 1e-6 (+ escalating jitter if Cholesky fails).
 * Lengthscale picked per round by max marginal likelihood over a grid. */

#define GP_NOISE 1e-6
#define GP_XI 0.01

typedef struct {
    const double *X;   /* n x dim, unit cube */
    int n, dim;
    double lengthscale;
    double *L;         /* Cholesky factor, n x n lower */
    double *alpha;     /* K^{-1} y_std */
    double best_std;   /* best standardised observed y */
    double *kbuf, *vbuf; /* scratch, length n */
} Gp;

/* Cholesky factorisation in place (lower). Returns 0 ok, -1 not PD. */
static int cholesky(double *A, int n){
    for (int i = 0; i < n; i++){
        for (int j = 0; j <= i; j++){
            double s = A[(size_t)i*n+j];
            for (int k = 0; k < j; k++) s -= A[(size_t)i*n+k] * A[(size_t)j*n+k];
            if (i == j){
                if (!(s > 0)) return -1;
                A[(size_t)i*n+j] = sqrt(s);
            } else {
                A[(size_t)i*n+j] = s / A[(size_t)j*n+j];
            }
        }
        for (int j = i + 1; j < n; j++) A[(size_t)i*n+j] = 0.0;
    }
    return 0;
}
/* Solve L z = b in place (L lower triangular). */
static void forward_solve(const double *L, double *b, int n){
    for (int i = 0; i < n; i++){
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[(size_t)i*n+k] * b[k];
        b[i] = s / L[(size_t)i*n+i];
    }
}
/* Solve L^T z = b in place. */
static void back_solve(const double *L, double *b, int n){
    for (int i = n - 1; i >= 0; i--){
        double s = b[i];
        for (int k = i + 1; k < n; k++) s -= L[(size_t)k*n+i] * b[k];
        b[i] = s / L[(size_t)i*n+i];
    }
}

static double rbf(const double *a, const double *b, int dim, double ls){
    double d2 = 0;
    for (int j = 0; j < dim; j++){ double e = a[j] - b[j]; d2 += e*e; }
    return exp(-d2 / (2.0 * ls * ls));
}

/* Build K for lengthscale ls, factorise (jitter escalation), solve alpha.
 * L_out (n x n) and alpha_out (n) caller-allocated.
 * Returns log marginal likelihood, or -inf on failure. */
static double gp_fit_ls(const double *X, const double *y_std, int n, int dim,
                        double ls, double *L_out, double *alpha_out){
    static const double jitters[] = {0.0, 1e-10, 1e-8, 1e-6, 1e-4};
    for (size_t ji = 0; ji < sizeof jitters / sizeof *jitters; ji++){
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                L_out[(size_t)i*n+j] = rbf(X + (size_t)i*dim, X + (size_t)j*dim, dim, ls)
                    + (i == j ? GP_NOISE + jitters[ji] : 0.0);
        if (cholesky(L_out, n) != 0) continue;
        memcpy(alpha_out, y_std, (size_t)n * sizeof(double));
        forward_solve(L_out, alpha_out, n);
        back_solve(L_out, alpha_out, n);
        double yta = 0, logdet = 0;
        for (int i = 0; i < n; i++){
            yta += y_std[i] * alpha_out[i];
            logdet += log(L_out[(size_t)i*n+i]);
        }
        return -0.5 * yta - logdet - 0.5 * n * log(2.0 * M_PI);
    }
    return -INFINITY;
}

static double norm_pdf(double z){ return exp(-0.5*z*z) / sqrt(2.0 * M_PI); }
static double norm_cdf(double z){ return 0.5 * (1.0 + erf(z / sqrt(2.0))); }

/* Expected improvement (maximisation) at unit-cube point x. */
static double gp_ei(Gp *gp, const double *x){
    int n = gp->n;
    for (int i = 0; i < n; i++)
        gp->kbuf[i] = rbf(x, gp->X + (size_t)i*gp->dim, gp->dim, gp->lengthscale);
    double mu = 0;
    for (int i = 0; i < n; i++) mu += gp->kbuf[i] * gp->alpha[i];
    memcpy(gp->vbuf, gp->kbuf, (size_t)n * sizeof(double));
    forward_solve(gp->L, gp->vbuf, n);
    double var = 1.0;
    for (int i = 0; i < n; i++) var -= gp->vbuf[i] * gp->vbuf[i];
    if (var < 0) var = 0;
    double sigma = sqrt(var);
    double imp = mu - gp->best_std - GP_XI;
    if (sigma < 1e-12) return imp > 0 ? imp : 0.0;
    double z = imp / sigma;
    return imp * norm_cdf(z) + sigma * norm_pdf(z);
}

static double clip01(double v){ return v < 0 ? 0 : (v > 1 ? 1 : v); }

int ml_bayes_opt(MlObjectiveFn fn, void *ctx,
                 const double *lo, const double *hi, int dim,
                 int n_init, int n_iter, MlRng *rng,
                 double *best_params, double *best_score){
    if (!valid_common(fn, dim, best_params, best_score)) return -1;
    if (!valid_box(lo, hi, dim) || n_iter < 0 || !rng) return -1;
    if (dim > 32) return -1;
    if (n_init < 2) n_init = 2;
    int n_total = n_init + n_iter;

    double *X = malloc((size_t)n_total * dim * sizeof(double)); /* unit cube */
    double *y = malloc((size_t)n_total * sizeof(double));
    double *params = malloc((size_t)dim * sizeof(double));
    int *perm = malloc((size_t)n_init * sizeof(int));
    if (!X || !y || !params || !perm){
        free(X); free(y); free(params); free(perm); return -1;
    }

    /* Latin hypercube initial design. */
    for (int j = 0; j < dim; j++){
        for (int i = 0; i < n_init; i++) perm[i] = i;
        for (int i = n_init - 1; i > 0; i--){
            int k = ml_rng_int(rng, i + 1);
            int tmp = perm[i]; perm[i] = perm[k]; perm[k] = tmp;
        }
        for (int i = 0; i < n_init; i++)
            X[(size_t)i*dim+j] = (perm[i] + ml_rng_uniform(rng)) / n_init;
    }
    free(perm);

    int n = 0;
    double best = -INFINITY;
    int best_i = -1;
    /* Evaluate unit-cube point, record, update incumbent. */
    #define EVAL_AT(idx) do { \
        for (int j = 0; j < dim; j++) \
            params[j] = lo[j] + X[(size_t)(idx)*dim+j] * (hi[j] - lo[j]); \
        y[idx] = fn(params, dim, ctx); \
        if (beats(y[idx], best)){ best = y[idx]; best_i = (idx); } \
    } while (0)

    for (int i = 0; i < n_init; i++){ EVAL_AT(i); n++; }
    if (best_i < 0){ /* all-NaN initial design */
        free(X); free(y); free(params); return -1;
    }

    /* Scratch for GP rounds, sized for the largest n. */
    double *y_std = malloc((size_t)n_total * sizeof(double));
    double *L = malloc((size_t)n_total * n_total * sizeof(double));
    double *L_try = malloc((size_t)n_total * n_total * sizeof(double));
    double *alpha = malloc((size_t)n_total * sizeof(double));
    double *alpha_try = malloc((size_t)n_total * sizeof(double));
    double *cand = malloc((size_t)dim * sizeof(double));
    double *cand_best = malloc((size_t)dim * sizeof(double));
    double *kbuf = malloc((size_t)n_total * sizeof(double));
    double *vbuf = malloc((size_t)n_total * sizeof(double));
    if (!y_std || !L || !L_try || !alpha || !alpha_try ||
        !cand || !cand_best || !kbuf || !vbuf){
        free(y_std); free(L); free(L_try); free(alpha); free(alpha_try);
        free(cand); free(cand_best); free(kbuf); free(vbuf);
        free(X); free(y); free(params); return -1;
    }

    static const double ls_grid[] = {0.03, 0.06, 0.10, 0.17, 0.30, 0.50, 0.85, 1.40};
    const int n_ls = (int)(sizeof ls_grid / sizeof *ls_grid);
    int rc = 0;

    for (int round = 0; round < n_iter; round++){
        /* Standardise y; NaN observations become (worst finite - 1 raw
         * scale unit) so the GP learns to avoid that region. */
        double y_min = INFINITY, mean = 0;
        int cnt = 0;
        for (int i = 0; i < n; i++)
            if (!isnan(y[i])){ if (y[i] < y_min) y_min = y[i]; mean += y[i]; cnt++; }
        if (cnt == 0){ rc = -1; break; } /* cannot happen: init had a finite */
        mean /= cnt;
        double var = 0;
        for (int i = 0; i < n; i++)
            if (!isnan(y[i])){ double e = y[i] - mean; var += e*e; }
        double sd = sqrt(var / cnt);
        if (!(sd > 0)) sd = 1.0;
        double best_std = -INFINITY;
        for (int i = 0; i < n; i++){
            double v = isnan(y[i]) ? (y_min - sd) : y[i];
            y_std[i] = (v - mean) / sd;
            if (y_std[i] > best_std) best_std = y_std[i];
        }

        /* Lengthscale by max marginal likelihood. */
        double best_ll = -INFINITY, best_ls = ls_grid[0];
        for (int li = 0; li < n_ls; li++){
            double ll = gp_fit_ls(X, y_std, n, dim, ls_grid[li], L_try, alpha_try);
            if (ll > best_ll){
                best_ll = ll; best_ls = ls_grid[li];
                memcpy(L, L_try, (size_t)n * n * sizeof(double));
                memcpy(alpha, alpha_try, (size_t)n * sizeof(double));
            }
        }
        if (best_ll == -INFINITY){ rc = -1; break; }

        Gp gp = { X, n, dim, best_ls, L, alpha, best_std, kbuf, vbuf };

        /* Maximise EI: random candidates (3/4 uniform, 1/4 local around
         * incumbent), then pattern-search refinement of the winner. */
        int n_cand = 2048 + 1024 * dim;
        double best_ei = -INFINITY;
        for (int c = 0; c < n_cand; c++){
            if (c % 4 == 3 && best_i >= 0){
                for (int j = 0; j < dim; j++)
                    cand[j] = clip01(X[(size_t)best_i*dim+j]
                                     + 0.15 * ml_rng_normal(rng));
            } else {
                for (int j = 0; j < dim; j++) cand[j] = ml_rng_uniform(rng);
            }
            double ei = gp_ei(&gp, cand);
            if (ei > best_ei){
                best_ei = ei;
                memcpy(cand_best, cand, (size_t)dim * sizeof(double));
            }
        }
        double step = 0.2;
        while (step > 1e-4){
            int improved = 0;
            for (int j = 0; j < dim; j++){
                for (int sgn = -1; sgn <= 1; sgn += 2){
                    memcpy(cand, cand_best, (size_t)dim * sizeof(double));
                    cand[j] = clip01(cand[j] + sgn * step);
                    double ei = gp_ei(&gp, cand);
                    if (ei > best_ei){
                        best_ei = ei;
                        memcpy(cand_best, cand, (size_t)dim * sizeof(double));
                        improved = 1;
                    }
                }
            }
            if (!improved) step *= 0.5;
        }

        memcpy(X + (size_t)n*dim, cand_best, (size_t)dim * sizeof(double));
        EVAL_AT(n);
        n++;
    }
    #undef EVAL_AT

    if (rc == 0){
        for (int j = 0; j < dim; j++)
            best_params[j] = lo[j] + X[(size_t)best_i*dim+j] * (hi[j] - lo[j]);
        *best_score = best;
    }
    free(y_std); free(L); free(L_try); free(alpha); free(alpha_try);
    free(cand); free(cand_best); free(kbuf); free(vbuf);
    free(X); free(y); free(params);
    return rc;
}
