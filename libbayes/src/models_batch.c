/* Batch models: data copied once, logpost+gradient entirely in C.
 *
 * Why: NUTS through a Python callback pays a boundary crossing per
 * leapfrog step (benchmark: logistic n=2000,P=11, 89.1s, ESS/s=10, losing
 * to hand-written numpy HMC at 7.75s, ESS/s=35). Here the whole model
 * lives in C; Python only hands over y/X once and receives draws.
 *
 * Layout for the analytic families (logistic/Poisson/linear): X is
 * transposed once to Xt[P][n] (column j contiguous). Each logpost eval is
 *   eta   = sum_j beta_j * Xt[j]        (axpy over contiguous columns)
 *   resid = f(eta, y)                   (elementwise, vectorizable)
 *   grad  = Xt @ resid                  (one dot per column)
 * This file alone is compiled with -ffast-math -fno-math-errno (see
 * Makefile BATCH_CFLAGS) so the elementwise exp/log and the reductions
 * vectorize (libmvec). Measured accuracy vs the scalar models2.c logposts
 * is checked in tests/test_batch.c (scaled relative diff < 1e-9).
 * -ffast-math caveat: NaN/Inf inputs are not propagated per IEEE here;
 * the guards below keep eta/log_sigma in ranges where results stay finite
 * for finite theta, which is what NUTS needs.
 *
 * NegBin / robust-t / hier-logistic dispatch to the existing logposts on
 * copied data (numeric gradient for the first two, as before).
 */
#include "bayes.h"
#include "bayes_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

struct BayesBatchModel {
    BayesBatchFamily family;
    int n, P, G, dim;
    double prior_var;      /* beta prior variance (analytic families) */
    double *y;             /* n, copied */
    double *Xt;            /* P x n transposed X (analytic families) */
    double *eta, *resid;   /* n scratch (analytic families) */
    double lg_const;       /* Poisson: sum lgamma(y_i+1) */
    /* Dispatch families: copied data in the layout the old ctx expects. */
    double *Xrow;          /* n x P row-major copy */
    int *t_idx;            /* n, hier only */
    BayesGlm glm;          /* ctx for negbin / robust-t */
    BayesHierLogistic hier;/* ctx for hier-logistic */
};

static int is_dispatch(BayesBatchFamily f) {
    return f == BAYES_BATCH_NEGBIN || f == BAYES_BATCH_ROBUST_T ||
           f == BAYES_BATCH_HIER_LOGISTIC;
}

BayesBatchModel *bayes_batch_model_new(BayesBatchFamily family,
                                       const double *y, const double *X,
                                       const int *t_idx,
                                       int n, int P, int G,
                                       double prior_sd) {
    if (!y || !X || n <= 0 || P <= 0) return NULL;
    if (family < BAYES_BATCH_LOGISTIC || family > BAYES_BATCH_HIER_LOGISTIC)
        return NULL;
    if (prior_sd != prior_sd) return NULL;              /* NaN */
    if (prior_sd <= 0) prior_sd = 2.5;                  /* default, var 6.25 */
    if (is_dispatch(family) && prior_sd != 2.5) return NULL; /* see header */
    if (family == BAYES_BATCH_HIER_LOGISTIC) {
        if (!t_idx || G <= 0) return NULL;
        for (int i = 0; i < n; i++)
            if (t_idx[i] < 0 || t_idx[i] >= G) return NULL;
    }
    BayesBatchModel *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    m->family = family; m->n = n; m->P = P; m->G = G;
    m->prior_var = prior_sd * prior_sd;
    switch (family) {
    case BAYES_BATCH_LOGISTIC:
    case BAYES_BATCH_POISSON:    m->dim = P; break;
    case BAYES_BATCH_LINEAR:
    case BAYES_BATCH_NEGBIN:
    case BAYES_BATCH_ROBUST_T:   m->dim = P + 1; break;
    case BAYES_BATCH_HIER_LOGISTIC: m->dim = 2 + G + P; break;
    }
    m->y = malloc((size_t)n * sizeof(double));
    if (!m->y) goto fail;
    memcpy(m->y, y, (size_t)n * sizeof(double));

    if (is_dispatch(family)) {
        m->Xrow = malloc((size_t)n * P * sizeof(double));
        if (!m->Xrow) goto fail;
        memcpy(m->Xrow, X, (size_t)n * P * sizeof(double));
        m->glm = (BayesGlm){m->y, m->Xrow, n, P};
        if (family == BAYES_BATCH_HIER_LOGISTIC) {
            m->t_idx = malloc((size_t)n * sizeof(int));
            if (!m->t_idx) goto fail;
            memcpy(m->t_idx, t_idx, (size_t)n * sizeof(int));
            m->hier = (BayesHierLogistic){m->y, m->t_idx, m->Xrow, n, G, P};
        }
    } else {
        m->Xt = malloc((size_t)P * n * sizeof(double));
        m->eta = malloc((size_t)n * sizeof(double));
        m->resid = malloc((size_t)n * sizeof(double));
        if (!m->Xt || !m->eta || !m->resid) goto fail;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < P; j++)
                m->Xt[(size_t)j * n + i] = X[(size_t)i * P + j];
        if (family == BAYES_BATCH_POISSON) {
            double s = 0;
            for (int i = 0; i < n; i++) s += lgamma(y[i] + 1.0);
            m->lg_const = s;
        }
    }
    return m;
fail:
    bayes_batch_model_free(m);
    return NULL;
}

void bayes_batch_model_free(BayesBatchModel *m) {
    if (!m) return;
    free(m->y); free(m->Xt); free(m->eta); free(m->resid);
    free(m->Xrow); free(m->t_idx);
    free(m);
}

int bayes_batch_model_dim(const BayesBatchModel *m) { return m ? m->dim : -1; }

/* Blocked evaluation: process rows in blocks sized so the Xt block
 * (~32KB) plus eta/resid stay in L1 between the eta axpy pass and the
 * gradient dot pass. Unblocked, Xt (176KB at n=2000,P=11) is streamed
 * from L2 twice per eval and eta/resid traffic dominates the FMA count;
 * measured eta+grad alone was 7.3us of a 21.5us eval on this VM. */
static int block_rows(int P) {
    int b = 4096 / P;                 /* Xt block ~= 32KB */
    return b < 64 ? 64 : (b > 1024 ? 1024 : b);
}

/* Prior lp; grad[0..P) = prior gradient. */
static double prior_lp_grad(BayesBatchModel *m, const double *beta,
                            double *grad) {
    double lp = 0, inv_var = 1.0 / m->prior_var;
    for (int j = 0; j < m->P; j++) {
        lp -= 0.5 * beta[j] * beta[j] * inv_var;
        grad[j] = -beta[j] * inv_var;
    }
    return lp;
}

/* eta[i0..i1) = Xt^T beta over that row block (axpy per column). */
static void eta_block(BayesBatchModel *m, const double *beta, int i0, int i1) {
    int n = m->n;
    double *restrict eta = m->eta;
    for (int i = i0; i < i1; i++) eta[i] = 0.0;
    for (int j = 0; j < m->P; j++) {
        const double *restrict col = m->Xt + (size_t)j * n;
        double bj = beta[j];
        for (int i = i0; i < i1; i++) eta[i] += bj * col[i];
    }
}

/* grad[j] += Xt[j][i0..i1) . resid[i0..i1) */
static void grad_block(BayesBatchModel *m, double *grad, int i0, int i1) {
    int n = m->n;
    const double *restrict resid = m->resid;
    for (int j = 0; j < m->P; j++) {
        const double *restrict col = m->Xt + (size_t)j * n;
        double s = 0;
        for (int i = i0; i < i1; i++) s += col[i] * resid[i];
        grad[j] += s;
    }
}

static double logistic_logpost(BayesBatchModel *m, const double *th,
                               double *grad) {
    double lp = prior_lp_grad(m, th, grad);
    int n = m->n, B = block_rows(m->P);
    const double *restrict eta = m->eta, *restrict y = m->y;
    double *restrict resid = m->resid;
    double ll = 0;
    for (int i0 = 0; i0 < n; i0 += B) {
        int i1 = i0 + B < n ? i0 + B : n;
        eta_block(m, th, i0, i1);
        for (int i = i0; i < i1; i++) {
            double e = eta[i];
            /* One exp serves both log1pexp(e) and sigmoid(e):
             * t = exp(-|e|); log1pexp(e) = max(e,0) + log(1+t);
             * sigmoid(e) = e>=0 ? 1/(1+t) : t/(1+t). Stable for any e.
             * log(1+t) not log1p(t): t in (0,1] so the absolute error is
             * ~1e-16, and glibc libmvec has AVX2/AVX-512 vector log but
             * only an SSE2 vector log1p, which would scalarize the loop. */
            double t = exp(-fabs(e));
            double l1p = log(1.0 + t);
            ll += y[i] * e - (fmax(e, 0.0) + l1p);
            double p = (e >= 0 ? 1.0 : t) / (1.0 + t);
            resid[i] = y[i] - p;
        }
        grad_block(m, grad, i0, i1);
    }
    return lp + ll;
}

static double poisson_logpost(BayesBatchModel *m, const double *th,
                              double *grad) {
    double lp = prior_lp_grad(m, th, grad);
    int n = m->n, B = block_rows(m->P);
    const double *restrict eta = m->eta, *restrict y = m->y;
    double *restrict resid = m->resid;
    double ll = 0;
    for (int i0 = 0; i0 < n; i0 += B) {
        int i1 = i0 + B < n ? i0 + B : n;
        eta_block(m, th, i0, i1);
        for (int i = i0; i < i1; i++) {
            double e = fmin(eta[i], 50.0);  /* same clamp as models2.c */
            double mu = exp(e);
            ll += y[i] * e - mu;
            resid[i] = y[i] - mu;
        }
        grad_block(m, grad, i0, i1);
    }
    return lp + ll - m->lg_const;
}

static double linear_logpost(BayesBatchModel *m, const double *th,
                             double *grad) {
    int n = m->n, P = m->P;
    double log_sigma = th[P];
    if (!(log_sigma > -50.0 && log_sigma < 50.0)) {
        /* Unreachable for sane data/init; keep NUTS out of Inf/NaN land.
         * Gradient points back toward the prior mode. */
        for (int j = 0; j < P; j++) grad[j] = -th[j] / m->prior_var;
        grad[P] = -log_sigma / 4.0;
        return -1e100;
    }
    double lp = prior_lp_grad(m, th, grad);
    double inv_var = exp(-2.0 * log_sigma);        /* 1/sigma^2 */
    int B = block_rows(P);
    const double *restrict eta = m->eta, *restrict y = m->y;
    double *restrict resid = m->resid;
    double ss = 0;
    for (int i0 = 0; i0 < n; i0 += B) {
        int i1 = i0 + B < n ? i0 + B : n;
        eta_block(m, th, i0, i1);
        for (int i = i0; i < i1; i++) {
            double r = y[i] - eta[i];
            ss += r * r;
            resid[i] = r * inv_var;
        }
        grad_block(m, grad, i0, i1);
    }
    /* lp = prior_beta + [-n/2 log(2pi) - n log_sigma - ss/(2 sigma^2)]
     *      - log_sigma^2 / (2*2^2)          (log_sigma ~ N(0, 2^2)) */
    lp += -0.5 * n * log(2.0 * M_PI) - n * log_sigma
          - 0.5 * ss * inv_var - 0.125 * log_sigma * log_sigma;
    grad[P] = -n + ss * inv_var - 0.25 * log_sigma;
    return lp;
}

double bayes_batch_logpost(const double *theta, double *grad, void *ctx) {
    BayesBatchModel *m = ctx;
    switch (m->family) {
    case BAYES_BATCH_LOGISTIC: return logistic_logpost(m, theta, grad);
    case BAYES_BATCH_POISSON:  return poisson_logpost(m, theta, grad);
    case BAYES_BATCH_LINEAR:   return linear_logpost(m, theta, grad);
    case BAYES_BATCH_NEGBIN:
        return bayes_glm_negbin_logpost(theta, grad, &m->glm);
    case BAYES_BATCH_ROBUST_T:
        return bayes_robust_t_logpost(theta, grad, &m->glm);
    case BAYES_BATCH_HIER_LOGISTIC:
        return bayes_hier_logistic_logpost(theta, grad, &m->hier);
    }
    return -1e100; /* unreachable: family validated in _new */
}

/* Per-chain clone for parallel chains: shallow copy sharing the
 * read-only data (y / Xt / Xrow / t_idx; the dispatch glm/hier ctx
 * likewise point at the shared data), with private eta/resid scratch.
 * Free with batch_clone_free, NOT bayes_batch_model_free (which would
 * free the shared data). */
static BayesBatchModel *batch_clone(const BayesBatchModel *m) {
    BayesBatchModel *c = malloc(sizeof *c);
    if (!c) return NULL;
    *c = *m;
    c->eta = c->resid = NULL;
    if (!is_dispatch(m->family)) {
        c->eta = malloc((size_t)m->n * sizeof(double));
        c->resid = malloc((size_t)m->n * sizeof(double));
        if (!c->eta || !c->resid) { free(c->eta); free(c->resid); free(c); return NULL; }
    }
    return c;
}
static void batch_clone_free(BayesBatchModel *c) {
    if (!c) return;
    free(c->eta); free(c->resid); free(c);   /* data is shared, not owned */
}

int bayes_nuts_sample_batch(BayesBatchModel *model,
                            const BayesNutsConfig *cfg, const double *init,
                            BayesNutsResult *out) {
    if (!model || !out) return -1;
    BayesNutsConfig c;
    if (cfg) c = *cfg;
    else c = (BayesNutsConfig){0, 4, 1000, 1000, 10, 0.8, 2027, 0, 0};
    c.dim = model->dim;                    /* cfg.dim ignored/overwritten */
    if (c.max_treedepth <= 0) c.max_treedepth = 10;
    if (c.chains <= 0) return -1;
    /* Batch clones are thread-safe by construction, so parallel is the
     * default here: n_threads <= 0 = all cores, 1 = sequential. */
    c.n_threads = bayes_threads_default_parallel(c.n_threads, c.chains);
    /* One clone per chain (not per thread): whichever thread runs a
     * chain, its scratch is private. The original model is untouched. */
    BayesBatchModel **clones = calloc(c.chains, sizeof *clones);
    void **ctxs = calloc(c.chains, sizeof *ctxs);
    if (!clones || !ctxs) { free(clones); free(ctxs); return -1; }
    for (int i = 0; i < c.chains; i++) {
        clones[i] = batch_clone(model);
        if (!clones[i]) {
            for (int k = 0; k < i; k++) batch_clone_free(clones[k]);
            free(clones); free(ctxs);
            return -1;
        }
        ctxs[i] = clones[i];
    }
    int rc = bayes_nuts_sample_ctxs(bayes_batch_logpost, NULL, ctxs, &c, init, out);
    for (int i = 0; i < c.chains; i++) batch_clone_free(clones[i]);
    free(clones); free(ctxs);
    return rc;
}
