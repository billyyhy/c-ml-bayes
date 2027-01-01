/* libbayes - a small C library for Bayesian inference.
 * Layers: reverse-mode autodiff tape, log-density helpers,
 * HMC sampler, MCMC diagnostics. No dependencies beyond libm.
 * Phase 1: scalar autodiff + HMC (fixed step size) + R-hat/ESS.
 */
#ifndef BAYES_H
#define BAYES_H
#include <stddef.h>

/* ---------- RNG (xorshift64* + Box-Muller) ---------- */
typedef struct { unsigned long long s; double spare; int has_spare; } BayesRng;
void   bayes_rng_seed(BayesRng *r, unsigned long long seed);
double bayes_rng_uniform(BayesRng *r);          /* (0,1) */
double bayes_rng_normal(BayesRng *r);           /* N(0,1) */

/* ---------- Autodiff tape (reverse mode, scalar) ---------- */
typedef int BayesVar;                            /* handle into tape */
typedef struct BayesTape BayesTape;
BayesTape *bayes_tape_new(size_t capacity);
void       bayes_tape_free(BayesTape *t);
void       bayes_tape_reset(BayesTape *t);
BayesVar   bayes_const(BayesTape *t, double x);
BayesVar   bayes_add(BayesTape *t, BayesVar a, BayesVar b);
BayesVar   bayes_sub(BayesTape *t, BayesVar a, BayesVar b);
BayesVar   bayes_mul(BayesTape *t, BayesVar a, BayesVar b);
BayesVar   bayes_div(BayesTape *t, BayesVar a, BayesVar b);
BayesVar   bayes_neg(BayesTape *t, BayesVar a);
BayesVar   bayes_scale(BayesTape *t, BayesVar a, double s);
BayesVar   bayes_exp(BayesTape *t, BayesVar a);
BayesVar   bayes_log(BayesTape *t, BayesVar a);
BayesVar   bayes_sqrt(BayesTape *t, BayesVar a);
BayesVar   bayes_tanh(BayesTape *t, BayesVar a);
BayesVar   bayes_pow_const(BayesTape *t, BayesVar a, double p);
BayesVar   bayes_log1pexp(BayesTape *t, BayesVar a); /* log(1+exp(a)), stable */
double     bayes_value(const BayesTape *t, BayesVar a);
void       bayes_backward(BayesTape *t, BayesVar root);
double     bayes_grad(const BayesTape *t, BayesVar a);

/* ---------- Log densities (return tape vars; constants dropped
 *            only where noted - full normalising constants kept) ---------- */
BayesVar bayes_logpdf_normal(BayesTape *t, BayesVar x, BayesVar mu, BayesVar sigma);
BayesVar bayes_logpdf_student_t(BayesTape *t, BayesVar x, double nu, BayesVar mu, BayesVar sigma);
BayesVar bayes_logpmf_bernoulli_logit(BayesTape *t, int y, BayesVar eta);
BayesVar bayes_logpmf_poisson_log(BayesTape *t, int y, BayesVar log_lambda);

/* ---------- HMC sampler ---------- */
/* logpost: given theta[dim], write grad[dim], return log posterior. */
typedef double (*BayesLogPost)(const double *theta, double *grad, void *ctx);
typedef struct {
    int dim, chains, warmup, draws, leapfrog;
    double step_size;
    unsigned long long seed;
} BayesHmcConfig;
typedef struct {
    double *draws;        /* chains x draws x dim, row-major */
    double *accept_rate;  /* per chain */
    int    *divergences;  /* per chain: |energy error| > 1000 */
    int chains, n_draws, dim;
} BayesHmcResult;
/* init: chains x dim starting points, or NULL for N(0,0.5^2) jitter. */
int  bayes_hmc_sample(BayesLogPost logpost, void *ctx,
                      const BayesHmcConfig *cfg, const double *init,
                      BayesHmcResult *out);
void bayes_hmc_result_free(BayesHmcResult *r);

/* ---------- Diagnostics ---------- */
/* draws layout: chains x n x dim. Returns per-parameter values. */
void bayes_rhat(const double *draws, int chains, int n, int dim, double *out);
void bayes_ess (const double *draws, int chains, int n, int dim, double *out);
void bayes_posterior_mean_sd(const double *draws, int chains, int n, int dim,
                             double *mean, double *sd);



/* ---------- NUTS sampler (Phase 2) ----------
 * No-U-Turn Sampler (Hoffman & Gelman 2014, Alg. 6) with
 * dual-averaging step-size adaptation and diagonal mass matrix
 * estimation during warmup (Stan-style window schedule). */
typedef struct {
    int dim, chains, warmup, draws, max_treedepth;
    double target_accept;   /* e.g. 0.8 */
    unsigned long long seed;
    int dense_mass;         /* 0 diagonal, 1 dense covariance */
} BayesNutsConfig;
typedef struct {
    double *draws;          /* chains x draws x dim */
    double *accept_rate;    /* post-warmup mean accept statistic */
    double *step_size;      /* adapted, per chain */
    int    *divergences;    /* post-warmup */
    int    *treedepth_hits; /* post-warmup: hit max depth */
    int chains, n_draws, dim;
} BayesNutsResult;
int  bayes_nuts_sample(BayesLogPost logpost, void *ctx,
                       const BayesNutsConfig *cfg, const double *init,
                       BayesNutsResult *out);
void bayes_nuts_result_free(BayesNutsResult *r);

/* ---------- Constraint transforms (Phase 3) ----------
 * Each maps an unconstrained tape var to the constrained space and
 * returns the log absolute Jacobian determinant term to ADD to the
 * log posterior (as a tape var, so gradients flow). */
BayesVar bayes_transform_positive(BayesTape *t, BayesVar u, BayesVar *log_jac);
BayesVar bayes_transform_bounded(BayesTape *t, BayesVar u, double lo, double hi, BayesVar *log_jac);
/* Stick-breaking simplex: u[0..k-2] -> p[0..k-1], sum p = 1, p>0. */
void bayes_transform_simplex(BayesTape *t, const BayesVar *u, int k,
                             BayesVar *p_out, BayesVar *log_jac);

/* ---------- Matrix layer (Phase 4) ---------- */
/* Dense row-major matrices. Cholesky: A = L L^T, L lower. */
int  bayes_cholesky(const double *A, int n, double *L);       /* 0 ok */
void bayes_solve_lower(const double *L, int n, const double *b, double *x);
void bayes_solve_upper(const double *U, int n, const double *b, double *x);
/* MVN logpdf with Cholesky factor L of covariance; analytic grads.
 * grad_mu (n), grad_L (n x n, lower part meaningful). Either may be NULL. */
double bayes_mvn_logpdf(const double *x, const double *mu, const double *L,
                        int n, double *grad_mu, double *grad_L);
/* LKJ correlation via partial correlations on the tape:
 * u[k] unconstrained -> rho=tanh(u) -> correlation matrix R (tape vars,
 * n x n row-major) -> log_jac includes tanh Jacobian. Add LKJ prior
 * (eta-1)*logdet(R) separately via bayes_logdet_corr_tape. */
void bayes_lkj_corr_tape(BayesTape *t, const BayesVar *u, int n,
                         BayesVar *R_out, BayesVar *log_jac);
BayesVar bayes_logdet_corr_tape(BayesTape *t, const BayesVar *R, int n);

/* ---------- Built-in models (Phase 5) ---------- */
/* Hierarchical logistic: hit_i ~ Bern(sigmoid(a_type[i] + X_i beta)),
 * a_type = mu_a + tau*z_type (non-centered). theta layout:
 * [mu_a, log_tau, z[G], beta[P]]. X row-major n x P, pre-standardized. */
typedef struct { const double *y; const int *t_idx; const double *X;
                 int n, G, P; } BayesHierLogistic;
double bayes_hier_logistic_logpost(const double *theta, double *grad, void *ctx);
#endif
