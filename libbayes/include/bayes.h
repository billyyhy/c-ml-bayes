/* libbayes - a small C library for Bayesian inference.
 * Layers: reverse-mode autodiff tape, log-density helpers,
 * HMC sampler, MCMC diagnostics. No dependencies beyond libm
 * (OpenMP is optional, build-time only: OPENMP=0 removes it).
 * Phase 1: scalar autodiff + HMC (fixed step size) + R-hat/ESS.
 *
 * Multithreading: chains (NUTS/HMC/batch) and SBC reps can run in
 * parallel via OpenMP. Each chain/rep has its own RNG seeded from
 * hash(seed, index) (splitmix64-style), so results are bitwise
 * identical for any thread count -- but DIFFERENT from the old
 * single-shared-stream draws: the same seed no longer reproduces
 * pre-multithreading output. See README "Multithreading". */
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
    /* <=1 (incl. zero-filled old-style init): sequential, the safe
     * default. >1: chains in parallel; logpost+ctx MUST then be
     * thread-safe (ctx read-only or internally synchronized; each
     * chain has its own scratch/RNG). Ignored in OPENMP=0 builds. */
    int n_threads;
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
    /* bayes_nuts_sample: <=1 (incl. zero-filled old-style init) is
     * sequential, the safe default because ctx/logpost may not be
     * thread-safe (e.g. a Python callback). >1 is explicit opt-in:
     * chains run in parallel and logpost+ctx MUST be thread-safe
     * (ctx read-only or internally synchronized; each chain has its
     * own scratch/RNG). bayes_nuts_sample_batch instead treats
     * <=0 as "all cores" (its clones are thread-safe by construction)
     * and 1 as sequential. Ignored in OPENMP=0 builds. */
    int n_threads;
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

/* ---------- Phase 6: approximate inference (vi.c) ---------- */
typedef struct { double *mean, *sd, *cov; double elbo; int dim, iters; } BayesGaussApprox;
void bayes_gauss_approx_free(BayesGaussApprox *a);
/* ADVI: full_rank=0 mean-field, 1 full-rank (Cholesky factor). */
int bayes_advi(BayesLogPost lp, void *ctx, int dim, int full_rank,
               int iters, int samples_per_iter, double lr,
               unsigned long long seed, BayesGaussApprox *out);
/* Laplace: MAP via L-BFGS, cov = inv(-Hessian) (numeric Hessian of grad). */
int bayes_laplace(BayesLogPost lp, void *ctx, int dim, const double *init,
                  BayesGaussApprox *out);
/* Simplified Pathfinder: L-BFGS path, Gaussian from inverse-Hessian
 * approximation at the best point along the path. NOT the full
 * Zhang et al. multi-path ELBO-selected algorithm. */
int bayes_pathfinder(BayesLogPost lp, void *ctx, int dim, const double *init,
                     BayesGaussApprox *out);

/* ---------- Phase 6: MCMC expansion (mcmc.c) ---------- */
typedef struct { double *draws; double accept_rate; int n_draws, dim; } BayesMcmcResult;
void bayes_mcmc_result_free(BayesMcmcResult *r);
/* Adaptive random-walk MH (Haario covariance adaptation in warmup). */
int bayes_mh_sample(BayesLogPost lp, void *ctx, int dim, int warmup, int draws,
                    unsigned long long seed, BayesMcmcResult *out);
/* Coordinate slice sampling (stepping-out + shrinkage), width per dim. */
int bayes_slice_sample(BayesLogPost lp, void *ctx, int dim, double width,
                       int warmup, int draws, unsigned long long seed,
                       BayesMcmcResult *out);
/* Gibbs for Normal(mu,sigma2) conjugate model:
 * mu|sigma2 ~ N(mu0, sigma2/kappa0), sigma2 ~ InvGamma(a0,b0).
 * draws layout: n x 2 (mu, sigma). */
int bayes_gibbs_normal(const double *y, int n, double mu0, double kappa0,
                       double a0, double b0, int warmup, int draws,
                       unsigned long long seed, BayesMcmcResult *out);

/* ---------- Phase 6: model library (models2.c) ----------
 * All logposts: theta -> log posterior (weak priors included),
 * gradient analytic where cheap, else central finite difference. */
typedef struct { const double *y; const double *X; int n, P; } BayesGlm;
double bayes_glm_logistic_logpost(const double *th, double *g, void *ctx);
double bayes_glm_poisson_logpost(const double *th, double *g, void *ctx);
/* NegBin: theta = [beta(P), log_phi]; Var = mu + mu^2/phi. */
double bayes_glm_negbin_logpost(const double *th, double *g, void *ctx);
/* Robust Student-t regression: theta = [beta(P), log_sigma], nu fixed 4. */
double bayes_robust_t_logpost(const double *th, double *g, void *ctx);
/* Local-level state space via Kalman filter:
 * theta = [log_sigma_obs, log_sigma_state]; y length n. */
typedef struct { const double *y; int n; } BayesLocalLevel;
double bayes_local_level_logpost(const double *th, double *g, void *ctx);
/* GP regression exact marginal likelihood, RBF kernel:
 * theta = [log_ell, log_sigma_f, log_sigma_n, mean]. O(n^3). */
typedef struct { const double *x; const double *y; int n; } BayesGp;
double bayes_gp_logpost(const double *th, double *g, void *ctx);
/* 2-component normal mixture: theta=[logit_w, mu1, log_sd1, mu2, log_sd2].
 * WARNING: label switching; identify by ordering mu in post-processing. */
typedef struct { const double *y; int n; } BayesMixture2;
double bayes_mixture2_logpost(const double *th, double *g, void *ctx);

/* ---------- Phase 6: model checking (checks.c) ---------- */
typedef double (*BayesTestStat)(const double *y, int n, void *ctx);
double bayes_stat_mean(const double *y, int n, void *ctx);
double bayes_stat_sd(const double *y, int n, void *ctx);
double bayes_stat_max(const double *y, int n, void *ctx);
/* Posterior/prior predictive check: yrep is S x n. Returns Bayesian
 * p-value P(T(yrep) >= T(y)); obs_stat/rep_mean filled if non-NULL. */
double bayes_predictive_pvalue(const double *y, const double *yrep, int S, int n,
                               BayesTestStat stat, void *ctx,
                               double *obs_stat, double *rep_mean);
typedef struct { double elpd_loo, p_loo, se_elpd, max_k; int n_bad_k; } BayesLoo;
typedef struct { double elpd_waic, p_waic; } BayesWaic;
/* loglik: S x n pointwise log likelihood. PSIS-LOO with Pareto k. */
int bayes_loo_psis(const double *loglik, int S, int n, BayesLoo *out, double *k_out);
int bayes_waic(const double *loglik, int S, int n, BayesWaic *out);
/* E-BFMI per chain from energy draws (chains x n). <0.3 is a warning. */
void bayes_ebfmi(const double *energy, int chains, int n, double *out);
typedef struct { int total_divergences, total_treedepth_hits; double min_accept; } BayesDivReport;
void bayes_divergence_report(const BayesNutsResult *r, BayesDivReport *out);

/* ---------- Phase 6: SBC harness (sbc.c) ---------- */
typedef void (*BayesSbcPrior)(double *theta, int dim, BayesRng *rng, void *ctx);
typedef void *(*BayesSbcSimulate)(const double *theta, int dim, BayesRng *rng, void *ctx);
typedef int (*BayesSbcFit)(void *data, int dim, int S, BayesRng *rng,
                           double *draws_out /* S x dim */, void *ctx);
typedef struct { double chi2; int df, reps, bins; double *rank_frac; } BayesSbcResult;
void bayes_sbc_result_free(BayesSbcResult *r);
/* Rank of true theta among S posterior draws, per dimension pooled.
 * chi2 vs uniform over bins; large chi2 => sampler/fit is wrong.
 * Each rep has its own RNG seeded from hash(seed, rep); per-rep rank
 * counts are merged in rep order, so chi2/rank_frac are bitwise
 * identical for any thread count. (Seed splitting changes results vs
 * the old single-stream version for the same seed.)
 * bayes_sbc_run is the sequential form. bayes_sbc_run_mt runs reps in
 * parallel: n_threads <= 0 means all cores, 1 means sequential, >1
 * that many (capped at reps); ignored in OPENMP=0 builds. With
 * n_threads != 1 the prior/simulate/fit callbacks and ctx MUST be
 * thread-safe (ctx read-only or internally synchronized; the rng,
 * theta and draws buffers handed to a rep are private to that rep,
 * and simulate's returned data is freed by the harness per rep). */
int bayes_sbc_run(int dim, int reps, int S, int bins, unsigned long long seed,
                  BayesSbcPrior prior, BayesSbcSimulate simulate, BayesSbcFit fit,
                  void *ctx, BayesSbcResult *out);
int bayes_sbc_run_mt(int dim, int reps, int S, int bins, unsigned long long seed,
                     int n_threads,
                     BayesSbcPrior prior, BayesSbcSimulate simulate, BayesSbcFit fit,
                     void *ctx, BayesSbcResult *out);

/* ---------- Batch models: full-C logpost (models_batch.c) ----------
 * Data are copied ONCE into the model (X transposed to Xt[P][n] for the
 * analytic families), so NUTS leapfrog steps never cross into Python.
 * This is the fix for the callback-bound benchmark (NUTS via a Python
 * logpost: 89.1s, ESS/s=10, vs hand-written numpy HMC 7.75s, ESS/s=35).
 *
 * theta layouts (X is n x P row-major as passed in; include an intercept
 * column yourself if you want one):
 *   LOGISTIC / POISSON : beta[P]
 *   LINEAR             : [beta(P), log_sigma]; y ~ N(X beta, sigma^2)
 *   NEGBIN             : [beta(P), log_phi]   (dispatch, see below)
 *   ROBUST_T           : [beta(P), log_sigma], nu=4 (dispatch)
 *   HIER_LOGISTIC      : [mu_a, log_tau, z[G], beta[P]] (dispatch)
 * Priors: beta ~ N(0, prior_sd^2) for LOGISTIC/POISSON/LINEAR
 * (prior_sd <= 0 selects the default 2.5, i.e. variance 6.25, matching
 * models2.c); LINEAR log_sigma ~ N(0, 2^2).
 * NEGBIN / ROBUST_T / HIER_LOGISTIC dispatch to the existing logposts
 * (bayes_glm_negbin_logpost / bayes_robust_t_logpost /
 * bayes_hier_logistic_logpost) and keep THEIR priors (negbin beta sd 2.5,
 * robust-t beta sd 5, hier beta sd 1, scale params sd 2); negbin/robust-t
 * gradients are therefore central finite differences, hier is analytic.
 * Passing a non-default prior_sd (>0 and != 2.5) for a dispatch family
 * returns NULL rather than silently ignoring it.
 * t_idx/G are used only by HIER_LOGISTIC (t_idx[i] in [0,G)); pass
 * NULL/0 otherwise. Returns NULL on bad input or allocation failure.
 * A single model is NOT thread-safe for concurrent bayes_batch_logpost
 * calls: eta/resid scratch lives in the model, so use one model per
 * thread if calling the logpost yourself. bayes_nuts_sample_batch
 * handles this internally (one clone per chain, see below). */
typedef enum {
    BAYES_BATCH_LOGISTIC = 0,
    BAYES_BATCH_POISSON,
    BAYES_BATCH_LINEAR,
    BAYES_BATCH_NEGBIN,
    BAYES_BATCH_ROBUST_T,
    BAYES_BATCH_HIER_LOGISTIC
} BayesBatchFamily;
typedef struct BayesBatchModel BayesBatchModel;
BayesBatchModel *bayes_batch_model_new(BayesBatchFamily family,
                                       const double *y, const double *X,
                                       const int *t_idx,
                                       int n, int P, int G,
                                       double prior_sd);
void bayes_batch_model_free(BayesBatchModel *m);
int  bayes_batch_model_dim(const BayesBatchModel *m);
/* BayesLogPost signature; ctx must be the BayesBatchModel*. */
double bayes_batch_logpost(const double *theta, double *grad, void *ctx);
/* NUTS on a batch model. cfg may be NULL (defaults: chains=4, warmup=1000,
 * draws=1000, max_treedepth=10, target_accept=0.8, seed=2027, diagonal
 * mass, n_threads=0). If cfg is given it is copied and cfg.dim is
 * IGNORED/overwritten with the model dim; max_treedepth <= 0 becomes 10.
 * cfg.n_threads: <=0 = all cores (parallel by default; each chain gets
 * its own model clone -- data shared read-only, eta/resid scratch
 * private; dispatch families' glm/hier ctx point at the shared
 * read-only data), 1 = sequential, >1 = that many (capped at chains).
 * Results are bitwise identical for any thread count. init is
 * chains x dim or NULL. Returns 0 on success (-1 on bad input /
 * allocation failure). */
int bayes_nuts_sample_batch(BayesBatchModel *model,
                            const BayesNutsConfig *cfg, const double *init,
                            BayesNutsResult *out);

#endif /* BAYES_H */
