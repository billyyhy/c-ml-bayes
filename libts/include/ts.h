/*
 * libts -- univariate time-series analysis in pure C (libm only).
 *
 * Models / sign conventions
 * -------------------------
 * ARMA(p,q):  y_t - mu = sum_i phi_i (y_{t-i} - mu)
 *                        + e_t + sum_j theta_j e_{t-j},   e_t ~ (0, sigma2)
 *             (MA sign is "+", as in R's arima; note some texts use "-".)
 * GARCH(1,1): y_t = mu + e_t,  e_t = sigma_t z_t,  z_t ~ N(0,1),
 *             sigma_t^2 = omega + alpha e_{t-1}^2 + beta sigma_{t-1}^2.
 * Local level:        y_t = mu_t + eps_t,  mu_{t+1} = mu_t + eta_t.
 * Local linear trend: y_t = mu_t + eps_t,  mu_{t+1} = mu_t + nu_t + eta_t,
 *                                          nu_{t+1} = nu_t + zeta_t.
 * All innovations are Gaussian where a likelihood is used.
 *
 * Return convention: 0 on success, negative on bad input / failure.
 * Caller owns all buffers; models are plain structs (fixed-size arrays,
 * order capped at TS_MAX_ORDER) so there is nothing to free.
 */
#ifndef TS_H
#define TS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TS_MAX_ORDER 32

/* ---------------- RNG (for simulation / tests) ---------------- */
/* splitmix64 core + Box-Muller normals. Deterministic given the seed;
 * not cryptographic, not a substitute for a vetted RNG in production
 * Monte Carlo -- adequate for simulation checks. */
typedef struct {
    uint64_t state;
    double spare;
    int has_spare;
} ts_rng;

void   ts_rng_seed(ts_rng *r, uint64_t seed);
double ts_rng_uniform(ts_rng *r);          /* [0,1) */
double ts_rng_normal(ts_rng *r);           /* N(0,1) */

/* Inverse standard-normal CDF: Acklam's rational approximation as
 * the initial guess (only ~1.8e-4 accurate centrally on its own),
 * then two Halley refinement steps against erfc. Measured
 * |error| < 1e-11 for p in [1e-10, 1-1e-10]. p must be in (0,1);
 * returns NaN outside. */
double ts_norm_quantile(double p);

/* ---------------- descriptive ---------------- */
double ts_mean(const double *y, int n);
double ts_var(const double *y, int n);     /* sample variance, /(n-1) */

/* Sample ACF (biased divisor n, the usual textbook estimator, which keeps
 * the Toeplitz matrix positive semidefinite).
 * acf_out[0..max_lag] gets r_0..r_max_lag (r_0 = 1).
 * acvf_out may be NULL; otherwise gets c_0..c_max_lag. */
int ts_acf(const double *y, int n, int max_lag, double *acf_out,
           double *acvf_out);

/* Sample PACF via Durbin-Levinson recursion on the sample ACF.
 * pacf_out[0..max_lag]: pacf_out[0] = 1, pacf_out[k] = phi_{k,k}. */
int ts_pacf(const double *y, int n, int max_lag, double *pacf_out);

/* ---------------- generic OLS ---------------- */
/* X is row-major n x k. beta_out[k], se_out[k] (may be NULL),
 * resid_out[n] (may be NULL). *sigma2_out (may be NULL) = RSS/(n-k).
 * Solved via normal equations + Gauss-Jordan; fine for the small,
 * well-conditioned designs here (ADF / AR-OLS), not for ill-conditioned
 * large designs. */
int ts_ols(const double *X, const double *y, int n, int k,
           double *beta_out, double *se_out, double *resid_out,
           double *sigma2_out);

/* ---------------- AR(p) ---------------- */
typedef struct {
    int p;
    double mean;                 /* unconditional mean mu */
    double intercept;            /* c = mu * (1 - sum phi) */
    double phi[TS_MAX_ORDER];
    double sigma2;               /* innovation variance estimate */
    double aic, bic;             /* Gaussian, on the estimation sample */
    int nobs;                    /* observations used */
} ts_ar_model;

/* Yule-Walker: solves R phi = r from the sample ACF (Durbin-Levinson),
 * mean = sample mean. Guarantees a stationary fit when the sample ACF
 * is valid, at some efficiency cost vs OLS/MLE. */
int ts_ar_yule_walker(const double *y, int n, int p, ts_ar_model *out);

/* Conditional least squares = OLS of y_t on (1, y_{t-1..t-p}),
 * t = p..n-1. Approximately MLE for Gaussian AR; does not enforce
 * stationarity (check the roots if p is large / phi near unity). */
int ts_ar_ols(const double *y, int n, int p, ts_ar_model *out);

/* ---------------- ARMA(p,q) by conditional least squares ---------------- */
typedef struct {
    int p, q;
    double mean;
    double phi[TS_MAX_ORDER];
    double theta[TS_MAX_ORDER];
    double sigma2;               /* CSS / nobs */
    double css;                  /* conditional sum of squares */
    double aic, bic;
    int nobs;
} ts_arma_model;

/* Conditional least squares: residuals recursed from e_t = 0 and
 * y_t = mean before the sample, minimised over (mean, phi, theta)
 * with a hand-written Nelder-Mead (multi-start over theta inits).
 * Stationarity / invertibility are enforced by a penalty based on the
 * smallest polynomial-root modulus (Durand-Kerner).
 * Limitations: CSS is not exact MLE (no Kalman-filter likelihood), so
 * it loses a little efficiency, noticeably for MA roots near the unit
 * circle or short series; Nelder-Mead is derivative-free and can stall
 * in higher orders -- treat p+q > ~6 with suspicion and check the CSS
 * surface / try other starts. */
int ts_arma_css(const double *y, int n, int p, int q, ts_arma_model *out);

/* CSS of a given parameter set (also used internally). Returns a large
 * penalty value if non-stationary / non-invertible. */
double ts_arma_css_value(const double *y, int n, const ts_arma_model *m);

/* Forecast h steps ahead. mean_out[h], var_out[h] (forecast-error
 * variance, parameter uncertainty ignored -- intervals are therefore
 * slightly narrow in short samples). Psi-weight recursion. */
int ts_arma_forecast(const double *y, int n, const ts_arma_model *m,
                     int h, double *mean_out, double *var_out);
int ts_ar_forecast(const double *y, int n, const ts_ar_model *m,
                   int h, double *mean_out, double *var_out);

/* ---------------- GARCH(1,1) Gaussian MLE ---------------- */
typedef struct {
    double mean;                 /* constant conditional mean mu */
    double omega, alpha, beta;
    double loglik;
    int nobs;
} ts_garch_model;

/* Gaussian (quasi-)MLE via Nelder-Mead on transformed parameters:
 * omega = exp(u) > 0; alpha+beta = 0.999*sigmoid(v) < 1 and
 * alpha = (alpha+beta)*sigmoid(w), so alpha,beta > 0 and the process
 * is covariance-stationary by construction. Consequences: IGARCH
 * (alpha+beta = 1) and alpha = 0 / beta = 0 exactly are outside the
 * parameter space (can be approached arbitrarily closely).
 * sigma_1^2 is set to the unconditional variance omega/(1-alpha-beta).
 * If estimate_mean is 0, mu is fixed at the sample mean. */
int ts_garch_fit(const double *y, int n, int estimate_mean,
                 ts_garch_model *out);

/* Gaussian log-likelihood; sigma2_out (may be NULL) gets the filtered
 * conditional variances sigma_t^2 for t = 0..n-1. */
double ts_garch_loglik(const double *y, int n, double mean,
                       double omega, double alpha, double beta,
                       double *sigma2_out);

/* h-step conditional-variance forecast given the last filtered
 * variance and last residual e_T = y_T - mu. Mean-reverts to
 * omega/(1-alpha-beta). var_out[h]. */
int ts_garch_forecast_var(const ts_garch_model *m, double last_sigma2,
                          double last_resid, int h, double *var_out);

/* ---------------- Kalman filter / state-space ---------------- */
typedef struct {
    int trend;                   /* 0 = local level, 1 = local linear trend */
    double sigma_eps2;           /* observation variance */
    double sigma_eta2;           /* level disturbance variance */
    double sigma_zeta2;          /* slope disturbance variance (trend only) */
    double loglik;               /* filled by filter / fit */
} ts_kalman_model;

/* Diffuse-style initialisation: a_0 = (y_0, 0), P_0 = kappa I with
 * kappa = 1e7. The first innovation then contributes an almost
 * parameter-free constant to the log-likelihood, so MLE comparisons
 * are unaffected to O(1/kappa); it is not an exact diffuse filter.
 *
 * ts_kalman_filter outputs (any may be NULL):
 *   a_filt  n x m filtered state E[alpha_t | y_1..t]  (m = 1 or 2)
 *   p_filt  n x m filtered state variances (diagonal of P_{t|t})
 *   innov   n one-step prediction errors v_t
 *   innov_var n innovation variances F_t
 * *loglik_out (may be NULL) gets the Gaussian log-likelihood. */
int ts_kalman_filter(const double *y, int n, const ts_kalman_model *m,
                     double *a_filt, double *p_filt,
                     double *innov, double *innov_var,
                     double *loglik_out);

/* Rauch-Tung-Striebel smoother: a_smooth n x m, p_smooth n x m
 * (diagonal of smoothed state covariance). Either may be NULL, but
 * at least one should be given. */
int ts_kalman_smooth(const double *y, int n, const ts_kalman_model *m,
                     double *a_smooth, double *p_smooth);

/* MLE of the variance parameters by Nelder-Mead over log-variances,
 * multi-start over signal/noise ratios. Note the well-known weak
 * identification: in a local-level model mainly the ratio
 * q = sigma_eta2/sigma_eps2 is pinned down in moderate samples, and
 * estimates can pile up near sigma_eta2 = 0 when the true q is small. */
int ts_kalman_fit(const double *y, int n, int trend, ts_kalman_model *out);

/* h-step forecast from the end of the sample: mean_out[h], var_out[h]
 * (includes observation noise; parameter uncertainty ignored). */
int ts_kalman_forecast(const double *y, int n, const ts_kalman_model *m,
                       int h, double *mean_out, double *var_out);

/* ---------------- robust Kalman (Student-t observation) ----------------
 * Same local level / local linear trend state equation (Gaussian
 * state disturbances), but the observation error is Student-t:
 *   y_t = mu_t + eps_t,  eps_t ~ t_nu(0, sigma_eps)  (scale sigma_eps,
 *   so Var(eps) = sigma_eps2 * nu/(nu-2) for nu > 2).
 * Via the scale-mixture representation eps_t | w_t ~ N(0, sigma_eps2/w_t),
 * w_t ~ Gamma(nu/2, nu/2), inference is a variational / ECM
 * approximation: iterate between a Gaussian Kalman filter/smoother
 * with per-observation variance sigma_eps2/w_t and the weight update
 *   w_t = (nu+1) / (nu + E[(y_t-mu_t)^2]/sigma_eps2).
 * A gross outlier gets w_t << 1, so it barely moves the state --
 * that is the point (sensor spikes / fat-tailed returns should not
 * drag the level). This is NOT the exact posterior (the exact
 * t state-space posterior has no closed form; for that use MCMC,
 * e.g. libbayes state-space). Reported state variances are the
 * Gaussian-conditional ones at the final weights and understate
 * true posterior uncertainty somewhat, especially at small nu.
 * nu is caller-fixed in filter/smooth (4..7 is typical; nu -> inf
 * recovers the Gaussian filter exactly, w_t -> 1). The fit can
 * optionally estimate nu by the ECM digamma equation, capped to
 * [2.1, 200]; nu is weakly identified in moderate samples, so treat
 * an estimated nu as indicative, not precise. */
typedef struct {
    int trend;                   /* 0 = local level, 1 = local linear trend */
    double sigma_eps2;           /* t observation scale^2 */
    double sigma_eta2;           /* level disturbance variance */
    double sigma_zeta2;          /* slope disturbance variance (trend only) */
    double nu;                   /* Student-t degrees of freedom */
    double loglik;               /* approx: sum of t log-densities of the
                                    one-step innovations at scale
                                    sqrt(F_t) -- a comparison score,
                                    not an exact marginal likelihood */
    int iterations;              /* filled by smooth / fit */
    int converged;
} ts_kalman_robust_model;

/* Causal robust filter: at each t the weight is iterated to a fixed
 * point using only y_1..t (no lookahead; truncating the series
 * leaves the prefix unchanged). Outputs (any may be NULL):
 * a_filt n x m, p_filt n x m (diagonal), weights n (w_t in (0, ~1];
 * small = downweighted outlier), innov n (y_t - predicted level). */
int ts_kalman_robust_filter(const double *y, int n,
                            const ts_kalman_robust_model *m,
                            double *a_filt, double *p_filt,
                            double *weights, double *innov);

/* Batch variational smoother: weights and RTS smoother iterated
 * jointly over the full sample (uses future data -- not a real-time
 * signal). max_iter <= 0 means 100; tol <= 0 means 1e-10 on the max
 * weight change. a_smooth / p_smooth n x m, weights n (any NULL).
 * *iters_out / *converged_out may be NULL. */
int ts_kalman_robust_smooth(const double *y, int n,
                            const ts_kalman_robust_model *m,
                            int max_iter, double tol,
                            double *a_smooth, double *p_smooth,
                            double *weights,
                            int *iters_out, int *converged_out);

/* ECM estimation of sigma_eps2 / sigma_eta2 (/ sigma_zeta2) from
 * smoothed moments at the current weights, optionally nu too
 * (estimate_nu != 0; nu argument is then the starting value).
 * Initial variances come from a MAD of first differences, so gross
 * outliers do not poison the start the way a Gaussian MLE start
 * would. weights_out (may be NULL) gets the final outlier weights.
 * Same weak-identification caveat as ts_kalman_fit: mainly the
 * signal/noise ratio is pinned down. */
int ts_kalman_robust_fit(const double *y, int n, int trend, double nu,
                         int estimate_nu, int max_iter, double tol,
                         ts_kalman_robust_model *out,
                         double *weights_out);

/* ---------------- differentiable Kalman + Adam ----------------
 * The Kalman recursion written with forward-mode dual numbers
 * (value + gradient vector, hand-rolled in src/kalman_diff.c --
 * libts deliberately does NOT link libbayes/libml autodiff, so it
 * stays a standalone libm-only library; the price is forward mode
 * costs O(dim) per scalar op, fine for the <= 5 hyperparameters
 * here, wrong tool for differentiating w.r.t. thousands of inputs).
 * Gradient is exact for the objective as defined (not finite
 * differences), including through the robust weight iteration,
 * which is unrolled for a FIXED number of iterations
 * (TS_KALMAN_DIFF_WEIGHT_ITERS) so the objective is a fixed smooth
 * function of theta -- no implicit-function-theorem correction,
 * and no iteration-count jumps as theta moves.
 *
 * Structural model: local level (+ optional local linear trend)
 * (+ optional dummy seasonal of the given period, period >= 2;
 * period 0/1 = none, max TS_KALMAN_MAX_PERIOD):
 *   y_t = mu_t + gamma_t + eps_t
 *   mu_{t+1} = mu_t + nu_t + eta_t,  nu_{t+1} = nu_t + zeta_t
 *   gamma_{t+1} = -(gamma_t + ... + gamma_{t-period+2}) + omega_t
 * theta layout (log-variances, so positivity is automatic):
 *   theta[0] = log sigma_eps2, theta[1] = log sigma_eta2,
 *   then log sigma_zeta2 if trend, then log sigma_omega2 if
 *   seasonal, then log nu if estimate_nu (robust only).
 * nu <= 0 selects the Gaussian model (exact innovation
 * log-likelihood, same diffuse kappa=1e7 init as ts_kalman_filter,
 * and identical loglik for trend/level-only models). nu > 0
 * selects the Student-t observation model: the objective is an
 * approximate predictive t-score -- t density of one-step
 * innovations at scale sqrt(Pzz_t + sigma_eps2) (state-prediction
 * variance plus t scale^2), causal unrolled weights for the state
 * update, t=0 skipped. It is NOT an exact marginal likelihood,
 * and deliberately differs from ts_kalman_robust_model's reported
 * score (weighted F_t = Pzz_t + sigma_eps2/w_t): that score is
 * degenerate under direct maximisation (sigma_eps2 -> 0 inflates
 * it; measured 0.49 -> 0.12 on t4 data), so do not compare the
 * two numbers. Compare this objective only within the same
 * nu/model family. */
#define TS_KALMAN_MAX_PERIOD 24
#define TS_KALMAN_DIFF_WEIGHT_ITERS 6

typedef struct {
    int trend;
    int period;                  /* 0/1 = no seasonal, else >= 2 */
    double sigma_eps2;
    double sigma_eta2;
    double sigma_zeta2;          /* 0 if no trend */
    double sigma_omega2;         /* seasonal disturbance var, 0 if none */
    double nu;                   /* <= 0 = Gaussian */
    double loglik;               /* objective at the optimum */
    int iterations;              /* gradient evaluations, all starts */
    int converged;
    double grad_norm;            /* max |d loglik/d theta| at optimum */
} ts_kalman_diff_model;

/* theta dimension for a configuration, or -1 if invalid. */
int ts_kalman_diff_theta_dim(int trend, int period, int estimate_nu);

/* Objective (loglik / robust t-score) and, if grad_out != NULL,
 * its exact gradient w.r.t. theta[0..dim-1]. dim must equal
 * ts_kalman_diff_theta_dim(trend, period, estimate_nu).
 * Returns NaN on bad input. */
double ts_kalman_diff_loglik(const double *y, int n, int trend,
                             int period, double nu, int estimate_nu,
                             const double *theta, int dim,
                             double *grad_out);

/* Generic Adam minimiser state (bias-corrected, Kingma & Ba).
 * Fixed capacity TS_ADAM_MAX_DIM; no allocation, nothing to free.
 * ts_adam_step applies one descent step on x given grad = df/dx,
 * with learning rate lr_t = lr * schedule(t) where schedule is
 * cosine decay to 10% over horizon steps (horizon <= 0 = constant
 * lr). Exposed because it is generally useful for the small
 * smooth objectives in this library; the Kalman fit below is
 * built on it. */
#define TS_ADAM_MAX_DIM 16
typedef struct {
    int dim;
    int t;                       /* steps taken */
    int horizon;                 /* cosine-decay horizon, <=0 = const */
    double lr, beta1, beta2, eps;
    double m[TS_ADAM_MAX_DIM];
    double v[TS_ADAM_MAX_DIM];
} ts_adam;

int ts_adam_init(ts_adam *a, int dim, double lr, int horizon);
int ts_adam_step(ts_adam *a, double *x, const double *grad);

/* Fit variances (and optionally nu, robust only) by Adam on the
 * differentiable objective, multi-start over signal/noise ratios
 * q = sigma_eta2/sigma_eps2 (robust starts from a MAD of first
 * differences, like the ECM fit). max_iter <= 0 means 300 gradient
 * steps per start; lr <= 0 means 0.1. The best theta seen along
 * the trajectory is returned (Adam with decay does not monotone-
 * improve), projected to log-variance in [-40, 40] and, when
 * estimating, nu in [2.1, 200]. weights_out (may be NULL) gets
 * final causal outlier weights (all 1 for Gaussian).
 * Caveats: Adam finds a local optimum of a weakly identified
 * objective -- same pile-up / ratio-only identification as
 * ts_kalman_fit; multi-start mitigates, does not eliminate.
 * Convergence is declared when max|grad|/n < 1e-6 at the returned
 * point; treat `converged` as indicative, check grad_norm. */
int ts_kalman_adam_fit(const double *y, int n, int trend, int period,
                       double nu, int estimate_nu,
                       int max_iter, double lr,
                       ts_kalman_diff_model *out,
                       double *weights_out);

/* ---------------- ADF unit-root test ---------------- */
enum { TS_ADF_NONE = 0, TS_ADF_CONST = 1, TS_ADF_TREND = 2 };

typedef struct {
    double stat;                 /* t-statistic on gamma (y_{t-1} coef) */
    double gamma;
    double crit[3];              /* 1%, 5%, 10% critical values */
    double pvalue_approx;        /* crude interpolation, see below */
    int lags;
    int nobs;
    int trend_type;
} ts_adf_result;

/* Augmented Dickey-Fuller regression
 *   dy_t = [a (+ b t)] + gamma y_{t-1} + sum_{i=1..lags} d_i dy_{t-i} + e_t
 * H0: gamma = 0 (unit root). Reject when stat < crit.
 * lags < 0 selects the lag order by AIC over 0..floor(12 (n/100)^(1/4))
 * (Schwert's rule as the maximum), candidates on a common sample.
 * Critical values: MacKinnon asymptotic values with a simple
 * c/T finite-sample adjustment (response-surface style). This is an
 * approximation to MacKinnon's (2010) tables, good to roughly
 * +/-0.02 at the sample sizes in the tests -- do not quote them as
 * exact MacKinnon values. pvalue_approx interpolates crudely between
 * the 1/5/10% points in logit space and is only a rough guide;
 * base decisions on stat vs crit. */
int ts_adf(const double *y, int n, int lags, int trend_type,
           ts_adf_result *out);

/* ---------------- hidden Markov model ---------------- */
#define TS_HMM_MAX_STATES 8
enum { TS_HMM_GAUSSIAN = 0, TS_HMM_STUDENT_T = 1 };

typedef struct {
    int k;                       /* number of states, 1..8 */
    int emission;                /* TS_HMM_GAUSSIAN / TS_HMM_STUDENT_T */
    double nu;                   /* Student-t df (fixed, not estimated) */
    double pi[TS_HMM_MAX_STATES];
    /* trans[i*TS_HMM_MAX_STATES + j] = P(s_{t+1}=j | s_t=i) */
    double trans[TS_HMM_MAX_STATES * TS_HMM_MAX_STATES];
    double mean[TS_HMM_MAX_STATES];
    double var[TS_HMM_MAX_STATES]; /* Gaussian variance / t scale^2 */
    double loglik;               /* filled by ts_hmm_fit */
    int nobs, iterations, converged;
} ts_hmm_model;

/* Log-likelihood by the log-space forward algorithm. filtered_out /
 * smoothed_out (either may be NULL) get n x k row-major state
 * probabilities: filtered P(s_t | y_1..t) uses no future data;
 * smoothed P(s_t | y_1..n) does (do not use smoothed probabilities
 * for trading/regime decisions -- that is lookahead). pi and the
 * transition rows are renormalised internally, so unnormalised
 * non-negative inputs are accepted. Returns NaN on bad input. */
double ts_hmm_loglik(const double *y, int n, const ts_hmm_model *m,
                     double *filtered_out, double *smoothed_out);

/* Most likely state path (Viterbi, log space). path_out[n] gets
 * state indices; *logprob_out (may be NULL) the joint log
 * probability log P(y, path). Note the Viterbi path is a smoothed
 * (full-sample) object, not a real-time signal. */
int ts_hmm_viterbi(const double *y, int n, const ts_hmm_model *m,
                   int *path_out, double *logprob_out);

/* Baum-Welch EM fit (ECM for Student-t emissions; nu is fixed by
 * the caller, not estimated). n_restarts starts: restart 0 is a
 * deterministic quantile-group start, the rest are seeded
 * perturbations; the highest final log-likelihood wins, so the
 * result is deterministic given (seed, n_restarts). EM stops when
 * the relative loglik change < tol or after max_iter M-steps.
 * trace_out (may be NULL; trace_cap its capacity) receives the
 * winning run's loglik trace: initial value, then after each
 * M-step (non-decreasing up to floating-point noise);
 * *trace_len_out (may be NULL) its full length.
 * States in *out are sorted by emission variance ascending, so
 * state k-1 is the high-volatility state -- regime labels by
 * variance, which need not agree with labels by mean.
 * Limitations: univariate, constant transition matrix, no
 * exogenous/state-duration structure; EM finds local optima
 * (multi-restart mitigates, does not eliminate); label switching
 * across refits is real -- align states (here: by variance) before
 * comparing parameters across windows; emission variance is
 * floored at 1e-10 * sample variance to stop a state collapsing
 * onto a single observation. */
int ts_hmm_fit(const double *y, int n, int k, int emission, double nu,
               int max_iter, double tol, int n_restarts, uint64_t seed,
               ts_hmm_model *out,
               double *trace_out, int trace_cap, int *trace_len_out);

/* ---------------- forecast intervals ---------------- */
/* Symmetric Gaussian interval at the given level (e.g. 0.95) from
 * forecast means/variances: lo_out[h], hi_out[h]. */
int ts_forecast_interval(const double *mean, const double *var, int h,
                         double level, double *lo_out, double *hi_out);

/* ---------------- moving block bootstrap ---------------- */
/* Circular moving block bootstrap for the sample mean.
 *
 * Each replication builds a resample of length n by concatenating
 * blocks of length block_len whose start indices are drawn uniformly
 * from 0..n-1, wrapping around the end of the series (circular
 * blocks, so every observation is equally likely to appear and no
 * end-effects shrink the effective sample); the last block is
 * truncated so the resample has exactly n values. The statistic is
 * the resample mean. block_len = 1 reduces exactly to the iid
 * (ordinary nonparametric) bootstrap, which understates the SE of
 * the mean under positive autocorrelation; choose block_len large
 * enough to span the dependence (common rules of thumb scale like
 * n^(1/3), tuned to the autocorrelation decay -- the choice matters
 * and is the caller's).
 *
 * Outputs (any of reps_out / se_out / ci_lo / ci_hi may be NULL):
 *   reps_out[reps]  bootstrap replicate means, in replication order
 *   *se_out         bootstrap standard error: sample sd (ddof=1) of
 *                   the replicate means
 *   *ci_lo, *ci_hi  percentile interval at the given level (e.g.
 *                   0.95): type-7 linear-interpolation quantiles of
 *                   the replicates at (1-level)/2 and 1-(1-level)/2.
 *                   This is the plain percentile interval, not BCa
 *                   or studentised.
 *
 * Parallelism / determinism: replications run in parallel under
 * OpenMP (n_threads <= 0 = all cores, 1 = sequential, >1 capped at
 * the OpenMP maximum and at reps; ignored in OPENMP=0 builds).
 * Replication r uses its own RNG seeded by a splitmix64-style
 * derivation from (seed, r) and writes only reps_out[r]; SE and CI
 * are merged sequentially in replication order. Results are
 * therefore bitwise identical for any thread count.
 *
 * Returns 0 on success, -1 on bad input (n < 2, reps < 2,
 * block_len outside [1, n], level outside (0,1), non-finite y),
 * -2 on allocation failure. Cost is O(reps * n). */
int ts_block_bootstrap_mean(const double *y, int n, int block_len,
                            int reps, uint64_t seed, int n_threads,
                            double *reps_out, double *se_out,
                            double *ci_lo, double *ci_hi, double level);

#ifdef __cplusplus
}
#endif
#endif /* TS_H */
