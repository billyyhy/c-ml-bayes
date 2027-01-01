/*
 * libstats - survival analysis / reliability library (pure C, libm only)
 *
 * Scope:
 *   - Kaplan-Meier estimator with Greenwood variance and log-log CI
 *   - Two-group log-rank test (chi-square p-value via incomplete gamma)
 *   - Cox proportional hazards (Efron ties, Newton-Raphson,
 *     observed-information SEs, Breslow baseline cumulative hazard)
 *   - Weibull / lognormal MLE under right censoring (own BFGS optimiser)
 *   - Reliability R(t), hazard h(t), mean life (MTBF/MTTF), KM restricted mean
 *
 * Conventions:
 *   - Right censoring only. events[i] = 1 for an observed event (failure),
 *     0 for right-censored. Any non-zero value is treated as an event.
 *   - Times must be finite and >= 0 (parametric fits require > 0).
 *   - All fit functions return an ls_status code; on LS_OK the caller owns
 *     the result struct's heap arrays and must release them with the
 *     matching *_free function. On error the result is zeroed.
 */
#ifndef LIBSTATS_H
#define LIBSTATS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    LS_OK = 0,
    LS_ERR_INVALID = 1,    /* bad arguments (NULL, n <= 0, bad times, ...) */
    LS_ERR_NOMEM = 2,      /* allocation failure */
    LS_ERR_SINGULAR = 3,   /* singular information / Hessian matrix */
    LS_ERR_NO_CONVERGE = 4,/* optimiser did not converge */
    LS_ERR_NO_EVENTS = 5   /* no observed events: nothing is estimable */
} ls_status;

const char *ls_strerror(ls_status status);

/* ------------------------------------------------------------------ */
/* Special functions (implemented here, not taken from a stats lib)    */
/* ------------------------------------------------------------------ */

/* Regularised lower/upper incomplete gamma P(a,x), Q(a,x) = 1 - P(a,x).
 * Series expansion for x < a+1, continued fraction otherwise. */
double ls_gammainc_p(double a, double x);
double ls_gammainc_q(double a, double x);

/* Chi-square survival function P(X > x) with df degrees of freedom. */
double ls_chi2_sf(double x, double df);

/* Standard normal CDF and quantile (inverse CDF). */
double ls_norm_cdf(double z);
double ls_norm_quantile(double p);

/* ------------------------------------------------------------------ */
/* Kaplan-Meier                                                        */
/* ------------------------------------------------------------------ */

typedef struct {
    int n;              /* number of subjects */
    int n_events;       /* total observed events */
    int n_times;        /* number of distinct event times */
    double conf_level;  /* e.g. 0.95 */
    double *time;       /* distinct event times, ascending [n_times] */
    double *survival;   /* S(t) just after t */
    double *variance;   /* Greenwood variance of S(t) */
    double *std_err;    /* sqrt(variance) */
    double *ci_lower;   /* log-log transformed CI */
    double *ci_upper;
    int *n_risk;        /* subjects at risk just before t */
    int *n_event;       /* events at t */
    int *n_censored;    /* censored exactly at t (still at risk at t) */
} km_result;

/* Fit Kaplan-Meier. conf_level in (0,1), e.g. 0.95.
 * CI uses the log-log transform: with theta = log(-log S) and
 * se(theta) = sqrt(sum d/(r(r-d))) / |log S|, the interval is
 * [exp(-exp(theta + z*se)), exp(-exp(theta - z*se))], which always
 * stays inside [0,1]. Where S is 0 or 1 the CI collapses to S. */
ls_status km_fit(const double *times, const int *events, int n,
                 double conf_level, km_result *out);
void km_free(km_result *r);

/* Right-continuous step function: S(t) after any events at t.
 * Returns 1 for t before the first event time. */
double km_survival_at(const km_result *r, double t);

/* Restricted mean survival time: integral of S from 0 to tau.
 * If tau exceeds the last event time, S is held at its last value
 * (an extrapolation - prefer tau within the observed range).
 * Returns NaN for tau <= 0. */
double km_restricted_mean(const km_result *r, double tau);

/* Smallest event time with S(t) <= 0.5, or NaN if never reached. */
double km_median(const km_result *r);

/* ------------------------------------------------------------------ */
/* Log-rank test (two groups)                                          */
/* ------------------------------------------------------------------ */

typedef struct {
    double observed1;  /* events observed in group 1 */
    double expected1;  /* events expected in group 1 under H0 */
    double variance;   /* hypergeometric variance of (O1 - E1) */
    double chi2;       /* (O1 - E1)^2 / variance, 1 df */
    double p_value;    /* chi-square(1) survival function at chi2 */
} logrank_result;

/* groups[i] must be 0 or 1. Both groups need at least one subject. */
ls_status logrank_test(const double *times, const int *events,
                       const int *groups, int n, logrank_result *out);

/* ------------------------------------------------------------------ */
/* Cox proportional hazards                                            */
/* ------------------------------------------------------------------ */

typedef struct {
    int n;
    int p;                 /* number of covariates */
    int n_events;
    int iterations;        /* Newton-Raphson iterations used */
    int converged;         /* 1 if gradient/step tolerance met */
    double loglik;         /* maximised partial log-likelihood (Efron) */
    double *beta;          /* coefficients [p] */
    double *std_err;       /* SE from inverse observed information [p] */
    double *hazard_ratio;  /* exp(beta) [p] */
    double *z;             /* beta / std_err [p] */
    double *p_value;       /* two-sided Wald p-values [p] */
    /* Breslow baseline cumulative hazard at distinct event times: */
    int n_baseline;
    double *baseline_time;        /* [n_baseline] */
    double *baseline_cum_hazard;  /* H0(t) */
    double *baseline_survival;    /* exp(-H0(t)) */
} cox_result;

/* X is row-major n x p (X[i*p + j]). No intercept: it is absorbed into
 * the baseline hazard. Ties handled by the Efron approximation.
 * Newton-Raphson with step-halving; SEs from the observed information
 * (negative Hessian of the Efron partial log-likelihood) at the MLE.
 * The baseline cumulative hazard uses the Breslow estimator
 * dH0(t) = d(t) / sum_{risk set} exp(x'beta). */
ls_status cox_fit(const double *times, const int *events,
                  const double *X, int n, int p, cox_result *out);
void cox_free(cox_result *r);

/* Predicted survival S(t | x) = exp(-H0(t) * exp(x'beta)).
 * x has length r->p. H0 is a step function (0 before first event). */
double cox_predict_survival(const cox_result *r, const double *x, double t);

/* ------------------------------------------------------------------ */
/* Parametric MLE under right censoring: Weibull and lognormal         */
/* ------------------------------------------------------------------ */

typedef struct {
    double shape;       /* k > 0 */
    double scale;       /* lambda > 0 (characteristic life) */
    double se_shape;    /* delta-method SEs from observed information */
    double se_scale;
    double loglik;
    double aic;         /* 4 - 2*loglik */
    int n;
    int n_events;
    int iterations;
    int converged;
} weibull_result;

/* Weibull: R(t) = exp(-(t/lambda)^k), h(t) = (k/lambda)(t/lambda)^(k-1).
 * k < 1 decreasing hazard (infant mortality), k = 1 exponential,
 * k > 1 increasing hazard (wear-out). Times must be > 0. */
ls_status weibull_fit(const double *times, const int *events, int n,
                      weibull_result *out);

typedef struct {
    double mu;          /* mean of log T */
    double sigma;       /* sd of log T, > 0 */
    double se_mu;
    double se_sigma;
    double loglik;
    double aic;
    int n;
    int n_events;
    int iterations;
    int converged;
} lognormal_result;

/* Lognormal: log T ~ N(mu, sigma^2). Times must be > 0. */
ls_status lognormal_fit(const double *times, const int *events, int n,
                        lognormal_result *out);

/* ------------------------------------------------------------------ */
/* Reliability functions and mean life                                 */
/* ------------------------------------------------------------------ */

/* Weibull R(t), h(t); mean = lambda * Gamma(1 + 1/k) (MTTF; for a
 * repairable item under a renewal assumption this is the MTBF);
 * median = lambda * (ln 2)^(1/k). t < 0 gives R = 1, h = 0.
 * h(0) is 0 / 1/lambda / +inf for k > 1 / k = 1 / k < 1. */
double weibull_reliability(double t, double shape, double scale);
double weibull_hazard(double t, double shape, double scale);
double weibull_mean(double shape, double scale);
double weibull_median(double shape, double scale);

/* Lognormal R(t), h(t); mean = exp(mu + sigma^2/2); median = exp(mu). */
double lognormal_reliability(double t, double mu, double sigma);
double lognormal_hazard(double t, double mu, double sigma);
double lognormal_mean(double mu, double sigma);
double lognormal_median(double mu, double sigma);

/* ------------------------------------------------------------------ */
/* Bootstrap (nonparametric, resample subjects with replacement)       */
/* ------------------------------------------------------------------ */

/* Both functions below draw `reps` bootstrap resamples of the n
 * subjects (times/events, plus the covariate row for Cox) with
 * replacement, refit, and summarise the replicate estimates:
 *   *_reps_out   replicate estimates in replication order (may be
 *                NULL); KM: reps values; Cox: reps x p row-major
 *   se_out       bootstrap SE per estimate: sample sd (ddof=1) of
 *                the successful replicates (may be NULL; Cox: [p])
 *   ci_lo/ci_hi  percentile interval at `level` (e.g. 0.95):
 *                type-7 linear-interpolation quantiles of the
 *                successful replicates (either may be NULL; Cox:
 *                [p]). Plain percentile, not BCa/studentised.
 *   n_failed_out number of failed replications (may be NULL)
 *
 * Failed replications: a resample can be inestimable -- no events,
 * singular Cox information, or separation / non-convergence. Such
 * replications are counted in *n_failed_out, left as NaN in
 * *_reps_out (whole row for Cox), and excluded from the SE/CI,
 * which use successful replications only. A non-trivial failure
 * rate is itself diagnostic (sparse events / separation); do not
 * silently quote the SE without it. If fewer than 2 replications
 * succeed, se_out/ci_* are set to NaN and LS_ERR_NO_CONVERGE is
 * returned (replicate output and failure count are still filled).
 * If the original data have no events, LS_ERR_NO_EVENTS is returned
 * before any resampling.
 *
 * Parallelism / determinism: replications run in parallel under
 * OpenMP (n_threads <= 0 = all cores, 1 = sequential, >1 capped at
 * the OpenMP maximum and at reps; ignored in OPENMP=0 builds).
 * libstats has no public RNG; the bootstrap carries an internal
 * splitmix64 generator, and replication r uses a stream derived
 * from (seed, r) by splitmix64-style seed splitting, writing only
 * its own replicate row. SEs/CIs are merged sequentially in
 * replication order, so all outputs are bitwise identical for any
 * thread count. */

ls_status ls_bootstrap_km_rmst(const double *times, const int *events,
                               int n, double tau, int reps,
                               uint64_t seed, int n_threads,
                               double *reps_out, double *se_out,
                               double *ci_lo, double *ci_hi,
                               double level, int *n_failed_out);

ls_status ls_bootstrap_cox_coef(const double *times, const int *events,
                                const double *X, int n, int p, int reps,
                                uint64_t seed, int n_threads,
                                double *beta_reps_out, double *se_out,
                                double *ci_lo, double *ci_hi,
                                double level, int *n_failed_out);

#ifdef __cplusplus
}
#endif

#endif /* LIBSTATS_H */
