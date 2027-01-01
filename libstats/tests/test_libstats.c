/*
 * libstats tests: hand-computed small examples + fixed-seed simulation
 * parameter recovery. Every expected value below is either derived by
 * hand in the comments or is the known simulation truth.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "libstats.h"

static int checks = 0;
static int failures = 0;

#define CHECK(cond, msg)                                                \
    do {                                                                \
        checks++;                                                       \
        if (!(cond)) {                                                  \
            failures++;                                                 \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);        \
        }                                                               \
    } while (0)

#define CHECK_CLOSE(got, want, tol, msg)                                \
    do {                                                                \
        checks++;                                                       \
        double g_ = (got), w_ = (want);                                 \
        if (!(fabs(g_ - w_) <= (tol))) {                                \
            failures++;                                                 \
            printf("FAIL %s:%d: %s (got %.10g, want %.10g, tol %.3g)\n", \
                   __FILE__, __LINE__, msg, g_, w_, (double)(tol));     \
        }                                                               \
    } while (0)

/* ---- fixed-seed RNG (splitmix64) ---- */
static unsigned long long rng_state;

static void rng_seed(unsigned long long s) { rng_state = s; }

static double rng_uniform(void) /* (0,1) */
{
    rng_state += 0x9E3779B97F4A7C15ULL;
    unsigned long long z = rng_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return ((double)(z >> 11) + 0.5) / 9007199254740992.0;
}

static double rng_normal(void)
{
    double u1 = rng_uniform();
    double u2 = rng_uniform();
    return sqrt(-2.0 * log(u1)) * cos(2.0 * 3.141592653589793 * u2);
}

static double rng_exponential(double rate)
{
    return -log(rng_uniform()) / rate;
}

/* ---- special functions ---- */
static void test_special(void)
{
    printf("[special functions]\n");
    /* Standard chi-square 95th percentiles. */
    CHECK_CLOSE(ls_chi2_sf(3.841458820694124, 1.0), 0.05, 1e-9,
                "chi2_sf df=1");
    CHECK_CLOSE(ls_chi2_sf(5.991464547107979, 2.0), 0.05, 1e-9,
                "chi2_sf df=2");
    CHECK_CLOSE(ls_chi2_sf(18.307038053275146, 10.0), 0.05, 1e-9,
                "chi2_sf df=10");
    CHECK_CLOSE(ls_chi2_sf(0.0, 3.0), 1.0, 0.0, "chi2_sf(0)=1");
    CHECK_CLOSE(ls_gammainc_p(2.5, 3.1) + ls_gammainc_q(2.5, 3.1), 1.0,
                1e-12, "P+Q=1");
    CHECK_CLOSE(ls_norm_quantile(0.975), 1.959963984540054, 1e-9,
                "norm quantile 0.975");
    CHECK_CLOSE(ls_norm_quantile(0.001), -3.090232306167813, 1e-9,
                "norm quantile 0.001");
    CHECK_CLOSE(ls_norm_cdf(0.0), 0.5, 1e-15, "norm cdf 0");
    CHECK_CLOSE(ls_norm_cdf(ls_norm_quantile(0.83)), 0.83, 1e-12,
                "norm cdf/quantile round trip");
}

/* ---- Kaplan-Meier, hand-computed ----
 * times:  1     2     2      3     4      5
 * event:  1     1     0      1     0      1
 * t=1: r=6 d=1  S=5/6=0.83333
 * t=2: r=5 d=1  S=5/6*4/5=0.66667
 *      Greenwood sum = 1/(6*5)+1/(5*4)=1/12, var=(2/3)^2/12=0.037037
 *      log-log 95% CI = [0.194617, 0.904434] (hand-derived)
 * t=3: r=3 d=1  S=0.66667*2/3=0.44444
 *      sum += 1/(3*2)=1/6 -> 1/4, var=(4/9)^2/4=0.049383
 *      log-log 95% CI = [0.066187, 0.784908]
 * t=5: r=1 d=1  S=0
 * Restricted mean to tau=4: 1 + 5/6 + 2/3 + 4/9 = 2.94444
 * Median = 3 (first S <= 0.5). */
static void test_km(void)
{
    printf("[kaplan-meier]\n");
    double times[] = {1, 2, 2, 3, 4, 5};
    int events[] = {1, 1, 0, 1, 0, 1};
    km_result r;
    CHECK(km_fit(times, events, 6, 0.95, &r) == LS_OK, "km_fit ok");
    CHECK(r.n_times == 4, "km n_times");
    CHECK_CLOSE(r.survival[0], 5.0 / 6.0, 1e-12, "S(1)");
    CHECK_CLOSE(r.survival[1], 2.0 / 3.0, 1e-12, "S(2)");
    CHECK_CLOSE(r.survival[2], 4.0 / 9.0, 1e-12, "S(3)");
    CHECK_CLOSE(r.survival[3], 0.0, 1e-12, "S(5)");
    CHECK(r.n_risk[1] == 5 && r.n_event[1] == 1 && r.n_censored[1] == 1,
          "risk/event/censored at t=2");
    CHECK_CLOSE(r.variance[1], 0.037037037037037, 1e-12,
                "Greenwood var at t=2");
    CHECK_CLOSE(r.std_err[1], 0.192450089729875, 1e-12,
                "Greenwood se at t=2");
    CHECK_CLOSE(r.variance[2], 0.049382716049383, 1e-12,
                "Greenwood var at t=3");
    CHECK_CLOSE(r.ci_lower[1], 0.194616636806235, 1e-9, "log-log CI lo t=2");
    CHECK_CLOSE(r.ci_upper[1], 0.904434164322516, 1e-9, "log-log CI hi t=2");
    CHECK_CLOSE(r.ci_lower[2], 0.066186753146412, 1e-9, "log-log CI lo t=3");
    CHECK_CLOSE(r.ci_upper[2], 0.784908367147959, 1e-9, "log-log CI hi t=3");
    CHECK_CLOSE(km_survival_at(&r, 0.5), 1.0, 0.0, "S before first event");
    CHECK_CLOSE(km_survival_at(&r, 2.5), 2.0 / 3.0, 1e-12, "S(2.5) step");
    CHECK_CLOSE(km_restricted_mean(&r, 4.0), 2.944444444444445, 1e-12,
                "restricted mean tau=4");
    CHECK_CLOSE(km_median(&r), 3.0, 0.0, "km median");
    km_free(&r);

    int all_cens[] = {0, 0, 0, 0, 0, 0};
    CHECK(km_fit(times, all_cens, 6, 0.95, &r) == LS_ERR_NO_EVENTS,
          "km all censored -> NO_EVENTS");
    CHECK(km_fit(times, events, 6, 1.5, &r) == LS_ERR_INVALID,
          "km bad conf level -> INVALID");
}

/* ---- log-rank ----
 * Hand example: group 1 fails at 1,2,3; group 0 fails at 4,5,6.
 *   t=1: r=6 r1=3 E1+=0.50 V+=3*3*1*5/(36*5)=0.2500
 *   t=2: r=5 r1=2 E1+=0.40 V+=2*3*1*4/(25*4)=0.2400
 *   t=3: r=4 r1=1 E1+=0.25 V+=1*3*1*3/(16*3)=0.1875
 *   t>=4: r1=0, no contribution.
 * O1=3, E1=1.15, V=0.6775, chi2=(1.85)^2/0.6775=5.05166, p=0.024602. */
static void test_logrank(void)
{
    printf("[log-rank]\n");
    double times[] = {1, 2, 3, 4, 5, 6};
    int events[] = {1, 1, 1, 1, 1, 1};
    int groups[] = {1, 1, 1, 0, 0, 0};
    logrank_result r;
    CHECK(logrank_test(times, events, groups, 6, &r) == LS_OK,
          "logrank ok");
    CHECK_CLOSE(r.observed1, 3.0, 1e-12, "logrank O1");
    CHECK_CLOSE(r.expected1, 1.15, 1e-12, "logrank E1");
    CHECK_CLOSE(r.variance, 0.6775, 1e-12, "logrank V");
    CHECK_CLOSE(r.chi2, 5.051660516605167, 1e-9, "logrank chi2");
    CHECK_CLOSE(r.p_value, 0.024602349953642, 1e-9, "logrank p");

    /* Identical groups: O1 = E1 exactly, chi2 = 0, p = 1. */
    double t2[] = {1, 2, 3, 1, 2, 3};
    int g2[] = {1, 1, 1, 0, 0, 0};
    CHECK(logrank_test(t2, events, g2, 6, &r) == LS_OK, "logrank ident ok");
    CHECK_CLOSE(r.chi2, 0.0, 1e-12, "logrank identical chi2=0");
    CHECK_CLOSE(r.p_value, 1.0, 1e-12, "logrank identical p=1");

    /* Simulation: hazard ratio 2, n=600, uniform censoring.
     * Must separate decisively. */
    rng_seed(20270101ULL);
    int n = 600;
    double *st = malloc((size_t)n * sizeof(double));
    int *se = malloc((size_t)n * sizeof(int));
    int *sg = malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) {
        sg[i] = i % 2;
        double rate = sg[i] ? 0.04 : 0.02;
        double t_event = rng_exponential(rate);
        double t_cens = 100.0 * rng_uniform();
        if (t_event <= t_cens) {
            st[i] = t_event;
            se[i] = 1;
        } else {
            st[i] = t_cens;
            se[i] = 0;
        }
    }
    CHECK(logrank_test(st, se, sg, n, &r) == LS_OK, "logrank sim ok");
    printf("  sim HR=2: chi2=%.2f p=%.3g (O1=%.0f E1=%.1f)\n", r.chi2,
           r.p_value, r.observed1, r.expected1);
    CHECK(r.p_value < 1e-6, "logrank sim separates HR=2");
    CHECK(r.observed1 > r.expected1, "logrank sim direction");
    free(st);
    free(se);
    free(sg);

    int bad_group[] = {1, 1, 1, 0, 0, 2};
    CHECK(logrank_test(times, events, bad_group, 6, &r) == LS_ERR_INVALID,
          "logrank bad group -> INVALID");
}

/* ---- parametric known values + recovery ---- */
static void test_parametric_known(void)
{
    printf("[parametric known values]\n");
    /* Weibull k=2, lambda=100: R(100)=e^-1, h(100)=2/100=0.02,
     * mean=100*Gamma(1.5)=100*sqrt(pi)/2=88.622693,
     * median=100*sqrt(ln2)=83.255461. */
    CHECK_CLOSE(weibull_reliability(100, 2, 100), exp(-1.0), 1e-12,
                "weibull R(lambda)=e^-1");
    CHECK_CLOSE(weibull_hazard(100, 2, 100), 0.02, 1e-12, "weibull h");
    CHECK_CLOSE(weibull_mean(2, 100), 88.6226925452758, 1e-9,
                "weibull mean/MTBF k=2");
    CHECK_CLOSE(weibull_median(2, 100), 83.2554611157608, 1e-9,
                "weibull median k=2");
    /* Exponential special case k=1, lambda=50: mean 50, h=0.02 const. */
    CHECK_CLOSE(weibull_mean(1, 50), 50.0, 1e-12, "exponential mean");
    CHECK_CLOSE(weibull_hazard(10, 1, 50), 0.02, 1e-12, "exponential h");
    CHECK_CLOSE(weibull_hazard(1000, 1, 50), 0.02, 1e-12,
                "exponential h constant");
    CHECK_CLOSE(weibull_reliability(0, 0.5, 100), 1.0, 0.0, "R(0)=1");
    CHECK(isinf(weibull_hazard(0, 0.5, 100)), "h(0)=inf for k<1");
    CHECK_CLOSE(weibull_hazard(0, 2, 100), 0.0, 0.0, "h(0)=0 for k>1");

    /* Lognormal mu=0, sigma=1: R(1)=0.5, median=1, mean=e^0.5,
     * h(1)=phi(0)/0.5=0.797884561. */
    CHECK_CLOSE(lognormal_reliability(1, 0, 1), 0.5, 1e-12, "lognorm R");
    CHECK_CLOSE(lognormal_median(0, 1), 1.0, 1e-12, "lognorm median");
    CHECK_CLOSE(lognormal_mean(0, 1), 1.648721270700128, 1e-12,
                "lognorm mean");
    CHECK_CLOSE(lognormal_hazard(1, 0, 1), 0.797884560802865, 1e-12,
                "lognorm h");
}

static void test_weibull_recovery(void)
{
    printf("[weibull MLE recovery, censored]\n");
    rng_seed(424242ULL);
    int n = 2000;
    double k_true = 1.5, lam_true = 100.0;
    double *t = malloc((size_t)n * sizeof(double));
    int *e = malloc((size_t)n * sizeof(int));
    int n_cens = 0;
    for (int i = 0; i < n; i++) {
        double t_event = lam_true * pow(-log(rng_uniform()), 1.0 / k_true);
        double t_cens = 300.0 * rng_uniform();
        if (t_event <= t_cens) {
            t[i] = t_event;
            e[i] = 1;
        } else {
            t[i] = t_cens;
            e[i] = 0;
            n_cens++;
        }
    }
    weibull_result r;
    CHECK(weibull_fit(t, e, n, &r) == LS_OK, "weibull_fit ok");
    printf("  true k=%.2f lambda=%.0f | fit k=%.4f (se %.4f) "
           "lambda=%.2f (se %.2f), censored %d/%d, iters %d\n",
           k_true, lam_true, r.shape, r.se_shape, r.scale, r.se_scale,
           n_cens, n, r.iterations);
    printf("  fitted MTBF=%.2f (true %.2f), loglik=%.2f AIC=%.2f\n",
           weibull_mean(r.shape, r.scale),
           weibull_mean(k_true, lam_true), r.loglik, r.aic);
    CHECK_CLOSE(r.shape, k_true, 0.18, "weibull shape recovered");
    CHECK_CLOSE(r.scale, lam_true, 12.0, "weibull scale recovered");
    CHECK(r.se_shape > 0.0 && r.se_shape < 0.15, "weibull se_shape sane");
    CHECK(r.se_scale > 0.0 && r.se_scale < 10.0, "weibull se_scale sane");
    CHECK(fabs(r.shape - k_true) < 3.5 * r.se_shape,
          "weibull shape within 3.5 SE of truth");
    CHECK(fabs(r.scale - lam_true) < 3.5 * r.se_scale,
          "weibull scale within 3.5 SE of truth");
    CHECK_CLOSE(weibull_mean(r.shape, r.scale),
                weibull_mean(k_true, lam_true), 12.0, "weibull MTBF close");
    free(t);
    free(e);

    /* Zero time must be rejected for parametric fits. */
    double bad_t[] = {1, 0, 3};
    int bad_e[] = {1, 1, 1};
    CHECK(weibull_fit(bad_t, bad_e, 3, &r) == LS_ERR_INVALID,
          "weibull t=0 -> INVALID");
}

static void test_lognormal_recovery(void)
{
    printf("[lognormal MLE recovery, censored]\n");
    rng_seed(987654321ULL);
    int n = 2000;
    double mu_true = 4.0, sigma_true = 0.5;
    double *t = malloc((size_t)n * sizeof(double));
    int *e = malloc((size_t)n * sizeof(int));
    int n_cens = 0;
    for (int i = 0; i < n; i++) {
        double t_event = exp(mu_true + sigma_true * rng_normal());
        double t_cens = 200.0 * rng_uniform();
        if (t_event <= t_cens) {
            t[i] = t_event;
            e[i] = 1;
        } else {
            t[i] = t_cens;
            e[i] = 0;
            n_cens++;
        }
    }
    lognormal_result r;
    CHECK(lognormal_fit(t, e, n, &r) == LS_OK, "lognormal_fit ok");
    printf("  true mu=%.2f sigma=%.2f | fit mu=%.4f (se %.4f) "
           "sigma=%.4f (se %.4f), censored %d/%d, iters %d\n",
           mu_true, sigma_true, r.mu, r.se_mu, r.sigma, r.se_sigma,
           n_cens, n, r.iterations);
    CHECK_CLOSE(r.mu, mu_true, 0.09, "lognormal mu recovered");
    CHECK_CLOSE(r.sigma, sigma_true, 0.07, "lognormal sigma recovered");
    CHECK(fabs(r.mu - mu_true) < 3.5 * r.se_mu,
          "lognormal mu within 3.5 SE");
    CHECK(fabs(r.sigma - sigma_true) < 3.5 * r.se_sigma,
          "lognormal sigma within 3.5 SE");
    free(t);
    free(e);
}

/* ---- Cox PH recovery ----
 * x1 ~ Bernoulli(0.5), x2 ~ N(0,1), beta = (log 2, -0.5) so HR1 = 2.
 * Baseline hazard constant 0.02: T = Exp(rate 0.02 * exp(x'beta)).
 * Censoring Uniform(0, 90). True H0(t) = 0.02 t, so H0(50) = 1. */
static void test_cox(void)
{
    printf("[cox PH recovery]\n");
    rng_seed(13579ULL);
    int n = 1200, p = 2;
    double beta_true[2] = {log(2.0), -0.5};
    double *t = malloc((size_t)n * sizeof(double));
    double *t_tied = malloc((size_t)n * sizeof(double));
    int *e = malloc((size_t)n * sizeof(int));
    double *X = malloc((size_t)n * (size_t)p * sizeof(double));
    int n_cens = 0;
    for (int i = 0; i < n; i++) {
        double x1 = rng_uniform() < 0.5 ? 1.0 : 0.0;
        double x2 = rng_normal();
        X[i * p + 0] = x1;
        X[i * p + 1] = x2;
        double xb = beta_true[0] * x1 + beta_true[1] * x2;
        double t_event = rng_exponential(0.02 * exp(xb));
        double t_cens = 90.0 * rng_uniform();
        if (t_event <= t_cens) {
            t[i] = t_event;
            e[i] = 1;
        } else {
            t[i] = t_cens;
            e[i] = 0;
            n_cens++;
        }
        t_tied[i] = ceil(t[i]); /* integer times: heavy ties for Efron */
        if (t_tied[i] < 1.0)
            t_tied[i] = 1.0;
    }

    cox_result r;
    CHECK(cox_fit(t, e, X, n, p, &r) == LS_OK, "cox_fit ok");
    printf("  true beta=(%.4f, %.4f) HR=(2.00, %.3f) | fit "
           "beta=(%.4f, %.4f) se=(%.4f, %.4f) HR=(%.3f, %.3f) "
           "p=(%.3g, %.3g), censored %d/%d, iters %d\n",
           beta_true[0], beta_true[1], exp(beta_true[1]), r.beta[0],
           r.beta[1], r.std_err[0], r.std_err[1], r.hazard_ratio[0],
           r.hazard_ratio[1], r.p_value[0], r.p_value[1], n_cens, n,
           r.iterations);
    CHECK(r.converged == 1, "cox converged");
    CHECK_CLOSE(r.beta[0], beta_true[0], 0.22, "cox beta1 recovered");
    CHECK_CLOSE(r.beta[1], beta_true[1], 0.22, "cox beta2 recovered");
    CHECK(r.hazard_ratio[0] > 1.55 && r.hazard_ratio[0] < 2.6,
          "cox HR1 near 2");
    CHECK(fabs(r.beta[0] - beta_true[0]) < 3.5 * r.std_err[0],
          "cox beta1 within 3.5 SE");
    CHECK(fabs(r.beta[1] - beta_true[1]) < 3.5 * r.std_err[1],
          "cox beta2 within 3.5 SE");
    CHECK(r.std_err[0] > 0.02 && r.std_err[0] < 0.25, "cox se sane");
    CHECK(r.p_value[0] < 0.001 && r.p_value[1] < 0.001, "cox p small");

    /* Breslow baseline: H0(50) should be near 0.02*50 = 1. */
    double h0_50 = 0.0;
    for (int k = 0; k < r.n_baseline && r.baseline_time[k] <= 50.0; k++)
        h0_50 = r.baseline_cum_hazard[k];
    printf("  Breslow H0(50)=%.3f (true 1.000), baseline points %d\n",
           h0_50, r.n_baseline);
    CHECK_CLOSE(h0_50, 1.0, 0.35, "cox Breslow H0(50) near 1");
    int monotone = 1;
    for (int k = 1; k < r.n_baseline; k++) {
        if (r.baseline_cum_hazard[k] < r.baseline_cum_hazard[k - 1])
            monotone = 0;
        if (r.baseline_survival[k] > r.baseline_survival[k - 1])
            monotone = 0;
    }
    CHECK(monotone, "baseline H0 monotone, S0 antitone");
    double x_ref[2] = {0.0, 0.0};
    double x_trt[2] = {1.0, 0.0};
    double s_ref = cox_predict_survival(&r, x_ref, 50.0);
    double s_trt = cox_predict_survival(&r, x_trt, 50.0);
    printf("  S(50|x1=0)=%.3f S(50|x1=1)=%.3f (true %.3f / %.3f)\n",
           s_ref, s_trt, exp(-1.0), exp(-2.0));
    CHECK(s_trt < s_ref, "cox predicted survival ordering");
    CHECK_CLOSE(s_ref, exp(-1.0), 0.15, "cox S(50|ref) near e^-1");
    cox_free(&r);

    /* Same data with times rounded up to integers: many ties.
     * Efron handling should still recover beta. */
    CHECK(cox_fit(t_tied, e, X, n, p, &r) == LS_OK, "cox tied fit ok");
    printf("  tied (Efron): beta=(%.4f, %.4f) HR=(%.3f, %.3f)\n",
           r.beta[0], r.beta[1], r.hazard_ratio[0], r.hazard_ratio[1]);
    CHECK_CLOSE(r.beta[0], beta_true[0], 0.25, "cox tied beta1 recovered");
    CHECK_CLOSE(r.beta[1], beta_true[1], 0.25, "cox tied beta2 recovered");
    cox_free(&r);

    /* Constant covariate is unidentifiable (absorbed by baseline):
     * information is exactly zero -> singular. */
    double *X_const = malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++)
        X_const[i] = 1.0;
    CHECK(cox_fit(t, e, X_const, n, 1, &r) == LS_ERR_SINGULAR,
          "cox constant covariate -> SINGULAR");
    free(X_const);
    free(t);
    free(t_tied);
    free(e);
    free(X);
}

int main(void)
{
    test_special();
    test_km();
    test_logrank();
    test_parametric_known();
    test_weibull_recovery();
    test_lognormal_recovery();
    test_cox();
    printf("\n%d checks, %d failures: %s\n", checks, failures,
           failures == 0 ? "ALL PASS" : "FAILURES PRESENT");
    return failures == 0 ? 0 : 1;
}
