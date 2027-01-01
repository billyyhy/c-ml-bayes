/* Multithreading: results must be bitwise identical for any thread
 * count (per-chain / per-rep seed splitting), plus a statistical
 * sanity check that the parallel path still samples the right
 * posterior. Also passes in OPENMP=0 builds (n_threads ignored,
 * everything sequential, still bitwise equal). */
#include "bayes.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int fails = 0;
#define CHECK(name,cond) do{ printf("%-52s %s\n",name,(cond)?"PASS":"FAIL"); if(!(cond))fails++; }while(0)

static int nuts_identical(const BayesNutsResult *a, const BayesNutsResult *b) {
    size_t nd = (size_t)a->chains * a->n_draws * a->dim;
    return a->chains == b->chains && a->n_draws == b->n_draws && a->dim == b->dim
        && memcmp(a->draws, b->draws, nd * sizeof(double)) == 0
        && memcmp(a->accept_rate, b->accept_rate, a->chains * sizeof(double)) == 0
        && memcmp(a->step_size, b->step_size, a->chains * sizeof(double)) == 0
        && memcmp(a->divergences, b->divergences, a->chains * sizeof(int)) == 0
        && memcmp(a->treedepth_hits, b->treedepth_hits, a->chains * sizeof(int)) == 0;
}

/* Thread-safe generic logpost: correlated Gaussian, ctx read-only. */
typedef struct { int dim; double rho; } CorrCtx;
static double corr_logpost(const double *th, double *g, void *ctx_) {
    const CorrCtx *c = ctx_;
    /* Sigma = (1-rho) I + rho J; precision has closed form. */
    int d = c->dim; double rho = c->rho;
    double a = 1.0 / (1.0 - rho);
    double b = -rho / ((1.0 - rho) * (1.0 + (d - 1) * rho));
    double sum = 0, ss = 0;
    for (int j = 0; j < d; j++) { sum += th[j]; ss += th[j] * th[j]; }
    for (int j = 0; j < d; j++) g[j] = -(a * th[j] + b * sum);
    return -0.5 * (a * ss + b * sum * sum);
}

/* SBC callbacks: normal-normal conjugate, exact posterior draws.
 * Stateless / ctx-free, hence thread-safe. */
static void sbc_prior(double *theta, int dim, BayesRng *rng, void *ctx) {
    (void)dim; (void)ctx; theta[0] = 2.0 * bayes_rng_normal(rng); /* N(0,4) */
}
static void *sbc_sim(const double *theta, int dim, BayesRng *rng, void *ctx) {
    (void)dim; (void)ctx;
    int n = 20; double *y = malloc((n + 1) * sizeof(double));
    y[0] = n;
    for (int i = 0; i < n; i++) y[i + 1] = theta[0] + bayes_rng_normal(rng);
    return y;
}
static int sbc_fit(void *data, int dim, int S, BayesRng *rng,
                   double *draws_out, void *ctx) {
    (void)dim; (void)ctx;
    double *y = data; int n = (int)y[0]; double ybar = 0;
    for (int i = 0; i < n; i++) ybar += y[i + 1];
    ybar /= n;
    /* prior N(0,4), sigma=1: post var = 1/(n+1/4), mean = var*n*ybar */
    double var = 1.0 / (n + 0.25), mean = var * n * ybar;
    for (int s = 0; s < S; s++) draws_out[s] = mean + sqrt(var) * bayes_rng_normal(rng);
    return 0;
}

int main(void) {
    BayesRng rng; bayes_rng_seed(&rng, 987654);

    /* ---- batch logistic: 1 vs 4 vs 0 (default parallel) threads ---- */
    int n = 400, P = 4;
    double beta_true[4] = {-0.5, 1.2, -0.8, 0.6};
    double *X = malloc((size_t)n * P * sizeof(double));
    double *y = malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) {
        X[i * P] = 1.0; double eta = beta_true[0];
        for (int j = 1; j < P; j++) {
            X[i * P + j] = bayes_rng_normal(&rng);
            eta += X[i * P + j] * beta_true[j];
        }
        y[i] = bayes_rng_uniform(&rng) < 1.0 / (1.0 + exp(-eta)) ? 1 : 0;
    }
    BayesBatchModel *m = bayes_batch_model_new(BAYES_BATCH_LOGISTIC, y, X, NULL, n, P, 0, 0);
    CHECK("batch model created", m != NULL);
    BayesNutsResult r1, r4, r0;
    BayesNutsConfig c1 = {0, 4, 300, 300, 10, 0.85, 31337, 0, 1};
    BayesNutsConfig c4 = c1; c4.n_threads = 4;
    BayesNutsConfig c0 = c1; c0.n_threads = 0;
    /* NB: keep calls out of CHECK -- the macro evaluates cond twice. */
    int rc = bayes_nuts_sample_batch(m, &c1, NULL, &r1)
           | bayes_nuts_sample_batch(m, &c4, NULL, &r4)
           | bayes_nuts_sample_batch(m, &c0, NULL, &r0);
    CHECK("batch nuts rc", rc == 0);
    CHECK("batch logistic 1 vs 4 threads bitwise", nuts_identical(&r1, &r4));
    CHECK("batch logistic 1 vs 0 (default) bitwise", nuts_identical(&r1, &r0));
    double mean[4], sd[4];
    bayes_posterior_mean_sd(r4.draws, 4, 300, P, mean, sd);
    printf("batch logistic beta=(%.3f,%.3f,%.3f,%.3f) true=(-0.5,1.2,-0.8,0.6) div=%d+%d+%d+%d\n",
           mean[0], mean[1], mean[2], mean[3],
           r4.divergences[0], r4.divergences[1], r4.divergences[2], r4.divergences[3]);
    int rec = 1;
    for (int j = 0; j < P; j++) if (fabs(mean[j] - beta_true[j]) > 0.3) rec = 0;
    CHECK("batch logistic posterior mean near truth", rec);
    bayes_nuts_result_free(&r1); bayes_nuts_result_free(&r4); bayes_nuts_result_free(&r0);
    bayes_batch_model_free(m);

    /* ---- batch dispatch family (hier): clone ctx shares read-only data ---- */
    int G = 4, hn = 160, hP = 2;
    double *hX = malloc((size_t)hn * hP * sizeof(double));
    double *hy = malloc(hn * sizeof(double));
    int *t_idx = malloc(hn * sizeof(int));
    double a_true[4] = {-0.8, -0.2, 0.4, 1.0};
    for (int i = 0; i < hn; i++) {
        t_idx[i] = i % G;
        hX[i * hP] = bayes_rng_normal(&rng);
        hX[i * hP + 1] = bayes_rng_normal(&rng);
        double eta = a_true[t_idx[i]] + 0.9 * hX[i * hP] - 0.6 * hX[i * hP + 1];
        hy[i] = bayes_rng_uniform(&rng) < 1.0 / (1.0 + exp(-eta)) ? 1 : 0;
    }
    BayesBatchModel *hm = bayes_batch_model_new(BAYES_BATCH_HIER_LOGISTIC,
                                                hy, hX, t_idx, hn, hP, G, 0);
    CHECK("batch hier model created", hm != NULL);
    BayesNutsConfig hc1 = {0, 4, 200, 200, 10, 0.85, 777, 0, 1};
    BayesNutsConfig hc4 = hc1; hc4.n_threads = 4;
    BayesNutsResult hr1, hr4;
    rc = bayes_nuts_sample_batch(hm, &hc1, NULL, &hr1)
       | bayes_nuts_sample_batch(hm, &hc4, NULL, &hr4);
    CHECK("batch hier rc", rc == 0);
    CHECK("batch hier (dispatch) 1 vs 4 bitwise", nuts_identical(&hr1, &hr4));
    bayes_nuts_result_free(&hr1); bayes_nuts_result_free(&hr4);
    bayes_batch_model_free(hm);
    free(hX); free(hy); free(t_idx);

    /* ---- generic NUTS, thread-safe logpost: 1 vs 4 vs 0 ---- */
    CorrCtx cc = {5, 0.7};
    BayesNutsConfig g1 = {5, 4, 500, 500, 10, 0.85, 424242, 0, 1};
    BayesNutsConfig g4 = g1; g4.n_threads = 4;
    BayesNutsConfig g0 = g1; g0.n_threads = 0;   /* generic: 0 = sequential */
    BayesNutsResult gr1, gr4, gr0;
    bayes_nuts_sample(corr_logpost, &cc, &g1, NULL, &gr1);
    bayes_nuts_sample(corr_logpost, &cc, &g4, NULL, &gr4);
    bayes_nuts_sample(corr_logpost, &cc, &g0, NULL, &gr0);
    CHECK("generic NUTS 1 vs 4 threads bitwise", nuts_identical(&gr1, &gr4));
    CHECK("generic NUTS 1 vs 0 threads bitwise", nuts_identical(&gr1, &gr0));
    double gm[5], gsd[5];
    bayes_posterior_mean_sd(gr4.draws, 4, 500, 5, gm, gsd);
    printf("generic NUTS mean0=%.3f sd0=%.3f (true 0/1)\n", gm[0], gsd[0]);
    CHECK("generic NUTS posterior near truth",
          fabs(gm[0]) < 0.2 && fabs(gsd[0] - 1.0) < 0.2);
    bayes_nuts_result_free(&gr1); bayes_nuts_result_free(&gr4); bayes_nuts_result_free(&gr0);

    /* ---- HMC: 1 vs 4 ---- */
    BayesHmcConfig h1 = {5, 4, 500, 1000, 16, 0.12, 13579, 1};
    BayesHmcConfig h4 = h1; h4.n_threads = 4;
    BayesHmcResult hmr1, hmr4;
    bayes_hmc_sample(corr_logpost, &cc, &h1, NULL, &hmr1);
    bayes_hmc_sample(corr_logpost, &cc, &h4, NULL, &hmr4);
    size_t hnd = (size_t)4 * 1000 * 5;
    CHECK("HMC 1 vs 4 threads bitwise",
          memcmp(hmr1.draws, hmr4.draws, hnd * sizeof(double)) == 0
          && memcmp(hmr1.accept_rate, hmr4.accept_rate, 4 * sizeof(double)) == 0
          && memcmp(hmr1.divergences, hmr4.divergences, 4 * sizeof(int)) == 0);
    double hm_[5], hsd[5];
    bayes_posterior_mean_sd(hmr4.draws, 4, 1000, 5, hm_, hsd);
    printf("HMC mean0=%.3f sd0=%.3f accept=%.3f (true 0/1)\n",
           hm_[0], hsd[0], hmr4.accept_rate[0]);
    CHECK("HMC posterior near truth", fabs(hm_[0]) < 0.2 && fabs(hsd[0] - 1.0) < 0.2);
    bayes_hmc_result_free(&hmr1); bayes_hmc_result_free(&hmr4);

    /* ---- SBC mt: 1 vs 4 vs 0 vs sequential wrapper ---- */
    BayesSbcResult s1, s4, s0, sseq;
    rc = bayes_sbc_run_mt(1, 400, 99, 10, 20270101, 1,
                          sbc_prior, sbc_sim, sbc_fit, NULL, &s1)
       | bayes_sbc_run_mt(1, 400, 99, 10, 20270101, 4,
                          sbc_prior, sbc_sim, sbc_fit, NULL, &s4)
       | bayes_sbc_run_mt(1, 400, 99, 10, 20270101, 0,
                          sbc_prior, sbc_sim, sbc_fit, NULL, &s0)
       | bayes_sbc_run(1, 400, 99, 10, 20270101,
                       sbc_prior, sbc_sim, sbc_fit, NULL, &sseq);
    CHECK("sbc rc", rc == 0);
    printf("sbc chi2=%.4f df=%d\n", s4.chi2, s4.df);
    CHECK("SBC mt 1 vs 4 chi2/counts bitwise",
          memcmp(&s1.chi2, &s4.chi2, sizeof(double)) == 0
          && memcmp(s1.rank_frac, s4.rank_frac, 10 * sizeof(double)) == 0);
    CHECK("SBC mt 1 vs 0 (default) bitwise",
          memcmp(&s1.chi2, &s0.chi2, sizeof(double)) == 0
          && memcmp(s1.rank_frac, s0.rank_frac, 10 * sizeof(double)) == 0);
    CHECK("SBC sequential wrapper == mt 1 thread",
          memcmp(&s1.chi2, &sseq.chi2, sizeof(double)) == 0
          && memcmp(s1.rank_frac, sseq.rank_frac, 10 * sizeof(double)) == 0);
    CHECK("SBC chi2 consistent with uniform (df=9)", s4.chi2 < 25.0);
    bayes_sbc_result_free(&s1); bayes_sbc_result_free(&s4);
    bayes_sbc_result_free(&s0); bayes_sbc_result_free(&sseq);

    free(X); free(y);
    printf(fails ? "\n%d FAILURES\n" : "\nALL PASS\n", fails);
    return fails ? 1 : 0;
}
