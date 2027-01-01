#include "bayes.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int fails = 0;
#define CHECK(name,cond) do{ printf("%-52s %s\n",name,(cond)?"PASS":"FAIL"); if(!(cond))fails++; }while(0)

/* Scaled relative diff: |a-b| / max(1,|b|). Tolerance 1e-9 covers the
 * -ffast-math reassociation + vectorized exp/log1p in models_batch.c
 * vs the scalar models2.c logposts; observed values are printed. */
static double scaled_rel(double a, double b) {
    double d = fabs(a - b), s = fabs(b);
    return d / (s > 1.0 ? s : 1.0);
}

int main(void) {
    BayesRng rng; bayes_rng_seed(&rng, 4242);
    int n = 60, P = 4;
    double *X = malloc((size_t)n * P * sizeof(double));
    double *ybin = malloc(n * sizeof(double));
    double *ycnt = malloc(n * sizeof(double));
    double *ycon = malloc(n * sizeof(double));
    double beta_true[4] = {-0.4, 1.2, -0.8, 0.5};
    for (int i = 0; i < n; i++) {
        X[i * P] = 1.0;
        for (int j = 1; j < P; j++) X[i * P + j] = bayes_rng_normal(&rng);
        double eta = 0;
        for (int j = 0; j < P; j++) eta += X[i * P + j] * beta_true[j];
        ybin[i] = bayes_rng_uniform(&rng) < 1.0 / (1.0 + exp(-eta)) ? 1 : 0;
        double mu = exp(0.3 + 0.4 * X[i * P + 1]);
        double L = exp(-mu), p = 1; int k = 0;
        do { k++; p *= bayes_rng_uniform(&rng); } while (p > L);
        ycnt[i] = k - 1;
        ycon[i] = eta + 0.7 * bayes_rng_normal(&rng);
    }
    double th[4] = {0.1, -0.7, 1.3, 0.2};
    double g1[16], g2[16];

    /* --- batch logistic/Poisson vs existing scalar logposts --- */
    BayesGlm glm_bin = {ybin, X, n, P}, glm_cnt = {ycnt, X, n, P};
    BayesBatchModel *ml = bayes_batch_model_new(BAYES_BATCH_LOGISTIC,
                                                ybin, X, NULL, n, P, 0, 0);
    BayesBatchModel *mp = bayes_batch_model_new(BAYES_BATCH_POISSON,
                                                ycnt, X, NULL, n, P, 0, 2.5);
    CHECK("batch models created", ml && mp);
    double lp1 = bayes_batch_logpost(th, g1, ml);
    double lp2 = bayes_glm_logistic_logpost(th, g2, &glm_bin);
    double mx = scaled_rel(lp1, lp2);
    for (int j = 0; j < P; j++) mx = fmax(mx, scaled_rel(g1[j], g2[j]));
    printf("logistic lp batch=%.12f scalar=%.12f max scaled-rel=%.3g\n",
           lp1, lp2, mx);
    CHECK("batch logistic == scalar (<1e-9 rel)", mx < 1e-9);

    lp1 = bayes_batch_logpost(th, g1, mp);
    lp2 = bayes_glm_poisson_logpost(th, g2, &glm_cnt);
    mx = scaled_rel(lp1, lp2);
    for (int j = 0; j < P; j++) mx = fmax(mx, scaled_rel(g1[j], g2[j]));
    printf("poisson  lp batch=%.12f scalar=%.12f max scaled-rel=%.3g\n",
           lp1, lp2, mx);
    CHECK("batch poisson == scalar (<1e-9 rel)", mx < 1e-9);

    /* prior_sd actually wired: lp(sd=1) - lp(sd=2.5) = prior term diff */
    BayesBatchModel *ml1 = bayes_batch_model_new(BAYES_BATCH_LOGISTIC,
                                                 ybin, X, NULL, n, P, 0, 1.0);
    double lp_sd1 = bayes_batch_logpost(th, g1, ml1);
    double lp_sd25 = bayes_batch_logpost(th, g2, ml);
    double ss = 0; for (int j = 0; j < P; j++) ss += th[j] * th[j];
    double expect = -0.5 * ss * (1.0 - 1.0 / 6.25);
    printf("prior_sd lp diff=%.12f expected=%.12f\n", lp_sd1 - lp_sd25, expect);
    CHECK("prior_sd wired into logistic prior",
          fabs((lp_sd1 - lp_sd25) - expect) < 1e-9);
    bayes_batch_model_free(ml1);

    /* --- linear: analytic grad vs central finite difference --- */
    BayesBatchModel *mlin = bayes_batch_model_new(BAYES_BATCH_LINEAR,
                                                  ycon, X, NULL, n, P, 0, 0);
    double thl[5] = {0.1, -0.7, 1.3, 0.2, -0.3};   /* [beta, log_sigma] */
    bayes_batch_logpost(thl, g1, mlin);
    mx = 0;
    for (int j = 0; j < P + 1; j++) {
        double h = 1e-6 * (1 + fabs(thl[j])), save = thl[j], gt[8];
        thl[j] = save + h; double fp = bayes_batch_logpost(thl, gt, mlin);
        thl[j] = save - h; double fm = bayes_batch_logpost(thl, gt, mlin);
        thl[j] = save;
        mx = fmax(mx, scaled_rel(g1[j], (fp - fm) / (2 * h)));
    }
    printf("linear grad vs finite-diff max scaled-rel=%.3g\n", mx);
    CHECK("batch linear grad == finite diff (<1e-6)", mx < 1e-6);

    /* --- dims + dispatch families equal the existing logposts --- */
    int *t_idx = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) t_idx[i] = i % 3;
    BayesBatchModel *mnb = bayes_batch_model_new(BAYES_BATCH_NEGBIN,
                                                 ycnt, X, NULL, n, P, 0, 0);
    BayesBatchModel *mrt = bayes_batch_model_new(BAYES_BATCH_ROBUST_T,
                                                 ycon, X, NULL, n, P, 0, 0);
    BayesBatchModel *mhi = bayes_batch_model_new(BAYES_BATCH_HIER_LOGISTIC,
                                                 ybin, X, t_idx, n, P, 3, 0);
    printf("dims logistic=%d poisson=%d linear=%d negbin=%d robust=%d hier=%d\n",
           bayes_batch_model_dim(ml), bayes_batch_model_dim(mp),
           bayes_batch_model_dim(mlin), bayes_batch_model_dim(mnb),
           bayes_batch_model_dim(mrt), bayes_batch_model_dim(mhi));
    CHECK("batch dims correct",
          bayes_batch_model_dim(ml) == P && bayes_batch_model_dim(mp) == P &&
          bayes_batch_model_dim(mlin) == P + 1 &&
          bayes_batch_model_dim(mnb) == P + 1 &&
          bayes_batch_model_dim(mrt) == P + 1 &&
          bayes_batch_model_dim(mhi) == 2 + 3 + P);

    double th5[5] = {0.1, -0.7, 1.3, 0.2, 0.4};
    BayesGlm glm_con = {ycon, X, n, P};
    lp1 = bayes_batch_logpost(th5, g1, mnb);
    lp2 = bayes_glm_negbin_logpost(th5, g2, &glm_cnt);
    CHECK("batch negbin dispatches existing (exact)",
          lp1 == lp2 && memcmp(g1, g2, (P + 1) * sizeof(double)) == 0);
    lp1 = bayes_batch_logpost(th5, g1, mrt);
    lp2 = bayes_robust_t_logpost(th5, g2, &glm_con);
    CHECK("batch robust_t dispatches existing (exact)",
          lp1 == lp2 && memcmp(g1, g2, (P + 1) * sizeof(double)) == 0);
    double thh[9] = {0.1, -0.5, 0.2, -0.1, 0.3, 0.1, -0.7, 1.3, 0.2};
    BayesHierLogistic hier = {ybin, t_idx, X, n, 3, P};
    lp1 = bayes_batch_logpost(thh, g1, mhi);
    lp2 = bayes_hier_logistic_logpost(thh, g2, &hier);
    CHECK("batch hier dispatches existing (exact)",
          lp1 == lp2 && memcmp(g1, g2, 9 * sizeof(double)) == 0);

    /* --- invalid inputs fail loudly (NULL), not silently --- */
    CHECK("hier without t_idx -> NULL",
          bayes_batch_model_new(BAYES_BATCH_HIER_LOGISTIC,
                                ybin, X, NULL, n, P, 3, 0) == NULL);
    CHECK("non-default prior_sd on dispatch family -> NULL",
          bayes_batch_model_new(BAYES_BATCH_NEGBIN,
                                ycnt, X, NULL, n, P, 0, 1.0) == NULL);
    bayes_batch_model_free(mnb); bayes_batch_model_free(mrt);
    bayes_batch_model_free(mhi); bayes_batch_model_free(mp);
    bayes_batch_model_free(ml);

    /* --- NUTS end-to-end: logistic recovery, cfg.dim deliberately wrong --- */
    int N = 400, P2 = 2;
    double *X2 = malloc((size_t)N * P2 * sizeof(double));
    double *y2 = malloc(N * sizeof(double));
    bayes_rng_seed(&rng, 123);
    for (int i = 0; i < N; i++) {
        X2[i * P2] = 1; X2[i * P2 + 1] = bayes_rng_normal(&rng);
        double eta = -0.5 + 1.5 * X2[i * P2 + 1];
        y2[i] = bayes_rng_uniform(&rng) < 1 / (1 + exp(-eta)) ? 1 : 0;
    }
    BayesBatchModel *ms = bayes_batch_model_new(BAYES_BATCH_LOGISTIC,
                                                y2, X2, NULL, N, P2, 0, 0);
    BayesNutsConfig cfg = {999, 4, 500, 1000, 10, 0.9, 2027, 0}; /* dim wrong on purpose */
    BayesNutsResult nr;
    int rc = bayes_nuts_sample_batch(ms, &cfg, NULL, &nr);
    double pm[2], ps[2];
    bayes_posterior_mean_sd(nr.draws, nr.chains, nr.n_draws, nr.dim, pm, ps);
    printf("nuts batch logistic beta=(%.3f,%.3f) true (-0.5,1.5) "
           "accept=%.3f div=%d+%d+%d+%d dim=%d\n",
           pm[0], pm[1], nr.accept_rate[0], nr.divergences[0],
           nr.divergences[1], nr.divergences[2], nr.divergences[3], nr.dim);
    CHECK("nuts batch rc/dim (cfg.dim overridden)", rc == 0 && nr.dim == P2);
    CHECK("nuts batch logistic recovery",
          fabs(pm[0] + 0.5) < 0.35 && fabs(pm[1] - 1.5) < 0.35);
    bayes_nuts_result_free(&nr);
    bayes_batch_model_free(ms);

    /* --- NUTS end-to-end: linear recovery incl. sigma --- */
    BayesBatchModel *mln2 = bayes_batch_model_new(BAYES_BATCH_LINEAR,
                                                  ycon, X, NULL, n, P, 0, 0);
    BayesNutsConfig cfg2 = {0, 2, 300, 500, 0, 0.9, 7, 0}; /* treedepth 0 -> 10 */
    rc = bayes_nuts_sample_batch(mln2, &cfg2, NULL, &nr);
    double pm5[5], ps5[5];
    bayes_posterior_mean_sd(nr.draws, nr.chains, nr.n_draws, nr.dim, pm5, ps5);
    printf("nuts batch linear beta=(%.3f,%.3f,%.3f,%.3f) true (-0.4,1.2,-0.8,0.5) "
           "sigma=%.3f true 0.7\n",
           pm5[0], pm5[1], pm5[2], pm5[3], exp(pm5[4]));
    CHECK("nuts batch linear recovery",
          rc == 0 && fabs(pm5[1] - 1.2) < 0.35 && fabs(pm5[2] + 0.8) < 0.35 &&
          exp(pm5[4]) > 0.45 && exp(pm5[4]) < 1.0);
    bayes_nuts_result_free(&nr);
    bayes_batch_model_free(mln2);
    bayes_batch_model_free(mlin);

    free(X); free(ybin); free(ycnt); free(ycon); free(t_idx);
    free(X2); free(y2);
    printf(fails ? "test_batch: %d FAIL\n" : "test_batch: ALL PASS\n", fails);
    return fails ? 1 : 0;
}
