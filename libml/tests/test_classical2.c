/* test_classical2.c - known-answer tests, fixed seeds. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "libml.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int failures = 0;
static void check(const char *name, int ok, double value) {
    printf("%-38s %s  (%.4f)\n", name, ok ? "PASS" : "FAIL", value);
    if (!ok) failures++;
}
static double accuracy(const int *pred, const int *y, int n) {
    int ok = 0;
    for (int i = 0; i < n; i++) if (pred[i] == y[i]) ok++;
    return (double)ok / n;
}
/* two Gaussian blobs, centres c0/c1, sd; fills X (n x 2), y */
static void blobs(MlRng *rng, double *X, int *y, int n,
                  double c0x, double c0y, double c1x, double c1y, double sd) {
    for (int i = 0; i < n; i++) {
        y[i] = i % 2;
        X[i * 2] = (y[i] ? c1x : c0x) + sd * ml_rng_normal(rng);
        X[i * 2 + 1] = (y[i] ? c1y : c0y) + sd * ml_rng_normal(rng);
    }
}

int main(void) {
    MlRng rng;
    int pred[512];

    /* ---- SVM linear separable ---- */
    {
        ml_rng_seed(&rng, 42);
        int n = 200; double *X = malloc(n * 2 * sizeof(double));
        int *y = malloc(n * sizeof(int));
        blobs(&rng, X, y, n, -3, 0, 3, 0, 0.7);
        MlSvm *s = ml_svm_fit(X, y, n, 2, 1.0, 0, ML_SVM_LINEAR, 200);
        ml_svm_predict_class(s, X, n, pred);
        double acc = accuracy(pred, y, n);
        check("svm linear separable acc=1", s && acc == 1.0, acc);
        ml_svm_free(s); free(X); free(y);
    }
    /* ---- SVM RBF XOR ---- */
    {
        ml_rng_seed(&rng, 7);
        int n = 240; double *X = malloc(n * 2 * sizeof(double));
        int *y = malloc(n * sizeof(int));
        const double ctr[4][2] = {{-1.5,-1.5},{-1.5,1.5},{1.5,-1.5},{1.5,1.5}};
        for (int i = 0; i < n; i++) {
            int c = i % 4;
            X[i*2] = ctr[c][0] + 0.35 * ml_rng_normal(&rng);
            X[i*2+1] = ctr[c][1] + 0.35 * ml_rng_normal(&rng);
            y[i] = (c == 1 || c == 2) ? 1 : 0; /* XOR */
        }
        MlSvm *s = ml_svm_fit(X, y, n, 2, 10.0, 0.5, ML_SVM_RBF, 300);
        ml_svm_predict_class(s, X, n, pred);
        double acc = accuracy(pred, y, n);
        check("svm rbf XOR acc>0.9", s && acc > 0.9, acc);
        ml_svm_free(s); free(X); free(y);
    }
    /* ---- SVM RBF circles ---- */
    {
        ml_rng_seed(&rng, 11);
        int n = 240; double *X = malloc(n * 2 * sizeof(double));
        int *y = malloc(n * sizeof(int));
        for (int i = 0; i < n; i++) {
            double ang = 2 * M_PI * ml_rng_uniform(&rng);
            double r = (i % 2) ? 2.2 : 0.7;
            y[i] = i % 2;
            X[i*2] = r * cos(ang) + 0.15 * ml_rng_normal(&rng);
            X[i*2+1] = r * sin(ang) + 0.15 * ml_rng_normal(&rng);
        }
        MlSvm *s = ml_svm_fit(X, y, n, 2, 10.0, 0, ML_SVM_RBF, 300);
        ml_svm_predict_class(s, X, n, pred);
        double acc = accuracy(pred, y, n);
        check("svm rbf circles acc>0.9", s && acc > 0.9, acc);
        ml_svm_free(s); free(X); free(y);
    }
    /* ---- GP sin: coverage + optimize logML ---- */
    {
        ml_rng_seed(&rng, 3);
        int n = 40, nt = 100;
        double *X = malloc(n * sizeof(double)), *yv = malloc(n * sizeof(double));
        double *Xt = malloc(nt * sizeof(double));
        double *mean = malloc(nt * sizeof(double)), *var = malloc(nt * sizeof(double));
        for (int i = 0; i < n; i++) {
            X[i] = 2 * M_PI * i / (n - 1);
            yv[i] = sin(X[i]) + 0.1 * ml_rng_normal(&rng);
        }
        for (int i = 0; i < nt; i++) Xt[i] = 2 * M_PI * i / (nt - 1);
        MlGp *fixed = ml_gp_fit(X, yv, n, 1, 1.0, 1.0, 0.01, 0);
        MlGp *opt = ml_gp_fit(X, yv, n, 1, 1.0, 1.0, 0.01, 1);
        ml_gp_predict(opt, Xt, nt, mean, var);
        int covered = 0; double se = 0;
        for (int i = 0; i < nt; i++) {
            double truth = sin(Xt[i]);
            if (fabs(truth - mean[i]) <= 1.96 * sqrt(var[i])) covered++;
            se += (truth - mean[i]) * (truth - mean[i]);
        }
        double cov = (double)covered / nt, rmse = sqrt(se / nt);
        check("gp sin 95% coverage in [0.7,1]", cov >= 0.7 && cov <= 1.0, cov);
        check("gp sin rmse<0.3", rmse < 0.3, rmse);
        double lml_f = ml_gp_log_marginal_likelihood(fixed);
        double lml_o = ml_gp_log_marginal_likelihood(opt);
        printf("  gp logML fixed=%.3f optimized=%.3f\n", lml_f, lml_o);
        check("gp optimize logML >= fixed", lml_o >= lml_f - 1e-9, lml_o - lml_f);
        ml_gp_free(fixed); ml_gp_free(opt);
        free(X); free(yv); free(Xt); free(mean); free(var);
    }
    /* ---- GMM recover 2 means ---- */
    {
        ml_rng_seed(&rng, 5);
        int n = 300; double *X = malloc(n * 2 * sizeof(double));
        int *y = malloc(n * sizeof(int));
        blobs(&rng, X, y, n, -2, 0, 2, 1, 0.6);
        MlGmm *g = ml_gmm_fit(X, n, 2, 2, 200, 1e-6, &rng);
        const double *means = ml_gmm_means(g);
        /* sort components by x */
        int a = means[0] < means[2] ? 0 : 1, b = 1 - a;
        double err = fmax(fabs(means[a*2] - (-2)), fabs(means[a*2+1] - 0));
        err = fmax(err, fabs(means[b*2] - 2));
        err = fmax(err, fabs(means[b*2+1] - 1));
        printf("  gmm means (%.2f,%.2f) (%.2f,%.2f) weights %.2f %.2f ll=%.1f\n",
               means[a*2], means[a*2+1], means[b*2], means[b*2+1],
               ml_gmm_weights(g)[a], ml_gmm_weights(g)[b],
               ml_gmm_loglikelihood(g));
        check("gmm means err<0.3", g && err < 0.3, err);
        double *proba = malloc(n * 2 * sizeof(double));
        ml_gmm_predict_proba(g, X, n, proba);
        double s0 = proba[0] + proba[1];
        check("gmm proba rows sum to 1", fabs(s0 - 1) < 1e-9, s0);
        free(proba);
        ml_gmm_free(g); free(X); free(y);
    }
    /* ---- NB gaussian ---- */
    {
        ml_rng_seed(&rng, 9);
        int n = 200; double *X = malloc(n * 2 * sizeof(double));
        int *y = malloc(n * sizeof(int));
        blobs(&rng, X, y, n, -2, -2, 2, 2, 1.0);
        MlNb *nb = ml_nb_gaussian_fit(X, y, n, 2, 2);
        ml_nb_predict_class(nb, X, n, pred);
        double acc = accuracy(pred, y, n);
        check("nb gaussian acc>0.9", nb && acc > 0.9, acc);
        ml_nb_free(nb); free(X); free(y);
    }
    /* ---- NB multinomial (text-like counts) ---- */
    {
        ml_rng_seed(&rng, 13);
        int n = 200, d = 10;
        double *X = calloc(n * d, sizeof(double));
        int *y = malloc(n * sizeof(int));
        /* class 0 favours words 0-4, class 1 words 5-9 */
        for (int i = 0; i < n; i++) {
            y[i] = i % 2;
            for (int t = 0; t < 25; t++) {
                int w;
                if (ml_rng_uniform(&rng) < 0.85)
                    w = (y[i] ? 5 : 0) + ml_rng_int(&rng, 5);
                else
                    w = ml_rng_int(&rng, 10);
                X[i * d + w] += 1;
            }
        }
        MlNb *nb = ml_nb_multinomial_fit(X, y, n, d, 2, 1.0);
        ml_nb_predict_class(nb, X, n, pred);
        double acc = accuracy(pred, y, n);
        check("nb multinomial acc>0.9", nb && acc > 0.9, acc);
        ml_nb_free(nb); free(X); free(y);
    }
    /* ---- LDA / QDA blobs ---- */
    {
        ml_rng_seed(&rng, 17);
        int n = 200; double *X = malloc(n * 2 * sizeof(double));
        int *y = malloc(n * sizeof(int));
        blobs(&rng, X, y, n, -2, 0, 2, 0, 0.8);
        MlLda *lda = ml_lda_fit(X, y, n, 2, 2, 0.1);
        ml_lda_predict_class(lda, X, n, pred);
        double acc_l = accuracy(pred, y, n);
        check("lda acc>0.9", lda && acc_l > 0.9, acc_l);
        MlQda *qda = ml_qda_fit(X, y, n, 2, 2, 1e-6);
        ml_qda_predict_class(qda, X, n, pred);
        double acc_q = accuracy(pred, y, n);
        check("qda acc>0.9", qda && acc_q > 0.9, acc_q);
        ml_lda_free(lda); ml_qda_free(qda); free(X); free(y);
    }
    /* ---- QDA beats LDA when covariances differ (same mean) ---- */
    {
        ml_rng_seed(&rng, 19);
        int n = 400; double *X = malloc(n * 2 * sizeof(double));
        int *y = malloc(n * sizeof(int));
        for (int i = 0; i < n; i++) {
            y[i] = i % 2;
            double sd = y[i] ? 2.0 : 0.4;
            X[i*2] = sd * ml_rng_normal(&rng);
            X[i*2+1] = sd * ml_rng_normal(&rng);
        }
        MlLda *lda = ml_lda_fit(X, y, n, 2, 2, 0.0);
        ml_lda_predict_class(lda, X, n, pred);
        double acc_l = accuracy(pred, y, n);
        MlQda *qda = ml_qda_fit(X, y, n, 2, 2, 1e-6);
        ml_qda_predict_class(qda, X, n, pred);
        double acc_q = accuracy(pred, y, n);
        printf("  diff-cov: lda=%.3f qda=%.3f\n", acc_l, acc_q);
        check("qda >= lda on diff-cov data", acc_q >= acc_l && acc_q > 0.8,
              acc_q - acc_l);
        ml_lda_free(lda); ml_qda_free(qda); free(X); free(y);
    }
    /* ---- DBSCAN blobs + noise ---- */
    {
        ml_rng_seed(&rng, 23);
        int n = 206; double *X = malloc(n * 2 * sizeof(double));
        int *y = malloc(n * sizeof(int));
        int *labels = malloc(n * sizeof(int));
        blobs(&rng, X, y, 200, 0, 0, 5, 5, 0.4);
        const double noise[6][2] = {{-6,6},{6,-6},{0,8},{8,0},{-8,-2},{3,-7}};
        for (int i = 0; i < 6; i++) {
            X[(200+i)*2] = noise[i][0]; X[(200+i)*2+1] = noise[i][1];
        }
        int nc = ml_dbscan(X, n, 2, 0.8, 5, labels);
        int noise_ok = 1;
        for (int i = 0; i < 6; i++) if (labels[200+i] != -1) noise_ok = 0;
        printf("  dbscan blobs: clusters=%d noise_ok=%d\n", nc, noise_ok);
        check("dbscan blobs 2 clusters + noise=-1", nc == 2 && noise_ok, nc);
        free(X); free(y); free(labels);
    }
    /* ---- DBSCAN moons ---- */
    {
        ml_rng_seed(&rng, 29);
        int n = 200; double *X = malloc(n * 2 * sizeof(double));
        int *labels = malloc(n * sizeof(int));
        for (int i = 0; i < n; i++) {
            double ang = M_PI * ml_rng_uniform(&rng);
            if (i % 2 == 0) {
                X[i*2] = cos(ang); X[i*2+1] = sin(ang);
            } else {
                X[i*2] = 1 - cos(ang); X[i*2+1] = 0.5 - sin(ang);
            }
            X[i*2] += 0.05 * ml_rng_normal(&rng);
            X[i*2+1] += 0.05 * ml_rng_normal(&rng);
        }
        int nc = ml_dbscan(X, n, 2, 0.25, 4, labels);
        /* purity: each true moon mostly one label */
        int agree = 0;
        for (int i = 0; i < n; i++) {
            int want_parity_label = labels[i % 2]; /* first of each moon */
            if (labels[i] == want_parity_label && labels[i] >= 0) agree++;
        }
        printf("  dbscan moons: clusters=%d purity=%.3f\n", nc,
               (double)agree / n);
        check("dbscan moons 2 clusters", nc == 2 && agree > 0.85 * n, nc);
        free(X); free(labels);
    }
    /* ---- Isolation forest ---- */
    {
        ml_rng_seed(&rng, 31);
        int n = 300; double *X = malloc(n * 2 * sizeof(double));
        for (int i = 0; i < n; i++) {
            X[i*2] = ml_rng_normal(&rng);
            X[i*2+1] = ml_rng_normal(&rng);
        }
        MlIforest *m = ml_iforest_fit(X, n, 2, 100, 128, &rng);
        double *scores = malloc(n * sizeof(double));
        ml_iforest_score(m, X, n, scores);
        double normal_mean = 0;
        for (int i = 0; i < n; i++) normal_mean += scores[i] / n;
        double anom[6] = {6,6, -7,5, 8,-6};
        double ascore[3];
        ml_iforest_score(m, anom, 3, ascore);
        double anom_mean = (ascore[0] + ascore[1] + ascore[2]) / 3;
        printf("  iforest normal=%.3f anomaly=%.3f\n", normal_mean, anom_mean);
        check("iforest anomaly score > normal",
              m && anom_mean > normal_mean + 0.1, anom_mean - normal_mean);
        free(scores);
        ml_iforest_free(m); free(X);
    }
    /* ---- t-SNE two blobs separate ---- */
    {
        ml_rng_seed(&rng, 37);
        int n = 80, d = 5;
        double *X = malloc(n * d * sizeof(double));
        int *y = malloc(n * sizeof(int));
        double *Y = malloc(n * 2 * sizeof(double));
        for (int i = 0; i < n; i++) {
            y[i] = i % 2;
            for (int j = 0; j < d; j++)
                X[i*d+j] = (j == 0 && y[i] ? 6.0 : 0.0) +
                           0.5 * ml_rng_normal(&rng);
        }
        int rc = ml_tsne(X, n, d, 10.0, 1000, 200.0, &rng, Y);
        double c[2][2] = {{0,0},{0,0}}; int cnt[2] = {0,0};
        for (int i = 0; i < n; i++) {
            c[y[i]][0] += Y[i*2]; c[y[i]][1] += Y[i*2+1]; cnt[y[i]]++;
        }
        for (int t = 0; t < 2; t++) { c[t][0] /= cnt[t]; c[t][1] /= cnt[t]; }
        double inter = hypot(c[0][0]-c[1][0], c[0][1]-c[1][1]);
        double intra = 0;
        for (int i = 0; i < n; i++)
            intra += hypot(Y[i*2]-c[y[i]][0], Y[i*2+1]-c[y[i]][1]) / n;
        printf("  tsne inter=%.2f intra=%.2f ratio=%.2f\n",
               inter, intra, inter / intra);
        check("tsne blobs separated (inter>3*intra)",
              rc == 0 && inter > 3 * intra, inter / intra);
        free(X); free(y); free(Y);
    }

    printf("%s (%d failures)\n", failures ? "FAIL" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
