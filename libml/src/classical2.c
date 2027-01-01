/* classical2.c - libml classical ML round 2.
 * SVM (simplified Platt SMO), GP regression, GMM (full-cov EM),
 * Naive Bayes, LDA/QDA, DBSCAN, isolation forest, exact t-SNE.
 * Pure C, only libm. UMAP intentionally skipped (see README).
 * All exact O(n^2)/O(n^3) methods: small/medium n by design. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "libml.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double *dalloc(size_t n) { return (double *)malloc(n * sizeof(double)); }
static double dist2(const double *a, const double *b, int d) {
    double s = 0;
    for (int j = 0; j < d; j++) { double t = a[j] - b[j]; s += t * t; }
    return s;
}
static double clampd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* Cholesky lower factor in-place (A row-major d x d, overwritten).
 * Returns 0 on success, -1 if not positive definite. */
static int chol_factor(double *A, int d) {
    for (int i = 0; i < d; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[i * d + j];
            for (int k = 0; k < j; k++) s -= A[i * d + k] * A[j * d + k];
            if (i == j) {
                if (!(s > 0)) return -1;
                A[i * d + j] = sqrt(s);
            } else {
                A[i * d + j] = s / A[j * d + j];
            }
        }
        for (int j = i + 1; j < d; j++) A[i * d + j] = 0;
    }
    return 0;
}
/* Solve L z = b (L lower), z may alias b. */
static void chol_forward(const double *L, int d, const double *b, double *z) {
    for (int i = 0; i < d; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i * d + k] * z[k];
        z[i] = s / L[i * d + i];
    }
}
/* Solve L^T x = z. */
static void chol_backward(const double *L, int d, const double *z, double *x) {
    for (int i = d - 1; i >= 0; i--) {
        double s = z[i];
        for (int k = i + 1; k < d; k++) s -= L[k * d + i] * x[k];
        x[i] = s / L[i * d + i];
    }
}
static void chol_solve(const double *L, int d, const double *b, double *x) {
    chol_forward(L, d, b, x);
    chol_backward(L, d, x, x);
}
static double chol_logdet(const double *L, int d) {
    double s = 0;
    for (int i = 0; i < d; i++) s += log(L[i * d + i]);
    return 2 * s;
}
/* Factor cov (copied into L) escalating diagonal jitter until PD. */
static int chol_factor_jitter(const double *cov, int d, double base_jitter,
                              double *L) {
    double jitter = base_jitter;
    for (int attempt = 0; attempt < 12; attempt++) {
        memcpy(L, cov, (size_t)d * d * sizeof(double));
        for (int i = 0; i < d; i++) L[i * d + i] += jitter;
        if (chol_factor(L, d) == 0) return 0;
        jitter = jitter > 0 ? jitter * 10 : 1e-10;
    }
    return -1;
}
/* log N(x; mean, cov) given Cholesky factor L of cov. tmp: d scratch. */
static double mvn_logpdf(const double *x, const double *mean, const double *L,
                         int d, double *tmp) {
    for (int j = 0; j < d; j++) tmp[j] = x[j] - mean[j];
    chol_forward(L, d, tmp, tmp);
    double maha = 0;
    for (int j = 0; j < d; j++) maha += tmp[j] * tmp[j];
    return -0.5 * (d * log(2 * M_PI) + chol_logdet(L, d) + maha);
}
static void softmax_row(double *v, int k) {
    double mx = v[0];
    for (int i = 1; i < k; i++) if (v[i] > mx) mx = v[i];
    double s = 0;
    for (int i = 0; i < k; i++) { v[i] = exp(v[i] - mx); s += v[i]; }
    for (int i = 0; i < k; i++) v[i] /= s;
}
static int argmax_row(const double *v, int k) {
    int best = 0;
    for (int i = 1; i < k; i++) if (v[i] > v[best]) best = i;
    return best;
}

/* ================= SVM: simplified Platt SMO =================
 * Chosen over Pegasos because it handles kernel (RBF) SVMs directly
 * and converges to the dual optimum, easy to verify on separable /
 * XOR data. Kernel matrix precomputed O(n^2). */
struct MlSvm {
    int n, d, kernel;
    double gamma, b;
    double *X;     /* support vectors only: nsv x d */
    double *coef;  /* alpha_i * y_i (+-1), nsv */
    int nsv;
};
static double svm_kernel(const MlSvm *s, const double *a, const double *b) {
    if (s->kernel == ML_SVM_RBF) return exp(-s->gamma * dist2(a, b, s->d));
    double v = 0;
    for (int j = 0; j < s->d; j++) v += a[j] * b[j];
    return v;
}
MlSvm *ml_svm_fit(const double *X, const int *y01, int n, int d,
                  double C, double gamma, int kernel, int max_iter) {
    if (!X || !y01 || n < 2 || d < 1) return NULL;
    if (kernel != ML_SVM_LINEAR && kernel != ML_SVM_RBF) return NULL;
    if (C <= 0) C = 1;
    if (gamma <= 0) gamma = 1.0 / d;
    if (max_iter <= 0) max_iter = 200;
    double *K = dalloc((size_t)n * n);
    double *alpha = (double *)calloc((size_t)n, sizeof(double));
    double *y = dalloc((size_t)n);
    double *err = dalloc((size_t)n);
    if (!K || !alpha || !y || !err) {
        free(K); free(alpha); free(y); free(err); return NULL;
    }
    int npos = 0;
    for (int i = 0; i < n; i++) { y[i] = y01[i] ? 1 : -1; if (y01[i]) npos++; }
    if (npos == 0 || npos == n) {
        free(K); free(alpha); free(y); free(err); return NULL;
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            if (kernel == ML_SVM_RBF)
                K[i * n + j] = exp(-gamma * dist2(X + (size_t)i * d,
                                                  X + (size_t)j * d, d));
            else {
                double v = 0;
                for (int t = 0; t < d; t++)
                    v += X[(size_t)i * d + t] * X[(size_t)j * d + t];
                K[i * n + j] = v;
            }
        }
    double b = 0;
    for (int i = 0; i < n; i++) err[i] = -y[i]; /* f=0 initially */
    const double tol = 1e-3, eps = 1e-5;
    int passes = 0;
    for (int sweep = 0; sweep < max_iter && passes < 5; sweep++) {
        int changed = 0;
        for (int i = 0; i < n; i++) {
            double Ei = err[i], ri = y[i] * Ei;
            if (!((ri < -tol && alpha[i] < C) || (ri > tol && alpha[i] > 0)))
                continue;
            /* partner j maximising |Ei - Ej| (deterministic) */
            int j = -1; double best = -1;
            for (int t = 0; t < n; t++) {
                if (t == i) continue;
                double v = fabs(Ei - err[t]);
                if (v > best) { best = v; j = t; }
            }
            if (j < 0) continue;
            double Ej = err[j];
            double ai_old = alpha[i], aj_old = alpha[j];
            double L, H;
            if (y[i] != y[j]) {
                L = fmax(0, aj_old - ai_old);
                H = fmin(C, C + aj_old - ai_old);
            } else {
                L = fmax(0, ai_old + aj_old - C);
                H = fmin(C, ai_old + aj_old);
            }
            if (L >= H) continue;
            double eta = 2 * K[i * n + j] - K[i * n + i] - K[j * n + j];
            if (eta >= 0) continue;
            double aj = clampd(aj_old - y[j] * (Ei - Ej) / eta, L, H);
            if (fabs(aj - aj_old) < eps) continue;
            double ai = ai_old + y[i] * y[j] * (aj_old - aj);
            ai = clampd(ai, 0, C);
            double dai = ai - ai_old, daj = aj - aj_old;
            double b1 = b - Ei - y[i] * dai * K[i * n + i]
                          - y[j] * daj * K[i * n + j];
            double b2 = b - Ej - y[i] * dai * K[i * n + j]
                          - y[j] * daj * K[j * n + j];
            double b_new;
            if (ai > 0 && ai < C) b_new = b1;
            else if (aj > 0 && aj < C) b_new = b2;
            else b_new = 0.5 * (b1 + b2);
            double db = b_new - b;
            for (int t = 0; t < n; t++)
                err[t] += y[i] * dai * K[i * n + t]
                        + y[j] * daj * K[j * n + t] + db;
            alpha[i] = ai; alpha[j] = aj; b = b_new;
            changed++;
        }
        passes = changed ? 0 : passes + 1;
    }
    MlSvm *s = (MlSvm *)calloc(1, sizeof(MlSvm));
    if (!s) { free(K); free(alpha); free(y); free(err); return NULL; }
    s->d = d; s->kernel = kernel; s->gamma = gamma; s->b = b;
    int nsv = 0;
    for (int i = 0; i < n; i++) if (alpha[i] > 1e-8) nsv++;
    s->nsv = nsv;
    s->X = dalloc((size_t)(nsv > 0 ? nsv : 1) * d);
    s->coef = dalloc((size_t)(nsv > 0 ? nsv : 1));
    if (!s->X || !s->coef) {
        ml_svm_free(s); free(K); free(alpha); free(y); free(err);
        return NULL;
    }
    int w = 0;
    for (int i = 0; i < n; i++) if (alpha[i] > 1e-8) {
        memcpy(s->X + (size_t)w * d, X + (size_t)i * d,
               (size_t)d * sizeof(double));
        s->coef[w] = alpha[i] * y[i];
        w++;
    }
    free(K); free(alpha); free(y); free(err);
    return s;
}
void ml_svm_decision(const MlSvm *svm, const double *X, int n, double *out) {
    if (!svm || !X || !out) return;
    for (int i = 0; i < n; i++) {
        double v = svm->b;
        for (int t = 0; t < svm->nsv; t++)
            v += svm->coef[t] *
                 svm_kernel(svm, svm->X + (size_t)t * svm->d,
                            X + (size_t)i * svm->d);
        out[i] = v;
    }
}
void ml_svm_predict_class(const MlSvm *svm, const double *X, int n, int *out) {
    if (!svm || !X || !out) return;
    double *dec = dalloc((size_t)(n > 0 ? n : 1));
    if (!dec) return;
    ml_svm_decision(svm, X, n, dec);
    for (int i = 0; i < n; i++) out[i] = dec[i] >= 0 ? 1 : 0;
    free(dec);
}
void ml_svm_free(MlSvm *svm) {
    if (!svm) return;
    free(svm->X); free(svm->coef); free(svm);
}

/* ================= GP regression ================= */
struct MlGp {
    int n, d;
    double lengthscale, signal_var, noise_var, logml;
    double *X, *alpha, *L; /* L: Cholesky of K + noise I (n x n) */
};
static double gp_kernel(const double *a, const double *b, int d,
                        double ls, double sv) {
    return sv * exp(-0.5 * dist2(a, b, d) / (ls * ls));
}
/* Fit at given hyperparams into gp (X already stored). 0 ok, -1 fail. */
static int gp_fit_hypers(MlGp *gp, const double *y,
                         double ls, double sv, double nv) {
    int n = gp->n, d = gp->d;
    double *K = (double *)calloc((size_t)n * n, sizeof(double));
    if (!K) return -1;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            K[i * n + j] = gp_kernel(gp->X + (size_t)i * d,
                                     gp->X + (size_t)j * d, d, ls, sv);
    int rc = chol_factor_jitter(K, n, nv, gp->L);
    free(K);
    if (rc != 0) return -1;
    memcpy(gp->alpha, y, (size_t)n * sizeof(double));
    chol_solve(gp->L, n, gp->alpha, gp->alpha);
    double yta = 0;
    for (int i = 0; i < n; i++) yta += y[i] * gp->alpha[i];
    gp->logml = -0.5 * yta - 0.5 * chol_logdet(gp->L, n)
                - 0.5 * n * log(2 * M_PI);
    gp->lengthscale = ls; gp->signal_var = sv; gp->noise_var = nv;
    return 0;
}
MlGp *ml_gp_fit(const double *X, const double *y, int n, int d,
                double lengthscale, double signal_var, double noise_var,
                int optimize) {
    if (!X || !y || n < 1 || d < 1) return NULL;
    if (lengthscale <= 0) lengthscale = 1;
    if (signal_var <= 0) {
        double m = 0, v = 0;
        for (int i = 0; i < n; i++) m += y[i];
        m /= n;
        for (int i = 0; i < n; i++) v += (y[i] - m) * (y[i] - m);
        signal_var = v / n > 0 ? v / n : 1;
    }
    if (noise_var < 0) noise_var = 1e-6;
    MlGp *gp = (MlGp *)calloc(1, sizeof(MlGp));
    if (!gp) return NULL;
    gp->n = n; gp->d = d;
    gp->X = dalloc((size_t)n * d);
    gp->alpha = dalloc((size_t)n);
    gp->L = dalloc((size_t)n * n);
    if (!gp->X || !gp->alpha || !gp->L) { ml_gp_free(gp); return NULL; }
    memcpy(gp->X, X, (size_t)n * d * sizeof(double));
    if (gp_fit_hypers(gp, y, lengthscale, signal_var, noise_var) != 0) {
        ml_gp_free(gp); return NULL;
    }
    if (optimize) {
        /* Coordinate grid search on logML; starting point included,
         * so result is never worse than the fixed-hyperparameter fit.
         * Candidate sets are absolute-ish grids around current values;
         * two rounds let coordinates interact. */
        static const double ls_mult[] =
            {0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0};
        static const double sv_mult[] = {0.25, 0.5, 1.0, 2.0, 4.0};
        static const double nv_frac[] =
            {1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5};
        double ls0 = lengthscale, sv0 = signal_var;
        for (int round = 0; round < 2; round++) {
            double best_ls = gp->lengthscale, best_logml = gp->logml;
            for (size_t t = 0; t < sizeof(ls_mult) / sizeof(double); t++) {
                double cand = ls0 * ls_mult[t];
                if (gp_fit_hypers(gp, y, cand, gp->signal_var,
                                  gp->noise_var) == 0 &&
                    gp->logml > best_logml) {
                    best_logml = gp->logml; best_ls = cand;
                }
            }
            gp_fit_hypers(gp, y, best_ls, gp->signal_var, gp->noise_var);
            double best_sv = gp->signal_var; best_logml = gp->logml;
            for (size_t t = 0; t < sizeof(sv_mult) / sizeof(double); t++) {
                double cand = sv0 * sv_mult[t];
                if (gp_fit_hypers(gp, y, gp->lengthscale, cand,
                                  gp->noise_var) == 0 &&
                    gp->logml > best_logml) {
                    best_logml = gp->logml; best_sv = cand;
                }
            }
            gp_fit_hypers(gp, y, gp->lengthscale, best_sv, gp->noise_var);
            double best_nv = gp->noise_var; best_logml = gp->logml;
            for (size_t t = 0; t < sizeof(nv_frac) / sizeof(double); t++) {
                double cand = gp->signal_var * nv_frac[t];
                if (gp_fit_hypers(gp, y, gp->lengthscale, gp->signal_var,
                                  cand) == 0 &&
                    gp->logml > best_logml) {
                    best_logml = gp->logml; best_nv = cand;
                }
            }
            gp_fit_hypers(gp, y, gp->lengthscale, gp->signal_var, best_nv);
            ls0 = gp->lengthscale; sv0 = gp->signal_var;
        }
    }
    return gp;
}
void ml_gp_predict(const MlGp *gp, const double *X, int n,
                   double *mean_out, double *var_out) {
    if (!gp || !X) return;
    double *k = dalloc((size_t)gp->n);
    if (!k) return;
    for (int i = 0; i < n; i++) {
        const double *x = X + (size_t)i * gp->d;
        for (int t = 0; t < gp->n; t++)
            k[t] = gp_kernel(gp->X + (size_t)t * gp->d, x, gp->d,
                             gp->lengthscale, gp->signal_var);
        if (mean_out) {
            double m = 0;
            for (int t = 0; t < gp->n; t++) m += k[t] * gp->alpha[t];
            mean_out[i] = m;
        }
        if (var_out) {
            chol_forward(gp->L, gp->n, k, k); /* k <- L^{-1} k */
            double v = gp->signal_var;
            for (int t = 0; t < gp->n; t++) v -= k[t] * k[t];
            var_out[i] = v > 0 ? v : 0;
        }
    }
    free(k);
}
double ml_gp_log_marginal_likelihood(const MlGp *gp) {
    return gp ? gp->logml : 0;
}
void ml_gp_free(MlGp *gp) {
    if (!gp) return;
    free(gp->X); free(gp->alpha); free(gp->L); free(gp);
}

/* ================= GMM: full-covariance EM ================= */
struct MlGmm {
    int k, d;
    double *weights; /* k */
    double *means;   /* k x d */
    double *chols;   /* k x d x d Cholesky factors of covariances */
    double loglik;
};
MlGmm *ml_gmm_fit(const double *X, int n, int d, int k, int max_iter,
                  double reg, MlRng *rng) {
    if (!X || n < k || d < 1 || k < 1) return NULL;
    if (reg <= 0) reg = 1e-6;
    if (max_iter <= 0) max_iter = 200;
    MlRng local_rng;
    if (!rng) { ml_rng_seed(&local_rng, 1); rng = &local_rng; }
    MlGmm *g = (MlGmm *)calloc(1, sizeof(MlGmm));
    if (!g) return NULL;
    g->k = k; g->d = d;
    g->weights = dalloc((size_t)k);
    g->means = dalloc((size_t)k * d);
    g->chols = dalloc((size_t)k * d * d);
    double *resp = dalloc((size_t)n * k);
    double *covs = dalloc((size_t)k * d * d);
    double *tmp = dalloc((size_t)d);
    if (!g->weights || !g->means || !g->chols || !resp || !covs || !tmp) {
        ml_gmm_free(g); free(resp); free(covs); free(tmp); return NULL;
    }
    /* k-means++ style seeding of means */
    int first = ml_rng_int(rng, n);
    memcpy(g->means, X + (size_t)first * d, (size_t)d * sizeof(double));
    double *mind = dalloc((size_t)n);
    if (!mind) { ml_gmm_free(g); free(resp); free(covs); free(tmp); return NULL; }
    for (int c = 1; c < k; c++) {
        double tot = 0;
        for (int i = 0; i < n; i++) {
            double best = 1e300;
            for (int t = 0; t < c; t++) {
                double v = dist2(X + (size_t)i * d, g->means + (size_t)t * d, d);
                if (v < best) best = v;
            }
            mind[i] = best; tot += best;
        }
        int pick = n - 1;
        if (tot > 0) {
            double u = ml_rng_uniform(rng) * tot, acc = 0;
            for (int i = 0; i < n; i++) {
                acc += mind[i];
                if (acc >= u) { pick = i; break; }
            }
        } else pick = ml_rng_int(rng, n);
        memcpy(g->means + (size_t)c * d, X + (size_t)pick * d,
               (size_t)d * sizeof(double));
    }
    free(mind);
    /* initial covariance = global covariance for every component */
    double *gmean = (double *)calloc((size_t)d, sizeof(double));
    double *gcov = (double *)calloc((size_t)d * d, sizeof(double));
    if (!gmean || !gcov) {
        ml_gmm_free(g); free(resp); free(covs); free(tmp);
        free(gmean); free(gcov); return NULL;
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < d; j++) gmean[j] += X[(size_t)i * d + j] / n;
    for (int i = 0; i < n; i++)
        for (int a = 0; a < d; a++)
            for (int b2 = 0; b2 < d; b2++)
                gcov[a * d + b2] += (X[(size_t)i * d + a] - gmean[a]) *
                                    (X[(size_t)i * d + b2] - gmean[b2]) / n;
    for (int c = 0; c < k; c++) {
        g->weights[c] = 1.0 / k;
        memcpy(covs + (size_t)c * d * d, gcov, (size_t)d * d * sizeof(double));
    }
    free(gmean); free(gcov);
    double prev_ll = -1e300;
    for (int iter = 0; iter < max_iter; iter++) {
        for (int c = 0; c < k; c++)
            chol_factor_jitter(covs + (size_t)c * d * d, d, reg,
                               g->chols + (size_t)c * d * d);
        /* E step */
        double ll = 0;
        for (int i = 0; i < n; i++) {
            double mx = -1e300;
            for (int c = 0; c < k; c++) {
                double v = log(g->weights[c] > 0 ? g->weights[c] : 1e-300) +
                    mvn_logpdf(X + (size_t)i * d, g->means + (size_t)c * d,
                               g->chols + (size_t)c * d * d, d, tmp);
                resp[(size_t)i * k + c] = v;
                if (v > mx) mx = v;
            }
            double s = 0;
            for (int c = 0; c < k; c++) {
                resp[(size_t)i * k + c] = exp(resp[(size_t)i * k + c] - mx);
                s += resp[(size_t)i * k + c];
            }
            ll += mx + log(s);
            for (int c = 0; c < k; c++) resp[(size_t)i * k + c] /= s;
        }
        g->loglik = ll;
        if (fabs(ll - prev_ll) < 1e-7 * (fabs(ll) + 1)) break;
        prev_ll = ll;
        /* M step */
        for (int c = 0; c < k; c++) {
            double Nc = 0;
            for (int i = 0; i < n; i++) Nc += resp[(size_t)i * k + c];
            if (Nc < 1e-10) { /* dead component: keep, tiny weight */
                g->weights[c] = 1e-10;
                continue;
            }
            g->weights[c] = Nc / n;
            double *mu = g->means + (size_t)c * d;
            memset(mu, 0, (size_t)d * sizeof(double));
            for (int i = 0; i < n; i++) {
                double r = resp[(size_t)i * k + c];
                for (int j = 0; j < d; j++) mu[j] += r * X[(size_t)i * d + j];
            }
            for (int j = 0; j < d; j++) mu[j] /= Nc;
            double *cov = covs + (size_t)c * d * d;
            memset(cov, 0, (size_t)d * d * sizeof(double));
            for (int i = 0; i < n; i++) {
                double r = resp[(size_t)i * k + c];
                for (int a = 0; a < d; a++)
                    for (int b2 = 0; b2 < d; b2++)
                        cov[a * d + b2] += r * (X[(size_t)i * d + a] - mu[a]) *
                                            (X[(size_t)i * d + b2] - mu[b2]);
            }
            for (int t = 0; t < d * d; t++) cov[t] /= Nc;
        }
        /* renormalise weights (dead-component guard) */
        double ws = 0;
        for (int c = 0; c < k; c++) ws += g->weights[c];
        for (int c = 0; c < k; c++) g->weights[c] /= ws;
    }
    for (int c = 0; c < k; c++)
        chol_factor_jitter(covs + (size_t)c * d * d, d, reg,
                           g->chols + (size_t)c * d * d);
    free(resp); free(covs); free(tmp);
    return g;
}
void ml_gmm_predict_proba(const MlGmm *gmm, const double *X, int n,
                          double *out) {
    if (!gmm || !X || !out) return;
    double *tmp = dalloc((size_t)gmm->d);
    if (!tmp) return;
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < gmm->k; c++)
            out[(size_t)i * gmm->k + c] =
                log(gmm->weights[c] > 0 ? gmm->weights[c] : 1e-300) +
                mvn_logpdf(X + (size_t)i * gmm->d,
                           gmm->means + (size_t)c * gmm->d,
                           gmm->chols + (size_t)c * gmm->d * gmm->d,
                           gmm->d, tmp);
        softmax_row(out + (size_t)i * gmm->k, gmm->k);
    }
    free(tmp);
}
void ml_gmm_predict(const MlGmm *gmm, const double *X, int n, int *out) {
    if (!gmm || !X || !out) return;
    double *proba = dalloc((size_t)(n > 0 ? n : 1) * gmm->k);
    if (!proba) return;
    ml_gmm_predict_proba(gmm, X, n, proba);
    for (int i = 0; i < n; i++)
        out[i] = argmax_row(proba + (size_t)i * gmm->k, gmm->k);
    free(proba);
}
const double *ml_gmm_means(const MlGmm *gmm) { return gmm ? gmm->means : NULL; }
const double *ml_gmm_weights(const MlGmm *gmm) {
    return gmm ? gmm->weights : NULL;
}
double ml_gmm_loglikelihood(const MlGmm *gmm) {
    return gmm ? gmm->loglik : 0;
}
void ml_gmm_free(MlGmm *gmm) {
    if (!gmm) return;
    free(gmm->weights); free(gmm->means); free(gmm->chols); free(gmm);
}

/* ================= Naive Bayes ================= */
struct MlNb {
    int classes, d, multinomial;
    double *log_prior; /* classes */
    double *a; /* gaussian: means (classes x d); multinomial: log theta */
    double *b; /* gaussian: variances (classes x d); else NULL */
};
static MlNb *nb_alloc(int classes, int d, int multinomial) {
    MlNb *m = (MlNb *)calloc(1, sizeof(MlNb));
    if (!m) return NULL;
    m->classes = classes; m->d = d; m->multinomial = multinomial;
    m->log_prior = dalloc((size_t)classes);
    m->a = (double *)calloc((size_t)classes * d, sizeof(double));
    m->b = multinomial ? NULL
                       : (double *)calloc((size_t)classes * d, sizeof(double));
    if (!m->log_prior || !m->a || (!multinomial && !m->b)) {
        ml_nb_free(m); return NULL;
    }
    return m;
}
static int *nb_counts(const int *y, int n, int classes, MlNb *m) {
    int *cnt = (int *)calloc((size_t)classes, sizeof(int));
    if (!cnt) return NULL;
    for (int i = 0; i < n; i++)
        if (y[i] >= 0 && y[i] < classes) cnt[y[i]]++;
    for (int c = 0; c < classes; c++)
        m->log_prior[c] = cnt[c] > 0 ? log((double)cnt[c] / n) : -1e300;
    return cnt;
}
MlNb *ml_nb_gaussian_fit(const double *X, const int *y, int n, int d,
                         int classes) {
    if (!X || !y || n < 1 || d < 1 || classes < 2) return NULL;
    MlNb *m = nb_alloc(classes, d, 0);
    if (!m) return NULL;
    int *cnt = nb_counts(y, n, classes, m);
    if (!cnt) { ml_nb_free(m); return NULL; }
    for (int i = 0; i < n; i++) {
        if (y[i] < 0 || y[i] >= classes) continue;
        for (int j = 0; j < d; j++)
            m->a[(size_t)y[i] * d + j] += X[(size_t)i * d + j];
    }
    for (int c = 0; c < classes; c++)
        if (cnt[c] > 0)
            for (int j = 0; j < d; j++) m->a[(size_t)c * d + j] /= cnt[c];
    double maxvar = 0;
    for (int i = 0; i < n; i++) {
        if (y[i] < 0 || y[i] >= classes) continue;
        for (int j = 0; j < d; j++) {
            double t = X[(size_t)i * d + j] - m->a[(size_t)y[i] * d + j];
            m->b[(size_t)y[i] * d + j] += t * t;
        }
    }
    for (int c = 0; c < classes; c++)
        for (int j = 0; j < d; j++) {
            if (cnt[c] > 0) m->b[(size_t)c * d + j] /= cnt[c];
            if (m->b[(size_t)c * d + j] > maxvar)
                maxvar = m->b[(size_t)c * d + j];
        }
    double floor_var = 1e-9 * (maxvar > 0 ? maxvar : 1);
    for (int t = 0; t < classes * d; t++)
        if (m->b[t] < floor_var) m->b[t] = floor_var;
    free(cnt);
    return m;
}
MlNb *ml_nb_multinomial_fit(const double *X, const int *y, int n, int d,
                            int classes, double alpha) {
    if (!X || !y || n < 1 || d < 1 || classes < 2) return NULL;
    if (alpha <= 0) alpha = 1;
    MlNb *m = nb_alloc(classes, d, 1);
    if (!m) return NULL;
    int *cnt = nb_counts(y, n, classes, m);
    if (!cnt) { ml_nb_free(m); return NULL; }
    for (int i = 0; i < n; i++) {
        if (y[i] < 0 || y[i] >= classes) continue;
        for (int j = 0; j < d; j++) {
            double v = X[(size_t)i * d + j];
            m->a[(size_t)y[i] * d + j] += v > 0 ? v : 0;
        }
    }
    for (int c = 0; c < classes; c++) {
        double tot = 0;
        for (int j = 0; j < d; j++) tot += m->a[(size_t)c * d + j];
        for (int j = 0; j < d; j++)
            m->a[(size_t)c * d + j] =
                log((m->a[(size_t)c * d + j] + alpha) / (tot + alpha * d));
    }
    free(cnt);
    return m;
}
void ml_nb_predict_proba(const MlNb *nb, const double *X, int n, double *out) {
    if (!nb || !X || !out) return;
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < nb->classes; c++) {
            double v = nb->log_prior[c];
            for (int j = 0; j < nb->d; j++) {
                double x = X[(size_t)i * nb->d + j];
                if (nb->multinomial) {
                    v += (x > 0 ? x : 0) * nb->a[(size_t)c * nb->d + j];
                } else {
                    double var = nb->b[(size_t)c * nb->d + j];
                    double t = x - nb->a[(size_t)c * nb->d + j];
                    v += -0.5 * (log(2 * M_PI * var) + t * t / var);
                }
            }
            out[(size_t)i * nb->classes + c] = v;
        }
        softmax_row(out + (size_t)i * nb->classes, nb->classes);
    }
}
void ml_nb_predict_class(const MlNb *nb, const double *X, int n, int *out) {
    if (!nb || !X || !out) return;
    double *proba = dalloc((size_t)(n > 0 ? n : 1) * nb->classes);
    if (!proba) return;
    ml_nb_predict_proba(nb, X, n, proba);
    for (int i = 0; i < n; i++)
        out[i] = argmax_row(proba + (size_t)i * nb->classes, nb->classes);
    free(proba);
}
void ml_nb_free(MlNb *nb) {
    if (!nb) return;
    free(nb->log_prior); free(nb->a); free(nb->b); free(nb);
}

/* ================= LDA / QDA ================= */
/* Shared class means + priors; LDA keeps one pooled Cholesky factor
 * plus Sigma^{-1} mu per class, QDA one factor per class. */
struct MlLda {
    int classes, d;
    double *log_prior, *means; /* classes, classes x d */
    double *chol;              /* d x d pooled */
    double *w;                 /* classes x d: Sigma^{-1} mu_c */
    double *c0;                /* classes: -0.5 mu_c^T w_c */
};
struct MlQda {
    int classes, d;
    double *log_prior, *means;
    double *chols; /* classes x d x d */
};
static int class_stats(const double *X, const int *y, int n, int d,
                       int classes, double *means, double *log_prior,
                       int *cnt) {
    memset(means, 0, (size_t)classes * d * sizeof(double));
    memset(cnt, 0, (size_t)classes * sizeof(int));
    for (int i = 0; i < n; i++) {
        if (y[i] < 0 || y[i] >= classes) continue;
        cnt[y[i]]++;
        for (int j = 0; j < d; j++)
            means[(size_t)y[i] * d + j] += X[(size_t)i * d + j];
    }
    for (int c = 0; c < classes; c++) {
        if (cnt[c] == 0) return -1;
        log_prior[c] = log((double)cnt[c] / n);
        for (int j = 0; j < d; j++) means[(size_t)c * d + j] /= cnt[c];
    }
    return 0;
}
MlLda *ml_lda_fit(const double *X, const int *y, int n, int d, int classes,
                  double shrinkage) {
    if (!X || !y || n <= classes || d < 1 || classes < 2) return NULL;
    shrinkage = clampd(shrinkage, 0, 1);
    MlLda *m = (MlLda *)calloc(1, sizeof(MlLda));
    if (!m) return NULL;
    m->classes = classes; m->d = d;
    m->log_prior = dalloc((size_t)classes);
    m->means = dalloc((size_t)classes * d);
    m->chol = dalloc((size_t)d * d);
    m->w = dalloc((size_t)classes * d);
    m->c0 = dalloc((size_t)classes);
    int *cnt = (int *)malloc((size_t)classes * sizeof(int));
    double *cov = (double *)calloc((size_t)d * d, sizeof(double));
    if (!m->log_prior || !m->means || !m->chol || !m->w || !m->c0 ||
        !cnt || !cov) {
        ml_lda_free(m); free(cnt); free(cov); return NULL;
    }
    if (class_stats(X, y, n, d, classes, m->means, m->log_prior, cnt) != 0) {
        ml_lda_free(m); free(cnt); free(cov); return NULL;
    }
    for (int i = 0; i < n; i++) {
        if (y[i] < 0 || y[i] >= classes) continue;
        const double *mu = m->means + (size_t)y[i] * d;
        for (int a = 0; a < d; a++)
            for (int b2 = 0; b2 < d; b2++)
                cov[a * d + b2] += (X[(size_t)i * d + a] - mu[a]) *
                                    (X[(size_t)i * d + b2] - mu[b2]);
    }
    double denom = n - classes;
    double trace = 0;
    for (int a = 0; a < d; a++) trace += cov[a * d + a] / denom;
    double mu_iso = trace / d;
    for (int a = 0; a < d; a++)
        for (int b2 = 0; b2 < d; b2++) {
            cov[a * d + b2] /= denom;
            cov[a * d + b2] *= (1 - shrinkage);
            if (a == b2) cov[a * d + b2] += shrinkage * mu_iso;
        }
    free(cnt);
    if (chol_factor_jitter(cov, d, 1e-10, m->chol) != 0) {
        ml_lda_free(m); free(cov); return NULL;
    }
    free(cov);
    for (int c = 0; c < classes; c++) {
        chol_solve(m->chol, d, m->means + (size_t)c * d,
                   m->w + (size_t)c * d);
        double v = 0;
        for (int j = 0; j < d; j++)
            v += m->means[(size_t)c * d + j] * m->w[(size_t)c * d + j];
        m->c0[c] = -0.5 * v;
    }
    return m;
}
void ml_lda_predict_proba(const MlLda *lda, const double *X, int n,
                          double *out) {
    if (!lda || !X || !out) return;
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < lda->classes; c++) {
            double v = lda->log_prior[c] + lda->c0[c];
            for (int j = 0; j < lda->d; j++)
                v += X[(size_t)i * lda->d + j] * lda->w[(size_t)c * lda->d + j];
            out[(size_t)i * lda->classes + c] = v;
        }
        softmax_row(out + (size_t)i * lda->classes, lda->classes);
    }
}
void ml_lda_predict_class(const MlLda *lda, const double *X, int n, int *out) {
    if (!lda || !X || !out) return;
    double *proba = dalloc((size_t)(n > 0 ? n : 1) * lda->classes);
    if (!proba) return;
    ml_lda_predict_proba(lda, X, n, proba);
    for (int i = 0; i < n; i++)
        out[i] = argmax_row(proba + (size_t)i * lda->classes, lda->classes);
    free(proba);
}
void ml_lda_free(MlLda *lda) {
    if (!lda) return;
    free(lda->log_prior); free(lda->means); free(lda->chol);
    free(lda->w); free(lda->c0); free(lda);
}
MlQda *ml_qda_fit(const double *X, const int *y, int n, int d, int classes,
                  double reg) {
    if (!X || !y || n < 1 || d < 1 || classes < 2) return NULL;
    if (reg <= 0) reg = 1e-6;
    MlQda *m = (MlQda *)calloc(1, sizeof(MlQda));
    if (!m) return NULL;
    m->classes = classes; m->d = d;
    m->log_prior = dalloc((size_t)classes);
    m->means = dalloc((size_t)classes * d);
    m->chols = dalloc((size_t)classes * d * d);
    int *cnt = (int *)malloc((size_t)classes * sizeof(int));
    double *covs = (double *)calloc((size_t)classes * d * d, sizeof(double));
    if (!m->log_prior || !m->means || !m->chols || !cnt || !covs) {
        ml_qda_free(m); free(cnt); free(covs); return NULL;
    }
    if (class_stats(X, y, n, d, classes, m->means, m->log_prior, cnt) != 0) {
        ml_qda_free(m); free(cnt); free(covs); return NULL;
    }
    for (int i = 0; i < n; i++) {
        if (y[i] < 0 || y[i] >= classes) continue;
        const double *mu = m->means + (size_t)y[i] * d;
        double *cov = covs + (size_t)y[i] * d * d;
        for (int a = 0; a < d; a++)
            for (int b2 = 0; b2 < d; b2++)
                cov[a * d + b2] += (X[(size_t)i * d + a] - mu[a]) *
                                    (X[(size_t)i * d + b2] - mu[b2]);
    }
    for (int c = 0; c < classes; c++) {
        double *cov = covs + (size_t)c * d * d;
        double denom = cnt[c] > 1 ? cnt[c] - 1 : 1;
        for (int t = 0; t < d * d; t++) cov[t] /= denom;
        if (chol_factor_jitter(cov, d, reg,
                               m->chols + (size_t)c * d * d) != 0) {
            ml_qda_free(m); free(cnt); free(covs); return NULL;
        }
    }
    free(cnt); free(covs);
    return m;
}
void ml_qda_predict_proba(const MlQda *qda, const double *X, int n,
                          double *out) {
    if (!qda || !X || !out) return;
    double *tmp = dalloc((size_t)qda->d);
    if (!tmp) return;
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < qda->classes; c++)
            out[(size_t)i * qda->classes + c] = qda->log_prior[c] +
                mvn_logpdf(X + (size_t)i * qda->d,
                           qda->means + (size_t)c * qda->d,
                           qda->chols + (size_t)c * qda->d * qda->d,
                           qda->d, tmp);
        softmax_row(out + (size_t)i * qda->classes, qda->classes);
    }
    free(tmp);
}
void ml_qda_predict_class(const MlQda *qda, const double *X, int n, int *out) {
    if (!qda || !X || !out) return;
    double *proba = dalloc((size_t)(n > 0 ? n : 1) * qda->classes);
    if (!proba) return;
    ml_qda_predict_proba(qda, X, n, proba);
    for (int i = 0; i < n; i++)
        out[i] = argmax_row(proba + (size_t)i * qda->classes, qda->classes);
    free(proba);
}
void ml_qda_free(MlQda *qda) {
    if (!qda) return;
    free(qda->log_prior); free(qda->means); free(qda->chols); free(qda);
}

/* ================= DBSCAN (exact O(n^2)) ================= */
int ml_dbscan(const double *X, int n, int d, double eps, int min_samples,
              int *labels_out) {
    if (!X || !labels_out || n < 1 || d < 1 || eps <= 0 || min_samples < 1)
        return -1;
    double eps2 = eps * eps;
    int *queue = (int *)malloc((size_t)n * sizeof(int));
    char *inqueue = (char *)calloc((size_t)n, 1);
    if (!queue || !inqueue) { free(queue); free(inqueue); return -1; }
    for (int i = 0; i < n; i++) labels_out[i] = -2; /* unvisited */
    int cluster = 0;
    for (int i = 0; i < n; i++) {
        if (labels_out[i] != -2) continue;
        int cnt = 0;
        for (int j = 0; j < n; j++)
            if (dist2(X + (size_t)i * d, X + (size_t)j * d, d) <= eps2) cnt++;
        if (cnt < min_samples) { labels_out[i] = -1; continue; }
        /* expand cluster BFS */
        int qh = 0, qt = 0;
        labels_out[i] = cluster;
        queue[qt++] = i; inqueue[i] = 1;
        while (qh < qt) {
            int p = queue[qh++];
            int pcnt = 0;
            for (int j = 0; j < n; j++)
                if (dist2(X + (size_t)p * d, X + (size_t)j * d, d) <= eps2)
                    pcnt++;
            if (pcnt < min_samples) continue; /* border point */
            for (int j = 0; j < n; j++) {
                if (dist2(X + (size_t)p * d, X + (size_t)j * d, d) > eps2)
                    continue;
                if (labels_out[j] == -2 || labels_out[j] == -1) {
                    labels_out[j] = cluster;
                    if (!inqueue[j]) { queue[qt++] = j; inqueue[j] = 1; }
                }
            }
        }
        memset(inqueue, 0, (size_t)n);
        cluster++;
    }
    free(queue); free(inqueue);
    return cluster;
}

/* ================= Isolation forest ================= */
typedef struct {
    int feature;      /* -1 = leaf */
    double split;
    int left, right;  /* child node indices */
    int size;         /* samples reaching node (leaf correction) */
} ITreeNode;
struct MlIforest {
    int d, n_trees, psi;
    ITreeNode **trees;
    int *tree_nodes;
};
static double iforest_c(int m) {
    if (m <= 1) return 0;
    double H = 0;
    for (int i = 1; i <= m - 1; i++) H += 1.0 / i;
    return 2 * H - 2.0 * (m - 1) / m;
}
/* Recursive build over idx[lo,hi); nodes appended to dynamic array. */
static int iforest_build(const double *X, int d, int *idx, int lo, int hi,
                         int depth, int max_depth, MlRng *rng,
                         ITreeNode **nodes, int *nn, int *cap) {
    if (*nn >= *cap) {
        *cap = *cap ? *cap * 2 : 64;
        *nodes = (ITreeNode *)realloc(*nodes, (size_t)*cap * sizeof(ITreeNode));
        if (!*nodes) return -1;
    }
    int self = (*nn)++;
    (*nodes)[self].feature = -1;
    (*nodes)[self].split = 0;
    (*nodes)[self].left = (*nodes)[self].right = -1;
    (*nodes)[self].size = hi - lo;
    if (hi - lo <= 1 || depth >= max_depth) return self;
    /* pick a feature with non-degenerate range (few tries) */
    int feat = -1; double mn = 0, mx = 0;
    for (int t = 0; t < d * 2; t++) {
        int f = ml_rng_int(rng, d);
        mn = mx = X[(size_t)idx[lo] * d + f];
        for (int i = lo + 1; i < hi; i++) {
            double v = X[(size_t)idx[i] * d + f];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        if (mx > mn) { feat = f; break; }
    }
    if (feat < 0) return self;
    double split = mn + ml_rng_uniform(rng) * (mx - mn);
    int mid = lo;
    for (int i = lo; i < hi; i++)
        if (X[(size_t)idx[i] * d + feat] < split) {
            int tmp = idx[mid]; idx[mid] = idx[i]; idx[i] = tmp;
            mid++;
        }
    if (mid == lo || mid == hi) return self;
    (*nodes)[self].feature = feat;
    (*nodes)[self].split = split;
    int left = iforest_build(X, d, idx, lo, mid, depth + 1, max_depth, rng,
                             nodes, nn, cap);
    int right = iforest_build(X, d, idx, mid, hi, depth + 1, max_depth, rng,
                              nodes, nn, cap);
    (*nodes)[self].left = left;
    (*nodes)[self].right = right;
    return self;
}
MlIforest *ml_iforest_fit(const double *X, int n, int d, int n_trees,
                          int subsample, MlRng *rng) {
    if (!X || n < 2 || d < 1) return NULL;
    if (n_trees <= 0) n_trees = 100;
    if (subsample <= 0) subsample = 256;
    int psi = subsample < n ? subsample : n;
    MlRng local_rng;
    if (!rng) { ml_rng_seed(&local_rng, 1); rng = &local_rng; }
    MlIforest *m = (MlIforest *)calloc(1, sizeof(MlIforest));
    if (!m) return NULL;
    m->d = d; m->n_trees = n_trees; m->psi = psi;
    m->trees = (ITreeNode **)calloc((size_t)n_trees, sizeof(ITreeNode *));
    m->tree_nodes = (int *)calloc((size_t)n_trees, sizeof(int));
    int *idx = (int *)malloc((size_t)n * sizeof(int));
    if (!m->trees || !m->tree_nodes || !idx) {
        ml_iforest_free(m); free(idx); return NULL;
    }
    int max_depth = (int)ceil(log2((double)psi));
    if (max_depth < 1) max_depth = 1;
    for (int t = 0; t < n_trees; t++) {
        for (int i = 0; i < n; i++) idx[i] = i;
        for (int i = 0; i < psi; i++) { /* partial Fisher-Yates */
            int j = i + ml_rng_int(rng, n - i);
            int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
        }
        ITreeNode *nodes = NULL; int nn = 0, cap = 0;
        iforest_build(X, d, idx, 0, psi, 0, max_depth, rng,
                      &nodes, &nn, &cap);
        m->trees[t] = nodes;
        m->tree_nodes[t] = nn;
    }
    free(idx);
    return m;
}
void ml_iforest_score(const MlIforest *m, const double *X, int n,
                      double *out) {
    if (!m || !X || !out) return;
    double cpsi = iforest_c(m->psi);
    for (int i = 0; i < n; i++) {
        double total = 0;
        for (int t = 0; t < m->n_trees; t++) {
            const ITreeNode *nodes = m->trees[t];
            int node = 0, depth = 0;
            while (nodes[node].feature >= 0) {
                node = X[(size_t)i * m->d + nodes[node].feature] <
                               nodes[node].split
                           ? nodes[node].left
                           : nodes[node].right;
                depth++;
            }
            total += depth + iforest_c(nodes[node].size);
        }
        double avg = total / m->n_trees;
        out[i] = cpsi > 0 ? pow(2.0, -avg / cpsi) : 0.5;
    }
}
void ml_iforest_free(MlIforest *m) {
    if (!m) return;
    if (m->trees)
        for (int t = 0; t < m->n_trees; t++) free(m->trees[t]);
    free(m->trees); free(m->tree_nodes); free(m);
}

/* ================= t-SNE (exact O(n^2)) =================
 * Exact affinities + exact gradient: O(n^2) time/memory per iter,
 * suitable for n up to a few thousand. No Barnes-Hut / FFT approx. */
int ml_tsne(const double *X, int n, int d, double perplexity, int iters,
            double lr, MlRng *rng, double *Y_out) {
    if (!X || !Y_out || n < 4 || d < 1 || perplexity < 1 ||
        perplexity >= n || iters < 1)
        return -1;
    if (lr <= 0) lr = 200;
    MlRng local_rng;
    if (!rng) { ml_rng_seed(&local_rng, 1); rng = &local_rng; }
    double *D = dalloc((size_t)n * n);
    double *P = dalloc((size_t)n * n);
    double *Q = dalloc((size_t)n * n);
    double *grad = dalloc((size_t)n * 2);
    double *vel = (double *)calloc((size_t)n * 2, sizeof(double));
    double *gains = dalloc((size_t)n * 2);
    if (!D || !P || !Q || !grad || !vel || !gains) {
        free(D); free(P); free(Q); free(grad); free(vel); free(gains);
        return -1;
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            D[i * n + j] = dist2(X + (size_t)i * d, X + (size_t)j * d, d);
    /* conditional affinities: binary search beta_i for target entropy */
    double target = log(perplexity);
    for (int i = 0; i < n; i++) {
        double beta = 1, lo = -1, hi = -1; /* -1 = unbounded */
        for (int t = 0; t < 60; t++) {
            double sum = 0;
            for (int j = 0; j < n; j++) {
                P[i * n + j] = (j == i) ? 0 : exp(-beta * D[i * n + j]);
                sum += P[i * n + j];
            }
            if (sum <= 0) { beta *= 0.5; continue; }
            double H = 0;
            for (int j = 0; j < n; j++) {
                double p = P[i * n + j] / sum;
                if (p > 1e-12) H -= p * log(p);
            }
            double diff = H - target;
            if (fabs(diff) < 1e-5) break;
            if (diff > 0) { /* entropy too high: increase beta */
                lo = beta;
                beta = hi < 0 ? beta * 2 : 0.5 * (beta + hi);
            } else {
                hi = beta;
                beta = lo < 0 ? beta * 0.5 : 0.5 * (beta + lo);
            }
        }
        double sum = 0;
        for (int j = 0; j < n; j++) sum += P[i * n + j];
        if (sum > 0)
            for (int j = 0; j < n; j++) P[i * n + j] /= sum;
    }
    /* symmetrise: P = (P + P^T) / (2n), floor for stability */
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            double v = (P[i * n + j] + P[j * n + i]) / (2.0 * n);
            if (v < 1e-12) v = 1e-12;
            P[i * n + j] = P[j * n + i] = v;
        }
    for (int i = 0; i < n; i++) P[i * n + i] = 0;
    for (int i = 0; i < n * 2; i++) {
        Y_out[i] = ml_rng_normal(rng) * 1e-4;
        gains[i] = 1;
    }
    int exaggerate_until = iters < 250 ? iters / 4 : 250;
    for (int iter = 0; iter < iters; iter++) {
        double exagg = iter < exaggerate_until ? 4.0 : 1.0;
        double momentum = iter < exaggerate_until ? 0.5 : 0.8;
        /* Student-t affinities Q */
        double qsum = 0;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                if (i == j) { Q[i * n + j] = 0; continue; }
                double dy0 = Y_out[i * 2] - Y_out[j * 2];
                double dy1 = Y_out[i * 2 + 1] - Y_out[j * 2 + 1];
                Q[i * n + j] = 1.0 / (1.0 + dy0 * dy0 + dy1 * dy1);
                qsum += Q[i * n + j];
            }
        memset(grad, 0, (size_t)n * 2 * sizeof(double));
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                if (i == j) continue;
                double q = Q[i * n + j] / qsum;
                double coeff = 4 * (exagg * P[i * n + j] - q) * Q[i * n + j];
                grad[i * 2] += coeff * (Y_out[i * 2] - Y_out[j * 2]);
                grad[i * 2 + 1] += coeff * (Y_out[i * 2 + 1] - Y_out[j * 2 + 1]);
            }
        for (int i = 0; i < n * 2; i++) {
            /* adaptive gains (Jacobs): grow when sign flips vs velocity */
            if ((grad[i] > 0) != (vel[i] > 0)) gains[i] += 0.2;
            else gains[i] *= 0.8;
            if (gains[i] < 0.01) gains[i] = 0.01;
            vel[i] = momentum * vel[i] - lr * gains[i] * grad[i];
            Y_out[i] += vel[i];
        }
        double mx = 0, my = 0;
        for (int i = 0; i < n; i++) { mx += Y_out[i * 2]; my += Y_out[i * 2 + 1]; }
        mx /= n; my /= n;
        for (int i = 0; i < n; i++) {
            Y_out[i * 2] -= mx; Y_out[i * 2 + 1] -= my;
        }
    }
    free(D); free(P); free(Q); free(grad); free(vel); free(gains);
    return 0;
}
