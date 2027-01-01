#include "libml.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ---------- Scaler ---------- */
void ml_scaler_fit(MlScaler *s, const double *X, int n, int d){
    s->d = d;
    s->mean = calloc(d, sizeof(double)); s->scale = calloc(d, sizeof(double));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < d; j++) s->mean[j] += X[i*d+j]/n;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < d; j++){
            double e = X[i*d+j]-s->mean[j]; s->scale[j] += e*e/n;
        }
    for (int j = 0; j < d; j++){
        s->scale[j] = sqrt(s->scale[j]);
        if (s->scale[j] == 0) s->scale[j] = 1.0;
    }
}
void ml_scaler_transform(const MlScaler *s, double *X, int n){
    for (int i = 0; i < n; i++)
        for (int j = 0; j < s->d; j++)
            X[i*s->d+j] = (X[i*s->d+j]-s->mean[j])/s->scale[j];
}
void ml_scaler_free(MlScaler *s){ free(s->mean); free(s->scale); }

void ml_train_test_split(int n, double test_frac, MlRng *rng,
                         int *train_idx, int *n_train,
                         int *test_idx, int *n_test){
    int *perm = malloc(n*sizeof(int));
    for (int i = 0; i < n; i++) perm[i] = i;
    for (int i = n-1; i > 0; i--){
        int j = ml_rng_int(rng, i+1);
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    *n_test = (int)(n*test_frac + 0.5);
    *n_train = n - *n_test;
    memcpy(test_idx, perm, *n_test*sizeof(int));
    memcpy(train_idx, perm+*n_test, *n_train*sizeof(int));
    free(perm);
}

/* ---------- Linear / Ridge (normal equations, Gaussian elim) ---------- */
int ml_linear_regression_fit(const double *X, const double *y, int n, int d,
                             double lambda, double *coef, double *intercept){
    int m = d+1;
    double *A = calloc((size_t)m*m, sizeof(double));
    double *b = calloc(m, sizeof(double));
    for (int i = 0; i < n; i++){
        for (int a = 0; a < m; a++){
            double xa = a < d ? X[i*d+a] : 1.0;
            b[a] += xa*y[i];
            for (int c = 0; c < m; c++){
                double xc = c < d ? X[i*d+c] : 1.0;
                A[a*m+c] += xa*xc;
            }
        }
    }
    for (int a = 0; a < d; a++) A[a*m+a] += lambda;  /* don't penalise intercept */
    /* Gaussian elimination with partial pivoting */
    for (int col = 0; col < m; col++){
        int piv = col; double best = fabs(A[col*m+col]);
        for (int r = col+1; r < m; r++)
            if (fabs(A[r*m+col]) > best){ best = fabs(A[r*m+col]); piv = r; }
        if (best < 1e-12){ free(A); free(b); return -1; }
        if (piv != col){
            for (int c = 0; c < m; c++){
                double tmp = A[col*m+c]; A[col*m+c] = A[piv*m+c]; A[piv*m+c] = tmp;
            }
            double tmp = b[col]; b[col] = b[piv]; b[piv] = tmp;
        }
        for (int r = col+1; r < m; r++){
            double f = A[r*m+col]/A[col*m+col];
            for (int c = col; c < m; c++) A[r*m+c] -= f*A[col*m+c];
            b[r] -= f*b[col];
        }
    }
    double *sol = calloc(m, sizeof(double));
    for (int r = m-1; r >= 0; r--){
        double s = b[r];
        for (int c = r+1; c < m; c++) s -= A[r*m+c]*sol[c];
        sol[r] = s/A[r*m+r];
    }
    memcpy(coef, sol, d*sizeof(double)); *intercept = sol[d];
    free(A); free(b); free(sol);
    return 0;
}
void ml_linear_predict(const double *X, int n, int d,
                       const double *coef, double intercept, double *out){
    for (int i = 0; i < n; i++){
        double s = intercept;
        for (int j = 0; j < d; j++) s += X[i*d+j]*coef[j];
        out[i] = s;
    }
}

/* ---------- Logistic regression ---------- */
int ml_logistic_regression_fit(const double *X, const int *y, int n, int d,
                               double lr, int iters, double l2,
                               double *coef, double *intercept){
    memset(coef, 0, d*sizeof(double)); *intercept = 0;
    double *g = malloc(d*sizeof(double));
    for (int it = 0; it < iters; it++){
        memset(g, 0, d*sizeof(double)); double gi = 0;
        for (int i = 0; i < n; i++){
            double z = *intercept;
            for (int j = 0; j < d; j++) z += X[i*d+j]*coef[j];
            double p = 1.0/(1.0+exp(-z));
            double e = p - y[i];
            gi += e/n;
            for (int j = 0; j < d; j++) g[j] += e*X[i*d+j]/n;
        }
        for (int j = 0; j < d; j++) coef[j] -= lr*(g[j] + l2*coef[j]);
        *intercept -= lr*gi;
    }
    free(g);
    return 0;
}
void ml_logistic_predict_proba(const double *X, int n, int d,
                               const double *coef, double intercept, double *out){
    ml_linear_predict(X, n, d, coef, intercept, out);
    for (int i = 0; i < n; i++) out[i] = 1.0/(1.0+exp(-out[i]));
}

/* ---------- KMeans ---------- */
static double dist2(const double *a, const double *b, int d){
    double s = 0; for (int j = 0; j < d; j++){ double e = a[j]-b[j]; s += e*e; }
    return s;
}
void ml_kmeans(const double *X, int n, int d, int k, int max_iter,
               MlRng *rng, double *centroids, int *labels, double *inertia){
    /* k-means++ init */
    int first = ml_rng_int(rng, n);
    memcpy(centroids, &X[first*d], d*sizeof(double));
    double *d2 = malloc(n*sizeof(double));
    for (int c = 1; c < k; c++){
        double total = 0;
        for (int i = 0; i < n; i++){
            double best = 1e300;
            for (int j = 0; j < c; j++){
                double dd = dist2(&X[i*d], &centroids[j*d], d);
                if (dd < best) best = dd;
            }
            d2[i] = best; total += best;
        }
        double r = ml_rng_uniform(rng)*total, acc = 0; int pick = n-1;
        for (int i = 0; i < n; i++){ acc += d2[i]; if (acc >= r){ pick = i; break; } }
        memcpy(&centroids[c*d], &X[pick*d], d*sizeof(double));
    }
    free(d2);
    double *sums = malloc((size_t)k*d*sizeof(double));
    int *counts = malloc(k*sizeof(int));
    for (int it = 0; it < max_iter; it++){
        int changed = 0;
        for (int i = 0; i < n; i++){
            int best = 0; double bd = 1e300;
            for (int c = 0; c < k; c++){
                double dd = dist2(&X[i*d], &centroids[c*d], d);
                if (dd < bd){ bd = dd; best = c; }
            }
            if (labels[i] != best) changed = 1;
            labels[i] = best;
        }
        memset(sums, 0, (size_t)k*d*sizeof(double));
        memset(counts, 0, k*sizeof(int));
        for (int i = 0; i < n; i++){
            counts[labels[i]]++;
            for (int j = 0; j < d; j++) sums[labels[i]*d+j] += X[i*d+j];
        }
        for (int c = 0; c < k; c++)
            if (counts[c] > 0)
                for (int j = 0; j < d; j++) centroids[c*d+j] = sums[c*d+j]/counts[c];
        if (!changed && it > 0) break;
    }
    double iner = 0;
    for (int i = 0; i < n; i++) iner += dist2(&X[i*d], &centroids[labels[i]*d], d);
    if (inertia) *inertia = iner;
    free(sums); free(counts);
}

/* ---------- PCA (Jacobi eigen) ---------- */
void ml_pca(const double *X, int n, int d, double *components,
            double *explained_ratio, double *mean_out){
    for (int j = 0; j < d; j++){
        double s = 0; for (int i = 0; i < n; i++) s += X[i*d+j];
        mean_out[j] = s/n;
    }
    double *C = calloc((size_t)d*d, sizeof(double));
    for (int i = 0; i < n; i++)
        for (int a = 0; a < d; a++)
            for (int b = 0; b < d; b++)
                C[a*d+b] += (X[i*d+a]-mean_out[a])*(X[i*d+b]-mean_out[b])/(n-1);
    double *V = calloc((size_t)d*d, sizeof(double));
    for (int i = 0; i < d; i++) V[i*d+i] = 1.0;
    for (int sweep = 0; sweep < 100; sweep++){
        double off = 0;
        for (int p = 0; p < d; p++) for (int q = p+1; q < d; q++) off += C[p*d+q]*C[p*d+q];
        if (off < 1e-24) break;
        for (int p = 0; p < d; p++) for (int q = p+1; q < d; q++){
            if (fabs(C[p*d+q]) < 1e-15) continue;
            double theta = 0.5*atan2(2*C[p*d+q], C[q*d+q]-C[p*d+p]);
            double c = cos(theta), s = sin(theta);
            for (int k = 0; k < d; k++){
                double ckp = C[k*d+p], ckq = C[k*d+q];
                C[k*d+p] = c*ckp - s*ckq; C[k*d+q] = s*ckp + c*ckq;
            }
            for (int k = 0; k < d; k++){
                double cpk = C[p*d+k], cqk = C[q*d+k];
                C[p*d+k] = c*cpk - s*cqk; C[q*d+k] = s*cpk + c*cqk;
            }
            for (int k = 0; k < d; k++){
                double vkp = V[k*d+p], vkq = V[k*d+q];
                V[k*d+p] = c*vkp - s*vkq; V[k*d+q] = s*vkp + c*vkq;
            }
        }
    }
    /* sort eigenvalues descending */
    int *order = malloc(d*sizeof(int));
    for (int i = 0; i < d; i++) order[i] = i;
    for (int i = 0; i < d; i++) for (int j = i+1; j < d; j++)
        if (C[order[j]*d+order[j]] > C[order[i]*d+order[i]]){
            int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }
    double total = 0; for (int i = 0; i < d; i++) total += C[i*d+i];
    for (int i = 0; i < d; i++){
        int col = order[i];
        explained_ratio[i] = total > 0 ? C[col*d+col]/total : 0;
        for (int k = 0; k < d; k++) components[i*d+k] = V[k*d+col];
    }
    free(C); free(V); free(order);
}
void ml_pca_transform(const double *X, int n, int d, const double *mean,
                      const double *components, int k, double *out){
    for (int i = 0; i < n; i++)
        for (int c = 0; c < k; c++){
            double s = 0;
            for (int j = 0; j < d; j++) s += (X[i*d+j]-mean[j])*components[c*d+j];
            out[i*k+c] = s;
        }
}

/* ---------- Metrics ---------- */
double ml_accuracy(const int *y_true, const int *y_pred, int n){
    int ok = 0; for (int i = 0; i < n; i++) if (y_true[i] == y_pred[i]) ok++;
    return (double)ok/n;
}
double ml_mse(const double *y_true, const double *y_pred, int n){
    double s = 0;
    for (int i = 0; i < n; i++){ double e = y_true[i]-y_pred[i]; s += e*e; }
    return s/n;
}
double ml_r2(const double *y_true, const double *y_pred, int n){
    double mean = 0; for (int i = 0; i < n; i++) mean += y_true[i]/n;
    double ss_res = 0, ss_tot = 0;
    for (int i = 0; i < n; i++){
        double e = y_true[i]-y_pred[i]; ss_res += e*e;
        double t = y_true[i]-mean; ss_tot += t*t;
    }
    return ss_tot > 0 ? 1.0 - ss_res/ss_tot : 0.0;
}
void ml_confusion_matrix(const int *y_true, const int *y_pred, int n,
                         int classes, int *confusion){
    memset(confusion, 0, (size_t)classes*classes*sizeof(int));
    for (int i = 0; i < n; i++) confusion[y_true[i]*classes+y_pred[i]]++;
}
