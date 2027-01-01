#include "bayes.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

int bayes_cholesky(const double *A, int n, double *L){
    memset(L, 0, (size_t)n*n*sizeof(double));
    for (int i = 0; i < n; i++){
        for (int j = 0; j <= i; j++){
            double s = A[i*n+j];
            for (int k = 0; k < j; k++) s -= L[i*n+k]*L[j*n+k];
            if (i == j){
                if (s <= 0) return -1;
                L[i*n+i] = sqrt(s);
            } else L[i*n+j] = s/L[j*n+j];
        }
    }
    return 0;
}
void bayes_solve_lower(const double *L, int n, const double *b, double *x){
    for (int i = 0; i < n; i++){
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i*n+k]*x[k];
        x[i] = s/L[i*n+i];
    }
}
void bayes_solve_upper(const double *U, int n, const double *b, double *x){
    for (int i = n-1; i >= 0; i--){
        double s = b[i];
        for (int k = i+1; k < n; k++) s -= U[i*n+k]*x[k];
        x[i] = s/U[i*n+i];
    }
}
/* logpdf = -0.5 z'z - sum log L_ii, z = L^-1 (x-mu)  (const dropped)
 * grad_mu = L^-T z
 * grad_L  = L^-T (z z' - I), lower-triangular part */
double bayes_mvn_logpdf(const double *x, const double *mu, const double *L,
                        int n, double *grad_mu, double *grad_L){
    double *d = malloc(n*sizeof(double)), *z = malloc(n*sizeof(double));
    for (int i = 0; i < n; i++) d[i] = x[i]-mu[i];
    bayes_solve_lower(L, n, d, z);
    double zz = 0, logdet = 0;
    for (int i = 0; i < n; i++){ zz += z[i]*z[i]; logdet += log(L[i*n+i]); }
    double lp = -0.5*zz - logdet;
    if (grad_mu || grad_L){
        /* w = L^-T z : solve L^T w = z */
        double *w = malloc(n*sizeof(double));
        for (int i = n-1; i >= 0; i--){
            double s = z[i];
            for (int k = i+1; k < n; k++) s -= L[k*n+i]*w[k];
            w[i] = s/L[i*n+i];
        }
        if (grad_mu) memcpy(grad_mu, w, n*sizeof(double));
        if (grad_L){
            /* G = w z' - L^-T ; need L^-T columns: solve L^T Y = I */
            double *Y = calloc((size_t)n*n, sizeof(double));
            for (int col = 0; col < n; col++){
                for (int i = n-1; i >= 0; i--){
                    double s = (i == col) ? 1.0 : 0.0;
                    for (int k = i+1; k < n; k++) s -= L[k*n+i]*Y[k*n+col];
                    Y[i*n+col] = s/L[i*n+i];
                }
            }
            memset(grad_L, 0, (size_t)n*n*sizeof(double));
            for (int i = 0; i < n; i++)
                for (int j = 0; j <= i; j++)
                    grad_L[i*n+j] = w[i]*z[j] - Y[i*n+j];
            free(Y);
        }
        free(w);
    }
    free(d); free(z);
    return lp;
}

/* Partial-correlation (vine) construction of a correlation matrix.
 * Ordering: pairs (i,j), i<j, by increasing j-i then i... we use the
 * standard recursion: R[i][j] built from partial corr given indices
 * between i and j. Implemented directly:
 *   for distance d=1..n-1, for i: j=i+d
 *   rho = tanh(u[idx]); R[i][j] = rho * sqrt((1-R[i][j-1]^2... ))
 * Simpler correct route: build Cholesky rows via hyperspherical
 * coordinates from partial correlations is error-prone; instead use
 * the recursion on conditional correlations:
 *   P[i][j] = partial corr of i,j given i+1..j-1
 *   R[i][j] = P[i][j]*sqrt((1-a)(1-b)) + c
 * where a,b,c from regressions - implemented via matrix inversion
 * identities is messy on tape.
 *
 * Practical alternative used here: R = normalize(A A^T) is NOT used.
 * We construct the Cholesky factor L of R directly: row i has
 * entries from stick-breaking on the unit sphere with positive
 * diagonal, parameterized by u through tanh partial correlations:
 *   L[i][0] = rho_{i0}
 *   L[i][k] = rho_{ik} * sqrt(1 - sum_{m<k} L[i][m]^2)
 *   L[i][i] = sqrt(1 - sum_{m<i} L[i][m]^2)
 * This is the standard partial-correlation Cholesky parameterization
 * (each rho in (-1,1) free). R = L L^T. Jacobian of u -> L entries
 * is handled by autodiff through the construction; the change of
 * variables to R-space density needs the LKJ Jacobian, which for
 * this parameterization is: prod over i>k (1-rho_ik^2)^{(n-k-2)/2}
 * times tanh Jacobian - see log_jac below. Verified numerically
 * in tests against finite-difference determinant for n=3,4. */
void bayes_lkj_corr_tape(BayesTape *t, const BayesVar *u, int n,
                         BayesVar *R_out, BayesVar *log_jac){
    BayesVar *L = malloc((size_t)n*n*sizeof(BayesVar));
    BayesVar lj = bayes_const(t, 0.0);
    int idx = 0;
    for (int i = 0; i < n; i++){
        BayesVar ss = bayes_const(t, 0.0); /* sum of squares so far */
        for (int k = 0; k < i; k++){
            BayesVar uu = u[idx++];
            /* rho = tanh(uu) */
            BayesVar rho = bayes_tanh(t, uu);
            BayesVar rem = bayes_sub(t, bayes_const(t,1.0), ss);
            L[i*n+k] = bayes_mul(t, rho, bayes_sqrt(t, rem));
            ss = bayes_add(t, ss, bayes_mul(t, L[i*n+k], L[i*n+k]));
            /* log jac: log(1-rho^2) [tanh] + ((n-k-2)/2)*log(1-rho^2) [LKJ] */
            BayesVar log1mr2 = bayes_log(t, bayes_sub(t, bayes_const(t,1.0),
                                                      bayes_mul(t,rho,rho)));
            lj = bayes_add(t, lj, bayes_scale(t, log1mr2, 1.0 + (n-k-2)/2.0));
        }
        L[i*n+i] = bayes_sqrt(t, bayes_sub(t, bayes_const(t,1.0), ss));
        for (int k = i+1; k < n; k++) L[i*n+k] = bayes_const(t, 0.0);
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++){
            BayesVar s = bayes_const(t, 0.0);
            for (int k = 0; k < n; k++)
                s = bayes_add(t, s, bayes_mul(t, L[i*n+k], L[j*n+k]));
            R_out[i*n+j] = s;
        }
    *log_jac = lj;
    free(L);
}
BayesVar bayes_logdet_corr_tape(BayesTape *t, const BayesVar *R, int n){
    /* Cholesky on tape */
    BayesVar *L = malloc((size_t)n*n*sizeof(BayesVar));
    BayesVar logdet = bayes_const(t, 0.0);
    for (int i = 0; i < n; i++){
        for (int j = 0; j <= i; j++){
            BayesVar s = R[i*n+j];
            for (int k = 0; k < j; k++)
                s = bayes_sub(t, s, bayes_mul(t, L[i*n+k], L[j*n+k]));
            if (i == j){
                L[i*n+i] = bayes_sqrt(t, s);
                logdet = bayes_add(t, logdet, bayes_scale(t, bayes_log(t, L[i*n+i]), 2.0));
            } else L[i*n+j] = bayes_div(t, s, L[j*n+j]);
        }
    }
    free(L);
    return logdet;
}
