#include "bayes.h"
#include <math.h>

/* positive: x = exp(u), log|dx/du| = u */
BayesVar bayes_transform_positive(BayesTape *t, BayesVar u, BayesVar *log_jac){
    *log_jac = u;
    return bayes_exp(t, u);
}
/* bounded: x = lo + (hi-lo)*sigmoid(u)
 * log|dx/du| = log(hi-lo) + log sigmoid(u) + log sigmoid(-u)
 *             = log(hi-lo) - log1pexp(-u) - log1pexp(u) */
BayesVar bayes_transform_bounded(BayesTape *t, BayesVar u, double lo, double hi,
                                 BayesVar *log_jac){
    BayesVar sig = bayes_div(t, bayes_const(t,1.0),
                             bayes_add(t, bayes_const(t,1.0), bayes_exp(t, bayes_neg(t,u))));
    BayesVar x = bayes_add(t, bayes_const(t,lo), bayes_scale(t,sig,hi-lo));
    BayesVar lj = bayes_const(t, log(hi-lo));
    lj = bayes_sub(t, lj, bayes_log1pexp(t, bayes_neg(t,u)));
    lj = bayes_sub(t, lj, bayes_log1pexp(t, u));
    *log_jac = lj;
    return x;
}
/* Stick-breaking (Stan's simplex transform):
 * z_k = sigmoid(u_k - log(K-k)) for k=1..K-1 (1-indexed)
 * p_k = (1 - sum_{j<k} p_j) * z_k ; p_K = remainder
 * log|J| = sum_k [ log(1 - sum_{j<k} p_j) + log z_k + log(1-z_k) ] */
void bayes_transform_simplex(BayesTape *t, const BayesVar *u, int k,
                             BayesVar *p_out, BayesVar *log_jac){
    BayesVar remaining = bayes_const(t, 1.0);
    BayesVar lj = bayes_const(t, 0.0);
    for (int i = 0; i < k-1; i++){
        BayesVar shifted = bayes_sub(t, u[i], bayes_const(t, log((double)(k-1-i))));
        BayesVar z = bayes_div(t, bayes_const(t,1.0),
                               bayes_add(t, bayes_const(t,1.0),
                                         bayes_exp(t, bayes_neg(t,shifted))));
        p_out[i] = bayes_mul(t, remaining, z);
        lj = bayes_add(t, lj, bayes_log(t, remaining));
        lj = bayes_sub(t, lj, bayes_log1pexp(t, bayes_neg(t,shifted)));
        lj = bayes_sub(t, lj, bayes_log1pexp(t, shifted));
        remaining = bayes_mul(t, remaining, bayes_sub(t, bayes_const(t,1.0), z));
    }
    p_out[k-1] = remaining;
    *log_jac = lj;
}
