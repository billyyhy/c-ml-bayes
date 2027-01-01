#include "bayes.h"
#include "bayes_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---------- RNG ---------- */
void bayes_rng_seed(BayesRng *r, unsigned long long seed){
    r->s = seed ? seed : 88172645463325252ULL; r->has_spare = 0;
}
double bayes_rng_uniform(BayesRng *r){
    r->s ^= r->s >> 12; r->s ^= r->s << 25; r->s ^= r->s >> 27;
    unsigned long long x = r->s * 2685821657736338717ULL;
    return ((x >> 11) + 0.5) * (1.0/9007199254740992.0);
}
double bayes_rng_normal(BayesRng *r){
    if (r->has_spare){ r->has_spare = 0; return r->spare; }
    double u1 = bayes_rng_uniform(r), u2 = bayes_rng_uniform(r);
    double rad = sqrt(-2.0*log(u1)), ang = 2.0*M_PI*u2;
    r->spare = rad*sin(ang); r->has_spare = 1;
    return rad*cos(ang);
}

/* ---------- Tape ---------- */
struct BayesTape {
    double *val, *grd, *dloc;   /* dloc: 2 per node */
    int *par, *npar;            /* par: 2 per node */
    size_t cap, n;
};
BayesTape *bayes_tape_new(size_t capacity){
    BayesTape *t = malloc(sizeof *t);
    t->cap = capacity; t->n = 0;
    t->val = malloc(capacity*sizeof(double));
    t->grd = malloc(capacity*sizeof(double));
    t->dloc = malloc(2*capacity*sizeof(double));
    t->par = malloc(2*capacity*sizeof(int));
    t->npar = malloc(capacity*sizeof(int));
    return t;
}
void bayes_tape_free(BayesTape *t){
    free(t->val); free(t->grd); free(t->dloc); free(t->par); free(t->npar); free(t);
}
void bayes_tape_reset(BayesTape *t){ t->n = 0; }
static BayesVar node(BayesTape *t, double v){
    if (t->n >= t->cap){ /* grow geometrically */
        t->cap *= 2;
        t->val = realloc(t->val, t->cap*sizeof(double));
        t->grd = realloc(t->grd, t->cap*sizeof(double));
        t->dloc = realloc(t->dloc, 2*t->cap*sizeof(double));
        t->par = realloc(t->par, 2*t->cap*sizeof(int));
        t->npar = realloc(t->npar, t->cap*sizeof(int));
    }
    BayesVar i = (BayesVar)t->n++;
    t->val[i] = v; t->grd[i] = 0.0; t->npar[i] = 0;
    return i;
}
static BayesVar op2(BayesTape *t, double v, BayesVar a, double da, BayesVar b, double db){
    BayesVar i = node(t, v);
    t->par[2*i] = a; t->dloc[2*i] = da; t->par[2*i+1] = b; t->dloc[2*i+1] = db; t->npar[i] = 2;
    return i;
}
static BayesVar op1(BayesTape *t, double v, BayesVar a, double da){
    BayesVar i = node(t, v);
    t->par[2*i] = a; t->dloc[2*i] = da; t->npar[i] = 1;
    return i;
}
BayesVar bayes_const(BayesTape *t, double x){ return node(t, x); }
BayesVar bayes_add(BayesTape *t, BayesVar a, BayesVar b){ return op2(t, t->val[a]+t->val[b], a, 1, b, 1); }
BayesVar bayes_sub(BayesTape *t, BayesVar a, BayesVar b){ return op2(t, t->val[a]-t->val[b], a, 1, b, -1); }
BayesVar bayes_mul(BayesTape *t, BayesVar a, BayesVar b){ return op2(t, t->val[a]*t->val[b], a, t->val[b], b, t->val[a]); }
BayesVar bayes_div(BayesTape *t, BayesVar a, BayesVar b){
    double vb = t->val[b]; return op2(t, t->val[a]/vb, a, 1.0/vb, b, -t->val[a]/(vb*vb)); }
BayesVar bayes_neg(BayesTape *t, BayesVar a){ return op1(t, -t->val[a], a, -1); }
BayesVar bayes_scale(BayesTape *t, BayesVar a, double s){ return op1(t, t->val[a]*s, a, s); }
BayesVar bayes_exp(BayesTape *t, BayesVar a){ double e = exp(t->val[a]); return op1(t, e, a, e); }
BayesVar bayes_log(BayesTape *t, BayesVar a){ return op1(t, log(t->val[a]), a, 1.0/t->val[a]); }
BayesVar bayes_sqrt(BayesTape *t, BayesVar a){ double s = sqrt(t->val[a]); return op1(t, s, a, 0.5/s); }
BayesVar bayes_tanh(BayesTape *t, BayesVar a){ double th = tanh(t->val[a]); return op1(t, th, a, 1-th*th); }
BayesVar bayes_pow_const(BayesTape *t, BayesVar a, double p){
    return op1(t, pow(t->val[a], p), a, p*pow(t->val[a], p-1)); }
BayesVar bayes_log1pexp(BayesTape *t, BayesVar a){
    double x = t->val[a];
    double v = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x));
    double d = 1.0/(1.0+exp(-x));               /* sigmoid */
    return op1(t, v, a, d);
}
double bayes_value(const BayesTape *t, BayesVar a){ return t->val[a]; }
void bayes_backward(BayesTape *t, BayesVar root){
    t->grd[root] = 1.0;
    for (BayesVar i = root; i >= 0; i--)
        for (int k = 0; k < t->npar[i]; k++)
            t->grd[t->par[2*i+k]] += t->grd[i] * t->dloc[2*i+k];
}
double bayes_grad(const BayesTape *t, BayesVar a){ return t->grd[a]; }

/* ---------- Log densities ---------- */
BayesVar bayes_logpdf_normal(BayesTape *t, BayesVar x, BayesVar mu, BayesVar sigma){
    BayesVar z = bayes_div(t, bayes_sub(t, x, mu), sigma);
    BayesVar lp = bayes_scale(t, bayes_mul(t, z, z), -0.5);
    lp = bayes_sub(t, lp, bayes_log(t, sigma));
    return bayes_scale(t, lp, 1.0); /* -0.5*log(2pi) constant dropped */
}
BayesVar bayes_logpdf_student_t(BayesTape *t, BayesVar x, double nu, BayesVar mu, BayesVar sigma){
    BayesVar z = bayes_div(t, bayes_sub(t, x, mu), sigma);
    BayesVar q = bayes_add(t, bayes_const(t, 1.0),
                           bayes_scale(t, bayes_mul(t, z, z), 1.0/nu));
    BayesVar lp = bayes_scale(t, bayes_log(t, q), -0.5*(nu+1.0));
    return bayes_sub(t, lp, bayes_log(t, sigma)); /* lgamma const dropped */
}
BayesVar bayes_logpmf_bernoulli_logit(BayesTape *t, int y, BayesVar eta){
    BayesVar lse = bayes_log1pexp(t, eta);
    return y ? bayes_sub(t, eta, lse) : bayes_neg(t, lse);
}
BayesVar bayes_logpmf_poisson_log(BayesTape *t, int y, BayesVar log_lambda){
    BayesVar lp = bayes_scale(t, log_lambda, (double)y);
    return bayes_sub(t, lp, bayes_exp(t, log_lambda)); /* -log(y!) dropped */
}

/* ---------- HMC ---------- */
/* One chain, self-contained (own RNG/scratch) so chains can run on
 * separate threads. RNG seeded from hash(cfg->seed, c), init jitter
 * included: output depends only on (cfg, c, init row c), never on
 * thread count or scheduling. */
static void hmc_run_chain(int c, BayesLogPost logpost, void *ctx,
                          const BayesHmcConfig *cfg, const double *init,
                          BayesHmcResult *out){
    int dim = cfg->dim;
    double *theta = malloc(dim*sizeof(double)), *grad = malloc(dim*sizeof(double));
    double *tn = malloc(dim*sizeof(double)), *gn = malloc(dim*sizeof(double));
    double *p = malloc(dim*sizeof(double)), *pn = malloc(dim*sizeof(double));
    BayesRng rng; bayes_rng_seed(&rng, bayes_seed_derive(cfg->seed, (unsigned long long)c));
    for (int j = 0; j < dim; j++)
        theta[j] = init ? init[c*dim+j] : 0.5*bayes_rng_normal(&rng);
    double lp = logpost(theta, grad, ctx);
    int acc = 0, kept = 0, total = cfg->warmup + cfg->draws;
    for (int it = 0; it < total; it++){
        for (int j = 0; j < dim; j++){
            p[j] = bayes_rng_normal(&rng);
            tn[j] = theta[j];
            pn[j] = p[j] + 0.5*cfg->step_size*grad[j];
        }
        double lpn = lp;
        for (int l = 0; l < cfg->leapfrog; l++){
            for (int j = 0; j < dim; j++) tn[j] += cfg->step_size*pn[j];
            lpn = logpost(tn, gn, ctx);
            if (l < cfg->leapfrog-1)
                for (int j = 0; j < dim; j++) pn[j] += cfg->step_size*gn[j];
        }
        double Hold = -lp, Hnew = -lpn;
        for (int j = 0; j < dim; j++){
            pn[j] = -(pn[j] + 0.5*cfg->step_size*gn[j]);
            Hold += 0.5*p[j]*p[j]; Hnew += 0.5*pn[j]*pn[j];
        }
        if (!isfinite(Hnew) || fabs(Hnew-Hold) > 1000.0) out->divergences[c]++;
        if (log(bayes_rng_uniform(&rng)) < Hold-Hnew){
            memcpy(theta, tn, dim*sizeof(double));
            memcpy(grad, gn, dim*sizeof(double));
            lp = lpn; acc++;
        }
        if (it >= cfg->warmup){
            memcpy(&out->draws[((size_t)c*cfg->draws+kept)*dim], theta, dim*sizeof(double));
            kept++;
        }
    }
    out->accept_rate[c] = (double)acc/total;
    free(theta); free(grad); free(tn); free(gn); free(p); free(pn);
}
int bayes_hmc_sample(BayesLogPost logpost, void *ctx,
                     const BayesHmcConfig *cfg, const double *init,
                     BayesHmcResult *out){
    int dim = cfg->dim;
    out->chains = cfg->chains; out->n_draws = cfg->draws; out->dim = dim;
    out->draws = malloc((size_t)cfg->chains*cfg->draws*dim*sizeof(double));
    out->accept_rate = malloc(cfg->chains*sizeof(double));
    out->divergences = calloc(cfg->chains, sizeof(int));
    /* Parallel only on explicit opt-in (n_threads > 1): the caller's
     * logpost/ctx may not be thread-safe. Without OpenMP the pragma
     * is ignored and results are identical, just sequential. */
    int nt = bayes_threads_optin(cfg->n_threads, cfg->chains);
#pragma omp parallel for schedule(dynamic,1) num_threads(nt)
    for (int c = 0; c < cfg->chains; c++)
        hmc_run_chain(c, logpost, ctx, cfg, init, out);
    return 0;
}
void bayes_hmc_result_free(BayesHmcResult *r){
    free(r->draws); free(r->accept_rate); free(r->divergences);
}

/* ---------- Diagnostics ---------- */
static double chain_mean(const double *d, int c, int n, int dim, int j){
    double s = 0; for (int i = 0; i < n; i++) s += d[((size_t)c*n+i)*dim+j];
    return s/n;
}
void bayes_rhat(const double *d, int chains, int n, int dim, double *out){
    for (int j = 0; j < dim; j++){
        double grand = 0, W = 0;
        for (int c = 0; c < chains; c++){
            double m = chain_mean(d, c, n, dim, j); grand += m/chains;
            double v = 0;
            for (int i = 0; i < n; i++){ double e = d[((size_t)c*n+i)*dim+j]-m; v += e*e; }
            W += v/(n-1)/chains;
        }
        double B = 0;
        for (int c = 0; c < chains; c++){
            double e = chain_mean(d, c, n, dim, j)-grand; B += e*e;
        }
        B = B*n/(chains-1);
        out[j] = sqrt(((n-1.0)/n*W + B/n)/W);
    }
}
void bayes_ess(const double *d, int chains, int n, int dim, double *out){
    /* Geyer initial monotone sequence on pooled autocorrelation */
    for (int j = 0; j < dim; j++){
        double *rho = calloc(n, sizeof(double));
        for (int c = 0; c < chains; c++){
            double m = chain_mean(d, c, n, dim, j), denom = 0;
            for (int i = 0; i < n; i++){ double e = d[((size_t)c*n+i)*dim+j]-m; denom += e*e; }
            for (int lag = 0; lag < n; lag++){
                double s = 0;
                for (int i = 0; i+lag < n; i++)
                    s += (d[((size_t)c*n+i)*dim+j]-m)*(d[((size_t)c*n+i+lag)*dim+j]-m);
                rho[lag] += s/denom/chains;
            }
        }
        double tau = -1.0, prev_pair = 1e300;
        for (int k = 0; 2*k+1 < n; k++){
            double pair = rho[2*k] + rho[2*k+1];
            if (pair < 0) break;
            if (pair > prev_pair) pair = prev_pair;   /* monotone */
            prev_pair = pair; tau += 2*pair;
        }
        if (tau < 1.0/(chains*n)) tau = 1.0/(chains*n);
        out[j] = chains*n/tau;
        free(rho);
    }
}
void bayes_posterior_mean_sd(const double *d, int chains, int n, int dim,
                             double *mean, double *sd){
    for (int j = 0; j < dim; j++){
        double s = 0; size_t tot = (size_t)chains*n;
        for (int c = 0; c < chains; c++)
            for (int i = 0; i < n; i++) s += d[((size_t)c*n+i)*dim+j];
        mean[j] = s/tot; double v = 0;
        for (int c = 0; c < chains; c++)
            for (int i = 0; i < n; i++){ double e = d[((size_t)c*n+i)*dim+j]-mean[j]; v += e*e; }
        sd[j] = sqrt(v/(tot-1));
    }
}
