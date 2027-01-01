#include "bayes.h"
#include "bayes_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* NUTS (Hoffman & Gelman 2014 Alg. 6), diagonal mass matrix.
 * Momentum p ~ N(0, M); kinetic = 0.5 * sum(p_j^2 / M_j).
 * inv_mass[j] = 1/M_j = posterior variance estimate. */

typedef struct {
    BayesLogPost logpost; void *ctx; int dim;
    double *inv_mass; BayesRng *rng;
    int divergences;
    double *Sigma;   /* dense inv-mass (covariance est), or NULL */
    double *Lsig;    /* Cholesky of Sigma */
} Sampler;
static void apply_sigma(const Sampler *s, const double *p, double *out){
    if (!s->Sigma){ for(int j=0;j<s->dim;j++) out[j]=s->inv_mass[j]*p[j]; return; }
    for(int i=0;i<s->dim;i++){ double a=0;
        for(int k=0;k<s->dim;k++) a+=s->Sigma[i*s->dim+k]*p[k];
        out[i]=a; }
}
static void sample_momentum(Sampler *s, double *p){
    if (!s->Sigma){ for(int j=0;j<s->dim;j++) p[j]=bayes_rng_normal(s->rng)/sqrt(s->inv_mass[j]); return; }
    double *z=malloc(s->dim*sizeof(double));
    for(int j=0;j<s->dim;j++) z[j]=bayes_rng_normal(s->rng);
    /* p ~ N(0, Sigma^-1): solve Lsig^T p = z */
    for(int i=s->dim-1;i>=0;i--){ double a=z[i];
        for(int k=i+1;k<s->dim;k++) a-=s->Lsig[k*s->dim+i]*p[k];
        p[i]=a/s->Lsig[i*s->dim+i]; }
    free(z);
}

static double kinetic(const Sampler *s, const double *p){
    double *sp=malloc(s->dim*sizeof(double)); apply_sigma(s,p,sp);
    double k=0; for(int j=0;j<s->dim;j++) k+=p[j]*sp[j];
    free(sp); return 0.5*k;
}
/* one leapfrog step; theta/p updated in place, grad/lp refreshed */
static double leapfrog(Sampler *s, double *theta, double *p, double *grad, double eps){
    for (int j = 0; j < s->dim; j++) p[j] += 0.5*eps*grad[j];
    { double *sp=malloc(s->dim*sizeof(double)); apply_sigma(s,p,sp);
      for (int j = 0; j < s->dim; j++) theta[j] += eps*sp[j];
      free(sp); }
    double lp = s->logpost(theta, grad, s->ctx);
    for (int j = 0; j < s->dim; j++) p[j] += 0.5*eps*grad[j];
    return lp;
}
static int stop_criterion(const Sampler *s, const double *tm, const double *tp,
                          const double *pm, const double *pp){
    double dot_m = 0, dot_p = 0;
    double *sm=malloc(s->dim*sizeof(double)), *sp=malloc(s->dim*sizeof(double));
    apply_sigma(s,pm,sm); apply_sigma(s,pp,sp);
    for (int j = 0; j < s->dim; j++){
        double d = tp[j]-tm[j];
        dot_m += d*sm[j]; dot_p += d*sp[j];
    }
    free(sm); free(sp);
    return dot_m < 0 || dot_p < 0;
}

typedef struct {
    double *tm, *pm, *tp, *pp, *tprop, *gprop;
    double lp_prop; int n; int s; double alpha; int n_alpha;
} Tree;
static void tree_free(Tree *t){
    free(t->tm); free(t->pm); free(t->tp); free(t->pp); free(t->tprop); free(t->gprop);
}
static double *dupv(const double *x, int dim){
    double *y = malloc(dim*sizeof(double)); memcpy(y, x, dim*sizeof(double)); return y;
}

static Tree build_tree(Sampler *s, const double *theta, const double *p,
                       const double *grad, double logu, int v, int depth,
                       double eps, double lp0){
    int dim = s->dim; Tree t; memset(&t, 0, sizeof t);
    if (depth == 0){
        t.tm = dupv(theta, dim); t.pm = dupv(p, dim);
        t.tp = dupv(theta, dim); t.pp = dupv(p, dim);
        double *g = dupv(grad, dim);
        double lp = leapfrog(s, t.tp, t.pp, g, v*eps);
        double joint = lp - kinetic(s, t.pp);
        if (!isfinite(joint) || joint < lp0 - 1000.0) s->divergences++;
        t.n = (logu <= joint) ? 1 : 0;
        t.s = (logu < joint + 1000.0) ? 1 : 0;
        t.tprop = dupv(t.tp, dim); t.gprop = g; t.lp_prop = lp;
        memcpy(t.tm, t.tp, dim*sizeof(double)); memcpy(t.pm, t.pp, dim*sizeof(double));
        double dH = joint - lp0;
        t.alpha = dH > 0 ? 1.0 : exp(dH); t.n_alpha = 1;
        return t;
    }
    Tree left = build_tree(s, theta, p, grad, logu, v, depth-1, eps, lp0);
    if (!left.s){ return left; }
    Tree right;
    if (v == -1) right = build_tree(s, left.tm, left.pm, left.gprop, logu, v, depth-1, eps, lp0);
    else         right = build_tree(s, left.tp, left.pp, left.gprop, logu, v, depth-1, eps, lp0);
    /* merge */
    t.alpha = left.alpha + right.alpha;
    t.n_alpha = left.n_alpha + right.n_alpha;
    t.n = left.n + right.n;
    if (v == -1){ t.tm = right.tm; t.pm = right.pm; t.tp = left.tp; t.pp = left.pp; }
    else        { t.tm = left.tm;  t.pm = left.pm;  t.tp = right.tp; t.pp = right.pp; }
    /* choose proposal proportional to n */
    if (right.n > 0 && bayes_rng_uniform(s->rng) < (double)right.n / t.n){
        t.tprop = right.tprop; t.gprop = right.gprop; t.lp_prop = right.lp_prop;
        free(left.tprop); free(left.gprop);
    } else {
        t.tprop = left.tprop; t.gprop = left.gprop; t.lp_prop = left.lp_prop;
        free(right.tprop); free(right.gprop);
    }
    /* free the endpoint arrays not adopted */
    if (v == -1){ free(left.tm); free(left.pm); free(right.tp); free(right.pp); }
    else        { free(right.tm); free(right.pm); free(left.tp); free(left.pp); }
    t.s = right.s && !stop_criterion(s, t.tm, t.tp, t.pm, t.pp);
    return t;
}

static double find_reasonable_epsilon(Sampler *s, const double *theta,
                                      const double *grad, double lp){
    int dim = s->dim; double eps = 1.0;
    double *p = malloc(dim*sizeof(double)), *tn = malloc(dim*sizeof(double)),
           *pn = malloc(dim*sizeof(double)), *gn = malloc(dim*sizeof(double));
    sample_momentum(s, p);
    memcpy(tn, theta, dim*sizeof(double)); memcpy(pn, p, dim*sizeof(double));
    memcpy(gn, grad, dim*sizeof(double));
    double lpn = leapfrog(s, tn, pn, gn, eps);
    double log_ratio = (lpn - kinetic(s, pn)) - (lp - kinetic(s, p));
    int a = log_ratio > log(0.5) ? 1 : -1;
    for (int i = 0; i < 100; i++){
        if ((a == 1 && log_ratio <= log(0.5)) || (a == -1 && log_ratio >= log(0.5))) break;
        eps *= pow(2.0, a);
        memcpy(tn, theta, dim*sizeof(double)); memcpy(pn, p, dim*sizeof(double));
        memcpy(gn, grad, dim*sizeof(double));
        lpn = leapfrog(s, tn, pn, gn, eps);
        log_ratio = (lpn - kinetic(s, pn)) - (lp - kinetic(s, p));
        if (!isfinite(log_ratio)) log_ratio = -1e300;
    }
    free(p); free(tn); free(pn); free(gn);
    return eps;
}

/* One chain, fully self-contained (own RNG/scratch) so chains can run
 * on separate threads. The chain RNG is seeded from hash(cfg->seed, c)
 * and also drives the init jitter, so the chain's output depends only
 * on (cfg, c, init row c) -- never on thread count or scheduling. */
static void nuts_run_chain(int c, BayesLogPost logpost, void *ctx,
                           const BayesNutsConfig *cfg, const double *init,
                           int init_buf, int term_buf,
                           BayesNutsResult *out){
    int dim = cfg->dim, W = cfg->warmup;
    BayesRng rng; bayes_rng_seed(&rng, bayes_seed_derive(cfg->seed, (unsigned long long)c));
    double *theta = malloc(dim*sizeof(double)), *grad = malloc(dim*sizeof(double));
    double *p = malloc(dim*sizeof(double)), *inv_mass = malloc(dim*sizeof(double));
    for (int j = 0; j < dim; j++){
        theta[j] = init ? init[c*dim+j] : 0.5*bayes_rng_normal(&rng);
        inv_mass[j] = 1.0;
    }
    Sampler s = { logpost, ctx, dim, inv_mass, &rng, 0, NULL, NULL };
    double lp = logpost(theta, grad, ctx);
    double eps = find_reasonable_epsilon(&s, theta, grad, lp);
    /* dual averaging state */
    double mu_da = log(10*eps), log_eps_bar = 0, h_bar = 0;
    int da_count = 0;
    /* mass window Welford */
    double *w_mean = calloc(dim, sizeof(double)), *w_m2 = calloc(dim, sizeof(double));
    double *w_cov = calloc((size_t)dim*dim, sizeof(double));
    double *Sigma = NULL, *Lsig = NULL;
    if (cfg->dense_mass){
        Sigma = calloc((size_t)dim*dim, sizeof(double));
        Lsig = calloc((size_t)dim*dim, sizeof(double));
        for(int j=0;j<dim;j++){ Sigma[j*dim+j]=1.0; Lsig[j*dim+j]=1.0; }
        s.Sigma = Sigma; s.Lsig = Lsig;
    }
    int w_n = 0, window = 25, next_window_end = init_buf + window;
    double accept_sum = 0;
    int total = W + cfg->draws, kept = 0;
    for (int it = 0; it < total; it++){
        int warm = it < W;
        sample_momentum(&s, p);
        double joint0 = lp - kinetic(&s, p);
        double logu = joint0 + log(bayes_rng_uniform(&rng));
        double *tm = dupv(theta, dim), *pm = dupv(p, dim);
        double *tp = dupv(theta, dim), *pp = dupv(p, dim);
        double *tprop = dupv(theta, dim), *gprop = dupv(grad, dim);
        double lp_prop = lp;
        int n = 1, cont = 1, depth = 0;
        double alpha_sum = 0; int n_alpha = 0;
        int div_before = s.divergences;
        while (cont && depth < cfg->max_treedepth){
            int v = bayes_rng_uniform(&rng) < 0.5 ? -1 : 1;
            Tree t;
            if (v == -1) t = build_tree(&s, tm, pm, gprop, logu, v, depth, eps, joint0);
            else         t = build_tree(&s, tp, pp, gprop, logu, v, depth, eps, joint0);
            if (t.s && bayes_rng_uniform(&rng) < fmin(1.0, (double)t.n / n)){
                free(tprop); free(gprop);
                tprop = dupv(t.tprop, dim); gprop = dupv(t.gprop, dim); lp_prop = t.lp_prop;
            }
            alpha_sum += t.alpha; n_alpha += t.n_alpha;
            n += t.n;
            if (v == -1){ free(tm); free(pm); tm = t.tm; pm = t.pm; free(t.tp); free(t.pp); }
            else        { free(tp); free(pp); tp = t.tp; pp = t.pp; free(t.tm); free(t.pm); }
            free(t.tprop); free(t.gprop);
            cont = t.s && !stop_criterion(&s, tm, tp, pm, pp);
            depth++;
        }
        if (depth >= cfg->max_treedepth && !warm) out->treedepth_hits[c]++;
        if (!warm) out->divergences[c] += s.divergences - div_before;
        memcpy(theta, tprop, dim*sizeof(double));
        memcpy(grad, gprop, dim*sizeof(double));
        lp = lp_prop;
        double accept_stat = n_alpha ? alpha_sum/n_alpha : 0;
        free(tm); free(pm); free(tp); free(pp); free(tprop); free(gprop);

        if (warm){
            /* dual averaging */
            da_count++;
            double eta = 1.0/(da_count + 10.0);
            h_bar = (1-eta)*h_bar + eta*(cfg->target_accept - accept_stat);
            double log_eps = mu_da - sqrt((double)da_count)/0.05 * h_bar;
            double eta2 = pow((double)da_count, -0.75);
            log_eps_bar = eta2*log_eps + (1-eta2)*log_eps_bar;
            eps = exp(log_eps);
            /* mass matrix window */
            if (it >= init_buf && it < W - term_buf){
                w_n++;
                { double *delta=malloc(dim*sizeof(double));
                  for (int j = 0; j < dim; j++){ delta[j]=theta[j]-w_mean[j]; w_mean[j]+=delta[j]/w_n; }
                  for (int a=0;a<dim;a++){
                      w_m2[a] += delta[a]*(theta[a]-w_mean[a]);
                      for (int b=0;b<dim;b++)
                          w_cov[a*dim+b] += delta[a]*(theta[b]-w_mean[b]);
                  }
                  free(delta); }
                if (it+1 == next_window_end || it+1 == W - term_buf){
                    if (w_n > 5){
                        for (int j = 0; j < dim; j++){
                            double var = w_m2[j]/(w_n-1);
                            inv_mass[j] = (w_n/(w_n+5.0))*var + 1e-3*(5.0/(w_n+5.0));
                            if (inv_mass[j] < 1e-10) inv_mass[j] = 1e-10;
                        }
                        if (cfg->dense_mass){
                            double shrink = w_n/(w_n+5.0);
                            for(int a=0;a<dim;a++) for(int b=0;b<dim;b++)
                                Sigma[a*dim+b] = shrink*w_cov[a*dim+b]/(w_n-1)
                                    + (a==b ? 1e-3*(5.0/(w_n+5.0)) : 0.0);
                            double jitter=0;
                            while (bayes_cholesky(Sigma,dim,Lsig)!=0 && jitter<1e-6){
                                jitter = jitter? jitter*10 : 1e-10;
                                for(int a=0;a<dim;a++) Sigma[a*dim+a]+=jitter;
                            }
                        }
                    }
                    memset(w_mean, 0, dim*sizeof(double));
                    memset(w_m2, 0, dim*sizeof(double));
                    memset(w_cov, 0, (size_t)dim*dim*sizeof(double)); w_n = 0;
                    window *= 2; next_window_end = it + 1 + window;
                    /* restart dual averaging after mass update */
                    eps = find_reasonable_epsilon(&s, theta, grad, lp);
                    mu_da = log(10*eps); log_eps_bar = 0; h_bar = 0; da_count = 0;
                }
            }
            if (it == W-1) eps = exp(log_eps_bar); /* freeze adapted step */
        } else {
            accept_sum += accept_stat;
            memcpy(&out->draws[((size_t)c*cfg->draws+kept)*dim], theta, dim*sizeof(double));
            kept++;
        }
    }
    out->accept_rate[c] = cfg->draws ? accept_sum/cfg->draws : 0;
    out->step_size[c] = eps;
    free(w_mean); free(w_m2); free(w_cov); free(Sigma); free(Lsig);
    free(theta); free(grad); free(p); free(inv_mass);
}

int bayes_nuts_sample_ctxs(BayesLogPost logpost, void *ctx, void *const *ctxs,
                           const BayesNutsConfig *cfg, const double *init,
                           BayesNutsResult *out){
    int dim = cfg->dim;
    out->chains = cfg->chains; out->n_draws = cfg->draws; out->dim = dim;
    out->draws = malloc((size_t)cfg->chains*cfg->draws*dim*sizeof(double));
    out->accept_rate = calloc(cfg->chains, sizeof(double));
    out->step_size = calloc(cfg->chains, sizeof(double));
    out->divergences = calloc(cfg->chains, sizeof(int));
    out->treedepth_hits = calloc(cfg->chains, sizeof(int));

    /* warmup schedule: init buffer, mass windows (25,50,100...), term buffer */
    int W = cfg->warmup;
    int init_buf = W >= 150 ? 15 : (W/10 > 0 ? W/10 : 0);
    int term_buf = W >= 150 ? 50 : (W/5 > 0 ? W/5 : 0);
    if (init_buf + term_buf >= W){ init_buf = 0; term_buf = 0; }

    /* cfg->n_threads is already resolved by the caller (see
     * bayes_internal.h); clamp defensively. Without OpenMP the pragma
     * is ignored and chains run sequentially with identical results.
     * dynamic,1: chains have variable cost (tree depth differs) and
     * hybrid P/E cores differ in speed; per-chain seeds make the
     * assignment irrelevant to results. */
    int nt = cfg->n_threads;
    if (nt < 1) nt = 1;
    if (nt > cfg->chains) nt = cfg->chains;
#pragma omp parallel for schedule(dynamic,1) num_threads(nt)
    for (int c = 0; c < cfg->chains; c++)
        nuts_run_chain(c, logpost, ctxs ? ctxs[c] : ctx, cfg, init,
                       init_buf, term_buf, out);
    return 0;
}

int bayes_nuts_sample(BayesLogPost logpost, void *ctx,
                      const BayesNutsConfig *cfg, const double *init,
                      BayesNutsResult *out){
    /* Generic path: parallel only on explicit opt-in (n_threads > 1),
     * since the caller's logpost/ctx may not be thread-safe. */
    BayesNutsConfig c = *cfg;
    c.n_threads = bayes_threads_optin(cfg->n_threads, cfg->chains);
    return bayes_nuts_sample_ctxs(logpost, ctx, NULL, &c, init, out);
}
void bayes_nuts_result_free(BayesNutsResult *r){
    free(r->draws); free(r->accept_rate); free(r->step_size);
    free(r->divergences); free(r->treedepth_hits);
}
