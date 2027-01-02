#include "rl.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

/* Linear contextual Thompson sampling meta-labeler; see rl.h for
   the model, the discounted pseudo-posterior and the NIG option.
   d is small (3-5 typical), so decide refactorizes B by Cholesky
   every call: O(d^3), no incremental-inverse drift to audit. */

struct RlLinTS {
    int d;
    double gamma, v, lambda, sigma2;
    int use_nig;
    double a0, b0;
    uint64_t seed;
    double *w0;      /* prior mean [d] */
    double *B;       /* precision [d*d] row-major, symmetric */
    double *f;       /* [d] */
    double q;        /* discounted sum r^2 (+ lambda||w0||^2 at reset) */
    double n_eff;    /* discounted update count */
    long n_updates;
    RlRng rng;
    double *chol;    /* scratch: Cholesky factor of B [d*d] */
    double *what;    /* scratch: posterior mean [d] */
    double *u;       /* scratch: sample direction [d] */
};

static int finite_bounded(const double *x, int d){
    for(int i=0;i<d;i++)
        if(!isfinite(x[i]) || fabs(x[i])>1e100) return 0;
    return 1;
}

/* Lower Cholesky factor L of B (B = L L'), into ts->chol.
   0 on success, -1 if B is not numerically positive definite
   (cannot happen for lambda>0, gamma>0 and bounded inputs except
   through overflow-scale contexts, which validation rejects). */
static int chol_factor(RlLinTS *ts){
    int d=ts->d;
    for(int i=0;i<d;i++) for(int j=0;j<d;j++){
        double s=ts->B[i*d+j];
        for(int k=0;k<j;k++) s-=ts->chol[i*d+k]*ts->chol[j*d+k];
        if(i==j){
            if(!(s>0.0) || !isfinite(s)) return -1;
            ts->chol[i*d+j]=sqrt(s);
        } else if(i>j){
            ts->chol[i*d+j]=s/ts->chol[j*d+j];
        } else ts->chol[i*d+j]=0.0;
    }
    return 0;
}
/* Solve B w = f via the factor: L y = f, then L' w = y. */
static void chol_solve_mean(RlLinTS *ts){
    int d=ts->d;
    for(int i=0;i<d;i++){
        double s=ts->f[i];
        for(int k=0;k<i;k++) s-=ts->chol[i*d+k]*ts->what[k];
        ts->what[i]=s/ts->chol[i*d+i];
    }
    for(int i=d-1;i>=0;i--){
        double s=ts->what[i];
        for(int k=i+1;k<d;k++) s-=ts->chol[k*d+i]*ts->what[k];
        ts->what[i]=s/ts->chol[i*d+i];
    }
}

RlLinTSConfig rl_lints_config_default(int d){
    RlLinTSConfig cfg;
    cfg.d=d; cfg.gamma=0.98; cfg.v=1.0; cfg.lambda=1.0; cfg.w0=NULL;
    cfg.sigma2=1.0; cfg.use_nig=0; cfg.nig_a0=2.0; cfg.nig_b0=1.0;
    cfg.seed=0;
    return cfg;
}

static void reset_state(RlLinTS *ts){
    int d=ts->d;
    memset(ts->B,0,(size_t)d*d*sizeof(double));
    ts->q=0.0;
    for(int i=0;i<d;i++){
        ts->B[i*d+i]=ts->lambda;
        ts->f[i]=ts->lambda*ts->w0[i];
        ts->q+=ts->lambda*ts->w0[i]*ts->w0[i];
    }
    ts->n_eff=0.0; ts->n_updates=0;
    rl_rng_seed(&ts->rng,ts->seed);
}

RlLinTS *rl_lints_create(const RlLinTSConfig *cfg){
    if(!cfg) return NULL;
    if(cfg->d<1 || cfg->d>128) return NULL;
    if(!isfinite(cfg->gamma) || cfg->gamma<=0.0 || cfg->gamma>1.0) return NULL;
    if(!isfinite(cfg->v) || cfg->v<0.0) return NULL;
    if(!isfinite(cfg->lambda) || cfg->lambda<=0.0) return NULL;
    if(!isfinite(cfg->sigma2) || cfg->sigma2<=0.0) return NULL;
    if(cfg->use_nig && (!isfinite(cfg->nig_a0) || cfg->nig_a0<=0.0 ||
                        !isfinite(cfg->nig_b0) || cfg->nig_b0<=0.0)) return NULL;
    if(cfg->w0 && !finite_bounded(cfg->w0,cfg->d)) return NULL;
    RlLinTS *ts=calloc(1,sizeof *ts);
    if(!ts) return NULL;
    int d=cfg->d;
    ts->d=d; ts->gamma=cfg->gamma; ts->v=cfg->v; ts->lambda=cfg->lambda;
    ts->sigma2=cfg->sigma2; ts->use_nig=cfg->use_nig?1:0;
    ts->a0=cfg->nig_a0; ts->b0=cfg->nig_b0; ts->seed=cfg->seed;
    ts->w0=calloc(d,sizeof(double));
    ts->B=malloc((size_t)d*d*sizeof(double));
    ts->f=malloc(d*sizeof(double));
    ts->chol=malloc((size_t)d*d*sizeof(double));
    ts->what=malloc(d*sizeof(double));
    ts->u=malloc(d*sizeof(double));
    if(!ts->w0||!ts->B||!ts->f||!ts->chol||!ts->what||!ts->u){
        rl_lints_free(ts); return NULL;
    }
    if(cfg->w0) memcpy(ts->w0,cfg->w0,d*sizeof(double));
    reset_state(ts);
    return ts;
}

void rl_lints_free(RlLinTS *ts){
    if(!ts) return;
    free(ts->w0); free(ts->B); free(ts->f);
    free(ts->chol); free(ts->what); free(ts->u);
    free(ts);
}

int rl_lints_decide(RlLinTS *ts,const double *x,double threshold,
                    double *score_out,int *take_out){
    if(!ts || !x || !isfinite(threshold)) return -1;
    if(!finite_bounded(x,ts->d)) return -1;
    if(chol_factor(ts)!=0) return -1;
    chol_solve_mean(ts);
    double score=0.0;
    for(int i=0;i<ts->d;i++) score+=x[i]*ts->what[i];
    if(ts->v>0.0){
        double s2=ts->sigma2;
        if(ts->use_nig){
            /* sigma2|data ~ InvGamma(a,b): sample b / Gamma(a,1). */
            double a=ts->a0+0.5*ts->n_eff;
            double resid=ts->q;
            for(int i=0;i<ts->d;i++) resid-=ts->f[i]*ts->what[i];
            if(resid<0.0) resid=0.0; /* rounding only; b0>0 floors b */
            double b=ts->b0+0.5*resid;
            double g=rl_rng_gamma(&ts->rng,a);
            if(!(g>0.0) || !isfinite(g)) return -1;
            s2=b/g;
        }
        /* w_tilde = w_hat + v*sqrt(s2) * L^{-T} z, z~N(0,I):
           Cov(L^{-T}z) = (L L')^{-1} = B^{-1}.  Solve L' u = z. */
        for(int i=0;i<ts->d;i++) ts->u[i]=rl_rng_normal(&ts->rng);
        for(int i=ts->d-1;i>=0;i--){
            double s=ts->u[i];
            for(int k=i+1;k<ts->d;k++) s-=ts->chol[k*ts->d+i]*ts->u[k];
            ts->u[i]=s/ts->chol[i*ts->d+i];
        }
        double pert=0.0;
        for(int i=0;i<ts->d;i++) pert+=x[i]*ts->u[i];
        score+=ts->v*sqrt(s2)*pert;
    }
    if(!isfinite(score)) return -1;
    if(score_out) *score_out=score;
    if(take_out) *take_out=(score>threshold)?1:0;
    return 0;
}

int rl_lints_update(RlLinTS *ts,const double *x,double reward){
    if(!ts || !x) return -1;
    if(!finite_bounded(x,ts->d)) return -1;
    if(!isfinite(reward) || fabs(reward)>1e100) return -1;
    int d=ts->d; double g=ts->gamma;
    for(int i=0;i<d;i++){
        for(int j=0;j<d;j++)
            ts->B[i*d+j]=g*ts->B[i*d+j]+x[i]*x[j];
        ts->f[i]=g*ts->f[i]+reward*x[i];
    }
    ts->q=g*ts->q+reward*reward;
    ts->n_eff=g*ts->n_eff+1.0;
    ts->n_updates++;
    return 0;
}

int rl_lints_reset(RlLinTS *ts){
    if(!ts) return -1;
    reset_state(ts);
    return 0;
}

int rl_lints_reseed(RlLinTS *ts,uint64_t seed){
    if(!ts) return -1;
    rl_rng_seed(&ts->rng,seed);
    return 0;
}

/* Const accessors solve on a scratch copy (d small; not hot). */
static int solve_mean_copy(const RlLinTS *ts,double *w_out){
    RlLinTS tmp=*ts; /* shares B/f; own chol/what scratch */
    tmp.chol=malloc((size_t)ts->d*ts->d*sizeof(double));
    tmp.what=malloc(ts->d*sizeof(double));
    if(!tmp.chol||!tmp.what){ free(tmp.chol); free(tmp.what); return -1; }
    int rc=chol_factor(&tmp);
    if(rc==0){ chol_solve_mean(&tmp); memcpy(w_out,tmp.what,ts->d*sizeof(double)); }
    free(tmp.chol); free(tmp.what);
    return rc;
}

int rl_lints_mean_score(const RlLinTS *ts,const double *x,double *out){
    if(!ts || !x || !out) return -1;
    if(!finite_bounded(x,ts->d)) return -1;
    double *w=malloc(ts->d*sizeof(double));
    if(!w) return -1;
    int rc=solve_mean_copy(ts,w);
    if(rc==0){
        double s=0.0;
        for(int i=0;i<ts->d;i++) s+=x[i]*w[i];
        if(isfinite(s)) *out=s; else rc=-1;
    }
    free(w);
    return rc;
}

int rl_lints_weights(const RlLinTS *ts,double *w_out){
    if(!ts || !w_out) return -1;
    return solve_mean_copy(ts,w_out);
}

int rl_lints_sigma2_mean(const RlLinTS *ts,double *out){
    if(!ts || !out) return -1;
    if(!ts->use_nig){ *out=ts->sigma2; return 0; }
    double *w=malloc(ts->d*sizeof(double));
    if(!w) return -1;
    int rc=solve_mean_copy(ts,w);
    if(rc==0){
        double a=ts->a0+0.5*ts->n_eff;
        double resid=ts->q;
        for(int i=0;i<ts->d;i++) resid-=ts->f[i]*w[i];
        if(resid<0.0) resid=0.0;
        double b=ts->b0+0.5*resid;
        *out=(a>1.0)? b/(a-1.0) : INFINITY;
    }
    free(w);
    return rc;
}

int rl_lints_dim(const RlLinTS *ts){ return ts?ts->d:-1; }
long rl_lints_n_updates(const RlLinTS *ts){ return ts?ts->n_updates:-1; }
double rl_lints_effective_n(const RlLinTS *ts){ return ts?ts->n_eff:-1.0; }
