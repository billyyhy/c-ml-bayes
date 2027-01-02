#include "rl.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

void rl_rng_seed(RlRng *r, uint64_t seed){ r->s = seed ? seed : 88172645463325252ULL; }
static uint64_t next64(RlRng *r){ uint64_t x=r->s; x^=x>>12; x^=x<<25; x^=x>>27; r->s=x; return x*2685821657736338717ULL; }
double rl_rng_uniform(RlRng *r){ return (next64(r)>>11) * (1.0/9007199254740992.0); }
int rl_rng_int(RlRng *r, int n){ return (int)(rl_rng_uniform(r)*n); }
double rl_rng_normal(RlRng *r){
    double u1=1.0-rl_rng_uniform(r), u2=rl_rng_uniform(r);
    return sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2);
}
static double rng_gamma(RlRng *r, double shape){ /* Marsaglia-Tsang */
    if(shape<1.0){ double u=rl_rng_uniform(r); return rng_gamma(r,shape+1.0)*pow(u,1.0/shape); }
    double d=shape-1.0/3.0, c=1.0/sqrt(9.0*d);
    for(;;){ double x=rl_rng_normal(r), v=1.0+c*x;
        if(v<=0) continue;
        v=v*v*v; double u=rl_rng_uniform(r);
        if(u<1.0-0.0331*x*x*x*x) return d*v;
        if(log(u)<0.5*x*x+d*(1.0-v+log(v))) return d*v; }
}
double rl_rng_gamma(RlRng *r, double shape){ return rng_gamma(r,shape); }
double rl_rng_beta(RlRng *r, double a, double b){
    double x=rng_gamma(r,a), y=rng_gamma(r,b); return x/(x+y);
}

int rl_bandit_init(RlBandit *b, RlBanditKind kind, int k, double param){
    memset(b,0,sizeof *b); b->kind=kind; b->k=k; b->param=param;
    b->counts=calloc(k,sizeof(long)); b->means=calloc(k,sizeof(double));
    b->alpha=malloc(k*sizeof(double)); b->beta=malloc(k*sizeof(double));
    if(!b->counts||!b->means||!b->alpha||!b->beta){ rl_bandit_free(b); return -1; }
    for(int i=0;i<k;i++){ b->alpha[i]=1.0; b->beta[i]=1.0; }
    return 0;
}
void rl_bandit_free(RlBandit *b){ free(b->counts); free(b->means); free(b->alpha); free(b->beta); }
static int argmax(const double *v,int k){ int bi=0; for(int i=1;i<k;i++) if(v[i]>v[bi]) bi=i; return bi; }
int rl_bandit_select(RlBandit *b, RlRng *rng){
    switch(b->kind){
    case RL_BANDIT_EPS_GREEDY:
        if(rl_rng_uniform(rng)<b->param) return rl_rng_int(rng,b->k);
        return argmax(b->means,b->k);
    case RL_BANDIT_UCB1: {
        for(int i=0;i<b->k;i++) if(b->counts[i]==0) return i;
        int bi=0; double bv=-1e100;
        for(int i=0;i<b->k;i++){ double c=b->param>0?b->param:sqrt(2.0);
            double v=b->means[i]+c*sqrt(log((double)b->t)/b->counts[i]);
            if(v>bv){bv=v;bi=i;} }
        return bi; }
    case RL_BANDIT_THOMPSON: {
        int bi=0; double bv=-1;
        for(int i=0;i<b->k;i++){ double v=rl_rng_beta(rng,b->alpha[i],b->beta[i]);
            if(v>bv){bv=v;bi=i;} }
        return bi; }
    case RL_BANDIT_SOFTMAX: {
        double tau=b->param>0?b->param:0.1, mx=b->means[argmax(b->means,b->k)], sum=0;
        for(int i=0;i<b->k;i++) sum+=exp((b->means[i]-mx)/tau);
        double u=rl_rng_uniform(rng)*sum;
        for(int i=0;i<b->k;i++){ u-=exp((b->means[i]-mx)/tau); if(u<=0) return i; }
        return b->k-1; }
    }
    return 0;
}
void rl_bandit_update(RlBandit *b, int arm, double reward){
    b->t++; b->counts[arm]++;
    b->means[arm]+=(reward-b->means[arm])/b->counts[arm];
    if(reward>0.5) b->alpha[arm]+=1.0; else b->beta[arm]+=1.0; /* Bernoulli posterior */
    b->cum_reward+=reward;
}
double rl_bandit_run_bernoulli(RlBandit *b, const double *p, int n, RlRng *rng){
    double best=p[argmax(p,b->k)];
    for(int i=0;i<n;i++){ int a=rl_bandit_select(b,rng);
        double r=rl_rng_uniform(rng)<p[a]?1.0:0.0;
        b->cum_regret+=best-p[a]; rl_bandit_update(b,a,r); }
    return b->cum_regret;
}
