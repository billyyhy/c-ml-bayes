#include "rl.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
int rl_eps_greedy(const double*Q,int s,int nA,double eps,RlRng*rng){
    if(rl_rng_uniform(rng)<eps) return rl_rng_int(rng,nA);
    int ba=0; for(int a=1;a<nA;a++) if(Q[s*nA+a]>Q[s*nA+ba]) ba=a;
    return ba;
}
static double eps_at(const RlTdConfig*c,int ep){
    if(c->episodes<=1) return c->eps1;
    return c->eps0+(c->eps1-c->eps0)*ep/(c->episodes-1);
}
enum { ALG_Q, ALG_SARSA, ALG_EXPECTED, ALG_SARSA_LAMBDA };
static double control(RlTabEnv*env,double*Q,const RlTdConfig*cfg,double lambda,int alg,RlRng*rng){
    int nS=env->nS,nA=env->nA, tail=cfg->episodes/10; if(tail<1)tail=1;
    double *E=calloc((size_t)nS*nA,sizeof(double)); if(!E) return -1e100;
    double tail_sum=0;
    for(int ep=0;ep<cfg->episodes;ep++){
        double eps=eps_at(cfg,ep), ret=0, disc=1;
        memset(E,0,(size_t)nS*nA*sizeof(double));
        int s=env->reset(env,rng), a=rl_eps_greedy(Q,s,nA,eps,rng);
        for(int t=0;t<cfg->max_steps;t++){
            int sp,done; double r=env->step(env,s,a,rng,&sp,&done);
            ret+=disc*r; disc*=cfg->gamma;
            int ap=done?0:rl_eps_greedy(Q,sp,nA,eps,rng);
            double target;
            if(done) target=r;
            else if(alg==ALG_Q){ double mx=Q[sp*nA];
                for(int i=1;i<nA;i++) mx=fmax(mx,Q[sp*nA+i]);
                target=r+cfg->gamma*mx; }
            else if(alg==ALG_EXPECTED){ double mx=Q[sp*nA]; int ba=0;
                for(int i=1;i<nA;i++) if(Q[sp*nA+i]>mx){mx=Q[sp*nA+i];ba=i;}
                double ev=0; for(int i=0;i<nA;i++)
                    ev+=(eps/nA+(i==ba?1.0-eps:0.0))*Q[sp*nA+i];
                target=r+cfg->gamma*ev; }
            else target=r+cfg->gamma*Q[sp*nA+ap];
            double delta=target-Q[s*nA+a];
            if(alg==ALG_SARSA_LAMBDA){
                E[s*nA+a]+=1.0; /* accumulating traces */
                for(int i=0;i<nS*nA;i++) if(E[i]){ Q[i]+=cfg->alpha*delta*E[i];
                    E[i]*= done?0.0:cfg->gamma*lambda; }
            } else Q[s*nA+a]+=cfg->alpha*delta;
            s=sp; a=ap; if(done) break;
        }
        if(ep>=cfg->episodes-tail) tail_sum+=ret;
    }
    free(E); return tail_sum/tail;
}
double rl_q_learning(RlTabEnv*e,double*Q,const RlTdConfig*c,RlRng*r){ return control(e,Q,c,0,ALG_Q,r); }
double rl_sarsa(RlTabEnv*e,double*Q,const RlTdConfig*c,RlRng*r){ return control(e,Q,c,0,ALG_SARSA,r); }
double rl_expected_sarsa(RlTabEnv*e,double*Q,const RlTdConfig*c,RlRng*r){ return control(e,Q,c,0,ALG_EXPECTED,r); }
double rl_sarsa_lambda(RlTabEnv*e,double*Q,const RlTdConfig*c,double l,RlRng*r){ return control(e,Q,c,l,ALG_SARSA_LAMBDA,r); }

double rl_td0_eval(RlTabEnv*env,const int*policy,double*V,const RlTdConfig*cfg,RlRng*rng){
    int tail=cfg->episodes/10; if(tail<1)tail=1; double tail_sum=0;
    for(int ep=0;ep<cfg->episodes;ep++){ double ret=0,disc=1;
        int s=env->reset(env,rng);
        for(int t=0;t<cfg->max_steps;t++){ int sp,done;
            double r=env->step(env,s,policy[s],rng,&sp,&done);
            ret+=disc*r; disc*=cfg->gamma;
            double target=r+(done?0:cfg->gamma*V[sp]);
            V[s]+=cfg->alpha*(target-V[s]); s=sp; if(done)break; }
        if(ep>=cfg->episodes-tail) tail_sum+=ret; }
    return tail_sum/tail;
}
double rl_td_lambda_eval(RlTabEnv*env,const int*policy,double*V,const RlTdConfig*cfg,double lambda,RlRng*rng){
    double *E=calloc(env->nS,sizeof(double)); if(!E) return -1e100;
    int tail=cfg->episodes/10; if(tail<1)tail=1; double tail_sum=0;
    for(int ep=0;ep<cfg->episodes;ep++){ double ret=0,disc=1;
        memset(E,0,env->nS*sizeof(double));
        int s=env->reset(env,rng);
        for(int t=0;t<cfg->max_steps;t++){ int sp,done;
            double r=env->step(env,s,policy[s],rng,&sp,&done);
            ret+=disc*r; disc*=cfg->gamma;
            double delta=r+(done?0:cfg->gamma*V[sp])-V[s];
            E[s]+=1.0;
            for(int i=0;i<env->nS;i++) if(E[i]){ V[i]+=cfg->alpha*delta*E[i];
                E[i]*= done?0.0:cfg->gamma*lambda; }
            s=sp; if(done)break; }
        if(ep>=cfg->episodes-tail) tail_sum+=ret; }
    free(E); return tail_sum/tail;
}
double rl_nstep_td_eval(RlTabEnv*env,const int*policy,double*V,const RlTdConfig*cfg,int n,RlRng*rng){
    int T=cfg->max_steps;
    int *states=malloc((T+1)*sizeof(int)); double *rews=malloc(T*sizeof(double));
    if(!states||!rews){ free(states); free(rews); return -1e100; }
    int tail=cfg->episodes/10; if(tail<1)tail=1; double tail_sum=0;
    for(int ep=0;ep<cfg->episodes;ep++){ double ret=0,disc=1; int len=0, done=0;
        states[0]=env->reset(env,rng);
        for(int t=0;t<T && !done;t++){ int sp;
            rews[t]=env->step(env,states[t],policy[states[t]],rng,&sp,&done);
            states[t+1]=sp; len=t+1; ret+=disc*rews[t]; disc*=cfg->gamma; }
        for(int t=0;t<len;t++){ double G=0,d=1; int end=t+n<len?t+n:len;
            for(int i=t;i<end;i++){ G+=d*rews[i]; d*=cfg->gamma; }
            if(t+n<len) G+=d*V[states[t+n]];
            else if(!done) G+=d*V[states[len]]; /* truncated: bootstrap */
            /* if episode ended within n steps, G is the true return */
            V[states[t]]+=cfg->alpha*(G-V[states[t]]); }
        if(ep>=cfg->episodes-tail) tail_sum+=ret; }
    free(states); free(rews); return tail_sum/tail;
}
