#include "rl.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int fails=0;
#define CHECK(name,cond) do{ printf("%-52s %s\n",name,(cond)?"PASS":"FAIL"); if(!(cond))fails++; }while(0)

/* Synthetic contextual meta-labeler: x=[1,N(0,1)^3], true mean
   mu=x'w*, reward if taken r=mu+N(0,1) (R-multiple), skip pays 0
   and yields no observation (selective labels).  Expected regret
   per round vs the oracle (take iff mu>0): max(mu,0)-(take?mu:0).
   Context, reward noise and the random-policy coin are drawn every
   round regardless of the decision, so all policies see identical
   streams per seed (common random numbers). */
static const double WSTAR[4]={-0.2,0.8,-0.5,0.4};
enum { POL_TS, POL_GREEDY, POL_RANDOM };
static double run_meta(int pol,double gamma,double v,double lambda,
                       const double *w0,int T,int seed,
                       int shift_at,const double *wstar2,int win_start){
    RlLinTSConfig cfg=rl_lints_config_default(4);
    cfg.gamma=gamma; cfg.v=v; cfg.lambda=lambda; cfg.w0=w0;
    cfg.seed=7000+seed;
    RlLinTS *ts=rl_lints_create(&cfg);
    RlRng env; rl_rng_seed(&env,10000+seed);
    double regret=0.0;
    for(int t=0;t<T;t++){
        const double *w=(shift_at>=0 && t>=shift_at)?wstar2:WSTAR;
        double x[4]={1.0,rl_rng_normal(&env),rl_rng_normal(&env),
                     rl_rng_normal(&env)};
        double eps=rl_rng_normal(&env);
        double coin=rl_rng_uniform(&env);
        double mu=0.0; for(int i=0;i<4;i++) mu+=x[i]*w[i];
        int take;
        if(pol==POL_RANDOM) take=(coin<0.5);
        else{
            double score; take=0;
            rl_lints_decide(ts,x,0.0,&score,&take);
        }
        if(t>=win_start) regret+=fmax(mu,0.0)-(take?mu:0.0);
        if(take) rl_lints_update(ts,x,mu+eps); /* exit: realized R */
    }
    rl_lints_free(ts);
    return regret;
}
static double mean_regret(int pol,double gamma,double v,double lambda,
                          const double *w0,int T,int shift_at,
                          const double *wstar2,int win_start){
    double s=0.0; int seeds=40;
    for(int seed=0;seed<seeds;seed++)
        s+=run_meta(pol,gamma,v,lambda,w0,T,seed,shift_at,wstar2,win_start);
    return s/seeds;
}

int main(void){
    /* ---- exact posterior arithmetic (d=1) ---- */
    {
        RlLinTSConfig cfg=rl_lints_config_default(1);
        cfg.gamma=1.0; cfg.seed=1;
        RlLinTS *ts=rl_lints_create(&cfg);
        double x[1]={1.0},w[1];
        rl_lints_update(ts,x,2.0); rl_lints_update(ts,x,4.0);
        rl_lints_weights(ts,w); /* B=1+2=3, f=6 */
        CHECK("posterior mean exact (gamma=1)", fabs(w[0]-2.0)<1e-12);
        CHECK("n_updates / effective_n", rl_lints_n_updates(ts)==2 &&
              fabs(rl_lints_effective_n(ts)-2.0)<1e-12);
        rl_lints_free(ts);
        cfg.gamma=0.5; ts=rl_lints_create(&cfg);
        rl_lints_update(ts,x,2.0); /* B=1.5 f=2 */
        rl_lints_update(ts,x,4.0); /* B=1.75 f=5 */
        rl_lints_weights(ts,w);
        CHECK("discounted posterior exact (gamma=0.5)",
              fabs(w[0]-5.0/1.75)<1e-12 &&
              fabs(rl_lints_effective_n(ts)-1.5)<1e-12);
        rl_lints_free(ts);
    }
    /* ---- informative prior is the initial posterior ---- */
    {
        double w0[4]={0.3,-0.1,0.2,0.0},w[4],ms;
        RlLinTSConfig cfg=rl_lints_config_default(4);
        cfg.w0=w0; cfg.lambda=10.0; cfg.seed=2;
        RlLinTS *ts=rl_lints_create(&cfg);
        rl_lints_weights(ts,w);
        double x[4]={1.0,1.0,0.0,-1.0};
        rl_lints_mean_score(ts,x,&ms);
        double md=0; for(int i=0;i<4;i++) md=fmax(md,fabs(w[i]-w0[i]));
        CHECK("prior mean = initial w_hat / mean score",
              md<1e-12 && fabs(ms-0.2)<1e-12);
        rl_lints_free(ts);
    }
    /* ---- threshold semantics + sampled exploration ---- */
    {
        RlLinTSConfig cfg=rl_lints_config_default(1);
        cfg.v=0.0; cfg.seed=3; /* pure greedy: score = mean = 0 */
        RlLinTS *ts=rl_lints_create(&cfg);
        double x[1]={1.0},score; int take=-1;
        rl_lints_decide(ts,x,0.0,&score,&take);
        CHECK("v=0 score=mean, equality skips", score==0.0 && take==0);
        rl_lints_decide(ts,x,-0.1,&score,&take);
        CHECK("score above threshold takes", take==1);
        rl_lints_decide(ts,x,0.1,&score,&take);
        CHECK("score below threshold skips", take==0);
        rl_lints_free(ts);
        /* Uncertain posterior N(0,1) at x=1: take ~half the time,
           score variance ~ v^2 sigma2 / lambda = 1. */
        cfg.v=1.0; ts=rl_lints_create(&cfg);
        int takes=0,N=4000; double s1=0,s2=0;
        for(int i=0;i<N;i++){
            rl_lints_decide(ts,x,0.0,&score,&take);
            takes+=take; s1+=score; s2+=score*score;
        }
        double frac=(double)takes/N, var=s2/N-(s1/N)*(s1/N);
        printf("prior decide take-frac=%.3f score-var=%.3f\n",frac,var);
        CHECK("TS explores: take frac ~0.5 at prior",
              frac>0.44 && frac<0.56);
        CHECK("sampled score variance ~1", var>0.85 && var<1.18);
        CHECK("decide does not update", rl_lints_n_updates(ts)==0);
        rl_lints_free(ts);
    }
    /* ---- seed reproducibility / reset ---- */
    {
        double seq[3][20];
        for(int rep=0;rep<3;rep++){
            RlLinTSConfig cfg=rl_lints_config_default(4);
            cfg.seed=(rep==2)?999:42;
            RlLinTS *ts=rl_lints_create(&cfg);
            if(rep==1){ /* disturb, then reset must replay rep 0 */
                double x[4]={1,0.5,-0.5,0.25};
                rl_lints_update(ts,x,1.5); rl_lints_reset(ts);
            }
            for(int t=0;t<20;t++){
                double x[4]={1.0,0.1*t-1.0,0.5,-0.3};
                int take;
                rl_lints_decide(ts,x,0.0,&seq[rep][t],&take);
                if(take) rl_lints_update(ts,x,0.7);
            }
            rl_lints_free(ts);
        }
        CHECK("same seed => identical scores",
              memcmp(seq[0],seq[1],sizeof seq[0])==0);
        CHECK("different seed => different scores",
              memcmp(seq[0],seq[2],sizeof seq[0])!=0);
    }
    /* ---- invalid input: rejected, no state change ---- */
    {
        RlLinTSConfig cfg=rl_lints_config_default(4);
        cfg.gamma=1.5; CHECK("gamma>1 rejected", rl_lints_create(&cfg)==NULL);
        cfg=rl_lints_config_default(0);
        CHECK("d=0 rejected", rl_lints_create(&cfg)==NULL);
        memset(&cfg,0,sizeof cfg); cfg.d=4;
        CHECK("zero config rejected (use default helper)",
              rl_lints_create(&cfg)==NULL);
        cfg=rl_lints_config_default(4); cfg.seed=5;
        RlLinTS *ts=rl_lints_create(&cfg);
        double bad[4]={1.0,NAN,0.0,0.0},x[4]={1.0,0.0,0.0,0.0};
        double score; int take;
        CHECK("NaN context decide/update rejected",
              rl_lints_decide(ts,bad,0.0,&score,&take)==-1 &&
              rl_lints_update(ts,bad,1.0)==-1 &&
              rl_lints_update(ts,x,NAN)==-1 &&
              rl_lints_n_updates(ts)==0);
        rl_lints_free(ts); rl_lints_free(NULL);
        CHECK("NULL dim = -1", rl_lints_dim(NULL)==-1);
    }
    /* ---- NIG: sigma2 posterior recovers true noise variance ---- */
    {
        RlLinTSConfig cfg=rl_lints_config_default(1);
        cfg.gamma=1.0; cfg.use_nig=1; cfg.seed=6;
        RlLinTS *ts=rl_lints_create(&cfg);
        RlRng rng; rl_rng_seed(&rng,123);
        double x[1]={1.0};
        for(int t=0;t<2000;t++)
            rl_lints_update(ts,x,0.5+2.0*rl_rng_normal(&rng));
        double s2,w[1],score; int take;
        rl_lints_sigma2_mean(ts,&s2); rl_lints_weights(ts,w);
        int rc=rl_lints_decide(ts,x,0.0,&score,&take);
        printf("NIG sigma2_mean=%.3f (true 4) w=%.3f (true 0.5)\n",s2,w[0]);
        CHECK("NIG sigma2 mean ~4", s2>3.4 && s2<4.7);
        CHECK("NIG weights ~0.5, decide ok",
              w[0]>0.35 && w[0]<0.65 && rc==0 && isfinite(score));
        rl_lints_free(ts);
    }
    /* ---- regret: LinTS vs greedy vs random (stationary) ---- */
    {
        double w0[4]={0.1,0,0,0}; /* shared cold-start prior */
        double r_ts=mean_regret(POL_TS,1.0,1.0,1.0,w0,2000,-1,NULL,0);
        double r_gr=mean_regret(POL_GREEDY,1.0,0.0,1.0,w0,2000,-1,NULL,0);
        double r_ra=mean_regret(POL_RANDOM,1.0,1.0,1.0,w0,2000,-1,NULL,0);
        /* Cost of discounting when nothing shifts: gamma=0.98 never
           concentrates, so it keeps paying exploration regret. */
        double r_98=mean_regret(POL_TS,0.98,1.0,1.0,w0,2000,-1,NULL,0);
        printf("cum regret 2000 rounds (40 seeds): LinTS=%.1f "
               "LinTS(gamma=0.98)=%.1f greedy=%.1f random=%.1f\n",
               r_ts,r_98,r_gr,r_ra);
        CHECK("LinTS regret << random", r_ts<0.25*r_ra);
        CHECK("LinTS regret < greedy", r_ts<r_gr);
        CHECK("greedy regret < random", r_gr<r_ra);
        CHECK("discounting costs regret when stationary",
              r_98>r_ts && r_98<0.25*r_ra);
    }
    /* ---- regime shift: discounting adapts, gamma=1 lags ---- */
    {
        double w2[4]={0.2,-0.8,0.5,-0.4}; /* w* flips sign */
        double post1=mean_regret(POL_TS,1.0,1.0,1.0,NULL,2000,1000,w2,1000);
        double post98=mean_regret(POL_TS,0.98,1.0,1.0,NULL,2000,1000,w2,1000);
        printf("post-shift regret rounds 1000-2000: gamma=1 %.1f "
               "gamma=0.98 %.1f\n",post1,post98);
        CHECK("gamma=0.98 adapts faster after shift", post98<0.7*post1);
    }
    /* ---- informative prior accelerates (and a wrong one hurts) ---- */
    {
        double wneg[4]={0.2,-0.8,0.5,-0.4};
        double flat=mean_regret(POL_TS,0.98,1.0,1.0,NULL,200,-1,NULL,0);
        double info=mean_regret(POL_TS,0.98,1.0,10.0,WSTAR,200,-1,NULL,0);
        double wrong=mean_regret(POL_TS,0.98,1.0,10.0,wneg,200,-1,NULL,0);
        printf("cum regret first 200 rounds: flat=%.2f informative=%.2f "
               "wrong-prior=%.2f\n",flat,info,wrong);
        CHECK("informative prior cuts early regret", info<0.6*flat);
        CHECK("wrong strong prior hurts (honest caveat)", wrong>flat);
    }
    printf("\n%s\n",fails?"FAILURES":"ALL PASS");
    if(fails) printf("%d FAILURES\n",fails);
    return fails?1:0;
}
