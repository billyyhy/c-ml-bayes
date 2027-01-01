#include "bayes.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int failures = 0;
#define CHECK(name, cond) do{ printf("%-46s %s\n", name, (cond)?"PASS":"FAIL"); if(!(cond)) failures++; }while(0)

/* Correlated Gaussian dim=10, sd_j = 0.1 * 1.6^j (scale ratio ~28x),
 * correlation 0.8 via common factor. Exact mean 0, var known.
 * Fixed-step HMC struggles; NUTS + diagonal mass matrix should not. */
typedef struct { BayesTape *tape; } Ctx;
static double corr_logpost(const double *th, double *g, void *ctx){
    BayesTape *t = ((Ctx*)ctx)->tape; bayes_tape_reset(t);
    BayesVar x[10]; for(int j=0;j<10;j++) x[j]=bayes_const(t,th[j]);
    /* z_j = x_j/sd_j; density of z: N(0, (1-r)I + r 11') via factor form:
       logpdf = sum log N(z_j; sqrt(r)*f, 1-r) integrated over f~N(0,1)
       closed form: -0.5/(1-r) * [sum z^2 - r/(1-r+10r) (sum z)^2] */
    double r=0.8; BayesVar sz=bayes_const(t,0.0), szz=bayes_const(t,0.0);
    for(int j=0;j<10;j++){
        double sd=0.1*pow(1.6,j);
        BayesVar z=bayes_scale(t,x[j],1.0/sd);
        sz=bayes_add(t,sz,z); szz=bayes_add(t,szz,bayes_mul(t,z,z));
    }
    BayesVar q=bayes_sub(t,szz,bayes_scale(t,bayes_mul(t,sz,sz),r/(1-r+10*r)));
    BayesVar lp=bayes_scale(t,q,-0.5/(1-r));
    bayes_backward(t,lp);
    for(int j=0;j<10;j++) g[j]=bayes_grad(t,x[j]);
    return bayes_value(t,lp);
}
static void test_corr(void){
    Ctx c; c.tape=bayes_tape_new(4096);
    BayesNutsConfig cfg={10,4,1000,1000,10,0.8,2027};
    BayesNutsResult r; bayes_nuts_sample(corr_logpost,&c,&cfg,NULL,&r);
    double mean[10],sd[10],rhat[10],ess[10];
    bayes_posterior_mean_sd(r.draws,4,1000,10,mean,sd);
    bayes_rhat(r.draws,4,1000,10,rhat); bayes_ess(r.draws,4,1000,10,ess);
    int ok=1; double miness=1e300,maxrhat=0;
    for(int j=0;j<10;j++){
        double tsd=0.1*pow(1.6,j);
        if(fabs(mean[j])>4*tsd/sqrt(ess[j])) ok=0;
        if(fabs(sd[j]-tsd)>0.2*tsd) ok=0;
        if(ess[j]<miness)miness=ess[j];
        if(rhat[j]>maxrhat)maxrhat=rhat[j];
    }
    printf("  step=%.4f accept=%.3f div=%d depth_hits=%d minESS=%.0f maxRhat=%.4f\n",
           r.step_size[0],r.accept_rate[0],
           r.divergences[0]+r.divergences[1]+r.divergences[2]+r.divergences[3],
           r.treedepth_hits[0]+r.treedepth_hits[1]+r.treedepth_hits[2]+r.treedepth_hits[3],
           miness,maxrhat);
    CHECK("NUTS correlated Gaussian recovery", ok);
    CHECK("NUTS no divergences", r.divergences[0]+r.divergences[1]+r.divergences[2]+r.divergences[3]==0);
    bayes_nuts_result_free(&r); bayes_tape_free(c.tape);
}

/* SBC: mu~N(0,1), y_i~N(mu,1) n=10. Rank of true mu among posterior
 * draws must be uniform if sampler is correct. 200 replications,
 * chi-square on 10 bins (df=9, 99% crit 21.67). */
typedef struct { double y[10]; BayesTape *tape; } SbcCtx;
static double sbc_logpost(const double *th, double *g, void *ctx){
    SbcCtx *c=ctx; BayesTape *t=c->tape; bayes_tape_reset(t);
    BayesVar mu=bayes_const(t,th[0]);
    BayesVar lp=bayes_logpdf_normal(t,mu,bayes_const(t,0.0),bayes_const(t,1.0));
    for(int i=0;i<10;i++)
        lp=bayes_add(t,lp,bayes_logpdf_normal(t,bayes_const(t,c->y[i]),mu,bayes_const(t,1.0)));
    bayes_backward(t,lp); g[0]=bayes_grad(t,mu);
    return bayes_value(t,lp);
}
static void test_sbc(void){
    int bins[10]={0}; int reps=200, draws=199;
    BayesRng rng; bayes_rng_seed(&rng,31415);
    for(int rep=0;rep<reps;rep++){
        double mu_true=bayes_rng_normal(&rng);
        SbcCtx c; c.tape=bayes_tape_new(1024);
        for(int i=0;i<10;i++) c.y[i]=mu_true+bayes_rng_normal(&rng);
        BayesNutsConfig cfg={1,1,300,draws,10,0.8,(unsigned long long)(1000+rep)};
        BayesNutsResult r; bayes_nuts_sample(sbc_logpost,&c,&cfg,NULL,&r);
        int rank=0; for(int i=0;i<draws;i++) if(r.draws[i]<mu_true) rank++;
        bins[rank*10/(draws+1)]++;
        bayes_nuts_result_free(&r); bayes_tape_free(c.tape);
    }
    double chi2=0; for(int b=0;b<10;b++){ double d=bins[b]-reps/10.0; chi2+=d*d/(reps/10.0); }
    printf("  SBC rank bins:"); for(int b=0;b<10;b++) printf(" %d",bins[b]);
    printf("  chi2=%.2f (df=9)\n",chi2);
    CHECK("SBC rank uniformity (chi2<21.67)", chi2<21.67);
}

int main(void){
    test_corr(); test_sbc();
    printf(failures?"\n%d FAILURES\n":"\nALL NUTS TESTS PASS\n",failures);
    return failures?1:0;
}
