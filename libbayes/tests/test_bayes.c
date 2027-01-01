#include "bayes.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int failures = 0;
#define CHECK(name, cond) do{ printf("%-44s %s\n", name, (cond)?"PASS":"FAIL"); if(!(cond)) failures++; }while(0)

/* f(a,b) = log(a^2 + exp(b)) + tanh(a*b) - sqrt(b^2+1) */
static double composite(const double *x, double *g){
    BayesTape *t = bayes_tape_new(256);
    BayesVar a = bayes_const(t, x[0]), b = bayes_const(t, x[1]);
    BayesVar f = bayes_add(t,
        bayes_log(t, bayes_add(t, bayes_mul(t,a,a), bayes_exp(t,b))),
        bayes_sub(t, bayes_tanh(t, bayes_mul(t,a,b)),
                     bayes_sqrt(t, bayes_add(t, bayes_mul(t,b,b), bayes_const(t,1.0)))));
    bayes_backward(t, f);
    g[0] = bayes_grad(t,a); g[1] = bayes_grad(t,b);
    double v = bayes_value(t,f); bayes_tape_free(t); return v;
}
static void test_grad(void){
    double x[2] = {0.7,-1.3}, g[2]; composite(x,g);
    double maxd = 0;
    for(int j=0;j<2;j++){ double x2[2]={x[0],x[1]},g2[2];
        x2[j]+=1e-6; double fp=composite(x2,g2); x2[j]-=2e-6; double fm=composite(x2,g2);
        double d=fabs((fp-fm)/2e-6-g[j]); if(d>maxd)maxd=d; }
    printf("  grad max diff vs finite diff: %.3e\n", maxd);
    CHECK("autodiff gradient (composite)", maxd < 1e-7);
}

/* Normal-normal conjugate: prior mu~N(0,10^2), data y_i~N(mu,1), n=50.
 * Exact posterior known; HMC must recover it. */
typedef struct { double y[50]; BayesTape *tape; } ConjCtx;
static double conj_logpost(const double *th, double *g, void *ctx){
    ConjCtx *c = ctx; BayesTape *t = c->tape; bayes_tape_reset(t);
    BayesVar mu = bayes_const(t, th[0]);
    BayesVar lp = bayes_logpdf_normal(t, mu, bayes_const(t,0.0), bayes_const(t,10.0));
    for(int i=0;i<50;i++)
        lp = bayes_add(t, lp, bayes_logpdf_normal(t, bayes_const(t,c->y[i]), mu, bayes_const(t,1.0)));
    bayes_backward(t, lp); g[0] = bayes_grad(t,mu);
    return bayes_value(t,lp);
}
static void test_conjugate(void){
    ConjCtx c; c.tape = bayes_tape_new(4096);
    BayesRng rng; bayes_rng_seed(&rng, 42);
    double sum=0; for(int i=0;i<50;i++){ c.y[i]=2.0+bayes_rng_normal(&rng); sum+=c.y[i]; }
    double post_var = 1.0/(50.0+0.01), post_mean = post_var*sum;
    BayesHmcConfig cfg = {1,4,500,2000,20,0.15,123};
    BayesHmcResult r; bayes_hmc_sample(conj_logpost,&c,&cfg,NULL,&r);
    double mean,sd,rhat,ess;
    bayes_posterior_mean_sd(r.draws,4,2000,1,&mean,&sd);
    bayes_rhat(r.draws,4,2000,1,&rhat); bayes_ess(r.draws,4,2000,1,&ess);
    printf("  exact mean=%.4f sd=%.4f | HMC mean=%.4f sd=%.4f R-hat=%.4f ESS=%.0f div=%d\n",
           post_mean,sqrt(post_var),mean,sd,rhat,ess,
           r.divergences[0]+r.divergences[1]+r.divergences[2]+r.divergences[3]);
    CHECK("conjugate posterior mean", fabs(mean-post_mean) < 4*sqrt(post_var/ess));
    CHECK("conjugate posterior sd", fabs(sd-sqrt(post_var)) < 0.15*sqrt(post_var));
    CHECK("R-hat < 1.01", rhat < 1.01);
    CHECK("ESS > 1000", ess > 1000);
    bayes_hmc_result_free(&r); bayes_tape_free(c.tape);
}

/* Logistic regression recovery, n=300, beta=(1,-0.7,0.4) */
typedef struct { double X[300][3]; int y[300]; BayesTape *tape; } LogCtx;
static double log_logpost(const double *th, double *g, void *ctx){
    LogCtx *c = ctx; BayesTape *t = c->tape; bayes_tape_reset(t);
    BayesVar b[3]; for(int j=0;j<3;j++) b[j]=bayes_const(t,th[j]);
    BayesVar lp = bayes_const(t,0.0);
    for(int j=0;j<3;j++)
        lp = bayes_add(t,lp,bayes_logpdf_normal(t,b[j],bayes_const(t,0.0),bayes_const(t,2.0)));
    for(int i=0;i<300;i++){
        BayesVar eta = bayes_const(t,0.0);
        for(int j=0;j<3;j++) eta = bayes_add(t,eta,bayes_scale(t,b[j],c->X[i][j]));
        lp = bayes_add(t,lp,bayes_logpmf_bernoulli_logit(t,c->y[i],eta));
    }
    bayes_backward(t,lp);
    for(int j=0;j<3;j++) g[j]=bayes_grad(t,b[j]);
    return bayes_value(t,lp);
}
static void test_logistic(void){
    LogCtx c; c.tape = bayes_tape_new(65536);
    BayesRng rng; bayes_rng_seed(&rng, 7);
    double bt[3]={1.0,-0.7,0.4};
    for(int i=0;i<300;i++){ double eta=0;
        for(int j=0;j<3;j++){ c.X[i][j]=bayes_rng_normal(&rng); eta+=c.X[i][j]*bt[j]; }
        c.y[i] = bayes_rng_uniform(&rng) < 1.0/(1.0+exp(-eta));
    }
    BayesHmcConfig cfg = {3,4,500,1000,16,0.12,99};
    BayesHmcResult r; bayes_hmc_sample(log_logpost,&c,&cfg,NULL,&r);
    double mean[3],sd[3],rhat[3],ess[3];
    bayes_posterior_mean_sd(r.draws,4,1000,3,mean,sd);
    bayes_rhat(r.draws,4,1000,3,rhat); bayes_ess(r.draws,4,1000,3,ess);
    int ok=1;
    for(int j=0;j<3;j++){
        printf("  beta[%d] true=%.2f mean=%.3f sd=%.3f R-hat=%.4f ESS=%.0f\n",
               j,bt[j],mean[j],sd[j],rhat[j],ess[j]);
        if(fabs(mean[j]-bt[j]) > 3*sd[j]) ok=0;
        if(rhat[j] > 1.01) ok=0;
    }
    CHECK("logistic recovery within 3 sd, R-hat ok", ok);
    bayes_hmc_result_free(&r); bayes_tape_free(c.tape);
}

static void test_ess(void){
    int n=2000; double *d = malloc(4*n*sizeof(double));
    BayesRng rng; bayes_rng_seed(&rng, 5);
    for(int i=0;i<4*n;i++) d[i]=bayes_rng_normal(&rng);
    double ess; bayes_ess(d,4,n,1,&ess);
    printf("  iid ESS=%.0f of %d\n", ess, 4*n);
    CHECK("ESS iid near total", ess > 0.7*4*n);
    /* AR(1) rho=0.9: true ESS ~ n*(1-rho)/(1+rho) ~ 5% of total */
    for(int c=0;c<4;c++){ double x=0;
        for(int i=0;i<n;i++){ x=0.9*x+sqrt(1-0.81)*bayes_rng_normal(&rng); d[c*n+i]=x; } }
    bayes_ess(d,4,n,1,&ess);
    printf("  AR(1) rho=0.9 ESS=%.0f of %d (theory ~%.0f)\n", ess, 4*n, 4*n*0.1/1.9);
    CHECK("ESS AR(1) near theory", ess > 0.5*4*n*0.1/1.9 && ess < 2.0*4*n*0.1/1.9);
    free(d);
}

int main(void){
    test_grad(); test_conjugate(); test_logistic(); test_ess();
    printf(failures ? "\n%d FAILURES\n" : "\nALL TESTS PASS\n", failures);
    return failures ? 1 : 0;
}
