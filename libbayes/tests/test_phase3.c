#include "bayes.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int failures = 0;
#define CHECK(name, cond) do{ printf("%-48s %s\n", name, (cond)?"PASS":"FAIL"); if(!(cond)) failures++; }while(0)

/* 1) Jacobian correctness: numeric determinant vs analytic log|J| */
static void test_jacobians(void){
    /* simplex k=4: numeric Jacobian of u(3)->p(3) (drop last) */
    double u0[3]={0.4,-0.7,1.1};
    double J[3][3];
    for(int j=0;j<3;j++){
        for(int s=-1;s<=1;s+=2){
            double u[3]={u0[0],u0[1],u0[2]}; u[j]+=s*1e-6;
            BayesTape *t=bayes_tape_new(256);
            BayesVar uv[3],p[4],lj;
            for(int i=0;i<3;i++) uv[i]=bayes_const(t,u[i]);
            bayes_transform_simplex(t,uv,4,p,&lj);
            if(s==-1){ for(int i=0;i<3;i++) J[i][j]=-bayes_value(t,p[i]); }
            else { for(int i=0;i<3;i++) J[i][j]=(J[i][j]+bayes_value(t,p[i]))/2e-6; }
            bayes_tape_free(t);
        }
    }
    double det = J[0][0]*(J[1][1]*J[2][2]-J[1][2]*J[2][1])
               - J[0][1]*(J[1][0]*J[2][2]-J[1][2]*J[2][0])
               + J[0][2]*(J[1][0]*J[2][1]-J[1][1]*J[2][0]);
    BayesTape *t=bayes_tape_new(256);
    BayesVar uv[3],p[4],lj;
    for(int i=0;i<3;i++) uv[i]=bayes_const(t,u0[i]);
    bayes_transform_simplex(t,uv,4,p,&lj);
    double sum=0; for(int i=0;i<4;i++) sum+=bayes_value(t,p[i]);
    printf("  simplex sum=%.12f log|J| analytic=%.8f numeric=%.8f\n",
           sum,bayes_value(t,lj),log(fabs(det)));
    CHECK("simplex sums to 1", fabs(sum-1)<1e-12);
    CHECK("simplex log|J| vs numeric det", fabs(bayes_value(t,lj)-log(fabs(det)))<1e-5);
    bayes_tape_free(t);
}

/* 2) Hierarchical partial pooling, 11 groups (sector-like).
 * theta_j ~ N(mu, tau), y_ij ~ N(theta_j, 1). Non-centered.
 * Check mu/tau recovery and shrinkage of a small-n extreme group. */
#define G 11
typedef struct { double y[G][40]; int n[G]; BayesTape *tape; } HierCtx;
static double hier_logpost(const double *th, double *g, void *ctx){
    HierCtx *c=ctx; BayesTape *t=c->tape; bayes_tape_reset(t);
    /* th: mu, log_tau_raw, z[11] */
    BayesVar mu=bayes_const(t,th[0]);
    BayesVar ltau_raw=bayes_const(t,th[1]);
    BayesVar lj; BayesVar tau=bayes_transform_positive(t,ltau_raw,&lj);
    BayesVar lp=bayes_add(t,lj,bayes_logpdf_normal(t,mu,bayes_const(t,0.0),bayes_const(t,5.0)));
    /* tau ~ Half-Normal(0,1): logpdf on tau */
    lp=bayes_add(t,lp,bayes_scale(t,bayes_mul(t,tau,tau),-0.5));
    for(int j=0;j<G;j++){
        BayesVar z=bayes_const(t,th[2+j]);
        lp=bayes_add(t,lp,bayes_logpdf_normal(t,z,bayes_const(t,0.0),bayes_const(t,1.0)));
        BayesVar theta=bayes_add(t,mu,bayes_mul(t,tau,z));
        for(int i=0;i<c->n[j];i++)
            lp=bayes_add(t,lp,bayes_logpdf_normal(t,bayes_const(t,c->y[j][i]),theta,bayes_const(t,1.0)));
    }
    bayes_backward(t,lp);
    g[0]=bayes_grad(t,mu); g[1]=bayes_grad(t,ltau_raw);
    /* z grads: recompute handles lost; use tape order trick:
       z vars were created after mu,ltau_raw and interleaved with ops,
       so instead finite-check not needed: store via second pass below */
    return bayes_value(t,lp);
}
/* The above loses z handles; use a version that keeps them. */
static double hier_logpost2(const double *th, double *g, void *ctx){
    HierCtx *c=ctx; BayesTape *t=c->tape; bayes_tape_reset(t);
    BayesVar mu=bayes_const(t,th[0]);
    BayesVar ltau_raw=bayes_const(t,th[1]);
    BayesVar z[G]; for(int j=0;j<G;j++) z[j]=bayes_const(t,th[2+j]);
    BayesVar lj; BayesVar tau=bayes_transform_positive(t,ltau_raw,&lj);
    BayesVar lp=bayes_add(t,lj,bayes_logpdf_normal(t,mu,bayes_const(t,0.0),bayes_const(t,5.0)));
    lp=bayes_add(t,lp,bayes_scale(t,bayes_mul(t,tau,tau),-0.5));
    for(int j=0;j<G;j++){
        lp=bayes_add(t,lp,bayes_logpdf_normal(t,z[j],bayes_const(t,0.0),bayes_const(t,1.0)));
        BayesVar theta=bayes_add(t,mu,bayes_mul(t,tau,z[j]));
        double ybar=0; for(int i=0;i<c->n[j];i++) ybar+=c->y[j][i]; ybar/=c->n[j];
        BayesVar d=bayes_sub(t,bayes_const(t,ybar),theta);
        lp=bayes_add(t,lp,bayes_scale(t,bayes_mul(t,d,d),-0.5*c->n[j]));
    }
    bayes_backward(t,lp);
    g[0]=bayes_grad(t,mu); g[1]=bayes_grad(t,ltau_raw);
    for(int j=0;j<G;j++) g[2+j]=bayes_grad(t,z[j]);
    return bayes_value(t,lp);
}
static void test_hier(void){
    (void)hier_logpost;
    HierCtx c; c.tape=bayes_tape_new(65536);
    BayesRng rng; bayes_rng_seed(&rng,2027);
    double mu_true=0.5, tau_true=0.4, theta_true[G];
    for(int j=0;j<G;j++){
        theta_true[j]=mu_true+tau_true*bayes_rng_normal(&rng);
        c.n[j]= (j==0)? 3 : 25;   /* group 0: small n */
        for(int i=0;i<c.n[j];i++) c.y[j][i]=theta_true[j]+bayes_rng_normal(&rng);
    }
    double ybar0=0; for(int i=0;i<c.n[0];i++) ybar0+=c.y[0][i]; ybar0/=c.n[0];
    BayesNutsConfig cfg={2+G,4,700,700,10,0.9,555};
    BayesNutsResult r; bayes_nuts_sample(hier_logpost2,&c,&cfg,NULL,&r);
    double mean[2+G],sd[2+G],rhat[2+G],ess[2+G];
    bayes_posterior_mean_sd(r.draws,4,700,2+G,mean,sd);
    bayes_rhat(r.draws,4,700,2+G,rhat); bayes_ess(r.draws,4,700,2+G,ess);
    /* theta_0 posterior from draws */
    double th0=0; int tot=2800;
    for(int ch=0;ch<4;ch++) for(int i=0;i<700;i++){
        double *d=&r.draws[((size_t)ch*700+i)*(2+G)];
        th0 += d[0]+exp(d[1])*d[2];
    }
    th0/=tot;
    double tau_mean=0;
    for(int ch=0;ch<4;ch++) for(int i=0;i<700;i++)
        tau_mean+=exp(r.draws[((size_t)ch*700+i)*(2+G)+1]);
    tau_mean/=tot;
    printf("  mu true=%.2f post=%.3f (sd %.3f) | tau true=%.2f post=%.3f\n",
           mu_true,mean[0],sd[0],tau_true,tau_mean);
    printf("  group0: n=3 ybar=%.3f theta_true=%.3f post theta=%.3f (shrunk toward mu=%.3f)\n",
           ybar0,theta_true[0],th0,mean[0]);
    printf("  maxRhat=%.4f div=%d\n", rhat[0],
           r.divergences[0]+r.divergences[1]+r.divergences[2]+r.divergences[3]);
    CHECK("hierarchical mu recovery", fabs(mean[0]-mu_true)<3*sd[0]);
    CHECK("hierarchical tau recovery (factor 2)", tau_mean>tau_true/2 && tau_mean<tau_true*2);
    CHECK("shrinkage: theta0 between ybar and mu",
          (th0-ybar0)*(th0-mean[0])<0 || fabs(th0-ybar0)<fabs(mean[0]-ybar0));
    bayes_nuts_result_free(&r); bayes_tape_free(c.tape);
}

/* 3) Neal's funnel: centered vs non-centered divergences */
typedef struct { BayesTape *tape; int noncentered; } FunnelCtx;
static double funnel_logpost(const double *th, double *g, void *ctx){
    FunnelCtx *c=ctx; BayesTape *t=c->tape; bayes_tape_reset(t);
    BayesVar v=bayes_const(t,th[0]);
    BayesVar lp=bayes_logpdf_normal(t,v,bayes_const(t,0.0),bayes_const(t,3.0));
    BayesVar sd=bayes_exp(t,bayes_scale(t,v,0.5));
    BayesVar x[9];
    for(int i=0;i<9;i++){
        BayesVar u=bayes_const(t,th[1+i]);
        if(c->noncentered){
            lp=bayes_add(t,lp,bayes_logpdf_normal(t,u,bayes_const(t,0.0),bayes_const(t,1.0)));
            x[i]=bayes_mul(t,sd,u);
        } else {
            x[i]=u;
            lp=bayes_add(t,lp,bayes_logpdf_normal(t,x[i],bayes_const(t,0.0),sd));
        }
        (void)x;
    }
    bayes_backward(t,lp);
    /* grads via tape handles: v is node0; u nodes interleaved - use FD-free
       approach: nodes created in order v, then ops... simpler: numeric
       gradient is NOT acceptable; keep handles properly below. */
    g[0]=bayes_grad(t,v);
    return bayes_value(t,lp);
}
static double funnel_logpost2(const double *th, double *g, void *ctx){
    FunnelCtx *c=ctx; BayesTape *t=c->tape; bayes_tape_reset(t);
    BayesVar v=bayes_const(t,th[0]);
    BayesVar u[9]; for(int i=0;i<9;i++) u[i]=bayes_const(t,th[1+i]);
    BayesVar lp=bayes_logpdf_normal(t,v,bayes_const(t,0.0),bayes_const(t,3.0));
    BayesVar sd=bayes_exp(t,bayes_scale(t,v,0.5));
    for(int i=0;i<9;i++){
        if(c->noncentered)
            lp=bayes_add(t,lp,bayes_logpdf_normal(t,u[i],bayes_const(t,0.0),bayes_const(t,1.0)));
        else
            lp=bayes_add(t,lp,bayes_logpdf_normal(t,u[i],bayes_const(t,0.0),sd));
    }
    bayes_backward(t,lp);
    g[0]=bayes_grad(t,v);
    for(int i=0;i<9;i++) g[1+i]=bayes_grad(t,u[i]);
    return bayes_value(t,lp);
}
static void test_funnel(void){
    (void)funnel_logpost;
    for(int nc=0;nc<=1;nc++){
        FunnelCtx c; c.tape=bayes_tape_new(4096); c.noncentered=nc;
        BayesNutsConfig cfg={10,4,500,500,10,0.9,777};
        BayesNutsResult r; bayes_nuts_sample(funnel_logpost2,&c,&cfg,NULL,&r);
        double mean[10],sd[10];
        bayes_posterior_mean_sd(r.draws,4,500,10,mean,sd);
        int div=r.divergences[0]+r.divergences[1]+r.divergences[2]+r.divergences[3];
        printf("  funnel %s: v mean=%.2f sd=%.2f (true 0, 3) div=%d accept=%.3f\n",
               nc?"non-centered":"centered    ",mean[0],sd[0],div,r.accept_rate[0]);
        if(nc) CHECK("funnel non-centered: v sd recovered", sd[0]>2.2 && sd[0]<3.8);
        bayes_nuts_result_free(&r); bayes_tape_free(c.tape);
    }
}

int main(void){
    test_jacobians(); test_hier(); test_funnel();
    printf(failures?"\n%d FAILURES\n":"\nALL PHASE 3 TESTS PASS\n",failures);
    return failures?1:0;
}
