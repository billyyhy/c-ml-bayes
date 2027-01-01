#include "bayes.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int failures = 0;
#define CHECK(name, cond) do{ printf("%-48s %s\n", name, (cond)?"PASS":"FAIL"); if(!(cond)) failures++; }while(0)

/* MVN analytic gradients vs finite differences */
static void test_mvn_grad(void){
    int n=4;
    double A[16]={2,.3,.1,0, .3,1.5,.2,.1, .1,.2,1,.4, 0,.1,.4,1.2};
    double L[16]; bayes_cholesky(A,n,L);
    double x[4]={0.5,-1,0.3,2}, mu[4]={0.1,0,-0.2,0.5};
    double gm[4], gL[16];
    bayes_mvn_logpdf(x,mu,L,n,gm,gL);
    double maxd=0;
    for(int j=0;j<n;j++){ double m2[4]; memcpy(m2,mu,sizeof mu);
        m2[j]+=1e-6; double fp=bayes_mvn_logpdf(x,m2,L,n,NULL,NULL);
        m2[j]-=2e-6; double fm=bayes_mvn_logpdf(x,m2,L,n,NULL,NULL);
        double d=fabs((fp-fm)/2e-6-gm[j]); if(d>maxd)maxd=d; }
    for(int i=0;i<n;i++) for(int j=0;j<=i;j++){ double L2[16]; memcpy(L2,L,sizeof L);
        L2[i*n+j]+=1e-6; double fp=bayes_mvn_logpdf(x,mu,L2,n,NULL,NULL);
        L2[i*n+j]-=2e-6; double fm=bayes_mvn_logpdf(x,mu,L2,n,NULL,NULL);
        double d=fabs((fp-fm)/2e-6-gL[i*n+j]); if(d>maxd)maxd=d; }
    printf("  MVN grad max diff vs FD: %.3e\n",maxd);
    CHECK("MVN analytic gradients", maxd<1e-6);
}

/* LKJ Jacobian: density of R under u ~ N(0,1) + log_jac must match
 * LKJ(eta=1) i.e. uniform over correlation matrices. Test via
 * sampling: E[R_ij]=0, E[R_ij^2]=1/(n+1) for LKJ(1)? For eta=1,
 * marginal of single correlation: p(r) prop (1-r^2)^{(n-2)/2},
 * Var = 1/(n+1)... check n=4: var=0.2. Sample u posterior with
 * target logp = log_jac + 0 (eta=1 prior) - 0.5*sum u^2? No:
 * to sample R ~ LKJ(1), target in u-space = log|J(u)| + const,
 * improper-looking but proper on R. Add weak N(0,10) on u for
 * sampler stability would bias; instead sample with target
 * log_jac only and bounded via tanh saturation - use rejection-free
 * check instead: numeric Jacobian determinant for n=3. */
static double lkj_R_of_u(const double *u,int n,double *R){
    BayesTape *t=bayes_tape_new(4096);
    int m=n*(n-1)/2; BayesVar *uv=malloc(m*sizeof(BayesVar));
    for(int i=0;i<m;i++) uv[i]=bayes_const(t,u[i]);
    BayesVar *Rv=malloc(n*n*sizeof(BayesVar)); BayesVar lj;
    bayes_lkj_corr_tape(t,uv,n,Rv,&lj);
    for(int i=0;i<n*n;i++) R[i]=bayes_value(t,Rv[i]);
    double v=bayes_value(t,lj);
    free(uv); free(Rv); bayes_tape_free(t); return v;
}
static void test_lkj_jac(void){
    /* n=3: u dim 3, R off-diagonals dim 3. Numeric det. */
    double u0[3]={0.3,-0.5,0.8}; int idx[3]={1,2,5}; /* R01,R02,R12 */
    double J[3][3];
    for(int j=0;j<3;j++) for(int s=-1;s<=1;s+=2){
        double u[3]={u0[0],u0[1],u0[2]}; u[j]+=s*1e-6; double R[9];
        lkj_R_of_u(u,3,R);
        for(int i=0;i<3;i++){
            if(s==-1) J[i][j]=-R[idx[i]];
            else J[i][j]=(J[i][j]+R[idx[i]])/2e-6;
        }
    }
    double det=J[0][0]*(J[1][1]*J[2][2]-J[1][2]*J[2][1])
              -J[0][1]*(J[1][0]*J[2][2]-J[1][2]*J[2][0])
              +J[0][2]*(J[1][0]*J[2][1]-J[1][1]*J[2][0]);
    double R[9]; double lj=lkj_R_of_u(u0,3,R);
    printf("  LKJ n=3 log|J| analytic=%.8f numeric=%.8f R01=%.3f R02=%.3f R12=%.3f\n",
           lj,log(fabs(det)),R[1],R[2],R[5]);
    CHECK("LKJ log|J| vs numeric det (n=3)", fabs(lj-log(fabs(det)))<1e-5);
    CHECK("LKJ R diag=1", fabs(R[0]-1)<1e-12 && fabs(R[4]-1)<1e-12 && fabs(R[8]-1)<1e-12);
}

/* Dense mass matrix on correlated Gaussian (same as Phase 2 test):
 * ESS should improve materially over diagonal (min ESS was 137). */
typedef struct { BayesTape *tape; } Ctx;
static double corr_logpost(const double *th, double *g, void *ctx){
    BayesTape *t=((Ctx*)ctx)->tape; bayes_tape_reset(t);
    BayesVar x[10]; for(int j=0;j<10;j++) x[j]=bayes_const(t,th[j]);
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
static void test_dense(void){
    Ctx c; c.tape=bayes_tape_new(4096);
    BayesNutsConfig cfg={10,4,1000,1000,10,0.8,2027,1};
    BayesNutsResult r; bayes_nuts_sample(corr_logpost,&c,&cfg,NULL,&r);
    double mean[10],sd[10],rhat[10],ess[10];
    bayes_posterior_mean_sd(r.draws,4,1000,10,mean,sd);
    bayes_rhat(r.draws,4,1000,10,rhat); bayes_ess(r.draws,4,1000,10,ess);
    double miness=1e300,maxrhat=0; int ok=1;
    for(int j=0;j<10;j++){
        double tsd=0.1*pow(1.6,j);
        if(fabs(sd[j]-tsd)>0.2*tsd) ok=0;
        if(ess[j]<miness)miness=ess[j];
        if(rhat[j]>maxrhat)maxrhat=rhat[j];
    }
    printf("  dense mass: minESS=%.0f (diagonal was 137) maxRhat=%.4f div=%d accept=%.3f\n",
           miness,maxrhat,
           r.divergences[0]+r.divergences[1]+r.divergences[2]+r.divergences[3],
           r.accept_rate[0]);
    CHECK("dense mass recovery", ok);
    CHECK("dense mass ESS improvement >3x", miness>3*137);
    bayes_nuts_result_free(&r); bayes_tape_free(c.tape);
}

/* MVN posterior sampling end-to-end: mu unknown, Sigma known corr */
typedef struct { double L[16]; double ybar[4]; int n; BayesTape *tape; } MvnCtx;
static double mvn_logpost(const double *th, double *g, void *ctx){
    MvnCtx *c=ctx;
    /* prior mu~N(0,10^2 I); likelihood via sufficient stat:
       -0.5 n (ybar-mu)' Sigma^-1 (ybar-mu) */
    double gm[4];
    double lp=bayes_mvn_logpdf(c->ybar,th,c->L,4,gm,NULL)*1.0;
    /* scale: mvn_logpdf gives -0.5 z'z - logdet; need -0.5 n z'z */
    double d[4],z[4]; for(int i=0;i<4;i++) d[i]=c->ybar[i]-th[i];
    bayes_solve_lower(c->L,4,d,z);
    double zz=0; for(int i=0;i<4;i++) zz+=z[i]*z[i];
    lp=-0.5*c->n*zz;
    for(int i=0;i<4;i++){ g[i]=c->n*gm[i]-th[i]/100.0; lp-=0.5*th[i]*th[i]/100.0; }
    return lp;
}
static void test_mvn_sample(void){
    MvnCtx c; c.n=100; c.tape=NULL;
    double A[16]={1,.8,.6,.4, .8,1,.7,.5, .6,.7,1,.6, .4,.5,.6,1};
    bayes_cholesky(A,4,c.L);
    double mu_true[4]={1,-0.5,0.3,0};
    BayesRng rng; bayes_rng_seed(&rng,11);
    double sum[4]={0,0,0,0};
    for(int i=0;i<c.n;i++){ double z[4];
        for(int j=0;j<4;j++) z[j]=bayes_rng_normal(&rng);
        for(int a=0;a<4;a++){ double s=mu_true[a];
            for(int k=0;k<=a;k++) s+=c.L[a*4+k]*z[k];
            sum[a]+=s; } }
    for(int a=0;a<4;a++) c.ybar[a]=sum[a]/c.n;
    BayesNutsConfig cfg={4,4,500,1000,10,0.8,42,1};
    BayesNutsResult r; bayes_nuts_sample(mvn_logpost,&c,&cfg,NULL,&r);
    double mean[4],sd[4]; bayes_posterior_mean_sd(r.draws,4,1000,4,mean,sd);
    int ok=1;
    for(int a=0;a<4;a++){
        printf("  mu[%d] true=%.2f ybar=%.3f post=%.3f sd=%.3f (theory ~0.1)\n",
               a,mu_true[a],c.ybar[a],mean[a],sd[a]);
        if(fabs(mean[a]-c.ybar[a])>0.05) ok=0;
        if(sd[a]<0.05||sd[a]>0.2) ok=0;
    }
    CHECK("MVN posterior sampling", ok);
    bayes_nuts_result_free(&r);
}

int main(void){
    test_mvn_grad(); test_lkj_jac(); test_dense(); test_mvn_sample();
    printf(failures?"\n%d FAILURES\n":"\nALL PHASE 4 TESTS PASS\n",failures);
    return failures?1:0;
}
