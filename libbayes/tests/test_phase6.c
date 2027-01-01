#include "bayes.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int fails=0;
#define CHECK(name,cond) do{ printf("%-52s %s\n",name,(cond)?"PASS":"FAIL"); if(!(cond))fails++; }while(0)

/* Correlated Gaussian target: mean (1,-1), cov [[1,0.8],[0.8,1]] */
static double gauss2(const double*th,double*g,void*ctx){(void)ctx;
    double d0=th[0]-1,d1=th[1]+1, det=1-0.64;
    double q=(d0*d0-1.6*d0*d1+d1*d1)/det;
    g[0]=-(d0-0.8*d1)/det; g[1]=-(d1-0.8*d0)/det;
    return -0.5*q-0.5*log(det)-log(2*M_PI);
}
static void mean_sd(const double*d,int n,int dim,int j,double*m,double*s){
    double a=0; for(int i=0;i<n;i++)a+=d[i*dim+j]; a/=n;
    double v=0; for(int i=0;i<n;i++)v+=(d[i*dim+j]-a)*(d[i*dim+j]-a);
    *m=a; *s=sqrt(v/(n-1));
}

/* SBC: theta~N(0,1), y|theta ~ N(theta,1) single obs.
 * Exact posterior N(y/2, 1/2). Wrong fit shifts mean by +0.8. */
static int sbc_wrong=0;
static void sbc_prior(double*th,int dim,BayesRng*r,void*ctx){(void)dim;(void)ctx; th[0]=bayes_rng_normal(r);}
static void* sbc_sim(const double*th,int dim,BayesRng*r,void*ctx){(void)dim;(void)ctx;
    double*y=malloc(sizeof(double)); *y=th[0]+bayes_rng_normal(r); return y;}
static int sbc_fit(void*data,int dim,int S,BayesRng*r,double*out,void*ctx){(void)dim;(void)ctx;
    double y=*(double*)data;
    for(int i=0;i<S;i++) out[i]=y/2+(sbc_wrong?0.8:0)+bayes_rng_normal(r)/sqrt(2);
    return 0;}

int main(void){
    BayesGaussApprox ap;
    /* Laplace exact on Gaussian */
    bayes_laplace(gauss2,NULL,2,NULL,&ap);
    printf("laplace mean=(%.3f,%.3f) sd=(%.3f,%.3f) cov01=%.3f\n",
           ap.mean[0],ap.mean[1],ap.sd[0],ap.sd[1],ap.cov[1]);
    CHECK("laplace mean exact",fabs(ap.mean[0]-1)<0.01&&fabs(ap.mean[1]+1)<0.01);
    CHECK("laplace sd exact",fabs(ap.sd[0]-1)<0.02&&fabs(ap.sd[1]-1)<0.02);
    CHECK("laplace cov exact",fabs(ap.cov[1]-0.8)<0.03);
    bayes_gauss_approx_free(&ap);
    /* Pathfinder simplified */
    bayes_pathfinder(gauss2,NULL,2,NULL,&ap);
    printf("pathfinder mean=(%.3f,%.3f) sd=(%.3f,%.3f)\n",ap.mean[0],ap.mean[1],ap.sd[0],ap.sd[1]);
    CHECK("pathfinder mean",fabs(ap.mean[0]-1)<0.05&&fabs(ap.mean[1]+1)<0.05);
    CHECK("pathfinder sd",fabs(ap.sd[0]-1)<0.1);
    bayes_gauss_approx_free(&ap);
    /* ADVI mean-field: sd should UNDERESTIMATE (sqrt(1-rho^2)=0.6) */
    bayes_advi(gauss2,NULL,2,0,3000,8,0.05,42,&ap);
    printf("advi-mf mean=(%.3f,%.3f) sd=(%.3f,%.3f) elbo=%.3f\n",
           ap.mean[0],ap.mean[1],ap.sd[0],ap.sd[1],ap.elbo);
    CHECK("advi-mf mean",fabs(ap.mean[0]-1)<0.1&&fabs(ap.mean[1]+1)<0.1);
    CHECK("advi-mf sd underestimates (~0.6)",ap.sd[0]>0.45&&ap.sd[0]<0.8);
    bayes_gauss_approx_free(&ap);
    /* ADVI full-rank: recovers correlation */
    bayes_advi(gauss2,NULL,2,1,8000,16,0.03,43,&ap);
    printf("advi-fr mean=(%.3f,%.3f) sd=(%.3f,%.3f) cov01=%.3f\n",
           ap.mean[0],ap.mean[1],ap.sd[0],ap.sd[1],ap.cov[1]);
    CHECK("advi-fr mean",fabs(ap.mean[0]-1)<0.1&&fabs(ap.mean[1]+1)<0.1);
    CHECK("advi-fr sd ~1",ap.sd[0]>0.85&&ap.sd[0]<1.15);
    CHECK("advi-fr cov ~0.8",ap.cov[1]>0.55&&ap.cov[1]<1.0);
    bayes_gauss_approx_free(&ap);

    /* MH / slice on gauss2 */
    BayesMcmcResult mr; double m,s;
    bayes_mh_sample(gauss2,NULL,2,2000,20000,7,&mr);
    mean_sd(mr.draws,mr.n_draws,2,0,&m,&s);
    printf("mh mean0=%.3f sd0=%.3f accept=%.3f\n",m,s,mr.accept_rate);
    CHECK("mh mean/sd",fabs(m-1)<0.06&&fabs(s-1)<0.08);
    bayes_mcmc_result_free(&mr);
    bayes_slice_sample(gauss2,NULL,2,1.0,500,20000,8,&mr);
    mean_sd(mr.draws,mr.n_draws,2,1,&m,&s);
    printf("slice mean1=%.3f sd1=%.3f\n",m,s);
    CHECK("slice mean/sd",fabs(m+1)<0.06&&fabs(s-1)<0.08);
    bayes_mcmc_result_free(&mr);

    /* Gibbs conjugate: y~N(3,2^2), weak prior */
    BayesRng rng; bayes_rng_seed(&rng,99);
    int n=200; double *y=malloc(n*sizeof(double));
    for(int i=0;i<n;i++) y[i]=3+2*bayes_rng_normal(&rng);
    bayes_gibbs_normal(y,n,0,0.01,0.01,0.01,500,10000,5,&mr);
    mean_sd(mr.draws,mr.n_draws,2,0,&m,&s);
    double m2,s2; mean_sd(mr.draws,mr.n_draws,2,1,&m2,&s2);
    printf("gibbs mu=%.3f (sd %.3f) sigma=%.3f\n",m,s,m2);
    CHECK("gibbs mu recovery",fabs(m-3)<0.25);
    CHECK("gibbs sigma recovery",fabs(m2-2)<0.2);
    bayes_mcmc_result_free(&mr);

    /* GLM logistic recovery via NUTS */
    int N=400,P=2; double *X=malloc(N*P*sizeof(double)), *yy=malloc(N*sizeof(double));
    bayes_rng_seed(&rng,123);
    for(int i=0;i<N;i++){ X[i*P]=1; X[i*P+1]=bayes_rng_normal(&rng);
        double eta=-0.5+1.5*X[i*P+1];
        yy[i]=bayes_rng_uniform(&rng)<1/(1+exp(-eta))?1:0; }
    BayesGlm glm={yy,X,N,P};
    BayesNutsConfig cfg={2,4,500,1000,10,0.9,2027,0};
    BayesNutsResult nr;
    bayes_nuts_sample(bayes_glm_logistic_logpost,&glm,&cfg,NULL,&nr);
    double pm[2],ps[2]; bayes_posterior_mean_sd(nr.draws,4,1000,2,pm,ps);
    printf("logistic beta=(%.3f,%.3f) true (-0.5,1.5)\n",pm[0],pm[1]);
    CHECK("glm logistic recovery",fabs(pm[0]+0.5)<0.35&&fabs(pm[1]-1.5)<0.35);
    BayesDivReport dr; bayes_divergence_report(&nr,&dr);
    printf("divergences=%d treedepth=%d min_accept=%.3f\n",
           dr.total_divergences,dr.total_treedepth_hits,dr.min_accept);
    CHECK("divergence report sane",dr.total_divergences>=0&&dr.min_accept>0.5);
    bayes_nuts_result_free(&nr);

    /* Poisson + NegBin + robust-t via Laplace */
    bayes_rng_seed(&rng,321);
    for(int i=0;i<N;i++){ X[i*P]=1; X[i*P+1]=bayes_rng_normal(&rng);
        double mu=exp(0.8+0.6*X[i*P+1]);
        /* Knuth poisson (mu small) */
        double L=exp(-mu),p=1; int k=0;
        do{k++;p*=bayes_rng_uniform(&rng);}while(p>L);
        yy[i]=k-1; }
    bayes_laplace(bayes_glm_poisson_logpost,&glm,2,NULL,&ap);
    printf("poisson beta=(%.3f,%.3f) true (0.8,0.6)\n",ap.mean[0],ap.mean[1]);
    CHECK("glm poisson recovery",fabs(ap.mean[0]-0.8)<0.2&&fabs(ap.mean[1]-0.6)<0.2);
    bayes_gauss_approx_free(&ap);
    /* overdispersed counts for negbin: gamma-poisson phi=2 */
    bayes_rng_seed(&rng,654);
    for(int i=0;i<N;i++){ double mu=exp(0.8+0.6*X[i*P+1]);
        /* gamma via sum of exponentials approx shape=2 */
        double lam=mu/2*(-log(bayes_rng_uniform(&rng))-log(bayes_rng_uniform(&rng)));
        double L=exp(-lam),p=1; int k=0;
        do{k++;p*=bayes_rng_uniform(&rng);}while(p>L);
        yy[i]=k-1; }
    double init3[3]={0,0,0};
    bayes_laplace(bayes_glm_negbin_logpost,&glm,3,init3,&ap);
    printf("negbin beta=(%.3f,%.3f) phi=%.3f true phi=2\n",ap.mean[0],ap.mean[1],exp(ap.mean[2]));
    CHECK("glm negbin recovery",fabs(ap.mean[0]-0.8)<0.25&&exp(ap.mean[2])>0.8&&exp(ap.mean[2])<5);
    bayes_gauss_approx_free(&ap);
    /* robust t with outliers */
    bayes_rng_seed(&rng,777);
    for(int i=0;i<N;i++){ yy[i]=1+2*X[i*P+1]+0.5*bayes_rng_normal(&rng);
        if(i%20==0) yy[i]+=15; }
    bayes_laplace(bayes_robust_t_logpost,&glm,3,init3,&ap);
    printf("robust-t beta=(%.3f,%.3f) true (1,2) with 5%% outliers\n",ap.mean[0],ap.mean[1]);
    CHECK("robust-t recovery despite outliers",fabs(ap.mean[1]-2)<0.25);
    bayes_gauss_approx_free(&ap);

    /* Local level: sigma_obs=1, sigma_state=0.3 */
    int T=300; double *yt=malloc(T*sizeof(double)); double level=0;
    bayes_rng_seed(&rng,888);
    for(int t=0;t<T;t++){ level+=0.3*bayes_rng_normal(&rng);
        yt[t]=level+bayes_rng_normal(&rng); }
    BayesLocalLevel ll={yt,T}; double init2[2]={0,-1};
    bayes_laplace(bayes_local_level_logpost,&ll,2,init2,&ap);
    printf("local-level sigma_obs=%.3f sigma_state=%.3f true (1,0.3)\n",
           exp(ap.mean[0]),exp(ap.mean[1]));
    CHECK("local-level recovery",exp(ap.mean[0])>0.7&&exp(ap.mean[0])<1.4
          &&exp(ap.mean[1])>0.12&&exp(ap.mean[1])<0.6);
    bayes_gauss_approx_free(&ap);

    /* GP hyperparameter recovery */
    int GN=60; double *gx=malloc(GN*sizeof(double)), *gy=malloc(GN*sizeof(double));
    bayes_rng_seed(&rng,999);
    for(int i=0;i<GN;i++){ gx[i]=i*0.15;
        gy[i]=sin(gx[i])+0.1*bayes_rng_normal(&rng); }
    BayesGp gp={gx,gy,GN}; double init4[4]={0,0,-2,0};
    bayes_laplace(bayes_gp_logpost,&gp,4,init4,&ap);
    printf("gp ell=%.3f sigma_f=%.3f sigma_n=%.3f\n",
           exp(ap.mean[0]),exp(ap.mean[1]),exp(ap.mean[2]));
    CHECK("gp hyper recovery",exp(ap.mean[2])>0.03&&exp(ap.mean[2])<0.35
          &&exp(ap.mean[0])>0.4&&exp(ap.mean[0])<5);
    bayes_gauss_approx_free(&ap);

    /* Mixture 2 comp: 0.3 N(-2,0.5) + 0.7 N(2,1) */
    bayes_rng_seed(&rng,111);
    for(int i=0;i<N;i++) yy[i]= bayes_rng_uniform(&rng)<0.3
        ? -2+0.5*bayes_rng_normal(&rng) : 2+bayes_rng_normal(&rng);
    BayesMixture2 mix={yy,N}; double init5[5]={0,-1,0,1,0};
    bayes_laplace(bayes_mixture2_logpost,&mix,5,init5,&ap);
    double lo=fmin(ap.mean[1],ap.mean[3]), hi=fmax(ap.mean[1],ap.mean[3]);
    printf("mixture mus=(%.3f,%.3f) true (-2,2)\n",lo,hi);
    CHECK("mixture recovery (ordered)",fabs(lo+2)<0.4&&fabs(hi-2)<0.4);
    bayes_gauss_approx_free(&ap);

    /* PPC: well-specified vs misspecified */
    int S=2000,nn=100; double *yobs=malloc(nn*sizeof(double));
    double *yrep=malloc((size_t)S*nn*sizeof(double));
    bayes_rng_seed(&rng,222);
    for(int i=0;i<nn;i++) yobs[i]=bayes_rng_normal(&rng);
    for(int s=0;s<S;s++) for(int i=0;i<nn;i++) yrep[s*nn+i]=bayes_rng_normal(&rng);
    double p=bayes_predictive_pvalue(yobs,yrep,S,nn,bayes_stat_sd,NULL,NULL,NULL);
    printf("ppc sd p=%.3f (well-specified)\n",p);
    CHECK("ppc well-specified not extreme",p>0.01&&p<0.99);
    for(int i=0;i<nn;i++) yobs[i]*=3; /* obs sd 3x rep */
    p=bayes_predictive_pvalue(yobs,yrep,S,nn,bayes_stat_sd,NULL,NULL,NULL);
    printf("ppc sd p=%.3f (misspecified)\n",p);
    CHECK("ppc detects misspecification",p<0.01);

    /* LOO-PSIS vs exact LOO: normal mean, known sigma=1, flat-ish prior
     * Posterior draws mu ~ N(ybar, 1/n). Exact LOO analytic. */
    int LN=30; double *ly=malloc(LN*sizeof(double)); double ybar=0;
    bayes_rng_seed(&rng,333);
    for(int i=0;i<LN;i++){ ly[i]=0.5+bayes_rng_normal(&rng); ybar+=ly[i]; } ybar/=LN;
    int LS=4000; double *loglik=malloc((size_t)LS*LN*sizeof(double));
    for(int s=0;s<LS;s++){ double mu=ybar+bayes_rng_normal(&rng)/sqrt(LN);
        for(int i=0;i<LN;i++){ double d=ly[i]-mu;
            loglik[s*LN+i]=-0.5*log(2*M_PI)-0.5*d*d; } }
    BayesLoo loo; double *k=malloc(LN*sizeof(double));
    bayes_loo_psis(loglik,LS,LN,&loo,k);
    double exact=0;
    for(int i=0;i<LN;i++){ double ybar_loo=(LN*ybar-ly[i])/(LN-1);
        double var=1+1.0/(LN-1);
        exact+=-0.5*log(2*M_PI*var)-0.5*(ly[i]-ybar_loo)*(ly[i]-ybar_loo)/var; }
    BayesWaic waic; bayes_waic(loglik,LS,LN,&waic);
    printf("loo psis=%.3f exact=%.3f p_loo=%.3f max_k=%.3f waic=%.3f p_waic=%.3f\n",
           loo.elpd_loo,exact,loo.p_loo,loo.max_k,waic.elpd_waic,waic.p_waic);
    CHECK("psis-loo vs exact",fabs(loo.elpd_loo-exact)<0.5);
    CHECK("p_loo ~1",loo.p_loo>0.5&&loo.p_loo<1.6);
    CHECK("pareto k small",loo.max_k<0.7);
    CHECK("waic close to loo",fabs(waic.elpd_waic-loo.elpd_loo)<1.0);

    /* E-BFMI: iid energy high, random-walk energy low */
    double *energy=malloc(2*1000*sizeof(double));
    bayes_rng_seed(&rng,444);
    for(int i=0;i<1000;i++) energy[i]=fabs(bayes_rng_normal(&rng));
    double e=0; for(int i=0;i<1000;i++){ e+=0.01*bayes_rng_normal(&rng);
        energy[1000+i]=e; }
    double ebfmi[2]; bayes_ebfmi(energy,2,1000,ebfmi);
    printf("ebfmi iid=%.3f rw=%.4f\n",ebfmi[0],ebfmi[1]);
    CHECK("ebfmi discriminates",ebfmi[0]>0.5&&ebfmi[1]<0.1);

    BayesSbcResult sbc;
    sbc_wrong=0;
    bayes_sbc_run(1,400,99,10,555,sbc_prior,sbc_sim,sbc_fit,NULL,&sbc);
    printf("sbc correct chi2=%.2f df=%d\n",sbc.chi2,sbc.df);
    CHECK("sbc correct sampler uniform",sbc.chi2<25);
    bayes_sbc_result_free(&sbc);
    sbc_wrong=1;
    bayes_sbc_run(1,400,99,10,556,sbc_prior,sbc_sim,sbc_fit,NULL,&sbc);
    printf("sbc wrong chi2=%.2f df=%d\n",sbc.chi2,sbc.df);
    CHECK("sbc detects wrong sampler",sbc.chi2>50);
    bayes_sbc_result_free(&sbc);

    printf(fails? "\n%d FAILURES\n":"\nALL PASS\n",fails);
    return fails?1:0;
}

