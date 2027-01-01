#include "bayes.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

void bayes_mcmc_result_free(BayesMcmcResult *r){
    if(!r) return; free(r->draws); r->draws=NULL;
}

int bayes_mh_sample(BayesLogPost lp, void *ctx, int dim, int warmup, int draws,
                    unsigned long long seed, BayesMcmcResult *out){
    BayesRng rng; bayes_rng_seed(&rng,seed);
    double *x=calloc(dim,sizeof(double)), *g=malloc(dim*sizeof(double));
    double *mean=calloc(dim,sizeof(double)), *cov=calloc((size_t)dim*dim,sizeof(double));
    double *L=calloc((size_t)dim*dim,sizeof(double));
    for(int i=0;i<dim;i++){ cov[i*dim+i]=0.1; }
    double fx=lp(x,g,ctx);
    out->draws=malloc((size_t)draws*dim*sizeof(double));
    out->n_draws=draws; out->dim=dim;
    double scale=2.38/sqrt(dim); long acc=0;
    int total=warmup+draws;
    for(int it=0;it<total;it++){
        if(it==warmup/2 || (it>100 && it%200==0 && it<warmup)){
            /* rebuild proposal Cholesky from adapted cov */
            double *A=malloc((size_t)dim*dim*sizeof(double));
            memcpy(A,cov,(size_t)dim*dim*sizeof(double));
            for(int i=0;i<dim;i++) A[i*dim+i]+=1e-6;
            if(bayes_cholesky(A,dim,L)!=0)
                for(int i=0;i<dim;i++) L[i*dim+i]=sqrt(fmax(cov[i*dim+i],1e-6));
            free(A);
        }
        double *z=malloc(dim*sizeof(double)), *xn=malloc(dim*sizeof(double));
        for(int i=0;i<dim;i++) z[i]=bayes_rng_normal(&rng);
        for(int i=0;i<dim;i++){ double v=x[i];
            if(it<100) v+=0.3*z[i];
            else for(int j=0;j<=i;j++) v+=scale*L[i*dim+j]*z[j];
            xn[i]=v; }
        double fn=lp(xn,g,ctx);
        if(isfinite(fn) && log(bayes_rng_uniform(&rng)) < fn-fx){
            memcpy(x,xn,dim*sizeof(double)); fx=fn; if(it>=warmup) acc++;
        }
        free(z); free(xn);
        if(it<warmup){ /* Haario recursive mean/cov */
            double w=1.0/(it+1);
            for(int i=0;i<dim;i++){ double d=x[i]-mean[i]; mean[i]+=w*d; }
            if(it>0) for(int i=0;i<dim;i++) for(int j=0;j<dim;j++)
                cov[i*dim+j]+= ( (x[i]-mean[i])*(x[j]-mean[j]) - cov[i*dim+j] )/(it+1);
        } else memcpy(out->draws+(size_t)(it-warmup)*dim,x,dim*sizeof(double));
    }
    out->accept_rate=(double)acc/draws;
    free(x);free(g);free(mean);free(cov);free(L);
    return 0;
}

int bayes_slice_sample(BayesLogPost lp, void *ctx, int dim, double width,
                       int warmup, int draws, unsigned long long seed,
                       BayesMcmcResult *out){
    BayesRng rng; bayes_rng_seed(&rng,seed);
    double *x=calloc(dim,sizeof(double)), *g=malloc(dim*sizeof(double));
    double fx=lp(x,g,ctx);
    out->draws=malloc((size_t)draws*dim*sizeof(double));
    out->n_draws=draws; out->dim=dim; out->accept_rate=1.0;
    for(int it=0;it<warmup+draws;it++){
        for(int j=0;j<dim;j++){
            double logy=fx+log(bayes_rng_uniform(&rng));
            double u=bayes_rng_uniform(&rng);
            double lo=x[j]-width*u, hi=lo+width, old=x[j];
            /* stepping out (max 50 expansions each side) */
            for(int e=0;e<50;e++){ x[j]=lo; if(lp(x,g,ctx)>logy) lo-=width; else break; }
            for(int e=0;e<50;e++){ x[j]=hi; if(lp(x,g,ctx)>logy) hi+=width; else break; }
            for(int e=0;e<1000;e++){
                double cand=lo+bayes_rng_uniform(&rng)*(hi-lo);
                x[j]=cand; double fc=lp(x,g,ctx);
                if(fc>logy){ fx=fc; break; }
                if(cand<old) lo=cand; else hi=cand;
                if(e==999){ x[j]=old; fx=lp(x,g,ctx); }
            }
        }
        if(it>=warmup) memcpy(out->draws+(size_t)(it-warmup)*dim,x,dim*sizeof(double));
    }
    free(x);free(g);
    return 0;
}

/* Gamma sampler (Marsaglia-Tsang) for InvGamma draws. */
static double rng_gamma(BayesRng*r,double shape){
    if(shape<1){ double u=bayes_rng_uniform(r);
        return rng_gamma(r,shape+1)*pow(u,1.0/shape); }
    double d=shape-1.0/3, c=1.0/sqrt(9*d);
    for(;;){ double x=bayes_rng_normal(r), v=1+c*x;
        if(v<=0) continue; v=v*v*v;
        double u=bayes_rng_uniform(r);
        if(log(u)<0.5*x*x+d*(1-v+log(v))) return d*v; }
}
int bayes_gibbs_normal(const double *y, int n, double mu0, double kappa0,
                       double a0, double b0, int warmup, int draws,
                       unsigned long long seed, BayesMcmcResult *out){
    BayesRng rng; bayes_rng_seed(&rng,seed);
    double ybar=0; for(int i=0;i<n;i++) ybar+=y[i]; ybar/=n;
    double mu=ybar, sig2=1.0;
    out->draws=malloc((size_t)draws*2*sizeof(double));
    out->n_draws=draws; out->dim=2; out->accept_rate=1.0;
    for(int it=0;it<warmup+draws;it++){
        double kn=kappa0+n, mun=(kappa0*mu0+n*ybar)/kn;
        mu=mun+sqrt(sig2/kn)*bayes_rng_normal(&rng);
        double ss=0; for(int i=0;i<n;i++) ss+=(y[i]-mu)*(y[i]-mu);
        double an=a0+n/2.0, bn=b0+0.5*ss+0.5*kappa0*(mu-mu0)*(mu-mu0);
        sig2=bn/rng_gamma(&rng,an);
        if(it>=warmup){ out->draws[(it-warmup)*2]=mu;
                        out->draws[(it-warmup)*2+1]=sqrt(sig2); }
    }
    return 0;
}
