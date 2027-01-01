#include "bayes.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

static double log1pexp(double x){ return x>0? x+log1p(exp(-x)) : log1p(exp(x)); }
static void numeric_grad(double (*f)(const double*,void*),const double*th,
                         int dim,void*ctx,double*g){
    double *xp=malloc(dim*sizeof(double));
    for(int j=0;j<dim;j++){ double h=1e-6*(1+fabs(th[j]));
        memcpy(xp,th,dim*sizeof(double)); xp[j]+=h; double fp=f(xp,ctx);
        memcpy(xp,th,dim*sizeof(double)); xp[j]-=h; double fm=f(xp,ctx);
        g[j]=(fp-fm)/(2*h); }
    free(xp);
}

double bayes_glm_logistic_logpost(const double *th, double *g, void *ctx){
    BayesGlm *m=ctx; double lp=0; memset(g,0,m->P*sizeof(double));
    for(int j=0;j<m->P;j++){ lp-=0.5*th[j]*th[j]/6.25; g[j]-=th[j]/6.25; }
    for(int i=0;i<m->n;i++){ double eta=0;
        for(int j=0;j<m->P;j++) eta+=m->X[i*m->P+j]*th[j];
        lp += m->y[i]*eta - log1pexp(eta);
        double p=1/(1+exp(-eta));
        for(int j=0;j<m->P;j++) g[j]+=(m->y[i]-p)*m->X[i*m->P+j]; }
    return lp;
}
double bayes_glm_poisson_logpost(const double *th, double *g, void *ctx){
    BayesGlm *m=ctx; double lp=0; memset(g,0,m->P*sizeof(double));
    for(int j=0;j<m->P;j++){ lp-=0.5*th[j]*th[j]/6.25; g[j]-=th[j]/6.25; }
    for(int i=0;i<m->n;i++){ double eta=0;
        for(int j=0;j<m->P;j++) eta+=m->X[i*m->P+j]*th[j];
        if(eta>50) eta=50;
        lp += m->y[i]*eta - exp(eta) - lgamma(m->y[i]+1);
        for(int j=0;j<m->P;j++) g[j]+=(m->y[i]-exp(eta))*m->X[i*m->P+j]; }
    return lp;
}
static double negbin_val(const double*th,void*ctx){
    BayesGlm *m=ctx; double phi=exp(th[m->P]); double lp=0;
    for(int j=0;j<m->P;j++) lp-=0.5*th[j]*th[j]/6.25;
    lp-=0.5*th[m->P]*th[m->P]/4.0;
    for(int i=0;i<m->n;i++){ double eta=0;
        for(int j=0;j<m->P;j++) eta+=m->X[i*m->P+j]*th[j];
        if(eta>50)eta=50; double mu=exp(eta);
        lp += lgamma(m->y[i]+phi)-lgamma(phi)-lgamma(m->y[i]+1)
            + phi*log(phi/(phi+mu)) + m->y[i]*log(mu/(phi+mu)); }
    return lp;
}
double bayes_glm_negbin_logpost(const double *th, double *g, void *ctx){
    BayesGlm *m=ctx; numeric_grad(negbin_val,th,m->P+1,ctx,g);
    return negbin_val(th,ctx);
}
static double robust_val(const double*th,void*ctx){
    BayesGlm *m=ctx; double sig=exp(th[m->P]), nu=4; double lp=0;
    for(int j=0;j<m->P;j++) lp-=0.5*th[j]*th[j]/25.0;
    lp-=0.5*th[m->P]*th[m->P]/4.0;
    for(int i=0;i<m->n;i++){ double mu=0;
        for(int j=0;j<m->P;j++) mu+=m->X[i*m->P+j]*th[j];
        double z=(m->y[i]-mu)/sig;
        lp += lgamma((nu+1)/2)-lgamma(nu/2)-0.5*log(nu*M_PI)-log(sig)
              -((nu+1)/2)*log1p(z*z/nu); }
    return lp;
}
double bayes_robust_t_logpost(const double *th, double *g, void *ctx){
    BayesGlm *m=ctx; numeric_grad(robust_val,th,m->P+1,ctx,g);
    return robust_val(th,ctx);
}
static double local_level_val(const double*th,void*ctx){
    BayesLocalLevel *m=ctx;
    double so=exp(th[0]), ss=exp(th[1]);
    double lp=-0.5*th[0]*th[0]/4-0.5*th[1]*th[1]/4;
    double a=m->y[0], P=so*so+ss*ss+1.0;
    for(int t=0;t<m->n;t++){
        double F=P+so*so, v=m->y[t]-a;
        lp += -0.5*(log(2*M_PI*F)+v*v/F);
        double K=P/F; a=a+K*v; P=P-K*P+ss*ss;
    }
    return lp;
}
double bayes_local_level_logpost(const double *th, double *g, void *ctx){
    numeric_grad(local_level_val,th,2,ctx,g);
    return local_level_val(th,ctx);
}
static double gp_val(const double*th,void*ctx){
    BayesGp *m=ctx; int n=m->n;
    double ell=exp(th[0]), sf=exp(th[1]), sn=exp(th[2]), mean=th[3];
    double lp=-0.5*(th[0]*th[0]+th[1]*th[1]+th[2]*th[2])/4-0.5*mean*mean/25;
    double *K=malloc((size_t)n*n*sizeof(double)), *L=malloc((size_t)n*n*sizeof(double));
    for(int i=0;i<n;i++) for(int j=0;j<n;j++){
        double d=(m->x[i]-m->x[j])/ell;
        K[i*n+j]=sf*sf*exp(-0.5*d*d)+(i==j?sn*sn+1e-10:0); }
    if(bayes_cholesky(K,n,L)!=0){ free(K);free(L); return -1e100; }
    double *r=malloc(n*sizeof(double)), *z=malloc(n*sizeof(double));
    for(int i=0;i<n;i++) r[i]=m->y[i]-mean;
    bayes_solve_lower(L,n,r,z);
    double zz=0,ld=0; for(int i=0;i<n;i++){ zz+=z[i]*z[i]; ld+=log(L[i*n+i]); }
    lp += -0.5*zz-ld-0.5*n*log(2*M_PI);
    free(K);free(L);free(r);free(z);
    return lp;
}
double bayes_gp_logpost(const double *th, double *g, void *ctx){
    numeric_grad(gp_val,th,4,ctx,g);
    return gp_val(th,ctx);
}
static double mixture_val(const double*th,void*ctx){
    BayesMixture2 *m=ctx;
    double w=1/(1+exp(-th[0])), mu1=th[1], s1=exp(th[2]), mu2=th[3], s2=exp(th[4]);
    double lp=-0.5*th[0]*th[0]/4-0.5*(mu1*mu1+mu2*mu2)/25
              -0.5*(th[2]*th[2]+th[4]*th[4])/4;
    for(int i=0;i<m->n;i++){
        double p1=w*exp(-0.5*pow((m->y[i]-mu1)/s1,2))/(s1*sqrt(2*M_PI));
        double p2=(1-w)*exp(-0.5*pow((m->y[i]-mu2)/s2,2))/(s2*sqrt(2*M_PI));
        lp+=log(p1+p2+1e-300); }
    return lp;
}
double bayes_mixture2_logpost(const double *th, double *g, void *ctx){
    numeric_grad(mixture_val,th,5,ctx,g);
    return mixture_val(th,ctx);
}
