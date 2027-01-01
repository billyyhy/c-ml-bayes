#include "bayes.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
double bayes_hier_logistic_logpost(const double *th, double *g, void *ctx){
    BayesHierLogistic *m = ctx;
    int G=m->G, P=m->P;
    double mu_a=th[0], log_tau=th[1], tau=exp(log_tau);
    const double *z=th+2, *beta=th+2+G;
    double *a=malloc(G*sizeof(double)), *ga=calloc(G,sizeof(double));
    for(int j=0;j<G;j++) a[j]=mu_a+tau*z[j];
    double lp=-0.5*(mu_a/2)*(mu_a/2)-0.5*tau*tau+log_tau;
    for(int j=0;j<G;j++) lp-=0.5*z[j]*z[j];
    for(int k=0;k<P;k++) lp-=0.5*beta[k]*beta[k];
    memset(g,0,(2+G+P)*sizeof(double));
    for(int i=0;i<m->n;i++){
        double eta=a[m->t_idx[i]];
        for(int k=0;k<P;k++) eta+=m->X[i*P+k]*beta[k];
        lp += m->y[i]*eta - (eta>0 ? eta+log1p(exp(-eta)) : log1p(exp(eta)));
        double p = eta>=0 ? 1.0/(1.0+exp(-eta)) : exp(eta)/(1.0+exp(eta));
        double resid=m->y[i]-p;
        ga[m->t_idx[i]]+=resid;
        for(int k=0;k<P;k++) g[2+G+k]+=m->X[i*P+k]*resid;
    }
    double ga_sum=0, ga_tz=0;
    for(int j=0;j<G;j++){ ga_sum+=ga[j]; ga_tz+=ga[j]*tau*z[j]; g[2+j]=ga[j]*tau-z[j]; }
    g[0]=ga_sum-mu_a/4.0;
    g[1]=ga_tz-tau*tau+1.0;
    for(int k=0;k<P;k++) g[2+G+k]-=beta[k];
    free(a); free(ga);
    return lp;
}
