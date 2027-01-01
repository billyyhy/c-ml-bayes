/* Model templates: hierarchical normal/Student-t/logistic in both
 * centered and non-centered parameterisations, Student-t regression,
 * robust alpha. All analytic gradients, read-only ctx, per-call
 * scratch only -> thread-safe for parallel chains.
 *
 * Why both parameterisations: centered a_g ~ N(mu_a, tau) creates
 * Neal's funnel when group data are weak (tau -> 0 forces a_g -> mu_a,
 * curvature explodes, divergences). Non-centered a_g = mu_a + tau*z_g
 * removes that coupling but couples z_g to the data when groups are
 * strongly identified. Stan workflow guidance is to try non-centered
 * first for hierarchical models; tests/test_workflow.c benchmarks
 * ESS/s for both on a weak-group (funnel) problem. */
#include "bayes.h"
#include "bayes_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* digamma via recurrence + asymptotic series (MSVC has no digamma) */
static double psi_fn(double x){
    double r=0;
    while(x<8){ r-=1.0/x; x+=1.0; }
    double inv=1.0/x, inv2=inv*inv;
    return r+log(x)-0.5*inv-inv2*(1.0/12-inv2*(1.0/120-inv2/252));
}
static double log1pexp(double x){ return x>0? x+log1p(exp(-x)) : log1p(exp(x)); }
static double sigmoid(double x){
    double t = exp(-fabs(x));
    return (x>=0 ? 1.0 : t) / (1.0 + t);
}

/* Hierarchical normal (nu<=0) / Student-t (nu>0), centered or not.
 * theta = [mu_a, log_tau, log_sigma, u[G], beta[P]] where u is a
 * (centered) or z (non-centered). */
static double hier_continuous(const double *th, double *g, void *ctx,
                              int noncentered, double nu){
    BayesHierModel *m = ctx;
    int G=m->G, P=m->P, dim=3+G+P;
    double mu_a=th[0], log_tau=th[1], tau=exp(log_tau);
    double log_sigma=th[2], sigma=exp(log_sigma);
    const double *u=th+3, *beta=th+3+G;
    double *a=malloc(G*sizeof(double)), *ga=calloc(G,sizeof(double));
    if(!a||!ga){ free(a); free(ga); memset(g,0,dim*sizeof(double)); return -1e100; }
    for(int j=0;j<G;j++) a[j] = noncentered ? mu_a+tau*u[j] : u[j];
    memset(g,0,dim*sizeof(double));
    /* priors: mu_a~N(0,2^2), tau~half-N(0,1) (+log_tau Jacobian),
     * log_sigma~N(0,2^2), beta~N(0,1) */
    double lp = -0.125*mu_a*mu_a - 0.5*tau*tau + log_tau
                - 0.125*log_sigma*log_sigma;
    g[0] = -0.25*mu_a; g[1] = -tau*tau + 1.0; g[2] = -0.25*log_sigma;
    for(int k=0;k<P;k++){ lp -= 0.5*beta[k]*beta[k]; g[3+G+k] = -beta[k]; }
    if(noncentered){
        for(int j=0;j<G;j++) lp -= 0.5*u[j]*u[j];
    } else {
        /* a_j ~ N(mu_a, tau): -log tau - (a-mu)^2/(2 tau^2) each */
        double ss=0;
        for(int j=0;j<G;j++){ double d=u[j]-mu_a; ss+=d*d; }
        lp += -G*log_tau - 0.5*ss/(tau*tau);
        double inv_tau2 = 1.0/(tau*tau);
        for(int j=0;j<G;j++){
            double d=u[j]-mu_a;
            ga[j] += -d*inv_tau2;      /* prior part, likelihood adds below */
            g[0]  +=  d*inv_tau2;
        }
        g[1] += -G + ss*inv_tau2;
    }
    double inv_sigma = 1.0/sigma;
    if(nu>0){
        lp += m->n*(lgamma((nu+1)/2)-lgamma(nu/2)-0.5*log(nu*M_PI)-log_sigma);
    } else {
        lp += -m->n*(0.5*log(2*M_PI)+log_sigma);
    }
    for(int i=0;i<m->n;i++){
        double eta=a[m->t_idx[i]];
        for(int k=0;k<P;k++) eta += m->X[(size_t)i*P+k]*beta[k];
        double r=(m->y[i]-eta)*inv_sigma;      /* standardized resid */
        double dldeta, dldlogsigma;
        if(nu>0){
            double w=(nu+1)/(nu+r*r);          /* t weight */
            lp -= 0.5*(nu+1)*log1p(r*r/nu);
            dldeta = w*r*inv_sigma;
            dldlogsigma = -1.0 + w*r*r;
        } else {
            lp -= 0.5*r*r;
            dldeta = r*inv_sigma;
            dldlogsigma = -1.0 + r*r;
        }
        ga[m->t_idx[i]] += dldeta;
        g[2] += dldlogsigma;
        for(int k=0;k<P;k++) g[3+G+k] += m->X[(size_t)i*P+k]*dldeta;
    }
    if(noncentered){
        double ga_sum=0, ga_tz=0;
        for(int j=0;j<G;j++){
            ga_sum += ga[j]; ga_tz += ga[j]*tau*u[j];
            g[3+j] = ga[j]*tau - u[j];
        }
        g[0] += ga_sum;
        g[1] += ga_tz;
    } else {
        for(int j=0;j<G;j++) g[3+j] = ga[j];
    }
    free(a); free(ga);
    return lp;
}
double bayes_hier_normal_centered_logpost(const double *th,double *g,void *ctx){
    return hier_continuous(th,g,ctx,0,0);
}
double bayes_hier_normal_noncentered_logpost(const double *th,double *g,void *ctx){
    return hier_continuous(th,g,ctx,1,0);
}
double bayes_hier_student_t_centered_logpost(const double *th,double *g,void *ctx){
    BayesHierModel *m=ctx;
    return hier_continuous(th,g,ctx,0,m->nu>0?m->nu:4.0);
}
double bayes_hier_student_t_noncentered_logpost(const double *th,double *g,void *ctx){
    BayesHierModel *m=ctx;
    return hier_continuous(th,g,ctx,1,m->nu>0?m->nu:4.0);
}

/* Hierarchical logistic, centered. Priors match the existing
 * non-centered bayes_hier_logistic_logpost exactly (mu_a sd 2,
 * tau half-N(0,1), beta sd 1) so the two are directly comparable. */
double bayes_hier_logistic_centered_logpost(const double *th,double *g,void *ctx){
    BayesHierLogistic *m=ctx;
    int G=m->G, P=m->P;
    double mu_a=th[0], log_tau=th[1], tau=exp(log_tau);
    const double *a=th+2, *beta=th+2+G;
    double *ga=calloc(G,sizeof(double));
    if(!ga){ memset(g,0,(2+G+P)*sizeof(double)); return -1e100; }
    memset(g,0,(2+G+P)*sizeof(double));
    double lp=-0.125*mu_a*mu_a-0.5*tau*tau+log_tau;
    g[0]=-0.25*mu_a; g[1]=-tau*tau+1.0;
    for(int k=0;k<P;k++){ lp-=0.5*beta[k]*beta[k]; g[2+G+k]=-beta[k]; }
    double ss=0, inv_tau2=1.0/(tau*tau);
    for(int j=0;j<G;j++){ double d=a[j]-mu_a; ss+=d*d; }
    lp += -G*log_tau - 0.5*ss*inv_tau2;
    for(int j=0;j<G;j++){
        double d=a[j]-mu_a;
        ga[j] += -d*inv_tau2;
        g[0]  +=  d*inv_tau2;
    }
    g[1] += -G + ss*inv_tau2;
    for(int i=0;i<m->n;i++){
        double eta=a[m->t_idx[i]];
        for(int k=0;k<P;k++) eta+=m->X[(size_t)i*P+k]*beta[k];
        lp += m->y[i]*eta - log1pexp(eta);
        double resid=m->y[i]-sigmoid(eta);
        ga[m->t_idx[i]] += resid;
        for(int k=0;k<P;k++) g[2+G+k]+=m->X[(size_t)i*P+k]*resid;
    }
    for(int j=0;j<G;j++) g[2+j]=ga[j];
    free(ga);
    return lp;
}

/* Student-t regression, analytic gradient; nu fixed or estimated. */
double bayes_student_t_logpost(const double *th,double *g,void *ctx){
    BayesStudentT *m=ctx;
    int P=m->P, est_nu = !(m->nu>0);
    const double *beta=th;
    double log_sigma=th[P], sigma=exp(log_sigma), inv_sigma=1.0/sigma;
    double prior_sd = m->prior_sd>0 ? m->prior_sd : 5.0;
    double inv_pv = 1.0/(prior_sd*prior_sd);
    double nu, dnu_dth=0;
    int dim=P+1+(est_nu?1:0);
    memset(g,0,dim*sizeof(double));
    double lp=-0.125*log_sigma*log_sigma;
    g[P]=-0.25*log_sigma;
    for(int k=0;k<P;k++){ lp-=0.5*beta[k]*beta[k]*inv_pv; g[k]=-beta[k]*inv_pv; }
    if(est_nu){
        double e=exp(th[P+1]); nu=2.0+e; dnu_dth=e;
        double d=th[P+1]-log(4.0);
        lp -= 0.5*d*d; g[P+1]=-d;
    } else nu=m->nu;
    lp += m->n*(lgamma((nu+1)/2)-lgamma(nu/2)-0.5*log(nu*M_PI)-log_sigma);
    double dldnu = m->n*(0.5*psi_fn((nu+1)/2)-0.5*psi_fn(nu/2)-0.5/nu);
    for(int i=0;i<m->n;i++){
        double eta=0;
        for(int k=0;k<P;k++) eta+=m->X[(size_t)i*P+k]*beta[k];
        double r=(m->y[i]-eta)*inv_sigma;
        double w=(nu+1)/(nu+r*r);
        lp -= 0.5*(nu+1)*log1p(r*r/nu);
        double dldeta=w*r*inv_sigma;
        for(int k=0;k<P;k++) g[k]+=m->X[(size_t)i*P+k]*dldeta;
        g[P] += -1.0 + w*r*r;
        if(est_nu)
            dldnu += -0.5*log1p(r*r/nu) + 0.5*(nu+1)*r*r/(nu*(nu+r*r));
    }
    if(est_nu) g[P+1] += dldnu*dnu_dth;
    return lp;
}

/* Robust alpha: r_i ~ t_nu(alpha, sigma), nu estimated. */
double bayes_robust_alpha_logpost(const double *th,double *g,void *ctx){
    BayesRobustAlpha *m=ctx;
    double alpha=th[0], log_sigma=th[1], sigma=exp(log_sigma);
    double inv_sigma=1.0/sigma;
    double psd = m->prior_alpha_sd>0 ? m->prior_alpha_sd : 0.02;
    double e=exp(th[2]), nu=2.0+e;
    double d=th[2]-log(4.0);
    double lp=-0.5*(alpha/psd)*(alpha/psd)-0.125*log_sigma*log_sigma-0.5*d*d;
    g[0]=-alpha/(psd*psd); g[1]=-0.25*log_sigma; g[2]=-d;
    lp += m->n*(lgamma((nu+1)/2)-lgamma(nu/2)-0.5*log(nu*M_PI)-log_sigma);
    double dldnu = m->n*(0.5*psi_fn((nu+1)/2)-0.5*psi_fn(nu/2)-0.5/nu);
    for(int i=0;i<m->n;i++){
        double r=(m->r[i]-alpha)*inv_sigma;
        double w=(nu+1)/(nu+r*r);
        lp -= 0.5*(nu+1)*log1p(r*r/nu);
        g[0] += w*r*inv_sigma;
        g[1] += -1.0 + w*r*r;
        dldnu += -0.5*log1p(r*r/nu) + 0.5*(nu+1)*r*r/(nu*(nu+r*r));
    }
    g[2] += dldnu*e;
    return lp;
}

/* ---------- template dispatch ---------- */
static int is_hier(BayesTemplate t){
    return t>=BAYES_TEMPLATE_HIER_NORMAL_CENTERED &&
           t<=BAYES_TEMPLATE_HIER_STUDENT_T_NONCENTERED;
}
int bayes_template_dim(BayesTemplate t,int P,int G,double nu){
    switch(t){
    case BAYES_TEMPLATE_HIER_NORMAL_CENTERED:
    case BAYES_TEMPLATE_HIER_NORMAL_NONCENTERED:
    case BAYES_TEMPLATE_HIER_STUDENT_T_CENTERED:
    case BAYES_TEMPLATE_HIER_STUDENT_T_NONCENTERED:
        return (G>0&&P>=0) ? 3+G+P : -1;
    case BAYES_TEMPLATE_HIER_LOGISTIC_CENTERED:
    case BAYES_TEMPLATE_HIER_LOGISTIC_NONCENTERED:
        return (G>0&&P>=0) ? 2+G+P : -1;
    case BAYES_TEMPLATE_STUDENT_T:
        return P>0 ? P+1+(nu>0?0:1) : -1;
    case BAYES_TEMPLATE_ROBUST_ALPHA:
        return 3;
    }
    return -1;
}

int bayes_nuts_sample_template(BayesTemplate t,
                               const double *y,const double *X,
                               const int *t_idx,int n,int P,int G,
                               double nu,double prior_sd,
                               const BayesNutsConfig *cfg,const double *init,
                               BayesNutsResult *out){
    if(!y||!out||n<=0) return -1;
    int dim=bayes_template_dim(t,P,G,nu);
    if(dim<=0) return -1;
    if(P>0&&!X) return -1;
    if(is_hier(t)){
        if(!t_idx) return -1;
        for(int i=0;i<n;i++) if(t_idx[i]<0||t_idx[i]>=G) return -1;
    }
    if((t==BAYES_TEMPLATE_HIER_STUDENT_T_CENTERED||
        t==BAYES_TEMPLATE_HIER_STUDENT_T_NONCENTERED)&&!(nu>0)) return -1;
    BayesNutsConfig c;
    if(cfg) c=*cfg;
    else c=bayes_default_nuts_config(dim,is_hier(t),2027);
    c.dim=dim;
    if(c.max_treedepth<=0) c.max_treedepth=10;
    if(c.chains<=0) return -1;
    /* Template logposts are thread-safe by construction (read-only
     * ctx, per-call scratch): parallel by default, like batch. */
    c.n_threads=bayes_threads_default_parallel(c.n_threads,c.chains);
    BayesHierModel hm={y,X,t_idx,n,G,P,nu};
    BayesHierLogistic hl={y,t_idx,X,n,G,P};
    BayesStudentT st={y,X,n,P,nu,prior_sd};
    BayesRobustAlpha ra={y,n,prior_sd};
    BayesLogPost lp=NULL; void *ctx=NULL;
    switch(t){
    case BAYES_TEMPLATE_HIER_NORMAL_CENTERED:
        lp=bayes_hier_normal_centered_logpost; ctx=&hm; break;
    case BAYES_TEMPLATE_HIER_NORMAL_NONCENTERED:
        lp=bayes_hier_normal_noncentered_logpost; ctx=&hm; break;
    case BAYES_TEMPLATE_HIER_LOGISTIC_CENTERED:
        lp=bayes_hier_logistic_centered_logpost; ctx=&hl; break;
    case BAYES_TEMPLATE_HIER_LOGISTIC_NONCENTERED:
        lp=bayes_hier_logistic_logpost; ctx=&hl; break;
    case BAYES_TEMPLATE_HIER_STUDENT_T_CENTERED:
        lp=bayes_hier_student_t_centered_logpost; ctx=&hm; break;
    case BAYES_TEMPLATE_HIER_STUDENT_T_NONCENTERED:
        lp=bayes_hier_student_t_noncentered_logpost; ctx=&hm; break;
    case BAYES_TEMPLATE_STUDENT_T:
        lp=bayes_student_t_logpost; ctx=&st; break;
    case BAYES_TEMPLATE_ROBUST_ALPHA:
        lp=bayes_robust_alpha_logpost; ctx=&ra; break;
    }
    if(!lp) return -1;
    return bayes_nuts_sample(lp,ctx,&c,init,out);
}
