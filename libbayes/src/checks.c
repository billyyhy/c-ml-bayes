#include "bayes.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

double bayes_stat_mean(const double *y,int n,void*ctx){(void)ctx;
    double s=0; for(int i=0;i<n;i++)s+=y[i]; return s/n; }
double bayes_stat_sd(const double *y,int n,void*ctx){(void)ctx;
    double m=bayes_stat_mean(y,n,NULL),s=0;
    for(int i=0;i<n;i++)s+=(y[i]-m)*(y[i]-m); return sqrt(s/(n-1)); }
double bayes_stat_max(const double *y,int n,void*ctx){(void)ctx;
    double m=y[0]; for(int i=1;i<n;i++) if(y[i]>m)m=y[i]; return m; }

double bayes_predictive_pvalue(const double *y,const double *yrep,int S,int n,
                               BayesTestStat stat,void*ctx,
                               double *obs_stat,double *rep_mean){
    double obs=stat(y,n,ctx), cnt=0, sum=0;
    for(int s=0;s<S;s++){ double t=stat(yrep+(size_t)s*n,n,ctx);
        sum+=t; if(t>=obs) cnt++; }
    if(obs_stat)*obs_stat=obs; if(rep_mean)*rep_mean=sum/S;
    return cnt/S;
}

static int cmp_double(const void*a,const void*b){
    double x=*(const double*)a,y=*(const double*)b; return (x>y)-(x<y); }

/* GPD fit to tail exceedances via probability-weighted moments
 * (Hosking-Wallis), as used in simplified PSIS implementations. */
static void gpd_fit_pwm(const double *x,int m,double *k_out,double *sigma_out){
    double *s=malloc(m*sizeof(double)); memcpy(s,x,m*sizeof(double));
    qsort(s,m,sizeof(double),cmp_double);
    double b0=0,b1=0;
    for(int i=0;i<m;i++){ b0+=s[i]/m;
        b1+=s[i]*(m-1-i)/((double)m*(m-1)); }
    double denom=b0-2*b1;
    if(fabs(denom)<1e-12){ *k_out=0; *sigma_out=b0; free(s); return; }
    double k=2-b0/denom;
    double sigma=2*b0*b1/denom;
    if(sigma<=0){ sigma=b0; k=0; }
    *k_out=k; *sigma_out=sigma; free(s);
}

int bayes_loo_psis(const double *loglik,int S,int n,BayesLoo *out,double *k_out){
    if(S<20) return -1;
    double *elpd_i=malloc(n*sizeof(double));
    double p_loo=0, max_k=-1e9; int n_bad=0;
    int M=(int)fmin(0.2*S, 3*sqrt(S)); if(M<5)M=5;
    for(int i=0;i<n;i++){
        double *lw=malloc(S*sizeof(double)), mx=-1e300;
        for(int s=0;s<S;s++){ lw[s]=-loglik[(size_t)s*n+i]; if(lw[s]>mx)mx=lw[s]; }
        /* raw ratios r_s = exp(lw-mx); sort copy for tail threshold */
        double *r=malloc(S*sizeof(double)), *sorted=malloc(S*sizeof(double));
        for(int s=0;s<S;s++) r[s]=exp(lw[s]-mx);
        memcpy(sorted,r,S*sizeof(double)); qsort(sorted,S,sizeof(double),cmp_double);
        double thresh=sorted[S-M-1];
        double *tail=malloc(M*sizeof(double)); int tm=0;
        for(int s=0;s<S;s++) if(r[s]>thresh && tm<M) tail[tm++]=r[s]-thresh;
        double k=0,sigma=1;
        if(tm>=5) gpd_fit_pwm(tail,tm,&k,&sigma);
        if(k_out) k_out[i]=k;
        if(k>max_k)max_k=k; if(k>0.7)n_bad++;
        /* smooth tail: replace exceedances with expected order stats */
        double *rs=malloc(S*sizeof(double)); memcpy(rs,r,S*sizeof(double));
        /* indices of tail sorted by r */
        int *idx=malloc(S*sizeof(int)); for(int s=0;s<S;s++)idx[s]=s;
        for(int a=0;a<S;a++) for(int b=a+1;b<S;b++)
            if(rs[idx[b]]<rs[idx[a]]){int t=idx[a];idx[a]=idx[b];idx[b]=t;}
        for(int j=0;j<tm;j++){
            int s=idx[S-tm+j];
            double p=(j+0.5)/tm;
            double q = fabs(k)<1e-8 ? -sigma*log(1-p)
                                     : sigma/k*(pow(1-p,-k)-1);
            rs[s]=thresh+q;
        }
        /* truncate smoothed weights at S^(3/4)*mean (Vehtari et al.) */
        double mean_r=0; for(int s=0;s<S;s++)mean_r+=rs[s]/S;
        double cap=pow(S,0.75)*mean_r;
        double sw=0, swl=0;
        for(int s=0;s<S;s++){ double w=fmin(rs[s],cap); sw+=w;
            swl+=w*loglik[(size_t)s*n+i]; }
        /* elpd_i = log( sum w_s lik_s / sum w_s ), w prop to 1/lik:
         * = -mx + log( S / sum rs ) ... use stable form: */
        elpd_i[i] = -mx - log(sw/S);
        (void)swl;
        /* p_loo contribution: lpd_i - elpd_i */
        double lse=-1e300; for(int s=0;s<S;s++) if(loglik[(size_t)s*n+i]>lse)lse=loglik[(size_t)s*n+i];
        double sumexp=0; for(int s=0;s<S;s++) sumexp+=exp(loglik[(size_t)s*n+i]-lse);
        double lpd=lse+log(sumexp/S);
        p_loo += lpd-elpd_i[i];
        free(lw);free(r);free(sorted);free(tail);free(rs);free(idx);
    }
    double elpd=0,mean=0; for(int i=0;i<n;i++){elpd+=elpd_i[i];}
    mean=elpd/n; double var=0;
    for(int i=0;i<n;i++) var+=(elpd_i[i]-mean)*(elpd_i[i]-mean);
    out->elpd_loo=elpd; out->p_loo=p_loo;
    out->se_elpd=sqrt(n*var/(n-1>0?n-1:1));
    out->max_k=max_k; out->n_bad_k=n_bad;
    free(elpd_i);
    return 0;
}

int bayes_waic(const double *loglik,int S,int n,BayesWaic *out){
    double elpd=0,p=0;
    for(int i=0;i<n;i++){
        double mx=-1e300,mean=0;
        for(int s=0;s<S;s++){ double v=loglik[(size_t)s*n+i];
            if(v>mx)mx=v; mean+=v/S; }
        double se=0,var=0;
        for(int s=0;s<S;s++){ double v=loglik[(size_t)s*n+i];
            se+=exp(v-mx); var+=(v-mean)*(v-mean); }
        double lpd=mx+log(se/S);
        double p_i=var/(S-1);
        elpd+=lpd-p_i; p+=p_i;
    }
    out->elpd_waic=elpd; out->p_waic=p;
    return 0;
}

void bayes_ebfmi(const double *energy,int chains,int n,double *out){
    for(int c=0;c<chains;c++){
        double mean=0; for(int i=0;i<n;i++)mean+=energy[c*n+i]/n;
        double num=0,den=0;
        for(int i=0;i<n;i++){ den+=(energy[c*n+i]-mean)*(energy[c*n+i]-mean);
            if(i>0){ double d=energy[c*n+i]-energy[c*n+i-1]; num+=d*d; } }
        out[c]= den>0? num/den : 0;
    }
}
void bayes_divergence_report(const BayesNutsResult *r,BayesDivReport *out){
    out->total_divergences=0; out->total_treedepth_hits=0; out->min_accept=1;
    for(int c=0;c<r->chains;c++){
        out->total_divergences+=r->divergences[c];
        out->total_treedepth_hits+=r->treedepth_hits[c];
        if(r->accept_rate[c]<out->min_accept)out->min_accept=r->accept_rate[c];
    }
}
