/* Workflow layer: one-call diagnostics (Vehtari et al. 2021 style)
 * and autotuning heuristics.
 *
 * The point is workflow speed, not sampler speed: a hierarchical fit
 * used to mean hand-checking R-hat, ESS, divergences, treedepth and
 * E-BFMI from separate calls and then guessing the next config. Here
 * one call returns the full report + warning bitmask, and
 * bayes_autotune turns a pilot report into the next config with the
 * reasoning attached. */
#include "bayes.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---- normal quantile: Acklam guess + Halley refinement ---- */
static double norm_quantile(double p){
    static const double a[]={-3.969683028665376e+01,2.209460984245205e+02,
        -2.759285984469534e+02,1.383577518672690e+02,-3.066479806614716e+01,
        2.506628277459239e+00};
    static const double b[]={-5.447609879822406e+01,1.615858368580409e+02,
        -1.556989798598866e+02,6.680131188771972e+01,-1.328068155288572e+01};
    static const double c[]={-7.784894002430293e-03,-3.223964580411365e-01,
        -2.400758277161838e+00,-2.549732539343734e+00,4.374664141464968e+00,
        2.938163982698783e+00};
    static const double d[]={7.784695709041462e-03,3.224671290700398e-01,
        2.445134137142996e+00,3.754408661907416e+00};
    double x;
    if(p<0.02425){
        double q=sqrt(-2*log(p));
        x=(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/
          ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);
    } else if(p<=1-0.02425){
        double q=p-0.5, r=q*q;
        x=(((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/
          (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1);
    } else {
        double q=sqrt(-2*log(1-p));
        x=-(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/
           ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);
    }
    for(int it=0;it<2;it++){
        double e=0.5*erfc(-x/sqrt(2.0))-p;
        double u=e*sqrt(2*M_PI)*exp(x*x/2);
        x-=u/(1+x*u/2);
    }
    return x;
}

static int cmp_double(const void *a,const void *b){
    double x=*(const double*)a, y=*(const double*)b;
    return (x>y)-(x<y);
}
typedef struct { double v; int idx; } ValIdx;
static int cmp_validx(const void *a,const void *b){
    double x=((const ValIdx*)a)->v, y=((const ValIdx*)b)->v;
    return (x>y)-(x<y);
}

/* Rank-normalize pooled values vals[S] -> z[S] (average ranks for ties,
 * Blom offset (r-3/8)/(S-1/4) as in Vehtari et al.). */
static void rank_normalize(const double *vals,int S,double *z){
    ValIdx *vi=malloc(S*sizeof(ValIdx));
    for(int i=0;i<S;i++){ vi[i].v=vals[i]; vi[i].idx=i; }
    qsort(vi,S,sizeof(ValIdx),cmp_validx);
    int i=0;
    while(i<S){
        int j=i;
        while(j+1<S&&vi[j+1].v==vi[i].v) j++;
        double rank=0.5*(i+j)+1.0;            /* average rank, 1-based */
        double zz=norm_quantile((rank-0.375)/(S-0.25));
        for(int k=i;k<=j;k++) z[vi[k].idx]=zz;
        i=j+1;
    }
    free(vi);
}

/* FFT autocorrelation (radix-2, iterative) of one sequence.
 * out[lag] = sum_i (x_i-m)(x_{i+lag}-m), lag=0..n-1. */
static void autocorr_fft(const double *x,int n,double mean,double *out){
    int N=1; while(N<2*n) N*=2;
    double *re=calloc(N,sizeof(double)), *im=calloc(N,sizeof(double));
    for(int i=0;i<n;i++) re[i]=x[i]-mean;
    for(int i=1,j=0;i<N;i++){
        int bit=N>>1;
        for(;j&bit;bit>>=1) j^=bit;
        j^=bit;
        if(i<j){
            double t=re[i]; re[i]=re[j]; re[j]=t;
            t=im[i]; im[i]=im[j]; im[j]=t;
        }
    }
    for(int len=2;len<=N;len*=2){
        double ang=-2*M_PI/len, wr=cos(ang), wi=sin(ang);
        for(int i=0;i<N;i+=len){
            double cwr=1, cwi=0;
            for(int k=0;k<len/2;k++){
                int u=i+k, v=i+k+len/2;
                double vr=re[v]*cwr-im[v]*cwi, vi=im[v]*cwi+im[v]*cwr;
                /* note: vi uses original im[v]; recompute cleanly below */
                vr=re[v]*cwr-im[v]*cwi;
                vi=re[v]*cwi+im[v]*cwr;
                re[v]=re[u]-vr; im[v]=im[u]-vi;
                re[u]+=vr;      im[u]+=vi;
                double nwr=cwr*wr-cwi*wi; cwi=cwr*wi+cwi*wr; cwr=nwr;
            }
        }
    }
    for(int i=0;i<N;i++){ re[i]=re[i]*re[i]+im[i]*im[i]; im[i]=0; }
    /* inverse FFT via conjugate trick */
    for(int i=1,j=0;i<N;i++){
        int bit=N>>1;
        for(;j&bit;bit>>=1) j^=bit;
        j^=bit;
        if(i<j){ double t=re[i]; re[i]=re[j]; re[j]=t; }
    }
    for(int len=2;len<=N;len*=2){
        double ang=2*M_PI/len, wr=cos(ang), wi=sin(ang);
        for(int i=0;i<N;i+=len){
            double cwr=1, cwi=0;
            for(int k=0;k<len/2;k++){
                int u=i+k, v=i+k+len/2;
                double vr=re[v]*cwr-im[v]*cwi;
                double vi=re[v]*cwi+im[v]*cwr;
                re[v]=re[u]-vr; im[v]=im[u]-vi;
                re[u]+=vr;      im[u]+=vi;
                double nwr=cwr*wr-cwi*wi; cwi=cwr*wi+cwi*wr; cwr=nwr;
            }
        }
    }
    for(int lag=0;lag<n;lag++) out[lag]=re[lag]/N;
    free(re); free(im);
}

/* ESS + split-Rhat for one parameter given split sequences:
 * seqs is M sequences of length L (row-major M x L). If rank_norm,
 * values are rank-normalized (pooled) first for bulk ESS/Rhat;
 * folded Rhat uses |x - pooled median| then rank-normalizes.
 * Returns via pointers; any may be NULL. */
static void ess_rhat_split(const double *seqs,int M,int L,
                           double *rhat_out,double *ess_out){
    int S=M*L;
    double *vals=malloc(S*sizeof(double));
    memcpy(vals,seqs,S*sizeof(double));
    /* var_plus and W on the (possibly transformed) values */
    double *smean=malloc(M*sizeof(double));
    double grand=0, W=0;
    for(int c=0;c<M;c++){
        double s=0; for(int i=0;i<L;i++) s+=vals[c*L+i];
        smean[c]=s/L; grand+=smean[c]/M;
        double v=0;
        for(int i=0;i<L;i++){ double e=vals[c*L+i]-smean[c]; v+=e*e; }
        W+=v/(L-1)/M;
    }
    double B=0;
    for(int c=0;c<M;c++){ double e=smean[c]-grand; B+=e*e; }
    B = M>1 ? B*L/(M-1) : 0;
    double var_plus=((L-1.0)/L)*W + B/L;
    if(rhat_out) *rhat_out = W>0 ? sqrt(var_plus/W) : NAN;
    if(ess_out){
        if(!(var_plus>0)){ *ess_out=S; }
        else {
            /* rho_t = 1 - V_t/(2 var_plus), V_t = mean over chains of
             * variogram; via autocovariances: V_t = 2*(ac0 - ac_t)
             * with ac from FFT, chain-mean centred. This is the
             * Vehtari estimator; Geyer initial monotone on pairs. */
            double *ac=calloc(L,sizeof(double)), *tmp=malloc(L*sizeof(double));
            for(int c=0;c<M;c++){
                autocorr_fft(vals+c*L,L,smean[c],tmp);
                for(int lag=0;lag<L;lag++) ac[lag]+=tmp[lag]/M;
            }
            /* ac[lag] is sum form; convert: variogram uses mean squares */
            double tau=-1.0, prev_pair=1e300;
            for(int k=0;2*k+1<L;k++){
                double pair=0;
                for(int t=2*k;t<=2*k+1;t++){
                    double Vt=2.0*(ac[0]-ac[t])/(L-t>0? (double)(L) : 1.0);
                    /* ac[t] already averages over L-t terms in sum form;
                     * dividing by L (not L-t) matches the biased
                     * autocovariance convention of the variogram
                     * estimator up to O(t/L). */
                    double rho=1.0-Vt/(2.0*var_plus);
                    if(t==0) rho=1.0;
                    pair+=rho;
                }
                if(pair<0) break;
                if(pair>prev_pair) pair=prev_pair;
                prev_pair=pair; tau+=2*pair;
            }
            if(tau<1.0/S) tau=1.0/S;
            /* Stan caps ESS at S*log10(S) to avoid absurd antithetic
             * values; apply the same cap and document it. */
            double ess=S/tau, cap=S*log10((double)S);
            *ess_out = ess>cap?cap:ess;
            free(ac); free(tmp);
        }
    }
    free(vals); free(smean);
}

int bayes_diagnostics(const double *draws,int chains,int n,int dim,
                      const BayesNutsResult *nuts,const double *energy,
                      BayesDiagnostics *out){
    if(!draws||!out||chains<1||n<4||dim<1) return -1;
    memset(out,0,sizeof *out);
    out->chains=chains; out->n_draws=n; out->dim=dim;
    out->mean=calloc(dim,sizeof(double)); out->sd=calloc(dim,sizeof(double));
    out->mcse_mean=calloc(dim,sizeof(double));
    out->rhat=calloc(dim,sizeof(double));
    out->ess_bulk=calloc(dim,sizeof(double));
    out->ess_tail=calloc(dim,sizeof(double));
    if(!out->mean||!out->sd||!out->mcse_mean||!out->rhat||
       !out->ess_bulk||!out->ess_tail){ bayes_diagnostics_free(out); return -1; }
    bayes_posterior_mean_sd(draws,chains,n,dim,out->mean,out->sd);
    int S=chains*n, L=n/2, M=2*chains;
    double *pooled=malloc(S*sizeof(double));
    double *z=malloc(S*sizeof(double));
    double *seqs=malloc((size_t)M*L*sizeof(double));
    double *sorted=malloc(S*sizeof(double));
    if(!pooled||!z||!seqs||!sorted){
        free(pooled);free(z);free(seqs);free(sorted);
        bayes_diagnostics_free(out); return -1;
    }
    out->max_rhat=0; out->min_ess_bulk=1e300; out->min_ess_tail=1e300;
    for(int j=0;j<dim;j++){
        for(int c=0;c<chains;c++)
            for(int i=0;i<n;i++)
                pooled[c*n+i]=draws[((size_t)c*n+i)*dim+j];
        memcpy(sorted,pooled,S*sizeof(double));
        qsort(sorted,S,sizeof(double),cmp_double);
        double median=sorted[S/2];
        double q05=sorted[(int)(0.05*(S-1))], q95=sorted[(int)(0.95*(S-1))];
        /* split sequences from a pooled-order array src[chains][n] */
        #define FILL_SEQS(src) do{ \
            for(int c=0;c<chains;c++){ \
                memcpy(seqs+(size_t)(2*c)*L,(src)+(size_t)c*n,L*sizeof(double)); \
                memcpy(seqs+(size_t)(2*c+1)*L,(src)+(size_t)c*n+(n-L),L*sizeof(double)); \
            } }while(0)
        /* rank-normalized: Rhat + bulk ESS */
        rank_normalize(pooled,S,z);
        FILL_SEQS(z);
        double rhat_rank, ess_bulk;
        ess_rhat_split(seqs,M,L,&rhat_rank,&ess_bulk);
        /* folded rank-normalized Rhat */
        for(int i=0;i<S;i++) z[i]=fabs(pooled[i]-median);
        rank_normalize(z,S,pooled); /* reuse pooled as folded z (raw no longer needed except quantiles, already taken) */
        FILL_SEQS(pooled);
        double rhat_fold;
        ess_rhat_split(seqs,M,L,&rhat_fold,NULL);
        out->rhat[j]=fmax(rhat_rank,rhat_fold);
        out->ess_bulk[j]=ess_bulk;
        /* tail ESS: indicators for q05/q95 on raw split sequences.
         * Rebuild raw pooled (was overwritten above). */
        for(int c=0;c<chains;c++)
            for(int i=0;i<n;i++)
                pooled[c*n+i]=draws[((size_t)c*n+i)*dim+j];
        double ess_tail=1e300;
        for(int side=0;side<2;side++){
            for(int i=0;i<S;i++)
                z[i]= side==0 ? (pooled[i]<=q05?1.0:0.0)
                              : (pooled[i]>=q95?1.0:0.0);
            FILL_SEQS(z);
            double e; ess_rhat_split(seqs,M,L,NULL,&e);
            if(e<ess_tail) ess_tail=e;
        }
        #undef FILL_SEQS
        out->ess_tail[j]=ess_tail;
        out->mcse_mean[j]= ess_bulk>0 ? out->sd[j]/sqrt(ess_bulk) : NAN;
        if(out->rhat[j]>out->max_rhat) out->max_rhat=out->rhat[j];
        if(out->rhat[j]>1.01) out->n_bad_rhat++;
        if(ess_bulk<out->min_ess_bulk) out->min_ess_bulk=ess_bulk;
        if(ess_tail<out->min_ess_tail) out->min_ess_tail=ess_tail;
    }
    free(pooled); free(z); free(seqs); free(sorted);
    out->total_divergences=-1; out->total_treedepth_hits=-1;
    out->treedepth_frac=NAN; out->min_accept=NAN; out->min_ebfmi=NAN;
    if(nuts){
        BayesDivReport dr; bayes_divergence_report(nuts,&dr);
        out->total_divergences=dr.total_divergences;
        out->total_treedepth_hits=dr.total_treedepth_hits;
        out->min_accept=dr.min_accept;
        double tot=(double)nuts->chains*nuts->n_draws;
        out->treedepth_frac= tot>0 ? dr.total_treedepth_hits/tot : NAN;
    }
    if(energy){
        double *eb=malloc(chains*sizeof(double));
        bayes_ebfmi(energy,chains,n,eb);
        double mn=1e300;
        for(int c=0;c<chains;c++) if(eb[c]<mn) mn=eb[c];
        out->min_ebfmi=mn; free(eb);
    }
    int w=0;
    if(out->max_rhat>1.01) w|=BAYES_DIAG_WARN_RHAT;
    if(out->min_ess_bulk<400) w|=BAYES_DIAG_WARN_ESS_BULK;
    if(out->min_ess_tail<400) w|=BAYES_DIAG_WARN_ESS_TAIL;
    if(out->total_divergences>0) w|=BAYES_DIAG_WARN_DIVERGENCE;
    if(out->treedepth_frac>0.01) w|=BAYES_DIAG_WARN_TREEDEPTH;
    if(out->min_ebfmi<0.3) w|=BAYES_DIAG_WARN_EBFMI;
    out->warnings=w;
    return 0;
}
void bayes_diagnostics_free(BayesDiagnostics *d){
    if(!d) return;
    free(d->mean); free(d->sd); free(d->mcse_mean);
    free(d->rhat); free(d->ess_bulk); free(d->ess_tail);
    memset(d,0,sizeof *d);
}

/* ---------- autotuning ---------- */
BayesNutsConfig bayes_default_nuts_config(int dim,int hierarchical,
                                          unsigned long long seed){
    BayesNutsConfig c;
    c.dim=dim; c.chains=4; c.warmup=1000; c.draws=1000;
    c.max_treedepth=10;
    c.target_accept= hierarchical?0.9:0.8;
    c.seed=seed;
    c.dense_mass= dim<=64?1:0;
    c.n_threads=0;
    return c;
}

int bayes_autotune(const BayesDiagnostics *diag,
                   const double *pilot_draws,int chains,int n,int dim,
                   const BayesNutsConfig *current,BayesTuneAdvice *out){
    if(!diag||!out||dim<1) return -1;
    memset(out,0,sizeof *out);
    out->cfg= current? *current
                      : bayes_default_nuts_config(dim,0,2027);
    out->cfg.dim=dim;
    out->max_abs_corr=NAN;
    int reasons=0;
    /* mass matrix from pilot correlation */
    if(pilot_draws&&chains>=1&&n>=10&&dim>=2){
        int S=chains*n;
        double *mean=calloc(dim,sizeof(double)), *sd=calloc(dim,sizeof(double));
        bayes_posterior_mean_sd(pilot_draws,chains,n,dim,mean,sd);
        double mx=0;
        for(int a=0;a<dim;a++) for(int b=a+1;b<dim;b++){
            if(!(sd[a]>0&&sd[b]>0)) continue;
            double s=0;
            for(int c=0;c<chains;c++) for(int i=0;i<n;i++){
                const double *row=pilot_draws+((size_t)c*n+i)*dim;
                s+=(row[a]-mean[a])*(row[b]-mean[b]);
            }
            double corr=fabs(s/((S-1)*sd[a]*sd[b]));
            if(corr>mx) mx=corr;
        }
        free(mean); free(sd);
        out->max_abs_corr=mx;
        if(mx>0.6&&dim<=100&&!out->cfg.dense_mass){
            out->cfg.dense_mass=1; reasons|=BAYES_TUNE_DENSE_MASS;
        } else if(dim>100&&out->cfg.dense_mass){
            /* dense covariance estimation O(dim^3) + noisy at this dim */
            out->cfg.dense_mass=0; reasons|=BAYES_TUNE_DIAGONAL_MASS;
        }
    }
    /* divergences -> raise target_accept (smaller steps explore the
     * funnel neck); scale the raise with the divergence rate */
    if(diag->total_divergences>0){
        double tot=(double)diag->chains*diag->n_draws;
        double rate= tot>0? diag->total_divergences/tot : 0;
        double bump= rate>0.05?0.15 : rate>0.01?0.10 : 0.05;
        double ta=out->cfg.target_accept+bump;
        if(ta>0.99) ta=0.99;
        if(ta>out->cfg.target_accept){
            out->cfg.target_accept=ta; reasons|=BAYES_TUNE_RAISE_ACCEPT;
        }
    }
    /* treedepth saturation is an efficiency problem, not bias:
     * raise the cap rather than target_accept */
    if(diag->treedepth_frac>0.01&&out->cfg.max_treedepth<15){
        out->cfg.max_treedepth+=2; reasons|=BAYES_TUNE_RAISE_TREEDEPTH;
    }
    int clean = diag->max_rhat<=1.01 && diag->min_ess_bulk>=400 &&
                diag->total_divergences==0;
    if(!clean&&(diag->max_rhat>1.01||diag->min_ess_bulk<100)){
        int w=(int)(out->cfg.warmup*1.5);
        if(w>out->cfg.warmup){ out->cfg.warmup=w; reasons|=BAYES_TUNE_LONGER_WARMUP; }
    } else if(clean&&out->cfg.warmup>500){
        /* Rerun of the same model+data after a clean pilot: adaptation
         * demonstrably converges, so warmup can halve (floor 250 --
         * below that the mass-matrix windows are too short to trust).
         * Do NOT apply to a changed model/data. */
        int w=out->cfg.warmup/2; if(w<250) w=250;
        out->cfg.warmup=w; reasons|=BAYES_TUNE_SHORTER_WARMUP;
    }
    if(diag->min_ess_bulk<400&&diag->max_rhat<=1.01){
        /* converged but noisy: more draws, not more warmup */
        out->cfg.draws=(int)(out->cfg.draws*1.5);
        reasons|=BAYES_TUNE_MORE_DRAWS;
    }
    out->reasons=reasons;
    return 0;
}
