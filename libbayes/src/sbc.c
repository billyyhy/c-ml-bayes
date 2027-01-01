#include "bayes.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

void bayes_sbc_result_free(BayesSbcResult *r){
    if(!r) return; free(r->rank_frac); r->rank_frac=NULL;
}
int bayes_sbc_run(int dim,int reps,int S,int bins,unsigned long long seed,
                  BayesSbcPrior prior,BayesSbcSimulate simulate,BayesSbcFit fit,
                  void *ctx,BayesSbcResult *out){
    BayesRng rng; bayes_rng_seed(&rng,seed);
    double *theta=malloc(dim*sizeof(double));
    double *draws=malloc((size_t)S*dim*sizeof(double));
    long *counts=calloc(bins,sizeof(long));
    long total=0;
    for(int rep=0;rep<reps;rep++){
        prior(theta,dim,&rng,ctx);
        void *data=simulate(theta,dim,&rng,ctx);
        if(fit(data,dim,S,&rng,draws,ctx)!=0){ free(theta);free(draws);free(counts); return -1; }
        for(int j=0;j<dim;j++){
            int rank=0;
            for(int s=0;s<S;s++) if(draws[(size_t)s*dim+j]<theta[j]) rank++;
            int b=(int)((double)rank/(S+1)*bins); if(b>=bins)b=bins-1;
            counts[b]++; total++;
        }
        free(data);
    }
    double expect=(double)total/bins, chi2=0;
    out->rank_frac=malloc(bins*sizeof(double));
    for(int b=0;b<bins;b++){ out->rank_frac[b]=(double)counts[b]/total;
        chi2+=(counts[b]-expect)*(counts[b]-expect)/expect; }
    out->chi2=chi2; out->df=bins-1; out->reps=reps; out->bins=bins;
    free(theta);free(draws);free(counts);
    return 0;
}
