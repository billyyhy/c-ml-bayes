#include "bayes.h"
#include "bayes_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

void bayes_sbc_result_free(BayesSbcResult *r){
    if(!r) return;
    free(r->rank_frac); r->rank_frac=NULL;
}

/* Each rep is self-contained: its own RNG seeded from hash(seed, rep),
 * its own theta/draws buffers, and its rank-bin counts written to
 * rep_counts[rep*bins .. rep*bins+bins). Counts are merged in rep
 * order after the loop, so chi2/rank_frac are bitwise identical for
 * any thread count. Callbacks/ctx must be thread-safe when running
 * with n_threads != 1 (see header). */
int bayes_sbc_run_mt(int dim,int reps,int S,int bins,unsigned long long seed,
                     int n_threads,
                     BayesSbcPrior prior,BayesSbcSimulate simulate,BayesSbcFit fit,
                     void *ctx,BayesSbcResult *out){
    if(dim<=0||reps<=0||S<=0||bins<=0||!prior||!simulate||!fit||!out) return -1;
    long *rep_counts=calloc((size_t)reps*bins,sizeof(long));
    int *rep_rc=calloc(reps,sizeof(int));
    if(!rep_counts||!rep_rc){ free(rep_counts); free(rep_rc); return -1; }
    int nt=bayes_threads_default_parallel(n_threads,reps);
#pragma omp parallel for schedule(dynamic,1) num_threads(nt)
    for(int rep=0;rep<reps;rep++){
        BayesRng rng; bayes_rng_seed(&rng,bayes_seed_derive(seed,(unsigned long long)rep));
        double *theta=malloc(dim*sizeof(double));
        double *draws=malloc((size_t)S*dim*sizeof(double));
        if(!theta||!draws){ rep_rc[rep]=-1; free(theta); free(draws); continue; }
        prior(theta,dim,&rng,ctx);
        void *data=simulate(theta,dim,&rng,ctx);
        if(fit(data,dim,S,&rng,draws,ctx)!=0){
            rep_rc[rep]=-1; free(data); free(theta); free(draws); continue;
        }
        long *counts=rep_counts+(size_t)rep*bins;
        for(int j=0;j<dim;j++){
            int rank=0;
            for(int s=0;s<S;s++) if(draws[(size_t)s*dim+j]<theta[j]) rank++;
            int b=(int)((double)rank/(S+1)*bins); if(b>=bins)b=bins-1;
            counts[b]++;
        }
        free(data); free(theta); free(draws);
    }
    for(int rep=0;rep<reps;rep++)
        if(rep_rc[rep]!=0){ free(rep_counts); free(rep_rc); return -1; }
    long *counts=calloc(bins,sizeof(long));
    long total=0;
    for(int rep=0;rep<reps;rep++)
        for(int b=0;b<bins;b++){ counts[b]+=rep_counts[(size_t)rep*bins+b]; total+=rep_counts[(size_t)rep*bins+b]; }
    double expect=(double)total/bins, chi2=0;
    out->rank_frac=malloc(bins*sizeof(double));
    for(int b=0;b<bins;b++){ out->rank_frac[b]=(double)counts[b]/total;
        chi2+=(counts[b]-expect)*(counts[b]-expect)/expect; }
    out->chi2=chi2; out->df=bins-1; out->reps=reps; out->bins=bins;
    free(rep_counts); free(rep_rc); free(counts);
    return 0;
}

/* Sequential form. NOTE: per-rep seed splitting means results differ
 * from the old single-stream version for the same seed. */
int bayes_sbc_run(int dim,int reps,int S,int bins,unsigned long long seed,
                  BayesSbcPrior prior,BayesSbcSimulate simulate,BayesSbcFit fit,
                  void *ctx,BayesSbcResult *out){
    return bayes_sbc_run_mt(dim,reps,S,bins,seed,1,prior,simulate,fit,ctx,out);
}
