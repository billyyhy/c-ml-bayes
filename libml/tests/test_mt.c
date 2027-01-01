/* Multithreading determinism: random forest (classifier +
 * regressor) and cross-validation must give bitwise-identical
 * results for 1 vs 4 threads (and the <=0 "all cores" default).
 * Also sanity: parallel forest still learns, CV scores sane. */
#include "libml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int failures = 0;
#define CHECK(name, cond) do{ printf("%-52s %s\n", name, (cond)?"PASS":"FAIL"); if(!(cond)) failures++; }while(0)

static int bitwise_eq(const double *a, const double *b, size_t n){
    return memcmp(a, b, n*sizeof(double)) == 0;
}

static void test_forest_classifier(void){
    int n=1500, d=6, classes=3;
    double *X=malloc((size_t)n*d*sizeof(double));
    int *y=malloc(n*sizeof(int));
    MlRng rng; ml_rng_seed(&rng, 42);
    for(int i=0;i<n;i++){
        y[i]=i%classes;
        for(int j=0;j<d;j++)
            X[i*d+j]=ml_rng_normal(&rng) + (j==y[i] ? 1.5 : 0.0);
    }
    double *proba[3]; int *pred[3]; double oob[3];
    int threads[3]={1,4,0}; /* 0 = all cores default */
    for(int t=0;t<3;t++){
        MlForestConfig fc={60,-1,2,0,1,threads[t]};
        MlRng frng; ml_rng_seed(&frng, 1234);
        MlForest *f=ml_forest_classifier_fit(X,y,n,d,classes,&fc,&frng);
        proba[t]=malloc((size_t)n*classes*sizeof(double));
        pred[t]=malloc(n*sizeof(int));
        ml_forest_predict_proba(f,X,n,proba[t]);
        ml_forest_predict_class(f,X,n,pred[t]);
        oob[t]=ml_forest_oob_score(f);
        ml_forest_free(f);
    }
    printf("  RF clf oob=%.6f acc=%.3f\n", oob[0], ml_accuracy(y,pred[0],n));
    CHECK("RF clf proba bitwise 1 vs 4 threads",
          bitwise_eq(proba[0],proba[1],(size_t)n*classes));
    CHECK("RF clf proba bitwise 1 vs all-cores default",
          bitwise_eq(proba[0],proba[2],(size_t)n*classes));
    CHECK("RF clf predictions identical 1 vs 4",
          memcmp(pred[0],pred[1],n*sizeof(int))==0);
    CHECK("RF clf OOB bitwise identical 1 vs 4 vs default",
          memcmp(&oob[0],&oob[1],sizeof(double))==0 &&
          memcmp(&oob[0],&oob[2],sizeof(double))==0);
    CHECK("RF clf OOB sane", oob[0]>0.7 && oob[0]<=1.0);
    /* old positional init (5 fields) zero-fills n_threads -> default */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
    MlForestConfig fc_old={60,-1,2,0,1}; /* deliberately old-style */
#pragma GCC diagnostic pop
    MlRng frng; ml_rng_seed(&frng, 1234);
    MlForest *f=ml_forest_classifier_fit(X,y,n,d,classes,&fc_old,&frng);
    double *p_old=malloc((size_t)n*classes*sizeof(double));
    ml_forest_predict_proba(f,X,n,p_old);
    CHECK("RF clf old positional init == default threads",
          bitwise_eq(p_old,proba[2],(size_t)n*classes));
    ml_forest_free(f); free(p_old);
    for(int t=0;t<3;t++){ free(proba[t]); free(pred[t]); }
    free(X); free(y);
}

static void test_forest_regressor(void){
    int n=1200, d=5;
    double *X=malloc((size_t)n*d*sizeof(double));
    double *y=malloc(n*sizeof(double));
    MlRng rng; ml_rng_seed(&rng, 7);
    for(int i=0;i<n;i++){
        for(int j=0;j<d;j++) X[i*d+j]=ml_rng_normal(&rng);
        y[i]=sin(2*X[i*d]) + X[i*d+1]*X[i*d+2] + 0.1*ml_rng_normal(&rng);
    }
    double *pred[2]; double oob[2];
    int threads[2]={1,4};
    for(int t=0;t<2;t++){
        MlForestConfig fc={80,-1,2,0,1,threads[t]};
        MlRng frng; ml_rng_seed(&frng, 999);
        MlForest *f=ml_forest_regressor_fit(X,y,n,d,&fc,&frng);
        pred[t]=malloc(n*sizeof(double));
        ml_forest_predict(f,X,n,pred[t]);
        oob[t]=ml_forest_oob_score(f);
        ml_forest_free(f);
    }
    printf("  RF reg train R2=%.3f oob=%.1f (unavailable=-1)\n",
           ml_r2(y,pred[0],n), oob[0]);
    CHECK("RF reg predictions bitwise 1 vs 4 threads",
          bitwise_eq(pred[0],pred[1],n));
    CHECK("RF reg OOB identical 1 vs 4", oob[0]==oob[1]);
    CHECK("RF reg fits signal", ml_r2(y,pred[0],n)>0.8);
    free(pred[0]); free(pred[1]); free(X); free(y);
}

/* CV score_fn: thread-safe by construction -- all state local,
 * per-fold rng seeded from the fold's first test index, inner
 * forest single-threaded (no nested parallelism). */
typedef struct { const double *X; const int *y; int d; } CvCtx;
static double cv_score(const int *tr,int ntr,const int *te,int nte,void *ctx_){
    CvCtx *c=ctx_;
    double *Xtr=malloc((size_t)ntr*c->d*sizeof(double));
    double *Xte=malloc((size_t)nte*c->d*sizeof(double));
    int *ytr=malloc(ntr*sizeof(int)), *yte=malloc(nte*sizeof(int));
    for(int i=0;i<ntr;i++){ memcpy(Xtr+i*c->d,c->X+tr[i]*c->d,c->d*sizeof(double)); ytr[i]=c->y[tr[i]]; }
    for(int i=0;i<nte;i++){ memcpy(Xte+i*c->d,c->X+te[i]*c->d,c->d*sizeof(double)); yte[i]=c->y[te[i]]; }
    MlRng rng; ml_rng_seed(&rng, 5000 + (unsigned long long)te[0]);
    MlForestConfig fc={40,-1,2,0,1,1};
    MlForest *f=ml_forest_classifier_fit(Xtr,ytr,ntr,c->d,2,&fc,&rng);
    int *pred=malloc(nte*sizeof(int));
    ml_forest_predict_class(f,Xte,nte,pred);
    double acc=ml_accuracy(yte,pred,nte);
    ml_forest_free(f); free(Xtr);free(Xte);free(ytr);free(yte);free(pred);
    return acc;
}
static void test_cv_mt(void){
    int n=800, d=4, k=8;
    double *X=malloc((size_t)n*d*sizeof(double));
    int *y=malloc(n*sizeof(int));
    MlRng rng; ml_rng_seed(&rng, 11);
    for(int i=0;i<n;i++){
        double x0=ml_rng_normal(&rng), x1=ml_rng_normal(&rng);
        X[i*d]=x0; X[i*d+1]=x1;
        X[i*d+2]=ml_rng_normal(&rng); X[i*d+3]=ml_rng_normal(&rng);
        y[i]=(x0*x0+x1*x1<1.0);
    }
    int *fold=malloc(n*sizeof(int));
    ml_stratified_kfold(y,n,k,&rng,fold);
    CvCtx ctx={X,y,d};
    double s_seq[8], s_mt[8], s_all[8];
    double m_seq=ml_cross_val_score(n,fold,k,cv_score,&ctx,s_seq);
    double m_mt =ml_cross_val_score_mt(n,fold,k,cv_score,&ctx,s_mt,4);
    double m_all=ml_cross_val_score_mt(n,fold,k,cv_score,&ctx,s_all,0);
    printf("  CV k=%d mean=%.6f scores:", k, m_seq);
    for(int f=0;f<k;f++) printf(" %.3f", s_seq[f]);
    printf("\n");
    CHECK("CV scores bitwise seq vs 4 threads",
          bitwise_eq(s_seq,s_mt,k));
    CHECK("CV scores bitwise seq vs all-cores",
          bitwise_eq(s_seq,s_all,k));
    CHECK("CV mean bitwise identical",
          memcmp(&m_seq,&m_mt,sizeof(double))==0 &&
          memcmp(&m_seq,&m_all,sizeof(double))==0);
    CHECK("CV mean sane", m_seq>0.85 && m_seq<1.0);
    /* scores_out NULL path */
    double m_null=ml_cross_val_score_mt(n,fold,k,cv_score,&ctx,NULL,4);
    CHECK("CV mt NULL scores_out same mean",
          memcmp(&m_seq,&m_null,sizeof(double))==0);
    free(X); free(y); free(fold);
}

int main(void){
    test_forest_classifier();
    test_forest_regressor();
    test_cv_mt();
    printf(failures ? "test_mt: %d FAILURES\n" : "test_mt: ALL PASS\n", failures);
    return failures ? 1 : 0;
}
