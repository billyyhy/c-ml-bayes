#include "libml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int failures = 0;
#define CHECK(name, cond) do{ printf("%-48s %s\n", name, (cond)?"PASS":"FAIL"); if(!(cond)) failures++; }while(0)

/* XOR quadrants: y = (x0>0) XOR (x1>0), tree must learn it */
static void test_tree_xor(void){
    int n=400; double *X=malloc(n*2*sizeof(double)); int *y=malloc(n*sizeof(int));
    MlRng rng; ml_rng_seed(&rng,1);
    for(int i=0;i<n;i++){
        X[i*2]=ml_rng_normal(&rng); X[i*2+1]=ml_rng_normal(&rng);
        y[i]=(X[i*2]>0)^(X[i*2+1]>0);
    }
    MlTreeConfig cfg={6,2,0,ML_CRITERION_GINI};
    MlTree *t=ml_tree_classifier_fit(X,y,n,2,2,&cfg,&rng);
    int *pred=malloc(n*sizeof(int));
    ml_tree_predict_class(t,X,n,pred);
    double acc=ml_accuracy(y,pred,n);
    printf("  XOR tree train acc=%.3f nodes=%d\n",acc,ml_tree_n_nodes(t));
    CHECK("decision tree XOR", acc>0.98);
    ml_tree_free(t); free(X); free(y); free(pred);
}

/* Circles: y=1 inside radius 1. Logistic (linear) must fail,
 * random forest must succeed. OOB close to test accuracy. */
typedef struct { double *X; int *y; int n,d; } CvCtx;
static double cv_forest_score(const int *tr,int ntr,const int *te,int nte,void *ctx){
    CvCtx *c=ctx;
    double *Xtr=malloc((size_t)ntr*c->d*sizeof(double));
    double *Xte=malloc((size_t)nte*c->d*sizeof(double));
    int *ytr=malloc(ntr*sizeof(int)), *yte=malloc(nte*sizeof(int));
    for(int i=0;i<ntr;i++){ memcpy(Xtr+i*c->d,c->X+tr[i]*c->d,c->d*sizeof(double)); ytr[i]=c->y[tr[i]]; }
    for(int i=0;i<nte;i++){ memcpy(Xte+i*c->d,c->X+te[i]*c->d,c->d*sizeof(double)); yte[i]=c->y[te[i]]; }
    MlRng rng; ml_rng_seed(&rng,99);
    MlForestConfig fc={100,-1,2,0,1,0};
    MlForest *f=ml_forest_classifier_fit(Xtr,ytr,ntr,c->d,2,&fc,&rng);
    int *pred=malloc(nte*sizeof(int));
    ml_forest_predict_class(f,Xte,nte,pred);
    double acc=ml_accuracy(yte,pred,nte);
    ml_forest_free(f); free(Xtr);free(Xte);free(ytr);free(yte);free(pred);
    return acc;
}
static void test_forest_circles(void){
    int n=800,d=4; /* 2 signal + 2 noise features */
    double *X=malloc((size_t)n*d*sizeof(double)); int *y=malloc(n*sizeof(int));
    MlRng rng; ml_rng_seed(&rng,7);
    for(int i=0;i<n;i++){
        double x0=ml_rng_normal(&rng), x1=ml_rng_normal(&rng);
        X[i*d]=x0; X[i*d+1]=x1;
        X[i*d+2]=ml_rng_normal(&rng); X[i*d+3]=ml_rng_normal(&rng);
        y[i]=(x0*x0+x1*x1<1.0);
    }
    int tr[800],te[800],ntr,nte;
    ml_train_test_split(n,0.3,&rng,tr,&ntr,te,&nte);
    double *Xtr=malloc((size_t)ntr*d*sizeof(double)),*Xte=malloc((size_t)nte*d*sizeof(double));
    int *ytr=malloc(ntr*sizeof(int)),*yte=malloc(nte*sizeof(int));
    for(int i=0;i<ntr;i++){memcpy(Xtr+i*d,X+tr[i]*d,d*sizeof(double));ytr[i]=y[tr[i]];}
    for(int i=0;i<nte;i++){memcpy(Xte+i*d,X+te[i]*d,d*sizeof(double));yte[i]=y[te[i]];}
    /* logistic baseline */
    double coef[4],inter;
    ml_logistic_regression_fit(Xtr,ytr,ntr,d,0.1,500,1e-4,coef,&inter);
    double *proba=malloc(nte*sizeof(double));
    ml_logistic_predict_proba(Xte,nte,d,coef,inter,proba);
    int *pred=malloc(nte*sizeof(int));
    for(int i=0;i<nte;i++) pred[i]=proba[i]>=0.5;
    double acc_log=ml_accuracy(yte,pred,nte);
    double auc_log=ml_roc_auc(yte,proba,nte);
    /* forest */
    MlForestConfig fc={200,-1,2,0,1,0};
    MlForest *f=ml_forest_classifier_fit(Xtr,ytr,ntr,d,2,&fc,&rng);
    ml_forest_predict_class(f,Xte,nte,pred);
    double acc_rf=ml_accuracy(yte,pred,nte);
    double *proba2=malloc((size_t)nte*2*sizeof(double));
    ml_forest_predict_proba(f,Xte,nte,proba2);
    double *p1=malloc(nte*sizeof(double));
    for(int i=0;i<nte;i++) p1[i]=proba2[i*2+1];
    double auc_rf=ml_roc_auc(yte,p1,nte);
    double oob=ml_forest_oob_score(f);
    printf("  circles: logistic acc=%.3f auc=%.3f | RF acc=%.3f auc=%.3f oob=%.3f\n",
           acc_log,auc_log,acc_rf,auc_rf,oob);
    CHECK("RF beats logistic on circles", acc_rf>acc_log+0.15 && acc_rf>0.90);
    CHECK("OOB close to test acc", fabs(oob-acc_rf)<0.08);
    /* CV */
    CvCtx ctx={X,y,n,d};
    int *fold=malloc(n*sizeof(int));
    ml_stratified_kfold(y,n,5,&rng,fold);
    double scores[5];
    double mean=ml_cross_val_score(n,fold,5,cv_forest_score,&ctx,scores);
    printf("  RF 5-fold CV: %.3f %.3f %.3f %.3f %.3f mean=%.3f\n",
           scores[0],scores[1],scores[2],scores[3],scores[4],mean);
    CHECK("CV score reasonable", mean>0.88 && mean<1.0);
    ml_forest_free(f);
    free(X);free(y);free(Xtr);free(Xte);free(ytr);free(yte);
    free(proba);free(proba2);free(p1);free(pred);free(fold);
}

/* GBM regression: y=sin(3x0)+x1^2+noise; GBM classifier circles */
static void test_gbm(void){
    int n=600,d=2;
    double *X=malloc((size_t)n*d*sizeof(double)),*y=malloc(n*sizeof(double));
    MlRng rng; ml_rng_seed(&rng,3);
    for(int i=0;i<n;i++){
        X[i*d]=ml_rng_uniform(&rng)*2-1; X[i*d+1]=ml_rng_uniform(&rng)*2-1;
        y[i]=sin(3*X[i*d])+X[i*d+1]*X[i*d+1]+0.1*ml_rng_normal(&rng);
    }
    int tr[600],te[600],ntr,nte;
    ml_train_test_split(n,0.3,&rng,tr,&ntr,te,&nte);
    double *Xtr=malloc((size_t)ntr*d*sizeof(double)),*Xte=malloc((size_t)nte*d*sizeof(double));
    double *ytr=malloc(ntr*sizeof(double)),*yte=malloc(nte*sizeof(double));
    for(int i=0;i<ntr;i++){memcpy(Xtr+i*d,X+tr[i]*d,d*sizeof(double));ytr[i]=y[tr[i]];}
    for(int i=0;i<nte;i++){memcpy(Xte+i*d,X+te[i]*d,d*sizeof(double));yte[i]=y[te[i]];}
    MlGbmConfig gc={300,0.08,3,5,0.8};
    MlGbm *g=ml_gbm_regressor_fit(Xtr,ytr,ntr,d,&gc,&rng);
    double *pred=malloc(nte*sizeof(double));
    ml_gbm_predict(g,Xte,nte,pred);
    double r2=ml_r2(yte,pred,nte);
    printf("  GBM regression test R2=%.4f\n",r2);
    CHECK("GBM regression R2", r2>0.90);
    ml_gbm_free(g);
    /* classifier */
    int *yc=malloc(n*sizeof(int));
    for(int i=0;i<n;i++) yc[i]=(X[i*d]*X[i*d]+X[i*d+1]*X[i*d+1]<0.5);
    int *ytrc=malloc(ntr*sizeof(int)),*ytec=malloc(nte*sizeof(int));
    for(int i=0;i<ntr;i++) ytrc[i]=yc[tr[i]];
    for(int i=0;i<nte;i++) ytec[i]=yc[te[i]];
    MlGbm *gc2=ml_gbm_classifier_fit(Xtr,ytrc,ntr,d,&gc,&rng);
    int *predc=malloc(nte*sizeof(int));
    ml_gbm_predict_class(gc2,Xte,nte,predc);
    double acc=ml_accuracy(ytec,predc,nte);
    double *pp=malloc(nte*sizeof(double));
    ml_gbm_predict_proba(gc2,Xte,nte,pp);
    printf("  GBM classifier acc=%.3f auc=%.3f logloss=%.3f\n",
           acc,ml_roc_auc(ytec,pp,nte),ml_log_loss(ytec,pp,nte));
    CHECK("GBM classifier circles", acc>0.92);
    ml_gbm_free(gc2);
    free(X);free(y);free(yc);free(Xtr);free(Xte);free(ytr);free(yte);
    free(ytrc);free(ytec);free(pred);free(predc);free(pp);
}

static void test_metrics(void){
    /* hand example: y=[0,0,1,1], scores=[0.1,0.4,0.35,0.8]
       pairs: pos vs neg wins: .35>.1, .35<.4, .8>.1, .8>.4 => 3/4 */
    int y[4]={0,0,1,1}; double s[4]={0.1,0.4,0.35,0.8};
    double auc=ml_roc_auc(y,s,4);
    printf("  AUC hand=%.4f (expect 0.75)\n",auc);
    CHECK("ROC-AUC hand example", fabs(auc-0.75)<1e-12);
    double s2[4]={0.1,0.2,0.8,0.9};
    CHECK("ROC-AUC perfect=1", fabs(ml_roc_auc(y,s2,4)-1.0)<1e-12);
    double s3[4]={0.5,0.5,0.5,0.5};
    CHECK("ROC-AUC all ties=0.5", fabs(ml_roc_auc(y,s3,4)-0.5)<1e-12);
    /* random scores ~0.5 */
    int n=2000; int *yr=malloc(n*sizeof(int)); double *sr=malloc(n*sizeof(double));
    MlRng rng; ml_rng_seed(&rng,5);
    for(int i=0;i<n;i++){ yr[i]=i%2; sr[i]=ml_rng_uniform(&rng); }
    double aucr=ml_roc_auc(yr,sr,n);
    printf("  AUC random=%.3f\n",aucr);
    CHECK("ROC-AUC random ~0.5", fabs(aucr-0.5)<0.05);
    free(yr);free(sr);
    /* precision/recall/F1 hand: tp=2,fp=1,fn=1 => P=R=F1=2/3 */
    int yt[6]={1,1,1,0,0,0}, yp[6]={1,1,0,1,0,0};
    CHECK("precision/recall/F1 hand",
          fabs(ml_precision(yt,yp,6,1)-2.0/3)<1e-12 &&
          fabs(ml_recall(yt,yp,6,1)-2.0/3)<1e-12 &&
          fabs(ml_f1(yt,yp,6,1)-2.0/3)<1e-12);
    /* log loss hand: -mean(log .9, log .9) */
    int yl[2]={1,0}; double pl[2]={0.9,0.1};
    CHECK("log loss hand", fabs(ml_log_loss(yl,pl,2)+log(0.9))<1e-12);
    /* stratified fold balance */
    int n2=100; int *y2=malloc(n2*sizeof(int)),*fold=malloc(n2*sizeof(int));
    for(int i=0;i<n2;i++) y2[i]=i<70?0:1;
    ml_stratified_kfold(y2,n2,5,&rng,fold);
    int ok=1;
    for(int f=0;f<5;f++){ int c1=0,tot=0;
        for(int i=0;i<n2;i++) if(fold[i]==f){tot++;c1+=y2[i];}
        if(tot!=20||c1!=6) ok=0;
    }
    CHECK("stratified fold balance", ok);
    free(y2);free(fold);
}

/* RF regressor sanity */
static void test_forest_regressor(void){
    int n=500,d=3;
    double *X=malloc((size_t)n*d*sizeof(double)),*y=malloc(n*sizeof(double));
    MlRng rng; ml_rng_seed(&rng,9);
    for(int i=0;i<n;i++){
        for(int j=0;j<d;j++) X[i*d+j]=ml_rng_normal(&rng);
        y[i]=X[i*d]*X[i*d]+sin(2*X[i*d+1])+0.1*ml_rng_normal(&rng);
    }
    MlForestConfig fc={100,-1,2,0,1,0};
    MlForest *f=ml_forest_regressor_fit(X,y,n,d,&fc,&rng);
    double *pred=malloc(n*sizeof(double));
    ml_forest_predict(f,X,n,pred);
    double r2=ml_r2(y,pred,n);
    printf("  RF regressor train R2=%.4f\n",r2);
    CHECK("RF regressor", r2>0.85);
    ml_forest_free(f); free(X);free(y);free(pred);
}

int main(void){
    test_tree_xor(); test_forest_circles(); test_gbm();
    test_metrics(); test_forest_regressor();
    printf(failures?"\n%d FAILURES\n":"\nALL PHASE B TESTS PASS\n",failures);
    return failures?1:0;
}
