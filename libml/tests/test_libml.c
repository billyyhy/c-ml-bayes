#include "libml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int failures = 0;
#define CHECK(name, cond) do{ printf("%-48s %s\n", name, (cond)?"PASS":"FAIL"); if(!(cond)) failures++; }while(0)

/* Gradient check: MLP-ish graph with broadcast, matmul, tanh, CE loss.
 * Perturb W entries, compare analytic grad (param) vs finite diff. */
static double mlp_loss(const double *Wdata, const double *bdata,
                       const double *X, const int *y, int n){
    MlCtx *ctx = ml_ctx_new();
    int sx[2]={n,3}, sw[2]={3,4}, sb[2]={1,4};
    MlTensor *x = ml_tensor(ctx, X, sx, 2);
    MlTensor *W = ml_tensor(ctx, Wdata, sw, 2);
    MlTensor *b = ml_tensor(ctx, bdata, sb, 2);
    MlTensor *h = ml_tanh(ctx, ml_add(ctx, ml_matmul(ctx,x,W), b));
    /* second layer fixed identity-ish projection to 2 classes */
    double V[8]={0.5,-0.3,0.2,0.7,-0.1,0.4,0.6,-0.2};
    int sv[2]={4,2};
    MlTensor *logits = ml_matmul(ctx, h, ml_tensor(ctx,V,sv,2));
    MlTensor *loss = ml_softmax_cross_entropy(ctx, logits, y);
    double v = ml_scalar(loss);
    ml_ctx_free(ctx);
    return v;
}
static void test_grad(void){
    MlRng rng; ml_rng_seed(&rng, 3);
    int n=5; double X[15], W[12], b[4]; int y[5]={0,1,1,0,1};
    for(int i=0;i<15;i++) X[i]=ml_rng_normal(&rng);
    for(int i=0;i<12;i++) W[i]=ml_rng_normal(&rng)*0.5;
    for(int i=0;i<4;i++) b[i]=ml_rng_normal(&rng)*0.5;
    /* analytic grads via params */
    int sw[2]={3,4}, sb[2]={1,4};
    MlTensor *pW = ml_param(W,sw,2), *pb = ml_param(b,sb,2);
    MlCtx *ctx = ml_ctx_new();
    int sx[2]={n,3};
    MlTensor *x = ml_tensor(ctx,X,sx,2);
    MlTensor *h = ml_tanh(ctx, ml_add(ctx, ml_matmul(ctx,x,ml_use_param(ctx,pW)),
                                      ml_use_param(ctx,pb)));
    double V[8]={0.5,-0.3,0.2,0.7,-0.1,0.4,0.6,-0.2}; int sv[2]={4,2};
    MlTensor *loss = ml_softmax_cross_entropy(ctx,
        ml_matmul(ctx,h,ml_tensor(ctx,V,sv,2)), y);
    ml_backward(loss);
    extern double *ml_param_grad(MlTensor*);
    double *gW = ml_param_grad(pW), *gb = ml_param_grad(pb);
    double maxd=0;
    for(int i=0;i<12;i++){ double W2[12]; memcpy(W2,W,sizeof W);
        W2[i]+=1e-6; double fp=mlp_loss(W2,b,X,y,n);
        W2[i]-=2e-6; double fm=mlp_loss(W2,b,X,y,n);
        double d=fabs((fp-fm)/2e-6-gW[i]); if(d>maxd)maxd=d; }
    for(int i=0;i<4;i++){ double b2[4]; memcpy(b2,b,sizeof b);
        b2[i]+=1e-6; double fp=mlp_loss(W,b2,X,y,n);
        b2[i]-=2e-6; double fm=mlp_loss(W,b2,X,y,n);
        double d=fabs((fp-fm)/2e-6-gb[i]); if(d>maxd)maxd=d; }
    printf("  MLP grad max diff vs FD: %.3e\n", maxd);
    CHECK("autodiff gradient (matmul+broadcast+tanh+CE)", maxd<1e-6);
    ml_ctx_free(ctx); ml_param_free(pW); ml_param_free(pb);
}

/* XOR with MLP 2-8-2, Adam */
static void test_xor(void){
    double X[8]={0,0, 0,1, 1,0, 1,1}; int y[4]={0,1,1,0};
    MlRng rng; ml_rng_seed(&rng, 42);
    MlLinear l1 = ml_linear_new(2,8,&rng), l2 = ml_linear_new(8,2,&rng);
    MlTensor *params[4]={l1.W,l1.b,l2.W,l2.b};
    MlOptim *opt = ml_adam_new(params,4,0.05,0.9,0.999,1e-8);
    double lossv=0;
    for(int epoch=0;epoch<2000;epoch++){
        MlCtx *ctx=ml_ctx_new(); int sx[2]={4,2};
        MlTensor *h=ml_tanh(ctx, ml_linear_forward(ctx,&l1,ml_tensor(ctx,X,sx,2)));
        MlTensor *loss=ml_softmax_cross_entropy(ctx, ml_linear_forward(ctx,&l2,h), y);
        lossv=ml_scalar(loss);
        ml_optim_zero_grad(opt); ml_backward(loss); ml_optim_step(opt);
        ml_ctx_free(ctx);
    }
    /* predictions */
    MlCtx *ctx=ml_ctx_new(); int sx[2]={4,2};
    MlTensor *h=ml_tanh(ctx, ml_linear_forward(ctx,&l1,ml_tensor(ctx,X,sx,2)));
    MlTensor *logits=ml_linear_forward(ctx,&l2,h);
    const double *lg=ml_data(logits); int pred[4];
    for(int i=0;i<4;i++) pred[i]= lg[i*2+1]>lg[i*2] ? 1:0;
    double acc=ml_accuracy(y,pred,4);
    printf("  XOR final loss=%.4f acc=%.2f pred=%d%d%d%d\n",lossv,acc,pred[0],pred[1],pred[2],pred[3]);
    CHECK("XOR MLP learns (acc=1)", acc==1.0);
    CHECK("Adam converges (loss<0.05)", lossv<0.05);
    ml_ctx_free(ctx); ml_optim_free(opt); ml_linear_free(&l1); ml_linear_free(&l2);
}

/* SGD momentum on quadratic via MSE regression */
static void test_sgd(void){
    MlRng rng; ml_rng_seed(&rng, 9);
    int n=100; double *X=malloc(n*2*sizeof(double)), *y=malloc(n*sizeof(double));
    for(int i=0;i<n;i++){ X[i*2]=ml_rng_normal(&rng); X[i*2+1]=ml_rng_normal(&rng);
        y[i]=2*X[i*2]-3*X[i*2+1]+1; }
    MlLinear l=ml_linear_new(2,1,&rng);
    MlTensor *params[2]={l.W,l.b};
    MlOptim *opt=ml_sgd_new(params,2,0.05,0.9);
    double lossv=0;
    for(int epoch=0;epoch<500;epoch++){
        MlCtx *ctx=ml_ctx_new(); int sx[2]={n,2}, sy[2]={n,1};
        MlTensor *pred=ml_linear_forward(ctx,&l,ml_tensor(ctx,X,sx,2));
        MlTensor *loss=ml_mse_loss(ctx,pred,ml_tensor(ctx,y,sy,2));
        lossv=ml_scalar(loss);
        ml_optim_zero_grad(opt); ml_backward(loss); ml_optim_step(opt);
        ml_ctx_free(ctx);
    }
    printf("  SGD+momentum MSE=%.6f\n",lossv);
    CHECK("SGD momentum converges (MSE<1e-3)", lossv<1e-3);
    ml_optim_free(opt); ml_linear_free(&l); free(X); free(y);
}

static void test_classical(void){
    MlRng rng; ml_rng_seed(&rng, 123);
    int n=200,d=3;
    double *X=malloc(n*d*sizeof(double)), *y=malloc(n*sizeof(double));
    double true_coef[3]={2.0,-3.0,0.5};
    for(int i=0;i<n;i++){ double s=1.5;
        for(int j=0;j<d;j++){ X[i*d+j]=ml_rng_normal(&rng); s+=true_coef[j]*X[i*d+j]; }
        y[i]=s+0.01*ml_rng_normal(&rng); }
    double coef[3], inter;
    int rc=ml_linear_regression_fit(X,y,n,d,0.0,coef,&inter);
    printf("  OLS coef=%.3f,%.3f,%.3f intercept=%.3f (true 2,-3,0.5 / 1.5)\n",
           coef[0],coef[1],coef[2],inter);
    CHECK("linear regression recovers coefficients",
          rc==0 && fabs(coef[0]-2)<0.05 && fabs(coef[1]+3)<0.05 &&
          fabs(coef[2]-0.5)<0.05 && fabs(inter-1.5)<0.05);
    double *pred=malloc(n*sizeof(double));
    ml_linear_predict(X,n,d,coef,inter,pred);
    double r2=ml_r2(y,pred,n);
    printf("  R2=%.5f MSE=%.6f\n",r2,ml_mse(y,pred,n));
    CHECK("R2 > 0.999", r2>0.999);
    /* ridge shrinks */
    double coef_r[3], inter_r;
    ml_linear_regression_fit(X,y,n,d,1000.0,coef_r,&inter_r);
    printf("  Ridge(lambda=1000) coef=%.3f,%.3f,%.3f\n",coef_r[0],coef_r[1],coef_r[2]);
    CHECK("ridge shrinks coefficients", fabs(coef_r[0])<fabs(coef[0]));
    free(pred);

    /* logistic on separable-ish blobs + scaler + split */
    int n2=400; double *X2=malloc(n2*2*sizeof(double)); int *y2=malloc(n2*sizeof(int));
    for(int i=0;i<n2;i++){ int c=i%2; y2[i]=c;
        X2[i*2]=(c?2:-2)+ml_rng_normal(&rng);
        X2[i*2+1]=(c?1:-1)+ml_rng_normal(&rng); }
    int *tr=malloc(n2*sizeof(int)), *te=malloc(n2*sizeof(int)), ntr,nte;
    ml_train_test_split(n2,0.25,&rng,tr,&ntr,te,&nte);
    double *Xtr=malloc(ntr*2*sizeof(double)); int *ytr=malloc(ntr*sizeof(int));
    double *Xte=malloc(nte*2*sizeof(double)); int *yte=malloc(nte*sizeof(int));
    for(int i=0;i<ntr;i++){ memcpy(&Xtr[i*2],&X2[tr[i]*2],2*sizeof(double)); ytr[i]=y2[tr[i]]; }
    for(int i=0;i<nte;i++){ memcpy(&Xte[i*2],&X2[te[i]*2],2*sizeof(double)); yte[i]=y2[te[i]]; }
    MlScaler sc; ml_scaler_fit(&sc,Xtr,ntr,2);
    ml_scaler_transform(&sc,Xtr,ntr); ml_scaler_transform(&sc,Xte,nte);
    double lc[2], li;
    ml_logistic_regression_fit(Xtr,ytr,ntr,2,0.5,1000,0.001,lc,&li);
    double *proba=malloc(nte*sizeof(double));
    ml_logistic_predict_proba(Xte,nte,2,lc,li,proba);
    int *yp=malloc(nte*sizeof(int));
    for(int i=0;i<nte;i++) yp[i]=proba[i]>0.5;
    double acc=ml_accuracy(yte,yp,nte);
    int conf[4]; ml_confusion_matrix(yte,yp,nte,2,conf);
    printf("  logistic test acc=%.3f confusion=[[%d,%d],[%d,%d]]\n",
           acc,conf[0],conf[1],conf[2],conf[3]);
    CHECK("logistic accuracy > 0.95", acc>0.95);
    CHECK("confusion matrix sums to n_test", conf[0]+conf[1]+conf[2]+conf[3]==nte);
    ml_scaler_free(&sc);
    free(X);free(y);free(X2);free(y2);free(tr);free(te);
    free(Xtr);free(ytr);free(Xte);free(yte);free(proba);free(yp);
}

static void test_kmeans_pca(void){
    MlRng rng; ml_rng_seed(&rng, 77);
    int n=300; double *X=malloc(n*2*sizeof(double)); int *truth=malloc(n*sizeof(int));
    double centers[3][2]={{0,0},{10,0},{0,10}};
    for(int i=0;i<n;i++){ int c=i%3; truth[i]=c;
        X[i*2]=centers[c][0]+0.5*ml_rng_normal(&rng);
        X[i*2+1]=centers[c][1]+0.5*ml_rng_normal(&rng); }
    double cent[6]; int *labels=malloc(n*sizeof(int)); double inertia;
    for(int i=0;i<n;i++) labels[i]=-1;
    ml_kmeans(X,n,2,3,100,&rng,cent,labels,&inertia);
    /* purity: each cluster majority true label share */
    int correct=0;
    for(int c=0;c<3;c++){ int cnt[3]={0,0,0}, tot=0;
        for(int i=0;i<n;i++) if(labels[i]==c){ cnt[truth[i]]++; tot++; }
        int mx=cnt[0]; if(cnt[1]>mx)mx=cnt[1]; if(cnt[2]>mx)mx=cnt[2];
        correct+=mx; (void)tot; }
    double purity=(double)correct/n;
    printf("  kmeans purity=%.3f inertia=%.1f\n",purity,inertia);
    CHECK("kmeans clustering purity > 0.98", purity>0.98);

    /* PCA: data mostly along (1,1) direction */
    int n2=500; double *X2=malloc(n2*2*sizeof(double));
    for(int i=0;i<n2;i++){ double t=3*ml_rng_normal(&rng), e=0.1*ml_rng_normal(&rng);
        X2[i*2]=t+e; X2[i*2+1]=t-e; }
    double comp[4], ratio[2], mean[2];
    ml_pca(X2,n2,2,comp,ratio,mean);
    printf("  PCA explained ratio=%.4f,%.4f PC1=(%.3f,%.3f)\n",
           ratio[0],ratio[1],comp[0],comp[1]);
    CHECK("PCA first component explains >98%", ratio[0]>0.98);
    CHECK("PCA ratios sum to 1", fabs(ratio[0]+ratio[1]-1)<1e-9);
    free(X);free(truth);free(labels);free(X2);
}

int main(void){
    test_grad(); test_xor(); test_sgd(); test_classical(); test_kmeans_pca();
    printf(failures?"\n%d FAILURES\n":"\nALL LIBML TESTS PASS\n",failures);
    return failures?1:0;
}
