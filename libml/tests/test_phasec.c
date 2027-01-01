#include "libml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int failures=0;
#define CHECK(name,cond) do{printf("%-46s %s\n",name,(cond)?"PASS":"FAIL");if(!(cond))failures++;}while(0)

/* gradient check helper: loss = sum(op_output * w), perturb param data */
typedef MlTensor *(*BuildFn)(MlCtx*,void*);
static double scalar_loss(BuildFn build,void *ctx,const double *w,int wn){
    MlCtx *c=ml_ctx_new();
    MlTensor *out=build(c,ctx);
    int shape[4]; int nd=0;
    /* flatten out, weight same numel */
    int fs[2]={1,ml_numel(out)};
    MlTensor *flat=ml_reshape(c,out,fs,2);
    int ws[2]={1,wn};
    MlTensor *wt=ml_tensor(c,w,ws,2);
    MlTensor *loss=ml_sum(c,ml_mul(c,flat,wt));
    double v=ml_scalar(loss);
    ml_ctx_free(c); (void)shape;(void)nd;
    return v;
}
static double grad_check(BuildFn build,void *ctx,MlTensor *param,
                         const double *w,int wn){
    /* analytic */
    ml_zero_grad(param);
    MlCtx *c=ml_ctx_new();
    MlTensor *out=build(c,ctx);
    int fs[2]={1,ml_numel(out)};
    MlTensor *flat=ml_reshape(c,out,fs,2);
    int ws[2]={1,wn};
    MlTensor *wt=ml_tensor(c,w,ws,2);
    MlTensor *loss=ml_sum(c,ml_mul(c,flat,wt));
    ml_backward(loss);
    ml_ctx_free(c);
    extern double *ml_param_grad(MlTensor*);
    extern double *ml_param_data(MlTensor*);
    double *g=ml_param_grad(param), *data=ml_param_data(param);
    double maxd=0;
    int n=ml_numel(param);
    for(int i=0;i<n;i++){
        double orig=data[i];
        data[i]=orig+1e-6; double fp=scalar_loss(build,ctx,w,wn);
        data[i]=orig-1e-6; double fm=scalar_loss(build,ctx,w,wn);
        data[i]=orig;
        double d=fabs((fp-fm)/2e-6-g[i]);
        if(d>maxd)maxd=d;
    }
    return maxd;
}

/* conv grad check */
typedef struct { MlTensor *x,*W,*b; } ConvCtx;
static MlTensor *build_conv(MlCtx *c,void *v){
    ConvCtx *k=v;
    return ml_conv2d(c,k->x,ml_use_param(c,k->W),ml_use_param(c,k->b),1,1);
}
typedef struct { MlTensor *W; int idx[5]; } EmbCtx;
static MlTensor *build_emb(MlCtx *c,void *v){
    EmbCtx *k=v; return ml_embedding(c,ml_use_param(c,k->W),k->idx,5);
}
typedef struct { MlTensor *x,*gamma,*beta; } LnCtx;
static MlTensor *build_ln(MlCtx *c,void *v){
    LnCtx *k=v;
    return ml_layernorm(c,k->x,ml_use_param(c,k->gamma),ml_use_param(c,k->beta),1e-5);
}
typedef struct { MlTensor *Q,*K,*V; } AttCtx;
static MlTensor *build_att(MlCtx *c,void *v){
    AttCtx *k=v; return ml_attention(c,k->Q,k->K,k->V,1);
}
static MlTensor *rand_param(MlRng *rng,const int *shape,int ndim,double scale){
    int n=1; for(int i=0;i<ndim;i++)n*=shape[i];
    double *d=malloc(n*sizeof(double));
    for(int i=0;i<n;i++)d[i]=ml_rng_normal(rng)*scale;
    MlTensor *p=ml_param(d,shape,ndim); free(d); return p;
}
static MlTensor *rand_leaf(MlCtx *c,MlRng *rng,const int *shape,int ndim,double scale){
    int n=1; for(int i=0;i<ndim;i++)n*=shape[i];
    double *d=malloc(n*sizeof(double));
    for(int i=0;i<n;i++)d[i]=ml_rng_normal(rng)*scale;
    MlTensor *t=ml_tensor(c,d,shape,ndim); free(d); return t;
}
static void test_grads(void){
    MlRng rng; ml_rng_seed(&rng,42);
    /* conv: x(2,2,4,4) W(3,2,3,3) b(1,3,1,1) pad1 -> (2,3,4,4)=96 */
    {
        MlCtx *c=ml_ctx_new();
        int xs[4]={2,2,4,4}, ws[4]={3,2,3,3}, bs[4]={1,3,1,1};
        ConvCtx k; k.x=rand_leaf(c,&rng,xs,4,0.5);
        k.W=rand_param(&rng,ws,4,0.5); k.b=rand_param(&rng,bs,4,0.1);
        double w[96]; for(int i=0;i<96;i++)w[i]=ml_rng_normal(&rng);
        double d1=grad_check(build_conv,&k,k.W,w,96);
        double d2=grad_check(build_conv,&k,k.b,w,96);
        printf("  conv grad max diff W=%.3e b=%.3e\n",d1,d2);
        CHECK("conv2d gradient",d1<1e-7&&d2<1e-7);
        ml_ctx_free(c); ml_param_free(k.W); ml_param_free(k.b);
    }
    /* embedding sparse grad: vocab10 dim4, idx with repeats */
    {
        int ws[2]={10,4};
        EmbCtx k; k.W=rand_param(&rng,ws,2,0.5);
        int idx[5]={3,1,3,7,3}; memcpy(k.idx,idx,sizeof idx);
        double w[20]; for(int i=0;i<20;i++)w[i]=ml_rng_normal(&rng);
        double d=grad_check(build_emb,&k,k.W,w,20);
        printf("  embedding grad max diff=%.3e\n",d);
        CHECK("embedding sparse gradient",d<1e-7);
        ml_param_free(k.W);
    }
    /* layernorm */
    {
        MlCtx *c=ml_ctx_new();
        int xs[3]={2,3,5}, gs[2]={1,5};
        LnCtx k; k.x=rand_leaf(c,&rng,xs,3,1.0);
        k.gamma=rand_param(&rng,gs,2,0.3); k.beta=rand_param(&rng,gs,2,0.3);
        /* shift gamma away from 0 */
        extern double *ml_param_data(MlTensor*);
        for(int i=0;i<5;i++) ml_param_data(k.gamma)[i]+=1.0;
        double w[30]; for(int i=0;i<30;i++)w[i]=ml_rng_normal(&rng);
        double d1=grad_check(build_ln,&k,k.gamma,w,30);
        double d2=grad_check(build_ln,&k,k.beta,w,30);
        printf("  layernorm grad max diff gamma=%.3e beta=%.3e\n",d1,d2);
        CHECK("layernorm gradient",d1<1e-7&&d2<1e-7);
        ml_ctx_free(c); ml_param_free(k.gamma); ml_param_free(k.beta);
    }
    /* attention causal: grad wrt Q param (Q as param leaf via use_param) */
    {
        MlCtx *c=ml_ctx_new();
        int qs[3]={2,4,3};
        AttCtx k;
        MlTensor *Qp=rand_param(&rng,qs,3,0.5);
        k.Q=ml_use_param(c,Qp);
        k.K=rand_leaf(c,&rng,qs,3,0.5);
        k.V=rand_leaf(c,&rng,qs,3,0.5);
        double w[24]; for(int i=0;i<24;i++)w[i]=ml_rng_normal(&rng);
        /* rebuild Q leaf each time is inside build via k.Q fixed leaf:
           grad_check perturbs Qp but k.Q data copied at creation.
           Instead check via fresh leaves: use param-as-input trick below. */
        (void)w;
        /* direct analytic vs FD on Qp by rebuilding context per eval */
        ml_zero_grad(Qp);
        {
            MlCtx *c2=ml_ctx_new();
            AttCtx k2; k2.Q=ml_use_param(c2,Qp);
            k2.K=ml_tensor(c2,ml_data(k.K),qs,3);
            k2.V=ml_tensor(c2,ml_data(k.V),qs,3);
            MlTensor *out=build_att(c2,&k2);
            int fs[2]={1,24}; MlTensor *flat=ml_reshape(c2,out,fs,2);
            int ws2[2]={1,24}; MlTensor *wt=ml_tensor(c2,w,ws2,2);
            MlTensor *loss=ml_sum(c2,ml_mul(c2,flat,wt));
            ml_backward(loss); ml_ctx_free(c2);
        }
        extern double *ml_param_grad(MlTensor*);
        extern double *ml_param_data(MlTensor*);
        double *g=ml_param_grad(Qp), *data=ml_param_data(Qp);
        double maxd=0;
        for(int i=0;i<24;i++){
            double orig=data[i]; double fp,fm;
            for(int s=0;s<2;s++){
                data[i]=orig+(s? -1e-6:1e-6);
                MlCtx *c2=ml_ctx_new();
                AttCtx k2; k2.Q=ml_use_param(c2,Qp);
                k2.K=ml_tensor(c2,ml_data(k.K),qs,3);
                k2.V=ml_tensor(c2,ml_data(k.V),qs,3);
                double v=scalar_loss(build_att,&k2,w,24);
                if(s)fm=v;else fp=v;
                ml_ctx_free(c2);
            }
            data[i]=orig;
            double d=fabs((fp-fm)/2e-6-g[i]); if(d>maxd)maxd=d;
        }
        printf("  attention(causal) grad max diff=%.3e\n",maxd);
        CHECK("attention gradient",maxd<1e-7);
        ml_ctx_free(c); ml_param_free(Qp);
    }
}

/* CNN on 8x8 shapes: horizontal bar / vertical bar / diagonal */
static void gen_shapes(MlRng *rng,int n,double *X,int *y){
    for(int i=0;i<n;i++){
        int cls=i%3; y[i]=cls;
        double *img=&X[i*64];
        for(int j=0;j<64;j++) img[j]=ml_rng_normal(rng)*0.1;
        int pos=1+ml_rng_int(rng,6);
        if(cls==0){ for(int c=0;c<8;c++) img[pos*8+c]+=1.0; }
        else if(cls==1){ for(int r=0;r<8;r++) img[r*8+pos]+=1.0; }
        else { for(int d=0;d<8;d++) img[d*8+d]+=1.0; }
    }
}
static void test_cnn(void){
    MlRng rng; ml_rng_seed(&rng,7);
    int ntr=600,nte=300;
    double *Xtr=malloc(ntr*64*sizeof(double)),*Xte=malloc(nte*64*sizeof(double));
    int *ytr=malloc(ntr*sizeof(int)),*yte=malloc(nte*sizeof(int));
    gen_shapes(&rng,ntr,Xtr,ytr); gen_shapes(&rng,nte,Xte,yte);
    MlConv2d conv=ml_conv2d_new(1,8,3,3,1,1,&rng);
    MlLinear fc=ml_linear_new(8*4*4,3,&rng);
    MlTensor *params[4]={conv.W,conv.b,fc.W,fc.b};
    MlOptim *opt=ml_adam_new(params,4,0.005,0.9,0.999,1e-8);
    int bs=60;
    double first_loss=0,last_loss=0;
    for(int epoch=0;epoch<30;epoch++){
        double tot=0;
        for(int start=0;start<ntr;start+=bs){
            MlCtx *c=ml_ctx_new();
            int xs[4]={bs,1,8,8};
            MlTensor *x=ml_tensor(c,&Xtr[start*64],xs,4);
            MlTensor *h=ml_relu(c,ml_conv2d_forward(c,&conv,x));
            h=ml_maxpool2d(c,h,2,2);              /* 8x4x4 */
            h=ml_flatten(c,h);
            MlTensor *logits=ml_linear_forward(c,&fc,h);
            MlTensor *loss=ml_softmax_cross_entropy(c,logits,&ytr[start]);
            tot+=ml_scalar(loss);
            ml_optim_zero_grad(opt); ml_backward(loss); ml_optim_step(opt);
            ml_ctx_free(c);
        }
        if(epoch==0)first_loss=tot/(ntr/bs);
        last_loss=tot/(ntr/bs);
    }
    /* eval */
    int correct=0;
    {
        MlCtx *c=ml_ctx_new();
        int xs[4]={nte,1,8,8};
        MlTensor *x=ml_tensor(c,Xte,xs,4);
        MlTensor *h=ml_relu(c,ml_conv2d_forward(c,&conv,x));
        h=ml_maxpool2d(c,h,2,2); h=ml_flatten(c,h);
        MlTensor *logits=ml_linear_forward(c,&fc,h);
        const double *d=ml_data(logits);
        for(int i=0;i<nte;i++){
            int pred=0; for(int j=1;j<3;j++) if(d[i*3+j]>d[i*3+pred])pred=j;
            if(pred==yte[i])correct++;
        }
        ml_ctx_free(c);
    }
    double acc=(double)correct/nte;
    printf("  CNN loss %.3f -> %.3f, test acc=%.3f\n",first_loss,last_loss,acc);
    CHECK("CNN shape classification acc>0.9",acc>0.9);
    ml_optim_free(opt); ml_conv2d_free(&conv); ml_linear_free(&fc);
    free(Xtr);free(Xte);free(ytr);free(yte);
}

/* Tiny transformer: next-token on repeating pattern sequences.
 * Vocab 8, sequence generated by x_{t+1}=(x_t+step)%8 with per-seq step
 * in {1,2,3} - model must use context to infer step. */
static void test_transformer(void){
    MlRng rng; ml_rng_seed(&rng,99);
    int vocab=8,T=8,dim=32,nseq=256;
    int *seq=malloc(nseq*T*sizeof(int));
    for(int i=0;i<nseq;i++){
        int step=1+ml_rng_int(&rng,3), cur=ml_rng_int(&rng,vocab);
        for(int t=0;t<T;t++){ seq[i*T+t]=cur; cur=(cur+step)%vocab; }
    }
    MlEmbedding emb=ml_embedding_new(vocab,dim,&rng);
    MlMha mha=ml_mha_new(dim,4,1,&rng);
    MlLayerNorm ln=ml_layernorm_new(dim);
    MlLinear head=ml_linear_new(dim,vocab,&rng);
    MlTensor *params[11]={emb.W,mha.Wq.W,mha.Wq.b,mha.Wk.W,mha.Wk.b,
                          mha.Wv.W,mha.Wv.b,mha.Wo.W,mha.Wo.b,head.W,head.b};
    MlOptim *opt=ml_adam_new(params,11,0.005,0.9,0.999,1e-8);
    double first=0,last=0;
    int bs=64;
    for(int epoch=0;epoch<60;epoch++){
        double tot=0; int nb=0;
        for(int start=0;start<nseq;start+=bs){
            MlCtx *c=ml_ctx_new();
            MlTensor *e=ml_embedding_forward(c,&emb,&seq[start*T],bs*T);
            int shape3[3]={bs,T,dim};
            e=ml_reshape(c,e,shape3,3);
            e=ml_add_positional_encoding(c,e);
            MlTensor *h=ml_mha_forward(c,&mha,e);
            h=ml_add(c,e,h);                       /* residual */
            h=ml_layernorm_forward(c,&ln,h);
            int shape2[2]={bs*T,dim};
            h=ml_reshape(c,h,shape2,2);
            MlTensor *logits=ml_linear_forward(c,&head,h);
            /* targets: next token; last position target = itself (ignored-ish) */
            int *tgt=malloc(bs*T*sizeof(int));
            for(int i=0;i<bs;i++) for(int t=0;t<T;t++)
                tgt[i*T+t]=seq[(start+i)*T+(t+1<T?t+1:t)];
            MlTensor *loss=ml_softmax_cross_entropy(c,logits,tgt);
            tot+=ml_scalar(loss); nb++;
            ml_optim_zero_grad(opt); ml_backward(loss); ml_optim_step(opt);
            free(tgt); ml_ctx_free(c);
        }
        if(epoch==0)first=tot/nb;
        last=tot/nb;
    }
    printf("  transformer next-token loss %.3f -> %.3f (random=%.3f)\n",
           first,last,log(8.0));
    CHECK("transformer loss drops below 0.5",last<0.5);
    ml_optim_free(opt); ml_embedding_free(&emb); ml_mha_free(&mha);
    ml_layernorm_free(&ln); ml_linear_free(&head); free(seq);
}

static void test_dropout_bn(void){
    MlRng rng; ml_rng_seed(&rng,5);
    int xs[2]={4,8};
    double data[32]; for(int i=0;i<32;i++)data[i]=ml_rng_normal(&rng);
    /* dropout eval deterministic + identity */
    MlDropout drop=ml_dropout_new(0.5,123);
    drop.training=0;
    double out1[32],out2[32];
    for(int rep=0;rep<2;rep++){
        MlCtx *c=ml_ctx_new();
        MlTensor *x=ml_tensor(c,data,xs,2);
        MlTensor *y=ml_dropout_forward(c,&drop,x);
        memcpy(rep?out2:out1,ml_data(y),sizeof data);
        ml_ctx_free(c);
    }
    int same=memcmp(out1,out2,sizeof data)==0;
    int identity=memcmp(out1,data,sizeof data)==0;
    CHECK("dropout eval deterministic identity",same&&identity);
    /* dropout train: same seed -> same mask; some zeros; scale check */
    MlDropout d1=ml_dropout_new(0.5,777), d2=ml_dropout_new(0.5,777);
    double o1[32],o2[32];
    MlDropout *ds[2]={&d1,&d2};
    for(int rep=0;rep<2;rep++){
        MlCtx *c=ml_ctx_new();
        MlTensor *x=ml_tensor(c,data,xs,2);
        MlTensor *y=ml_dropout_forward(c,ds[rep],x);
        memcpy(rep?o2:o1,ml_data(y),sizeof data);
        ml_ctx_free(c);
    }
    int zeros=0; for(int i=0;i<32;i++) if(o1[i]==0)zeros++;
    printf("  dropout train zeros=%d/32 same-seed identical=%d\n",
           zeros,memcmp(o1,o2,sizeof data)==0);
    CHECK("dropout train seed reproducible",memcmp(o1,o2,sizeof data)==0&&zeros>0&&zeros<32);
    /* batchnorm running stats move toward batch stats; eval uses running */
    MlBatchNorm bn=ml_batchnorm_new(2);
    int bs4[4]={16,2,2,2};
    double *bd=malloc(16*2*2*2*sizeof(double));
    for(int i=0;i<16*2*2*2;i++){
        int ch=(i/4)%2;
        bd[i]=(ch? 5.0:-3.0)+ml_rng_normal(&rng)*0.5;
    }
    for(int step=0;step<50;step++){
        MlCtx *c=ml_ctx_new();
        MlTensor *x=ml_tensor(c,bd,bs4,4);
        MlTensor *y=ml_batchnorm_forward(c,&bn,x);
        (void)y; ml_ctx_free(c);
    }
    printf("  BN running_mean=[%.3f, %.3f] (true -3, 5) running_var=[%.3f, %.3f] (true ~0.25)\n",
           bn.running_mean[0],bn.running_mean[1],bn.running_var[0],bn.running_var[1]);
    CHECK("batchnorm running stats converge",
          fabs(bn.running_mean[0]+3)<0.2&&fabs(bn.running_mean[1]-5)<0.2&&
          fabs(bn.running_var[0]-0.25)<0.1);
    bn.training=0;
    MlCtx *c=ml_ctx_new();
    MlTensor *x=ml_tensor(c,bd,bs4,4);
    MlTensor *y=ml_batchnorm_forward(c,&bn,x);
    double mean0=0; int cnt=0;
    const double *yd=ml_data(y);
    for(int i=0;i<16*2*2*2;i++) if((i/4)%2==0){mean0+=yd[i];cnt++;}
    mean0/=cnt;
    printf("  BN eval channel0 output mean=%.3f (expect ~0)\n",mean0);
    CHECK("batchnorm eval normalises",fabs(mean0)<0.2);
    ml_ctx_free(c); ml_batchnorm_free(&bn); free(bd);
}

int main(void){
    test_grads(); test_cnn(); test_transformer(); test_dropout_bn();
    printf(failures?"\n%d FAILURES\n":"\nALL PHASE C TESTS PASS\n",failures);
    return failures?1:0;
}
