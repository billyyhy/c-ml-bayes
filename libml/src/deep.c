#include "libml.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

MlConv2d ml_conv2d_new(int cin,int cout,int kh,int kw,int stride,int padding,MlRng *rng){
    MlConv2d l; l.cin=cin;l.cout=cout;l.kh=kh;l.kw=kw;l.stride=stride;l.padding=padding;
    int n=cout*cin*kh*kw;
    double *W=malloc(n*sizeof(double));
    double scale=sqrt(2.0/(cin*kh*kw));
    for(int i=0;i<n;i++) W[i]=ml_rng_normal(rng)*scale;
    int sw[4]={cout,cin,kh,kw}, sb[4]={1,cout,1,1};
    l.W=ml_param(W,sw,4); free(W);
    double *b=calloc(cout,sizeof(double));
    l.b=ml_param(b,sb,4); free(b);
    return l;
}
void ml_conv2d_free(MlConv2d *l){ ml_param_free(l->W); ml_param_free(l->b); }
MlTensor *ml_conv2d_forward(MlCtx *ctx,MlConv2d *l,MlTensor *x){
    return ml_conv2d(ctx,x,ml_use_param(ctx,l->W),ml_use_param(ctx,l->b),
                     l->stride,l->padding);
}

MlEmbedding ml_embedding_new(int vocab,int dim,MlRng *rng){
    MlEmbedding e; e.vocab=vocab; e.dim=dim;
    double *W=malloc((size_t)vocab*dim*sizeof(double));
    for(int i=0;i<vocab*dim;i++) W[i]=ml_rng_normal(rng)*0.1;
    int sw[2]={vocab,dim};
    e.W=ml_param(W,sw,2); free(W);
    return e;
}
void ml_embedding_free(MlEmbedding *e){ ml_param_free(e->W); }
MlTensor *ml_embedding_forward(MlCtx *ctx,MlEmbedding *e,const int *indices,int n){
    return ml_embedding(ctx,ml_use_param(ctx,e->W),indices,n);
}

MlLayerNorm ml_layernorm_new(int dim){
    MlLayerNorm l; l.dim=dim;
    double *g=malloc(dim*sizeof(double)), *b=calloc(dim,sizeof(double));
    for(int i=0;i<dim;i++) g[i]=1.0;
    int s[2]={1,dim};
    l.gamma=ml_param(g,s,2); l.beta=ml_param(b,s,2);
    free(g); free(b); return l;
}
void ml_layernorm_free(MlLayerNorm *l){ ml_param_free(l->gamma); ml_param_free(l->beta); }
MlTensor *ml_layernorm_forward(MlCtx *ctx,MlLayerNorm *l,MlTensor *x){
    return ml_layernorm(ctx,x,ml_use_param(ctx,l->gamma),ml_use_param(ctx,l->beta),1e-5);
}

MlBatchNorm ml_batchnorm_new(int channels){
    MlBatchNorm l; l.channels=channels; l.training=1; l.momentum=0.1;
    double *g=malloc(channels*sizeof(double)), *b=calloc(channels,sizeof(double));
    for(int i=0;i<channels;i++) g[i]=1.0;
    int s[4]={1,channels,1,1};
    l.gamma=ml_param(g,s,4); l.beta=ml_param(b,s,4);
    free(g); free(b);
    l.running_mean=calloc(channels,sizeof(double));
    l.running_var=malloc(channels*sizeof(double));
    for(int i=0;i<channels;i++) l.running_var[i]=1.0;
    return l;
}
void ml_batchnorm_free(MlBatchNorm *l){
    ml_param_free(l->gamma); ml_param_free(l->beta);
    free(l->running_mean); free(l->running_var);
}
MlTensor *ml_batchnorm_forward(MlCtx *ctx,MlBatchNorm *l,MlTensor *x){
    return ml_batchnorm(ctx,x,ml_use_param(ctx,l->gamma),ml_use_param(ctx,l->beta),
                        l->running_mean,l->running_var,l->momentum,1e-5,l->training);
}

MlDropout ml_dropout_new(double p,unsigned long long seed){
    MlDropout d; d.p=p; d.training=1; ml_rng_seed(&d.rng,seed); return d;
}
MlTensor *ml_dropout_forward(MlCtx *ctx,MlDropout *d,MlTensor *x){
    return ml_dropout(ctx,x,d->p,d->training,&d->rng);
}

MlMha ml_mha_new(int dim,int heads,int causal,MlRng *rng){
    MlMha m; m.dim=dim; m.heads=heads; m.causal=causal;
    m.Wq=ml_linear_new(dim,dim,rng);
    m.Wk=ml_linear_new(dim,dim,rng);
    m.Wv=ml_linear_new(dim,dim,rng);
    m.Wo=ml_linear_new(dim,dim,rng);
    return m;
}
void ml_mha_free(MlMha *m){
    ml_linear_free(&m->Wq); ml_linear_free(&m->Wk);
    ml_linear_free(&m->Wv); ml_linear_free(&m->Wo);
}
/* x (N,T,D): project on flattened (N*T,D), split heads ->
 * (N*heads,T,D/heads) attention, merge, output projection. */
static MlTensor *project_heads(MlCtx *ctx,MlLinear *lin,MlTensor *x,int N,int T,int D,int H){
    int shape2[2]={N*T,D};
    MlTensor *flat=ml_reshape(ctx,x,shape2,2);
    MlTensor *proj=ml_linear_forward(ctx,lin,flat);       /* (N*T,D) */
    int shape4[4]={N,T,H,D/H};
    MlTensor *r=ml_reshape(ctx,proj,shape4,4);            /* (N,T,H,dh) */
    int perm[4]={0,2,1,3};
    MlTensor *p=ml_permute(ctx,r,perm);                   /* (N,H,T,dh) */
    int shape3[3]={N*H,T,D/H};
    return ml_reshape(ctx,p,shape3,3);
}
MlTensor *ml_mha_forward(MlCtx *ctx,MlMha *m,MlTensor *x){
    int N=ml_dim(x,0), T=ml_dim(x,1), D=m->dim, H=m->heads;
    MlTensor *Q=project_heads(ctx,&m->Wq,x,N,T,D,H);
    MlTensor *K=project_heads(ctx,&m->Wk,x,N,T,D,H);
    MlTensor *V=project_heads(ctx,&m->Wv,x,N,T,D,H);
    MlTensor *att=ml_attention(ctx,Q,K,V,m->causal);      /* (N*H,T,dh) */
    int shape4[4]={N,H,T,D/H};
    MlTensor *r=ml_reshape(ctx,att,shape4,4);
    int perm[4]={0,2,1,3};
    MlTensor *p=ml_permute(ctx,r,perm);                   /* (N,T,H,dh) */
    int shape2[2]={N*T,D};
    MlTensor *flat=ml_reshape(ctx,p,shape2,2);
    MlTensor *out=ml_linear_forward(ctx,&m->Wo,flat);
    int shape3[3]={N,T,D};
    return ml_reshape(ctx,out,shape3,3);
}
