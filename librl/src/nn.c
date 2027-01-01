#include "nn.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

static double *zalloc(size_t n){ return calloc(n?n:1,sizeof(double)); }
static void init_w(double *W,int in,int out,double std,RlRng *rng){
    for(int i=0;i<in*out;i++) W[i]=rl_rng_normal(rng)*std;
}
int rl_net_init(RlNet *net,int nin,int nh,int nout,double out_std,RlRng *rng){
    memset(net,0,sizeof *net); net->nin=nin; net->nh=nh; net->nout=nout;
    net->W1=zalloc(nin*nh); net->b1=zalloc(nh);
    net->W2=zalloc(nh*nh);  net->b2=zalloc(nh);
    net->W3=zalloc(nh*nout);net->b3=zalloc(nout);
    net->gW1=zalloc(nin*nh);net->gb1=zalloc(nh);
    net->gW2=zalloc(nh*nh); net->gb2=zalloc(nh);
    net->gW3=zalloc(nh*nout);net->gb3=zalloc(nout);
    net->mW1=zalloc(nin*nh);net->mb1=zalloc(nh);
    net->mW2=zalloc(nh*nh); net->mb2=zalloc(nh);
    net->mW3=zalloc(nh*nout);net->mb3=zalloc(nout);
    net->vW1=zalloc(nin*nh);net->vb1=zalloc(nh);
    net->vW2=zalloc(nh*nh); net->vb2=zalloc(nh);
    net->vW3=zalloc(nh*nout);net->vb3=zalloc(nout);
    if(!net->W1||!net->W2||!net->W3||!net->gW1||!net->mW1||!net->vW1){ rl_net_free(net); return -1; }
    init_w(net->W1,nin,nh,sqrt(2.0/nin),rng);          /* He */
    init_w(net->W2,nh,nh,sqrt(2.0/nh),rng);
    init_w(net->W3,nh,nout,out_std,rng);
    return 0;
}
void rl_net_free(RlNet *net){
    double **ps[]={&net->W1,&net->b1,&net->W2,&net->b2,&net->W3,&net->b3,
        &net->gW1,&net->gb1,&net->gW2,&net->gb2,&net->gW3,&net->gb3,
        &net->mW1,&net->mb1,&net->mW2,&net->mb2,&net->mW3,&net->mb3,
        &net->vW1,&net->vb1,&net->vW2,&net->vb2,&net->vW3,&net->vb3};
    for(size_t i=0;i<sizeof ps/sizeof *ps;i++){ free(*ps[i]); *ps[i]=NULL; }
}
static void layer_fwd(const double *X,int n,int in,const double *W,const double *b,int out,double *Y,int relu){
    for(int i=0;i<n;i++){ for(int j=0;j<out;j++) Y[i*out+j]=b[j];
        for(int k=0;k<in;k++){ double x=X[i*in+k]; const double *w=W+k*out;
            for(int j=0;j<out;j++) Y[i*out+j]+=x*w[j]; }
        if(relu) for(int j=0;j<out;j++) if(Y[i*out+j]<0)Y[i*out+j]=0; }
}
int rl_net_forward(RlNet *net,const double *X,int n,RlNetCache *c){
    c->n=n; c->h1=zalloc((size_t)n*net->nh); c->h2=zalloc((size_t)n*net->nh);
    c->out=zalloc((size_t)n*net->nout);
    if(!c->h1||!c->h2||!c->out){ rl_net_cache_free(c); return -1; }
    layer_fwd(X,n,net->nin,net->W1,net->b1,net->nh,c->h1,1);
    layer_fwd(c->h1,n,net->nh,net->W2,net->b2,net->nh,c->h2,1);
    layer_fwd(c->h2,n,net->nh,net->W3,net->b3,net->nout,c->out,0);
    return 0;
}
void rl_net_cache_free(RlNetCache *c){ free(c->h1);free(c->h2);free(c->out);
    c->h1=c->h2=c->out=NULL; }
void rl_net_forward1(RlNet *net,const double *x,double *out){
    RlNetCache c; if(rl_net_forward(net,x,1,&c)==0){
        memcpy(out,c.out,net->nout*sizeof(double)); rl_net_cache_free(&c); }
}
static void layer_bwd(const double *X,int n,int in,const double *W,int out,
                      const double *dY,double *gW,double *gb,double *dX){
    if(gb) for(int i=0;i<n;i++) for(int j=0;j<out;j++) gb[j]+=dY[i*out+j];
    for(int i=0;i<n;i++){
        if(dX) for(int k=0;k<in;k++) dX[i*in+k]=0;
        for(int k=0;k<in;k++){ double x=X[i*in+k]; const double *w=W+k*out;
            double *gw=gW?gW+k*out:NULL; double dx=0;
            for(int j=0;j<out;j++){ double d=dY[i*out+j];
                if(gw) gw[j]+=x*d;
                dx+=d*w[j]; }
            if(dX) dX[i*in+k]=dx; } }
}
void rl_net_backward(RlNet *net,const double *X,RlNetCache *c,const double *dOut){
    int n=c->n,nh=net->nh;
    double *dh2=zalloc((size_t)n*nh),*dh1=zalloc((size_t)n*nh);
    layer_bwd(c->h2,n,nh,net->W3,net->nout,dOut,net->gW3,net->gb3,dh2);
    for(int i=0;i<n*nh;i++) if(c->h2[i]<=0) dh2[i]=0;      /* ReLU mask */
    layer_bwd(c->h1,n,nh,net->W2,nh,dh2,net->gW2,net->gb2,dh1);
    for(int i=0;i<n*nh;i++) if(c->h1[i]<=0) dh1[i]=0;
    layer_bwd(X,n,net->nin,net->W1,nh,dh1,net->gW1,net->gb1,NULL);
    free(dh2);free(dh1);
}
void rl_net_input_grad(RlNet *net,const double *X,RlNetCache *c,
                       const double *dOut,double *dX){
    int n=c->n,nh=net->nh;
    double *dh2=zalloc((size_t)n*nh),*dh1=zalloc((size_t)n*nh);
    layer_bwd(c->h2,n,nh,net->W3,net->nout,dOut,NULL,NULL,dh2);
    for(int i=0;i<n*nh;i++) if(c->h2[i]<=0) dh2[i]=0;
    layer_bwd(c->h1,n,nh,net->W2,nh,dh2,NULL,NULL,dh1);
    for(int i=0;i<n*nh;i++) if(c->h1[i]<=0) dh1[i]=0;
    layer_bwd(X,n,net->nin,net->W1,nh,dh1,NULL,NULL,dX);
    free(dh2);free(dh1);
}
static void each_param(RlNet *net,double ***arr,int **sizes,int *cnt){
    static double *ptrs[6]; static int sz[6];
    ptrs[0]=net->W1;sz[0]=net->nin*net->nh; ptrs[1]=net->b1;sz[1]=net->nh;
    ptrs[2]=net->W2;sz[2]=net->nh*net->nh;  ptrs[3]=net->b2;sz[3]=net->nh;
    ptrs[4]=net->W3;sz[4]=net->nh*net->nout;ptrs[5]=net->b3;sz[5]=net->nout;
    *arr=ptrs;*sizes=sz;*cnt=6;
}
void rl_net_zero_grad(RlNet *net){
    double *gs[]={net->gW1,net->gb1,net->gW2,net->gb2,net->gW3,net->gb3};
    int sz[]={net->nin*net->nh,net->nh,net->nh*net->nh,net->nh,net->nh*net->nout,net->nout};
    for(int i=0;i<6;i++) memset(gs[i],0,sz[i]*sizeof(double));
}
double rl_net_grad_norm(RlNet *net){
    double *gs[]={net->gW1,net->gb1,net->gW2,net->gb2,net->gW3,net->gb3};
    int sz[]={net->nin*net->nh,net->nh,net->nh*net->nh,net->nh,net->nh*net->nout,net->nout};
    double s=0; for(int i=0;i<6;i++) for(int j=0;j<sz[i];j++) s+=gs[i][j]*gs[i][j];
    return sqrt(s);
}
void rl_net_adam_step(RlNet *net,double lr,double max_grad_norm){
    if(max_grad_norm>0){ double gn=rl_net_grad_norm(net);
        if(gn>max_grad_norm){ double f=max_grad_norm/gn;
            double *gs[]={net->gW1,net->gb1,net->gW2,net->gb2,net->gW3,net->gb3};
            int sz[]={net->nin*net->nh,net->nh,net->nh*net->nh,net->nh,net->nh*net->nout,net->nout};
            for(int i=0;i<6;i++) for(int j=0;j<sz[i];j++) gs[i][j]*=f; } }
    net->adam_t++;
    double bc1=1-pow(0.9,net->adam_t), bc2=1-pow(0.999,net->adam_t);
    double **P,*dummy; int *sz,cnt; (void)dummy;
    each_param(net,&P,&sz,&cnt);
    double *gs[]={net->gW1,net->gb1,net->gW2,net->gb2,net->gW3,net->gb3};
    double *ms[]={net->mW1,net->mb1,net->mW2,net->mb2,net->mW3,net->mb3};
    double *vs[]={net->vW1,net->vb1,net->vW2,net->vb2,net->vW3,net->vb3};
    for(int i=0;i<6;i++) for(int j=0;j<sz[i];j++){
        double g=gs[i][j];
        ms[i][j]=0.9*ms[i][j]+0.1*g;
        vs[i][j]=0.999*vs[i][j]+0.001*g*g;
        P[i][j]-=lr*(ms[i][j]/bc1)/(sqrt(vs[i][j]/bc2)+1e-8);
    }
    rl_net_zero_grad(net);
}
void rl_net_copy(RlNet *dst,const RlNet *src){
    memcpy(dst->W1,src->W1,src->nin*src->nh*sizeof(double));
    memcpy(dst->b1,src->b1,src->nh*sizeof(double));
    memcpy(dst->W2,src->W2,src->nh*src->nh*sizeof(double));
    memcpy(dst->b2,src->b2,src->nh*sizeof(double));
    memcpy(dst->W3,src->W3,src->nh*src->nout*sizeof(double));
    memcpy(dst->b3,src->b3,src->nout*sizeof(double));
}
static void soft(double *d,const double *s,int n,double tau){
    for(int i=0;i<n;i++) d[i]=tau*s[i]+(1-tau)*d[i]; }
void rl_net_soft_update(RlNet *dst,const RlNet *src,double tau){
    soft(dst->W1,src->W1,src->nin*src->nh,tau); soft(dst->b1,src->b1,src->nh,tau);
    soft(dst->W2,src->W2,src->nh*src->nh,tau);  soft(dst->b2,src->b2,src->nh,tau);
    soft(dst->W3,src->W3,src->nh*src->nout,tau);soft(dst->b3,src->b3,src->nout,tau);
}
/* ---- policy helpers ---- */
void rl_softmax(const double *logits,int n,double *probs){
    double mx=logits[0]; for(int i=1;i<n;i++) if(logits[i]>mx)mx=logits[i];
    double s=0; for(int i=0;i<n;i++){ probs[i]=exp(logits[i]-mx); s+=probs[i]; }
    for(int i=0;i<n;i++) probs[i]/=s;
}
double rl_logprob_entropy(const double *logits,int nA,int action,double *entropy_out){
    double mx=logits[0]; for(int i=1;i<nA;i++) if(logits[i]>mx)mx=logits[i];
    double s=0; for(int i=0;i<nA;i++) s+=exp(logits[i]-mx);
    double lse=mx+log(s);
    if(entropy_out){ double H=0;
        for(int i=0;i<nA;i++){ double lp=logits[i]-lse; H-=exp(lp)*lp; }
        *entropy_out=H; }
    return logits[action]-lse;
}
void rl_policy_grad_row(const double *logits,int nA,int action,double dlogp,
                        double value_err,double vf_coef,double ent_coef,
                        double scale,double *dOut){
    double p[64]; /* nA<=64 assumed for deep RL heads */
    rl_softmax(logits,nA,p);
    double H; rl_logprob_entropy(logits,nA,action,&H);
    for(int j=0;j<nA;j++){
        double d=dlogp*((j==action?1.0:0.0)-p[j]);
        /* loss -= ent*H ; dH/dz_j = -p_j(log p_j + H) */
        double lp=p[j]>0?log(p[j]):-1e30;
        d+=ent_coef*p[j]*(lp+H);
        dOut[j]=scale*d;
    }
    dOut[nA]=scale*vf_coef*value_err;
}
