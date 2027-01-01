/* Internal helpers shared by DDPG/TD3/SAC trainers.
   Actions are normalized to [-1,1] everywhere inside trainers;
   env receives action * act_limit. Observations stored scaled. */
#ifndef RL_CONT_H
#define RL_CONT_H
#include "deep.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
static inline double rl_clipd(double x,double lo,double hi){
    return x<lo?lo:x>hi?hi:x; }

/* ---- replay buffer (continuous actions) ---- */
typedef struct { int d,a,cap,n,pos;
    double *obs,*next,*act,*rew; int *done; } RlCReplay;
static inline int rl_creplay_init(RlCReplay*b,int d,int a,int cap){
    memset(b,0,sizeof *b); b->d=d;b->a=a;b->cap=cap;
    b->obs=malloc((size_t)cap*d*sizeof(double));
    b->next=malloc((size_t)cap*d*sizeof(double));
    b->act=malloc((size_t)cap*a*sizeof(double));
    b->rew=malloc(cap*sizeof(double)); b->done=malloc(cap*sizeof(int));
    return (b->obs&&b->next&&b->act&&b->rew&&b->done)?0:-1; }
static inline void rl_creplay_free(RlCReplay*b){
    free(b->obs);free(b->next);free(b->act);free(b->rew);free(b->done); }
static inline void rl_creplay_push(RlCReplay*b,const double*obs,const double*act,
                                   double rew,const double*next,int done){
    int i=b->pos;
    memcpy(b->obs+(size_t)i*b->d,obs,b->d*sizeof(double));
    memcpy(b->next+(size_t)i*b->d,next,b->d*sizeof(double));
    memcpy(b->act+(size_t)i*b->a,act,b->a*sizeof(double));
    b->rew[i]=rew; b->done[i]=done;
    b->pos=(b->pos+1)%b->cap; if(b->n<b->cap)b->n++; }

/* ---- batch buffers ---- */
typedef struct { int B,d,a; double *X,*Xn,*A,*R,*SA,*SAn; int *done; } RlCBatch;
static inline int rl_cbatch_init(RlCBatch*b,int B,int d,int a){
    memset(b,0,sizeof *b); b->B=B;b->d=d;b->a=a;
    b->X=malloc((size_t)B*d*sizeof(double)); b->Xn=malloc((size_t)B*d*sizeof(double));
    b->A=malloc((size_t)B*a*sizeof(double)); b->R=malloc(B*sizeof(double));
    b->SA=malloc((size_t)B*(d+a)*sizeof(double));
    b->SAn=malloc((size_t)B*(d+a)*sizeof(double));
    b->done=malloc(B*sizeof(int));
    return (b->X&&b->Xn&&b->A&&b->R&&b->SA&&b->SAn&&b->done)?0:-1; }
static inline void rl_cbatch_free(RlCBatch*b){
    free(b->X);free(b->Xn);free(b->A);free(b->R);free(b->SA);free(b->SAn);free(b->done); }
static inline void rl_cbatch_sample(RlCBatch*b,RlCReplay*rp,RlRng*rng){
    for(int i=0;i<b->B;i++){ int j=rl_rng_int(rng,rp->n);
        memcpy(b->X+(size_t)i*b->d,rp->obs+(size_t)j*b->d,b->d*sizeof(double));
        memcpy(b->Xn+(size_t)i*b->d,rp->next+(size_t)j*b->d,b->d*sizeof(double));
        memcpy(b->A+(size_t)i*b->a,rp->act+(size_t)j*b->a,b->a*sizeof(double));
        b->R[i]=rp->rew[j]; b->done[i]=rp->done[j]; } }
static inline void rl_concat_sa(double*SA,const double*X,const double*A,int B,int d,int a){
    for(int i=0;i<B;i++){
        memcpy(SA+(size_t)i*(d+a),X+(size_t)i*d,d*sizeof(double));
        memcpy(SA+(size_t)i*(d+a)+d,A+(size_t)i*a,a*sizeof(double)); } }

/* Deterministic actor: raw -> tanh. X scaled obs batch -> act batch. */
static inline void rl_actor_det(RlNet*actor,const double*X,int B,double*act){
    RlNetCache c; rl_net_forward(actor,X,B,&c);
    for(int i=0;i<B*actor->nout;i++) act[i]=tanh(c.out[i]);
    rl_net_cache_free(&c); }

/* Critic regression update: loss 0.5*mean((Q(SA)-y)^2). */
static inline void rl_critic_update(RlNet*q,const double*SA,const double*y,
                                    int B,double lr){
    RlNetCache c; rl_net_forward(q,SA,B,&c);
    double *dOut=malloc(B*sizeof(double));
    for(int i=0;i<B;i++) dOut[i]=(c.out[i]-y[i])/B;
    rl_net_zero_grad(q); rl_net_backward(q,SA,&c,dOut);
    rl_net_adam_step(q,lr,10.0);
    free(dOut); rl_net_cache_free(&c); }

/* Deterministic actor update: loss -mean Q(X, tanh(actor(X))). */
static inline void rl_actor_det_update(RlNet*actor,RlNet*q,const double*X,
                                       int B,int d,int a,double lr){
    RlNetCache ca; rl_net_forward(actor,X,B,&ca);
    double *act=malloc((size_t)B*a*sizeof(double));
    double *SA=malloc((size_t)B*(d+a)*sizeof(double));
    for(int i=0;i<B*a;i++) act[i]=tanh(ca.out[i]);
    rl_concat_sa(SA,X,act,B,d,a);
    RlNetCache cq; rl_net_forward(q,SA,B,&cq);
    double *dQ=malloc(B*sizeof(double)),*dSA=malloc((size_t)B*(d+a)*sizeof(double));
    for(int i=0;i<B;i++) dQ[i]=-1.0/B;
    rl_net_input_grad(q,SA,&cq,dQ,dSA);
    double *dRaw=malloc((size_t)B*a*sizeof(double));
    for(int i=0;i<B;i++) for(int j=0;j<a;j++){
        double av=act[i*a+j];
        dRaw[i*a+j]=dSA[i*(d+a)+d+j]*(1.0-av*av); }
    rl_net_zero_grad(actor); rl_net_backward(actor,X,&ca,dRaw);
    rl_net_adam_step(actor,lr,10.0);
    free(act);free(SA);free(dQ);free(dSA);free(dRaw);
    rl_net_cache_free(&ca); rl_net_cache_free(&cq); }

/* Evaluate deterministic actor (SAC: mean action if sac!=0, actor
   outputs [mean, log_std]). Returns mean undiscounted return. */
static inline double rl_ceval(RlCEnv*env,RlNet*actor,const double*scale,
                              int episodes,int max_ep_steps,int sac,RlRng*rng){
    int d=env->obs_dim,a=env->act_dim;
    double *obs=malloc(d*sizeof(double)),*so=malloc(d*sizeof(double));
    double *out=malloc(actor->nout*sizeof(double));
    double *act=malloc(a*sizeof(double));
    double total=0;
    for(int ep=0;ep<episodes;ep++){
        env->reset(env,rng,obs); double ret=0; int done=0;
        for(int t=0;t<max_ep_steps&&!done;t++){
            rl_scale_obs(obs,scale,d,so); rl_net_forward1(actor,so,out);
            for(int j=0;j<a;j++) act[j]=tanh(out[j])*env->act_limit[j];
            ret+=env->step(env,act,rng,obs,&done); }
        total+=ret; }
    free(obs);free(so);free(out);free(act);
    (void)sac;
    return episodes? total/episodes : 0; }
#endif
