/* Internal helpers shared by DQN/A2C/PPO trainers. */
#ifndef RL_DEEP_H
#define RL_DEEP_H
#include "nn.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
static inline void rl_scale_obs(const double *obs,const double *scale,int d,double *out){
    for(int i=0;i<d;i++) out[i]= scale? obs[i]/scale[i] : obs[i];
}
/* Tracks first-10 and last-10 finished episode returns. */
typedef struct { double first_sum; int first_n; double ring[10]; int ring_n,ring_pos;
                 int episodes; double cur; } RlEpTrack;
static inline void rl_ep_reset(RlEpTrack *t){ memset(t,0,sizeof *t); }
static inline void rl_ep_add(RlEpTrack *t,double r){ t->cur+=r; }
static inline void rl_ep_finish(RlEpTrack *t){
    if(t->first_n<10){ t->first_sum+=t->cur; t->first_n++; }
    t->ring[t->ring_pos]=t->cur; t->ring_pos=(t->ring_pos+1)%10;
    if(t->ring_n<10)t->ring_n++;
    t->episodes++; t->cur=0;
}
static inline void rl_ep_stats(RlEpTrack *t,RlTrainStats *st,long steps){
    st->train_first= t->first_n? t->first_sum/t->first_n : 0;
    double s=0; for(int i=0;i<t->ring_n;i++) s+=t->ring[i];
    st->train_last= t->ring_n? s/t->ring_n : 0;
    st->episodes=t->episodes; st->steps=steps;
}
/* Evaluate actor-critic net (out=logits++value): greedy if greedy!=0
   else sample from policy. Returns mean return over episodes. */
static inline double rl_eval_policy(RlEnv *env,RlNet *net,const double *scale,
                                    int episodes,int max_ep_steps,int greedy,RlRng *rng){
    int d=env->obs_dim,nA=env->n_actions;
    double *obs=malloc(d*sizeof(double)),*so=malloc(d*sizeof(double));
    double *out=malloc((nA+1)*sizeof(double)),*probs=malloc(nA*sizeof(double));
    double total=0;
    for(int ep=0;ep<episodes;ep++){
        env->reset(env,rng,obs); double ret=0; int done=0;
        for(int t=0;t<max_ep_steps&&!done;t++){
            rl_scale_obs(obs,scale,d,so); rl_net_forward1(net,so,out);
            int a;
            if(greedy){ a=0; for(int i=1;i<nA;i++) if(out[i]>out[a])a=i; }
            else { rl_softmax(out,nA,probs); double u=rl_rng_uniform(rng),acc=0; a=nA-1;
                for(int i=0;i<nA;i++){ acc+=probs[i]; if(u<acc){a=i;break;} } }
            ret+=env->step(env,a,rng,obs,&done);
        }
        total+=ret;
    }
    free(obs);free(so);free(out);free(probs);
    return episodes? total/episodes : 0;
}
#endif
