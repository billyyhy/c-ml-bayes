#include "deep.h"

void rl_gae(const double *rewards,const double *values,const int *dones,
            double last_value,double gamma,double lambda,int n,
            double *adv,double *ret){
    double gae=0;
    for(int t=n-1;t>=0;t--){
        double next_v= dones[t]? 0.0 : (t==n-1? last_value : values[t+1]);
        double delta=rewards[t]+gamma*next_v-values[t];
        gae=delta+gamma*lambda*(dones[t]?0.0:1.0)*gae;
        adv[t]=gae; ret[t]=gae+values[t];
    }
}
double rl_ppo_clipped_surrogate(double ratio,double adv,double clip_eps){
    double clipped=ratio<1-clip_eps?1-clip_eps:(ratio>1+clip_eps?1+clip_eps:ratio);
    double a=ratio*adv,b=clipped*adv;
    return a<b?a:b;
}
double rl_ppo_approx_kl(double logratio){
    return (exp(logratio)-1.0)-logratio;
}

/* A2C: single-env rollout, GAE, entropy bonus, value loss, Adam. */
double rl_a2c_train(RlEnv *env,const RlA2cConfig *cfg,RlRng *rng,RlTrainStats *stats){
    int d=env->obs_dim,nA=env->n_actions,T=cfg->rollout;
    RlNet net;
    if(rl_net_init(&net,d,cfg->hidden,nA+1,0.01,rng)<0) return -1e100;
    /* value head init larger than policy logits would need separate head;
       shared output init 0.01 keeps initial policy near-uniform. */
    double *obs=malloc(d*sizeof(double)),*so=malloc(d*sizeof(double));
    double *out=malloc((nA+1)*sizeof(double)),*probs=malloc(nA*sizeof(double));
    double *X=malloc((size_t)T*d*sizeof(double));
    double *rew=malloc(T*sizeof(double)),*val=malloc(T*sizeof(double));
    double *adv=malloc(T*sizeof(double)),*ret=malloc(T*sizeof(double));
    int *act=malloc(T*sizeof(int)),*done_a=malloc(T*sizeof(int));
    double *dOut=malloc((size_t)T*(nA+1)*sizeof(double));
    RlEpTrack track; rl_ep_reset(&track);
    env->reset(env,rng,obs); int ep_steps=0; long steps=0;
    while(steps<cfg->total_steps){
        for(int t=0;t<T;t++){
            rl_scale_obs(obs,cfg->obs_scale,d,so);
            memcpy(X+(size_t)t*d,so,d*sizeof(double));
            rl_net_forward1(&net,so,out);
            rl_softmax(out,nA,probs);
            double u=rl_rng_uniform(rng),acc=0; int a=nA-1;
            for(int i=0;i<nA;i++){ acc+=probs[i]; if(u<acc){a=i;break;} }
            int done=0; double r=env->step(env,a,rng,obs,&done);
            rl_ep_add(&track,r); ep_steps++; steps++;
            act[t]=a; rew[t]=r; val[t]=out[nA];
            int trunc= ep_steps>=cfg->max_ep_steps;
            done_a[t]=done;              /* truncation bootstraps via GAE */
            if(done||trunc){ rl_ep_finish(&track); ep_steps=0;
                /* truncation at cap: no bootstrap (next obs is a reset),
                   slight bias at cap, standard simplification */
                if(trunc) done_a[t]=1;
                env->reset(env,rng,obs);
            }
        }
        rl_scale_obs(obs,cfg->obs_scale,d,so); rl_net_forward1(&net,so,out);
        double last_v= done_a[T-1]? 0.0 : out[nA];
        rl_gae(rew,val,done_a,last_v,cfg->gamma,cfg->lambda,T,adv,ret);
        RlNetCache c; rl_net_forward(&net,X,T,&c);
        for(int t=0;t<T;t++)
            rl_policy_grad_row(c.out+(size_t)t*(nA+1),nA,act[t],
                -adv[t], c.out[t*(nA+1)+nA]-ret[t],
                cfg->vf_coef,cfg->ent_coef,1.0/T,dOut+(size_t)t*(nA+1));
        rl_net_zero_grad(&net);
        rl_net_backward(&net,X,&c,dOut);
        rl_net_adam_step(&net,cfg->lr,cfg->max_grad_norm);
        rl_net_cache_free(&c);
    }
    double eval=rl_eval_policy(env,&net,cfg->obs_scale,cfg->eval_episodes,
                               cfg->max_ep_steps,0,rng);
    if(stats){ rl_ep_stats(&track,stats,steps);
        stats->eval_return=eval; stats->approx_kl=0; stats->clip_frac=0; }
    free(obs);free(so);free(out);free(probs);free(X);free(rew);free(val);
    free(adv);free(ret);free(act);free(done_a);free(dOut);
    rl_net_free(&net);
    return eval;
}
