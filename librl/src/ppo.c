#include "deep.h"
#include "policy.h"

/* PPO: clipped surrogate, GAE, multi-epoch minibatch updates,
   approx-KL (k3) and clip-fraction monitoring. Advantage normalized
   per minibatch. LR linearly annealed to 0 over training. */
static double ppo_train_impl(RlEnv *env,const RlPpoConfig *cfg,RlRng *rng,RlTrainStats *stats,RlPolicy **out_policy){
    if(out_policy) *out_policy=NULL;
    int d=env->obs_dim,nA=env->n_actions,T=cfg->rollout;
    RlNet net;
    if(rl_net_init(&net,d,cfg->hidden,nA+1,0.01,rng)<0) return -1e100;
    double *obs=malloc(d*sizeof(double)),*so=malloc(d*sizeof(double));
    double *out=malloc((nA+1)*sizeof(double)),*probs=malloc(nA*sizeof(double));
    double *X=malloc((size_t)T*d*sizeof(double));
    double *rew=malloc(T*sizeof(double)),*val=malloc(T*sizeof(double));
    double *logp=malloc(T*sizeof(double));
    double *adv=malloc(T*sizeof(double)),*ret=malloc(T*sizeof(double));
    int *act=malloc(T*sizeof(int)),*done_a=malloc(T*sizeof(int));
    int *order=malloc(T*sizeof(int));
    int MB=cfg->minibatch;
    double *Xm=malloc((size_t)MB*d*sizeof(double));
    double *dOut=malloc((size_t)MB*(nA+1)*sizeof(double));
    RlEpTrack track; rl_ep_reset(&track);
    env->reset(env,rng,obs); int ep_steps=0; long steps=0;
    double last_kl=0,last_clip=0;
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
            logp[t]=rl_logprob_entropy(out,nA,a,NULL);
            int trunc= ep_steps>=cfg->max_ep_steps;
            done_a[t]= (done||trunc)?1:0;
            if(done||trunc){ rl_ep_finish(&track); ep_steps=0;
                env->reset(env,rng,obs); }
        }
        rl_scale_obs(obs,cfg->obs_scale,d,so); rl_net_forward1(&net,so,out);
        double last_v= done_a[T-1]? 0.0 : out[nA];
        rl_gae(rew,val,done_a,last_v,cfg->gamma,cfg->lambda,T,adv,ret);
        double lr_now=cfg->lr*(1.0-(double)steps/cfg->total_steps);
        if(lr_now<cfg->lr*0.05) lr_now=cfg->lr*0.05;
        double kl_sum=0,clip_sum=0; long upd_n=0;
        for(int epoch=0;epoch<cfg->epochs;epoch++){
            for(int i=0;i<T;i++) order[i]=i;
            for(int i=T-1;i>0;i--){ int j=rl_rng_int(rng,i+1);
                int tmp=order[i];order[i]=order[j];order[j]=tmp; }
            for(int mb=0;mb<T;mb+=MB){
                int n= T-mb<MB? T-mb:MB;
                double amean=0; for(int i=0;i<n;i++) amean+=adv[order[mb+i]];
                amean/=n; double avar=0;
                for(int i=0;i<n;i++){ double df=adv[order[mb+i]]-amean; avar+=df*df; }
                double astd=sqrt(avar/n)+1e-8;
                for(int i=0;i<n;i++)
                    memcpy(Xm+(size_t)i*d,X+(size_t)order[mb+i]*d,d*sizeof(double));
                RlNetCache c; rl_net_forward(&net,Xm,n,&c);
                for(int i=0;i<n;i++){
                    int t=order[mb+i];
                    double *row=c.out+(size_t)i*(nA+1);
                    double new_logp=rl_logprob_entropy(row,nA,act[t],NULL);
                    double logratio=new_logp-logp[t];
                    double ratio=exp(logratio);
                    double A=(adv[t]-amean)/astd;
                    /* dLoss/dlogp: 0 when clipped branch binds, else -ratio*A */
                    int clipped=(A>0&&ratio>1+cfg->clip_eps)||
                                (A<0&&ratio<1-cfg->clip_eps);
                    double dlogp= clipped? 0.0 : -ratio*A;
                    rl_policy_grad_row(row,nA,act[t],dlogp,
                        row[nA]-ret[t],cfg->vf_coef,cfg->ent_coef,
                        1.0/n,dOut+(size_t)i*(nA+1));
                    kl_sum+=rl_ppo_approx_kl(logratio);
                    clip_sum+= fabs(ratio-1)>cfg->clip_eps?1:0;
                    upd_n++;
                }
                rl_net_zero_grad(&net);
                rl_net_backward(&net,Xm,&c,dOut);
                rl_net_adam_step(&net,lr_now,cfg->max_grad_norm);
                rl_net_cache_free(&c);
            }
        }
        if(upd_n){ last_kl=kl_sum/upd_n; last_clip=clip_sum/upd_n; }
    }
    double eval=rl_eval_policy(env,&net,cfg->obs_scale,cfg->eval_episodes,
                               cfg->max_ep_steps,0,rng);
    if(stats){ rl_ep_stats(&track,stats,steps);
        stats->eval_return=eval; stats->approx_kl=last_kl;
        stats->clip_frac=last_clip; }
    free(obs);free(so);free(out);free(probs);free(X);free(rew);free(val);
    free(logp);free(adv);free(ret);free(act);free(done_a);free(order);
    free(Xm);free(dOut);
    if(out_policy)
        *out_policy=rl_policy_from_net(RL_POLICY_PPO,&net,cfg->obs_scale);
    rl_net_free(&net);
    return eval;
}
double rl_ppo_train(RlEnv *env,const RlPpoConfig *cfg,RlRng *rng,RlTrainStats *stats){
    return ppo_train_impl(env,cfg,rng,stats,NULL);
}
double rl_ppo_train_policy(RlEnv *env,const RlPpoConfig *cfg,RlRng *rng,RlTrainStats *stats,RlPolicy **out_policy){
    return ppo_train_impl(env,cfg,rng,stats,out_policy);
}
