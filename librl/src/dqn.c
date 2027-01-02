#include "deep.h"
#include "policy.h"

/* DQN with replay buffer, target network (hard or soft), epsilon decay,
   Huber loss, optional Double DQN. Episode cap truncation bootstraps
   (only true env terminal zeroes the target). */
static double dqn_train_impl(RlEnv *env,const RlDqnConfig *cfg,RlRng *rng,RlTrainStats *stats,RlPolicy **out_policy){
    if(out_policy) *out_policy=NULL;
    int d=env->obs_dim,nA=env->n_actions,cap=cfg->buffer_size;
    RlNet online,target;
    if(rl_net_init(&online,d,cfg->hidden,nA,sqrt(1.0/cfg->hidden),rng)<0) return -1e100;
    if(rl_net_init(&target,d,cfg->hidden,nA,1.0,rng)<0){ rl_net_free(&online); return -1e100; }
    rl_net_copy(&target,&online);
    double *b_obs=malloc((size_t)cap*d*sizeof(double));
    double *b_next=malloc((size_t)cap*d*sizeof(double));
    double *b_rew=malloc(cap*sizeof(double));
    int *b_act=malloc(cap*sizeof(int)),*b_done=malloc(cap*sizeof(int));
    double *obs=malloc(d*sizeof(double)),*nobs=malloc(d*sizeof(double));
    double *so=malloc(d*sizeof(double)),*out=malloc(nA*sizeof(double));
    int buf_n=0,buf_pos=0; long grad_steps=0;
    RlEpTrack track; rl_ep_reset(&track);
    env->reset(env,rng,obs); int ep_steps=0;
    int B=cfg->batch;
    double *X=malloc((size_t)B*d*sizeof(double)),*Xn=malloc((size_t)B*d*sizeof(double));
    double *dOut=malloc((size_t)B*nA*sizeof(double));
    int *idx=malloc(B*sizeof(int));
    for(long step=0;step<cfg->total_steps;step++){
        double frac=cfg->eps_decay_steps>0? (double)step/cfg->eps_decay_steps : 1;
        if(frac>1)frac=1;
        double eps=cfg->eps0+(cfg->eps1-cfg->eps0)*frac;
        int a;
        if(rl_rng_uniform(rng)<eps) a=rl_rng_int(rng,nA);
        else { rl_scale_obs(obs,cfg->obs_scale,d,so); rl_net_forward1(&online,so,out);
            a=0; for(int i=1;i<nA;i++) if(out[i]>out[a])a=i; }
        int done=0; double r=env->step(env,a,rng,nobs,&done);
        rl_ep_add(&track,r); ep_steps++;
        rl_scale_obs(obs,cfg->obs_scale,d,b_obs+(size_t)buf_pos*d);
        rl_scale_obs(nobs,cfg->obs_scale,d,b_next+(size_t)buf_pos*d);
        b_act[buf_pos]=a; b_rew[buf_pos]=r; b_done[buf_pos]=done;
        buf_pos=(buf_pos+1)%cap; if(buf_n<cap)buf_n++;
        memcpy(obs,nobs,d*sizeof(double));
        if(done||ep_steps>=cfg->max_ep_steps){
            rl_ep_finish(&track); ep_steps=0; env->reset(env,rng,obs); }
        if(buf_n>=cfg->warmup && step%cfg->train_every==0){
            for(int i=0;i<B;i++){ idx[i]=rl_rng_int(rng,buf_n);
                memcpy(X+(size_t)i*d,b_obs+(size_t)idx[i]*d,d*sizeof(double));
                memcpy(Xn+(size_t)i*d,b_next+(size_t)idx[i]*d,d*sizeof(double)); }
            RlNetCache c,ct,cn;
            rl_net_forward(&online,X,B,&c);
            rl_net_forward(&target,Xn,B,&ct);
            double *qnext_online=NULL;
            if(cfg->double_dqn){ rl_net_forward(&online,Xn,B,&cn); qnext_online=cn.out; }
            memset(dOut,0,(size_t)B*nA*sizeof(double));
            for(int i=0;i<B;i++){
                int j=idx[i]; double y;
                if(b_done[j]) y=b_rew[j];
                else if(cfg->double_dqn){
                    int am=0; for(int k=1;k<nA;k++)
                        if(qnext_online[i*nA+k]>qnext_online[i*nA+am])am=k;
                    y=b_rew[j]+cfg->gamma*ct.out[i*nA+am];
                } else { double mx=ct.out[i*nA];
                    for(int k=1;k<nA;k++) if(ct.out[i*nA+k]>mx)mx=ct.out[i*nA+k];
                    y=b_rew[j]+cfg->gamma*mx; }
                double err=c.out[i*nA+b_act[j]]-y;      /* Huber grad */
                double g= fabs(err)<=1.0? err : (err>0?1.0:-1.0);
                dOut[i*nA+b_act[j]]=g/B;
            }
            rl_net_zero_grad(&online);
            rl_net_backward(&online,X,&c,dOut);
            rl_net_adam_step(&online,cfg->lr,10.0);
            rl_net_cache_free(&c); rl_net_cache_free(&ct);
            if(cfg->double_dqn) rl_net_cache_free(&cn);
            grad_steps++;
            if(cfg->target_update>0){
                if(grad_steps%cfg->target_update==0) rl_net_copy(&target,&online);
            } else rl_net_soft_update(&target,&online,cfg->tau);
        }
    }
    /* greedy eval: reuse policy eval with dummy value slot trick not
       possible (nout=nA), so inline greedy loop via argmax net. */
    double total=0;
    for(int ep=0;ep<cfg->eval_episodes;ep++){
        env->reset(env,rng,obs); double ret=0; int done=0;
        for(int t=0;t<cfg->max_ep_steps&&!done;t++){
            rl_scale_obs(obs,cfg->obs_scale,d,so); rl_net_forward1(&online,so,out);
            int a=0; for(int i=1;i<nA;i++) if(out[i]>out[a])a=i;
            ret+=env->step(env,a,rng,obs,&done);
        }
        total+=ret;
    }
    double eval=cfg->eval_episodes? total/cfg->eval_episodes : 0;
    if(stats){ rl_ep_stats(&track,stats,cfg->total_steps);
        stats->eval_return=eval; stats->approx_kl=0; stats->clip_frac=0; }
    free(b_obs);free(b_next);free(b_rew);free(b_act);free(b_done);
    free(obs);free(nobs);free(so);free(out);free(X);free(Xn);free(dOut);free(idx);
    if(out_policy)
        *out_policy=rl_policy_from_net(RL_POLICY_DQN,&online,cfg->obs_scale);
    rl_net_free(&online); rl_net_free(&target);
    return eval;
}
double rl_dqn_train(RlEnv *env,const RlDqnConfig *cfg,RlRng *rng,RlTrainStats *stats){
    return dqn_train_impl(env,cfg,rng,stats,NULL);
}
double rl_dqn_train_policy(RlEnv *env,const RlDqnConfig *cfg,RlRng *rng,RlTrainStats *stats,RlPolicy **out_policy){
    return dqn_train_impl(env,cfg,rng,stats,out_policy);
}
