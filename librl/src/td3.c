#include "cont.h"

/* TD3: twin critics (min target), delayed policy updates, target
   policy smoothing. Gaussian exploration noise, replay buffer. */
double rl_td3_train(RlCEnv *env,const RlTd3Config *cfg,RlRng *rng,RlTrainStats *stats){
    int d=env->obs_dim,a=env->act_dim;
    double rscale=cfg->reward_scale?cfg->reward_scale:1.0;
    RlNet actor,actor_t,q1,q1t,q2,q2t;
    if(rl_net_init(&actor,d,cfg->hidden,a,1e-3,rng)<0) return -1e100;
    if(rl_net_init(&actor_t,d,cfg->hidden,a,1e-3,rng)<0) return -1e100;
    if(rl_net_init(&q1,d+a,cfg->hidden,1,1e-3,rng)<0) return -1e100;
    if(rl_net_init(&q1t,d+a,cfg->hidden,1,1e-3,rng)<0) return -1e100;
    if(rl_net_init(&q2,d+a,cfg->hidden,1,1e-3,rng)<0) return -1e100;
    if(rl_net_init(&q2t,d+a,cfg->hidden,1,1e-3,rng)<0) return -1e100;
    rl_net_copy(&actor_t,&actor); rl_net_copy(&q1t,&q1); rl_net_copy(&q2t,&q2);
    RlCReplay rp; rl_creplay_init(&rp,d,a,cfg->buffer_size);
    RlCBatch bt; rl_cbatch_init(&bt,cfg->batch,d,a);
    int B=cfg->batch;
    double *obs=malloc(d*sizeof(double)),*nobs=malloc(d*sizeof(double));
    double *so=malloc(d*sizeof(double)),*sno=malloc(d*sizeof(double));
    double *act=malloc(a*sizeof(double)),*eact=malloc(a*sizeof(double));
    double *an=malloc((size_t)B*a*sizeof(double)),*y=malloc(B*sizeof(double));
    RlEpTrack track; rl_ep_reset(&track);
    env->reset(env,rng,obs); int ep_steps=0; long updates=0;
    for(long step=0;step<cfg->total_steps;step++){
        if(step<cfg->warmup){
            for(int j=0;j<a;j++) act[j]=-1.0+2.0*rl_rng_uniform(rng);
        } else {
            rl_scale_obs(obs,cfg->obs_scale,d,so);
            rl_actor_det(&actor,so,1,act);
            for(int j=0;j<a;j++)
                act[j]=rl_clipd(act[j]+cfg->noise_sigma*rl_rng_normal(rng),-1,1);
        }
        for(int j=0;j<a;j++) eact[j]=act[j]*env->act_limit[j];
        int done=0; double r=env->step(env,eact,rng,nobs,&done);
        rl_ep_add(&track,r); ep_steps++;
        rl_scale_obs(obs,cfg->obs_scale,d,so);
        rl_scale_obs(nobs,cfg->obs_scale,d,sno);
        rl_creplay_push(&rp,so,act,r*rscale,sno,done);
        memcpy(obs,nobs,d*sizeof(double));
        if(done||ep_steps>=cfg->max_ep_steps){
            rl_ep_finish(&track); ep_steps=0; env->reset(env,rng,obs); }
        if(rp.n>=cfg->warmup && step%cfg->train_every==0){
            rl_cbatch_sample(&bt,&rp,rng);
            rl_actor_det(&actor_t,bt.Xn,B,an);
            for(int i=0;i<B*a;i++){
                double nz=rl_clipd(cfg->target_noise*rl_rng_normal(rng),
                                   -cfg->noise_clip,cfg->noise_clip);
                an[i]=rl_clipd(an[i]+nz,-1,1); }
            rl_concat_sa(bt.SAn,bt.Xn,an,B,d,a);
            RlNetCache c1,c2;
            rl_net_forward(&q1t,bt.SAn,B,&c1);
            rl_net_forward(&q2t,bt.SAn,B,&c2);
            for(int i=0;i<B;i++){
                double qt=c1.out[i]<c2.out[i]?c1.out[i]:c2.out[i];
                y[i]=bt.R[i]+cfg->gamma*(bt.done[i]?0:qt); }
            rl_net_cache_free(&c1); rl_net_cache_free(&c2);
            rl_concat_sa(bt.SA,bt.X,bt.A,B,d,a);
            rl_critic_update(&q1,bt.SA,y,B,cfg->lr_critic);
            rl_critic_update(&q2,bt.SA,y,B,cfg->lr_critic);
            updates++;
            if(updates%cfg->policy_delay==0){
                rl_actor_det_update(&actor,&q1,bt.X,B,d,a,cfg->lr_actor);
                rl_net_soft_update(&actor_t,&actor,cfg->tau);
                rl_net_soft_update(&q1t,&q1,cfg->tau);
                rl_net_soft_update(&q2t,&q2,cfg->tau);
            }
        }
    }
    double eval=rl_ceval(env,&actor,cfg->obs_scale,cfg->eval_episodes,
                         cfg->max_ep_steps,0,rng);
    if(stats){ rl_ep_stats(&track,stats,cfg->total_steps);
        stats->eval_return=eval; stats->approx_kl=0; stats->clip_frac=0;
        stats->alpha=0; stats->entropy=0; }
    free(obs);free(nobs);free(so);free(sno);free(act);free(eact);
    free(an);free(y);
    rl_creplay_free(&rp); rl_cbatch_free(&bt);
    rl_net_free(&actor);rl_net_free(&actor_t);
    rl_net_free(&q1);rl_net_free(&q1t);rl_net_free(&q2);rl_net_free(&q2t);
    return eval;
}
