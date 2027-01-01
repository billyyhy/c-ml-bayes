#include "cont.h"

/* DDPG: deterministic actor + single critic, target networks with
   soft updates, OU (ou_theta>0) or Gaussian exploration noise,
   replay buffer. Episode-cap truncation bootstraps. */
double rl_ddpg_train(RlCEnv *env,const RlDdpgConfig *cfg,RlRng *rng,RlTrainStats *stats){
    int d=env->obs_dim,a=env->act_dim;
    double rscale=cfg->reward_scale?cfg->reward_scale:1.0;
    RlNet actor,actor_t,critic,critic_t;
    if(rl_net_init(&actor,d,cfg->hidden,a,1e-3,rng)<0) return -1e100;
    if(rl_net_init(&actor_t,d,cfg->hidden,a,1e-3,rng)<0) return -1e100;
    if(rl_net_init(&critic,d+a,cfg->hidden,1,1e-3,rng)<0) return -1e100;
    if(rl_net_init(&critic_t,d+a,cfg->hidden,1,1e-3,rng)<0) return -1e100;
    rl_net_copy(&actor_t,&actor); rl_net_copy(&critic_t,&critic);
    RlCReplay rp; rl_creplay_init(&rp,d,a,cfg->buffer_size);
    RlCBatch bt; rl_cbatch_init(&bt,cfg->batch,d,a);
    int B=cfg->batch;
    double *obs=malloc(d*sizeof(double)),*nobs=malloc(d*sizeof(double));
    double *so=malloc(d*sizeof(double)),*sno=malloc(d*sizeof(double));
    double *act=malloc(a*sizeof(double)),*eact=malloc(a*sizeof(double));
    double *ou=calloc(a,sizeof(double));
    double *an=malloc((size_t)B*a*sizeof(double)),*y=malloc(B*sizeof(double));
    RlEpTrack track; rl_ep_reset(&track);
    env->reset(env,rng,obs); int ep_steps=0;
    for(long step=0;step<cfg->total_steps;step++){
        if(step<cfg->warmup){
            for(int j=0;j<a;j++) act[j]=-1.0+2.0*rl_rng_uniform(rng);
        } else {
            rl_scale_obs(obs,cfg->obs_scale,d,so);
            rl_actor_det(&actor,so,1,act);
            for(int j=0;j<a;j++){
                double noise;
                if(cfg->ou_theta>0){
                    ou[j]+=cfg->ou_theta*(0-ou[j])
                          +cfg->noise_sigma*rl_rng_normal(rng);
                    noise=ou[j];
                } else noise=cfg->noise_sigma*rl_rng_normal(rng);
                act[j]=rl_clipd(act[j]+noise,-1,1); }
        }
        for(int j=0;j<a;j++) eact[j]=act[j]*env->act_limit[j];
        int done=0; double r=env->step(env,eact,rng,nobs,&done);
        rl_ep_add(&track,r); ep_steps++;
        rl_scale_obs(obs,cfg->obs_scale,d,so);
        rl_scale_obs(nobs,cfg->obs_scale,d,sno);
        rl_creplay_push(&rp,so,act,r*rscale,sno,done);
        memcpy(obs,nobs,d*sizeof(double));
        if(done||ep_steps>=cfg->max_ep_steps){
            rl_ep_finish(&track); ep_steps=0;
            memset(ou,0,a*sizeof(double));
            env->reset(env,rng,obs); }
        if(rp.n>=cfg->warmup && step%cfg->train_every==0){
            rl_cbatch_sample(&bt,&rp,rng);
            rl_actor_det(&actor_t,bt.Xn,B,an);
            rl_concat_sa(bt.SAn,bt.Xn,an,B,d,a);
            RlNetCache cq; rl_net_forward(&critic_t,bt.SAn,B,&cq);
            for(int i=0;i<B;i++)
                y[i]=bt.R[i]+cfg->gamma*(bt.done[i]?0:cq.out[i]);
            rl_net_cache_free(&cq);
            rl_concat_sa(bt.SA,bt.X,bt.A,B,d,a);
            rl_critic_update(&critic,bt.SA,y,B,cfg->lr_critic);
            rl_actor_det_update(&actor,&critic,bt.X,B,d,a,cfg->lr_actor);
            rl_net_soft_update(&actor_t,&actor,cfg->tau);
            rl_net_soft_update(&critic_t,&critic,cfg->tau);
        }
    }
    double eval=rl_ceval(env,&actor,cfg->obs_scale,cfg->eval_episodes,
                         cfg->max_ep_steps,0,rng);
    if(stats){ rl_ep_stats(&track,stats,cfg->total_steps);
        stats->eval_return=eval; stats->approx_kl=0; stats->clip_frac=0;
        stats->alpha=0; stats->entropy=0; }
    free(obs);free(nobs);free(so);free(sno);free(act);free(eact);free(ou);
    free(an);free(y);
    rl_creplay_free(&rp); rl_cbatch_free(&bt);
    rl_net_free(&actor);rl_net_free(&actor_t);
    rl_net_free(&critic);rl_net_free(&critic_t);
    return eval;
}
