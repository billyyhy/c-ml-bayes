#include "cont.h"

/* log(1-tanh(x)^2), numerically stable. */
static double log1mtanh2(double x){
    double ax=fabs(x);
    return 2.0*(log(2.0)-ax-log1p(exp(-2.0*ax))); }

double rl_squashed_gaussian_logprob(const double *mean,const double *log_std,
                                    const double *eps,int dim,double *action_out){
    double lp=0;
    for(int j=0;j<dim;j++){
        double pre=mean[j]+exp(log_std[j])*eps[j];
        if(action_out) action_out[j]=tanh(pre);
        lp+=-0.5*eps[j]*eps[j]-log_std[j]-0.9189385332046727
            -log1mtanh2(pre); }
    return lp; }

void rl_sac_actor_grad_row(const double *mean,const double *log_std,
                           const double *eps,double alpha,const double *dQ_dact,
                           int dim,double *dmean,double *dlogstd){
    for(int j=0;j<dim;j++){
        double std=exp(log_std[j]);
        double act=tanh(mean[j]+std*eps[j]);
        double dq=-dQ_dact[j]*(1.0-act*act);   /* d(-Q)/dpre */
        dmean[j]=alpha*2.0*act+dq;
        dlogstd[j]=alpha*(-1.0+2.0*act*std*eps[j])+dq*std*eps[j]; } }

/* Sample actions from actor (out=[mean,log_std]) for batch X.
   Fills act[B*a], logp[B]. If eps_out!=NULL also fills eps.
   If cache_out!=NULL keeps actor forward cache for backprop. */
static void sac_sample(RlNet*actor,const double*X,int B,int a,RlRng*rng,
                       double*act,double*logp,double*eps_out,RlNetCache*cache_out){
    RlNetCache c; rl_net_forward(actor,X,B,&c);
    for(int i=0;i<B;i++){
        double mean[16],ls[16],eps[16];
        for(int j=0;j<a;j++){
            mean[j]=c.out[i*2*a+j];
            ls[j]=rl_clipd(c.out[i*2*a+a+j],-5.0,2.0);
            eps[j]=rl_rng_normal(rng); }
        logp[i]=rl_squashed_gaussian_logprob(mean,ls,eps,a,act+(size_t)i*a);
        if(eps_out) memcpy(eps_out+(size_t)i*a,eps,a*sizeof(double)); }
    if(cache_out) *cache_out=c; else rl_net_cache_free(&c); }

/* SAC: stochastic squashed-Gaussian actor (reparameterization),
   twin Q with min target, entropy temperature alpha fixed or
   auto-tuned to target entropy. No actor target network. */
double rl_sac_train(RlCEnv *env,const RlSacConfig *cfg,RlRng *rng,RlTrainStats *stats){
    int d=env->obs_dim,a=env->act_dim;
    double rscale=cfg->reward_scale?cfg->reward_scale:1.0;
    double target_ent=cfg->target_entropy?cfg->target_entropy:-(double)a;
    double log_alpha=log(cfg->alpha_init>0?cfg->alpha_init:0.2);
    double alpha_m=0,alpha_v=0; long alpha_t=0;
    RlNet actor,q1,q1t,q2,q2t;
    if(rl_net_init(&actor,d,cfg->hidden,2*a,1e-3,rng)<0) return -1e100;
    if(rl_net_init(&q1,d+a,cfg->hidden,1,1e-3,rng)<0) return -1e100;
    if(rl_net_init(&q1t,d+a,cfg->hidden,1,1e-3,rng)<0) return -1e100;
    if(rl_net_init(&q2,d+a,cfg->hidden,1,1e-3,rng)<0) return -1e100;
    if(rl_net_init(&q2t,d+a,cfg->hidden,1,1e-3,rng)<0) return -1e100;
    rl_net_copy(&q1t,&q1); rl_net_copy(&q2t,&q2);
    RlCReplay rp; rl_creplay_init(&rp,d,a,cfg->buffer_size);
    RlCBatch bt; rl_cbatch_init(&bt,cfg->batch,d,a);
    int B=cfg->batch;
    double *obs=malloc(d*sizeof(double)),*nobs=malloc(d*sizeof(double));
    double *so=malloc(d*sizeof(double)),*sno=malloc(d*sizeof(double));
    double *act=malloc(a*sizeof(double)),*eact=malloc(a*sizeof(double));
    double *an=malloc((size_t)B*a*sizeof(double)),*y=malloc(B*sizeof(double));
    double *logp=malloc(B*sizeof(double)),*eps=malloc((size_t)B*a*sizeof(double));
    double last_entropy=0;
    RlEpTrack track; rl_ep_reset(&track);
    env->reset(env,rng,obs); int ep_steps=0;
    for(long step=0;step<cfg->total_steps;step++){
        if(step<cfg->warmup){
            for(int j=0;j<a;j++) act[j]=-1.0+2.0*rl_rng_uniform(rng);
        } else {
            double lp1;
            rl_scale_obs(obs,cfg->obs_scale,d,so);
            sac_sample(&actor,so,1,a,rng,act,&lp1,NULL,NULL); }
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
            double alpha=exp(log_alpha);
            rl_cbatch_sample(&bt,&rp,rng);
            /* critic target: min twin Q - alpha*logp(a') */
            sac_sample(&actor,bt.Xn,B,a,rng,an,logp,NULL,NULL);
            rl_concat_sa(bt.SAn,bt.Xn,an,B,d,a);
            RlNetCache c1,c2;
            rl_net_forward(&q1t,bt.SAn,B,&c1);
            rl_net_forward(&q2t,bt.SAn,B,&c2);
            for(int i=0;i<B;i++){
                double qt=c1.out[i]<c2.out[i]?c1.out[i]:c2.out[i];
                y[i]=bt.R[i]+cfg->gamma*(bt.done[i]?0:qt-alpha*logp[i]); }
            rl_net_cache_free(&c1); rl_net_cache_free(&c2);
            rl_concat_sa(bt.SA,bt.X,bt.A,B,d,a);
            rl_critic_update(&q1,bt.SA,y,B,cfg->lr_critic);
            rl_critic_update(&q2,bt.SA,y,B,cfg->lr_critic);
            /* actor update: loss alpha*logp - min(Q1,Q2) */
            double *api=malloc((size_t)B*a*sizeof(double));
            RlNetCache ca;
            sac_sample(&actor,bt.X,B,a,rng,api,logp,eps,&ca);
            rl_concat_sa(bt.SA,bt.X,api,B,d,a);
            RlNetCache cq1,cq2;
            rl_net_forward(&q1,bt.SA,B,&cq1);
            rl_net_forward(&q2,bt.SA,B,&cq2);
            /* d(-minQ)/dSA via the smaller critic */
            double *dSA=malloc((size_t)B*(d+a)*sizeof(double));
            double *dQ=malloc(B*sizeof(double));
            for(int i=0;i<B;i++) dQ[i]=-1.0/B;
            /* input grads per-sample differ by which critic is min:
               compute both, pick rows */
            double *dSA2=malloc((size_t)B*(d+a)*sizeof(double));
            rl_net_input_grad(&q1,bt.SA,&cq1,dQ,dSA);
            rl_net_input_grad(&q2,bt.SA,&cq2,dQ,dSA2);
            double *dOut=malloc((size_t)B*2*a*sizeof(double));
            double mean_logp=0;
            for(int i=0;i<B;i++){
                mean_logp+=logp[i]/B;
                const double *row=(cq1.out[i]<=cq2.out[i])?
                    dSA+(size_t)i*(d+a):dSA2+(size_t)i*(d+a);
                double mean[16],ls[16],dQda[16],dm[16],dl[16];
                for(int j=0;j<a;j++){
                    mean[j]=ca.out[i*2*a+j];
                    ls[j]=rl_clipd(ca.out[i*2*a+a+j],-5.0,2.0);
                    /* row already has -1/B factor: undo for grad row,
                       then scale by 1/B below */
                    dQda[j]=-row[d+j]*B; }
                rl_sac_actor_grad_row(mean,ls,eps+(size_t)i*a,alpha,dQda,a,dm,dl);
                for(int j=0;j<a;j++){
                    dOut[i*2*a+j]=dm[j]/B;
                    /* log_std clamp: zero grad outside [-5,2] */
                    double raw=ca.out[i*2*a+a+j];
                    dOut[i*2*a+a+j]=(raw>-5.0&&raw<2.0)?dl[j]/B:0; } }
            rl_net_zero_grad(&actor);
            rl_net_backward(&actor,bt.X,&ca,dOut);
            rl_net_adam_step(&actor,cfg->lr_actor,10.0);
            rl_net_cache_free(&ca); rl_net_cache_free(&cq1); rl_net_cache_free(&cq2);
            free(api);free(dSA);free(dSA2);free(dQ);free(dOut);
            last_entropy=-mean_logp;
            /* alpha auto-tuning: loss -log_alpha*(logp+target_ent) */
            if(cfg->auto_alpha){
                double grad=-(mean_logp+target_ent);
                alpha_t++;
                alpha_m=0.9*alpha_m+0.1*grad;
                alpha_v=0.999*alpha_v+0.001*grad*grad;
                double bc1=1-pow(0.9,alpha_t),bc2=1-pow(0.999,alpha_t);
                log_alpha-=cfg->lr_alpha*(alpha_m/bc1)/(sqrt(alpha_v/bc2)+1e-8);
                log_alpha=rl_clipd(log_alpha,-10,5); }
            rl_net_soft_update(&q1t,&q1,cfg->tau);
            rl_net_soft_update(&q2t,&q2,cfg->tau);
        }
    }
    double eval=rl_ceval(env,&actor,cfg->obs_scale,cfg->eval_episodes,
                         cfg->max_ep_steps,1,rng);
    if(stats){ rl_ep_stats(&track,stats,cfg->total_steps);
        stats->eval_return=eval; stats->approx_kl=0; stats->clip_frac=0;
        stats->alpha=exp(log_alpha); stats->entropy=last_entropy; }
    free(obs);free(nobs);free(so);free(sno);free(act);free(eact);
    free(an);free(y);free(logp);free(eps);
    rl_creplay_free(&rp); rl_cbatch_free(&bt);
    rl_net_free(&actor);
    rl_net_free(&q1);rl_net_free(&q1t);rl_net_free(&q2);rl_net_free(&q2t);
    return eval;
}
