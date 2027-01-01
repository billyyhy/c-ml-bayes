#include "rl.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int fails=0;
#define CHECK(name,cond) do{ printf("%-46s %s\n",name,(cond)?"PASS":"FAIL"); if(!(cond))fails++; }while(0)

int main(void){
    /* ---- bandits: regret ordering over 60 seeds ---- */
    double p[5]={0.1,0.3,0.5,0.7,0.9};
    double reg[4]={0,0,0,0};
    RlBanditKind kinds[4]={RL_BANDIT_EPS_GREEDY,RL_BANDIT_UCB1,RL_BANDIT_THOMPSON,RL_BANDIT_SOFTMAX};
    double params[4]={0.1,0.5,0,0.1};
    for(int k=0;k<4;k++) for(int seed=0;seed<60;seed++){
        RlBandit b; rl_bandit_init(&b,kinds[k],5,params[k]);
        RlRng rng; rl_rng_seed(&rng,1000+seed);
        reg[k]+=rl_bandit_run_bernoulli(&b,p,2000,&rng)/60;
        rl_bandit_free(&b); }
    printf("regret eps=%.1f ucb=%.1f thompson=%.1f softmax=%.1f\n",reg[0],reg[1],reg[2],reg[3]);
    CHECK("UCB regret < eps-greedy", reg[1]<reg[0]);
    CHECK("Thompson regret < eps-greedy", reg[2]<reg[0]);
    CHECK("Thompson regret < 40 (2000 pulls)", reg[2]<40);
    CHECK("softmax regret < eps-greedy", reg[3]<reg[0]);

    /* ---- DP analytic: 1 state, 2 self-loop actions r=1,2 gamma=.9 => V*=20 ---- */
    RlMdp m; rl_mdp_init(&m,1,2,0.9);
    rl_mdp_set(&m,0,0,0,1.0,1.0); rl_mdp_set(&m,0,1,0,1.0,2.0);
    double V[64]; int pol[64]; memset(V,0,sizeof V);
    rl_value_iteration(&m,V,pol,1e-12);
    CHECK("VI analytic V=20", fabs(V[0]-20.0)<1e-8 && pol[0]==1);
    CHECK("Bellman residual ~0", rl_bellman_residual(&m,V)<1e-8);
    double V2[64]; int pol2[64]; rl_policy_iteration(&m,V2,pol2);
    CHECK("PI = VI (analytic)", fabs(V2[0]-V[0])<1e-8 && pol2[0]==pol[0]);
    int fixed[1]={0}; double V3[1]={0};
    rl_policy_eval_linear(&m,fixed,V3);
    CHECK("linear eval V=10 for r=1 policy", fabs(V3[0]-10.0)<1e-10);
    double V4[1]={0}; rl_policy_eval_iter(&m,fixed,V4,1e-12);
    CHECK("iterative eval = linear eval", fabs(V4[0]-V3[0])<1e-8);
    rl_mdp_free(&m);

    /* ---- DP gridworld: PI vs VI, stochastic ---- */
    RlMdp g; rl_mdp_gridworld(&g,4,4,0,0.1); g.gamma=0.99;
    double Vg[16]={0},Vg2[16]={0}; int pg[16],pg2[16];
    rl_value_iteration(&g,Vg,pg,1e-12);
    rl_policy_iteration(&g,Vg2,pg2);
    double md=0; for(int s=0;s<16;s++) md=fmax(md,fabs(Vg[s]-Vg2[s]));
    printf("gridworld V[start]=%.3f PI-VI maxdiff=%.2e\n",Vg[12],md);
    CHECK("PI = VI on stochastic gridworld", md<1e-8);
    CHECK("gridworld V[start] in (-8,-4)", Vg[12]>-8&&Vg[12]<-4);
    rl_mdp_free(&g);

    /* ---- Q-learning converges to DP optimum (4x4 deterministic) ---- */
    RlMdp gd; rl_mdp_gridworld(&gd,4,4,0,0.0); gd.gamma=0.99;
    double Vd[16]={0}; int pd[16]; rl_value_iteration(&gd,Vd,pd,1e-12);
    RlTabEnv env; rl_env_gridworld(&env,4,4,0,NULL,0,0.0);
    double Q[64]={0}; RlRng rng; rl_rng_seed(&rng,42);
    RlTdConfig cfg={0.2,0.99,1.0,0.01,30000,100};
    double ret=rl_q_learning(&env,Q,&cfg,&rng);
    double qerr=0; int agree=0,tot=0;
    for(int s=0;s<15;s++){ double mx=Q[s*4]; int ba=0;
        for(int a=1;a<4;a++) if(Q[s*4+a]>mx){mx=Q[s*4+a];ba=a;}
        qerr=fmax(qerr,fabs(mx-Vd[s]));
        if(rl_mdp_q(&gd,Vd,s,ba)>Vd[s]-1e-9) agree++;
        tot++; }
    printf("Q-learning tail return=%.2f max|Q*-V*|=%.3f optimal-action %d/%d\n",ret,qerr,agree,tot);
    CHECK("Q-learning max Q error < 0.35", qerr<0.35);
    CHECK("Q-learning greedy optimal >=14/15", agree>=14);
    CHECK("Q-learning tail return >= -7", ret>=-7);
    env.destroy(&env); rl_mdp_free(&gd);

    /* ---- Expected SARSA + SARSA(lambda) smoke: learn gridworld ---- */
    double Qe[64]={0},Ql[64]={0};
    rl_env_gridworld(&env,4,4,0,NULL,0,0.0); rl_rng_seed(&rng,7);
    double re=rl_expected_sarsa(&env,Qe,&cfg,&rng); env.destroy(&env);
    rl_env_gridworld(&env,4,4,0,NULL,0,0.0); rl_rng_seed(&rng,7);
    double rl_=rl_sarsa_lambda(&env,Ql,&cfg,0.8,&rng); env.destroy(&env);
    printf("expected-sarsa tail=%.2f sarsa-lambda tail=%.2f\n",re,rl_);
    CHECK("Expected SARSA learns (return>=-7)", re>=-7);
    CHECK("SARSA(lambda) learns (return>=-7)", rl_>=-7);

    /* ---- Cliff walking: SARSA safer online than Q-learning ---- */
    double online_q=0,online_s=0; int seeds=10;
    for(int seed=0;seed<seeds;seed++){
        double Qc[192]={0}; RlTdConfig cc={0.5,1.0,0.1,0.1,500,1000};
        rl_env_gridworld(&env,12,4,1,NULL,0,0.0); rl_rng_seed(&rng,500+seed);
        /* tail return approximates online performance incl. exploration */
        online_q+=rl_q_learning(&env,Qc,&cc,&rng)/seeds; env.destroy(&env);
        memset(Qc,0,sizeof Qc);
        rl_env_gridworld(&env,12,4,1,NULL,0,0.0); rl_rng_seed(&rng,500+seed);
        online_s+=rl_sarsa(&env,Qc,&cc,&rng)/seeds; env.destroy(&env);
    }
    printf("cliff online tail return: Q-learning=%.1f SARSA=%.1f\n",online_q,online_s);
    CHECK("cliff: SARSA safer online than Q-learning", online_s>online_q);

    /* ---- Prediction on chain: TD(0), n-step, TD(lambda) boundaries ---- */
    RlMdp ch; rl_mdp_chain(&ch,10,0.1,0.95);
    int right[10]; for(int s=0;s<10;s++) right[s]=1;
    double Vt[10]={0}; rl_policy_eval_linear(&ch,right,Vt);
    printf("chain true V[0]=%.3f V[5]=%.3f\n",Vt[0],Vt[5]);
    RlTdConfig pc={0.05,0.95,0,0,20000,200};
    double errs[4];
    for(int variant=0;variant<4;variant++){
        double Vp[10]={0};
        rl_env_chain(&env,10,0.1); rl_rng_seed(&rng,99);
        if(variant==0) rl_td0_eval(&env,right,Vp,&pc,&rng);
        else if(variant==1) rl_nstep_td_eval(&env,right,Vp,&pc,4,&rng);
        else if(variant==2) rl_td_lambda_eval(&env,right,Vp,&pc,0.0,&rng);
        else rl_td_lambda_eval(&env,right,Vp,&pc,1.0,&rng);
        env.destroy(&env);
        double e=0; for(int s=0;s<9;s++) e=fmax(e,fabs(Vp[s]-Vt[s])); errs[variant]=e;
    }
    printf("prediction max err: TD0=%.3f n-step4=%.3f TD(l=0)=%.3f TD(l=1)=%.3f\n",
           errs[0],errs[1],errs[2],errs[3]);
    CHECK("TD(0) prediction err < 0.15", errs[0]<0.15);
    CHECK("n-step TD prediction err < 0.15", errs[1]<0.15);
    CHECK("TD(lambda=0) err < 0.15", errs[2]<0.15);
    CHECK("TD(lambda=1) err < 0.25", errs[3]<0.25);
    rl_mdp_free(&ch);

    /* ---- generic env interface (Phase 2 reuse) ---- */
    RlEnv gen; rl_env_gridworld_generic(&gen,4,4,0,0.0);
    double obs[16]; rl_rng_seed(&rng,1); gen.reset(&gen,&rng,obs);
    int done=0,steps=0; double tot_r=0;
    while(!done&&steps<50){ int s=0; for(int i=0;i<16;i++) if(obs[i]>0.5)s=i;
        int a=(s%4<3)?1:0; /* right along bottom, then up */ tot_r+=gen.step(&gen,a,&rng,obs,&done); steps++; }
    printf("generic env: steps=%d return=%.0f done=%d\n",steps,tot_r,done);
    CHECK("generic env reaches goal in 6 steps", done&&steps==6&&tot_r==-6);
    gen.destroy(&gen);

    printf(fails?"\n%d FAILURES\n":"\nALL PASS\n",fails);
    return fails?1:0;
}
