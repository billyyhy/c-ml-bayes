#include "rl.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static int fails=0;
#define CHECK(name,cond) do{ printf("%-46s %s\n",name,(cond)?"PASS":"FAIL"); if(!(cond))fails++; }while(0)
static double scale_cp[4]={2.4,3.0,0.2095,3.0};

int main(void){
    /* ---- GAE hand-computed ----
       rewards all 1, values all 0, gamma=1, lambda=1, no dones, last_v=0
       => adv[t] = remaining steps: 3,2,1 ; ret same. */
    { double r[3]={1,1,1},v[3]={0,0,0},adv[3],ret[3]; int dn[3]={0,0,0};
      rl_gae(r,v,dn,0,1.0,1.0,3,adv,ret);
      CHECK("GAE lambda=1 hand-computed", fabs(adv[0]-3)<1e-12&&fabs(adv[1]-2)<1e-12&&fabs(adv[2]-1)<1e-12);
      /* lambda=0 => adv = delta = r + gamma*V' - V */
      double v2[3]={0.5,0.5,0.5};
      rl_gae(r,v2,dn,0.5,0.9,0.0,3,adv,ret);
      CHECK("GAE lambda=0 = TD residual", fabs(adv[0]-(1+0.9*0.5-0.5))<1e-12);
      /* terminal cuts bootstrap */
      int dn2[3]={0,1,0};
      rl_gae(r,v,dn2,0,1.0,1.0,3,adv,ret);
      CHECK("GAE terminal cut", fabs(adv[1]-1)<1e-12&&fabs(adv[0]-2)<1e-12); }
    /* ---- PPO clip unit ---- */
    CHECK("PPO surrogate unclipped", fabs(rl_ppo_clipped_surrogate(1.1,2.0,0.2)-2.2)<1e-12);
    CHECK("PPO surrogate clipped pos adv", fabs(rl_ppo_clipped_surrogate(1.5,2.0,0.2)-2.4)<1e-12);
    CHECK("PPO surrogate clipped neg adv", fabs(rl_ppo_clipped_surrogate(0.5,-2.0,0.2)+1.6)<1e-12);
    CHECK("PPO surrogate pessimistic", fabs(rl_ppo_clipped_surrogate(0.5,2.0,0.2)-1.0)<1e-12);
    CHECK("approx KL at logratio 0", fabs(rl_ppo_approx_kl(0))<1e-15);
    CHECK("approx KL positive", rl_ppo_approx_kl(0.1)>0&&rl_ppo_approx_kl(-0.1)>0);
    /* ---- CartPole dynamics sanity: random policy dies fast ---- */
    { RlEnv env; rl_env_cartpole(&env); RlRng rng; rl_rng_seed(&rng,7);
      double obs[4],tot=0;
      for(int ep=0;ep<50;ep++){ env.reset(&env,&rng,obs); int done=0,steps=0;
          while(!done&&steps<200){ tot+=env.step(&env,rl_rng_int(&rng,2),&rng,obs,&done); steps++; } }
      printf("cartpole random policy mean return %.1f\n",tot/50);
      CHECK("cartpole random ~22", tot/50>10&&tot/50<40);
      env.destroy(&env); }

    /* ---- DQN CartPole, 3 seeds (no cherry-picking: report all) ---- */
    int dqn_solved=0; double dqn_mean=0;
    for(int seed=0;seed<3;seed++){
        RlEnv env; rl_env_cartpole(&env);
        RlDqnConfig cfg={64,1e-3,0.99,1.0,0.01,10000,10000,64,1000,4,
                         500,0.005,1,60000,200,100,scale_cp};
        RlRng rng; rl_rng_seed(&rng,100+seed); RlTrainStats st;
        double ev=rl_dqn_train(&env,&cfg,&rng,&st);
        printf("DQN seed %d eval %.1f train first %.1f last %.1f eps %d\n",
               seed,ev,st.train_first,st.train_last,st.episodes);
        if(ev>=195)dqn_solved++; dqn_mean+=ev/3;
        env.destroy(&env);
    }
    printf("DQN solved %d/3 seeds, mean eval %.1f (PPO is the reliable solver here)\n",dqn_solved,dqn_mean);
    CHECK("DQN learns CartPole (mean eval >= 90)", dqn_mean>=90);

    /* ---- PPO CartPole, 3 seeds ---- */
    int ppo_solved=0;
    for(int seed=0;seed<3;seed++){
        RlEnv env; rl_env_cartpole(&env);
        RlPpoConfig cfg={64,2.5e-3,0.99,0.95,0.01,0.5,0.5,0.2,
                         2048,10,64,100000,200,100,scale_cp};
        RlRng rng; rl_rng_seed(&rng,200+seed); RlTrainStats st;
        double ev=rl_ppo_train(&env,&cfg,&rng,&st);
        printf("PPO seed %d eval %.1f train first %.1f last %.1f kl %.4f clip %.3f\n",
               seed,ev,st.train_first,st.train_last,st.approx_kl,st.clip_frac);
        if(ev>=195)ppo_solved++;
        env.destroy(&env);
    }
    CHECK("PPO solves CartPole >=2/3 seeds", ppo_solved>=2);

    /* ---- A2C gridworld one-hot: learning curve improvement ---- */
    { RlEnv env; rl_env_gridworld_generic(&env,4,4,0,0.0);
      RlA2cConfig cfg={64,1e-3,0.99,0.95,0.01,0.5,0.5,128,60000,100,50,NULL};
      RlRng rng; rl_rng_seed(&rng,300); RlTrainStats st;
      double ev=rl_a2c_train(&env,&cfg,&rng,&st);
      printf("A2C gridworld eval %.1f train first %.1f last %.1f\n",
             ev,st.train_first,st.train_last);
      CHECK("A2C gridworld improves", st.train_last>st.train_first+5);
      CHECK("A2C gridworld near-optimal (opt -6)", ev>-12);
      env.destroy(&env); }

    printf(fails? "\n%d FAILURES\n":"\nALL PASS\n",fails);
    return fails?1:0;
}
