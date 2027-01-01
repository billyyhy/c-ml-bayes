# librl

Reinforcement learning in pure C (libm only). Phase 1: bandits,
dynamic programming, tabular TD. Phase 2: deep RL (DQN, A2C, PPO). Phase 3: continuous control
(DDPG, TD3, SAC).
Part of the c-ml-bayes project.

## Modules

- **Bandits** (`src/bandit.c`): epsilon-greedy, UCB1 (exploration
  coefficient configurable; the textbook sqrt(2) over-explores badly
  at small reward gaps), Thompson sampling (Beta posterior),
  softmax/Boltzmann. Cumulative regret tracking. Includes the RNG
  (xorshift64*, normal and Beta samplers) used library-wide.
- **MDP + DP** (`src/mdp.c`): finite MDPs, iterative and exact
  (linear-solve) policy evaluation, policy iteration, value
  iteration, Bellman optimality residual.
- **Environments** (`src/envs.c`): gridworld (slip/stochastic
  transitions, walls, Sutton & Barto cliff walking), chain MDP,
  each as both a tabular env and an MDP (DP ground truth). A generic
  `RlEnv` interface (double-vector observations, discrete actions)
  is defined now so Phase 2 deep RL reuses it unchanged.
- **Tabular TD** (`src/td.c`): Q-learning, SARSA, Expected SARSA,
  SARSA(lambda) with accumulating traces; prediction via TD(0),
  n-step TD, TD(lambda). Epsilon decays linearly over training.

## Usage

```c
#include "rl.h"
RlTabEnv env; rl_env_gridworld(&env, 4, 4, 0, NULL, 0, 0.0);
double Q[64] = {0};
RlTdConfig cfg = {0.2, 0.99, 1.0, 0.01, 30000, 100}; /* alpha,gamma,eps0,eps1,episodes,max_steps */
RlRng rng; rl_rng_seed(&rng, 42);
double tail_return = rl_q_learning(&env, Q, &cfg, &rng);
```

```sh
make test
```

## Verification

Bandit regret ordering over 60 seeds (Thompson 16.0, UCB 18.4,
softmax 98.4, epsilon-greedy 115.9 cumulative regret over 2000
pulls, 5 Bernoulli arms); value iteration vs analytic solution
(V=20 exactly); policy iteration = value iteration on a stochastic
gridworld (max diff 4e-14); Q-learning recovers the DP-optimal Q
(max error < 0.001 after 30k episodes, greedy action optimal in
15/15 states); cliff walking reproduces the textbook result —
SARSA's online return (-28.9) beats Q-learning's (-50.2) because
Q-learning learns the cliff-edge optimal path and falls during
exploration; TD(0)/n-step/TD(lambda) prediction vs exact linear
solve (max error ~0.01), including lambda=0 and lambda=1 boundaries.

## Deep RL (Phase 2)

- **Function approximation**: a small internal MLP (`src/nn.c`,
  2 hidden ReLU layers, manual backprop, Adam, grad clipping).
  Deliberately NOT linked against libml: its tensor API has no
  exp/log/gather ops, so PPO's log-prob/entropy losses cannot be
  expressed with it; a ~200-line MLP gives exact gradient control
  and keeps librl dependency-free. Actor-critic uses a shared trunk
  with concatenated [logits, value] output head.
- **DQN** (`src/dqn.c`): replay buffer, target network (hard or
  soft update), linear epsilon decay, Huber loss, Double DQN switch.
  Episode-cap truncation bootstraps; only true terminals zero target.
- **A2C** (`src/a2c.c`): GAE, entropy bonus, value loss.
- **PPO** (`src/ppo.c`): clipped surrogate, GAE, multi-epoch
  minibatch updates, per-minibatch advantage normalization, LR
  annealing, approx-KL (Schulman k3) and clip-fraction monitoring.
- **CartPole** env (classic gym dynamics) plus gridworld one-hot obs
  via the Phase 1 `RlEnv` interface.

```c
RlEnv env; rl_env_cartpole(&env);
double scale[4]={2.4,3.0,0.2095,3.0};
RlPpoConfig cfg={64,2.5e-3,0.99,0.95,0.01,0.5,0.5,0.2,
                 2048,10,64,100000,200,100,scale};
RlRng rng; rl_rng_seed(&rng,200); RlTrainStats st;
double eval = rl_ppo_train(&env,&cfg,&rng,&st); /* mean return, 100 eps */
```

### Deep RL verification (CartPole, 200-step cap, solved = eval >= 195
over 100 episodes; 3 seeds each, all reported)

- **PPO solves 3/3 seeds**: eval 200.0 / 200.0 / 198.2
  (100k steps, ~15 s/seed). Final approx-KL 0.0002-0.0044,
  clip fraction <= 0.04.
- **DQN solves 1/3 seeds**: eval 107.7 / 200.0 / 98.1, mean 135.3
  (60k steps). Classic DQN seed instability / plateau around
  90-120 on CartPole; several hyperparameter variants (soft target,
  lower LR, longer training) did not fix it reliably. Reported
  honestly rather than cherry-picked; PPO is the reliable solver
  in this library.
- **A2C gridworld** (4x4 one-hot): train return -51.5 -> -6.1,
  eval -6.0 = optimal path length.
- GAE vs hand-computed cases (lambda 0/1, terminal cut); PPO
  clipped surrogate and approx-KL unit-tested; random-policy
  CartPole return 21.0 matches the known ~22.

## Continuous control (Phase 3)

- **Environments** (`src/cenvs.c`): Pendulum (gym classic dynamics,
  obs [cos, sin, theta_dot], torque [-2,2], random policy ~-1257
  over 200 steps) and a damped discrete LQR double integrator
  (A=[[.95,.1],[0,.95]], B=[[.005],[.1]], cost x'x+0.5u^2, u in
  [-5,5], terminal safety bound |x_i|>10). `rl_lqr_optimal` solves
  the discounted DARE by iteration, giving analytic ground truth:
  K=[0.602, 1.304], optimal mean return -5.14 over 100 steps from
  x~U[-1,1]^2 (zero policy -13.9). Trainers use normalized [-1,1]
  actions internally; episode-cap truncation bootstraps.
- **DDPG** (`src/ddpg.c`): deterministic actor, single critic,
  soft target updates, OU or Gaussian exploration noise.
- **TD3** (`src/td3.c`): twin critics with min target, delayed
  policy updates, target policy smoothing.
- **SAC** (`src/sac.c`): squashed-Gaussian actor with
  reparameterization, twin Q, entropy temperature alpha fixed or
  auto-tuned to target entropy (-act_dim default). Log-prob and
  actor-gradient helpers are public for testing.

```c
RlCEnv env; rl_cenv_pendulum(&env);
double scale[3]={1,1,8};
RlSacConfig cfg={64,1e-3,1e-3,0.99,0.005,0.2,1,0,3e-4,
                 50000,32,1000,1,15000,200,50,scale,0.1};
RlRng rng; rl_rng_seed(&rng,400); RlTrainStats st;
double eval = rl_sac_train(&env,&cfg,&rng,&st);
```

### Continuous-control verification (all seeds reported)

- **SAC Pendulum 3/3 seeds** eval -153 / -137 / -146 (15k steps,
  50 eval episodes; random -1257). Auto-alpha shrinks 0.2 -> ~0.01,
  final entropy -0.7..-1.0 vs target -1.
- **TD3 Pendulum** eval -170, **DDPG Pendulum** eval -142
  (1 seed each, 15k steps).
- **SAC LQR 2 seeds** eval -5.32 / -5.26 vs analytic optimum
  -5.14: cost within 4% of optimal (12k steps, 200 eval episodes).
- **TD3 LQR** -7.8, **DDPG LQR** -8.7 (1 seed each; zero policy
  -13.9, optimum -5.14) — both stabilize, neither matches SAC here.
- SAC actor gradient and deterministic-actor gradient vs finite
  differences (max err <1e-6); squashed-Gaussian log-prob vs
  closed form; DARE K vs known solution; fixed-alpha SAC leaves
  alpha exactly unchanged.
- Honest note: an undamped LQR variant (A diag 1.0, R=0.1,
  u in [-10,10]) defeated all three algorithms (best eval ~-22 vs
  optimum -9.1, some runs diverged) — unbounded quadratic cost plus
  bootstrapping is genuinely hard for these methods at this scale.
  The shipped damped LQR is the verified configuration.

## Roadmap

- Model-based methods, offline RL evaluation, prioritized replay.

## Limitations (honest)

Tabular methods scale as |S|x|A| memory; sample efficiency is poor
by construction. Single-environment throughout (no parallel/
vectorized rollouts, so sample throughput is limited), and seed
variance is real — see DQN numbers above. Continuous control is
hyperparameter-sensitive (reward scale and obs scale matter a lot;
the configs in tests/test_cont.c are the verified ones) and
sample-inefficient by modern standards (no n-step returns,
prioritized replay, or update-to-data ratio >1). MLP is fixed 2-hidden-layer
ReLU; no CNN/attention encoders. Truncation at episode cap is treated
as terminal in A2C/PPO GAE (slight bias at cap). Thompson sampling
assumes Bernoulli rewards. No prioritized replay, dueling heads, or
n-step DQN returns yet. RL on non-stationary real systems (e.g.
markets) violates the MDP assumptions these methods rely on —
research use only, no live-trading claims.
