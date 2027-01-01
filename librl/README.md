# librl

Reinforcement learning in pure C (libm only). Phase 1: bandits,
dynamic programming, and tabular temporal-difference methods.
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

## Roadmap

- Phase 2: deep RL on libml tensors — DQN (replay buffer, target
  network), A2C, PPO; function approximation for larger state spaces.
- Phase 3: continuous control (DDPG/TD3/SAC-style), model-based
  methods, offline RL evaluation.

## Limitations (honest)

Tabular methods scale as |S|x|A| memory and need many visits per
state-action pair — sample efficiency is poor by construction and
continuous/large state spaces are out of scope until Phase 2.
Thompson sampling assumes Bernoulli rewards (Beta posterior).
Bandit regret guarantees are asymptotic; finite-time performance
depends heavily on hyperparameters (see UCB note above). No
parallel/vectorized environments yet. RL on non-stationary real
systems (e.g. markets) violates the MDP assumptions these methods
rely on — research use only, no live-trading claims.
