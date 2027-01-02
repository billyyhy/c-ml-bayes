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
- **LinTS meta-labeler** (`src/lints.c`): linear contextual
  Thompson sampling for take/skip decisions on a primary signal
  (see its section below).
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
- **Policy handle + checkpoint** (`src/policy.c`):
  `rl_ppo_train_policy` / `rl_dqn_train_policy` run the identical
  training/eval/RNG sequence as `rl_ppo_train` / `rl_dqn_train`
  (verified: same seed => identical stats) and additionally return
  an opaque `RlPolicy` owning a deep copy of the trained net and
  of `cfg->obs_scale`. `rl_policy_act` (PPO greedy/sample, DQN
  argmax Q), `rl_policy_action_probs` (PPO), `rl_policy_q_values`
  (DQN), `rl_policy_value` (PPO critic) take raw observations.
  `rl_policy_save`/`rl_policy_load` use a binary checkpoint
  (magic + version + kind/dims + obs_scale + weights, native byte
  order -- same-platform format, no checksum); load validates
  magic, version, kind, dims, nout consistency, exact file size
  and finite weights/scale, returning NULL on any mismatch.
  A2C/DDPG/TD3/SAC have no policy handle yet.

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
- **TD3 Pendulum 3 seeds** eval -170 / -160 / -148, median -160
  (15k steps; gate is the median, not the mean -- seed outcomes are
  heavy-tailed, and under CI flags `-O2` generic the same seeds give
  -432 / -163 / -152, median -163 but mean -249: one failed run
  should not fail the suite, nor should the gate be a coin flip).
  **DDPG Pendulum** eval -142 (1 seed, 15k steps).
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

## LinTS contextual meta-labeler

Linear contextual Thompson sampling (Agrawal & Goyal form) as a
meta-labeler: a primary signal proposes a trade with context
`x` in R^d (d configurable, 3-5 typical, e.g.
`[1, signal strength, vol regime, ...]` -- supply the intercept as
`x[0]=1`, standardize the rest), and LinTS decides take/skip.
Reward model `r = x'w + eps`, `eps ~ N(0, sigma2)`, with `r` the
realized R-multiple at exit.

- **Posterior**: `w ~ N(w_hat, v^2 sigma2 B^-1)`, `w_hat = B^-1 f`
  (exactly `N(w_hat, v^2 B^-1)` at the default `sigma2=1`;
  `sigma2` only rescales exploration width `v`, default 1).
  Discounted update on exit only: `B <- gamma B + x x'`,
  `f <- gamma f + r x`. `gamma` default 0.98 = effective memory
  ~50 *updates* (only taken trades update, so the calendar horizon
  is longer when take rate is low). `gamma=1` is exact Bayesian
  linear regression; `gamma<1` is a discounted pseudo-posterior
  for drifting `w` -- it never fully concentrates, so exploration
  never switches off (cost measured below).
- **Informative prior**: `B0 = lambda I`, `f0 = lambda w0`, i.e.
  `w ~ N(w0, sigma2/lambda I)`. `w0` can come from a backtest;
  `lambda` is its strength in pseudo-observations. The prior is
  discounted too and washes out. A wrong strong prior hurts
  (measured below) -- `lambda` is a claim, not a free lunch.
- **Optional Normal-Inverse-Gamma** (`use_nig`): `sigma2` unknown,
  `sigma2 ~ InvGamma(a0,b0)` prior (defaults 2, 1; prior mean 1),
  `w|sigma2 ~ N(w0, sigma2/lambda I)`. Maintaining
  `q <- gamma q + r^2` and discounted count `n_eff`, the
  pseudo-posterior is `a = a0 + n_eff/2`,
  `b = b0 + (q - f'w_hat)/2`; each decide samples
  `sigma2 = b/Gamma(a,1)`, then `w`. Exact conjugacy only at
  `gamma=1`. Use it when the R-multiple noise scale is unknown or
  drifting; fixed `sigma2` is one less moving part when known.
- **Protocol (selective labels)**: `decide` samples `w_tilde`,
  returns `score = x'w_tilde` and `take = score > threshold`
  (strict; put transaction costs in `threshold`, e.g. 0.05R).
  `decide` does not update. `update(x, r)` is called **only when a
  taken trade exits**, with realized R. Skipped trades have no
  observed counterfactual and must not be updated -- bandit
  feedback; Thompson exploration is what keeps marginal contexts
  sampled. Caveats: labels arrive delayed (concurrently open
  trades are all decided under one posterior), the model is
  linear in the supplied context, and this learns take/skip only,
  not direction or sizing. `v=0` is posterior-mean greedy (with
  `w0=0` it never takes at threshold 0 -- the cold-start deadlock).
  The handle owns its RNG; a seed reproduces a decide sequence
  exactly and `reset` replays it.

```c
RlLinTSConfig cfg = rl_lints_config_default(4); /* gamma .98, v 1 */
cfg.w0 = w_backtest; cfg.lambda = 10.0; cfg.seed = 42;
RlLinTS *ts = rl_lints_create(&cfg);
double score; int take;
rl_lints_decide(ts, x, 0.05, &score, &take);   /* at signal time */
if (take) { /* ... trade exits with realized R ... */
    rl_lints_update(ts, x, realized_R); }
```

### LinTS verification (synthetic, `tests/test_lints.c`)

Context `x=[1,N(0,1)^3]`, `w*=[-0.2,0.8,-0.5,0.4]`, reward
`x'w*+N(0,1)` if taken, expected regret vs oracle (take iff
`x'w*>0`), 40 seeds, common random numbers across policies:

- **Stationary, 2000 rounds**: LinTS (`gamma=1`) cumulative regret
  **21.8**, posterior-mean greedy 48.6, random take/skip 831.2.
  LinTS at the default `gamma=0.98` pays 62.3 -- discounting costs
  regret when nothing shifts, the price of the next bullet.
- **Regime shift** (`w*` flips sign at round 1000): post-shift
  regret rounds 1000-2000 is **88.9** at `gamma=0.98` vs **687.6**
  at `gamma=1` -- the concentrated posterior almost never takes
  the newly-good contexts, so selective labels starve it.
- **Informative prior** (first 200 rounds, `gamma=0.98`): flat
  prior regret 15.10, `w0=w*` with `lambda=10` cuts it to 7.48,
  but a wrong prior `w0=-w*` at the same strength raises it to
  36.99.
- Exact posterior arithmetic (incl. discounted `gamma=0.5` hand
  case); prior decide take-fraction 0.501 with sampled-score
  variance 1.007 (theory 0.5 / 1.0); NIG recovers
  `sigma2_mean=4.049` (true 4) after 2000 updates; same-seed and
  reset sequences bitwise identical; NaN/bad-config rejection
  leaves state unchanged. Python binding reproduces the ridge
  posterior vs NumPy to 1e-16 and the regret ordering
  (21.9 / 53.9 / 828.3 over 20 seeds, NumPy context stream).


## Python binding

`python/librl.py` (ctypes + numpy) binds the whole public API:
bandits, the LinTS meta-labeler, MDP dynamic programming, tabular TD, the built-in envs
(gridworld/chain tabular, CartPole/one-hot gridworld generic,
Pendulum/LQR continuous), custom Python envs for the discrete
trainers, PPO/DQN policy handles with checkpointing, the
GAE/PPO/SAC helpers, `lqr_optimal`, and all six deep trainers. It loads `librl.dll`/`.so`/`.dylib` from
the directory above `python/` (override with `LIBRL_SO`; on Windows
the folder is registered via `os.add_dll_directory`). Every C
function is declared with `argtypes`/`restype` and opaque handles
are `c_void_p`, so no pointer is ever truncated by ctypes.

```python
import sys; sys.path.insert(0, "python")
import librl as rl

b = rl.Bandit("thompson", k=5)
regret = b.run_bernoulli([0.1, 0.3, 0.5, 0.7, 0.9], 2000, seed=1000)

mdp = rl.Mdp.gridworld(4, 4, slip=0.1, gamma=0.99)   # or Mdp.from_arrays(P, R)
V, policy = mdp.value_iteration()

env = rl.TabEnv.gridworld(4, 4)
Q, tail_return = rl.q_learning(env, episodes=30000, seed=42)

ts = rl.LinTS(4, seed=42)                    # meta-labeler
score, take = ts.decide([1.0, 0.8, -0.3, 0.1])
if take: ts.update([1.0, 0.8, -0.3, 0.1], 1.7)  # realized R at exit

stats = rl.train_ppo("cartpole", seed=200)   # eval_return 200.0
stats = rl.train_sac("pendulum", seed=400)   # eval_return ~-154
```

Trainer defaults are exactly the verified C-test configs above
(including per-env `obs_scale` and the LQR variants); any config
field can be overridden by keyword, e.g.
`rl.train_dqn(seed=100, total_steps=60000)`. Trainers return a
stats dict (`eval_return`, `train_first`/`train_last`, `episodes`,
`steps`, plus PPO `approx_kl`/`clip_frac` and SAC
`alpha`/`entropy`). `tests/test_python.py` (run by `make test`)
reproduces the C numbers under the same seeds/protocol: bandit
regret means identical to the C test (eps 115.9, UCB 18.4, Thompson
16.0, softmax 98.4), VI V=20 analytic, PI=VI on the stochastic
gridworld, Q-learning greedy-optimal 15/15, PPO CartPole eval
200.0, SAC Pendulum eval -153.9 (seed 400); DQN/A2C/DDPG/TD3 get
shortened smoke runs there — their full multi-seed quality numbers
are the C tests' above, not re-asserted in Python.

Custom Python environments and policy checkpointing are exposed
for the discrete trainers:

```python
class ChainEnv(rl.CustomEnv):
    obs_dim = 1
    n_actions = 2
    def reset(self, seed):
        self.x = 0
        return [0.0]
    def step(self, action):
        self.x = max(0, min(4, self.x + (1 if action == 1 else -1)))
        done = self.x == 4
        return [self.x / 4], (1.0 if done else -0.01), done

stats, policy = rl.train_ppo_policy(ChainEnv(), seed=1, hidden=32,
    rollout=256, epochs=4, minibatch=64, total_steps=8192,
    max_ep_steps=20, eval_episodes=20)   # eval 0.97 = optimal
policy.act([0.0])        # 1 (right); policy.probs([0.0]) ~ [0.002, 0.998]
policy.save("policy.bin")
policy2 = rl.Policy.load("policy.bin")   # probs bitwise identical
```

`train_ppo`/`train_dqn` accept a custom env (subclass
`rl.CustomEnv` or duck-type `obs_dim`/`n_actions`/`reset(seed)`/
`step(action)`) and keep returning the stats dict;
`return_policy=True` (or `train_ppo_policy`/`train_dqn_policy`)
returns `(stats, Policy)`. `train_a2c` accepts custom envs too
(stats only). `Policy` offers `act`/`probs` (PPO) / `q_values`
(DQN) / `value` (PPO) / `save` / `Policy.load`; wrong-kind calls
and corrupt/truncated/missing checkpoints raise `ValueError`.
Reset seeds are derived deterministically from the training seed
plus a reset counter (eval episodes reuse the same env object);
custom envs get no default `obs_scale`. An exception inside
`reset`/`step` cannot unwind through C: it is captured, the run
finishes on dummy transitions, and the original exception is
re-raised chained -- debug envs on a short `total_steps` first.

Callback cost, measured (median of 3, trivial 4-dim custom env vs
built-in CartPole at identical config, so the difference is the
ctypes callback + Python `step`): the bridge itself is
~11 us/step (A2C hidden=8: 11.4 vs 0.7 us/step end-to-end); at
hidden=32, PPO 26.5 vs 12.0 us/step (~2.2x) and DQN 34.0 vs
27.4 us/step (~1.2x, gradient-dominated). A heavier Python env
widens the gap; built-in envs remain the fast path.

There is deliberately no batch/vectorized env interface yet: the
C trainers are single-env loops interleaving action selection,
env stepping and updates (PPO rollout collection, DQN
epsilon-greedy + replay insertion), so batching needs a new C
trainer API taking a vector env (reset all / step an action array
-> obs/reward/done arrays), with numpy arrays crossing the
boundary so one callback serves N envs -- that is the planned
route if custom-env throughput matters. Feeding precomputed
transition arrays to DQN would be offline RL (different data
distribution, no online exploration), not a batch version of the
online trainer, and is not offered under that name.

Remaining scope limits: no policy handles for A2C/DDPG/TD3/SAC,
no custom continuous-action envs, internal MLP unbound.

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
as terminal in A2C/PPO GAE (slight bias at cap). Bandit Thompson sampling assumes Bernoulli rewards; LinTS assumes
a linear-Gaussian R-multiple model, learns only from taken trades
(selective labels, delayed exits), and at gamma<1 is a discounted
pseudo-posterior, not exact Bayes. No prioritized replay, dueling heads, or
n-step DQN returns yet. RL on non-stationary real systems (e.g.
markets) violates the MDP assumptions these methods rely on —
research use only, no live-trading claims.

## Windows / CMake (untested on Windows)

The Makefile detects Windows/MinGW (`$(OS)`/uname) and builds
`librl.dll` + `.exe` tests without `-lm`; macOS gets `.dylib`,
Linux is unchanged. A `CMakeLists.txt` (standalone or via the
top-level c-ml-bayes one) covers MinGW/MSVC/Linux: C11, optional
OpenMP (`-DCML_OPENMP=OFF` for serial), tests via CTest. Windows
has **not been tested yet** (no Windows CI); MSYS2/MinGW is the
intended route — see the top-level README "Windows" section. No OpenMP in this library, so no `libgomp-1.dll` dependency. The Python binding searches `.dll`/`.so`/`.dylib` and registers the DLL folder via `os.add_dll_directory`.
