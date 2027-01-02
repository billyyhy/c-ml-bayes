import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import numpy as np
import librl as rl

fails = 0
def check(name, cond):
    global fails
    print(f"{name:<46} {'PASS' if cond else 'FAIL'}")
    if not cond: fails += 1

# --- bandits: same protocol/seeds as tests/test_rl.c, so the regret
# means must reproduce the C numbers (eps 115.9, UCB 18.4,
# Thompson 16.0, softmax 98.4 over 2000 pulls, 60 seeds) ---
p = [0.1, 0.3, 0.5, 0.7, 0.9]
reg = {}
for kind in ("eps_greedy", "ucb1", "thompson", "softmax"):
    total = 0.0
    for seed in range(60):
        b = rl.Bandit(kind, 5)
        total += b.run_bernoulli(p, 2000, seed=1000 + seed) / 60
        b.close()
    reg[kind] = total
print("regret eps=%.1f ucb=%.1f thompson=%.1f softmax=%.1f"
      % (reg["eps_greedy"], reg["ucb1"], reg["thompson"], reg["softmax"]))
check("bandit regret = C values", abs(reg["eps_greedy"] - 115.9) < 0.15
      and abs(reg["ucb1"] - 18.4) < 0.15
      and abs(reg["thompson"] - 16.0) < 0.15
      and abs(reg["softmax"] - 98.4) < 0.15)
check("Thompson/UCB regret < eps-greedy",
      reg["thompson"] < reg["eps_greedy"] and reg["ucb1"] < reg["eps_greedy"])

# manual select/update path
b = rl.Bandit("eps_greedy", 3, param=0.0)
rng = rl.Rng(1)
for _ in range(50):
    arm = b.select(rng)
    b.update(arm, 1.0 if arm == 2 else 0.0)
check("bandit counts sum to t", b.counts.sum() == b.t == 50)
b.close()

# --- DP analytic: 1 state, self-loop r=1/2, gamma=.9 => V*=20 ---
m = rl.Mdp(1, 2, gamma=0.9)
m.set(0, 0, 0, 1.0, 1.0); m.set(0, 1, 0, 1.0, 2.0)
V, pol = m.value_iteration(tol=1e-12)
check("VI analytic V=20", abs(V[0] - 20.0) < 1e-8 and pol[0] == 1)
check("Bellman residual ~0", m.bellman_residual(V) < 1e-8)
V2, pol2 = m.policy_iteration()
check("PI = VI (analytic)", abs(V2[0] - V[0]) < 1e-8 and pol2[0] == pol[0])
check("linear eval V=10 for r=1 policy",
      abs(m.policy_eval([0])[0] - 10.0) < 1e-10)
check("iterative eval = linear eval",
      abs(m.policy_eval([0], method="iter", tol=1e-12)[0] - 10.0) < 1e-8)
m.close()

# from_arrays round-trip of the same MDP
P = np.zeros((1, 2, 1)); P[0, :, 0] = 1.0
m = rl.Mdp.from_arrays(P, [[1.0, 2.0]], gamma=0.9)
check("from_arrays VI V=20", abs(m.value_iteration()[0][0] - 20.0) < 1e-8)
check("P/R copies", m.P.shape == (1, 2, 1) and m.R[0, 1] == 2.0)
m.close()

# --- DP gridworld: PI vs VI, stochastic (C: V[start]=-6.39) ---
g = rl.Mdp.gridworld(4, 4, slip=0.1, gamma=0.99)
Vg, _ = g.value_iteration(tol=1e-12)
Vg2, _ = g.policy_iteration()
print("gridworld V[start]=%.3f PI-VI maxdiff=%.2e"
      % (Vg[12], np.abs(Vg - Vg2).max()))
check("PI = VI on stochastic gridworld", np.abs(Vg - Vg2).max() < 1e-8)
check("gridworld V[start] in (-8,-4)", -8 < Vg[12] < -4)
g.close()

# --- Q-learning converges to DP optimum (4x4 deterministic, seed 42) ---
gd = rl.Mdp.gridworld(4, 4, gamma=0.99)
Vd, _ = gd.value_iteration(tol=1e-12)
env = rl.TabEnv.gridworld(4, 4)
Q, tail = rl.q_learning(env, alpha=0.2, gamma=0.99, eps0=1.0, eps1=0.01,
                        episodes=30000, max_steps=100, seed=42)
qerr = np.abs(Q.max(axis=1)[:15] - Vd[:15]).max()
agree = sum(gd.q(Vd, s, int(np.argmax(Q[s]))) > Vd[s] - 1e-9
            for s in range(15))
print("Q-learning tail=%.2f max|Q*-V*|=%.3f optimal-action %d/15"
      % (tail, qerr, agree))
check("Q-learning max Q error < 0.35", qerr < 0.35)
check("Q-learning greedy optimal >=14/15", agree >= 14)
check("Q-learning tail return >= -7", tail >= -7)
env.close(); gd.close()

# Expected SARSA + SARSA(lambda) smoke (same config as C test)
for name, fn in (("expected_sarsa", rl.expected_sarsa),
                 ("sarsa_lambda", rl.sarsa_lambda)):
    env = rl.TabEnv.gridworld(4, 4)
    _, tail = fn(env, episodes=30000, seed=7)
    print("%s tail=%.2f" % (name, tail))
    check("%s learns (return>=-7)" % name, tail >= -7)
    env.close()

# --- prediction on chain vs exact linear solve ---
ch = rl.Mdp.chain(10, slip=0.1, gamma=0.95)
right = np.ones(10, dtype=int)
Vt = ch.policy_eval(right)
for name, fn, kw in (("TD(0)", rl.td0_eval, {}),
                     ("n-step4", rl.nstep_td_eval, {"n": 4}),
                     ("TD(lambda=0)", rl.td_lambda_eval, {"lambda_": 0.0}),
                     ("TD(lambda=1)", rl.td_lambda_eval, {"lambda_": 1.0})):
    env = rl.TabEnv.chain(10, slip=0.1)
    Vp, _ = fn(env, right, alpha=0.05, gamma=0.95, episodes=20000,
               max_steps=200, seed=99, **kw)
    err = np.abs(Vp[:9] - Vt[:9]).max()
    print("prediction %s max err=%.3f" % (name, err))
    check("%s prediction err < 0.25" % name, err < 0.25)
    env.close()
ch.close()

# --- env stepping: generic one-hot gridworld, optimal path 6 steps ---
env = rl.Env.gridworld(4, 4)
rng = rl.Rng(1)
obs = env.reset(rng)
done, steps, tot = False, 0, 0.0
while not done and steps < 50:
    s = int(np.argmax(obs))
    obs, r, done = env.step(1 if s % 4 < 3 else 0, rng)  # right, then up
    tot += r; steps += 1
check("generic env reaches goal in 6 steps",
      done and steps == 6 and tot == -6)
env.close()

# CartPole random policy ~22 (C test protocol, seed 7)
env = rl.Env.cartpole()
rng = rl.Rng(7)
tot = 0.0
for _ in range(50):
    env.reset(rng); done, steps = False, 0
    while not done and steps < 200:
        _, r, done = env.step(rng.randint(2), rng)
        tot += r; steps += 1
print("cartpole random policy mean return %.1f" % (tot / 50))
check("cartpole random ~22", 10 < tot / 50 < 40)
env.close()

# Pendulum random policy ~-1257; LQR optimal K / return (analytic)
K, Pmat = rl.lqr_optimal(1.0)
print("DARE K=[%.4f %.4f]" % (K[0], K[1]))
check("DARE K known", abs(K[0] - 0.6023) < 1e-3 and abs(K[1] - 1.3035) < 1e-3)
env = rl.CEnv.lqr()
rng = rl.Rng(999)
tot = 0.0
for _ in range(500):
    obs = env.reset(rng); done = False
    for _ in range(100):
        if done: break
        obs, r, done = env.step([-(K @ obs)], rng)
        tot += r
print("LQR optimal policy mean return %.2f" % (tot / 500))
check("LQR optimal return ~-5.14", -5.6 < tot / 500 < -4.7)
env.close()
env = rl.CEnv.pendulum()
rng = rl.Rng(999)
tot = 0.0
for _ in range(200):
    env.reset(rng)
    for _ in range(200):
        _, r, _ = env.step([-2 + 4 * rng.uniform()], rng)
        tot += r
print("pendulum random mean return %.1f" % (tot / 200))
check("pendulum random ~-1257", -1400 < tot / 200 < -1100)
env.close()

# --- GAE / PPO helpers vs hand-computed values ---
adv, ret = rl.gae([1, 1, 1], [0, 0, 0], [0, 0, 0],
                  last_value=0.0, gamma=1.0, lambda_=1.0)
check("GAE lambda=1 hand-computed", np.allclose(adv, [3, 2, 1]))
adv, _ = rl.gae([1, 1, 1], [0, 0, 0], [0, 1, 0],
                last_value=0.0, gamma=1.0, lambda_=1.0)
check("GAE terminal cut", abs(adv[1] - 1) < 1e-12 and abs(adv[0] - 2) < 1e-12)
check("PPO surrogate clipped",
      abs(rl.ppo_clipped_surrogate(1.5, 2.0, 0.2) - 2.4) < 1e-12
      and abs(rl.ppo_clipped_surrogate(0.5, 2.0, 0.2) - 1.0) < 1e-12)
check("approx KL at logratio 0", abs(rl.ppo_approx_kl(0.0)) < 1e-15)
lp, act = rl.squashed_gaussian_logprob([0.3], [-0.5], [0.0])
expect = 0.5 - 0.9189385332046727 - np.log(1 - np.tanh(0.3) ** 2)
check("SAC logprob closed form",
      abs(lp - expect) < 1e-12 and abs(act[0] - np.tanh(0.3)) < 1e-15)

# --- deep trainers: verified configs, one seed each (PPO/SAC are the
# reliable solvers; DQN/A2C/DDPG/TD3 get shortened smoke runs that
# only assert the API returns finite stats -- full multi-seed quality
# numbers live in the C tests / README) ---
st = rl.train_ppo("cartpole", seed=200)
print("PPO cartpole eval %.1f kl %.4f clip %.3f"
      % (st["eval_return"], st["approx_kl"], st["clip_frac"]))
check("PPO solves CartPole (eval>=195)", st["eval_return"] >= 195)

st = rl.train_sac("pendulum", seed=400)
print("SAC pendulum eval %.1f alpha %.3f entropy %.2f"
      % (st["eval_return"], st["alpha"], st["entropy"]))
check("SAC pendulum eval >-200", st["eval_return"] > -200)
check("SAC auto-alpha shrinks from 0.2", st["alpha"] < 0.1)

for name, fn, kw in (
        ("DQN", rl.train_dqn,
         dict(seed=100, total_steps=6000, warmup=500, eval_episodes=20)),
        ("A2C", rl.train_a2c,
         dict(seed=300, total_steps=8192, eval_episodes=20)),
        ("DDPG", rl.train_ddpg,
         dict(seed=400, total_steps=2000, warmup=300, eval_episodes=20)),
        ("TD3", rl.train_td3,
         dict(seed=400, total_steps=2000, warmup=300, eval_episodes=20))):
    st = fn(**kw)
    print("%s smoke eval %.1f steps %d" % (name, st["eval_return"],
                                           st["steps"]))
    check("%s smoke finite stats" % name,
          np.isfinite(st["eval_return"]) and st["steps"] > 0)

# --- custom env + policy checkpoint (PPO/DQN) ---
# 5-state chain, obs = position/4, action 0=left 1=right, +1 on
# reaching state 4 (terminal), -0.01/step otherwise.  Optimal
# return from state 0 is 0.97 (4 rights); random ~0.3-0.6.
import tempfile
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

st, pol = rl.train_ppo_policy(
    ChainEnv(), seed=1, hidden=32, rollout=256, epochs=4,
    minibatch=64, total_steps=8192, max_ep_steps=20, eval_episodes=20)
print("custom-env PPO chain eval %.3f" % st["eval_return"])
check("custom-env PPO learns chain (eval>0.9)", st["eval_return"] > 0.9)
check("PPO policy metadata", pol.kind == "ppo" and pol.obs_dim == 1
      and pol.n_actions == 2 and pol.hidden == 32)
probs = pol.probs([0.0])
check("PPO probs sum to 1, favour right",
      abs(probs.sum() - 1) < 1e-12 and probs[1] > 0.9)
check("PPO greedy act legal + optimal at start", pol.act([0.0]) == 1)
check("PPO sampled act legal",
      all(pol.act([0.0], greedy=False, seed=i) in (0, 1)
          for i in range(20)))
check("PPO value finite", np.isfinite(pol.value([0.0])))
try:
    pol.q_values([0.0]); q_err = False
except ValueError:
    q_err = True
check("PPO q_values raises", q_err)

with tempfile.TemporaryDirectory() as td:
    path = os.path.join(td, "ppo.bin")
    pol.save(path)
    pol2 = rl.Policy.load(path)
    check("PPO checkpoint probs bitwise identical",
          np.array_equal(pol.probs([0.25]), pol2.probs([0.25])))
    check("PPO checkpoint act identical",
          pol.act([0.25]) == pol2.act([0.25])
          and pol2.kind == "ppo" and pol2.hidden == 32)
    pol2.close()
    # corrupt / truncated / missing checkpoints must raise
    with open(os.path.join(td, "bad.bin"), "wb") as f:
        f.write(b"garbage" * 10)
    with open(path, "rb") as f:
        data = f.read()
    with open(os.path.join(td, "trunc.bin"), "wb") as f:
        f.write(data[:-8])
    for name in ("bad.bin", "trunc.bin", "missing.bin"):
        try:
            rl.Policy.load(os.path.join(td, name)); raised = False
        except ValueError:
            raised = True
        check("Policy.load %s raises" % name, raised)
pol.close()

st, pol = rl.train_dqn_policy(
    ChainEnv(), seed=1, hidden=32, total_steps=6000, warmup=200,
    buffer_size=5000, batch=32, eps_decay_steps=3000,
    max_ep_steps=20, eval_episodes=20)
print("custom-env DQN chain eval %.3f" % st["eval_return"])
check("custom-env DQN learns chain (eval>0.9)", st["eval_return"] > 0.9)
q = pol.q_values([0.0])
check("DQN Q favours right at start", q.shape == (2,) and q[1] > q[0])
check("DQN act = argmax Q", pol.act([0.0]) == int(np.argmax(q)) == 1)
try:
    pol.probs([0.0]); p_err = False
except ValueError:
    p_err = True
check("DQN probs raises", p_err)
with tempfile.TemporaryDirectory() as td:
    path = os.path.join(td, "dqn.bin")
    pol.save(path)
    pol2 = rl.Policy.load(path)
    check("DQN checkpoint Q bitwise identical",
          np.array_equal(pol.q_values([0.5]), pol2.q_values([0.5]))
          and pol2.kind == "dqn")
    pol2.close()
pol.close()

# stats-only custom-env call keeps the old return shape, and the
# policy variant does not change training (same seed => same stats)
kw = dict(seed=1, hidden=32, rollout=256, epochs=4, minibatch=64,
          total_steps=4096, max_ep_steps=20, eval_episodes=20)
st_only = rl.train_ppo(ChainEnv(), **kw)
st_pol, pol = rl.train_ppo_policy(ChainEnv(), **kw)
check("train_ppo custom env stats-only shape",
      isinstance(st_only, dict) and st_only == st_pol)
pol.close()

# built-in env + policy, and obs_scale carried into the policy
st, pol = rl.train_dqn_policy("cartpole", seed=100, total_steps=3000,
                              warmup=200, eval_episodes=10)
check("built-in DQN policy act legal",
      pol.act([0.0, 0.0, 0.0, 0.0]) in (0, 1) and pol.obs_dim == 4)
pol.close()

# env exception / bad obs propagate (captured across the C boundary)
class BoomEnv(rl.CustomEnv):
    obs_dim = 1
    n_actions = 2
    def reset(self, seed):
        return [0.0]
    def step(self, action):
        raise RuntimeError("boom-step")
try:
    rl.train_ppo(BoomEnv(), seed=1, total_steps=128, rollout=64,
                 eval_episodes=2)
    raised = False
except RuntimeError as exc:
    raised = isinstance(exc.__cause__, RuntimeError)
check("custom env exception re-raised with cause", raised)

class BadObsEnv(rl.CustomEnv):
    obs_dim = 3
    n_actions = 2
    def reset(self, seed):
        return [0.0]
    def step(self, action):
        return [0.0], 0.0, True
try:
    rl.train_dqn(BadObsEnv(), seed=1, total_steps=50, warmup=10,
                 eval_episodes=2)
    raised = False
except RuntimeError as exc:
    raised = isinstance(exc.__cause__, ValueError)
check("custom env bad obs re-raised with cause", raised)


# --- LinTS contextual meta-labeler ---
# exact ridge posterior vs numpy (gamma=1, informative prior)
rng_np = np.random.default_rng(0)
X = rng_np.standard_normal((50, 4)); X[:, 0] = 1.0
r_obs = X @ np.array([-0.2, 0.8, -0.5, 0.4]) + rng_np.standard_normal(50)
ts = rl.LinTS(4, gamma=1.0, lambda_=2.0, w0=[0.1, 0, 0, 0], seed=1)
for xi, ri in zip(X, r_obs):
    ts.update(xi, ri)
w_ref = np.linalg.solve(2 * np.eye(4) + X.T @ X,
                        2 * np.array([0.1, 0, 0, 0]) + X.T @ r_obs)
check("LinTS weights = exact ridge posterior",
      np.abs(ts.weights - w_ref).max() < 1e-10 and ts.n_updates == 50)
check("LinTS mean_score = x'w_hat",
      abs(ts.mean_score(X[0]) - X[0] @ w_ref) < 1e-10)
ts.close()

# threshold semantics: v=0 greedy, equality skips, override works
ts = rl.LinTS(4, v=0.0, threshold=0.0, seed=3)
score, take = ts.decide([1, 0, 0, 0])
check("LinTS v=0 equality skips", score == 0.0 and take is False)
check("LinTS threshold override",
      ts.decide([1, 0, 0, 0], threshold=-0.1)[1] is True
      and ts.decide([1, 0, 0, 0], threshold=0.1)[1] is False)
check("LinTS decide does not update", ts.n_updates == 0)
ts.close()
for bad_kw in (dict(gamma=1.5), dict(gamma=0.0), dict(lambda_=0.0),
               dict(sigma2=-1.0), dict(w0=[0.0, 0.0])):
    try:
        rl.LinTS(4, **bad_kw); raised = False
    except ValueError:
        raised = True
    check(f"LinTS bad config {sorted(bad_kw)} raises", raised)
ts = rl.LinTS(4, seed=5)
try:
    ts.decide([1.0, float("nan"), 0.0, 0.0]); raised = False
except ValueError:
    raised = True
check("LinTS NaN context raises, no update",
      raised and ts.n_updates == 0)
ts.close()

# seed reproducibility + reset replay
def _seq(ts):
    out = []
    for t in range(20):
        x = [1.0, 0.1 * t - 1.0, 0.5, -0.3]
        score, take = ts.decide(x)
        out.append(score)
        if take:
            ts.update(x, 0.7)
    return out
ts = rl.LinTS(4, seed=42); seq1 = _seq(ts)
ts.reset(); seq2 = _seq(ts)
ts_b = rl.LinTS(4, seed=999); seq3 = _seq(ts_b)
check("LinTS reset replays seed sequence", seq1 == seq2)
check("LinTS different seed differs", seq1 != seq3)
ts.close(); ts_b.close()

# NIG sigma2 posterior recovers true variance 4
ts = rl.LinTS(1, gamma=1.0, use_nig=True, seed=6)
rng_np = np.random.default_rng(123)
for _ in range(2000):
    ts.update([1.0], 0.5 + 2.0 * rng_np.standard_normal())
print("LinTS NIG sigma2_mean=%.3f w=%.3f" % (ts.sigma2_mean, ts.weights[0]))
check("LinTS NIG sigma2 mean ~4", 3.4 < ts.sigma2_mean < 4.7)
check("LinTS NIG decide finite", np.isfinite(ts.decide([1.0])[0]))
ts.close()

# regret vs greedy/random, same synthetic protocol as test_lints.c
# (numpy context stream, so numbers differ from C: ~22 / ~54 / ~828)
def _run_meta(pol, seed, T=2000, v=1.0):
    rng_np = np.random.default_rng(10000 + seed)
    w_true = np.array([-0.2, 0.8, -0.5, 0.4])
    ts = rl.LinTS(4, gamma=1.0, v=v, w0=[0.1, 0, 0, 0], seed=7000 + seed)
    regret = 0.0
    for _ in range(T):
        x = np.concatenate([[1.0], rng_np.standard_normal(3)])
        eps = rng_np.standard_normal(); coin = rng_np.random()
        mu = float(x @ w_true)
        take = coin < 0.5 if pol == "random" else ts.decide(x)[1]
        regret += max(mu, 0.0) - (mu if take else 0.0)
        if take:
            ts.update(x, mu + eps)
    ts.close()
    return regret
reg_ts = np.mean([_run_meta("ts", s) for s in range(20)])
reg_gr = np.mean([_run_meta("greedy", s, v=0.0) for s in range(20)])
reg_ra = np.mean([_run_meta("random", s) for s in range(20)])
print("LinTS regret ts=%.1f greedy=%.1f random=%.1f (20 seeds)"
      % (reg_ts, reg_gr, reg_ra))
check("LinTS regret < greedy << random",
      reg_ts < reg_gr < reg_ra and reg_ts < 0.25 * reg_ra)

print("\n%d FAILURES" % fails if fails else "\nALL PASS")
sys.exit(1 if fails else 0)
