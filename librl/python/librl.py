"""Python binding for librl (ctypes).

Requires numpy.  Loads librl.dll / librl.so / librl.dylib from the
directory above this file (or this directory); override with the
LIBRL_SO environment variable.  On Windows the library directory is
registered with os.add_dll_directory before loading.

Coverage: bandits, linear contextual Thompson sampling
(LinTS meta-labeler), finite-MDP dynamic programming, tabular TD,
gridworld/chain/tabular + generic envs, and the deep trainers
(DQN/A2C/PPO on CartPole/gridworld or a custom Python env,
DDPG/TD3/SAC on Pendulum/LQR) with the verified C-test configs as
defaults.  PPO/DQN can also return a trained Policy handle
(act/probs/Q/value, binary checkpoint save/load).  What is NOT
exposed: policy handles for A2C/DDPG/TD3/SAC, custom continuous
envs, and the internal MLP.  Research only.

Custom environments: subclass CustomEnv (or duck-type it) with
obs_dim / n_actions attributes, reset(seed) -> obs and
step(action) -> (obs, reward, done), then pass an instance to
train_ppo / train_dqn / train_a2c.  The bridge is a ctypes
callback: EVERY reset/step crosses from C into Python, so a
custom env puts Python in the inner training loop and is
slower per step than a built-in C env.  Measured on the dev
machine (median of 3, trivial 4-dim custom env vs built-in
CartPole at identical config, so the difference is the callback
+ Python step): the callback bridge itself costs ~11 us/step
(A2C hidden=8: 11.4 vs 0.7 us/step end-to-end); at hidden=32
that is PPO 26.5 vs 12.0 us/step (~2.2x) and DQN 34.0 vs
27.4 us/step (~1.2x, gradient-dominated).  The gap grows with
Python-side env cost.  Prefer built-in envs, or keep custom-env
step() cheap.

There is deliberately NO batch/vectorized env interface yet:
the C trainers are single-env loops that interleave action
selection, env stepping and updates (PPO rollout collection,
DQN epsilon-greedy + replay insertion), so batching is not a
binding-layer change -- it needs a new C trainer API taking a
vector env (reset all / step an action array -> obs/reward/done
arrays), with the Python side exchanging numpy arrays so one
callback serves N envs.  That is the planned route if custom-env
throughput matters.  Feeding precomputed transition arrays to
DQN would be offline RL (different data distribution, no online
exploration), not a batch version of the online trainer, so it
is not offered under that name.

Quick start:
    import librl as rl
    b = rl.Bandit("thompson", k=5)
    regret = b.run_bernoulli([0.1, 0.3, 0.5, 0.7, 0.9], 2000, seed=1000)
    mdp = rl.Mdp.gridworld(4, 4, slip=0.1, gamma=0.99)
    V, policy = mdp.value_iteration()
    env = rl.TabEnv.gridworld(4, 4)
    Q, tail = rl.q_learning(env, episodes=30000, seed=42)
    stats = rl.train_ppo("cartpole", seed=200)   # eval_return ~200
    stats = rl.train_sac("pendulum", seed=400)   # eval_return ~-150
    stats, policy = rl.train_ppo_policy(MyEnv(), seed=1)
    policy.save("policy.bin"); policy2 = rl.Policy.load("policy.bin")
    ts = rl.LinTS(4, seed=42)          # meta-labeler, d=4 context
    score, take = ts.decide([1.0, 0.8, -0.3, 0.1])
    if take: ts.update([1.0, 0.8, -0.3, 0.1], 1.7)  # realized R at exit
"""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np


def _load_lib():
    override = os.environ.get("LIBRL_SO")
    here = Path(__file__).resolve().parent
    if override:
        candidates = [Path(override)]
    else:
        if sys.platform.startswith("win"):
            names = ["librl.dll", "librl.so", "librl.dylib"]
        elif sys.platform == "darwin":
            names = ["librl.dylib", "librl.so", "librl.dll"]
        else:
            names = ["librl.so", "librl.dylib", "librl.dll"]
        candidates = [d / n for d in (here.parent, here) for n in names]
    for path in candidates:
        if path.is_file():
            if sys.platform.startswith("win") and hasattr(
                    os, "add_dll_directory"):
                os.add_dll_directory(str(path.parent))
            return ctypes.CDLL(str(path)), str(path)
    raise OSError(
        "librl shared library not found (looked for %s); build it with "
        "`make librl.so` (or the platform equivalent) or set LIBRL_SO"
        % ", ".join(str(c) for c in candidates))


_lib, _lib_path = _load_lib()

_d = ctypes.c_double
_i = ctypes.c_int
_l = ctypes.c_long
_vp = ctypes.c_void_p
_dp = ctypes.POINTER(_d)
_ip = ctypes.POINTER(_i)


# ---------------- C struct layouts (mirror include/rl.h exactly) ----
class _Rng(ctypes.Structure):
    _fields_ = [("s", ctypes.c_uint64)]


class _Bandit(ctypes.Structure):
    _fields_ = [("kind", _i), ("k", _i), ("param", _d),
                ("counts", ctypes.POINTER(_l)), ("means", _dp),
                ("alpha", _dp), ("beta", _dp), ("t", _l),
                ("cum_reward", _d), ("cum_regret", _d)]


class _Mdp(ctypes.Structure):
    _fields_ = [("nS", _i), ("nA", _i), ("gamma", _d),
                ("P", _dp), ("R", _dp), ("terminal", _ip)]


# Env structs hold C function pointers; the env/rng pointers in the
# callback prototypes are c_void_p (opaque handles, never truncated).
_EnvReset = ctypes.CFUNCTYPE(None, _vp, _vp, _dp)
_EnvStep = ctypes.CFUNCTYPE(_d, _vp, _i, _vp, _dp, _ip)
_EnvDestroy = ctypes.CFUNCTYPE(None, _vp)


class _Env(ctypes.Structure):
    _fields_ = [("obs_dim", _i), ("n_actions", _i), ("ctx", _vp),
                ("reset", _EnvReset), ("step", _EnvStep),
                ("destroy", _EnvDestroy)]


_TabReset = ctypes.CFUNCTYPE(_i, _vp, _vp)
_TabStep = ctypes.CFUNCTYPE(_d, _vp, _i, _i, _vp, _ip, _ip)


class _TabEnv(ctypes.Structure):
    _fields_ = [("nS", _i), ("nA", _i), ("ctx", _vp),
                ("reset", _TabReset), ("step", _TabStep),
                ("destroy", _EnvDestroy)]


_CEnvStep = ctypes.CFUNCTYPE(_d, _vp, _dp, _vp, _dp, _ip)


class _CEnv(ctypes.Structure):
    _fields_ = [("obs_dim", _i), ("act_dim", _i), ("act_limit", _dp),
                ("ctx", _vp), ("reset", _EnvReset), ("step", _CEnvStep),
                ("destroy", _EnvDestroy)]


class _TdConfig(ctypes.Structure):
    _fields_ = [(n, _d) for n in ("alpha", "gamma", "eps0", "eps1")] + \
               [(n, _i) for n in ("episodes", "max_steps")]


class _TrainStats(ctypes.Structure):
    _fields_ = [("eval_return", _d), ("train_first", _d),
                ("train_last", _d), ("episodes", _i), ("steps", _l),
                ("approx_kl", _d), ("clip_frac", _d),
                ("alpha", _d), ("entropy", _d)]


class _DqnConfig(ctypes.Structure):
    _fields_ = [("hidden", _i), ("lr", _d), ("gamma", _d),
                ("eps0", _d), ("eps1", _d), ("eps_decay_steps", _l),
                ("buffer_size", _i), ("batch", _i), ("warmup", _i),
                ("train_every", _i), ("target_update", _i), ("tau", _d),
                ("double_dqn", _i), ("total_steps", _l),
                ("max_ep_steps", _i), ("eval_episodes", _i),
                ("obs_scale", _dp)]


class _A2cConfig(ctypes.Structure):
    _fields_ = [("hidden", _i), ("lr", _d), ("gamma", _d),
                ("lambda_", _d), ("ent_coef", _d), ("vf_coef", _d),
                ("max_grad_norm", _d), ("rollout", _i),
                ("total_steps", _l), ("max_ep_steps", _i),
                ("eval_episodes", _i), ("obs_scale", _dp)]


class _PpoConfig(ctypes.Structure):
    _fields_ = [("hidden", _i), ("lr", _d), ("gamma", _d),
                ("lambda_", _d), ("ent_coef", _d), ("vf_coef", _d),
                ("max_grad_norm", _d), ("clip_eps", _d),
                ("rollout", _i), ("epochs", _i), ("minibatch", _i),
                ("total_steps", _l), ("max_ep_steps", _i),
                ("eval_episodes", _i), ("obs_scale", _dp)]


class _DdpgConfig(ctypes.Structure):
    _fields_ = [("hidden", _i), ("lr_actor", _d), ("lr_critic", _d),
                ("gamma", _d), ("tau", _d), ("noise_sigma", _d),
                ("ou_theta", _d), ("buffer_size", _i), ("batch", _i),
                ("warmup", _i), ("train_every", _i),
                ("total_steps", _l), ("max_ep_steps", _i),
                ("eval_episodes", _i), ("obs_scale", _dp),
                ("reward_scale", _d)]


class _Td3Config(ctypes.Structure):
    _fields_ = [("hidden", _i), ("lr_actor", _d), ("lr_critic", _d),
                ("gamma", _d), ("tau", _d), ("noise_sigma", _d),
                ("target_noise", _d), ("noise_clip", _d),
                ("policy_delay", _i), ("buffer_size", _i), ("batch", _i),
                ("warmup", _i), ("train_every", _i),
                ("total_steps", _l), ("max_ep_steps", _i),
                ("eval_episodes", _i), ("obs_scale", _dp),
                ("reward_scale", _d)]


class _SacConfig(ctypes.Structure):
    _fields_ = [("hidden", _i), ("lr_actor", _d), ("lr_critic", _d),
                ("gamma", _d), ("tau", _d), ("alpha_init", _d),
                ("auto_alpha", _i), ("target_entropy", _d),
                ("lr_alpha", _d), ("buffer_size", _i), ("batch", _i),
                ("warmup", _i), ("train_every", _i),
                ("total_steps", _l), ("max_ep_steps", _i),
                ("eval_episodes", _i), ("obs_scale", _dp),
                ("reward_scale", _d)]


class _LinTSConfig(ctypes.Structure):
    _fields_ = [("d", _i), ("gamma", _d), ("v", _d), ("lambda_", _d),
                ("w0", _dp), ("sigma2", _d), ("use_nig", _i),
                ("nig_a0", _d), ("nig_b0", _d),
                ("seed", ctypes.c_uint64)]


# Every function in rl.h gets argtypes + restype: an undeclared
# pointer/handle return or argument is truncated to int by ctypes
# (the libml segfault lesson), so none may be left implicit.
_RP = ctypes.POINTER(_Rng)
_BP = ctypes.POINTER(_Bandit)
_MP = ctypes.POINTER(_Mdp)
_EP = ctypes.POINTER(_Env)
_TEP = ctypes.POINTER(_TabEnv)
_CEP = ctypes.POINTER(_CEnv)
_SIGS = {
    "rl_rng_seed": (None, [_RP, ctypes.c_uint64]),
    "rl_rng_uniform": (_d, [_RP]),
    "rl_rng_normal": (_d, [_RP]),
    "rl_rng_beta": (_d, [_RP, _d, _d]),
    "rl_rng_gamma": (_d, [_RP, _d]),
    "rl_rng_int": (_i, [_RP, _i]),
    "rl_bandit_init": (_i, [_BP, _i, _i, _d]),
    "rl_bandit_free": (None, [_BP]),
    "rl_bandit_select": (_i, [_BP, _RP]),
    "rl_bandit_update": (None, [_BP, _i, _d]),
    "rl_bandit_run_bernoulli": (_d, [_BP, _dp, _i, _RP]),
    "rl_mdp_init": (_i, [_MP, _i, _i, _d]),
    "rl_mdp_free": (None, [_MP]),
    "rl_mdp_set": (None, [_MP, _i, _i, _i, _d, _d]),
    "rl_mdp_q": (_d, [_MP, _dp, _i, _i]),
    "rl_policy_eval_iter": (_i, [_MP, _ip, _dp, _d]),
    "rl_policy_eval_linear": (_i, [_MP, _ip, _dp]),
    "rl_value_iteration": (_i, [_MP, _dp, _ip, _d]),
    "rl_policy_iteration": (_i, [_MP, _dp, _ip]),
    "rl_bellman_residual": (_d, [_MP, _dp]),
    "rl_env_gridworld": (_i, [_TEP, _i, _i, _i, _ip, _i, _d]),
    "rl_env_gridworld_generic": (_i, [_EP, _i, _i, _i, _d]),
    "rl_mdp_gridworld": (_i, [_MP, _i, _i, _i, _d]),
    "rl_mdp_chain": (_i, [_MP, _i, _d, _d]),
    "rl_env_chain": (_i, [_TEP, _i, _d]),
    "rl_eps_greedy": (_i, [_dp, _i, _i, _d, _RP]),
    "rl_q_learning": (_d, [_TEP, _dp, ctypes.POINTER(_TdConfig), _RP]),
    "rl_sarsa": (_d, [_TEP, _dp, ctypes.POINTER(_TdConfig), _RP]),
    "rl_expected_sarsa": (_d, [_TEP, _dp, ctypes.POINTER(_TdConfig), _RP]),
    "rl_sarsa_lambda": (_d, [_TEP, _dp, ctypes.POINTER(_TdConfig), _d, _RP]),
    "rl_td0_eval": (_d, [_TEP, _ip, _dp, ctypes.POINTER(_TdConfig), _RP]),
    "rl_nstep_td_eval": (_d, [_TEP, _ip, _dp,
                              ctypes.POINTER(_TdConfig), _i, _RP]),
    "rl_td_lambda_eval": (_d, [_TEP, _ip, _dp,
                               ctypes.POINTER(_TdConfig), _d, _RP]),
    "rl_env_cartpole": (_i, [_EP]),
    "rl_gae": (None, [_dp, _dp, _ip, _d, _d, _d, _i, _dp, _dp]),
    "rl_ppo_clipped_surrogate": (_d, [_d, _d, _d]),
    "rl_ppo_approx_kl": (_d, [_d]),
    "rl_dqn_train": (_d, [_EP, ctypes.POINTER(_DqnConfig), _RP,
                          ctypes.POINTER(_TrainStats)]),
    "rl_a2c_train": (_d, [_EP, ctypes.POINTER(_A2cConfig), _RP,
                          ctypes.POINTER(_TrainStats)]),
    "rl_ppo_train": (_d, [_EP, ctypes.POINTER(_PpoConfig), _RP,
                          ctypes.POINTER(_TrainStats)]),
    "rl_cenv_pendulum": (_i, [_CEP]),
    "rl_cenv_lqr": (_i, [_CEP]),
    "rl_lqr_optimal": (_i, [_d, _dp, _dp]),
    "rl_squashed_gaussian_logprob": (_d, [_dp, _dp, _dp, _i, _dp]),
    "rl_sac_actor_grad_row": (None, [_dp, _dp, _dp, _d, _dp, _i, _dp, _dp]),
    "rl_ddpg_train": (_d, [_CEP, ctypes.POINTER(_DdpgConfig), _RP,
                           ctypes.POINTER(_TrainStats)]),
    "rl_td3_train": (_d, [_CEP, ctypes.POINTER(_Td3Config), _RP,
                          ctypes.POINTER(_TrainStats)]),
    "rl_sac_train": (_d, [_CEP, ctypes.POINTER(_SacConfig), _RP,
                          ctypes.POINTER(_TrainStats)]),
    "rl_ppo_train_policy": (_d, [_EP, ctypes.POINTER(_PpoConfig), _RP,
                                 ctypes.POINTER(_TrainStats),
                                 ctypes.POINTER(_vp)]),
    "rl_dqn_train_policy": (_d, [_EP, ctypes.POINTER(_DqnConfig), _RP,
                                 ctypes.POINTER(_TrainStats),
                                 ctypes.POINTER(_vp)]),
    "rl_policy_kind": (_i, [_vp]),
    "rl_policy_obs_dim": (_i, [_vp]),
    "rl_policy_n_actions": (_i, [_vp]),
    "rl_policy_hidden": (_i, [_vp]),
    "rl_policy_act": (_i, [_vp, _dp, _i, _RP]),
    "rl_policy_action_probs": (_i, [_vp, _dp, _dp]),
    "rl_policy_q_values": (_i, [_vp, _dp, _dp]),
    "rl_policy_value": (_i, [_vp, _dp, _dp]),
    "rl_policy_save": (_i, [_vp, ctypes.c_char_p]),
    "rl_policy_load": (_vp, [ctypes.c_char_p]),
    "rl_policy_free": (None, [_vp]),
    "rl_lints_config_default": (_LinTSConfig, [_i]),
    "rl_lints_create": (_vp, [ctypes.POINTER(_LinTSConfig)]),
    "rl_lints_free": (None, [_vp]),
    "rl_lints_decide": (_i, [_vp, _dp, _d, _dp, _ip]),
    "rl_lints_update": (_i, [_vp, _dp, _d]),
    "rl_lints_reset": (_i, [_vp]),
    "rl_lints_reseed": (_i, [_vp, ctypes.c_uint64]),
    "rl_lints_mean_score": (_i, [_vp, _dp, _dp]),
    "rl_lints_weights": (_i, [_vp, _dp]),
    "rl_lints_sigma2_mean": (_i, [_vp, _dp]),
    "rl_lints_dim": (_i, [_vp]),
    "rl_lints_n_updates": (_l, [_vp]),
    "rl_lints_effective_n": (_d, [_vp]),
}
for _name, (_restype, _argtypes) in _SIGS.items():
    _fn = getattr(_lib, _name)
    _fn.argtypes = _argtypes
    _fn.restype = _restype


def _arr(x):
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64).ravel())


def _ptr(a):
    return a.ctypes.data_as(_dp)


def _iptr(a):
    return a.ctypes.data_as(_ip)


def _check(rc, what):
    if rc != 0:
        raise ValueError(f"{what} failed (rc={rc})")


# ---------------- RNG ----------------
class Rng:
    """xorshift64* RNG used library-wide.  Everywhere a seed is taken,
    an int (fresh Rng) or an existing Rng (advanced in place) works."""

    def __init__(self, seed=0):
        self._s = _Rng()
        _lib.rl_rng_seed(ctypes.byref(self._s), int(seed) & (2**64 - 1))

    def uniform(self):
        """Uniform [0, 1)."""
        return _lib.rl_rng_uniform(ctypes.byref(self._s))

    def normal(self):
        return _lib.rl_rng_normal(ctypes.byref(self._s))

    def beta(self, a, b):
        return _lib.rl_rng_beta(ctypes.byref(self._s), float(a), float(b))

    def gamma(self, shape):
        """Gamma(shape, scale=1)."""
        return _lib.rl_rng_gamma(ctypes.byref(self._s), float(shape))

    def randint(self, n):
        """Uniform int in [0, n)."""
        return _lib.rl_rng_int(ctypes.byref(self._s), int(n))


def _as_rng(seed_or_rng):
    return seed_or_rng if isinstance(seed_or_rng, Rng) else Rng(seed_or_rng)


# ---------------- bandits ----------------
_BANDIT_KINDS = {"eps_greedy": 0, "ucb1": 1, "thompson": 2, "softmax": 3}
# Defaults are the verified C-test parameters (UCB coeff 0.5, not the
# textbook sqrt(2), which over-explores at small reward gaps).
_BANDIT_PARAM = {"eps_greedy": 0.1, "ucb1": 0.5, "thompson": 0.0,
                 "softmax": 0.1}


class Bandit:
    """Multi-armed bandit. kind: 'eps_greedy' (param=epsilon),
    'ucb1' (param=exploration coeff c; 0 => sqrt(2) in C),
    'thompson' (Beta posterior, Bernoulli rewards), 'softmax'
    (param=temperature)."""

    def __init__(self, kind, k, param=None):
        if kind not in _BANDIT_KINDS:
            raise ValueError(f"kind must be one of {sorted(_BANDIT_KINDS)}")
        self.kind, self.k = kind, int(k)
        self._b = _Bandit()
        _check(_lib.rl_bandit_init(
            ctypes.byref(self._b), _BANDIT_KINDS[kind], self.k,
            _BANDIT_PARAM[kind] if param is None else float(param)),
            "rl_bandit_init")
        self._closed = False

    def select(self, seed=0):
        return _lib.rl_bandit_select(ctypes.byref(self._b),
                                     ctypes.byref(_as_rng(seed)._s))

    def update(self, arm, reward):
        _lib.rl_bandit_update(ctypes.byref(self._b), int(arm), float(reward))

    def run_bernoulli(self, p, n, seed=0):
        """n pulls on Bernoulli arms with success probs p; returns the
        cumulative regret of this run (also in .cum_regret)."""
        p = _arr(p)
        if p.size != self.k:
            raise ValueError(f"p must have {self.k} entries")
        return _lib.rl_bandit_run_bernoulli(
            ctypes.byref(self._b), _ptr(p), int(n),
            ctypes.byref(_as_rng(seed)._s))

    @property
    def counts(self):
        return np.ctypeslib.as_array(self._b.counts, shape=(self.k,)).copy()

    @property
    def means(self):
        return np.ctypeslib.as_array(self._b.means, shape=(self.k,)).copy()

    @property
    def t(self):
        return self._b.t

    @property
    def cum_reward(self):
        return self._b.cum_reward

    @property
    def cum_regret(self):
        return self._b.cum_regret

    def close(self):
        if not self._closed:
            _lib.rl_bandit_free(ctypes.byref(self._b))
            self._closed = True

    def __del__(self):
        if hasattr(self, "_closed"):
            self.close()



# ---------------- LinTS contextual meta-labeler ----------------
class LinTS:
    """Linear contextual Thompson sampling meta-labeler.

    Context x in R^d (3-5 typical, e.g. [1, signal, vol regime]);
    reward model r = x'w + eps, r an R-multiple.  Posterior
    w ~ N(w_hat, v^2 sigma2 B^-1) with discounted precision update
    B <- gamma B + x x', f <- gamma f + r x on update only.
    Informative prior: w0 (prior mean, e.g. from a backtest) with
    precision scale lambda_ (pseudo-observations).  gamma defaults
    to 0.98 (effective memory ~50 updates; gamma=1 is exact Bayes
    but cannot adapt to regime shift).  use_nig=True samples
    sigma2 from its Normal-Inverse-Gamma posterior instead of the
    fixed sigma2 (see rl.h).  The handle owns its RNG: seed fully
    reproduces a decide sequence, reset() replays it.

    Protocol: score, take = decide(x) at signal time (take iff
    sampled score > threshold); call update(x, r) ONLY when a taken
    trade exits, with realized R -- skipped trades are unobserved
    (selective labels), never update on them."""

    def __init__(self, d, gamma=0.98, v=1.0, lambda_=1.0, w0=None,
                 sigma2=1.0, use_nig=False, nig_a0=2.0, nig_b0=1.0,
                 threshold=0.0, seed=0):
        self.d = int(d)
        self.threshold = float(threshold)
        cfg = _lib.rl_lints_config_default(self.d)
        cfg.gamma, cfg.v, cfg.lambda_ = float(gamma), float(v), float(lambda_)
        w0_arr = None
        if w0 is not None:
            w0_arr = _arr(w0)
            if w0_arr.size != self.d:
                raise ValueError(f"w0 must have {self.d} entries")
            cfg.w0 = _ptr(w0_arr)
        cfg.sigma2 = float(sigma2)
        cfg.use_nig = int(bool(use_nig))
        cfg.nig_a0, cfg.nig_b0 = float(nig_a0), float(nig_b0)
        cfg.seed = int(seed) & (2**64 - 1)
        handle = _lib.rl_lints_create(ctypes.byref(cfg))
        if not handle:
            raise ValueError(
                "rl_lints_create failed (d in 1..128, gamma in (0,1], "
                "v >= 0, lambda_/sigma2 > 0, finite w0 required)")
        self._h = handle
        self._closed = False

    def _ctx(self, x):
        x = _arr(x)
        if x.size != self.d:
            raise ValueError(f"context must have {self.d} entries")
        return x

    def decide(self, x, threshold=None):
        """Sample w_tilde; return (score=x'w_tilde, take) with
        take = score > threshold (default: constructor threshold).
        Does not update the posterior."""
        x = self._ctx(x)
        score, take = _d(), _i()
        _check(_lib.rl_lints_decide(
            self._h, _ptr(x),
            self.threshold if threshold is None else float(threshold),
            ctypes.byref(score), ctypes.byref(take)), "rl_lints_decide")
        return score.value, bool(take.value)

    def update(self, x, reward):
        """Discounted posterior update with realized R (exit only)."""
        x = self._ctx(x)
        _check(_lib.rl_lints_update(self._h, _ptr(x), float(reward)),
               "rl_lints_update")

    def reset(self, seed=None):
        """Back to the prior; RNG re-seeded to the creation seed
        (or to `seed` if given, for this reset only)."""
        _check(_lib.rl_lints_reset(self._h), "rl_lints_reset")
        if seed is not None:
            self.reseed(seed)

    def reseed(self, seed):
        _check(_lib.rl_lints_reseed(self._h, int(seed) & (2**64 - 1)),
               "rl_lints_reseed")

    def mean_score(self, x):
        """Posterior-mean score x'w_hat (deterministic, no RNG)."""
        x = self._ctx(x)
        out = _d()
        _check(_lib.rl_lints_mean_score(self._h, _ptr(x),
                                        ctypes.byref(out)),
               "rl_lints_mean_score")
        return out.value

    @property
    def weights(self):
        """Posterior mean w_hat, shape (d,)."""
        w = np.zeros(self.d)
        _check(_lib.rl_lints_weights(self._h, _ptr(w)), "rl_lints_weights")
        return w

    @property
    def sigma2_mean(self):
        """Fixed sigma2, or NIG posterior mean b/(a-1)."""
        out = _d()
        _check(_lib.rl_lints_sigma2_mean(self._h, ctypes.byref(out)),
               "rl_lints_sigma2_mean")
        return out.value

    @property
    def n_updates(self):
        return _lib.rl_lints_n_updates(self._h)

    @property
    def effective_n(self):
        """Discounted update count (<= 1/(1-gamma) asymptotically)."""
        return _lib.rl_lints_effective_n(self._h)

    def close(self):
        if not self._closed:
            _lib.rl_lints_free(self._h)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        if hasattr(self, "_closed"):
            self.close()


# ---------------- finite MDP + DP ----------------
class Mdp:
    """Finite MDP.  Build empty and set() transitions, from_arrays(),
    or via the gridworld()/chain() factories (DP ground truth for the
    matching TabEnv)."""

    def __init__(self, nS, nA, gamma=0.99):
        self._m = _Mdp()
        _check(_lib.rl_mdp_init(ctypes.byref(self._m), int(nS), int(nA),
                                float(gamma)), "rl_mdp_init")
        self._closed = False

    @classmethod
    def _wrap(cls, m):
        obj = cls.__new__(cls)
        obj._m, obj._closed = m, False
        return obj

    @classmethod
    def gridworld(cls, w=4, h=4, cliff=False, slip=0.0, gamma=None):
        """Gridworld MDP (step reward -1, goal terminal; cliff =
        Sutton & Barto cliff walking).  C sets gamma=1; pass gamma to
        override."""
        m = _Mdp()
        _check(_lib.rl_mdp_gridworld(ctypes.byref(m), int(w), int(h),
                                     int(bool(cliff)), float(slip)),
               "rl_mdp_gridworld")
        obj = cls._wrap(m)
        if gamma is not None:
            obj.gamma = gamma
        return obj

    @classmethod
    def chain(cls, n=10, slip=0.1, gamma=0.95):
        m = _Mdp()
        _check(_lib.rl_mdp_chain(ctypes.byref(m), int(n), float(slip),
                                 float(gamma)), "rl_mdp_chain")
        return cls._wrap(m)

    @classmethod
    def from_arrays(cls, P, R, gamma=0.99, terminal=None):
        """P: (nS, nA, nS) transition probs; R: (nS, nA) expected
        immediate rewards; terminal: optional bool (nS,)."""
        P = np.ascontiguousarray(np.asarray(P, dtype=np.float64))
        R = np.ascontiguousarray(np.asarray(R, dtype=np.float64))
        if P.ndim != 3 or P.shape[0] != P.shape[2] or \
                R.shape != P.shape[:2]:
            raise ValueError("P must be (nS,nA,nS) and R (nS,nA)")
        obj = cls(P.shape[0], P.shape[1], gamma)
        ctypes.memmove(ctypes.cast(obj._m.P, _vp).value, P.ctypes.data,
                       P.nbytes)
        ctypes.memmove(ctypes.cast(obj._m.R, _vp).value, R.ctypes.data,
                       R.nbytes)
        if terminal is not None:
            t = np.ascontiguousarray(
                np.asarray(terminal, dtype=bool).astype(np.int32).ravel())
            if t.size != obj.nS:
                raise ValueError(f"terminal must have {obj.nS} entries")
            ctypes.memmove(ctypes.cast(obj._m.terminal, _vp).value,
                           t.ctypes.data, t.nbytes)
        return obj

    @property
    def nS(self):
        return self._m.nS

    @property
    def nA(self):
        return self._m.nA

    @property
    def gamma(self):
        return self._m.gamma

    @gamma.setter
    def gamma(self, value):
        self._m.gamma = float(value)

    @property
    def P(self):
        """Copy of transition tensor, shape (nS, nA, nS)."""
        return np.ctypeslib.as_array(
            self._m.P, shape=(self.nS, self.nA, self.nS)).copy()

    @property
    def R(self):
        """Copy of expected-reward matrix, shape (nS, nA)."""
        return np.ctypeslib.as_array(
            self._m.R, shape=(self.nS, self.nA)).copy()

    @property
    def terminal(self):
        return np.ctypeslib.as_array(
            self._m.terminal, shape=(self.nS,)).astype(bool)

    def set(self, s, a, sp, prob, reward):
        """Add prob mass s --a--> sp with reward (accumulates; R stores
        the prob-weighted expected reward)."""
        _lib.rl_mdp_set(ctypes.byref(self._m), int(s), int(a), int(sp),
                        float(prob), float(reward))

    def set_terminal(self, s, value=True):
        self._m.terminal[int(s)] = int(bool(value))

    def q(self, V, s, a):
        V = _arr(V)
        return _lib.rl_mdp_q(ctypes.byref(self._m), _ptr(V), int(s), int(a))

    def value_iteration(self, tol=1e-12):
        """Returns (V, policy) ndarrays."""
        V = np.zeros(self.nS)
        policy = np.zeros(self.nS, dtype=np.int32)
        rc = _lib.rl_value_iteration(ctypes.byref(self._m), _ptr(V),
                                     _iptr(policy), float(tol))
        if rc < 0:
            raise ValueError("rl_value_iteration did not converge")
        return V, policy

    def policy_iteration(self):
        """Returns (V, policy) ndarrays."""
        V = np.zeros(self.nS)
        policy = np.zeros(self.nS, dtype=np.int32)
        rc = _lib.rl_policy_iteration(ctypes.byref(self._m), _ptr(V),
                                      _iptr(policy))
        if rc < 0:
            raise ValueError("rl_policy_iteration failed")
        return V, policy

    def policy_eval(self, policy, method="linear", tol=1e-12):
        """Exact ('linear', solve (I-gamma P_pi)V=R_pi) or 'iter'
        evaluation of policy[s]=action.  Returns V."""
        policy = np.ascontiguousarray(
            np.asarray(policy, dtype=np.int32).ravel())
        if policy.size != self.nS:
            raise ValueError(f"policy must have {self.nS} entries")
        V = np.zeros(self.nS)
        if method == "linear":
            rc = _lib.rl_policy_eval_linear(ctypes.byref(self._m),
                                            _iptr(policy), _ptr(V))
        elif method == "iter":
            rc = _lib.rl_policy_eval_iter(ctypes.byref(self._m),
                                          _iptr(policy), _ptr(V),
                                          float(tol))
        else:
            raise ValueError("method must be 'linear' or 'iter'")
        if rc < 0:
            raise ValueError(f"policy evaluation failed (rc={rc})")
        return V

    def bellman_residual(self, V):
        V = _arr(V)
        return _lib.rl_bellman_residual(ctypes.byref(self._m), _ptr(V))

    def close(self):
        if not self._closed:
            _lib.rl_mdp_free(ctypes.byref(self._m))
            self._closed = True

    def __del__(self):
        if hasattr(self, "_closed"):
            self.close()


# ---------------- environments ----------------
class TabEnv:
    """Tabular env (integer states) for TD methods."""

    def __init__(self, _env):
        self._e = _env
        self._closed = False

    @classmethod
    def gridworld(cls, w=4, h=4, cliff=False, walls=None, slip=0.0):
        """Start bottom-left, goal top-right (cliff: goal bottom-right,
        cliff along the bottom row, -100 + teleport to start).
        walls: optional iterable of cell indices.  Step reward -1."""
        e = _TabEnv()
        if walls is None:
            wptr, nw = None, 0
        else:
            wa = np.ascontiguousarray(
                np.asarray(list(walls), dtype=np.int32).ravel())
            wptr, nw = _iptr(wa), wa.size
        _check(_lib.rl_env_gridworld(ctypes.byref(e), int(w), int(h),
                                     int(bool(cliff)), wptr, int(nw),
                                     float(slip)), "rl_env_gridworld")
        return cls(e)

    @classmethod
    def chain(cls, n=10, slip=0.1):
        """n states in a line; action 0=left 1=right, slip flips;
        +1 entering the last state (terminal)."""
        e = _TabEnv()
        _check(_lib.rl_env_chain(ctypes.byref(e), int(n), float(slip)),
               "rl_env_chain")
        return cls(e)

    @property
    def nS(self):
        return self._e.nS

    @property
    def nA(self):
        return self._e.nA

    def reset(self, seed=0):
        rng = _as_rng(seed)
        return self._e.reset(ctypes.addressof(self._e),
                             ctypes.addressof(rng._s))

    def step(self, s, a, seed=0):
        """Returns (next_state, reward, done)."""
        rng = _as_rng(seed)
        sp, done = _i(), _i()
        r = self._e.step(ctypes.addressof(self._e), int(s), int(a),
                         ctypes.addressof(rng._s), ctypes.byref(sp),
                         ctypes.byref(done))
        return sp.value, r, bool(done.value)

    def close(self):
        if not self._closed:
            self._e.destroy(ctypes.addressof(self._e))
            self._closed = True

    def __del__(self):
        if hasattr(self, "_closed"):
            self.close()


class Env:
    """Generic discrete-action env (double-vector obs): CartPole and
    one-hot gridworld.  This is what the deep trainers consume."""

    def __init__(self, _env, name):
        self._e, self.name, self._closed = _env, name, False

    @classmethod
    def cartpole(cls):
        e = _Env()
        _check(_lib.rl_env_cartpole(ctypes.byref(e)), "rl_env_cartpole")
        return cls(e, "cartpole")

    @classmethod
    def gridworld(cls, w=4, h=4, cliff=False, slip=0.0):
        e = _Env()
        _check(_lib.rl_env_gridworld_generic(
            ctypes.byref(e), int(w), int(h), int(bool(cliff)),
            float(slip)), "rl_env_gridworld_generic")
        return cls(e, "gridworld")

    @property
    def obs_dim(self):
        return self._e.obs_dim

    @property
    def n_actions(self):
        return self._e.n_actions

    def reset(self, seed=0):
        rng = _as_rng(seed)
        obs = np.empty(self.obs_dim)
        self._e.reset(ctypes.addressof(self._e),
                      ctypes.addressof(rng._s), _ptr(obs))
        return obs

    def step(self, action, seed=0):
        """Returns (obs, reward, done)."""
        rng = _as_rng(seed)
        obs = np.empty(self.obs_dim)
        done = _i()
        r = self._e.step(ctypes.addressof(self._e), int(action),
                         ctypes.addressof(rng._s), _ptr(obs),
                         ctypes.byref(done))
        return obs, r, bool(done.value)

    def close(self):
        if not self._closed:
            self._e.destroy(ctypes.addressof(self._e))
            self._closed = True

    def __del__(self):
        if hasattr(self, "_closed"):
            self.close()


class CEnv:
    """Continuous-action env: Pendulum and the damped LQR double
    integrator.  Actions are clipped by the env to +-act_limit."""

    def __init__(self, _env, name):
        self._e, self.name, self._closed = _env, name, False

    @classmethod
    def pendulum(cls):
        e = _CEnv()
        _check(_lib.rl_cenv_pendulum(ctypes.byref(e)), "rl_cenv_pendulum")
        return cls(e, "pendulum")

    @classmethod
    def lqr(cls):
        e = _CEnv()
        _check(_lib.rl_cenv_lqr(ctypes.byref(e)), "rl_cenv_lqr")
        return cls(e, "lqr")

    @property
    def obs_dim(self):
        return self._e.obs_dim

    @property
    def act_dim(self):
        return self._e.act_dim

    @property
    def act_limit(self):
        return np.ctypeslib.as_array(
            self._e.act_limit, shape=(self.act_dim,)).copy()

    def reset(self, seed=0):
        rng = _as_rng(seed)
        obs = np.empty(self.obs_dim)
        self._e.reset(ctypes.addressof(self._e),
                      ctypes.addressof(rng._s), _ptr(obs))
        return obs

    def step(self, action, seed=0):
        """Returns (obs, reward, done)."""
        rng = _as_rng(seed)
        act = _arr(action)
        if act.size != self.act_dim:
            raise ValueError(f"action must have {self.act_dim} entries")
        obs = np.empty(self.obs_dim)
        done = _i()
        r = self._e.step(ctypes.addressof(self._e), _ptr(act),
                         ctypes.addressof(rng._s), _ptr(obs),
                         ctypes.byref(done))
        return obs, r, bool(done.value)

    def close(self):
        if not self._closed:
            self._e.destroy(ctypes.addressof(self._e))
            self._closed = True

    def __del__(self):
        if hasattr(self, "_closed"):
            self.close()


# ---------------- tabular TD ----------------
def _td_config(alpha, gamma, eps0, eps1, episodes, max_steps):
    cfg = _TdConfig()
    cfg.alpha, cfg.gamma = float(alpha), float(gamma)
    cfg.eps0, cfg.eps1 = float(eps0), float(eps1)
    cfg.episodes, cfg.max_steps = int(episodes), int(max_steps)
    return cfg


def eps_greedy(Q, s, eps, seed=0):
    """Epsilon-greedy action from Q (nS, nA) at state s."""
    Q = np.ascontiguousarray(np.asarray(Q, dtype=np.float64))
    if Q.ndim != 2:
        raise ValueError("Q must be 2-D (nS, nA)")
    return _lib.rl_eps_greedy(_ptr(Q), int(s), Q.shape[1], float(eps),
                              ctypes.byref(_as_rng(seed)._s))


def _td_control(fn_name, env, alpha, gamma, eps0, eps1, episodes,
                max_steps, seed, Q0, extra=()):
    Q = (np.zeros((env.nS, env.nA)) if Q0 is None else
         np.ascontiguousarray(np.asarray(Q0, dtype=np.float64)).copy())
    if Q.shape != (env.nS, env.nA):
        raise ValueError(f"Q0 must have shape {(env.nS, env.nA)}")
    cfg = _td_config(alpha, gamma, eps0, eps1, episodes, max_steps)
    tail = getattr(_lib, fn_name)(
        ctypes.byref(env._e), _ptr(Q), ctypes.byref(cfg), *extra,
        ctypes.byref(_as_rng(seed)._s))
    if tail <= -1e99:
        raise ValueError(f"{fn_name} failed")
    return Q, tail


def q_learning(env, alpha=0.2, gamma=0.99, eps0=1.0, eps1=0.01,
               episodes=30000, max_steps=100, seed=42, Q0=None):
    """Q-learning on a TabEnv.  Epsilon decays linearly eps0 -> eps1.
    Returns (Q (nS,nA), mean return over the last 10% of episodes)."""
    return _td_control("rl_q_learning", env, alpha, gamma, eps0, eps1,
                       episodes, max_steps, seed, Q0)


def sarsa(env, alpha=0.2, gamma=0.99, eps0=1.0, eps1=0.01,
          episodes=30000, max_steps=100, seed=42, Q0=None):
    """SARSA; same signature/returns as q_learning."""
    return _td_control("rl_sarsa", env, alpha, gamma, eps0, eps1,
                       episodes, max_steps, seed, Q0)


def expected_sarsa(env, alpha=0.2, gamma=0.99, eps0=1.0, eps1=0.01,
                   episodes=30000, max_steps=100, seed=42, Q0=None):
    return _td_control("rl_expected_sarsa", env, alpha, gamma, eps0,
                       eps1, episodes, max_steps, seed, Q0)


def sarsa_lambda(env, lambda_=0.8, alpha=0.2, gamma=0.99, eps0=1.0,
                 eps1=0.01, episodes=30000, max_steps=100, seed=42,
                 Q0=None):
    """SARSA(lambda), accumulating traces."""
    return _td_control("rl_sarsa_lambda", env, alpha, gamma, eps0, eps1,
                       episodes, max_steps, seed, Q0,
                       extra=(float(lambda_),))


def _td_eval(fn_name, env, policy, alpha, gamma, episodes, max_steps,
             seed, extra=()):
    policy = np.ascontiguousarray(
        np.asarray(policy, dtype=np.int32).ravel())
    if policy.size != env.nS:
        raise ValueError(f"policy must have {env.nS} entries")
    V = np.zeros(env.nS)
    cfg = _td_config(alpha, gamma, 0.0, 0.0, episodes, max_steps)
    ret = getattr(_lib, fn_name)(
        ctypes.byref(env._e), _iptr(policy), _ptr(V), ctypes.byref(cfg),
        *extra, ctypes.byref(_as_rng(seed)._s))
    if ret <= -1e99:
        raise ValueError(f"{fn_name} failed")
    return V, ret


def td0_eval(env, policy, alpha=0.05, gamma=0.95, episodes=20000,
             max_steps=200, seed=99):
    """TD(0) prediction for a fixed policy.  Returns (V, mean return)."""
    return _td_eval("rl_td0_eval", env, policy, alpha, gamma, episodes,
                    max_steps, seed)


def nstep_td_eval(env, policy, n=4, alpha=0.05, gamma=0.95,
                  episodes=20000, max_steps=200, seed=99):
    return _td_eval("rl_nstep_td_eval", env, policy, alpha, gamma,
                    episodes, max_steps, seed, extra=(int(n),))


def td_lambda_eval(env, policy, lambda_=0.0, alpha=0.05, gamma=0.95,
                   episodes=20000, max_steps=200, seed=99):
    return _td_eval("rl_td_lambda_eval", env, policy, alpha, gamma,
                    episodes, max_steps, seed, extra=(float(lambda_),))


# ---------------- deep-RL helpers ----------------
def gae(rewards, values, dones, last_value=0.0, gamma=0.99, lambda_=0.95):
    """Generalized advantage estimation.  dones[t]=1 if the episode
    ended after step t.  Returns (advantages, returns)."""
    r, v = _arr(rewards), _arr(values)
    d = np.ascontiguousarray(np.asarray(dones, dtype=np.int32).ravel())
    if not (r.size == v.size == d.size) or r.size == 0:
        raise ValueError("rewards/values/dones must be equal non-empty")
    adv, ret = np.empty(r.size), np.empty(r.size)
    _lib.rl_gae(_ptr(r), _ptr(v), _iptr(d), float(last_value),
                float(gamma), float(lambda_), r.size, _ptr(adv), _ptr(ret))
    return adv, ret


def ppo_clipped_surrogate(ratio, adv, clip_eps=0.2):
    return _lib.rl_ppo_clipped_surrogate(float(ratio), float(adv),
                                         float(clip_eps))


def ppo_approx_kl(logratio):
    """Schulman k3 approx-KL estimator from log(pi/pi_old)."""
    return _lib.rl_ppo_approx_kl(float(logratio))


def lqr_optimal(gamma=1.0):
    """Discounted DARE solution for the built-in LQR: optimal
    u = -K x, value = -x' P x.  Returns (K (2,), P (2,2))."""
    K, P = np.empty(2), np.empty(4)
    rc = _lib.rl_lqr_optimal(float(gamma), _ptr(K), _ptr(P))
    if rc < 0:
        raise ValueError("rl_lqr_optimal failed to converge")
    return K, P.reshape(2, 2)


def squashed_gaussian_logprob(mean, log_std, eps):
    """SAC squashed-Gaussian log-prob; returns (logprob, action)."""
    mean, log_std, eps = _arr(mean), _arr(log_std), _arr(eps)
    if not (mean.size == log_std.size == eps.size):
        raise ValueError("mean/log_std/eps must have equal length")
    action = np.empty(mean.size)
    lp = _lib.rl_squashed_gaussian_logprob(
        _ptr(mean), _ptr(log_std), _ptr(eps), mean.size, _ptr(action))
    return lp, action


def sac_actor_grad_row(mean, log_std, eps, alpha, dQ_dact):
    """Gradient of L = alpha*logp - Q(action) wrt (mean, log_std)."""
    mean, log_std, eps, dQ = _arr(mean), _arr(log_std), _arr(eps), \
        _arr(dQ_dact)
    if not (mean.size == log_std.size == eps.size == dQ.size):
        raise ValueError("all inputs must have equal length")
    dmean, dlogstd = np.empty(mean.size), np.empty(mean.size)
    _lib.rl_sac_actor_grad_row(_ptr(mean), _ptr(log_std), _ptr(eps),
                               float(alpha), _ptr(dQ), mean.size,
                               _ptr(dmean), _ptr(dlogstd))
    return dmean, dlogstd



# ---------------- trained policy handle ----------------
class Policy:
    """Trained PPO (actor-critic) or DQN (Q-net) policy handle.

    Obtained from train_ppo/train_dqn with return_policy=True (or
    train_ppo_policy/train_dqn_policy), or Policy.load(path).
    Owns a copy of the trained net and of the training obs_scale,
    so act/probs/q_values take RAW (unscaled) observations.
    Checkpoint format is binary native byte order (same-platform;
    see rl.h) with magic/version/dims validation on load."""

    _KINDS = {0: "ppo", 1: "dqn"}

    def __init__(self, _handle):
        self._h = _handle
        self._closed = False

    @classmethod
    def load(cls, path):
        """Load a checkpoint written by Policy.save.  Raises
        ValueError on a missing/corrupt/truncated/wrong-format
        file (the C loader validates magic, version, kind, dims,
        exact size and finite weights)."""
        handle = _lib.rl_policy_load(os.fsencode(path))
        if not handle:
            raise ValueError(
                f"cannot load policy checkpoint {path!r} "
                "(missing, corrupt, truncated or wrong format)")
        return cls(handle)

    def _check_open(self):
        if self._closed:
            raise ValueError("policy is closed")

    @property
    def kind(self):
        """'ppo' or 'dqn'."""
        self._check_open()
        return self._KINDS[_lib.rl_policy_kind(self._h)]

    @property
    def obs_dim(self):
        self._check_open()
        return _lib.rl_policy_obs_dim(self._h)

    @property
    def n_actions(self):
        self._check_open()
        return _lib.rl_policy_n_actions(self._h)

    @property
    def hidden(self):
        self._check_open()
        return _lib.rl_policy_hidden(self._h)

    def _obs(self, obs):
        obs = _arr(obs)
        if obs.size != self.obs_dim:
            raise ValueError(
                f"obs must have {self.obs_dim} entries, got {obs.size}")
        return obs

    def act(self, obs, greedy=True, seed=0):
        """Action for a raw observation.  PPO: greedy=argmax
        logits, else sample from the policy (seed: int or Rng).
        DQN: always argmax Q (greedy flag ignored -- a Q-net
        defines no sampling distribution)."""
        self._check_open()
        obs = self._obs(obs)
        a = _lib.rl_policy_act(self._h, _ptr(obs), int(bool(greedy)),
                               ctypes.byref(_as_rng(seed)._s))
        if a < 0:
            raise ValueError("rl_policy_act failed")
        return a

    def probs(self, obs):
        """PPO only: action probabilities (n_actions,), sum to 1.
        Raises ValueError for a DQN policy (use q_values)."""
        self._check_open()
        obs = self._obs(obs)
        out = np.empty(self.n_actions)
        if _lib.rl_policy_action_probs(self._h, _ptr(obs),
                                       _ptr(out)) != 0:
            raise ValueError(
                "probs() is only defined for PPO policies; "
                "this is a DQN policy (use q_values())")
        return out

    def q_values(self, obs):
        """DQN only: Q values (n_actions,).  Raises ValueError
        for a PPO policy (use probs())."""
        self._check_open()
        obs = self._obs(obs)
        out = np.empty(self.n_actions)
        if _lib.rl_policy_q_values(self._h, _ptr(obs), _ptr(out)) != 0:
            raise ValueError(
                "q_values() is only defined for DQN policies; "
                "this is a PPO policy (use probs())")
        return out

    def value(self, obs):
        """PPO only: critic value V(obs)."""
        self._check_open()
        obs = self._obs(obs)
        out = np.empty(1)
        if _lib.rl_policy_value(self._h, _ptr(obs), _ptr(out)) != 0:
            raise ValueError(
                "value() is only defined for PPO policies")
        return float(out[0])

    def save(self, path):
        """Write a binary checkpoint (see class docstring)."""
        self._check_open()
        if _lib.rl_policy_save(self._h, os.fsencode(path)) != 0:
            raise OSError(f"cannot save policy checkpoint to {path!r}")

    def close(self):
        if not self._closed:
            _lib.rl_policy_free(self._h)
            self._h = None
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        if hasattr(self, "_closed"):
            self.close()


# ---------------- custom Python environments ----------------
class CustomEnv:
    """Base class / protocol for a custom discrete-action env.

    Subclass (or duck-type: any object with these attributes and
    methods works) and pass an instance to train_ppo, train_dqn
    or train_a2c:

        class MyEnv(rl.CustomEnv):
            obs_dim = 4
            n_actions = 2
            def reset(self, seed):
                self.rng = np.random.default_rng(seed)
                ...
                return obs            # array-like, obs_dim floats
            def step(self, action):
                ...
                return obs, reward, done

    Contract:
    - reset(seed) receives a fresh deterministic seed on every
      reset (derived from the training seed + a reset counter,
      including the post-training eval episodes, which reuse the
      same env object).  Seed your own RNG from it for
      reproducibility; step() gets no seed.
    - step(action) returns (obs, reward, done); done=True means
      terminal (the trainer resets immediately; the returned obs
      is the terminal obs).  Episode-length caps are the
      trainer's max_ep_steps, not the env's.
    - obs must be finite floats of length obs_dim and reward a
      finite float; violations raise after the training call.
    - An exception in reset/step cannot unwind through C: it is
      captured, the trainer finishes the run on dummy
      transitions, and the original exception is re-raised
      (chained) when training returns.  Fix env bugs on a short
      total_steps run first.

    Speed: every reset/step is a ctypes callback into Python
    (~11 us/step bridge overhead measured for a trivial env;
    ~2.2x end-to-end for PPO at hidden=32, ~1.2x for the
    gradient-dominated DQN -- module docstring has the full
    numbers), more if step() is heavy.  No batch/vectorized
    interface exists yet (see the module docstring for why, and
    the planned design)."""

    obs_dim = None
    n_actions = None

    def reset(self, seed):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError


def _is_custom_env(env):
    return all(hasattr(env, attr) for attr in
               ("obs_dim", "n_actions", "reset", "step"))


class _CustomEnvBridge:
    """Wraps a CustomEnv as a C RlEnv of ctypes callbacks.
    Callback objects are kept alive on self for the whole
    training call; errors are captured in self.error."""

    def __init__(self, py_env, base_seed):
        obs_dim, n_actions = py_env.obs_dim, py_env.n_actions
        if not (isinstance(obs_dim, (int, np.integer)) and obs_dim > 0):
            raise ValueError("custom env obs_dim must be a positive int")
        if not (isinstance(n_actions, (int, np.integer))
                and n_actions > 0):
            raise ValueError(
                "custom env n_actions must be a positive int")
        self.py_env = py_env
        self.obs_dim, self.n_actions = int(obs_dim), int(n_actions)
        self.name = None       # no built-in obs_scale default
        self.error = None
        self._base_seed = int(base_seed)
        self._resets = 0
        self._reset_cb = _EnvReset(self._reset)
        self._step_cb = _EnvStep(self._step)
        self._destroy_cb = _EnvDestroy(lambda env_ptr: None)
        e = _Env()
        e.obs_dim, e.n_actions, e.ctx = self.obs_dim, self.n_actions, None
        e.reset, e.step, e.destroy = (self._reset_cb, self._step_cb,
                                      self._destroy_cb)
        self._e = e

    def _next_seed(self):
        seed = (self._base_seed
                + self._resets * 0x9E3779B97F4A7C15) & ((1 << 63) - 1)
        self._resets += 1
        return seed

    def _write_obs(self, obs, obs_ptr):
        obs = np.ascontiguousarray(
            np.asarray(obs, dtype=np.float64).ravel())
        if obs.size != self.obs_dim:
            raise ValueError(
                f"custom env obs must have {self.obs_dim} entries, "
                f"got {obs.size}")
        if not np.isfinite(obs).all():
            raise ValueError("custom env obs must be finite")
        ctypes.memmove(ctypes.cast(obs_ptr, _vp).value,
                       obs.ctypes.data, obs.nbytes)

    def _zero_obs(self, obs_ptr):
        zeros = np.zeros(self.obs_dim)
        ctypes.memmove(ctypes.cast(obs_ptr, _vp).value,
                       zeros.ctypes.data, zeros.nbytes)

    def _reset(self, env_ptr, rng_ptr, obs_ptr):
        if self.error is not None:
            self._zero_obs(obs_ptr)
            return
        try:
            self._write_obs(self.py_env.reset(self._next_seed()), obs_ptr)
        except Exception as exc:  # cannot unwind through C
            self.error = exc
            self._zero_obs(obs_ptr)

    def _step(self, env_ptr, action, rng_ptr, obs_ptr, done_ptr):
        if self.error is not None:
            self._zero_obs(obs_ptr)
            done_ptr[0] = 1
            return 0.0
        try:
            obs, reward, done = self.py_env.step(int(action))
            reward = float(reward)
            if not np.isfinite(reward):
                raise ValueError("custom env reward must be finite")
            self._write_obs(obs, obs_ptr)
            done_ptr[0] = int(bool(done))
            return reward
        except Exception as exc:  # cannot unwind through C
            self.error = exc
            self._zero_obs(obs_ptr)
            done_ptr[0] = 1
            return 0.0


# ---------------- deep trainers ----------------
# Defaults are the verified configs from tests/test_deep.c and
# tests/test_cont.c (see README for the seed-by-seed results; DQN in
# particular is seed-unstable on CartPole and PPO is the reliable
# solver).  Any config field may be overridden by keyword.
_OBS_SCALE = {"cartpole": [2.4, 3.0, 0.2095, 3.0], "gridworld": None,
              "pendulum": [1.0, 1.0, 8.0], "lqr": [1.0, 1.0]}

_DQN_DEFAULTS = dict(hidden=64, lr=1e-3, gamma=0.99, eps0=1.0, eps1=0.01,
                     eps_decay_steps=10000, buffer_size=10000, batch=64,
                     warmup=1000, train_every=4, target_update=500,
                     tau=0.005, double_dqn=1, total_steps=60000,
                     max_ep_steps=200, eval_episodes=100)
_A2C_DEFAULTS = dict(hidden=64, lr=1e-3, gamma=0.99, lambda_=0.95,
                     ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
                     rollout=128, total_steps=60000, max_ep_steps=100,
                     eval_episodes=50)
_PPO_DEFAULTS = dict(hidden=64, lr=2.5e-3, gamma=0.99, lambda_=0.95,
                     ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
                     clip_eps=0.2, rollout=2048, epochs=10, minibatch=64,
                     total_steps=100000, max_ep_steps=200,
                     eval_episodes=100)
_DDPG_DEFAULTS = dict(hidden=64, lr_actor=1e-3, lr_critic=1e-3,
                      gamma=0.99, tau=0.005, noise_sigma=0.2,
                      ou_theta=0.15, buffer_size=50000, batch=32,
                      warmup=1000, train_every=1, total_steps=15000,
                      max_ep_steps=200, eval_episodes=50,
                      reward_scale=0.1)
_TD3_DEFAULTS = dict(hidden=64, lr_actor=1e-3, lr_critic=1e-3,
                     gamma=0.99, tau=0.005, noise_sigma=0.1,
                     target_noise=0.2, noise_clip=0.5, policy_delay=2,
                     buffer_size=50000, batch=32, warmup=1000,
                     train_every=1, total_steps=15000, max_ep_steps=200,
                     eval_episodes=50, reward_scale=0.1)
_SAC_DEFAULTS = dict(hidden=64, lr_actor=1e-3, lr_critic=1e-3,
                     gamma=0.99, tau=0.005, alpha_init=0.2, auto_alpha=1,
                     target_entropy=0.0, lr_alpha=3e-4,
                     buffer_size=50000, batch=32, warmup=1000,
                     train_every=1, total_steps=15000, max_ep_steps=200,
                     eval_episodes=50, reward_scale=0.1)
# LQR verified variants (gamma 0.98, 12k steps, 100-step cap).
_LQR_OVERRIDES = {
    "ddpg": dict(lr_actor=5e-4, lr_critic=5e-4, gamma=0.98,
                 total_steps=12000, max_ep_steps=100, eval_episodes=200),
    "td3": dict(lr_actor=5e-4, lr_critic=5e-4, gamma=0.98,
                noise_sigma=0.1, target_noise=0.1, noise_clip=0.3,
                total_steps=12000, max_ep_steps=100, eval_episodes=200),
    "sac": dict(gamma=0.98, total_steps=12000, max_ep_steps=100,
                eval_episodes=200),
}


def _make_config(struct_cls, defaults, overrides, obs_dim, env_name):
    cfg = struct_cls()
    values = dict(defaults)
    obs_scale = overrides.pop("obs_scale", _OBS_SCALE.get(env_name))
    unknown = set(overrides) - set(values)
    if unknown:
        raise TypeError(f"unknown config field(s): {sorted(unknown)}")
    values.update(overrides)
    for name, value in values.items():
        setattr(cfg, name, value)
    keepalive = None
    if obs_scale is not None:
        keepalive = _arr(obs_scale)
        if keepalive.size != obs_dim:
            raise ValueError(
                f"obs_scale must have {obs_dim} entries for this env")
        cfg.obs_scale = _ptr(keepalive)
    return cfg, keepalive


def _stats_dict(st):
    return {name: getattr(st, name) for name, _ in _TrainStats._fields_}


def _train_discrete(fn_name, struct_cls, defaults, env, seed, overrides,
                    return_policy=False):
    own = isinstance(env, str)
    bridge = None
    if own:
        env = {"cartpole": Env.cartpole,
               "gridworld": Env.gridworld}[env]()
    elif isinstance(env, Env):
        pass
    elif _is_custom_env(env):
        # Custom-env reset seeds derive from the training seed
        # (an Rng seed contributes its current state, unconsumed).
        base_seed = seed._s.s if isinstance(seed, Rng) else int(seed)
        bridge = _CustomEnvBridge(env, base_seed)
        env = bridge
    else:
        raise TypeError(
            "env must be 'cartpole', 'gridworld', an Env, or a "
            "custom env (obs_dim/n_actions/reset/step; see CustomEnv)")
    policy = None
    try:
        cfg, _keep = _make_config(struct_cls, defaults, overrides,
                                  env.obs_dim, env.name)
        st = _TrainStats()
        if return_policy:
            handle = _vp()
            getattr(_lib, fn_name + "_policy")(
                ctypes.byref(env._e), ctypes.byref(cfg),
                ctypes.byref(_as_rng(seed)._s), ctypes.byref(st),
                ctypes.byref(handle))
            if handle.value:
                policy = Policy(handle.value)
        else:
            getattr(_lib, fn_name)(
                ctypes.byref(env._e), ctypes.byref(cfg),
                ctypes.byref(_as_rng(seed)._s), ctypes.byref(st))
        if bridge is not None and bridge.error is not None:
            if policy is not None:
                policy.close()
            raise RuntimeError(
                "custom env raised during training "
                f"({bridge.error!r}); the run finished on dummy "
                "transitions and its stats/policy are discarded"
            ) from bridge.error
        if return_policy:
            if policy is None:
                raise RuntimeError(
                    f"{fn_name}_policy returned no policy handle "
                    "(allocation failure?)")
            return _stats_dict(st), policy
        return _stats_dict(st)
    finally:
        if own:
            env.close()


def _train_continuous(fn_name, struct_cls, defaults, algo, env, seed,
                      overrides):
    own = isinstance(env, str)
    if own:
        env = {"pendulum": CEnv.pendulum, "lqr": CEnv.lqr}[env]()
    elif not isinstance(env, CEnv):
        raise TypeError("env must be 'pendulum', 'lqr' or a CEnv")
    try:
        merged = dict(defaults)
        if env.name == "lqr":
            merged.update(_LQR_OVERRIDES[algo])
        cfg, _keep = _make_config(struct_cls, merged, overrides,
                                  env.obs_dim, env.name)
        st = _TrainStats()
        getattr(_lib, fn_name)(ctypes.byref(env._e), ctypes.byref(cfg),
                               ctypes.byref(_as_rng(seed)._s),
                               ctypes.byref(st))
        return _stats_dict(st)
    finally:
        if own:
            env.close()


def train_dqn(env="cartpole", seed=100, return_policy=False, **overrides):
    """Train DQN (replay + target net + Double-DQN switch) and eval
    greedily.  env: 'cartpole', 'gridworld', an Env, or a custom
    env (see CustomEnv; callback per step, slower -- module
    docstring).  Returns stats dict (eval_return,
    train_first/last, episodes, steps, ...), or (stats, Policy)
    with return_policy=True.  Note the honest C-test result: DQN
    solves CartPole on only 1/3 seeds (mean eval 135); PPO is
    reliable.  Custom envs get no default obs_scale (pass
    obs_scale=[...] if your obs need dividing down)."""
    return _train_discrete("rl_dqn_train", _DqnConfig, _DQN_DEFAULTS,
                           env, seed, overrides,
                           return_policy=return_policy)


def train_dqn_policy(env="cartpole", seed=100, **overrides):
    """train_dqn with return_policy=True: returns (stats, Policy)."""
    return train_dqn(env, seed=seed, return_policy=True, **overrides)


def train_a2c(env="gridworld", seed=300, **overrides):
    """Train A2C (GAE).  Default env is the verified one-hot
    gridworld (eval -6.0 = optimal); 'cartpole' and custom envs
    (see CustomEnv) also work.  Stats only -- no policy handle
    for A2C yet."""
    return _train_discrete("rl_a2c_train", _A2cConfig, _A2C_DEFAULTS,
                           env, seed, overrides)


def train_ppo(env="cartpole", seed=200, return_policy=False, **overrides):
    """Train PPO (clipped surrogate + GAE).  env: 'cartpole',
    'gridworld', an Env, or a custom env (see CustomEnv; callback
    per step, slower -- module docstring).  Returns stats dict,
    or (stats, Policy) with return_policy=True.  Verified: solves
    CartPole 3/3 seeds (eval ~200 at the 200-step cap).  Custom
    envs get no default obs_scale (pass obs_scale=[...] if your
    obs need dividing down)."""
    return _train_discrete("rl_ppo_train", _PpoConfig, _PPO_DEFAULTS,
                           env, seed, overrides,
                           return_policy=return_policy)


def train_ppo_policy(env="cartpole", seed=200, **overrides):
    """train_ppo with return_policy=True: returns (stats, Policy)."""
    return train_ppo(env, seed=seed, return_policy=True, **overrides)


def train_ddpg(env="pendulum", seed=400, **overrides):
    """Train DDPG on 'pendulum' or 'lqr'.  Verified eval: Pendulum
    -142, LQR -8.7 (optimum -5.14, zero policy -13.9)."""
    return _train_continuous("rl_ddpg_train", _DdpgConfig,
                             _DDPG_DEFAULTS, "ddpg", env, seed, overrides)


def train_td3(env="pendulum", seed=400, **overrides):
    """Train TD3 on 'pendulum' or 'lqr'.  Verified eval: Pendulum
    -170, LQR -7.8."""
    return _train_continuous("rl_td3_train", _Td3Config, _TD3_DEFAULTS,
                             "td3", env, seed, overrides)


def train_sac(env="pendulum", seed=400, **overrides):
    """Train SAC (auto-alpha by default) on 'pendulum' or 'lqr'.
    Verified eval: Pendulum -137..-153 (3/3 seeds), LQR within 4% of
    the analytic optimum.  Stats include final alpha/entropy."""
    return _train_continuous("rl_sac_train", _SacConfig, _SAC_DEFAULTS,
                             "sac", env, seed, overrides)
