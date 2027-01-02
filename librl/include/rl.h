#ifndef RL_H
#define RL_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* ---------- RNG (xorshift64*) ---------- */
typedef struct { uint64_t s; } RlRng;
void rl_rng_seed(RlRng *r, uint64_t seed);
double rl_rng_uniform(RlRng *r);          /* [0,1) */
double rl_rng_normal(RlRng *r);           /* standard normal */
double rl_rng_beta(RlRng *r, double a, double b);
double rl_rng_gamma(RlRng *r, double shape); /* Gamma(shape, scale=1) */
int rl_rng_int(RlRng *r, int n);          /* [0,n) */

/* ---------- Multi-armed bandits ---------- */
typedef enum { RL_BANDIT_EPS_GREEDY=0, RL_BANDIT_UCB1, RL_BANDIT_THOMPSON, RL_BANDIT_SOFTMAX } RlBanditKind;
typedef struct {
    RlBanditKind kind; int k; double param; /* eps / UCB coeff c (0=>sqrt2) / - / temperature */
    long *counts; double *means; double *alpha, *beta; long t;
    double cum_reward, cum_regret;
} RlBandit;
int rl_bandit_init(RlBandit *b, RlBanditKind kind, int k, double param);
void rl_bandit_free(RlBandit *b);
int rl_bandit_select(RlBandit *b, RlRng *rng);
void rl_bandit_update(RlBandit *b, int arm, double reward);
/* Bernoulli arms with success probs p[0..k-1]; runs n pulls, returns cum regret */
double rl_bandit_run_bernoulli(RlBandit *b, const double *p, int n, RlRng *rng);

/* ---------- Finite MDP + dynamic programming ---------- */
typedef struct {
    int nS, nA; double gamma;
    double *P;        /* P[(s*nA+a)*nS + s'] */
    double *R;        /* expected immediate reward R[s*nA+a] */
    int *terminal;    /* terminal[s] != 0 => V=0, no actions */
} RlMdp;
int rl_mdp_init(RlMdp *m, int nS, int nA, double gamma);
void rl_mdp_free(RlMdp *m);
void rl_mdp_set(RlMdp *m, int s, int a, int sp, double prob, double reward);
double rl_mdp_q(const RlMdp *m, const double *V, int s, int a);
/* policy[s] = action. Iterative evaluation to tol; returns sweeps or -1 */
int rl_policy_eval_iter(const RlMdp *m, const int *policy, double *V, double tol);
/* Exact evaluation via linear solve (I - gamma P_pi) V = R_pi */
int rl_policy_eval_linear(const RlMdp *m, const int *policy, double *V);
int rl_value_iteration(const RlMdp *m, double *V, int *policy, double tol);
int rl_policy_iteration(const RlMdp *m, double *V, int *policy);
double rl_bellman_residual(const RlMdp *m, const double *V);

/* ---------- Environments ---------- */
/* Generic env interface (Phase 2 deep RL reuses this):
   obs is a double vector of obs_dim; discrete actions 0..n_actions-1. */
typedef struct RlEnv {
    int obs_dim, n_actions;
    void *ctx;
    void (*reset)(struct RlEnv *env, RlRng *rng, double *obs);
    double (*step)(struct RlEnv *env, int action, RlRng *rng, double *obs, int *done);
    void (*destroy)(struct RlEnv *env);
} RlEnv;

/* Tabular env: integer states, for TD methods. */
typedef struct RlTabEnv {
    int nS, nA; void *ctx;
    int (*reset)(struct RlTabEnv *env, RlRng *rng);
    double (*step)(struct RlTabEnv *env, int s, int a, RlRng *rng, int *sp, int *done);
    void (*destroy)(struct RlTabEnv *env);
} RlTabEnv;

/* Gridworld: w x h, start (0,h-1) bottom-left, goal top-right (terminal); with cliff, goal is bottom-right, optional cliff along bottom row between start and goal
   (reward -100, teleport back to start, non-terminal: Sutton & Barto
   cliff walking), optional walls (array of cell indices or NULL),
   slip = prob. of random action instead of chosen. Step reward -1. */
int rl_env_gridworld(RlTabEnv *env, int w, int h, int cliff, const int *walls, int n_walls, double slip);
int rl_env_gridworld_generic(RlEnv *env, int w, int h, int cliff, double slip); /* one-hot obs */
/* MDP version of the same gridworld (for DP ground truth). slip as above. */
int rl_mdp_gridworld(RlMdp *m, int w, int h, int cliff, double slip);
/* Chain MDP: n states in a line; action 0=left 1=right, slip flips;
   reward +1 entering last state (terminal), 0 else. Start state 0. */
int rl_mdp_chain(RlMdp *m, int n, double slip, double gamma);
int rl_env_chain(RlTabEnv *env, int n, double slip);

/* ---------- Tabular TD ---------- */
int rl_eps_greedy(const double *Q, int s, int nA, double eps, RlRng *rng);
typedef struct { double alpha, gamma, eps0, eps1; int episodes, max_steps; } RlTdConfig;
/* Q is nS*nA, caller-allocated (zero-init). Returns mean episode return
   over the last 10% of episodes, or -1e100 on error. */
double rl_q_learning(RlTabEnv *env, double *Q, const RlTdConfig *cfg, RlRng *rng);
double rl_sarsa(RlTabEnv *env, double *Q, const RlTdConfig *cfg, RlRng *rng);
double rl_expected_sarsa(RlTabEnv *env, double *Q, const RlTdConfig *cfg, RlRng *rng);
double rl_sarsa_lambda(RlTabEnv *env, double *Q, const RlTdConfig *cfg, double lambda, RlRng *rng);
/* Prediction: evaluate fixed policy (policy[s]=action) */
double rl_td0_eval(RlTabEnv *env, const int *policy, double *V, const RlTdConfig *cfg, RlRng *rng);
double rl_nstep_td_eval(RlTabEnv *env, const int *policy, double *V, const RlTdConfig *cfg, int n, RlRng *rng);
double rl_td_lambda_eval(RlTabEnv *env, const int *policy, double *V, const RlTdConfig *cfg, double lambda, RlRng *rng);

/* ---------- Deep RL (Phase 2) ---------- */
/* CartPole: obs [x, x_dot, theta, theta_dot], actions 0=left 1=right,
   reward +1/step, terminal |x|>2.4 or |theta|>12deg. No step cap in env
   (trainers cap episodes; classic solved threshold uses 200-step cap). */
int rl_env_cartpole(RlEnv *env);

/* Generalized advantage estimation. dones[t]=1 if episode ended AFTER
   step t (terminal, no bootstrap). last_value = V(s_n) for bootstrap
   when final step is not terminal. adv/ret caller-allocated n. */
void rl_gae(const double *rewards,const double *values,const int *dones,
            double last_value,double gamma,double lambda,int n,
            double *adv,double *ret);
/* PPO clipped surrogate objective for one sample (to maximize):
   min(ratio*adv, clip(ratio,1-eps,1+eps)*adv). */
double rl_ppo_clipped_surrogate(double ratio,double adv,double clip_eps);
/* Schulman k3 approx KL estimator from logratio=log(pi/pi_old):
   (ratio-1)-logratio, unbiased, >=0 in expectation. */
double rl_ppo_approx_kl(double logratio);

typedef struct {
    double eval_return;      /* greedy/stochastic eval mean after training */
    double train_first;      /* mean return, first 10 finished episodes */
    double train_last;       /* mean return, last 10 finished episodes */
    int episodes; long steps;
    double approx_kl, clip_frac; /* PPO final update; 0 otherwise */
    double alpha, entropy;       /* SAC final; 0 otherwise */
} RlTrainStats;

typedef struct {
    int hidden; double lr, gamma;
    double eps0, eps1; long eps_decay_steps;
    int buffer_size, batch, warmup, train_every;
    int target_update;       /* hard update every N gradient steps; 0 => soft */
    double tau;              /* soft update rate when target_update==0 */
    int double_dqn;
    long total_steps; int max_ep_steps, eval_episodes;
    const double *obs_scale; /* optional per-dim divisors, or NULL */
} RlDqnConfig;
/* Trains DQN on env; returns eval mean return (greedy), stats filled. */
double rl_dqn_train(RlEnv *env,const RlDqnConfig *cfg,RlRng *rng,RlTrainStats *stats);

typedef struct {
    int hidden; double lr, gamma, lambda;
    double ent_coef, vf_coef, max_grad_norm;
    int rollout;             /* steps per update */
    long total_steps; int max_ep_steps, eval_episodes;
    const double *obs_scale;
} RlA2cConfig;
double rl_a2c_train(RlEnv *env,const RlA2cConfig *cfg,RlRng *rng,RlTrainStats *stats);

typedef struct {
    int hidden; double lr, gamma, lambda;
    double ent_coef, vf_coef, max_grad_norm, clip_eps;
    int rollout, epochs, minibatch;
    long total_steps; int max_ep_steps, eval_episodes;
    const double *obs_scale;
} RlPpoConfig;
double rl_ppo_train(RlEnv *env,const RlPpoConfig *cfg,RlRng *rng,RlTrainStats *stats);

/* ---------- Trained policy handle + checkpoint ----------
   Opaque handle owning a deep copy of the trained net and of
   cfg->obs_scale (so act/probs/Q apply the same obs scaling the
   trainer used). The *_train_policy variants behave exactly like
   rl_ppo_train / rl_dqn_train -- same training, same eval, same
   RNG consumption and seed results, whether or not a policy is
   requested -- and additionally hand back the policy through
   out_policy (set to NULL first; NULL on allocation failure even
   if training succeeded). Caller frees with rl_policy_free.
   A2C/DDPG/TD3/SAC have no policy handle yet. */
typedef enum { RL_POLICY_PPO=0, RL_POLICY_DQN=1 } RlPolicyKind;
typedef struct RlPolicy RlPolicy;
double rl_ppo_train_policy(RlEnv *env,const RlPpoConfig *cfg,RlRng *rng,
                           RlTrainStats *stats,RlPolicy **out_policy);
double rl_dqn_train_policy(RlEnv *env,const RlDqnConfig *cfg,RlRng *rng,
                           RlTrainStats *stats,RlPolicy **out_policy);
int rl_policy_kind(const RlPolicy *p);      /* RlPolicyKind, -1 if NULL */
int rl_policy_obs_dim(const RlPolicy *p);
int rl_policy_n_actions(const RlPolicy *p);
int rl_policy_hidden(const RlPolicy *p);
/* Action for a raw (unscaled) obs. PPO: greedy=argmax logits,
   else sample from the policy (rng required, else -1).
   DQN: always argmax Q (greedy flag ignored -- a Q-net defines
   no sampling distribution). Returns -1 on bad input. */
int rl_policy_act(const RlPolicy *p,const double *obs,int greedy,RlRng *rng);
/* PPO only: softmax action probabilities into probs_out[n_actions].
   0 on success, -1 on wrong kind / bad input. */
int rl_policy_action_probs(const RlPolicy *p,const double *obs,double *probs_out);
/* DQN only: Q values into q_out[n_actions]. 0 / -1 as above. */
int rl_policy_q_values(const RlPolicy *p,const double *obs,double *q_out);
/* PPO only: critic value V(obs). 0 / -1 as above. */
int rl_policy_value(const RlPolicy *p,const double *obs,double *value_out);
/* Binary checkpoint: magic + version + kind/dims + obs_scale +
   net weights (native byte order/doubles -- same-platform
   format, not portable interchange; no checksum). Save returns
   0 / -1. Load validates magic, version, kind, dims, nout
   consistency, exact file size and finite weights/scale, and
   returns NULL on any mismatch or I/O error. */
int rl_policy_save(const RlPolicy *p,const char *path);
RlPolicy *rl_policy_load(const char *path);
void rl_policy_free(RlPolicy *p);           /* NULL-safe */

/* ---------- Continuous control (Phase 3) ---------- */
/* Continuous-action env: action vector in [-act_limit[i], act_limit[i]].
   Trainers work in normalized [-1,1] action space internally. */
typedef struct RlCEnv {
    int obs_dim, act_dim;
    double *act_limit;   /* per-dim symmetric limit, owned by env */
    void *ctx;
    void (*reset)(struct RlCEnv *env, RlRng *rng, double *obs);
    double (*step)(struct RlCEnv *env, const double *action, RlRng *rng,
                   double *obs, int *done);
    void (*destroy)(struct RlCEnv *env);
} RlCEnv;

/* Pendulum (gym classic): obs [cos th, sin th, th_dot], torque in
   [-2,2], reward -(th^2 + 0.1 th_dot^2 + 0.001 u^2), th normalized.
   Never terminal; trainers cap episodes (200 steps classic).
   Random policy ~ -1200 over 200 steps. */
int rl_cenv_pendulum(RlCEnv *env);
/* Discrete LQR double integrator: x' = A x + B u, dt=0.1,
   A=[[.95,.1],[0,.95]] (damped), B=[[.005],[.1]], reward -(x'x + 0.5 u^2),
   u in [-5,5], reset x ~ U[-1,1]^2. Terminal if |x_i|>10
   (safety bound; optimal policy never reaches it). */
int rl_cenv_lqr(RlCEnv *env);
/* Discounted DARE solution for the LQR above: optimal u = -K x,
   value = -x' P x. K[2], P[4] row-major. Iterates to convergence.
   Returns iterations or -1. */
int rl_lqr_optimal(double gamma, double *K, double *P);
/* Squashed-Gaussian (SAC) log-prob: pre = mean + exp(log_std)*eps,
   action = tanh(pre) (normalized). Fills action_out if non-NULL. */
double rl_squashed_gaussian_logprob(const double *mean,const double *log_std,
                                    const double *eps,int dim,double *action_out);
/* SAC actor-loss gradient row: L = alpha*logp - Q(action), eps fixed.
   dQ_dact = dQ/d(action). Fills dmean/dlogstd (dim each). */
void rl_sac_actor_grad_row(const double *mean,const double *log_std,
                           const double *eps,double alpha,const double *dQ_dact,
                           int dim,double *dmean,double *dlogstd);

typedef struct {
    int hidden; double lr_actor, lr_critic, gamma, tau;
    double noise_sigma;      /* exploration noise, normalized action space */
    double ou_theta;         /* >0: Ornstein-Uhlenbeck; 0: Gaussian noise */
    int buffer_size, batch, warmup, train_every;
    long total_steps; int max_ep_steps, eval_episodes;
    const double *obs_scale; double reward_scale; /* 0 => 1 */
} RlDdpgConfig;
double rl_ddpg_train(RlCEnv *env,const RlDdpgConfig *cfg,RlRng *rng,RlTrainStats *stats);

typedef struct {
    int hidden; double lr_actor, lr_critic, gamma, tau;
    double noise_sigma;                  /* exploration (Gaussian) */
    double target_noise, noise_clip;     /* target policy smoothing */
    int policy_delay;                    /* actor update every N critic updates */
    int buffer_size, batch, warmup, train_every;
    long total_steps; int max_ep_steps, eval_episodes;
    const double *obs_scale; double reward_scale;
} RlTd3Config;
double rl_td3_train(RlCEnv *env,const RlTd3Config *cfg,RlRng *rng,RlTrainStats *stats);

typedef struct {
    int hidden; double lr_actor, lr_critic, gamma, tau;
    double alpha_init;       /* entropy temperature */
    int auto_alpha;          /* tune alpha to target_entropy */
    double target_entropy;   /* 0 => -act_dim (standard heuristic) */
    double lr_alpha;
    int buffer_size, batch, warmup, train_every;
    long total_steps; int max_ep_steps, eval_episodes;
    const double *obs_scale; double reward_scale;
} RlSacConfig;
double rl_sac_train(RlCEnv *env,const RlSacConfig *cfg,RlRng *rng,RlTrainStats *stats);

/* ---------- Linear contextual Thompson sampling (meta-labeler) ----------
   One binary decision per context x in R^d (d configurable, 3-5
   typical: e.g. [1, signal strength, vol regime, ...] -- the caller
   supplies the intercept as x[0]=1 if one is wanted).  Reward model
   r = x'w + eps, eps ~ N(0, sigma2), r an R-multiple (realized
   profit in units of initial risk) for the meta-labeler use: a
   primary signal proposes a trade, this decides take/skip.

   Posterior (Agrawal & Goyal LinTS form, with discounting):
     w ~ N(w_hat, v^2 sigma2 B^{-1}),   w_hat = B^{-1} f
     B <- gamma B + x x',   f <- gamma f + r x     (on update only)
   With sigma2=1 this is exactly N(w_hat, v^2 B^{-1}); sigma2 only
   rescales the exploration width v.  Prior: B0 = lambda I,
   f0 = lambda w0, i.e. w ~ N(w0, sigma2/lambda I) -- an informative
   prior (w0 from a backtest, lambda its strength in pseudo-
   observations).  gamma in (0,1] discounts old evidence (default
   0.98, effective memory ~1/(1-gamma)=50 updates; the prior is
   discounted too and washes out).  gamma=1 is exact Bayesian linear
   regression under the model; gamma<1 is a discounted pseudo-
   posterior for non-stationary w -- it never fully concentrates,
   so exploration (and its regret cost) never switches off.

   Optional Normal-Inverse-Gamma mode (use_nig): sigma2 unknown,
   sigma2 ~ InvGamma(a0,b0) a priori (defaults a0=2,b0=1, prior mean
   1), w|sigma2 ~ N(w0, sigma2/lambda I).  With q maintained as
   q <- gamma q + r^2 (q0 = lambda||w0||^2) and n_eff <- gamma n_eff+1,
   the (pseudo-)posterior is a = a0 + n_eff/2,
   b = b0 + (q - f'w_hat)/2, sigma2|data ~ InvGamma(a,b); each
   decide samples sigma2 = b/Gamma(a,1) first, then w.  Exact
   conjugacy only at gamma=1; gamma<1 is the discounted analogue.
   Use it when the R-multiple noise scale is unknown or drifting;
   fixed sigma2 is one less moving part when it is known.

   Protocol / selective labels: rl_lints_decide samples
   w_tilde from the posterior, returns score = x'w_tilde and
   take = (score > threshold) (strict: equality skips; threshold
   can carry transaction costs, e.g. 0.05R).  Decide does NOT
   update the posterior.  Call rl_lints_update(x, r) only when a
   taken trade exits, with its realized R; skipped trades produce
   no reward observation and must not be updated (their counter-
   factual R is unobserved -- this is bandit feedback, and the
   Thompson exploration is what keeps marginal contexts sampled).
   Contexts/rewards are expected O(1) (standardize x); non-finite
   or |.|>1e100 inputs are rejected with -1 and no state change.
   v=0 is pure posterior-mean greedy (no RNG consumed; with w0=0 it
   never takes at threshold 0 -- the cold-start deadlock Thompson
   sampling exists to avoid).  The handle owns its RNG (seeded at
   create), so a seed fully reproduces a decide sequence. */
typedef struct RlLinTS RlLinTS;
typedef struct {
    int d;                /* context dim, 1..128 */
    double gamma;         /* discount, (0,1]; default 0.98 */
    double v;             /* exploration scale >= 0; default 1 */
    double lambda;        /* prior precision scale > 0; default 1 */
    const double *w0;     /* prior mean [d], copied; NULL => zeros */
    double sigma2;        /* fixed noise variance > 0; default 1 */
    int use_nig;          /* 1 => sample sigma2 (NIG), ignore sigma2 */
    double nig_a0, nig_b0;/* InvGamma prior shape/scale > 0; 2, 1 */
    uint64_t seed;        /* RNG seed; 0 => fixed default stream */
} RlLinTSConfig;
/* Defaults above for dimension d; override fields, then create.
   (A zero-initialized config is invalid: gamma/lambda/sigma2 must
   be positive -- start from this helper.) */
RlLinTSConfig rl_lints_config_default(int d);
RlLinTS *rl_lints_create(const RlLinTSConfig *cfg); /* NULL on bad cfg */
void rl_lints_free(RlLinTS *ts);                    /* NULL-safe */
/* Sample w_tilde, score = x'w_tilde, take = score > threshold.
   score_out / take_out may be NULL.  0 on success, -1 on bad input.
   Does not update the posterior. */
int rl_lints_decide(RlLinTS *ts,const double *x,double threshold,
                    double *score_out,int *take_out);
/* Discounted posterior update with realized reward r (exit only). */
int rl_lints_update(RlLinTS *ts,const double *x,double reward);
/* Back to the prior, RNG re-seeded to the creation seed (so the
   decide sequence replays exactly).  0 / -1. */
int rl_lints_reset(RlLinTS *ts);
/* Re-seed the RNG only (posterior untouched; reset still returns
   to the creation seed).  0 / -1. */
int rl_lints_reseed(RlLinTS *ts,uint64_t seed);
/* Posterior-mean score x'w_hat, deterministic, no RNG consumed. */
int rl_lints_mean_score(const RlLinTS *ts,const double *x,double *out);
int rl_lints_weights(const RlLinTS *ts,double *w_out); /* w_hat [d] */
/* Fixed sigma2, or NIG posterior mean b/(a-1) (+inf while a<=1). */
int rl_lints_sigma2_mean(const RlLinTS *ts,double *out);
int rl_lints_dim(const RlLinTS *ts);            /* -1 if NULL */
long rl_lints_n_updates(const RlLinTS *ts);     /* -1 if NULL */
double rl_lints_effective_n(const RlLinTS *ts); /* discounted count */

#ifdef __cplusplus
}
#endif
#endif
