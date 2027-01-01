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

#ifdef __cplusplus
}
#endif
#endif
