/* Internal small MLP for deep RL: nin -> nh -> nh -> nout, ReLU hidden.
   Manual backprop + Adam. Not part of public API. */
#ifndef RL_NN_H
#define RL_NN_H
#include "rl.h"
typedef struct {
    int nin, nh, nout;
    double *W1,*b1,*W2,*b2,*W3,*b3;          /* params, row-major [in][out] */
    double *gW1,*gb1,*gW2,*gb2,*gW3,*gb3;    /* grads */
    double *mW1,*mb1,*mW2,*mb2,*mW3,*mb3;    /* Adam m */
    double *vW1,*vb1,*vW2,*vb2,*vW3,*vb3;    /* Adam v */
    long adam_t;
} RlNet;
typedef struct { int n; double *h1,*h2,*out; } RlNetCache;
int  rl_net_init(RlNet *net,int nin,int nh,int nout,double out_std,RlRng *rng);
void rl_net_free(RlNet *net);
void rl_net_copy(RlNet *dst,const RlNet *src);          /* hard target update */
void rl_net_soft_update(RlNet *dst,const RlNet *src,double tau);
/* Forward batch X[n][nin] -> out[n][nout]; cache holds activations. */
int  rl_net_forward(RlNet *net,const double *X,int n,RlNetCache *c);
void rl_net_cache_free(RlNetCache *c);
/* Backward: dOut[n][nout] (already scaled, e.g. by 1/n) accumulates grads.
   X is the same input batch passed to forward. */
void rl_net_backward(RlNet *net,const double *X,RlNetCache *c,const double *dOut);
void rl_net_zero_grad(RlNet *net);
/* Gradient wrt input only (no param grads touched): dX[n][nin]. */
void rl_net_input_grad(RlNet *net,const double *X,RlNetCache *c,
                       const double *dOut,double *dX);
double rl_net_grad_norm(RlNet *net);
void rl_net_adam_step(RlNet *net,double lr,double max_grad_norm); /* clip if >0 */
/* Single-obs forward convenience (no cache kept). */
void rl_net_forward1(RlNet *net,const double *x,double *out);

/* ---- shared policy helpers (actor-critic: out = logits[nA] ++ value) ---- */
void rl_softmax(const double *logits,int n,double *probs);
double rl_logprob_entropy(const double *logits,int nA,int action,double *entropy_out);
/* Fill dOut row (nA+1) for one sample.
   dlogp: dLoss/dlogp(action); adv used only via dlogp by caller.
   value_err = V - return; loss_v = vf_coef*0.5*err^2.
   ent_coef: loss -= ent_coef*H. scale multiplies whole row (e.g. 1/batch). */
void rl_policy_grad_row(const double *logits,int nA,int action,double dlogp,
                        double value_err,double vf_coef,double ent_coef,
                        double scale,double *dOut);
#endif
