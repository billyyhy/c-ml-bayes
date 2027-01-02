/* Internal definition of the opaque public RlPolicy handle.
   Only policy.c and the PPO/DQN trainers include this. */
#ifndef RL_POLICY_H
#define RL_POLICY_H
#include "nn.h"

struct RlPolicy {
    int kind;              /* RlPolicyKind */
    int obs_dim, n_actions, hidden;
    double *obs_scale;     /* owned copy, obs_dim entries; NULL = none */
    RlNet net;             /* PPO: nout=n_actions+1 (logits++value);
                              DQN: nout=n_actions (Q values) */
};

/* Deep-copy a trained net (+ obs_scale, may be NULL) into a new
   policy handle. Consumes no RNG, so trainer seed behaviour is
   identical whether or not a policy is requested. NULL on OOM. */
RlPolicy *rl_policy_from_net(int kind, const RlNet *net,
                             const double *obs_scale);

#endif
