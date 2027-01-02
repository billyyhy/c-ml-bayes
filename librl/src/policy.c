#include "policy.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* Trained-policy handle + checkpointing.
 *
 * Checkpoint format (binary, native byte order and native double
 * representation -- a checkpoint is for the same platform/build
 * family, not a portable interchange format):
 *   char[4]  magic "RLPL"
 *   uint32   version (=1)
 *   int32    kind, obs_dim, n_actions, hidden, nout, has_scale
 *   double   obs_scale[obs_dim]        (ones when has_scale==0)
 *   double   W1[obs_dim*hidden], b1[hidden],
 *            W2[hidden*hidden],  b2[hidden],
 *            W3[hidden*nout],    b3[nout]
 * Load validates magic/version/kind/dims (with sanity bounds),
 * nout consistency with kind, exact file size, nonzero finite
 * obs_scale, and finite weights; anything else returns NULL.
 * There is no checksum: a same-size bit flip in the weights is
 * not detected. */

#define RL_POLICY_MAGIC "RLPL"
#define RL_POLICY_VERSION 1u
#define RL_POLICY_MAX_DIM 100000

static int dims_ok(int kind,int obs_dim,int n_actions,int hidden,int nout){
    if(kind!=RL_POLICY_PPO && kind!=RL_POLICY_DQN) return 0;
    if(obs_dim<1||obs_dim>RL_POLICY_MAX_DIM) return 0;
    if(n_actions<1||n_actions>RL_POLICY_MAX_DIM) return 0;
    if(hidden<1||hidden>RL_POLICY_MAX_DIM) return 0;
    if(nout!=(kind==RL_POLICY_PPO? n_actions+1 : n_actions)) return 0;
    /* param count must stay sane (guards corrupt-header allocs) */
    double params=(double)obs_dim*hidden+(double)hidden*hidden
                 +(double)hidden*nout+2.0*hidden+nout;
    return params<1e9;
}

/* Allocate a zeroed net's parameter arrays only (grad/Adam arrays
   stay NULL: a policy never trains, and rl_net_free tolerates
   NULL). No RNG consumed. */
static int net_alloc_params(RlNet *net,int nin,int nh,int nout){
    memset(net,0,sizeof *net);
    net->nin=nin; net->nh=nh; net->nout=nout;
    net->W1=calloc((size_t)nin*nh,sizeof(double));
    net->b1=calloc(nh,sizeof(double));
    net->W2=calloc((size_t)nh*nh,sizeof(double));
    net->b2=calloc(nh,sizeof(double));
    net->W3=calloc((size_t)nh*nout,sizeof(double));
    net->b3=calloc(nout,sizeof(double));
    if(!net->W1||!net->b1||!net->W2||!net->b2||!net->W3||!net->b3){
        rl_net_free(net); return -1;
    }
    return 0;
}

RlPolicy *rl_policy_from_net(int kind,const RlNet *net,
                             const double *obs_scale){
    int n_actions= kind==RL_POLICY_PPO? net->nout-1 : net->nout;
    if(!dims_ok(kind,net->nin,n_actions,net->nh,net->nout)) return NULL;
    RlPolicy *p=calloc(1,sizeof *p);
    if(!p) return NULL;
    p->kind=kind; p->obs_dim=net->nin; p->n_actions=n_actions;
    p->hidden=net->nh;
    if(net_alloc_params(&p->net,net->nin,net->nh,net->nout)<0){
        free(p); return NULL;
    }
    rl_net_copy(&p->net,net);
    if(obs_scale){
        p->obs_scale=malloc((size_t)p->obs_dim*sizeof(double));
        if(!p->obs_scale){ rl_policy_free(p); return NULL; }
        memcpy(p->obs_scale,obs_scale,
               (size_t)p->obs_dim*sizeof(double));
    }
    return p;
}

void rl_policy_free(RlPolicy *p){
    if(!p) return;
    rl_net_free(&p->net);
    free(p->obs_scale);
    free(p);
}

int rl_policy_kind(const RlPolicy *p){ return p? p->kind : -1; }
int rl_policy_obs_dim(const RlPolicy *p){ return p? p->obs_dim : -1; }
int rl_policy_n_actions(const RlPolicy *p){ return p? p->n_actions : -1; }
int rl_policy_hidden(const RlPolicy *p){ return p? p->hidden : -1; }

/* Scaled forward pass; out has room for net.nout doubles. */
static int policy_forward(const RlPolicy *p,const double *obs,double *out){
    if(!p||!obs||!out) return -1;
    double *so=malloc((size_t)p->obs_dim*sizeof(double));
    if(!so) return -1;
    for(int i=0;i<p->obs_dim;i++)
        so[i]= p->obs_scale? obs[i]/p->obs_scale[i] : obs[i];
    /* rl_net_forward1 takes a non-const net but does not modify it */
    rl_net_forward1((RlNet*)&p->net,so,out);
    free(so);
    return 0;
}

int rl_policy_act(const RlPolicy *p,const double *obs,int greedy,
                  RlRng *rng){
    if(!p||!obs) return -1;
    if(p->kind==RL_POLICY_PPO && !greedy && !rng) return -1;
    double *out=malloc((size_t)p->net.nout*sizeof(double));
    if(!out) return -1;
    if(policy_forward(p,obs,out)<0){ free(out); return -1; }
    int a=0;
    if(p->kind==RL_POLICY_PPO && !greedy){
        double *probs=malloc((size_t)p->n_actions*sizeof(double));
        if(!probs){ free(out); return -1; }
        rl_softmax(out,p->n_actions,probs);
        double u=rl_rng_uniform(rng),acc=0; a=p->n_actions-1;
        for(int i=0;i<p->n_actions;i++){
            acc+=probs[i]; if(u<acc){ a=i; break; }
        }
        free(probs);
    } else {
        /* PPO greedy = argmax logits; DQN = argmax Q (greedy flag
           ignored: a Q-net has no sampling distribution). */
        for(int i=1;i<p->n_actions;i++) if(out[i]>out[a]) a=i;
    }
    free(out);
    return a;
}

int rl_policy_action_probs(const RlPolicy *p,const double *obs,
                           double *probs_out){
    if(!p||p->kind!=RL_POLICY_PPO||!probs_out) return -1;
    double *out=malloc((size_t)p->net.nout*sizeof(double));
    if(!out) return -1;
    int rc=policy_forward(p,obs,out);
    if(rc==0) rl_softmax(out,p->n_actions,probs_out);
    free(out);
    return rc;
}

int rl_policy_q_values(const RlPolicy *p,const double *obs,
                       double *q_out){
    if(!p||p->kind!=RL_POLICY_DQN||!q_out) return -1;
    return policy_forward(p,obs,q_out);
}

int rl_policy_value(const RlPolicy *p,const double *obs,double *value_out){
    if(!p||p->kind!=RL_POLICY_PPO||!value_out) return -1;
    double *out=malloc((size_t)p->net.nout*sizeof(double));
    if(!out) return -1;
    int rc=policy_forward(p,obs,out);
    if(rc==0) *value_out=out[p->n_actions];
    free(out);
    return rc;
}

/* ---- checkpoint save/load ---- */
static int wr(FILE *f,const void *buf,size_t n){
    return fwrite(buf,1,n,f)==n? 0 : -1;
}
static int rd(FILE *f,void *buf,size_t n){
    return fread(buf,1,n,f)==n? 0 : -1;
}

int rl_policy_save(const RlPolicy *p,const char *path){
    if(!p||!path) return -1;
    FILE *f=fopen(path,"wb");
    if(!f) return -1;
    uint32_t version=RL_POLICY_VERSION;
    int32_t hdr[6]={p->kind,p->obs_dim,p->n_actions,p->hidden,
                    p->net.nout,p->obs_scale?1:0};
    int rc=0;
    rc|=wr(f,RL_POLICY_MAGIC,4);
    rc|=wr(f,&version,sizeof version);
    rc|=wr(f,hdr,sizeof hdr);
    for(int i=0;i<p->obs_dim && rc==0;i++){
        double s=p->obs_scale? p->obs_scale[i] : 1.0;
        rc|=wr(f,&s,sizeof s);
    }
    const RlNet *n=&p->net;
    const double *arr[6]={n->W1,n->b1,n->W2,n->b2,n->W3,n->b3};
    size_t cnt[6]={(size_t)n->nin*n->nh,(size_t)n->nh,
                   (size_t)n->nh*n->nh,(size_t)n->nh,
                   (size_t)n->nh*n->nout,(size_t)n->nout};
    for(int i=0;i<6 && rc==0;i++)
        rc|=wr(f,arr[i],cnt[i]*sizeof(double));
    if(fclose(f)!=0) rc=-1;
    return rc;
}

RlPolicy *rl_policy_load(const char *path){
    if(!path) return NULL;
    FILE *f=fopen(path,"rb");
    if(!f) return NULL;
    RlPolicy *p=NULL;
    char magic[4]; uint32_t version; int32_t hdr[6];
    if(rd(f,magic,4)<0||memcmp(magic,RL_POLICY_MAGIC,4)!=0) goto done;
    if(rd(f,&version,sizeof version)<0||version!=RL_POLICY_VERSION)
        goto done;
    if(rd(f,hdr,sizeof hdr)<0) goto done;
    int kind=hdr[0],obs_dim=hdr[1],n_actions=hdr[2],hidden=hdr[3],
        nout=hdr[4],has_scale=hdr[5];
    if(!dims_ok(kind,obs_dim,n_actions,hidden,nout)) goto done;
    if(has_scale!=0&&has_scale!=1) goto done;
    /* exact-size check catches truncation and trailing garbage */
    size_t nparams=(size_t)obs_dim*hidden+hidden
                  +(size_t)hidden*hidden+hidden
                  +(size_t)hidden*nout+nout;
    long expect=(long)(4+sizeof version+sizeof hdr)
               +(long)((size_t)obs_dim+nparams)*sizeof(double);
    if(fseek(f,0,SEEK_END)!=0) goto done;
    long fsize=ftell(f);
    if(fsize!=expect) goto done;
    if(fseek(f,(long)(4+sizeof version+sizeof hdr),SEEK_SET)!=0)
        goto done;
    p=calloc(1,sizeof *p);
    if(!p) goto done;
    p->kind=kind; p->obs_dim=obs_dim; p->n_actions=n_actions;
    p->hidden=hidden;
    if(net_alloc_params(&p->net,obs_dim,hidden,nout)<0){
        free(p); p=NULL; goto done;
    }
    double *scale=malloc((size_t)obs_dim*sizeof(double));
    if(!scale){ rl_policy_free(p); p=NULL; goto done; }
    int bad= rd(f,scale,(size_t)obs_dim*sizeof(double))<0;
    for(int i=0;i<obs_dim && !bad;i++)
        if(!isfinite(scale[i])||scale[i]==0.0) bad=1;
    if(!bad && has_scale) p->obs_scale=scale; else free(scale);
    RlNet *n=&p->net;
    double *arr[6]={n->W1,n->b1,n->W2,n->b2,n->W3,n->b3};
    size_t cnt[6]={(size_t)obs_dim*hidden,(size_t)hidden,
                   (size_t)hidden*hidden,(size_t)hidden,
                   (size_t)hidden*nout,(size_t)nout};
    for(int i=0;i<6 && !bad;i++){
        if(rd(f,arr[i],cnt[i]*sizeof(double))<0) bad=1;
        for(size_t j=0;j<cnt[i] && !bad;j++)
            if(!isfinite(arr[i][j])) bad=1;
    }
    if(bad){ rl_policy_free(p); p=NULL; }
done:
    fclose(f);
    return p;
}
