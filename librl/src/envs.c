#include "rl.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct { int w,h,cliff; int *walls; double slip; } GridCtx;
static int grid_start(const GridCtx*g){ return (g->h-1)*g->w; }
static int grid_goal(const GridCtx*g){ return g->cliff ? g->h*g->w-1 : g->w-1; } /* cliff: bottom-right; else top-right */
static int is_cliff(const GridCtx*g,int s){ return g->cliff && s/g->w==g->h-1 && s%g->w>0 && s%g->w<g->w-1; }
static int grid_move(const GridCtx*g,int s,int a){
    int x=s%g->w, y=s/g->w;
    if(a==0)y--; else if(a==1)x++; else if(a==2)y++; else x--;
    if(x<0||x>=g->w||y<0||y>=g->h) return s;
    int sp=y*g->w+x;
    if(g->walls && g->walls[sp]) return s;
    return sp;
}
static int grid_reset(RlTabEnv*e,RlRng*rng){ (void)rng; return grid_start(e->ctx); }
static double grid_step(RlTabEnv*e,int s,int a,RlRng*rng,int*sp,int*done){
    GridCtx*g=e->ctx;
    if(rl_rng_uniform(rng)<g->slip) a=rl_rng_int(rng,4);
    int ns=grid_move(g,s,a); *done=0;
    if(is_cliff(g,ns)){ *sp=grid_start(g); return -100.0; }
    *sp=ns; if(ns==grid_goal(g)) *done=1;
    return -1.0;
}
static void grid_destroy(RlTabEnv*e){ GridCtx*g=e->ctx; free(g->walls); free(g); }
int rl_env_gridworld(RlTabEnv*e,int w,int h,int cliff,const int*walls,int n_walls,double slip){
    GridCtx*g=calloc(1,sizeof *g); if(!g) return -1;
    g->w=w;g->h=h;g->cliff=cliff;g->slip=slip;
    if(walls){ g->walls=calloc(w*h,sizeof(int));
        for(int i=0;i<n_walls;i++) if(walls[i]>=0&&walls[i]<w*h) g->walls[walls[i]]=1; }
    e->nS=w*h; e->nA=4; e->ctx=g; e->reset=grid_reset; e->step=grid_step; e->destroy=grid_destroy;
    return 0;
}
int rl_mdp_gridworld(RlMdp*m,int w,int h,int cliff,double slip){
    if(rl_mdp_init(m,w*h,4,1.0)<0) return -1;
    GridCtx g={w,h,cliff,NULL,slip};
    m->terminal[grid_goal(&g)]=1;
    for(int s=0;s<w*h;s++){ if(m->terminal[s]||is_cliff(&g,s)) continue;
        for(int a=0;a<4;a++) for(int ea=0;ea<4;ea++){
            double p=(ea==a?1.0-slip:0.0)+slip/4.0; if(p==0) continue;
            int ns=grid_move(&g,s,ea);
            if(is_cliff(&g,ns)) rl_mdp_set(m,s,a,grid_start(&g),p,-100.0);
            else rl_mdp_set(m,s,a,ns,p,-1.0); } }
    return 0;
}
/* generic wrapper, one-hot obs */
typedef struct { RlTabEnv tab; int state; } GenCtx;
static void gen_reset(RlEnv*e,RlRng*rng,double*obs){ GenCtx*c=e->ctx;
    c->state=c->tab.reset(&c->tab,rng);
    for(int i=0;i<e->obs_dim;i++) obs[i]= i==c->state?1.0:0.0; }
static double gen_step(RlEnv*e,int a,RlRng*rng,double*obs,int*done){ GenCtx*c=e->ctx; int sp;
    double r=c->tab.step(&c->tab,c->state,a,rng,&sp,done); c->state=sp;
    for(int i=0;i<e->obs_dim;i++) obs[i]= i==sp?1.0:0.0;
    return r; }
static void gen_destroy(RlEnv*e){ GenCtx*c=e->ctx; c->tab.destroy(&c->tab); free(c); }
int rl_env_gridworld_generic(RlEnv*e,int w,int h,int cliff,double slip){
    GenCtx*c=calloc(1,sizeof *c); if(!c) return -1;
    if(rl_env_gridworld(&c->tab,w,h,cliff,NULL,0,slip)<0){ free(c); return -1; }
    e->obs_dim=w*h; e->n_actions=4; e->ctx=c;
    e->reset=gen_reset; e->step=gen_step; e->destroy=gen_destroy;
    return 0;
}
/* chain */
typedef struct { int n; double slip; } ChainCtx;
static int chain_reset(RlTabEnv*e,RlRng*rng){ (void)e;(void)rng; return 0; }
static double chain_step(RlTabEnv*e,int s,int a,RlRng*rng,int*sp,int*done){
    ChainCtx*c=e->ctx;
    if(rl_rng_uniform(rng)<c->slip) a=1-a;
    int ns=s+(a==1?1:-1); if(ns<0)ns=0; if(ns>c->n-1)ns=c->n-1;
    *sp=ns; *done= ns==c->n-1; return *done?1.0:0.0;
}
static void chain_destroy(RlTabEnv*e){ free(e->ctx); }
int rl_env_chain(RlTabEnv*e,int n,double slip){
    ChainCtx*c=malloc(sizeof *c); if(!c) return -1; c->n=n; c->slip=slip;
    e->nS=n; e->nA=2; e->ctx=c; e->reset=chain_reset; e->step=chain_step; e->destroy=chain_destroy;
    return 0;
}
int rl_mdp_chain(RlMdp*m,int n,double slip,double gamma){
    if(rl_mdp_init(m,n,2,gamma)<0) return -1;
    m->terminal[n-1]=1;
    for(int s=0;s<n-1;s++) for(int a=0;a<2;a++) for(int ea=0;ea<2;ea++){
        double p= ea==a?1.0-slip:slip; if(p==0) continue;
        int ns=s+(ea==1?1:-1); if(ns<0)ns=0; if(ns>n-1)ns=n-1;
        rl_mdp_set(m,s,a,ns,p, ns==n-1?1.0:0.0); }
    return 0;
}
/* ---- CartPole (classic dynamics, gym constants) ---- */
typedef struct { double s[4]; } CpCtx;
static void cp_reset(RlEnv*e,RlRng*rng,double*obs){ CpCtx*c=e->ctx;
    for(int i=0;i<4;i++){ c->s[i]=-0.05+0.1*rl_rng_uniform(rng); obs[i]=c->s[i]; } }
static double cp_step(RlEnv*e,int a,RlRng*rng,double*obs,int*done){ (void)rng;
    CpCtx*c=e->ctx; double x=c->s[0],xd=c->s[1],th=c->s[2],thd=c->s[3];
    const double g=9.8,mc=1.0,mp=0.1,l=0.5,pml=mp*l,force_mag=10.0,tau=0.02;
    double force=a?force_mag:-force_mag;
    double costh=cos(th),sinth=sin(th);
    double temp=(force+pml*thd*thd*sinth)/(mc+mp);
    double thacc=(g*sinth-costh*temp)/(l*(4.0/3.0-mp*costh*costh/(mc+mp)));
    double xacc=temp-pml*thacc*costh/(mc+mp);
    x+=tau*xd; xd+=tau*xacc; th+=tau*thd; thd+=tau*thacc;
    c->s[0]=x;c->s[1]=xd;c->s[2]=th;c->s[3]=thd;
    for(int i=0;i<4;i++) obs[i]=c->s[i];
    *done=(x<-2.4||x>2.4||th<-0.20943951||th>0.20943951);
    return 1.0; }
static void cp_destroy(RlEnv*e){ free(e->ctx); }
int rl_env_cartpole(RlEnv*e){ CpCtx*c=calloc(1,sizeof *c); if(!c) return -1;
    e->obs_dim=4; e->n_actions=2; e->ctx=c;
    e->reset=cp_reset; e->step=cp_step; e->destroy=cp_destroy; return 0; }
