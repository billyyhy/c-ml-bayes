#include "rl.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
static double clip(double x,double lo,double hi){ return x<lo?lo:x>hi?hi:x; }

/* ---- Pendulum (gym classic dynamics) ---- */
typedef struct { double th,thd; } PendCtx;
static void pend_obs(PendCtx*c,double*obs){
    obs[0]=cos(c->th); obs[1]=sin(c->th); obs[2]=c->thd; }
static void pend_reset(RlCEnv*e,RlRng*rng,double*obs){ PendCtx*c=e->ctx;
    c->th=-M_PI+2*M_PI*rl_rng_uniform(rng);
    c->thd=-1.0+2.0*rl_rng_uniform(rng);
    pend_obs(c,obs); }
static double pend_step(RlCEnv*e,const double*act,RlRng*rng,double*obs,int*done){
    (void)rng; PendCtx*c=e->ctx;
    const double g=10.0,m=1.0,l=1.0,dt=0.05;
    double u=clip(act[0],-2.0,2.0);
    double thd=c->thd+(-3*g/(2*l)*sin(c->th+M_PI)+3.0/(m*l*l)*u)*dt;
    double th=c->th+thd*dt;
    thd=clip(thd,-8.0,8.0);
    c->th=th; c->thd=thd;
    double nth=atan2(sin(th),cos(th));   /* angle_normalize */
    double cost=nth*nth+0.1*thd*thd+0.001*u*u;
    pend_obs(c,obs); *done=0;
    return -cost; }
static void cenv_destroy(RlCEnv*e){ free(e->ctx); free(e->act_limit); }
int rl_cenv_pendulum(RlCEnv*e){
    PendCtx*c=calloc(1,sizeof *c); if(!c) return -1;
    e->act_limit=malloc(sizeof(double)); if(!e->act_limit){free(c);return -1;}
    e->act_limit[0]=2.0; e->obs_dim=3; e->act_dim=1; e->ctx=c;
    e->reset=pend_reset; e->step=pend_step; e->destroy=cenv_destroy;
    return 0; }

/* ---- LQR double integrator ---- */
typedef struct { double x[2]; } LqrCtx;
static void lqr_reset(RlCEnv*e,RlRng*rng,double*obs){ LqrCtx*c=e->ctx;
    c->x[0]=-1.0+2.0*rl_rng_uniform(rng);
    c->x[1]=-1.0+2.0*rl_rng_uniform(rng);
    obs[0]=c->x[0]; obs[1]=c->x[1]; }
static double lqr_step(RlCEnv*e,const double*act,RlRng*rng,double*obs,int*done){
    (void)rng; LqrCtx*c=e->ctx;
    double u=clip(act[0],-5.0,5.0);
    double cost=c->x[0]*c->x[0]+c->x[1]*c->x[1]+0.5*u*u;
    double nx0=0.95*c->x[0]+0.1*c->x[1]+0.005*u;
    double nx1=0.95*c->x[1]+0.1*u;
    c->x[0]=nx0; c->x[1]=nx1; obs[0]=nx0; obs[1]=nx1;
    *done=(fabs(nx0)>10.0||fabs(nx1)>10.0); /* safety bound; optimal never hits */
    return -cost; }
int rl_cenv_lqr(RlCEnv*e){
    LqrCtx*c=calloc(1,sizeof *c); if(!c) return -1;
    e->act_limit=malloc(sizeof(double)); if(!e->act_limit){free(c);return -1;}
    e->act_limit[0]=5.0; e->obs_dim=2; e->act_dim=1; e->ctx=c;
    e->reset=lqr_reset; e->step=lqr_step; e->destroy=cenv_destroy;
    return 0; }

/* Discounted DARE by value iteration on P:
   P = Q + g A'PA - g^2 A'PB (R + g B'PB)^-1 B'PA,  K = g(R+gB'PB)^-1 B'PA */
int rl_lqr_optimal(double gamma,double *K,double *P){
    const double A[4]={0.95,0.1,0,0.95}, B[2]={0.005,0.1}, Q[4]={1,0,0,1}, R=0.5;
    double p[4]={1,0,0,1};
    for(int it=0;it<100000;it++){
        double PA[4],PB[2],AtPA[4],AtPB[2];
        for(int i=0;i<2;i++){ for(int j=0;j<2;j++){
            PA[i*2+j]=p[i*2]*A[j]+p[i*2+1]*A[2+j]; }
            PB[i]=p[i*2]*B[0]+p[i*2+1]*B[1]; }
        for(int i=0;i<2;i++){ for(int j=0;j<2;j++){
            AtPA[i*2+j]=A[i]*PA[j]+A[2+i]*PA[2+j]; }
            AtPB[i]=A[i]*PB[0]+A[2+i]*PB[1]; }
        double denom=R+gamma*(B[0]*PB[0]+B[1]*PB[1]);
        double pn[4],diff=0;
        for(int i=0;i<2;i++) for(int j=0;j<2;j++){
            pn[i*2+j]=Q[i*2+j]+gamma*AtPA[i*2+j]
                      -gamma*gamma*AtPB[i]*AtPB[j]/denom;
            double d=fabs(pn[i*2+j]-p[i*2+j]); if(d>diff)diff=d; }
        memcpy(p,pn,sizeof p);
        if(diff<1e-13){
            double PB2[2]={p[0]*B[0]+p[1]*B[1],p[2]*B[0]+p[3]*B[1]};
            double BtPA[2]={B[0]*(p[0]*A[0]+p[1]*A[2])+B[1]*(p[2]*A[0]+p[3]*A[2]),
                            B[0]*(p[0]*A[1]+p[1]*A[3])+B[1]*(p[2]*A[1]+p[3]*A[3])};
            double den=R+gamma*(B[0]*PB2[0]+B[1]*PB2[1]);
            K[0]=gamma*BtPA[0]/den; K[1]=gamma*BtPA[1]/den;
            memcpy(P,p,sizeof p);
            return it+1; }
    }
    return -1; }
