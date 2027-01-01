#include "rl.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
int rl_mdp_init(RlMdp *m,int nS,int nA,double gamma){
    memset(m,0,sizeof *m); m->nS=nS; m->nA=nA; m->gamma=gamma;
    m->P=calloc((size_t)nS*nA*nS,sizeof(double));
    m->R=calloc((size_t)nS*nA,sizeof(double));
    m->terminal=calloc(nS,sizeof(int));
    if(!m->P||!m->R||!m->terminal){ rl_mdp_free(m); return -1; }
    return 0;
}
void rl_mdp_free(RlMdp *m){ free(m->P); free(m->R); free(m->terminal); }
void rl_mdp_set(RlMdp *m,int s,int a,int sp,double prob,double reward){
    m->P[((size_t)s*m->nA+a)*m->nS+sp]+=prob;
    m->R[s*m->nA+a]+=prob*reward;
}
double rl_mdp_q(const RlMdp *m,const double *V,int s,int a){
    double q=m->R[s*m->nA+a];
    const double *P=&m->P[((size_t)s*m->nA+a)*m->nS];
    for(int sp=0;sp<m->nS;sp++) if(P[sp]) q+=m->gamma*P[sp]*V[sp];
    return q;
}
int rl_policy_eval_iter(const RlMdp *m,const int *policy,double *V,double tol){
    for(int sweep=0;sweep<1000000;sweep++){ double delta=0;
        for(int s=0;s<m->nS;s++){ if(m->terminal[s]){V[s]=0;continue;}
            double nv=rl_mdp_q(m,V,s,policy[s]); delta=fmax(delta,fabs(nv-V[s])); V[s]=nv; }
        if(delta<tol) return sweep+1; }
    return -1;
}
int rl_policy_eval_linear(const RlMdp *m,const int *policy,double *V){
    int n=m->nS; double *A=calloc((size_t)n*(n+1),sizeof(double));
    if(!A) return -1;
    for(int s=0;s<n;s++){ A[s*(n+1)+s]=1.0;
        if(m->terminal[s]) continue;
        int a=policy[s]; A[s*(n+1)+n]=m->R[s*m->nA+a];
        const double *P=&m->P[((size_t)s*m->nA+a)*n];
        for(int sp=0;sp<n;sp++) A[s*(n+1)+sp]-=m->gamma*P[sp]; }
    for(int c=0;c<n;c++){ int piv=c; double bv=fabs(A[c*(n+1)+c]);
        for(int r=c+1;r<n;r++) if(fabs(A[r*(n+1)+c])>bv){bv=fabs(A[r*(n+1)+c]);piv=r;}
        if(bv<1e-14){ free(A); return -1; }
        if(piv!=c) for(int j=0;j<=n;j++){ double t=A[c*(n+1)+j]; A[c*(n+1)+j]=A[piv*(n+1)+j]; A[piv*(n+1)+j]=t; }
        for(int r=0;r<n;r++){ if(r==c) continue; double f=A[r*(n+1)+c]/A[c*(n+1)+c];
            for(int j=c;j<=n;j++) A[r*(n+1)+j]-=f*A[c*(n+1)+j]; } }
    for(int s=0;s<n;s++) V[s]=A[s*(n+1)+n]/A[s*(n+1)+s];
    free(A); return 0;
}
static int greedy(const RlMdp *m,const double *V,int s,double *qv){
    int ba=0; double bv=-1e100;
    for(int a=0;a<m->nA;a++){ double q=rl_mdp_q(m,V,s,a); if(q>bv){bv=q;ba=a;} }
    if(qv)*qv=bv;
    return ba;
}
int rl_value_iteration(const RlMdp *m,double *V,int *policy,double tol){
    for(int sweep=0;sweep<1000000;sweep++){ double delta=0;
        for(int s=0;s<m->nS;s++){ if(m->terminal[s]){V[s]=0;policy[s]=0;continue;}
            double nv; policy[s]=greedy(m,V,s,&nv);
            delta=fmax(delta,fabs(nv-V[s])); V[s]=nv; }
        if(delta<tol) return sweep+1; }
    return -1;
}
int rl_policy_iteration(const RlMdp *m,double *V,int *policy){
    for(int s=0;s<m->nS;s++){ V[s]=0; policy[s]=0; }
    for(int iter=0;iter<10000;iter++){
        if(rl_policy_eval_linear(m,policy,V)<0) return -1;
        int stable=1;
        for(int s=0;s<m->nS;s++){ if(m->terminal[s]) continue;
            int ba=greedy(m,V,s,NULL);
            if(ba!=policy[s] && rl_mdp_q(m,V,s,ba)>rl_mdp_q(m,V,s,policy[s])+1e-12){ policy[s]=ba; stable=0; } }
        if(stable) return iter+1; }
    return -1;
}
double rl_bellman_residual(const RlMdp *m,const double *V){
    double r=0;
    for(int s=0;s<m->nS;s++){ if(m->terminal[s]) continue;
        double bv; greedy(m,V,s,&bv); r=fmax(r,fabs(bv-V[s])); }
    return r;
}
