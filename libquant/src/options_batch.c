/* Batch Black-Scholes (see quant.h for contract and fast-math caveats).
   THIS FILE ONLY is compiled with -ffast-math -fno-math-errno (Makefile
   rule for options_batch.o) so the pricing loops auto-vectorize onto
   libmvec log/erfc -- the scalar quant_bs_call/put in options.c keep
   full IEEE semantics.  Consequences handled here:
     - -ffinite-math-only lets the compiler assume no NaN/Inf, so
       non-finite checks on scalar inputs use integer bit tests, which
       fast-math cannot fold away, and NaN results are materialised
       from a bit pattern rather than 0.0/0.0.
     - Boundary cases (T<=0, sigma<=0) are branched on OUTSIDE the
       vector loops (strikes) or selected branchlessly (arrays), so the
       hot loop stays a pure log/erfc/FMA stream.
   phi = +1 call, -1 put folds both into one loop:
     price = phi*(S*exp(-qT)*N(phi*d1) - K*exp(-rT)*N(phi*d2)),
     N(x) = 0.5*erfc(-x/sqrt(2)). */
#include "quant.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

#define INV_SQRT2 0.70710678118654752440

static int finite_bits(double x){
  uint64_t u; memcpy(&u,&x,sizeof u);
  return (u&0x7ff0000000000000ULL)!=0x7ff0000000000000ULL;
}
static double nan_bits(void){
  uint64_t u=0x7ff8000000000000ULL; double x; memcpy(&x,&u,sizeof x);
  return x;
}
static void fill(double *out,int n,double v){
  for(int i=0;i<n;i++) out[i]=v;
}

void quant_bs_batch_strikes(const double *K,int n,double S,double T,
                            double r,double q,double sigma,int is_call,
                            double *out){
  if(!K||!out||n<=0) return;
  double phi=is_call?1.0:-1.0;
  if(!finite_bits(S)||!finite_bits(T)||!finite_bits(r)||
     !finite_bits(q)||!finite_bits(sigma)){ fill(out,n,nan_bits()); return; }
  if(T<=0){ /* undiscounted intrinsic, as scalar */
    for(int i=0;i<n;i++) out[i]=fmax(phi*(S-K[i]),0.0);
    return;
  }
  double discS=S*exp(-q*T), discR=exp(-r*T);
  if(sigma<=0||S<=0){
    if(S<=0&&sigma>0){ fill(out,n,nan_bits()); return; } /* log(S/K) undef */
    /* discounted intrinsic: the sigma->0+ limit (see quant.h) */
    for(int i=0;i<n;i++) out[i]=fmax(phi*(discS-K[i]*discR),0.0);
    return;
  }
  /* d1 = a - b*log(K), d2 = d1 - sigma*sqrt(T); fold phi and 1/sqrt(2)
     into scalars so the loop is log + 2*erfc + FMA per strike. */
  double volT=sigma*sqrt(T);
  double a=(log(S)+(r-q+0.5*sigma*sigma)*T)/volT;
  double b=1.0/volT;
  double ca=-phi*INV_SQRT2;          /* erfc argument factor for d1 */
  double cb=phi*INV_SQRT2*volT;      /* ... d2: ca*d1 + cb */
  double p_discS=phi*discS, p_discR=phi*discR;
  const double *restrict Kr=K;
  double *restrict outr=out;
  for(int i=0;i<n;i++){
    double d1=a-b*log(Kr[i]);
    double nd1=0.5*erfc(ca*d1);
    double nd2=0.5*erfc(ca*d1+cb);
    outr[i]=p_discS*nd1-Kr[i]*p_discR*nd2;
  }
}

void quant_bs_batch_arrays(const double *S,const double *K,const double *T,
                           const double *r,const double *q,
                           const double *sigma,const int *is_call,
                           double *out,int n){
  if(!S||!K||!T||!r||!q||!sigma||!is_call||!out||n<=0) return;
  const double *restrict Sr=S,*restrict Kr=K,*restrict Tr=T;
  const double *restrict rr=r,*restrict qr=q,*restrict sgr=sigma;
  const int *restrict icr=is_call;
  double *restrict outr=out;
  /* Branchless boundary handling so the loop vectorizes: the general
     formula is evaluated with a guarded denominator (finite for finite
     positive S,K even when T<=0 or sigma<=0), then the intrinsic /
     discounted-intrinsic values are selected over it.  Inputs are
     assumed finite with S,K>0 (K=0 gives the correct limit); NaN/Inf
     elements have unspecified results under -ffinite-math-only. */
  for(int i=0;i<n;i++){
    double phi=icr[i]?1.0:-1.0;
    double t=Tr[i], sg=sgr[i];
    double volT=sg*sqrt(fmax(t,0.0));
    double denom=volT>0.0?volT:1.0;
    double d1=(log(Sr[i]/Kr[i])+(rr[i]-qr[i]+0.5*sg*sg)*t)/denom;
    double d2=d1-volT;
    double discS=Sr[i]*exp(-qr[i]*t), discR=exp(-rr[i]*t);
    double general=phi*(discS*0.5*erfc(-phi*INV_SQRT2*d1)
                        -Kr[i]*discR*0.5*erfc(-phi*INV_SQRT2*d2));
    double disc_intr=fmax(phi*(discS-Kr[i]*discR),0.0);
    double intr=fmax(phi*(Sr[i]-Kr[i]),0.0);
    outr[i]=t<=0.0?intr:(sg<=0.0?disc_intr:general);
  }
}
