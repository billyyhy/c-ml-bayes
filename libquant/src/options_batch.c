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
#ifdef _OPENMP
#include <omp.h>
#endif

/* Thread-count resolution shared by the _mt entry points.
   n_threads <= 0 -> all cores (omp_get_max_threads); == 1 -> serial.
   Batches below BS_MT_MIN_N elements never spawn threads: at roughly
   8 ns/element vectorised, 32768 elements is ~0.27 ms of serial
   work.  OpenMP team wake-up is tens of microseconds on dedicated
   cores but can reach ~1 ms on shared/quota-limited VMs (measured
   on the benchmark VM, where threading only paid from ~256k
   elements under OMP_WAIT_POLICY=PASSIVE), so the threshold keeps
   small/medium batches -- the common case -- off threads entirely;
   force n_threads=1 for latency-sensitive medium batches there.
   Without OpenMP (OPENMP=0 build)
   everything resolves to 1 and the pragmas below are ignored. */
#define BS_MT_MIN_N 32768
/* Fixed block size for the parallel decomposition.  This is NOT just
   load balancing: a plain `#pragma omp parallel for` over elements
   moves the vectoriser's scalar epilogue to each thread-chunk
   boundary, and scalar libm log/erfc differ from the libmvec vector
   versions by ~1 ulp, so chunk-boundary elements would differ in the
   last bit between thread counts.  With fixed 1024-element blocks
   (a multiple of any vector width) every element is computed at the
   same position within its block -- vector body vs epilogue, and
   alignment peel (block starts share the base alignment) -- whatever
   the thread count, so results are bitwise thread-count invariant
   and match the pre-OpenMP single loop for aligned arrays.
   Scheduling is dynamic,1 over blocks: which thread runs a block
   cannot change any element's value, and dynamic dispatch lets
   fast (P) cores take more blocks than slow (E) cores on hybrid
   CPUs instead of stranding work on the slowest static share. */
#define BS_BLOCK 1024
#define BS_NBLOCKS(n) (((n)+BS_BLOCK-1)/BS_BLOCK)
static int resolve_threads(int n_threads,int n){
#ifdef _OPENMP
  if(n<BS_MT_MIN_N) return 1;
  if(n_threads<=0) return omp_get_max_threads();
  return n_threads;
#else
  (void)n_threads; (void)n;
  return 1;
#endif
}

#define INV_SQRT2 0.70710678118654752440

static int finite_bits(double x){
  uint64_t u; memcpy(&u,&x,sizeof u);
  return (u&0x7ff0000000000000ULL)!=0x7ff0000000000000ULL;
}
static double nan_bits(void){
  uint64_t u=0x7ff8000000000000ULL; double x; memcpy(&x,&u,sizeof x);
  return x;
}
static void fill(double *out,int n,double v,int nt){
#pragma omp parallel for schedule(dynamic,8192) num_threads(nt) if(nt>1)
  for(int i=0;i<n;i++) out[i]=v;
  (void)nt;
}

void quant_bs_batch_strikes_mt(const double *K,int n,double S,double T,
                               double r,double q,double sigma,int is_call,
                               double *out,int n_threads){
  if(!K||!out||n<=0) return;
  int nt=resolve_threads(n_threads,n);
  double phi=is_call?1.0:-1.0;
  if(!finite_bits(S)||!finite_bits(T)||!finite_bits(r)||
     !finite_bits(q)||!finite_bits(sigma)){ fill(out,n,nan_bits(),nt); return; }
  if(T<=0){ /* undiscounted intrinsic, as scalar */
#pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt>1)
    for(int blk=0;blk<BS_NBLOCKS(n);blk++){
      int lo=blk*BS_BLOCK, hi=lo+BS_BLOCK<n?lo+BS_BLOCK:n;
      for(int i=lo;i<hi;i++) out[i]=fmax(phi*(S-K[i]),0.0);
    }
    return;
  }
  double discS=S*exp(-q*T), discR=exp(-r*T);
  if(sigma<=0||S<=0){
    if(S<=0&&sigma>0){ fill(out,n,nan_bits(),nt); return; } /* log(S/K) undef */
    /* discounted intrinsic: the sigma->0+ limit (see quant.h) */
#pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt>1)
    for(int blk=0;blk<BS_NBLOCKS(n);blk++){
      int lo=blk*BS_BLOCK, hi=lo+BS_BLOCK<n?lo+BS_BLOCK:n;
      for(int i=lo;i<hi;i++) out[i]=fmax(phi*(discS-K[i]*discR),0.0);
    }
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
  /* Fixed blocks (see BS_BLOCK): bitwise identical for any thread
     count, each element independent. */
#pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt>1)
  for(int blk=0;blk<BS_NBLOCKS(n);blk++){
    int lo=blk*BS_BLOCK, hi=lo+BS_BLOCK<n?lo+BS_BLOCK:n;
    for(int i=lo;i<hi;i++){
      double d1=a-b*log(Kr[i]);
      double nd1=0.5*erfc(ca*d1);
      double nd2=0.5*erfc(ca*d1+cb);
      outr[i]=p_discS*nd1-Kr[i]*p_discR*nd2;
    }
  }
}

void quant_bs_batch_strikes(const double *K,int n,double S,double T,
                            double r,double q,double sigma,int is_call,
                            double *out){
  /* Pure function, no callbacks: parallel by default (see quant.h). */
  quant_bs_batch_strikes_mt(K,n,S,T,r,q,sigma,is_call,out,0);
}

void quant_bs_batch_arrays_mt(const double *S,const double *K,const double *T,
                              const double *r,const double *q,
                              const double *sigma,const int *is_call,
                              double *out,int n,int n_threads){
  if(!S||!K||!T||!r||!q||!sigma||!is_call||!out||n<=0) return;
  int nt=resolve_threads(n_threads,n);
  (void)nt; /* used by the pragma; silences OPENMP=0 unused warning */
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
#pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt>1)
  for(int blk=0;blk<BS_NBLOCKS(n);blk++){
   int lo=blk*BS_BLOCK, hi=lo+BS_BLOCK<n?lo+BS_BLOCK:n;
   for(int i=lo;i<hi;i++){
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
}

void quant_bs_batch_arrays(const double *S,const double *K,const double *T,
                           const double *r,const double *q,
                           const double *sigma,const int *is_call,
                           double *out,int n){
  quant_bs_batch_arrays_mt(S,K,T,r,q,sigma,is_call,out,n,0);
}
