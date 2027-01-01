/* Batch API tests: BS batch vs scalar, weights/builtin backtest vs the
   callback engine (bitwise where the same engine path is shared),
   NaN-row skip, momentum/mean-reversion selection, no-lookahead. */
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int fails=0;
#define CHECK(name,cond) do{printf("%-56s %s\n",name,(cond)?"PASS":"FAIL"); if(!(cond))fails++;}while(0)

/* deterministic pseudo-random in (0,1) */
static unsigned long long rng_state=88172645463325252ULL;
static double rnd(void){
  rng_state^=rng_state<<13; rng_state^=rng_state>>7; rng_state^=rng_state<<17;
  return (rng_state>>11)*(1.0/9007199254740992.0);
}

static void test_bs_strikes(void){
  int n=10001;
  double *K=malloc(n*sizeof(double)),*out=malloc(n*sizeof(double));
  for(int i=0;i<n;i++) K[i]=50.0+100.0*i/(n-1);
  struct { double S,T,r,q,sg; } cases[]={
    {100,1.0,0.03,0.01,0.20},{100,0.25,0.0,0.0,0.45},
    {42,0.5,0.10,0.0,0.20},{250,2.0,0.05,0.03,0.15},{80,0.02,-0.01,0.0,0.60}};
  double worst=0;
  for(size_t c=0;c<sizeof cases/sizeof cases[0];c++)
    for(int is_call=0;is_call<=1;is_call++){
      quant_bs_batch_strikes(K,n,cases[c].S,cases[c].T,cases[c].r,
                             cases[c].q,cases[c].sg,is_call,out);
      for(int i=0;i<n;i++){
        double ref=is_call?quant_bs_call(cases[c].S,K[i],cases[c].T,cases[c].r,cases[c].q,cases[c].sg)
                          :quant_bs_put (cases[c].S,K[i],cases[c].T,cases[c].r,cases[c].q,cases[c].sg);
        double d=fabs(out[i]-ref); if(d>worst) worst=d;
      }
    }
  printf("  BS strikes batch vs scalar max diff = %.3e\n",worst);
  CHECK("BS strikes batch vs scalar <1e-9 (call+put)",worst<1e-9);
  /* boundaries: T<=0 intrinsic (scalar), sigma<=0 discounted intrinsic */
  quant_bs_batch_strikes(K,n,100,0.0,0.03,0.01,0.2,1,out);
  double d=0; for(int i=0;i<n;i++){double e=fabs(out[i]-fmax(100-K[i],0)); if(e>d)d=e;}
  CHECK("BS strikes T=0 intrinsic exact",d==0);
  quant_bs_batch_strikes(K,n,100,1.0,0.03,0.01,0.0,0,out);
  d=0; for(int i=0;i<n;i++){
    double e=fabs(out[i]-fmax(K[i]*exp(-0.03)-100*exp(-0.01),0)); if(e>d)d=e;}
  CHECK("BS strikes sigma=0 discounted intrinsic",d<1e-12);
  /* non-finite scalar input -> NaN out (bit-test guard under fast-math) */
  quant_bs_batch_strikes(K,4,100,1.0,NAN,0.0,0.2,1,out);
  CHECK("BS strikes NaN rate -> NaN out",isnan(out[0])&&isnan(out[3]));
  free(K); free(out);
}

static void test_bs_arrays(void){
  int n=5000;
  double *S=malloc(n*sizeof(double)),*K=malloc(n*sizeof(double)),
         *T=malloc(n*sizeof(double)),*r=malloc(n*sizeof(double)),
         *q=malloc(n*sizeof(double)),*sg=malloc(n*sizeof(double)),
         *out=malloc(n*sizeof(double));
  int *ic=malloc(n*sizeof(int));
  for(int i=0;i<n;i++){
    S[i]=50+150*rnd(); K[i]=50+150*rnd(); T[i]=0.01+2*rnd();
    r[i]=0.08*rnd()-0.02; q[i]=0.04*rnd(); sg[i]=0.05+0.7*rnd();
    ic[i]=i&1;
  }
  /* boundary elements: T=0, T<0, sigma=0 (off forward strike) */
  T[0]=0; T[1]=-1; sg[2]=0; S[2]=120; K[2]=100; sg[3]=-0.2; S[3]=80; K[3]=100;
  quant_bs_batch_arrays(S,K,T,r,q,sg,ic,out,n);
  double worst=0; int bad=0;
  for(int i=0;i<n;i++){
    double ref;
    if(T[i]<=0) ref=ic[i]?quant_bs_call(S[i],K[i],T[i],r[i],q[i],sg[i])
                         :quant_bs_put (S[i],K[i],T[i],r[i],q[i],sg[i]);
    else if(sg[i]<=0){
      double phi=ic[i]?1:-1;
      ref=fmax(phi*(S[i]*exp(-q[i]*T[i])-K[i]*exp(-r[i]*T[i])),0);
    }else ref=ic[i]?quant_bs_call(S[i],K[i],T[i],r[i],q[i],sg[i])
                   :quant_bs_put (S[i],K[i],T[i],r[i],q[i],sg[i]);
    double e=fabs(out[i]-ref); if(e>worst)worst=e;
    if(!isfinite(out[i])) bad++;
  }
  printf("  BS arrays batch vs scalar max diff = %.3e\n",worst);
  CHECK("BS arrays batch vs scalar <1e-9 (incl boundaries)",
        worst<1e-9&&bad==0);
  free(S);free(K);free(T);free(r);free(q);free(sg);free(out);free(ic);
}

/* ---- backtest fixtures ---- */
#define NB 60
#define NA 4
static QuantBar bars[NB*NA];
static double closes[NB*NA];
static double weights[NB*NA];
static void make_fixture(void){
  double px[NA]={100,50,200,80};
  for(int i=0;i<NB;i++)
    for(int j=0;j<NA;j++){
      double open=px[j]*(1.0+0.001*((i+j)%3-1)); /* open != prev close */
      double close=open*(1.0+0.004*sin(0.3*i+1.7*j)+0.0008*(j-1));
      bars[i*NA+j]=(QuantBar){open,fmax(open,close),fmin(open,close),close,1000};
      closes[i*NA+j]=close;
      px[j]=close;
      weights[i*NA+j]=0.1+0.05*((i/5+j)%4); /* varies by decision block */
    }
}
static void strat_from_weights(const QuantBar*b,int i,int na,double c,
                               const double*p,double e,void*ctx,double*w){
  (void)b;(void)c;(void)p;(void)e;
  memcpy(w,&((const double*)ctx)[(size_t)i*na],(size_t)na*sizeof(double));
}
static int same_result(const QuantMultiResult*a,const QuantMultiResult*b){
  return a->n_trades==b->n_trades&&a->n_rebalances==b->n_rebalances&&
    memcmp(a->equity,b->equity,NB*sizeof(double))==0&&
    memcmp(a->cash_hist,b->cash_hist,NB*sizeof(double))==0&&
    a->total_costs==b->total_costs&&a->total_turnover==b->total_turnover&&
    a->total_traded_notional==b->total_traded_notional&&
    memcmp(a->final_positions,b->final_positions,NA*sizeof(double))==0;
}

static void test_weights(void){
  make_fixture();
  QuantMultiConfig cfg={100000,5,2,5,1};
  QuantMultiResult rw,rcb;
  CHECK("weights run ok",
        quant_backtest_multi_weights(bars,NB,NA,&cfg,weights,&rw)==0);
  CHECK("callback run ok",
        quant_backtest_multi(bars,NB,NA,&cfg,strat_from_weights,weights,&rcb)==0);
  CHECK("weights == callback engine bitwise (equity/cash/costs/turnover)",
        same_result(&rw,&rcb)&&
        memcmp(rw.weights_hist,rcb.weights_hist,NB*NA*sizeof(double))==0&&
        memcmp(rw.positions_hist,rcb.positions_hist,NB*NA*sizeof(double))==0);
  quant_backtest_multi_free(&rw); quant_backtest_multi_free(&rcb);

  /* closes version == bars built open=high=low=close */
  QuantBar cbars[NB*NA];
  for(int i=0;i<NB*NA;i++)
    cbars[i]=(QuantBar){closes[i],closes[i],closes[i],closes[i],0};
  QuantMultiResult r1,r2;
  quant_backtest_multi_weights(cbars,NB,NA,&cfg,weights,&r1);
  quant_backtest_multi_weights_closes(closes,NB,NA,&cfg,weights,&r2);
  CHECK("weights_closes == weights on close-bars bitwise",
        same_result(&r1,&r2));
  quant_backtest_multi_free(&r1); quant_backtest_multi_free(&r2);

  /* sparse mode: finite rows only at i=0,3,6,...; NaN elsewhere.
     Must equal the k=3 schedule using those same rows. */
  double sparse_w[NB*NA];
  for(int i=0;i<NB;i++)
    for(int j=0;j<NA;j++)
      sparse_w[i*NA+j]=(i%3==0)?weights[i*NA+j]:NAN;
  QuantMultiConfig cfg_sparse={100000,5,2,0,1};
  QuantMultiConfig cfg_k3={100000,5,2,3,1};
  QuantMultiResult rs,rk;
  CHECK("sparse (rebalance_every=0) run ok",
        quant_backtest_multi_weights(bars,NB,NA,&cfg_sparse,sparse_w,&rs)==0);
  quant_backtest_multi_weights(bars,NB,NA,&cfg_k3,sparse_w,&rk);
  CHECK("NaN rows skipped: sparse == k=3 schedule bitwise",
        same_result(&rs,&rk));
  printf("  sparse n_rebalances=%d (decisions at 0,3,...,57)\n",rs.n_rebalances);
  CHECK("sparse n_rebalances counts finite rows only",rs.n_rebalances==20);
  quant_backtest_multi_free(&rs); quant_backtest_multi_free(&rk);

  /* k>0: NaN in a USED row is -3; NaN in ignored rows is fine */
  double bad_w[NB*NA]; memcpy(bad_w,weights,sizeof bad_w);
  bad_w[5*NA+1]=NAN; /* i=5 is a decision row for k=5 */
  QuantMultiResult rb;
  CHECK("weights NaN at decision row -> -3",
        quant_backtest_multi_weights(bars,NB,NA,&cfg,bad_w,&rb)==-3&&
        rb.equity==NULL);
  memcpy(bad_w,weights,sizeof bad_w); bad_w[6*NA+1]=NAN; /* ignored row */
  CHECK("weights NaN at ignored row ok",
        quant_backtest_multi_weights(bars,NB,NA,&cfg,bad_w,&rb)==0);
  quant_backtest_multi_free(&rb);
  CHECK("weights NULL rejected",
        quant_backtest_multi_weights(bars,NB,NA,&cfg,NULL,&rb)==-1);
}

static void test_builtin(void){
  make_fixture();
  /* equal == hand-built 1/NA weights, monthly-ish schedule */
  double eq_w[NB*NA];
  for(int i=0;i<NB*NA;i++) eq_w[i]=1.0/NA;
  QuantMultiConfig cfg={100000,5,0,7,1};
  QuantMultiResult rb,rw;
  CHECK("builtin equal run ok",
        quant_backtest_multi_builtin_closes(closes,NB,NA,&cfg,
          QUANT_BUILTIN_EQUAL_WEIGHT,63,0,&rb)==0);
  quant_backtest_multi_weights_closes(closes,NB,NA,&cfg,eq_w,&rw);
  CHECK("builtin equal == hand weights bitwise",same_result(&rb,&rw));
  quant_backtest_multi_free(&rb); quant_backtest_multi_free(&rw);

  /* momentum selection: asset0 trends up, asset1 flat, asset2 down */
  enum { MB=40, MA=3 };
  double mc[MB*MA];
  for(int i=0;i<MB;i++){
    mc[i*MA+0]=100*pow(1.01,i);
    mc[i*MA+1]=100;
    mc[i*MA+2]=100*pow(0.99,i);
  }
  QuantMultiConfig mcfg={100000,0,0,5,1};
  QuantMultiResult rm;
  quant_backtest_multi_builtin_closes(mc,MB,MA,&mcfg,
    QUANT_BUILTIN_MOMENTUM,10,1,&rm);
  CHECK("momentum top_k=1 holds only the uptrend asset",
        rm.final_positions[0]>0&&rm.final_positions[1]==0&&
        rm.final_positions[2]==0);
  /* first decision with history is i=10, but schedule is 0,5,10,...:
     i=0,5 skipped, executions at 11,16,...,36 -> 6 rebalances */
  CHECK("momentum insufficient-history decisions skipped",
        rm.n_rebalances==6&&rm.equity[10]==100000);
  quant_backtest_multi_free(&rm);
  /* top_k<=0: all positive-score assets (up + flat? flat score=0 not >0)
     -> only asset0, weight 1 */
  quant_backtest_multi_builtin_closes(mc,MB,MA,&mcfg,
    QUANT_BUILTIN_MOMENTUM,10,0,&rm);
  CHECK("momentum top_k<=0 holds only positive-score assets",
        rm.final_positions[0]>0&&rm.final_positions[1]==0&&
        rm.final_positions[2]==0);
  quant_backtest_multi_free(&rm);
  /* all falling + top_k<=0 -> cash: positions sold, equity then flat */
  double dc[MB*MA];
  for(int i=0;i<MB;i++) for(int j=0;j<MA;j++) dc[i*MA+j]=100*pow(0.99,i);
  quant_backtest_multi_builtin_closes(dc,MB,MA,&mcfg,
    QUANT_BUILTIN_MOMENTUM,10,0,&rm);
  CHECK("momentum top_k<=0 none positive -> all cash",
        rm.final_positions[0]==0&&rm.final_positions[1]==0&&
        rm.final_positions[2]==0&&rm.final_cash==100000);
  quant_backtest_multi_free(&rm);

  /* mean reversion: asset0 steady then drops at decision bars (low z),
     asset1 steady rise (high z), asset2 flat (z=0) */
  double vc[MB*MA];
  for(int i=0;i<MB;i++){
    vc[i*MA+0]=(i%10==9)?90.0:100.0;
    vc[i*MA+1]=100*pow(1.005,i);
    vc[i*MA+2]=100;
  }
  QuantMultiConfig vcfg={100000,0,0,10,1};
  quant_backtest_multi_builtin_closes(vc,MB,MA,&vcfg,
    QUANT_BUILTIN_MEAN_REVERSION,10,1,&rm);
  /* decisions i=0(skip,i<9),10,20,30: at i=10 window is bars1..10,
     asset0 closes mostly 100 with a 90 at bar9 -> last=100, z>0;
     asset2 z=0 lowest-or-tied... check instead via final holding of
     the z<0 filter below; here just require a single-asset holding */
  int held=(rm.final_positions[0]!=0)+(rm.final_positions[1]!=0)+
           (rm.final_positions[2]!=0);
  CHECK("mean_reversion top_k=1 holds exactly one asset",held==1);
  quant_backtest_multi_free(&rm);
  /* cleaner MR fixture: decision every bar after warmup; asset0 drops
     100->80 at bar 20 and stays, so at i=20 its z is the lowest */
  double wc[MB*MA];
  for(int i=0;i<MB;i++){
    wc[i*MA+0]=i<20?100.0:80.0;
    wc[i*MA+1]=100.0;
    wc[i*MA+2]=100*pow(1.002,i);
  }
  QuantMultiConfig wcfg={100000,0,0,1,1};
  quant_backtest_multi_builtin_closes(wc,MB,MA,&wcfg,
    QUANT_BUILTIN_MEAN_REVERSION,10,1,&rm);
  /* position history at bar 21 (execution of i=20 decision): only asset0 */
  CHECK("mean_reversion picks the dropped asset (lowest z)",
        rm.positions_hist[21*MA+0]>0&&rm.positions_hist[21*MA+1]==0&&
        rm.positions_hist[21*MA+2]==0);
  quant_backtest_multi_free(&rm);

  /* no lookahead: mutating closes after bar 30 cannot change equity
     up to bar 30 (momentum + mean-reversion + equal) */
  double mut[NB*NA]; memcpy(mut,closes,sizeof mut);
  for(int i=31;i<NB;i++) for(int j=0;j<NA;j++) mut[i*NA+j]*=3.0;
  QuantMultiConfig ncfg={100000,5,0,3,0};
  const QuantBuiltinStrategy kinds[3]={QUANT_BUILTIN_EQUAL_WEIGHT,
    QUANT_BUILTIN_MOMENTUM,QUANT_BUILTIN_MEAN_REVERSION};
  int ok=1;
  for(int t=0;t<3;t++){
    QuantMultiResult r1,r2;
    quant_backtest_multi_builtin_closes(closes,NB,NA,&ncfg,kinds[t],10,2,&r1);
    quant_backtest_multi_builtin_closes(mut,NB,NA,&ncfg,kinds[t],10,2,&r2);
    if(memcmp(r1.equity,r2.equity,31*sizeof(double))!=0) ok=0;
    if(memcmp(r1.equity,r2.equity,NB*sizeof(double))==0) ok=0; /* mutation bites later */
    quant_backtest_multi_free(&r1); quant_backtest_multi_free(&r2);
  }
  CHECK("builtin no lookahead: future mutation leaves past equity intact",ok);

  QuantMultiResult ri;
  CHECK("builtin invalid kind -> -1",
        quant_backtest_multi_builtin_closes(closes,NB,NA,&cfg,
          (QuantBuiltinStrategy)99,10,1,&ri)==-1);
  CHECK("builtin momentum lookback<1 -> -1",
        quant_backtest_multi_builtin_closes(closes,NB,NA,&cfg,
          QUANT_BUILTIN_MOMENTUM,0,1,&ri)==-1);
  CHECK("builtin mean_reversion lookback<2 -> -1",
        quant_backtest_multi_builtin_closes(closes,NB,NA,&cfg,
          QUANT_BUILTIN_MEAN_REVERSION,1,1,&ri)==-1);
}

int main(void){
  test_bs_strikes();
  test_bs_arrays();
  test_weights();
  test_builtin();
  printf(fails?"%d FAILURES\n":"ALL BATCH PASS\n",fails);
  return fails?1:0;
}
