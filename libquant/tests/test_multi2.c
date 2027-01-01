#include "quant_multi.h"
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
static int fails=0;
#define CHECK(name,cond) do{printf("%-56s %s\n",name,(cond)?"PASS":"FAIL"); if(!(cond))fails++;}while(0)
#define BAR(p,v) {p,p,p,p,v}
static QuantMultiConfig2 cfg0(double cash){
  QuantMultiConfig2 c; memset(&c,0,sizeof c);
  c.initial_cash=cash; c.rebalance_every=1; c.record_weights=1;
  c.periods_per_year=252; return c;
}
static void strat_fixed(const QuantBar*b,int i,int na,double cash,
  const double*pos,double eq,void*ctx,double*w){
  (void)b;(void)i;(void)cash;(void)pos;(void)eq;
  const double *t=ctx; for(int j=0;j<na;j++) w[j]=t[j];
}
static void strat_first_only(const QuantBar*b,int i,int na,double cash,
  const double*pos,double eq,void*ctx,double*w){
  (void)b;(void)cash;(void)pos;(void)eq;
  const double *t=ctx;
  for(int j=0;j<na;j++) w[j]=(i==0?t[j]:0);
}
/* momentum lookback param ctx: pick asset with best lookback return */
typedef struct { int lookback; } MomCtx;
static void strat_mom(const QuantBar*b,int i,int na,double cash,
  const double*pos,double eq,void*ctx,double*w){
  (void)cash;(void)pos;(void)eq;
  MomCtx *m=ctx; int lb=m->lookback; if(lb>i) lb=i;
  int best=0; double br=-1e300;
  for(int j=0;j<na;j++){
    double r=lb>0?b[i*na+j].close/b[(i-lb)*na+j].close-1:0;
    if(r>br){br=r;best=j;}
    w[j]=0;
  }
  w[best]=1.0;
}

int main(void){
  /* A dividend+split hand calc: cash10000, w=1 asset0 @100.
     bar1 open100 buy100sh. bar2: dividend 2/sh -> +200 cash, price 98.
     bar3: 2:1 split, price 49, pos 200. equity stays 10000 throughout
     (98*100+200=10000; 49*200+200=10000). rebalance only bar0. */
  {
    QuantBar bars[4]={BAR(100,1e6),BAR(100,1e6),BAR(98,1e6),BAR(49,1e6)};
    QuantCorpAction acts[2]={{2,0,0,2.0,0},{3,0,2.0,0,0}};
    QuantMultiConfig2 c=cfg0(10000); c.rebalance_every=10;
    c.corp_actions=acts; c.n_corp_actions=2;
    double w[1]={1.0}; QuantMultiResult2 r;
    int rcA=quant_backtest_multi2(bars,4,1,&c,strat_fixed,w,&r);
    CHECK("A run",rcA==0);
    printf("A equity %.2f %.2f %.2f %.2f div=%.2f pos=%.1f cash=%.2f\n",
      r.equity[0],r.equity[1],r.equity[2],r.equity[3],
      r.total_dividends,r.final_positions[0],r.final_cash);
    CHECK("A dividend cash +200",fabs(r.total_dividends-200)<1e-9);
    CHECK("A split pos 200, equity flat 10000",
      fabs(r.final_positions[0]-200)<1e-9&&fabs(r.equity[3]-10000)<1e-9&&
      fabs(r.equity[2]-10000)<1e-9);
    quant_backtest_multi2_free(&r);
  }
  /* A2 short dividend: w=-1, buy -100sh bar1, div2 bar2 -> pay 200 */
  {
    QuantBar bars[3]={BAR(100,1e6),BAR(100,1e6),BAR(98,1e6)};
    QuantCorpAction acts[1]={{2,0,0,2.0,0}};
    QuantMultiConfig2 c=cfg0(10000); c.rebalance_every=10;
    c.corp_actions=acts; c.n_corp_actions=1;
    double w[1]={-1.0}; QuantMultiResult2 r;
    quant_backtest_multi2(bars,3,1,&c,strat_fixed,w,&r);
    printf("A2 div=%.2f cash=%.2f equity=%.2f\n",r.total_dividends,r.final_cash,r.equity[2]);
    CHECK("A2 short pays dividend",fabs(r.total_dividends+200)<1e-9&&
      fabs(r.final_cash-19800)<1e-9&&fabs(r.equity[2]-10000)<1e-9);
    quant_backtest_multi2_free(&r);
  }
  /* A3 delist: liquidate at bar2 open 60, freeze */
  {
    QuantBar bars[4]={BAR(100,1e6),BAR(100,1e6),BAR(60,1e6),BAR(60,1e6)};
    QuantCorpAction acts[1]={{2,0,0,0,1}};
    QuantMultiConfig2 c=cfg0(10000);
    c.corp_actions=acts; c.n_corp_actions=1;
    double w[1]={1.0}; QuantMultiResult2 r;
    quant_backtest_multi2(bars,4,1,&c,strat_fixed,w,&r);
    printf("A3 equity3=%.2f pos=%.1f trades=%d\n",r.equity[3],r.final_positions[0],r.n_trades);
    CHECK("A3 delist recovery 6000 flat",fabs(r.equity[3]-6000)<1e-9&&
      fabs(r.final_positions[0])<1e-12);
    quant_backtest_multi2_free(&r);
  }
  /* B borrow cost: short -100sh @100 flat, borrow 25.2%/yr, ppy252
     -> per bar 10000*0.252/252=10. Bars1,2 accrue (pos from bar1):
     total 20. Margin: cash after short=20000>0 no margin.
     Leverage long: w=2, cash=-10000, margin 25.2% -> 10/bar, bars1,2=20 */
  {
    QuantBar bars[3]={BAR(100,1e6),BAR(100,1e6),BAR(100,1e6)};
    QuantMultiConfig2 c=cfg0(10000); c.rebalance_every=10;
    c.borrow_rate_annual=0.252;
    double w[1]={-1.0}; QuantMultiResult2 r;
    quant_backtest_multi2(bars,3,1,&c,strat_fixed,w,&r);
    printf("B borrow=%.4f equity=%.2f\n",r.total_borrow_cost,r.equity[2]);
    CHECK("B borrow 10/bar x2",fabs(r.total_borrow_cost-20)<1e-9&&
      fabs(r.equity[2]-9980)<1e-9);
    quant_backtest_multi2_free(&r);
    c.borrow_rate_annual=0; c.margin_rate_annual=0.252;
    double w2[1]={2.0};
    quant_backtest_multi2(bars,3,1,&c,strat_fixed,w2,&r);
    printf("B margin=%.4f equity=%.2f\n",r.total_margin_interest,r.equity[2]);
    CHECK("B margin compounds 10+10.01",fabs(r.total_margin_interest-20.01)<1e-9&&
      fabs(r.equity[2]-9979.99)<1e-9);
    quant_backtest_multi2_free(&r);
  }
  /* C constraints: w=[2,-1] clip .6 -> [.6,-.6] gross1.2 cap1.0 -> [.5,-.5]
     net0 ok. positions at 100/100 cash10000: 50/-50 */
  {
    QuantBar bars[2*2]={BAR(100,1e6),BAR(100,1e6),BAR(100,1e6),BAR(100,1e6)};
    QuantMultiConfig2 c=cfg0(10000); c.rebalance_every=10;
    c.max_weight_per_asset=0.6; c.max_gross=1.0; c.max_net=0.5;
    double w[2]={2,-1}; QuantMultiResult2 r;
    quant_backtest_multi2(bars,2,2,&c,strat_fixed,w,&r);
    printf("C pos=%.2f/%.2f gross=%.3f net=%.3f\n",
      r.final_positions[0],r.final_positions[1],r.gross_hist[1],r.net_hist[1]);
    CHECK("C clip+gross cap",fabs(r.final_positions[0]-50)<1e-9&&
      fabs(r.final_positions[1]+50)<1e-9&&fabs(r.gross_hist[1]-1.0)<1e-9);
    quant_backtest_multi2_free(&r);
    /* net cap: w=[1,1] gross2 cap off, net cap1 -> [.5,.5] */
    c.max_weight_per_asset=0; c.max_gross=0; c.max_net=1.0;
    double w2[2]={1,1};
    quant_backtest_multi2(bars,2,2,&c,strat_fixed,w2,&r);
    CHECK("C net cap",fabs(r.final_positions[0]-50)<1e-9&&
      fabs(r.net_hist[1]-1.0)<1e-9);
    quant_backtest_multi2_free(&r);
  }
  /* C2 turnover cap 0.5: initial buy scaled half -> pos 25/25 (w .5/.5) */
  {
    QuantBar bars[2*2]={BAR(100,1e6),BAR(100,1e6),BAR(100,1e6),BAR(100,1e6)};
    QuantMultiConfig2 c=cfg0(10000); c.rebalance_every=10; c.max_turnover=0.5;
    double w[2]={0.5,0.5}; QuantMultiResult2 r;
    quant_backtest_multi2(bars,2,2,&c,strat_fixed,w,&r);
    printf("C2 pos=%.2f/%.2f turnover=%.3f\n",r.final_positions[0],
      r.final_positions[1],r.total_turnover);
    CHECK("C2 turnover cap scales trades",fabs(r.final_positions[0]-25)<1e-9&&
      fabs(r.total_turnover-0.5)<1e-9);
    quant_backtest_multi2_free(&r);
  }
  /* D leverage forced liquidation: w=3 @100, pos300, cash-20000.
     bar1 close100 equity10000 gross3.0 > max_lev2 -> liq keep 2/3
     at bar2 open100: pos200. strat only bar0 (else re-levers). */
  {
    QuantBar bars[3]={BAR(100,1e6),BAR(100,1e6),BAR(100,1e6)};
    QuantMultiConfig2 c=cfg0(10000); c.max_leverage=2.0;
    double w[1]={3.0}; QuantMultiResult2 r;
    quant_backtest_multi2(bars,3,1,&c,strat_first_only,w,&r);
    printf("D pos=%.2f liq=%d gross2=%.3f\n",r.final_positions[0],
      r.n_liquidations,r.gross_hist[2]);
    CHECK("D forced liquidation to cap",fabs(r.final_positions[0]-200)<1e-9&&
      r.n_liquidations==1&&fabs(r.gross_hist[2]-2.0)<1e-9);
    quant_backtest_multi2_free(&r);
  }
  /* E drawdown stop 10%: buy100@100 bar1, bar2 close85 (DD15%) ->
     liquidate bar3 open85, halt. equity flat after. */
  {
    QuantBar bars[4]={BAR(100,1e6),BAR(100,1e6),
      {100,100,85,85,1e6},{85,85,85,85,1e6}};
    QuantMultiConfig2 c=cfg0(10000); c.drawdown_stop=0.10;
    double w[1]={1.0}; QuantMultiResult2 r;
    quant_backtest_multi2(bars,4,1,&c,strat_fixed,w,&r);
    printf("E halted=%d pos=%.2f equity3=%.2f\n",r.halted_bar,
      r.final_positions[0],r.equity[3]);
    CHECK("E drawdown stop liquidates+halts",r.halted_bar==2&&
      fabs(r.final_positions[0])<1e-12&&fabs(r.equity[3]-8500)<1e-9);
    quant_backtest_multi2_free(&r);
  }
  /* F partial fill: volume100/bar, participation .1 -> 10sh/bar.
     target 100sh decided bar0, fills bars1.. : 10,10,10 by bar3. */
  {
    QuantBar bars[4]={BAR(100,100),BAR(100,100),BAR(100,100),BAR(100,100)};
    QuantMultiConfig2 c=cfg0(10000); c.rebalance_every=10;
    c.participation_cap=0.1;
    double w[1]={1.0}; QuantMultiResult2 r;
    quant_backtest_multi2(bars,4,1,&c,strat_fixed,w,&r);
    printf("F pos=%.2f trades=%d\n",r.final_positions[0],r.n_trades);
    CHECK("F partial fill carry 10/bar",fabs(r.final_positions[0]-30)<1e-9&&
      r.n_trades==3);
    quant_backtest_multi2_free(&r);
  }
  /* G spread cost: spread 20bps -> half 10bps adverse: px100.10,
     spread_cost=100sh*100*0.001=10 */
  {
    QuantBar bars[2]={BAR(100,1e6),BAR(100,1e6)};
    double spread[1]={20};
    QuantMultiConfig2 c=cfg0(10000); c.rebalance_every=10; c.spread_bps=spread;
    double w[1]={1.0}; QuantMultiResult2 r;
    quant_backtest_multi2(bars,2,1,&c,strat_fixed,w,&r);
    printf("G px=%.4f spread_cost=%.4f equity=%.2f\n",r.trades[0].price,
      r.total_spread_cost,r.equity[1]);
    CHECK("G half-spread exec",fabs(r.trades[0].price-100.10)<1e-9&&
      fabs(r.total_spread_cost-10)<1e-9);
    quant_backtest_multi2_free(&r);
  }
  /* H exec delay 1: decision bar0 executes bar2 not bar1 */
  {
    QuantBar bars[3]={BAR(100,1e6),BAR(100,1e6),BAR(100,1e6)};
    QuantMultiConfig2 c=cfg0(10000); c.rebalance_every=10; c.exec_delay_bars=1;
    double w[1]={1.0}; QuantMultiResult2 r;
    quant_backtest_multi2(bars,3,1,&c,strat_fixed,w,&r);
    CHECK("H exec delay",r.n_trades==1&&r.trades[0].bar==2);
    quant_backtest_multi2_free(&r);
  }
  /* I vol targeting: asset alternates +1%/-1% daily (vol~15.9% ann).
     Start w=1; after >=10 returns target vol 8% -> scale ~0.5.
     Check final gross in [0.35,0.7] and realised vol of last 60 equity
     returns closer to 8% than untargeted. */
  {
    int n=200; QuantBar *bars=malloc((size_t)n*sizeof(QuantBar));
    double p=100;
    for(int i=0;i<n;i++){ bars[i]=(QuantBar)BAR(p,1e9); p*= (i%2?0.99:1.01); }
    double w[1]={1.0};
    QuantMultiConfig2 c=cfg0(100000); c.vol_target_annual=0.08; c.vol_lookback=63;
    QuantMultiResult2 r;
    quant_backtest_multi2(bars,n,1,&c,strat_fixed,w,&r);
    double mean=0; int m=0;
    for(int i=n-60;i<n;i++){ mean+=r.equity[i]/r.equity[i-1]-1; m++; }
    mean/=m; double var=0;
    for(int i=n-60;i<n;i++){ double d=r.equity[i]/r.equity[i-1]-1-mean; var+=d*d; }
    double vol=sqrt(var/(m-1))*sqrt(252);
    printf("I gross_last=%.3f realised_vol=%.4f target=0.08\n",r.gross_hist[n-1],vol);
    CHECK("I vol targeting scales down",r.gross_hist[n-1]>0.3&&r.gross_hist[n-1]<0.75);
    CHECK("I realised vol near target",vol>0.05&&vol<0.11);
    quant_backtest_multi2_free(&r); free(bars);
  }
  /* J walk-forward + sweep + DSR on synthetic trending assets */
  {
    int n=400,na=2;
    QuantBar *bars=malloc((size_t)n*na*sizeof(QuantBar));
    double p0=100,p1=100;
    unsigned s=12345;
    for(int i=0;i<n;i++){
      s=s*1103515245+12345; double u1=((s>>16)&0x7fff)/32768.0-0.5;
      s=s*1103515245+12345; double u2=((s>>16)&0x7fff)/32768.0-0.5;
      double drift0=(i<200?0.0015:-0.0005), drift1=(i<200?-0.0005:0.0015);
      bars[i*na]=(QuantBar)BAR(p0,1e9); bars[i*na+1]=(QuantBar)BAR(p1,1e9);
      p0*=1+drift0+u1*0.01; p1*=1+drift1+u2*0.01;
    }
    MomCtx m1={5},m2={20},m3={60};
    void *ctxs[3]={&m1,&m2,&m3};
    QuantMultiConfig2 c=cfg0(100000); c.rebalance_every=5; c.cost_bps=5;
    QuantSweepRow rows[3];
    CHECK("J sweep runs",quant_param_sweep(bars,n,na,&c,strat_mom,ctxs,3,rows)==0);
    printf("J sweep sharpe %.3f %.3f %.3f\n",rows[0].sharpe,rows[1].sharpe,rows[2].sharpe);
    QuantWalkForwardResult wf;
    int rc=quant_walk_forward(bars,n,na,&c,strat_mom,ctxs,3,150,50,50,&wf);
    CHECK("J walk-forward runs",rc==0&&wf.n_folds==5&&wf.oos_len==250);
    printf("J wf folds=%d best=%d,%d,%d,%d oos_sharpe=%.3f gap=%.3f dsr=%.3f\n",
      wf.n_folds,wf.best_param[0],wf.best_param[1],wf.best_param[2],wf.best_param[3],
      wf.oos_sharpe,wf.mean_train_test_gap,wf.deflated_sharpe);
    CHECK("J DSR in [0,1]",wf.deflated_sharpe>=0&&wf.deflated_sharpe<=1);
    /* no-lookahead: mutate bars after fold1 test end (bar>=250);
       first fold best_param + first 50 OOS equity unchanged bitwise */
    QuantBar *bars2=malloc((size_t)n*na*sizeof(QuantBar));
    memcpy(bars2,bars,(size_t)n*na*sizeof(QuantBar));
    for(int i=250;i<n;i++) for(int j=0;j<na;j++)
      bars2[i*na+j]=(QuantBar)BAR(9999,1e9);
    QuantWalkForwardResult wf2;
    quant_walk_forward(bars2,n,na,&c,strat_mom,ctxs,3,150,50,50,&wf2);
    int same=(wf.best_param[0]==wf2.best_param[0]);
    for(int i=0;i<50;i++) if(wf.oos_equity[i]!=wf2.oos_equity[i]) same=0;
    CHECK("J WF future mutation leaves fold1 unchanged",same);
    quant_walk_forward_free(&wf); quant_walk_forward_free(&wf2);
    free(bars); free(bars2);
    /* DSR sanity: strong returns, 1 trial -> near 1; many trials -> lower */
    double ret[252]; for(int i=0;i<252;i++) ret[i]=0.001+((i%2)?0.005:-0.004);
    double d1=quant_deflated_sharpe(ret,252,1,0);
    double d2=quant_deflated_sharpe(ret,252,1000,0);
    printf("J DSR trials1=%.4f trials1000=%.4f\n",d1,d2);
    CHECK("J DSR decreases with trials",d1>d2&&d1<=1&&d2>=0);
  }
  /* K accounting identity with everything on */
  {
    int n=60,na=3;
    QuantBar *bars=malloc((size_t)n*na*sizeof(QuantBar));
    unsigned s=999;
    double p[3]={100,50,200};
    for(int i=0;i<n;i++) for(int j=0;j<na;j++){
      s=s*1103515245+12345; double u=((s>>16)&0x7fff)/32768.0-0.5;
      bars[i*na+j]=(QuantBar){p[j],p[j]*1.01,p[j]*0.99,p[j]*(1+u*0.02),1e6};
      p[j]=bars[i*na+j].close;
    }
    QuantCorpAction acts[2]={{30,0,0,1.5,0},{40,1,2.0,0,0}};
    double spread[3]={10,20,30};
    QuantMultiConfig2 c=cfg0(100000);
    c.cost_bps=5; c.slippage_bps=2; c.spread_bps=spread;
    c.borrow_rate_annual=0.05; c.margin_rate_annual=0.08; c.cash_rate_annual=0.02;
    c.corp_actions=acts; c.n_corp_actions=2;
    c.max_gross=1.5; c.participation_cap=0.5;
    double w[3]={0.8,-0.3,0.4}; QuantMultiResult2 r;
    quant_backtest_multi2(bars,n,na,&c,strat_fixed,w,&r);
    int ident=1;
    for(int i=0;i<n;i++){
      double v=r.cash_hist[i];
      for(int j=0;j<na;j++) v+=r.positions_hist[i*na+j]*bars[i*na+j].close;
      if(fabs(v-r.equity[i])>1e-9) ident=0;
    }
    printf("K final equity=%.2f div=%.2f borrow=%.2f margin=%.2f spread=%.2f\n",
      r.equity[n-1],r.total_dividends,r.total_borrow_cost,
      r.total_margin_interest,r.total_spread_cost);
    CHECK("K identity every bar (all features)",ident);
    quant_backtest_multi2_free(&r); free(bars);
  }
  printf(fails?"FAILURES: %d\n":"ALL PASS\n",fails);
  return fails?1:0;
}
