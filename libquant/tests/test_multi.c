#include "quant_multi.h"
#include <stdio.h>
#include <math.h>
#include <string.h>
static int fails=0;
#define CHECK(name,cond) do{printf("%-52s %s\n",name,(cond)?"PASS":"FAIL"); if(!(cond))fails++;}while(0)
#define BAR(p) {p,p,p,p,1}

static void strat_varying(const QuantBar*b,int i,int na,double cash,
                          const double*pos,double eq,void*ctx,double*w){
  (void)b;(void)cash;(void)pos;(void)eq;(void)ctx;
  if(i==0){ w[0]=0.5; w[1]=0.3; w[2]=-0.1; }
  else if(i==1){ w[0]=0.2; w[1]=0.2; w[2]=0.2; }
  else { for(int j=0;j<na;j++) w[j]=0; }
}
static void strat_equal(const QuantBar*b,int i,int na,double c,const double*p,
                        double e,void*x,double*w){
  (void)b;(void)i;(void)c;(void)p;(void)e;(void)x;
  for(int j=0;j<na;j++) w[j]=1.0/na;
}
static void strat_cash(const QuantBar*b,int i,int na,double c,const double*p,
                       double e,void*x,double*w){
  (void)b;(void)i;(void)na;(void)c;(void)p;(void)e;(void)x;
  w[0]=0.3; w[1]=0.2;
}
static void strat_switch(const QuantBar*b,int i,int na,double c,const double*p,
                         double e,void*x,double*w){
  (void)b;(void)na;(void)c;(void)p;(void)e;(void)x;
  if(i==0){ w[0]=0.5; w[1]=0.5; } else { w[0]=1.0; w[1]=0.0; }
}
static void strat_short(const QuantBar*b,int i,int na,double c,const double*p,
                        double e,void*x,double*w){
  (void)b;(void)i;(void)na;(void)c;(void)p;(void)e;(void)x;
  w[0]=-0.5; w[1]=0.0;
}
typedef struct { int calls; int max_i; } CallLog;
static void strat_momentum(const QuantBar*b,int i,int na,double c,const double*p,
                           double e,void*x,double*w){
  (void)c;(void)p;(void)e;
  CallLog *log=x; log->calls++; if(i>log->max_i) log->max_i=i;
  double s=0; for(int j=0;j<na;j++) s+=b[i*na+j].close; /* row i only */
  for(int j=0;j<na;j++) w[j]=b[i*na+j].close/s;
}
static void strat_nan(const QuantBar*b,int i,int na,double c,const double*p,
                      double e,void*x,double*w){
  (void)b;(void)i;(void)c;(void)p;(void)e;(void)x;
  for(int j=0;j<na;j++) w[j]=NAN;
}

int main(void){
  /* --- A: accounting identity every bar (costs+slippage+short) --- */
  QuantBar barsA[4*3]={
    BAR(100),BAR(50),BAR(200),
    {101,103,99,102,1},{49,51,48,50,1},{198,199,190,195,1},
    {102,102,95,96,1},{50,55,50,54,1},{195,210,195,208,1},
    {96,100,96,99,1},{54,54,52,53,1},{208,208,200,201,1}};
  QuantMultiConfig cfgA={100000,10,5,1,1};
  QuantMultiResult rA;
  CHECK("A run ok",quant_backtest_multi(barsA,4,3,&cfgA,strat_varying,NULL,&rA)==0);
  int ident=1;
  for(int i=0;i<4;i++){
    double v=rA.cash_hist[i];
    for(int j=0;j<3;j++) v+=rA.positions_hist[i*3+j]*barsA[i*3+j].close;
    if(fabs(v-rA.equity[i])>1e-9) ident=0;
    double wsum=0; for(int j=0;j<3;j++) wsum+=rA.weights_hist[i*3+j];
    if(rA.equity[i]!=0 && fabs(wsum-(rA.equity[i]-rA.cash_hist[i])/rA.equity[i])>1e-12) ident=0;
  }
  printf("A equity: %.2f %.2f %.2f %.2f costs=%.4f turnover=%.4f trades=%d\n",
         rA.equity[0],rA.equity[1],rA.equity[2],rA.equity[3],
         rA.total_costs,rA.total_turnover,rA.n_trades);
  CHECK("A cash+positions=equity every bar",ident);
  CHECK("A flattened at end (w=0 decision bar2)",fabs(rA.final_positions[0])<1e-9&&
        fabs(rA.final_positions[1])<1e-9&&fabs(rA.final_positions[2])<1e-9&&
        fabs(rA.final_cash-rA.equity[3])<1e-9);
  quant_backtest_multi_free(&rA);

  /* --- B: equal-weight initial cost, hand calc ---
     cash 10000, 2 assets @100 flat, w=.5/.5, cost 10bps, no slip,
     rebalance_every=10 -> only bar0 decision, executes bar1:
     buy 50+50 shares, notional 10000, cost 10, cash -10, equity 9990. */
  QuantBar flat[3*2]={BAR(100),BAR(100),BAR(100),BAR(100),BAR(100),BAR(100)};
  QuantMultiConfig cfgB={10000,10,0,10,1};
  QuantMultiResult rB;
  quant_backtest_multi(flat,3,2,&cfgB,strat_equal,NULL,&rB);
  printf("B cost=%.4f cash=%.4f equity=%.4f turnover=%.4f\n",
         rB.total_costs,rB.final_cash,rB.equity[2],rB.total_turnover);
  CHECK("B executes next bar open (bar1)",rB.n_trades==2&&rB.trades[0].bar==1&&rB.trades[1].bar==1);
  CHECK("B qty 50/50",fabs(rB.trades[0].qty-50)<1e-12&&fabs(rB.trades[1].qty-50)<1e-12);
  CHECK("B cost = 10 exactly",fabs(rB.total_costs-10)<1e-12);
  CHECK("B cash -10, equity 9990",fabs(rB.final_cash+10)<1e-12&&fabs(rB.equity[2]-9990)<1e-12);
  CHECK("B turnover = 1.0 (initial investment)",fabs(rB.total_turnover-1.0)<1e-12&&rB.n_rebalances==1);
  quant_backtest_multi_free(&rB);

  /* B2: same but rebalance every bar: bar2 sells 0.05 sh each
     (target 49.95 at equity_open 9990), notional 10, extra cost 0.01 */
  QuantMultiConfig cfgB2={10000,10,0,1,0};
  QuantMultiResult rB2;
  quant_backtest_multi(flat,3,2,&cfgB2,strat_equal,NULL,&rB2);
  printf("B2 total_cost=%.4f equity=%.4f weights_hist=%p\n",
         rB2.total_costs,rB2.equity[2],(void*)rB2.weights_hist);
  CHECK("B2 drift rebalance cost total 10.01",fabs(rB2.total_costs-10.01)<1e-12);
  CHECK("B2 equity 9989.99",fabs(rB2.equity[2]-9989.99)<1e-9);
  CHECK("B2 weights_hist NULL when not recorded",rB2.weights_hist==NULL&&rB2.positions_hist==NULL);
  quant_backtest_multi_free(&rB2);

  /* B3: slippage 10bps: exec px 100.10, qty still 50 (target on open),
     cash = 10000 - 10010 - 10.01 = -20.01, equity 9979.99 */
  QuantMultiConfig cfgB3={10000,10,10,10,0};
  QuantMultiResult rB3;
  quant_backtest_multi(flat,3,2,&cfgB3,strat_equal,NULL,&rB3);
  CHECK("B3 slippage px/cash/equity",fabs(rB3.trades[0].price-100.10)<1e-12&&
        fabs(rB3.final_cash+20.01)<1e-9&&fabs(rB3.equity[2]-9979.99)<1e-9);
  quant_backtest_multi_free(&rB3);

  /* --- C: no lookahead --- */
  QuantBar barsC[4*2]={BAR(100),BAR(50),BAR(110),BAR(55),BAR(99),BAR(60),BAR(120),BAR(40)};
  QuantBar barsC2[4*2]; memcpy(barsC2,barsC,sizeof barsC);
  barsC2[6]=barsC2[7]=(QuantBar)BAR(9999); /* future bar changed */
  QuantMultiConfig cfgC={10000,5,5,1,1};
  QuantMultiResult rC1,rC2; CallLog log1={0,-1},log2={0,-1};
  quant_backtest_multi(barsC,4,2,&cfgC,strat_momentum,&log1,&rC1);
  quant_backtest_multi(barsC2,4,2,&cfgC,strat_momentum,&log2,&rC2);
  int early_same=1;
  for(int i=0;i<3;i++)
    if(rC1.equity[i]!=rC2.equity[i]||rC1.cash_hist[i]!=rC2.cash_hist[i]) early_same=0;
  for(int t=0;t<rC1.n_trades;t++)
    if(rC1.trades[t].bar<3 && (rC1.trades[t].price!=rC2.trades[t].price||
       rC1.trades[t].qty!=rC2.trades[t].qty)) early_same=0;
  printf("C equity[2]=%.4f both, calls=%d max_i=%d\n",rC1.equity[2],log1.calls,log1.max_i);
  CHECK("C future bar change leaves past unchanged",early_same);
  CHECK("C strategy not called on last bar",log1.calls==3&&log1.max_i==2);
  quant_backtest_multi_free(&rC1); quant_backtest_multi_free(&rC2);

  /* C2: rebalance_every=2 over 5 bars -> decisions i=0,2; executions 1,3 */
  QuantBar flat5[5*2]; for(int i=0;i<10;i++) flat5[i]=(QuantBar)BAR(100);
  QuantMultiConfig cfgC2={10000,0,0,2,0};
  QuantMultiResult rC3; CallLog log3={0,-1};
  quant_backtest_multi(flat5,5,2,&cfgC2,strat_momentum,&log3,&rC3);
  CHECK("C2 rebalance_every=2 calls/rebalances",log3.calls==2&&rC3.n_rebalances==2);
  quant_backtest_multi_free(&rC3);

  /* --- D: weights sum 0.5 < 1, cash retained --- */
  QuantMultiConfig cfgD={10000,0,0,10,1};
  QuantMultiResult rD;
  quant_backtest_multi(flat,3,2,&cfgD,strat_cash,NULL,&rD);
  printf("D cash=%.2f pos=%.1f/%.1f equity=%.2f w=%.2f/%.2f\n",rD.final_cash,
         rD.final_positions[0],rD.final_positions[1],rD.equity[2],
         rD.weights_hist[4],rD.weights_hist[5]);
  CHECK("D cash 5000 retained",fabs(rD.final_cash-5000)<1e-12);
  CHECK("D positions 30/20, equity 10000",fabs(rD.final_positions[0]-30)<1e-12&&
        fabs(rD.final_positions[1]-20)<1e-12&&fabs(rD.equity[2]-10000)<1e-12);
  CHECK("D weights_hist 0.3/0.2",fabs(rD.weights_hist[4]-0.3)<1e-12&&fabs(rD.weights_hist[5]-0.2)<1e-12);
  quant_backtest_multi_free(&rD);

  /* --- E: turnover hand calc ---
     flat, no costs: exec1 buy .5/.5 traded 10000/10000=1;
     exec2 switch to [1,0]: sell 50 B + buy 50 A, traded 10000/10000=1;
     exec3 no change: 0. total 2, avg 2/3, traded notional 20000. */
  QuantBar flat4[4*2]; for(int i=0;i<8;i++) flat4[i]=(QuantBar)BAR(100);
  QuantMultiConfig cfgE={10000,0,0,1,0};
  QuantMultiResult rE;
  quant_backtest_multi(flat4,4,2,&cfgE,strat_switch,NULL,&rE);
  printf("E turnover total=%.4f avg=%.4f notional=%.2f n_reb=%d\n",
         rE.total_turnover,rE.avg_turnover,rE.total_traded_notional,rE.n_rebalances);
  CHECK("E turnover total 2.0",fabs(rE.total_turnover-2.0)<1e-12);
  CHECK("E turnover avg 2/3",fabs(rE.avg_turnover-2.0/3.0)<1e-12);
  CHECK("E traded notional 20000",fabs(rE.total_traded_notional-20000)<1e-9);
  quant_backtest_multi_free(&rE);

  /* --- F: short, price rises 100->110: -50 sh, cash 15000, equity 9500 --- */
  QuantBar barsF[2*2]={BAR(100),BAR(100),{100,110,100,110,1},BAR(100)};
  QuantMultiConfig cfgF={10000,0,0,1,0};
  QuantMultiResult rF;
  quant_backtest_multi(barsF,2,2,&cfgF,strat_short,NULL,&rF);
  CHECK("F short accounting",fabs(rF.final_positions[0]+50)<1e-12&&
        fabs(rF.final_cash-15000)<1e-12&&fabs(rF.equity[1]-9500)<1e-12);
  quant_backtest_multi_free(&rF);

  /* --- G: invalid inputs --- */
  QuantMultiResult rG;
  QuantMultiConfig cfgBad={10000,0,0,0,0};
  CHECK("G rebalance_every=0 rejected",
        quant_backtest_multi(flat,3,2,&cfgBad,strat_equal,NULL,&rG)==-1);
  QuantBar badPrice[2*2]={BAR(100),BAR(-5),BAR(100),BAR(100)};
  QuantMultiConfig cfgOk={10000,0,0,1,0};
  CHECK("G non-positive price rejected",
        quant_backtest_multi(badPrice,2,2,&cfgOk,strat_equal,NULL,&rG)==-1);
  CHECK("G NaN weights rejected (-3)",
        quant_backtest_multi(flat,3,2,&cfgOk,strat_nan,NULL,&rG)==-3&&rG.equity==NULL);
  CHECK("G NULL bars rejected",
        quant_backtest_multi(NULL,3,2,&cfgOk,strat_equal,NULL,&rG)==-1);

  printf(fails?"FAILURES: %d\n":"ALL PASS\n",fails);
  return fails?1:0;
}
