#include "quant.h"
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
static int fails=0;
#define CHECK(name,cond) do{printf("%-46s %s\n",name,(cond)?"PASS":"FAIL"); if(!(cond))fails++;}while(0)
static double buy_hold(const QuantBar*b,int i,double cash,double pos,void*ctx){
  (void)b;(void)i;(void)pos;(void)ctx; return cash/100.0; /* target shares approx */
}
static double always_long_10(const QuantBar*b,int i,double c,double p,void*x){
  (void)b;(void)i;(void)c;(void)p;(void)x; return 10;
}
int main(void){
  /* Hull textbook: S=42,K=40,T=0.5,r=0.10,q=0,sigma=0.20 -> call 4.76, put 0.81 */
  double c=quant_bs_call(42,40,0.5,0.10,0,0.20), p=quant_bs_put(42,40,0.5,0.10,0,0.20);
  printf("Hull call=%.4f put=%.4f\n",c,p);
  CHECK("BS call textbook 4.76",fabs(c-4.76)<0.01);
  CHECK("BS put textbook 0.81",fabs(p-0.81)<0.01);
  /* put-call parity */
  double S=100,K=95,T=1,r=0.05,q=0.02,s=0.25;
  double lhs=quant_bs_call(S,K,T,r,q,s)-quant_bs_put(S,K,T,r,q,s);
  double rhs=S*exp(-q*T)-K*exp(-r*T);
  CHECK("put-call parity",fabs(lhs-rhs)<1e-10);
  /* Greeks vs finite difference */
  QuantGreeks g; quant_bs_greeks(S,K,T,r,q,s,1,&g);
  double h=1e-5;
  double fd_delta=(quant_bs_call(S+h,K,T,r,q,s)-quant_bs_call(S-h,K,T,r,q,s))/(2*h);
  double fd_vega=(quant_bs_call(S,K,T,r,q,s+h)-quant_bs_call(S,K,T,r,q,s-h))/(2*h);
  double fd_theta=-(quant_bs_call(S,K,T+h,r,q,s)-quant_bs_call(S,K,T-h,r,q,s))/(2*h);
  double fd_rho=(quant_bs_call(S,K,T,r+h,q,s)-quant_bs_call(S,K,T,r-h,q,s))/(2*h);
  printf("greeks d=%.6f/%.6f v=%.4f/%.4f th=%.4f/%.4f rho=%.4f/%.4f\n",
         g.delta,fd_delta,g.vega,fd_vega,g.theta,fd_theta,g.rho,fd_rho);
  CHECK("delta FD",fabs(g.delta-fd_delta)<1e-6);
  CHECK("vega FD",fabs(g.vega-fd_vega)<1e-4);
  CHECK("theta FD",fabs(g.theta-fd_theta)<1e-4);
  CHECK("rho FD",fabs(g.rho-fd_rho)<1e-4);
  /* IV recovery + no-solution */
  double px=quant_bs_call(S,K,T,r,q,0.37), iv;
  CHECK("IV recovery 0.37",quant_implied_vol(px,S,K,T,r,q,1,&iv)==0&&fabs(iv-0.37)<1e-8);
  CHECK("IV no solution below intrinsic",quant_implied_vol(0.01,120,100,1,0.05,0,1,&iv)==-1);
  /* metrics hand-check: returns +10%,-10%,+10%,-10% */
  double ret[]={0.10,-0.10,0.10,-0.10};
  double sh=quant_sharpe(ret,4,0,252);
  /* mean 0 -> sharpe 0 */
  CHECK("sharpe zero-mean",fabs(sh)<1e-12);
  double ret2[]={0.02,0.02,0.02,0.02};
  CHECK("ann return const 2% daily",fabs(quant_annualized_return(ret2,4,252)-(pow(1.02,252)-1))<1e-6);
  double eq[]={100,120,90,110,60,130}; int dur;
  double mdd=quant_max_drawdown(eq,6,&dur);
  CHECK("max DD 50% (120->60)",fabs(mdd-0.5)<1e-12&&dur==3);
  double pnl[]={5,-3,2,0,-1};
  CHECK("hit rate 2/5",fabs(quant_hit_rate(pnl,5)-0.4)<1e-12);
  /* backtest: 10 shares, prices rise 100->110, cost 10bps, slip 5bps */
  QuantBar bars[3]={{100,100,100,100,1},{100,105,100,105,1},{105,110,105,110,1}};
  QuantBacktestResult br;
  quant_backtest(bars,3,10000,10,5,always_long_10,NULL,&br);
  /* executes bar1 open 100 + slip 0.05 = 100.05; cost=10*100.05*0.001=1.0005 */
  printf("bt equity=%.4f trades=%d px=%.4f cost=%.4f\n",br.equity[2],br.n_trades,br.trades[0].price,br.total_costs);
  CHECK("next-bar execution (bar1)",br.n_trades==1&&br.trades[0].bar==1);
  CHECK("slippage applied",fabs(br.trades[0].price-100.05)<1e-9);
  CHECK("cost deducted",fabs(br.total_costs-1.0005)<1e-9);
  CHECK("accounting identity",fabs(br.equity[2]-(br.final_cash+br.final_position*110))<1e-9);
  CHECK("equity value",fabs(br.equity[2]-(10000-1000.5-1.0005+1100))<1e-9);
  quant_backtest_free(&br);
  /* no lookahead: strategy sees only bars[0..i]; changing future bar must not
     change earlier trades/equity */
  QuantBar bars2[3]={{100,100,100,100,1},{100,105,100,105,1},{999,999,999,999,1}};
  QuantBacktestResult b1,b2;
  quant_backtest(bars,3,10000,0,0,always_long_10,NULL,&b1);
  quant_backtest(bars2,3,10000,0,0,always_long_10,NULL,&b2);
  CHECK("no lookahead (early equity unchanged)",fabs(b1.equity[1]-b2.equity[1])<1e-12&&b1.trades[0].price==b2.trades[0].price);
  quant_backtest_free(&b1); quant_backtest_free(&b2);
  (void)buy_hold;
  /* mean-variance 2-asset analytic: mu=(0.10,0.04), Sigma=diag(0.04,0.01), lambda=2
     KKT: w1=(mu1-nu)/(2*0.04)... solve: w=( (0.10-nu)/0.08, (0.04-nu)/0.02 ), sum=1
     -> 1.25-12.5nu+2-50nu=1 -> nu=2.25/62.5=0.036 -> w=(0.8,0.2) */
  double mu[]={0.10,0.04}, cov[]={0.04,0,0,0.01}, w[2];
  CHECK("MV analytic (0.8,0.2)",quant_mean_variance(mu,cov,2,2,w)==0&&fabs(w[0]-0.8)<1e-10&&fabs(w[1]-0.2)<1e-10);
  /* risk parity: diag vols 0.2,0.1 -> w proportional 1/vol -> (1/3,2/3) */
  double wr[2]; quant_risk_parity(cov,2,wr);
  printf("risk parity w=%.6f,%.6f\n",wr[0],wr[1]);
  CHECK("risk parity (1/3,2/3)",fabs(wr[0]-1.0/3)<1e-6&&fabs(wr[1]-2.0/3)<1e-6);
  /* covariance recovery */
  double X[]={1,2, 2,4, 3,6, 4,8}; double cv[4],mn[2];
  quant_covariance(X,4,2,cv,mn);
  CHECK("covariance var x=5/3",fabs(cv[0]-5.0/3)<1e-12&&fabs(cv[3]-20.0/3)<1e-12);
  double shr[4]; quant_shrink_covariance(cv,2,0.5,shr);
  CHECK("shrinkage off-diag halved",fabs(shr[1]-cv[1]*0.5)<1e-12&&shr[0]==cv[0]);
  printf(fails?"FAILURES: %d\n":"ALL PASS\n",fails);
  return fails?1:0;
}
