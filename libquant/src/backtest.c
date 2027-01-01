#include "quant.h"
#include <stdlib.h>
#include <math.h>
int quant_backtest(const QuantBar*bars,int n,double cash0,double cost_bps,double slip_bps,
                   QuantStrategy strat,void*ctx,QuantBacktestResult*out){
  if(n<=0||!bars||!strat) return -1;
  out->equity=malloc(n*sizeof(double));
  out->trades=malloc(n*sizeof(QuantTrade));
  out->n_trades=0; out->total_costs=0;
  double cash=cash0, pos=0, pending=0; int has_pending=0;
  for(int i=0;i<n;i++){
    if(has_pending){ /* execute at open of bar i */
      double dq=pending-pos;
      if(fabs(dq)>1e-12){
        double slip=bars[i].open*slip_bps/1e4*(dq>0?1:-1);
        double px=bars[i].open+slip;
        double notional=fabs(dq)*px;
        double cost=notional*cost_bps/1e4;
        cash-=dq*px+cost; pos=pending; out->total_costs+=cost;
        out->trades[out->n_trades++]=(QuantTrade){i,px,dq,cost};
      }
      has_pending=0;
    }
    out->equity[i]=cash+pos*bars[i].close;
    if(i<n-1){ pending=strat(bars,i,cash,pos,ctx); has_pending=1; }
  }
  out->final_cash=cash; out->final_position=pos;
  return 0;
}
void quant_backtest_free(QuantBacktestResult*r){ free(r->equity); free(r->trades); }
