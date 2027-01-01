#include "quant_multi.h"
#include "quant_multi_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

void quant_backtest_multi_free(QuantMultiResult *r){
  if(!r) return;
  free(r->equity); free(r->cash_hist);
  free(r->weights_hist); free(r->positions_hist);
  free(r->trades); free(r->final_positions);
  memset(r,0,sizeof(*r));
}

int quant_backtest_multi_internal(const QuantBar *bars,int n_bars,int n_assets,
                         const QuantMultiConfig *cfg,
                         QuantMultiStrategy strat,void *ctx,
                         QuantMultiResult *out,int nan_row_skips){
  if(!out) return -1;
  memset(out,0,sizeof(*out));
  if(!bars||!cfg||!strat||n_bars<=0||n_assets<=0) return -1;
  if(cfg->rebalance_every<1) return -1;
  if(!isfinite(cfg->initial_cash)||!isfinite(cfg->cost_bps)||
     !isfinite(cfg->slippage_bps)||cfg->cost_bps<0||cfg->slippage_bps<0)
    return -1;
  for(int i=0;i<n_bars*n_assets;i++){
    if(!isfinite(bars[i].open)||!isfinite(bars[i].close)||
       bars[i].open<=0||bars[i].close<=0) return -1;
  }
  out->n_bars=n_bars; out->n_assets=n_assets;
  out->equity=malloc((size_t)n_bars*sizeof(double));
  out->cash_hist=malloc((size_t)n_bars*sizeof(double));
  out->trades=malloc((size_t)n_bars*(size_t)n_assets*sizeof(QuantMultiTrade));
  out->final_positions=calloc((size_t)n_assets,sizeof(double));
  if(cfg->record_weights){
    out->weights_hist=malloc((size_t)n_bars*(size_t)n_assets*sizeof(double));
    out->positions_hist=malloc((size_t)n_bars*(size_t)n_assets*sizeof(double));
  }
  double *pos=calloc((size_t)n_assets,sizeof(double));
  double *pending=malloc((size_t)n_assets*sizeof(double));
  if(!out->equity||!out->cash_hist||!out->trades||!out->final_positions||
     !pos||!pending||
     (cfg->record_weights&&(!out->weights_hist||!out->positions_hist))){
    free(pos); free(pending);
    quant_backtest_multi_free(out);
    return -2;
  }

  double cash=cfg->initial_cash;
  int has_pending=0, rc=0;
  for(int i=0;i<n_bars;i++){
    const QuantBar *row=&bars[(size_t)i*n_assets];
    if(has_pending){ /* execute at open of bar i */
      double equity_open=cash;
      for(int j=0;j<n_assets;j++) equity_open+=pos[j]*row[j].open;
      if(equity_open>0){
        double traded=0;
        for(int j=0;j<n_assets;j++){
          double target=pending[j]*equity_open/row[j].open;
          double dq=target-pos[j];
          if(fabs(dq)<=1e-12) continue;
          double px=row[j].open*(1.0+(dq>0?1.0:-1.0)*cfg->slippage_bps/1e4);
          double notional=fabs(dq)*px;
          double cost=notional*cfg->cost_bps/1e4;
          cash-=dq*px+cost;
          pos[j]=target;
          traded+=notional;
          out->total_costs+=cost;
          out->trades[out->n_trades++]=(QuantMultiTrade){i,j,px,dq,cost};
        }
        out->total_traded_notional+=traded;
        out->total_turnover+=traded/equity_open;
        out->n_rebalances++;
      }
      has_pending=0;
    }
    double equity=cash;
    for(int j=0;j<n_assets;j++) equity+=pos[j]*row[j].close;
    out->equity[i]=equity;
    out->cash_hist[i]=cash;
    if(cfg->record_weights){
      for(int j=0;j<n_assets;j++){
        out->positions_hist[(size_t)i*n_assets+j]=pos[j];
        out->weights_hist[(size_t)i*n_assets+j]=
          equity!=0 ? pos[j]*row[j].close/equity : 0.0;
      }
    }
    if(i<n_bars-1 && i%cfg->rebalance_every==0){
      strat(bars,i,n_assets,cash,pos,equity,ctx,pending);
      int all_nan=1;
      for(int j=0;j<n_assets;j++) if(!isnan(pending[j])) all_nan=0;
      if(nan_row_skips&&all_nan) continue; /* batch skip: no rebalance */
      for(int j=0;j<n_assets;j++)
        if(!isfinite(pending[j])){ rc=-3; break; }
      if(rc) break;
      has_pending=1;
    }
  }
  if(rc){
    free(pos); free(pending);
    quant_backtest_multi_free(out);
    return rc;
  }
  out->final_cash=cash;
  memcpy(out->final_positions,pos,(size_t)n_assets*sizeof(double));
  out->avg_turnover=out->n_rebalances>0
    ? out->total_turnover/out->n_rebalances : 0.0;
  free(pos); free(pending);
  return 0;
}

int quant_backtest_multi(const QuantBar *bars,int n_bars,int n_assets,
                         const QuantMultiConfig *cfg,
                         QuantMultiStrategy strat,void *ctx,
                         QuantMultiResult *out){
  return quant_backtest_multi_internal(bars,n_bars,n_assets,cfg,strat,ctx,
                                       out,0);
}
