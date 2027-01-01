#include "quant_multi.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

void quant_backtest_multi2_free(QuantMultiResult2 *r){
  if(!r) return;
  free(r->equity); free(r->cash_hist);
  free(r->weights_hist); free(r->positions_hist);
  free(r->gross_hist); free(r->net_hist);
  free(r->trades); free(r->final_positions);
  memset(r,0,sizeof(*r));
}

typedef struct {
  const QuantBar *bars; int n_bars, n_assets;
  const QuantMultiConfig2 *cfg;
  QuantMultiResult2 *out;
  double *pos, *carry;      /* carry: unfilled remainder shares */
  double cash;
  int *frozen;              /* delisted assets */
  int halted;
} Eng;

/* Execute desired share changes dq[] at bar i open.  Applies turnover
   cap (proportional scale) then participation cap (remainder to carry).
   equity_open is pre-trade equity at opens. */
static void execute(Eng *e,int i,double *dq,double equity_open){
  const QuantMultiConfig2 *cfg=e->cfg;
  const QuantBar *row=&e->bars[(size_t)i*e->n_assets];
  if(cfg->max_turnover>0 && equity_open>0){
    double gross=0;
    for(int j=0;j<e->n_assets;j++) gross+=fabs(dq[j])*row[j].open;
    double turn=gross/equity_open;
    if(turn>cfg->max_turnover){
      double s=cfg->max_turnover/turn;
      for(int j=0;j<e->n_assets;j++){ dq[j]*=s; e->carry[j]=0; }
    }
  }
  double traded=0;
  for(int j=0;j<e->n_assets;j++){
    double want=dq[j];
    if(fabs(want)<=1e-12){ e->carry[j]=0; continue; }
    double fill=want;
    if(cfg->participation_cap>0){
      double cap=cfg->participation_cap*row[j].volume;
      if(fabs(fill)>cap) fill=copysign(cap,fill);
    }
    e->carry[j]=want-fill;
    if(fabs(fill)<=1e-12) continue;
    double spread=cfg->spread_bps?cfg->spread_bps[j]:0.0;
    double slip_bps=cfg->slippage_bps+spread/2.0;
    double px=row[j].open*(1.0+(fill>0?1.0:-1.0)*slip_bps/1e4);
    double notional=fabs(fill)*px;
    double cost=notional*cfg->cost_bps/1e4;
    e->cash-=fill*px+cost;
    e->pos[j]+=fill;
    traded+=notional;
    e->out->total_costs+=cost;
    e->out->total_spread_cost+=fabs(fill)*row[j].open*(spread/2.0)/1e4;
    e->out->total_slippage_cost+=fabs(fill)*row[j].open*cfg->slippage_bps/1e4;
    e->out->trades[e->out->n_trades++]=(QuantMultiTrade){i,j,px,fill,cost};
  }
  e->out->total_traded_notional+=traded;
  if(equity_open>0) e->out->total_turnover+=traded/equity_open;
}

int quant_backtest_multi2(const QuantBar *bars,int n_bars,int n_assets,
                          const QuantMultiConfig2 *cfg,
                          QuantMultiStrategy strat,void *ctx,
                          QuantMultiResult2 *out){
  if(!out) return -1;
  memset(out,0,sizeof(*out));
  out->halted_bar=-1;
  if(!bars||!cfg||!strat||n_bars<=0||n_assets<=0) return -1;
  if(cfg->rebalance_every<1||cfg->exec_delay_bars<0) return -1;
  const double *chk[]={&cfg->initial_cash,&cfg->cost_bps,&cfg->slippage_bps,
    &cfg->borrow_rate_annual,&cfg->margin_rate_annual,&cfg->cash_rate_annual,
    &cfg->max_weight_per_asset,&cfg->max_gross,&cfg->max_net,
    &cfg->max_leverage,&cfg->max_turnover,&cfg->drawdown_stop,
    &cfg->vol_target_annual,&cfg->participation_cap};
  for(size_t k=0;k<sizeof(chk)/sizeof(*chk);k++)
    if(!isfinite(*chk[k])||*chk[k]<0) return -1;
  if(cfg->drawdown_stop>=1) return -1;
  for(int i=0;i<n_bars*n_assets;i++)
    if(!isfinite(bars[i].open)||!isfinite(bars[i].close)||
       bars[i].open<=0||bars[i].close<=0||bars[i].volume<0) return -1;
  for(int k=0;k<cfg->n_corp_actions;k++){
    const QuantCorpAction *a=&cfg->corp_actions[k];
    if(a->bar<0||a->bar>=n_bars||a->asset<0||a->asset>=n_assets) return -1;
    if(a->split_ratio<0||a->dividend<0) return -1;
  }
  int ppy=cfg->periods_per_year>0?cfg->periods_per_year:252;
  out->n_bars=n_bars; out->n_assets=n_assets; out->halted_bar=-1;
  size_t nb=(size_t)n_bars, na=(size_t)n_assets;
  out->equity=malloc(nb*sizeof(double));
  out->cash_hist=malloc(nb*sizeof(double));
  out->gross_hist=malloc(nb*sizeof(double));
  out->net_hist=malloc(nb*sizeof(double));
  out->trades=malloc((2*nb*na+(size_t)cfg->n_corp_actions+16)*sizeof(QuantMultiTrade));
  out->final_positions=calloc(na,sizeof(double));
  if(cfg->record_weights){
    out->weights_hist=malloc(nb*na*sizeof(double));
    out->positions_hist=malloc(nb*na*sizeof(double));
  }
  double *pos=calloc(na,sizeof(double));
  double *carry=calloc(na,sizeof(double));
  double *pending=malloc(na*sizeof(double));
  double *dq=malloc(na*sizeof(double));
  int *frozen=calloc(na,sizeof(int));
  if(!out->equity||!out->cash_hist||!out->gross_hist||!out->net_hist||
     !out->trades||!out->final_positions||!pos||!carry||!pending||!dq||!frozen||
     (cfg->record_weights&&(!out->weights_hist||!out->positions_hist))){
    free(pos);free(carry);free(pending);free(dq);free(frozen);
    quant_backtest_multi2_free(out); return -2;
  }
  Eng e={bars,n_bars,n_assets,cfg,out,pos,carry,cfg->initial_cash,frozen,0};
  int has_pending=0, exec_bar=-1, rc=0;
  double liq_keep=-1; /* >=0: forced liquidation keep-fraction at next open */
  double peak=-1e300;
  for(int i=0;i<n_bars;i++){
    const QuantBar *row=&bars[(size_t)i*n_assets];
    /* 1. corporate actions at start of bar */
    for(int k=0;k<cfg->n_corp_actions;k++){
      const QuantCorpAction *a=&cfg->corp_actions[k];
      if(a->bar!=i) continue;
      int j=a->asset;
      if(a->split_ratio>0 && a->split_ratio!=1.0) pos[j]*=a->split_ratio;
      if(a->dividend>0){
        double div=pos[j]*a->dividend;
        e.cash+=div; out->total_dividends+=div;
      }
      if(a->delist && !frozen[j]){
        if(fabs(pos[j])>1e-12){
          e.cash+=pos[j]*row[j].open;
          out->trades[out->n_trades++]=(QuantMultiTrade){i,j,row[j].open,-pos[j],0};
          pos[j]=0;
        }
        carry[j]=0; frozen[j]=1;
      }
    }
    /* 2. executions at open */
    double equity_open=e.cash;
    for(int j=0;j<n_assets;j++) equity_open+=pos[j]*row[j].open;
    if(liq_keep>=0){
      for(int j=0;j<n_assets;j++){ dq[j]=pos[j]*(liq_keep-1.0); carry[j]=0; }
      execute(&e,i,dq,equity_open);
      out->n_liquidations++;
      liq_keep=-1; has_pending=0;
    } else if(has_pending && i>=exec_bar){
      if(equity_open>0){
        for(int j=0;j<n_assets;j++){
          double target=frozen[j]?0.0:pending[j]*equity_open/row[j].open;
          dq[j]=target-pos[j];
        }
        execute(&e,i,dq,equity_open);
        out->n_rebalances++;
      }
      has_pending=0;
    } else {
      int any_carry=0;
      for(int j=0;j<n_assets;j++){ dq[j]=frozen[j]?0:carry[j]; if(dq[j]!=0) any_carry=1; }
      if(any_carry) execute(&e,i,dq,equity_open);
    }
    /* 3. daily accrual at close */
    double borrow=0;
    for(int j=0;j<n_assets;j++) if(pos[j]<0){
      double rate=cfg->borrow_rates?cfg->borrow_rates[j]:cfg->borrow_rate_annual;
      borrow+=(-pos[j])*row[j].close*rate/ppy;
    }
    double margin=e.cash<0?(-e.cash)*cfg->margin_rate_annual/ppy:0;
    double cashint=e.cash>0?e.cash*cfg->cash_rate_annual/ppy:0;
    e.cash-=borrow+margin; e.cash+=cashint;
    out->total_borrow_cost+=borrow;
    out->total_margin_interest+=margin;
    out->total_cash_interest+=cashint;
    /* 4. mark */
    double equity=e.cash, gross_notional=0, net_notional=0;
    for(int j=0;j<n_assets;j++){
      equity+=pos[j]*row[j].close;
      gross_notional+=fabs(pos[j])*row[j].close;
      net_notional+=pos[j]*row[j].close;
    }
    out->equity[i]=equity; out->cash_hist[i]=e.cash;
    out->gross_hist[i]=equity!=0?gross_notional/equity:0;
    out->net_hist[i]=equity!=0?net_notional/equity:0;
    if(cfg->record_weights)
      for(int j=0;j<n_assets;j++){
        out->positions_hist[(size_t)i*n_assets+j]=pos[j];
        out->weights_hist[(size_t)i*n_assets+j]=
          equity!=0?pos[j]*row[j].close/equity:0;
      }
    if(equity>peak) peak=equity;
    /* 5. risk triggers -> liquidation next open */
    if(!e.halted && cfg->drawdown_stop>0 && peak>0 &&
       (peak-equity)/peak>=cfg->drawdown_stop && i<n_bars-1){
      liq_keep=0; e.halted=1; out->halted_bar=i; has_pending=0;
    } else if(cfg->max_leverage>0 && i<n_bars-1 && gross_notional>0){
      if(equity<=0){ liq_keep=0; }
      else if(gross_notional/equity>cfg->max_leverage)
        liq_keep=cfg->max_leverage*equity/gross_notional;
    }
    /* 6. decision at close */
    if(!e.halted && i<n_bars-1 && i%cfg->rebalance_every==0){
      strat(bars,i,n_assets,e.cash,pos,equity,ctx,pending);
      for(int j=0;j<n_assets;j++) if(!isfinite(pending[j])) rc=-3;
      if(rc) break;
      for(int j=0;j<n_assets;j++){
        if(frozen[j]) pending[j]=0;
        if(cfg->max_weight_per_asset>0){
          if(pending[j]>cfg->max_weight_per_asset) pending[j]=cfg->max_weight_per_asset;
          if(pending[j]<-cfg->max_weight_per_asset) pending[j]=-cfg->max_weight_per_asset;
        }
      }
      double gross=0,net=0;
      for(int j=0;j<n_assets;j++){ gross+=fabs(pending[j]); net+=pending[j]; }
      if(cfg->max_gross>0 && gross>cfg->max_gross){
        double s=cfg->max_gross/gross;
        for(int j=0;j<n_assets;j++) pending[j]*=s;
        gross=cfg->max_gross; net*=s;
      }
      if(cfg->max_net>0 && fabs(net)>cfg->max_net){
        double s=cfg->max_net/fabs(net);
        for(int j=0;j<n_assets;j++) pending[j]*=s;
        gross*=s;
      }
      if(cfg->vol_target_annual>0){
        int look=cfg->vol_lookback>0?cfg->vol_lookback:63;
        int start=i-look+1; if(start<1) start=1;
        /* Unscale each equity return by prior gross exposure, else
           the estimate reflects past scaling and feeds back/oscillates */
        int m=0; double mean=0;
        for(int t=start;t<=i;t++) if(out->equity[t-1]>0&&out->gross_hist[t-1]>0.1){
          mean+=(out->equity[t]/out->equity[t-1]-1)/out->gross_hist[t-1]; m++;
        }
        if(m>=10){
          mean/=m; double var=0;
          for(int t=start;t<=i;t++) if(out->equity[t-1]>0&&out->gross_hist[t-1]>0.1){
            double r=(out->equity[t]/out->equity[t-1]-1)/out->gross_hist[t-1]-mean;
            var+=r*r;
          }
          double vol=sqrt(var/(m-1))*sqrt((double)ppy);
          if(vol>1e-12){
            double s=cfg->vol_target_annual/vol;
            double cap=cfg->vol_max_scale>0?cfg->vol_max_scale:3.0;
            if(s>cap) s=cap;
            for(int j=0;j<n_assets;j++) pending[j]*=s;
            gross*=s;
            if(cfg->max_gross>0 && gross>cfg->max_gross){
              double s2=cfg->max_gross/gross;
              for(int j=0;j<n_assets;j++) pending[j]*=s2;
            }
          }
        }
      }
      has_pending=1;
      exec_bar=i+1+cfg->exec_delay_bars;
    }
  }
  free(pending); free(dq); free(frozen);
  if(rc){ free(pos); free(carry); quant_backtest_multi2_free(out); return rc; }
  out->final_cash=e.cash;
  memcpy(out->final_positions,pos,na*sizeof(double));
  out->avg_turnover=out->n_rebalances>0?out->total_turnover/out->n_rebalances:0;
  free(pos); free(carry);
  return 0;
}

/* ---------- sweep / walk-forward / deflated Sharpe ---------- */
static int equity_metrics(const double *eq,int n,int ppy,
                          double *sharpe,double *ann,double *mdd){
  if(n<2) return -1;
  double *ret=malloc((size_t)(n-1)*sizeof(double));
  if(!ret) return -2;
  int m=0;
  for(int i=1;i<n;i++) if(eq[i-1]>0) ret[m++]=eq[i]/eq[i-1]-1;
  if(m<2){ free(ret); return -1; }
  *sharpe=quant_sharpe(ret,m,0,ppy);
  *ann=quant_annualized_return(ret,m,ppy);
  int dur; *mdd=quant_max_drawdown(eq,n,&dur);
  free(ret); return 0;
}

/* Run cfg on window [start,start+len), shifting corp actions. */
static int run_window(const QuantBar *bars,int start,int len,int n_assets,
                      const QuantMultiConfig2 *cfg,QuantMultiStrategy strat,
                      void *ctx,double initial_cash,QuantMultiResult2 *out){
  QuantMultiConfig2 c=*cfg;
  c.initial_cash=initial_cash; c.record_weights=0;
  QuantCorpAction *acts=NULL; int na=0;
  if(cfg->n_corp_actions>0){
    acts=malloc((size_t)cfg->n_corp_actions*sizeof(QuantCorpAction));
    if(!acts) return -2;
    for(int k=0;k<cfg->n_corp_actions;k++){
      QuantCorpAction a=cfg->corp_actions[k];
      if(a.bar>=start && a.bar<start+len){ a.bar-=start; acts[na++]=a; }
    }
  }
  c.corp_actions=acts; c.n_corp_actions=na;
  int rc=quant_backtest_multi2(bars+(size_t)start*n_assets,len,n_assets,
                               &c,strat,ctx,out);
  free(acts);
  return rc;
}

/* Thread-count resolution for the _mt sweep/walk-forward entry
   points: n_threads <= 0 -> all cores, capped at n_params (more
   threads than parameter sets cannot help).  OPENMP=0 -> 1. */
static int sweep_resolve_threads(int n_threads,int n_params){
#ifdef _OPENMP
  int nt=n_threads<=0?omp_get_max_threads():n_threads;
  if(nt>n_params) nt=n_params;
  return nt<1?1:nt;
#else
  (void)n_threads; (void)n_params;
  return 1;
#endif
}

/* Run every param ctx on window [start,start+len), filling rows[p]
   (sharpe/ann_return/max_drawdown/final_equity).  With nt>1 the
   per-param backtests run concurrently -- caller guarantees strat
   is thread-safe and ctxs are per-param (see quant_multi.h); rows
   are written by index, so results are bitwise thread-count
   invariant.  Returns 0 or the lowest-index failing param's code;
   the serial path stops at the first failure (original semantics),
   the parallel path may have filled later rows already. */
static int run_params(const QuantBar *bars,int start,int len,int n_assets,
                      const QuantMultiConfig2 *cfg,QuantMultiStrategy strat,
                      void *const *ctxs,int n_params,int ppy,
                      QuantSweepRow *rows,int nt){
  if(nt<=1){
    for(int p=0;p<n_params;p++){
      QuantMultiResult2 r;
      int rc=run_window(bars,start,len,n_assets,cfg,strat,ctxs[p],
                        cfg->initial_cash,&r);
      if(rc) return rc;
      rows[p].final_equity=r.equity[len-1];
      rc=equity_metrics(r.equity,len,ppy,&rows[p].sharpe,
                        &rows[p].ann_return,&rows[p].max_drawdown);
      quant_backtest_multi2_free(&r);
      if(rc) return rc;
    }
    return 0;
  }
  int *rcs=malloc((size_t)n_params*sizeof(int));
  if(!rcs) /* allocation failure: serial, same results */
    return run_params(bars,start,len,n_assets,cfg,strat,ctxs,n_params,
                      ppy,rows,1);
#pragma omp parallel for schedule(dynamic,1) num_threads(nt)
  for(int p=0;p<n_params;p++){
    QuantMultiResult2 r;
    int rc=run_window(bars,start,len,n_assets,cfg,strat,ctxs[p],
                      cfg->initial_cash,&r);
    if(!rc){
      rows[p].final_equity=r.equity[len-1];
      rc=equity_metrics(r.equity,len,ppy,&rows[p].sharpe,
                        &rows[p].ann_return,&rows[p].max_drawdown);
      quant_backtest_multi2_free(&r);
    }
    rcs[p]=rc;
  }
  int rc=0;
  for(int p=0;p<n_params;p++) if(rcs[p]){ rc=rcs[p]; break; }
  free(rcs);
  return rc;
}

static int param_sweep_impl(const QuantBar *bars,int n_bars,int n_assets,
                            const QuantMultiConfig2 *cfg,
                            QuantMultiStrategy strat,void *const *ctxs,
                            int n_params,QuantSweepRow *rows,int nt){
  if(!bars||!cfg||!strat||!ctxs||!rows||n_params<=0) return -1;
  int ppy=cfg->periods_per_year>0?cfg->periods_per_year:252;
  return run_params(bars,0,n_bars,n_assets,cfg,strat,ctxs,n_params,ppy,
                    rows,nt);
}

int quant_param_sweep(const QuantBar *bars,int n_bars,int n_assets,
                      const QuantMultiConfig2 *cfg,QuantMultiStrategy strat,
                      void *const *ctxs,int n_params,QuantSweepRow *rows){
  /* Sequential by design: callback thread-safety is the caller's
     call -- see quant_param_sweep_mt to opt in. */
  return param_sweep_impl(bars,n_bars,n_assets,cfg,strat,ctxs,n_params,
                          rows,1);
}

int quant_param_sweep_mt(const QuantBar *bars,int n_bars,int n_assets,
                         const QuantMultiConfig2 *cfg,
                         QuantMultiStrategy strat,void *const *ctxs,
                         int n_params,QuantSweepRow *rows,int n_threads){
  return param_sweep_impl(bars,n_bars,n_assets,cfg,strat,ctxs,n_params,
                          rows,sweep_resolve_threads(n_threads,n_params));
}

static double norm_cdf(double x){ return 0.5*erfc(-x/sqrt(2.0)); }
/* Acklam's rational approximation as the initial guess, then two
 * Halley refinement steps against Phi(x) = 0.5*erfc(-x/sqrt(2))
 * (same scheme as libts ts_norm_quantile). The raw Acklam guess
 * alone is only good to ~1.8e-4 in the central region (measured at
 * p=0.975; the tails are ~1e-9), despite the 1e-9 figure often
 * quoted for it. Halley converges cubically, so one step takes
 * 1.8e-4 to ~1e-11 and the second to machine precision; measured
 * |error| < 1e-11 over p in [1e-10, 1-1e-10]. Refinement is done
 * in long double so exp(x^2/2) does not overflow for extreme p
 * (|x| up to ~37 at p ~ 1e-300). */
static double norm_inv(double p){
  static const double a[]={-3.969683028665376e+01,2.209460984245205e+02,
    -2.759285984469534e+02,1.383577518672690e+02,-3.066479806614716e+01,
    2.506628277459239e+00};
  static const double b[]={-5.447609879822406e+01,1.615858368580409e+02,
    -1.556989798598866e+02,6.680131188771972e+01,-1.328068155288572e+01};
  static const double c[]={-7.784894002430293e-03,-3.223964580411365e-01,
    -2.400758277161838e+00,-2.549732539343734e+00,4.374664141464968e+00,
    2.938163982698783e+00};
  static const double d[]={7.784695709041462e-03,3.224671290700398e-01,
    2.445134137142996e+00,3.754408661907416e+00};
  double plow=0.02425, phigh=1-plow, q, r, x;
  if(p<=0.0||p>=1.0) return NAN;
  if(p<plow){ q=sqrt(-2*log(p));
    x=(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/
      ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); }
  else if(p>phigh){ q=sqrt(-2*log(1-p));
    x=-(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/
       ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); }
  else { q=p-0.5; r=q*q;
    x=(((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/
      (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1); }
  /* Two Halley steps: u = (Phi(x)-p) / phi(x), x -= u/(1 + x*u/2).
   * Phi(x)-p is formed from the small tail Q(|x|)=0.5*erfc(|x|/sqrt2)
   * -- (1-p)-Q(x) for x>=0, Q(|x|)-p for x<0 -- so neither tail
   * suffers cancellation when Phi(x) rounds to 1 (the plain
   * 0.5*erfc(-x/sqrt2)-p form floors at ~8e-11 near p=1-1e-10). */
  {
    long double xl=x;
    const long double sqrt2=1.41421356237309504880L;
    const long double sqrt2pi=2.50662827463100050242L;
    for(int it=0;it<2;it++){
      long double q=0.5L*erfcl(fabsl(xl)/sqrt2);
      long double diff=(xl>=0.0L)?(1.0L-(long double)p)-q
                                  :q-(long double)p;
      long double u=-diff*sqrt2pi*expl(0.5L*xl*xl);
      /* u here is (p-Phi(x))/phi(x), so the step adds. */
      xl+=u/(1.0L-0.5L*xl*u);
    }
    x=(double)xl;
  }
  return x;
}

double quant_deflated_sharpe(const double *ret,int n,int n_trials,
                             double sharpe_var){
  if(!ret||n<3||n_trials<1) return 0;
  double mean=0; for(int i=0;i<n;i++) mean+=ret[i]; mean/=n;
  double m2=0,m3=0,m4=0;
  for(int i=0;i<n;i++){ double d=ret[i]-mean;
    m2+=d*d; m3+=d*d*d; m4+=d*d*d*d; }
  m2/=n; m3/=n; m4/=n;
  if(m2<=0) return 0;
  double sd=sqrt(m2), sr=mean/sd;               /* per-period Sharpe */
  double skew=m3/(sd*sd*sd), kurt=m4/(m2*m2);   /* non-excess kurtosis */
  double var=sharpe_var>0?sharpe_var:1.0/(n-1);
  double gamma=0.5772156649015329;              /* Euler-Mascheroni */
  double sr0=0;
  if(n_trials>1)
    sr0=sqrt(var)*((1-gamma)*norm_inv(1-1.0/n_trials)
                   +gamma*norm_inv(1-1.0/(n_trials*exp(1.0))));
  double denom=sqrt(fmax(1e-12,1-skew*sr+(kurt-1)/4*sr*sr));
  return norm_cdf((sr-sr0)*sqrt(n-1)/denom);
}

void quant_walk_forward_free(QuantWalkForwardResult *r){
  if(!r) return;
  free(r->best_param); free(r->train_sharpe); free(r->test_sharpe);
  free(r->oos_equity); memset(r,0,sizeof(*r));
}

static int walk_forward_impl(const QuantBar *bars,int n_bars,int n_assets,
                             const QuantMultiConfig2 *cfg,
                             QuantMultiStrategy strat,void *const *ctxs,
                             int n_params,int train_len,int test_len,
                             int step,QuantWalkForwardResult *out,int nt){
  if(!out) return -1;
  memset(out,0,sizeof(*out));
  if(!bars||!cfg||!strat||!ctxs||n_params<=0||train_len<2||test_len<1)
    return -1;
  if(step<=0) step=test_len;
  int ppy=cfg->periods_per_year>0?cfg->periods_per_year:252;
  int max_folds=0;
  for(int s=0;s+train_len+test_len<=n_bars;s+=step) max_folds++;
  if(max_folds==0) return -1;
  out->best_param=malloc((size_t)max_folds*sizeof(int));
  out->train_sharpe=malloc((size_t)max_folds*sizeof(double));
  out->test_sharpe=malloc((size_t)max_folds*sizeof(double));
  out->oos_equity=malloc((size_t)max_folds*test_len*sizeof(double));
  QuantSweepRow *rows=malloc((size_t)n_params*sizeof(QuantSweepRow));
  if(!out->best_param||!out->train_sharpe||!out->test_sharpe||
     !out->oos_equity||!rows){ free(rows); quant_walk_forward_free(out); return -2; }
  double cash=cfg->initial_cash, gap_sum=0;
  int fold=0, rc=0;
  for(int s=0;s+train_len+test_len<=n_bars;s+=step,fold++){
    /* Sweep on train window only; parallel over params when nt>1.
       Folds stay sequential: this fold's test run starts from the
       stitched OOS cash left by the previous fold. */
    rc=run_params(bars,s,train_len,n_assets,cfg,strat,ctxs,n_params,
                  ppy,rows,nt);
    if(rc) break;
    int best=0;
    for(int p=1;p<n_params;p++) if(rows[p].sharpe>rows[best].sharpe) best=p;
    QuantMultiResult2 r;
    rc=run_window(bars,s+train_len,test_len,n_assets,cfg,strat,ctxs[best],
                  cash,&r);
    if(rc) break;
    double ann,mdd,tsh=0;
    if(test_len>=2) equity_metrics(r.equity,test_len,ppy,&tsh,&ann,&mdd);
    out->best_param[fold]=best;
    out->train_sharpe[fold]=rows[best].sharpe;
    out->test_sharpe[fold]=tsh;
    gap_sum+=rows[best].sharpe-tsh;
    memcpy(out->oos_equity+(size_t)fold*test_len,r.equity,
           (size_t)test_len*sizeof(double));
    cash=r.equity[test_len-1];
    quant_backtest_multi2_free(&r);
  }
  free(rows);
  if(rc){ quant_walk_forward_free(out); return rc; }
  out->n_folds=fold;
  out->oos_len=fold*test_len;
  out->mean_train_test_gap=fold?gap_sum/fold:0;
  double ann,mdd,sh;
  if(equity_metrics(out->oos_equity,out->oos_len,ppy,&sh,&ann,&mdd)==0){
    out->oos_sharpe=sh; out->oos_ann_return=ann; out->oos_max_drawdown=mdd;
  }
  /* DSR on stitched OOS returns, trials = n_params */
  int m=out->oos_len-1;
  if(m>=3){
    double *ret=malloc((size_t)m*sizeof(double));
    if(ret){
      int k=0;
      for(int i=1;i<out->oos_len;i++)
        if(out->oos_equity[i-1]>0) ret[k++]=out->oos_equity[i]/out->oos_equity[i-1]-1;
      out->deflated_sharpe=quant_deflated_sharpe(ret,k,n_params,0);
      free(ret);
    }
  }
  return 0;
}

int quant_walk_forward(const QuantBar *bars,int n_bars,int n_assets,
                       const QuantMultiConfig2 *cfg,QuantMultiStrategy strat,
                       void *const *ctxs,int n_params,int train_len,
                       int test_len,int step,QuantWalkForwardResult *out){
  /* Sequential by design: callback thread-safety is the caller's
     call -- see quant_walk_forward_mt to opt in. */
  return walk_forward_impl(bars,n_bars,n_assets,cfg,strat,ctxs,n_params,
                           train_len,test_len,step,out,1);
}

int quant_walk_forward_mt(const QuantBar *bars,int n_bars,int n_assets,
                          const QuantMultiConfig2 *cfg,
                          QuantMultiStrategy strat,void *const *ctxs,
                          int n_params,int train_len,int test_len,int step,
                          QuantWalkForwardResult *out,int n_threads){
  return walk_forward_impl(bars,n_bars,n_assets,cfg,strat,ctxs,n_params,
                           train_len,test_len,step,out,
                           sweep_resolve_threads(n_threads,n_params));
}
