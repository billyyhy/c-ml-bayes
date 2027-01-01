/* Batch multi-asset backtest entry points: precomputed weights matrix or
   built-in strategies, executed by the existing quant_backtest_multi
   engine via C-internal strategies -- no per-bar callback crosses any
   language boundary.  Semantics (next-open execution, costs, slippage,
   gross turnover) are exactly the engine's; see quant_multi.h. */
#include "quant_multi.h"
#include "quant_multi_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ---- weights-matrix strategy ---- */
typedef struct {
  const double *weights; /* n_bars*n_assets, row i decided at close i */
  int sparse;            /* cfg rebalance_every<=0: non-finite row = skip */
} WeightsCtx;

static void strat_weights(const QuantBar *bars,int i,int n_assets,
                          double cash,const double *pos,double equity,
                          void *ctx_,double *w){
  (void)bars;(void)cash;(void)pos;(void)equity;
  WeightsCtx *ctx=ctx_;
  const double *row=&ctx->weights[(size_t)i*n_assets];
  if(ctx->sparse){
    for(int j=0;j<n_assets;j++)
      if(!isfinite(row[j])){ /* signal skip: all-NaN (internal engine) */
        for(int k=0;k<n_assets;k++) w[k]=NAN;
        return;
      }
  }
  memcpy(w,row,(size_t)n_assets*sizeof(double));
}

int quant_backtest_multi_weights(const QuantBar *bars,int n_bars,
                                 int n_assets,const QuantMultiConfig *cfg,
                                 const double *weights,
                                 QuantMultiResult *out){
  if(!out) return -1;
  memset(out,0,sizeof(*out));
  if(!bars||!cfg||!weights||n_bars<=0||n_assets<=0) return -1;
  QuantMultiConfig c=*cfg;
  int sparse=cfg->rebalance_every<=0;
  if(sparse) c.rebalance_every=1; /* decide every bar; NaN rows skip */
  WeightsCtx ctx={weights,sparse};
  return quant_backtest_multi_internal(bars,n_bars,n_assets,&c,
                                       strat_weights,&ctx,out,sparse);
}

/* Build bars with open=high=low=close, volume=0.  NULL on alloc failure;
   invalid closes are left for the engine to reject (-1). */
static QuantBar *bars_from_closes(const double *closes,int n_bars,
                                  int n_assets){
  QuantBar *bars=malloc((size_t)n_bars*(size_t)n_assets*sizeof(QuantBar));
  if(!bars) return NULL;
  for(size_t i=0;i<(size_t)n_bars*(size_t)n_assets;i++){
    double p=closes[i];
    bars[i]=(QuantBar){p,p,p,p,0.0};
  }
  return bars;
}

int quant_backtest_multi_weights_closes(const double *closes,int n_bars,
                                        int n_assets,
                                        const QuantMultiConfig *cfg,
                                        const double *weights,
                                        QuantMultiResult *out){
  if(!out) return -1;
  memset(out,0,sizeof(*out));
  if(!closes||!cfg||!weights||n_bars<=0||n_assets<=0) return -1;
  QuantBar *bars=bars_from_closes(closes,n_bars,n_assets);
  if(!bars) return -2;
  int rc=quant_backtest_multi_weights(bars,n_bars,n_assets,cfg,weights,out);
  free(bars);
  return rc;
}

/* ---- built-in strategies ---- */
typedef struct { double score; int idx; } Scored;
typedef struct {
  QuantBuiltinStrategy kind;
  int lookback, top_k;
  Scored *scored; /* scratch, n_assets */
} BuiltinCtx;

/* Ascending score, ties by lower index; selection reads from either end
   depending on strategy (momentum: highest, mean-reversion: lowest). */
static int cmp_scored(const void *a,const void *b){
  const Scored *x=a,*y=b;
  if(x->score<y->score) return -1;
  if(x->score>y->score) return 1;
  return (x->idx>y->idx)-(x->idx<y->idx);
}

static void skip(double *w,int n_assets){
  for(int j=0;j<n_assets;j++) w[j]=NAN; /* internal-engine skip signal */
}

static void strat_builtin(const QuantBar *bars,int i,int n_assets,
                          double cash,const double *pos,double equity,
                          void *ctx_,double *w){
  (void)cash;(void)pos;(void)equity;
  BuiltinCtx *ctx=ctx_;
  if(ctx->kind==QUANT_BUILTIN_EQUAL_WEIGHT){
    for(int j=0;j<n_assets;j++) w[j]=1.0/n_assets;
    return;
  }
  int lb=ctx->lookback;
  if(ctx->kind==QUANT_BUILTIN_MOMENTUM){
    if(i<lb){ skip(w,n_assets); return; }
    const QuantBar *now=&bars[(size_t)i*n_assets];
    const QuantBar *then=&bars[(size_t)(i-lb)*n_assets];
    for(int j=0;j<n_assets;j++)
      ctx->scored[j]=(Scored){now[j].close/then[j].close-1.0,j};
  }else{ /* MEAN_REVERSION: z of close i within last lb closes incl. i */
    if(i<lb-1){ skip(w,n_assets); return; }
    for(int j=0;j<n_assets;j++){
      double mean=0;
      for(int t=i-lb+1;t<=i;t++) mean+=bars[(size_t)t*n_assets+j].close;
      mean/=lb;
      double var=0;
      for(int t=i-lb+1;t<=i;t++){
        double d=bars[(size_t)t*n_assets+j].close-mean;
        var+=d*d;
      }
      double sd=sqrt(var/lb); /* population std */
      double last=bars[(size_t)i*n_assets+j].close;
      ctx->scored[j]=(Scored){sd>0?(last-mean)/sd:0.0,j};
    }
  }
  qsort(ctx->scored,(size_t)n_assets,sizeof(Scored),cmp_scored);
  for(int j=0;j<n_assets;j++) w[j]=0.0;
  /* Rank order: momentum takes from the top (end), mean-reversion from
     the bottom (start).  top_k>0: fixed count, fully invested.
     top_k<=0: sign filter (momentum score>0 / MR z<0); none passing
     leaves w all-zero = rebalance to cash. */
  int momentum=ctx->kind==QUANT_BUILTIN_MOMENTUM;
  if(ctx->top_k>0){
    int k=ctx->top_k<n_assets?ctx->top_k:n_assets;
    for(int t=0;t<k;t++){
      int idx=momentum?ctx->scored[n_assets-1-t].idx:ctx->scored[t].idx;
      w[idx]=1.0/k;
    }
  }else{
    int picked=0;
    for(int t=0;t<n_assets;t++){
      double s=ctx->scored[t].score;
      if(momentum?s>0:s<0){ w[ctx->scored[t].idx]=1.0; picked++; }
    }
    if(picked>0)
      for(int j=0;j<n_assets;j++) if(w[j]!=0.0) w[j]=1.0/picked;
  }
}

int quant_backtest_multi_builtin_closes(const double *closes,int n_bars,
                                        int n_assets,
                                        const QuantMultiConfig *cfg,
                                        QuantBuiltinStrategy kind,
                                        int lookback,int top_k,
                                        QuantMultiResult *out){
  if(!out) return -1;
  memset(out,0,sizeof(*out));
  if(!closes||!cfg||n_bars<=0||n_assets<=0) return -1;
  if(kind!=QUANT_BUILTIN_EQUAL_WEIGHT&&kind!=QUANT_BUILTIN_MOMENTUM&&
     kind!=QUANT_BUILTIN_MEAN_REVERSION) return -1;
  if(kind==QUANT_BUILTIN_MOMENTUM&&lookback<1) return -1;
  if(kind==QUANT_BUILTIN_MEAN_REVERSION&&lookback<2) return -1;
  QuantBar *bars=bars_from_closes(closes,n_bars,n_assets);
  if(!bars) return -2;
  BuiltinCtx ctx={kind,lookback,top_k,
                  malloc((size_t)n_assets*sizeof(Scored))};
  if(!ctx.scored){ free(bars); return -2; }
  QuantMultiConfig c=*cfg;
  if(c.rebalance_every<=0) c.rebalance_every=1;
  /* nan_row_skips=1: insufficient-history decisions skip, not error. */
  int rc=quant_backtest_multi_internal(bars,n_bars,n_assets,&c,
                                       strat_builtin,&ctx,out,1);
  free(ctx.scored);
  free(bars);
  return rc;
}
