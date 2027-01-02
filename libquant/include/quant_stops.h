#ifndef QUANT_STOPS_H
#define QUANT_STOPS_H
/* Stop-loss policies: ten classic trader rules as no-lookahead state
   machines (src/stop_policies.c).

   I backtested these on sector-ETF breakouts first (1,740 entries,
   2000-2026): none improved expectancy versus holding; tight stops
   whipsawed, wide stops were near-neutral insurance. They are in the
   library as risk-shape tools and research building blocks, not as
   evidence of edge. The rules were designed for single growth stocks;
   on diversified ETFs most pullbacks are noise.

   Protocol (no lookahead): at the close of bar t the policy reads
   bars[0..t] only and returns an action for bar t+1:
     stop_price    intraday stop for t+1 (0 = none)
     sell_fraction fraction of the ORIGINAL position sold if the stop
                   triggers (Minervini tranches, Kullamagi partial)
     exit_now      sell exit_fraction at close of t (time/close rules)
   Gap fills: if open[t+1] < stop_price the fill is open[t+1], else
   stop_price -- see quant_stop_fill_price(). */
#include "quant.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  QUANT_STOP_MINERVINI = 0, /* split: half -6%, half -10% */
  QUANT_STOP_KULLAMAGI,     /* entry-day low; day-4 sell 1/3, stop to
                               entry, rest exits below 10-day MA */
  QUANT_STOP_BRANDT,        /* three-day trailing: setup day, then
                               break of setup low exits */
  QUANT_STOP_RASCHKE,       /* pullback low (prior 5-day low) */
  QUANT_STOP_PTJ,           /* time stop: day 10 close <= entry exits */
  QUANT_STOP_KOVNER,        /* technical level: prior 20-day low */
  QUANT_STOP_DENNIS,        /* entry - 2 x ATR(20), fixed */
  QUANT_STOP_ONEIL,         /* fixed -8% from entry */
  QUANT_STOP_DARVAS,        /* box: -4% initial, ratchets up on new
                               closing highs (5-day low x 0.99) */
  QUANT_STOP_LIVERMORE,     /* key level: close below it exits */
  QUANT_STOP_COUNT
} QuantStopKind;

typedef struct {
  double stop_price;    /* for next bar intraday; 0 = none */
  double sell_fraction; /* of original position, if stop triggers */
  int    exit_now;      /* sell exit_fraction at this close */
  double exit_fraction;
} QuantStopAction;

typedef struct {
  int    entry_bar;
  double entry_price;
  double remaining;     /* fraction of original still held */
} QuantStopPosition;

/* Unified callback: bars[0..t] only, never t+1. */
typedef QuantStopAction (*QuantStopFn)(const QuantBar *bars, int t,
                                       const QuantStopPosition *pos,
                                       void *policy_state);

typedef struct {
  double pct1;       /* Minervini tranche 1 / O'Neil / Darvas initial */
  double pct2;       /* Minervini tranche 2 */
  double atr_mult;   /* Dennis */
  int    atr_period; /* Dennis */
  int    lookback;   /* Raschke/Kovner/Darvas window */
  int    time_days;  /* PTJ */
  int    ma_period;  /* Kullamagi trailing MA */
  double key_level;  /* Livermore; 0 = prior-20-day high at entry */
} QuantStopParams;

typedef struct {
  QuantStopKind kind;
  QuantStopParams p;
  double stop;          /* current stop level */
  double aux;           /* Brandt setup low / Livermore key / ATR */
  double high_day_low;  /* Brandt: low of highest-high day */
  double highest_high;  /* Brandt/Darvas tracking */
  double highest_close; /* Darvas */
  int    stage;         /* tranche/partial/setup state */
} QuantStopPolicy;

QuantStopParams quant_stop_params_default(QuantStopKind kind);
/* Initialise at entry close. Reads bars[0..entry_bar] only (ATR,
   prior lows/highs). Returns 0 ok, -1 bad args. */
int quant_stop_init(QuantStopPolicy *pol, QuantStopKind kind,
                    const QuantBar *bars, int entry_bar,
                    const QuantStopParams *params /* NULL = default */);
/* Advance one bar: call at close of each bar t > entry_bar (and at
   entry_bar for the initial action). */
QuantStopAction quant_stop_step(QuantStopPolicy *pol,
                                const QuantBar *bars, int t,
                                const QuantStopPosition *pos);
/* Callback adapter matching QuantStopFn (state = QuantStopPolicy*). */
QuantStopAction quant_stop_callback(const QuantBar *bars, int t,
                                    const QuantStopPosition *pos,
                                    void *policy_state);
/* Fill price if next bar triggers stop_price, else 0. Gap-through
   fills at the open. */
double quant_stop_fill_price(const QuantBar *next, double stop_price);
const char *quant_stop_name(QuantStopKind kind);

#ifdef __cplusplus
}
#endif
#endif
