/* Ten classic stop-loss rules as no-lookahead state machines.
   See quant_stops.h for the protocol and the honest backtest summary:
   on sector ETFs none of these improved expectancy; they buy tail
   shape. Adaptations (Raschke pullback low, Darvas box, Livermore
   key level, Kovner prior low) follow the research report. */
#include "quant_stops.h"
#include <string.h>

static QuantStopAction act(double stop, double frac) {
  QuantStopAction a; a.stop_price = stop; a.sell_fraction = frac;
  a.exit_now = 0; a.exit_fraction = 0.0; return a;
}
static double min_low(const QuantBar *b, int lo, int hi) {
  double m = b[lo].low;
  for (int i = lo + 1; i <= hi; i++) if (b[i].low < m) m = b[i].low;
  return m;
}
static double max_high(const QuantBar *b, int lo, int hi) {
  double m = b[lo].high;
  for (int i = lo + 1; i <= hi; i++) if (b[i].high > m) m = b[i].high;
  return m;
}
static double atr(const QuantBar *b, int t, int period) {
  if (t < 1) return 0.0;
  int lo = t - period + 1; if (lo < 1) lo = 1;
  double s = 0.0; int n = 0;
  for (int i = lo; i <= t; i++) {
    double tr = b[i].high - b[i].low;
    double d1 = b[i].high - b[i-1].close; if (d1 < 0) d1 = -d1;
    double d2 = b[i].low - b[i-1].close;  if (d2 < 0) d2 = -d2;
    if (d1 > tr) tr = d1;
    if (d2 > tr) tr = d2;
    s += tr; n++;
  }
  return n ? s / n : 0.0;
}

QuantStopParams quant_stop_params_default(QuantStopKind kind) {
  QuantStopParams p; memset(&p, 0, sizeof p);
  p.pct1 = 0.06; p.pct2 = 0.10; p.atr_mult = 2.0; p.atr_period = 20;
  p.lookback = 20; p.time_days = 10; p.ma_period = 10; p.key_level = 0.0;
  if (kind == QUANT_STOP_ONEIL) p.pct1 = 0.08;
  if (kind == QUANT_STOP_DARVAS) { p.pct1 = 0.04; p.lookback = 5; }
  if (kind == QUANT_STOP_RASCHKE) p.lookback = 5;
  return p;
}

int quant_stop_init(QuantStopPolicy *pol, QuantStopKind kind,
                    const QuantBar *bars, int entry_bar,
                    const QuantStopParams *params) {
  if (!pol || !bars || entry_bar < 0 || kind < 0 || kind >= QUANT_STOP_COUNT)
    return -1;
  memset(pol, 0, sizeof *pol);
  pol->kind = kind;
  pol->p = params ? *params : quant_stop_params_default(kind);
  double entry = bars[entry_bar].close;
  int lb = pol->p.lookback > 0 ? pol->p.lookback : 20;
  int lo = entry_bar - lb; if (lo < 0) lo = 0;
  switch (kind) {
    case QUANT_STOP_MINERVINI: pol->stop = entry * (1.0 - pol->p.pct1); break;
    case QUANT_STOP_KULLAMAGI: pol->stop = bars[entry_bar].low; break;
    case QUANT_STOP_BRANDT:
      pol->highest_high = bars[entry_bar].high;
      pol->high_day_low = bars[entry_bar].low; break;
    case QUANT_STOP_RASCHKE:
    case QUANT_STOP_KOVNER:
      pol->stop = (entry_bar > 0) ? min_low(bars, lo, entry_bar - 1)
                                  : bars[entry_bar].low;
      break;
    case QUANT_STOP_PTJ: break;
    case QUANT_STOP_DENNIS:
      pol->aux = atr(bars, entry_bar, pol->p.atr_period);
      pol->stop = entry - pol->p.atr_mult * pol->aux; break;
    case QUANT_STOP_ONEIL:
    case QUANT_STOP_DARVAS:
      pol->stop = entry * (1.0 - pol->p.pct1);
      pol->highest_close = entry; break;
    case QUANT_STOP_LIVERMORE:
      pol->aux = pol->p.key_level > 0.0 ? pol->p.key_level
                 : (entry_bar > 0 ? max_high(bars, lo, entry_bar - 1)
                                  : entry);
      break;
    default: return -1;
  }
  return 0;
}

QuantStopAction quant_stop_step(QuantStopPolicy *pol,
                                const QuantBar *bars, int t,
                                const QuantStopPosition *pos) {
  if (!pol || !bars || !pos || t < pos->entry_bar) return act(0, 0);
  int held = t - pos->entry_bar;
  switch (pol->kind) {
    case QUANT_STOP_MINERVINI:
      /* first half at -pct1; after that fill remaining is 0.5 */
      if (pos->remaining <= 0.5 + 1e-9)
        return act(pos->entry_price * (1.0 - pol->p.pct2), 0.5);
      return act(pol->stop, 0.5);
    case QUANT_STOP_KULLAMAGI: {
      if (held >= 4 && pol->stage == 0) {
        pol->stage = 1; pol->stop = pos->entry_price;
        QuantStopAction a = act(pol->stop, 2.0/3.0);
        a.exit_now = 1; a.exit_fraction = 1.0/3.0; return a;
      }
      if (pol->stage == 1 && t >= pol->p.ma_period - 1) {
        double s = 0.0;
        for (int i = t - pol->p.ma_period + 1; i <= t; i++) s += bars[i].close;
        if (bars[t].close < s / pol->p.ma_period) {
          QuantStopAction a = act(0, 0);
          a.exit_now = 1; a.exit_fraction = pos->remaining; return a;
        }
        return act(pol->stop, pos->remaining);
      }
      return act(pol->stop, 1.0);
    }
    case QUANT_STOP_BRANDT: {
      if (bars[t].high > pol->highest_high) {
        pol->highest_high = bars[t].high;
        pol->high_day_low = bars[t].low;
        pol->stage = 0; /* new high resets setup */
        return act(0, 0);
      }
      if (pol->stage == 1) return act(pol->aux, 1.0); /* setup low */
      if (held > 0 && bars[t].close < pol->high_day_low) {
        pol->stage = 1; pol->aux = bars[t].low;
        return act(pol->aux, 1.0);
      }
      return act(0, 0);
    }
    case QUANT_STOP_PTJ:
      if (held >= pol->p.time_days && bars[t].close <= pos->entry_price) {
        QuantStopAction a = act(0, 0);
        a.exit_now = 1; a.exit_fraction = pos->remaining; return a;
      }
      return act(0, 0);
    case QUANT_STOP_DARVAS:
      if (bars[t].close > pol->highest_close) {
        pol->highest_close = bars[t].close;
        int lo = t - pol->p.lookback + 1; if (lo < 0) lo = 0;
        double cand = min_low(bars, lo, t) * 0.99;
        if (cand > pol->stop) pol->stop = cand;
      }
      return act(pol->stop, 1.0);
    case QUANT_STOP_LIVERMORE:
      if (held > 0 && bars[t].close < pol->aux) {
        QuantStopAction a = act(0, 0);
        a.exit_now = 1; a.exit_fraction = pos->remaining; return a;
      }
      return act(0, 0);
    default: /* Raschke, Kovner, Dennis, O'Neil: fixed stop */
      return act(pol->stop, 1.0);
  }
}

QuantStopAction quant_stop_callback(const QuantBar *bars, int t,
                                    const QuantStopPosition *pos,
                                    void *policy_state) {
  return quant_stop_step((QuantStopPolicy *)policy_state, bars, t, pos);
}

double quant_stop_fill_price(const QuantBar *next, double stop_price) {
  if (!next || stop_price <= 0.0) return 0.0;
  if (next->low > stop_price) return 0.0;
  return next->open < stop_price ? next->open : stop_price;
}

const char *quant_stop_name(QuantStopKind kind) {
  static const char *names[QUANT_STOP_COUNT] = {
    "minervini", "kullamagi", "brandt", "raschke", "ptj",
    "kovner", "dennis", "oneil", "darvas", "livermore"
  };
  return (kind >= 0 && kind < QUANT_STOP_COUNT) ? names[kind] : "unknown";
}
