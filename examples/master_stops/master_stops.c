/* master_stops -- cross-library showcase: libquant stop policies
 * dispatched by librl linear contextual Thompson sampling, drawn
 * with libplot.
 *
 * I built the ten stop rules first and backtested them on sector
 * ETFs: none improved expectancy. This example asks the follow-up
 * question honestly -- can a contextual bandit learn WHICH master's
 * stop fits the current regime, and beat every single master out of
 * sample? Five arms (one per school): tight (Kullamagi), ATR
 * (Dennis), box (Darvas), split (Minervini), time (PTJ). Each arm
 * is an RlLinTS posterior over reward R = trade return / initial
 * risk (2 x ATR20 / entry); at each breakout entry every arm
 * samples a score for the context and the argmax arm's stop policy
 * runs the trade. Only the chosen arm is updated at exit (bandit
 * feedback, selective labels).
 *
 * Data: synthetic regime-switching paths generated here (trend /
 * chop / bear segments, seeded splitmix64 + Box-Muller), so the
 * example is self-contained and bit-reproducible. Synthetic data
 * can only show the machinery works and how selection behaves when
 * regimes really differ; it is not evidence about real markets.
 * Entries: close above prior 20-day high, 20-bar cooldown, max
 * hold 60 bars, 5 bps cost per sell leg. First half of trades is
 * the online-learning warm-up; the reported comparison is the
 * second half (learning continues -- that is the method), against
 * each of the ten single masters and no stop on the same entries.
 *
 * Build: make        Run: ./master_stops [seed] [n_paths]
 * Writes master_stops.svg next to the binary. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "quant_stops.h"
#include "rl.h"
#include "plot.h"

#define NBARS 1500
#define MAXHOLD 60
#define COOLDOWN 20
#define COST 0.0005
#define D 5 /* context dim */

/* ---- deterministic RNG (splitmix64 + Box-Muller) ---- */
typedef struct { uint64_t s; double spare; int has_spare; } Rng;
static uint64_t rng_next(Rng *r) {
  uint64_t z = (r->s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
static double rng_unif(Rng *r) {
  return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}
static double rng_norm(Rng *r) {
  if (r->has_spare) { r->has_spare = 0; return r->spare; }
  double u, v, s;
  do { u = 2 * rng_unif(r) - 1; v = 2 * rng_unif(r) - 1; s = u * u + v * v; }
  while (s >= 1 || s == 0);
  double m = sqrt(-2 * log(s) / s);
  r->spare = v * m; r->has_spare = 1;
  return u * m;
}

/* ---- synthetic regimes: 0 trend, 1 chop, 2 bear ---- */
static void gen_path(Rng *rng, QuantBar *bars, int *regime) {
  double price = 100.0;
  int t = 0;
  while (t < NBARS) {
    int reg = (int)(rng_unif(rng) * 3);
    int len = 120 + (int)(rng_unif(rng) * 180);
    double mu = reg == 0 ? 0.0012 : reg == 2 ? -0.0010 : 0.0;
    double sig = reg == 1 ? 0.016 : 0.011;
    for (int i = 0; i < len && t < NBARS; i++, t++) {
      double open = price;
      double close = open * exp(mu - 0.5 * sig * sig + sig * rng_norm(rng));
      if (reg == 1) close = open + (100.0 - open) * 0.02
                              + open * sig * rng_norm(rng) * 0.7;
      double hi = fmax(open, close) * (1 + 0.004 * fabs(rng_norm(rng)));
      double lo = fmin(open, close) * (1 - 0.004 * fabs(rng_norm(rng)));
      bars[t] = (QuantBar){open, hi, lo, close, 1e6};
      regime[t] = reg;
      price = close;
    }
  }
}

static double atr20(const QuantBar *b, int t) {
  double s = 0; int n = 0;
  for (int i = t - 19; i <= t; i++) {
    if (i < 1) continue;
    double tr = fmax(b[i].high - b[i].low,
                fmax(fabs(b[i].high - b[i-1].close),
                     fabs(b[i].low - b[i-1].close)));
    s += tr; n++;
  }
  return n ? s / n : 0;
}

/* Context at entry close t (bars[0..t] only), standardized-ish. */
static void context(const QuantBar *b, int t, double *x) {
  double atr = atr20(b, t), close = b[t].close;
  double ma = 0; for (int i = t - 49; i <= t; i++) ma += b[i].close;
  ma /= 50;
  double round_level = round(close / 10.0) * 10.0;
  x[0] = 1.0;
  x[1] = atr / close * 50.0 - 0.6;              /* vol regime */
  x[2] = (close / ma - 1.0) * 8.0;              /* trend strength */
  x[3] = atr > 0 ? (b[t].high - b[t].low) / atr - 1.0 : 0; /* entry bar */
  x[4] = (close - round_level) / close * 20.0;  /* Livermore feature */
  for (int i = 1; i < D; i++)
    x[i] = fmax(-2.5, fmin(2.5, x[i]));
}

/* Run one trade under a stop kind (-1 = no stop). Returns net
 * return (fraction of entry notional); *exit_bar set. */
static double run_trade(const QuantBar *bars, int entry, int kind,
                        int *exit_bar) {
  double entry_px = bars[entry].close;
  double remaining = 1.0, proceeds = 0.0;
  int last = entry + MAXHOLD < NBARS ? entry + MAXHOLD : NBARS - 1;
  QuantStopPolicy pol;
  QuantStopPosition pos = {entry, entry_px, 1.0};
  QuantStopAction act = {0, 0, 0, 0};
  if (kind >= 0) {
    if (quant_stop_init(&pol, (QuantStopKind)kind, bars, entry, NULL) != 0)
      kind = -1;
    else act = quant_stop_step(&pol, bars, entry, &pos);
  }
  *exit_bar = last;
  for (int t = entry + 1; t <= last && remaining > 1e-9; t++) {
    if (kind >= 0 && act.stop_price > 0) {
      double fill = quant_stop_fill_price(&bars[t], act.stop_price);
      if (fill > 0) {
        double frac = fmin(act.sell_fraction, remaining);
        proceeds += frac * fill * (1 - COST);
        remaining -= frac;
        pos.remaining = remaining;
        if (remaining <= 1e-9) { *exit_bar = t; break; }
      }
    }
    if (t == last) {
      proceeds += remaining * bars[t].close * (1 - COST);
      remaining = 0; *exit_bar = t; break;
    }
    if (kind >= 0) {
      act = quant_stop_step(&pol, bars, t, &pos);
      if (act.exit_now) {
        double frac = fmin(act.exit_fraction, remaining);
        proceeds += frac * bars[t].close * (1 - COST);
        remaining -= frac;
        pos.remaining = remaining;
        if (remaining <= 1e-9) { *exit_bar = t; break; }
        act.exit_now = 0;
      }
    }
  }
  if (remaining > 1e-9) /* safety: mark at last close */
    proceeds += remaining * bars[last].close * (1 - COST);
  return proceeds / entry_px - 1.0 - COST; /* entry cost */
}

/* ---- aggregation ---- */
#define NSTRAT (QUANT_STOP_COUNT + 2) /* 10 masters + thompson + nostop */
#define IDX_TS QUANT_STOP_COUNT
#define IDX_NONE (QUANT_STOP_COUNT + 1)
typedef struct { double sum_r, sum_ret; long n, wins; } Agg;

static const int ARM_KIND[5] = {QUANT_STOP_KULLAMAGI, QUANT_STOP_DENNIS,
  QUANT_STOP_DARVAS, QUANT_STOP_MINERVINI, QUANT_STOP_PTJ};
static const char *ARM_NAME[5] = {"tight", "atr", "box", "split", "time"};

int main(int argc, char **argv) {
  uint64_t seed = argc > 1 ? strtoull(argv[1], NULL, 10) : 42;
  int n_paths = argc > 2 ? atoi(argv[2]) : 40;
  if (n_paths < 1) n_paths = 1;

  /* Pass 1: count entries to split warm-up / OOS halves. */
  QuantBar *bars = malloc(sizeof(QuantBar) * NBARS);
  int *regime = malloc(sizeof(int) * NBARS);
  long total_entries = 0;
  for (int p = 0; p < n_paths; p++) {
    Rng rng = {seed + 1000003ULL * (uint64_t)p, 0, 0};
    gen_path(&rng, bars, regime);
    int cool = 0;
    for (int t = 50; t < NBARS - 1; t++) {
      if (cool > 0) { cool--; continue; }
      double hi = 0;
      for (int i = t - 20; i < t; i++) hi = fmax(hi, bars[i].high);
      if (bars[t].close > hi) { total_entries++; cool = COOLDOWN; }
    }
  }
  long half = total_entries / 2;

  RlLinTS *arms[5];
  for (int a = 0; a < 5; a++) {
    RlLinTSConfig cfg = rl_lints_config_default(D);
    cfg.gamma = 0.995; cfg.v = 1.0; cfg.lambda = 1.0;
    cfg.seed = seed + 77ULL * (uint64_t)(a + 1);
    arms[a] = rl_lints_create(&cfg);
    if (!arms[a]) { fprintf(stderr, "lints create failed\n"); return 1; }
  }

  Agg agg[NSTRAT] = {{0}};
  long arm_pick_regime[3][5] = {{0}};
  long entry_idx = 0;
  /* cumulative mean R curves (OOS only), sampled per trade */
  double *curve_ts = NULL, *curve_none = NULL, *curve_best = NULL;
  long curve_cap = 0, curve_n = 0;
  double cum_ts = 0, cum_none = 0;
  double cum_master[QUANT_STOP_COUNT] = {0};

  for (int p = 0; p < n_paths; p++) {
    Rng rng = {seed + 1000003ULL * (uint64_t)p, 0, 0};
    gen_path(&rng, bars, regime);
    int cool = 0;
    for (int t = 50; t < NBARS - 1; t++) {
      if (cool > 0) { cool--; continue; }
      double hi = 0;
      for (int i = t - 20; i < t; i++) hi = fmax(hi, bars[i].high);
      if (!(bars[t].close > hi)) continue;
      cool = COOLDOWN;
      int oos = entry_idx >= half;
      double risk = 2.0 * atr20(bars, t) / bars[t].close;
      if (risk <= 0) { entry_idx++; continue; }
      double x[D]; context(bars, t, x);

      /* Thompson dispatch: sample every arm, argmax runs the trade. */
      int best_arm = 0; double best_score = -1e100;
      for (int a = 0; a < 5; a++) {
        double score = 0;
        rl_lints_decide(arms[a], x, -1e100, &score, NULL);
        if (score > best_score) { best_score = score; best_arm = a; }
      }
      int eb;
      double ret_ts = run_trade(bars, t, ARM_KIND[best_arm], &eb);
      rl_lints_update(arms[best_arm], x, ret_ts / risk);
      if (oos) arm_pick_regime[regime[t]][best_arm]++;

      double rets[NSTRAT];
      for (int k = 0; k < QUANT_STOP_COUNT; k++)
        rets[k] = run_trade(bars, t, k, &eb);
      rets[IDX_TS] = ret_ts;
      rets[IDX_NONE] = run_trade(bars, t, -1, &eb);

      if (oos) {
        for (int s = 0; s < NSTRAT; s++) {
          agg[s].sum_ret += rets[s];
          agg[s].sum_r += rets[s] / risk;
          agg[s].n++;
          if (rets[s] > 0) agg[s].wins++;
        }
        cum_ts += rets[IDX_TS] / risk;
        cum_none += rets[IDX_NONE] / risk;
        double best_cum = -1e100;
        for (int k = 0; k < QUANT_STOP_COUNT; k++) {
          cum_master[k] += rets[k] / risk;
          best_cum = fmax(best_cum, cum_master[k]);
        }
        if (curve_n == curve_cap) {
          curve_cap = curve_cap ? curve_cap * 2 : 1024;
          curve_ts = realloc(curve_ts, sizeof(double) * curve_cap);
          curve_none = realloc(curve_none, sizeof(double) * curve_cap);
          curve_best = realloc(curve_best, sizeof(double) * curve_cap);
        }
        curve_ts[curve_n] = cum_ts;
        curve_none[curve_n] = cum_none;
        curve_best[curve_n] = best_cum;
        curve_n++;
      }
      entry_idx++;
    }
  }

  printf("master_stops: %d synthetic paths x %d bars, %ld entries "
         "(warm-up %ld, OOS %ld)\n", n_paths, NBARS, total_entries,
         half, agg[IDX_TS].n);
  printf("%-12s %9s %9s %8s\n", "strategy", "mean_ret", "mean_R", "win%");
  int best_master = 0;
  for (int s = 0; s < NSTRAT; s++) {
    const char *name = s < QUANT_STOP_COUNT ? quant_stop_name(s)
                     : s == IDX_TS ? "THOMPSON" : "no-stop";
    printf("%-12s %+9.4f %+9.3f %7.1f%%\n", name,
           agg[s].sum_ret / agg[s].n, agg[s].sum_r / agg[s].n,
           100.0 * agg[s].wins / agg[s].n);
    if (s < QUANT_STOP_COUNT &&
        agg[s].sum_r > agg[best_master].sum_r) best_master = s;
  }
  printf("best single master OOS: %s (mean R %+.3f); thompson %+.3f; "
         "no-stop %+.3f\n", quant_stop_name(best_master),
         agg[best_master].sum_r / agg[best_master].n,
         agg[IDX_TS].sum_r / agg[IDX_TS].n,
         agg[IDX_NONE].sum_r / agg[IDX_NONE].n);
  const char *reg_name[3] = {"trend", "chop", "bear"};
  printf("arm picks by regime (OOS):\n%-8s", "");
  for (int a = 0; a < 5; a++) printf(" %7s", ARM_NAME[a]);
  printf("\n");
  for (int r = 0; r < 3; r++) {
    long tot = 0; for (int a = 0; a < 5; a++) tot += arm_pick_regime[r][a];
    printf("%-8s", reg_name[r]);
    for (int a = 0; a < 5; a++)
      printf(" %6.1f%%", tot ? 100.0 * arm_pick_regime[r][a] / tot : 0);
    printf("  (n=%ld)\n", tot);
  }

  /* ---- libplot SVG: curves / arm heatmap / mean R bars ---- */
  Plot *plot = plot_create(1100, 760,
      "Master stops: Thompson dispatch vs single masters (synthetic, OOS)");
  PlotPanel *pa = plot_add_panel(plot, 0, 0, 2, 2,
      "Cumulative R, OOS trades");
  double *xs = malloc(sizeof(double) * (curve_n ? curve_n : 1));
  for (long i = 0; i < curve_n; i++) xs[i] = (double)i;
  plot_line(pa, xs, curve_ts, (int)curve_n, "thompson", 0);
  plot_line(pa, xs, curve_best, (int)curve_n, "best master (ex post)", 2);
  plot_line(pa, xs, curve_none, (int)curve_n, "no stop", 4);
  plot_set_xlabel(pa, "OOS trade #");
  plot_set_ylabel(pa, "cumulative R");

  PlotPanel *pb = plot_add_panel(plot, 1, 0, 2, 2,
      "Arm selection share by regime (OOS)");
  double heat[3 * 5];
  for (int r = 0; r < 3; r++) {
    long tot = 0; for (int a = 0; a < 5; a++) tot += arm_pick_regime[r][a];
    for (int a = 0; a < 5; a++)
      heat[r * 5 + a] = tot ? (double)arm_pick_regime[r][a] / tot : 0;
  }
  plot_heatmap(pb, heat, 3, 5, reg_name, ARM_NAME);

  PlotPanel *pc = plot_add_panel(plot, 1, 1, 2, 2, "Mean R by strategy (OOS)");
  const char *labels[NSTRAT];
  double vals[NSTRAT];
  for (int s = 0; s < NSTRAT; s++) {
    labels[s] = s < QUANT_STOP_COUNT ? quant_stop_name(s)
              : s == IDX_TS ? "THOMPSON" : "no-stop";
    vals[s] = agg[s].sum_r / agg[s].n;
  }
  plot_diverging_bar(pc, labels, vals, NSTRAT);

  int rc = plot_save(plot, "master_stops.svg");
  printf("svg: %s\n", rc == 0 ? "master_stops.svg" : "FAILED");
  plot_free(plot);
  for (int a = 0; a < 5; a++) rl_lints_free(arms[a]);
  free(bars); free(regime); free(xs);
  free(curve_ts); free(curve_none); free(curve_best);
  return rc == 0 ? 0 : 1;
}
