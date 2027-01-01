/* Multithreading tests: _mt entry points must be bitwise identical
   for any thread count (and to the sequential/default semantics).
   BS batch: fixed 1024-element blocks keep every element at the same
   vectoriser position.  MC: fixed 1024-pair blocks, per-block
   splitmix64 seeds, ordered merge.  Sweep/walk-forward: independent
   per-param backtests, rows written by index. */
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int fails = 0;
#define CHECK(name, cond) do { \
  printf("%-56s %s\n", name, (cond) ? "PASS" : "FAIL"); \
  if (!(cond)) fails++; } while (0)

static int dbl_bitwise(double a, double b) { return memcmp(&a, &b, 8) == 0; }

/* deterministic pseudo-random in (0,1) */
static unsigned long long rng_state = 88172645463325252ULL;
static double rnd(void) {
  rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return (rng_state >> 11) * (1.0 / 9007199254740992.0);
}

static void test_bs(void) {
  /* odd n, well above the 4096 threading threshold, not a multiple
     of the 1024 block size or any vector width */
  int n = 100003;
  double *K = malloc(n * sizeof(double));
  double *a = malloc(n * sizeof(double));
  double *b = malloc(n * sizeof(double));
  double *c = malloc(n * sizeof(double));
  for (int i = 0; i < n; i++) K[i] = 50.0 + 100.0 * i / (n - 1);
  for (int is_call = 0; is_call <= 1; is_call++) {
    quant_bs_batch_strikes_mt(K, n, 100, 1.0, 0.03, 0.01, 0.2, is_call, a, 1);
    quant_bs_batch_strikes_mt(K, n, 100, 1.0, 0.03, 0.01, 0.2, is_call, b, 4);
    quant_bs_batch_strikes(K, n, 100, 1.0, 0.03, 0.01, 0.2, is_call, c);
    CHECK(is_call ? "BS strikes mt 1 vs 4 vs default bitwise (call)"
                  : "BS strikes mt 1 vs 4 vs default bitwise (put)",
          memcmp(a, b, n * sizeof(double)) == 0 &&
          memcmp(a, c, n * sizeof(double)) == 0);
  }
  /* boundary branches, large n */
  quant_bs_batch_strikes_mt(K, n, 100, 0.0, 0.03, 0.01, 0.2, 1, a, 1);
  quant_bs_batch_strikes_mt(K, n, 100, 0.0, 0.03, 0.01, 0.2, 1, b, 4);
  CHECK("BS strikes T=0 mt 1 vs 4 bitwise",
        memcmp(a, b, n * sizeof(double)) == 0);
  quant_bs_batch_strikes_mt(K, n, 100, 1.0, 0.03, 0.01, 0.0, 0, a, 1);
  quant_bs_batch_strikes_mt(K, n, 100, 1.0, 0.03, 0.01, 0.0, 0, b, 4);
  CHECK("BS strikes sigma=0 mt 1 vs 4 bitwise",
        memcmp(a, b, n * sizeof(double)) == 0);
  /* per-element arrays, mixed boundaries */
  double *S = malloc(n * sizeof(double)), *T = malloc(n * sizeof(double));
  double *r = malloc(n * sizeof(double)), *q = malloc(n * sizeof(double));
  double *sg = malloc(n * sizeof(double));
  int *ic = malloc(n * sizeof(int));
  for (int i = 0; i < n; i++) {
    S[i] = 80.0 + 40.0 * rnd(); T[i] = (i % 11 == 0) ? 0.0 : 0.05 + rnd();
    r[i] = 0.03; q[i] = 0.01;
    sg[i] = (i % 13 == 0) ? 0.0 : 0.1 + 0.3 * rnd();
    ic[i] = i & 1;
  }
  quant_bs_batch_arrays_mt(S, K, T, r, q, sg, ic, a, n, 1);
  quant_bs_batch_arrays_mt(S, K, T, r, q, sg, ic, b, n, 4);
  quant_bs_batch_arrays(S, K, T, r, q, sg, ic, c, n);
  CHECK("BS arrays mt 1 vs 4 vs default bitwise",
        memcmp(a, b, n * sizeof(double)) == 0 &&
        memcmp(a, c, n * sizeof(double)) == 0);
  /* below threshold: n_threads=4 must still give the serial result */
  quant_bs_batch_strikes_mt(K, 100, 100, 1.0, 0.03, 0.01, 0.2, 1, a, 1);
  quant_bs_batch_strikes_mt(K, 100, 100, 1.0, 0.03, 0.01, 0.2, 1, b, 4);
  CHECK("BS strikes small n mt 1 vs 4 bitwise",
        memcmp(a, b, 100 * sizeof(double)) == 0);
  free(K); free(a); free(b); free(c);
  free(S); free(T); free(r); free(q); free(sg); free(ic);
}

static void test_mc(void) {
  /* n_pairs not a multiple of the 1024-pair block */
  double se1, se4, se0;
  double p1 = quant_asian_arithmetic_mc_mt(100, 100, 1.0, 0.03, 0.01, 0.2,
                                           1, 50000, 50, 42, &se1, 1);
  double p4 = quant_asian_arithmetic_mc_mt(100, 100, 1.0, 0.03, 0.01, 0.2,
                                           1, 50000, 50, 42, &se4, 4);
  double p0 = quant_asian_arithmetic_mc(100, 100, 1.0, 0.03, 0.01, 0.2,
                                        1, 50000, 50, 42, &se0);
  printf("  asian mc price=%.10f stderr=%.10f\n", p1, se1);
  CHECK("asian MC mt 1 vs 4 vs default bitwise (price+stderr)",
        dbl_bitwise(p1, p4) && dbl_bitwise(p1, p0) &&
        dbl_bitwise(se1, se4) && dbl_bitwise(se1, se0));
  double h1 = quant_heston_call_mc_mt(100, 100, 1.0, 0.03, 0.01, 0.04, 2.0,
                                      0.04, 0.3, -0.7, 40000, 50, 42, &se1, 1);
  double h4 = quant_heston_call_mc_mt(100, 100, 1.0, 0.03, 0.01, 0.04, 2.0,
                                      0.04, 0.3, -0.7, 40000, 50, 42, &se4, 4);
  double h0 = quant_heston_call_mc(100, 100, 1.0, 0.03, 0.01, 0.04, 2.0,
                                   0.04, 0.3, -0.7, 40000, 50, 42, &se0);
  printf("  heston mc price=%.10f stderr=%.10f\n", h1, se1);
  CHECK("heston MC mt 1 vs 4 vs default bitwise (price+stderr)",
        dbl_bitwise(h1, h4) && dbl_bitwise(h1, h0) &&
        dbl_bitwise(se1, se4) && dbl_bitwise(se1, se0));
  /* small run (single block) still consistent */
  double s1 = quant_asian_arithmetic_mc_mt(100, 90, 0.5, 0.03, 0.0, 0.25,
                                           0, 2000, 20, 7, &se1, 1);
  double s4 = quant_asian_arithmetic_mc_mt(100, 90, 0.5, 0.03, 0.0, 0.25,
                                           0, 2000, 20, 7, &se4, 4);
  CHECK("asian MC small mt 1 vs 4 bitwise",
        dbl_bitwise(s1, s4) && dbl_bitwise(se1, se4));
}

/* Thread-safe momentum strategy: ctx is per-param and read-only,
   no shared mutable state. */
typedef struct { int lookback; } MomCtx;
static void strat_mom(const QuantBar *b, int i, int na, double cash,
                      const double *pos, double eq, void *ctx, double *w) {
  (void)cash; (void)pos; (void)eq;
  MomCtx *m = ctx;
  int lb = m->lookback < i ? m->lookback : i;
  int best = 0;
  double best_ret = -1e300;
  for (int j = 0; j < na; j++) {
    double ret = b[(size_t)i * na + j].close /
                 b[(size_t)(i - lb) * na + j].close - 1.0;
    /* a little real arithmetic so params differ in cost profile */
    double acc = 0.0;
    for (int k = 0; k < lb; k++)
      acc += b[(size_t)(i - k) * na + j].close;
    ret += 1e-12 * acc;
    if (ret > best_ret) { best_ret = ret; best = j; }
    w[j] = 0.0;
  }
  w[best] = 1.0;
}

static QuantBar *make_bars(int n, int na) {
  QuantBar *bars = malloc((size_t)n * na * sizeof(QuantBar));
  double px[8];
  for (int j = 0; j < na; j++) px[j] = 100.0 + 10.0 * j;
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < na; j++) {
      double drift = (i / 150 + j) % 3 == 0 ? 0.0015 : -0.0004;
      px[j] *= 1.0 + drift + (rnd() - 0.5) * 0.02;
      QuantBar *bar = &bars[(size_t)i * na + j];
      bar->open = bar->high = bar->low = bar->close = px[j];
      bar->volume = 10000.0;
    }
  }
  return bars;
}

static void test_sweep_wf(void) {
  int n = 900, na = 3, n_params = 8;
  QuantBar *bars = make_bars(n, na);
  QuantMultiConfig2 cfg;
  memset(&cfg, 0, sizeof cfg);
  cfg.initial_cash = 100000.0;
  cfg.cost_bps = 5.0;
  cfg.rebalance_every = 5;
  MomCtx ctxs_buf[8];
  void *ctxs[8];
  int lbs[8] = {5, 10, 20, 40, 60, 90, 120, 180};
  for (int p = 0; p < n_params; p++) {
    ctxs_buf[p].lookback = lbs[p];
    ctxs[p] = &ctxs_buf[p];
  }
  QuantSweepRow rows_seq[8], rows_1[8], rows_4[8], rows_0[8];
  int rc_seq = quant_param_sweep(bars, n, na, &cfg, strat_mom, ctxs,
                                 n_params, rows_seq);
  int rc_1 = quant_param_sweep_mt(bars, n, na, &cfg, strat_mom, ctxs,
                                  n_params, rows_1, 1);
  int rc_4 = quant_param_sweep_mt(bars, n, na, &cfg, strat_mom, ctxs,
                                  n_params, rows_4, 4);
  int rc_0 = quant_param_sweep_mt(bars, n, na, &cfg, strat_mom, ctxs,
                                  n_params, rows_0, 0);
  printf("  sweep sharpe[0]=%.10f final_equity[0]=%.6f\n",
         rows_seq[0].sharpe, rows_seq[0].final_equity);
  CHECK("param sweep mt 1/4/0 vs sequential bitwise",
        rc_seq == 0 && rc_1 == 0 && rc_4 == 0 && rc_0 == 0 &&
        memcmp(rows_seq, rows_1, sizeof rows_seq) == 0 &&
        memcmp(rows_seq, rows_4, sizeof rows_seq) == 0 &&
        memcmp(rows_seq, rows_0, sizeof rows_seq) == 0);
  CHECK("param sweep mt invalid arg",
        quant_param_sweep_mt(bars, n, na, &cfg, strat_mom, ctxs, 0,
                             rows_1, 4) == -1);

  QuantWalkForwardResult wf_seq, wf_1, wf_4;
  int rcw_seq = quant_walk_forward(bars, n, na, &cfg, strat_mom, ctxs,
                                   n_params, 400, 100, 100, &wf_seq);
  int rcw_1 = quant_walk_forward_mt(bars, n, na, &cfg, strat_mom, ctxs,
                                    n_params, 400, 100, 100, &wf_1, 1);
  int rcw_4 = quant_walk_forward_mt(bars, n, na, &cfg, strat_mom, ctxs,
                                    n_params, 400, 100, 100, &wf_4, 4);
  int ok = rcw_seq == 0 && rcw_1 == 0 && rcw_4 == 0 &&
           wf_seq.n_folds == wf_1.n_folds && wf_seq.n_folds == wf_4.n_folds &&
           wf_seq.oos_len == wf_4.oos_len;
  if (ok) {
    ok = memcmp(wf_seq.best_param, wf_4.best_param,
                wf_seq.n_folds * sizeof(int)) == 0 &&
         memcmp(wf_seq.best_param, wf_1.best_param,
                wf_seq.n_folds * sizeof(int)) == 0 &&
         memcmp(wf_seq.train_sharpe, wf_4.train_sharpe,
                wf_seq.n_folds * sizeof(double)) == 0 &&
         memcmp(wf_seq.test_sharpe, wf_4.test_sharpe,
                wf_seq.n_folds * sizeof(double)) == 0 &&
         memcmp(wf_seq.oos_equity, wf_4.oos_equity,
                wf_seq.oos_len * sizeof(double)) == 0 &&
         memcmp(wf_seq.oos_equity, wf_1.oos_equity,
                wf_seq.oos_len * sizeof(double)) == 0 &&
         dbl_bitwise(wf_seq.oos_sharpe, wf_4.oos_sharpe) &&
         dbl_bitwise(wf_seq.oos_ann_return, wf_4.oos_ann_return) &&
         dbl_bitwise(wf_seq.oos_max_drawdown, wf_4.oos_max_drawdown) &&
         dbl_bitwise(wf_seq.deflated_sharpe, wf_4.deflated_sharpe);
  }
  printf("  walk-forward folds=%d oos_sharpe=%.10f best[0]=%d\n",
         wf_seq.n_folds, wf_seq.oos_sharpe,
         wf_seq.n_folds ? wf_seq.best_param[0] : -1);
  CHECK("walk-forward mt 1/4 vs sequential bitwise", ok);
  quant_walk_forward_free(&wf_seq);
  quant_walk_forward_free(&wf_1);
  quant_walk_forward_free(&wf_4);
  free(bars);
}

int main(void) {
  test_bs();
  test_mc();
  test_sweep_wf();
  printf("%s (%d failures)\n", fails ? "FAILURES" : "ALL PASS", fails);
  return fails ? 1 : 0;
}
