/* Standalone tests for the libquant algo module (quant_algo.h).
   Build: gcc -O3 -Wall -Wextra -Iinclude tests/test_algo.c \
              src/algo.c src/options.c src/metrics.c -lm -o /tmp/test_algo */
#include "quant_algo.h"
#include <stdio.h>
#include <math.h>

static int fails = 0, total = 0;
#define CHECK(name, cond) do { total++; \
  printf("%-52s %s\n", name, (cond) ? "PASS" : "FAIL"); \
  if (!(cond)) fails++; } while (0)
static int close_to(double a, double b, double tol) { return fabs(a - b) <= tol; }
static double sum(const double *x, int n) {
  double s = 0; for (int i = 0; i < n; i++) s += x[i]; return s;
}

int main(void) {
  double out[16];

  /* ---- TWAP / VWAP / POV ---- */
  CHECK("TWAP rc", quant_twap_schedule(1000.0, 4, out) == 0);
  CHECK("TWAP equal slices 250", close_to(out[0], 250, 1e-12) &&
        close_to(out[3], 250, 1e-12));
  CHECK("TWAP sum == total", close_to(sum(out, 4), 1000.0, 1e-9));
  quant_twap_schedule(-999.0, 7, out);
  CHECK("TWAP negative sum exact", close_to(sum(out, 7), -999.0, 1e-9));

  double profile[4] = {0.1, 0.2, 0.3, 0.4};
  CHECK("VWAP rc", quant_vwap_schedule(1000.0, profile, 4, out) == 0);
  CHECK("VWAP follows profile 100/200/300/400",
        close_to(out[0], 100, 1e-9) && close_to(out[1], 200, 1e-9) &&
        close_to(out[2], 300, 1e-9) && close_to(out[3], 400, 1e-9));
  CHECK("VWAP sum == total", close_to(sum(out, 4), 1000.0, 1e-9));
  double bad_profile[3] = {0.5, -0.1, 0.6};
  CHECK("VWAP negative profile rejected",
        quant_vwap_schedule(100.0, bad_profile, 3, out) == -1);

  double mkt_vol[4] = {10000, 10000, 10000, 10000};
  double unfilled = -1;
  CHECK("POV rc filled",
        quant_pov_schedule(2500.0, mkt_vol, 4, 0.10, out, &unfilled) == 0);
  CHECK("POV slices 1000/1000/500/0",
        close_to(out[0], 1000, 1e-9) && close_to(out[1], 1000, 1e-9) &&
        close_to(out[2], 500, 1e-9) && close_to(out[3], 0, 1e-12));
  CHECK("POV unfilled == 0", close_to(unfilled, 0, 1e-12));
  CHECK("POV cap binds -> rc 1, unfilled 6000",
        quant_pov_schedule(10000.0, mkt_vol, 4, 0.10, out, &unfilled) == 1 &&
        close_to(unfilled, 6000, 1e-9) && close_to(sum(out, 4), 4000, 1e-9));

  /* ---- Almgren-Chriss ---- */
  double sched[10], ecost, var;
  /* lambda = 0 -> TWAP; E = 0.5*gamma*X^2 + eta*X^2/T, Var = sigma^2 X^2 T/3
     X=10000,T=5,gamma=2e-6,eta=1e-5,sigma=0.5:
     E = 100 + 200 = 300, Var = 0.25*1e8*5/3 = 4.16667e7 */
  CHECK("AC lambda=0 rc",
        quant_almgren_chriss(10000, 5, 5, 0.5, 1e-5, 2e-6, 0.0,
                             sched, &ecost, &var) == 0);
  int twap = 1;
  for (int i = 0; i < 5; i++) if (!close_to(sched[i], 2000, 1e-9)) twap = 0;
  CHECK("AC lambda=0 is TWAP", twap);
  CHECK("AC lambda=0 E[cost]=300", close_to(ecost, 300.0, 1e-6));
  printf("  AC TWAP E=%.6f Var=%.4f\n", ecost, var);
  CHECK("AC lambda=0 Var=sigma^2 X^2 T/3",
        close_to(var, 0.25 * 1e8 * 5.0 / 3.0, 1.0));

  /* Nonzero lambda: hand trajectory x(t)=X sinh(k(T-t))/sinh(kT),
     k = sqrt(lambda sigma^2/eta) = sqrt(1e-4*0.25/1e-4) = 0.5 */
  double X = 10000, T = 5, sigma = 0.5, eta = 1e-4, gam = 2e-6, lam = 1e-4;
  int N = 10;
  quant_almgren_chriss(X, T, N, sigma, eta, gam, lam, sched, &ecost, &var);
  double kappa = sqrt(lam * sigma * sigma / eta), tau = T / N;
  int traj = 1;
  for (int k = 0; k < N; k++) {
    double x_prev = X * sinh(kappa * (T - k * tau)) / sinh(kappa * T);
    double x_cur  = X * sinh(kappa * (T - (k + 1) * tau)) / sinh(kappa * T);
    if (!close_to(sched[k], x_prev - x_cur, 1e-6)) traj = 0;
  }
  CHECK("AC trajectory matches sinh formula", traj);
  CHECK("AC schedule sums to X", close_to(sum(sched, N), X, 1e-6));
  CHECK("AC front-loaded (first > TWAP > last)",
        sched[0] > X / N && X / N > sched[N - 1]);
  int mono = 1;
  for (int k = 1; k < N; k++) if (!(sched[k] < sched[k - 1])) mono = 0;
  CHECK("AC slices strictly decreasing", mono);
  printf("  AC k=%.3f first=%.2f last=%.2f E=%.4f Var=%.4f\n",
         kappa, sched[0], sched[N - 1], ecost, var);

  /* E/Var vs independent Simpson integration of eta*v^2, sigma^2*x^2 */
  {
    int M = 20000; double h = T / M, int_x2 = 0, int_v2 = 0;
    for (int i = 0; i <= M; i++) {
      double t = i * h, w = (i == 0 || i == M) ? 1 : (i % 2 ? 4 : 2);
      double x = X * sinh(kappa * (T - t)) / sinh(kappa * T);
      double v = X * kappa * cosh(kappa * (T - t)) / sinh(kappa * T);
      int_x2 += w * x * x; int_v2 += w * v * v;
    }
    int_x2 *= h / 3; int_v2 *= h / 3;
    double e_num = 0.5 * gam * X * X + eta * int_v2;
    double v_num = sigma * sigma * int_x2;
    CHECK("AC E[cost] matches numerical integral",
          close_to(ecost, e_num, 1e-6 * e_num));
    CHECK("AC Var matches numerical integral",
          close_to(var, v_num, 1e-6 * v_num));
  }

  /* Risk aversion trade-off: more lambda -> less variance, more cost */
  double e_lo, v_lo, e_hi, v_hi, s_tmp[10];
  quant_almgren_chriss(X, T, N, sigma, eta, gam, 1e-6, s_tmp, &e_lo, &v_lo);
  quant_almgren_chriss(X, T, N, sigma, eta, gam, 1e-3, s_tmp, &e_hi, &v_hi);
  CHECK("AC higher lambda: Var down, E[cost] up",
        v_hi < v_lo && e_hi > e_lo);
  /* Extreme kappa*T must not overflow */
  quant_almgren_chriss(X, T, N, sigma, eta, gam, 1.0, s_tmp, &e_hi, &v_hi);
  CHECK("AC huge lambda finite, sums to X",
        isfinite(e_hi) && isfinite(v_hi) &&
        close_to(sum(s_tmp, N), X, 1e-6));
  CHECK("AC invalid eta rejected",
        quant_almgren_chriss(X, T, N, sigma, 0.0, gam, lam,
                             s_tmp, NULL, NULL) == -1);

  /* ---- market impact ---- */
  /* coef=1, sigma=2%, notional/ADV=1% -> 1*0.02*0.1 = 0.002 (20 bps) */
  double imp = quant_impact_sqrt(1e6, 1e8, 0.02, 1.0);
  CHECK("impact sqrt = 20bps hand value", close_to(imp, 0.002, 1e-15));
  CHECK("impact sqrt: 4x notional -> 2x impact",
        close_to(quant_impact_sqrt(4e6, 1e8, 0.02, 1.0), 2 * imp, 1e-15));
  CHECK("impact linear hand value 0.0002",
        close_to(quant_impact_linear(1e6, 1e8, 0.02, 1.0), 0.0002, 1e-15));
  CHECK("impact invalid ADV -> NaN", isnan(quant_impact_sqrt(1e6, 0, 0.02, 1)));

  /* ---- order book ---- */
  double mp = quant_microprice(100, 101, 300, 100);
  CHECK("microprice heavy bid = 100.75", close_to(mp, 100.75, 1e-12));
  CHECK("microprice inside [bid,ask], toward heavy side",
        mp > 100.5 && mp < 101 &&
        close_to(quant_microprice(100, 101, 100, 300), 100.25, 1e-12));
  CHECK("microprice equal qty = mid, empty book = mid",
        close_to(quant_microprice(100, 101, 50, 50), 100.5, 1e-12) &&
        close_to(quant_microprice(100, 101, 0, 0), 100.5, 1e-12));
  CHECK("book imbalance 300/100 = 0.5",
        close_to(quant_book_imbalance(300, 100), 0.5, 1e-12) &&
        close_to(quant_book_imbalance(0, 0), 0.0, 1e-12));

  /* OFI: prev bid 100x500, ask 101x400 */
  CHECK("OFI bid queue grows -> +300",
        close_to(quant_ofi(100, 500, 101, 400, 100, 800, 101, 400), 300, 1e-12));
  CHECK("OFI ask queue grows -> -500",
        close_to(quant_ofi(100, 500, 101, 400, 100, 500, 101, 900), -500, 1e-12));
  CHECK("OFI bid price up -> +new qty 300",
        close_to(quant_ofi(100, 500, 101, 400, 100.5, 300, 101, 400), 300, 1e-12));
  CHECK("OFI ask price up -> +prev ask qty 400",
        close_to(quant_ofi(100, 500, 101, 400, 100, 500, 101.5, 200), 400, 1e-12));
  CHECK("OFI bid price down -> -prev bid qty 500",
        close_to(quant_ofi(100, 500, 101, 400, 99.5, 700, 101, 400), -500, 1e-12));
  CHECK("OFI unchanged book -> 0",
        close_to(quant_ofi(100, 500, 101, 400, 100, 500, 101, 400), 0, 1e-12));

  CHECK("queue wait 1000 ahead @250/t = 4",
        close_to(quant_queue_position(1000, 250), 4.0, 1e-12));
  CHECK("queue wait zero ahead = 0, zero rate = inf",
        quant_queue_position(0, 250) == 0.0 &&
        isinf(quant_queue_position(1000, 0)));

  /* ---- Avellaneda-Stoikov ---- */
  /* r = 100 - 10*0.1*2^2*0.5 = 98 */
  CHECK("AS reservation long q=10 -> 98",
        close_to(quant_as_reservation_price(100, 10, 0.1, 2, 0.5), 98, 1e-12));
  CHECK("AS reservation short q=-10 -> 102, flat -> mid",
        close_to(quant_as_reservation_price(100, -10, 0.1, 2, 0.5), 102, 1e-12) &&
        close_to(quant_as_reservation_price(100, 0, 0.1, 2, 0.5), 100, 1e-12));
  /* delta = 0.1*4*0.5 + (2/0.1) ln(1+0.1/1.5) = 0.2 + 1.29077 = 1.49077 */
  double spread = quant_as_optimal_spread(0.1, 2, 0.5, 1.5);
  printf("  AS spread=%.8f\n", spread);
  CHECK("AS spread matches formula 1.49077042",
        close_to(spread, 0.2 + 20.0 * log(1.0 + 0.1 / 1.5), 1e-12) &&
        close_to(spread, 1.49077042, 1e-8));
  CHECK("AS spread increases with gamma",
        quant_as_optimal_spread(0.2, 2, 0.5, 1.5) > spread);
  CHECK("AS spread increases with sigma",
        quant_as_optimal_spread(0.1, 3, 0.5, 1.5) > spread);
  CHECK("AS spread decreases with kappa (flow sensitivity)",
        quant_as_optimal_spread(0.1, 2, 0.5, 3.0) < spread);
  CHECK("AS spread gamma=0 limit = 2/kappa",
        close_to(quant_as_optimal_spread(0.0, 2, 0.5, 1.5), 2.0 / 1.5, 1e-12));
  double qb, qa;
  CHECK("AS quotes rc", quant_as_quotes(100, 10, 0.1, 2, 0.5, 1.5,
                                        &qb, &qa) == 0);
  CHECK("AS quotes centred on r=98, width=spread",
        close_to(0.5 * (qb + qa), 98, 1e-12) &&
        close_to(qa - qb, spread, 1e-12) && qb < qa);

  /* ---- Kelly ---- */
  CHECK("Kelly binary p=0.6 b=1 -> 0.2",
        close_to(quant_kelly_binary(0.6, 1.0), 0.2, 1e-15));
  CHECK("Kelly binary p=0.6 b=2 -> 0.4",
        close_to(quant_kelly_binary(0.6, 2.0), 0.4, 1e-15));
  CHECK("Kelly binary no edge p=0.4 b=1 -> 0",
        quant_kelly_binary(0.4, 1.0) == 0.0);
  CHECK("Kelly gaussian mu=0.08 sigma=0.2 -> 2",
        close_to(quant_kelly_gaussian(0.08, 0.2), 2.0, 1e-12));
  CHECK("half-Kelly of 0.2 -> 0.1",
        close_to(quant_kelly_fractional(quant_kelly_binary(0.6, 1.0), 0.5),
                 0.1, 1e-15));
  {
    double mu[2] = {0.06, 0.03};
    double cov[4] = {0.04, 0.01, 0.01, 0.02};
    double f[2];
    /* Sigma^-1 mu by hand: det=7e-4, f=(0.0009, 0.0006)/7e-4 */
    CHECK("Kelly multi rc", quant_kelly_multi(mu, cov, 2, 1.0, f) == 0);
    printf("  Kelly multi f=[%.6f %.6f]\n", f[0], f[1]);
    CHECK("Kelly multi hand solution",
          close_to(f[0], 0.0009 / 0.0007, 1e-9) &&
          close_to(f[1], 0.0006 / 0.0007, 1e-9));
    quant_kelly_multi(mu, cov, 2, 0.5, f);
    CHECK("Kelly multi half fraction halves f",
          close_to(f[0], 0.5 * 0.0009 / 0.0007, 1e-9) &&
          close_to(f[1], 0.5 * 0.0006 / 0.0007, 1e-9));
    double cov_sing[4] = {1, 1, 1, 1};
    CHECK("Kelly multi singular cov rejected",
          quant_kelly_multi(mu, cov_sing, 2, 1.0, f) == -1);
  }

  /* ---- VaR / ES ---- */
  /* Normal known values: z95=1.644853626951, ES95=2.062712807507;
     z99=2.326347874041, ES99=2.665214220346 (mu=0, sigma=1) */
  double var95 = quant_var_parametric(0, 1, 0.95);
  double es95 = quant_es_parametric(0, 1, 0.95);
  printf("  param VaR95=%.9f ES95=%.9f\n", var95, es95);
  CHECK("VaR param 95 known value", close_to(var95, 1.644853626951, 1e-9));
  CHECK("ES param 95 known value", close_to(es95, 2.062712807507, 1e-9));
  CHECK("VaR param 99 known value",
        close_to(quant_var_parametric(0, 1, 0.99), 2.326347874041, 1e-9));
  CHECK("ES param 99 known value",
        close_to(quant_es_parametric(0, 1, 0.99), 2.665214220346, 1e-9));
  /* mu=1%, sigma=2%, alpha=99%: VaR=-0.01+0.02*z99, ES=-0.01+0.02*ES99 */
  CHECK("VaR/ES param with mu,sigma scaling",
        close_to(quant_var_parametric(0.01, 0.02, 0.99),
                 -0.01 + 0.02 * 2.326347874041, 1e-11) &&
        close_to(quant_es_parametric(0.01, 0.02, 0.99),
                 -0.01 + 0.02 * 2.665214220346, 1e-11));
  CHECK("ES >= VaR parametric", es95 >= var95 &&
        quant_es_parametric(0, 1, 0.99) >= quant_var_parametric(0, 1, 0.99));
  CHECK("VaR invalid alpha -> NaN", isnan(quant_var_parametric(0, 1, 1.0)));

  /* Historical hand calc: 20 returns with losses 0.01..0.20 (shuffled).
     VaR95 type-7: h=18.05 -> 0.19+0.05*0.01=0.1905; ES95: worst 1 = 0.20.
     VaR90: h=17.1 -> 0.181; ES90: mean(0.20,0.19)=0.195.
     ES92.5: m=1.5 -> (0.20+0.5*0.19)/1.5 = 0.196667. */
  double rets[20], rets_orig[20];
  for (int i = 0; i < 20; i++) rets[i] = -0.01 * ((i * 7) % 20 + 1);
  for (int i = 0; i < 20; i++) rets_orig[i] = rets[i];
  double hvar95 = quant_var_historical(rets, 20, 0.95);
  double hes95 = quant_es_historical(rets, 20, 0.95);
  printf("  hist VaR95=%.6f ES95=%.6f VaR90=%.6f ES90=%.6f\n",
         hvar95, hes95, quant_var_historical(rets, 20, 0.90),
         quant_es_historical(rets, 20, 0.90));
  CHECK("VaR hist 95 hand value 0.1905", close_to(hvar95, 0.1905, 1e-12));
  CHECK("ES hist 95 hand value 0.20", close_to(hes95, 0.20, 1e-12));
  CHECK("VaR hist 90 hand value 0.181",
        close_to(quant_var_historical(rets, 20, 0.90), 0.181, 1e-12));
  CHECK("ES hist 90 hand value 0.195",
        close_to(quant_es_historical(rets, 20, 0.90), 0.195, 1e-12));
  CHECK("ES hist fractional tail 0.196667",
        close_to(quant_es_historical(rets, 20, 0.925),
                 (0.20 + 0.5 * 0.19) / 1.5, 1e-12));
  CHECK("ES >= VaR historical", hes95 >= hvar95);
  int untouched = 1;
  for (int i = 0; i < 20; i++) if (rets[i] != rets_orig[i]) untouched = 0;
  CHECK("historical VaR/ES do not modify input", untouched);

  /* ---- portfolio Greeks ---- */
  {
    double pos[2] = {100.0, -50.0};
    QuantGreeks g[2] = {{0.5, 0.02, 10.0, -5.0, 3.0},
                        {0.3, 0.01, 8.0, -2.0, 1.0}};
    QuantGreeks agg;
    CHECK("portfolio Greeks rc", quant_portfolio_greeks(pos, g, 2, &agg) == 0);
    /* delta 50-15=35, gamma 2-0.5=1.5, vega 1000-400=600,
       theta -500+100=-400, rho 300-50=250 */
    printf("  agg Greeks d=%.2f g=%.2f v=%.2f th=%.2f rho=%.2f\n",
           agg.delta, agg.gamma, agg.vega, agg.theta, agg.rho);
    CHECK("portfolio Greeks hand sum",
          close_to(agg.delta, 35, 1e-12) && close_to(agg.gamma, 1.5, 1e-12) &&
          close_to(agg.vega, 600, 1e-9) && close_to(agg.theta, -400, 1e-9) &&
          close_to(agg.rho, 250, 1e-12));
    CHECK("portfolio Greeks n=0 -> zeros",
          quant_portfolio_greeks(NULL, NULL, 0, &agg) == 0 &&
          agg.delta == 0.0 && agg.vega == 0.0);
  }

  printf("%s (%d/%d checks passed)\n",
         fails == 0 ? "ALL PASS" : "FAILURES", total - fails, total);
  return fails == 0 ? 0 : 1;
}
