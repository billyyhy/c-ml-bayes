/* Standalone tests for options2. Build:
   gcc -O3 -Wall -Wextra -Iinclude tests/test_options2.c \
       src/options2.c src/options.c -lm -o /tmp/test_options2 */
#include "quant.h"
#include "quant_options2.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int n_fail = 0;
static void check(const char *name, int cond, const char *detail) {
  printf("%s %s %s\n", cond ? "PASS" : "FAIL", name, detail);
  if (!cond) n_fail++;
}

int main(void) {
  char buf[256];
  const double S = 100.0, K = 100.0, T = 1.0, r = 0.05, q = 0.0, sig = 0.2;
  double bs_call = quant_bs_call(S, K, T, r, q, sig);
  double bs_put = quant_bs_put(S, K, T, r, q, sig);

  /* --- RNG reproducibility + moments --- */
  {
    QuantRng a, b;
    quant_rng_seed(&a, 42);
    quant_rng_seed(&b, 42);
    int same = 1;
    for (int i = 0; i < 1000; i++)
      if (quant_rng_next_u64(&a) != quant_rng_next_u64(&b)) same = 0;
    quant_rng_seed(&a, 7);
    double mean = 0.0, var = 0.0;
    int n = 200000, in_range = 1;
    for (int i = 0; i < n; i++) {
      double z = quant_rng_normal(&a);
      mean += z;
      var += z * z;
    }
    mean /= n;
    var = var / n - mean * mean;
    quant_rng_seed(&a, 9);
    for (int i = 0; i < 10000; i++) {
      double u = quant_rng_uniform(&a);
      if (!(u >= 0.0 && u < 1.0)) in_range = 0;
    }
    snprintf(buf, sizeof buf, "same_seed=%d normal_mean=%.4f var=%.4f",
             same, mean, var);
    check("rng", same && in_range && fabs(mean) < 0.01 && fabs(var - 1.0) < 0.02,
          buf);
  }

  /* --- Binomial convergence + American premium --- */
  {
    double eur2000 = quant_european_binomial(S, K, T, r, q, sig, 1, 2000);
    double eur200 = quant_european_binomial(S, K, T, r, q, sig, 1, 200);
    snprintf(buf, sizeof buf,
             "BS=%.6f bin200=%.6f bin2000=%.6f err2000=%.2e",
             bs_call, eur200, eur2000, fabs(eur2000 - bs_call));
    check("european_binomial_converges_bs",
          fabs(eur2000 - bs_call) < 0.005, buf);

    double am_put = quant_american_option(90.0, K, T, r, q, sig, 0, 1000);
    double eu_put90 = quant_bs_put(90.0, K, T, r, q, sig);
    snprintf(buf, sizeof buf, "am_put=%.6f eu_put=%.6f premium=%.6f",
             am_put, eu_put90, am_put - eu_put90);
    check("american_put_premium_positive", am_put - eu_put90 > 0.05, buf);

    double am_call = quant_american_option(S, K, T, r, 0.0, sig, 1, 1000);
    double eu_call = quant_european_binomial(S, K, T, r, 0.0, sig, 1, 1000);
    snprintf(buf, sizeof buf, "am_call=%.6f eu_bin=%.6f diff=%.2e",
             am_call, eu_call, fabs(am_call - eu_call));
    check("american_call_no_div_equals_european",
          fabs(am_call - eu_call) < 1e-6, buf);

    /* deep ITM American put ~ intrinsic */
    double am_deep = quant_american_option(50.0, K, T, r, q, sig, 0, 500);
    snprintf(buf, sizeof buf, "am_deep_put=%.4f intrinsic=50", am_deep);
    check("american_deep_itm_put", fabs(am_deep - 50.0) < 0.5, buf);
  }

  /* --- Barrier parity in+out=vanilla, all 8 combos --- */
  {
    double worst = 0.0;
    int bounds_ok = 1;
    const double Hs[2] = {85.0, 115.0};
    for (int up = 0; up < 2; up++)
      for (int is_call = 0; is_call < 2; is_call++) {
        QuantBarrierType tin = up ? QUANT_BARRIER_UP_IN : QUANT_BARRIER_DOWN_IN;
        QuantBarrierType tout = up ? QUANT_BARRIER_UP_OUT : QUANT_BARRIER_DOWN_OUT;
        double pin = quant_barrier_option(S, K, T, r, 0.02, sig, is_call,
                                          Hs[up], tin);
        double pout = quant_barrier_option(S, K, T, r, 0.02, sig, is_call,
                                           Hs[up], tout);
        double van = is_call ? quant_bs_call(S, K, T, r, 0.02, sig)
                             : quant_bs_put(S, K, T, r, 0.02, sig);
        worst = fmax(worst, fabs(pin + pout - van));
        if (!(pin >= -1e-12 && pout >= -1e-12 &&
              pin <= van + 1e-12 && pout <= van + 1e-12)) bounds_ok = 0;
      }
    snprintf(buf, sizeof buf, "worst_parity_err=%.2e bounds_ok=%d",
             worst, bounds_ok);
    check("barrier_in_plus_out_equals_vanilla", worst < 1e-10 && bounds_ok, buf);

    double far_out = quant_barrier_option(S, K, T, r, q, sig, 1, 50.0,
                                          QUANT_BARRIER_DOWN_OUT);
    double near_out = quant_barrier_option(S, K, T, r, q, sig, 1, 95.0,
                                           QUANT_BARRIER_DOWN_OUT);
    snprintf(buf, sizeof buf, "vanilla=%.4f H50_out=%.4f H95_out=%.4f",
             bs_call, far_out, near_out);
    check("barrier_far_approx_vanilla_near_smaller",
          fabs(far_out - bs_call) < 0.05 && near_out < far_out - 1.0, buf);
  }

  /* --- Asian: geometric exact vs MC geometric; arithmetic MC --- */
  {
    double geo = quant_asian_geometric(S, K, T, r, q, sig, 1);
    /* independent MC of discrete geometric average, many steps */
    QuantRng rng;
    quant_rng_seed(&rng, 123);
    int n_paths = 100000, n_steps = 250;
    double dt = T / n_steps;
    double drift = (r - q - 0.5 * sig * sig) * dt, vol = sig * sqrt(dt);
    double sum = 0.0, sumsq = 0.0;
    for (int p = 0; p < n_paths; p++) {
      double lnS = log(S), acc = 0.0;
      for (int i = 0; i < n_steps; i++) {
        lnS += drift + vol * quant_rng_normal(&rng);
        acc += lnS;
      }
      double g = exp(acc / n_steps);
      double pay = fmax(g - K, 0.0);
      sum += pay;
      sumsq += pay * pay;
    }
    double mc = exp(-r * T) * sum / n_paths;
    double mc_se = exp(-r * T) *
                   sqrt(fmax(0.0, sumsq / n_paths - pow(sum / n_paths, 2)) /
                        n_paths);
    snprintf(buf, sizeof buf, "geo_exact=%.6f geo_mc=%.6f mc_se=%.6f",
             geo, mc, mc_se);
    /* discrete-vs-continuous averaging bias is small at 250 steps */
    check("asian_geometric_vs_mc", fabs(geo - mc) < 4.0 * mc_se + 0.02, buf);

    double se = 0.0;
    double arith = quant_asian_arithmetic_mc(S, K, T, r, q, sig, 1,
                                             200000, 100, 42, &se);
    double arith2 = quant_asian_arithmetic_mc(S, K, T, r, q, sig, 1,
                                              200000, 100, 42, NULL);
    snprintf(buf, sizeof buf,
             "arith_mc=%.6f stderr=%.6f geo=%.6f vanilla=%.6f reproducible=%d",
             arith, se, geo, bs_call, arith == arith2);
    check("asian_arithmetic_mc",
          arith > geo - 3.0 * se && arith < bs_call && se > 0.0 &&
              se < 0.02 && arith == arith2,
          buf);
  }

  /* --- Lookback >= vanilla, vs discrete-max MC --- */
  {
    double lb_call = quant_lookback_fixed(S, K, T, r, q, sig, 1);
    double lb_put = quant_lookback_fixed(S, K, T, r, q, sig, 0);
    snprintf(buf, sizeof buf,
             "lb_call=%.4f vanilla_call=%.4f lb_put=%.4f vanilla_put=%.4f",
             lb_call, bs_call, lb_put, bs_put);
    check("lookback_ge_vanilla",
          lb_call >= bs_call && lb_put >= bs_put, buf);

    QuantRng rng;
    quant_rng_seed(&rng, 99);
    int n_paths = 100000, n_steps = 500;
    double dt = T / n_steps;
    double drift = (r - q - 0.5 * sig * sig) * dt, vol = sig * sqrt(dt);
    double sum_c = 0.0, sum_p = 0.0;
    for (int p = 0; p < n_paths; p++) {
      double st = S, mx = S, mn = S;
      for (int i = 0; i < n_steps; i++) {
        st *= exp(drift + vol * quant_rng_normal(&rng));
        if (st > mx) mx = st;
        if (st < mn) mn = st;
      }
      sum_c += fmax(mx - K, 0.0);
      sum_p += fmax(K - mn, 0.0);
    }
    double mc_c = exp(-r * T) * sum_c / n_paths;
    double mc_p = exp(-r * T) * sum_p / n_paths;
    snprintf(buf, sizeof buf,
             "lb_call=%.4f mc_discrete=%.4f lb_put=%.4f mc_discrete=%.4f",
             lb_call, mc_c, lb_put, mc_p);
    /* discrete monitoring underestimates the continuous extremum,
       so MC should sit slightly below analytic (within ~3%) */
    check("lookback_vs_mc",
          mc_c < lb_call * 1.01 && mc_c > lb_call * 0.95 &&
              mc_p < lb_put * 1.01 && mc_p > lb_put * 0.95,
          buf);

    /* r == q branch finite and >= vanilla */
    double lb_rq = quant_lookback_fixed(S, K, T, 0.03, 0.03, sig, 1);
    double van_rq = quant_bs_call(S, K, T, 0.03, 0.03, sig);
    snprintf(buf, sizeof buf, "lb_r_eq_q=%.4f vanilla=%.4f", lb_rq, van_rq);
    check("lookback_r_eq_q", isfinite(lb_rq) && lb_rq >= van_rq, buf);
  }

  /* --- Digital = -dCall/dK --- */
  {
    double dig = quant_digital_call(S, K, T, r, q, sig, 1.0);
    double h = 0.01;
    double fd = -(quant_bs_call(S, K + h, T, r, q, sig) -
                  quant_bs_call(S, K - h, T, r, q, sig)) / (2.0 * h);
    double dig_p = quant_digital_put(S, K, T, r, q, sig, 1.0);
    snprintf(buf, sizeof buf,
             "digital_call=%.6f fd=%.6f call+put=%.6f exp(-rT)=%.6f",
             dig, fd, dig + dig_p, exp(-r * T));
    check("digital_derivative_relation",
          fabs(dig - fd) < 1e-4 &&
              fabs(dig + dig_p - exp(-r * T)) < 1e-12,
          buf);
  }

  /* --- Payoffs --- */
  {
    int ok = quant_payoff_straddle(110.0, 100.0) == 10.0 &&
             quant_payoff_straddle(90.0, 100.0) == 10.0 &&
             quant_payoff_strangle(100.0, 90.0, 110.0) == 0.0 &&
             quant_payoff_strangle(130.0, 90.0, 110.0) == 20.0 &&
             quant_payoff_bull_call_spread(120.0, 100.0, 110.0) == 10.0 &&
             quant_payoff_bull_call_spread(95.0, 100.0, 110.0) == 0.0 &&
             quant_payoff_butterfly(100.0, 90.0, 100.0, 110.0) == 10.0 &&
             quant_payoff_butterfly(120.0, 90.0, 100.0, 110.0) == 0.0;
    check("payoff_combinations", ok, "straddle/strangle/spread/butterfly");
  }

  /* --- SVI fit recovery + arbitrage checks --- */
  {
    QuantSVIParams truth = {0.04, 0.10, -0.30, 0.0, 0.10};
    int n = 21;
    double ks[21], ws[21];
    for (int i = 0; i < n; i++) {
      ks[i] = -0.5 + 0.05 * i;
      ws[i] = quant_svi_total_var(&truth, ks[i]);
    }
    QuantSVIParams fit;
    int rc = quant_svi_fit(ks, ws, n, &fit);
    double rmse = 0.0;
    for (int i = 0; i < n; i++) {
      double d = quant_svi_total_var(&fit, ks[i]) - ws[i];
      rmse += d * d;
    }
    rmse = sqrt(rmse / n);
    snprintf(buf, sizeof buf,
             "rc=%d a=%.5f b=%.5f rho=%.4f m=%.5f sigma=%.5f rmse=%.2e",
             rc, fit.a, fit.b, fit.rho, fit.m, fit.sigma, rmse);
    check("svi_fit_recovers_params",
          rc == 0 && rmse < 1e-6 && fabs(fit.a - 0.04) < 0.005 &&
              fabs(fit.b - 0.10) < 0.01 && fabs(fit.rho + 0.30) < 0.05 &&
              fabs(fit.m) < 0.02 && fabs(fit.sigma - 0.10) < 0.02,
          buf);

    double min_g = 0.0;
    int bf_ok = quant_svi_check_butterfly(&truth, -1.0, 1.0, 401, &min_g);
    QuantSVIParams bad = {0.001, 2.0, -0.9, 0.0, 0.01};
    double min_g_bad = 0.0;
    int bf_bad = quant_svi_check_butterfly(&bad, -1.0, 1.0, 401, &min_g_bad);
    snprintf(buf, sizeof buf, "good=%d min_g=%.4f bad=%d min_g_bad=%.4f",
             bf_ok, min_g, bf_bad, min_g_bad);
    check("svi_butterfly_check", bf_ok == 1 && bf_bad == 0, buf);

    QuantSVIParams slices[2] = {{0.02, 0.05, -0.3, 0.0, 0.1},
                                {0.04, 0.10, -0.3, 0.0, 0.1}};
    double Ts[2] = {0.5, 1.0};
    int cal_ok = quant_svi_check_calendar(slices, Ts, 2, -1.0, 1.0, 201);
    QuantSVIParams rev[2] = {slices[1], slices[0]};
    int cal_bad = quant_svi_check_calendar(rev, Ts, 2, -1.0, 1.0, 201);
    snprintf(buf, sizeof buf, "calendar_ok=%d reversed=%d", cal_ok, cal_bad);
    check("svi_calendar_check", cal_ok == 1 && cal_bad == 0, buf);
  }

  /* --- Heston xi->0 degenerates to BS --- */
  {
    double se = 0.0;
    double h = quant_heston_call_mc(S, K, T, r, q, 0.04, 2.0, 0.04, 0.0,
                                    -0.7, 200000, 100, 42, &se);
    snprintf(buf, sizeof buf, "heston_xi0=%.6f BS=%.6f stderr=%.6f",
             h, bs_call, se);
    check("heston_xi0_equals_bs", fabs(h - bs_call) < 4.0 * se + 0.01, buf);

    double se2 = 0.0;
    double h2 = quant_heston_call_mc(S, K, T, r, q, 0.04, 2.0, 0.04, 0.3,
                                     -0.7, 200000, 100, 42, &se2);
    snprintf(buf, sizeof buf, "heston_xi0.3=%.6f stderr=%.6f", h2, se2);
    check("heston_general_sane", h2 > 0.0 && se2 > 0.0 && se2 < 0.05, buf);
  }

  /* --- Merton lambda->0, parity --- */
  {
    double m0 = quant_merton_call(S, K, T, r, q, sig, 0.0, -0.1, 0.2);
    double mc = quant_merton_call(S, K, T, r, q, sig, 0.5, -0.1, 0.2);
    double mp = quant_merton_put(S, K, T, r, q, sig, 0.5, -0.1, 0.2);
    double parity = (mc - mp) - (S * exp(-q * T) - K * exp(-r * T));
    snprintf(buf, sizeof buf,
             "lambda0=%.6f BS=%.6f merton_call=%.6f parity_err=%.2e",
             m0, bs_call, mc, fabs(parity));
    check("merton_lambda0_and_parity",
          fabs(m0 - bs_call) < 1e-12 && fabs(parity) < 1e-9 && mc > bs_call,
          buf);
  }

  /* --- Dupire recovers constant vol from BS grid --- */
  {
    enum { NK = 31, NT = 8 };
    double Ks[NK], Ts[NT], C[NT * NK];
    for (int i = 0; i < NK; i++) Ks[i] = 70.0 + 2.0 * i;
    for (int i = 0; i < NT; i++) Ts[i] = 0.25 * (i + 1);
    for (int it = 0; it < NT; it++)
      for (int ik = 0; ik < NK; ik++)
        C[it * NK + ik] = quant_bs_call(S, Ks[ik], Ts[it], r, q, 0.25);
    double lv_atm = quant_dupire_local_vol(Ks, NK, Ts, NT, C, r, q, 3, 15);
    double lv_itm = quant_dupire_local_vol(Ks, NK, Ts, NT, C, r, q, 5, 10);
    snprintf(buf, sizeof buf, "local_vol_atm=%.4f local_vol_K90=%.4f true=0.25",
             lv_atm, lv_itm);
    check("dupire_recovers_constant_vol",
          fabs(lv_atm - 0.25) < 0.02 && fabs(lv_itm - 0.25) < 0.03, buf);
  }

  /* --- Greeks2 vs finite differences --- */
  {
    QuantGreeks2 g2;
    quant_bs_greeks2(S, K, T, r, 0.02, sig, 1, &g2);
    double hs = 1e-4, hT = 1e-5;
    QuantGreeks gp, gm;
    quant_bs_greeks(S, K, T, r, 0.02, sig + hs, 1, &gp);
    quant_bs_greeks(S, K, T, r, 0.02, sig - hs, 1, &gm);
    double vanna_fd = (gp.delta - gm.delta) / (2.0 * hs);
    double volga_fd = (gp.vega - gm.vega) / (2.0 * hs);
    quant_bs_greeks(S, K, T + hT, r, 0.02, sig, 1, &gp);
    quant_bs_greeks(S, K, T - hT, r, 0.02, sig, 1, &gm);
    double charm_fd = -(gp.delta - gm.delta) / (2.0 * hT);
    snprintf(buf, sizeof buf,
             "vanna=%.6f fd=%.6f volga=%.4f fd=%.4f charm=%.6f fd=%.6f",
             g2.vanna, vanna_fd, g2.volga, volga_fd, g2.charm, charm_fd);
    check("greeks2_vs_fd",
          fabs(g2.vanna - vanna_fd) < 1e-4 &&
              fabs(g2.volga - volga_fd) < 1e-2 &&
              fabs(g2.charm - charm_fd) < 1e-4,
          buf);

    QuantGreeks2 g2p;
    quant_bs_greeks2(S, K, T, r, 0.02, sig, 0, &g2p);
    quant_bs_greeks(S, K, T + hT, r, 0.02, sig, 0, &gp);
    quant_bs_greeks(S, K, T - hT, r, 0.02, sig, 0, &gm);
    double charm_p_fd = -(gp.delta - gm.delta) / (2.0 * hT);
    snprintf(buf, sizeof buf, "put charm=%.6f fd=%.6f vanna_same=%d",
             g2p.charm, charm_p_fd, g2p.vanna == g2.vanna);
    check("greeks2_put_charm",
          fabs(g2p.charm - charm_p_fd) < 1e-4 && g2p.vanna == g2.vanna &&
              g2p.volga == g2.volga,
          buf);
  }

  printf("%s\n", n_fail == 0 ? "ALL PASS" : "SOME FAILED");
  return n_fail == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
