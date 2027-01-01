/* Standalone tests for Fourier pricing (COS / Carr-Madan / Lewis).
   Build: gcc -O3 -Wall -Wextra -Iinclude tests/test_fourier.c \
       src/fourier.c src/options.c src/options2.c -lm -o /tmp/test_fourier */
#include "quant.h"
#include "quant_fourier.h"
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
  const double S = 100.0, T = 1.0, r = 0.03, q = 0.01;

  QuantFourierModel bs = quant_fourier_bs(0.2);
  QuantFourierModel heston = quant_fourier_heston(0.04, 2.0, 0.04, 0.3, -0.7);
  QuantFourierModel merton = quant_fourier_merton(0.15, 0.5, -0.1, 0.2);
  QuantFourierModel vg = quant_fourier_vg(0.2, 0.2, -0.1);

  /* --- CF anchors: phi(0)=1, phi(-i)=exp((r-q)T) for every model --- */
  {
    const QuantFourierModel *models[4] = {&bs, &heston, &merton, &vg};
    const char *names[4] = {"bs", "heston", "merton", "vg"};
    int ok = 1;
    for (int i = 0; i < 4; i++) {
      double re, im, re2, im2;
      quant_cf_log_return(models[i], T, r, q, 0.0, 0.0, &re, &im);
      quant_cf_log_return(models[i], T, r, q, 0.0, -1.0, &re2, &im2);
      if (fabs(re - 1.0) > 1e-12 || fabs(im) > 1e-12 ||
          fabs(re2 - exp((r - q) * T)) > 1e-10 || fabs(im2) > 1e-10) {
        ok = 0;
        snprintf(buf, sizeof buf, "%s phi0=%.12f%+.2ei phi(-i)=%.10f",
                 names[i], re, im, re2);
        check("cf_anchors", 0, buf);
      }
    }
    if (ok) check("cf_anchors", 1, "phi(0)=1 phi(-i)=exp((r-q)T) all models");
  }

  /* --- COS vs analytic BS, call+put, several strikes --- */
  {
    double worst = 0.0;
    double strikes[] = {80.0, 90.0, 100.0, 110.0, 130.0};
    for (int i = 0; i < 5; i++)
      for (int call = 0; call <= 1; call++) {
        double exact = call ? quant_bs_call(S, strikes[i], T, r, q, 0.2)
                            : quant_bs_put(S, strikes[i], T, r, q, 0.2);
        double got = quant_cos_price(&bs, S, strikes[i], T, r, q, call, 256, 10.0);
        if (fabs(got - exact) > worst) worst = fabs(got - exact);
      }
    snprintf(buf, sizeof buf, "worst_err=%.3e (N=256)", worst);
    check("cos_bs_analytic", worst < 1e-8, buf);
  }

  /* --- COS convergence: error falls as N grows --- */
  {
    double exact = quant_bs_call(S, 100.0, T, r, q, 0.2);
    int Ns[] = {16, 32, 64, 128, 256};
    double errs[5];
    for (int i = 0; i < 5; i++)
      errs[i] = fabs(quant_cos_price(&bs, S, 100.0, T, r, q, 1, Ns[i], 10.0) - exact);
    snprintf(buf, sizeof buf, "err N=16:%.2e 32:%.2e 64:%.2e 128:%.2e 256:%.2e",
             errs[0], errs[1], errs[2], errs[3], errs[4]);
    check("cos_convergence", errs[4] < 1e-9 && errs[4] < errs[0], buf);
  }

  /* --- Carr-Madan vs analytic BS (grid-limited accuracy) --- */
  {
    double exact = quant_bs_call(S, 100.0, T, r, q, 0.2);
    double got = quant_carr_madan_price(&bs, S, 100.0, T, r, q, 1, 0, 0, 0);
    double got_put = quant_carr_madan_price(&bs, S, 100.0, T, r, q, 0, 0, 0, 0);
    double exact_put = quant_bs_put(S, 100.0, T, r, q, 0.2);
    snprintf(buf, sizeof buf, "call=%.6f exact=%.6f err=%.2e put_err=%.2e",
             got, exact, fabs(got - exact), fabs(got_put - exact_put));
    check("carr_madan_bs", fabs(got - exact) < 1e-4 &&
                               fabs(got_put - exact_put) < 1e-4, buf);
  }

  /* --- Carr-Madan curve: monotone decreasing in strike, sane wings --- */
  {
    int n = 4096;
    double *strikes = malloc((size_t)n * sizeof *strikes);
    double *calls = malloc((size_t)n * sizeof *calls);
    int rc = quant_carr_madan_call_curve(&heston, S, T, r, q, 1.5, n, 0.25,
                                         strikes, calls);
    int mono = 1;
    for (int i = n / 4; i < 3 * n / 4; i++)
      if (calls[i + 1] > calls[i] + 1e-9) mono = 0;
    snprintf(buf, sizeof buf, "rc=%d mono=%d K[mid]=%.2f C[mid]=%.4f",
             rc, mono, strikes[n / 2], calls[n / 2]);
    check("carr_madan_curve", rc == 0 && mono && calls[n / 2] > 0.0, buf);
    free(strikes);
    free(calls);
  }

  /* --- Lewis vs analytic BS + vs COS on Heston --- */
  {
    double exact = quant_bs_call(S, 105.0, T, r, q, 0.2);
    double got = quant_lewis_price(&bs, S, 105.0, T, r, q, 1, 0.0);
    double h_cos = quant_cos_price(&heston, S, 100.0, T, r, q, 1, 256, 10.0);
    double h_lewis = quant_lewis_price(&heston, S, 100.0, T, r, q, 1, 0.0);
    snprintf(buf, sizeof buf, "bs_err=%.2e heston cos=%.8f lewis=%.8f diff=%.2e",
             fabs(got - exact), h_cos, h_lewis, fabs(h_cos - h_lewis));
    check("lewis_bs_heston", fabs(got - exact) < 1e-9 &&
                                 fabs(h_cos - h_lewis) < 1e-8, buf);
  }

  /* --- Heston COS vs Fang-Oosterlee literature value + vs MC --- */
  {
    /* Fang & Oosterlee (2008) Heston test: S=K=100 T=1 r=q=0,
       kappa=1.5768 theta=0.0398 xi=0.5751 rho=-0.5711 v0=0.0175,
       reference call price 5.785155. */
    QuantFourierModel fo =
        quant_fourier_heston(0.0175, 1.5768, 0.0398, 0.5751, -0.5711);
    double got = quant_cos_price(&fo, 100.0, 100.0, 1.0, 0.0, 0.0, 1, 512, 10.0);
    snprintf(buf, sizeof buf, "cos=%.6f reference=5.785155 err=%.2e",
             got, fabs(got - 5.785155));
    check("heston_cos_literature", fabs(got - 5.785155) < 1e-5, buf);

    double se = 0.0;
    double mc = quant_heston_call_mc(S, 100.0, T, r, q, 0.04, 2.0, 0.04, 0.3,
                                     -0.7, 400000, 250, 12345, &se);
    double cos = quant_cos_price(&heston, S, 100.0, T, r, q, 1, 256, 10.0);
    snprintf(buf, sizeof buf, "cos=%.6f mc=%.6f stderr=%.6f diff=%.2e",
             cos, mc, se, fabs(cos - mc));
    /* MC carries Euler bias O(T/steps) on top of stderr; allow both. */
    check("heston_cos_vs_mc", fabs(cos - mc) < 4.0 * se + 0.02, buf);
  }

  /* --- Merton COS vs analytic series; VG COS vs Lewis --- */
  {
    double series = quant_merton_call(S, 100.0, T, r, q, 0.15, 0.5, -0.1, 0.2);
    double cos = quant_cos_price(&merton, S, 100.0, T, r, q, 1, 512, 10.0);
    double vg_cos = quant_cos_price(&vg, S, 100.0, T, r, q, 1, 512, 10.0);
    double vg_lewis = quant_lewis_price(&vg, S, 100.0, T, r, q, 1, 0.0);
    double vg_cm = quant_carr_madan_price(&vg, S, 100.0, T, r, q, 1, 0, 0, 0);
    snprintf(buf, sizeof buf,
             "merton cos=%.8f series=%.8f err=%.2e | vg cos=%.6f lewis=%.6f cm=%.6f",
             cos, series, fabs(cos - series), vg_cos, vg_lewis, vg_cm);
    check("merton_vg_fourier", fabs(cos - series) < 1e-7 &&
                                   fabs(vg_cos - vg_lewis) < 1e-8 &&
                                   fabs(vg_cm - vg_cos) < 1e-3, buf);
  }

  /* --- Put-call parity under COS for every model --- */
  {
    const QuantFourierModel *models[4] = {&bs, &heston, &merton, &vg};
    double worst = 0.0;
    for (int i = 0; i < 4; i++) {
      double c = quant_cos_price(models[i], S, 95.0, T, r, q, 1, 256, 10.0);
      double p = quant_cos_price(models[i], S, 95.0, T, r, q, 0, 256, 10.0);
      double parity = S * exp(-q * T) - 95.0 * exp(-r * T);
      if (fabs(c - p - parity) > worst) worst = fabs(c - p - parity);
    }
    snprintf(buf, sizeof buf, "worst_parity_err=%.3e", worst);
    check("cos_put_call_parity", worst < 1e-8, buf);
  }

  /* --- COS Greeks vs finite differences (Heston) + BS analytic --- */
  {
    QuantFourierGreeks g;
    quant_cos_greeks(&heston, S, 100.0, T, r, q, 1, 256, 10.0, &g);
    double h = 0.01;
    double up = quant_cos_price(&heston, S + h, 100.0, T, r, q, 1, 256, 10.0);
    double dn = quant_cos_price(&heston, S - h, 100.0, T, r, q, 1, 256, 10.0);
    double fd_delta = (up - dn) / (2 * h);
    double fd_gamma = (up - 2 * g.price + dn) / (h * h);
    QuantFourierGreeks gb;
    quant_cos_greeks(&bs, S, 100.0, T, r, q, 1, 256, 10.0, &gb);
    QuantGreeks ga;
    quant_bs_greeks(S, 100.0, T, r, q, 0.2, 1, &ga);
    snprintf(buf, sizeof buf,
             "heston delta=%.6f fd=%.6f gamma=%.6f fd=%.6f | bs delta_err=%.2e gamma_err=%.2e",
             g.delta, fd_delta, g.gamma, fd_gamma,
             fabs(gb.delta - ga.delta), fabs(gb.gamma - ga.gamma));
    check("cos_greeks", fabs(g.delta - fd_delta) < 1e-6 &&
                            fabs(g.gamma - fd_gamma) < 1e-5 &&
                            fabs(gb.delta - ga.delta) < 1e-8 &&
                            fabs(gb.gamma - ga.gamma) < 1e-8, buf);
  }

  /* --- Invalid inputs return NAN / -1, not garbage --- */
  {
    QuantFourierModel bad_vg = quant_fourier_vg(0.5, 2.0, 0.5);
    double re, im;
    int ok = isnan(quant_cos_price(&bad_vg, S, 100.0, T, r, q, 1, 256, 10.0)) &&
             isnan(quant_cos_price(&bs, -S, 100.0, T, r, q, 1, 256, 10.0)) &&
             quant_cf_log_return(&bad_vg, T, r, q, 1.0, 0.0, &re, &im) == -1 &&
             quant_carr_madan_call_curve(&bs, S, T, r, q, 1.5, 1000, 0.25,
                                         (double[]){0}, (double[]){0}) == -1;
    check("fourier_invalid_inputs", ok, "bad VG / negative spot / non-pow2 n");
  }

  printf("%s\n", n_fail == 0 ? "ALL PASS" : "FAILURES PRESENT");
  return n_fail ? 1 : 0;
}
