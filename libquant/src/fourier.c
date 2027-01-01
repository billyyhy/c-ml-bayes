/* Fourier option pricing: characteristic functions (BS / Heston /
   Merton / Variance Gamma), COS method, Carr-Madan FFT, Lewis
   integral.  Pure C, libm only (complex.h is part of C99 libm).
   See quant_fourier.h for conventions and parameter guidance. */
#include "quant.h"
#include "quant_fourier.h"
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---------------- constructors ---------------- */
static QuantFourierModel zero_model(QuantFourierModelType t) {
  QuantFourierModel m;
  memset(&m, 0, sizeof m);
  m.type = t;
  return m;
}
QuantFourierModel quant_fourier_bs(double sigma) {
  QuantFourierModel m = zero_model(QUANT_FOURIER_BS);
  m.sigma = sigma;
  return m;
}
QuantFourierModel quant_fourier_heston(double v0, double kappa, double theta,
                                       double xi, double rho) {
  QuantFourierModel m = zero_model(QUANT_FOURIER_HESTON);
  m.v0 = v0; m.kappa = kappa; m.theta = theta; m.xi = xi; m.rho = rho;
  return m;
}
QuantFourierModel quant_fourier_merton(double sigma, double lambda,
                                       double mu_j, double sigma_j) {
  QuantFourierModel m = zero_model(QUANT_FOURIER_MERTON);
  m.sigma = sigma; m.lambda = lambda; m.mu_j = mu_j; m.sigma_j = sigma_j;
  return m;
}
QuantFourierModel quant_fourier_vg(double sigma, double nu, double theta) {
  QuantFourierModel m = zero_model(QUANT_FOURIER_VG);
  m.sigma = sigma; m.vg_nu = nu; m.vg_theta = theta;
  return m;
}

/* ---------------- validation ---------------- */
static int model_valid(const QuantFourierModel *m) {
  if (!m) return 0;
  switch (m->type) {
    case QUANT_FOURIER_BS:
      return m->sigma >= 0.0 && isfinite(m->sigma);
    case QUANT_FOURIER_HESTON:
      return m->v0 >= 0.0 && m->kappa >= 0.0 && m->theta >= 0.0 &&
             m->xi >= 0.0 && m->rho >= -1.0 && m->rho <= 1.0;
    case QUANT_FOURIER_MERTON:
      return m->sigma >= 0.0 && m->lambda >= 0.0 && m->sigma_j >= 0.0 &&
             isfinite(m->mu_j);
    case QUANT_FOURIER_VG:
      return m->sigma >= 0.0 && m->vg_nu > 0.0 &&
             (1.0 - m->vg_theta * m->vg_nu -
              0.5 * m->sigma * m->sigma * m->vg_nu) > 0.0;
  }
  return 0;
}

/* ---------------- characteristic functions ---------------- */
/* phi(u) = E[exp(i u ln(S_T/S))], u complex. */
static double complex cf_eval(const QuantFourierModel *m, double T,
                              double r, double q, double complex u) {
  switch (m->type) {
    case QUANT_FOURIER_BS: {
      double s2 = m->sigma * m->sigma;
      return cexp(I * u * (r - q - 0.5 * s2) * T - 0.5 * u * u * s2 * T);
    }
    case QUANT_FOURIER_MERTON: {
      double s2 = m->sigma * m->sigma;
      double jump_mean = exp(m->mu_j + 0.5 * m->sigma_j * m->sigma_j) - 1.0;
      double drift = r - q - 0.5 * s2 - m->lambda * jump_mean;
      return cexp(I * u * drift * T - 0.5 * u * u * s2 * T +
                  m->lambda * T *
                      (cexp(I * u * m->mu_j -
                            0.5 * u * u * m->sigma_j * m->sigma_j) -
                       1.0));
    }
    case QUANT_FOURIER_VG: {
      double s2 = m->sigma * m->sigma, nu = m->vg_nu, th = m->vg_theta;
      double omega = log(1.0 - th * nu - 0.5 * s2 * nu) / nu;
      double complex base = 1.0 - I * th * nu * u + 0.5 * s2 * nu * u * u;
      return cexp(I * u * (r - q + omega) * T) * cpow(base, -T / nu);
    }
    case QUANT_FOURIER_HESTON: {
      if (m->xi < 1e-12) {
        /* Deterministic variance path: integrated variance closed form,
           log return is Gaussian. */
        double iv;
        if (m->kappa < 1e-12) iv = m->v0 * T;
        else iv = m->theta * T +
                  (m->v0 - m->theta) * (1.0 - exp(-m->kappa * T)) / m->kappa;
        return cexp(I * u * (r - q) * T - 0.5 * (I * u + u * u) * iv);
      }
      /* Little Heston trap (Albrecher et al. 2007). */
      double complex b = m->kappa - m->rho * m->xi * I * u;
      double complex d = csqrt(b * b + m->xi * m->xi * (I * u + u * u));
      double complex g = (b - d) / (b + d);
      double complex edT = cexp(-d * T);
      double complex C = (m->kappa * m->theta / (m->xi * m->xi)) *
                         ((b - d) * T - 2.0 * clog((1.0 - g * edT) / (1.0 - g)));
      double complex D = ((b - d) / (m->xi * m->xi)) *
                         ((1.0 - edT) / (1.0 - g * edT));
      return cexp(I * u * (r - q) * T + C + D * m->v0);
    }
  }
  return NAN;
}

int quant_cf_log_return(const QuantFourierModel *model, double T,
                        double r, double q, double u_re, double u_im,
                        double *out_re, double *out_im) {
  if (!model_valid(model) || !(T >= 0.0) || !out_re || !out_im) return -1;
  double complex v = cf_eval(model, T, r, q, u_re + I * u_im);
  if (!isfinite(creal(v)) || !isfinite(cimag(v))) return -1;
  *out_re = creal(v);
  *out_im = cimag(v);
  return 0;
}

/* ---------------- cumulants (for the COS range) ---------------- */
int quant_fourier_cumulants(const QuantFourierModel *model, double S,
                            double K, double T, double r, double q,
                            double *c1, double *c2, double *c4) {
  if (!model_valid(model) || !(S > 0.0) || !(K > 0.0) || !(T >= 0.0) ||
      !c1 || !c2 || !c4)
    return -1;
  /* K(t) = log phi(-i t) is the cumulant generating function of the
     log return; differentiate numerically.  Only the truncation
     range uses these, so 1e-6 accuracy is ample. */
  const double h = 0.01;
  double Kv[5];
  for (int j = -2; j <= 2; j++) {
    double complex v = cf_eval(model, T, r, q, -I * (j * h));
    Kv[j + 2] = creal(clog(v));
  }
  double d1 = (Kv[0] - 8.0 * Kv[1] + 8.0 * Kv[3] - Kv[4]) / (12.0 * h);
  double d2 = (-Kv[4] + 16.0 * Kv[3] - 30.0 * Kv[2] + 16.0 * Kv[1] - Kv[0]) /
              (12.0 * h * h);
  double d4 = (Kv[4] - 4.0 * Kv[3] + 6.0 * Kv[2] - 4.0 * Kv[1] + Kv[0]) /
              (h * h * h * h);
  *c1 = log(S / K) + d1;
  *c2 = d2;
  *c4 = d4;
  return 0;
}

/* ---------------- COS method ---------------- */
/* chi_k(c,d) = int_c^d e^y cos(k pi (y-a)/(b-a)) dy
   psi_k(c,d) = int_c^d     cos(k pi (y-a)/(b-a)) dy   (Fang-Oosterlee) */
static double cos_chi(int k, double a, double b, double c, double d) {
  double w = k * M_PI / (b - a);
  return (cos(w * (d - a)) * exp(d) - cos(w * (c - a)) * exp(c) +
          w * sin(w * (d - a)) * exp(d) - w * sin(w * (c - a)) * exp(c)) /
         (1.0 + w * w);
}
static double cos_psi(int k, double a, double b, double c, double d) {
  if (k == 0) return d - c;
  double w = k * M_PI / (b - a);
  return (sin(w * (d - a)) - sin(w * (c - a))) / w;
}

static int cos_core(const QuantFourierModel *model, double S, double K,
                    double T, double r, double q, int is_call, int n_terms,
                    double L, QuantFourierGreeks *out) {
  if (!model_valid(model) || !(S > 0.0) || !(K > 0.0) || !(T >= 0.0))
    return -1;
  if (n_terms <= 0) n_terms = 256;
  if (L <= 0.0) L = 10.0;
  if (T == 0.0) {
    out->price = is_call ? fmax(S - K, 0.0) : fmax(K - S, 0.0);
    out->delta = is_call ? (S > K ? 1.0 : 0.0) : (S < K ? -1.0 : 0.0);
    out->gamma = 0.0;
    return 0;
  }
  double c1, c2, c4;
  if (quant_fourier_cumulants(model, S, K, T, r, q, &c1, &c2, &c4) != 0)
    return -1;
  double width = L * sqrt(fmax(c2, 0.0) + sqrt(fabs(c4)));
  if (!(width > 0.0)) width = L * 0.01; /* degenerate (zero vol) guard */
  double a = c1 - width, b = c1 + width;
  double x = log(S / K);
  double sum_p = 0.0, sum_d = 0.0, sum_g = 0.0;
  for (int k = 0; k < n_terms; k++) {
    double u = k * M_PI / (b - a);
    double Vk;
    if (is_call) {
      double lo = fmax(0.0, a);
      Vk = (b > lo) ? 2.0 / (b - a) * (cos_chi(k, a, b, lo, b) -
                                        cos_psi(k, a, b, lo, b))
                    : 0.0;
    } else {
      double hi = fmin(0.0, b);
      Vk = (hi > a) ? 2.0 / (b - a) * (cos_psi(k, a, b, a, hi) -
                                        cos_chi(k, a, b, a, hi))
                    : 0.0;
    }
    /* phi_y(u) = E[e^{i u y}], y = x + log return */
    double complex phi = cf_eval(model, T, r, q, u) * cexp(I * u * (x - a));
    double wgt = (k == 0) ? 0.5 : 1.0;
    sum_p += wgt * creal(phi) * Vk;
    sum_d += wgt * creal(I * u * phi) * Vk;   /* d/dx of the series */
    sum_g += wgt * (-u * u) * creal(phi) * Vk;/* d2/dx2 */
  }
  double disc = exp(-r * T);
  out->price = disc * K * sum_p;
  out->delta = disc * K * sum_d / S;
  out->gamma = disc * K * (sum_g - sum_d) / (S * S);
  return 0;
}

double quant_cos_price(const QuantFourierModel *model, double S, double K,
                       double T, double r, double q, int is_call,
                       int n_terms, double L) {
  QuantFourierGreeks g;
  if (cos_core(model, S, K, T, r, q, is_call, n_terms, L, &g) != 0)
    return NAN;
  return g.price;
}

int quant_cos_greeks(const QuantFourierModel *model, double S, double K,
                     double T, double r, double q, int is_call,
                     int n_terms, double L, QuantFourierGreeks *out) {
  if (!out) return -1;
  return cos_core(model, S, K, T, r, q, is_call, n_terms, L, out);
}

/* ---------------- Carr-Madan FFT ---------------- */
/* Iterative radix-2 Cooley-Tukey, forward sign e^{-i 2 pi j m / n}. */
static void fft_forward(double complex *x, int n) {
  for (int i = 1, j = 0; i < n; i++) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      double complex tmp = x[i];
      x[i] = x[j];
      x[j] = tmp;
    }
  }
  for (int len = 2; len <= n; len <<= 1) {
    double ang = -2.0 * M_PI / len;
    double complex wlen = cos(ang) + I * sin(ang);
    for (int i = 0; i < n; i += len) {
      double complex w = 1.0;
      for (int j = 0; j < len / 2; j++) {
        double complex u = x[i + j];
        double complex v = x[i + j + len / 2] * w;
        x[i + j] = u + v;
        x[i + j + len / 2] = u - v;
        w *= wlen;
      }
    }
  }
}

int quant_carr_madan_call_curve(const QuantFourierModel *model, double S,
                                double T, double r, double q, double alpha,
                                int n, double eta, double *strikes_out,
                                double *calls_out) {
  if (!model_valid(model) || !(S > 0.0) || !(T > 0.0) || !strikes_out ||
      !calls_out)
    return -1;
  if (alpha <= 0.0) alpha = 1.5;
  if (n <= 0) n = 16384;
  if (eta <= 0.0) eta = 0.25;
  if (n < 16 || (n & (n - 1)) != 0) return -1; /* power of two */
  double lambda = 2.0 * M_PI / (n * eta);
  double b = n * lambda / 2.0;
  double complex *x = malloc((size_t)n * sizeof *x);
  if (!x) return -1;
  double s_pow = pow(S, alpha + 1.0);
  for (int j = 0; j < n; j++) {
    double v = j * eta;
    /* Simpson weights (n even): 1,4,2,4,...,1 scaled by eta/3; the
       last point gets weight 1 (trapezoid end) -- integrand there is
       ~0 for every model here. */
    double w = (j == 0 || j == n - 1) ? 1.0 : (j % 2 ? 4.0 : 2.0);
    w *= eta / 3.0;
    double complex denom =
        (alpha * alpha + alpha - v * v) + I * (2.0 * alpha + 1.0) * v;
    double complex psi = exp(-r * T) * s_pow *
                         cexp(I * v * log(S)) *
                         cf_eval(model, T, r, q, v - (alpha + 1.0) * I) /
                         denom;
    x[j] = w * psi * cexp(I * v * b);
  }
  fft_forward(x, n);
  for (int i = 0; i < n; i++) {
    double k = -b + i * lambda;
    strikes_out[i] = exp(k);
    calls_out[i] = exp(-alpha * k) / M_PI * creal(x[i]);
  }
  free(x);
  return 0;
}

double quant_carr_madan_price(const QuantFourierModel *model, double S,
                              double K, double T, double r, double q,
                              int is_call, double alpha, int n, double eta) {
  if (!(K > 0.0)) return NAN;
  if (n <= 0) n = 16384;
  double *strikes = malloc((size_t)n * sizeof *strikes);
  double *calls = malloc((size_t)n * sizeof *calls);
  if (!strikes || !calls) {
    free(strikes);
    free(calls);
    return NAN;
  }
  if (quant_carr_madan_call_curve(model, S, T, r, q, alpha, n, eta,
                                  strikes, calls) != 0) {
    free(strikes);
    free(calls);
    return NAN;
  }
  /* Cubic interpolation in log strike (uniform grid). */
  double eta_eff = eta > 0.0 ? eta : 0.25;
  double lambda = 2.0 * M_PI / (n * eta_eff);
  double b = n * lambda / 2.0;
  double pos = (log(K) + b) / lambda;
  int i = (int)floor(pos);
  double call;
  if (i < 1 || i > n - 3) {
    free(strikes);
    free(calls);
    return NAN; /* strike outside the reliable grid interior */
  }
  double t = pos - i;
  double y0 = calls[i - 1], y1 = calls[i], y2 = calls[i + 1], y3 = calls[i + 2];
  call = y1 + 0.5 * t * (y2 - y0 +
                         t * (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3 +
                              t * (3.0 * (y1 - y2) + y3 - y0)));
  free(strikes);
  free(calls);
  if (is_call) return call;
  return call - S * exp(-q * T) + K * exp(-r * T); /* put-call parity */
}

/* ---------------- Lewis integral ---------------- */
typedef struct {
  const QuantFourierModel *model;
  double S, K, T, r, q;
} LewisCtx;

static double lewis_integrand(double u, const LewisCtx *c) {
  double complex phi = cf_eval(c->model, c->T, c->r, c->q, u - 0.5 * I);
  double complex term =
      cexp(I * u * log(c->S / c->K)) * phi / (u * u + 0.25);
  return creal(term);
}

static double adaptive_simpson(const LewisCtx *c, double a, double b,
                               double fa, double fm, double fb, double eps,
                               int depth) {
  double m = 0.5 * (a + b);
  double lm = 0.5 * (a + m), rm = 0.5 * (m + b);
  double flm = lewis_integrand(lm, c), frm = lewis_integrand(rm, c);
  double left = (m - a) / 6.0 * (fa + 4.0 * flm + fm);
  double right = (b - m) / 6.0 * (fm + 4.0 * frm + fb);
  double whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb);
  if (depth <= 0 || fabs(left + right - whole) < 15.0 * eps)
    return left + right + (left + right - whole) / 15.0;
  return adaptive_simpson(c, a, m, fa, flm, fm, eps / 2.0, depth - 1) +
         adaptive_simpson(c, m, b, fm, frm, fb, eps / 2.0, depth - 1);
}

double quant_lewis_price(const QuantFourierModel *model, double S, double K,
                         double T, double r, double q, int is_call,
                         double u_max) {
  if (!model_valid(model) || !(S > 0.0) || !(K > 0.0) || !(T >= 0.0))
    return NAN;
  if (T == 0.0) return is_call ? fmax(S - K, 0.0) : fmax(K - S, 0.0);
  if (u_max <= 0.0) u_max = 200.0;
  LewisCtx c = {model, S, K, T, r, q};
  /* Split [0,u_max] geometrically: integrand mass sits at low u. */
  double total = 0.0, a = 0.0;
  double edges[] = {1.0, 4.0, 16.0, 64.0, 0.0};
  edges[4] = u_max;
  for (int i = 0; i < 5; i++) {
    double bb = edges[i];
    if (bb <= a) continue;
    if (bb > u_max) bb = u_max;
    double fa = lewis_integrand(a, &c);
    double fm = lewis_integrand(0.5 * (a + bb), &c);
    double fb = lewis_integrand(bb, &c);
    total += adaptive_simpson(&c, a, bb, fa, fm, fb, 1e-12, 24);
    a = bb;
    if (a >= u_max) break;
  }
  double call = S * exp(-q * T) -
                sqrt(S * K) * exp(-r * T) / M_PI * total;
  if (is_call) return call;
  return call - S * exp(-q * T) + K * exp(-r * T);
}
