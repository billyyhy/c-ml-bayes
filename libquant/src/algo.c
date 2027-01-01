/* libquant algo module: see quant_algo.h for conventions and formulas.
   Pure C, libm only. Research/education models, not a trading system. */
#include "quant_algo.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifndef M_SQRT2
#define M_SQRT2 1.41421356237309504880
#endif

/* ---------- execution schedules ---------- */

int quant_twap_schedule(double total_qty, int n_slices, double *out) {
  if (!out || n_slices < 1) return -1;
  double slice = total_qty / n_slices, acc = 0.0;
  for (int i = 0; i < n_slices - 1; i++) { out[i] = slice; acc += slice; }
  out[n_slices - 1] = total_qty - acc;   /* exact total, residue in last */
  return 0;
}

int quant_vwap_schedule(double total_qty, const double *volume_profile,
                        int n, double *out) {
  if (!volume_profile || !out || n < 1) return -1;
  double sum = 0.0;
  for (int i = 0; i < n; i++) {
    if (!(volume_profile[i] >= 0.0)) return -1;   /* negative or NaN */
    sum += volume_profile[i];
  }
  if (!(sum > 0.0)) return -1;
  double acc = 0.0;
  for (int i = 0; i < n - 1; i++) {
    out[i] = total_qty * volume_profile[i] / sum;
    acc += out[i];
  }
  out[n - 1] = total_qty - acc;
  return 0;
}

int quant_pov_schedule(double total_qty, const double *expected_volume,
                       int n, double participation_rate, double *out,
                       double *unfilled_out) {
  if (!expected_volume || !out || n < 1) return -1;
  if (!(participation_rate > 0.0) || participation_rate > 1.0) return -1;
  for (int i = 0; i < n; i++)
    if (!(expected_volume[i] >= 0.0)) return -1;
  double remaining = fabs(total_qty), sign = (total_qty < 0.0) ? -1.0 : 1.0;
  for (int i = 0; i < n; i++) {
    double cap = participation_rate * expected_volume[i];
    double take = remaining < cap ? remaining : cap;
    out[i] = sign * take;
    remaining -= take;
  }
  if (unfilled_out) *unfilled_out = sign * remaining;
  /* tolerate pure rounding residue as filled */
  return remaining <= 1e-12 * (fabs(total_qty) + 1.0) ? 0 : 1;
}

/* ---------- Almgren-Chriss ---------- */

/* Remaining-holding fraction x(t)/X = sinh(kappa*(T-t))/sinh(kappa*T),
   written in exp form so large kappa*T cannot overflow sinh. */
static double ac_holding_frac(double kappa, double T, double t) {
  double a = kappa * T;
  if (a < 1e-8) return 1.0 - t / T;              /* TWAP limit */
  return exp(-kappa * t) * (-expm1(-2.0 * kappa * (T - t)))
                          / (-expm1(-2.0 * a));
}

/* coth(a) and 1/sinh^2(a), stable for large a. */
static double ac_coth(double a) {
  if (a > 20.0) return 1.0;
  return 1.0 + 2.0 / expm1(2.0 * a);
}
static double ac_inv_sinh2(double a) {
  if (a > 20.0) return 4.0 * exp(-2.0 * a);      /* underflows to 0 safely */
  double s = sinh(a);
  return 1.0 / (s * s);
}

int quant_almgren_chriss(double X, double T, int N, double sigma,
                         double eta, double gamma, double lambda_risk,
                         double *schedule_out, double *expected_cost_out,
                         double *variance_out) {
  if (!schedule_out || N < 1 || !(T > 0.0) || !(eta > 0.0)) return -1;
  if (!(sigma >= 0.0) || !(gamma >= 0.0) || !(lambda_risk >= 0.0)) return -1;

  double kappa = sqrt(lambda_risk * sigma * sigma / eta);
  double tau = T / N, a = kappa * T;

  double prev = 1.0;                              /* x(0)/X */
  for (int k = 0; k < N; k++) {
    double cur = (k == N - 1) ? 0.0
                              : ac_holding_frac(kappa, T, (k + 1) * tau);
    schedule_out[k] = X * (prev - cur);
    prev = cur;
  }

  if (expected_cost_out || variance_out) {
    /* int x^2 dt = X^2*T*f(a),  int v^2 dt = (X^2/T)*g(a), a = kappa*T.
       f = coth(a)/(2a) - 1/(2 sinh^2 a)
       g = a*coth(a)/2  + a^2/(2 sinh^2 a)
       Series for small a avoid cancellation (f -> 1/3, g -> 1: TWAP). */
    double f, g;
    if (a < 0.05) {
      double a2 = a * a;
      f = 1.0/3.0 - 2.0*a2/45.0 + 2.0*a2*a2/315.0 - 4.0*a2*a2*a2/4725.0;
      g = 1.0 + a2*a2/45.0 - 4.0*a2*a2*a2/945.0;
    } else {
      double coth_a = ac_coth(a), inv_s2 = ac_inv_sinh2(a);
      f = coth_a / (2.0 * a) - 0.5 * inv_s2;
      g = 0.5 * a * coth_a + 0.5 * a * a * inv_s2;
    }
    if (expected_cost_out)
      *expected_cost_out = 0.5 * gamma * X * X + eta * (X * X / T) * g;
    if (variance_out)
      *variance_out = sigma * sigma * X * X * T * f;
  }
  return 0;
}

/* ---------- market impact ---------- */

static int impact_valid(double notional, double adv, double sigma_daily,
                        double coef) {
  return adv > 0.0 && notional >= 0.0 && sigma_daily >= 0.0 && coef >= 0.0;
}

double quant_impact_sqrt(double notional, double adv, double sigma_daily,
                         double coef) {
  if (!impact_valid(notional, adv, sigma_daily, coef)) return NAN;
  return coef * sigma_daily * sqrt(notional / adv);
}

double quant_impact_linear(double notional, double adv, double sigma_daily,
                           double coef) {
  if (!impact_valid(notional, adv, sigma_daily, coef)) return NAN;
  return coef * sigma_daily * (notional / adv);
}

/* ---------- order-book mathematics ---------- */

double quant_microprice(double bid, double ask,
                        double bid_qty, double ask_qty) {
  if (!(bid_qty >= 0.0) || !(ask_qty >= 0.0)) return NAN;
  double tot = bid_qty + ask_qty;
  if (tot == 0.0) return 0.5 * (bid + ask);
  return (ask * bid_qty + bid * ask_qty) / tot;
}

double quant_book_imbalance(double bid_qty, double ask_qty) {
  if (!(bid_qty >= 0.0) || !(ask_qty >= 0.0)) return NAN;
  double tot = bid_qty + ask_qty;
  if (tot == 0.0) return 0.0;
  return (bid_qty - ask_qty) / tot;
}

double quant_ofi(double prev_bid, double prev_bid_qty,
                 double prev_ask, double prev_ask_qty,
                 double bid, double bid_qty,
                 double ask, double ask_qty) {
  double e = 0.0;
  if (bid >= prev_bid) e += bid_qty;
  if (bid <= prev_bid) e -= prev_bid_qty;
  if (ask <= prev_ask) e -= ask_qty;
  if (ask >= prev_ask) e += prev_ask_qty;
  return e;
}

double quant_queue_position(double qty_ahead, double trade_rate) {
  if (!(qty_ahead > 0.0)) return 0.0;
  if (!(trade_rate > 0.0)) return INFINITY;
  return qty_ahead / trade_rate;
}

/* ---------- Avellaneda-Stoikov ---------- */

static int as_valid(double gamma, double sigma, double tau) {
  return gamma >= 0.0 && sigma >= 0.0 && tau >= 0.0;
}

double quant_as_reservation_price(double s, double q, double gamma,
                                  double sigma, double tau) {
  if (!as_valid(gamma, sigma, tau)) return NAN;
  return s - q * gamma * sigma * sigma * tau;
}

double quant_as_optimal_spread(double gamma, double sigma, double tau,
                               double kappa) {
  if (!as_valid(gamma, sigma, tau) || !(kappa > 0.0)) return NAN;
  if (gamma == 0.0) return 2.0 / kappa;          /* gamma -> 0 limit */
  return gamma * sigma * sigma * tau
       + (2.0 / gamma) * log1p(gamma / kappa);
}

int quant_as_quotes(double s, double q, double gamma, double sigma,
                    double tau, double kappa,
                    double *bid_out, double *ask_out) {
  if (!bid_out || !ask_out) return -1;
  double r = quant_as_reservation_price(s, q, gamma, sigma, tau);
  double d = quant_as_optimal_spread(gamma, sigma, tau, kappa);
  if (isnan(r) || isnan(d)) return -1;
  *bid_out = r - 0.5 * d;
  *ask_out = r + 0.5 * d;
  return 0;
}

/* ---------- Kelly ---------- */

double quant_kelly_binary(double p, double b) {
  if (!(p >= 0.0) || p > 1.0 || !(b > 0.0)) return NAN;
  double f = p - (1.0 - p) / b;
  if (f < 0.0) f = 0.0;
  if (f > 1.0) f = 1.0;
  return f;
}

double quant_kelly_gaussian(double mu, double sigma) {
  if (!(sigma > 0.0)) return NAN;
  return mu / (sigma * sigma);
}

double quant_kelly_fractional(double f_star, double fraction) {
  if (!(fraction >= 0.0) || fraction > 1.0) return NAN;
  return fraction * f_star;
}

int quant_kelly_multi(const double *mu, const double *cov, int p,
                      double fraction, double *f_out) {
  if (!mu || !cov || !f_out || p < 1) return -1;
  if (!(fraction >= 0.0) || fraction > 1.0) return -1;
  /* Gaussian elimination with partial pivoting on augmented [cov | mu].
     cov is copied, never modified. */
  double *a = malloc((size_t)p * (p + 1) * sizeof(double));
  if (!a) return -1;
  double scale = 0.0;
  for (int i = 0; i < p; i++) {
    memcpy(&a[i * (p + 1)], &cov[i * p], (size_t)p * sizeof(double));
    a[i * (p + 1) + p] = mu[i];
    for (int j = 0; j < p; j++)
      if (fabs(cov[i * p + j]) > scale) scale = fabs(cov[i * p + j]);
  }
  if (!(scale > 0.0)) { free(a); return -1; }
  for (int col = 0; col < p; col++) {
    int piv = col;
    for (int r = col + 1; r < p; r++)
      if (fabs(a[r * (p + 1) + col]) > fabs(a[piv * (p + 1) + col])) piv = r;
    if (fabs(a[piv * (p + 1) + col]) < 1e-12 * scale) { free(a); return -1; }
    if (piv != col)
      for (int j = col; j <= p; j++) {
        double tmp = a[col * (p + 1) + j];
        a[col * (p + 1) + j] = a[piv * (p + 1) + j];
        a[piv * (p + 1) + j] = tmp;
      }
    for (int r = col + 1; r < p; r++) {
      double m = a[r * (p + 1) + col] / a[col * (p + 1) + col];
      for (int j = col; j <= p; j++)
        a[r * (p + 1) + j] -= m * a[col * (p + 1) + j];
    }
  }
  for (int i = p - 1; i >= 0; i--) {
    double s = a[i * (p + 1) + p];
    for (int j = i + 1; j < p; j++) s -= a[i * (p + 1) + j] * f_out[j];
    f_out[i] = s / a[i * (p + 1) + i];
  }
  for (int i = 0; i < p; i++) f_out[i] *= fraction;
  free(a);
  return 0;
}

/* ---------- VaR / ES ---------- */

static int cmp_double(const void *x, const void *y) {
  double a = *(const double *)x, b = *(const double *)y;
  return (a > b) - (a < b);
}

/* Sorted copy of losses = -returns, ascending; NULL on bad input/OOM. */
static double *sorted_losses(const double *returns, int n) {
  double *loss = malloc((size_t)n * sizeof(double));
  if (!loss) return NULL;
  for (int i = 0; i < n; i++) loss[i] = -returns[i];
  qsort(loss, (size_t)n, sizeof(double), cmp_double);
  return loss;
}

static int alpha_valid(double alpha) { return alpha > 0.0 && alpha < 1.0; }

double quant_var_historical(const double *returns, int n, double alpha) {
  if (!returns || n < 1 || !alpha_valid(alpha)) return NAN;
  double *loss = sorted_losses(returns, n);
  if (!loss) return NAN;
  double h = (n - 1) * alpha;                    /* type-7 quantile */
  int lo = (int)floor(h);
  double frac = h - lo;
  double var = (lo + 1 < n) ? loss[lo] + frac * (loss[lo + 1] - loss[lo])
                            : loss[n - 1];
  free(loss);
  return var;
}

double quant_es_historical(const double *returns, int n, double alpha) {
  if (!returns || n < 1 || !alpha_valid(alpha)) return NAN;
  double *loss = sorted_losses(returns, n);      /* ascending */
  if (!loss) return NAN;
  double m = (1.0 - alpha) * n;                  /* tail mass in obs. */
  int k = (int)floor(m);
  double sum = 0.0;
  for (int i = 0; i < k; i++) sum += loss[n - 1 - i];   /* worst k */
  if (k < n) sum += (m - k) * loss[n - 1 - k];   /* fractional boundary */
  free(loss);
  return sum / m;
}

/* Inverse standard normal CDF by bisection on Phi(x)=0.5*erfc(-x/sqrt2).
   Slow but bulletproof; bracket [-12,12] covers alpha in (0,1) to double
   precision. */
static double norm_inv(double alpha) {
  double lo = -12.0, hi = 12.0;
  for (int it = 0; it < 200; it++) {
    double mid = 0.5 * (lo + hi);
    if (0.5 * erfc(-mid / M_SQRT2) < alpha) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
}

double quant_var_parametric(double mu, double sigma, double alpha) {
  if (!(sigma >= 0.0) || !alpha_valid(alpha)) return NAN;
  return -mu + sigma * norm_inv(alpha);
}

double quant_es_parametric(double mu, double sigma, double alpha) {
  if (!(sigma >= 0.0) || !alpha_valid(alpha)) return NAN;
  double z = norm_inv(alpha);
  double phi = exp(-0.5 * z * z) / sqrt(2.0 * M_PI);
  return -mu + sigma * phi / (1.0 - alpha);
}

/* ---------- portfolio Greeks ---------- */

int quant_portfolio_greeks(const double *positions,
                           const QuantGreeks *greeks, int n,
                           QuantGreeks *out) {
  if (!out || n < 0 || (n > 0 && (!positions || !greeks))) return -1;
  QuantGreeks acc = {0.0, 0.0, 0.0, 0.0, 0.0};
  for (int i = 0; i < n; i++) {
    acc.delta += positions[i] * greeks[i].delta;
    acc.gamma += positions[i] * greeks[i].gamma;
    acc.vega  += positions[i] * greeks[i].vega;
    acc.theta += positions[i] * greeks[i].theta;
    acc.rho   += positions[i] * greeks[i].rho;
  }
  *out = acc;
  return 0;
}
