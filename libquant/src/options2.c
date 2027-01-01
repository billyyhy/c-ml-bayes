/* libquant advanced options module. Pure C, libm only.
   Research / education use. See quant_options2.h for conventions. */
#include "quant_options2.h"
#include "quant.h"
#include <math.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double Q_PI = 3.14159265358979323846;
static double ncdf(double x) { return 0.5 * erfc(-x / sqrt(2.0)); }
static double npdf(double x) { return exp(-0.5 * x * x) / sqrt(2.0 * Q_PI); }
static int valid_common(double S, double K, double T, double sigma) {
  return isfinite(S) && isfinite(K) && isfinite(T) && isfinite(sigma) &&
         S > 0.0 && K > 0.0 && T >= 0.0 && sigma >= 0.0;
}
static void d1d2(double S, double K, double T, double r, double q, double s,
                 double *d1, double *d2) {
  *d1 = (log(S / K) + (r - q + 0.5 * s * s) * T) / (s * sqrt(T));
  *d2 = *d1 - s * sqrt(T);
}

/* ================= RNG: xoshiro256** + Box-Muller ================= */
static uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t splitmix64(uint64_t *state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
void quant_rng_seed(QuantRng *rng, uint64_t seed) {
  uint64_t st = seed;
  for (int i = 0; i < 4; i++) rng->s[i] = splitmix64(&st);
  rng->spare = 0.0;
  rng->has_spare = 0;
}
uint64_t quant_rng_next_u64(QuantRng *rng) {
  uint64_t *s = rng->s;
  uint64_t result = rotl64(s[1] * 5ULL, 7) * 9ULL;
  uint64_t t = s[1] << 17;
  s[2] ^= s[0];
  s[3] ^= s[1];
  s[1] ^= s[2];
  s[0] ^= s[3];
  s[2] ^= t;
  s[3] = rotl64(s[3], 45);
  return result;
}
double quant_rng_uniform(QuantRng *rng) {
  /* top 53 bits -> [0,1) */
  return (double)(quant_rng_next_u64(rng) >> 11) * (1.0 / 9007199254740992.0);
}
double quant_rng_normal(QuantRng *rng) {
  if (rng->has_spare) {
    rng->has_spare = 0;
    return rng->spare;
  }
  double u1;
  do { u1 = quant_rng_uniform(rng); } while (u1 <= 0.0);
  double u2 = quant_rng_uniform(rng);
  double rad = sqrt(-2.0 * log(u1));
  double ang = 2.0 * Q_PI * u2;
  rng->spare = rad * sin(ang);
  rng->has_spare = 1;
  return rad * cos(ang);
}

/* ================= Monte Carlo multithreading =================
   Antithetic pairs are split into FIXED blocks of MC_BLOCK_PAIRS,
   independent of thread count.  Each block runs its own QuantRng
   seeded splitmix64(seed + block_index); block partial sum/sumsq
   are merged in block order.  Price and stderr are therefore
   bitwise identical for any thread count (including the OPENMP=0
   serial build).  This seed splitting means a given seed does NOT
   reproduce the pre-multithreading single-stream draws; the
   estimator's statistical properties are unchanged. */
#define MC_BLOCK_PAIRS 1024
static int mc_resolve_threads(int n_threads, long long work) {
#ifdef _OPENMP
  /* Below ~64k pair-steps the whole run is tens of microseconds;
     thread wake-up would cost as much as it saves.  (Bitwise result
     is unaffected either way: the block decomposition is fixed.) */
  if (work < 65536) return 1;
  if (n_threads <= 0) return omp_get_max_threads();
  return n_threads;
#else
  (void)n_threads; (void)work;
  return 1;
#endif
}
static void mc_block_rng(QuantRng *rng, uint64_t seed, int blk) {
  uint64_t st = seed + (uint64_t)blk;
  quant_rng_seed(rng, splitmix64(&st));
}

/* ================= Binomial tree (CRR) ================= */
static double binomial(double S, double K, double T, double r, double q,
                       double sigma, int is_call, int steps, int american) {
  if (!valid_common(S, K, T, sigma) || steps <= 0) return NAN;
  if (T == 0.0) return is_call ? fmax(S - K, 0.0) : fmax(K - S, 0.0);
  if (sigma == 0.0) {
    /* deterministic forward; American = max(intrinsic now, discounted
       intrinsic at expiry) is a simplification exact only at endpoints
       of a monotone path, which this is. */
    double fwd = S * exp((r - q) * T);
    double eur = exp(-r * T) * (is_call ? fmax(fwd - K, 0.0) : fmax(K - fwd, 0.0));
    if (!american) return eur;
    double now = is_call ? fmax(S - K, 0.0) : fmax(K - S, 0.0);
    return fmax(now, eur);
  }
  double dt = T / steps;
  double u = exp(sigma * sqrt(dt));
  double d = 1.0 / u;
  double p = (exp((r - q) * dt) - d) / (u - d);
  if (p < 0.0) p = 0.0;
  if (p > 1.0) p = 1.0;
  double disc = exp(-r * dt);
  double *v = (double *)malloc(sizeof(double) * (size_t)(steps + 1));
  if (!v) return NAN;
  for (int i = 0; i <= steps; i++) {
    double st = S * pow(u, 2.0 * i - steps); /* d^(steps-i) u^i */
    v[i] = is_call ? fmax(st - K, 0.0) : fmax(K - st, 0.0);
  }
  for (int step = steps - 1; step >= 0; step--) {
    for (int i = 0; i <= step; i++) {
      double cont = disc * (p * v[i + 1] + (1.0 - p) * v[i]);
      if (american) {
        double st = S * pow(u, 2.0 * i - step);
        double ex = is_call ? fmax(st - K, 0.0) : fmax(K - st, 0.0);
        v[i] = fmax(cont, ex);
      } else {
        v[i] = cont;
      }
    }
  }
  double price = v[0];
  free(v);
  return price;
}
double quant_american_option(double S, double K, double T, double r, double q,
                             double sigma, int is_call, int steps) {
  return binomial(S, K, T, r, q, sigma, is_call, steps, 1);
}
double quant_european_binomial(double S, double K, double T, double r, double q,
                               double sigma, int is_call, int steps) {
  return binomial(S, K, T, r, q, sigma, is_call, steps, 0);
}

/* ================= Barrier options (Reiner-Rubinstein) ================= */
/* Discounted E[payoff(exp(X))] with X ~ N(ln Seff + nu T, sigma^2 T),
   restricted to log-price in (lo, hi); lo/hi may be -inf/+inf.
   nu = r - q - sigma^2/2. This is the truncated Black-Scholes integral
   that the reflection principle combines for barrier options. */
static double trunc_payoff(double Seff, double K, double T, double r, double q,
                           double sigma, int is_call, double lo, double hi) {
  double s = sigma * sqrt(T);
  /* d_i(b) with strike exp(b); P(X > b) = N(d2(b)) */
  /* bounds for the payoff region intersected with (lo,hi) */
  double a = lo, b = hi;
  if (is_call) { if (log(K) > a) a = log(K); }
  else         { if (log(K) < b) b = log(K); }
  if (!(a < b)) return 0.0;
  /* helpers evaluated inline via lambdas-in-spirit: N(d1(x)), N(d2(x)) */
  double eq = Seff * exp(-q * T), er = K * exp(-r * T);
  if (is_call) {
    double d1a = (log(Seff) - a + (r - q + 0.5 * sigma * sigma) * T) / s;
    double d2a = d1a - s;
    double hi_term1 = 0.0, hi_term2 = 0.0;
    if (isfinite(b)) {
      double d1b = (log(Seff) - b + (r - q + 0.5 * sigma * sigma) * T) / s;
      hi_term1 = ncdf(d1b);
      hi_term2 = ncdf(d1b - s);
    }
    return eq * (ncdf(d1a) - hi_term1) - er * (ncdf(d2a) - hi_term2);
  } else {
    double d1b = (log(Seff) - b + (r - q + 0.5 * sigma * sigma) * T) / s;
    double d2b = d1b - s;
    double lo_term1 = 0.0, lo_term2 = 0.0;
    if (isfinite(a)) {
      double d1a = (log(Seff) - a + (r - q + 0.5 * sigma * sigma) * T) / s;
      lo_term1 = ncdf(-d1a);
      lo_term2 = ncdf(-(d1a - s));
    }
    return er * (ncdf(-d2b) - lo_term2) - eq * (ncdf(-d1b) - lo_term1);
  }
}
double quant_barrier_option(double S, double K, double T, double r, double q,
                            double sigma, int is_call, double H,
                            QuantBarrierType barrier_type) {
  if (!valid_common(S, K, T, sigma) || !(H > 0.0)) return NAN;
  int is_down = (barrier_type == QUANT_BARRIER_DOWN_IN ||
                 barrier_type == QUANT_BARRIER_DOWN_OUT);
  int is_in = (barrier_type == QUANT_BARRIER_DOWN_IN ||
               barrier_type == QUANT_BARRIER_UP_IN);
  if (!is_down && barrier_type != QUANT_BARRIER_UP_IN &&
      barrier_type != QUANT_BARRIER_UP_OUT) return NAN;
  double vanilla = is_call ? quant_bs_call(S, K, T, r, q, sigma)
                           : quant_bs_put(S, K, T, r, q, sigma);
  int breached = is_down ? (H >= S) : (H <= S);
  if (breached) return is_in ? vanilla : 0.0;
  if (T == 0.0) return is_in ? 0.0 : vanilla;
  double out;
  if (sigma < 1e-12) {
    /* deterministic monotone path S exp((r-q)t): breach iff endpoint
       (or start, already excluded) crosses H */
    double ST = S * exp((r - q) * T);
    int hits = is_down ? (ST <= H) : (ST >= H);
    out = hits ? 0.0 : vanilla;
  } else {
    double nu = r - q - 0.5 * sigma * sigma;
    double lo = is_down ? log(H) : -INFINITY;
    double hi = is_down ? INFINITY : log(H);
    double factor = pow(H / S, 2.0 * nu / (sigma * sigma));
    double main_term = trunc_payoff(S, K, T, r, q, sigma, is_call, lo, hi);
    double refl_term = trunc_payoff(H * H / S, K, T, r, q, sigma, is_call, lo, hi);
    out = main_term - factor * refl_term;
    if (out < 0.0) out = 0.0;          /* numeric guard, tiny negatives */
    if (out > vanilla) out = vanilla;  /* numeric guard */
  }
  /* in defined as vanilla - out: parity exact by construction */
  return is_in ? vanilla - out : out;
}

/* ================= Asian options ================= */
double quant_asian_geometric(double S, double K, double T, double r, double q,
                             double sigma, int is_call) {
  if (!valid_common(S, K, T, sigma)) return NAN;
  if (T == 0.0) return is_call ? fmax(S - K, 0.0) : fmax(K - S, 0.0);
  double nu = r - q - 0.5 * sigma * sigma;
  double m = log(S) + 0.5 * nu * T;       /* mean of ln G */
  double var = sigma * sigma * T / 3.0;   /* variance of ln G */
  double F = exp(m + 0.5 * var);          /* E[G] */
  if (var <= 0.0) {
    double intr = is_call ? fmax(F - K, 0.0) : fmax(K - F, 0.0);
    return exp(-r * T) * intr;
  }
  double sv = sqrt(var);
  double d1 = (log(F / K) + 0.5 * var) / sv;
  double d2 = d1 - sv;
  if (is_call) return exp(-r * T) * (F * ncdf(d1) - K * ncdf(d2));
  return exp(-r * T) * (K * ncdf(-d2) - F * ncdf(-d1));
}
static void asian_block(double S, double K, int is_call, int n_steps,
                        double drift, double vol, uint64_t seed, int blk,
                        int lo, int hi, double *sum_out, double *sumsq_out) {
  QuantRng rng;
  mc_block_rng(&rng, seed, blk);
  double sum = 0.0, sumsq = 0.0;
  for (int p = lo; p < hi; p++) {
    double s_pos = S, s_neg = S, avg_pos = 0.0, avg_neg = 0.0;
    for (int i = 0; i < n_steps; i++) {
      double z = quant_rng_normal(&rng);
      s_pos *= exp(drift + vol * z);
      s_neg *= exp(drift - vol * z);
      avg_pos += s_pos;
      avg_neg += s_neg;
    }
    avg_pos /= n_steps;
    avg_neg /= n_steps;
    double pay_pos = is_call ? fmax(avg_pos - K, 0.0) : fmax(K - avg_pos, 0.0);
    double pay_neg = is_call ? fmax(avg_neg - K, 0.0) : fmax(K - avg_neg, 0.0);
    double sample = 0.5 * (pay_pos + pay_neg);
    sum += sample;
    sumsq += sample * sample;
  }
  *sum_out = sum;
  *sumsq_out = sumsq;
}
double quant_asian_arithmetic_mc_mt(double S, double K, double T, double r,
                                    double q, double sigma, int is_call,
                                    int n_paths, int n_steps, uint64_t seed,
                                    double *stderr_out, int n_threads) {
  if (stderr_out) *stderr_out = NAN;
  if (!valid_common(S, K, T, sigma) || n_paths < 2 || n_steps <= 0) return NAN;
  int n_pairs = n_paths / 2;
  double dt = T / n_steps;
  double drift = (r - q - 0.5 * sigma * sigma) * dt;
  double vol = sigma * sqrt(dt);
  int nt = mc_resolve_threads(n_threads, (long long)n_pairs * n_steps);
  (void)nt; /* used by the pragma; silences OPENMP=0 unused warning */
  int n_blocks = (n_pairs + MC_BLOCK_PAIRS - 1) / MC_BLOCK_PAIRS;
  double sum = 0.0, sumsq = 0.0;
  double *partial = (double *)malloc(2 * (size_t)n_blocks * sizeof(double));
  if (partial) {
#pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt > 1 && n_blocks > 1)
    for (int blk = 0; blk < n_blocks; blk++) {
      int lo = blk * MC_BLOCK_PAIRS;
      int hi = lo + MC_BLOCK_PAIRS < n_pairs ? lo + MC_BLOCK_PAIRS : n_pairs;
      asian_block(S, K, is_call, n_steps, drift, vol, seed, blk, lo, hi,
                  &partial[2 * blk], &partial[2 * blk + 1]);
    }
    for (int blk = 0; blk < n_blocks; blk++) { /* merge in block order */
      sum += partial[2 * blk];
      sumsq += partial[2 * blk + 1];
    }
    free(partial);
  } else { /* allocation failure: same blocks, same order, serially */
    for (int blk = 0; blk < n_blocks; blk++) {
      int lo = blk * MC_BLOCK_PAIRS;
      int hi = lo + MC_BLOCK_PAIRS < n_pairs ? lo + MC_BLOCK_PAIRS : n_pairs;
      double bs, bss;
      asian_block(S, K, is_call, n_steps, drift, vol, seed, blk, lo, hi,
                  &bs, &bss);
      sum += bs;
      sumsq += bss;
    }
  }
  double mean = sum / n_pairs;
  double disc = exp(-r * T);
  if (stderr_out && n_pairs > 1) {
    double var = (sumsq - n_pairs * mean * mean) / (n_pairs - 1);
    if (var < 0.0) var = 0.0;
    *stderr_out = disc * sqrt(var / n_pairs);
  }
  return disc * mean;
}
double quant_asian_arithmetic_mc(double S, double K, double T, double r,
                                 double q, double sigma, int is_call,
                                 int n_paths, int n_steps, uint64_t seed,
                                 double *stderr_out) {
  /* Pure computation, no callbacks: parallel by default. */
  return quant_asian_arithmetic_mc_mt(S, K, T, r, q, sigma, is_call,
                                      n_paths, n_steps, seed, stderr_out, 0);
}

/* ================= Lookback (fixed strike, GSG) & digital ================= */
double quant_lookback_fixed(double S, double K, double T, double r, double q,
                            double sigma, int is_call) {
  if (!valid_common(S, K, T, sigma)) return NAN;
  if (T == 0.0) return is_call ? fmax(S - K, 0.0) : fmax(K - S, 0.0);
  if (sigma < 1e-12) {
    /* deterministic monotone path: extremum at an endpoint */
    double ST = S * exp((r - q) * T);
    double ext = is_call ? fmax(S, ST) : fmin(S, ST);
    double intr = is_call ? fmax(ext - K, 0.0) : fmax(K - ext, 0.0);
    return exp(-r * T) * intr;
  }
  double s = sigma * sqrt(T);
  double nu = r - q - 0.5 * sigma * sigma;
  double alpha = 2.0 * nu / (sigma * sigma);
  double beta = alpha + 1.0; /* = 2(r-q)/sigma^2 */
  double disc = exp(-r * T);
  if (is_call) {
    double b = fmax(K, S);
    double base = fmax(S - K, 0.0);
    double d1, d2;
    d1d2(S, b, T, r, q, sigma, &d1, &d2);
    double price = disc * base + S * exp(-q * T) * ncdf(d1)
                 - b * disc * ncdf(d2);
    if (fabs(beta) < 1e-10) { /* r == q limit */
      double a = log(S) - nu * T, x0 = log(b);
      double arg = (a - x0) / s;
      price += disc * S * ((a - x0) * ncdf(arg) + s * npdf(arg));
    } else {
      double arg = (log(S / b) - nu * T) / s;
      price += disc / beta * (S * exp((r - q) * T) * ncdf(d1)
                              - b * pow(b / S, alpha) * ncdf(arg));
    }
    return price;
  } else {
    double b = fmin(K, S);
    double base = fmax(K - S, 0.0);
    double d1, d2;
    d1d2(S, b, T, r, q, sigma, &d1, &d2);
    double price = disc * base + b * disc * ncdf(-d2)
                 - S * exp(-q * T) * ncdf(-d1);
    if (fabs(beta) < 1e-10) { /* r == q limit */
      double a = log(S) - nu * T, x1 = log(b);
      double arg = (x1 - a) / s;
      price += disc * S * ((x1 - a) * ncdf(arg) + s * npdf(arg));
    } else {
      double arg = (log(b / S) + nu * T) / s;
      price += disc / beta * (b * pow(b / S, alpha) * ncdf(arg)
                              - S * exp((r - q) * T) * ncdf(-d1));
    }
    return price;
  }
}
double quant_digital_call(double S, double K, double T, double r, double q,
                          double sigma, double cash) {
  if (!valid_common(S, K, T, sigma)) return NAN;
  if (T == 0.0 || sigma == 0.0) {
    double ST = S * exp((r - q) * T);
    return exp(-r * T) * cash * (ST > K ? 1.0 : 0.0);
  }
  double d1, d2;
  d1d2(S, K, T, r, q, sigma, &d1, &d2);
  (void)d1;
  return cash * exp(-r * T) * ncdf(d2);
}
double quant_digital_put(double S, double K, double T, double r, double q,
                         double sigma, double cash) {
  if (!valid_common(S, K, T, sigma)) return NAN;
  if (T == 0.0 || sigma == 0.0) {
    double ST = S * exp((r - q) * T);
    return exp(-r * T) * cash * (ST < K ? 1.0 : 0.0);
  }
  double d1, d2;
  d1d2(S, K, T, r, q, sigma, &d1, &d2);
  (void)d1;
  return cash * exp(-r * T) * ncdf(-d2);
}

/* ================= Payoff combinations ================= */
double quant_payoff_straddle(double S_T, double K) { return fabs(S_T - K); }
double quant_payoff_strangle(double S_T, double K1, double K2) {
  return fmax(K1 - S_T, 0.0) + fmax(S_T - K2, 0.0);
}
double quant_payoff_bull_call_spread(double S_T, double K1, double K2) {
  return fmax(S_T - K1, 0.0) - fmax(S_T - K2, 0.0);
}
double quant_payoff_butterfly(double S_T, double K1, double K2, double K3) {
  return fmax(S_T - K1, 0.0) - 2.0 * fmax(S_T - K2, 0.0)
       + fmax(S_T - K3, 0.0);
}

/* ================= SVI ================= */
double quant_svi_total_var(const QuantSVIParams *p, double k) {
  if (!p) return NAN;
  double d = k - p->m;
  return p->a + p->b * p->rho * d + p->b * sqrt(d * d + p->sigma * p->sigma);
}
typedef struct { const double *k, *w; int n; } SviFitCtx;
static void svi_unpack(const double x[5], QuantSVIParams *p) {
  p->a = x[0];
  p->b = exp(x[1]);
  p->rho = tanh(x[2]);
  p->m = x[3];
  p->sigma = exp(x[4]);
}
static double svi_objective(const double x[5], const SviFitCtx *ctx) {
  if (x[1] < -14.0 || x[1] > 6.0 || x[4] < -14.0 || x[4] > 4.0 ||
      fabs(x[0]) > 1e4 || fabs(x[3]) > 1e3)
    return 1e100;
  QuantSVIParams p;
  svi_unpack(x, &p);
  double sse = 0.0;
  for (int i = 0; i < ctx->n; i++) {
    double diff = quant_svi_total_var(&p, ctx->k[i]) - ctx->w[i];
    sse += diff * diff;
  }
  return isfinite(sse) ? sse : 1e100;
}
/* Nelder-Mead in 5D. x0 in/out (best point), step[i] initial simplex
   offsets. Returns best objective value. */
static double nelder_mead_5(double x0[5], const double step[5],
                            const SviFitCtx *ctx, int max_iter) {
  enum { N = 5 };
  double simplex[N + 1][N], f[N + 1];
  for (int i = 0; i <= N; i++) {
    for (int j = 0; j < N; j++) simplex[i][j] = x0[j];
    if (i > 0) simplex[i][i - 1] += step[i - 1];
    f[i] = svi_objective(simplex[i], ctx);
  }
  for (int iter = 0; iter < max_iter; iter++) {
    /* sort vertices by f ascending (insertion sort, N small) */
    for (int i = 1; i <= N; i++) {
      double fv = f[i], xv[N];
      for (int j = 0; j < N; j++) xv[j] = simplex[i][j];
      int t = i - 1;
      while (t >= 0 && f[t] > fv) {
        f[t + 1] = f[t];
        for (int j = 0; j < N; j++) simplex[t + 1][j] = simplex[t][j];
        t--;
      }
      f[t + 1] = fv;
      for (int j = 0; j < N; j++) simplex[t + 1][j] = xv[j];
    }
    /* convergence: simplex diameter */
    double diam = 0.0;
    for (int i = 1; i <= N; i++)
      for (int j = 0; j < N; j++)
        diam = fmax(diam, fabs(simplex[i][j] - simplex[0][j]));
    if (diam < 1e-13) break;
    double centroid[N] = {0, 0, 0, 0, 0};
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++) centroid[j] += simplex[i][j] / N;
    double xr[N], xe[N], xc[N];
    for (int j = 0; j < N; j++)
      xr[j] = centroid[j] + (centroid[j] - simplex[N][j]); /* reflect */
    double fr = svi_objective(xr, ctx);
    if (fr < f[0]) {
      for (int j = 0; j < N; j++)
        xe[j] = centroid[j] + 2.0 * (centroid[j] - simplex[N][j]);
      double fe = svi_objective(xe, ctx);
      if (fe < fr) {
        for (int j = 0; j < N; j++) simplex[N][j] = xe[j];
        f[N] = fe;
      } else {
        for (int j = 0; j < N; j++) simplex[N][j] = xr[j];
        f[N] = fr;
      }
    } else if (fr < f[N - 1]) {
      for (int j = 0; j < N; j++) simplex[N][j] = xr[j];
      f[N] = fr;
    } else {
      int outside = fr < f[N];
      for (int j = 0; j < N; j++)
        xc[j] = centroid[j] + 0.5 * ((outside ? xr[j] : simplex[N][j])
                                     - centroid[j]);
      double fc = svi_objective(xc, ctx);
      if (fc < fmin(fr, f[N])) {
        for (int j = 0; j < N; j++) simplex[N][j] = xc[j];
        f[N] = fc;
      } else { /* shrink toward best */
        for (int i = 1; i <= N; i++) {
          for (int j = 0; j < N; j++)
            simplex[i][j] = simplex[0][j] + 0.5 * (simplex[i][j] - simplex[0][j]);
          f[i] = svi_objective(simplex[i], ctx);
        }
      }
    }
  }
  int best = 0;
  for (int i = 1; i <= N; i++) if (f[i] < f[best]) best = i;
  for (int j = 0; j < N; j++) x0[j] = simplex[best][j];
  return f[best];
}
int quant_svi_fit(const double *k, const double *w, int n,
                  QuantSVIParams *params_out) {
  if (!k || !w || !params_out || n < 5) return -1;
  double wmin = INFINITY, k_at_min = 0.0;
  for (int i = 0; i < n; i++) {
    if (!isfinite(k[i]) || !isfinite(w[i])) return -1;
    if (w[i] < wmin) { wmin = w[i]; k_at_min = k[i]; }
  }
  SviFitCtx ctx = {k, w, n};
  /* multi-restart initial guesses */
  static const double b0s[3] = {0.05, 0.2, 0.5};
  static const double rho0s[3] = {-0.5, 0.0, 0.3};
  static const double sig0s[2] = {0.1, 0.35};
  double best_x[5] = {0, 0, 0, 0, 0}, best_f = INFINITY;
  for (int ib = 0; ib < 3; ib++)
    for (int ir = 0; ir < 3; ir++)
      for (int is = 0; is < 2; is++) {
        double x[5] = {wmin - b0s[ib] * sig0s[is], log(b0s[ib]),
                       atanh(rho0s[ir]), k_at_min, log(sig0s[is])};
        double step[5] = {0.2 * fabs(wmin) + 0.005, 0.5, 0.5, 0.1, 0.5};
        double fv = nelder_mead_5(x, step, &ctx, 3000);
        if (fv < best_f) {
          best_f = fv;
          for (int j = 0; j < 5; j++) best_x[j] = x[j];
        }
      }
  /* polish with shrinking simplexes */
  for (int round = 0; round < 4; round++) {
    double scale = pow(0.1, round + 1);
    double step[5] = {0.01 * scale + 1e-9, 0.1 * scale, 0.1 * scale,
                      0.02 * scale, 0.1 * scale};
    best_f = nelder_mead_5(best_x, step, &ctx, 3000);
  }
  (void)best_f;
  svi_unpack(best_x, params_out);
  return 0;
}
int quant_svi_check_butterfly(const QuantSVIParams *p, double k_min,
                              double k_max, int n_grid, double *min_g_out) {
  if (min_g_out) *min_g_out = NAN;
  if (!p || !(k_max > k_min) || n_grid < 2 || !(p->b >= 0.0) ||
      !(p->sigma > 0.0) || fabs(p->rho) >= 1.0) return -1;
  double min_g = INFINITY;
  int ok = 1;
  for (int i = 0; i < n_grid; i++) {
    double k = k_min + (k_max - k_min) * i / (n_grid - 1);
    double d = k - p->m;
    double root = sqrt(d * d + p->sigma * p->sigma);
    double w = quant_svi_total_var(p, k);
    if (!(w > 0.0)) { ok = 0; min_g = fmin(min_g, -1.0); continue; }
    double wp = p->b * p->rho + p->b * d / root;
    double wpp = p->b * p->sigma * p->sigma / (root * root * root);
    double t1 = 1.0 - k * wp / (2.0 * w);
    double g = t1 * t1 - 0.25 * wp * wp * (1.0 / w + 0.25) + 0.5 * wpp;
    if (g < min_g) min_g = g;
    if (g < -1e-12) ok = 0;
  }
  if (min_g_out) *min_g_out = min_g;
  return ok;
}
int quant_svi_check_calendar(const QuantSVIParams *params, const double *T,
                             int n_slices, double k_min, double k_max,
                             int n_grid) {
  if (!params || !T || n_slices < 1 || !(k_max > k_min) || n_grid < 2)
    return -1;
  for (int i = 1; i < n_slices; i++)
    if (!(T[i] > T[i - 1])) return -1;
  for (int g = 0; g < n_grid; g++) {
    double k = k_min + (k_max - k_min) * g / (n_grid - 1);
    double prev = quant_svi_total_var(&params[0], k);
    if (!(prev > 0.0)) return 0;
    for (int i = 1; i < n_slices; i++) {
      double w = quant_svi_total_var(&params[i], k);
      if (!(w > 0.0) || w < prev - 1e-14) return 0;
      prev = w;
    }
  }
  return 1;
}

/* ================= Heston Monte Carlo ================= */
static void heston_block(double S, double K, double r, double q,
                         double v0, double kappa, double theta, double xi,
                         double rho, double rho_perp, int n_steps,
                         double dt, double sqrt_dt, uint64_t seed, int blk,
                         int lo, int hi, double *sum_out,
                         double *sumsq_out) {
  QuantRng rng;
  mc_block_rng(&rng, seed, blk);
  double sum = 0.0, sumsq = 0.0;
  for (int p = lo; p < hi; p++) {
    double lnS[2] = {log(S), log(S)};
    double v[2] = {v0, v0};
    for (int i = 0; i < n_steps; i++) {
      double z1 = quant_rng_normal(&rng);
      double z_ind = quant_rng_normal(&rng);
      double z2 = rho * z1 + rho_perp * z_ind;
      for (int a = 0; a < 2; a++) {
        double sign = a == 0 ? 1.0 : -1.0; /* antithetic pair */
        double v_pos = fmax(v[a], 0.0);    /* full truncation */
        double sv = sqrt(v_pos);
        lnS[a] += (r - q - 0.5 * v_pos) * dt + sv * sqrt_dt * sign * z1;
        v[a] += kappa * (theta - v_pos) * dt
              + xi * sv * sqrt_dt * sign * z2;
      }
    }
    double sample = 0.5 * (fmax(exp(lnS[0]) - K, 0.0)
                           + fmax(exp(lnS[1]) - K, 0.0));
    sum += sample;
    sumsq += sample * sample;
  }
  *sum_out = sum;
  *sumsq_out = sumsq;
}
double quant_heston_call_mc_mt(double S, double K, double T, double r,
                               double q, double v0, double kappa,
                               double theta, double xi, double rho,
                               int n_paths, int n_steps, uint64_t seed,
                               double *stderr_out, int n_threads) {
  if (stderr_out) *stderr_out = NAN;
  if (!(S > 0.0) || !(K > 0.0) || !(T >= 0.0) || !(v0 >= 0.0) ||
      !(kappa >= 0.0) || !(theta >= 0.0) || !(xi >= 0.0) ||
      fabs(rho) > 1.0 || n_paths < 2 || n_steps <= 0) return NAN;
  if (T == 0.0) {
    if (stderr_out) *stderr_out = 0.0;
    return fmax(S - K, 0.0);
  }
  int n_pairs = n_paths / 2;
  double dt = T / n_steps;
  double sqrt_dt = sqrt(dt);
  double rho_perp = sqrt(fmax(0.0, 1.0 - rho * rho));
  int nt = mc_resolve_threads(n_threads, (long long)n_pairs * n_steps);
  (void)nt; /* used by the pragma; silences OPENMP=0 unused warning */
  int n_blocks = (n_pairs + MC_BLOCK_PAIRS - 1) / MC_BLOCK_PAIRS;
  double sum = 0.0, sumsq = 0.0;
  double *partial = (double *)malloc(2 * (size_t)n_blocks * sizeof(double));
  if (partial) {
#pragma omp parallel for schedule(dynamic,1) num_threads(nt) if(nt > 1 && n_blocks > 1)
    for (int blk = 0; blk < n_blocks; blk++) {
      int lo = blk * MC_BLOCK_PAIRS;
      int hi = lo + MC_BLOCK_PAIRS < n_pairs ? lo + MC_BLOCK_PAIRS : n_pairs;
      heston_block(S, K, r, q, v0, kappa, theta, xi, rho, rho_perp,
                   n_steps, dt, sqrt_dt, seed, blk, lo, hi,
                   &partial[2 * blk], &partial[2 * blk + 1]);
    }
    for (int blk = 0; blk < n_blocks; blk++) { /* merge in block order */
      sum += partial[2 * blk];
      sumsq += partial[2 * blk + 1];
    }
    free(partial);
  } else { /* allocation failure: same blocks, same order, serially */
    for (int blk = 0; blk < n_blocks; blk++) {
      int lo = blk * MC_BLOCK_PAIRS;
      int hi = lo + MC_BLOCK_PAIRS < n_pairs ? lo + MC_BLOCK_PAIRS : n_pairs;
      double bs, bss;
      heston_block(S, K, r, q, v0, kappa, theta, xi, rho, rho_perp,
                   n_steps, dt, sqrt_dt, seed, blk, lo, hi, &bs, &bss);
      sum += bs;
      sumsq += bss;
    }
  }
  double mean = sum / n_pairs;
  double disc = exp(-r * T);
  if (stderr_out && n_pairs > 1) {
    double var = (sumsq - n_pairs * mean * mean) / (n_pairs - 1);
    if (var < 0.0) var = 0.0;
    *stderr_out = disc * sqrt(var / n_pairs);
  }
  return disc * mean;
}
double quant_heston_call_mc(double S, double K, double T, double r, double q,
                            double v0, double kappa, double theta, double xi,
                            double rho, int n_paths, int n_steps,
                            uint64_t seed, double *stderr_out) {
  /* Pure computation, no callbacks: parallel by default. */
  return quant_heston_call_mc_mt(S, K, T, r, q, v0, kappa, theta, xi, rho,
                                 n_paths, n_steps, seed, stderr_out, 0);
}

/* ================= Merton jump-diffusion ================= */
static double merton(double S, double K, double T, double r, double q,
                     double sigma, double lambda, double mu_j,
                     double sigma_j, int is_call) {
  if (!valid_common(S, K, T, sigma) || !(lambda >= 0.0) ||
      !(sigma_j >= 0.0) || !isfinite(mu_j)) return NAN;
  if (T == 0.0) return is_call ? fmax(S - K, 0.0) : fmax(K - S, 0.0);
  if (lambda == 0.0)
    return is_call ? quant_bs_call(S, K, T, r, q, sigma)
                   : quant_bs_put(S, K, T, r, q, sigma);
  double kappa_j = exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0;
  double lambda_p = lambda * (1.0 + kappa_j);
  double mean_n = lambda_p * T;
  double weight = exp(-mean_n); /* Poisson pmf at n = 0 */
  double price = 0.0, cum_weight = 0.0;
  for (int n = 0; n < 10000; n++) {
    double var_n = sigma * sigma + n * sigma_j * sigma_j / T;
    double sigma_n = sqrt(var_n);
    double r_n = r - lambda * kappa_j + n * log1p(kappa_j) / T;
    double term = is_call ? quant_bs_call(S, K, T, r_n, q, sigma_n)
                          : quant_bs_put(S, K, T, r_n, q, sigma_n);
    price += weight * term;
    cum_weight += weight;
    if (n > mean_n && 1.0 - cum_weight < 1e-14) break;
    weight *= mean_n / (n + 1);
  }
  return price;
}
double quant_merton_call(double S, double K, double T, double r, double q,
                         double sigma, double lambda, double mu_j,
                         double sigma_j) {
  return merton(S, K, T, r, q, sigma, lambda, mu_j, sigma_j, 1);
}
double quant_merton_put(double S, double K, double T, double r, double q,
                        double sigma, double lambda, double mu_j,
                        double sigma_j) {
  return merton(S, K, T, r, q, sigma, lambda, mu_j, sigma_j, 0);
}

/* ================= Dupire local volatility ================= */
double quant_dupire_local_vol(const double *K, int nK, const double *T, int nT,
                              const double *C, double r, double q,
                              int it, int ik) {
  if (!K || !T || !C || nK < 3 || nT < 2) return NAN;
  if (it < 0 || it >= nT || ik < 0 || ik >= nK) return NAN;
  for (int i = 1; i < nK; i++) if (!(K[i] > K[i - 1])) return NAN;
  for (int i = 1; i < nT; i++) if (!(T[i] > T[i - 1])) return NAN;
  double c = C[it * nK + ik];
  /* C_T: central interior, one-sided at edges */
  double cT;
  if (it == 0)
    cT = (C[nK + ik] - c) / (T[1] - T[0]);
  else if (it == nT - 1)
    cT = (c - C[(it - 1) * nK + ik]) / (T[it] - T[it - 1]);
  else
    cT = (C[(it + 1) * nK + ik] - C[(it - 1) * nK + ik])
       / (T[it + 1] - T[it - 1]);
  /* C_K and C_KK: three-point formulas (non-uniform spacing allowed) */
  int i0 = ik == 0 ? 0 : (ik == nK - 1 ? nK - 3 : ik - 1);
  double x0 = K[i0], x1 = K[i0 + 1], x2 = K[i0 + 2];
  double y0 = C[it * nK + i0], y1 = C[it * nK + i0 + 1], y2 = C[it * nK + i0 + 2];
  double x = K[ik];
  /* Lagrange quadratic derivative at x */
  double cK = y0 * (2.0 * x - x1 - x2) / ((x0 - x1) * (x0 - x2))
            + y1 * (2.0 * x - x0 - x2) / ((x1 - x0) * (x1 - x2))
            + y2 * (2.0 * x - x0 - x1) / ((x2 - x0) * (x2 - x1));
  double cKK = 2.0 * (y0 / ((x0 - x1) * (x0 - x2))
                    + y1 / ((x1 - x0) * (x1 - x2))
                    + y2 / ((x2 - x0) * (x2 - x1)));
  double numer = cT + (r - q) * x * cK + q * c;
  double denom = 0.5 * x * x * cKK;
  if (!(denom > 0.0) || !(numer >= 0.0)) return NAN;
  return sqrt(numer / denom);
}

/* ================= Higher-order Greeks ================= */
void quant_bs_greeks2(double S, double K, double T, double r, double q,
                      double sigma, int is_call, QuantGreeks2 *g) {
  if (!g) return;
  g->vanna = g->volga = g->charm = NAN;
  if (!valid_common(S, K, T, sigma) || T == 0.0 || sigma == 0.0) return;
  double d1, d2;
  d1d2(S, K, T, r, q, sigma, &d1, &d2);
  double eq = exp(-q * T);
  double phi = npdf(d1);
  double vega = S * eq * phi * sqrt(T);
  g->vanna = -eq * phi * d2 / sigma;
  g->volga = vega * d1 * d2 / sigma;
  double dd1_dT = (r - q) / (sigma * sqrt(T)) - d2 / (2.0 * T);
  if (is_call)
    g->charm = q * eq * ncdf(d1) - eq * phi * dd1_dT;
  else
    g->charm = -q * eq * ncdf(-d1) - eq * phi * dd1_dT;
}
