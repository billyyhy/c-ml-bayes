#ifndef QUANT_OPTIONS2_H
#define QUANT_OPTIONS2_H
/* libquant advanced options module (options2): pure C, libm only.
   Research / education use only; not trading advice.

   Conventions shared by all pricers unless stated otherwise:
     S     spot price (> 0)
     K     strike price (> 0)
     T     time to expiry in years (>= 0)
     r     continuously compounded risk-free rate
     q     continuously compounded dividend yield
     sigma Black-Scholes volatility (>= 0)
     is_call  nonzero = call, zero = put
   Prices are present values in the same currency units as S and K.
   Invalid inputs (non-positive S/K, negative T/sigma, bad enum, ...)
   return NAN (or -1 for int-returning functions). */
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* ---------- 11. RNG: xoshiro256** + Box-Muller (no rand()) ---------- */
/* Deterministic given the seed: same seed => identical stream on any
   platform (integer arithmetic only for the uniform generator). */
typedef struct {
  uint64_t s[4];
  double spare;    /* cached second Box-Muller normal */
  int has_spare;
} QuantRng;
/* Seed the generator (splitmix64 expansion of `seed`; seed 0 is fine). */
void quant_rng_seed(QuantRng *rng, uint64_t seed);
/* Next raw 64-bit unsigned integer. */
uint64_t quant_rng_next_u64(QuantRng *rng);
/* Uniform double in [0, 1) with 53 random bits. */
double quant_rng_uniform(QuantRng *rng);
/* Standard normal via Box-Muller (polar spare cached in the struct). */
double quant_rng_normal(QuantRng *rng);

/* ---------- 1. Binomial tree (Cox-Ross-Rubinstein) ---------- */
/* American option, CRR tree with `steps` time steps, early exercise
   checked at every node. Returns the price. Memory O(steps).
   Convergence is O(1/steps) and oscillatory; steps >= 500 typical. */
double quant_american_option(double S, double K, double T, double r,
                             double q, double sigma, int is_call, int steps);
/* European option on the same CRR tree (no early exercise); converges
   to the Black-Scholes price as steps -> infinity. For comparison. */
double quant_european_binomial(double S, double K, double T, double r,
                               double q, double sigma, int is_call, int steps);

/* ---------- 2. Barrier options (Reiner-Rubinstein) ---------- */
typedef enum {
  QUANT_BARRIER_DOWN_IN = 0,  /* knock-in  when spot falls to H (H < S) */
  QUANT_BARRIER_DOWN_OUT = 1, /* knock-out when spot falls to H (H < S) */
  QUANT_BARRIER_UP_IN = 2,    /* knock-in  when spot rises to H (H > S) */
  QUANT_BARRIER_UP_OUT = 3    /* knock-out when spot rises to H (H > S) */
} QuantBarrierType;
/* Continuously monitored barrier, no rebate. H is the barrier level.
   The knock-out leg is priced with the Reiner-Rubinstein closed form
   (reflection principle); the knock-in leg is DEFINED as
   vanilla - knock-out, so in + out = vanilla holds to machine
   precision by construction. If the barrier is already breached
   (down: H >= S, up: H <= S) knock-out = 0 and knock-in = vanilla. */
double quant_barrier_option(double S, double K, double T, double r, double q,
                            double sigma, int is_call, double H,
                            QuantBarrierType barrier_type);

/* ---------- 3. Asian options ---------- */
/* Geometric-average Asian, CONTINUOUS averaging over [0, T], exact
   lognormal closed form: ln G ~ N(ln S + (r-q-sigma^2/2) T/2,
   sigma^2 T/3) where G is the geometric average of the spot. */
double quant_asian_geometric(double S, double K, double T, double r,
                             double q, double sigma, int is_call);
/* Arithmetic-average Asian by Monte Carlo, DISCRETE averaging at
   n_steps equally spaced dates t_i = i*T/n_steps, i = 1..n_steps
   (spot at t=0 excluded). Antithetic variates: paths come in +/- pairs.
   n_paths is the TOTAL number of paths (rounded down to even);
   each antithetic pair mean is one sample for the standard error.
   stderr_out (may be NULL) receives the Monte Carlo standard error
   of the returned price. Same seed => identical result.
   Multithreading: the plain function runs in parallel by default
   (OpenMP build; pure computation, no callbacks).  The _mt variant
   takes n_threads (<= 0 = all cores, 1 = single-threaded).
   Antithetic pairs are split into FIXED blocks of 1024 pairs,
   independent of thread count; each block has its own QuantRng
   seeded by splitmix64(seed + block_index), and block partial
   sum/sumsq are merged in block order, so price and stderr are
   bitwise identical for any thread count.  NOTE (seed-stream
   change): because of this block seed splitting, the same seed no
   longer reproduces the pre-multithreading single-stream result
   bit-for-bit -- the estimator and its statistical properties are
   unchanged, but the particular random draws differ. */
double quant_asian_arithmetic_mc(double S, double K, double T, double r,
                                 double q, double sigma, int is_call,
                                 int n_paths, int n_steps, uint64_t seed,
                                 double *stderr_out);
double quant_asian_arithmetic_mc_mt(double S, double K, double T, double r,
                                    double q, double sigma, int is_call,
                                    int n_paths, int n_steps, uint64_t seed,
                                    double *stderr_out, int n_threads);

/* ---------- 4. Lookback (fixed strike) and digital options ---------- */
/* Fixed-strike lookback, continuous monitoring, Goldman-Sosin-Gatto
   closed form. Call payoff max(max_t S_t - K, 0);
   put payoff max(K - min_t S_t, 0). Always >= the vanilla price. */
double quant_lookback_fixed(double S, double K, double T, double r,
                            double q, double sigma, int is_call);
/* Cash-or-nothing digital: pays `cash` at expiry if S_T > K (call)
   or S_T < K (put), else 0. Price = cash * exp(-rT) * N(+/-d2).
   Note: digital call (cash=1) = -d(vanilla call)/dK. */
double quant_digital_call(double S, double K, double T, double r, double q,
                          double sigma, double cash);
double quant_digital_put(double S, double K, double T, double r, double q,
                         double sigma, double cash);

/* ---------- 5. Payoff combinations (expiry payoff, undiscounted,
              excluding any premium paid) ---------- */
/* Long call + long put, same strike K: |S_T - K|. */
double quant_payoff_straddle(double S_T, double K);
/* Long put struck K1 + long call struck K2 (K1 < K2). */
double quant_payoff_strangle(double S_T, double K1, double K2);
/* Long call K1, short call K2 (K1 < K2): capped upside. */
double quant_payoff_bull_call_spread(double S_T, double K1, double K2);
/* Long 1 call K1, short 2 calls K2, long 1 call K3 (K1 < K2 < K3);
   tent-shaped, peak at K2 when strikes are equally spaced. */
double quant_payoff_butterfly(double S_T, double K1, double K2, double K3);

/* ---------- 6. SVI volatility surface (raw SVI) ---------- */
/* Total variance as a function of log-moneyness k = ln(K/F):
     w(k) = a + b*rho*(k-m) + b*sqrt((k-m)^2 + sigma^2)
   a: level, b >= 0: wing slope scale, rho in (-1,1): skew,
   m: shift, sigma > 0: smile curvature / ATM smoothing. */
typedef struct {
  double a, b, rho, m, sigma;
} QuantSVIParams;
/* Raw SVI total variance w(k) (dimensionless; implied vol = sqrt(w/T)). */
double quant_svi_total_var(const QuantSVIParams *params, double k);
/* Least-squares fit of raw SVI to n points (k[i], w[i]) by Nelder-Mead
   (hand-written, multi-restart) over transformed parameters enforcing
   b > 0, |rho| < 1, sigma > 0. Returns 0 on success, -1 on invalid
   input (n < 5, NULL, non-finite data). Fit quality is the caller's
   to check via quant_svi_total_var residuals. */
int quant_svi_fit(const double *k, const double *w, int n,
                  QuantSVIParams *params_out);
/* Butterfly-arbitrage check for one SVI slice: Gatheral's g(k) >= 0
   (and w(k) > 0) on an n_grid-point grid over [k_min, k_max].
   Returns 1 if arbitrage-free on the grid, 0 if a violation is found,
   -1 on invalid input. min_g_out (may be NULL) receives min g(k).
   Grid check only: violations between grid points are not detected. */
int quant_svi_check_butterfly(const QuantSVIParams *params,
                              double k_min, double k_max, int n_grid,
                              double *min_g_out);
/* Calendar-arbitrage check across n_slices expiry slices: total
   variance must be non-decreasing in T at every k on the grid.
   params[i] is the SVI slice for maturity T[i]; T must be strictly
   increasing. Returns 1 if OK, 0 if violated, -1 on invalid input. */
int quant_svi_check_calendar(const QuantSVIParams *params, const double *T,
                             int n_slices, double k_min, double k_max,
                             int n_grid);

/* ---------- 7. Heston stochastic volatility (Monte Carlo) ---------- */
/* Heston call by Monte Carlo with FULL-TRUNCATION Euler discretisation
   (Lord-Koekkoek-van Dijk): variance floored at 0 inside drift and
   diffusion terms. v0 initial variance, kappa mean-reversion speed,
   theta long-run variance, xi vol-of-vol, rho spot/variance
   correlation in [-1, 1].
   BIAS WARNING: Euler discretisation bias is O(T/n_steps) in the price
   (weak order 1 at best, worse when xi is large / Feller condition
   2*kappa*theta >= xi^2 violated); increase n_steps to reduce it.
   The Monte Carlo standard error (stderr_out, may be NULL) does NOT
   include this bias. Antithetic pairs; n_paths total, rounded down
   to even. As xi -> 0 with v0 = theta = sigma^2 this degenerates to
   Black-Scholes with vol sigma.
   Multithreading: same scheme as quant_asian_arithmetic_mc -- plain
   function parallel by default, _mt takes n_threads (<= 0 = all
   cores, 1 = single-threaded), fixed 1024-pair blocks with
   splitmix64(seed + block_index) block seeds, ordered merge, so
   price/stderr are bitwise thread-count invariant; and the same
   seed-stream change vs the pre-multithreading single-stream
   version applies (statistics unchanged, draws differ). */
double quant_heston_call_mc(double S, double K, double T, double r, double q,
                            double v0, double kappa, double theta, double xi,
                            double rho, int n_paths, int n_steps,
                            uint64_t seed, double *stderr_out);
double quant_heston_call_mc_mt(double S, double K, double T, double r,
                               double q, double v0, double kappa,
                               double theta, double xi, double rho,
                               int n_paths, int n_steps, uint64_t seed,
                               double *stderr_out, int n_threads);

/* ---------- 8. Merton jump-diffusion (analytic series) ---------- */
/* Merton (1976) jump-diffusion. Log jump size ~ N(mu_j, sigma_j^2),
   jumps arrive as Poisson with intensity lambda (per year).
   Price = Poisson-weighted series of Black-Scholes prices with
   jump-count-adjusted vol/rate, truncated when the Poisson tail
   weight < 1e-14. lambda = 0 reduces exactly to Black-Scholes.
   Assumes lambda*T is moderate (< ~100) so weights from n=0 do not
   underflow. */
double quant_merton_call(double S, double K, double T, double r, double q,
                         double sigma, double lambda, double mu_j,
                         double sigma_j);
double quant_merton_put(double S, double K, double T, double r, double q,
                        double sigma, double lambda, double mu_j,
                        double sigma_j);

/* ---------- 9. Dupire local volatility (finite differences) ---------- */
/* Local vol at grid point (it, ik) from a call-price grid:
   C[it*nK + ik] is the call price for maturity T[it], strike K[ik]
   (row-major, T and K strictly increasing). Dupire's formula
     sigma_loc^2 = (C_T + (r-q) K C_K + q C) / (0.5 K^2 C_KK)
   with central finite differences in the interior, one-sided at edges.
   Returns NAN if the denominator <= 0 or numerator < 0 (arbitrage /
   noise in the grid).
   NOISE WARNING: C_KK by finite differences amplifies price noise
   like O(noise / dK^2); the input grid must be smooth and
   arbitrage-free (e.g. from a fitted surface), raw market quotes
   will produce garbage. No interpolation is done. */
double quant_dupire_local_vol(const double *K, int nK, const double *T, int nT,
                              const double *C, double r, double q,
                              int it, int ik);

/* ---------- 10. Higher-order Black-Scholes Greeks ---------- */
typedef struct {
  double vanna; /* d(delta)/d(sigma), per 1.00 vol; same call and put */
  double volga; /* d(vega)/d(sigma), per (1.00 vol)^2; same call/put  */
  double charm; /* -d(delta)/dT per year (delta decay; delta change
                   over dt is approximately -charm*dt)                  */
} QuantGreeks2;
/* Analytic vanna / volga / charm for a vanilla option. */
void quant_bs_greeks2(double S, double K, double T, double r, double q,
                      double sigma, int is_call, QuantGreeks2 *g);

#ifdef __cplusplus
}
#endif
#endif
