#ifndef QUANT_FOURIER_H
#define QUANT_FOURIER_H
/* libquant Fourier option pricing (fourier.c): pure C, libm only.
   Research / education use only; not trading advice.

   Models without a closed-form price (Heston, Merton jump-diffusion,
   Variance Gamma) still have a closed-form CHARACTERISTIC FUNCTION
   phi(u) = E[exp(i u X)] of the log return X = ln(S_T / S).  Fourier
   methods invert phi to get prices deterministically -- no Monte
   Carlo noise, no Euler discretisation bias -- at the cost of grid /
   truncation parameters that must be chosen sanely (guidance below).

   Three pricers, meant to cross-check each other:
     1. COS method (Fang & Oosterlee 2008): cosine-series expansion on
        a truncated range [a,b] from the cumulants.  Exponential
        convergence; the recommended default.  N=256 terms, L=10
        typically gives ~1e-10 for vanilla payoffs.
     2. Carr-Madan (1999) FFT: one FFT prices a whole strike curve.
        Needs a damping alpha > 0 with E[S_T^(alpha+1)] finite
        (moment explosion: Heston/VG have a finite critical moment,
        so keep alpha modest, e.g. 1.5; alpha too small makes the
        integrand near-singular at v=0, too large amplifies the
        e^{-alpha k} factor for small strikes).  Grid: eta = dv,
        log-strike spacing lambda = 2*pi/(N*eta), range +-N*lambda/2.
        Smaller eta = finer v-grid but coarser strikes for fixed N;
        N=16384, eta=0.25 (lambda ~ 0.0015) is a good default.
     3. Lewis (2001) integral: one adaptive quadrature per strike,
        no damping/grid choices; slowest, used as the referee.

   Conventions: S spot, K strike, T years, r risk-free (cont.),
   q dividend yield, is_call nonzero = call.  Invalid inputs return
   NAN (or -1 for int-returning functions). */
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  QUANT_FOURIER_BS = 0,     /* Black-Scholes: sigma */
  QUANT_FOURIER_HESTON = 1, /* v0, kappa, theta, xi, rho */
  QUANT_FOURIER_MERTON = 2, /* sigma, lambda, mu_j, sigma_j */
  QUANT_FOURIER_VG = 3      /* sigma, vg_nu, vg_theta */
} QuantFourierModelType;

/* Model parameters; only the fields named for the type are read.
   Heston: dv = kappa(theta - v)dt + xi sqrt(v) dW2, corr rho.
   Merton: log jump ~ N(mu_j, sigma_j^2), intensity lambda/yr.
   VG: Variance Gamma, sigma = vol of the Brownian part, vg_nu =
   variance rate of the gamma time change, vg_theta = drift/skew.
   VG needs 1 - vg_theta*vg_nu - 0.5*sigma^2*vg_nu > 0 (else the
   martingale correction omega does not exist). */
typedef struct {
  QuantFourierModelType type;
  double sigma;                    /* BS / Merton / VG diffusion vol */
  double v0, kappa, theta, xi, rho;/* Heston */
  double lambda, mu_j, sigma_j;    /* Merton */
  double vg_nu, vg_theta;          /* Variance Gamma */
} QuantFourierModel;

/* Convenience constructors (zero-fill the unused fields). */
QuantFourierModel quant_fourier_bs(double sigma);
QuantFourierModel quant_fourier_heston(double v0, double kappa,
                                       double theta, double xi, double rho);
QuantFourierModel quant_fourier_merton(double sigma, double lambda,
                                       double mu_j, double sigma_j);
QuantFourierModel quant_fourier_vg(double sigma, double nu, double theta);

/* Characteristic function of the log return X = ln(S_T/S):
   phi(u) = E[exp(i u X)], u = u_re + i u_im (complex u allowed, as
   Carr-Madan/Lewis need phi on shifted contours).  Heston uses the
   "little Heston trap" formulation (Albrecher et al. 2007): the
   -d branch with g = (b-d)/(b+d) keeps the complex logarithm on the
   principal branch for all maturities, avoiding the branch-cut
   discontinuities of the original Heston (1993) formula.
   Returns 0 on success, -1 on invalid model/inputs.  Sanity anchors:
   phi(0) = 1 and phi(-i) = exp((r-q)T) (martingale). */
int quant_cf_log_return(const QuantFourierModel *model, double T,
                        double r, double q, double u_re, double u_im,
                        double *out_re, double *out_im);

/* First, second and fourth cumulants of y = ln(S_T/K) (the COS
   truncation range is c1 +- L*sqrt(c2 + sqrt(|c4|))).  Computed by
   finite differences of log phi(-i t); accuracy ~1e-6 is plenty for
   choosing a range.  Returns 0 on success, -1 on invalid input. */
int quant_fourier_cumulants(const QuantFourierModel *model, double S,
                            double K, double T, double r, double q,
                            double *c1, double *c2, double *c4);

/* ---------- COS method (Fang & Oosterlee 2008) ---------- */
/* European call/put by cosine series.  n_terms <= 0 selects 256;
   L <= 0 selects 10 (range half-width in units of
   sqrt(c2 + sqrt(|c4|))).  Larger L widens [a,b] (safer tails,
   slower series convergence per term); N=128..512, L=8..12 is the
   usual working region.  Bermudan/American early exercise is NOT
   implemented here (the COS backward-induction recursion is a
   separate module); use quant_american_option (binomial, BS only)
   for American exercise. */
double quant_cos_price(const QuantFourierModel *model, double S, double K,
                       double T, double r, double q, int is_call,
                       int n_terms, double L);
typedef struct { double price, delta, gamma; } QuantFourierGreeks;
/* COS price + delta/gamma by differentiating the series in
   x = ln(S/K) (delta = dP/dS, gamma = d2P/dS2).  Returns 0 / -1. */
int quant_cos_greeks(const QuantFourierModel *model, double S, double K,
                     double T, double r, double q, int is_call,
                     int n_terms, double L, QuantFourierGreeks *out);

/* ---------- Carr-Madan FFT ---------- */
/* Whole call-price curve on a log-strike grid in one radix-2 FFT
   (hand-written iterative Cooley-Tukey).  n must be a power of two
   >= 16 (<= 0 selects 16384); eta <= 0 selects 0.25; alpha <= 0
   selects 1.5.  On success strikes_out[i] / calls_out[i] (caller
   arrays of length n) hold strikes K_i = exp(-b + i*lambda),
   b = n*lambda/2, lambda = 2*pi/(n*eta), sorted ascending, and the
   matching call prices (Simpson-weighted integrand).  Prices far in
   the wings (|ln K| near b) are grid artefacts, not economics.
   Returns 0 on success, -1 on invalid input. */
int quant_carr_madan_call_curve(const QuantFourierModel *model, double S,
                                double T, double r, double q, double alpha,
                                int n, double eta, double *strikes_out,
                                double *calls_out);
/* Single-strike Carr-Madan price: builds the curve (defaults above
   when alpha/n/eta <= 0) and cubic-interpolates in log strike.
   Put via put-call parity.  Grid/interpolation error is typically
   1e-5..1e-4 at the defaults -- COS is the accurate one; this is
   the fast curve. */
double quant_carr_madan_price(const QuantFourierModel *model, double S,
                              double K, double T, double r, double q,
                              int is_call, double alpha, int n, double eta);

/* ---------- Lewis integral ---------- */
/* European call/put by adaptive Simpson quadrature of Lewis's
   formula on u in [0, u_max] (u_max <= 0 selects 200; the integrand
   decays at least like 1/u^2 times |phi(u - i/2)|, and phi decays
   for every model here, so truncation is not the error source --
   quadrature tolerance 1e-11 is).  No damping, no grid: the referee
   for COS/Carr-Madan, at ~100x their cost per strike. */
double quant_lewis_price(const QuantFourierModel *model, double S, double K,
                         double T, double r, double q, int is_call,
                         double u_max);

#ifdef __cplusplus
}
#endif
#endif
