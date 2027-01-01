#ifndef QUANT_H
#define QUANT_H
/* libquant: quantitative finance in pure C (libm only).
   Options (vanilla + exotic + vol surface), performance metrics,
   single/multi-asset backtest, portfolio optimization, and algo-trading
   core mathematics (execution, market making, Kelly, VaR/ES).
   Research/education only; not a production trading system. */
#ifdef __cplusplus
extern "C" {
#endif

/* ---------- options ---------- */
typedef struct { double delta, gamma, vega, theta, rho; } QuantGreeks;
/* S spot, K strike, T years to expiry, r risk-free (cont.), q div yield, sigma vol */
double quant_bs_call(double S,double K,double T,double r,double q,double sigma);
double quant_bs_put (double S,double K,double T,double r,double q,double sigma);
/* Batch Black-Scholes: one call prices n options (src/options_batch.c).
   quant_bs_batch_strikes varies only the strike K[0..n-1] (S,T,r,q,sigma,
   is_call scalar); quant_bs_batch_arrays takes per-element arrays
   S,K,T,r,q,sigma (double[n]) and is_call (int[n], nonzero = call).
   out[0..n-1] receives prices; out must not alias any input array.
   NULL pointers or n<=0 are a no-op.
   Boundary semantics match the scalar functions, with one deliberate
   cleanup: T<=0 gives undiscounted intrinsic value (as scalar), and
   sigma<=0 (with T>0) gives discounted intrinsic value
   max(phi*(S*exp(-qT)-K*exp(-rT)),0), phi=+1 call / -1 put -- the
   sigma->0+ limit.  The scalar functions instead divide by sigma, so
   they return that limit only away from the forward strike and NaN
   exactly at it (and nonsense for sigma<0); the batch versions define
   the limit everywhere.
   FAST-MATH TRADE-OFF: options_batch.c alone is compiled with
   -ffast-math -fno-math-errno (see Makefile) so the loops auto-vectorize
   onto libmvec log/erfc.  Results are therefore NOT IEEE-754 exact and
   may differ from quant_bs_call/put by reassociation/approximation;
   measured max |diff| vs scalar is ~1e-13 for S~100 (tests assert
   <1e-9).  Finite positive S,K are assumed for the general case
   (K=0 still yields the correct S*exp(-qT) call / 0 put limit);
   NaN/Inf inputs (other than the T/sigma boundaries above, which are
   handled explicitly) have UNSPECIFIED results under -ffinite-math-only
   -- validate inputs first if they may be non-finite.  The scalar
   functions keep full IEEE semantics and are the referee. */
void quant_bs_batch_strikes(const double *K,int n,double S,double T,
                            double r,double q,double sigma,int is_call,
                            double *out);
void quant_bs_batch_arrays(const double *S,const double *K,const double *T,
                           const double *r,const double *q,
                           const double *sigma,const int *is_call,
                           double *out,int n);
/* Multithreaded variants (OpenMP when built with OPENMP=1, the default;
   OPENMP=0 builds run them single-threaded).  n_threads <= 0 uses all
   available cores (omp_get_max_threads, so OMP_NUM_THREADS applies),
   n_threads == 1 is single-threaded.  The plain functions above are
   exactly the _mt versions with n_threads <= 0: batch pricing is a
   pure function of its inputs (no callbacks, no shared state), so it
   parallelises by default.  Below n = 32768 elements no threads are
   spawned regardless of n_threads -- at ~8 ns/element that is
   ~0.27 ms of serial work, and OpenMP team wake-up (tens of us on
   dedicated cores, up to ~1 ms on shared/quota VMs) would eat the
   gain; force n_threads=1 for medium batches on such machines.  Each element is computed independently
   with the same arithmetic, so results are bitwise identical for any
   thread count (and to the pre-OpenMP single-threaded version). */
void quant_bs_batch_strikes_mt(const double *K,int n,double S,double T,
                               double r,double q,double sigma,int is_call,
                               double *out,int n_threads);
void quant_bs_batch_arrays_mt(const double *S,const double *K,const double *T,
                              const double *r,const double *q,
                              const double *sigma,const int *is_call,
                              double *out,int n,int n_threads);
void quant_bs_greeks(double S,double K,double T,double r,double q,double sigma,int is_call,QuantGreeks *g);
/* Implied vol. Returns 0 ok, -1 no solution (price outside arbitrage bounds). */
int quant_implied_vol(double price,double S,double K,double T,double r,double q,int is_call,double *sigma_out);

/* ---------- metrics (returns: per-period simple returns) ---------- */
double quant_annualized_return(const double *ret,int n,int periods_per_year);
double quant_annualized_vol(const double *ret,int n,int periods_per_year);
double quant_sharpe(const double *ret,int n,double rf_annual,int periods_per_year);
double quant_sortino(const double *ret,int n,double rf_annual,int periods_per_year);
/* equity curve -> max drawdown (positive fraction), duration in bars */
double quant_max_drawdown(const double *equity,int n,int *duration_out);
double quant_calmar(const double *ret,int n,int periods_per_year); /* ann ret / max DD from cum equity */
double quant_hit_rate(const double *trade_pnl,int n);
double quant_turnover(const double *traded_notional,int n,double avg_equity);

/* ---------- backtest (single asset) ---------- */
typedef struct { double open,high,low,close,volume; } QuantBar;
/* Strategy callback: called at close of bar i with bars[0..i] only (no future).
   Returns target position in shares (can be fractional; negative = short). */
typedef double (*QuantStrategy)(const QuantBar *bars,int i,double cash,double position,void *ctx);
typedef struct {
  int bar; double price; double qty; double cost; /* qty signed change */
} QuantTrade;
typedef struct {
  double *equity;      /* n, marked at close */
  QuantTrade *trades; int n_trades;
  double final_cash, final_position;
  double total_costs;
} QuantBacktestResult;
/* Orders decided at close of bar i execute at open of bar i+1 (no lookahead).
   cost_bps: commission+fees in bps of notional; slippage_bps adverse. */
int quant_backtest(const QuantBar *bars,int n,double initial_cash,
                   double cost_bps,double slippage_bps,
                   QuantStrategy strat,void *ctx,QuantBacktestResult *out);
void quant_backtest_free(QuantBacktestResult *r);

/* ---------- portfolio ---------- */
/* Sample covariance (unbiased) of returns matrix X (n x p, row-major). */
void quant_covariance(const double *X,int n,int p,double *cov_out,double *mean_out);
/* Diagonal shrinkage: cov_shrunk = (1-a)*cov + a*diag(cov). a in [0,1]. */
void quant_shrink_covariance(const double *cov,int p,double alpha,double *out);
/* Mean-variance: max w'mu - (lambda/2) w'Sigma w s.t. sum w = 1 (no inequality
   constraints; weights may be negative). Returns 0 ok, -1 singular. */
int quant_mean_variance(const double *mu,const double *cov,int p,double lambda,double *w_out);
/* Risk parity: equal risk contributions, long-only, sum w = 1. Iterative. */
int quant_risk_parity(const double *cov,int p,double *w_out);

#ifdef __cplusplus
}
#endif
#include "quant_options2.h"
#include "quant_algo.h"
#include "quant_multi.h"
#include "quant_fourier.h"
#endif
