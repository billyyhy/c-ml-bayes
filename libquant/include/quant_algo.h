#ifndef QUANT_ALGO_H
#define QUANT_ALGO_H
/* libquant algo module: execution schedules, Almgren-Chriss optimal
   execution, market impact, order-book mathematics, Avellaneda-Stoikov
   market making, Kelly sizing and VaR/ES risk measures.
   Pure C, libm only. Research / education use: these are textbook models
   with strong assumptions, NOT a production trading system. Real execution
   needs venue rules, fees, latency, queue dynamics and risk limits that
   none of the formulas below capture.

   Conventions used throughout:
   - Quantities are in shares/contracts (fractional allowed); a schedule
     entry is the quantity to TRADE in that slice (signed like total_qty),
     not the remaining holding.
   - Prices/costs are in currency units unless a function says "fraction"
     (0.01 = 1% = 100 bps).
   - Functions returning int: 0 = ok, -1 = invalid argument (NULL pointer,
     non-positive size/horizon, negative coefficient, alpha outside (0,1)).
     quant_pov_schedule additionally returns 1 when the participation cap
     cannot fill total_qty within the horizon (see below).
   - Scalar functions return NAN on invalid input, except where documented.
   - Output arrays are caller-allocated with the stated length; inputs are
     never modified. */
#include "quant.h"   /* QuantGreeks */
#ifdef __cplusplus
extern "C" {
#endif

/* ================= execution schedules ================= */

/* TWAP: n_slices equal slices, out[i] = total_qty / n_slices.
   The last slice absorbs floating-point residue so sum(out) == total_qty
   to rounding. total_qty may be negative (sell programme). */
int quant_twap_schedule(double total_qty, int n_slices, double *out);

/* VWAP: out[i] = total_qty * volume_profile[i] / sum(volume_profile).
   volume_profile[i] >= 0 is the expected share of market volume in slice
   i (any positive scale: fractions, shares or notionals all work).
   Returns -1 if the profile sums to <= 0 or contains a negative entry. */
int quant_vwap_schedule(double total_qty, const double *volume_profile,
                        int n, double *out);

/* POV (percentage of volume): trade at most participation_rate (in (0,1],
   e.g. 0.10 = 10% of market volume) of expected_volume[i] in slice i,
   stopping once total_qty is filled; slices after completion are 0 and
   the final slice is capped at the remainder, so sum(out) == total_qty
   whenever the cap allows completion. expected_volume is in the same
   units as total_qty. If sum(participation_rate*expected_volume) <
   |total_qty| the programme cannot finish: out holds the capped slices,
   *unfilled_out (if non-NULL) receives the signed remainder, and the
   return value is 1. On success *unfilled_out is set to 0. */
int quant_pov_schedule(double total_qty, const double *expected_volume,
                       int n, double participation_rate, double *out,
                       double *unfilled_out);

/* ================= Almgren-Chriss optimal execution ================= */

/* Continuous-time Almgren-Chriss liquidation/acquisition of X shares over
   horizon T split into N equal slices (tau = T/N).
     sigma       price volatility, currency per sqrt(time unit of T)
     eta         temporary-impact coefficient: trading at rate v
                 (shares/time) costs eta*v^2 per unit time, i.e. the
                 per-share temporary concession is eta*v
     gamma       permanent-impact coefficient: price moves gamma per share
                 traded (currency/share^2); contributes 0.5*gamma*X^2 to
                 expected cost regardless of schedule
     lambda_risk risk aversion weighting variance in the objective
                 E[cost] + lambda_risk * Var[cost]
   Optimal remaining holding x(t) = X*sinh(kappa*(T-t))/sinh(kappa*T) with
   kappa = sqrt(lambda_risk*sigma^2/eta); schedule_out[k] (k=0..N-1) is the
   quantity traded in slice k, x(k*tau)-x((k+1)*tau), summing to X.
   lambda_risk == 0 (or sigma == 0) degenerates exactly to TWAP; larger
   lambda_risk front-loads the schedule.
   expected_cost_out / variance_out (either may be NULL) receive the
   analytic continuous-time moments of implementation shortfall cost:
     E   = 0.5*gamma*X^2 + eta * int_0^T v(t)^2 dt
     Var = sigma^2 * int_0^T x(t)^2 dt
   (TWAP limits: E = 0.5*gamma*X^2 + eta*X^2/T, Var = sigma^2*X^2*T/3.)
   Requires T > 0, N >= 1, eta > 0, sigma >= 0, gamma >= 0,
   lambda_risk >= 0. Note this is the continuous-time solution sampled at
   slice boundaries, not the discrete-time recursion of the original
   paper; the two agree as tau -> 0. */
int quant_almgren_chriss(double X, double T, int N, double sigma,
                         double eta, double gamma, double lambda_risk,
                         double *schedule_out, double *expected_cost_out,
                         double *variance_out);

/* ================= market impact (fraction of price) ================= */

/* Square-root law: impact = coef * sigma_daily * sqrt(notional / adv),
   returned as a fraction of price (0.01 = 100 bps) for the average
   execution price concession. notional and adv (average daily volume,
   in currency) must share units; sigma_daily is daily return volatility
   as a fraction (0.02 = 2%); coef is a dimensionless calibration constant
   (order 0.5-1 in the empirical literature, venue/asset dependent).
   NAN if adv <= 0, notional < 0, sigma_daily < 0 or coef < 0. */
double quant_impact_sqrt(double notional, double adv, double sigma_daily,
                         double coef);

/* Linear impact for comparison: coef * sigma_daily * (notional / adv),
   same units/conventions as quant_impact_sqrt. Grows without the
   square root's concavity, so it overstates cost for large orders. */
double quant_impact_linear(double notional, double adv, double sigma_daily,
                           double coef);

/* ================= order-book mathematics ================= */

/* Stoikov microprice: (ask*bid_qty + bid*ask_qty) / (bid_qty + ask_qty).
   Weights the opposite side's price by each side's quantity, so a heavy
   bid queue pulls the microprice toward the ask. Always inside [bid,ask]
   for non-negative quantities; falls back to the mid price when both
   quantities are zero. NAN on negative quantities. */
double quant_microprice(double bid, double ask,
                        double bid_qty, double ask_qty);

/* Book imbalance (bid_qty - ask_qty) / (bid_qty + ask_qty) in [-1,1];
   +1 = all bid, -1 = all ask, 0 = balanced or empty book.
   NAN on negative quantities. */
double quant_book_imbalance(double bid_qty, double ask_qty);

/* Order-flow imbalance increment (Cont, Kukanov & Stoikov 2014) between
   two consecutive best-level snapshots (prev_* then current):
     e = 1{Pb>=Pb'}*qb - 1{Pb<=Pb'}*qb' - 1{Pa<=Pa'}*qa + 1{Pa>=Pa'}*qa'
   where primed values are the previous snapshot. Positive e = net buying
   pressure (bid queue grew / ask queue shrank or ask price rose).
   Sum e over an interval for the interval OFI. Units: shares/contracts. */
double quant_ofi(double prev_bid, double prev_bid_qty,
                 double prev_ask, double prev_ask_qty,
                 double bid, double bid_qty,
                 double ask, double ask_qty);

/* Simplified queue wait: expected time for qty_ahead (quantity queued
   ahead of your order at the same price) to clear at trade_rate
   (quantity executed per unit time at that level, cancellations ignored,
   FIFO assumed): qty_ahead / trade_rate, in the time unit of trade_rate.
   Returns 0 if qty_ahead <= 0 and +INFINITY if trade_rate <= 0 while
   quantity is ahead (the queue never clears in this model). */
double quant_queue_position(double qty_ahead, double trade_rate);

/* ================= Avellaneda-Stoikov market making ================= */

/* Reservation (indifference) price r = s - q*gamma*sigma^2*tau:
     s     mid price, q signed inventory (long positive),
     gamma risk aversion, sigma price volatility per sqrt(time),
     tau   time remaining (T - t) in the same time unit.
   Long inventory (q > 0) shades r below mid to encourage selling.
   NAN if gamma < 0, sigma < 0 or tau < 0. */
double quant_as_reservation_price(double s, double q, double gamma,
                                  double sigma, double tau);

/* Optimal total spread around the reservation price,
     delta = gamma*sigma^2*tau + (2/gamma)*ln(1 + gamma/kappa),
   where kappa > 0 is the decay rate of order-arrival intensity with
   distance from mid (lambda(delta) ~ exp(-kappa*delta)); larger kappa =
   flow more price-sensitive = tighter spread. gamma == 0 limit is
   2/kappa. NAN if gamma < 0, sigma < 0, tau < 0 or kappa <= 0. */
double quant_as_optimal_spread(double gamma, double sigma, double tau,
                               double kappa);

/* Two-sided quotes: bid = r - delta/2, ask = r + delta/2 with r and
   delta from the two functions above. Returns -1 on invalid input
   (same conditions, plus NULL outputs). Note the textbook model does
   not enforce tick size, price bounds or inventory limits. */
int quant_as_quotes(double s, double q, double gamma, double sigma,
                    double tau, double kappa,
                    double *bid_out, double *ask_out);

/* ================= Kelly sizing ================= */

/* Binary bet: win probability p, net odds b (profit b per unit staked,
   stake returned on a win). Full-Kelly fraction of bankroll
   f* = p - (1-p)/b, clamped to [0,1]: no edge (or worse) -> 0, never
   bet against your own probability estimate in this formulation.
   NAN if p outside [0,1] or b <= 0. */
double quant_kelly_binary(double p, double b);

/* Gaussian approximation: per-period excess returns ~ N(mu, sigma^2)
   (small returns, log utility). f* = mu / sigma^2, deliberately NOT
   clamped: negative mu gives a short fraction and mu > sigma^2 gives
   leverage > 1, both of which the caller must cap against real risk
   limits. NAN if sigma <= 0. */
double quant_kelly_gaussian(double mu, double sigma);

/* Fractional Kelly: fraction * f_star with fraction in [0,1]
   (0.5 = half-Kelly). NAN if fraction outside [0,1]. Applying a
   fraction < 1 is the standard guard against estimation error in
   p / mu, which full Kelly punishes severely. */
double quant_kelly_fractional(double f_star, double fraction);

/* Multi-asset Gaussian Kelly: f = fraction * Sigma^{-1} mu, where mu[p]
   is expected excess return per period and cov[p*p] (row-major) the
   return covariance over the same period; f_out[p] is the fraction of
   bankroll per asset. Unconstrained: entries may be negative (short)
   or sum above 1 (leverage). This is the log-optimal solution only
   under joint normality / small returns, and Sigma^{-1} amplifies
   estimation error badly when cov is ill-conditioned - use a small
   fraction and/or a shrunk covariance (see quant_shrink_covariance).
   Returns -1 if cov is (numerically) singular or arguments invalid. */
int quant_kelly_multi(const double *mu, const double *cov, int p,
                      double fraction, double *f_out);

/* ================= risk: VaR / Expected Shortfall ================= */
/* Loss convention: VaR and ES are POSITIVE numbers measuring loss as a
   fraction of portfolio value (0.05 = lose 5%). alpha is the confidence
   level in (0,1), e.g. 0.95. ES >= VaR always. */

/* Historical VaR: alpha-quantile of the empirical loss distribution
   (loss = -return), linear interpolation between order statistics
   (the "type 7" quantile, numpy/R default). Input is not modified.
   NAN if n < 1 or alpha outside (0,1). */
double quant_var_historical(const double *returns, int n, double alpha);

/* Historical ES (CVaR): mean loss in the worst (1-alpha) tail, with the
   boundary observation fractionally weighted (Acerbi's coherent
   estimator): with m = (1-alpha)*n and losses sorted descending,
   ES = (sum of worst floor(m) losses + frac(m) * next loss) / m.
   NAN if n < 1 or alpha outside (0,1). */
double quant_es_historical(const double *returns, int n, double alpha);

/* Parametric (normal) VaR: returns ~ N(mu, sigma^2) per period,
   VaR = -mu + sigma * z_alpha. NAN if sigma < 0 or alpha outside (0,1). */
double quant_var_parametric(double mu, double sigma, double alpha);

/* Parametric (normal) ES: ES = -mu + sigma * phi(z_alpha) / (1-alpha),
   phi the standard normal pdf. Same validity conditions as VaR. */
double quant_es_parametric(double mu, double sigma, double alpha);

/* ================= portfolio Greeks ================= */

/* Aggregate Greeks: out = sum_i positions[i] * greeks[i] componentwise.
   positions[i] is the signed quantity of instrument i with any contract
   multiplier already folded in; greeks[i] is per unit of that quantity
   (e.g. from quant_bs_greeks). n == 0 yields all-zero Greeks.
   Returns -1 on NULL arguments (out always required). */
int quant_portfolio_greeks(const double *positions,
                           const QuantGreeks *greeks, int n,
                           QuantGreeks *out);

#ifdef __cplusplus
}
#endif
#endif
