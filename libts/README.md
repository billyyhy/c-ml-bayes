# libts — univariate time series in pure C

ACF/PACF, AR/ARMA estimation, GARCH(1,1), Kalman filter state-space
models (local level / local linear trend, plus a robust Student-t-
observation variant), ADF unit-root test,
Gaussian / Student-t hidden Markov models, and
forecasts with prediction intervals. Pure C, depends only on libm (plus optional OpenMP for the bootstrap; `OPENMP=0` removes it).
Part of the `c-ml-bayes` portfolio; sibling libraries cover Bayesian
inference (`libbayes`) and machine learning (`libml`).

```sh
make        # libts.a, libts.so, test binaries
make test   # C simulation suite + Python binding tests (fixed seeds)
```

## What's inside

| Area | Functions | Method |
|---|---|---|
| ACF / PACF | `ts_acf`, `ts_pacf` | biased-divisor sample ACF; Durbin–Levinson for PACF |
| AR(p) | `ts_ar_yule_walker`, `ts_ar_ols` | Yule–Walker (stationary by construction) or OLS = conditional LS (≈ Gaussian MLE) |
| ARMA(p,q) | `ts_arma_css`, `ts_arma_css_value` | conditional least squares, hand-written Nelder–Mead, multi-start, root-modulus penalty for stationarity/invertibility |
| GARCH(1,1) | `ts_garch_fit`, `ts_garch_loglik`, `ts_garch_forecast_var` | Gaussian (Q)MLE, Nelder–Mead on transformed parameters enforcing ω>0, α,β>0, α+β<1 |
| Kalman | `ts_kalman_filter`, `ts_kalman_smooth`, `ts_kalman_fit`, `ts_kalman_forecast` | local level & local linear trend, RTS smoother, MLE of variances over log-parameters, diffuse-style init (κ=1e7) |
| Robust Kalman | `ts_kalman_robust_filter`, `ts_kalman_robust_smooth`, `ts_kalman_robust_fit` | Student-t observation error via scale-mixture variational/ECM approximation; per-observation outlier weights; causal filter + batch smoother; ECM variance (and optional nu) estimation |
| Differentiable Kalman | `ts_kalman_diff_loglik`, `ts_kalman_adam_fit`, `ts_adam_*` | exact gradient of the Kalman loglik (forward-mode dual numbers, hand-rolled, no autodiff library linked) w.r.t. log-variances; level/trend/dummy-seasonal; robust Student-t predictive t-score with unrolled causal weights; Adam fit (bias-corrected, cosine lr decay, piloted multi-start) |
| ADF | `ts_adf` | regression with none/constant/trend, AIC lag selection up to Schwert's rule, MacKinnon-style critical values (approximate, see below) |
| Forecast | `ts_ar_forecast`, `ts_arma_forecast`, `ts_kalman_forecast`, `ts_forecast_interval` | psi-weight forecast-error variances; Gaussian intervals |
| HMM | `ts_hmm_fit`, `ts_hmm_loglik`, `ts_hmm_viterbi` | Gaussian / Student-t (fixed nu) emissions, log-space forward-backward (filtered + smoothed), Viterbi, Baum-Welch EM multi-restart, states sorted by variance |
| Bootstrap | `ts_block_bootstrap_mean` | circular moving block bootstrap for the mean (block_len=1 = iid), percentile CI, OpenMP-parallel replications |
| Utilities | `ts_rng_*`, `ts_norm_quantile`, `ts_ols` | splitmix64 + Box–Muller simulation RNG; inverse-normal (Acklam guess + Halley refinement, |err| < 1e-11); small OLS |

Sign convention: `y_t − μ = Σ φᵢ(y_{t−i} − μ) + e_t + Σ θⱼ e_{t−j}`
(MA sign "+", as in R). Models are plain structs with fixed-size
coefficient arrays (order ≤ 32); nothing to free, caller owns buffers.

## Example

```c
#include "ts.h"
#include <stdio.h>
#include <stdlib.h>

int main(void)
{
    /* simulate an ARMA(1,1): phi=0.6, theta=0.4 */
    int n = 2000;
    double *y = malloc(sizeof(double) * n);
    ts_rng rng; ts_rng_seed(&rng, 1);
    double yprev = 0.0, eprev = 0.0;
    for (int t = 0; t < n + 200; t++) {
        double e = ts_rng_normal(&rng);
        double v = 0.6 * yprev + e + 0.4 * eprev;
        if (t >= 200) y[t - 200] = v;
        yprev = v; eprev = e;
    }

    ts_adf_result adf;
    ts_adf(y, n, -1, TS_ADF_CONST, &adf);
    printf("ADF stat %.2f, 5%% crit %.2f -> %s\n", adf.stat, adf.crit[1],
           adf.stat < adf.crit[1] ? "stationary" : "unit root not rejected");

    ts_arma_model m;
    ts_arma_css(y, n, 1, 1, &m);
    printf("ARMA(1,1) phi=%.3f theta=%.3f sigma2=%.3f\n",
           m.phi[0], m.theta[0], m.sigma2);

    double mean[5], var[5], lo[5], hi[5];
    ts_arma_forecast(y, n, &m, 5, mean, var);
    ts_forecast_interval(mean, var, 5, 0.95, lo, hi);
    for (int h = 0; h < 5; h++)
        printf("h=%d  %.3f  [%.3f, %.3f]\n", h + 1, mean[h], lo[h], hi[h]);

    ts_garch_model g;
    ts_garch_fit(y, n, 1, &g);   /* (mis)fit GARCH to the same series */
    printf("GARCH omega=%.4f alpha=%.3f beta=%.3f\n",
           g.omega, g.alpha, g.beta);
    free(y);
    return 0;
}
```

Compile with `gcc -O3 -Iinclude example.c libts.a -lm`.

## Python binding

`python/libts.py` is a ctypes binding covering the full public API
(ACF/PACF, AR Yule-Walker/OLS, ARMA CSS, GARCH fit/loglik/forecast,
Kalman filter/smoother/fit/forecast, robust Kalman
filter/smoother/fit, ADF, forecast intervals, block
bootstrap, HMM fit/loglik/Viterbi, OLS, simulation RNG). Requires NumPy; inputs/outputs are
NumPy arrays and fitted models are plain dicts that can be passed
back to the forecast functions (hand-built dicts work too). Build the
shared library first (`make`), then:

```python
import sys
sys.path.insert(0, "python")   # or copy libts.py next to your script
import libts

m = libts.arma_css(y, 1, 1)                    # dict(phi, theta, mean, sigma2, ...)
mean, var = libts.arma_forecast(y, m, 5)
lo, hi = libts.forecast_interval(mean, var, 0.95)

g = libts.garch_fit(returns)                   # dict(omega, alpha, beta, loglik, ...)
ll, sigma2 = libts.garch_loglik(returns, g["mean"], g["omega"],
                                g["alpha"], g["beta"], return_sigma2=True)

a = libts.adf(y)                               # dict(stat, crit=[1%,5%,10%], ...)
km = libts.kalman_fit(y, trend=False)          # local level; trend=True for LLT
rk = libts.kalman_robust_fit(y, nu=5.0)        # t-observation; rk["weights"] = outlier weights
rf = libts.kalman_robust_filter(y, rk)         # causal; spikes get weights << 1
sm = libts.kalman_smooth(y, km)                # dict(a_smooth, p_smooth)
h = libts.hmm_fit(returns, 2)          # dict(pi, trans, mean, var, trace, ...)
ll, filt, smooth = libts.hmm_loglik(returns, h, filtered=True, smoothed=True)
path, lp = libts.hmm_viterbi(returns, h)
b = libts.block_bootstrap_mean(y, block_len=20, reps=2000, seed=1)
# b: dict(reps, se, ci_lo, ci_hi, mean); bitwise thread-count invariant
```

The loader searches the library directory for `libts.dll` /
`libts.so` / `libts.dylib` (platform-preferred first; on Windows it
registers the directory with `os.add_dll_directory`), and
`LIBTS_SO=/path/to/lib` overrides. Every C function is declared with
`argtypes`/`restype`. `make test` also runs `tests/test_python.py`,
which checks hand values (ACF, AR(1) forecast, intervals) and
parameter recovery at the C test settings (ARMA(1,1), GARCH(1,1),
Kalman local level, ADF, block bootstrap).

## Moving block bootstrap + multithreading

`ts_block_bootstrap_mean(y, n, block_len, reps, seed, n_threads,
reps_out, se_out, ci_lo, ci_hi, level)` estimates the SE of the
sample mean under serial dependence: each replication concatenates
circular blocks of length `block_len` (start uniform on `0..n-1`,
wrapping past the end, last block truncated to length `n`) and
records the resample mean. `block_len = 1` is exactly the iid
bootstrap, which understates the SE under positive autocorrelation;
choose `block_len` to span the dependence (rules of thumb scale like
n^(1/3), tuned to the autocorrelation decay — the choice is the
caller's and it matters). Outputs (any may be NULL): replicate
means, bootstrap SE (sample sd, ddof=1), and a plain percentile CI
at `level` (type-7 quantiles; not BCa/studentised).

Replications run in parallel under OpenMP (`n_threads <= 0` = all
cores, `1` = sequential; Makefile `OPENMP=1` by default,
`OPENMP=0` = pure libm, same results single-threaded; toggling
needs `make clean`). Replication r uses its own RNG seeded by a
splitmix64-style derivation from `(seed, r)` and writes only
`reps_out[r]`; SE/CI are merged sequentially in replication order,
so results are **bitwise identical for any thread count**.
Scheduling is `dynamic,16` over replications, so fast P-cores
take more reps than slow E-cores on hybrid CPUs; per-rep seeds
keep results bitwise thread-count invariant. The schedule is
explicit, so `OMP_SCHEDULE` does not override it. On
quota-limited containers set `OMP_WAIT_POLICY=PASSIVE` — the
default spin-wait can make multithreading slower than one thread.

Verification (tests/test_bootstrap.c): iid N(1, 2^2), n=2000,
reps=4000 → bootstrap SE 0.0453 vs theory sigma/sqrt(n)=0.0447
(ratio 1.013); AR(1) phi=0.8 → iid SE 0.0226 vs block(20) SE 0.0590
(ratio 2.62; long-run theory 3.0); reps/SE/CI bitwise identical
1 vs 4 threads and vs the all-cores default.

Benchmark (4-core dev VM, `OMP_WAIT_POLICY=PASSIVE`, median):
reps=20000, n=5000, block_len=20 (AR(1) data): 1 thread 0.198s ->
4 threads 0.157s (1.26x, median of 5; SE 0.03606 both). Honest
caveat: the dev VM CPU quota is ~1.5 cores (a pure-compute spin
test also scales only ~1.44x at 4 threads) and timing variance is
large, so this is a magnitude check, not a 4-core scaling claim.

## Method choices and honest limitations

- **No seasonal ARIMA, no multivariate models** (no VAR/VECM, no
  cointegration), no exogenous regressors (no ARIMAX), no missing-data
  handling in the Kalman filter, no structural breaks.
- **HMM**: univariate, constant transition matrix, 1-8 states.
  Student-t df nu is fixed by the caller (not estimated); emission
  variance is floored at 1e-10 x sample variance against state
  collapse. EM is a local optimiser (multi-restart mitigates).
  States are sorted by emission variance after fitting, so labels
  are by volatility, not mean; label switching across refit windows
  is still possible in principle -- align before comparing.
  Filtered probabilities are the real-time object; smoothed /
  Viterbi use the full sample and must not drive decisions dated
  inside the sample (lookahead).
- **Robust Kalman is an approximation, not the exact posterior.**
  The Student-t observation model has no closed-form posterior;
  inference here is variational/ECM over the scale-mixture weights
  (Gaussian filter/smoother at H_t = sigma_eps2/w_t alternating with
  weight updates). State variances are Gaussian-conditional at the
  final weights and understate true posterior uncertainty, more so
  at small nu; the reported loglik is an innovation t-score for
  comparison, not an exact marginal likelihood. ECM convergence is
  linear and slow (~200 iterations at the test settings; parameters
  stabilise well before the tolerance trips). sigma_eta2 is biased
  somewhat low in simulation (0.026 vs true 0.040 at n=3000, nu=4)
  -- the usual variational variance underestimation plus the weak
  q identification. For the exact posterior use MCMC (libbayes
  state-space). Only the observation error is t; state disturbances
  stay Gaussian, so a genuine level jump is still partially treated
  as an outlier if nu is small -- choose nu with that trade-off in
  mind (4-7 typical). Estimated nu is weakly identified.
- **Gaussian innovations in ARMA/GARCH/Kalman likelihoods.** GARCH is
  therefore Gaussian QMLE: point estimates are consistent under mild
  conditions, but standard errors (not provided) would need the robust
  sandwich form; fat-tailed innovations are not modelled (no
  Student-t GARCH).
- **ARMA is CSS, not exact MLE.** Residuals are recursed from
  `e_t = 0`, `y_t = μ` before the sample. This loses a little
  efficiency vs Kalman-filter exact likelihood, noticeably for MA
  roots near the unit circle or short series. Optimisation is
  derivative-free Nelder–Mead with multi-start over θ inits; it can
  stall for p+q ≳ 6 or near-cancelling AR/MA roots — check the CSS
  value against alternative orders/starts rather than trusting one run.
- **AR-OLS does not enforce stationarity** (Yule–Walker does). With φ
  near unity the implied mean `c/(1−Σφ)` is unstable; that is a
  property of the estimator, flagged here rather than hidden.
- **GARCH parameter space excludes the boundary**: the transform
  forces α+β ≤ 0.999 and α,β > 0, so IGARCH and α=0 exactly are
  approached but never reached. σ₁² starts at the unconditional
  variance. Only GARCH(1,1) with constant mean — no GJR/EGARCH, no
  ARMA-GARCH mean equation.
- **Differentiable Kalman / Adam**: gradient is exact for the
  objective as defined (forward-mode duals; robust weights unrolled
  a fixed 6 iterations, no implicit-function correction). The
  robust objective is a predictive t-score at unweighted scale
  sqrt(Pzz + sigma_eps2), deliberately not the ECM fit's reported
  weighted-F score, which is degenerate under direct maximisation
  (sigma_eps2 -> 0 inflates it; measured 0.49 -> 0.12). The two
  scores are not comparable. Adam is NOT faster than the existing
  estimators on small models (measured below: Nelder-Mead and ECM
  both win at 2-3 parameters, dual-number overhead + more
  evaluations); its value is seasonal/multi-parameter models where
  no EM/NM fit exists in this library, and having an exact
  gradient at all. Piloted multi-start can drop a slow-descending
  start. Forward mode costs O(dim) per op -- right for <= 5
  hyperparameters, wrong for differentiating w.r.t. many inputs.
- **Kalman**: filter/smoother/forecast are local level and local
  linear trend only (seasonal exists only in the differentiable
  fit; no cycle components, no regression effects). Initialisation is
  diffuse-*style* (P₀ = 1e7·I), not an exact diffuse filter; the first
  innovation contributes an almost parameter-free constant to the
  log-likelihood. Variance MLE can pile up at σ²_η ≈ 0 when the
  signal/noise ratio is small (seen in the LLT test below) — a known
  weak-identification feature of these models, not a bug. Mainly the
  ratio q = σ²_η/σ²_ε is identified in moderate samples.
- **ADF critical values are an approximation**: MacKinnon asymptotic
  values plus a simple c/T finite-sample adjustment, not MacKinnon's
  (2010) response-surface coefficients. Expect roughly ±0.02 accuracy
  at typical sample sizes; do not quote them as exact. The reported
  `pvalue_approx` is a crude logit interpolation between the
  1/5/10% points — base decisions on stat vs crit. No KPSS, no
  Phillips–Perron, no break-robust variants.
- **Forecast intervals ignore parameter uncertainty** (plug-in), so
  they are slightly narrow in short samples; the coverage tests below
  quantify this at the simulated settings rather than assuming it away.
- OLS (AR-OLS, ADF) uses normal equations — fine for these small,
  well-conditioned designs, not a general-purpose regression engine.
- The RNG is for simulation/tests, not cryptography or production
  Monte Carlo.

## Verification (`make test`, fixed seeds)

Simulation-based, all numbers from the test run, not asymptotics:

- **ACF vs theory** (n=20000): AR(1) φ=0.7 → r₁=0.701, r₂=0.498,
  r₃=0.363 (theory 0.70/0.49/0.343); MA(1) θ=0.5 → r₁=0.408 (0.40),
  r₂=0.001 (0). PACF of AR(2) φ=(0.5,0.3): 0.716/0.304/−0.004
  (theory 0.714/0.30/0).
- **AR(2) recovery** (n=5000, φ=(0.5,0.3), μ=2): Yule–Walker
  (0.494, 0.302), OLS (0.494, 0.302), μ̂=2.047, σ̂²=0.968.
- **ARMA(1,1) CSS recovery** (n=5000, φ=0.6, θ=0.4): φ̂=0.621,
  θ̂=0.377, σ̂²=0.994. MA(1) θ=0.5 → θ̂=0.490.
- **GARCH(1,1) recovery** (n=8000, ω=0.05, α=0.10, β=0.85):
  ω̂=0.067, α̂=0.100, β̂=0.831; loglik at estimate −10978.8 vs
  −10981.4 at the truth. Variance forecast mean-reverts to the
  unconditional variance.
- **Kalman local level** (n=3000, σ²_ε=1, σ²_η=0.09):
  σ̂²_ε=1.005, σ̂²_η=0.083. Latent-level MSE: raw observations 1.016,
  filtered 0.264, smoothed 0.156. Local linear trend: σ̂²_ε=0.237
  (true 0.25), σ̂²_η piles up at ≈0 (true 0.0004 — weak
  identification, see above), forecast slope 0.195 vs true final
  slope 0.203.
- **ADF discrimination** (200 seeds each, n=250, constant, AIC lags):
  stationary AR(1) φ=0.7 rejected (correctly) 200/200; random walk
  rejected 15/200 = 7.5% at nominal 5% — slight over-rejection,
  consistent with approximate critical values + lag selection.
- **HMM recovery** (n=3000, 2 states mu=0/3, sd=0.5/1, A diag
  0.95/0.90): mu=(-0.006, 2.933), var=(0.246, 0.977),
  A diag=(0.947, 0.901), fitted loglik -3576.2 vs -3579.4 at the
  truth; EM trace monotone; smoothed state accuracy 99.4%;
  filtered probabilities on a truncated series match the full-run
  prefix exactly (no lookahead); Viterbi path/logprob match brute
  force enumeration at n=12. With 2% gross outliers, Student-t
  (nu=4) scale^2=(0.185, 0.820) vs Gaussian var=(0.239, 4.881) --
  the t emission resists the variance inflation.
- **Robust Kalman** (tests/test_kalman_robust.c): a 40-sigma spike
  moves the filtered level by 0.109 vs 3.611 for the Gaussian filter
  (weight 0.0033); the causal filter's prefix is bitwise unchanged
  under truncation; on clean Gaussian data level MSE 0.282 vs
  Gaussian 0.264 (nu=5, ~7% efficiency loss); nu=1e7 matches the
  Gaussian filter to 4.9e-07. ECM recovery on t4 data (n=3000, true
  eps2=0.49 scale^2, eta2=0.04): eps2=0.536, eta2=0.026 (biased
  low, see limitations), estimated nu=5.1 from a start of 7 (true
  4); Gaussian MLE on the same data inflates eps2 to 1.067.
  Smoothed level MSE 0.088 robust vs 0.100 Gaussian.
- **Differentiable Kalman** (tests/test_kalman_diff.c): gradient vs
  Richardson finite differences, worst rel err 4.9e-08 (level),
  3.2e-08 (trend), 1.7e-05 (seasonal-4), 8.8e-05 (trend+seasonal-12;
  FD floor from kappa=1e7 cancellation, h-convergence checked),
  3.2e-07 (robust, incl. estimated nu). Gaussian loglik matches
  `ts_kalman_filter` to 2.4e-09. Adam recovery: level (n=3000)
  eps2=0.990, eta2=0.085, loglik identical to Nelder-Mead
  (-4686.419) but slower (289 gradient evals, 0.24s vs 0.10s);
  seasonal-12 (n=1200, true eps2=0.25, eta2=0.01, omega2=0.0025)
  eps2=0.256, eta2=0.012, omega2=0.0036; robust t4 + 30-sigma spike
  (n=3000, true eps2=0.49, eta2=0.04, nu=4) Adam eps2=0.571,
  eta2=0.049, nu=5.5, spike weight 0.0043, 331 evals / 1.9s vs ECM
  eps2=0.669, eta2=0.033, nu=6.4, 224 iters / 1.5s -- Adam recovers
  parameters at least as well here but is not faster; scores are
  different objectives and not compared. Timings on the dev VM
  (~1.5-core quota), magnitude only.
- **95% forecast-interval coverage**: AR(1) estimated, h=1: 0.951,
  h=5: 0.949 (2000 reps); Kalman local level h=3: 0.949 with true
  parameters (2000 reps), 0.943 with estimated parameters (300 reps).

These are single-DGP simulation checks at the stated settings, not a
proof of correctness across parameter space — e.g. near-unit-root AR,
near-non-invertible MA, and α+β→1 GARCH are exactly where CSS/Nelder–Mead
and the boundary-excluding transform deserve extra scrutiny.

## Layout

```
include/ts.h                  public API (conventions documented there)
src/util.c                    RNG, normal quantile, OLS, Nelder-Mead, root modulus
src/acf.c                     ACF / PACF
src/arma.c                    AR (YW/OLS), ARMA CSS, AR/ARMA forecast
src/garch.c                   GARCH(1,1) MLE + variance forecast
src/kalman.c                  filter / RTS smoother / MLE / forecast
src/kalman_robust.c           Student-t observation robust Kalman (VB/ECM)
src/kalman_diff.c             differentiable Kalman (dual numbers) + Adam
src/adf.c                     ADF test
src/bootstrap.c               moving block bootstrap (OpenMP)
src/hmm.c                     HMM forward-backward / Viterbi / Baum-Welch
tests/test_acf_arma.c
tests/test_garch_kalman.c
tests/test_kalman_robust.c
tests/test_kalman_diff.c
tests/test_adf_forecast.c
tests/test_bootstrap.c
tests/test_hmm.c
python/libts.py               ctypes binding (NumPy in/out)
tests/test_python.py
```

## Windows / CMake (untested on Windows)

The Makefile detects Windows/MinGW (`$(OS)`/uname) and builds
`libts.dll` + `.exe` tests without `-lm`; macOS gets `.dylib`,
Linux is unchanged. A `CMakeLists.txt` (standalone or via the
top-level c-ml-bayes one) covers MinGW/MSVC/Linux: C11, optional
OpenMP (`-DCML_OPENMP=OFF` for serial), tests via CTest. Windows
has **not been tested yet** (no Windows CI); MSYS2/MinGW is the
intended route — see the top-level README "Windows" section. The Python binding searches `.dll`/`.so`/`.dylib` and registers the DLL folder via `os.add_dll_directory`; an OpenMP build's DLL needs `libgomp-1.dll` findable (next to the DLL or MSYS2 bin on `PATH`), `OPENMP=0` drops it.
