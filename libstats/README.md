# libstats

Survival analysis and reliability estimation in pure C (C11, depends only on
libm, plus optional OpenMP for the bootstrap — `OPENMP=0` removes it). Written for failure-time / time-to-event data with **right censoring**:
units still running at the end of observation, patients still alive at last
follow-up, and so on.

## Features

| Area | What is implemented |
|---|---|
| Kaplan–Meier | Product-limit estimator at each distinct event time, Greenwood variance, log-log transformed confidence intervals (always inside [0, 1]), median survival, restricted mean survival time |
| Log-rank test | Two-group comparison, hypergeometric variance, chi-square(1) p-value from a hand-written regularised incomplete gamma |
| Cox proportional hazards | Partial likelihood maximised by Newton–Raphson with step-halving, **Efron** tie handling, coefficient SEs from the observed information, hazard ratios, Wald z/p, **Breslow** baseline cumulative hazard, predicted survival S(t \| x) |
| Parametric MLE | Weibull (shape k, scale λ) and lognormal (μ, σ) fitted by maximum likelihood under right censoring, using a hand-written BFGS optimiser with analytic gradients; parameter SEs from the observed information via the delta method; log-likelihood and AIC for model comparison |
| Bootstrap | Nonparametric subject-resampling bootstrap for KM restricted mean (`ls_bootstrap_km_rmst`) and Cox coefficients (`ls_bootstrap_cox_coef`): SEs + percentile CIs, failed-replication counting, OpenMP-parallel replications |
| Reliability | R(t) and hazard h(t) for both distributions, mean life λ·Γ(1+1/k) (Weibull) / exp(μ+σ²/2) (lognormal), medians, KM restricted mean |

Conventions: `events[i] = 1` means the event (failure) was observed at
`times[i]`; `events[i] = 0` means right-censored at `times[i]`. Subjects
censored exactly at time t are still counted at risk at t. All fit functions
return an `ls_status` code (`LS_OK`, `LS_ERR_INVALID`, `LS_ERR_SINGULAR`,
`LS_ERR_NO_CONVERGE`, `LS_ERR_NO_EVENTS`, `LS_ERR_NOMEM`); on error the
result struct is zeroed. Results with heap arrays (`km_result`,
`cox_result`) are released with `km_free` / `cox_free`.

## Build and test

```sh
make        # libstats.a, libstats.so, test binaries
make test   # C hand/simulation checks + Python binding tests
```

Compiled with `-O3 -march=native -Wall -Wextra`, zero warnings. The test
suite (87 checks) covers: hand-derived Kaplan–Meier / Greenwood / log-log CI
values, a hand-derived log-rank statistic, known R(t)/h(t)/mean values,
Weibull and lognormal parameter recovery under ~30% censoring (n = 2000),
Cox coefficient recovery (true HR = 2, n = 1200, including a heavily tied
integer-time version exercising the Efron path), Breslow baseline recovery,
and error cases. During development the Cox/Weibull/lognormal estimates and
SEs were also cross-checked against an independent SciPy implementation on
the same tied dataset, agreeing to 6 decimal places.

## Example

```c
#include <stdio.h>
#include "libstats.h"

int main(void)
{
    /* 10 units, hours to failure; 0 = still running (censored). */
    double times[]  = {120, 340, 510, 510, 720, 890, 1100, 1350, 1600, 2000};
    int    events[] = {  1,   1,   1,   0,   1,   1,    0,    1,    0,    0};
    int n = 10;

    km_result km;
    if (km_fit(times, events, n, 0.95, &km) == LS_OK) {
        printf("KM median life: %.0f h\n", km_median(&km));
        printf("KM restricted mean to 2000 h: %.0f h\n",
               km_restricted_mean(&km, 2000.0));
        km_free(&km);
    }

    weibull_result w;
    if (weibull_fit(times, events, n, &w) == LS_OK) {
        printf("Weibull k = %.3f (se %.3f), lambda = %.0f h (se %.0f)\n",
               w.shape, w.se_shape, w.scale, w.se_scale);
        printf("MTBF/MTTF = %.0f h, R(1000 h) = %.3f, h(1000 h) = %.2e /h\n",
               weibull_mean(w.shape, w.scale),
               weibull_reliability(1000.0, w.shape, w.scale),
               weibull_hazard(1000.0, w.shape, w.scale));
    }
    return 0;
}
```

```sh
gcc -O3 -Iinclude example.c libstats.a -lm -o example
```

Cox regression takes a row-major `n × p` covariate matrix (no intercept —
it is absorbed into the baseline hazard):

```c
cox_result cx;
cox_fit(times, events, X, n, p, &cx);   /* X[i*p + j] */
printf("beta[0] = %.3f, HR = %.3f, p = %.3g\n",
       cx.beta[0], cx.hazard_ratio[0], cx.p_value[0]);
double s = cox_predict_survival(&cx, x_profile, 1000.0);
cox_free(&cx);
```

## Python binding

`python/libstats.py` is a ctypes binding covering the full public
API (Kaplan-Meier, log-rank, Cox PH, Weibull/lognormal MLE,
reliability/hazard/mean/median, KM-RMST and Cox-coefficient
bootstrap, special functions). Requires NumPy. `km_fit` / `cox_fit`
return result objects whose NumPy attributes are copies (the C
struct is held for `survival_at` / `predict_survival` etc.; call
`.close()` or use a `with` block to free it deterministically).
Other fits return dicts. Build the shared library first (`make`),
then:

```python
import sys
sys.path.insert(0, "python")   # or copy libstats.py next to your script
import libstats

km = libstats.km_fit(times, events)            # km.survival, km.ci_lower, ...
print(km.median(), km.restricted_mean(2000.0), km.survival_at(1000.0))
km.close()

r = libstats.logrank_test(times, events, groups)   # dict(chi2, p_value, ...)

cx = libstats.cox_fit(times, events, X)        # X: (n, p) or (n,)
print(cx.beta, cx.hazard_ratio, cx.p_value)
print(cx.predict_survival(x_profile, 1000.0))
cx.close()

w = libstats.weibull_fit(times, events)        # dict(shape, scale, se_*, aic, ...)
print(libstats.weibull_mean(w["shape"], w["scale"]),
      libstats.weibull_reliability(1000.0, w["shape"], w["scale"]))

b = libstats.bootstrap_cox_coef(times, events, X, reps=400, seed=1)
# b: dict(reps, se, ci_lo, ci_hi, n_failed, status) -- report n_failed
```

The loader searches the library directory for `libstats.dll` /
`libstats.so` / `libstats.dylib` (platform-preferred first; on
Windows it registers the directory with `os.add_dll_directory`),
and `LIBSTATS_SO=/path/to/lib` overrides. Every C function is
declared with `argtypes`/`restype` and heap pointers inside result
structs are `c_void_p`. Errors raise `ValueError` carrying the
`ls_strerror` message (bootstrap `LS_ERR_NO_CONVERGE` still returns
its dict, with NaN SE/CI and `status` set). `make test` also runs
`tests/test_python.py`: hand-computed KM/log-rank values to 1e-9,
known R(t)/h(t)/mean values, and Weibull/lognormal/Cox recovery
(true HR = 2) at the C test settings.

## Bootstrap + multithreading

`ls_bootstrap_km_rmst(times, events, n, tau, reps, seed, n_threads,
reps_out, se_out, ci_lo, ci_hi, level, n_failed_out)` and
`ls_bootstrap_cox_coef(times, events, X, n, p, reps, seed,
n_threads, beta_reps_out, se_out, ci_lo, ci_hi, level,
n_failed_out)` resample subjects with replacement, refit, and
summarise the replicate RMST / Cox coefficients: bootstrap SE
(sample sd, ddof=1) and plain percentile CI at `level` (type-7
quantiles; not BCa/studentised). Replicate output buffers may be
NULL (Cox: `reps x p` row-major when given).

**Failed replications** (resample with no events, singular Cox
information, separation/non-convergence) are counted in
`*n_failed_out`, left as NaN in the replicate output, and excluded
from the SE/CI, which use successful replications only. A
non-trivial failure rate is itself diagnostic of sparse events /
separation — report it alongside the SE. Fewer than 2 successes
returns `LS_ERR_NO_CONVERGE` with NaN SE/CI; no events in the
original data returns `LS_ERR_NO_EVENTS` up front.

Replications run in parallel under OpenMP (`n_threads <= 0` = all
cores, `1` = sequential; Makefile `OPENMP=1` by default,
`OPENMP=0` = pure libm, same results single-threaded; toggling
needs `make clean`). libstats has no public RNG, so the bootstrap
carries an internal splitmix64 generator; replication r uses a
stream derived from `(seed, r)` and writes only its own replicate
row, and SEs/CIs merge sequentially in replication order — all
outputs are **bitwise identical for any thread count**.
Scheduling is `dynamic,1` over replications, so fast P-cores
take more reps than slow E-cores on hybrid CPUs; per-rep seeds
keep results bitwise thread-count invariant. The schedule is
explicit, so `OMP_SCHEDULE` does not override it. On
quota-limited containers set `OMP_WAIT_POLICY=PASSIVE` — the
default spin-wait can make multithreading slower than one thread.

Verification (tests/test_bootstrap.c): KM RMST bootstrap SE 0.1557
vs Greenwood-based analytic SE 0.1557 (ratio 1.000, n=600,
reps=2000); Cox bootstrap SEs vs model-based SEs ratios
0.95/1.05/1.04 (n=800, p=3, reps=400); sparse data (1 event in 20)
→ 71/200 failed reps counted with NaN replicates and SE from
successes; reps/SE/CI bitwise identical 1 vs 4 threads.

Benchmark (4-core dev VM, `OMP_WAIT_POLICY=PASSIVE`, median):
Cox bootstrap n=2000, p=5, reps=400: 1 thread 3.28s -> 4 threads
2.21s (1.49x, median of 5). KM RMST bootstrap n=2000, reps=10000,
tau=10: 1 thread 9.19s -> 4 threads 3.51s (2.62x, median of 5).
Honest caveat: the dev VM CPU quota is ~1.5 shared cores and
timing variance between runs is large (single runs varied ~2x),
so treat these as magnitude checks, not clean 4-core scaling.

## Notes on method

- **KM confidence intervals** use the log-log transform:
  θ = log(−log S), se(θ) = √(Σ d/(r(r−d))) / |log S|,
  CI = [exp(−exp(θ + z·se)), exp(−exp(θ − z·se))]. This behaves far better
  than a plain S ± z·se interval in the tails and never leaves [0, 1].
- **Cox ties** use the Efron approximation for the coefficients; the
  baseline cumulative hazard uses the Breslow estimator
  dH₀(t) = d(t) / Σ_risk exp(x′β). This is the standard pairing, but be
  aware the baseline is not Efron-adjusted.
- **Mean life**: for a non-repairable item the Weibull/lognormal mean is
  the MTTF. Calling it MTBF additionally assumes a repairable item restored
  to as-good-as-new (renewal process); the library computes the mean either
  way, the interpretation is yours. The KM restricted mean is the
  non-parametric analogue, but only up to the chosen horizon τ — if τ
  exceeds the last event time the curve is held flat, which is an
  extrapolation; keep τ inside the observed range.
- **Weibull shape**: k < 1 decreasing hazard (infant mortality), k = 1
  constant hazard (exponential), k > 1 increasing hazard (wear-out).

## Limitations (honest list)

- **Right censoring only.** No left truncation, interval censoring, or
  competing risks.
- **Cox model**: no time-varying covariates, no strata, no frailty, no
  penalisation (ridge/lasso). The proportional-hazards assumption is not
  checked for you — inspect Schoenfeld-style diagnostics or log(−log S)
  plots yourself before trusting a single hazard ratio. With separated
  data (monotone likelihood) β diverges and the fit returns
  `LS_ERR_NO_CONVERGE` rather than a meaningless huge estimate.
- **Log-rank** is the standard unweighted two-group test only (no
  stratified, weighted/Fleming–Harrington, or k-group versions).
- **Parametric fits** are Weibull and lognormal only; no covariates
  (accelerated-failure-time regression is not implemented), and times must
  be strictly positive. With very few events the MLE can be unstable —
  check the SEs.
- Model-based standard errors are asymptotic (observed information /
  Greenwood); bootstrap SEs/CIs are available for KM RMST and Cox
  coefficients (see above) but are plain percentile intervals. With
  small samples or heavy censoring, treat CIs and p-values as approximate.
- No plotting, no data-frame/CSV layer: plain arrays in, structs out.

## Layout

```
include/libstats.h   public API
src/special.c        incomplete gamma, chi-square SF, normal quantile, linalg
src/km.c             Kaplan–Meier + Greenwood + log-log CI
src/logrank.c        two-group log-rank test
src/cox.c            Cox PH (Efron, Newton–Raphson, Breslow baseline)
src/parametric.c     Weibull/lognormal censored MLE (BFGS), R(t)/h(t)/mean
src/bootstrap.c      KM RMST / Cox bootstrap (internal splitmix64, OpenMP)
tests/test_libstats.c
tests/test_bootstrap.c
python/libstats.py    ctypes binding (NumPy in/out)
tests/test_python.py
```

## Windows / CMake (untested on Windows)

The Makefile detects Windows/MinGW (`$(OS)`/uname) and builds
`libstats.dll` + `.exe` tests without `-lm`; macOS gets `.dylib`,
Linux is unchanged. A `CMakeLists.txt` (standalone or via the
top-level c-ml-bayes one) covers MinGW/MSVC/Linux: C11, optional
OpenMP (`-DCML_OPENMP=OFF` for serial), tests via CTest. Windows
has **not been tested yet** (no Windows CI); MSYS2/MinGW is the
intended route — see the top-level README "Windows" section. The Python binding searches `.dll`/`.so`/`.dylib` and registers the DLL folder via `os.add_dll_directory`; an OpenMP build's DLL needs `libgomp-1.dll` findable (next to the DLL or MSYS2 bin on `PATH`), `OPENMP=0` drops it.
