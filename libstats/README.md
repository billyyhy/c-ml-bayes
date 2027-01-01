# libstats

Survival analysis and reliability estimation in pure C (C11, depends only on
libm). Written for failure-time / time-to-event data with **right censoring**:
units still running at the end of observation, patients still alive at last
follow-up, and so on.

## Features

| Area | What is implemented |
|---|---|
| Kaplan–Meier | Product-limit estimator at each distinct event time, Greenwood variance, log-log transformed confidence intervals (always inside [0, 1]), median survival, restricted mean survival time |
| Log-rank test | Two-group comparison, hypergeometric variance, chi-square(1) p-value from a hand-written regularised incomplete gamma |
| Cox proportional hazards | Partial likelihood maximised by Newton–Raphson with step-halving, **Efron** tie handling, coefficient SEs from the observed information, hazard ratios, Wald z/p, **Breslow** baseline cumulative hazard, predicted survival S(t \| x) |
| Parametric MLE | Weibull (shape k, scale λ) and lognormal (μ, σ) fitted by maximum likelihood under right censoring, using a hand-written BFGS optimiser with analytic gradients; parameter SEs from the observed information via the delta method; log-likelihood and AIC for model comparison |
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
make        # libstats.a, libstats.so, test_libstats
make test   # hand-computed examples + fixed-seed simulation recovery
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
- Standard errors are asymptotic (observed information / Greenwood). With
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
tests/test_libstats.c
```
