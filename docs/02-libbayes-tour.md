# libbayes tour: autodiff → NUTS → diagnostics

`libbayes` is a small Bayesian inference library in pure C.

## Layers

1. **Autodiff tape** (`src/bayes.c`): scalar reverse-mode automatic
   differentiation. Operations record local derivatives on a tape;
   `bayes_backward` sweeps in reverse. Stable `log1pexp` included.
2. **Log densities**: normal, Student-t, Bernoulli-logit,
   Poisson-log — as tape expressions, so gradients flow.
3. **HMC** (`src/bayes.c`): leapfrog + Metropolis, divergence count.
4. **NUTS** (`src/nuts.c`): Hoffman & Gelman Algorithm 6,
   dual-averaging step-size adaptation, diagonal or dense mass
   matrix estimated in Stan-style warmup windows.
5. **Transforms** (`src/transforms.c`): positive (exp), bounded
   (logit), simplex (stick-breaking) — each returns its log Jacobian.
6. **Matrix layer** (`src/matrix.c`): Cholesky, triangular solves,
   MVN logpdf with analytic gradients, LKJ correlation via
   partial-correlation Cholesky parameterization.
7. **Diagnostics**: R-hat, ESS (Geyer initial monotone sequence),
   posterior mean/sd.
8. **Built-in model** (`src/models.c`): hierarchical logistic
   regression with analytic gradient — used for prediction-ledger
   calibration via the Python binding.

## Minimal C usage

```c
#include "bayes.h"
/* logpost(theta, grad, ctx) -> log posterior, fills grad */
BayesNutsConfig cfg = {dim, 4, 1000, 1000, 10, 0.8, 2027, 1};
BayesNutsResult r;
bayes_nuts_sample(my_logpost, ctx, &cfg, NULL, &r);
/* r.draws: chains x draws x dim; check r.divergences, R-hat, ESS */
```

## Python usage

```python
import sys; sys.path.insert(0, "libbayes/python")
from bayes import nuts_sample
res = nuts_sample(lambda th: (-0.5*float(th@th), -th), dim=3)
print(res["rhat"], res["ess"], res["divergences"])
```

## Lessons encoded in tests

- Neal's funnel: centered parameterization gives biased v
  (mean 0.86, sd 2.56 vs truth 0/3); non-centered recovers it
  (-0.17, 3.04). Parameterization is a correctness issue.
- Diagonal mass matrix cannot fix posterior correlation;
  dense mass raised min-ESS from 137 to 686 on a correlated
  Gaussian stress test.
- Hierarchical funnels mix poorly even when correct (ESS ~100);
  report ESS alongside every posterior mean.
