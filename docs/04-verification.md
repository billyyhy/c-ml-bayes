# Verification methodology

A fast library that is quietly wrong is worse than a slow correct
one — especially a sampler, whose output looks plausible even when
biased. Every layer here was verified against ground truth before
being called done:

1. **Gradients vs finite differences** for every autodiff op
   (composite functions, conv, embedding with repeated indices,
   layernorm, causal attention, MVN analytic gradients).
   Typical max error 1e-9–1e-10.
2. **Exact posteriors**: normal-normal conjugate model, HMC/NUTS
   posterior mean/sd vs closed form.
3. **Simulation-based calibration (SBC)**: simulate parameters from
   the prior, data from the model, fit, and check the rank of the
   true parameter among posterior draws is uniform. 200
   replications, chi-square 8.60 on 9 df. This is the strongest
   practical evidence a sampler is correct.
4. **Jacobians vs numeric determinants** for simplex and LKJ
   transforms — the most common silent-error site in PPLs.
5. **ESS vs theory**: iid chains (ESS ≈ N) and AR(1) rho=0.9
   (ESS ≈ N(1-rho)/(1+rho)).
6. **Parameter recovery**: logistic/hierarchical/MVN coefficients,
   shrinkage direction for small groups, funnel parameterization
   comparison, OOB vs test accuracy agreement.
7. **Known-answer metrics**: ROC-AUC hand-computed cases, perfect
   separation, all-ties, random scores.

Failures found along the way are documented in the READMEs rather
than hidden: greedy CART splits failing on XOR at shallow depth,
diagonal mass matrix limits, ESS estimates exceeding sample size
under antithetic HMC oscillation (not to be quoted until calibrated
against a reference implementation).
