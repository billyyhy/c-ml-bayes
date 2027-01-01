# Why C, and where Python still belongs

This project started from a simple question: can the heavy compute in
a research workflow — Bayesian inference and machine learning — run
in pure C, fast, without PyTorch / scikit-learn / Stan?

## The measured answer

A scalar-autodiff HMC prototype in Python took 133 seconds for a
60-point, 3-parameter logistic regression. The same algorithm in C:
0.325 seconds (~410x). That gap is not "C is magic" — it is Python
interpreter overhead per scalar operation. Matrix-level operations
in NumPy/PyTorch already run compiled code; the overhead bites when
the computation graph is built operation by operation, as in MCMC
leapfrog steps or small-model training loops.

## The architecture that follows

- **Python**: daily operations, data wrangling (pandas), glue,
  pipeline orchestration. Fast to write, easy to change, not the
  bottleneck.
- **C**: autodiff, samplers, tree ensembles, tensor ops — the hot
  paths. Native compiled, zero dependencies beyond libm.
- **Profile before optimizing**: every optimization step in this
  repo was justified by a measurement (e.g. matmul benchmark showed
  the naive ikj loop already hits ~10 GFLOPS on the dev VM, so cache
  blocking was deprioritized).

## Where C is the wrong tool

- Large-scale deep learning on GPUs: hardware parallelism and the
  cuBLAS/cuDNN/FlashAttention kernel ecosystem win; no C library
  written by one person changes that.
- Dataframe wrangling: dynamic types, strings, missing values make
  pandas-style APIs painful in C. Columnar engines (Polars/Arrow)
  are the right shape; we use pandas for wrangling and pass numeric
  buffers to C.
- Anything where correctness risk outweighs speed: a fast but wrong
  sampler is worse than a slow correct one. Hence the verification
  methodology in [04-verification.md](04-verification.md).
