# libml tour: tensors, classical ML, trees, deep layers

`libml` covers the scikit-learn + PyTorch core toolset in pure C,
with a scikit-learn-style Python binding.

## Layers

- **Tensor/autodiff** (`src/tensor.c`): dense double tensors,
  broadcasting, matmul, transpose, reductions, activations,
  fused softmax cross-entropy, MSE, reverse-mode autodiff at
  matrix-op granularity. Conv2d, pooling, embedding, layernorm,
  batchnorm, dropout, attention, reshape/permute, batched matmul.
- **NN** (`src/nn.c`, `src/deep.c`, `src/mlp.c`): Linear, conv,
  embedding, norm layers, multi-head attention with causal mask,
  SGD+momentum, Adam, MLP classifier/regressor helper.
- **Classical** (`src/classical.c`): StandardScaler,
  train_test_split, linear/ridge (closed form), logistic
  regression, k-means (k-means++), PCA (Jacobi eigen), metrics.
- **Trees** (`src/trees.c`): CART (gini/entropy/MSE), random forest
  with OOB score, gradient boosting (regression + binary log-loss,
  Newton leaf values).
- **CV/metrics** (`src/cv_metrics.c`): KFold, stratified KFold,
  cross_val_score, precision/recall/F1, ROC-AUC (rank-based with
  tie correction), log loss.

## Python usage

```python
import sys; sys.path.insert(0, "libml/python")
from libml import RandomForestClassifier
clf = RandomForestClassifier(n_estimators=200).fit(X, y)
print(clf.score(X_test, y_test), clf.oob_score_)
```

## Honest boundaries

Exact split search (no histogram) loses to XGBoost/LightGBM on large
data. No categorical features, missing values, multi-class GBM,
early stopping, or feature importance. Conv is direct (no
im2col/GEMM); attention materializes T×T scores (no flash). Double
precision, CPU only. The Python binding covers classical models and
MLP; tensor/deep layers are C-only (per-op ctypes calls would be
mostly overhead).
