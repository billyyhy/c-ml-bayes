/* libml - a C machine learning library (Phase A).
 * Tensor + reverse-mode autodiff (matrix-level ops), neural net
 * layers + optimizers, and scikit-learn-style classical ML.
 * Pure C, only libm. Double precision throughout.
 * NOT a parity reimplementation of PyTorch/scikit-learn - see README.
 */
#ifndef LIBML_H
#define LIBML_H
#include <stddef.h>

/* ================= RNG ================= */
typedef struct { unsigned long long s; double spare; int has_spare; } MlRng;
void   ml_rng_seed(MlRng *r, unsigned long long seed);
double ml_rng_uniform(MlRng *r);
double ml_rng_normal(MlRng *r);
int    ml_rng_int(MlRng *r, int n);            /* [0,n) */

/* ================= Tensor + autodiff ================= */
#define ML_MAX_DIMS 4
typedef struct MlTensor MlTensor;
typedef struct MlCtx MlCtx;                    /* arena for one graph */

MlCtx *ml_ctx_new(void);
void   ml_ctx_free(MlCtx *ctx);                /* frees all graph tensors */

/* Leaf tensor inside ctx (data copied). */
MlTensor *ml_tensor(MlCtx *ctx, const double *data, const int *shape, int ndim);
/* Persistent parameter (outside ctx): own data+grad buffers. */
MlTensor *ml_param(const double *data, const int *shape, int ndim);
void      ml_param_free(MlTensor *p);
void      ml_zero_grad(MlTensor *p);
/* Wrap a parameter as a leaf in this graph; grads accumulate into p. */
MlTensor *ml_use_param(MlCtx *ctx, MlTensor *p);

const double *ml_data(const MlTensor *t);
double        ml_scalar(const MlTensor *t);    /* numel==1 */
int           ml_numel(const MlTensor *t);
int           ml_dim(const MlTensor *t, int axis);

/* Elementwise with NumPy-style broadcasting */
MlTensor *ml_add(MlCtx *ctx, MlTensor *a, MlTensor *b);
MlTensor *ml_sub(MlCtx *ctx, MlTensor *a, MlTensor *b);
MlTensor *ml_mul(MlCtx *ctx, MlTensor *a, MlTensor *b);
MlTensor *ml_div(MlCtx *ctx, MlTensor *a, MlTensor *b);
MlTensor *ml_scale(MlCtx *ctx, MlTensor *a, double s);
MlTensor *ml_neg(MlCtx *ctx, MlTensor *a);
/* 2D matmul, transpose */
MlTensor *ml_matmul(MlCtx *ctx, MlTensor *a, MlTensor *b);
MlTensor *ml_transpose(MlCtx *ctx, MlTensor *a);
/* Reductions to scalar */
MlTensor *ml_sum(MlCtx *ctx, MlTensor *a);
MlTensor *ml_mean(MlCtx *ctx, MlTensor *a);
/* Activations */
MlTensor *ml_relu(MlCtx *ctx, MlTensor *a);
MlTensor *ml_sigmoid(MlCtx *ctx, MlTensor *a);
MlTensor *ml_tanh(MlCtx *ctx, MlTensor *a);
/* Elementwise math. ml_pow broadcasts like ml_add; incompatible
 * broadcast shapes (and other invalid arguments below) return NULL
 * instead of crashing. Domain errors (log/sqrt of negative, pow of
 * negative base with fractional exponent) yield NaN/Inf per libm. */
MlTensor *ml_exp(MlCtx *ctx, MlTensor *a);
MlTensor *ml_log(MlCtx *ctx, MlTensor *a);
MlTensor *ml_sqrt(MlCtx *ctx, MlTensor *a);
MlTensor *ml_pow_scalar(MlCtx *ctx, MlTensor *a, double p);
MlTensor *ml_pow(MlCtx *ctx, MlTensor *a, MlTensor *b);
/* Gather along axis (negative axis allowed): output shape = a's shape
 * with shape[axis] replaced by n, out[...,i,...] = a[...,indices[i],...].
 * Backward scatter-adds, so repeated indices accumulate gradient.
 * Returns NULL on bad axis, n<=0, or an index outside [0, shape[axis]). */
MlTensor *ml_gather(MlCtx *ctx, MlTensor *a, const int *indices, int n, int axis);
/* Scatter-add into base: output has base's shape; updates must have
 * base's ndim, match base on every axis except `axis`, and its extent
 * along axis is the number of indices. out = base with
 * out[...,indices[i],...] += updates[...,i,...] (repeated indices add).
 * Backward: identity to base, gather to updates. NULL on bad args. */
MlTensor *ml_scatter_add(MlCtx *ctx, MlTensor *base, const int *indices,
                         MlTensor *updates, int axis);
/* Reduce one axis (negative allowed). keepdim=1 leaves shape[axis]=1;
 * keepdim=0 removes the axis (a 1-D input yields shape {1}).
 * Returns NULL on a bad axis. */
MlTensor *ml_sum_axis(MlCtx *ctx, MlTensor *a, int axis, int keepdim);
MlTensor *ml_mean_axis(MlCtx *ctx, MlTensor *a, int axis, int keepdim);
/* Losses (scalar). logits: n x classes; targets: n class indices. */
MlTensor *ml_softmax_cross_entropy(MlCtx *ctx, MlTensor *logits, const int *targets);
MlTensor *ml_mse_loss(MlCtx *ctx, MlTensor *pred, MlTensor *target);

void ml_backward(MlTensor *loss);              /* reverse-mode autodiff */

/* ================= NN layers + optimizers ================= */
typedef struct { MlTensor *W, *b; int in, out; } MlLinear;
MlLinear  ml_linear_new(int in, int out, MlRng *rng);   /* Xavier init */
void      ml_linear_free(MlLinear *l);
MlTensor *ml_linear_forward(MlCtx *ctx, MlLinear *l, MlTensor *x);

typedef struct MlOptim MlOptim;
MlOptim *ml_sgd_new(MlTensor **params, int n, double lr, double momentum);
MlOptim *ml_adam_new(MlTensor **params, int n, double lr,
                     double beta1, double beta2, double eps);
void     ml_optim_step(MlOptim *o);
void     ml_optim_zero_grad(MlOptim *o);
void     ml_optim_free(MlOptim *o);

/* ================= Classical ML (sklearn-style) ================= */
/* All matrices row-major double, n x d. Caller owns buffers. */

typedef struct { double *mean, *scale; int d; } MlScaler;
void ml_scaler_fit(MlScaler *s, const double *X, int n, int d);
void ml_scaler_transform(const MlScaler *s, double *X, int n); /* in place */
void ml_scaler_free(MlScaler *s);

/* Shuffle-split row indices. train_idx/test_idx caller-allocated. */
void ml_train_test_split(int n, double test_frac, MlRng *rng,
                         int *train_idx, int *n_train,
                         int *test_idx, int *n_test);

/* Linear / Ridge regression, closed form (normal equations).
 * coef: d, intercept: 1. lambda=0 -> OLS. Returns 0 ok, -1 singular. */
int ml_linear_regression_fit(const double *X, const double *y, int n, int d,
                             double lambda, double *coef, double *intercept);
void ml_linear_predict(const double *X, int n, int d,
                       const double *coef, double intercept, double *out);

/* Logistic regression (binary), full-batch gradient descent + L2. */
int ml_logistic_regression_fit(const double *X, const int *y, int n, int d,
                               double lr, int iters, double l2,
                               double *coef, double *intercept);
void ml_logistic_predict_proba(const double *X, int n, int d,
                               const double *coef, double intercept, double *out);

/* KMeans (k-means++ init, Lloyd). centroids: k x d, labels: n. */
void ml_kmeans(const double *X, int n, int d, int k, int max_iter,
               MlRng *rng, double *centroids, int *labels, double *inertia);

/* PCA via Jacobi eigendecomposition of covariance.
 * components: d x d row-major, row j = j-th principal axis (desc var).
 * explained_ratio: d. mean_out: d. */
void ml_pca(const double *X, int n, int d, double *components,
            double *explained_ratio, double *mean_out);
void ml_pca_transform(const double *X, int n, int d, const double *mean,
                      const double *components, int k, double *out);

/* Metrics */
double ml_accuracy(const int *y_true, const int *y_pred, int n);
double ml_mse(const double *y_true, const double *y_pred, int n);
double ml_r2(const double *y_true, const double *y_pred, int n);
/* confusion: classes x classes row-major, rows=true, cols=pred */
void ml_confusion_matrix(const int *y_true, const int *y_pred, int n,
                         int classes, int *confusion);


/* ================= Trees / forests / boosting (Phase B) ================= */
typedef enum { ML_CRITERION_GINI=0, ML_CRITERION_ENTROPY=1, ML_CRITERION_MSE=2 } MlCriterion;
typedef struct {
    int max_depth;        /* -1 = unlimited */
    int min_samples_leaf;
    int max_features;     /* 0 = all features; else subsample per split */
    MlCriterion criterion;
} MlTreeConfig;
typedef struct MlTree MlTree;
/* y: class labels 0..classes-1 */
MlTree *ml_tree_classifier_fit(const double *X, const int *y, int n, int d,
                               int classes, const MlTreeConfig *cfg, MlRng *rng);
MlTree *ml_tree_regressor_fit(const double *X, const double *y, int n, int d,
                              const MlTreeConfig *cfg, MlRng *rng);
void ml_tree_predict(const MlTree *t, const double *X, int n, double *out);
void ml_tree_predict_class(const MlTree *t, const double *X, int n, int *out);
/* proba: n x classes (classifier only) */
void ml_tree_predict_proba(const MlTree *t, const double *X, int n, double *proba);
int  ml_tree_n_nodes(const MlTree *t);
void ml_tree_free(MlTree *t);

typedef struct {
    int n_estimators;
    int max_depth;        /* -1 = unlimited */
    int min_samples_leaf;
    int max_features;     /* 0 = sqrt(d) classifier, d/3 regressor */
    int bootstrap;        /* 1 = bootstrap sample per tree */
    int n_threads;        /* <=0 = all cores (default; old positional
                           * initialisers zero-fill this field), 1 =
                           * single-threaded, >1 = that many threads
                           * (capped at the OpenMP maximum). Trees are
                           * built in parallel; predict/proba are
                           * row-parallel for large n. Results are
                           * bitwise identical for any thread count:
                           * each tree gets its own MlRng whose seed is
                           * derived sequentially (splitmix64-style)
                           * from the caller's rng before any parallel
                           * work, and OOB votes / prediction sums are
                           * accumulated per row in tree order.
                           * NOTE (behaviour change): because of this
                           * per-tree seed splitting, a forest fitted
                           * with a given seed differs from forests
                           * fitted by older versions that drew all
                           * randomness from one sequential stream.
                           * Same seed + same thread count (or any
                           * thread count) still reproduces exactly.
                           * With OPENMP=0 builds n_threads is ignored
                           * (always 1 thread, same results). */
} MlForestConfig;
typedef struct MlForest MlForest;
MlForest *ml_forest_classifier_fit(const double *X, const int *y, int n, int d,
                                   int classes, const MlForestConfig *cfg, MlRng *rng);
MlForest *ml_forest_regressor_fit(const double *X, const double *y, int n, int d,
                                  const MlForestConfig *cfg, MlRng *rng);
void ml_forest_predict(const MlForest *f, const double *X, int n, double *out);
void ml_forest_predict_class(const MlForest *f, const double *X, int n, int *out);
void ml_forest_predict_proba(const MlForest *f, const double *X, int n, double *proba);
/* Out-of-bag accuracy (classifier, bootstrap=1); -1 if unavailable. */
double ml_forest_oob_score(const MlForest *f);
void ml_forest_free(MlForest *f);

typedef struct {
    int n_estimators;
    double learning_rate;
    int max_depth;
    int min_samples_leaf;
    double subsample;     /* row subsample fraction per tree, (0,1] */
} MlGbmConfig;
typedef struct MlGbm MlGbm;
MlGbm *ml_gbm_regressor_fit(const double *X, const double *y, int n, int d,
                            const MlGbmConfig *cfg, MlRng *rng);
/* Binary classifier, log-loss. y in {0,1}. */
MlGbm *ml_gbm_classifier_fit(const double *X, const int *y, int n, int d,
                             const MlGbmConfig *cfg, MlRng *rng);
void ml_gbm_predict(const MlGbm *g, const double *X, int n, double *out);
void ml_gbm_predict_proba(const MlGbm *g, const double *X, int n, double *out);
void ml_gbm_predict_class(const MlGbm *g, const double *X, int n, int *out);
void ml_gbm_free(MlGbm *g);

/* ================= Cross-validation ================= */
/* Fill fold_id[i] in 0..k-1. shuffle=1 randomises order first. */
void ml_kfold(int n, int k, int shuffle, MlRng *rng, int *fold_id);
/* Stratified: class proportions preserved per fold. */
void ml_stratified_kfold(const int *y, int n, int k, MlRng *rng, int *fold_id);
/* score_fn trains on train_idx, returns score on test_idx.
 * scores_out: k. Returns mean score. */
typedef double (*MlCvScoreFn)(const int *train_idx, int n_train,
                              const int *test_idx, int n_test, void *ctx);
double ml_cross_val_score(int n, const int *fold_id, int k,
                          MlCvScoreFn score_fn, void *ctx, double *scores_out);
/* Parallel-over-folds variant: same semantics and bitwise-identical
 * scores/mean as ml_cross_val_score (each fold writes only its own
 * scores_out[f]; the mean is summed sequentially in fold order).
 * n_threads <= 0 = all cores, 1 = sequential, >1 capped at the
 * OpenMP maximum and at k. Each fold gets its own train/test index
 * buffers. WARNING: score_fn and everything it touches via ctx must
 * be thread-safe -- it may be called concurrently from several
 * threads with the same ctx. In particular do not share one MlRng
 * across folds (seed a per-fold rng inside score_fn, e.g. from the
 * fold's first test index or a fixed per-fold seed), and if score_fn
 * itself fits a parallel model (e.g. a forest with n_threads<=0),
 * nested parallelism is off by default in OpenMP so the inner fit
 * runs single-threaded; explicitly setting the inner n_threads=1
 * avoids oversubscription surprises. With OPENMP=0 this is exactly
 * the sequential version. */
double ml_cross_val_score_mt(int n, const int *fold_id, int k,
                             MlCvScoreFn score_fn, void *ctx,
                             double *scores_out, int n_threads);

/* ================= Metrics (Phase B additions) ================= */
double ml_precision(const int *y_true, const int *y_pred, int n, int pos_label);
double ml_recall(const int *y_true, const int *y_pred, int n, int pos_label);
double ml_f1(const int *y_true, const int *y_pred, int n, int pos_label);
/* Binary ROC-AUC, rank-based with tie correction. y in {0,1}. */
double ml_roc_auc(const int *y_true, const double *y_score, int n);
/* Binary log loss, probabilities clipped to [eps,1-eps]. */
double ml_log_loss(const int *y_true, const double *y_proba, int n);

/* ================= Deep learning layers (Phase C) ================= */
/* Reshape (same numel) and axis permutation (ndim<=4). */
MlTensor *ml_reshape(MlCtx *ctx, MlTensor *a, const int *shape, int ndim);
MlTensor *ml_flatten(MlCtx *ctx, MlTensor *a);        /* -> (shape[0], rest) */
MlTensor *ml_permute(MlCtx *ctx, MlTensor *a, const int *perm);
/* Batched matmul: (B,m,k) x (B,k,n) -> (B,m,n). */
MlTensor *ml_batched_matmul(MlCtx *ctx, MlTensor *a, MlTensor *b);
/* Softmax over last axis. */
MlTensor *ml_softmax(MlCtx *ctx, MlTensor *a);

/* Conv2D: x (N,Cin,H,W), weight (Cout,Cin,KH,KW), bias (1,Cout,1,1) or NULL.
 * Direct convolution (no im2col/GEMM): correct, not fast on large inputs. */
MlTensor *ml_conv2d(MlCtx *ctx, MlTensor *x, MlTensor *weight, MlTensor *bias,
                    int stride, int padding);
MlTensor *ml_maxpool2d(MlCtx *ctx, MlTensor *x, int kernel, int stride);
MlTensor *ml_avgpool2d(MlCtx *ctx, MlTensor *x, int kernel, int stride);

/* Embedding lookup: weight (vocab, dim), indices n -> (n, dim).
 * Backward is sparse: grad rows accumulate only for used indices. */
MlTensor *ml_embedding(MlCtx *ctx, MlTensor *weight, const int *indices, int n);

/* LayerNorm over last axis; gamma/beta shape (1,...,D) broadcast or NULL. */
MlTensor *ml_layernorm(MlCtx *ctx, MlTensor *x, MlTensor *gamma, MlTensor *beta,
                       double eps);
/* BatchNorm over axis 1 (channels), stats over all other axes.
 * train=1 uses batch stats and updates running_mean/var in place
 * (momentum); train=0 uses running stats. gamma/beta (1,C,1,1)-ish or NULL. */
MlTensor *ml_batchnorm(MlCtx *ctx, MlTensor *x, MlTensor *gamma, MlTensor *beta,
                       double *running_mean, double *running_var,
                       double momentum, double eps, int train);
/* Dropout: train=1 zeroes with prob p, scales by 1/(1-p), mask drawn
 * from rng (seed-reproducible); train=0 identity (deterministic). */
MlTensor *ml_dropout(MlCtx *ctx, MlTensor *x, double p, int train, MlRng *rng);

/* Scaled dot-product attention: Q,K,V (N,T,D) -> (N,T,D).
 * causal=1 masks position i attending to j>i. No flash-attention
 * optimisation: materialises (N,T,T) scores. */
MlTensor *ml_attention(MlCtx *ctx, MlTensor *Q, MlTensor *K, MlTensor *V, int causal);
/* Add sinusoidal positional encoding to x (N,T,D). */
MlTensor *ml_add_positional_encoding(MlCtx *ctx, MlTensor *x);

typedef struct { MlTensor *W, *b; int cin, cout, kh, kw, stride, padding; } MlConv2d;
MlConv2d  ml_conv2d_new(int cin, int cout, int kh, int kw, int stride, int padding, MlRng *rng);
void      ml_conv2d_free(MlConv2d *l);
MlTensor *ml_conv2d_forward(MlCtx *ctx, MlConv2d *l, MlTensor *x);

typedef struct { MlTensor *W; int vocab, dim; } MlEmbedding;
MlEmbedding ml_embedding_new(int vocab, int dim, MlRng *rng);
void        ml_embedding_free(MlEmbedding *e);
MlTensor   *ml_embedding_forward(MlCtx *ctx, MlEmbedding *e, const int *indices, int n);

typedef struct { MlTensor *gamma, *beta; int dim; } MlLayerNorm;
MlLayerNorm ml_layernorm_new(int dim);
void        ml_layernorm_free(MlLayerNorm *l);
MlTensor   *ml_layernorm_forward(MlCtx *ctx, MlLayerNorm *l, MlTensor *x);

typedef struct { MlTensor *gamma, *beta; double *running_mean, *running_var;
                 int channels, training; double momentum; } MlBatchNorm;
MlBatchNorm ml_batchnorm_new(int channels);
void        ml_batchnorm_free(MlBatchNorm *l);
MlTensor   *ml_batchnorm_forward(MlCtx *ctx, MlBatchNorm *l, MlTensor *x);

typedef struct { double p; int training; MlRng rng; } MlDropout;
MlDropout ml_dropout_new(double p, unsigned long long seed);
MlTensor *ml_dropout_forward(MlCtx *ctx, MlDropout *d, MlTensor *x);

/* Multi-head self-attention: x (N,T,D) -> (N,T,D), D divisible by heads. */
typedef struct { MlLinear Wq, Wk, Wv, Wo; int dim, heads, causal; } MlMha;
MlMha     ml_mha_new(int dim, int heads, int causal, MlRng *rng);
void      ml_mha_free(MlMha *m);
MlTensor *ml_mha_forward(MlCtx *ctx, MlMha *m, MlTensor *x);

/* ================= MLP helper (Phase D) ================= */
/* Multi-layer perceptron trained full-batch with Adam, tanh hidden
 * layers. Exists so language bindings need one fit call instead of
 * driving the tensor graph op-by-op across an FFI boundary.
 * hidden: array of layer widths, n_hidden entries (0 = linear model). */
typedef struct MlMlp MlMlp;
typedef struct {
    const int *hidden; int n_hidden;
    double lr; int epochs; double l2;
    unsigned long long seed;
} MlMlpConfig;
/* Classifier: y in 0..classes-1, softmax cross-entropy. */
MlMlp *ml_mlp_classifier_fit(const double *X, const int *y, int n, int d,
                             int classes, const MlMlpConfig *cfg);
/* Regressor: single output, MSE loss. */
MlMlp *ml_mlp_regressor_fit(const double *X, const double *y, int n, int d,
                            const MlMlpConfig *cfg);
void   ml_mlp_predict_proba(const MlMlp *m, const double *X, int n, double *out);
void   ml_mlp_predict_class(const MlMlp *m, const double *X, int n, int *out);
void   ml_mlp_predict(const MlMlp *m, const double *X, int n, double *out);
double ml_mlp_final_loss(const MlMlp *m);
void   ml_mlp_free(MlMlp *m);

/* ================= Classical ML round 2: SVM/GP/GMM/NB/LDA/QDA/DBSCAN/IForest/t-SNE ================= */
/* Classical ML round 2.
 * To be integrated into libml.h by the maintainer. Matrices are
 * row-major double, n x d; caller owns input/output buffers.
 * Handles are opaque; free with the matching ml_*_free. */

/* ---- SVM (binary, y01 in {0,1}; simplified Platt SMO) ---- */
typedef struct MlSvm MlSvm;
enum { ML_SVM_LINEAR = 0, ML_SVM_RBF = 1 };
/* C<=0 -> 1. gamma<=0 -> 1/d (RBF only). max_iter = SMO sweeps (<=0 -> 200).
 * Returns NULL on bad input / allocation failure. Kernel matrix is
 * precomputed: O(n^2) memory, intended for small/medium n. */
MlSvm *ml_svm_fit(const double *X, const int *y01, int n, int d,
                   double C, double gamma, int kernel, int max_iter);
void ml_svm_decision(const MlSvm *svm, const double *X, int n, double *out);
void ml_svm_predict_class(const MlSvm *svm, const double *X, int n, int *out);
void ml_svm_free(MlSvm *svm);

/* ---- Gaussian process regression (RBF kernel, Cholesky) ---- */
typedef struct MlGp MlGp;
/* lengthscale<=0 -> 1, signal_var<=0 -> var(y) (or 1), noise_var<0 -> 1e-6.
 * optimize=1: coordinate grid search on log marginal likelihood over
 * (lengthscale, signal_var, noise_var), starting from the given values,
 * so optimized logML >= fixed logML. O(n^3) fit, O(n^2) memory. */
MlGp *ml_gp_fit(const double *X, const double *y, int n, int d,
                double lengthscale, double signal_var, double noise_var,
                int optimize);
/* Latent predictive mean/variance (noise_var NOT added to var_out).
 * Either out pointer may be NULL. */
void ml_gp_predict(const MlGp *gp, const double *X, int n,
                   double *mean_out, double *var_out);
double ml_gp_log_marginal_likelihood(const MlGp *gp);
void ml_gp_free(MlGp *gp);

/* ---- Gaussian mixture model (full covariance EM) ---- */
typedef struct MlGmm MlGmm;
/* reg<=0 -> 1e-6 (added to covariance diagonal). rng may be NULL
 * (deterministic seed 1). Intended for small d. */
MlGmm *ml_gmm_fit(const double *X, int n, int d, int k, int max_iter,
                  double reg, MlRng *rng);
void ml_gmm_predict(const MlGmm *gmm, const double *X, int n, int *out);
void ml_gmm_predict_proba(const MlGmm *gmm, const double *X, int n,
                          double *out /* n x k */);
const double *ml_gmm_means(const MlGmm *gmm);   /* k x d */
const double *ml_gmm_weights(const MlGmm *gmm); /* k */
double ml_gmm_loglikelihood(const MlGmm *gmm);  /* total, not per-sample */
void ml_gmm_free(MlGmm *gmm);

/* ---- Naive Bayes (Gaussian / multinomial) ---- */
typedef struct MlNb MlNb;
MlNb *ml_nb_gaussian_fit(const double *X, const int *y, int n, int d,
                         int classes);
/* X = non-negative counts. alpha<=0 -> 1 (Laplace-style smoothing). */
MlNb *ml_nb_multinomial_fit(const double *X, const int *y, int n, int d,
                            int classes, double alpha);
void ml_nb_predict_proba(const MlNb *nb, const double *X, int n,
                         double *out /* n x classes */);
void ml_nb_predict_class(const MlNb *nb, const double *X, int n, int *out);
void ml_nb_free(MlNb *nb);

/* ---- LDA / QDA ---- */
typedef struct MlLda MlLda;
/* shrinkage in [0,1]: pooled cov -> (1-s)*cov + s*(trace/d)*I. */
MlLda *ml_lda_fit(const double *X, const int *y, int n, int d, int classes,
                  double shrinkage);
void ml_lda_predict_proba(const MlLda *lda, const double *X, int n,
                          double *out /* n x classes */);
void ml_lda_predict_class(const MlLda *lda, const double *X, int n, int *out);
void ml_lda_free(MlLda *lda);

typedef struct MlQda MlQda;
/* reg<=0 -> 1e-6, added to each class covariance diagonal. */
MlQda *ml_qda_fit(const double *X, const int *y, int n, int d, int classes,
                  double reg);
void ml_qda_predict_proba(const MlQda *qda, const double *X, int n,
                          double *out /* n x classes */);
void ml_qda_predict_class(const MlQda *qda, const double *X, int n, int *out);
void ml_qda_free(MlQda *qda);

/* ---- DBSCAN ---- */
/* labels_out: cluster id >=0, noise = -1. Returns cluster count,
 * or -1 on bad input. O(n^2) exact neighbourhood search. */
int ml_dbscan(const double *X, int n, int d, double eps, int min_samples,
              int *labels_out);

/* ---- Isolation forest ---- */
typedef struct MlIforest MlIforest;
/* n_trees<=0 -> 100, subsample<=0 -> 256 (capped at n). rng may be NULL. */
MlIforest *ml_iforest_fit(const double *X, int n, int d, int n_trees,
                          int subsample, MlRng *rng);
/* Anomaly score in (0,1]; higher = more anomalous. */
void ml_iforest_score(const MlIforest *m, const double *X, int n, double *out);
void ml_iforest_free(MlIforest *m);

/* ---- t-SNE (exact O(n^2) affinities and gradient; small n only) ---- */
/* Y_out: n x 2 embedding. perplexity must be < n (clamped to n/3-ish
 * range if out of bounds is NOT done: returns -1 if perplexity>=n).
 * lr<=0 -> 200. rng may be NULL. Returns 0 on success, -1 on error.
 * NOTE: UMAP is intentionally not implemented (see README). */
int ml_tsne(const double *X, int n, int d, double perplexity, int iters,
            double lr, MlRng *rng, double *Y_out);


/* ================= Histogram GBM + permutation importance ================= */
/* trees2 - histogram gradient boosting + permutation importance.
 *
 * A second tree engine alongside the exact-split trees in libml.h
 * (src/trees.c is untouched). Pure C, only libm. Double precision.
 *
 * Histogram GBM design
 * --------------------
 * - Binning: each numeric feature is binned once on the training data
 *   into at most max_bins (<=256) bins using quantile thresholds
 *   (unique-value midpoints when few distinct values). Split search
 *   then runs on per-node histograms over bins, not raw values.
 *   One-hot 0/1 features work as ordinary numeric features (2 bins).
 * - Missing values: NaN is a first-class citizen. At every split the
 *   search tries sending NaN rows left AND right and keeps the better
 *   gain; a dedicated "missing-only vs rest" split is also considered.
 *   The learned direction is stored per node and used at predict time.
 *   No imputation needed.
 * - Categorical features: mark them in cfg.categorical (per-feature
 *   0/1, NULL = all numeric). Values are integer codes stored as
 *   double (rounded). Splits are one-vs-rest: category==c vs the rest,
 *   for each retained code c. At most 128 distinct codes per feature
 *   are retained (the most frequent in training); rarer codes and
 *   codes unseen at predict time fall into an "other" bin that always
 *   goes to the rest side. NaN in a categorical feature follows the
 *   same learned missing direction as numeric features.
 * - Loss / leaf values: Newton steps with XGBoost-style
 *   regularisation: leaf = soft_threshold(-sum(g), reg_alpha) /
 *   (sum(h)+reg_lambda), optionally clipped to max_delta_step and
 *   to monotone-constraint bounds. Split gain is the regularised
 *   second-order objective reduction; a split must beat gamma and
 *   both children must reach min_child_weight (hessian sum) and
 *   min_samples_leaf. Regressor: squared loss (g=F-y, h=1).
 *   Classifier: softmax cross-entropy, one tree per class per round,
 *   gradients for all classes computed from the same round-start
 *   probabilities. Binary classification also uses 2 classes / 2 trees
 *   per round (no single-logit special case) for uniformity.
 * - Subsample: row subsampling without replacement per round (the
 *   same subset for all class trees in a round), drawn from rng.
 *   colsample_bytree picks a feature subset per tree,
 *   colsample_bylevel a further subset per depth level.
 * - Growth: level-wise (depthwise, default) or leaf-wise best-first
 *   (LightGBM style, num_leaves caps the leaf count; max_depth still
 *   caps depth). Oblivious mode (CatBoost style) uses one shared
 *   split per depth level across all nodes at that level.
 * - Histogram subtraction: only the smaller child's histogram is
 *   built by scanning rows; the larger child's is parent minus
 *   smaller. Feature-parallel histogram/split search under OpenMP
 *   when built with it (Makefile OPENMP=1, the default; OPENMP=0
 *   removes the libgomp dependency). Results are identical for any
 *   thread count: large histograms use a fixed row-block
 *   decomposition reduced in block order, split choice is merged
 *   deterministically. On CPU-quota-limited containers OpenMP
 *   spin-waiting can make multithreading slower than one thread;
 *   set OMP_WAIT_POLICY=PASSIVE there (measured: 10.9s -> 4.8s).
 * - DART: dart=1 drops a random subset of existing trees each round
 *   (rate dart_rate), fits the new tree against the model without
 *   the dropped trees, then rescales dropped/new tree weights by
 *   k/(k+1) and 1/(k+1) (k = number dropped, per class for
 *   classifiers). Incompatible with early stopping truncation
 *   semantics: early stopping still truncates by round, but DART
 *   weights of later rounds have already rescaled earlier trees, so
 *   combining the two is not recommended. DART dropout replaces
 *   shrinkage: use learning_rate near 1.0 with DART (at lr=0.1 the
 *   rescaled weights saturate around 1/dart_rate total and the
 *   model underfits - measured R2 0.67 vs 0.98 at lr=1).
 * - Monotone constraints: cfg.monotone_constraints[j] in {-1,0,+1}
 *   (NULL = none). Enforced with XGBoost-style inherited output
 *   bounds around the parent leaf value, so the fitted function is
 *   monotone in that feature (numeric splits only; a constraint on
 *   a categorical feature is ignored).
 * - Ordered target encoding: cfg.categorical_encoding=1 replaces
 *   native one-vs-rest categorical splits with CatBoost-style
 *   ordered target statistics (permutation order, prior smoothing
 *   cfg.cat_prior_weight; a row's encoding never uses its own
 *   target). Predict uses full-training smoothed means per code;
 *   unseen/rare codes get the prior (global mean). Regressor and
 *   binary classifier only; multiclass falls back to native splits.
 * - Early stopping: if early_stopping_rounds>0 and a validation set
 *   is supplied, validation MSE (regressor) / log-loss (classifier)
 *   is evaluated after each round; training stops after that many
 *   rounds without improvement and the model is TRUNCATED to the best
 *   round, so predict uses best_iteration rounds. Without early
 *   stopping, best_iteration == rounds actually trained.
 *
 * - GOSS (cfg.goss=1, LightGBM gradient-based one-side sampling):
 *   per tree, the top_rate fraction of rows with the largest
 *   |gradient| are always kept; other_rate of the remaining rows are
 *   sampled uniformly and their gradient/hessian are amplified by
 *   (1-top_rate)/other_rate so split statistics stay approximately
 *   unbiased. Mutually exclusive with row subsample: goss=1 ignores
 *   cfg.subsample. min_samples_leaf counts sampled rows, not weights.
 *   Selection is per tree (per class for classifiers, using that
 *   class's gradients). See ml_goss_sample().
 * - EFB (cfg.efb=1, LightGBM exclusive feature bundling): sparse
 *   numeric features (nonzero fraction <= 1/2; 0 means "absent")
 *   that rarely are nonzero together are bundled into one feature
 *   with disjoint offset ranges, reducing the binned feature count.
 *   Categorical and monotone-constrained features are never bundled.
 *   Predict applies the same bundling transparently;
 *   ml_hist_gbm_feature_importance still returns d_orig entries
 *   (a bundle's gain is split equally among its members - an
 *   attribution convention, not a measurement).
 *   ml_hist_gbm_n_bundled_features() reports the reduced count.
 *
 * Config sanitisation: a zeroed config is usable - n_estimators<=0
 * ->100, learning_rate<=0 ->0.1, max_depth==0 ->6, max_depth<0 ->
 * unlimited (internal safety cap 32), min_samples_leaf<=0 ->1,
 * subsample/colsample outside (0,1] ->1.0, max_bins<=0 ->255,
 * clamped to [2,256], reg_lambda<0 ->1, reg_alpha/gamma/
 * min_child_weight/max_delta_step <=0 -> disabled (0),
 * num_leaves<=0 ->31, n_threads<=0 -> all cores (OpenMP builds;
 * ignored otherwise), dart_rate outside (0,1) ->0.1,
 * cat_prior_weight<=0 ->1. ml_hist_gbm_default_config() returns
 * explicit defaults (n_estimators=200, reg_lambda=1 there).
 * NOTE: a zeroed config therefore gets reg_lambda=0, unlike the
 * default config's 1 - set it explicitly if you zero the struct.
 *
 * All matrices row-major double, n x d. Caller owns buffers.
 * Fit returns NULL on invalid input (n<=0, d<=0, classes<2, NULL X/y).
 * rng may be NULL (a fixed internal seed is used).
 */

typedef struct MlHistGbm MlHistGbm;

enum { ML_GBM_GROW_LEVEL = 0, ML_GBM_GROW_LEAF = 1 };
enum { ML_GBM_CAT_NATIVE = 0, ML_GBM_CAT_ORDERED_TARGET = 1 };

typedef struct {
    int n_estimators;
    double learning_rate;
    int max_depth;            /* 0 -> 6; <0 -> unlimited (cap 32) */
    int min_samples_leaf;
    double subsample;         /* row subsample fraction, (0,1] */
    int max_bins;             /* <=256; <=0 -> 255 */
    int early_stopping_rounds;/* 0 = off; needs a validation set */
    const int *categorical;   /* d entries 0/1, or NULL = all numeric.
                                 Borrowed at fit time only. */
    /* --- XGBoost/LightGBM/CatBoost-style additions --- */
    double reg_lambda;        /* L2 leaf penalty; <0 -> 1 */
    double reg_alpha;         /* L1 leaf penalty (soft threshold) */
    double gamma;             /* min split gain (objective reduction) */
    double min_child_weight;  /* min hessian sum per child */
    double max_delta_step;    /* clip |leaf value|; <=0 = off */
    double colsample_bytree;  /* feature fraction per tree, (0,1] */
    double colsample_bylevel; /* feature fraction per depth, (0,1] */
    int growth_policy;        /* ML_GBM_GROW_LEVEL / ML_GBM_GROW_LEAF */
    int num_leaves;           /* leaf-wise cap; <=0 -> 31 */
    int n_threads;            /* <=0 = all cores; OpenMP builds only */
    int dart;                 /* 1 = DART dropout of earlier trees */
    double dart_rate;         /* drop probability per tree, (0,1) */
    int oblivious;            /* 1 = CatBoost oblivious trees */
    const int *monotone_constraints; /* d entries -1/0/+1 or NULL.
                                 Borrowed at fit time only. */
    int categorical_encoding; /* ML_GBM_CAT_NATIVE / _ORDERED_TARGET */
    double cat_prior_weight;  /* ordered-encoding prior weight; <=0 -> 1 */
    /* --- GOSS / EFB (LightGBM-style) --- */
    int goss;                 /* 1 = gradient-based one-side sampling.
                                 Mutually exclusive with subsample<1:
                                 when goss=1, subsample is IGNORED
                                 (GOSS does its own row selection). */
    double goss_top_rate;     /* fraction of largest-|gradient| rows
                                 always kept; outside (0,1) -> 0.2 */
    double goss_other_rate;   /* fraction of remaining rows sampled
                                 (weights amplified by
                                 (1-top_rate)/other_rate);
                                 outside (0,1) -> 0.1 */
    int efb;                  /* 1 = exclusive feature bundling of
                                 sparse mutually-exclusive features
                                 before binning (see MlEfb below) */
    double efb_max_conflict_rate; /* tolerated bundle conflict rate;
                                 <0 -> 0 */
} MlHistGbmConfig;

MlHistGbmConfig ml_hist_gbm_default_config(void);

/* X_val/y_val may be NULL with n_val=0 (no early stopping then). */
MlHistGbm *ml_hist_gbm_regressor_fit(const double *X, const double *y,
                                     int n, int d,
                                     const MlHistGbmConfig *cfg,
                                     const double *X_val, const double *y_val,
                                     int n_val, MlRng *rng);
/* y / y_val: class labels 0..classes-1. */
MlHistGbm *ml_hist_gbm_classifier_fit(const double *X, const int *y,
                                      int n, int d, int classes,
                                      const MlHistGbmConfig *cfg,
                                      const double *X_val, const int *y_val,
                                      int n_val, MlRng *rng);

/* Regressor output. On a classifier, writes the predicted class label
 * as double (use predict_proba/predict_class for the real thing). */
void ml_hist_gbm_predict(const MlHistGbm *m, const double *X, int n,
                         double *out);
/* proba: n x classes row-major (classifier only; no-op otherwise). */
void ml_hist_gbm_predict_proba(const MlHistGbm *m, const double *X, int n,
                               double *proba);
void ml_hist_gbm_predict_class(const MlHistGbm *m, const double *X, int n,
                               int *out);
/* Rounds actually used by predict (after early-stopping truncation). */
int  ml_hist_gbm_best_iteration(const MlHistGbm *m);
/* Total trees stored (rounds x trees-per-round, after truncation). */
int  ml_hist_gbm_n_trees(const MlHistGbm *m);
/* Leaf count of tree t (0-based), or -1 if t is out of range. */
int  ml_hist_gbm_tree_leaves(const MlHistGbm *m, int t);
/* Number of split nodes across all stored trees. */
int  ml_hist_gbm_n_splits(const MlHistGbm *m);
/* Threads the library was built to use at most (OpenMP max), else 1. */
int  ml_hist_gbm_max_threads(void);

/* Ordered target encoding for one categorical column (CatBoost
 * style): rows are visited in a random permutation; each row's
 * encoding is (sum of targets of earlier rows with the same code
 * + prior_weight * mean(y)) / (count of earlier rows + prior_weight),
 * so a row's own target never leaks into its encoding. codes are
 * arbitrary integers. prior_weight<=0 -> 1. rng may be NULL.
 * Returns 0 on success, -1 on bad input. */
int ml_ordered_target_encode(const int *codes, const double *y, int n,
                             double prior_weight, MlRng *rng, double *out);
/* 1 for a regressor, else the number of classes. */
int  ml_hist_gbm_n_classes(const MlHistGbm *m);
/* out: d entries, total split gain per feature over the trees used by
 * predict, normalised to sum to 1 (all zero if no split was made). */
void ml_hist_gbm_feature_importance(const MlHistGbm *m, double *out);
void ml_hist_gbm_free(MlHistGbm *m);

/* ================= Permutation importance (generic) ================= */
/* score_fn returns a higher-is-better score of whatever model ctx
 * holds, evaluated on X (n rows; ctx knows d and the targets). */
typedef double (*MlScoreFn)(void *ctx, const double *X, int n);
/* out[j] = baseline score - mean score with column j shuffled,
 * averaged over n_repeats shuffles (<=0 -> 1). X is not modified.
 * rng may be NULL (fixed internal seed). */
void ml_permutation_importance(MlScoreFn score_fn, void *ctx,
                               const double *X, int n, int d,
                               int n_repeats, MlRng *rng, double *out);

/* ================= RNN/LSTM/GRU, Transformer block, serialization ================= */
/* libml DL gap category 4: RNN/LSTM/GRU, Transformer encoder block,
 * parameter serialization. Built purely on the existing tensor
 * autodiff API in libml.h (no new ops): sequences are unrolled one
 * timestep at a time as 2D (batch, dim) graphs, so BPTT is just
 * reverse-mode autodiff through the unrolled graph.
 * Double precision throughout. See src/rnn.c / transformer.c /
 * serialize.c for implementation notes and limitations. */

/* ================= RNN / LSTM / GRU =================
 * All three take x (batch, T, input) and return (batch, T, hidden).
 * If h_last_out is non-NULL it receives h_T, shape (batch, hidden)
 * (the same graph node as the last output slice; using both in one
 * loss is fine). Initial h (and c for LSTM) are zero. There is no
 * packed-sequence / variable-length support and no bidirectionality.
 * Weights are Xavier-scaled normals; biases start at zero except the
 * LSTM forget-gate bias, which starts at 1 (standard trick so the
 * cell can remember from the start of training). */

typedef struct { MlTensor *Wxh, *Whh, *b; int input, hidden; } MlRnn;
/* Wxh (input,hidden), Whh (hidden,hidden), b (1,hidden).
 * h_t = tanh(x_t Wxh + h_{t-1} Whh + b) */
MlRnn     ml_rnn_new(int input, int hidden, MlRng *rng);
void      ml_rnn_free(MlRnn *l);
MlTensor *ml_rnn_forward(MlCtx *ctx, MlRnn *l, MlTensor *x,
                         MlTensor **h_last_out);

/* Wx (input,4H), Wh (hidden,4H), b (1,4H).
 * Gate order along the 4H axis: [i, f, g, o] (input, forget,
 * candidate, output), i.e. columns 0..H-1 are i, H..2H-1 are f, etc.
 * c_t = f*c_{t-1} + i*tanh(g);  h_t = o*tanh(c_t). */
typedef struct { MlTensor *Wx, *Wh, *b; int input, hidden; } MlLstm;
MlLstm    ml_lstm_new(int input, int hidden, MlRng *rng);
void      ml_lstm_free(MlLstm *l);
MlTensor *ml_lstm_forward(MlCtx *ctx, MlLstm *l, MlTensor *x,
                          MlTensor **h_last_out);

/* Wx (input,3H), Wh (hidden,3H), b (1,3H).
 * Gate order along the 3H axis: [r, z, n] (reset, update, new).
 * With gx = x_t Wx + b and gh = h_{t-1} Wh, split into r/z/n parts:
 *   r = sigmoid(gx_r + gh_r);  z = sigmoid(gx_z + gh_z);
 *   n = tanh(gx_n + r*gh_n);   h_t = (1-z)*n + z*h_{t-1}.
 * (Single shared bias, carried on the input side; this differs from
 * PyTorch's two-bias formulation in where b_n lands, nothing else.) */
typedef struct { MlTensor *Wx, *Wh, *b; int input, hidden; } MlGru;
MlGru     ml_gru_new(int input, int hidden, MlRng *rng);
void      ml_gru_free(MlGru *l);
MlTensor *ml_gru_forward(MlCtx *ctx, MlGru *l, MlTensor *x,
                         MlTensor **h_last_out);

/* ================= Transformer encoder block =================
 * Pre-norm (the modern default; trains stably without warmup):
 *   x = x + Dropout(MHA(LN1(x)))
 *   x = x + Dropout(FFN(LN2(x))),  FFN = fc2(GELU(fc1(.)))
 * GELU is the sigmoid approximation x*sigmoid(1.702x) built from
 * existing ops. Attention is non-causal (encoder). No positional
 * encoding inside the block: add ml_add_positional_encoding (or a
 * learned embedding) to the input outside, and a final LayerNorm
 * after a stack of pre-norm blocks. x (N,T,dim) -> (N,T,dim);
 * dim must be divisible by heads.
 * seed seeds the dropout RNG; rng drives weight init (if rng is
 * NULL a local RNG seeded with seed is used for both). training=1
 * by default; set block.training=0 for deterministic eval. */
typedef struct {
    MlMha mha; MlLayerNorm ln1, ln2; MlLinear fc1, fc2;
    MlDropout drop; int dim, hidden, training;
} MlTransformerBlock;
MlTransformerBlock ml_transformer_block_new(int dim, int heads, int hidden,
                                            double dropout_p,
                                            unsigned long long seed,
                                            MlRng *rng);
void      ml_transformer_block_free(MlTransformerBlock *b);
MlTensor *ml_transformer_block_forward(MlCtx *ctx, MlTransformerBlock *b,
                                       MlTensor *x);

/* Parameter collectors for optimizers / serialization: fill out[]
 * with up to max param pointers, return the total count (3 for the
 * recurrent layers, 16 for the transformer block). */
int ml_rnn_params(MlRnn *l, MlTensor **out, int max);
int ml_lstm_params(MlLstm *l, MlTensor **out, int max);
int ml_gru_params(MlGru *l, MlTensor **out, int max);
int ml_transformer_block_params(MlTransformerBlock *b, MlTensor **out, int max);

/* ================= Parameter serialization =================
 * Custom binary format, version 1, native byte order (not portable
 * across endianness; doubles are stored raw):
 *   char[4]  magic "LML1"
 *   uint32   version (=1)
 *   int32    n_params
 *   per param: int32 ndim, int32 shape[ndim], double data[numel]
 * ml_params_save returns 0 on success, -1 on any I/O or argument
 * error (a partial file may remain). ml_params_load validates the
 * whole file first -- magic, version, param count, and every
 * param's ndim/shape against the targets, plus no truncation and
 * no trailing bytes -- and only then writes into the params, so a
 * failed load (-1) leaves every param untouched. Gradients are not
 * stored. Params must be ml_param tensors (their data buffers are
 * written in place). */
int ml_params_save(const char *path, MlTensor **params, int n_params);
int ml_params_load(const char *path, MlTensor **params, int n_params);

/* ================= Preprocessing, pipeline, hyperparameter search ================= */
/* libml engineering layer (gap category 5): preprocessing, pipeline,
 * hyperparameter search. Pure C, only libm. Double precision.
 * Matrices row-major double, n x d. Caller owns input/output buffers;
 * fitted objects own their internal state and are freed with *_free.
 * All fit functions return NULL on invalid arguments / allocation
 * failure (specific extra conditions documented per function).
 */

/* ================= Imputer ================= */
/* Fills NaN entries with a per-column statistic fitted on X.
 * NaNs in the fit data are ignored when computing the statistic.
 * A column that is entirely NaN at fit time gets fill value 0.0. */
typedef enum { ML_IMPUTE_MEAN=0, ML_IMPUTE_MEDIAN=1 } MlImputeStrategy;
typedef struct MlImputer MlImputer;
MlImputer *ml_imputer_fit(const double *X, int n, int d, MlImputeStrategy strategy);
void ml_imputer_transform(const MlImputer *m, double *X, int n); /* in place */
const double *ml_imputer_fill_values(const MlImputer *m);        /* length d */
int  ml_imputer_dim(const MlImputer *m);
void ml_imputer_free(MlImputer *m);

/* ================= MinMaxScaler ================= */
/* Maps each column to [0,1] using fit-time min/max. No clipping:
 * out-of-range values at transform time extrapolate linearly.
 * Constant column (max==min): finite values map to 0.0, NaN stays NaN.
 * NaNs in fit data are ignored; an all-NaN column gets min=max=0. */
typedef struct MlMinMaxScaler MlMinMaxScaler;
MlMinMaxScaler *ml_minmax_scaler_fit(const double *X, int n, int d);
void ml_minmax_scaler_transform(const MlMinMaxScaler *m, double *X, int n); /* in place */
const double *ml_minmax_scaler_min(const MlMinMaxScaler *m); /* length d */
const double *ml_minmax_scaler_max(const MlMinMaxScaler *m); /* length d */
int  ml_minmax_scaler_dim(const MlMinMaxScaler *m);
void ml_minmax_scaler_free(MlMinMaxScaler *m);

/* ================= OneHotEncoder ================= */
/* Integer codes -> one-hot rows. n_categories=0 means auto (max code + 1
 * over the fit data; NULL if no non-negative code present).
 * Unknown codes at transform time (negative or >= k) give an all-zero row. */
typedef struct MlOneHot MlOneHot;
MlOneHot *ml_onehot_fit(const int *codes, int n, int n_categories);
void ml_onehot_transform(const MlOneHot *m, const int *codes, int n, double *out); /* n x k */
int  ml_onehot_n_categories(const MlOneHot *m);
void ml_onehot_free(MlOneHot *m);

/* ================= OrdinalEncoder ================= */
/* Integer codes -> 0..k-1 by sorted order of the distinct fit codes
 * (sklearn-style). Unseen codes at transform time map to -1. */
typedef struct MlOrdinal MlOrdinal;
MlOrdinal *ml_ordinal_fit(const int *codes, int n);
void ml_ordinal_transform(const MlOrdinal *m, const int *codes, int n, int *out);
int  ml_ordinal_n_categories(const MlOrdinal *m);
const int *ml_ordinal_categories(const MlOrdinal *m); /* sorted, length k */
void ml_ordinal_free(MlOrdinal *m);

/* ================= Pipeline ================= */
/* Concrete pipeline: [imputer] -> [scaler] -> model.
 * Order matters: the imputer is fitted first, the scaler on imputed data.
 * Models: logistic regression and GBM are BINARY only; random forest
 * supports multiclass. ml_pipeline_fit returns NULL when classes>2 and
 * model != ML_PIPE_RF, when any label is outside 0..classes-1, or when
 * X contains NaN while impute == ML_PIPE_IMPUTE_NONE (refusing to train
 * on silent NaNs). Predict does not modify the caller's X.
 * If impute == NONE and predict-time X contains NaN, probabilities will
 * be NaN/garbage - that combination is the caller's responsibility. */
typedef enum { ML_PIPE_IMPUTE_NONE=0, ML_PIPE_IMPUTE_MEAN=1, ML_PIPE_IMPUTE_MEDIAN=2 } MlPipeImpute;
typedef enum { ML_PIPE_SCALE_NONE=0, ML_PIPE_SCALE_STANDARD=1, ML_PIPE_SCALE_MINMAX=2 } MlPipeScaler;
typedef enum { ML_PIPE_LOGISTIC=0, ML_PIPE_RF=1, ML_PIPE_GBM=2 } MlPipeModel;

typedef struct {
    MlPipeImpute impute;
    MlPipeScaler scaler;
    MlPipeModel  model;
    unsigned long long seed;   /* RF / GBM randomness */
    /* Model hyperparameters. In a user-supplied config, non-positive
     * counts / rates fall back to the defaults noted here. */
    double logistic_lr;        /* default 0.5   */
    int    logistic_iters;     /* default 1000  */
    double logistic_l2;        /* default 1e-4 (0 is honoured) */
    int    rf_n_estimators;    /* default 100   */
    int    rf_max_depth;       /* -1 or 0 = unlimited */
    int    rf_min_samples_leaf;/* default 1     */
    int    gbm_n_estimators;   /* default 100   */
    double gbm_learning_rate;  /* default 0.1   */
    int    gbm_max_depth;      /* default 3     */
    int    gbm_min_samples_leaf;/* default 1    */
    double gbm_subsample;      /* default 1.0, in (0,1] */
} MlPipelineConfig;

/* mean impute + standard scale + logistic, seed 42. */
MlPipelineConfig ml_pipeline_config_default(void);

typedef struct MlPipeline MlPipeline;
/* cfg == NULL uses ml_pipeline_config_default(). */
MlPipeline *ml_pipeline_fit(const double *X, const int *y, int n, int d,
                            int classes, const MlPipelineConfig *cfg);
void ml_pipeline_predict_proba(const MlPipeline *m, const double *X, int n,
                               double *out); /* n x classes, rows sum to 1 */
void ml_pipeline_predict_class(const MlPipeline *m, const double *X, int n, int *out);
int  ml_pipeline_classes(const MlPipeline *m);
int  ml_pipeline_dim(const MlPipeline *m);
void ml_pipeline_free(MlPipeline *m);

/* ================= Hyperparameter search ================= */
/* Objective to MAXIMISE (negate a loss yourself). params has dim entries.
 * All three return 0 on success, -1 on invalid arguments.
 * best_params (dim entries, caller-allocated) and best_score receive the
 * best point actually evaluated. NaN objective values are treated as
 * worst-possible and never selected (unless every evaluation is NaN, in
 * which case best_score is -inf and best_params is the first point tried;
 * for BayesOpt an all-NaN initial design returns -1 instead). */
typedef double (*MlObjectiveFn)(const double *params, int dim, void *ctx);

/* Cartesian product: every dimension takes values from the same grid
 * grid_values[0..values_per_dim-1]. Total evaluations =
 * values_per_dim^dim; returns -1 if that would overflow / exceed 1e8. */
int ml_grid_search(MlObjectiveFn fn, void *ctx,
                   const double *grid_values, int dim, int values_per_dim,
                   double *best_params, double *best_score);

/* Uniform random search in the box [lo,hi]^dim, n_iter evaluations. */
int ml_random_search(MlObjectiveFn fn, void *ctx,
                     const double *lo, const double *hi, int dim, int n_iter,
                     MlRng *rng, double *best_params, double *best_score);

/* Bayesian optimisation: GP surrogate (isotropic RBF kernel on the unit
 * cube, y standardised, lengthscale chosen each round by maximising the
 * marginal likelihood over a fixed grid, tiny fixed noise 1e-6 - i.e. it
 * assumes a near-deterministic objective) + Expected Improvement
 * (xi=0.01 in standardised units), maximised by random candidates
 * (uniform + local perturbations of the incumbent) plus pattern-search
 * refinement. Initial design is a Latin hypercube of n_init points
 * (clamped to at least 2), then n_iter sequential EI rounds.
 * Recommended dim <= 10 and total evaluations <= ~200: each round refits
 * the GP with an O(N^3) Cholesky per candidate lengthscale. Hard cap
 * dim <= 32. Degenerate dimensions (lo==hi) are allowed and stay fixed. */
int ml_bayes_opt(MlObjectiveFn fn, void *ctx,
                 const double *lo, const double *hi, int dim,
                 int n_init, int n_iter, MlRng *rng,
                 double *best_params, double *best_score);

/* ================= GOSS / EFB / ONNX export ================= */
/* GOSS row selection (LightGBM gradient-based one-side sampling).
 * Keeps the ceil(top_rate*n) rows with largest |grad| (weight 1),
 * samples ceil(other_rate*n) of the rest uniformly without
 * replacement and gives them weight (1-top_rate)/other_rate.
 * idx_out / weight_out are caller-allocated with room for n entries;
 * returns the number selected, or -1 on bad input. If
 * top_rate+other_rate >= 1 every row is selected with weight 1.
 * Rates outside (0,1) fall back to top=0.2, other=0.1. Ties in
 * |grad| break by row index, so a fixed rng seed is reproducible.
 * rng may be NULL (fixed internal seed). */
int ml_goss_sample(const double *grad, int n, double top_rate,
                   double other_rate, MlRng *rng,
                   int *idx_out, double *weight_out);

/* Exclusive feature bundling (LightGBM EFB) as a standalone
 * transformer. Sparse numeric features (nonzero fraction <= 1/2,
 * 0 = absent) are greedily bundled (largest nonzero count first)
 * into shared features when the conflict rate - rows where the
 * candidate and an existing bundle member are both nonzero, over n
 * - stays <= max_conflict_rate (<0 -> 0). Dense features and
 * singleton bundles pass through unchanged. Inside a bundle each
 * feature is encoded into its own disjoint unit interval
 * (offset + scaled value, monotone within the feature, clipped to
 * the fit-time nonzero range); an all-absent bundle encodes to 0,
 * and NaN propagates when no member is nonzero. On a conflict
 * (several members nonzero) the lowest-indexed member wins - the
 * information loss LightGBM accepts, bounded by the conflict rate.
 * Transform output is n x ml_efb_n_bundles(). */
typedef struct MlEfb MlEfb;
MlEfb *ml_efb_fit(const double *X, int n, int d, double max_conflict_rate);
void ml_efb_transform(const MlEfb *e, const double *X, int n, double *out);
int  ml_efb_n_bundles(const MlEfb *e);        /* bundled feature count */
int  ml_efb_bundle_of(const MlEfb *e, int j); /* bundle of feature j, -1 bad */
void ml_efb_free(MlEfb *e);

/* Bundled feature count the trees actually see (== d when efb off). */
int ml_hist_gbm_n_bundled_features(const MlHistGbm *m);

/* ONNX export (hand-written protobuf, no external dependency).
 * GBM: ai.onnx.ml TreeEnsembleRegressor / TreeEnsembleClassifier
 * (opset 3), float32 input "input" [N,d], regressor output
 * "variable" [N,1], classifier outputs "label" int64 [N] and
 * "probabilities" [N,classes] (post_transform=SOFTMAX; the softmax
 * over init_logits + lr*sum(tree_weights*leaf) matches
 * ml_hist_gbm_predict_proba up to float32 rounding). Numeric
 * (<= threshold), categorical (== code) and learned missing-value
 * directions are all represented. NOT exportable (returns -1):
 * models trained with EFB or ordered target encoding, because the
 * preprocessing is not represented in the graph - retrain without
 * them or apply the transform outside ONNX.
 * MLP: standard ai.onnx ops (Gemm/Tanh[/Softmax], opset 13),
 * float32; classifier output "probabilities", regressor "output".
 * Thresholds/weights are stored float32, so ONNX predictions match
 * the double-precision C model only to float32 accuracy.
 * Returns 0 on success, -1 on bad input / I/O error. */
int ml_hist_gbm_export_onnx(const MlHistGbm *m, const char *path);
int ml_mlp_export_onnx(const MlMlp *m, const char *path);

/* ================= Sequence model helper (RNN/LSTM/GRU/Transformer) ================= */
/* Many-to-one sequence model trained in one C-side fit call (Adam,
 * mini-batches, per-epoch shuffle), so language bindings need one
 * call instead of driving the tensor graph op-by-op across an FFI
 * boundary (same rationale as the MlMlp helper). X is row-major
 * n x T x input_dim; the head reads one representation per sequence:
 *  - recurrent kinds: h_T (last hidden state) -> linear head;
 *    cfg.dropout > 0 drops h_T during training only.
 *  - ML_SEQ_TRANSFORMER: per-token input projection to hidden_dim,
 *    sinusoidal positional encoding, n_blocks pre-norm encoder
 *    blocks (dropout inside the blocks), final LayerNorm, then the
 *    last token's representation -> linear head. hidden_dim must be
 *    divisible by n_heads.
 * Regressor: y is n x output_dim, MSE loss. Classifier: y is n
 * labels in 0..classes-1, softmax cross-entropy, output_dim ==
 * classes. L2 penalty is cfg.l2 * sum(W^2) over weight matrices
 * only (not biases / LayerNorm gamma+beta). A fixed cfg.seed
 * reproduces init, shuffling and dropout exactly.
 * Config defaults (non-positive / NaN fields): hidden_dim 32,
 * n_heads 4, n_blocks 1, ffn_dim 2*hidden_dim, lr 0.01, epochs 100,
 * batch_size 32, l2 0, dropout 0 (clamped to [0, 0.9]). cfg may be
 * NULL (all defaults, kind ML_SEQ_RNN for the fit helpers).
 * initial/final loss are the full-training-set loss with dropout
 * off, evaluated before/after training (NaN for an untrained model
 * from ml_seq_model_new). Predict is deterministic (dropout off)
 * and accepts any T >= 1, not only the training T.
 * Limitations: single recurrent layer, no bidirectionality, no
 * packed/variable-length sequences or masking, no lr schedule or
 * gradient clipping. Fit returns NULL on invalid arguments
 * (including classifier labels outside 0..classes-1 and
 * hidden_dim % n_heads != 0 for the transformer). */
enum { ML_SEQ_RNN = 0, ML_SEQ_LSTM = 1, ML_SEQ_GRU = 2,
       ML_SEQ_TRANSFORMER = 3 };
typedef struct MlSeqModel MlSeqModel;
typedef struct {
    int kind;                 /* ML_SEQ_* */
    int hidden_dim;
    int n_heads;              /* transformer only */
    int n_blocks;             /* transformer only */
    int ffn_dim;              /* transformer FFN width; <=0 -> 2*hidden */
    double dropout;           /* [0, 0.9], training only */
    double lr;                /* Adam */
    int epochs;
    int batch_size;           /* rows per step; >= n = full batch */
    double l2;
    unsigned long long seed;
} MlSeqConfig;
/* Untrained model (e.g. to load saved params into). The explicit
 * kind argument overrides cfg->kind. */
MlSeqModel *ml_seq_model_new(int kind, int input_dim, int output_dim,
                             int is_classifier, const MlSeqConfig *cfg);
MlSeqModel *ml_seq_regressor_fit(const double *X, const double *y,
                                 int n, int T, int input_dim,
                                 int output_dim, const MlSeqConfig *cfg);
MlSeqModel *ml_seq_classifier_fit(const double *X, const int *y,
                                  int n, int T, int input_dim,
                                  int classes, const MlSeqConfig *cfg);
/* Raw head output, n x output_dim (logits for a classifier). */
void   ml_seq_model_predict(const MlSeqModel *m, const double *X,
                            int n, int T, double *out);
/* Softmax probabilities, n x classes (classifier; on a regressor it
 * still softmaxes the raw output rows). */
void   ml_seq_model_predict_proba(const MlSeqModel *m, const double *X,
                                  int n, int T, double *out);
void   ml_seq_model_predict_class(const MlSeqModel *m, const double *X,
                                  int n, int T, int *out);
double ml_seq_model_initial_loss(const MlSeqModel *m);
double ml_seq_model_final_loss(const MlSeqModel *m);
int    ml_seq_model_kind(const MlSeqModel *m);
int    ml_seq_model_input_dim(const MlSeqModel *m);
int    ml_seq_model_output_dim(const MlSeqModel *m);
int    ml_seq_model_is_classifier(const MlSeqModel *m);
int    ml_seq_model_n_params(const MlSeqModel *m);
/* Parameter save/load via the LML1 format (ml_params_save/load).
 * Load validates count and every shape against this model first,
 * so the target must have the same kind/dims/blocks; a failed load
 * (-1) leaves the model untouched. Architecture/hyperparameters
 * are NOT stored in the file. */
int    ml_seq_model_save_params(const MlSeqModel *m, const char *path);
int    ml_seq_model_load_params(MlSeqModel *m, const char *path);
void   ml_seq_model_free(MlSeqModel *m);   /* NULL-safe */

#endif
