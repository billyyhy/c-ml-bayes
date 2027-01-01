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

#endif
