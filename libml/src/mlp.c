#include "libml.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

struct MlMlp {
    MlLinear *layers; int n_layers;
    int d, out_dim, is_classifier;
    double final_loss;
};

static MlMlp *mlp_build(int d, int out_dim, int is_classifier,
                        const MlMlpConfig *cfg, MlRng *rng){
    MlMlp *m = calloc(1, sizeof *m);
    m->n_layers = cfg->n_hidden + 1;
    m->layers = malloc(m->n_layers * sizeof(MlLinear));
    m->d = d; m->out_dim = out_dim; m->is_classifier = is_classifier;
    int in = d;
    for (int i = 0; i < cfg->n_hidden; i++){
        m->layers[i] = ml_linear_new(in, cfg->hidden[i], rng);
        in = cfg->hidden[i];
    }
    m->layers[m->n_layers-1] = ml_linear_new(in, out_dim, rng);
    return m;
}
static MlTensor *mlp_forward(MlCtx *ctx, MlMlp *m, const double *X, int n){
    int shape[2] = {n, m->d};
    MlTensor *h = ml_tensor(ctx, X, shape, 2);
    for (int i = 0; i < m->n_layers; i++){
        h = ml_linear_forward(ctx, &m->layers[i], h);
        if (i < m->n_layers-1) h = ml_tanh(ctx, h);
    }
    return h;
}
static void mlp_train(MlMlp *m, const double *X, const int *y_cls,
                      const double *y_reg, int n, const MlMlpConfig *cfg){
    int np = 2*m->n_layers;
    MlTensor **params = malloc(np*sizeof(MlTensor*));
    for (int i = 0; i < m->n_layers; i++){
        params[2*i] = m->layers[i].W; params[2*i+1] = m->layers[i].b;
    }
    MlOptim *opt = ml_adam_new(params, np, cfg->lr, 0.9, 0.999, 1e-8);
    for (int epoch = 0; epoch < cfg->epochs; epoch++){
        MlCtx *ctx = ml_ctx_new();
        MlTensor *out = mlp_forward(ctx, m, X, n);
        MlTensor *loss;
        if (m->is_classifier) loss = ml_softmax_cross_entropy(ctx, out, y_cls);
        else {
            int sy[2] = {n, 1};
            loss = ml_mse_loss(ctx, out, ml_tensor(ctx, y_reg, sy, 2));
        }
        if (cfg->l2 > 0){
            MlTensor *pen = ml_scale(ctx, ml_sum(ctx, ml_mul(ctx,
                ml_use_param(ctx, m->layers[0].W), ml_use_param(ctx, m->layers[0].W))), 0.0);
            for (int i = 0; i < m->n_layers; i++){
                MlTensor *w = ml_use_param(ctx, m->layers[i].W);
                pen = ml_add(ctx, pen, ml_sum(ctx, ml_mul(ctx, w, w)));
            }
            loss = ml_add(ctx, loss, ml_scale(ctx, pen, cfg->l2));
        }
        m->final_loss = ml_scalar(loss);
        ml_optim_zero_grad(opt); ml_backward(loss); ml_optim_step(opt);
        ml_ctx_free(ctx);
    }
    ml_optim_free(opt); free(params);
}
MlMlp *ml_mlp_classifier_fit(const double *X, const int *y, int n, int d,
                             int classes, const MlMlpConfig *cfg){
    MlRng rng; ml_rng_seed(&rng, cfg->seed);
    MlMlp *m = mlp_build(d, classes, 1, cfg, &rng);
    mlp_train(m, X, y, NULL, n, cfg);
    return m;
}
MlMlp *ml_mlp_regressor_fit(const double *X, const double *y, int n, int d,
                            const MlMlpConfig *cfg){
    MlRng rng; ml_rng_seed(&rng, cfg->seed);
    MlMlp *m = mlp_build(d, 1, 0, cfg, &rng);
    mlp_train(m, X, NULL, y, n, cfg);
    return m;
}
void ml_mlp_predict_proba(const MlMlp *m, const double *X, int n, double *out){
    MlCtx *ctx = ml_ctx_new();
    MlTensor *logits = mlp_forward(ctx, (MlMlp*)m, X, n);
    MlTensor *p = ml_softmax(ctx, logits);
    memcpy(out, ml_data(p), (size_t)n*m->out_dim*sizeof(double));
    ml_ctx_free(ctx);
}
void ml_mlp_predict_class(const MlMlp *m, const double *X, int n, int *out){
    double *proba = malloc((size_t)n*m->out_dim*sizeof(double));
    ml_mlp_predict_proba(m, X, n, proba);
    for (int i = 0; i < n; i++){
        int best = 0;
        for (int c = 1; c < m->out_dim; c++)
            if (proba[i*m->out_dim+c] > proba[i*m->out_dim+best]) best = c;
        out[i] = best;
    }
    free(proba);
}
void ml_mlp_predict(const MlMlp *m, const double *X, int n, double *out){
    MlCtx *ctx = ml_ctx_new();
    MlTensor *pred = mlp_forward(ctx, (MlMlp*)m, X, n);
    memcpy(out, ml_data(pred), (size_t)n*sizeof(double));
    ml_ctx_free(ctx);
}
double ml_mlp_final_loss(const MlMlp *m){ return m->final_loss; }
void ml_mlp_free(MlMlp *m){
    for (int i = 0; i < m->n_layers; i++) ml_linear_free(&m->layers[i]);
    free(m->layers); free(m);
}
