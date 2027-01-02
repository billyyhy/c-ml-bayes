/* Sequence-model helper: RNN/LSTM/GRU/Transformer trained in one
 * C-side fit call (Adam, mini-batches), so language bindings do not
 * drive the tensor graph op-by-op across an FFI boundary. Same
 * rationale as src/mlp.c.
 *
 * Architecture (many-to-one: X (n,T,input) -> out (n,output)):
 *  - recurrent: MlRnn/MlLstm/MlGru unrolled over T, last hidden
 *    state h_T -> linear head. cfg.dropout, if >0, drops h_T during
 *    training only.
 *  - transformer: per-token input projection input->hidden,
 *    sinusoidal positional encoding, n_blocks pre-norm encoder
 *    blocks (cfg.dropout inside the blocks), final LayerNorm,
 *    last-token representation -> linear head.
 * Loss: MSE for the regressor (y is n x output), softmax
 * cross-entropy for the classifier (y is n labels in
 * 0..classes-1, output == classes). Optional L2 penalty
 * cfg.l2 * sum(W^2) over weight matrices only (not biases or
 * LayerNorm gamma/beta). Batches are shuffled each epoch from a
 * seed-derived RNG, so a fixed cfg.seed reproduces training
 * exactly. initial_loss/final_loss are the full-training-set loss
 * (dropout off) evaluated before/after training.
 *
 * Limitations: fixed T per call (no packed/variable-length
 * sequences, no masking), single recurrent layer, no
 * bidirectionality, no lr schedule or gradient clipping. The
 * recurrent forward still materialises the full (n,T,hidden)
 * output stack (see src/rnn.c), so cost grows with T^2 in graph
 * tensors even though only h_T feeds the head. */
#include "libml.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

struct MlSeqModel {
    int kind, input_dim, hidden_dim, output_dim, is_classifier;
    int n_heads, n_blocks, ffn_dim;
    double dropout;
    /* recurrent (exactly one used when kind != TRANSFORMER) */
    MlRnn rnn; MlLstm lstm; MlGru gru;
    /* transformer */
    MlLinear in_proj;
    MlTransformerBlock *blocks;
    MlLayerNorm final_ln;
    MlLinear head;
    MlRng drop_rng;
    double initial_loss, final_loss;
};

/* Normalised copy of cfg with defaults filled in. Returns 0 on
 * invalid kind/hidden/heads combination. */
static int seq_cfg_normalise(const MlSeqConfig *cfg, MlSeqConfig *out){
    memset(out, 0, sizeof *out);
    if (cfg) *out = *cfg;
    if (out->kind < ML_SEQ_RNN || out->kind > ML_SEQ_TRANSFORMER) return 0;
    if (out->hidden_dim <= 0) out->hidden_dim = 32;
    if (out->n_heads <= 0) out->n_heads = 4;
    if (out->n_blocks <= 0) out->n_blocks = 1;
    if (out->ffn_dim <= 0) out->ffn_dim = 2*out->hidden_dim;
    if (!(out->dropout >= 0.0)) out->dropout = 0.0;   /* also catches NaN */
    if (out->dropout > 0.9) out->dropout = 0.9;
    if (!(out->lr > 0.0)) out->lr = 0.01;
    if (out->epochs <= 0) out->epochs = 100;
    if (out->batch_size <= 0) out->batch_size = 32;
    if (!(out->l2 >= 0.0)) out->l2 = 0.0;
    if (out->kind == ML_SEQ_TRANSFORMER &&
        out->hidden_dim % out->n_heads != 0) return 0;
    return 1;
}

MlSeqModel *ml_seq_model_new(int kind, int input_dim, int output_dim,
                             int is_classifier, const MlSeqConfig *cfg_in){
    MlSeqConfig cfg;
    if (input_dim <= 0 || output_dim <= 0) return NULL;
    if (is_classifier && output_dim < 2) return NULL;
    /* cfg.kind is authoritative only when cfg_in is given; the
     * explicit kind argument wins so fit helpers cannot disagree. */
    MlSeqConfig tmp;
    if (cfg_in) tmp = *cfg_in; else memset(&tmp, 0, sizeof tmp);
    tmp.kind = kind;
    if (!seq_cfg_normalise(&tmp, &cfg)) return NULL;

    MlSeqModel *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    m->kind = cfg.kind; m->input_dim = input_dim;
    m->hidden_dim = cfg.hidden_dim; m->output_dim = output_dim;
    m->is_classifier = is_classifier ? 1 : 0;
    m->n_heads = cfg.n_heads; m->n_blocks = cfg.n_blocks;
    m->ffn_dim = cfg.ffn_dim; m->dropout = cfg.dropout;
    m->initial_loss = m->final_loss = NAN;
    ml_rng_seed(&m->drop_rng, cfg.seed ^ 0x9e3779b97f4a7c15ULL);

    MlRng rng; ml_rng_seed(&rng, cfg.seed);
    if (cfg.kind == ML_SEQ_RNN)
        m->rnn = ml_rnn_new(input_dim, cfg.hidden_dim, &rng);
    else if (cfg.kind == ML_SEQ_LSTM)
        m->lstm = ml_lstm_new(input_dim, cfg.hidden_dim, &rng);
    else if (cfg.kind == ML_SEQ_GRU)
        m->gru = ml_gru_new(input_dim, cfg.hidden_dim, &rng);
    else {
        m->in_proj = ml_linear_new(input_dim, cfg.hidden_dim, &rng);
        m->blocks = malloc((size_t)cfg.n_blocks*sizeof(MlTransformerBlock));
        if (!m->blocks){ free(m); return NULL; }
        for (int i = 0; i < cfg.n_blocks; i++)
            m->blocks[i] = ml_transformer_block_new(
                cfg.hidden_dim, cfg.n_heads, cfg.ffn_dim, cfg.dropout,
                cfg.seed + 1009ULL*(unsigned long long)(i+1), &rng);
        m->final_ln = ml_layernorm_new(cfg.hidden_dim);
    }
    m->head = ml_linear_new(cfg.hidden_dim, output_dim, &rng);
    return m;
}

/* Collect parameters in a fixed order (also the save/load order).
 * If is_weight is non-NULL it receives 1 for weight matrices
 * (L2-penalised) and 0 for biases / LayerNorm gamma+beta.
 * Returns the total count; fills at most max entries. */
static int seq_params(MlSeqModel *m, MlTensor **out, int *is_weight, int max){
    int n = 0;
#define PUSH(p, w) do { if (n < max){ if (out) out[n] = (p); \
                        if (is_weight) is_weight[n] = (w); } n++; } while (0)
    if (m->kind == ML_SEQ_RNN){
        PUSH(m->rnn.Wxh, 1); PUSH(m->rnn.Whh, 1); PUSH(m->rnn.b, 0);
    } else if (m->kind == ML_SEQ_LSTM){
        PUSH(m->lstm.Wx, 1); PUSH(m->lstm.Wh, 1); PUSH(m->lstm.b, 0);
    } else if (m->kind == ML_SEQ_GRU){
        PUSH(m->gru.Wx, 1); PUSH(m->gru.Wh, 1); PUSH(m->gru.b, 0);
    } else {
        PUSH(m->in_proj.W, 1); PUSH(m->in_proj.b, 0);
        for (int i = 0; i < m->n_blocks; i++){
            MlTensor *bp[16];
            int nb = ml_transformer_block_params(&m->blocks[i], bp, 16);
            /* order: Wq.W,Wq.b,Wk.W,Wk.b,Wv.W,Wv.b,Wo.W,Wo.b,
             * ln1.g,ln1.b,ln2.g,ln2.b,fc1.W,fc1.b,fc2.W,fc2.b */
            for (int j = 0; j < nb; j++)
                PUSH(bp[j], (j % 2 == 0 && j != 8 && j != 10) ? 1 : 0);
        }
        PUSH(m->final_ln.gamma, 0); PUSH(m->final_ln.beta, 0);
    }
    PUSH(m->head.W, 1); PUSH(m->head.b, 0);
#undef PUSH
    return n;
}

static MlTensor *seq_forward(MlCtx *ctx, MlSeqModel *m,
                             const double *X, int n, int T, int training){
    int shape[3] = {n, T, m->input_dim};
    MlTensor *x = ml_tensor(ctx, X, shape, 3);
    MlTensor *h_last = NULL;
    if (m->kind == ML_SEQ_RNN){
        if (!ml_rnn_forward(ctx, &m->rnn, x, &h_last)) return NULL;
    } else if (m->kind == ML_SEQ_LSTM){
        if (!ml_lstm_forward(ctx, &m->lstm, x, &h_last)) return NULL;
    } else if (m->kind == ML_SEQ_GRU){
        if (!ml_gru_forward(ctx, &m->gru, x, &h_last)) return NULL;
    } else {
        int flat[2] = {n*T, m->input_dim};
        MlTensor *f = ml_reshape(ctx, x, flat, 2);
        f = ml_linear_forward(ctx, &m->in_proj, f);       /* (n*T,hidden) */
        int back[3] = {n, T, m->hidden_dim};
        f = ml_reshape(ctx, f, back, 3);
        f = ml_add_positional_encoding(ctx, f);
        for (int i = 0; i < m->n_blocks; i++){
            m->blocks[i].training = training;
            f = ml_transformer_block_forward(ctx, &m->blocks[i], f);
            if (!f) return NULL;
        }
        f = ml_layernorm_forward(ctx, &m->final_ln, f);
        /* last token: (n, T*hidden) x selector (T*hidden, hidden) */
        int fshape[2] = {n, T*m->hidden_dim};
        MlTensor *ff = ml_reshape(ctx, f, fshape, 2);
        double *sel = calloc((size_t)T*m->hidden_dim*m->hidden_dim,
                             sizeof(double));
        if (!sel) return NULL;
        for (int j = 0; j < m->hidden_dim; j++)
            sel[((size_t)(T-1)*m->hidden_dim + j)*m->hidden_dim + j] = 1.0;
        int sshape[2] = {T*m->hidden_dim, m->hidden_dim};
        MlTensor *s = ml_tensor(ctx, sel, sshape, 2); free(sel);
        h_last = ml_matmul(ctx, ff, s);
    }
    if (!h_last) return NULL;
    if (training && m->kind != ML_SEQ_TRANSFORMER && m->dropout > 0.0)
        h_last = ml_dropout(ctx, h_last, m->dropout, 1, &m->drop_rng);
    return ml_linear_forward(ctx, &m->head, h_last);
}

/* Full-set eval loss (dropout off), chunked to bound graph size.
 * Weighted so chunking does not change the value: MSE is per
 * element, CE is per row. */
static double seq_eval_loss(MlSeqModel *m, const double *X,
                            const double *y_reg, const int *y_cls,
                            int n, int T){
    const int chunk = 256;
    double total = 0.0; long denom = 0;
    for (int start = 0; start < n; start += chunk){
        int b = n - start < chunk ? n - start : chunk;
        MlCtx *ctx = ml_ctx_new();
        MlTensor *out = seq_forward(ctx, m,
            X + (size_t)start*T*m->input_dim, b, T, 0);
        MlTensor *loss;
        if (m->is_classifier){
            loss = ml_softmax_cross_entropy(ctx, out, y_cls + start);
            total += ml_scalar(loss)*b; denom += b;
        } else {
            int sy[2] = {b, m->output_dim};
            loss = ml_mse_loss(ctx, out, ml_tensor(ctx,
                y_reg + (size_t)start*m->output_dim, sy, 2));
            total += ml_scalar(loss)*(long)b*m->output_dim;
            denom += (long)b*m->output_dim;
        }
        ml_ctx_free(ctx);
    }
    return denom ? total/(double)denom : NAN;
}

static int seq_train(MlSeqModel *m, const double *X,
                     const double *y_reg, const int *y_cls,
                     int n, int T, const MlSeqConfig *cfg){
    int np = seq_params(m, NULL, NULL, 0);
    MlTensor **params = malloc((size_t)np*sizeof(MlTensor*));
    int *is_weight = malloc((size_t)np*sizeof(int));
    int *order = malloc((size_t)n*sizeof(int));
    int bs_max = cfg->batch_size < n ? cfg->batch_size : n;
    double *Xb = malloc((size_t)bs_max*T*m->input_dim*sizeof(double));
    double *yb = m->is_classifier ? NULL
        : malloc((size_t)bs_max*m->output_dim*sizeof(double));
    int *ycb = m->is_classifier ? malloc((size_t)bs_max*sizeof(int)) : NULL;
    if (!params || !is_weight || !order || !Xb ||
        (!m->is_classifier && !yb) || (m->is_classifier && !ycb)){
        free(params); free(is_weight); free(order);
        free(Xb); free(yb); free(ycb);
        return -1;
    }
    seq_params(m, params, is_weight, np);
    for (int i = 0; i < n; i++) order[i] = i;

    m->initial_loss = seq_eval_loss(m, X, y_reg, y_cls, n, T);
    MlOptim *opt = ml_adam_new(params, np, cfg->lr, 0.9, 0.999, 1e-8);
    MlRng shuffle_rng;
    ml_rng_seed(&shuffle_rng, cfg->seed ^ 0x2545f4914f6cdd1dULL);

    for (int epoch = 0; epoch < cfg->epochs; epoch++){
        /* Fisher-Yates shuffle of row order */
        for (int i = n-1; i > 0; i--){
            int j = ml_rng_int(&shuffle_rng, i+1);
            int t = order[i]; order[i] = order[j]; order[j] = t;
        }
        for (int start = 0; start < n; start += cfg->batch_size){
            int b = n - start < cfg->batch_size ? n - start
                                                : cfg->batch_size;
            for (int i = 0; i < b; i++){
                int r = order[start+i];
                memcpy(Xb + (size_t)i*T*m->input_dim,
                       X + (size_t)r*T*m->input_dim,
                       (size_t)T*m->input_dim*sizeof(double));
                if (m->is_classifier) ycb[i] = y_cls[r];
                else memcpy(yb + (size_t)i*m->output_dim,
                            y_reg + (size_t)r*m->output_dim,
                            (size_t)m->output_dim*sizeof(double));
            }
            MlCtx *ctx = ml_ctx_new();
            MlTensor *out = seq_forward(ctx, m, Xb, b, T, 1);
            MlTensor *loss;
            if (m->is_classifier)
                loss = ml_softmax_cross_entropy(ctx, out, ycb);
            else {
                int sy[2] = {b, m->output_dim};
                loss = ml_mse_loss(ctx, out, ml_tensor(ctx, yb, sy, 2));
            }
            if (cfg->l2 > 0.0){
                MlTensor *pen = NULL;
                for (int i = 0; i < np; i++){
                    if (!is_weight[i]) continue;
                    MlTensor *w = ml_use_param(ctx, params[i]);
                    MlTensor *sq = ml_sum(ctx, ml_mul(ctx, w, w));
                    pen = pen ? ml_add(ctx, pen, sq) : sq;
                }
                if (pen) loss = ml_add(ctx, loss,
                                       ml_scale(ctx, pen, cfg->l2));
            }
            ml_optim_zero_grad(opt);
            ml_backward(loss);
            ml_optim_step(opt);
            ml_ctx_free(ctx);
        }
    }
    ml_optim_free(opt);
    m->final_loss = seq_eval_loss(m, X, y_reg, y_cls, n, T);
    free(params); free(is_weight); free(order);
    free(Xb); free(yb); free(ycb);
    return 0;
}

MlSeqModel *ml_seq_regressor_fit(const double *X, const double *y,
                                 int n, int T, int input_dim,
                                 int output_dim, const MlSeqConfig *cfg_in){
    if (!X || !y || n <= 0 || T <= 0) return NULL;
    MlSeqConfig cfg;
    MlSeqConfig tmp;
    if (cfg_in) tmp = *cfg_in; else memset(&tmp, 0, sizeof tmp);
    if (!seq_cfg_normalise(&tmp, &cfg)) return NULL;
    MlSeqModel *m = ml_seq_model_new(cfg.kind, input_dim, output_dim,
                                     0, &cfg);
    if (!m) return NULL;
    if (seq_train(m, X, y, NULL, n, T, &cfg) != 0){
        ml_seq_model_free(m); return NULL;
    }
    return m;
}

MlSeqModel *ml_seq_classifier_fit(const double *X, const int *y,
                                  int n, int T, int input_dim,
                                  int classes, const MlSeqConfig *cfg_in){
    if (!X || !y || n <= 0 || T <= 0 || classes < 2) return NULL;
    for (int i = 0; i < n; i++)
        if (y[i] < 0 || y[i] >= classes) return NULL;
    MlSeqConfig cfg;
    MlSeqConfig tmp;
    if (cfg_in) tmp = *cfg_in; else memset(&tmp, 0, sizeof tmp);
    if (!seq_cfg_normalise(&tmp, &cfg)) return NULL;
    MlSeqModel *m = ml_seq_model_new(cfg.kind, input_dim, classes,
                                     1, &cfg);
    if (!m) return NULL;
    if (seq_train(m, X, NULL, y, n, T, &cfg) != 0){
        ml_seq_model_free(m); return NULL;
    }
    return m;
}

void ml_seq_model_predict(const MlSeqModel *m, const double *X,
                          int n, int T, double *out){
    if (!m || !X || !out || n <= 0 || T <= 0) return;
    const int chunk = 256;
    for (int start = 0; start < n; start += chunk){
        int b = n - start < chunk ? n - start : chunk;
        MlCtx *ctx = ml_ctx_new();
        MlTensor *pred = seq_forward(ctx, (MlSeqModel*)m,
            X + (size_t)start*T*m->input_dim, b, T, 0);
        if (pred)
            memcpy(out + (size_t)start*m->output_dim, ml_data(pred),
                   (size_t)b*m->output_dim*sizeof(double));
        ml_ctx_free(ctx);
    }
}

void ml_seq_model_predict_proba(const MlSeqModel *m, const double *X,
                                int n, int T, double *out){
    if (!m || !X || !out || n <= 0 || T <= 0) return;
    ml_seq_model_predict(m, X, n, T, out);
    for (int i = 0; i < n; i++){
        double *row = out + (size_t)i*m->output_dim;
        double mx = row[0];
        for (int c = 1; c < m->output_dim; c++)
            if (row[c] > mx) mx = row[c];
        double s = 0.0;
        for (int c = 0; c < m->output_dim; c++){
            row[c] = exp(row[c] - mx); s += row[c];
        }
        for (int c = 0; c < m->output_dim; c++) row[c] /= s;
    }
}

void ml_seq_model_predict_class(const MlSeqModel *m, const double *X,
                                int n, int T, int *out){
    if (!m || !X || !out || n <= 0 || T <= 0) return;
    double *logits = malloc((size_t)n*m->output_dim*sizeof(double));
    if (!logits) return;
    ml_seq_model_predict(m, X, n, T, logits);
    for (int i = 0; i < n; i++){
        int best = 0;
        for (int c = 1; c < m->output_dim; c++)
            if (logits[(size_t)i*m->output_dim+c] >
                logits[(size_t)i*m->output_dim+best]) best = c;
        out[i] = best;
    }
    free(logits);
}

double ml_seq_model_initial_loss(const MlSeqModel *m){
    return m ? m->initial_loss : NAN;
}
double ml_seq_model_final_loss(const MlSeqModel *m){
    return m ? m->final_loss : NAN;
}
int ml_seq_model_kind(const MlSeqModel *m){ return m ? m->kind : -1; }
int ml_seq_model_input_dim(const MlSeqModel *m){
    return m ? m->input_dim : -1;
}
int ml_seq_model_output_dim(const MlSeqModel *m){
    return m ? m->output_dim : -1;
}
int ml_seq_model_is_classifier(const MlSeqModel *m){
    return m ? m->is_classifier : -1;
}
int ml_seq_model_n_params(const MlSeqModel *m){
    return m ? seq_params((MlSeqModel*)m, NULL, NULL, 0) : -1;
}

int ml_seq_model_save_params(const MlSeqModel *m, const char *path){
    if (!m || !path) return -1;
    int np = seq_params((MlSeqModel*)m, NULL, NULL, 0);
    MlTensor **params = malloc((size_t)np*sizeof(MlTensor*));
    if (!params) return -1;
    seq_params((MlSeqModel*)m, params, NULL, np);
    int rc = ml_params_save(path, params, np);
    free(params);
    return rc;
}

int ml_seq_model_load_params(MlSeqModel *m, const char *path){
    if (!m || !path) return -1;
    int np = seq_params(m, NULL, NULL, 0);
    MlTensor **params = malloc((size_t)np*sizeof(MlTensor*));
    if (!params) return -1;
    seq_params(m, params, NULL, np);
    int rc = ml_params_load(path, params, np);
    free(params);
    return rc;
}

void ml_seq_model_free(MlSeqModel *m){
    if (!m) return;
    if (m->kind == ML_SEQ_RNN) ml_rnn_free(&m->rnn);
    else if (m->kind == ML_SEQ_LSTM) ml_lstm_free(&m->lstm);
    else if (m->kind == ML_SEQ_GRU) ml_gru_free(&m->gru);
    else {
        ml_linear_free(&m->in_proj);
        for (int i = 0; i < m->n_blocks; i++)
            ml_transformer_block_free(&m->blocks[i]);
        free(m->blocks);
        ml_layernorm_free(&m->final_ln);
    }
    ml_linear_free(&m->head);
    free(m);
}
