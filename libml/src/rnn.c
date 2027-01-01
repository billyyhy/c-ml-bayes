/* RNN / LSTM / GRU on the existing tensor autodiff API.
 *
 * No slice/concat ops exist, so:
 *  - x_t is extracted by reshaping x to (batch, T*input) and
 *    matmul-ing with a constant 0/1 selector matrix (T*input, input);
 *  - gate chunks are split the same way, (batch, kH) x (kH, H);
 *  - the (batch,T,hidden) output is assembled as a sum of masked
 *    per-timestep terms: reshape h_t to (batch,1,hidden), multiply
 *    by a (1,T,1) one-hot mask (broadcasting), add. That makes
 *    output assembly O(T^2 * batch * hidden) in graph tensors --
 *    fine for the small/medium sequences this library targets, and
 *    the honest cost of having no concat op.
 * Selector/mask constants are plain ctx leaves; gradients flow to
 * x and to the shared parameters (one ml_use_param wrapper per
 * parameter, reused every timestep, so BPTT accumulates into the
 * same param grad buffers). */
#include "libml.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

static MlTensor *rand_param(int rows, int cols, MlRng *rng){
    double *W = malloc((size_t)rows*cols*sizeof(double));
    double scale = sqrt(2.0/(rows+cols));       /* Xavier, as MlLinear */
    for (int i = 0; i < rows*cols; i++) W[i] = ml_rng_normal(rng)*scale;
    int s[2] = {rows, cols};
    MlTensor *p = ml_param(W, s, 2); free(W);
    return p;
}
static MlTensor *zero_bias(int cols){
    double *b = calloc(cols, sizeof(double));
    int s[2] = {1, cols};
    MlTensor *p = ml_param(b, s, 2); free(b);
    return p;
}

/* x (B,T,I) -> x_t (B,I) via constant selector matmul. */
static MlTensor *slice_time(MlCtx *ctx, MlTensor *x, int B, int T, int I, int t){
    int flat_shape[2] = {B, T*I};
    MlTensor *flat = ml_reshape(ctx, x, flat_shape, 2);
    double *sel = calloc((size_t)T*I*I, sizeof(double));
    for (int i = 0; i < I; i++) sel[(t*I+i)*I+i] = 1.0;
    int sel_shape[2] = {T*I, I};
    MlTensor *s = ml_tensor(ctx, sel, sel_shape, 2); free(sel);
    return ml_matmul(ctx, flat, s);
}

/* gates (B,kH) -> chunk c (B,H) via constant selector matmul. */
static MlTensor *split_chunk(MlCtx *ctx, MlTensor *g, int k, int H, int c){
    double *sel = calloc((size_t)k*H*H, sizeof(double));
    for (int i = 0; i < H; i++) sel[(c*H+i)*H+i] = 1.0;
    int sel_shape[2] = {k*H, H};
    MlTensor *s = ml_tensor(ctx, sel, sel_shape, 2); free(sel);
    return ml_matmul(ctx, g, s);
}

/* Stack per-timestep h[0..T-1], each (B,H), into (B,T,H) by masked sum. */
static MlTensor *stack_time(MlCtx *ctx, MlTensor **h, int B, int T, int H){
    int out_shape[3] = {B, T, H};
    MlTensor *out = ml_tensor(ctx, NULL, out_shape, 3);   /* zeros */
    for (int t = 0; t < T; t++){
        int h_shape[3] = {B, 1, H};
        MlTensor *hr = ml_reshape(ctx, h[t], h_shape, 3);
        double *mask = calloc(T, sizeof(double)); mask[t] = 1.0;
        int m_shape[3] = {1, T, 1};
        MlTensor *m = ml_tensor(ctx, mask, m_shape, 3); free(mask);
        out = ml_add(ctx, out, ml_mul(ctx, hr, m));
    }
    return out;
}

static MlTensor *zeros2(MlCtx *ctx, int B, int H){
    int s[2] = {B, H};
    return ml_tensor(ctx, NULL, s, 2);
}
static MlTensor *ones_like_bias(MlCtx *ctx){   /* (1,1) constant 1 */
    double one = 1.0; int s[2] = {1, 1};
    return ml_tensor(ctx, &one, s, 2);
}

/* ---------------- RNN ---------------- */
MlRnn ml_rnn_new(int input, int hidden, MlRng *rng){
    MlRnn l; l.input = input; l.hidden = hidden;
    l.Wxh = rand_param(input, hidden, rng);
    l.Whh = rand_param(hidden, hidden, rng);
    l.b = zero_bias(hidden);
    return l;
}
void ml_rnn_free(MlRnn *l){
    ml_param_free(l->Wxh); ml_param_free(l->Whh); ml_param_free(l->b);
}
int ml_rnn_params(MlRnn *l, MlTensor **out, int max){
    MlTensor *all[3] = {l->Wxh, l->Whh, l->b};
    for (int i = 0; i < 3 && i < max; i++) out[i] = all[i];
    return 3;
}
MlTensor *ml_rnn_forward(MlCtx *ctx, MlRnn *l, MlTensor *x,
                         MlTensor **h_last_out){
    int B = ml_dim(x,0), T = ml_dim(x,1);
    if (ml_dim(x,2) != l->input) return NULL;
    MlTensor *Wxh = ml_use_param(ctx, l->Wxh);
    MlTensor *Whh = ml_use_param(ctx, l->Whh);
    MlTensor *b = ml_use_param(ctx, l->b);
    MlTensor **hs = malloc(T*sizeof(MlTensor*));
    MlTensor *h = zeros2(ctx, B, l->hidden);
    for (int t = 0; t < T; t++){
        MlTensor *xt = slice_time(ctx, x, B, T, l->input, t);
        MlTensor *a = ml_add(ctx, ml_matmul(ctx, xt, Wxh),
                                  ml_matmul(ctx, h, Whh));
        h = ml_tanh(ctx, ml_add(ctx, a, b));
        hs[t] = h;
    }
    if (h_last_out) *h_last_out = h;
    MlTensor *out = stack_time(ctx, hs, B, T, l->hidden);
    free(hs);
    return out;
}

/* ---------------- LSTM ---------------- */
MlLstm ml_lstm_new(int input, int hidden, MlRng *rng){
    MlLstm l; l.input = input; l.hidden = hidden;
    l.Wx = rand_param(input, 4*hidden, rng);
    l.Wh = rand_param(hidden, 4*hidden, rng);
    /* bias zero except forget gate (chunk 1) = 1 */
    double *b = calloc(4*hidden, sizeof(double));
    for (int i = 0; i < hidden; i++) b[hidden+i] = 1.0;
    int s[2] = {1, 4*hidden};
    l.b = ml_param(b, s, 2); free(b);
    return l;
}
void ml_lstm_free(MlLstm *l){
    ml_param_free(l->Wx); ml_param_free(l->Wh); ml_param_free(l->b);
}
int ml_lstm_params(MlLstm *l, MlTensor **out, int max){
    MlTensor *all[3] = {l->Wx, l->Wh, l->b};
    for (int i = 0; i < 3 && i < max; i++) out[i] = all[i];
    return 3;
}
MlTensor *ml_lstm_forward(MlCtx *ctx, MlLstm *l, MlTensor *x,
                          MlTensor **h_last_out){
    int B = ml_dim(x,0), T = ml_dim(x,1), H = l->hidden;
    if (ml_dim(x,2) != l->input) return NULL;
    MlTensor *Wx = ml_use_param(ctx, l->Wx);
    MlTensor *Wh = ml_use_param(ctx, l->Wh);
    MlTensor *b = ml_use_param(ctx, l->b);
    MlTensor **hs = malloc(T*sizeof(MlTensor*));
    MlTensor *h = zeros2(ctx, B, H);
    MlTensor *c = zeros2(ctx, B, H);
    for (int t = 0; t < T; t++){
        MlTensor *xt = slice_time(ctx, x, B, T, l->input, t);
        MlTensor *a = ml_add(ctx, ml_add(ctx, ml_matmul(ctx, xt, Wx),
                                              ml_matmul(ctx, h, Wh)), b);
        MlTensor *i = ml_sigmoid(ctx, split_chunk(ctx, a, 4, H, 0));
        MlTensor *f = ml_sigmoid(ctx, split_chunk(ctx, a, 4, H, 1));
        MlTensor *g = ml_tanh   (ctx, split_chunk(ctx, a, 4, H, 2));
        MlTensor *o = ml_sigmoid(ctx, split_chunk(ctx, a, 4, H, 3));
        c = ml_add(ctx, ml_mul(ctx, f, c), ml_mul(ctx, i, g));
        h = ml_mul(ctx, o, ml_tanh(ctx, c));
        hs[t] = h;
    }
    if (h_last_out) *h_last_out = h;
    MlTensor *out = stack_time(ctx, hs, B, T, H);
    free(hs);
    return out;
}

/* ---------------- GRU ---------------- */
MlGru ml_gru_new(int input, int hidden, MlRng *rng){
    MlGru l; l.input = input; l.hidden = hidden;
    l.Wx = rand_param(input, 3*hidden, rng);
    l.Wh = rand_param(hidden, 3*hidden, rng);
    l.b = zero_bias(3*hidden);
    return l;
}
void ml_gru_free(MlGru *l){
    ml_param_free(l->Wx); ml_param_free(l->Wh); ml_param_free(l->b);
}
int ml_gru_params(MlGru *l, MlTensor **out, int max){
    MlTensor *all[3] = {l->Wx, l->Wh, l->b};
    for (int i = 0; i < 3 && i < max; i++) out[i] = all[i];
    return 3;
}
MlTensor *ml_gru_forward(MlCtx *ctx, MlGru *l, MlTensor *x,
                         MlTensor **h_last_out){
    int B = ml_dim(x,0), T = ml_dim(x,1), H = l->hidden;
    if (ml_dim(x,2) != l->input) return NULL;
    MlTensor *Wx = ml_use_param(ctx, l->Wx);
    MlTensor *Wh = ml_use_param(ctx, l->Wh);
    MlTensor *b = ml_use_param(ctx, l->b);
    MlTensor *one = ones_like_bias(ctx);
    MlTensor **hs = malloc(T*sizeof(MlTensor*));
    MlTensor *h = zeros2(ctx, B, H);
    for (int t = 0; t < T; t++){
        MlTensor *xt = slice_time(ctx, x, B, T, l->input, t);
        MlTensor *gx = ml_add(ctx, ml_matmul(ctx, xt, Wx), b);  /* (B,3H) */
        MlTensor *gh = ml_matmul(ctx, h, Wh);                   /* (B,3H) */
        MlTensor *r = ml_sigmoid(ctx, ml_add(ctx,
            split_chunk(ctx, gx, 3, H, 0), split_chunk(ctx, gh, 3, H, 0)));
        MlTensor *z = ml_sigmoid(ctx, ml_add(ctx,
            split_chunk(ctx, gx, 3, H, 1), split_chunk(ctx, gh, 3, H, 1)));
        MlTensor *n = ml_tanh(ctx, ml_add(ctx,
            split_chunk(ctx, gx, 3, H, 2),
            ml_mul(ctx, r, split_chunk(ctx, gh, 3, H, 2))));
        h = ml_add(ctx, ml_mul(ctx, ml_sub(ctx, one, z), n),
                        ml_mul(ctx, z, h));
        hs[t] = h;
    }
    if (h_last_out) *h_last_out = h;
    MlTensor *out = stack_time(ctx, hs, B, T, H);
    free(hs);
    return out;
}
