/* Transformer encoder block, pre-norm:
 *   x = x + Dropout(MHA(LN1(x)))
 *   x = x + Dropout(FFN(LN2(x))), FFN = fc2(GELU(fc1(.)))
 * Pre-norm chosen over post-norm: residual stream stays unscaled,
 * training is stable without LR warmup at this scale; a stack of
 * blocks should be followed by one final LayerNorm outside.
 * GELU via the sigmoid approximation x*sigmoid(1.702x) from
 * existing ops (max abs error vs exact GELU ~1e-3, smooth, so
 * finite-difference gradient checks behave). */
#include "libml.h"
#include <stdlib.h>

MlTransformerBlock ml_transformer_block_new(int dim, int heads, int hidden,
                                            double dropout_p,
                                            unsigned long long seed,
                                            MlRng *rng){
    MlRng local;
    if (!rng){ ml_rng_seed(&local, seed); rng = &local; }
    MlTransformerBlock b;
    b.dim = dim; b.hidden = hidden; b.training = 1;
    b.mha = ml_mha_new(dim, heads, 0, rng);       /* encoder: non-causal */
    b.ln1 = ml_layernorm_new(dim);
    b.ln2 = ml_layernorm_new(dim);
    b.fc1 = ml_linear_new(dim, hidden, rng);
    b.fc2 = ml_linear_new(hidden, dim, rng);
    b.drop = ml_dropout_new(dropout_p, seed);
    return b;
}
void ml_transformer_block_free(MlTransformerBlock *b){
    ml_mha_free(&b->mha);
    ml_layernorm_free(&b->ln1); ml_layernorm_free(&b->ln2);
    ml_linear_free(&b->fc1); ml_linear_free(&b->fc2);
}
int ml_transformer_block_params(MlTransformerBlock *b, MlTensor **out, int max){
    MlTensor *all[16] = {
        b->mha.Wq.W, b->mha.Wq.b, b->mha.Wk.W, b->mha.Wk.b,
        b->mha.Wv.W, b->mha.Wv.b, b->mha.Wo.W, b->mha.Wo.b,
        b->ln1.gamma, b->ln1.beta, b->ln2.gamma, b->ln2.beta,
        b->fc1.W, b->fc1.b, b->fc2.W, b->fc2.b
    };
    for (int i = 0; i < 16 && i < max; i++) out[i] = all[i];
    return 16;
}
MlTensor *ml_transformer_block_forward(MlCtx *ctx, MlTransformerBlock *b,
                                       MlTensor *x){
    int N = ml_dim(x,0), T = ml_dim(x,1), D = b->dim;
    if (ml_dim(x,2) != D) return NULL;
    b->drop.training = b->training;

    /* attention sublayer */
    MlTensor *a = ml_layernorm_forward(ctx, &b->ln1, x);
    a = ml_mha_forward(ctx, &b->mha, a);
    a = ml_dropout_forward(ctx, &b->drop, a);
    x = ml_add(ctx, x, a);

    /* feed-forward sublayer, applied per position on (N*T, D) */
    MlTensor *f = ml_layernorm_forward(ctx, &b->ln2, x);
    int flat[2] = {N*T, D};
    f = ml_reshape(ctx, f, flat, 2);
    f = ml_linear_forward(ctx, &b->fc1, f);                    /* (N*T,hidden) */
    f = ml_mul(ctx, f, ml_sigmoid(ctx, ml_scale(ctx, f, 1.702))); /* GELU approx */
    f = ml_linear_forward(ctx, &b->fc2, f);                    /* (N*T,D) */
    int back[3] = {N, T, D};
    f = ml_reshape(ctx, f, back, 3);
    f = ml_dropout_forward(ctx, &b->drop, f);
    return ml_add(ctx, x, f);
}
